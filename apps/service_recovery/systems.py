"""Mock enterprise systems. Four are read-only. One accepts writes: the CRM case queue.

Each read tool is typed and returns a record or None. The agent has no other way to reach the data.
The CRM case API is idempotent: the same key never creates a second case. It can be made to fail on demand
so the retry and escalation paths are tested.
"""
import csv
import json
import time
from pathlib import Path

from apps.service_recovery.data import OUT, generate

SYSTEMS = ["CRM", "Network operations", "Billing", "Customer care"]

SCHEMA = {
    "CRM": {"file": "crm_customers.csv",
            "int": ["tenure_months", "contract_end_days", "plan_monthly_aed", "consent_marketing", "open_cases"],
            "opt_int": ["last_offer_days"], "str": ["segment", "emirate", "site_id"],
            "required": ["segment", "tenure_months", "contract_end_days", "plan_monthly_aed", "consent_marketing"]},
    "Network operations": {"file": "network_ops.csv",
            "int": ["incidents_30d"], "float": ["unresolved_fault_hours", "speed_ratio", "dropped_call_pct"],
            "str": ["site_id", "fault_id"],
            "required": ["incidents_30d", "unresolved_fault_hours", "speed_ratio"]},
    "Billing": {"file": "billing.csv",
            "float": ["bill_1", "bill_2", "bill_3", "bill_4", "bill_5", "bill_6", "bill_shock", "outstanding_aed"],
            "int": ["overage_months", "disputed_bill"], "str": [],
            "required": ["bill_1", "bill_6", "bill_shock", "overage_months", "disputed_bill"]},
    "Customer care": {"file": "customer_care.csv",
            "int": ["contacts_60d", "connectivity_contacts_60d", "billing_contacts_60d"],
            "opt_int": ["csat_last"], "str": [],
            "required": ["contacts_60d", "connectivity_contacts_60d", "billing_contacts_60d"]},
}


def _load(name):
    path = OUT / name
    if not path.exists():
        generate()
    with open(path, newline="") as f:
        return {r["customer_id"]: r for r in csv.DictReader(f)}


def _parse(system, raw):
    spec = SCHEMA[system]
    out, missing = {}, []
    for k in spec.get("int", []):
        v = raw.get(k, "")
        out[k] = int(float(v)) if v != "" else None
    for k in spec.get("float", []):
        v = raw.get(k, "")
        out[k] = float(v) if v != "" else None
    for k in spec.get("opt_int", []):
        v = raw.get(k, "")
        out[k] = int(float(v)) if v != "" else None
    for k in spec.get("str", []):
        out[k] = raw.get(k, "")
    missing = [k for k in spec["required"] if out.get(k) in (None, "")]
    return out, missing


class Systems:
    """Read-only tools. One method per source system."""

    def __init__(self):
        self.tables = {s: _load(SCHEMA[s]["file"]) for s in SYSTEMS}

    def customer_ids(self):
        return list(self.tables["CRM"].keys())

    def known(self, customer_id):
        return any(customer_id in t for t in self.tables.values())

    def read(self, system, customer_id):
        """Return {'found': bool, 'facts': dict, 'missing': list} for one system."""
        raw = self.tables[system].get(customer_id)
        if raw is None:
            return {"found": False, "facts": {}, "missing": ["no record"]}
        facts, missing = _parse(system, raw)
        return {"found": not missing, "facts": facts, "missing": missing}

    def evidence(self, customer_id):
        out = []
        for s in SYSTEMS:
            r = self.read(s, customer_id)
            out.append({"system": s, "found": r["found"], "facts": r["facts"], "read_only": True,
                        "missing": r["missing"]})
        return out


def evidence_map(evidence):
    return {e["system"]: e["facts"] for e in evidence}


def offers():
    with open(OUT / "offers.json") as f:
        return json.load(f)


class CRMError(Exception):
    pass


class CRM:
    """The one write target. Case queue with idempotency keys, bound to the audit store's database."""

    def __init__(self, store):
        self.store = store
        with store.lock:
            store.db.executescript(
                """
                CREATE TABLE IF NOT EXISTS crm_cases(
                    ref TEXT PRIMARY KEY, idem TEXT UNIQUE, ts REAL, customer_id TEXT, kind TEXT, priority TEXT,
                    team TEXT, status TEXT, amount REAL, expected_margin REAL, payload TEXT, created_by TEXT, run_id TEXT);
                CREATE TABLE IF NOT EXISTS crm_failures(id INTEGER PRIMARY KEY, ts REAL, run_id TEXT,
                    customer_id TEXT, kind TEXT, error TEXT);
                CREATE TABLE IF NOT EXISTS crm_case_events(id INTEGER PRIMARY KEY, ts REAL, ref TEXT, status TEXT,
                    note TEXT, by TEXT);
                """)

    def _find(self, idem):
        with self.store.lock:
            r = self.store.db.execute("SELECT ref,status FROM crm_cases WHERE idem=?", (idem,)).fetchone()
        return {"ref": r[0], "status": r[1]} if r else None

    def create_case(self, payload, idem, fault=None, attempt=1):
        """Create a case. Returns {'ref', 'duplicate'}. 'transient' fails the first attempt, 'hard' always fails."""
        if fault == "hard" or (fault == "transient" and attempt == 1):
            raise CRMError("CRM case API timeout" if fault == "transient" else "CRM case API unavailable")
        existing = self._find(idem)
        if existing:
            return {"ref": existing["ref"], "duplicate": True}
        with self.store.lock:
            n = self.store.db.execute("SELECT COUNT(*) FROM crm_cases").fetchone()[0]
            ref = f"CASE-{10001 + n}"
            self.store.db.execute(
                "INSERT INTO crm_cases(ref,idem,ts,customer_id,kind,priority,team,status,amount,expected_margin,"
                "payload,created_by,run_id) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (ref, idem, time.time(), payload["customer_id"], payload["kind"], payload["priority"],
                 payload["team"], "OPEN", payload.get("amount", 0.0), payload.get("expected_margin", 0.0),
                 json.dumps(payload, default=str), payload["created_by"], payload["run_id"]))
            self.store.db.commit()
        return {"ref": ref, "duplicate": False}

    def get_case(self, ref):
        with self.store.lock:
            r = self.store.db.execute(
                "SELECT ref,customer_id,kind,priority,team,status,amount,expected_margin,created_by,ts "
                "FROM crm_cases WHERE ref=?", (ref,)).fetchone()
        return dict(zip(["ref", "customer_id", "kind", "priority", "team", "status", "amount",
                         "expected_margin", "created_by", "ts"], r)) if r else None

    STATUSES = ("OPEN", "IN_PROGRESS", "RESOLVED", "ESCALATED")

    def set_status(self, ref, status, note="", by="Agent"):
        """Move a case through its life. Every change is an event row, so the history is never overwritten."""
        if status not in self.STATUSES:
            raise CRMError(f"Unknown case status {status}")
        with self.store.lock:
            if not self.store.db.execute("SELECT 1 FROM crm_cases WHERE ref=?", (ref,)).fetchone():
                raise CRMError(f"No case {ref}")
            self.store.db.execute("UPDATE crm_cases SET status=? WHERE ref=?", (status, ref))
            self.store.db.execute("INSERT INTO crm_case_events(ts,ref,status,note,by) VALUES(?,?,?,?,?)",
                                  (time.time(), ref, status, note, by))
            self.store.db.commit()

    def history(self, ref):
        with self.store.lock:
            rows = self.store.db.execute("SELECT ts,status,note,by FROM crm_case_events WHERE ref=? ORDER BY id",
                                         (ref,)).fetchall()
        return [dict(zip(["ts", "status", "note", "by"], r)) for r in rows]

    def get_payload(self, ref):
        with self.store.lock:
            r = self.store.db.execute("SELECT payload FROM crm_cases WHERE ref=?", (ref,)).fetchone()
        return json.loads(r[0]) if r else None

    def record_failure(self, run_id, customer_id, kind, error):
        with self.store.lock:
            self.store.db.execute("INSERT INTO crm_failures(ts,run_id,customer_id,kind,error) VALUES(?,?,?,?,?)",
                                  (time.time(), run_id, customer_id, kind, error))
            self.store.db.commit()

    def cases(self, limit=25):
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT ref,customer_id,kind,priority,team,status,amount,expected_margin,created_by,ts "
                "FROM crm_cases ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        return [dict(zip(["ref", "customer_id", "kind", "priority", "team", "status", "amount",
                          "expected_margin", "created_by", "ts"], r)) for r in rows]

    def totals(self):
        with self.store.lock:
            rows = self.store.db.execute(
                "SELECT kind,COUNT(*),COALESCE(SUM(amount),0),COALESCE(SUM(expected_margin),0) "
                "FROM crm_cases GROUP BY kind").fetchall()
            fails = self.store.db.execute("SELECT COUNT(*) FROM crm_failures").fetchone()[0]
        return {"by_kind": {r[0]: {"n": r[1], "cost": r[2], "expected_margin": r[3]} for r in rows},
                "failures": fails}
