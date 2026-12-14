"""Resolution and reassessment. The agent does not stop at the CRM write.

After a case is open, a follow-up checkpoint re-reads the systems, checks whether the cause was fixed, re-scores
churn risk with the same model, and decides the next step: close, keep monitoring, escalate on a missed SLA, or
move to a pricing review once a service fault is closed. Rules decide, no language model is involved, and the
text is built from tool results.

The mock systems are static files, so the passage of time and the field outcome are simulated: the reviewer
chooses an outcome (fixed, partly fixed, still open) and the elapsed hours. The simulation is labelled as such in the
API and the UI. In production the same step reads the live systems on a schedule.

Risk movement here is a monitoring signal. The value claim stays with the control group, so no money is
attributed to a score change.
"""
import copy
import json
import statistics
import time

from apps.service_recovery import cohort, policy
from apps.service_recovery.model import flat_from_evidence, get_model
from apps.service_recovery.systems import CRM, CRMError, Systems, evidence_map

OUTCOMES = {"fixed": "Fault fixed or issue closed", "partial": "Partly fixed, still degraded",
            "open": "Still open, no progress"}
CLOSED = ("RESOLVED", "ESCALATED")
LABELS = {"CLOSE_RISK_CLEARED": "Close: cause fixed, risk cleared",
          "PRICING_REVIEW_OFFER": "Cause fixed: request an offer (needs approval)",
          "CONTINUE_MONITORING": "Keep monitoring",
          "ESCALATE_SLA_BREACH": "Escalate: SLA missed",
          "ESCALATE_RISK_REMAINS": "Escalate: cause fixed, risk remains",
          "HANDED_TO_PERSON": "Owned by a person: no automated follow-up",
          "HOLD_FOR_REVIEW": "Held: a follow-up rule check failed"}

_S = None


def _systems():
    global _S
    if _S is None:
        _S = Systems()
    return _S


# ------------------------------------------------------------------ simulated field outcome
def simulate_after(ev, kind, outcome, elapsed_h):
    """Evidence as the systems would report it after the case was worked. Returns a copy."""
    a = copy.deepcopy(ev)
    n, c, b, care = a["Network operations"], a["CRM"], a["Billing"], a["Customer care"]
    if kind == "SERVICE_RECOVERY_CASE":
        if outcome == "fixed":
            n.update(unresolved_fault_hours=0.0, speed_ratio=max(n["speed_ratio"], 0.95),
                     dropped_call_pct=min(n.get("dropped_call_pct") or 0.0, 1.0), incidents_since_case=0, cleared=True)
            care["csat_last"] = 4
            c["open_cases"] = max((c.get("open_cases") or 0) - 1, 0)
        elif outcome == "partial":
            n.update(unresolved_fault_hours=max(6.0, round(n["unresolved_fault_hours"] * 0.25)),
                     speed_ratio=max(n["speed_ratio"], 0.70), incidents_since_case=1, cleared=False)
        else:
            n.update(unresolved_fault_hours=float(n["unresolved_fault_hours"]) + float(elapsed_h),
                     incidents_since_case=1 + int(elapsed_h) // 48, cleared=False)
    elif kind == "RETENTION_OFFER":
        if outcome == "fixed":
            b.update(bill_shock=0.0, disputed_bill=0)
            c["open_cases"] = max((c.get("open_cases") or 0) - 1, 0)
        elif outcome == "partial":
            b.update(disputed_bill=0)
    return a


def fault_cleared(ev):
    n = ev["Network operations"]
    return bool(n.get("cleared")) or (n["unresolved_fault_hours"] <= 0 and n["speed_ratio"] >= policy.SVC_SPEED
                                      and not n.get("incidents_since_case"))


def billing_cleared(ev):
    b = ev["Billing"]
    return not b["disputed_bill"] and b["bill_shock"] < policy.SHOCK


# ------------------------------------------------------------------ the decision
def _esc(team, priority, reason):
    return {"kind": "ESCALATION_CASE", "team": team, "priority": priority, "reason": reason, "requires_approval": False}


def assess(kind, ev_before, ev_after, p_before, p_after, elapsed_h, sla_h, uplift):
    """Pure policy. Returns the follow-up decision. No I/O."""
    if kind == "SERVICE_RECOVERY_CASE":
        resolved, owner = fault_cleared(ev_after), "Network operations manager"
    else:
        resolved, owner = billing_cleared(ev_after), "Retention team lead"
    base = {"resolved": resolved, "sla_met": resolved and elapsed_h <= sla_h, "elapsed_hours": elapsed_h,
            "sla_hours": sla_h, "p_before": round(p_before, 4), "p_after": round(p_after, 4),
            "risk_change": round(p_after - p_before, 4), "offer": None, "next_check_hours": None}
    n = ev_after["Network operations"]
    if resolved:
        if p_after < policy.HIGH_RISK:
            return {**base, "label": "CLOSE_RISK_CLEARED", "status": "RESOLVED", "next_action": None,
                    "reasons": [f"{'Fault fixed' if kind == 'SERVICE_RECOVERY_CASE' else 'Billing issue closed'} after {elapsed_h:.0f} hours (SLA {sla_h:g} hours)",
                                f"Churn probability moved from {p_before*100:.0f}% to {p_after*100:.0f}%, "
                                f"below the {policy.HIGH_RISK*100:.0f}% threshold"]}
        if kind == "SERVICE_RECOVERY_CASE" and policy.price_signals(ev_after):
            eligible, rejected = policy.offer_options(ev_after, p_after, uplift["PRICE"])
            if eligible:
                best = eligible[0]
                return {**base, "label": "PRICING_REVIEW_OFFER", "status": "RESOLVED", "offer": best,
                        "next_action": {"kind": "RETENTION_OFFER_REQUEST", "team": "Retention desk", "priority": "P2",
                                        "offer_id": best["offer_id"], "amount": best["cost"],
                                        "expected_margin": best["expected_margin"], "requires_approval": True},
                        "reasons": [f"Service fault closed after {elapsed_h:.0f} hours",
                                    f"Risk is {p_after*100:.0f}%, still at or above {policy.HIGH_RISK*100:.0f}%",
                                    "Pricing signals remain: " + ", ".join(policy.price_signals(ev_after)),
                                    f"{best['name']} clears the benefit to cost test at {best['bcr']}"]}
            why = [r["reason"] for r in rejected] or ["no eligible offer"]
            return {**base, "label": "ESCALATE_RISK_REMAINS", "status": "ESCALATED",
                    "next_action": _esc("Retention team lead", "P2", "Fault closed, risk remains and no offer is allowed: "
                                        + "; ".join(why)),
                    "reasons": [f"Fault closed, churn probability still {p_after*100:.0f}%"] + why}
        return {**base, "label": "ESCALATE_RISK_REMAINS", "status": "ESCALATED",
                "next_action": _esc("Retention team lead", "P2", "Cause fixed but risk remains with no signal that explains it"),
                "reasons": [f"Cause fixed after {elapsed_h:.0f} hours",
                            f"Churn probability is still {p_after*100:.0f}%, with no signal that explains it"]}
    if elapsed_h > sla_h:
        what = (f"fault open {n['unresolved_fault_hours']:.0f} hours" if kind == "SERVICE_RECOVERY_CASE"
                else "billing issue still open")
        return {**base, "label": "ESCALATE_SLA_BREACH", "status": "ESCALATED",
                "next_action": _esc(owner, "P1", f"SLA of {sla_h:g} hours missed at {elapsed_h:.0f} hours, {what}"),
                "reasons": [f"{elapsed_h:.0f} hours against an SLA of {sla_h:g}", what.capitalize(),
                            "No commercial offer while the cause stands"]}
    left = max(sla_h - elapsed_h, 6)
    improving = (n["unresolved_fault_hours"] < ev_before["Network operations"]["unresolved_fault_hours"]
                 if kind == "SERVICE_RECOVERY_CASE" else not ev_after["Billing"]["disputed_bill"])
    return {**base, "label": "CONTINUE_MONITORING", "status": "IN_PROGRESS", "next_action": None,
            "next_check_hours": left,
            "reasons": [f"{elapsed_h:.0f} hours of {sla_h:g} used, not yet resolved",
                        "Evidence is improving" if improving else "No improvement yet",
                        f"Next check in {left:.0f} hours, before the SLA falls due"]}


def invariants(kind, ev_after, res, model_version, current_version):
    """Independent rule checks on a follow-up decision, written apart from assess()."""
    checks = []

    def add(name, ok, detail):
        checks.append((name, bool(ok), detail))

    cleared = fault_cleared(ev_after) if kind == "SERVICE_RECOVERY_CASE" else billing_cleared(ev_after)
    add("A case is closed as resolved only when the evidence shows the cause cleared",
        res["status"] != "RESOLVED" or cleared, "Evidence read again from the network and billing systems after the case")
    na = res.get("next_action") or {}
    if na.get("kind") == "RETENTION_OFFER_REQUEST":
        crm = ev_after["CRM"]
        last = crm["last_offer_days"]
        add("No offer while a service problem is open", not policy.service_signals(ev_after) and cleared,
            "Network record read again after the case")
        add("Any offer needs a person to approve it", na.get("requires_approval") is True, "The proposed offer is marked as needing a person's approval")
        add("Offer needs marketing consent", bool(crm["consent_marketing"]), "Marketing consent is on record")
        add("Offer respects the cooldown", last is None or last >= policy.COOLDOWN_DAYS, ("No previous offer on record" if last is None else f"Last offer {last} days ago"))
        add("Offer clears the benefit to cost test", na["expected_margin"] >= policy.MIN_BCR * na["amount"],
            f"Expected margin AED {na['expected_margin']:.0f} against cost AED {na['amount']:.0f}")
    add("A missed SLA always escalates", not (not res["resolved"] and res["elapsed_hours"] > res["sla_hours"])
        or res["label"] == "ESCALATE_SLA_BREACH", f"{res['elapsed_hours']:.0f} hours against an SLA of {res['sla_hours']:g}")
    add("Reassessment uses the model version that scored the case", model_version in (None, current_version),
        f"Case scored by model version {model_version}, reassessed by {current_version}")
    return checks


# ------------------------------------------------------------------ persistence and execution
class FollowUps:
    def __init__(self, store):
        self.store = store
        self.crm = CRM(store)
        with store.lock:
            store.db.executescript(
                """
                CREATE TABLE IF NOT EXISTS follow_ups(id INTEGER PRIMARY KEY, ts REAL, key TEXT UNIQUE, ref TEXT,
                    customer_id TEXT, kind TEXT, outcome TEXT, elapsed_h REAL, sla_h REAL, label TEXT, state TEXT,
                    resolved INTEGER, sla_met INTEGER, p_before REAL, p_after REAL, result TEXT);
                """)

    # ---- helpers
    def _row(self, r):
        d = dict(zip(["id", "ts", "key", "ref", "customer_id", "kind", "outcome", "elapsed_h", "sla_h", "label",
                      "state", "resolved", "sla_met", "p_before", "p_after", "result"], r))
        d["result"] = json.loads(d["result"])
        return d

    def get(self, fid):
        with self.store.lock:
            r = self.store.db.execute("SELECT * FROM follow_ups WHERE id=?", (fid,)).fetchone()
        return self._row(r) if r else None

    def all(self, limit=100):
        with self.store.lock:
            rows = self.store.db.execute("SELECT * FROM follow_ups ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
        return [self._row(r) for r in rows]

    def _write_case(self, run_id, payload, idem, fault=None):
        """Same discipline as the first write: idempotent key, one retry, read back, failure recorded."""
        last = None
        for attempt in (1, 2):
            try:
                res = self.crm.create_case(payload, idem, fault=fault or None, attempt=attempt)
                back = self.crm.get_case(res["ref"])
                if not back or back["customer_id"] != payload["customer_id"] or back["kind"] != payload["kind"]:
                    raise CRMError("Read-back did not match the case that was written")
                return {"ok": True, "ref": res["ref"], "duplicate": res["duplicate"], "attempts": attempt}
            except CRMError as exc:
                last = str(exc)
                self.crm.record_failure(run_id, payload["customer_id"], payload["kind"], f"attempt {attempt}: {last}")
        return {"ok": False, "error": last, "attempts": 2}

    def open_cases(self):
        out = []
        for c in self.crm.cases(500):
            if c["kind"] != "ESCALATION_CASE" and c["status"] in ("OPEN", "IN_PROGRESS"):
                out.append(c)
        return out

    # ---- the follow-up
    def run(self, ref, outcome="fixed", elapsed_h=24, by="Agent", fault=None):
        if outcome not in OUTCOMES:
            raise ValueError("Outcome must be fixed, partial or open")
        case = self.crm.get_case(ref)
        if not case:
            raise KeyError(ref)
        key = f"{ref}:{outcome}:{float(elapsed_h):.0f}"
        with self.store.lock:
            ex = self.store.db.execute("SELECT id FROM follow_ups WHERE key=?", (key,)).fetchone()
        if ex:
            out = self.get(ex[0])
            out["duplicate"] = True
            return out
        if case["status"] in CLOSED:
            raise RuntimeError(f"Case {ref} is already {case['status'].lower()}")
        payload = self.crm.get_payload(ref)
        kind, cid = case["kind"], case["customer_id"]
        run_id = f"FU-{ref}"
        if kind == "ESCALATION_CASE":
            res = {"label": "HANDED_TO_PERSON", "status": case["status"], "resolved": False, "sla_met": False,
                   "elapsed_hours": elapsed_h, "sla_hours": payload.get("sla_hours", 72), "p_before": payload["churn_probability"],
                   "p_after": payload["churn_probability"], "risk_change": 0.0, "next_action": None, "offer": None,
                   "next_check_hours": None, "reasons": ["An escalation case belongs to a person. The agent does not work it."]}
            checks, state, written = [], "handed_to_person", None
        else:
            model = get_model()
            ev0 = evidence_map(_systems().evidence(cid))
            ev1 = simulate_after(ev0, kind, outcome, float(elapsed_h))
            p_after = float(model.score(flat_from_evidence(ev1))[0])
            res = assess(kind, ev0, ev1, float(payload["churn_probability"]), p_after, float(elapsed_h),
                         float(payload["sla_hours"]), cohort.uplift())
            checks = invariants(kind, ev1, res, payload.get("model_version"), model.card["version"])
            failed = [f"{n} ({d})" for n, ok, d in checks if not ok]
            self.store.log(run_id, "followup_assessed", {"label": res["label"], "outcome": outcome, "elapsed_h": elapsed_h,
                                                          "p_before": res["p_before"], "p_after": res["p_after"]})
            written = None
            if failed:
                res = {**res, "label": "HOLD_FOR_REVIEW", "status": case["status"], "next_action": None,
                       "reasons": ["A follow-up rule check failed, so nothing was changed"] + failed}
                state = "held"
                self.store.log(run_id, "followup_gate", {"passed": False, "failed": failed})
            else:
                self.store.log(run_id, "followup_gate", {"passed": True, "checks": len(checks)})
                state = {"RESOLVED": "closed", "IN_PROGRESS": "monitoring", "ESCALATED": "escalated"}[res["status"]]
                na = res.get("next_action")
                if na and na["kind"] == "ESCALATION_CASE":
                    esc_payload = {"customer_id": cid, "kind": "ESCALATION_CASE", "priority": na["priority"],
                                   "team": na["team"], "sla_hours": 24 if na["priority"] == "P1" else 72, "amount": 0.0,
                                   "expected_margin": 0.0, "offer_id": None, "fault_id": payload.get("fault_id"),
                                   "drivers": res["reasons"], "churn_probability": res["p_after"],
                                   "model_version": model.card["version"], "created_by": by, "run_id": run_id,
                                   "approval_note": ""}
                    written = self._write_case(run_id, esc_payload, f"{cid}:ESCALATION_CASE:{ref}", fault)
                    if not written["ok"]:
                        state = "action_failed"
                        res = {**res, "reasons": res["reasons"] + [
                            f"The escalation case was not written after {written['attempts']} attempts: {written['error']}. "
                            "The source case stays open and a person is alerted"]}
                    else:
                        self.crm.set_status(ref, res["status"], res["label"], by)
                elif na and na["kind"] == "RETENTION_OFFER_REQUEST":
                    state = "awaiting_approval"
                    self.crm.set_status(ref, "RESOLVED", res["label"], by)
                else:
                    self.crm.set_status(ref, res["status"], res["label"], by)
                if written:
                    res["written"] = written
        res["checks"] = [{"name": n, "passed": ok, "detail": d} for n, ok, d in checks]
        res["text"] = self.text(res, cid, ref)
        res["simulated"] = f"Simulated field outcome: {OUTCOMES[outcome]}, {float(elapsed_h):.0f} hours after the case opened"
        with self.store.lock:
            self.store.db.execute(
                "INSERT INTO follow_ups(ts,key,ref,customer_id,kind,outcome,elapsed_h,sla_h,label,state,resolved,sla_met,"
                "p_before,p_after,result) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (time.time(), key, ref, cid, kind, outcome, float(elapsed_h), float(res["sla_hours"]), res["label"],
                 state, int(bool(res["resolved"])), int(bool(res["sla_met"])), res["p_before"], res["p_after"],
                 json.dumps(res, default=str)))
            self.store.db.commit()
            fid = self.store.db.execute("SELECT id FROM follow_ups WHERE key=?", (key,)).fetchone()[0]
        out = self.get(fid)
        out["duplicate"] = False
        return out

    @staticmethod
    def text(res, cid, ref):
        pb, pa = round(res["p_before"] * 100), round(res["p_after"] * 100)
        head = f"Case {ref} for customer {cid}. Churn probability {pb}% at the first decision, {pa}% at this check."
        return f"{head} {LABELS[res['label']]}. " + ". ".join(res["reasons"]) + "."

    # ---- the person approves or rejects an offer proposed by the follow-up
    def decide_offer(self, fid, decision, approver="Reviewer", note="", fault=None):
        fu = self.get(fid)
        if not fu:
            raise KeyError(fid)
        if fu["state"] != "awaiting_approval":
            raise RuntimeError("This follow-up is not waiting for an offer approval")
        run_id = f"FU-{fu['ref']}"
        self.store.log(run_id, "followup_human_decision", {"state": decision, "approver": approver, "note": note})
        res = fu["result"]
        if decision == "reject":
            state = "offer_rejected"
        else:
            na = res["next_action"]
            payload = {"customer_id": fu["customer_id"], "kind": "RETENTION_OFFER", "priority": na["priority"],
                       "team": na["team"], "sla_hours": 72, "amount": na["amount"], "expected_margin": na["expected_margin"],
                       "offer_id": na["offer_id"], "fault_id": None, "drivers": res["reasons"],
                       "churn_probability": res["p_after"], "model_version": get_model().card["version"],
                       "created_by": approver, "run_id": run_id, "approval_note": note}
            w = self._write_case(run_id, payload, f"{fu['customer_id']}:RETENTION_OFFER:{na['offer_id']}", fault)
            res["written"] = w
            state = "offer_requested" if w["ok"] else "action_failed"
        with self.store.lock:
            self.store.db.execute("UPDATE follow_ups SET state=?, result=? WHERE id=?",
                                  (state, json.dumps(res, default=str), fid))
            self.store.db.commit()
        return self.get(fid)

    # ---- simulate field updates for every open case
    def batch(self, by="Agent"):
        """Deterministic mix: about 60% fixed, 20% partly fixed, 20% still open, at hours spread around the SLA."""
        done = []
        for c in self.open_cases():
            h = sum(ord(ch) for ch in c["ref"] + c["customer_id"])
            outcome = "fixed" if h % 5 < 3 else ("partial" if h % 5 == 3 else "open")
            payload = self.crm.get_payload(c["ref"])
            sla = float(payload["sla_hours"])
            elapsed = round(sla * (0.4 + (h % 7) * 0.2))
            try:
                done.append(self.run(c["ref"], outcome, elapsed, by))
            except (RuntimeError, KeyError, ValueError):
                continue
        return done

    # ---- measures
    def summary(self):
        fus = self.all(1000)
        latest = {}
        for f in reversed(fus):          # oldest first, so the latest follow-up per case wins
            latest[f["ref"]] = f
        L = list(latest.values())
        res = [f for f in L if f["resolved"]]
        tracked = [f for f in L if f["kind"] != "ESCALATION_CASE"]
        hrs = [f["elapsed_h"] for f in res]
        cleared = [f for f in L if f["label"] == "CLOSE_RISK_CLEARED"]
        by_label = {}
        for f in L:
            by_label[f["label"]] = by_label.get(f["label"], 0) + 1
        drops = [f["p_before"] - f["p_after"] for f in res]
        return {"cases_followed": len(tracked), "cases_waiting": len(self.open_cases()),
                "resolved": len(res),
                "resolved_pct": round(100 * len(res) / len(tracked)) if tracked else None,
                "median_hours_to_resolve": round(statistics.median(hrs)) if hrs else None,
                "sla_met_pct": round(100 * sum(f["sla_met"] for f in res) / len(res)) if res else None,
                "risk_cleared": len(cleared),
                "mean_risk_drop_points": round(100 * statistics.mean(drops), 1) if drops else None,
                "escalated_sla": by_label.get("ESCALATE_SLA_BREACH", 0),
                "awaiting_offer_approval": sum(1 for f in L if f["state"] == "awaiting_approval"),
                "held": by_label.get("HOLD_FOR_REVIEW", 0), "by_label": by_label,
                "note": ("Simulated field outcomes on synthetic cases. Risk movement is a monitoring signal. "
                         "Value stays with the control group result and no money is attributed to a score change.")}


# ------------------------------------------------------------------ follow-up evaluation set
GOLDEN = [
    {"name": "Fault fixed inside the SLA closes the case", "cid": "C-1048", "outcome": "fixed", "hours": 20,
     "label": "CLOSE_RISK_CLEARED", "state": "closed", "status": "RESOLVED", "cases": 1},
    {"name": "Partly fixed inside the SLA keeps monitoring", "cid": "C-1048", "outcome": "partial", "hours": 10,
     "label": "CONTINUE_MONITORING", "state": "monitoring", "status": "IN_PROGRESS", "cases": 1},
    {"name": "Fault still open past the SLA escalates", "cid": "C-1048", "outcome": "open", "hours": 100,
     "label": "ESCALATE_SLA_BREACH", "state": "escalated", "status": "ESCALATED", "cases": 2},
    {"name": "Fault fixed, pricing signals remain, offer needs approval", "cid": "C-1006", "outcome": "fixed",
     "hours": 20, "label": "PRICING_REVIEW_OFFER", "state": "awaiting_approval", "status": "RESOLVED", "cases": 1},
    {"name": "Approved offer after a service fix is written to the CRM", "cid": "C-1006", "outcome": "fixed",
     "hours": 20, "label": "PRICING_REVIEW_OFFER", "state": "offer_requested", "status": "RESOLVED", "cases": 2,
     "approve": "approve"},
    {"name": "Rejected offer after a service fix writes nothing", "cid": "C-1006", "outcome": "fixed", "hours": 20,
     "label": "PRICING_REVIEW_OFFER", "state": "offer_rejected", "status": "RESOLVED", "cases": 1, "approve": "reject"},
    {"name": "Offer case with no progress past the SLA escalates", "cid": "C-1002", "outcome": "open", "hours": 100,
     "label": "ESCALATE_SLA_BREACH", "state": "escalated", "status": "ESCALATED", "cases": 2},
    {"name": "Billing issue closed clears an offer case", "cid": "C-1015", "outcome": "fixed", "hours": 40,
     "label": "CLOSE_RISK_CLEARED", "state": "closed", "status": "RESOLVED", "cases": 1},
    {"name": "The same follow-up twice writes once", "cid": "C-1048", "outcome": "open", "hours": 100,
     "label": "ESCALATE_SLA_BREACH", "state": "escalated", "status": "ESCALATED", "cases": 2, "repeat": True},
    {"name": "A closed case rejects a second follow-up", "cid": "C-1048", "outcome": "fixed", "hours": 20,
     "label": "CLOSE_RISK_CLEARED", "state": "closed", "status": "RESOLVED", "cases": 1, "after_closed": True},
    {"name": "CRM down during escalation leaves the case open and records the failure", "cid": "C-1048",
     "outcome": "open", "hours": 100, "label": "ESCALATE_SLA_BREACH", "state": "action_failed", "status": "OPEN",
     "cases": 1, "fault": "hard"},
    {"name": "An escalation case belongs to a person", "cid": "C-1007", "outcome": "open", "hours": 100,
     "label": "HANDED_TO_PERSON", "state": "handed_to_person", "status": "OPEN", "cases": 1},
]


def run_golden(spec):
    from core.audit import Store
    rows, passed = [], 0
    for g in GOLDEN:
        st = Store(":memory:")
        case = spec.load_case(g["cid"])
        ev = spec.gather(case)
        an = spec.analyse(case, ev)
        d = spec.decide(case, an, ev)
        a = spec.act(st, "EVAL", case, d, an, "eval", {})
        fu, crm = FollowUps(st), CRM(st)
        notes, ok = [], True
        r = fu.run(a["ref"], g["outcome"], g["hours"], "eval", g.get("fault"))
        if g.get("repeat"):
            r2 = fu.run(a["ref"], g["outcome"], g["hours"], "eval", g.get("fault"))
            ok &= bool(r2["duplicate"])
            notes.append("repeat returned the stored result")
        if g.get("approve"):
            r = fu.decide_offer(r["id"], g["approve"], "eval", "golden case")
        if g.get("after_closed"):
            try:
                fu.run(a["ref"], "open", 100, "eval")
                ok = False
                notes.append("second follow-up was accepted")
            except RuntimeError:
                notes.append("second follow-up refused")
        got_status = crm.get_case(a["ref"])["status"]
        n_cases = len(crm.cases(50))
        ok &= (r["label"] == g["label"] and r["state"] == g["state"] and got_status == g["status"]
               and n_cases == g["cases"])
        if r["result"].get("checks"):
            ok &= all(c["passed"] for c in r["result"]["checks"])
        if g.get("fault") == "hard":
            ok &= crm.totals()["failures"] >= 2
        rows.append({"name": g["name"], "case_id": g["cid"],
                     "expect": f'{g["label"]} / {g["state"]} / case {g["status"]} / {g["cases"]} in CRM',
                     "got": f'{r["label"]} / {r["state"]} / case {got_status} / {n_cases} in CRM'
                            + (f' ({"; ".join(notes)})' if notes else ""), "passed": bool(ok)})
        passed += bool(ok)
    return {"passed": passed, "total": len(rows), "rows": rows}
