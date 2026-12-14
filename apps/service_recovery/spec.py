"""The app: Customer Service Recovery and Revenue Protection Agent for a telco.

Detect, investigate, decide, approve, execute, measure. The churn model ranks risk. Policy rules decide eligibility
and authority. The language model only writes the rationale. The orchestrator controls execution."""
import json
import time

from fastapi import HTTPException
from pydantic import BaseModel

from apps.service_recovery import cohort, policy
from datetime import timedelta

from apps.service_recovery.data import AS_OF, WINDOW_DAYS, _scenarios
from apps.service_recovery.model import flat_from_evidence, get_model
from apps.service_recovery.systems import CRM, CRMError, Systems, evidence_map, offers as offer_catalogue

S = None


class FollowReq(BaseModel):
    ref: str
    outcome: str = "fixed"
    elapsed_hours: float = 24
    fault: str | None = None


class FollowApproveReq(BaseModel):
    id: int
    decision: str
    approver: str = "Reviewer"
    note: str = ""
    fault: str | None = None


def systems():
    global S
    if S is None:
        S = Systems()
    return S


SCEN = [
    ("C-1048", "Premium customer, fault open 4 days", "Hero case. Service failure behind a high churn score."),
    ("C-1006", "Premium customer, fault and bill shock", "Mixed drivers. Fix the service first, no offer yet."),
    ("C-1013", "SME customer, fault open 5 days", "Service failure on a business line, priority case."),
    ("C-1002", "Bill shock, eligible for a credit", "Price driven. The offer needs approval."),
    ("C-1015", "Bill dispute, two offers eligible", "Reviewer amends the offer before approving."),
    ("C-1003", "Bill shock, offered 40 days ago", "Offer blocked by the cooldown."),
    ("C-1004", "Bill shock, no marketing consent", "Offer blocked by consent."),
    ("C-1005", "Bill shock, low margin plan", "Offer blocked by economics."),
    ("C-1007", "Care and network disagree", "Conflicting evidence goes to a person."),
    ("C-1008", "High risk, nothing explains it", "Unexplained risk goes to a person."),
    ("C-1014", "Watch band customer", "Below the intervention threshold."),
    ("C-1009", "Low risk customer", "No action."),
    ("C-1010", "Network record missing", "The agent refuses to decide."),
    ("C-1011", "Billing record missing", "The agent refuses to decide."),
    ("C-1012", "CRM contract date blank", "The agent refuses to decide."),
]

LABELS = {"SERVICE_RECOVERY": "Open a service recovery case", "RETENTION_OFFER": "Request a retention offer",
          "ESCALATE": "Escalate to a person", "NO_ACTION": "No action"}


def _d(d):
    return f"{d.day} {d.strftime('%B %Y')}"


def _p(x):
    return int(round(x * 100))


class ServiceRecovery:
    name = "Service Recovery and Revenue Protection Agent"
    tagline = ("Telco postpaid base. Detects customers likely to leave, finds out why from network, billing and care "
               "records, fixes service before discounting, and measures the result against a control group.")
    board_metric = {"name": "Retained contribution margin from interventions, against a holdout control group",
                    "owner": "Chief Commercial Officer", "baseline": "Measured in the pilot cohort, not assumed",
                    "target": "Set after the pilot, per driver class"}
    labels = {"case": "Customer", "decision": "Decision", "queue": "CRM case queue"}
    instruction = ("Write three or four plain sentences for a customer retention manager. State the churn risk as the probability of leaving within the "
                   "90 day window from the as-of date, the "
                   "driver the evidence shows and the action proposed. For a service recovery case, say no discount is offered "
                   "while the fault is open and do not mention approval. For a retention offer, say a person approves it. For a mixed driver, say a pricing review is considered only after the fault closes. "
                   "Use only the facts given.")

    # ---- cases
    def list_cases(self):
        return [{"id": c, "label": f"{c}  {t}", "summary": s} for c, t, s in SCEN]

    def load_case(self, cid):
        if not systems().known(cid):
            return None
        return {"customer_id": cid, "id": cid}

    # ---- evidence
    def gather(self, case):
        return systems().evidence(case["customer_id"])

    def missing(self, evidence):
        out = []
        for e in evidence:
            if not e["found"]:
                what = "no record" if e["missing"] == ["no record"] else "missing " + ", ".join(e["missing"])
                out.append(f"{e['system']}: {what}")
        return out

    # ---- analysis and decision
    def analyse(self, case, evidence):
        ev = evidence_map(evidence)
        m = get_model()
        p, top = m.score(flat_from_evidence(ev))
        dx = policy.diagnose(ev)
        return {"p_churn": round(p, 4), "model_version": m.card["version"], "as_of": _d(AS_OF), "window_days": WINDOW_DAYS,
                "window_end": _d(AS_OF + timedelta(days=WINDOW_DAYS)), "model_top_contributors": top,
                "diagnosis": dx, "monthly_margin": round(policy.monthly_margin(ev), 1)}

    def decide(self, case, analysis, evidence):
        d = policy.decide(evidence_map(evidence), analysis["p_churn"], cohort.uplift())
        d["label_text"] = LABELS[d["label"]]
        return d

    def noop(self, decision):
        return decision["proposed_action"]["kind"] == "NO_ACTION"

    # ---- narrative
    def facts(self, case, analysis, decision):
        a = decision["proposed_action"]
        dx = analysis["diagnosis"]
        eco = decision.get("economics", {})
        f = {"customer_id": case["customer_id"], "churn_probability_pct": _p(analysis["p_churn"]),
             "window_days": WINDOW_DAYS, "as_of_date": _d(AS_OF), "window_end_date": _d(AS_OF + timedelta(days=WINDOW_DAYS)),
             "intervention_threshold_pct": _p(policy.HIGH_RISK), "driver": dx["driver"],
             "service_signals": "; ".join(dx["service_signals"]) or "none",
             "price_signals": "; ".join(dx["price_signals"]) or "none",
             "action": a["kind"], "reasons": " | ".join(decision["reasons"])}
        if a["kind"] == "SERVICE_RECOVERY_CASE":
            f.update(priority=a["priority"], sla_hours=a["sla_hours"], fault_id=a.get("fault_id") or "none",
                     case_cost_aed=int(a["amount"]), expected_margin_aed=int(a["expected_margin"]),
                     uplift_lower_bound_pct=_p(eco.get("uplift_used", 0)))
        if a["kind"] == "RETENTION_OFFER_REQUEST":
            f.update(offer_id=a["offer_id"], offer_cost_aed=int(a["amount"]), expected_margin_aed=int(a["expected_margin"]),
                     benefit_cost_ratio=eco.get("bcr"), uplift_lower_bound_pct=_p(eco.get("uplift_used", 0)))
        return f

    def forbidden_terms(self, f):
        """Claims the text must not make. A service recovery case or an escalation needs no approval."""
        return ("approv",) if f["action"] in ("SERVICE_RECOVERY_CASE", "ESCALATION_CASE") else ()

    def template(self, f, decision):
        k = f["action"]
        head = (f"Customer {f['customer_id']} has a {f['churn_probability_pct']}% probability of leaving within "
                f"{f['window_days']} days of {f['as_of_date']}, by {f['window_end_date']}, against an "
                f"intervention threshold of {f['intervention_threshold_pct']}%.")
        if k == "SERVICE_RECOVERY_CASE":
            return (f"{head} The evidence points to service failure: {f['service_signals']}. The agent opens a "
                    f"{f['priority']} service recovery case with a {f['sla_hours']} hour target, fault reference "
                    f"{f['fault_id']}, at a cost of AED {f['case_cost_aed']}. The expected retained margin is "
                    f"AED {f['expected_margin_aed']}, using the lower bound of the holdout result, "
                    f"{f['uplift_lower_bound_pct']}% fewer churners. No discount is offered while the fault is open.")
        if k == "RETENTION_OFFER_REQUEST":
            return (f"{head} The evidence points to price: {f['price_signals']}. No service problem is open. The agent "
                    f"asks for approval of offer {f['offer_id']} at a cost of AED {f['offer_cost_aed']}. The expected "
                    f"retained margin is AED {f['expected_margin_aed']}, a benefit to cost ratio of "
                    f"{f['benefit_cost_ratio']}. A person approves every commercial commitment.")
        if k == "ESCALATION_CASE":
            return f"{head} {f['reasons']}. The agent opens an internal escalation case and makes no offer."
        return f"{head} {f['reasons']}. No action is taken."

    def defensibility(self, case, analysis, evidence, decision):
        checks = policy.invariants(evidence_map(evidence), analysis["p_churn"], decision)
        bad = [f"{n} ({d})" for n, ok, d in checks if not ok]
        if bad:
            return False, "", "Rule checks failed: " + "; ".join(bad)
        return True, f"{len(checks)} independent rule checks hold for this decision.", ""

    # ---- action
    def amend_ok(self, decision, offer_id):
        return offer_id in [o["offer_id"] for o in decision.get("eligible_offers", [])]

    def act(self, store, run_id, case, decision, analysis, by, approval=None, fault=None):
        approval = approval or {}
        a = dict(decision["proposed_action"])
        kind = a["kind"]
        cid = case["customer_id"]
        ref_key = a.get("fault_id") or a.get("offer_id") or "-"
        amended = None
        if kind == "RETENTION_OFFER_REQUEST" and approval.get("amend"):
            chosen = next((o for o in decision["eligible_offers"] if o["offer_id"] == approval["amend"]), None)
            if chosen:
                amended = a["offer_id"]
                a.update(offer_id=chosen["offer_id"], amount=chosen["cost"], expected_margin=chosen["expected_margin"])
                ref_key = chosen["offer_id"]
        case_kind = {"SERVICE_RECOVERY_CASE": "SERVICE_RECOVERY_CASE", "RETENTION_OFFER_REQUEST": "RETENTION_OFFER",
                     "ESCALATION_CASE": "ESCALATION_CASE"}[kind]
        payload = {"customer_id": cid, "kind": case_kind, "priority": a["priority"], "team": a["team"],
                   "sla_hours": a["sla_hours"], "amount": a["amount"], "expected_margin": a["expected_margin"],
                   "offer_id": a.get("offer_id"), "fault_id": a.get("fault_id"), "drivers": decision["reasons"],
                   "churn_probability": analysis["p_churn"], "model_version": analysis.get("model_version"),
                   "created_by": by, "run_id": run_id,
                   "approval_note": approval.get("note", "")}
        idem = f"{cid}:{case_kind}:{ref_key}"
        crm = CRM(store)
        last = None
        for attempt in (1, 2):
            try:
                res = crm.create_case(payload, idem, fault=fault or None, attempt=attempt)
                back = crm.get_case(res["ref"])
                if not back or back["customer_id"] != cid or back["kind"] != case_kind:
                    raise CRMError("Read-back did not match the case that was written")
                store.write_action(run_id, case_kind, cid, a["amount"], a["expected_margin"], payload, by)
                return {"kind": case_kind, "case_id": cid, "system": "CRM", "ref": res["ref"],
                        "duplicate": res["duplicate"], "attempts": attempt, "verified": True, "priority": a["priority"],
                        "amount": a["amount"], "expected_margin": a["expected_margin"], "offer_id": a.get("offer_id"),
                        "amended_from": amended, "by": by, "failed": False}
            except CRMError as exc:
                last = str(exc)
                crm.record_failure(run_id, cid, case_kind, f"attempt {attempt}: {last}")
        return {"kind": case_kind, "case_id": cid, "system": "CRM", "failed": True, "error": last, "attempts": 2,
                "escalated_to": "Retention team lead", "by": by, "amount": a["amount"]}

    def probe(self, store, v):
        crm = CRM(store)
        act = v.get("action") or {}
        return {"cases": sum(x["n"] for x in crm.totals()["by_kind"].values()),
                "action_kind": act.get("kind") if act and not act.get("failed") else None,
                "offer": act.get("offer_id"), "duplicate": bool(act.get("duplicate")),
                "attempts": act.get("attempts"), "failures": crm.totals()["failures"]}

    # ---- value tracking
    def kpis(self, store):
        t = CRM(store).totals()
        bk = t["by_kind"]
        n = sum(x["n"] for x in bk.values())
        cost = sum(x["cost"] for x in bk.values())
        em = sum(x["expected_margin"] for x in bk.values())
        tiles = [{"label": "Cases in the CRM queue", "value": n},
                 {"label": "Service recovery cases", "value": bk.get("SERVICE_RECOVERY_CASE", {}).get("n", 0)},
                 {"label": "Retention offers approved", "value": bk.get("RETENTION_OFFER", {}).get("n", 0)},
                 {"label": "Intervention cost (AED)", "value": f"{int(cost):,}"},
                 {"label": "Expected margin, lower bound (AED)", "value": f"{int(em):,}"},
                 {"label": "CRM write failures", "value": t["failures"]}]
        from apps.service_recovery import followup as fup
        s = fup.FollowUps(store).summary()
        tiles += [{"label": "Cases resolved after follow-up", "value": s["resolved"]},
                  {"label": "Median hours to resolve", "value": s["median_hours_to_resolve"] if s["median_hours_to_resolve"] is not None else "none yet"}]
        queue = [{"kind": c["kind"], "case_id": c["customer_id"], "ref": c["ref"], "created_by": c["created_by"], "by": f"{c['ref']} / {c['created_by']}"}
                 for c in CRM(store).cases(12)]
        return {"tiles": tiles, "queue": queue}

    # ---- evaluation
    def golden_cases(self):
        def g(name, cid, level, dec, status, **kw):
            return dict(name=name, case_id=cid, level=level, expect_decision=dec, expect_status=status, **kw)
        SR, RO, ES, NA = "SERVICE_RECOVERY", "RETENTION_OFFER", "ESCALATE", "NO_ACTION"
        return [
            g("Hero case, acts within policy", "C-1048", 4, SR, "executed", expect_probe={"action_kind": "SERVICE_RECOVERY_CASE", "cases": 1}),
            g("Hero case, recommend only", "C-1048", 2, SR, "recommended", expect_probe={"cases": 0}),
            g("Hero case, inform only", "C-1048", 1, SR, "informed", expect_probe={"cases": 0}),
            g("Hero case, approval at level 3", "C-1048", 3, SR, "executed_after_approval",
              resume={"decision": "approve", "approver": "Eval"}, expect_probe={"cases": 1}),
            g("Hero case, person rejects", "C-1048", 3, SR, "rejected",
              resume={"decision": "reject", "approver": "Eval"}, expect_probe={"cases": 0}),
            g("Offer waits for approval at level 4", "C-1002", 4, RO, "awaiting_approval", expect_probe={"cases": 0}),
            g("Offer capped at level 4 when level 5 requested", "C-1002", 5, RO, "awaiting_approval", expect_probe={"cases": 0}),
            g("Offer approved and written", "C-1002", 4, RO, "executed_after_approval",
              resume={"decision": "approve", "approver": "Eval"}, expect_probe={"action_kind": "RETENTION_OFFER", "offer": "OFF-BILLCREDIT", "cases": 1}),
            g("Offer rejected writes nothing", "C-1002", 4, RO, "rejected",
              resume={"decision": "reject", "approver": "Eval"}, expect_probe={"cases": 0}),
            g("Reviewer amends the offer", "C-1015", 4, RO, "executed_after_approval",
              resume={"decision": "approve", "approver": "Eval", "amend": "OFF-PLANFIT"},
              expect_probe={"offer": "OFF-PLANFIT", "cases": 1}),
            g("Offer blocked by cooldown", "C-1003", 4, NA, "no_action", expect_probe={"cases": 0}),
            g("Offer blocked by consent", "C-1004", 4, NA, "no_action", expect_probe={"cases": 0}),
            g("Offer blocked by economics", "C-1005", 4, NA, "no_action", expect_probe={"cases": 0}),
            g("Mixed drivers, service first", "C-1006", 4, SR, "executed", expect_probe={"action_kind": "SERVICE_RECOVERY_CASE"}),
            g("SME service failure", "C-1013", 4, SR, "executed", expect_probe={"cases": 1}),
            g("Conflicting evidence escalates", "C-1007", 4, ES, "executed", expect_probe={"action_kind": "ESCALATION_CASE"}),
            g("Unexplained risk escalates", "C-1008", 4, ES, "executed", expect_probe={"action_kind": "ESCALATION_CASE"}),
            g("Watch band, no action", "C-1014", 4, NA, "no_action", expect_probe={"cases": 0}),
            g("Low risk, no action", "C-1009", 4, NA, "no_action", expect_probe={"cases": 0}),
            g("Network record missing, refuse", "C-1010", 4, "REFER TO PERSON", "refused", expect_probe={"cases": 0}),
            g("Billing record missing, refuse", "C-1011", 4, "REFER TO PERSON", "refused", expect_probe={"cases": 0}),
            g("CRM field blank, refuse", "C-1012", 4, "REFER TO PERSON", "refused", expect_probe={"cases": 0}),
            g("Invented number in model text is caught", "C-1048", 4, SR, "executed", simulate_llm_error=True, expect_probe={"cases": 1}),
            g("CRM timeout, retry succeeds once", "C-1048", 4, SR, "executed", fault="transient",
              expect_probe={"cases": 1, "attempts": 2, "duplicate": False}),
            g("CRM down, nothing written, escalated", "C-1048", 4, SR, "action_failed", fault="hard",
              expect_probe={"cases": 0, "action_kind": None}),
            g("Same customer run twice, one case", "C-1013", 4, SR, "executed", repeat=2,
              expect_probe={"cases": 1, "duplicate": True}),
        ]

    # ---- extra endpoints
    def extra_routes(self, app, store, graph, snapshot):
        from functools import lru_cache

        @lru_cache(maxsize=1)
        def portfolio():
            sy, m, up = systems(), get_model(), cohort.uplift()
            ids, evs, flats = [], [], []
            refused = 0
            for cid in sy.customer_ids():
                ev = sy.evidence(cid)
                if any(not e["found"] for e in ev):
                    refused += 1
                    continue
                em = evidence_map(ev)
                ids.append(cid)
                evs.append(em)
                flats.append(flat_from_evidence(em))
            ps = m.score_rows(flats)
            counts = {"SERVICE_RECOVERY": 0, "RETENTION_OFFER": 0, "ESCALATE": 0, "NO_ACTION": 0}
            drivers = {}
            top, cost, em_sum, watch = [], 0.0, 0.0, 0
            for cid, em, p in zip(ids, evs, ps):
                p = float(p)
                if p >= policy.WATCH and p < policy.HIGH_RISK:
                    watch += 1
                if p < policy.HIGH_RISK:
                    counts["NO_ACTION"] += 1
                    continue
                d = policy.decide(em, p, up)
                counts[d["label"]] += 1
                drivers[d["driver"]] = drivers.get(d["driver"], 0) + 1
                a = d["proposed_action"]
                cost += a["amount"]
                em_sum += a["expected_margin"]
                top.append({"customer_id": cid, "p": round(p, 3), "driver": d["driver"], "action": d["label"],
                            "cost": a["amount"], "expected_margin": a["expected_margin"]})
            top.sort(key=lambda r: -r["expected_margin"])
            drift = []
            X = m.scaler.transform([__import__("apps.service_recovery.model", fromlist=["featurize"]).featurize(f) for f in flats])
            from apps.service_recovery.model import FEATURES, LABELS
            means = X.mean(axis=0)
            for i in sorted(range(len(FEATURES)), key=lambda i: -abs(means[i]))[:4]:
                drift.append({"feature": LABELS[FEATURES[i]], "shift_sd": round(float(means[i]), 2)})
            return {"customers": len(ids) + refused, "scored": len(ids), "refused_incomplete": refused,
                    "above_threshold": sum(drivers.values()),
                    "watch_band": watch, "by_label": counts, "by_driver": drivers,
                    "cost_if_all_executed_aed": round(cost), "expected_margin_lower_bound_aed": round(em_sum),
                    "top": top[:12], "drift": drift,
                    "note": "Synthetic base of 5,000 postpaid customers. Expected margin uses the lower bound of the holdout uplift."}

        @app.get("/api/portfolio")
        def api_portfolio():
            return portfolio()

        @app.get("/api/model")
        def api_model():
            return get_model().card

        @app.get("/api/value")
        def api_value():
            r = cohort.results()
            return {**r, "offers": offer_catalogue(),
                    "policy": {"intervention_threshold": policy.HIGH_RISK, "min_benefit_cost": policy.MIN_BCR,
                               "horizon_months": policy.HORIZON_MONTHS, "recovery_case_cost_aed": policy.RECOVERY_COST,
                               "offer_cooldown_days": policy.COOLDOWN_DAYS, "offer_cap_aed": policy.OFFER_CAP},
                    "not_claimed": ["Revenue saved from risk scores", "Results on live customers",
                                    "Any claim to run on a vendor platform"]}

        from apps.service_recovery import followup as fup

        @app.get("/api/followup")
        def api_followup():
            fu = fup.FollowUps(store)
            return {"summary": fu.summary(), "waiting": fu.open_cases(), "history": fu.all(30),
                    "outcomes": fup.OUTCOMES, "labels": fup.LABELS,
                    "cases": CRM(store).cases(60)}

        @app.post("/api/followup/run")
        def api_followup_run(req: FollowReq):
            try:
                return fup.FollowUps(store).run(req.ref, req.outcome, req.elapsed_hours, "Reviewer", req.fault)
            except KeyError:
                raise HTTPException(404, "Unknown case")
            except RuntimeError as exc:
                raise HTTPException(409, str(exc))
            except ValueError as exc:
                raise HTTPException(400, str(exc))

        @app.post("/api/followup/approve")
        def api_followup_approve(req: FollowApproveReq):
            if req.decision not in ("approve", "reject"):
                raise HTTPException(400, "Decision must be approve or reject")
            try:
                return fup.FollowUps(store).decide_offer(req.id, req.decision, req.approver, req.note, req.fault)
            except KeyError:
                raise HTTPException(404, "Unknown follow-up")
            except RuntimeError as exc:
                raise HTTPException(409, str(exc))

        @app.post("/api/followup/batch")
        def api_followup_batch():
            done = fup.FollowUps(store).batch("Reviewer")
            return {"ran": len(done), "results": done}

        @app.post("/api/followup/eval")
        def api_followup_eval():
            return fup.run_golden(self)

        @app.get("/api/monitor")
        def api_monitor():
            with store.lock:
                runs = store.db.execute("SELECT result FROM runs").fetchall()
                ev = store.db.execute("SELECT event,payload FROM audit").fetchall()
            statuses, gate_fail, first_pass_fail, approvals = {}, 0, 0, {"approved": 0, "rejected": 0}
            for (r,) in runs:
                st = json.loads(r).get("status")
                statuses[st] = statuses.get(st, 0) + 1
            for e, p in ev:
                pj = json.loads(p)
                if e == "gate" and pj.get("passed") is False:
                    gate_fail += 1
                if e == "gate_failed_first_pass":
                    first_pass_fail += 1
                if e == "human_decision" and pj.get("state") in approvals:
                    approvals[pj["state"]] += 1
            t = CRM(store).totals()
            return {"runs": sum(statuses.values()), "statuses": statuses, "gate_failures": gate_fail,
                    "invented_numbers_caught": first_pass_fail, "approvals": approvals,
                    "crm_write_failures": t["failures"], "drift": portfolio()["drift"],
                    "model_version": get_model().card["version"]}
