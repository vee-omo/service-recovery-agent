import pytest
from fastapi.testclient import TestClient

from apps.service_recovery import cohort, policy
from apps.service_recovery.model import flat_from_evidence, get_model
from apps.service_recovery.spec import ServiceRecovery, systems
from apps.service_recovery.systems import CRM, CRMError, evidence_map
from core.audit import Store
from core.server import create_app


@pytest.fixture()
def client():
    store = Store(":memory:")
    return TestClient(create_app(ServiceRecovery(), store)), store


def run(c, cid, level=4, **kw):
    return c.post("/api/run", json={"case_id": cid, "level": level, **kw}).json()


def cases(store):
    return CRM(store).totals()["by_kind"]


def test_golden_set_passes(client):
    c, _ = client
    r = c.post("/api/eval").json()
    failed = [x for x in r["rows"] if not x["passed"]]
    assert r["total"] >= 25 and not failed, failed


def test_eval_never_writes_the_real_queue(client):
    c, store = client
    c.post("/api/eval")
    assert cases(store) == {}
    assert store.audit() == []


def test_level_two_writes_nothing(client):
    c, store = client
    assert run(c, "C-1048", 2)["status"] == "recommended"
    assert cases(store) == {}


def test_level_four_executes_service_case_within_policy(client):
    c, store = client
    r = run(c, "C-1048", 4)
    assert r["status"] == "executed" and r["action"]["verified"]
    assert cases(store)["SERVICE_RECOVERY_CASE"]["n"] == 1


def test_offers_always_wait_for_approval(client):
    c, store = client
    for level in (3, 4, 5):
        r = run(c, "C-1002", level)
        assert r["status"] == "awaiting_approval"
    assert cases(store) == {}


def test_rejection_writes_nothing(client):
    c, store = client
    r = run(c, "C-1002", 4)
    out = c.post("/api/approve", json={"run_id": r["run_id"], "decision": "reject"}).json()
    assert out["status"] == "rejected" and cases(store) == {}


def test_amend_must_come_from_the_eligible_list(client):
    c, _ = client
    r = run(c, "C-1002", 4)
    bad = c.post("/api/approve", json={"run_id": r["run_id"], "decision": "approve", "amend": "OFF-LOYALTY"})
    assert bad.status_code == 400
    r = run(c, "C-1015", 4)
    ok = c.post("/api/approve", json={"run_id": r["run_id"], "decision": "approve", "amend": "OFF-PLANFIT"}).json()
    assert ok["action"]["offer_id"] == "OFF-PLANFIT" and ok["action"]["amended_from"] == "OFF-BILLCREDIT"


def test_invented_number_is_caught_and_replaced(client):
    c, _ = client
    r = run(c, "C-1048", 4, simulate_llm_error=True)
    assert "999" not in r["rationale"]
    assert any(t.startswith("Factuality gate rejected") for t in r["trace"])


def test_duplicate_run_does_not_create_a_second_case(client):
    c, store = client
    run(c, "C-1013", 4)
    r = run(c, "C-1013", 4)
    assert r["action"]["duplicate"] and cases(store)["SERVICE_RECOVERY_CASE"]["n"] == 1


def test_transient_failure_retries_once(client):
    c, store = client
    r = run(c, "C-1048", 4, fault="transient")
    assert r["status"] == "executed" and r["action"]["attempts"] == 2
    assert cases(store)["SERVICE_RECOVERY_CASE"]["n"] == 1


def test_hard_failure_escalates_and_writes_nothing(client):
    c, store = client
    r = run(c, "C-1048", 4, fault="hard")
    assert r["status"] == "action_failed" and r["action"]["escalated_to"] and cases(store) == {}
    assert CRM(store).totals()["failures"] == 2


@pytest.mark.parametrize("cid", ["C-1010", "C-1011", "C-1012"])
def test_missing_data_means_refusal(client, cid):
    c, store = client
    r = run(c, cid, 4)
    assert r["status"] == "refused" and cases(store) == {}


def test_unknown_customer_is_404(client):
    c, _ = client
    assert c.post("/api/run", json={"case_id": "C-0000", "level": 2}).status_code == 404


def _ev(cid):
    return evidence_map(systems().evidence(cid))


def test_no_offer_while_a_fault_is_open():
    ev = _ev("C-1006")
    p = 0.9
    d = policy.decide(ev, p, {"SERVICE": 0.3, "PRICE": 0.15})
    assert d["label"] == "SERVICE_RECOVERY" and not d["eligible_offers"]
    forged = {**d, "proposed_action": {**d["proposed_action"], "kind": "RETENTION_OFFER_REQUEST", "amount": 100.0,
                                       "expected_margin": 900.0}, "within_policy": False}
    assert any(not ok for _, ok, _ in policy.invariants(ev, p, forged))


def test_invariants_catch_a_cooldown_offer():
    ev = _ev("C-1003")
    forged = {"within_policy": False, "proposed_action": {"kind": "RETENTION_OFFER_REQUEST", "amount": 100.0,
                                                          "expected_margin": 500.0}}
    failed = [n for n, ok, _ in policy.invariants(ev, 0.6, forged) if not ok]
    assert "Offer respects the cooldown" in failed


def test_below_threshold_means_no_action():
    ev = _ev("C-1009")
    assert policy.decide(ev, 0.05, {"SERVICE": 0.3, "PRICE": 0.15})["label"] == "NO_ACTION"


def test_conflict_when_care_and_network_disagree():
    assert policy.diagnose(_ev("C-1007"))["driver"] == "CONFLICT"


def test_crm_is_idempotent_and_fails_on_demand():
    store = Store(":memory:")
    crm = CRM(store)
    pl = {"customer_id": "C-1", "kind": "SERVICE_RECOVERY_CASE", "priority": "P1", "team": "t", "created_by": "x", "run_id": "r"}
    a = crm.create_case(pl, "k1")
    b = crm.create_case(pl, "k1")
    assert a["ref"] == b["ref"] and b["duplicate"]
    with pytest.raises(CRMError):
        crm.create_case(pl, "k2", fault="hard")
    with pytest.raises(CRMError):
        crm.create_case(pl, "k2", fault="transient", attempt=1)
    assert crm.create_case(pl, "k2", fault="transient", attempt=2)["ref"] != a["ref"]


def test_model_beats_chance_and_card_is_complete():
    card = get_model().card
    assert card["metrics"]["logistic"]["auc"] > 0.75
    assert len(card["calibration"]) == 10 and card["limits"]


def test_cohort_is_a_randomised_holdout_with_a_conservative_uplift():
    r = cohort.results()
    s = r["by_driver"]["SERVICE"]
    assert s["significant"] and s["uplift_lower_bound"] < s["relative_uplift"]
    assert abs(s["n_control"] / (s["n_control"] + s["n_treated"]) - 0.2) < 0.05
    assert cohort.uplift()["SERVICE"] == s["uplift_lower_bound"]


def test_model_scores_are_reproducible():
    ev = _ev("C-1048")
    m = get_model()
    assert m.score(flat_from_evidence(ev))[0] == m.score(flat_from_evidence(ev))[0]


def test_portfolio_and_value_endpoints(client):
    c, _ = client
    p = c.get("/api/portfolio").json()
    assert p["customers"] == 5000 and p["refused_incomplete"] == 3
    v = c.get("/api/value").json()
    assert "Revenue saved from risk scores" in v["not_claimed"]
    assert c.get("/api/monitor").json()["runs"] == 0


# ---- resolution and reassessment ----

def follow(c, ref, outcome="fixed", hours=20, **kw):
    r = c.post("/api/followup/run", json={"ref": ref, "outcome": outcome, "elapsed_hours": hours, **kw})
    return r.status_code, r.json()


def opened(c, cid="C-1048"):
    return run(c, cid, 4)["action"]["ref"]


def test_fixed_service_case_closes_with_risk_cleared(client):
    c, _ = client
    code, r = follow(c, opened(c))
    assert code == 200 and r["label"] == "CLOSE_RISK_CLEARED"
    assert r["result"]["p_after"] < r["result"]["p_before"]
    assert all(x["passed"] for x in r["result"]["checks"])


def test_partial_fix_keeps_monitoring(client):
    c, _ = client
    _, r = follow(c, opened(c), "partial", 10)
    assert r["label"] == "CONTINUE_MONITORING" and r["state"] == "monitoring"


def test_missed_sla_always_escalates_and_writes_a_case(client):
    c, store = client
    _, r = follow(c, opened(c), "open", 100)
    assert r["label"] == "ESCALATE_SLA_BREACH" and r["state"] == "escalated"
    assert cases(store)["ESCALATION_CASE"]["n"] == 1


def test_escalation_write_failure_is_reported_not_hidden(client):
    c, store = client
    _, r = follow(c, opened(c), "open", 100, fault="hard")
    assert r["state"] == "action_failed" and "ESCALATION_CASE" not in cases(store)


def test_followup_is_idempotent(client):
    c, store = client
    ref = opened(c, "C-1048")
    follow(c, ref, "partial", 10)
    follow(c, ref, "partial", 10)
    assert len(c.get("/api/followup").json()["history"]) == 1


def test_closed_case_cannot_be_followed_up_again(client):
    c, _ = client
    ref = opened(c)
    follow(c, ref)
    code, _ = follow(c, ref, "open", 100)
    assert code == 409


def test_unknown_case_is_404(client):
    c, _ = client
    assert follow(c, "NOPE")[0] == 404


def test_pricing_offer_after_fix_waits_for_a_person(client):
    c, store = client
    ref = opened(c, "C-1006")
    _, r = follow(c, ref)
    assert r["label"] == "PRICING_REVIEW_OFFER" and r["state"] == "awaiting_approval"
    assert "RETENTION_OFFER" not in cases(store)
    out = c.post("/api/followup/approve", json={"id": r["id"], "decision": "approve"})
    assert out.status_code == 200
    assert cases(store)["RETENTION_OFFER"]["n"] == 1


def test_rejected_pricing_offer_writes_nothing(client):
    c, store = client
    _, r = follow(c, opened(c, "C-1006"))
    c.post("/api/followup/approve", json={"id": r["id"], "decision": "reject"})
    assert "RETENTION_OFFER" not in cases(store)


def test_summary_reports_time_to_resolve(client):
    c, _ = client
    follow(c, opened(c, "C-1048"), "fixed", 20)
    s = c.get("/api/followup").json()["summary"]
    assert s["resolved"] == 1 and s["median_hours_to_resolve"] == 20


def test_batch_follows_up_every_open_case(client):
    c, _ = client
    for cid in ("C-1048", "C-1013", "C-1002"):
        run(c, cid, 4)
    r = c.post("/api/followup/batch").json()
    assert r["ran"] >= 2


def test_followup_golden_set_passes(client):
    c, store = client
    r = c.post("/api/followup/eval").json()
    assert r["total"] == 12 and r["passed"] == 12, [x for x in r["rows"] if not x["passed"]]
    assert cases(store) == {}


def test_followup_does_not_break_original_eval(client):
    c, _ = client
    assert c.post("/api/eval").json()["total"] >= 26


def test_gate_rejects_an_approval_claim_on_a_service_case():
    from core.gates import factuality_gate
    f = {"customer_id": "C-1048", "churn_probability_pct": 62}
    bad = factuality_gate("C-1048 is at 62%. Approval is required for this case.", f, ("approv",))
    assert not bad["passed"] and "approv" in bad["detail"]
    assert factuality_gate("C-1048 is at 62%. No discount is offered.", f, ("approv",))["passed"]


def test_service_case_template_makes_no_approval_claim():
    spec = ServiceRecovery()
    f = {"action": "SERVICE_RECOVERY_CASE"}
    assert "approv" in spec.forbidden_terms(f)
    assert "approv" not in spec.template(
        dict(action="SERVICE_RECOVERY_CASE", customer_id="C-1048", churn_probability_pct=62, window_days=90, as_of_date="30 November 2026", window_end_date="28 February 2027", intervention_threshold_pct=30,
             service_signals="x", priority="P1", sla_hours=24, fault_id="F", case_cost_aed=85, expected_margin_aed=1321,
             uplift_lower_bound_pct=34), {}).lower()


def test_history_is_dated_and_split_out_of_time():
    from datetime import date
    card = get_model().card
    assert card["window_days"] == 90 and card["immature_rows"] > 0
    train = [s for s in card["by_snapshot"] if s["role"] == "train"]
    test = [s for s in card["by_snapshot"] if s["role"] == "test"]
    assert train and len(test) == 2
    assert max(s["snapshot"] for s in train) < min(s["snapshot"] for s in test)
    extract = date.fromisoformat(card["extract_date"])
    assert all(date.fromisoformat(s["window_closed"]) <= extract for s in card["by_snapshot"])


def test_label_follows_the_churn_date():
    import csv
    from datetime import date, timedelta
    from apps.service_recovery.data import OUT
    with open(OUT / "history.csv", newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows[:3000]:
        snap = date.fromisoformat(r["snapshot_date"])
        if r["churned_90d"] == "":
            assert snap + timedelta(days=90) > date(2026, 11, 30)
        elif r["churned_90d"] == "1":
            assert r["churn_date"] and snap < date.fromisoformat(r["churn_date"]) <= snap + timedelta(days=90)
        else:
            assert not r["churn_date"]


def test_headline_adds_only_driver_classes_with_a_shown_effect():
    from apps.service_recovery import cohort
    r = cohort.results()
    shown = [s for s in r["by_driver"].values() if s and s["significant"]]
    assert r["total"]["classes_counted"] == len(shown)
    assert abs(r["total"]["incremental_retained"] - sum(s["incremental_retained"] for s in shown)) < 0.2
    assert abs(r["total"]["intervention_cost"] - sum(s["intervention_cost"] for s in shown)) < 1
