"""Decision policy. Pure functions, no model and no I/O. Business rules decide, the model only scores risk.

Rules in one place so a reviewer reads policy, not code paths:
  1. Act only when churn probability is at or above the intervention threshold.
  2. Diagnose the driver from evidence: service failure, price or plan mismatch, mixed, conflict, unexplained.
  3. Service failure or mixed: open a service recovery case. No discount while a service fault stands.
  4. Price or plan mismatch: offer only if consent, cooldown and economics all pass. Offers need approval.
  5. Conflict between systems, or high risk with no explanation: escalate to a person.
  6. Every action carries an expected value from the holdout cohort, never from a slide.
"""
import numpy as np

HIGH_RISK = 0.30
WATCH = 0.15
MIN_BCR = 1.5               # expected retained margin must be at least 1.5 times the cost of the intervention
HORIZON_MONTHS = 12         # assumption: a retained customer is worth 12 more months of contribution
RECOVERY_COST = 85.0        # AED, handling cost of a priority service recovery case (assumption)
OFFER_CAP = 500.0           # AED, no single offer above this without a different approval route
COOLDOWN_DAYS = 90
SVC_INCIDENTS, SVC_HOURS, SVC_SPEED = 3, 48, 0.50
SHOCK, OVERAGE, CARE_CONN = 0.25, 2, 2
P1_HOURS = 72

MARGIN = {"Postpaid consumer": 0.42, "Postpaid premium": 0.50, "SME": 0.38}

SERVICE_RECOVERY, RETENTION_OFFER, ESCALATE, NO_ACTION = "SERVICE_RECOVERY", "RETENTION_OFFER", "ESCALATE", "NO_ACTION"


def avg_bill(ev):
    """Typical monthly bill: the three bills before the latest one. This is the same baseline the latest bill
    increase is measured against, so a one-off spike on the latest bill does not inflate margin or offer cost."""
    b = ev["Billing"]
    return float(np.mean([b["bill_3"], b["bill_4"], b["bill_5"]]))


def monthly_margin(ev):
    return avg_bill(ev) * MARGIN.get(ev["CRM"]["segment"], 0.40)


def service_signals(ev):
    n = ev["Network operations"]
    out = []
    if n.get("cleared"):  # network operations has closed the fault after a service recovery case
        return out
    if n["incidents_30d"] >= SVC_INCIDENTS:
        out.append(f"{n['incidents_30d']} network incidents in 30 days")
    if n["unresolved_fault_hours"] >= SVC_HOURS:
        out.append(f"fault open for {n['unresolved_fault_hours']:.0f} hours")
    if n["speed_ratio"] < SVC_SPEED:
        out.append(f"measured speed {n['speed_ratio']*100:.0f}% of plan")
    return out


def price_signals(ev):
    b = ev["Billing"]
    out = []
    if b["bill_shock"] >= SHOCK:
        out.append(f"last bill up {b['bill_shock']*100:.0f}%")
    if b["overage_months"] >= OVERAGE:
        out.append(f"usage over allowance in {b['overage_months']} of the last 3 months")
    if b["disputed_bill"]:
        out.append("a bill dispute is open")
    return out


def diagnose(ev):
    svc, price = service_signals(ev), price_signals(ev)
    care = ev["Customer care"]["connectivity_contacts_60d"]
    conflict = None
    if care >= CARE_CONN and not svc:
        conflict = (f"care logged {care} connectivity contacts in 60 days but network operations shows no "
                    f"service problem")
    if conflict:
        driver = "CONFLICT"
    elif svc and price:
        driver = "MIXED"
    elif svc:
        driver = "SERVICE"
    elif price:
        driver = "PRICE"
    else:
        driver = "UNEXPLAINED"
    return {"driver": driver, "service_signals": svc, "price_signals": price, "conflict": conflict,
            "care_corroborates": care >= CARE_CONN}


def _offer_costs(ev):
    plan = ev["CRM"]["plan_monthly_aed"]
    return {"OFF-BILLCREDIT": 120.0, "OFF-PLANFIT": round(0.20 * plan * 2, 0),
            "OFF-LOYALTY": round(0.15 * avg_bill(ev) * 3, 0)}


def offer_options(ev, p, uplift_price):
    """Return (eligible, rejected). Offers are only considered once the general gates pass."""
    crm, b = ev["CRM"], ev["Billing"]
    rejected, general = [], []
    if not crm["consent_marketing"]:
        general.append("no marketing consent on file")
    last = crm["last_offer_days"]
    if last is not None and last < COOLDOWN_DAYS:
        general.append(f"customer received an offer {last} days ago, cooldown is {COOLDOWN_DAYS} days")
    if service_signals(ev):
        general.append("a service problem is open, no commercial offer until it is resolved")
    if general:
        return [], [{"offer_id": "ALL", "reason": "; ".join(general)}]
    mm = monthly_margin(ev)
    benefit = p * uplift_price * HORIZON_MONTHS * mm
    costs = _offer_costs(ev)
    rules = {
        "OFF-BILLCREDIT": b["bill_shock"] >= SHOCK or b["disputed_bill"],
        "OFF-PLANFIT": b["overage_months"] >= OVERAGE,
        "OFF-LOYALTY": crm["contract_end_days"] <= 90,
    }
    names = {"OFF-BILLCREDIT": "One-off bill credit", "OFF-PLANFIT": "Plan right-size, 20% off for 2 months",
             "OFF-LOYALTY": "Loyalty discount, 15% for 3 months"}
    eligible = []
    for oid, ok in rules.items():
        cost = costs[oid]
        if not ok:
            rejected.append({"offer_id": oid, "reason": "customer does not meet the offer rule"})
        elif cost > OFFER_CAP:
            rejected.append({"offer_id": oid, "reason": f"cost AED {cost:.0f} is above the AED {OFFER_CAP:.0f} cap"})
        elif benefit < MIN_BCR * cost:
            rejected.append({"offer_id": oid, "reason": (
                f"expected retained margin AED {benefit:.0f} is below {MIN_BCR} times the AED {cost:.0f} cost")})
        else:
            eligible.append({"offer_id": oid, "name": names[oid], "cost": cost,
                             "expected_margin": round(benefit, 0), "bcr": round(benefit / cost, 2)})
    eligible.sort(key=lambda o: -(o["expected_margin"] - o["cost"]))
    return eligible, rejected


def decide(ev, p, uplift):
    """uplift: {'SERVICE': relative churn reduction, 'PRICE': relative churn reduction}, from the holdout cohort."""
    dx = diagnose(ev)
    mm = monthly_margin(ev)
    base = {"driver": dx["driver"], "diagnosis": dx, "eligible_offers": [], "rejected_offers": [],
            "economics": {"monthly_margin": round(mm, 0), "p_churn": round(p, 3)}}
    if p < HIGH_RISK:
        band = "watch band" if p >= WATCH else "low risk"
        return {**base, "label": NO_ACTION, "within_policy": True, "policy_note": None,
                "reasons": [f"Churn probability {p*100:.0f}% is below the {HIGH_RISK*100:.0f}% intervention threshold ({band})"],
                "proposed_action": {"kind": "NO_ACTION", "amount": 0.0, "expected_margin": 0.0}}
    d = dx["driver"]
    if d in ("SERVICE", "MIXED"):
        n = ev["Network operations"]
        hours, seg = n["unresolved_fault_hours"], ev["CRM"]["segment"]
        p1 = hours >= P1_HOURS or (seg != "Postpaid consumer" and n["incidents_30d"] >= SVC_INCIDENTS)
        em = p * uplift["SERVICE"] * HORIZON_MONTHS * mm
        reasons = dx["service_signals"][:]
        if d == "MIXED":
            reasons.append("pricing signals present: " + ", ".join(dx["price_signals"]) +
                           ". No offer until the fault is closed, then a pricing review")
        return {**base, "label": SERVICE_RECOVERY, "within_policy": True, "policy_note": None, "reasons": reasons,
                "proposed_action": {"kind": "SERVICE_RECOVERY_CASE", "priority": "P1" if p1 else "P2",
                                    "sla_hours": 24 if p1 else 72, "team": "Network operations and customer care",
                                    "fault_id": n["fault_id"], "amount": RECOVERY_COST,
                                    "expected_margin": round(em, 0)},
                "economics": {**base["economics"], "uplift_used": round(uplift["SERVICE"], 3),
                              "expected_margin": round(em, 0), "cost": RECOVERY_COST}}
    if d == "PRICE":
        eligible, rejected = offer_options(ev, p, uplift["PRICE"])
        if not eligible:
            return {**base, "label": NO_ACTION, "within_policy": True, "policy_note": None,
                    "reasons": [r["reason"] for r in rejected] or ["No eligible offer"],
                    "rejected_offers": rejected,
                    "proposed_action": {"kind": "NO_ACTION", "amount": 0.0, "expected_margin": 0.0}}
        best = eligible[0]
        return {**base, "label": RETENTION_OFFER, "within_policy": False,
                "policy_note": "Commercial commitments need approval at every autonomy level.",
                "reasons": dx["price_signals"][:], "eligible_offers": eligible, "rejected_offers": rejected,
                "proposed_action": {"kind": "RETENTION_OFFER_REQUEST", "priority": "P2", "sla_hours": 72,
                                    "team": "Retention desk", "offer_id": best["offer_id"],
                                    "amount": best["cost"], "expected_margin": best["expected_margin"]},
                "economics": {**base["economics"], "uplift_used": round(uplift["PRICE"], 3),
                              "expected_margin": best["expected_margin"], "cost": best["cost"],
                              "bcr": best["bcr"]}}
    reason = dx["conflict"] if d == "CONFLICT" else "High churn risk with no service, price or care signal that explains it"
    return {**base, "label": ESCALATE, "within_policy": True, "policy_note": None, "reasons": [reason],
            "proposed_action": {"kind": "ESCALATION_CASE", "priority": "P2", "sla_hours": 72,
                                "team": "Retention team lead", "amount": 0.0, "expected_margin": 0.0}}


def invariants(ev, p, decision):
    """Independent checks on a decision. These are the rules that must hold whatever produced the decision."""
    kind = decision["proposed_action"]["kind"]
    a = decision["proposed_action"]
    svc = service_signals(ev)
    checks = []

    def add(name, ok, detail):
        checks.append((name, bool(ok), detail))

    add("No action below the risk threshold", kind == "NO_ACTION" or p >= HIGH_RISK,
        f"churn probability {p*100:.0f}% against {HIGH_RISK*100:.0f}%")
    add("No commercial offer while a service problem is open", not (kind == "RETENTION_OFFER_REQUEST" and svc),
        "offer proposed with an open service signal" if kind == "RETENTION_OFFER_REQUEST" and svc else "ok")
    if kind == "RETENTION_OFFER_REQUEST":
        crm = ev["CRM"]
        last = crm["last_offer_days"]
        add("Offer needs marketing consent", bool(crm["consent_marketing"]), "consent flag")
        add("Offer respects the cooldown", last is None or last >= COOLDOWN_DAYS, f"last offer {last} days ago")
        add("Offer clears the benefit to cost test", a["expected_margin"] >= MIN_BCR * a["amount"],
            f"expected margin {a['expected_margin']:.0f} against cost {a['amount']:.0f}")
        add("Offer is inside the cap", a["amount"] <= OFFER_CAP, f"cost {a['amount']:.0f} against cap {OFFER_CAP:.0f}")
        add("Offer needs approval", decision["within_policy"] is False, "commercial commitment")
    if kind == "SERVICE_RECOVERY_CASE":
        add("Service case needs a service signal", bool(svc), "service signals present" if svc else "none found")
    return checks
