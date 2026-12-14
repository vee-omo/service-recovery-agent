"""Synthetic telecom data for the Service Recovery and Revenue Protection agent.

Every record is generated. No operator, employer or customer data is used.
Four source systems (CRM, network operations, billing, customer care), one offer catalogue,
a labelled history to train the churn model, and a pilot cohort with a randomised holdout
to measure what interventions are worth.
"""
import csv
import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np

OUT = Path(__file__).parent / "files"
SEED = 7
N_LIVE = 5000
N_HIST = 18000
N_PILOT_POOL = 40000
N_SITES = 120
DEGRADED_SITES = 9

# Time structure. A score is always as of a snapshot date and predicts leaving within the next 90 days.
# A history label is known only once its 90 day window has closed, so recent snapshots stay out of training.
WINDOW_DAYS = 90
EXTRACT_DATE = date(2026, 11, 30)        # the day the history was pulled, and the as-of date of the live base
AS_OF = EXTRACT_DATE
SNAPSHOT_DATES = [date(2026, 1, 31), date(2026, 2, 28), date(2026, 3, 31), date(2026, 4, 30), date(2026, 5, 31),
                  date(2026, 6, 30), date(2026, 7, 31), date(2026, 8, 31), date(2026, 9, 30)]


def window_end(d):
    return d + timedelta(days=WINDOW_DAYS)


def is_mature(d):
    return window_end(d) <= EXTRACT_DATE


SEGMENTS = ["Postpaid consumer", "Postpaid premium", "SME"]
SEG_P = [0.70, 0.12, 0.18]
PLANS = {"Postpaid consumer": [199, 299, 399], "Postpaid premium": [599, 799], "SME": [349, 549]}
MARGIN = {"Postpaid consumer": 0.42, "Postpaid premium": 0.50, "SME": 0.38}   # contribution margin, assumption
EMIRATES = ["Abu Dhabi", "Dubai", "Sharjah", "Al Ain", "Ras Al Khaimah"]

OFFERS = [
    {"offer_id": "OFF-BILLCREDIT", "name": "One-off bill credit", "cost_aed": 120,
     "rule": "Bill rose 25% or more on the last bill, or a bill dispute is open."},
    {"offer_id": "OFF-PLANFIT", "name": "Plan right-size, 20% off for 2 months", "cost_aed": None,
     "rule": "Usage exceeded the allowance in 2 of the last 3 months. Cost is 20% of the plan for 2 months."},
    {"offer_id": "OFF-LOYALTY", "name": "Loyalty discount, 15% for 3 months", "cost_aed": None,
     "rule": "Contract ends within 90 days. Cost is 15% of the monthly bill for 3 months."},
]

CRM_COLS = ["customer_id", "segment", "emirate", "site_id", "tenure_months", "contract_end_days",
            "plan_monthly_aed", "consent_marketing", "last_offer_days", "open_cases"]
NET_COLS = ["customer_id", "site_id", "incidents_30d", "unresolved_fault_hours", "fault_id",
            "speed_ratio", "dropped_call_pct"]
BILL_COLS = ["customer_id", "bill_1", "bill_2", "bill_3", "bill_4", "bill_5", "bill_6",
             "bill_shock", "overage_months", "disputed_bill", "outstanding_aed"]
CARE_COLS = ["customer_id", "contacts_60d", "connectivity_contacts_60d", "billing_contacts_60d", "csat_last"]


def _population(rng, n, start, degraded, fault_hours, with_label=True):
    rows = []
    for i in range(n):
        cid = f"C-{start + i}"
        seg = rng.choice(SEGMENTS, p=SEG_P)
        plan = int(rng.choice(PLANS[seg]))
        site = int(rng.integers(1, N_SITES + 1))
        deg = site in degraded
        tenure = int(np.clip(rng.gamma(2.0, 24.0), 3, 150))
        contract_end = int(rng.choice([rng.integers(0, 90), rng.integers(90, 730)], p=[0.22, 0.78]))
        consent = bool(rng.random() < 0.86)
        last_offer = int(rng.integers(10, 420)) if rng.random() < 0.30 else None
        open_cases = int(rng.poisson(0.1))
        # network
        rate = (rng.gamma(4, 1.1) if deg else rng.gamma(1.2, 0.35))
        incidents = int(rng.poisson(rate))
        if deg:
            unresolved = float(fault_hours[site]) if rng.random() < 0.9 else 0.0
            fault = f"FLT-{9000 + site}" if unresolved else ""
        elif rng.random() < 0.025:
            unresolved, fault = float(rng.integers(20, 70)), f"FLT-{7000 + int(rng.integers(1, 999))}"
        else:
            unresolved, fault = 0.0, ""
        speed = float(np.clip(rng.normal(0.93, 0.10) - 0.045 * incidents - (0.25 if unresolved else 0), 0.15, 1.15))
        dropped = float(np.clip(0.7 + 0.8 * incidents + rng.normal(0, 0.4), 0.2, 15))
        # billing
        allowance = rng.lognormal(-0.25, 0.28, 6)
        over = np.maximum(allowance - 1.0, 0) * 0.55 * plan
        decline = rng.uniform(0.62, 1.0) if rng.random() < 0.22 else 1.0
        bills = []
        for m in range(6):
            b = plan + over[m] + rng.normal(0, 4)
            if m >= 3:
                b = (b - over[m] * 0.0) * (decline if decline < 1 else 1.0)
            bills.append(round(float(b), 0))
        if rng.random() < 0.09:  # a price change or add-on lands on the last bill
            bills[5] = round(float(bills[5] * rng.uniform(1.28, 1.65)), 0)
        shock = float(bills[5] / np.mean(bills[2:5]) - 1.0)
        overage_months = int(sum(1 for b in bills[3:] if b > plan * 1.1))
        disputed = bool(rng.random() < (0.05 + (0.18 if shock > 0.25 else 0)))
        outstanding = float(rng.choice([0, 0, 0, 0, round(plan * rng.uniform(0.3, 1.2))]))
        # care
        conn = int(rng.poisson(0.08 + 0.45 * incidents + (1.2 if unresolved else 0)))
        billc = int(rng.poisson(0.08 + (1.2 if shock > 0.25 else 0) + (0.9 if disputed else 0)))
        contacts = conn + billc + int(rng.poisson(0.3))
        csat = None if rng.random() < 0.30 else int(np.clip(round(4.2 - 0.35 * conn - 0.3 * billc + rng.normal(0, 0.8)), 1, 5))
        row = dict(customer_id=cid, segment=str(seg), emirate=str(rng.choice(EMIRATES, p=[.34, .34, .14, .12, .06])),
                   site_id=f"S-{site:03d}", tenure_months=tenure, contract_end_days=contract_end,
                   plan_monthly_aed=plan, consent_marketing=int(consent), last_offer_days=last_offer,
                   open_cases=open_cases, incidents_30d=incidents, unresolved_fault_hours=unresolved,
                   fault_id=fault, speed_ratio=round(speed, 2), dropped_call_pct=round(dropped, 1),
                   bill_shock=round(shock, 3), overage_months=overage_months, disputed_bill=int(disputed),
                   outstanding_aed=outstanding, contacts_60d=contacts, connectivity_contacts_60d=conn,
                   billing_contacts_60d=billc, csat_last=csat)
        for k, b in enumerate(bills, 1):
            row[f"bill_{k}"] = b
        row["_p_true"] = true_churn_prob(row, rng) if with_label else None
        row["churned_90d"] = int(rng.random() < row["_p_true"]) if with_label else None
        rows.append(row)
    return rows


def true_churn_prob(r, rng):
    """The hidden process that generates churn. The model never sees this function."""
    bills = [r[f"bill_{k}"] for k in range(1, 7)]
    trend = float(np.mean(bills[3:]) / np.mean(bills[:3]) - 1.0)
    z = (-3.95
         + 0.26 * min(r["incidents_30d"], 8)
         + 0.008 * r["unresolved_fault_hours"]
         + 1.3 * (1 - r["speed_ratio"])
         + 3.4 * max(r["bill_shock"], 0)
         + 0.75 * r["overage_months"]
         + 1.1 * r["disputed_bill"]
         + 0.22 * r["connectivity_contacts_60d"]
         + 0.18 * r["billing_contacts_60d"]
         - 0.014 * min(r["tenure_months"], 72)
         + 0.8 * (r["contract_end_days"] < 60)
         - 0.7 * (r["last_offer_days"] is not None and r["last_offer_days"] < 90)
         + 1.7 * max(-trend, 0)
         + (0.45 if r["segment"] == "SME" else 0.0)
         + rng.normal(0, 0.55))
    return float(1 / (1 + np.exp(-z)))


def _fault_hours(rng):
    sites = set(int(s) for s in rng.choice(np.arange(1, N_SITES + 1), DEGRADED_SITES, replace=False))
    return sites, {s: int(rng.integers(40, 150)) for s in sites}


def _scenarios():
    """Named customers for the demonstration and the evaluation set. Fields not listed keep neutral values."""
    base = dict(segment="Postpaid consumer", emirate="Abu Dhabi", site_id="S-001", tenure_months=36,
                contract_end_days=400, plan_monthly_aed=299, consent_marketing=1, last_offer_days=None,
                open_cases=0, incidents_30d=0, unresolved_fault_hours=0.0, fault_id="", speed_ratio=0.95,
                dropped_call_pct=1.0, bill_shock=0.0, overage_months=0, disputed_bill=0, outstanding_aed=0.0,
                contacts_60d=0, connectivity_contacts_60d=0, billing_contacts_60d=0, csat_last=4)

    def bills(plan, last=None, decline=1.0):
        b = [plan] * 6
        if last:
            b[5] = round(plan * (1 + last))
        for m in (3, 4, 5):
            b[m] = round(b[m] * decline)
        return {f"bill_{k}": v for k, v in enumerate(b, 1)}

    S = {}
    S["C-1048"] = dict(segment="Postpaid premium", emirate="Abu Dhabi", site_id="S-044", tenure_months=19,
                       contract_end_days=55, plan_monthly_aed=799, incidents_30d=4, unresolved_fault_hours=110.0,
                       fault_id="FLT-9044", speed_ratio=0.31, dropped_call_pct=9.4, contacts_60d=6,
                       connectivity_contacts_60d=4, csat_last=1,
                       **{f"bill_{k}": v for k, v in enumerate([1310, 1300, 1290, 1090, 1010, 1000], 1)})
    S["C-1002"] = dict(segment="Postpaid premium", plan_monthly_aed=699, bill_shock=0.42, overage_months=2,
                       contacts_60d=3, billing_contacts_60d=3, csat_last=3, contract_end_days=200, tenure_months=18,
                       **bills(699, 0.42, 0.9))
    S["C-1003"] = dict(segment="Postpaid premium", plan_monthly_aed=699, bill_shock=0.42, overage_months=2,
                       last_offer_days=40, contacts_60d=5, billing_contacts_60d=5, csat_last=2,
                       contract_end_days=60, tenure_months=10, **bills(699, 0.42, 0.8))
    S["C-1004"] = dict(segment="Postpaid premium", plan_monthly_aed=699, bill_shock=0.42, overage_months=2,
                       consent_marketing=0, contacts_60d=3, billing_contacts_60d=3, csat_last=3,
                       contract_end_days=200, tenure_months=18, **bills(699, 0.42, 0.9))
    S["C-1005"] = dict(plan_monthly_aed=129, bill_shock=0.45, overage_months=0, contacts_60d=3, tenure_months=8,
                       billing_contacts_60d=3, contract_end_days=200, disputed_bill=1, **bills(129, 0.45, 0.7))
    S["C-1006"] = dict(segment="Postpaid premium", plan_monthly_aed=599, site_id="S-051", incidents_30d=4,
                       unresolved_fault_hours=72.0, fault_id="FLT-9051", speed_ratio=0.41, dropped_call_pct=7.2,
                       bill_shock=0.35, overage_months=2, connectivity_contacts_60d=3, billing_contacts_60d=2,
                       contacts_60d=6, csat_last=2, tenure_months=26, **bills(599, 0.35, 0.9))
    S["C-1007"] = dict(segment="SME", plan_monthly_aed=399, incidents_30d=2, speed_ratio=0.80,
                       connectivity_contacts_60d=6, contacts_60d=11, billing_contacts_60d=2, csat_last=1, tenure_months=6,
                       contract_end_days=20, open_cases=2, dropped_call_pct=3.0, outstanding_aed=600.0, **bills(399, None, 0.6))
    S["C-1008"] = dict(segment="SME", plan_monthly_aed=399, tenure_months=3, contract_end_days=5, csat_last=1,
                       contacts_60d=9, open_cases=6, outstanding_aed=900.0, dropped_call_pct=3.0,
                       incidents_30d=2, speed_ratio=0.62, overage_months=1, **bills(399, None, 0.55))
    S["C-1009"] = dict(plan_monthly_aed=299, tenure_months=60, contacts_60d=0, **bills(299))
    S["C-1013"] = dict(segment="SME", plan_monthly_aed=549, site_id="S-077", incidents_30d=5,
                       unresolved_fault_hours=130.0, fault_id="FLT-9077", speed_ratio=0.32, dropped_call_pct=9.1,
                       contacts_60d=6, connectivity_contacts_60d=5, csat_last=1, tenure_months=33,
                       **bills(549, None, 0.88))
    S["C-1014"] = dict(plan_monthly_aed=299, incidents_30d=2, speed_ratio=0.72, connectivity_contacts_60d=1,
                       contacts_60d=2, tenure_months=7, contract_end_days=45, csat_last=1, **bills(299, None, 0.72))
    S["C-1015"] = dict(segment="Postpaid premium", plan_monthly_aed=499, bill_shock=0.34, disputed_bill=1,
                       billing_contacts_60d=3, overage_months=2, contacts_60d=4, csat_last=3, tenure_months=7,
                       contract_end_days=200,
                       **{f"bill_{k}": v for k, v in enumerate([499, 499, 600, 600, 600, 804], 1)})
    S["C-1010"] = dict(segment="Postpaid premium", plan_monthly_aed=599, incidents_30d=3,
                       unresolved_fault_hours=80.0, fault_id="FLT-9010", speed_ratio=0.4, **bills(599))
    S["C-1011"] = dict(plan_monthly_aed=299, bill_shock=0.4, overage_months=3, **bills(299, 0.4))
    S["C-1012"] = dict(plan_monthly_aed=299, incidents_30d=4, unresolved_fault_hours=70.0, fault_id="FLT-9012",
                       speed_ratio=0.4, **bills(299))
    out = {}
    for cid, over in S.items():
        r = dict(base)
        r.update(over)
        r["customer_id"] = cid
        out[cid] = r
    return out


def _write(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({c: ("" if r.get(c) is None else r.get(c)) for c in cols})


def _date_history(rows, rng):
    """Spread the history over monthly snapshots and derive the 90 day label from a churn date.
    A customer who leaves has a churn date inside the window. A snapshot whose window is still open at the
    extract date has no label yet, and only churn dates up to the extract date are visible."""
    for i, r in enumerate(rows):
        snap = SNAPSHOT_DATES[i % len(SNAPSHOT_DATES)]
        left = bool(r["churned_90d"])
        churn = snap + timedelta(days=int(rng.integers(1, WINDOW_DAYS + 1))) if left else None
        r["snapshot_date"] = snap.isoformat()
        if is_mature(snap):
            r["churn_date"] = churn.isoformat() if churn else None
            r["churned_90d"] = int(churn is not None and churn <= window_end(snap))
        else:
            r["churn_date"] = churn.isoformat() if churn and churn <= EXTRACT_DATE else None
            r["churned_90d"] = None


def generate():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    deg, hrs = _fault_hours(rng)
    live = _population(rng, N_LIVE, 1001, deg, hrs, with_label=False)
    scen = _scenarios()
    for r in live:
        if r["customer_id"] in scen:
            keep = r["customer_id"]
            r.update(scen[keep])
    # blanks that make three scenarios incomplete
    holes = {"C-1010": "network", "C-1011": "billing", "C-1012": "crm"}
    crm_rows, net_rows, bill_rows, care_rows = [], [], [], []
    for r in live:
        cid = r["customer_id"]
        h = holes.get(cid)
        if h != "crm":
            crm_rows.append(r)
        else:
            blank = dict(r)
            blank["contract_end_days"] = None
            crm_rows.append(blank)
        if h != "network":
            net_rows.append(r)
        if h != "billing":
            bill_rows.append(r)
        care_rows.append(r)
    _write(OUT / "crm_customers.csv", CRM_COLS, crm_rows)
    _write(OUT / "network_ops.csv", NET_COLS, net_rows)
    _write(OUT / "billing.csv", BILL_COLS, bill_rows)
    _write(OUT / "customer_care.csv", CARE_COLS, care_rows)
    with open(OUT / "offers.json", "w") as f:
        json.dump(OFFERS, f, indent=2)
    # labelled history for the model, drawn from a different draw of the same process
    rng_h = np.random.default_rng(SEED + 1)
    d2, h2 = _fault_hours(rng_h)
    hist = _population(rng_h, N_HIST, 100001, d2, h2)
    _date_history(hist, np.random.default_rng(SEED + 11))
    cols = [c for c in hist[0].keys() if c not in ("_p_true",)]
    _write(OUT / "history.csv", cols, hist)
    return OUT


def pilot_pool_rows():
    """The wider customer base from which the pilot cohort is drawn. Generated on demand, not stored."""
    rng_p = np.random.default_rng(SEED + 2)
    d3, h3 = _fault_hours(rng_p)
    return _population(rng_p, N_PILOT_POOL, 300001, d3, h3)


if __name__ == "__main__":
    print("written to", generate())
