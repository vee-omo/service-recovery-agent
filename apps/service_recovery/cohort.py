"""Randomised holdout pilot, simulated. Customers above the intervention threshold are split 80/20 into treated and
control. Control customers get no action. The agent never reads the true effects: it reads the measured uplift.
The true effects below belong to the simulator and are different for each driver, as they would be in a real pilot."""
import csv
from functools import lru_cache

import numpy as np

from apps.service_recovery import policy
from apps.service_recovery.data import OUT, SEED, pilot_pool_rows
from apps.service_recovery.model import get_model

TRUE_EFFECT = {"SERVICE": 0.35, "PRICE": 0.20, "UNEXPLAINED": 0.05, "CONFLICT": 0.0}
Z80 = 1.2816  # two sided 80 percent interval
FILE = OUT / "pilot_cohort.csv"
COLS = ["customer_id", "driver_class", "arm", "p_model", "churned_90d", "monthly_margin", "intervention_cost"]


def _cohort_rows():
    rows = pilot_pool_rows()
    model = get_model()
    p = model.score_rows(rows)
    rng = np.random.default_rng(SEED + 3)
    out = []
    for r, pm in zip(rows, p):
        if pm < policy.HIGH_RISK:
            continue
        ev = {s: r for s in ("CRM", "Network operations", "Billing", "Customer care")}
        dx = policy.diagnose(ev)["driver"]
        cls = "SERVICE" if dx in ("SERVICE", "MIXED") else dx
        arm = "treated" if rng.random() < 0.8 else "control"
        pt = r["_p_true"] * (1 - TRUE_EFFECT[cls]) if arm == "treated" else r["_p_true"]
        churned = int(rng.random() < pt)
        mm = policy.monthly_margin(ev)
        if arm == "control":
            cost = 0.0
        elif cls == "SERVICE":
            cost = policy.RECOVERY_COST
        elif cls == "PRICE":
            costs = policy._offer_costs(ev)
            cost = min(costs.values())
        else:
            cost = 0.0
        out.append({"customer_id": r["customer_id"], "driver_class": cls, "arm": arm, "p_model": round(float(pm), 4),
                    "churned_90d": churned, "monthly_margin": round(mm, 1), "intervention_cost": round(cost, 1)})
    return out


def _load():
    if not FILE.exists():
        rows = _cohort_rows()
        with open(FILE, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=COLS)
            w.writeheader()
            w.writerows(rows)
    with open(FILE, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["churned_90d"] = int(r["churned_90d"])
        r["monthly_margin"] = float(r["monthly_margin"])
        r["intervention_cost"] = float(r["intervention_cost"])
        r["p_model"] = float(r["p_model"])
    return rows


def _stats(rows):
    t = [r for r in rows if r["arm"] == "treated"]
    c = [r for r in rows if r["arm"] == "control"]
    nt, nc = len(t), len(c)
    if nt == 0 or nc == 0:
        return None
    pt = sum(r["churned_90d"] for r in t) / nt
    pc = sum(r["churned_90d"] for r in c) / nc
    se = float(np.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc))
    diff = pc - pt
    lo = diff - Z80 * se
    rel = diff / pc if pc > 0 else 0.0
    rel_lb = max(lo / pc, 0.0) if pc > 0 else 0.0
    margin = float(np.mean([r["monthly_margin"] for r in t])) * policy.HORIZON_MONTHS
    retained = diff * nt
    inc_margin = retained * margin
    cost = sum(r["intervention_cost"] for r in t)
    return {"n_treated": nt, "n_control": nc, "churn_treated": round(pt, 4), "churn_control": round(pc, 4),
            "abs_reduction": round(diff, 4), "ci80_low": round(lo, 4), "ci80_high": round(diff + Z80 * se, 4),
            "relative_uplift": round(rel, 3), "uplift_lower_bound": round(rel_lb, 3),
            "incremental_retained": round(retained, 1), "incremental_margin": round(inc_margin, 0),
            "intervention_cost": round(cost, 0), "net_value": round(inc_margin - cost, 0),
            "cost_per_retained": round(cost / retained, 0) if retained > 0 else None,
            "significant": bool(lo > 0)}


@lru_cache(maxsize=1)
def results():
    rows = _load()
    by = {}
    for cls in ("SERVICE", "PRICE", "UNEXPLAINED", "CONFLICT"):
        by[cls] = _stats([r for r in rows if r["driver_class"] == cls])
    # The headline adds up only the driver classes where the pilot shows an effect. A class with no shown
    # effect adds nothing, so no money is claimed for it.
    shown = [s for s in by.values() if s and s["significant"]]
    retained = sum(s["incremental_retained"] for s in shown)
    margin = sum(s["incremental_margin"] for s in shown)
    cost = sum(s["intervention_cost"] for s in shown)
    total = {"classes_counted": len(shown), "incremental_retained": round(retained, 1),
             "incremental_margin": round(margin, 0), "intervention_cost": round(cost, 0),
             "net_value": round(margin - cost, 0), "cost_per_retained": round(cost / retained, 0) if retained > 0 else None}
    return {"by_driver": by, "total": total, "cohort_size": len(rows),
            "method": ("Randomised holdout, 80 percent treated and 20 percent control, drawn from customers whose "
                       "model score is at or above the intervention threshold. Churn is counted as leaving within 90 days after the "
                       "intervention date, so a real pilot reads out 90 days after the last customer is treated. "
                       "Simulated pilot on synthetic data."),
            "formula": ("Net value = incremental retained customers x 12 months of contribution margin "
                        "minus intervention cost. Retained customers come from the control group comparison, "
                        "not from risk scores. The headline totals add only the driver classes with an effect shown.")}


def uplift():
    """Lower bound of the 80 percent interval on relative churn reduction, used in every expected value."""
    r = results()["by_driver"]
    return {"SERVICE": (r["SERVICE"] or {}).get("uplift_lower_bound", 0.0),
            "PRICE": (r["PRICE"] or {}).get("uplift_lower_bound", 0.0)}
