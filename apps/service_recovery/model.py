"""Churn risk model. Logistic regression is the production model (every score has contributions a reviewer can read).
A gradient boosting model is trained on the same out-of-time split as a challenger and reported, not used."""
import hashlib
import json
from datetime import date
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler

from apps.service_recovery.data import (AS_OF, EXTRACT_DATE, OUT, SNAPSHOT_DATES, WINDOW_DAYS, generate, is_mature,
                                        window_end)

FEATURES = ["tenure_months", "contract_end_days", "plan_monthly_aed", "open_cases", "recent_offer", "incidents_30d",
            "unresolved_fault_hours", "speed_ratio", "dropped_call_pct", "bill_shock", "overage_months",
            "disputed_bill", "outstanding_aed", "connectivity_contacts_60d", "billing_contacts_60d", "contacts_60d",
            "csat_low", "bill_trend", "is_sme", "is_premium"]
LABELS = {"tenure_months": "tenure", "contract_end_days": "days to contract end", "plan_monthly_aed": "plan price",
          "open_cases": "open cases", "recent_offer": "recent offer", "incidents_30d": "network incidents",
          "unresolved_fault_hours": "hours with an open fault", "speed_ratio": "speed against plan",
          "dropped_call_pct": "dropped calls", "bill_shock": "bill increase", "overage_months": "months over allowance",
          "disputed_bill": "bill dispute", "outstanding_aed": "outstanding balance",
          "connectivity_contacts_60d": "connectivity contacts", "billing_contacts_60d": "billing contacts",
          "contacts_60d": "total contacts", "csat_low": "low satisfaction score", "bill_trend": "falling bill trend",
          "is_sme": "SME segment", "is_premium": "premium segment"}


def featurize(r):
    """r is a flat dict of raw fields. Missing optional values get neutral defaults."""
    bills = [float(r[f"bill_{k}"]) for k in range(1, 7)]
    trend = max(-(np.mean(bills[3:]) / np.mean(bills[:3]) - 1.0), 0.0)
    lo = r.get("last_offer_days")
    csat = r.get("csat_last")
    return [float(r["tenure_months"]), float(r["contract_end_days"]), float(r["plan_monthly_aed"]),
            float(r.get("open_cases") or 0), 1.0 if (lo not in (None, "") and float(lo) < 90) else 0.0,
            float(r["incidents_30d"]), float(r["unresolved_fault_hours"]), float(r["speed_ratio"]),
            float(r.get("dropped_call_pct") or 0), float(r["bill_shock"]), float(r["overage_months"]),
            float(r["disputed_bill"]), float(r.get("outstanding_aed") or 0), float(r["connectivity_contacts_60d"]),
            float(r["billing_contacts_60d"]), float(r["contacts_60d"]),
            1.0 if (csat not in (None, "") and float(csat) <= 2) else 0.0, float(trend),
            1.0 if r["segment"] == "SME" else 0.0, 1.0 if r["segment"] == "Postpaid premium" else 0.0]


def flat_from_evidence(ev):
    """Evidence map (system to facts) to the flat dict featurize expects."""
    out = {}
    for s in ("CRM", "Network operations", "Billing", "Customer care"):
        out.update(ev[s])
    return out


def _prep_rows(rows):
    return np.array([featurize(r) for r in rows], dtype=float)


class RiskModel:
    def __init__(self):
        path = OUT / "history.csv"
        if not path.exists():
            generate()
        df = pd.read_csv(path)
        df = df.astype(object).where(df.notna(), None)
        rows = df.to_dict("records")
        for r in rows:
            r["_snap"] = date.fromisoformat(str(r["snapshot_date"]))
        matured = [r for r in rows if is_mature(r["_snap"])]
        immature = [r for r in rows if not is_mature(r["_snap"])]
        snaps = sorted({r["_snap"] for r in matured})
        test_snaps = set(snaps[-2:])                       # out of time: the two latest snapshots with a known outcome
        tr = [r for r in matured if r["_snap"] not in test_snaps]
        te = [r for r in matured if r["_snap"] in test_snaps]
        Xtr, Xte = _prep_rows(tr), _prep_rows(te)
        ytr = np.array([int(r["churned_90d"]) for r in tr])
        yte = np.array([int(r["churned_90d"]) for r in te])
        y = np.concatenate([ytr, yte])
        self.scaler = StandardScaler().fit(Xtr)
        self.lr = LogisticRegression(C=1.0, max_iter=2000).fit(self.scaler.transform(Xtr), ytr)
        self.gbm = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=150, random_state=11).fit(Xtr, ytr)
        p_lr = self.lr.predict_proba(self.scaler.transform(Xte))[:, 1]
        p_gb = self.gbm.predict_proba(Xte)[:, 1]
        by_month = []
        for s in snaps:
            sub = [r for r in matured if r["_snap"] == s]
            ps = self.lr.predict_proba(self.scaler.transform(_prep_rows(sub)))[:, 1]
            by_month.append({"snapshot": s.isoformat(), "window_closed": window_end(s).isoformat(), "n": len(sub),
                             "predicted": round(float(ps.mean()), 4),
                             "observed": round(float(np.mean([r["churned_90d"] for r in sub])), 4),
                             "role": "test" if s in test_snaps else "train"})
        self.card = {
            "model": "Logistic regression, standardised features, L2",
            "challenger": "Gradient boosting, depth 3, 150 rounds",
            "train_rows": int(len(ytr)), "holdout_rows": int(len(yte)), "immature_rows": int(len(immature)),
            "window_days": WINDOW_DAYS, "extract_date": EXTRACT_DATE.isoformat(), "as_of": AS_OF.isoformat(),
            "label": ("1 if the customer left within 90 days after the snapshot date, 0 if still active when the 90 day "
                      "window closed. A snapshot is used only once its window has closed."),
            "train_period": f"snapshots {snaps[0].isoformat()} to {snaps[-3].isoformat()}",
            "test_period": f"snapshots {snaps[-2].isoformat()} and {snaps[-1].isoformat()}, scored by a model that never saw them",
            "excluded_period": f"{len(immature)} rows from snapshot {SNAPSHOT_DATES[-1].isoformat()}, window still open at the extract date",
            "by_snapshot": by_month,
            "base_rate": round(float(y.mean()), 4),
            "metrics": {"logistic": self._metrics(yte, p_lr), "gradient_boosting": self._metrics(yte, p_gb)},
            "calibration": self._calibration(yte, p_lr),
            "features": [LABELS[f] for f in FEATURES],
            "coefficients": sorted(
                [{"feature": LABELS[f], "coef": round(float(c), 3)} for f, c in zip(FEATURES, self.lr.coef_[0])],
                key=lambda d: -abs(d["coef"]))[:10],
            "use": "Ranks customers by 90 day churn risk. It does not say why, and it does not decide any action.",
            "limits": ["Trained on synthetic history, so scores show the mechanism and not real telco churn rates.",
                       "The synthetic history has no seasonality or drift. A real extract would, and the by-snapshot table is where it shows.",
                       "Scores say nothing about whether an intervention works. Uplift comes from the holdout cohort."],
        }
        self.card["version"] = hashlib.sha256(
            json.dumps([self.card["train_rows"], self.card["metrics"]], sort_keys=True).encode()).hexdigest()[:10]
        self.card["challenger_auc_gap"] = round(
            self.card["metrics"]["gradient_boosting"]["auc"] - self.card["metrics"]["logistic"]["auc"], 4)

    @staticmethod
    def _metrics(y, p):
        k = max(len(y) // 10, 1)
        top = np.argsort(-p)[:k]
        return {"auc": round(float(roc_auc_score(y, p)), 4), "pr_auc": round(float(average_precision_score(y, p)), 4),
                "brier": round(float(brier_score_loss(y, p)), 4),
                "top_decile_lift": round(float(y[top].mean() / max(y.mean(), 1e-9)), 2)}

    @staticmethod
    def _calibration(y, p):
        order = np.argsort(p)
        out = []
        for chunk in np.array_split(order, 10):
            out.append({"predicted": round(float(p[chunk].mean()), 3), "observed": round(float(y[chunk].mean()), 3),
                        "n": int(len(chunk))})
        return out

    def score_rows(self, rows):
        X = _prep_rows(rows)
        return self.lr.predict_proba(self.scaler.transform(X))[:, 1]

    def score(self, flat):
        x = np.array([featurize(flat)])
        z = self.scaler.transform(x)
        p = float(self.lr.predict_proba(z)[0, 1])
        contrib = z[0] * self.lr.coef_[0]
        idx = np.argsort(-contrib)[:3]
        top = [{"feature": LABELS[FEATURES[i]], "value": round(float(x[0][i]), 2), "contribution": round(float(contrib[i]), 2)}
               for i in idx if contrib[i] > 0]
        return p, top


@lru_cache(maxsize=1)
def get_model():
    return RiskModel()
