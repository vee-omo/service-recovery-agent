"""Reproduces the out-of-time threshold, calibration band and segment figures quoted in the technical overview.
Run from the repository root: python threshold_report.py"""
from datetime import date
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from apps.service_recovery.data import OUT, is_mature
from apps.service_recovery.model import get_model

m = get_model()
df = pd.read_csv(OUT / "history.csv")
df = df.astype(object).where(df.notna(), None)
rows = df.to_dict("records")
for r in rows:
    r["_snap"] = date.fromisoformat(str(r["snapshot_date"]))
mat = [r for r in rows if is_mature(r["_snap"])]
snaps = sorted({r["_snap"] for r in mat})
te = [r for r in mat if r["_snap"] in set(snaps[-2:])]
y = np.array([int(r["churned_90d"]) for r in te])
p = m.score_rows(te)
th = 0.30
f = p >= th
tp, fp, fn = int((f & (y == 1)).sum()), int((f & (y == 0)).sum()), int((~f & (y == 1)).sum())
print(f"test {len(y)}  base rate {y.mean():.3f}  leavers {y.sum()}")
print(f"flagged {f.sum()}  TP {tp}  FP {fp}  FN {fn}  precision {tp/f.sum():.3f}  recall {tp/y.sum():.3f}  FPR {fp/(y==0).sum():.3f}")
print(f"Brier base rate {y.mean()*(1-y.mean()):.4f}")
for lo, hi in ((0, .3), (.3, .5), (.5, .7), (.7, 1.01)):
    b = (p >= lo) & (p < hi)
    print(f"band {lo}-{hi}: n {b.sum()}  predicted {p[b].mean():.3f}  observed {y[b].mean():.3f}")
seg = np.array([r["segment"] for r in te])
for s in sorted(set(seg)):
    k = seg == s
    fl = k & f
    print(f"{s}: n {k.sum()}  observed {y[k].mean():.3f}  predicted {p[k].mean():.3f}  AUC {roc_auc_score(y[k], p[k]):.3f}  flagged {fl.sum()}  precision {y[fl].mean():.3f}")
