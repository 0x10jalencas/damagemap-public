#!/usr/bin/env python3
"""Confidence baseline + error structure on a fire's DamageMap predictions (binary subset).
Usage: python3 -I scripts/02_confidence_baseline.py FIRE_DIR"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from damagemap_review.metrics import error_capture, error_auroc

d = pd.read_csv(os.path.join(sys.argv[1], "inference_predictions.csv"))
d = d[d.DAMAGE.isin(["No Damage", "Destroyed (>50%)"])].copy()
d["err"] = ((d.DAMAGE == "Destroyed (>50%)") != (d.predicted_class == "damaged")).astype(int)
s = -d.confidence.values
print(f"n={len(d)} errors={d.err.sum()} rate={d.err.mean():.3f}")
print(f"low-confidence AUROC={error_auroc(s, d.err.values):.3f}",
      *(f"cap@{int(b*100)}%={error_capture(s, d.err.values, b):.3f}" for b in (.05, .1, .2)))
pu = (d.predicted_class == "undamaged").values
for nm, m in (("pred-undamaged", pu), ("pred-damaged", ~pu)):
    print(f"{nm}: n={m.sum()} err={d.err.values[m].sum()} AUROC={error_auroc(s[m], d.err.values[m]):.3f} "
          f"cap@10%={error_capture(s[m], d.err.values[m], .1):.3f}")
for t in (.9, .97, .99, .999):
    m = d.confidence >= t
    print(f"conf>={t}: rows={m.sum()} errors={d.err[m].sum()} ({d.err[m].sum()/d.err.sum():.1%} of all errors)")
