#!/usr/bin/env python3
"""Added control (decided after seeing that both second passes were the sharper image): swap roles. Review the SECOND pass's
predictions and use the original, blurrier image as the second opinion. Same buildings, same fixed fusion."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import deploy as dp, spatial as sp, harness as h

rows = []
for fire in ("eaton", "palisades"):
    d = dp.load(fire); z = np.load(dp.D / fire / "pred_alt.npz"); alt = sp.from_logits(np.nan_to_num(z["logits"].astype(np.float64)))
    E = d["common"] & (z["status"] == "ok"); truth = d["truth"][E]; pred = alt["pred"][E]; y = (pred != truth).astype(int)
    other = h.against(pred, d["p_dam"][E]); flip = alt["flip"][E]
    S = {"confidence": alt["conf_score"][E], "flip/rotate": flip, "other image probability": other, "other image + flip": sp.fuse(other, flip, pred, True)}
    c1 = np.ones(len(y)); mult = sp.multiplicities(sp.blocks(d["P"][E], 750), 1000)
    cap = lambda s, c=c1: (sp.Ranking(s, pred, True).select(.10, c) * c * y).sum() / (c * y).sum()
    for m, s in S.items():
        v = [cap(s, c) - cap(flip, c) for c in mult]; lo, hi = np.percentile(v, [2.5, 97.5])
        rows.append(dict(fire=fire, method=m, n=len(y), errors=int(y.sum()), error_rate=y.mean(), capture10=cap(s), minus_flip=cap(s) - cap(flip), lo=lo, hi=hi))
t = pd.DataFrame(rows); t.to_csv(h.ROOT / "results/deploy/cross_reverse_roles.csv", index=False); print(t.round(3).to_string(index=False))
