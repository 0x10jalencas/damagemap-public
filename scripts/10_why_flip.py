#!/usr/bin/env python3
"""Why does flip/rotate help? Is DamageMap simply not rotation-invariant?"""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h

names = ["0", "90", "180", "270", "0 mirrored", "90 mirrored", "180 mirrored", "270 mirrored"]
acc, rec, nviews = {}, [], []
for fire in h.FIRES:
    F = h.load(fire)
    view_pred = np.where(F["doubt"][:, :8] > .5, 1 - F["pred"][:, None], F["pred"][:, None])
    acc[fire] = (view_pred == F["truth"][:, None]).mean(0)
    for cls, nm in ((1, "destroyed found"), (0, "intact found")):
        m = F["truth"] == cls
        rec.append(dict(fire=fire, kind=nm, original=(view_pred[m, 0] == cls).mean(), worst_view=(view_pred[m, :8] == cls).mean(0).min(),
                        best_view=(view_pred[m, :8] == cls).mean(0).max()))
    k = (F["doubt"][:, :8] > .5).sum(1)
    for lo, hi, lab in ((0, 0, "0 of 8"), (1, 2, "1-2"), (3, 5, "3-5"), (6, 8, "6-8")):
        m = (k >= lo) & (k <= hi)
        nviews.append(dict(fire=fire, views_disagreeing=lab, buildings=int(m.sum()), error_rate=F["y"][m].mean() if m.any() else np.nan))
A = pd.DataFrame(acc, index=names); R = pd.DataFrame(rec); N = pd.DataFrame(nviews)
A.to_csv("results/why_flip_views.csv"); R.to_csv("results/why_flip_recall.csv", index=False); N.to_csv("results/why_flip_nviews.csv", index=False)
print("accuracy by orientation"); print(A.round(3).to_string())
print("\n"); print(R.set_index(["fire", "kind"]).round(3).to_string())
print("\nerror rate by how many of the 8 views disagree with DamageMap's original answer")
print(N.pivot_table(index="views_disagreeing", columns="fire", values=["error_rate", "buildings"]).round(3).to_string())
