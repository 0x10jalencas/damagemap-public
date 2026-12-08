#!/usr/bin/env python3
"""Added AFTER seeing that capture@10 is saturated in the pilot (42 % of 'undamaged' calls are wrong, so 10 % can hold at most 24 % of them).
Larger budgets, precision at as many reviews as there are errors, hard subsets, and the cases where height says little."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import deploy as dp, spatial as sp, harness as h

m = pd.read_csv(dp.D / "eaton/lidar_out/building_measurements.csv").set_index("building")
d = dp.load("eaton"); n = len(d["pred"]); m = m.reindex(range(n)); E = m.usable.fillna(False).astype(bool).values & d["common"]
nb, _, _ = dp.neighbour_score(d, np.ones(n, bool))
F = h.load("eaton"); tent = d["inv"].old_index.map(pd.Series(np.load(h.ROOT / "results/scores/tent__eaton.npy"), index=F["index"])).values.astype(float)
pred, truth = d["pred"][E], d["truth"][E].astype(int); U = pred == 0; y = (truth[U] == 1).astype(int); zero = np.zeros(len(y), int)
S = {"LiDAR": m.loss_share.values[E][U], "TENT": tent[E][U], "flip/rotate": d["flip"][E][U], "confidence": d["conf_score"][E][U], "neighbours": nb[E][U]}
sel = lambda s, b: sp.Ranking(s, zero, False).select(b, np.ones(len(y)))
at_k = y.sum() / len(y)
L = d["inv"].old_index.values[E][U]; z = np.load(h.ROOT / "data/emb/eaton_tta.npz"); pos = {int(i): k for k, i in enumerate(z["index"])}
V = np.stack([z["resnet"][pos[int(o)]][:8] for o in L]); unanimous = ((V[:, :, 1] > V[:, :, 0]) == 0).all(1)
hard = {"high-confidence": d["confidence"][E][U] >= .97, "all 8 views agree": unanimous, "neighbours side with the wrong answer": nb[E][U] < .5}
rows = []
for k, s in S.items():
    r = dict(method=k, precision_when_reviewing_as_many_as_there_are_errors=(sel(s, at_k) * y).sum() / y.sum())
    for b in (.3, .4, .5): r[f"capture@{int(b*100)}"] = (sel(s, b) * y).sum() / y.sum()
    for name, g in hard.items(): r[f"{name} ({int((y[g] == 1).sum())}) found"] = (sel(s, at_k)[g] * y[g]).sum() / y[g].sum()
    rows.append(r)
T = pd.DataFrame(rows)
w = {k: sel(s, at_k) > .5 for k, s in S.items()}
ov = [dict(against=k, only_lidar=int((w["LiDAR"] & ~w[k] & (y == 1)).sum()), only_other=int((~w["LiDAR"] & w[k] & (y == 1)).sum()), neither=int((~w["LiDAR"] & ~w[k] & (y == 1)).sum())) for k in S if k != "LiDAR"]
ls = m.loss_share.values[E]
odd = dict(destroyed_with_less_than_half_roof_lost=int(((truth == 1) & (ls < .5)).sum()), destroyed=int((truth == 1).sum()),
           undamaged_with_more_than_half_roof_lost=int(((truth == 0) & (ls >= .5)).sum()), undamaged=int((truth == 0).sum()),
           missed_damage_found_by_simple_rule=float((ls[U][y == 1] >= .5).mean()), correct_undamaged_flagged_by_simple_rule=float((ls[U][y == 0] >= .5).mean()))
T.to_csv(h.ROOT / "results/deploy/lidar_budgets.csv", index=False); pd.DataFrame(ov).to_csv(h.ROOT / "results/deploy/lidar_overlap.csv", index=False); pd.DataFrame([odd]).to_csv(h.ROOT / "results/deploy/lidar_odd_cases.csv", index=False)
print(f"errors are {at_k:.2f} of predicted-undamaged"); print(T.set_index("method").T.round(3).to_string()); print(pd.DataFrame(ov).to_string(index=False)); print(odd)

from sklearn.metrics import roc_auc_score
mult = sp.multiplicities(sp.blocks(d["P"][E][U], 250), 1000); D = []
for other in ("TENT", "flip/rotate"):
    for name, f in (("AUROC", lambda s, c: roc_auc_score(y, s, sample_weight=c)), ("capture@40", lambda s, c: (sp.Ranking(s, zero, False).select(.4, c) * c * y).sum() / (c * y).sum())):
        v = [f(S["LiDAR"], c) - f(S[other], c) for c in mult]; lo, hi = np.percentile(v, [2.5, 97.5])
        D.append(dict(minus=other, measure=name, difference=f(S["LiDAR"], np.ones(len(y))) - f(S[other], np.ones(len(y))), lo=lo, hi=hi, blocks=len(np.unique(sp.blocks(d["P"][E][U], 250)))))
pd.DataFrame(D).to_csv(h.ROOT / "results/deploy/lidar_differences.csv", index=False); print(pd.DataFrame(D).round(3).to_string(index=False))
