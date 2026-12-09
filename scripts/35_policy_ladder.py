#!/usr/bin/env python3
"""Evaluate the frozen ladder of docs/deploy/PROTOCOL_v3_policy.md on Eaton and Palisades. Run once."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import deploy as dp, spatial as sp, harness as h
OUT = h.ROOT / "results/deploy/v3"; OUT.mkdir(parents=True, exist_ok=True)
RUNGS = ["R0 flip", "R1 +jitter", "R2 +neighbours", "R3 +TENT", "R4 +second image", "R5 +LiDAR"]
rows, steps = [], []
for fire in ("eaton", "palisades"):
    d = dp.load(fire); n = len(d["pred"]); more = dp.D / fire / "more"; info = pd.read_csv(more / "passes.csv")
    cid = info[info.share_in_tiles >= .5].sort_values(["off_nadir", "gsd"]).iloc[0].catalog
    shifts = [np.load(more / f"shift{k}.npz") for k in range(8)]; okS = np.all([z["status"] == "ok" for z in shifts], 0)
    pS = np.mean([sp.from_logits(np.nan_to_num(z["logits"].astype(np.float64)))["p_dam"] for z in shifts], 0)
    z2 = np.load(more / f"pass_{cid}.npz"); q = sp.from_logits(np.nan_to_num(z2["logits"].astype(np.float64)))
    m = pd.read_csv(dp.D / fire / "lidar_full/measurements.csv").set_index("building").reindex(range(n))
    E = d["common"] & okS & (z2["status"] == "ok") & m.usable.fillna(False).astype(bool).values
    pred, truth = d["pred"][E], d["truth"][E]; y = (pred != truth).astype(int)
    nb, _, _ = dp.neighbour_score(d, np.ones(n, bool)); F = h.load(fire)
    tent = d["inv"].old_index.map(pd.Series(np.load(h.ROOT / f"results/scores/tent__{fire}.npy"), index=F["index"])).values.astype(float)
    ing = dict(flip=d["flip"][E], jitter=h.against(d["pred"], pS)[E], nb=nb[E], tent=tent[E], second=h.against(d["pred"], q["p_dam"])[E],
               lidar=np.where(pred == 1, -m.loss_share.values[E], m.loss_share.values[E]))
    def fuse(names):
        r = np.zeros(len(y))
        for c in (0, 1):
            k = pred == c; r[k] = np.mean([pd.Series(ing[a][k]).rank(pct=True).values for a in names], 0)
        return r
    S = [ing["flip"], fuse(["flip", "jitter"]), fuse(["flip", "jitter", "nb"]), fuse(["flip", "jitter", "nb", "tent"]),
         fuse(["flip", "jitter", "nb", "tent", "second"]), fuse(["flip", "jitter", "nb", "tent", "second", "lidar"])]
    R = [sp.Ranking(s, pred, True) for s in S]; mult = sp.multiplicities(sp.blocks(d["P"][E], 750), 1000); one = np.ones(len(y))
    f = lambda r, c, b=.10, w=None: (r.select(b, c) * c * (y if w is None else y * w)).sum() / (c * (y if w is None else y * w)).sum()
    for name, r in zip(RUNGS, R):
        rows.append(dict(fire=fire, rung=name, buildings=len(y), errors=int(y.sum()), second_pass=cid, **{f"capture@{int(b*100)}": f(r, one, b) for b in (.05, .1, .2)},
                         missed_damage_capture10=f(r, one, .1, (pred == 0).astype(float)), false_alarm_capture10=f(r, one, .1, (pred == 1).astype(float))))
    for k in range(1, 6):
        v = [f(R[k], c) - f(R[k - 1], c) for c in mult]; lo, hi = np.percentile(v, [2.5, 97.5])
        steps.append(dict(fire=fire, step=f"{RUNGS[k - 1]} -> {RUNGS[k]}", difference=f(R[k], one) - f(R[k - 1], one), lo=lo, hi=hi, above_zero=bool(lo > 0)))
    v = [f(R[5], c) - f(R[0], c) for c in mult]; lo, hi = np.percentile(v, [2.5, 97.5])
    steps.append(dict(fire=fire, step="R0 -> R5 overall", difference=f(R[5], one) - f(R[0], one), lo=lo, hi=hi, above_zero=bool(lo > 0)))
T = pd.DataFrame(rows); S_ = pd.DataFrame(steps); T.to_csv(OUT / "ladder.csv", index=False); S_.to_csv(OUT / "steps.csv", index=False)
tiers = {"image only": 1, "image + footprints": 2, "+ adaptation": 3, "+ second acquisition": 4, "+ LiDAR": 5}; rec = {}
for tier, top in tiers.items():
    best = 0
    for k in range(1, top + 1):
        if all(S_[(S_.fire == f) & (S_.step == f"{RUNGS[k - 1]} -> {RUNGS[k]}")].above_zero.iloc[0] for f in ("eaton", "palisades")): best = k
        else: break
    rec[tier] = RUNGS[best]
json.dump(rec, open(OUT / "recommended.json", "w"), indent=1)
pd.set_option("display.width", 220); print(T.round(3).to_string(index=False)); print(S_.round(3).to_string(index=False)); print(json.dumps(rec, indent=1))
