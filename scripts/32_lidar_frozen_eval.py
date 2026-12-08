#!/usr/bin/env python3
"""Frozen evaluation (docs/deploy/PROTOCOL_lidar_v1.md). Written and fingerprinted before the measurements existed."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import deploy as dp, spatial as sp, harness as h

OUT = h.ROOT / "results/deploy/frozen"; OUT.mkdir(parents=True, exist_ok=True)
def pilot_mask(d):
    import pyproj
    x0, y0, x1, y1 = json.load(open(dp.D / "eaton/lidar_pilot.json"))["box"]
    x, y = pyproj.Transformer.from_crs(4326, 32611, always_xy=True).transform(d["inv"].lon.values, d["inv"].lat.values)
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)

for fire, subset in (("palisades", "all"), ("eaton", "outside pilot"), ("eaton", "all")):
    d = dp.load(fire); n = len(d["pred"])
    m = pd.read_csv(dp.D / fire / "lidar_full/measurements.csv").set_index("building").reindex(range(n))
    E = m.usable.fillna(False).astype(bool).values & d["common"]
    if subset == "outside pilot": E &= ~pilot_mask(d)
    nb, _, _ = dp.neighbour_score(d, np.ones(n, bool))
    F = h.load(fire); tent = d["inv"].old_index.map(pd.Series(np.load(h.ROOT / f"results/scores/tent__{fire}.npy"), index=F["index"])).values.astype(float)
    pred, truth = d["pred"][E], d["truth"][E].astype(int); y = (pred != truth).astype(int); ls = m.loss_share.values[E]
    S = {"LiDAR": ls, "TENT": tent[E], "flip/rotate": d["flip"][E], "confidence": d["conf_score"][E], "neighbours": nb[E]}
    S["LiDAR+flip"] = sp.fuse(ls, S["flip/rotate"], pred, True); S["LiDAR+TENT"] = sp.fuse(ls, S["TENT"], pred, True)
    U = pred == 0; yu = y[U]; zero = np.zeros(U.sum(), int); one = np.ones(U.sum())
    cap = lambda s, b, c=one: (sp.Ranking(s, zero, False).select(b, c) * c * yu).sum() / (c * yu).sum()
    rows = [dict(method=k, predicted_undamaged=int(U.sum()), missed_damage=int(yu.sum()), AUROC=roc_auc_score(yu, s[U]), precision_at_error_count=cap(s[U], yu.mean()),
                 **{f"capture@{int(b*100)}": cap(s[U], b) for b in (.1, .2, .3, .4, .5)}) for k, s in S.items()]
    bid = sp.blocks(d["P"][E][U], 750); mult = sp.multiplicities(bid, 1000); diffs = []
    for a, b in (("LiDAR+TENT", "TENT"), ("LiDAR", "TENT"), ("LiDAR", "flip/rotate"), ("LiDAR+flip", "flip/rotate")):
        v = [roc_auc_score(yu, S[a][U], sample_weight=c) - roc_auc_score(yu, S[b][U], sample_weight=c) for c in mult if 0 < (c * yu).sum() < c.sum()]
        lo, hi = np.percentile(v, [2.5, 97.5]); diffs.append(dict(plus=a, minus=b, AUROC_difference=roc_auc_score(yu, S[a][U]) - roc_auc_score(yu, S[b][U]), lo=lo, hi=hi, blocks=int(bid.max() + 1)))
    flag = ls[U] >= .5
    rule = dict(finds_of_missed_damage=float(flag[yu == 1].mean()), flags_of_correct_calls=float(flag[yu == 0].mean()), precision=float(yu[flag].mean()) if flag.any() else np.nan)
    full = []
    for base in ("flip/rotate", "TENT"):
        mix = S[base].copy(); mix[U] = S["LiDAR+flip" if base == "flip/rotate" else "LiDAR+TENT"][U]
        for name, s in ((base, S[base]), (base + " with LiDAR on undamaged calls", mix)):
            full.append(dict(method=name, buildings=len(y), errors=int(y.sum()), **{k: v for k, v in sp.metrics(s, y, pred, True).items() if k.startswith("capture")}))
    tests = dict(T1_rule_transfers=bool(rule["finds_of_missed_damage"] >= .90 and rule["flags_of_correct_calls"] <= .05), T2_adds_to_TENT=bool(diffs[0]["lo"] > 0))
    tag = f"{fire}_{subset.replace(' ', '_')}"
    pd.DataFrame(rows).to_csv(OUT / f"{tag}_metrics.csv", index=False); pd.DataFrame(diffs).to_csv(OUT / f"{tag}_differences.csv", index=False); pd.DataFrame(full).to_csv(OUT / f"{tag}_full.csv", index=False)
    json.dump(dict(rule=rule, tests=tests, evaluable=int(E.sum()), errors=int(y.sum()), destroyed_share=float(truth.mean())), open(OUT / f"{tag}_tests.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print(f"\n=== {fire} ({subset}) evaluable {int(E.sum())}, destroyed {truth.mean():.2f}"); print(pd.DataFrame(rows).round(3).to_string(index=False)); print(pd.DataFrame(diffs).round(3).to_string(index=False))
    print(pd.DataFrame(full).round(3).to_string(index=False)); print("rule:", {k: round(v, 3) for k, v in rule.items()}, "| tests:", tests)
