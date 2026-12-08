#!/usr/bin/env python3
"""Frozen evaluation of docs/deploy/PROTOCOL_v2.md. Written and fingerprinted before the new predictions existed."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import deploy as dp, spatial as sp, harness as h
OUT = h.ROOT / "results/deploy/v2"; OUT.mkdir(parents=True, exist_ok=True)

def pilot_mask(d):
    import pyproj
    x0, y0, x1, y1 = json.load(open(dp.D / "eaton/lidar_pilot.json"))["box"]
    x, y = pyproj.Transformer.from_crs(4326, 32611, always_xy=True).transform(d["inv"].lon.values, d["inv"].lat.values)
    return (x >= x0) & (x < x1) & (y >= y0) & (y < y1)

def tent_of(fire, d):
    F = h.load(fire); return d["inv"].old_index.map(pd.Series(np.load(h.ROOT / f"results/scores/tent__{fire}.npy"), index=F["index"])).values.astype(float)

def paired(P_, y, pred, a, b):
    mult = sp.multiplicities(sp.blocks(P_, 750), 1000); ra, rb = sp.Ranking(a, pred, True), sp.Ranking(b, pred, True)
    f = lambda r, c: (r.select(.10, c) * c * y).sum() / (c * y).sum()
    v = [f(ra, c) - f(rb, c) for c in mult]; one = np.ones(len(y)); lo, hi = np.percentile(v, [2.5, 97.5])
    return dict(capture=f(ra, one), other=f(rb, one), difference=f(ra, one) - f(rb, one), lo=lo, hi=hi)

# ---- A
A = []
for fire, subset in (("palisades", "all"), ("eaton", "outside pilot")):
    d = dp.load(fire); n = len(d["pred"]); m = pd.read_csv(dp.D / fire / "lidar_full/measurements.csv").set_index("building").reindex(range(n))
    E = m.usable.fillna(False).astype(bool).values & d["common"]
    if subset == "outside pilot": E &= ~pilot_mask(d)
    pred, truth, ls, tent = d["pred"][E], d["truth"][E].astype(int), m.loss_share.values[E], tent_of(fire, d)[E]
    y = (pred != truth).astype(int); flip = d["flip"][E]
    D_ = pred == 1; yd = y[D_]; kept = -ls
    fused = sp.fuse(kept, tent, pred, True); mult = sp.multiplicities(sp.blocks(d["P"][E][D_], 750), 1000)
    v = [roc_auc_score(yd, fused[D_], sample_weight=c) - roc_auc_score(yd, tent[D_], sample_weight=c) for c in mult if 0 < (c * yd).sum() < c.sum()]
    flag = ls[D_] < .5; found, wrong = flag[yd == 1].mean(), flag[yd == 0].mean()
    r = dict(fire=fire, subset=subset, damaged_calls=int(D_.sum()), false_alarms=int(yd.sum()), rule_finds=found, rule_flags_correct=wrong, rule_precision=yd[flag].mean() if flag.any() else np.nan,
             AUROC_lidar=roc_auc_score(yd, kept[D_]), AUROC_tent=roc_auc_score(yd, tent[D_]), AUROC_flip=roc_auc_score(yd, flip[D_]), AUROC_lidar_tent=roc_auc_score(yd, fused[D_]),
             lidar_tent_minus_tent=roc_auc_score(yd, fused[D_]) - roc_auc_score(yd, tent[D_]), lo=np.percentile(v, 2.5), hi=np.percentile(v, 97.5))
    r.update(T3=bool(found >= .90 and wrong <= .05), T4=bool(r["lo"] > 0)); A.append(r)
    signed = np.where(pred == 1, -ls, ls)                               # both directions: evidence against whichever class was called
    for base, s in (("flip/rotate", flip), ("TENT", tent)):
        for name, sc in ((base, s), (base + " + LiDAR both directions", sp.fuse(signed, s, pred, True))):
            mm = sp.metrics(sc, y, pred, True)
            pd.DataFrame([dict(fire=fire, subset=subset, method=name, errors=int(y.sum()), **{k: mm[k] for k in ("capture@5", "capture@10", "capture@20")})]).to_csv(OUT / "A_whole.csv", mode="a", index=False, header=not (OUT / "A_whole.csv").exists())
pd.DataFrame(A).to_csv(OUT / "A_roof.csv", index=False)

# ---- B, C, D
B, C, N = [], [], []
for fire in ("eaton", "palisades"):
    d = dp.load(fire); n = len(d["pred"]); folder = dp.D / fire / "more"; info = pd.read_csv(folder / "passes.csv").set_index("catalog")
    orig = np.load(dp.D / fire / "pred_original.npz")["chips"].astype(np.float32)
    g = orig.mean(3); sharp0 = np.abs(4 * g[:, 1:-1, 1:-1] - g[:, :-2, 1:-1] - g[:, 2:, 1:-1] - g[:, 1:-1, :-2] - g[:, 1:-1, 2:]).mean((1, 2))
    base = d["common"]; opinions = []
    for cid in info.index:
        f = folder / f"pass_{cid}.npz"
        if not f.exists(): B.append(dict(fire=fire, catalog=cid, note="no predictions")); continue
        z = np.load(f); ok = z["status"] == "ok"; q = sp.from_logits(np.nan_to_num(z["logits"].astype(np.float64)))
        opinions.append(np.where(ok, q["p_dam"], np.nan)); E = base & ok
        if E.sum() < 500: B.append(dict(fire=fire, catalog=cid, note="fewer than 500 shared buildings")); continue
        pred = d["pred"][E]; y = (pred != d["truth"][E]).astype(int); flip = d["flip"][E]; other = h.against(pred, q["p_dam"][E])
        r = paired(d["P"][E], y, pred, sp.fuse(other, flip, pred, True), flip)
        B.append(dict(fire=fire, catalog=cid, **info.loc[cid].to_dict(), n=int(E.sum()), errors=int(y.sum()), flip=r["other"], fusion=r["capture"], difference=r["difference"], lo=r["lo"], hi=r["hi"],
                      alone=paired(d["P"][E], y, pred, other, flip)["capture"], sharpness_ratio=float(np.median(z["sharpness"][E]) / np.median(sharp0[E])),
                      this_pass_error=float((q["pred"][E] != d["truth"][E]).mean()), original_error=float(y.mean())))
    O = np.stack(opinions); cnt = np.isfinite(O).sum(0); mean = np.nansum(O, 0) / np.maximum(cnt, 1)
    E = base & (cnt >= 2); pred = d["pred"][E]; y = (pred != d["truth"][E]).astype(int); flip = d["flip"][E]
    r = paired(d["P"][E], y, pred, sp.fuse(h.against(pred, mean[E]), flip, pred, True), flip)
    B.append(dict(fire=fire, catalog="MEAN OF ALL OTHER PASSES", n=int(E.sum()), errors=int(y.sum()), flip=r["other"], fusion=r["capture"], difference=r["difference"], lo=r["lo"], hi=r["hi"]))

    shifts = [np.load(folder / f"shift{k}.npz") for k in range(8)]
    okS = np.all([z["status"] == "ok" for z in shifts], 0)
    pS = np.mean([sp.from_logits(np.nan_to_num(z["logits"].astype(np.float64)))["p_dam"] for z in shifts], 0)
    za = np.load(dp.D / fire / "pred_alt.npz"); alt = sp.from_logits(np.nan_to_num(za["logits"].astype(np.float64)))
    E = base & okS & (za["status"] == "ok"); pred = d["pred"][E]; y = (pred != d["truth"][E]).astype(int); flip = d["flip"][E]
    sh = h.against(pred, pS[E]); sf = sp.fuse(sh, flip, pred, True); af = sp.fuse(h.against(pred, alt["p_dam"][E]), flip, pred, True)
    for name, a, b in (("moved crops alone vs flip", sh, flip), ("moved crops + flip vs flip", sf, flip), ("second image + flip vs moved crops + flip", af, sf)):
        C.append(dict(fire=fire, comparison=name, n=len(y), errors=int(y.sum()), **paired(d["P"][E], y, pred, a, b)))

    m = pd.read_csv(dp.D / fire / "lidar_full/measurements.csv").set_index("building").reindex(range(n))
    E = base & m.usable.fillna(False).astype(bool).values & (za["status"] == "ok")
    pred = d["pred"][E]; y = (pred != d["truth"][E]).astype(int); ls = m.loss_share.values[E]; nb, _, _ = dp.neighbour_score(d, np.ones(n, bool))
    S = {"flip/rotate": d["flip"][E], "neighbours": nb[E], "TENT": tent_of(fire, d)[E], "second image": h.against(pred, alt["p_dam"][E]), "LiDAR": np.where(pred == 1, -ls, ls)}
    W = {k: sp.Ranking(s, pred, True).select(.10, np.ones(len(y))) > .5 for k, s in S.items()}
    none = (y == 1) & ~np.any(list(W.values()), 0)
    for k in S:
        only = (y == 1) & W[k] & ~np.any([v for j, v in W.items() if j != k], 0)
        N.append(dict(fire=fire, signal=k, errors=int(y.sum()), found=int((W[k] & (y == 1)).sum()), found_only_by_this=int(only.sum())))
    N.append(dict(fire=fire, signal="NONE of the five", errors=int(y.sum()), found=int(none.sum()), false_alarms=int((none & (pred == 1)).sum()), missed_damage=int((none & (pred == 0)).sum())))
pd.DataFrame(B).to_csv(OUT / "B_passes.csv", index=False); pd.DataFrame(C).to_csv(OUT / "C_moved_crops.csv", index=False); pd.DataFrame(N).to_csv(OUT / "D_reached.csv", index=False)

verdicts = {}
b = pd.DataFrame(B); b = b[b.catalog != "MEAN OF ALL OTHER PASSES"].dropna(subset=["difference"])
for fire, g_ in b.groupby("fire"):
    soft = g_[g_.sharpness_ratio < 1]
    verdicts[fire] = dict(T5=bool((g_.lo > 0).mean() > .5), passes=len(g_), passes_above_zero=int((g_.lo > 0).sum()), less_sharp=len(soft), less_sharp_above_zero=int((soft.lo > 0).sum()),
                          T6=bool((soft.lo > 0).mean() > .5) if len(soft) else None, T7=bool([r for r in C if r["fire"] == fire][2]["lo"] > 0))
json.dump(verdicts, open(OUT / "verdicts.json", "w"), indent=1)
pd.set_option("display.width", 240)
for name in ("A_roof", "A_whole", "B_passes", "C_moved_crops", "D_reached"):
    print(f"\n== {name}"); print(pd.read_csv(OUT / f"{name}.csv").round(3).to_string(index=False))
print(json.dumps(verdicts, indent=1))
