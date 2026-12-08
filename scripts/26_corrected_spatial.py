#!/usr/bin/env python3
"""H1: does neighbour disagreement stay complementary when neighbourhoods use the whole building inventory?
Separates: neighbourhood population, evaluation population, chip centre. (Acquisition: script 27.)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd, pyproj, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import deploy as dp, spatial as sp, harness as h

OUT = h.ROOT / "results/deploy"; B = 1000
rows, diffs, cover, strata, comp = [], [], [], [], []
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

def cap(s, y, pred, b=.10, c=None):
    c = np.ones(len(y)) if c is None else c
    return (sp.Ranking(s, pred, True).select(b, c) * c * y).sum() / (c * y).sum()

for ax, fire in zip(axes, ("eaton", "palisades")):
    d = dp.load(fire); n = len(d["pred"]); every = np.ones(n, bool)
    pools = {"inspected rows (previous study)": None, "inspected buildings only": d["old"], "full inventory, 300 m": every, "full inventory, 100 m": d["within_100m"]}
    nbs = {}
    for name, pool in pools.items():
        if pool is None: nbs[name] = dp.old_study_score(fire, d); continue
        nbs[name], nb, _ = dp.neighbour_score(d, pool)
        if name == "full inventory, 300 m":
            E = d["common"]; added = (~d["old"])[nb[E]]
            comp.append(dict(fire=fire, neighbours_from_uninspected=added.mean(), buildings_with_any=added.any(1).mean(),
                             p_damaged_uninspected=d["p_dam"][~d["old"] & d["has"]].mean(), p_damaged_inspected=d["p_dam"][d["old"] & d["has"]].mean()))
    evalsets = {"common (same buildings as before)": d["common"], "all matched in new inventory": (d["state"] == "matched") & d["has"],
                "added by new pipeline": (d["state"] == "matched") & d["has"] & ~d["common"]}
    for ev, E in evalsets.items():
        if E.sum() < 100: strata.append(dict(fire=fire, stratum=ev, n=int(E.sum()))); continue
        y = (d["pred"][E] != d["truth"][E]).astype(int); pred = d["pred"][E]; flip = d["flip"][E]; conf = d["conf_score"][E]
        S = {("confidence", ""): conf, ("flip", ""): flip}
        for name in pools:
            if name == "inspected rows (previous study)" and not np.isfinite(nbs[name][E]).all(): continue
            s = nbs[name][E]
            S[("neighbours", name)] = s; S[("confidence+neighbours", name)] = sp.fuse(conf, s, pred, True); S[("flip+neighbours", name)] = sp.fuse(flip, s, pred, True)
        for (m, pool), s in S.items():
            rows.append(dict(fire=fire, evaluation=ev, method=m, pool=pool, n=int(E.sum()), errors=int(y.sum()), error_rate=y.mean(), **sp.metrics(s, y, pred, True)))
        bid = sp.blocks(d["P"][E], 750); mult = sp.multiplicities(bid, B)
        ref, new = "inspected buildings only", "full inventory, 300 m"
        pairs = [("neighbours", ref, "neighbours", new), ("flip+neighbours", ref, "flip+neighbours", new), ("confidence+neighbours", ref, "confidence+neighbours", new),
                 ("flip", "", "flip+neighbours", new), ("confidence", "", "confidence+neighbours", new), ("flip+neighbours", new, "flip+neighbours", "full inventory, 100 m")]
        for m0, p0, m1, p1 in pairs:
            for budget in (.05, .10, .20):
                v = np.array([cap(S[(m1, p1)], y, pred, budget, c) - cap(S[(m0, p0)], y, pred, budget, c) for c in mult if (c * y).sum() > 0])
                lo, hi = np.percentile(v, [2.5, 97.5])
                diffs.append(dict(fire=fire, evaluation=ev, minus=f"{m0} [{p0}]", plus=f"{m1} [{p1}]", budget=budget,
                                  difference=cap(S[(m1, p1)], y, pred, budget) - cap(S[(m0, p0)], y, pred, budget), lo=lo, hi=hi))
        if ev.startswith("common"):
            bs = np.linspace(.01, .30, 30)
            for lab, key, st in (("flip", ("flip", ""), "k:"), ("flip + neighbours, inspected pool", ("flip+neighbours", ref), "C1-"), ("flip + neighbours, full inventory", ("flip+neighbours", new), "C0-"), ("confidence", ("confidence", ""), "C7--")):
                ax.plot(bs * 100, [cap(S[key], y, pred, b) for b in bs], st, label=lab)
            ax.plot(bs * 100, bs, color="0.8", lw=1); ax.set_title(f"{fire}: same {int(E.sum())} buildings"); ax.set_xlabel("% of buildings reviewed")

    # coverage and states
    for s, g in pd.Series(d["state"]).groupby(d["state"]):
        m = np.zeros(n, bool); m[g.index] = True
        cover.append(dict(fire=fire, state=s, buildings=int(m.sum()), with_prediction=int((m & d["has"]).sum()), old_pipeline_had_prediction=int((m & d["frozen"]).sum())))
    for t, name in ((1, "truth destroyed"), (0, "truth no damage")):
        m = (d["state"] == "matched") & (d["truth"] == t)
        cover.append(dict(fire=fire, state=f"matched, {name}", buildings=int(m.sum()), with_prediction=int((m & d["has"]).sum()), old_pipeline_had_prediction=int((m & d["frozen"]).sum())))

    # chip centre: same buildings, chip centred on the inspection point instead of the outline centroid
    z = np.load(dp.D / fire / "pred_centred.npz"); ok = z["status"] == "ok"; cen = sp.from_logits(np.nan_to_num(z["logits"].astype(np.float64)))
    ids = z["id"][ok]; E = d["common"][ids]; ids2 = ids[E]; keep = np.where(ok)[0][E]
    pts = pd.read_csv(dp.D / fire / "points_inspection_centred.csv"); truth = d["truth"][ids2]
    for label, pred, conf, flip in (("outline-centred", d["pred"][ids2], d["conf_score"][ids2], d["flip"][ids2]), ("inspection-centred", cen["pred"][keep], cen["conf_score"][keep], cen["flip"][keep])):
        y = (pred != truth).astype(int)
        nbp = d["p_dam"]; _, nb, _ = dp.neighbour_score(d, every); s = h.against(pred, nbp[nb[ids2]].mean(1))
        strata.append(dict(fire=fire, stratum=f"centre test: {label}", n=len(y), errors=int(y.sum()), error_rate=y.mean(), same_class_as_outline=(pred == d["pred"][ids2]).mean(),
                           conf_cap10=cap(conf, y, pred), flip_cap10=cap(flip, y, pred), nb_cap10=cap(s, y, pred), flip_nb_cap10=cap(sp.fuse(flip, s, pred, True), y, pred)))

    # unmatched inspections, inspection-centred: a separate stratum, never merged with matched buildings
    ins = pd.read_csv(dp.D / fire / "inspections.csv"); z = np.load(dp.D / fire / "pred_unmatched.npz"); u = sp.from_logits(np.nan_to_num(z["logits"].astype(np.float64)))
    cls = ins.cls.values[z["id"]]; ok = (z["status"] == "ok") & np.isin(cls, ["Destroyed", "No Damage"])
    ALB = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3310", always_xy=True)
    X, Y = ALB.transform(ins.lon.values[z["id"][ok]], ins.lat.values[z["id"][ok]])
    s = h.against(u["pred"][ok], dp.point_neighbours(d, np.c_[X, Y], every))
    truth = (cls[ok] == "Destroyed").astype(int); pred = u["pred"][ok]; y = (pred != truth).astype(int)
    strata.append(dict(fire=fire, stratum="unmatched inspections (inspection-centred)", n=len(y), errors=int(y.sum()), error_rate=y.mean(), share_destroyed=truth.mean(),
                       conf_cap10=cap(u["conf_score"][ok], y, pred), flip_cap10=cap(u["flip"][ok], y, pred), nb_cap10=cap(s, y, pred), flip_nb_cap10=cap(sp.fuse(u["flip"][ok], s, pred, True), y, pred)))
    cat = ins.STRUCTURECATEGORY.values[z["id"][ok]]
    for c in ("Single Residence", "Other Minor Structure"):
        m = cat == c
        if m.sum() > 100: strata.append(dict(fire=fire, stratum=f"unmatched, {c}", n=int(m.sum()), errors=int(y[m].sum()), error_rate=y[m].mean(), share_destroyed=truth[m].mean()))
axes[0].set_ylabel("share of errors found"); axes[0].legend(fontsize=8)
plt.tight_layout(); plt.savefig(h.ROOT / "docs/deploy/plots/capture_curves.png", dpi=140)
for name, x in (("spatial_metrics", rows), ("spatial_differences", diffs), ("coverage_states", cover), ("strata", strata), ("pool_composition", comp)):
    pd.DataFrame(x).to_csv(OUT / f"{name}.csv", index=False)
pd.set_option("display.width", 250); R = pd.DataFrame(rows)
for ev in R.evaluation.unique():
    t = R[R.evaluation == ev]; print(f"\n== capture@10 per class | {ev}")
    print(t.pivot_table(index=["method", "pool"], columns="fire", values="capture@10").round(3).to_string())
    print(t.groupby("fire")[["n", "errors", "error_rate"]].first().round(3).to_string())
Df = pd.DataFrame(diffs); print("\n== paired differences, 10% budget, common buildings"); print(Df[(Df.budget == .1) & Df.evaluation.str.startswith("common")][["fire", "minus", "plus", "difference", "lo", "hi"]].round(3).to_string(index=False))
print(); print(pd.DataFrame(comp).round(3).to_string(index=False)); print(); print(pd.DataFrame(cover).to_string(index=False)); print(); print(pd.DataFrame(strata).round(3).to_string(index=False))
