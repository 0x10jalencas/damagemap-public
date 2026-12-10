#!/usr/bin/env python3
"""From saved predictions only.
A. Adaptation vs multiple views: original / adapted model, 1 view / 4 rotations (0, 90, 180, 270 degrees).
B. Image-only fusion on every building that has the image inputs (no LiDAR or second image needed).
C. Review curve for the adapted copy alone, on the same buildings as the existing payoff curves."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h, deploy as dp, spatial as sp
OUT = h.ROOT / "results/presentation"

# A
seeds = pd.read_csv(h.ROOT / "results/seeds.csv"); rows = []
for fire in h.FIRES:
    F = h.load(fire); doubt = F["doubt"]
    for model, views, s in (("original", 1, F["conf"]), ("original", 4, doubt[:, :4].mean(1))):
        L = np.load(h.ROOT / f"data/emb/{fire}_tta.npz")["resnet"][F["keep"]][:, :views].astype(np.float64)
        p = (1 / (1 + np.exp(-np.clip(L[:, :, 1] - L[:, :, 0], -60, 60)))).mean(1)
        rows.append(dict(fire=fire, model=model, views=views, recall10=h.capture(s, F), accuracy=((p > .5) == F["truth"]).mean(), seeds=1))
    for views in (1, 4):
        q = seeds[(seeds.method == "tent") & (seeds.fire == fire) & (seeds.views == views)]
        rows.append(dict(fire=fire, model="adapted", views=views, recall10=q.cap10.mean(), accuracy=q.accuracy.mean(), seeds=len(q)))
A = pd.DataFrame(rows); A.to_csv(OUT / "adapt_vs_views.csv", index=False)

# B and C
B, C = [], []
pay = pd.read_csv(h.ROOT / "results/deploy/v3/payoff.csv")
for fire in ("eaton", "palisades"):
    d = dp.load(fire); n = len(d["pred"]); more = dp.D / fire / "more"
    shifts = [np.load(more / f"shift{k}.npz") for k in range(8)]; okS = np.all([z["status"] == "ok" for z in shifts], 0)
    pS = np.mean([sp.from_logits(np.nan_to_num(z["logits"].astype(np.float64)))["p_dam"] for z in shifts], 0)
    nbs, _, _ = dp.neighbour_score(d, np.ones(n, bool)); F = h.load(fire)
    tent = d["inv"].old_index.map(pd.Series(np.load(h.ROOT / f"results/scores/tent__{fire}.npy"), index=F["index"])).values.astype(float)
    info = pd.read_csv(more / "passes.csv"); cid = info[info.share_in_tiles >= .5].sort_values(["off_nadir", "gsd"]).iloc[0].catalog
    z2 = np.load(more / f"pass_{cid}.npz"); m = pd.read_csv(dp.D / fire / "lidar_full/measurements.csv").set_index("building").reindex(range(n))
    broad = d["common"] & okS & np.isfinite(tent)
    matched = broad & (z2["status"] == "ok") & m.usable.fillna(False).astype(bool).values
    for pop, E in (("all with image inputs", broad), ("all inputs (LiDAR + second image)", matched)):
        pred = d["pred"][E]; y = (pred != d["truth"][E]).astype(int)
        ing = dict(confidence=d["conf_score"][E], tta=d["flip"][E], crop=h.against(d["pred"], pS)[E], neighbours=nbs[E], adapted=tent[E])
        fused = np.zeros(len(y))
        for c in (0, 1):
            k = pred == c; fused[k] = np.mean([pd.Series(ing[a][k]).rank(pct=True).values for a in ("tta", "crop", "neighbours", "adapted")], 0)
        ing["fusion of four"] = fused
        mult = sp.multiplicities(sp.blocks(d["P"][E], 750), 1000); one = np.ones(len(y))
        f = lambda r, c: (r.select(.10, c) * c * y).sum() / (c * y).sum()
        ra, rf = sp.Ranking(ing["adapted"], pred, True), sp.Ranking(fused, pred, True)
        diff = [f(rf, c) - f(ra, c) for c in mult]
        for name, s in ing.items():
            B.append(dict(fire=fire, population=pop, method=name, buildings=len(y), errors=int(y.sum()), error_rate=y.mean(), recall10=f(sp.Ranking(s, pred, True), one),
                          fusion_minus_adapted_lo=np.percentile(diff, 2.5), fusion_minus_adapted_hi=np.percentile(diff, 97.5)))
        if E is matched:
            r = sp.Ranking(ing["adapted"], pred, True)
            for b in sorted(pay.reviewed.unique()):
                w = r.select(b, one) if b > 0 else np.zeros(len(y))
                C.append(dict(fire=fire, policy="adapted copy alone", reviewed=b, error_rate_left=(y.sum() - (w * y).sum()) / len(y), buildings=len(y), errors=int(y.sum())))
pd.DataFrame(B).to_csv(OUT / "image_only_populations.csv", index=False); pd.DataFrame(C).to_csv(OUT / "payoff_adapted_alone.csv", index=False)
pd.set_option("display.width", 200)
print(A.round(3).to_string(index=False))
print(pd.DataFrame(B).round(3).to_string(index=False))
C = pd.DataFrame(C); print(C[C.reviewed.isin([.05, .1, .2])].round(4).to_string(index=False))
print(pay[pay.reviewed.isin([.1]) ].pivot_table(index="policy", columns="fire", values="error_rate_left").round(4))
