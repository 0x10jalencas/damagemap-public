#!/usr/bin/env python3
"""Two descriptive experiments for the presentation (development fires, ladder population of script 35).
1. Payoff: if a person checks the top k% and corrects what they find, how many mistakes remain?
2. Reference check: where DamageMap AND the LiDAR roof rule agree with each other but both disagree with the inspector."""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import deploy as dp, spatial as sp, harness as h
OUT = h.ROOT / "results/deploy/v3"; rows = []; flagged = []
for fire in ("eaton", "palisades"):
    d = dp.load(fire); n = len(d["pred"]); more = dp.D / fire / "more"; info = pd.read_csv(more / "passes.csv")
    cid = info[info.share_in_tiles >= .5].sort_values(["off_nadir", "gsd"]).iloc[0].catalog
    shifts = [np.load(more / f"shift{k}.npz") for k in range(8)]; okS = np.all([z["status"] == "ok" for z in shifts], 0)
    pS = np.mean([sp.from_logits(np.nan_to_num(z["logits"].astype(np.float64)))["p_dam"] for z in shifts], 0)
    z2 = np.load(more / f"pass_{cid}.npz"); q = sp.from_logits(np.nan_to_num(z2["logits"].astype(np.float64)))
    m = pd.read_csv(dp.D / fire / "lidar_full/measurements.csv").set_index("building").reindex(range(n))
    E = d["common"] & okS & (z2["status"] == "ok") & m.usable.fillna(False).astype(bool).values
    pred, truth = d["pred"][E], d["truth"][E]; y = (pred != truth).astype(int); N = len(y)
    nb, _, _ = dp.neighbour_score(d, np.ones(n, bool)); F = h.load(fire)
    tent = d["inv"].old_index.map(pd.Series(np.load(h.ROOT / f"results/scores/tent__{fire}.npy"), index=F["index"])).values.astype(float)
    ls = m.loss_share.values[E]
    ing = dict(flip=d["flip"][E], jitter=h.against(d["pred"], pS)[E], nb=nb[E], tent=tent[E], second=h.against(d["pred"], q["p_dam"])[E], lidar=np.where(pred == 1, -ls, ls))
    def fuse(names):
        r = np.zeros(N)
        for c in (0, 1):
            k = pred == c; r[k] = np.mean([pd.Series(ing[a][k]).rank(pct=True).values for a in names], 0)
        return r
    S = {"confidence": d["conf_score"][E], "flip/rotate": ing["flip"], "all image-only signals + TENT": fuse(["flip", "jitter", "nb", "tent"]), "everything + LiDAR": fuse(["flip", "jitter", "nb", "tent", "second", "lidar"])}
    for name, s in S.items():
        r = sp.Ranking(s, pred, True)
        for b in (0, .01, .02, .03, .05, .07, .10, .15, .20, .30):
            w = r.select(b, np.ones(N)) if b > 0 else np.zeros(N)
            rows.append(dict(fire=fire, policy=name, reviewed=b, mistakes_left=(y.sum() - (w * y).sum()), error_rate_left=(y.sum() - (w * y).sum()) / N, buildings=N, errors=int(y.sum())))
    for b in (0, .01, .02, .03, .05, .07, .10, .15, .20, .30):
        rows.append(dict(fire=fire, policy="random", reviewed=b, mistakes_left=y.sum() * (1 - b), error_rate_left=y.sum() * (1 - b) / N, buildings=N, errors=int(y.sum())))
    rule = (ls >= .5).astype(int); both = (pred == rule) & (rule != truth)
    cat = pd.read_csv(dp.D / fire / "inspections.csv"); cat = cat[cat.state == "matched"].groupby("building").STRUCTURECATEGORY.first()
    ids = np.where(E)[0][both]
    flagged += [dict(fire=fire, building=int(b), truth="destroyed" if truth[both][i] else "no damage", damagemap="damaged" if pred[both][i] else "undamaged", roof_lost=float(ls[both][i]),
                     category=cat.get(int(b), ""), area_m2=float(d["inv"].area_m2.values[b])) for i, b in enumerate(ids)]
    print(f"{fire}: {N} buildings, {int(y.sum())} errors; DamageMap and roof rule agree against the inspector on {int(both.sum())} ({both.sum() / y.sum():.1%} of errors); of those, inspector said destroyed {int((truth[both] == 1).sum())}, no damage {int((truth[both] == 0).sum())}")
P = pd.DataFrame(rows); P.to_csv(OUT / "payoff.csv", index=False); Fg = pd.DataFrame(flagged); Fg.to_csv(OUT / "reference_check.csv", index=False)
pd.set_option("display.width", 200)
print(P[P.reviewed.isin([.05, .10, .20])].pivot_table(index=["fire", "policy"], columns="reviewed", values="error_rate_left").round(4).to_string())
print(Fg.groupby(["fire", "category"]).size().to_string()); print(Fg.groupby("fire").area_m2.median())
