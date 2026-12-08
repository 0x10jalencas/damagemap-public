#!/usr/bin/env python3
"""H3 (Eaton pilot): does LiDAR height loss find buildings DamageMap wrongly calls undamaged, including ones other signals miss?
Written before the measurements existed. Primary score: share of the outline that lost more than 2 m. It is only used as evidence
AGAINST 'undamaged'; no height loss is never read as proof of survival. One fixed fusion: equal-weight ranks of LiDAR and flip."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import deploy as dp, spatial as sp, harness as h

OUT = h.ROOT / "results/deploy"
m = pd.read_csv(dp.D / "eaton/lidar_out/building_measurements.csv").set_index("building")
d = dp.load("eaton"); n = len(d["pred"]); every = np.arange(n)
m = m.reindex(every); usable = m.usable.fillna(False).astype(bool).values
inpilot = m.cells.notna().values
nb, _, _ = dp.neighbour_score(d, np.ones(n, bool))
F = h.load("eaton"); tent = d["inv"].old_index.map(pd.Series(np.load(h.ROOT / "results/scores/tent__eaton.npy"), index=F["index"])).values.astype(float)
z = np.load(dp.D / "eaton/pred_alt.npz"); alt = sp.from_logits(np.nan_to_num(z["logits"].astype(np.float64)))
second = np.where(z["status"] == "ok", h.against(d["pred"], alt["p_dam"]), np.nan)
funnel = dict(buildings_in_square=int(inpilot.sum()), usable_measurement=int(usable.sum()), evaluable=int((usable & d["common"]).sum()),
              matched_in_square=int((inpilot & d["common"]).sum()))
for t, name in ((1, "destroyed"), (0, "no_damage")):
    g = inpilot & d["common"] & (d["truth"] == t); funnel[f"usable_share_{name}"] = float(usable[g].mean())
pd.DataFrame([funnel]).to_csv(OUT / "lidar_funnel.csv", index=False)

E = usable & d["common"]; truth = d["truth"][E].astype(int); pred = d["pred"][E]; y = (pred != truth).astype(int)
loss_share = m.loss_share.values[E]; median_loss = m.median_loss.values[E]
phys = pd.DataFrame(dict(truth=np.where(truth == 1, "destroyed", "no damage"), predicted=np.where(pred == 1, "damaged", "undamaged"), loss_share=loss_share, median_loss=median_loss,
                         q90_loss=m.q90_loss.values[E], height_pre=m.height_pre.values[E]))
phys.groupby(["truth", "predicted"]).agg(["median", "count"]).to_csv(OUT / "lidar_by_truth.csv")
S = {"LiDAR: share of roof lost >2 m": loss_share, "LiDAR: median height loss": median_loss, "confidence": d["conf_score"][E], "flip/rotate": d["flip"][E], "neighbours": nb[E], "TENT adaptation": tent[E]}
U = pred == 0; yu = y[U]
S["LiDAR + flip (fixed)"] = sp.fuse(loss_share, d["flip"][E], pred, True)
bid = sp.blocks(d["P"][E][U], 250); mult = sp.multiplicities(bid, 1000)
zero = np.zeros(U.sum(), int)
def cap(s, b=.10, c=None):
    c = np.ones(len(yu)) if c is None else c
    return (sp.Ranking(s, zero, False).select(b, c) * c * yu).sum() / (c * yu).sum()
rows = []
for name, s in S.items():
    su = s[U]; r = dict(method=name, predicted_undamaged=int(U.sum()), missed_damage=int(yu.sum()), AUROC=roc_auc_score(yu, su))
    for b in (.05, .10, .20): r[f"capture@{int(b*100)}"] = cap(su, b)
    for ref in ("flip/rotate", "TENT adaptation"):
        v = [cap(su, .10, c) - cap(S[ref][U], .10, c) for c in mult if (c * yu).sum() > 0]
        r[f"minus {ref} @10"] = cap(su) - cap(S[ref][U]); r["lo " + ref], r["hi " + ref] = np.percentile(v, [2.5, 97.5])
    rows.append(r)
R = pd.DataFrame(rows); R.to_csv(OUT / "lidar_missed_damage.csv", index=False)

full = []
mixed = S["flip/rotate"].copy(); mixed[U] = S["LiDAR + flip (fixed)"][U]
for name, s in (("flip/rotate", S["flip/rotate"]), ("flip, with LiDAR added for predicted-undamaged", mixed), ("flip+neighbours", sp.fuse(d["flip"][E], nb[E], pred, True))):
    full.append(dict(method=name, buildings=len(y), errors=int(y.sum()), **{k: v for k, v in sp.metrics(s, y, pred, True).items() if k.startswith("capture")}))
pd.DataFrame(full).to_csv(OUT / "lidar_full_population.csv", index=False)

w = {k: sp.Ranking(S[k][U], zero, False).select(.10, np.ones(len(yu))) for k in S}
groups = {"all missed damage": yu == 1, "high-confidence (>=0.97)": (yu == 1) & (d["confidence"][E][U] >= .97),
          "spatially supported (neighbours side with the wrong answer)": (yu == 1) & (nb[E][U] < .5),
          "missed by flip, neighbours AND TENT at 10%": (yu == 1) & (w["flip/rotate"] < .5) & (w["neighbours"] < .5) & (w["TENT adaptation"] < .5)}
G = [dict(group=g, errors=int(k.sum()), found_by_lidar_at_10=float(w["LiDAR: share of roof lost >2 m"][k].sum()), median_loss_share=float(np.median(loss_share[U][k])) if k.any() else np.nan,
          share_with_loss_over_half_roof=float((loss_share[U][k] > .5).mean()) if k.any() else np.nan) for g, k in groups.items()]
G.append(dict(group="correctly called undamaged (reference)", errors=int((yu == 0).sum()), median_loss_share=float(np.median(loss_share[U][yu == 0])), share_with_loss_over_half_roof=float((loss_share[U][yu == 0] > .5).mean())))
pd.DataFrame(G).to_csv(OUT / "lidar_hard_cases.csv", index=False)

sub = np.isfinite(second[E][U])
if sub.sum() > 100 and yu[sub].sum() >= 10:
    z2 = np.zeros(sub.sum(), int); rr = []
    for name, s in (("LiDAR: share of roof lost >2 m", loss_share[U][sub]), ("second image", second[E][U][sub]), ("flip/rotate", d["flip"][E][U][sub])):
        rr.append(dict(method=name, n=int(sub.sum()), missed_damage=int(yu[sub].sum()), AUROC=roc_auc_score(yu[sub], s), capture10=(sp.Ranking(s, z2, False).select(.10, np.ones(sub.sum())) * yu[sub]).sum() / yu[sub].sum()))
    pd.DataFrame(rr).to_csv(OUT / "lidar_vs_second_image.csv", index=False); print(pd.DataFrame(rr).round(3).to_string(index=False))
pd.set_option("display.width", 250)
print(funnel); print(phys.groupby(["truth", "predicted"])[["loss_share", "median_loss"]].agg(["median", "count"]).round(2).to_string())
print(R.round(3).to_string(index=False)); print(pd.DataFrame(full).round(3).to_string(index=False)); print(pd.DataFrame(G).round(3).to_string(index=False))
