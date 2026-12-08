#!/usr/bin/env python3
"""H2 (Palisades): does a second acquisition expose errors that flips/rotations of the first image cannot?
Predictions under review: the original (19 Jan WV02, frozen). Second pass: 16 Jan GE01, chosen on coverage and metadata only.
Fixed before results: one fusion = equal-weight percentile ranks of (second-pass probability against, flip); capture@10 per predicted class."""
import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import deploy as dp, spatial as sp, harness as h

FIRE = sys.argv[1] if len(sys.argv) > 1 else "palisades"          # eaton = added replication where the original image is sharp (14 Jan WV03 vs 10 Jan GE01)
OUT = h.ROOT / "results/deploy" / ("" if FIRE == "palisades" else "eaton_replication"); OUT.mkdir(exist_ok=True); d = dp.load(FIRE)
z = np.load(dp.D / f"{FIRE}/pred_alt.npz"); alt = sp.from_logits(np.nan_to_num(z["logits"].astype(np.float64))); alt_ok = z["status"] == "ok"
nb_all, _, _ = dp.neighbour_score(d, np.ones(len(d["pred"]), bool))
E = d["common"] & alt_ok
y = (d["pred"][E] != d["truth"][E]).astype(int); pred = d["pred"][E]; flip = d["flip"][E]; conf = d["conf_score"][E]; nb = nb_all[E]
other = h.against(pred, alt["p_dam"][E]); hard = (alt["pred"][E] != pred).astype(float)
S = {"confidence": conf, "flip/rotate": flip, "neighbours": nb, "second pass probability": other, "second pass hard disagreement": hard,
     "second pass + flip (predefined)": sp.fuse(other, flip, pred, True)}
c1 = np.ones(len(y)); bid = sp.blocks(d["P"][E], 750); mult = sp.multiplicities(bid, 1000)
sel = lambda s, b=.10, c=c1: sp.Ranking(s, pred, True).select(b, c)
rows = [dict(method=m, n=len(y), errors=int(y.sum()), **sp.metrics(s, y, pred, True)) for m, s in S.items()]
pd.DataFrame(rows).to_csv(OUT / "cross_metrics.csv", index=False)
diffs = []
for plus, minus in (("second pass + flip (predefined)", "flip/rotate"), ("second pass probability", "flip/rotate"), ("second pass probability", "confidence")):
    for b in (.05, .10, .20):
        v = [(sel(S[plus], b, c) * c * y).sum() / (c * y).sum() - (sel(S[minus], b, c) * c * y).sum() / (c * y).sum() for c in mult]
        lo, hi = np.percentile(v, [2.5, 97.5]); diffs.append(dict(plus=plus, minus=minus, budget=b, difference=((sel(S[plus], b) - sel(S[minus], b)) * y).sum() / y.sum(), lo=lo, hi=hi))
pd.DataFrame(diffs).to_csv(OUT / "cross_differences.csv", index=False)

w = {m: sel(s) for m, s in S.items()}
ex = []
for m in ("second pass probability", "second pass + flip (predefined)", "neighbours"):
    ex.append(dict(method=m, against="flip/rotate", errors_found=(w[m] * y).sum(), only_this=(np.clip(w[m] - w["flip/rotate"], 0, 1) * y).sum(),
                   only_flip=(np.clip(w["flip/rotate"] - w[m], 0, 1) * y).sum(), both=(np.minimum(w[m], w["flip/rotate"]) * y).sum()))
views_agree = (d["doubt"] if "doubt" in d else None)
L = np.load(h.ROOT / f"data/emb/{FIRE}_tta.npz"); pos = {int(i): n for n, i in enumerate(L["index"])}
V = np.stack([L["resnet"][pos[int(o)]][:8] for o in d["inv"].old_index.values[E]]); vp = (V[:, :, 1] > V[:, :, 0]).astype(int)
unanimous = (vp == pred[:, None]).all(1)
tail = []
for name, m in (("all buildings", np.ones(len(y), bool)), ("original confidence >= 0.97", d["confidence"][E] >= .97), ("all 8 flips/rotations agree", unanimous)):
    row = dict(subset=name, n=int(m.sum()), errors=int(y[m].sum()), error_rate=y[m].mean(), second_pass_disagrees_on_errors=hard[m & (y == 1)].mean(),
               second_pass_disagrees_on_correct=hard[m & (y == 0)].mean(), share_of_disagreements_that_are_errors=y[m & (hard == 1)].mean())
    for k in S: row[f"found@10 {k}"] = (w[k][m] * y[m]).sum() / y[m].sum()
    tail.append(row)
pd.DataFrame(ex).to_csv(OUT / "cross_overlap.csv", index=False); pd.DataFrame(tail).to_csv(OUT / "cross_hard_cases.csv", index=False)

by_truth = [dict(truth=n, n=int((d["truth"][E] == t).sum()), predictions_differ=hard[d["truth"][E] == t].mean(), original_error=y[d["truth"][E] == t].mean(),
                 second_pass_error=(alt["pred"][E] != d["truth"][E])[d["truth"][E] == t].mean()) for t, n in ((1, "destroyed"), (0, "no damage"))]
pd.DataFrame(by_truth).to_csv(OUT / "cross_by_truth.csv", index=False)

M = (d["state"] == "matched")
cov = dict(inventory=len(M), original_has_prediction=int(d["has"].sum()), second_has_prediction=int(alt_ok.sum()), either=int((d["has"] | alt_ok).sum()), second_only=int((alt_ok & ~d["has"]).sum()))
extra = M & alt_ok & ~d["has"]; both = M & alt_ok & d["has"]
cov.update(matched_only_in_second=int(extra.sum()), second_pass_error_on_those=float((alt["pred"][extra] != d["truth"][extra]).mean()), share_destroyed_on_those=float(d["truth"][extra].mean()),
           second_pass_error_on_common=float((alt["pred"][both] != d["truth"][both]).mean()), original_error_on_common=float((d["pred"][both] != d["truth"][both]).mean()))
pd.DataFrame([cov]).to_csv(OUT / "cross_coverage.csv", index=False)

# diagnostic sheet: random buildings where the two passes disagree (fixed seed), first image | second image
new = np.load(dp.D / f"{FIRE}/pred_original.npz")["chips"]; ids = np.where(E)[0]
rng = np.random.RandomState(0); pick = rng.choice(np.where(hard == 1)[0], 12, replace=False)
fig, ax = plt.subplots(6, 4, figsize=(8, 12.5))
for a, k in enumerate(pick):
    i = ids[k]
    for j, (im, t) in enumerate(((new[i], "19 Jan" if FIRE == "palisades" else "10 Jan"), (z["chips"][i], "16 Jan" if FIRE == "palisades" else "14 Jan"))):
        p = ax[a // 2, (a % 2) * 2 + j]; p.imshow(im); p.axis("off")
        said = (d["pred"][i] if j == 0 else alt["pred"][i]); p.set_title(f"{t}: {'damaged' if said else 'undamaged'}" + (f"\nref: {'destroyed' if d['truth'][i] else 'no damage'}" if j == 0 else ""), fontsize=8)
plt.tight_layout(); plt.savefig(h.ROOT / f"docs/deploy/plots/two_passes_{FIRE}.png", dpi=120)
def quality(chips):
    g = chips[ids].astype(float).mean(3); lap = np.abs(4 * g[:, 1:-1, 1:-1] - g[:, :-2, 1:-1] - g[:, 2:, 1:-1] - g[:, 1:-1, :-2] - g[:, 1:-1, 2:])
    return dict(contrast=float(np.median(g.std((1, 2)))), sharpness=float(np.median(lap.mean((1, 2)))), brightness=float(np.median(g.mean((1, 2)))))
q = pd.DataFrame([dict(image="original", **quality(new)), dict(image="second", **quality(z["chips"]))]); q.to_csv(OUT / "cross_image_quality.csv", index=False); print(q.round(2).to_string(index=False))
pd.set_option("display.width", 250)
print(pd.DataFrame(rows)[["method", "n", "errors", "capture@5", "capture@10", "capture@20", "AUROC_pred_undamaged", "AUROC_pred_damaged"]].round(3).to_string(index=False))
for t in (diffs, ex, tail, by_truth, [cov]): print(); print(pd.DataFrame(t).round(3).T.to_string() if len(t) <= 3 else pd.DataFrame(t).round(3).to_string(index=False))
