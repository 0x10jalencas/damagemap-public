#!/usr/bin/env python3
"""Audit and mechanism study of neighbour disagreement as a review signal. No network is trained or run (cached logits only).
Development fires: Eaton, Palisades, Maui.
Usage: python scripts/19_spatial_study.py [--boot 1000]"""
import argparse, sys, warnings
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h
from damagemap_review import spatial as sp

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("--boot", type=int, default=1000); args = ap.parse_args()
OUT = h.ROOT / "results/spatial"; OUT.mkdir(parents=True, exist_ok=True)
K, SEEDS = 10, range(30)
logit = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))

def prepare(D):
    nb, dist = sp.neighbours(D, k=K)                              # every building with a chip, labels play no part
    D["nb"], D["dist"] = nb, dist
    D["scores"] = {"confidence": D["conf_score"], "flip/rotate": D["flip"],
                   "neighbours (soft)": sp.disagreement(D, nb, D["p_dam"]), "neighbours (hard)": sp.disagreement(D, nb, D["pred"].astype(float))}
    D["eval"] = ~np.isnan(D["truth"]); D["y"] = np.where(D["eval"], (D["pred"] != np.nan_to_num(D["truth"])).astype(int), 0)
    return D

def scored(D, stratified):
    """all methods for one ranking mode, restricted to the evaluation rows (fusions use label-free ranks over all chips)"""
    S = dict(D["scores"])
    for name, a, b in (("flip + neighbours", "flip/rotate", "neighbours (soft)"), ("confidence + neighbours", "confidence", "neighbours (soft)"),
                       ("flip + neighbours (hard)", "flip/rotate", "neighbours (hard)")):
        S[name] = sp.fuse(D["scores"][a], D["scores"][b], D["pred"], stratified)
    return {k: v[D["eval"]] for k, v in S.items()}

def oracle(D):
    nb, _ = sp.neighbours(D, pool=D["eval"], k=K)
    return sp.disagreement(D, nb, np.nan_to_num(D["truth"])), nb

def audit(fire, D):
    e = D["eval"]; y = D["y"][e]; pr = D["pred"]
    uniq = len(np.unique(np.round(D["P"] / 1.0), axis=0)) if "sid" not in D else len(np.unique(D["sid"]))
    row = {"fire": fire, "rows in source file": D["total_rows"], "valid chips": D["n_chips"], "unique buildings (1 m)" if "sid" not in D else "unique buildings (1 m)": uniq,
           "with binary reference label": int(e.sum()), "intermediate / no label (used as neighbours, not scored)": int((~e).sum()),
           "predicted damaged (chips)": int(pr.sum()), "predicted undamaged (chips)": int((1 - pr).sum()), "errors": int(y.sum()),
           "missed damage": int(((pr[e] == 0) & (y == 1)).sum()), "false alarms": int(((pr[e] == 1) & (y == 1)).sum()),
           "prediction matches stored run": round(D["agreement"], 5), "blocks 500m": int(sp.blocks(D["P"][e], 500).max() + 1),
           "blocks 750m": int(sp.blocks(D["P"][e], 750).max() + 1), "blocks 1500m": int(sp.blocks(D["P"][e], 1500).max() + 1),
           "median distance to 10th neighbour (m)": round(float(np.median(D["dist"][:, -1])), 1)}
    return row

def main_results(fire, D):
    e = D["eval"]; y, pr = D["y"][e], D["pred"][e]; rows = []
    orc, _ = oracle(D)
    for mode in (False, True):
        S = scored(D, mode); S["ORACLE: true-label neighbours (diagnostic)"] = orc[e]
        for name, s in S.items():
            rows.append(dict(fire=fire, ranking="per predicted class" if mode else "global list", method=name, **sp.metrics(s, y, pr, mode)))
    return rows

def bootstrap(fire, D):
    e = D["eval"]; y, pr = D["y"][e], D["pred"][e]; rows = []
    pairs = [("neighbours (soft)", "confidence"), ("neighbours (soft)", "flip/rotate"), ("flip + neighbours", "flip/rotate"), ("flip + neighbours", "confidence"),
             ("confidence + neighbours", "confidence"), ("flip/rotate", "confidence"), ("flip + neighbours (hard)", "flip + neighbours")]
    for block in (500, 750, 1500):
        bid = sp.blocks(D["P"][e], block); C = sp.multiplicities(bid, args.boot); C = [c for c in C if (c * y).sum() >= 10]
        for mode in (False, True):
            S = scored(D, mode); names = {n for p in pairs for n in p}; R = {n: sp.Ranking(S[n], pr, mode) for n in names}
            val = {}
            for n in names:
                v = []
                for c in C:
                    row = [((R[n].select(b, c) * c) * y).sum() / (c * y).sum() for b in sp.BUDGETS]
                    if not mode and block == 750: row.append(roc_auc_score(y, S[n], sample_weight=c))
                    v.append(row)
                val[n] = np.array(v)
            for a, b in pairs:
                diff = val[a] - val[b]; point = {m: sp.metrics(S[m], y, pr, mode) for m in (a, b)}
                for j, bud in enumerate(sp.BUDGETS):
                    t = f"capture@{int(bud*100)}"
                    rows.append(dict(fire=fire, block_m=block, blocks=int(bid.max() + 1), ranking="per class" if mode else "global", a=a, b=b, metric=t,
                                     diff=point[a][t] - point[b][t], lo=np.percentile(diff[:, j], 2.5), hi=np.percentile(diff[:, j], 97.5)))
                if not mode and block == 750:
                    rows.append(dict(fire=fire, block_m=block, blocks=int(bid.max() + 1), ranking="global", a=a, b=b, metric="AUROC",
                                     diff=point[a]["AUROC"] - point[b]["AUROC"], lo=np.percentile(diff[:, -1], 2.5), hi=np.percentile(diff[:, -1], 97.5)))
    return rows

def controls(fire, D):
    e = D["eval"]; y, pr = D["y"][e], D["pred"][e]; rows = []
    def add(kind, seed, nb_score):
        for mode in (False, True):
            f = sp.fuse(D["scores"]["flip/rotate"], nb_score, D["pred"], mode)
            for method, s in (("neighbours alone", nb_score), ("flip + neighbours", f)):
                m = sp.metrics(s[e], y, pr, mode)
                rows.append(dict(fire=fire, kind=kind, seed=seed, ranking="per class" if mode else "global", method=method, capture10=m["capture@10"], capture5=m["capture@5"],
                                 auroc=m.get("AUROC", np.nan)))
    add("real neighbours", 0, D["scores"]["neighbours (soft)"])
    for s in SEEDS: add("random same-fire neighbours", s, sp.disagreement(D, sp.random_neighbours(D, s, K), D["p_dam"]))
    for min_m in (20, 50):
        add(f"real, ignoring within {min_m} m", 0, sp.disagreement(D, sp.neighbours(D, k=K, exclude_m=min_m)[0], D["p_dam"]))
    return rows

def conditional(fire, D):
    e = D["eval"]; y, pr = D["y"][e], D["pred"][e]; s = D["scores"]["neighbours (soft)"][e]; conf = D["confidence"][e]
    base = np.c_[pr, logit(D["doubt0"][e]), logit(D["flip"] [e])]; full = np.c_[base, logit(s)]
    z = lambda X: (X - X.mean(0)) / (X.std(0) + 1e-12)
    coef = lambda c: LogisticRegression(C=1e6, max_iter=5000).fit(z(full), y, sample_weight=c).coef_[0, -1]
    bid = sp.blocks(D["P"][e], 750); boot = [coef(c) for c in sp.multiplicities(bid, 200) if (c * y).sum() >= 10]
    fold = (np.random.RandomState(0).permutation(bid.max() + 1) % 5)[bid]; out = {}
    for name, X in (("base", base), ("plus", full)):
        p = np.zeros(len(y))
        for k in range(5): p[fold == k] = LogisticRegression(C=1e6, max_iter=5000).fit(z(X)[fold != k], y[fold != k]).predict_proba(z(X)[fold == k])[:, 1]
        out[name] = (roc_auc_score(y, p), log_loss(y, p))
    reg = dict(fire=fire, neighbour_coef_std=coef(np.ones(len(y))), lo=np.percentile(boot, 2.5), hi=np.percentile(boot, 97.5),
               cv_AUROC_without=out["base"][0], cv_AUROC_with=out["plus"][0], cv_logloss_without=out["base"][1], cv_logloss_with=out["plus"][1])
    strata = []
    bins = [0, .1, .3, .5, .7, 1.0001]
    for cls, cname in ((0, "predicted undamaged"), (1, "predicted damaged")):
        for cm, bname in ((conf >= .97, "confidence >= 0.97"), (conf < .97, "confidence < 0.97")):
            m = (pr == cls) & cm
            if m.sum() == 0: continue
            auc = roc_auc_score(y[m], s[m]) if 0 < y[m].sum() < m.sum() else np.nan
            for lo, hi in zip(bins[:-1], bins[1:]):
                mm = m & (s >= lo) & (s < hi)
                strata.append(dict(fire=fire, predicted=cname, confidence_band=bname, neighbour_disagreement=f"{lo:.1f}-{min(hi,1):.1f}", buildings=int(mm.sum()),
                                   errors=int(y[mm].sum()), error_rate=y[mm].mean() if mm.sum() else np.nan, stratum_AUROC_of_neighbours=auc))
    return reg, strata

def failures(fire, D):
    e = D["eval"]; y, pr, t = D["y"][e], D["pred"][e], D["truth"][e].astype(int); S = scored(D, True)
    meth = ["confidence", "flip/rotate", "neighbours (soft)", "flip + neighbours"]; c = np.ones(len(y))
    sel = {m: sp.Ranking(S[m], pr, True).select(.10, c) for m in meth}
    nbp = D["pred"][D["nb"]].mean(1)[e]; dist = np.median(D["dist"], 1)[e]
    from scipy.spatial import cKDTree
    density = np.zeros(len(D["pred"]))
    for g in np.unique(D["group"]):
        m = D["group"] == g; tree = cKDTree(D["P"][m]); density[m] = tree.query_ball_point(D["P"][m], 100.0, return_length=True) - 1
    density = density[e]
    strata = []
    for name, v, edges, labels in (("share of neighbours predicted damaged", nbp, [0, .1, .3, .7, .9, 1.01], ["0-0.1", "0.1-0.3", "0.3-0.7", "0.7-0.9", "0.9-1"]),
                                   ("neighbourhood homogeneity", np.abs(nbp - .5) * 2, [0, .4, .8, 1.01], ["mixed", "leaning", "homogeneous"]),
                                   ("median neighbour distance", dist, [0, 25, 50, 100, 1e9], ["<25 m", "25-50 m", "50-100 m", ">100 m"]),
                                   ("buildings within 100 m", density, [0, 5, 15, 30, 1e9], ["0-4", "5-14", "15-29", "30+"])):
        for lo, hi, lab in zip(edges[:-1], edges[1:], labels):
            m = (v >= lo) & (v < hi)
            row = dict(fire=fire, stratifier=name, stratum=lab, buildings=int(m.sum()), errors=int(y[m].sum()), error_rate=y[m].mean() if m.sum() else np.nan)
            for mm in meth:
                row[f"errors reviewed: {mm}"] = (sel[mm][m] * y[m]).sum() / y[m].sum() if y[m].sum() else np.nan
                row[f"AUROC: {mm}"] = roc_auc_score(y[m], S[mm][m]) if 0 < y[m].sum() < m.sum() else np.nan
            strata.append(row)
    _, lnb = oracle(D); tn = np.nan_to_num(D["truth"])[lnb].mean(1)[e]; nbdis = D["scores"]["neighbours (hard)"][e]; conf = D["confidence"][e]
    groups = {"correct isolated survivor (intact, >=80% of neighbours destroyed)": (t == 0) & (tn >= .8) & (y == 0),
              "correct isolated destroyed (destroyed, <=20% of neighbours destroyed)": (t == 1) & (tn <= .2) & (y == 0),
              "ERROR on an isolated building (truth differs from >=80% of neighbours)": (np.where(t == 1, 1 - tn, tn) >= .8) & (y == 1),
              "error that AGREES with neighbouring predictions (disagreement < 0.5)": (y == 1) & (nbdis < .5),
              "high-confidence error (>= 0.97)": (y == 1) & (conf >= .97)}
    cats = [dict(fire=fire, group=g, buildings=int(m.sum()), **{f"reviewed at 10%: {mm}": sel[mm][m].mean() if m.sum() else np.nan for mm in meth}) for g, m in groups.items()]
    odd = nbdis >= .8
    cats.append(dict(fire=fire, group=f"of {int(odd.sum())} buildings disagreeing with >=80% of neighbours: share that are classifier errors", buildings=int(odd.sum()),
                     **{"reviewed at 10%: neighbours (soft)": y[odd].mean() if odd.sum() else np.nan}))
    got = {m: (sel[m] >= .5) & (y == 1) for m in meth}
    over = [dict(fire=fire, method=m, errors_found=int(got[m].sum()), found_by_no_other=int((got[m] & ~np.any([got[o] for o in meth if o != m and not (m == "neighbours (soft)" and o == "flip + neighbours") and not (m == "flip/rotate" and o == "flip + neighbours")], axis=0)).sum())) for m in meth]
    a, b, d = got["confidence"], got["flip/rotate"], got["neighbours (soft)"]
    over.append(dict(fire=fire, method="venn (confidence, flip, neighbours)", errors_found=int((a | b | d).sum()), found_by_no_other=int((d & ~a & ~b).sum()),
                     only_confidence=int((a & ~b & ~d).sum()), only_flip=int((b & ~a & ~d).sum()), only_neighbours=int((d & ~a & ~b).sum()), all_three=int((a & b & d).sum()),
                     missed_by_all=int((y == 1).sum() - (a | b | d).sum())))
    return strata, cats, over

def plots(fires, out, tag):
    n = len(fires); fig, ax = plt.subplots(2, n, figsize=(4.2 * n, 7), squeeze=False)
    budgets = np.linspace(.005, .3, 60)
    for col, (fire, D) in enumerate(fires.items()):
        e = D["eval"]; y, pr = D["y"][e], D["pred"][e]
        for row, mode in enumerate((False, True)):
            S = scored(D, mode); c = np.ones(len(y))
            for m, st in (("confidence", "k-"), ("flip/rotate", "C0-"), ("neighbours (soft)", "C2-"), ("flip + neighbours", "C1-")):
                r = sp.Ranking(S[m], pr, mode); ax[row, col].plot(budgets, [(r.select(b, c) * y).sum() / y.sum() for b in budgets], st, label=m)
            ax[row, col].plot([0, .3], [0, .3], ":", color="gray", label="random"); ax[row, col].set_title(f"{fire}: {'per class' if mode else 'global list'}", fontsize=10)
            ax[row, col].set_ylim(0, 1); ax[row, col].set_xlabel("share reviewed")
    ax[0, 0].legend(fontsize=8); ax[0, 0].set_ylabel("share of errors found"); ax[1, 0].set_ylabel("share of errors found")
    fig.tight_layout(); fig.savefig(out / f"capture_curves{tag}.png", dpi=130); plt.close(fig)
    fig, ax = plt.subplots(1, n, figsize=(4.2 * n, 3.6), squeeze=False)
    for col, (fire, D) in enumerate(fires.items()):
        e = D["eval"]; y, pr = D["y"][e], D["pred"][e]; s = D["scores"]["neighbours (soft)"][e]; conf = D["confidence"][e]; bins = np.array([0, .1, .3, .5, .7, 1.0001])
        for cls, color in ((0, "C3"), (1, "C0")):
            for cm, st in ((conf >= .97, "-"), (conf < .97, "--")):
                xs, ys = [], []
                for lo, hi in zip(bins[:-1], bins[1:]):
                    m = (pr == cls) & cm & (s >= lo) & (s < hi)
                    if m.sum() >= 15: xs.append((lo + min(hi, 1)) / 2); ys.append(y[m].mean())
                ax[0, col].plot(xs, ys, color + st, marker="o", ms=3, label=f"pred {'undamaged' if cls == 0 else 'damaged'}, conf {'>=' if st == '-' else '<'} .97")
        ax[0, col].set_title(fire, fontsize=10); ax[0, col].set_xlabel("neighbour disagreement"); ax[0, col].set_ylim(0, 1)
    ax[0, 0].set_ylabel("error rate (bins with >= 15 buildings)"); ax[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / f"conditional_error{tag}.png", dpi=130); plt.close(fig)

def control_plot(R, out, tag):
    R = R[(R.ranking == "per class")]; fires = list(R.fire.unique())
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    for a, method in zip(ax, ("neighbours alone", "flip + neighbours")):
        for i, fire in enumerate(fires):
            d = R[(R.fire == fire) & (R.method == method)]
            rnd = d[d.kind == "random same-fire neighbours"].capture10
            a.scatter(rnd, np.full(len(rnd), i) + np.random.RandomState(i).uniform(-.12, .12, len(rnd)), s=12, color="gray", label="random neighbours (30 seeds)" if i == 0 else None)
            a.scatter(d[d.kind == "real neighbours"].capture10, [i], s=70, marker="D", color="C1", label="real neighbours" if i == 0 else None)
        a.set_yticks(range(len(fires))); a.set_yticklabels(fires); a.set_title(method + ": capture at 10% (per class)", fontsize=10); a.set_xlim(0, 1)
    ax[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(out / f"negative_control{tag}.png", dpi=130); plt.close(fig)

def run(fires, out, tag):
    out.mkdir(parents=True, exist_ok=True)
    A, M, B, C, Rg, St, Fs, Fc, Fo = ([] for _ in range(9))
    for fire, D in fires.items():
        prepare(D); A.append(audit(fire, D)); M += main_results(fire, D); B += bootstrap(fire, D); C += controls(fire, D)
        r, s = conditional(fire, D); Rg.append(r); St += s; a, b, c = failures(fire, D); Fs += a; Fc += b; Fo += c
        print(fire, "done", flush=True)
    for name, rows in (("audit", A), ("main", M), ("bootstrap", B), ("controls", C), ("logistic", Rg), ("conditional_strata", St),
                       ("failure_strata", Fs), ("failure_groups", Fc), ("overlap", Fo)):
        pd.DataFrame(rows).to_csv(out / f"{name}{tag}.csv", index=False)
    plots(fires, out, tag); control_plot(pd.DataFrame(C), out, tag)

run({f: sp.load_all(f) for f in h.FIRES}, OUT, "")
