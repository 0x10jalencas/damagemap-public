#!/usr/bin/env python3
"""Eaton -> Palisades transfer. Everything is fit on Eaton (spatial-block train/val), then frozen and scored on Palisades.
Eaton val rows are scored the same way for an in-domain comparison. 'ORACLE' uses Palisades labels (5-fold spatial CV) as a ceiling.
Higher score = more likely DamageMap is wrong. Usage:
python scripts/05_transfer.py data/eaton-2025 data/emb/eaton.npz data/palisades-2025 data/emb/palisades.npz results/transfer [--R 10] [--boot 300]
"""
import argparse, os, warnings
import numpy as np, pandas as pd, torch
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
for n in ("eaton_dir", "eaton_emb", "pal_dir", "pal_emb", "out"): ap.add_argument(n)
ap.add_argument("--R", type=int, default=10); ap.add_argument("--boot", type=int, default=300); ap.add_argument("--block", type=float, default=750.0)
ap.add_argument("--names", default="eaton,palisades")
a = ap.parse_args()
SRC, TGT = a.names.split(",")
SV = SRC + "_val"
ORC = f"ORACLE stack ({TGT.title()} labels, 5-fold)"
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KS = (1, 5, 10, 20, 50, 100, 200)

def load(fire_dir, emb, labels):
    z = np.load(emb); d = pd.read_csv(os.path.join(fire_dir, labels)).set_index("INDEX").reindex(z["index"])
    keep = d.DAMAGE.isin(["No Damage", "Destroyed (>50%)"]).values
    d = d[keep].reset_index(); lg = z["logits"][keep].astype(np.float64); m = lg[:, 1] - lg[:, 0]
    pred = (m > 0).astype(int); truth = (d.DAMAGE == "Destroyed (>50%)").values.astype(int); p = 1 / (1 + np.exp(-m))
    lat0 = d.LATITUDE.mean(); X = d.LONGITUDE.values * np.cos(np.radians(lat0)) * 111320; Y = d.LATITUDE.values * 110540
    bid = pd.factorize(pd.Series(np.floor(X / a.block).astype(int).astype(str) + "_" + np.floor(Y / a.block).astype(int).astype(str)))[0]
    return dict(dm=z["dm"][keep].astype(np.float64), dino=z["dino_cls"][keep].astype(np.float64), margin=np.abs(m),
                pred=pred, y=(pred != truth).astype(int), conf=np.maximum(p, 1 - p), bid=bid)

def sub(D, mask): return {k: v[mask] for k, v in D.items()}
def l2(x): return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)

def knn_kth(ref, q, k, self_in_ref=False):
    r = torch.tensor(ref, dtype=torch.float32, device=dev); qq = torch.tensor(q, dtype=torch.float32, device=dev)
    return torch.cdist(qq, r).topk(k + 1 if self_in_ref else k, largest=False).values[:, -1].cpu().numpy()

def metrics(s, yy, conf, pred):
    out = {}; n = len(yy); P = yy.mean()
    out["AUROC"] = roc_auc_score(yy, s); out["AUPRn"] = (average_precision_score(yy, s) - P) / (1 - P)
    o = np.argsort(-s, kind="stable")
    for b in (.05, .1, .2): out[f"cap@{int(b*100)}"] = yy[o[:int(round(b * n))]].sum() / yy.sum()
    for nm, m in (("tail", conf >= 0.97), ("predU", pred == 0), ("predD", pred == 1)):
        ys, ss = yy[m], s[m]
        if 3 <= ys.sum() < len(ys):
            out[f"AUROC_{nm}"] = roc_auc_score(ys, ss); oo = np.argsort(-ss, kind="stable")
            out[f"cap10_{nm}"] = ys[oo[:int(round(.1 * len(ys)))]].sum() / ys.sum()
        else: out[f"AUROC_{nm}"] = out[f"cap10_{nm}"] = np.nan
    return out

labels = lambda d: "inference_predictions.csv" if os.path.exists(os.path.join(d, "inference_predictions.csv")) else "wildfire_ALL.csv"
E = load(a.eaton_dir, a.eaton_emb, labels(a.eaton_dir)); P = load(a.pal_dir, a.pal_emb, labels(a.pal_dir))   # E = source, P = target
print(f"{SRC} n={len(E['y'])} errors={E['y'].sum()} | {TGT} n={len(P['y'])} errors={P['y'].sum()} "
      f"(misses={int(((P['y']==1)&(P['pred']==0)).sum())}, false alarms={int(((P['y']==1)&(P['pred']==1)).sum())})")
nbE = E["bid"].max() + 1
mk = lambda C: LogisticRegression(C=C, max_iter=2000)

def stack_fit(cols_tr, y, cols_by_t):
    sc = StandardScaler().fit(np.c_[tuple(cols_tr)]); lr = LogisticRegression(max_iter=1000).fit(sc.transform(np.c_[tuple(cols_tr)]), y)
    return {t: lr.decision_function(sc.transform(np.c_[tuple(c)])) for t, c in cols_by_t.items()}

rows, keep_rep0 = [], None
for rep in range(a.R):
    perm = np.random.RandomState(rep).permutation(nbE); ntr = int(.8 * nbE)
    fold = np.zeros(nbE, int); fold[perm[ntr:]] = 1
    f = fold[E["bid"]]; Et, Ev = sub(E, f == 0), sub(E, f == 1)
    Tg = {SV: Ev, TGT: P}
    S = {t: {"confidence": -T["margin"]} for t, T in Tg.items()}
    probe, probe_oof, ktr = {}, {}, {}
    for en in ("dm", "dino"):
        Xtr = Et[en]; ref = l2(Xtr)
        ks = {t: {k: knn_kth(ref, l2(T[en]), k) for k in KS} for t, T in Tg.items()}
        kb = max(KS, key=lambda k: roc_auc_score(Ev["y"], ks[SV][k]))
        for t in Tg: S[t][f"knn10_{en}"] = ks[t][10]; S[t][f"knn_tuned_{en}"] = ks[t][kb]
        if en == "dm":
            ktr[en] = knn_kth(ref, ref, 10, self_in_ref=True)
            for t, T in Tg.items(): S[t]["knn_self_dm (target only, no Eaton)"] = knn_kth(l2(T[en]), l2(T[en]), 10, self_in_ref=True)
        mu = {c: Xtr[Et["pred"] == c].mean(0) for c in (0, 1)}
        Pm = LedoitWolf().fit(np.vstack([Xtr[Et["pred"] == c] - mu[c] for c in (0, 1)])).precision_
        sc = StandardScaler().fit(Xtr); pc = PCA(32).fit(sc.transform(Xtr))
        for t, T in Tg.items():
            s = np.zeros(len(T["y"]))
            for c in (0, 1):
                m = T["pred"] == c; dl = T[en][m] - mu[c]; s[m] = np.einsum("ij,jk,ik->i", dl, Pm, dl)
            S[t][f"maha_{en}"] = s
            Z = sc.transform(T[en]); S[t][f"pca32_recon_{en}"] = ((Z - pc.inverse_transform(pc.transform(Z))) ** 2).sum(1)
        Ftr = sc.transform(Xtr)
        C = max((0.001, 0.01, 0.1), key=lambda C: roc_auc_score(Ev["y"], mk(C).fit(Ftr, Et["y"]).decision_function(sc.transform(Ev[en]))))
        model = mk(C).fit(Ftr, Et["y"]); probe[en] = {t: model.decision_function(sc.transform(T[en])) for t, T in Tg.items()}
        oof = np.zeros(len(Et["y"]))
        for a_, b_ in GroupKFold(5).split(Ftr, groups=Et["bid"]): oof[b_] = mk(C).fit(Ftr[a_], Et["y"][a_]).decision_function(Ftr[b_])
        probe_oof[en] = oof
        for t in Tg: S[t][f"SUP probe emb-only ({en})"] = probe[en][t]
    for nm, cols_tr, cols_t in (
        ("SUP stack: confidence + probe(dm)", [Et["margin"], probe_oof["dm"]], {t: [T["margin"], probe["dm"][t]] for t, T in Tg.items()}),
        ("SUP stack: confidence + probe(dm) + probe(dino)", [Et["margin"], probe_oof["dm"], probe_oof["dino"]],
         {t: [T["margin"], probe["dm"][t], probe["dino"][t]] for t, T in Tg.items()}),
        ("stack: confidence + knn10_dm", [Et["margin"], ktr["dm"]], {t: [T["margin"], S[t]["knn10_dm"]] for t, T in Tg.items()})):
        for t, s in stack_fit(cols_tr, Et["y"], cols_t).items(): S[t][nm] = s
    for t, T in Tg.items():
        for nm, s in S[t].items():
            r = metrics(s, T["y"], T["conf"], T["pred"]); r.update(rep=rep, domain=t, scorer=nm); rows.append(r)
    if rep == 0: keep_rep0 = S[TGT]
    print("rep", rep, "done", flush=True)

F = {en: StandardScaler().fit_transform(P[en]) for en in ("dm", "dino")}
cv = GroupKFold(5); oofp = {en: cross_val_predict(mk(0.01), F[en], P["y"], groups=P["bid"], cv=cv, method="decision_function") for en in F}
M = StandardScaler().fit_transform(np.c_[P["margin"], oofp["dm"], oofp["dino"]])
orc = cross_val_predict(LogisticRegression(max_iter=1000), M, P["y"], groups=P["bid"], cv=cv, method="decision_function")
r = metrics(orc, P["y"], P["conf"], P["pred"]); r.update(rep=-1, domain=TGT, scorer=ORC); rows.append(r)
keep_rep0[ORC] = orc

R = pd.DataFrame(rows); os.makedirs(os.path.dirname(a.out), exist_ok=True); R.to_csv(a.out + ".csv", index=False)
cols = ["AUROC", "cap@10", "AUROC_tail", "cap10_tail", "AUROC_predU", "AUROC_predD"]
pal = R[R.domain == TGT].groupby("scorer")[cols].agg(["mean", "std"])
eav = R[R.domain == SV].groupby("scorer")[["AUROC", "cap@10"]].mean()
base = R[(R.domain == TGT) & (R.scorer == "confidence")].set_index("rep")
win = {nm: float((g.set_index("rep")["cap@10"] > base["cap@10"]).mean()) for nm, g in R[(R.domain == TGT) & (R.rep >= 0)].groupby("scorer")}
L = [f"{TGT} n={len(P['y'])}, errors={P['y'].sum()}; fit on {SRC} ({a.R} spatial-block train/val splits); mean (sd) over splits. "
     "Right columns: same scorers on held-out source blocks.", "",
     "| scorer | AUROC | cap@10 | AUROC tail | cap10 tail | AUROC pred-undamaged | AUROC pred-damaged | beats confidence | source-val AUROC | source-val cap@10 |", "|---|---|---|---|---|---|---|---|---|---|"]
for nm in pal[("AUROC", "mean")].sort_values(ascending=False).index:
    cell = lambda c: f"{pal.loc[nm,(c,'mean')]:.3f}" + (f" ({pal.loc[nm,(c,'std')]:.3f})" if pal.loc[nm, (c, "std")] == pal.loc[nm, (c, "std")] else "")
    ev = f"{eav.loc[nm,'AUROC']:.3f} | {eav.loc[nm,'cap@10']:.3f}" if nm in eav.index else "- | -"
    L.append(f"| {nm} | " + " | ".join(cell(c) for c in cols) + f" | {win.get(nm, float('nan')):.0%} | {ev} |")
yy, cf, pr = P["y"], P["conf"], P["pred"]; blocks = np.unique(P["bid"]); idx_by = {b: np.where(P["bid"] == b)[0] for b in blocks}
rng = np.random.RandomState(0); key = ["SUP stack: confidence + probe(dm)", "SUP stack: confidence + probe(dm) + probe(dino)", "knn_tuned_dm",
                                       "knn_self_dm (target only, no Eaton)", "stack: confidence + knn10_dm", ORC]
D = {k: [] for k in key}
for _ in range(a.boot):
    ii = np.concatenate([idx_by[b] for b in rng.choice(blocks, len(blocks))])
    if yy[ii].sum() < 10: continue
    b0 = metrics(keep_rep0["confidence"][ii], yy[ii], cf[ii], pr[ii])
    for k in key:
        m = metrics(keep_rep0[k][ii], yy[ii], cf[ii], pr[ii]); D[k].append([m[c] - b0[c] for c in ("AUROC", "cap@10", "cap10_tail")])
L += ["", f"Difference from confidence on {TGT} (split 0 model), block bootstrap {a.boot}x, 95% interval:", "",
      "| scorer | dAUROC | dcap@10 | dcap10 tail |", "|---|---|---|---|"]
for k in key:
    v = np.array(D[k]); q = np.nanpercentile(v, [2.5, 50, 97.5], axis=0)
    L.append(f"| {k} | " + " | ".join(f"{q[1,j]:+.3f} [{q[0,j]:+.3f}, {q[2,j]:+.3f}]" for j in range(3)) + " |")
open(a.out + ".md", "w").write("\n".join(L)); print("\n".join(L))
