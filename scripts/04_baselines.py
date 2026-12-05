#!/usr/bin/env python3
"""Baselines + supervised ceiling for error-ranking on Eaton, spatial-block splits x R repeats.

Score convention: higher = more likely DamageMap is wrong. Labels are used ONLY for (a) evaluation,
(b) tuning k on val ('tuned' rows), (c) the supervised probes/stacks (flagged 'SUP').
Usage: python scripts/04_baselines.py data/eaton-2025 data/emb/eaton.npz results/baselines_eaton [--R 20] [--block 750]
"""
import argparse, os, warnings
import numpy as np, pandas as pd, torch
from scipy.stats import spearmanr
from sklearn.covariance import LedoitWolf
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser(); ap.add_argument("fire_dir"); ap.add_argument("emb"); ap.add_argument("out")
ap.add_argument("--R", type=int, default=20); ap.add_argument("--block", type=float, default=750.0)
a = ap.parse_args()

z = np.load(a.emb); d = pd.read_csv(os.path.join(a.fire_dir, "inference_predictions.csv")).set_index("INDEX").reindex(z["index"])
keep = d.DAMAGE.isin(["No Damage", "Destroyed (>50%)"]).values
d = d[keep].reset_index(); E = {k: z[k][keep].astype(np.float64) for k in ("dm", "dino_cls", "logits", "stats")}
lg = E["logits"]; margin_signed = lg[:, 1] - lg[:, 0]
pd_ = 1 / (1 + np.exp(-margin_signed)); pred = (margin_signed > 0).astype(int)
y = ((d.DAMAGE == "Destroyed (>50%)").values.astype(int) != pred).astype(int)       # 1 = DamageMap wrong
conf = np.maximum(pd_, 1 - pd_); tail = conf >= 0.97; predU = pred == 0
margin_abs = np.abs(margin_signed)
bright, contrast = E["stats"][:, 0], E["stats"][:, 1]
print(f"n={len(y)} errors={y.sum()} tail(conf>=.97)={tail.sum()} tail_errors={y[tail].sum()}")

lat0 = d.LATITUDE.mean(); X = (d.LONGITUDE.values * np.cos(np.radians(lat0)) * 111320); Y = d.LATITUDE.values * 110540
bid = pd.factorize(pd.Series(np.floor(X / a.block).astype(int).astype(str) + "_" + np.floor(Y / a.block).astype(int).astype(str)))[0]
nb = bid.max() + 1; print("blocks:", nb)

def l2(x): return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)
def knn_kth(ref, q, k, dev, self_in_ref=False):
    r = torch.tensor(ref, dtype=torch.float32, device=dev); qq = torch.tensor(q, dtype=torch.float32, device=dev)
    kk = k + 1 if self_in_ref else k   # train-on-train: drop the zero self-distance
    return torch.cdist(qq, r).topk(kk, largest=False).values[:, -1].cpu().numpy()

def metrics(s, yy, m_tail, m_predU):
    out = {}
    n = len(yy); P = yy.mean()
    out["AUROC"] = roc_auc_score(yy, s); out["AUPRn"] = (average_precision_score(yy, s) - P) / (1 - P)
    order = np.argsort(-s, kind="stable")
    for b in (.05, .1, .2): out[f"cap@{int(b*100)}"] = yy[order[:int(round(b * n))]].sum() / yy.sum()
    for nm, m in (("tail", m_tail), ("predU", m_predU)):
        ys, ss = yy[m], s[m]
        if ys.sum() >= 3 and ys.sum() < len(ys):
            out[f"AUROC_{nm}"] = roc_auc_score(ys, ss)
            o = np.argsort(-ss, kind="stable"); out[f"cap10_{nm}"] = ys[o[:int(round(.1 * len(ys)))]].sum() / ys.sum()
        else: out[f"AUROC_{nm}"] = out[f"cap10_{nm}"] = np.nan
    return out

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
KS = (1, 5, 10, 20, 50, 100, 200); rows = []
for rep in range(a.R):
    rng = np.random.RandomState(rep); perm = rng.permutation(nb)
    ntr, nva = int(.6 * nb), int(.2 * nb)
    fold = np.empty(nb, int); fold[perm[:ntr]] = 0; fold[perm[ntr:ntr + nva]] = 1; fold[perm[ntr + nva:]] = 2
    f = fold[bid]; tr, va, te = f == 0, f == 1, f == 2
    S = {"conf_prob": -conf, "margin": -margin_abs, "dark(-brightness)": -bright, "lowcontrast(-std)": -contrast}
    SUP = set()
    for en, ek in (("dm", "dm"), ("dino", "dino_cls")):
        emb = E[ek]; en_l2 = l2(emb)
        # kNN (unsupervised), fixed k=10 and k tuned on val
        sk = {}
        for k in KS:
            s = np.zeros(len(y)); s[va] = knn_kth(en_l2[tr], en_l2[va], k, dev); s[te] = knn_kth(en_l2[tr], en_l2[te], k, dev); sk[k] = s
        sk[10][tr] = knn_kth(en_l2[tr], en_l2[tr], 10, dev, self_in_ref=True)  # train rows needed only for stacking
        S[f"knn10_{en}"] = sk[10]
        kb = max(KS, key=lambda k: roc_auc_score(y[va], sk[k][va])); S[f"knn_tuned_{en}"] = sk[kb]
        # Mahalanobis to DamageMap-predicted class mean (tied covariance), unsupervised
        mu = {c: emb[tr & (pred == c)].mean(0) for c in (0, 1)}
        Xc = np.vstack([emb[tr & (pred == c)] - mu[c] for c in (0, 1)]); P = LedoitWolf().fit(Xc).precision_
        s = np.zeros(len(y))
        for c in (0, 1):
            m = pred == c; dlt = emb[m] - mu[c]; s[m] = np.einsum("ij,jk,ik->i", dlt, P, dlt)
        S[f"maha_{en}"] = s
        # PCA(32) reconstruction error = optimal LINEAR autoencoder with 32-d bottleneck
        sc = StandardScaler().fit(emb[tr]); pc = PCA(32).fit(sc.transform(emb[tr])); Z = sc.transform(emb)
        S[f"pca32_recon_{en}"] = ((Z - pc.inverse_transform(pc.transform(Z))) ** 2).sum(1)
        # SUP: logistic probe on embedding + margin
        feats = np.hstack([emb, margin_abs[:, None]]); sc2 = StandardScaler().fit(feats[tr]); F = sc2.transform(feats)
        bestC = max((0.001, 0.01, 0.1), key=lambda C: roc_auc_score(y[va], LogisticRegression(C=C, max_iter=2000).fit(F[tr], y[tr]).decision_function(F[va])))
        S[f"SUP probe emb+margin ({en})"] = LogisticRegression(C=bestC, max_iter=2000).fit(F[tr], y[tr]).decision_function(F)
    # SUP: probe on both embeddings
    feats = np.hstack([E["dm"], E["dino_cls"], margin_abs[:, None]]); sc2 = StandardScaler().fit(feats[tr]); F = sc2.transform(feats)
    bestC = max((0.001, 0.01, 0.1), key=lambda C: roc_auc_score(y[va], LogisticRegression(C=C, max_iter=2000).fit(F[tr], y[tr]).decision_function(F[va])))
    S["SUP probe emb(dm+dino)+margin"] = LogisticRegression(C=bestC, max_iter=2000).fit(F[tr], y[tr]).decision_function(F)
    # SUP stacks: 2-3 feature logistic: margin + unsupervised score (log-transformed)
    for nm in ("knn10_dm", "knn10_dino", "maha_dm", "maha_dino", "pca32_recon_dm", "pca32_recon_dino"):
        sv = np.log(np.maximum(S[nm], 1e-9)) if "knn" not in nm else S[nm]
        F2 = StandardScaler().fit(np.c_[margin_abs, sv][tr]).transform(np.c_[margin_abs, sv])
        S[f"SUP stack margin+{nm}"] = LogisticRegression(max_iter=1000).fit(F2[tr], y[tr]).decision_function(F2)

    # --- cross-fitted embedding-only probes (no margin inside), then stacked with margin ---
    def probe_scores(emb):
        sc_ = StandardScaler().fit(emb[tr]); F_ = sc_.transform(emb)
        mk = lambda C: LogisticRegression(C=C, max_iter=2000)
        C = max((0.001, 0.01, 0.1), key=lambda C: roc_auc_score(y[va], mk(C).fit(F_[tr], y[tr]).decision_function(F_[va])))
        out = mk(C).fit(F_[tr], y[tr]).decision_function(F_)          # val/test: model trained on all train
        ti = np.where(tr)[0]
        for a_, b_ in GroupKFold(5).split(ti, groups=bid[ti]):           # train: out-of-fold (no self-leak)
            out[ti[b_]] = mk(C).fit(F_[ti[a_]], y[ti[a_]]).decision_function(F_[ti[b_]])
        return out
    pr = {"dm": probe_scores(E["dm"]), "dino": probe_scores(E["dino_cls"])}
    for en in pr: S[f"SUP probe emb-only ({en})"] = pr[en]
    def stack(cols):
        M = np.c_[tuple(cols)]; F_ = StandardScaler().fit(M[tr]).transform(M)
        return LogisticRegression(max_iter=1000).fit(F_[tr], y[tr]).decision_function(F_)
    S["SUP stack margin+probe(dm)"] = stack([margin_abs, pr["dm"]])
    S["SUP stack margin+probe(dino)"] = stack([margin_abs, pr["dino"]])
    S["SUP stack margin+probe(dm)+probe(dino)"] = stack([margin_abs, pr["dm"], pr["dino"]])
    S["SUP stack margin+brightness+contrast"] = stack([margin_abs, bright, contrast])
    S["SUP stack margin+knn10_dm+brightness+contrast"] = stack([margin_abs, S["knn10_dm"], bright, contrast])
    S["SUP stack margin+probe(dm)+brightness+contrast"] = stack([margin_abs, pr["dm"], bright, contrast])
    for nm, s in S.items():
        r = metrics(s[te], y[te], tail[te], predU[te]); r.update(rep=rep, scorer=nm, n_test=int(te.sum()), err_test=int(y[te].sum()))
        r["rho_brightness"] = spearmanr(s[te], bright[te])[0]; rows.append(r)

R = pd.DataFrame(rows); os.makedirs(os.path.dirname(a.out), exist_ok=True); R.to_csv(a.out + ".csv", index=False)
cols = ["AUROC", "AUPRn", "cap@5", "cap@10", "cap@20", "AUROC_tail", "cap10_tail", "AUROC_predU", "rho_brightness"]
agg = R.groupby("scorer")[cols].agg(["mean", "std"])
base = R[R.scorer == "margin"].set_index("rep")
win = {nm: float((g.set_index("rep")["cap@10"] > base["cap@10"]).mean()) for nm, g in R.groupby("scorer")}
lines = [f"R={a.R} spatial-block splits (block={a.block:.0f} m, {nb} blocks, 60/20/20), mean (sd) over repeats", "",
         "| scorer | " + " | ".join(cols) + " | beats margin on cap@10 |", "|---|" + "---|" * (len(cols) + 1)]
order = agg[("AUROC", "mean")].sort_values(ascending=False).index
for nm in order:
    lines.append(f"| {nm} | " + " | ".join(f"{agg.loc[nm,(c,'mean')]:.3f} ({agg.loc[nm,(c,'std')]:.3f})" for c in cols) + f" | {win[nm]:.0%} |")
open(a.out + ".md", "w").write("\n".join(lines)); print("\n".join(lines))
