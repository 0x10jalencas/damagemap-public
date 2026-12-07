#!/usr/bin/env python3
"""Autoencoder reconstruction error as a review score, many seeds, both transfer directions.

For each source fire and seed: spatial-block split 60/20/20, train each arm on source train embeddings (early stop on val
reconstruction loss, no labels), score source test and the whole other fire. Confidence and kNN are scored alongside.
'+ confidence' rows are a 2-feature logistic fit on source val labels. Higher score = more likely DamageMap is wrong.
Usage: python scripts/06_autoencoders.py EATON_DIR eaton.npz PAL_DIR palisades.npz results/autoencoders [--R 30]
"""
import argparse, os, time, warnings
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
ap = argparse.ArgumentParser()
for n in ("eaton_dir", "eaton_emb", "pal_dir", "pal_emb", "out"): ap.add_argument(n)
ap.add_argument("--extra", nargs=2, metavar=("DIR", "EMB"), help="third fire, scored only (never trained on)")
ap.add_argument("--R", type=int, default=30); ap.add_argument("--sweep", action="store_true", help="plain AE over bottleneck x learning rate"); ap.add_argument("--block", type=float, default=750.0)
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
a = ap.parse_args(); dev = torch.device(a.device)

ARMS = {  # name: (widths, mask fraction, L1 on code, standardize)
    "AE": ((512, 128, 32), 0.0, 0.0, True),
    "DAE 10%": ((512, 128, 32), 0.1, 0.0, True),
    "DAE 30%": ((512, 128, 32), 0.3, 0.0, True),
    "sparse AE": ((512, 128, 32), 0.0, 1e-3, True),
    "overcomplete DAE 30%": ((512, 1024), 0.3, 0.0, True),
    "AE raw features": ((512, 128, 32), 0.0, 0.0, False),
}

if a.sweep:
    ARMS = {f"AE bottleneck {b}, lr {lr:g}": ((512, 256 if b >= 128 else 128, b), 0.0, 0.0, True, lr) for b in (8, 32, 128) for lr in (3e-4, 1e-3, 3e-3)}
else:
    ARMS = {k: (*v, 1e-3) for k, v in ARMS.items()}

def load(fire_dir, emb):
    f = os.path.join(fire_dir, "inference_predictions.csv")
    if not os.path.exists(f): f = os.path.join(fire_dir, "wildfire_ALL.csv")
    z = np.load(emb); d = pd.read_csv(f).set_index("INDEX").reindex(z["index"])
    keep = d.DAMAGE.isin(["No Damage", "Destroyed (>50%)"]).values
    d = d[keep]; lg = z["logits"][keep].astype(np.float64); m = lg[:, 1] - lg[:, 0]
    pred = (m > 0).astype(int); truth = (d.DAMAGE == "Destroyed (>50%)").values.astype(int); p = 1 / (1 + np.exp(-m))
    X = d.LONGITUDE.values * np.cos(np.radians(d.LATITUDE.mean())) * 111320; Y = d.LATITUDE.values * 110540
    bid = pd.factorize(pd.Series(np.floor(X / a.block).astype(int).astype(str) + "_" + np.floor(Y / a.block).astype(int).astype(str)))[0]
    return dict(x=z["dm"][keep].astype(np.float32), margin=np.abs(m), pred=pred, y=(pred != truth).astype(int),
                conf=np.maximum(p, 1 - p), bid=bid)

def metrics(s, T, idx):
    yy, conf, pred, s = T["y"][idx], T["conf"][idx], T["pred"][idx], s
    o = np.argsort(-s, kind="stable")
    out = {"AUROC": roc_auc_score(yy, s), "cap@10": yy[o[:int(round(.1 * len(yy)))]].sum() / yy.sum()}
    for nm, m in (("tail", conf >= 0.97), ("predU", pred == 0), ("predD", pred == 1)):
        ys, ss = yy[m], s[m]
        if 3 <= ys.sum() < len(ys):
            out[f"AUROC_{nm}"] = roc_auc_score(ys, ss)
            out[f"cap10_{nm}"] = ys[np.argsort(-ss, kind="stable")[:int(round(.1 * len(ys)))]].sum() / ys.sum()
        else: out[f"AUROC_{nm}"] = out[f"cap10_{nm}"] = np.nan
    return out

def mlp(widths):
    layers = []
    for i, o in zip(widths[:-1], widths[1:]): layers += [nn.Linear(i, o), nn.ReLU()]
    return nn.Sequential(*layers[:-1])

def train_ae(Xtr, Xva, widths, mask, l1, seed, lr=1e-3, epochs=100, patience=10, bs=256):
    torch.manual_seed(seed)
    enc, dec = mlp(widths).to(dev), mlp(widths[::-1]).to(dev)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=lr)
    best, state, wait = np.inf, None, 0
    for ep in range(epochs):
        for b in torch.randperm(len(Xtr), device=dev).split(bs):
            x = Xtr[b]
            xin = x * (torch.rand_like(x) >= mask) if mask else x
            z = enc(xin); loss = ((dec(torch.relu(z)) - x) ** 2).mean()
            if l1: loss = loss + l1 * z.abs().mean()
            opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): v = ((dec(torch.relu(enc(Xva))) - Xva) ** 2).mean().item()
        if v < best - 1e-5: best, wait, state = v, 0, [{k: t.clone() for k, t in m.state_dict().items()} for m in (enc, dec)]
        else: wait += 1
        if wait >= patience: break
    enc.load_state_dict(state[0]); dec.load_state_dict(state[1])
    def score(X):
        with torch.no_grad(): return ((dec(torch.relu(enc(X))) - X) ** 2).mean(1).cpu().numpy()
    return score, ep + 1

def knn10(ref, q):
    n = lambda v: v / (v.norm(dim=1, keepdim=True) + 1e-12)
    return torch.cdist(n(q), n(ref)).topk(10, largest=False).values[:, -1].cpu().numpy()

fires = {"eaton": load(a.eaton_dir, a.eaton_emb), "palisades": load(a.pal_dir, a.pal_emb)}
extra = load(*a.extra) if a.extra else None
rows, t0 = [], time.time()
for src, tgt in (("eaton", "palisades"), ("palisades", "eaton")):
    S_, T_ = fires[src], fires[tgt]; nb = S_["bid"].max() + 1
    for rep in range(a.R):
        perm = np.random.RandomState(rep).permutation(nb); ntr, nva = int(.6 * nb), int(.2 * nb)
        fold = np.full(nb, 2); fold[perm[:ntr]] = 0; fold[perm[ntr:ntr + nva]] = 1
        f = fold[S_["bid"]]; tr, va, te = (np.where(f == k)[0] for k in (0, 1, 2))
        X = torch.tensor(S_["x"], device=dev); XT = torch.tensor(T_["x"], device=dev)
        sets = {"same fire": (S_, te, X[te]), "other fire": (T_, np.arange(len(T_["y"])), XT)}
        if extra: sets["third fire"] = (extra, np.arange(len(extra["y"])), torch.tensor(extra["x"], device=dev))
        def add(name, s_va, s_by):
            F = np.c_[S_["margin"][va], np.log(s_va + 1e-9)]; mu, sd = F.mean(0), F.std(0)
            lr = LogisticRegression().fit((F - mu) / sd, S_["y"][va])
            for dom, (D, idx, _) in sets.items():
                s = s_by[dom]
                rows.append(dict(source=src, rep=rep, domain=dom, scorer=name, **metrics(s, D, idx)))
                st = lr.decision_function((np.c_[D["margin"][idx], np.log(s + 1e-9)] - mu) / sd)
                rows.append(dict(source=src, rep=rep, domain=dom, scorer=name + " + confidence", **metrics(st, D, idx)))
        for dom, (D, idx, _) in sets.items():
            rows.append(dict(source=src, rep=rep, domain=dom, scorer="confidence", **metrics(-D["margin"][idx], D, idx)))
        add("nearest neighbour", knn10(X[tr], X[va]), {d: knn10(X[tr], v[2]) for d, v in sets.items()})
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
        for name, (widths, mask, l1, std, lr_) in ARMS.items():
            tf = (lambda v: (v - mu) / sd) if std else (lambda v: v)
            score, ep = train_ae(tf(X[tr]), tf(X[va]), widths, mask, l1, rep, lr=lr_)
            add(name, score(tf(X[va])), {d: score(tf(v[2])) for d, v in sets.items()})
        print(f"{src} rep {rep} done ({time.time() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(a.out + ".csv", index=False)

R = pd.DataFrame(rows); R.to_csv(a.out + ".csv", index=False)
cols = ["AUROC", "cap@10", "AUROC_tail", "cap10_tail", "AUROC_predU", "AUROC_predD"]
L = []
for (src, dom), g in R.groupby(["source", "domain"], sort=False):
    agg = g.groupby("scorer", sort=False)[cols].agg(["mean", "std"]); base = g[g.scorer == "confidence"].set_index("rep")["cap@10"]
    L += ["", f"## trained on {src}, scored on {dom} ({a.R} seeds)", "", "| scorer | " + " | ".join(cols) + " | beats confidence cap@10 |", "|---|" + "---|" * (len(cols) + 1)]
    for nm in agg.index:
        w = (g[g.scorer == nm].set_index("rep")["cap@10"] > base).mean()
        L.append(f"| {nm} | " + " | ".join(f"{agg.loc[nm,(c,'mean')]:.3f} ({agg.loc[nm,(c,'std')]:.3f})" for c in cols) + f" | {w:.0%} |")
    piv = g.pivot_table(index="rep", columns="scorer", values="AUROC")
    if not a.sweep: L += ["", "Seeds where denoising beats the ordinary AE on AUROC: " + ", ".join(f"{k} {(piv[k] > piv['AE']).mean():.0%}" for k in ("DAE 10%", "DAE 30%", "overcomplete DAE 30%"))]
open(a.out + ".md", "w").write("\n".join(L)); print("\n".join(L))
