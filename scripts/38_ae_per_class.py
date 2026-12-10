#!/usr/bin/env python3
"""Plain autoencoder (512-128-32, script 06) re-run on its 30 splits per source fire, scored BOTH ways:
one ranked list (to check it reproduces the saved results) and 10 % of each predicted class (the protocol used later).
Fits only the already-reported configuration; embeddings are cached."""
import ast, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h
torch.set_num_threads(6)
src = (h.ROOT / "scripts/06_autoencoders.py").read_text()
ns = dict(torch=torch, nn=nn, np=np, dev=torch.device("cpu"))
exec(compile(ast.Module(body=[n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in ("mlp", "train_ae")], type_ignores=[]), "06", "exec"), ns)

def load(fire):
    z = np.load(h.ROOT / f"data/emb/{fire}.npz"); f = h.FIRES[fire] / "inference_predictions.csv"
    if not f.exists(): f = h.FIRES[fire] / "wildfire_ALL.csv"
    d = pd.read_csv(f).set_index("INDEX").reindex(z["index"]); k = d.DAMAGE.isin(["No Damage", "Destroyed (>50%)"]).values; d = d[k]
    lg = z["logits"][k].astype(np.float64); m = lg[:, 1] - lg[:, 0]; pred = (m > 0).astype(int)
    X = d.LONGITUDE.values * np.cos(np.radians(d.LATITUDE.mean())) * 111320; Y = d.LATITUDE.values * 110540
    bid = pd.factorize(pd.Series(np.floor(X / 750).astype(int).astype(str) + "_" + np.floor(Y / 750).astype(int).astype(str)))[0]
    return dict(x=torch.tensor(z["dm"][k].astype(np.float32)), pred=pred, y=(pred != (d.DAMAGE == "Destroyed (>50%)").values.astype(int)).astype(int), margin=np.abs(m), bid=bid)

one_list = lambda s, y: y[np.argsort(-s, kind="stable")[:int(round(.1 * len(y)))]].sum() / y.sum()
def per_class(s, y, pred):
    found = 0
    for c in (0, 1):
        i = np.where(pred == c)[0]; found += y[i[np.argsort(-s[i], kind="stable")[:int(round(.1 * len(i)))]]].sum()
    return found / y.sum()

F = {f: load(f) for f in ("eaton", "palisades", "maui")}
saved = pd.concat([pd.read_csv(h.ROOT / "results/autoencoders.csv"), pd.read_csv(h.ROOT / "results/autoencoders_maui.csv").query("domain=='third fire'")])
rows = []
for source, other in (("eaton", "palisades"), ("palisades", "eaton")):
    S = F[source]; nb = S["bid"].max() + 1
    for rep in range(30):
        perm = np.random.RandomState(rep).permutation(nb); ntr, nva = int(.6 * nb), int(.2 * nb)
        fold = np.full(nb, 2); fold[perm[:ntr]] = 0; fold[perm[ntr:ntr + nva]] = 1; f = fold[S["bid"]]
        tr, va, te = (np.where(f == k)[0] for k in (0, 1, 2)); mu, sd = S["x"][tr].mean(0), S["x"][tr].std(0) + 1e-6
        score, _ = ns["train_ae"]((S["x"][tr] - mu) / sd, (S["x"][va] - mu) / sd, (512, 128, 32), 0.0, 0.0, rep)
        sets = [("same fire", S, te), ("other fire", F[other], np.arange(len(F[other]["y"])))]
        if source == "eaton" and rep < 10: sets.append(("third fire", F["maui"], np.arange(len(F["maui"]["y"]))))
        for domain, D, idx in sets:
            s = score((D["x"][idx] - mu) / sd); y, p = D["y"][idx], D["pred"][idx]; c = -D["margin"][idx]
            ref = saved[(saved.source == source) & (saved.rep == rep) & (saved.domain == domain) & (saved.scorer == "AE")]["cap@10"]
            rows.append(dict(source=source, rep=rep, domain=domain, ae_one_list=one_list(s, y), ae_saved=ref.iloc[0] if len(ref) else np.nan,
                             ae_per_class=per_class(s, y, p), conf_one_list=one_list(c, y), conf_per_class=per_class(c, y, p)))
        print(source, rep, flush=True); pd.DataFrame(rows).to_csv(h.ROOT / "results/presentation/ae_per_class.csv", index=False)
R = pd.DataFrame(rows)
print("reproduction: max |difference| from saved one-list results =", float((R.ae_one_list - R.ae_saved).abs().max()))
g = R.groupby(["source", "domain"])[["ae_one_list", "ae_per_class", "conf_one_list", "conf_per_class"]].mean(); print(g.round(3).to_string())
print("evaluations where AE beats confidence, per class:", int((R.ae_per_class > R.conf_per_class).sum()), "of", len(R))
print("DONE")
