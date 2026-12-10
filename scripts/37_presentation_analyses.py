#!/usr/bin/env python3
"""Analyses added for the presentation, from saved outputs. The only model fitted is one re-run of the existing plain
autoencoder configuration (script 06, seed 0) on cached features, because per-building errors were not saved."""
import sys, ast, json
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch import nn
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h, deploy as dp, spatial as sp
OUT = h.ROOT / "results/presentation"; res = {}

# 1. confidence and calibration of the original classifier (full per-fire evaluation sets)
cal, rel = [], {}
for fire in h.FIRES:
    F = h.load(fire); m = -F["conf"]; conf = 1 / (1 + np.exp(-np.clip(-F["conf"], -60, 60)))
    conf = 1 / (1 + np.exp(-np.abs(F["conf"]))); ok = 1 - F["y"]; bins = np.linspace(.5, 1, 11)
    b = np.clip(np.digitize(conf, bins) - 1, 0, 9); ece = 0; r = []
    for k in range(10):
        s = b == k
        if s.any(): ece += s.mean() * abs(ok[s].mean() - conf[s].mean()); r.append((float(conf[s].mean()), float(ok[s].mean()), int(s.sum())))
    miss = (F["y"] == 1) & (F["pred"] == 0)
    cal.append(dict(fire=fire, n=len(ok), errors=int(F["y"].sum()), accuracy=ok.mean(), mean_confidence=conf.mean(), ECE=ece, errors_with_conf_over_90=(conf[F["y"] == 1] > .9).mean(),
                    missed_damage=int(miss.sum()), missed_damage_conf_over_90=(conf[miss] > .9).mean(), confidence_AUROC=roc_auc_score(F["y"], F["conf"]))); rel[fire] = r
pd.DataFrame(cal).to_csv(OUT / "calibration.csv", index=False); json.dump(rel, open(OUT / "reliability.json", "w"))

# 2. reconstruction error: correct vs wrong (plain AE 512-128-32, trained on Eaton blocks, seed 0, exactly as script 06)
src = (h.ROOT / "scripts/06_autoencoders.py").read_text(); tree = ast.parse(src)
keep = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in ("mlp", "train_ae")]
ns = dict(torch=torch, nn=nn, np=np, dev=torch.device("cpu")); exec(compile(ast.Module(body=keep, type_ignores=[]), "06", "exec"), ns)
def load(fire):
    z = np.load(h.ROOT / f"data/emb/{fire}.npz"); f = h.FIRES[fire] / "inference_predictions.csv"
    if not f.exists(): f = h.FIRES[fire] / "wildfire_ALL.csv"
    d = pd.read_csv(f).set_index("INDEX").reindex(z["index"]); k = d.DAMAGE.isin(["No Damage", "Destroyed (>50%)"]).values; d = d[k]
    lg = z["logits"][k]; mg = lg[:, 1] - lg[:, 0]; pred = (mg > 0).astype(int); truth = (d.DAMAGE == "Destroyed (>50%)").values.astype(int)
    X = d.LONGITUDE.values * np.cos(np.radians(d.LATITUDE.mean())) * 111320; Y = d.LATITUDE.values * 110540
    bid = pd.factorize(pd.Series(np.floor(X / 750).astype(int).astype(str) + "_" + np.floor(Y / 750).astype(int).astype(str)))[0]
    return torch.tensor(z["dm"][k].astype(np.float32)), pred, (pred != truth).astype(int), bid, np.abs(mg)
X, pred, y, bid, margin = load("eaton"); nb = bid.max() + 1; perm = np.random.RandomState(0).permutation(nb)
fold = np.full(nb, 2); fold[perm[:int(.6 * nb)]] = 0; fold[perm[int(.6 * nb):int(.6 * nb) + int(.2 * nb)]] = 1
f = fold[bid]; tr, va, te = (np.where(f == k)[0] for k in (0, 1, 2)); mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
torch.set_num_threads(4)
score, epochs = ns["train_ae"]((X[tr] - mu) / sd, (X[va] - mu) / sd, (512, 128, 32), 0.0, 0.0, 0)
s = score((X[te] - mu) / sd)
stored = pd.read_csv(h.ROOT / "results/autoencoders.csv").query("source=='eaton' and rep==0 and domain=='same fire' and scorer=='AE'")
cap1 = lambda sc, yy: yy[np.argsort(-sc, kind="stable")[:int(round(.1 * len(yy)))]].sum() / yy.sum()
res["ae_reproduction"] = dict(AUROC_now=float(roc_auc_score(y[te], s)), AUROC_stored=float(stored.AUROC.iloc[0]), cap10_now=float(cap1(s, y[te])), cap10_stored=float(stored["cap@10"].iloc[0]), epochs=epochs, test=int(len(te)), test_errors=int(y[te].sum()))
groups = {"correct, called undamaged": (y[te] == 0) & (pred[te] == 0), "missed damage": (y[te] == 1) & (pred[te] == 0), "correct, called damaged": (y[te] == 0) & (pred[te] == 1), "false alarm": (y[te] == 1) & (pred[te] == 1)}
res["ae_medians"] = {k: dict(n=int(v.sum()), median_error=float(np.median(s[v]))) for k, v in groups.items()}
res["ae_auroc_within"] = {n: float(roc_auc_score(y[te][pred[te] == c], s[pred[te] == c])) for c, n in ((0, "predicted_undamaged"), (1, "predicted_damaged"))}
np.savez(OUT / "ae_errors.npz", error=s, wrong=y[te], pred=pred[te], conf_score=margin[te])

# 3. other representation methods, same metric as the rest of the talk (10 % of each predicted class)
rows = []
for name in ("conf", "flip", "mae50_error", "mae75_error", "mae50_neighbour", "mae50_probe", "mae75_probe", "simclr_neighbour", "simclr_probe", "clip"):
    r = dict(method=name)
    for fire in h.FIRES:
        F = h.load(fire); sc = F[name] if name in ("conf", "flip") else np.load(h.ROOT / f"results/scores/{name}__{fire}.npy"); r[fire] = h.capture(sc, F)
    rows.append(r)
pd.DataFrame(rows).to_csv(OUT / "representation_methods.csv", index=False)

# 4. ladder population: each signal alone, and leave-one-out from the full fusion
rows = []
for fire in ("eaton", "palisades"):
    d = dp.load(fire); n = len(d["pred"]); more = dp.D / fire / "more"; info = pd.read_csv(more / "passes.csv")
    cid = info[info.share_in_tiles >= .5].sort_values(["off_nadir", "gsd"]).iloc[0].catalog
    shifts = [np.load(more / f"shift{k}.npz") for k in range(8)]; okS = np.all([z["status"] == "ok" for z in shifts], 0)
    pS = np.mean([sp.from_logits(np.nan_to_num(z["logits"].astype(np.float64)))["p_dam"] for z in shifts], 0)
    z2 = np.load(more / f"pass_{cid}.npz"); q = sp.from_logits(np.nan_to_num(z2["logits"].astype(np.float64)))
    mm = pd.read_csv(dp.D / fire / "lidar_full/measurements.csv").set_index("building").reindex(range(n))
    E = d["common"] & okS & (z2["status"] == "ok") & mm.usable.fillna(False).astype(bool).values
    pred, truth = d["pred"][E], d["truth"][E]; y = (pred != truth).astype(int)
    nbs, _, _ = dp.neighbour_score(d, np.ones(n, bool)); F = h.load(fire)
    tent = d["inv"].old_index.map(pd.Series(np.load(h.ROOT / f"results/scores/tent__{fire}.npy"), index=F["index"])).values.astype(float)
    ls = mm.loss_share.values[E]
    ing = dict(flip=d["flip"][E], crop=h.against(d["pred"], pS)[E], neighbours=nbs[E], tent=tent[E], second=h.against(d["pred"], q["p_dam"])[E], lidar=np.where(pred == 1, -ls, ls))
    def fuse(names):
        r = np.zeros(len(y))
        for c in (0, 1):
            k = pred == c; r[k] = np.mean([pd.Series(ing[a][k]).rank(pct=True).values for a in names], 0)
        return r
    cap = lambda sc: (sp.Ranking(sc, pred, True).select(.10, np.ones(len(y))) * y).sum() / y.sum()
    rows.append(dict(fire=fire, kind="alone", name="confidence", capture=cap(d["conf_score"][E]), n=len(y), errors=int(y.sum())))
    for k in ing: rows.append(dict(fire=fire, kind="alone", name=k, capture=cap(ing[k]), n=len(y), errors=int(y.sum())))
    for label, full in (("image", ["flip", "crop", "neighbours", "tent"]), ("all", ["flip", "crop", "neighbours", "tent", "second", "lidar"])):
        base = cap(fuse(full)); rows.append(dict(fire=fire, kind=f"full_{label}", name="full", capture=base, n=len(y), errors=int(y.sum())))
        for k in full: rows.append(dict(fire=fire, kind=f"drop_from_{label}", name=k, capture=cap(fuse([a for a in full if a != k])), change=cap(fuse([a for a in full if a != k])) - base, n=len(y), errors=int(y.sum())))
pd.DataFrame(rows).to_csv(OUT / "ablation.csv", index=False)
json.dump(res, open(OUT / "extra.json", "w"), indent=1)
pd.set_option("display.width", 200)
print(pd.DataFrame(cal).round(3).T.to_string()); print(json.dumps(res, indent=1)); print(pd.read_csv(OUT / "representation_methods.csv").round(3).to_string(index=False)); print(pd.read_csv(OUT / "ablation.csv").round(3).to_string(index=False))
