#!/usr/bin/env python3
"""E1: TENT adapted on every building outline vs on the evaluation buildings. E2: autoencoder typicality on second-network features.
Expectations written before the run: results/v6/PROTOCOL.md. Run on the GPU box."""
import sys, copy, numpy as np, pandas as pd, torch
from torch import nn
from pathlib import Path
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h, experts as ex, torch_utils as tu
dev = tu.DEV; OUT = Path("results/v6"); OUT.mkdir(parents=True, exist_ok=True)
FIRES = ("eaton", "palisades", "maui")
D = {}
for f in FIRES:
    F = h.load(f); _, ims = h.chips(f); D[f] = (F, ims[F["keep"]])
    print(f, len(F["y"]), "errors", F["y"].sum(), flush=True)

def measure(F, p):
    s = h.against(F["pred"], p); new = (p > .5).astype(int); u = F["pred"] == 0
    q = np.clip(p, 1e-6, 1 - 1e-6)
    return dict(recall=h.capture(s, F), auroc_undamaged=roc_auc_score(F["y"][u], s[u]), changed=(new != F["pred"]).mean(),
                damaged_share=new.mean(), entropy=float(-(q * np.log(q) + (1 - q) * np.log(1 - q)).mean()), accuracy=(new == F["truth"]).mean())

# E1: adapt on the evaluation buildings vs on every building with an image
rows = []
for f in FIRES:
    F, ims = D[f]; pools = {"evaluation buildings": ims}
    p = Path(f"data/deploy/{f}/pred_original.npz")
    if p.exists():
        z = np.load(p); pools["every building outline"] = z["chips"][z["status"] == "ok"]
    rows.append(dict(fire=f, pool="no adaptation", seed=0, n=0, **measure(F, ex.p_damaged(ex.base(), ims))))
    for name, pool in pools.items():
        for seed in range(5):
            m = ex.adapt("tent", pool, seed=seed)
            rows.append(dict(fire=f, pool=name, seed=seed, n=len(pool), **measure(F, ex.p_damaged(m, ims))))
            pd.DataFrame(rows).to_csv(OUT / "e1_tent_pool.csv", index=False); print("E1", f, name, seed, round(rows[-1]["recall"], 3), flush=True)

# E2: autoencoder typicality on a second network's features vs DamageMap's own
@torch.no_grad()
def feats(model, ims, bs=256):
    bag = []; hook = model.avgpool.register_forward_hook(lambda m, i, o: bag.append(o.flatten(1).cpu()))
    model.eval()
    for s in range(0, len(ims), bs): model(tu.dm_input(tu.batch(ims, slice(s, s + bs))))
    hook.remove(); return torch.cat(bag)

def mlp(w):
    L = []
    for i, o in zip(w[:-1], w[1:]): L += [nn.Linear(i, o), nn.ReLU()]
    return nn.Sequential(*L[:-1])

def ae(Xtr, Xva, mask, seed, epochs=100, patience=10):
    torch.manual_seed(seed); enc, dec = mlp([512, 128, 32]).to(dev), mlp([32, 128, 512]).to(dev)
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=1e-3); best, state, wait = np.inf, None, 0
    for _ in range(epochs):
        for b in torch.randperm(len(Xtr), device=dev).split(256):
            x = Xtr[b]; xin = x * (torch.rand_like(x) >= mask) if mask else x
            loss = ((dec(torch.relu(enc(xin))) - x) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): v = ((dec(torch.relu(enc(Xva))) - Xva) ** 2).mean().item()
        if v < best - 1e-5: best, wait, state = v, 0, [copy.deepcopy(enc.state_dict()), copy.deepcopy(dec.state_dict())]
        else: wait += 1
        if wait >= patience: break
    enc.load_state_dict(state[0]); dec.load_state_dict(state[1])
    def score(X):
        with torch.no_grad(): return ((dec(torch.relu(enc(X))) - X) ** 2).mean(1).cpu().numpy()
    return score

rows = []
for src, tgt in (("eaton", "palisades"), ("palisades", "eaton")):
    nets = {"DamageMap features": [ex.base()]}
    nets["second network features"] = []
    for k in range(3):
        m = copy.deepcopy(ex.base()); m.load_state_dict(torch.load(f"data/emb/nets/{src}_s{k}.pt", map_location=dev)); nets["second network features"].append(m.eval())
    FS, ims_s = D[src]; nb = FS["bid"].max() + 1
    for name, models in nets.items():
        for k, m in enumerate(models):
            Xs = feats(m, ims_s).to(dev); Xt = {f: feats(m, D[f][1]).to(dev) for f in (tgt, "maui")}
            for rep in range(5):
                perm = np.random.RandomState(rep).permutation(nb); ntr, nva = int(.6 * nb), int(.2 * nb)
                tr = torch.tensor(np.isin(FS["bid"], perm[:ntr]), device=dev); va = torch.tensor(np.isin(FS["bid"], perm[ntr:ntr + nva]), device=dev)
                mu, sd = Xs[tr].mean(0), Xs[tr].std(0) + 1e-6
                for arm, mask in (("AE", 0.0), ("DAE 30%", 0.3)):
                    score = ae((Xs[tr] - mu) / sd, (Xs[va] - mu) / sd, mask, rep)
                    for f, X in Xt.items():
                        F = D[f][0]; s = score((X - mu) / sd); u = F["pred"] == 0
                        rows.append(dict(source=src, target=f, features=name, net=k, split=rep, arm=arm, recall=h.capture(s, F),
                                         auroc=roc_auc_score(F["y"], s), auroc_undamaged=roc_auc_score(F["y"][u], s[u]),
                                         confidence_recall=h.capture(F["conf"], F)))
            pd.DataFrame(rows).to_csv(OUT / "e2_ae_features.csv", index=False); print("E2", src, name, k, flush=True)
print("DONE", flush=True)
