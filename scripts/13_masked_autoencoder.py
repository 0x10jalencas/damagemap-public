#!/usr/bin/env python3
"""E16: masked autoencoder on raw 64x64 chips (He et al. 2022), trained on unlabelled chips from all fires.
Scores: reconstruction error of hidden patches; distance to neighbours in its features; Eaton-trained linear probe on its features."""
import math, sys, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h
from damagemap_review import torch_utils as tu

from damagemap_review.mae import MAE, P, N, patches

torch.manual_seed(0)
pool = np.concatenate([h.chips(f)[1] for f in list(h.FIRES) + list(h.UNLABELED)])
print("training chips (no labels):", len(pool))
centre = torch.zeros(8, 8); centre[2:6, 2:6] = 1; centre = centre.flatten().to(tu.DEV)
EPOCHS = 1 if tu.SMOKE else 80
for ratio in (0.5, 0.75):
    m = MAE().to(tu.DEV); opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.05, betas=(0.9, 0.95))
    bs = 256; steps = len(pool) // bs
    lr = lambda s: min((s + 1) / (steps * 5), 0.5 * (1 + math.cos(math.pi * s / (steps * EPOCHS))))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lr)
    for ep in range(EPOCHS):
        order = np.random.permutation(len(pool)); tot = 0
        for i in range(3 if tu.SMOKE else steps):
            x = tu.augment(tu.batch(pool, order[i * bs:(i + 1) * bs]), crop=(0.7, 1.0), jitter=0.2)
            err, hid = m(x, ratio); loss = (err * hid).sum() / hid.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
        if ep % 20 == 19 or ep == EPOCHS - 1: print(f"mask {ratio}: epoch {ep + 1} loss {tot / (3 if tu.SMOKE else steps):.3f}", flush=True)
    m.eval(); tag = f"mae{int(ratio * 100)}"; feats = {}; torch.save(m.state_dict(), f"data/emb/{tag}.pt")
    with torch.no_grad():
        for fire in h.FIRES:
            Fd = h.load(fire); _, ims = h.chips(fire); ims = ims[Fd["keep"]]; E, C, Z = [], [], []
            for s in range(0, len(ims), 256):
                x = tu.batch(ims, slice(s, s + 256)); torch.manual_seed(s)
                acc_e, acc_h = 0, 0
                for _ in range(2 if tu.SMOKE else 12):          # average over many random masks
                    err, hid = m(x, ratio); acc_e = acc_e + err * hid; acc_h = acc_h + hid
                e = acc_e / acc_h.clamp_min(1)
                E.append(e.mean(1).cpu()); C.append(((e * centre).sum(1) / centre.sum()).cpu()); Z.append(m.features(x).cpu())
            h.save(tag + "_error", fire, torch.cat(E).numpy()); h.save(tag + "_centre_error", fire, torch.cat(C).numpy())
            Z = torch.cat(Z); feats[fire] = Z.numpy()
            n = F.normalize(Z, dim=1).to(tu.DEV); kn = torch.cat([(n[s:s + 2048] @ n.T).topk(11).values[:, -1].cpu() for s in range(0, len(n), 2048)])
            h.save(tag + "_neighbour", fire, 1 - kn.numpy())
    Fe = h.load("eaton"); mu, sd = feats["eaton"].mean(0), feats["eaton"].std(0) + 1e-6; Xe = (feats["eaton"] - mu) / sd
    nb = Fe["bid"].max() + 1; f = (np.random.RandomState(0).permutation(nb) % 5)[Fe["bid"]]
    clf = lambda i: LogisticRegression(C=0.01, max_iter=3000).fit(Xe[i], Fe["truth"][i])
    oof = np.zeros(len(Xe))
    for k in range(5): oof[f == k] = clf(f != k).predict_proba(Xe[f == k])[:, 1]
    full = clf(np.ones(len(Xe), bool)); line = []
    for fire in h.FIRES:
        Fd = h.load(fire); p = oof if fire == "eaton" else full.predict_proba((feats[fire] - mu) / sd)[:, 1]
        h.save(tag + "_probe", fire, h.against(Fd["pred"], p)); line.append(f"{fire} {((p > .5) == Fd['truth']).mean():.3f}")
    print(f"{tag}: linear probe trained on Eaton, as a classifier: " + " | ".join(line), flush=True)
h.report(["conf", "flip"] + [f"mae{r}_{k}" for r in (50, 75) for k in ("error", "centre_error", "neighbour", "probe")])
