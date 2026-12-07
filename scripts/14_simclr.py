#!/usr/bin/env python3
"""E17: SimCLR (Chen et al. 2020) on unlabelled chips from all fires, then (a) neighbour distance, (b) Eaton-trained linear probe."""
import math, sys, numpy as np, torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from torchvision.models import resnet18
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h
from damagemap_review import torch_utils as tu

torch.manual_seed(0)
pool = np.concatenate([h.chips(f)[1] for f in list(h.FIRES) + list(h.UNLABELED)])
enc = resnet18(); enc.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False); enc.fc = nn.Identity()   # small-image stem
head = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128))
enc, head = enc.to(tu.DEV), head.to(tu.DEV)
EPOCHS = 1 if tu.SMOKE else 80; bs = 256; steps = len(pool) // bs
opt = torch.optim.AdamW([*enc.parameters(), *head.parameters()], lr=1e-3, weight_decay=1e-4)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (steps * 5), 0.5 * (1 + math.cos(math.pi * s / (steps * EPOCHS)))))

def view(x):
    v = tu.augment(x, crop=(0.5, 1.0), jitter=0.4)
    colour = 1 + (torch.rand(len(v), 3, 1, 1, device=v.device) * 2 - 1) * 0.2
    return ((v * colour).clamp(0, 1) - 0.4) / 0.2

for ep in range(EPOCHS):
    order = np.random.permutation(len(pool)); tot = 0; n = 3 if tu.SMOKE else steps
    enc.train()
    for i in range(n):
        x = tu.batch(pool, order[i * bs:(i + 1) * bs])
        pair = torch.cat([view(x), view(x)])
        with torch.autocast("cuda", enabled=tu.DEV.type == "cuda"): z = head(enc(pair))     # mixed precision: fits in 8 GB
        z = F.normalize(z.float(), dim=1)
        sim = z @ z.T / 0.2; sim.fill_diagonal_(-1e9)
        target = torch.arange(len(x), device=z.device); target = torch.cat([target + len(x), target])
        loss = F.cross_entropy(sim, target)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
    if ep % 5 == 4 or ep == 0 or ep == EPOCHS - 1: print(f"epoch {ep + 1} loss {tot / n:.3f}", flush=True)

enc.eval(); torch.save(enc.state_dict(), "data/emb/simclr.pt"); feats = {}
with torch.no_grad():
    for fire in h.FIRES:
        Fd = h.load(fire); _, ims = h.chips(fire); ims = ims[Fd["keep"]]
        Z = torch.cat([enc((tu.batch(ims, slice(s, s + 512)) - 0.4) / 0.2).cpu() for s in range(0, len(ims), 512)])
        feats[fire] = Z.numpy(); n = F.normalize(Z, dim=1).to(tu.DEV)
        kn = torch.cat([(n[s:s + 2048] @ n.T).topk(11).values[:, -1].cpu() for s in range(0, len(n), 2048)])
        h.save("simclr_neighbour", fire, 1 - kn.numpy())
Fe = h.load("eaton"); mu, sd = feats["eaton"].mean(0), feats["eaton"].std(0) + 1e-6; Xe = (feats["eaton"] - mu) / sd
nb = Fe["bid"].max() + 1; f = (np.random.RandomState(0).permutation(nb) % 5)[Fe["bid"]]
clf = lambda i: LogisticRegression(C=0.01, max_iter=3000).fit(Xe[i], Fe["truth"][i])
oof = np.zeros(len(Xe))
for k in range(5): oof[f == k] = clf(f != k).predict_proba(Xe[f == k])[:, 1]
full = clf(np.ones(len(Xe), bool)); line = []
for fire in h.FIRES:
    Fd = h.load(fire); p = oof if fire == "eaton" else full.predict_proba((feats[fire] - mu) / sd)[:, 1]
    h.save("simclr_probe", fire, h.against(Fd["pred"], p)); line.append(f"{fire} {((p > .5) == Fd['truth']).mean():.3f}")
print("SimCLR features + linear probe trained on Eaton, as a classifier: " + " | ".join(line))
h.report(["conf", "flip", "simclr_neighbour", "simclr_probe"])
