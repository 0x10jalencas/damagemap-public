#!/usr/bin/env python3
"""Stress test of the MAE 'second opinion': both label sources, linear probe vs fine-tuning, MAE-pretrained vs
untrained encoder (control), 3 seeds. The score is the second model's probability against DamageMap's answer."""
import math, sys, numpy as np, pandas as pd, torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.linear_model import LogisticRegression
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h
from damagemap_review import torch_utils as tu
from damagemap_review.mae import MAE

DATA = {}
for fire in h.FIRES:
    Fd = h.load(fire); _, ims = h.chips(fire); DATA[fire] = (Fd, ims[Fd["keep"]])
SEEDS = range(3)

def encoder(init, seed):
    torch.manual_seed(seed); m = MAE()
    if init != "untrained": m.load_state_dict(torch.load(f"data/emb/{init}.pt", map_location="cpu"))
    return m.to(tu.DEV)

@torch.no_grad()
def features(m, ims):
    m.eval(); return torch.cat([m.features(tu.batch(ims, slice(s, s + 512))).cpu() for s in range(0, len(ims), 512)]).numpy()

def finetune(init, seed, ims, labels, epochs=30, bs=128):
    m = encoder(init, seed); head = nn.Linear(192, 2).to(tu.DEV); rng = np.random.RandomState(seed)
    params = [p for n, p in m.named_parameters() if n.split(".")[0] in ("embed", "enc", "norm") or n == "pos"]
    opt = torch.optim.AdamW([*params, *head.parameters()], lr=5e-4, weight_decay=0.05); steps = len(ims) // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=steps * epochs)
    m.train()
    for _ in range(epochs):
        order = rng.permutation(len(ims))
        for i in range(steps):
            ii = order[i * bs:(i + 1) * bs]
            loss = F.cross_entropy(head(m.features(tu.augment(tu.batch(ims, ii), crop=(0.8, 1.0), jitter=0.3))), torch.from_numpy(labels[ii]).to(tu.DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    m.eval(); head.eval(); return m, head

@torch.no_grad()
def predict(m, head, ims):
    out = []
    for s in range(0, len(ims), 512):
        x = tu.batch(ims, slice(s, s + 512))
        out.append(torch.stack([torch.softmax(head(m.features(tu.dihedral(x, k))), 1)[:, 1] for k in range(4)]).mean(0).cpu())
    return torch.cat(out).numpy()

rows = []
for src in ("eaton", "palisades"):
    Fs, ims_s = DATA[src]
    fold = (np.random.RandomState(0).permutation(Fs["bid"].max() + 1) % 3)[Fs["bid"]]
    for init in ("mae50", "mae75", "untrained"):
        for kind in ("linear", "finetune"):
            for seed in SEEDS:
                if kind == "linear" and init != "untrained" and seed > 0: continue      # deterministic
                preds = {}
                if kind == "linear":
                    m = encoder(init, seed); Z = {f: features(m, d[1]) for f, d in DATA.items()}
                    mu, sd = Z[src].mean(0), Z[src].std(0) + 1e-6
                    clf = lambda i: LogisticRegression(C=0.01, max_iter=3000).fit(((Z[src] - mu) / sd)[i], Fs["truth"][i])
                    preds[src] = np.zeros(len(ims_s))
                    for k in range(3): preds[src][fold == k] = clf(fold != k).predict_proba(((Z[src] - mu) / sd)[fold == k])[:, 1]
                    full = clf(np.ones(len(ims_s), bool))
                    for f in h.FIRES:
                        if f != src: preds[f] = full.predict_proba((Z[f] - mu) / sd)[:, 1]
                else:
                    preds[src] = np.zeros(len(ims_s))
                    for k in range(3):
                        m, head = finetune(init, seed * 10 + k, ims_s[fold != k], Fs["truth"][fold != k]); preds[src][fold == k] = predict(m, head, ims_s[fold == k])
                    m, head = finetune(init, seed * 10 + 9, ims_s, Fs["truth"])
                    for f in h.FIRES:
                        if f != src: preds[f] = predict(m, head, DATA[f][1])
                for f, p in preds.items():
                    Fd = DATA[f][0]; s = h.against(Fd["pred"], p)
                    h.save(f"so_{init}_{kind}_{src}_s{seed}", f, s)
                    rows.append(dict(labels_from=src, tested_on=f, encoder=init, head=kind, seed=seed,
                                     accuracy=((p > .5) == Fd["truth"]).mean(), cap10=h.capture(s, Fd), with_flip=h.capture(h.with_flip(s, Fd), Fd)))
                print(src, init, kind, seed, " ".join(f"{f}:{rows[-3 + i]['cap10']:.3f}" for i, f in enumerate(preds)), flush=True)
    pd.DataFrame(rows).to_csv("results/second_opinion.csv", index=False)

R = pd.DataFrame(rows); R.to_csv("results/second_opinion.csv", index=False)
pd.set_option("display.width", 200)
for col in ("cap10", "with_flip", "accuracy"):
    print(f"\n{col} (mean over seeds)")
    print(R.groupby(["encoder", "head", "labels_from", "tested_on"])[col].mean().unstack(["labels_from", "tested_on"]).round(3).to_string())
print("\nbars to clear:", {f: (round(h.capture(d[0]["conf"], d[0]), 3), round(h.capture(d[0]["flip"], d[0]), 3)) for f, d in DATA.items()}, "(confidence, flip/rotate)")
