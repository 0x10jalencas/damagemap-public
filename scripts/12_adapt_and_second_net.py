#!/usr/bin/env python3
"""E18: adapt DamageMap to each fire WITHOUT labels (batch-norm statistics, entropy minimisation, orientation consistency).
E19: a second network trained on one fire's labels (starting from DamageMap or ImageNet); its disagreement with DamageMap is the score."""
import copy, sys, numpy as np, torch
import torch.nn.functional as F
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h
from damagemap_review import torch_utils as tu

torch.manual_seed(0)
base = torch.load(h.MODEL, map_location=tu.DEV, weights_only=False).eval()   # team's own file
DATA = {}
for fire in h.FIRES:
    Fd = h.load(fire); _, ims = h.chips(fire); ims = ims[Fd["keep"]]
    if tu.SMOKE: Fd = {k: v[::20] for k, v in Fd.items() if k != "keep"}; ims = ims[::20]
    DATA[fire] = (Fd, ims)

@torch.no_grad()
def p_damaged(model, ims, views=4, bs=128):
    model.eval(); out = []
    for s in range(0, len(ims), bs):
        x = tu.batch(ims, slice(s, s + bs))
        p = torch.stack([torch.softmax(model(tu.dm_input(tu.dihedral(x, k))), 1)[:, 1] for k in range(views)])
        out.append(p.mean(0).cpu())
    return torch.cat(out).numpy()

def bn_layers(m): return [l for l in m.modules() if isinstance(l, torch.nn.BatchNorm2d)]

def adapt(kind, ims, bs=64):
    m = copy.deepcopy(base); order = np.random.RandomState(0).permutation(len(ims))
    steps = range(0, len(ims) - bs + 1, bs)
    if tu.SMOKE: steps = list(steps)[:3]
    if kind == "adabn":
        m.eval()
        for l in bn_layers(m): l.reset_running_stats(); l.momentum = None; l.train()
        with torch.no_grad():
            for s in steps: m(tu.dm_input(tu.augment(tu.batch(ims, order[s:s + bs]), crop=(1, 1), jitter=0)))
        return m.eval()
    params = []
    for p in m.parameters(): p.requires_grad_(False)
    for l in bn_layers(m):
        for p in (l.weight, l.bias): p.requires_grad_(True); params.append(p)
    opt = torch.optim.Adam(params, lr=1e-4)
    m.eval()
    if kind == "tent":
        for l in bn_layers(m): l.train()
    for _ in range(1 if kind == "tent" else 2):
        for s in steps:
            x = tu.batch(ims, order[s:s + bs])
            if kind == "tent":
                logp = F.log_softmax(m(tu.dm_input(x)), 1); loss = -(logp.exp() * logp).sum(1).mean()
            else:   # orientation consistency
                a, b = np.random.choice(8, 2, replace=False)
                la, lb = F.log_softmax(m(tu.dm_input(tu.dihedral(x, int(a)))), 1), F.log_softmax(m(tu.dm_input(tu.dihedral(x, int(b)))), 1)
                target = ((la.exp() + lb.exp()) / 2).detach()
                loss = -(target * (la + lb) / 2).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()

print("E18  accuracy (single view -> 4-rotation average)")
for fire, (Fd, ims) in DATA.items():
    line = [f"{fire}: original {1 - Fd['y'].mean():.3f}"]
    for kind in ("adabn", "tent", "consistency"):
        m = adapt(kind, ims); p1, p8 = p_damaged(m, ims, 1), p_damaged(m, ims, 4)
        h.save(kind, fire, h.against(Fd["pred"], p8)); h.save(kind + "_1view", fire, h.against(Fd["pred"], p1))
        line.append(f"{kind} {((p1 > .5) == Fd['truth']).mean():.3f}->{((p8 > .5) == Fd['truth']).mean():.3f}")
        del m
    print(" | ".join(line), flush=True)

def train(init, ims, labels, seed, epochs=3, bs=64):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    if init == "damagemap": m = copy.deepcopy(base)
    else:
        from torchvision.models import resnet18, ResNet18_Weights
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1); m.fc = torch.nn.Linear(512, 2); m = m.to(tu.DEV)
    for p in m.parameters(): p.requires_grad_(True)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.01)
    steps_per = len(ims) // bs; sch = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-4, total_steps=max(2, steps_per * epochs))
    m.train()
    for ep in range(1 if tu.SMOKE else epochs):
        order = rng.permutation(len(ims))
        for i in range(3 if tu.SMOKE else steps_per):
            ii = order[i * bs:(i + 1) * bs]
            loss = F.cross_entropy(m(tu.dm_input(tu.augment(tu.batch(ims, ii), crop=(0.8, 1.0), jitter=0.3))), torch.from_numpy(labels[ii]).to(tu.DEV))
            opt.zero_grad(); loss.backward(); opt.step()
            if not tu.SMOKE: sch.step()
    return m.eval()

print("\nE19  second network trained on labels (accuracy, 4 rotations)")
for src in ("eaton", "palisades"):
    Fs, ims_s = DATA[src]
    nb = Fs["bid"].max() + 1; fold = np.random.RandomState(0).permutation(nb) % 3; f = fold[Fs["bid"]]
    for init in ("damagemap", "imagenet"):
        name = f"net_{init}_{src}"
        oof = np.zeros(len(ims_s))
        for k in range(3):
            m = train(init, ims_s[f != k], Fs["truth"][f != k], seed=k); oof[f == k] = p_damaged(m, ims_s[f == k]); del m
        h.save(name, src, h.against(Fs["pred"], oof)); acc = [f"{src}(held-out blocks) {((oof > .5) == Fs['truth']).mean():.3f}"]
        models = [train(init, ims_s, Fs["truth"], seed=10 + s) for s in range(2)]
        for tgt, (Ft, ims_t) in DATA.items():
            if tgt == src: continue
            ps = np.stack([p_damaged(m, ims_t) for m in models]); p = ps.mean(0)
            h.save(name, tgt, h.against(Ft["pred"], p)); acc.append(f"{tgt} {((p > .5) == Ft['truth']).mean():.3f}")
        del models
        print(f"{name}: " + " | ".join(acc), flush=True)

if not tu.SMOKE: h.report(["conf", "flip", "adabn", "tent", "consistency", "net_damagemap_eaton", "net_imagenet_eaton", "net_damagemap_palisades", "net_imagenet_palisades"])
