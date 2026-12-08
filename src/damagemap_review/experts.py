"""The two 'second opinion' methods: label-free adaptation of DamageMap, and a second network trained on one fire."""
import copy
from functools import lru_cache
import numpy as np, torch
import torch.nn.functional as F
from . import harness as h
from . import torch_utils as tu

@lru_cache(maxsize=1)
def base():
    return torch.load(h.MODEL, map_location=tu.DEV, weights_only=False).eval()   # team's own file

@torch.no_grad()
def p_damaged(model, ims, views=4, bs=128):
    model.eval(); out = []
    for s in range(0, len(ims), bs):
        x = tu.batch(ims, slice(s, s + bs))
        p = torch.stack([torch.softmax(model(tu.dm_input(tu.dihedral(x, k))), 1)[:, 1] for k in range(views)])
        out.append(p.mean(0).cpu())
    return torch.cat(out).numpy()

def bn_layers(m): return [l for l in m.modules() if isinstance(l, torch.nn.BatchNorm2d)]

def adapt(kind, ims, seed=0, lr=1e-4, bs=64):
    torch.manual_seed(seed); m = copy.deepcopy(base()); order = np.random.RandomState(seed).permutation(len(ims))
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
    opt = torch.optim.Adam(params, lr=lr)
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

def train(init, ims, labels, seed, epochs=3, bs=64):
    torch.manual_seed(seed); rng = np.random.RandomState(seed)
    if init == "damagemap": m = copy.deepcopy(base())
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
