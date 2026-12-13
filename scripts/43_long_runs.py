#!/usr/bin/env python3
"""Long runs: L1 training length, L2 long MAE pretraining, L3 long SimCLR. Expectations: results/long/PROTOCOL.md.
Resumable: finished rows are skipped and pretraining is checkpointed. SMOKE=1 runs everything in a few minutes."""
import copy, math, os, sys, time, numpy as np, pandas as pd, torch
from torch import nn
import torch.nn.functional as F
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from torchvision.models import resnet18, ResNet18_Weights
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h, experts as ex, torch_utils as tu
from damagemap_review.mae import MAE

SMOKE = tu.SMOKE; DEV = tu.DEV
OUT = Path("results/long" + ("_smoke" if SMOKE else "")); CK = OUT / "ck"; CK.mkdir(parents=True, exist_ok=True)
D = {}
for f in ("eaton", "palisades", "maui"):
    Fd = h.load(f); _, ims = h.chips(f); D[f] = (Fd, ims[Fd["keep"]])
SRC = ("eaton", "palisades")
t0 = time.time()
def say(*a): print(f"[{(time.time() - t0) / 60:7.1f} min]", *a, flush=True)

def measure(Fd, p, idx=None):
    idx = np.arange(len(p)) if idx is None else idx
    t = Fd["truth"][idx]; new = (p > .5).astype(int)
    r = dict(accuracy=(new == t).mean(), balanced_accuracy=(new[t == 1].mean() + (1 - new[t == 0]).mean()) / 2)
    if len(idx) == len(Fd["truth"]):
        s = h.against(Fd["pred"], p); i = h.pick(s, Fd["pred"], .1); r["recall"] = Fd["y"][i].sum() / Fd["y"].sum()
    return r

class Log:
    def __init__(self, name, keys):
        self.f = OUT / name; self.keys = keys
        self.rows = pd.read_csv(self.f).to_dict("records") if self.f.exists() else []
    def done(self, **k): return any(all(str(r[a]) == str(b) for a, b in k.items()) for r in self.rows)
    def add(self, rows): self.rows += rows; pd.DataFrame(self.rows).to_csv(self.f, index=False)

# ---------------- L1: how long should you fine-tune?
CHECK = [1, 2] if SMOKE else [1, 2, 3, 5, 10, 20, 30, 45, 60]

def resnet(init, seed):
    torch.manual_seed(seed)
    if init == "damagemap": m = copy.deepcopy(ex.base())
    else:
        m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if init == "imagenet" else None); m.fc = nn.Linear(512, 2); m = m.to(DEV)
    for p in m.parameters(): p.requires_grad_(True)
    return m

def l1():
    log = Log("l1_training_length.csv", None)
    for seed in range(1 if SMOKE else 3):
        for src in SRC:
            Fs, ims = D[src]; blocks = np.random.RandomState(seed).permutation(Fs["bid"].max() + 1)
            held = np.isin(Fs["bid"], blocks[:max(1, int(.2 * len(blocks)))])
            tr = np.where(~held)[0]; te = np.where(held)[0]
            for init in ("damagemap", "imagenet", "scratch"):
                if log.done(source=src, init=init, seed=seed, epoch=CHECK[-1], target="maui"): continue
                m = resnet(init, 100 * seed + 9); rng = np.random.RandomState(seed); bs = 64; steps = len(tr) // bs
                if SMOKE: steps = 5
                opt = torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=0.01)
                sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / steps))      # one warm-up epoch, then constant
                rows = []
                for ep in range(1, CHECK[-1] + 1):
                    m.train(); order = tr[rng.permutation(len(tr))]; tot = 0
                    for i in range(steps):
                        ii = order[i * bs:(i + 1) * bs]
                        loss = F.cross_entropy(m(tu.dm_input(tu.augment(tu.batch(ims, ii), crop=(0.8, 1.0), jitter=0.3))), torch.from_numpy(Fs["truth"][ii]).to(DEV))
                        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tot += loss.item()
                    if ep in CHECK:
                        base = dict(source=src, init=init, seed=seed, epoch=ep, train_loss=tot / steps)
                        rows.append(dict(base, target="same fire (held-out blocks)", **measure(Fs, ex.p_damaged(m, ims[te]), te)))
                        for f in D:
                            if f != src: rows.append(dict(base, target=f, **measure(D[f][0], ex.p_damaged(m, D[f][1]))))
                        say("L1", src, init, seed, "epoch", ep, " ".join(f"{r['target'].split()[0]}:{r['accuracy']:.3f}" for r in rows[-3:]))
                log.add(rows)

# ---------------- L2 and L3: was the pretraining just too short?
POOL = np.concatenate([h.chips(f)[1] for f in list(h.FIRES) + list(h.UNLABELED)])

class SimCLR(nn.Module):
    def __init__(self):
        super().__init__(); e = resnet18(); e.conv1 = nn.Conv2d(3, 64, 3, 1, 1, bias=False); e.fc = nn.Identity()
        self.enc = e; self.head = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 128)); self.dim = 512
    def features(self, x): return self.enc((x - 0.4) / 0.2)

def build(kind, seed=0):
    torch.manual_seed(seed)
    if kind == "mae": m = MAE(); m.dim = 192
    else: m = SimCLR()
    return m.to(DEV)

def view(x):
    v = tu.augment(x, crop=(0.5, 1.0), jitter=0.4)
    colour = 1 + (torch.rand(len(v), 3, 1, 1, device=v.device) * 2 - 1) * 0.2
    return ((v * colour).clamp(0, 1) - 0.4) / 0.2

def pretrain(kind, epochs):
    final = CK / f"{kind}_{epochs}.pt"; part = CK / f"{kind}_{epochs}.part"
    m = build(kind)
    if final.exists(): m.load_state_dict(torch.load(final, map_location=DEV)); return m
    bs = 256; steps = 3 if SMOKE else len(POOL) // bs; n = 2 if SMOKE else epochs
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.05, betas=(0.9, 0.95)) if kind == "mae" else torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, min((s + 1) / (steps * 5), 0.5 * (1 + math.cos(math.pi * s / (steps * n))))))
    # half precision needs loss scaling: without it the 800-epoch SimCLR run turned to nan between epochs 180 and 200
    scaler = torch.amp.GradScaler("cuda", enabled=kind == "simclr" and DEV.type == "cuda")
    start = 0
    if part.exists():
        c = torch.load(part, map_location=DEV); m.load_state_dict(c["m"]); opt.load_state_dict(c["o"]); sch.load_state_dict(c["s"]); start = c["ep"]
    for ep in range(start, n):
        m.train(); order = np.random.RandomState(ep).permutation(len(POOL)); tot = 0
        for i in range(steps):
            x = tu.batch(POOL, order[i * bs:(i + 1) * bs])
            if kind == "mae":
                err, hid = m(tu.augment(x, crop=(0.7, 1.0), jitter=0.2), 0.5); loss = (err * hid).sum() / hid.sum()
            else:
                pair = torch.cat([view(x), view(x)])
                with torch.autocast("cuda", enabled=DEV.type == "cuda"): z = m.head(m.enc(pair))
                z = F.normalize(z.float(), dim=1); sim = z @ z.T / 0.2; sim.fill_diagonal_(-1e9)
                target = torch.arange(len(x), device=DEV); target = torch.cat([target + len(x), target]); loss = F.cross_entropy(sim, target)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step(); tot += loss.item()
        if not math.isfinite(tot): raise RuntimeError(f"{kind} {epochs}: loss is not finite at epoch {ep + 1}")
        if ep == start or ep % 20 == 19 or ep == n - 1:
            say(kind, epochs, "epoch", ep + 1, f"loss {tot / steps:.3f}")
            torch.save(dict(m=m.state_dict(), o=opt.state_dict(), s=sch.state_dict(), ep=ep + 1), part)
    torch.save(m.state_dict(), final); part.unlink(missing_ok=True); return m

@torch.no_grad()
def feats(m, ims):
    m.eval(); return torch.cat([m.features(tu.batch(ims, slice(s, s + 512))).cpu() for s in range(0, len(ims), 512)]).numpy()

def finetune(m, seed, ims, labels, epochs=15, bs=128):
    torch.manual_seed(seed); m = copy.deepcopy(m); head = nn.Linear(m.dim, 2).to(DEV); rng = np.random.RandomState(seed)
    opt = torch.optim.AdamW([*m.parameters(), *head.parameters()], lr=5e-4, weight_decay=0.05); steps = 3 if SMOKE else len(ims) // bs
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 5e-4, total_steps=max(10, steps * (1 if SMOKE else epochs)))
    m.train()
    for _ in range(1 if SMOKE else epochs):
        order = rng.permutation(len(ims))
        for i in range(steps):
            ii = order[i * bs:(i + 1) * bs]
            loss = F.cross_entropy(head(m.features(tu.augment(tu.batch(ims, ii), crop=(0.8, 1.0), jitter=0.3))), torch.from_numpy(labels[ii]).to(DEV))
            opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    m.eval(); head.eval(); return m, head

@torch.no_grad()
def predict(m, head, ims):
    out = []
    for s in range(0, len(ims), 512):
        x = tu.batch(ims, slice(s, s + 512))
        out.append(torch.stack([torch.softmax(head(m.features(tu.dihedral(x, k))), 1)[:, 1] for k in range(4)]).mean(0).cpu())
    return torch.cat(out).numpy()

def evaluate(log, kind, epochs, m):
    Z = {f: feats(m, D[f][1]) for f in D}
    for src in SRC:
        Fs, ims = D[src]
        if log.done(method=kind, epochs=epochs, source=src, probe="finetune", seed=0 if SMOKE else 2, target="maui"): continue
        mu, sd = Z[src].mean(0), Z[src].std(0) + 1e-6
        clf = LogisticRegression(C=0.01, max_iter=3000).fit((Z[src] - mu) / sd, Fs["truth"]); rows = []
        for f in D:
            if f != src: rows.append(dict(method=kind, epochs=epochs, source=src, probe="linear", seed=0, target=f, **measure(D[f][0], clf.predict_proba((Z[f] - mu) / sd)[:, 1])))
        for seed in range(1 if SMOKE else 3):
            mm, head = finetune(m, seed, ims, Fs["truth"])
            for f in D:
                if f != src: rows.append(dict(method=kind, epochs=epochs, source=src, probe="finetune", seed=seed, target=f, **measure(D[f][0], predict(mm, head, D[f][1]))))
        log.add(rows); say("eval", kind, epochs, src, " ".join(f"{r['probe'][:3]}-{r['target'][:3]}:{r['recall']:.3f}" for r in rows[:4]))

def ssl():
    log = Log("l23_pretraining_length.csv", None)
    for kind in ("mae", "simclr"): evaluate(log, kind, 0, build(kind, 1))          # untrained control
    for kind, epochs in (("mae", 80), ("simclr", 80), ("mae", 320), ("simclr", 320), ("mae", 1280), ("simclr", 800)):
        evaluate(log, kind, epochs, pretrain(kind, epochs))

say("chips without labels:", len(POOL)); l1(); ssl(); say("DONE")
