#!/usr/bin/env python3
"""E3 error types, E4 photo-quality changes, E5 TENT batch order, E6 roof vs surroundings. Expectations: results/v7/PROTOCOL.md."""
import copy, io, sys, numpy as np, pandas as pd, torch
import torch.nn.functional as TF
from PIL import Image, ImageFilter
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h, experts as ex, torch_utils as tu
OUT = Path("results/v7"); OUT.mkdir(parents=True, exist_ok=True)
D = {}
for f in ("eaton", "palisades", "maui"):
    F = h.load(f); _, ims = h.chips(f); D[f] = (F, ims[F["keep"]])

def rank(s, pred):
    out = np.zeros(len(s))
    for c in (0, 1): out[pred == c] = pd.Series(s[pred == c]).rank(pct=True).values
    return out

def measure(F, s):
    i = h.pick(s, F["pred"], .1); got = F["y"][i]; pred = F["pred"][i]
    r = dict(recall=got.sum() / F["y"].sum())
    for c, name in ((0, "missed_damage"), (1, "false_alarm")):
        n = F["y"][F["pred"] == c].sum()
        r[name] = got[pred == c].sum() / n; r["n_" + name] = int(n); r["ceiling_" + name] = min(1.0, round(.1 * (F["pred"] == c).sum()) / n)
    return r

# ---- E4: photo-quality changes
def gamma(g): return lambda a: (255 * (a / 255.0) ** g).astype(np.uint8)
def stretch(a):
    lo, hi = np.percentile(a, (2, 98)); return np.clip((a - lo) * 255.0 / max(hi - lo, 1), 0, 255).astype(np.uint8)
def grayworld(a):
    m = a.reshape(-1, 3).mean(0); return np.clip(a * (m.mean() / np.maximum(m, 1)), 0, 255).astype(np.uint8)
def blur(a): return np.asarray(Image.fromarray(a).filter(ImageFilter.GaussianBlur(1)))
def jpeg(a):
    b = io.BytesIO(); Image.fromarray(a).save(b, "JPEG", quality=50); return np.asarray(Image.open(b).convert("RGB"))
TREAT = {"gamma 0.7": gamma(.7), "gamma 1.4": gamma(1.4), "contrast stretch": stretch, "gray world": grayworld, "blur": blur, "jpeg 50": jpeg}

def tent(ims, order, bs=64, lr=1e-4):
    torch.manual_seed(0); m = copy.deepcopy(ex.base()); params = []
    for p in m.parameters(): p.requires_grad_(False)
    m.eval()
    for l in ex.bn_layers(m):
        l.train()
        for p in (l.weight, l.bias): p.requires_grad_(True); params.append(p)
    opt = torch.optim.Adam(params, lr=lr)
    for s in range(0, len(ims) - bs + 1, bs):
        logp = TF.log_softmax(m(tu.dm_input(tu.batch(ims, order[s:s + bs]))), 1); loss = -(logp.exp() * logp).sum(1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    return m.eval()

signals, orders = [], []
adapted = {}
for f, (F, ims) in D.items():
    rng = np.random.RandomState(0)
    # E5
    for name, order in (("shuffled", rng.permutation(len(ims))), ("geographic", np.argsort(F["bid"], kind="stable")),
                        ("sorted by prediction", np.argsort(F["pred"], kind="stable"))):
        p = ex.p_damaged(tent(ims, order), ims); s = h.against(F["pred"], p)
        if name == "shuffled": adapted[f] = s
        orders.append(dict(fire=f, order=name, **measure(F, s), accuracy=((p > .5) == F["truth"]).mean(), changed=((p > .5) != F["pred"]).mean()))
        pd.DataFrame(orders).to_csv(OUT / "e5_batch_order.csv", index=False); print("E5", f, name, round(orders[-1]["recall"], 3), flush=True)
    flip = F["flip"]; conf = F["conf"]
    q = []
    for name, fn in TREAT.items():
        x = np.stack([fn(a) for a in ims]); s = h.against(F["pred"], ex.p_damaged(ex.base(), x, views=1)); q.append(s)
        signals.append(dict(fire=f, signal="photo: " + name, **measure(F, s)))
    quality = np.mean(q, axis=0); P = F["pred"]
    for name, s in (("confidence", conf), ("flips", flip), ("TENT", adapted[f]), ("photo changes", quality),
                    ("flips + photo", (rank(flip, P) + rank(quality, P)) / 2), ("TENT + flips", (rank(adapted[f], P) + rank(flip, P)) / 2),
                    ("TENT + photo", (rank(adapted[f], P) + rank(quality, P)) / 2)):
        signals.append(dict(fire=f, signal=name, **measure(F, s)))
    pd.DataFrame(signals).to_csv(OUT / "e3_e4_signals.csv", index=False); print("E4", f, "done", flush=True)

# ---- E6: roof or surroundings
FILL = (tu.MEAN.view(3).numpy() * 255).round().astype(np.uint8)
def mask(ims, kind):
    if kind == "full chip": return ims
    out = ims.copy()
    if kind == "surroundings only": out[:, 16:48, 16:48] = FILL
    else: out[:] = FILL; out[:, 16:48, 16:48] = ims[:, 16:48, 16:48]
    return out

rows = []
for src in ("eaton", "palisades"):
    for kind in ("full chip", "center only", "surroundings only"):
        x_src = mask(D[src][1], kind); tests = {f: mask(D[f][1], kind) for f in D if f != src}
        for seed in range(3):
            m = ex.train("damagemap", x_src, D[src][0]["truth"], seed=100 * seed + 9)
            for f, x in tests.items():
                F = D[f][0]; p = ex.p_damaged(m, x); new = p > .5; t = F["truth"] == 1
                rows.append(dict(source=src, target=f, input=kind, seed=seed, accuracy=(new == F["truth"]).mean(),
                                 balanced_accuracy=(new[t].mean() + (~new[~t]).mean()) / 2, majority_rate=max(t.mean(), 1 - t.mean()),
                                 damagemap_accuracy=(F["pred"] == F["truth"]).mean(), **measure(F, h.against(F["pred"], p))))
            pd.DataFrame(rows).to_csv(OUT / "e6_roof_vs_surroundings.csv", index=False); print("E6", src, kind, seed, flush=True)
print("DONE", flush=True)
