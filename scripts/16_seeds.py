#!/usr/bin/env python3
"""Do the two best second opinions hold across random seeds? (a) TENT adaptation, 10 seeds + a lower and higher learning rate;
(b) DamageMap fine-tuned on one fire's labels, 5 seeds (seed also changes which areas are held out)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import roc_auc_score
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h
from damagemap_review import torch_utils as tu
from damagemap_review import experts as ex

DATA = {}
for fire in h.FIRES:
    Fd = h.load(fire); _, ims = h.chips(fire); ims = ims[Fd["keep"]]
    if tu.SMOKE: Fd = {k: v[::20] for k, v in Fd.items() if k != "keep"}; ims = ims[::20]
    DATA[fire] = (Fd, ims)
rows = []
filename = lambda method, views, seed: "seed_" + method.replace("/", "div").replace(" ", "_") + f"_{views}v_s{seed}"

def record(method, fire, seed, p, views, held_out=False):
    Fd = DATA[fire][0]; s = h.against(Fd["pred"], p)
    if not tu.SMOKE: h.save(filename(method, views, seed), fire, s)
    rows.append(dict(method=method, fire=fire, seed=seed, views=views, own_fire=held_out, cap10=h.capture(s, Fd), AUROC=roc_auc_score(Fd["y"], s),
                     with_flip=h.capture(h.with_flip(s, Fd), Fd), accuracy=((p > .5) == Fd["truth"]).mean()))
    pd.DataFrame(rows).to_csv("results/seeds.csv", index=False)

SEEDS_A = range(1 if tu.SMOKE else 10)
for fire, (Fd, ims) in DATA.items():
    for method, lr, seeds in (("tent", 1e-4, SEEDS_A), ("tent lr/3", 3e-5, SEEDS_A[:3]), ("tent lr x3", 3e-4, SEEDS_A[:3])):
        for seed in seeds:
            m = ex.adapt("tent", ims, seed=seed, lr=lr)
            for views in (1, 4): record(method, fire, seed, ex.p_damaged(m, ims, views), views)
            del m
        print(fire, method, "done", flush=True)

for seed in range(1 if tu.SMOKE else 5):
    for src in ("eaton", "palisades"):
        Fs, ims_s = DATA[src]
        f = (np.random.RandomState(seed).permutation(Fs["bid"].max() + 1) % 3)[Fs["bid"]]
        oof = np.zeros(len(ims_s))
        for k in range(3):
            m = ex.train("damagemap", ims_s[f != k], Fs["truth"][f != k], seed=100 * seed + k); oof[f == k] = ex.p_damaged(m, ims_s[f == k]); del m
        record(f"net from {src}", src, seed, oof, 4, held_out=True)
        m = ex.train("damagemap", ims_s, Fs["truth"], seed=100 * seed + 9)
        for tgt, (Ft, ims_t) in DATA.items():
            if tgt != src: record(f"net from {src}", tgt, seed, ex.p_damaged(m, ims_t), 4)
        del m
        print("seed", seed, "net from", src, "done", flush=True)

R = pd.DataFrame(rows)
bars = {f: (h.capture(d[0]["conf"], d[0]), h.capture(d[0]["flip"], d[0])) for f, d in DATA.items()}
print("\nbars (confidence, flip/rotate):", {f: (round(float(a), 3), round(float(b), 3)) for f, (a, b) in bars.items()})
g = R.groupby(["method", "views", "fire"])
t = pd.DataFrame({"seeds": g.cap10.size(), "mean": g.cap10.mean(), "min": g.cap10.min(), "max": g.cap10.max(),
                  "beat_conf": g.apply(lambda d: (d.cap10 > bars[d.name[2]][0]).mean()), "beat_flip": g.apply(lambda d: (d.cap10 > bars[d.name[2]][1]).mean()),
                  "accuracy": g.accuracy.mean()})
pd.set_option("display.width", 160); print(t.round(3).to_string()); t.to_csv("results/seeds_summary.csv")
