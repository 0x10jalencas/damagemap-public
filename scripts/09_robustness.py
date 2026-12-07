#!/usr/bin/env python3
"""How solid is the flip/rotate result? Uses the cached files from 03 and 07.
(a) what flip/rotate adds when BOTH sides use the same class split, with block-bootstrap intervals at several block sizes;
(b) different ways of splitting the budget between predicted classes;
(c) feedback loop with different batch sizes and random starting batches.
Usage: python scripts/09_robustness.py results/robust name=FIRE_DIR [...]
"""
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
out, fires = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])

def load(fire, fire_dir):
    z, e = np.load(f"data/emb/{fire}_tta.npz"), np.load(f"data/emb/{fire}.npz")
    assert (z["index"] == e["index"]).all()
    f = os.path.join(fire_dir, "inference_predictions.csv")
    if not os.path.exists(f): f = os.path.join(fire_dir, "wildfire_ALL.csv")
    d = pd.read_csv(f).set_index("INDEX").reindex(z["index"])
    keep = d.DAMAGE.isin(["No Damage", "Destroyed (>50%)"]).values; d = d[keep]
    L = z["resnet"][keep].astype(np.float64); m = L[:, :, 1] - L[:, :, 0]
    pred = (m[:, 0] > 0).astype(int); y = (pred != (d.DAMAGE == "Destroyed (>50%)").values.astype(int)).astype(int)
    sign = np.where(pred == 1, 1.0, -1.0)[:, None]; doubt = 1 / (1 + np.exp(np.clip(sign * m, -60, 60)))
    X = d.LONGITUDE.values * np.cos(np.radians(d.LATITUDE.mean())) * 111320; Y = d.LATITUDE.values * 110540
    return dict(y=y, pred=pred, margin=sign[:, 0] * m[:, 0], doubt=doubt, emb=e["dm"][keep].astype(np.float64), X=X, Y=Y)

def pick(s, pred, budget, share_u=None):
    """share_u: fraction of the review budget given to predicted-undamaged; None = proportional to class size"""
    n = int(round(budget * len(s))); iu, idm = np.where(pred == 0)[0], np.where(pred == 1)[0]
    ku = int(round(budget * len(iu))) if share_u is None else min(len(iu), int(round(share_u * n)))
    kd = int(round(budget * len(idm))) if share_u is None else min(len(idm), n - ku)
    return np.concatenate([iu[np.argsort(-s[iu], kind="stable")[:ku]], idm[np.argsort(-s[idm], kind="stable")[:kd]]])

added, split, loop = [], [], []
for fire, path in fires.items():
    F = load(fire, path); y, pred = F["y"], F["pred"]
    conf, tta = -F["margin"], F["doubt"][:, :8].mean(1)
    cap = lambda s, i, b, su=None: y[i][pick(s[i], pred[i], b, su)].sum() / y[i].sum()
    all_i = np.arange(len(y))
    for block in (250, 750, 1500):
        bid = pd.factorize(pd.Series(np.floor(F["X"] / block).astype(int).astype(str) + "_" + np.floor(F["Y"] / block).astype(int).astype(str)))[0]
        by = [np.where(bid == b)[0] for b in range(bid.max() + 1)]; rng = np.random.RandomState(0)
        samples = [np.concatenate([by[b] for b in rng.randint(0, len(by), len(by))]) for _ in range(1000)]
        samples = [i for i in samples if y[i].sum() >= 10]
        for b in (.05, .1, .2):
            v = np.array([cap(tta, i, b) - cap(conf, i, b) for i in samples]); q = np.percentile(v, [2.5, 97.5])
            added.append(dict(fire=fire, block_m=block, budget=b, confidence_split=cap(conf, all_i, b), flip_split=cap(tta, all_i, b),
                              diff=cap(tta, all_i, b) - cap(conf, all_i, b), lo=q[0], hi=q[1]))
    for su in (None, .25, .5, .75):
        split.append(dict(fire=fire, split="proportional" if su is None else f"{su:.0%} to predicted undamaged",
                          confidence=cap(conf, all_i, .1, su), flip_rotate=cap(tta, all_i, .1, su)))
    logit = lambda p: np.log(np.clip(p, 1e-12, 1 - 1e-12) / (1 - np.clip(p, 1e-12, 1 - 1e-12)))
    small = np.c_[F["margin"], logit(tta), logit(F["doubt"][:, 8:].mean(1)), pred]
    X = np.c_[StandardScaler().fit_transform(small), StandardScaler().fit_transform(F["emb"]) / 8]
    n = len(y); total = int(round(.1 * n))
    for batch_frac in (.005, .01, .025, .05):
        for start in ("flip/rotate", "random 0", "random 1", "random 2"):
            batch = int(round(batch_frac * n)); done = np.zeros(n, bool)
            first = pick(tta, pred, batch_frac) if start == "flip/rotate" else np.random.RandomState(int(start[-1])).choice(n, batch, replace=False)
            done[first] = True
            while done.sum() < total:
                rest = np.where(~done)[0]; k = min(batch, total - done.sum())
                s = tta[rest] if min(y[done].sum(), (y[done] == 0).sum()) < 5 else LogisticRegression(C=0.1, max_iter=2000).fit(X[done], y[done]).decision_function(X[rest])
                done[rest[np.argsort(-s, kind="stable")[:k]]] = True
            loop.append(dict(fire=fire, batch=f"{batch_frac:.1%}", start=start.split()[0], share=y[done].sum() / n * n / y.sum()))

A, S, L = pd.DataFrame(added), pd.DataFrame(split), pd.DataFrame(loop)
os.makedirs(os.path.dirname(out), exist_ok=True)
A.to_csv(out + "_added.csv", index=False); S.to_csv(out + "_split.csv", index=False); L.to_csv(out + "_loop.csv", index=False)
pd.set_option("display.width", 200)
A["txt"] = A.apply(lambda r: f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" + (" *" if r.lo > 0 else " (worse)" if r.hi < 0 else ""), axis=1)
print("What flip/rotate adds over confidence, both with the same share of each class")
print(A.pivot_table(index=["budget", "block_m"], columns="fire", values="txt", aggfunc="first").to_string())
print("\nErrors found at 10% by how the budget is split")
print(S.set_index(["fire", "split"]).round(3).to_string())
print("\nFeedback loop at a 10% total budget (mean over starts: min - max)")
g = L.groupby(["batch", "fire"]).share.agg(["mean", "min", "max"])
print(g.apply(lambda r: f"{r['mean']:.3f} ({r['min']:.3f}-{r['max']:.3f})", axis=1).unstack("fire").to_string())
