#!/usr/bin/env python3
"""Needs results of 03 and 07 (data/emb/<fire>.npz and <fire>_tta.npz).
(a) checks on the flip/rotate score, (b) one global review list vs the same share of each predicted class,
(c) reviewer-feedback loop: review in batches, refit a small error model on what was reviewed, re-rank.
Usage: python scripts/08_budget_and_feedback.py results/budget name=FIRE_DIR [...]
"""
import os, sys, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
out, fires = sys.argv[1], dict(a.split("=", 1) for a in sys.argv[2:])
DEDUP = float(os.environ.get("DEDUP_METERS", 0))   # >0: keep one building per grid cell of this size

def load(fire, fire_dir):
    z, e = np.load(f"data/emb/{fire}_tta.npz"), np.load(f"data/emb/{fire}.npz")
    assert (z["index"] == e["index"]).all()
    f = os.path.join(fire_dir, "inference_predictions.csv")
    if not os.path.exists(f): f = os.path.join(fire_dir, "wildfire_ALL.csv")
    d = pd.read_csv(f).set_index("INDEX").reindex(z["index"])
    keep = d.DAMAGE.isin(["No Damage", "Destroyed (>50%)"]).values; d = d[keep]
    L = z["resnet"][keep].astype(np.float64); m = L[:, :, 1] - L[:, :, 0]
    truth = (d.DAMAGE == "Destroyed (>50%)").values.astype(int); pred = (m[:, 0] > 0).astype(int)
    sign = np.where(pred == 1, 1.0, -1.0)[:, None]
    doubt = 1 / (1 + np.exp(np.clip(sign * m, -60, 60)))
    X = d.LONGITUDE.values * np.cos(np.radians(d.LATITUDE.mean())) * 111320; Y = d.LATITUDE.values * 110540
    bid = pd.factorize(pd.Series(np.floor(X / 750).astype(int).astype(str) + "_" + np.floor(Y / 750).astype(int).astype(str)))[0]
    out = dict(truth=truth, pred=pred, y=(pred != truth).astype(int), margin=sign[:, 0] * m[:, 0], doubt=doubt,
               emb=e["dm"][keep].astype(np.float64), bid=bid)
    if DEDUP:
        first = ~pd.DataFrame({"x": np.round(X / DEDUP), "y": np.round(Y / DEDUP)}).duplicated().values
        print(f"{fire}: dedup {len(first)} -> {first.sum()}")
        out = {k: v[first] for k, v in out.items()}
    return out

def pick(s, pred, budget, per_class):
    """indices to review"""
    if not per_class: return np.argsort(-s, kind="stable")[:int(round(budget * len(s)))]
    return np.concatenate([np.where(pred == c)[0][np.argsort(-s[pred == c], kind="stable")[:int(round(budget * (pred == c).sum()))]] for c in (0, 1)])

def capture(s, y, pred, budget, per_class): return y[pick(s, pred, budget, per_class)].sum() / y.sum()

D = {f: load(f, p) for f, p in fires.items()}
checks, policy, loop = [], [], []
for fire, F in D.items():
    y, pred, doubt = F["y"], F["pred"], F["doubt"]
    scores = {"confidence": -F["margin"], "flip/rotate average": doubt[:, :8].mean(1)}
    avg_pred = np.where(doubt[:, :8].mean(1) > .5, 1 - pred, pred)
    flips = (doubt[:, :8] > .5).any(1)
    checks.append(dict(fire=fire, accuracy_original=1 - y.mean(), accuracy_if_averaged=(avg_pred == F["truth"]).mean(),
                       errors_with_a_disagreeing_view=flips[y == 1].mean(), correct_with_a_disagreeing_view=flips[y == 0].mean(),
                       cap10_2views=capture(doubt[:, [0, 2]].mean(1), y, pred, .1, True), cap10_4rotations=capture(doubt[:, :4].mean(1), y, pred, .1, True),
                       cap10_8views=capture(doubt[:, :8].mean(1), y, pred, .1, True)))
    by = [np.where(F["bid"] == b)[0] for b in range(F["bid"].max() + 1)]; rng = np.random.RandomState(0)
    samples = [np.concatenate([by[b] for b in rng.randint(0, len(by), len(by))]) for _ in range(1000)]
    for b in (.05, .1, .2):
        ref = np.array([capture(scores["confidence"][i], y[i], pred[i], b, False) for i in samples if y[i].sum() >= 10])
        for nm, s in scores.items():
            for per_class in (False, True):
                v = np.array([capture(s[i], y[i], pred[i], b, per_class) for i in samples if y[i].sum() >= 10])
                q = np.percentile(v - ref, [2.5, 97.5])
                idx = pick(s, pred, b, per_class)
                policy.append(dict(fire=fire, budget=b, scorer=nm, policy="same share of each class" if per_class else "one list",
                                   reviewed=len(idx), errors_found=int(y[idx].sum()), share=y[idx].sum() / y.sum(), diff_lo=q[0], diff_hi=q[1]))
    # feedback loop: 10 batches of 1% of buildings
    n = len(y); batch = int(round(.01 * n))
    logit = lambda p: np.log(np.clip(p, 1e-12, 1 - 1e-12) / (1 - np.clip(p, 1e-12, 1 - 1e-12)))
    small = np.c_[F["margin"], logit(doubt[:, :8].mean(1)), logit(doubt[:, 8:].mean(1)), pred]
    feats = {"loop: scores only": StandardScaler().fit_transform(small),
             "loop: scores + embedding": np.c_[StandardScaler().fit_transform(small), StandardScaler().fit_transform(F["emb"]) / 8]}
    for start, s0 in (("confidence", scores["confidence"]), ("flip/rotate", scores["flip/rotate average"])):
        for nm, X in feats.items():
            done = np.zeros(n, bool); done[pick(s0, pred, .01, True)] = True
            for step in range(2, 11):
                rest = np.where(~done)[0]
                if len(np.unique(y[done])) < 2 or y[done].sum() < 5: s = s0[rest]
                else: s = LogisticRegression(C=0.1, max_iter=2000).fit(X[done], y[done]).decision_function(X[rest])
                done[rest[np.argsort(-s, kind="stable")[:batch]]] = True
            loop.append(dict(fire=fire, method=f"{nm} (start: {start})", reviewed=int(done.sum()), share=y[done].sum() / y.sum()))
    for nm, s in scores.items():
        for per_class in (False, True):
            idx = pick(s, pred, .1, per_class)
            loop.append(dict(fire=fire, method=f"static: {nm}, {'per class' if per_class else 'one list'}", reviewed=len(idx), share=y[idx].sum() / y.sum()))

C, P, Lp = pd.DataFrame(checks), pd.DataFrame(policy), pd.DataFrame(loop)
os.makedirs(os.path.dirname(out), exist_ok=True)
C.to_csv(out + "_checks.csv", index=False); P.to_csv(out + "_policy.csv", index=False); Lp.to_csv(out + "_loop.csv", index=False)
pd.set_option("display.width", 220)
print(C.set_index("fire").T.round(3).to_string())
P["txt"] = P.apply(lambda r: f"{r.share:.3f}" + (" *" if r.diff_lo > 0 else " (worse)" if r.diff_hi < 0 else ""), axis=1)
print("\nShare of all errors found (* / worse: 95% interval of difference from 'confidence, one list' excludes zero)")
print(P.pivot_table(index=["scorer", "policy", "budget"], columns="fire", values="txt", aggfunc="first").to_string())
print("\nAt a 10% budget, feedback loop vs static")
print(Lp.pivot_table(index="method", columns="fire", values="share").round(3).to_string())
