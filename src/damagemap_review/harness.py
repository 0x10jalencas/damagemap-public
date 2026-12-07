"""One fair test for every review score. Score convention: higher = DamageMap's original prediction more likely wrong."""
import os
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
DM = Path.home() / "WUI/damage-map-v2"
FIRES = {"eaton": DM / "data/fires/eaton-2025", "palisades": DM / "data/_from_CS_copy/fires/palisades-2025",
         "maui": ROOT / "data/maui-2023-labeled"}
UNLABELED = {"nwt": DM / "data/_from_CS_copy/fires/nwt-2023"}
MODEL = DM / "models/DamageMap_Resnet_model_trained_on_xbd_.pth"

def chips(fire):
    """(index, uint8 images n x 64 x 64 x 3), cached"""
    from PIL import Image
    f = ROOT / f"data/chips/{fire}.npz"
    if f.exists():
        z = np.load(f); return z["index"], z["images"]
    d = (FIRES | UNLABELED)[fire] / "all_building_imgs"
    idx = np.array(sorted(int(p[:-4]) for p in os.listdir(d) if p.endswith(".jpg")))
    ims = np.stack([np.asarray(Image.open(d / f"{i}.jpg").convert("RGB").resize((64, 64))) for i in idx])
    np.savez_compressed(f, index=idx, images=ims); return idx, ims

def load(fire):
    z = np.load(ROOT / f"data/emb/{fire}_tta.npz")
    p = FIRES[fire] / "inference_predictions.csv"
    if not p.exists(): p = FIRES[fire] / "wildfire_ALL.csv"
    d = pd.read_csv(p).set_index("INDEX").reindex(z["index"])
    keep = d.DAMAGE.isin(["No Damage", "Destroyed (>50%)"]).values; d = d[keep]
    L = z["resnet"][keep].astype(np.float64); m = L[:, :, 1] - L[:, :, 0]
    truth = (d.DAMAGE == "Destroyed (>50%)").values.astype(int); pred = (m[:, 0] > 0).astype(int)
    sign = np.where(pred == 1, 1.0, -1.0)[:, None]; doubt = 1 / (1 + np.exp(np.clip(sign * m, -60, 60)))
    X = d.LONGITUDE.values * np.cos(np.radians(d.LATITUDE.mean())) * 111320; Y = d.LATITUDE.values * 110540
    bid = pd.factorize(pd.Series(np.floor(X / 750).astype(int).astype(str) + "_" + np.floor(Y / 750).astype(int).astype(str)))[0]
    return dict(index=z["index"][keep], keep=keep, truth=truth, pred=pred, y=(pred != truth).astype(int),
                conf=-sign[:, 0] * m[:, 0], flip=doubt[:, :8].mean(1), doubt=doubt, bid=bid)

def against(pred, p_damaged):
    """second opinion: probability another model gives to the class DamageMap did NOT pick"""
    return np.where(pred == 1, 1 - p_damaged, p_damaged)

def save(method, fire, score):
    np.save(ROOT / f"results/scores/{method}__{fire}.npy", np.asarray(score, dtype=np.float64))

def pick(s, pred, budget, per_class=True):
    if not per_class: return np.argsort(-s, kind="stable")[:int(round(budget * len(s)))]
    return np.concatenate([np.where(pred == c)[0][np.argsort(-s[pred == c], kind="stable")[:int(round(budget * (pred == c).sum()))]] for c in (0, 1)])

def capture(s, F, i=None, budget=.1, per_class=True):
    i = slice(None) if i is None else i
    s, y, pred = s[i], F["y"][i], F["pred"][i]
    return y[pick(s, pred, budget, per_class)].sum() / y.sum()

def with_flip(s, F):
    """label-free combination: average of within-class percentile ranks"""
    out = np.zeros(len(s))
    for c in (0, 1):
        m = F["pred"] == c
        out[m] = (pd.Series(s[m]).rank(pct=True).values + pd.Series(F["flip"][m]).rank(pct=True).values) / 2
    return out

def evaluate(methods, boot=1000):
    rows = []
    for fire in FIRES:
        F = load(fire); by = [np.where(F["bid"] == b)[0] for b in range(F["bid"].max() + 1)]; rng = np.random.RandomState(0)
        samples = [np.concatenate([by[b] for b in rng.randint(0, len(by), len(by))]) for _ in range(boot)]
        samples = [i for i in samples if F["y"][i].sum() >= 10]
        base = {k: np.array([capture(F[k], F, i) for i in samples]) for k in ("conf", "flip")}
        for name in methods:
            f = ROOT / f"results/scores/{name}__{fire}.npy"
            if name in ("conf", "flip"): s = F[name]
            elif f.exists(): s = np.load(f)
            else: continue
            combo = s if name == "flip" else with_flip(s, F)
            v = np.array([capture(s, F, i) for i in samples]); c = np.array([capture(combo, F, i) for i in samples])
            dv, dc = np.percentile(v - base["conf"], [2.5, 97.5]), np.percentile(c - base["flip"], [2.5, 97.5])
            rows.append(dict(fire=fire, method=name, AUROC=roc_auc_score(F["y"], s), cap10=capture(s, F), cap10_one_list=capture(s, F, per_class=False),
                             vs_conf_lo=dv[0], vs_conf_hi=dv[1], with_flip=capture(combo, F), adds_to_flip=capture(combo, F) - capture(F["flip"], F),
                             adds_lo=dc[0], adds_hi=dc[1]))
    return pd.DataFrame(rows)

def report(methods):
    R = evaluate(methods)
    mark = lambda lo, hi: " *" if lo > 0 else " (worse)" if hi < 0 else ""
    R["alone"] = [f"{r.cap10:.3f}{mark(r.vs_conf_lo, r.vs_conf_hi)}" for r in R.itertuples()]
    R["added to flip"] = [f"{r.adds_to_flip:+.3f}{mark(r.adds_lo, r.adds_hi)}" for r in R.itertuples()]
    t = R.pivot_table(index="method", columns="fire", values=["AUROC", "alone", "added to flip"], aggfunc="first")
    pd.set_option("display.width", 220)
    print(t.reindex([m for m in methods if m in t.index]).to_string())
    return R
