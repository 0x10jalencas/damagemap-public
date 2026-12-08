"""Spatial-neighbour study: label-independent neighbourhoods, exact review budgets, expected tie-breaking, paired block bootstrap."""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score
from . import harness as h

BUDGETS = (.01, .05, .10, .20)
BINARY = {"Destroyed (>50%)": 1, "No Damage": 0}

def to_xy(lon, lat):
    """local equirectangular metres"""
    return np.c_[lon * np.cos(np.radians(np.mean(lat))) * 111320, lat * 110540]

def from_logits(L):
    m = L[:, :, 1] - L[:, :, 0]; pred = (m[:, 0] > 0).astype(int); sign = np.where(pred == 1, 1.0, -1.0)[:, None]
    doubt = 1 / (1 + np.exp(np.clip(sign * m, -60, 60)))
    return dict(pred=pred, p_dam=1 / (1 + np.exp(-np.clip(m[:, 0], -60, 60))), doubt0=doubt[:, 0], conf_score=-sign[:, 0] * m[:, 0],
                confidence=1 - doubt[:, 0], flip=doubt[:, :8].mean(1))

def load_all(fire):
    """EVERY building with a chip, whatever its reference label (truth is nan when there is no binary label)."""
    z = np.load(h.ROOT / f"data/emb/{fire}_tta.npz"); idx = z["index"]
    if fire == "maui":
        coords = pd.read_csv(h.DM / "data/_from_CS_copy/fires/maui-2023/inference_predictions.csv").set_index("INDEX")
        allrows = pd.read_csv(h.DM / "data/_from_CS_copy/fires/maui-2023/wildfire_ALL.csv")
        lab = pd.read_csv(h.FIRES["maui"] / "wildfire_ALL.csv").set_index("INDEX").DAMAGE
        damage = lab.reindex(idx); stored = coords.predicted_label.reindex(idx).values; c = coords.reindex(idx)
    else:
        f = h.FIRES[fire] / ("inference_predictions.csv" if fire == "eaton" else "wildfire_ALL.csv")
        c = pd.read_csv(f).set_index("INDEX").reindex(idx); allrows = pd.read_csv(h.FIRES[fire] / "wildfire_ALL.csv"); damage = c.DAMAGE
        stored = c.predicted_label.values if fire == "eaton" else None
        if fire == "palisades":
            ref = pd.read_csv(h.ROOT / "data/emb/palisades_predictions.csv").set_index("INDEX").reindex(idx)
            stored = (ref.prob_damaged.values > .5).astype(int)
    D = from_logits(z["resnet"].astype(np.float64))
    D.update(P=to_xy(c.LONGITUDE.values, c.LATITUDE.values), truth=damage.map(BINARY).values.astype(float), group=np.zeros(len(idx), int),
             damage=damage.fillna("no reference label").values, total_rows=len(allrows), n_chips=len(idx),
             agreement=float((D["pred"] == stored).mean()) if stored is not None else np.nan)
    return D

def neighbours(D, pool=None, k=10, exclude_m=1.0):
    """indices of the k nearest pool members of the same group, ignoring anything within exclude_m (self and duplicates)"""
    n = len(D["pred"]); pool = np.ones(n, bool) if pool is None else pool
    out = np.zeros((n, k), int); dist = np.zeros((n, k))
    for g in np.unique(D["group"]):
        me = np.where(D["group"] == g)[0]; cand = np.where((D["group"] == g) & pool)[0]; tree = cKDTree(D["P"][cand])
        q = min(len(cand), k + 60); d, j = tree.query(D["P"][me], k=q)
        for a, i in enumerate(me):
            ok = d[a] > exclude_m
            if ok.sum() < k:
                d2, j2 = tree.query(D["P"][i], k=len(cand)); ok2 = d2 > exclude_m; out[i], dist[i] = cand[j2[ok2][:k]], d2[ok2][:k]
            else:
                out[i], dist[i] = cand[j[a][ok][:k]], d[a][ok][:k]
    return out, dist

def random_neighbours(D, seed, k=10):
    """negative control: k random OTHER buildings of the same fire (and capture date), drawn uniformly (with replacement)"""
    rng = np.random.RandomState(seed); out = np.zeros((len(D["pred"]), k), int)
    for g in np.unique(D["group"]):
        me = np.where(D["group"] == g)[0]; j = rng.randint(0, len(me) - 1, (len(me), k))
        j += (j >= np.arange(len(me))[:, None])                  # skip self
        out[me] = me[j]
    return out

def disagreement(D, nb, values):
    """how much the neighbours' `values` (probability or label of damaged) contradict this building's predicted class"""
    return h.against(D["pred"], values[nb].mean(1))

def fuse(a, b, pred, stratified):
    """equal-weight percentile ranks; within predicted class for stratified ranking, overall for the global list"""
    out = np.zeros(len(a))
    for m in ([pred == 0, pred == 1] if stratified else [np.ones(len(a), bool)]):
        out[m] = (pd.Series(a[m]).rank(pct=True).values + pd.Series(b[m]).rank(pct=True).values) / 2
    return out

def class_budgets(pred, weight, budget, stratified):
    n = weight.sum(); k = int(round(budget * n))
    if not stratified: return [(np.ones(len(pred), bool), k)]
    k0 = int(round(budget * weight[pred == 0].sum()))
    return [(pred == 0, k0), (pred == 1, k - k0)]          # always exactly the same total as the global list

class Ranking:
    """a score sorted once; selection weights under any bootstrap multiplicity, ties shared equally (expected random tie-break)"""
    def __init__(self, s, pred, stratified):
        self.parts = []
        for m in ([pred == 0, pred == 1] if stratified else [np.ones(len(s), bool)]):
            i = np.where(m)[0]; o = i[np.argsort(-s[i], kind="stable")]
            starts = np.r_[0, np.where(np.diff(s[o]) != 0)[0] + 1] if len(o) else np.array([], int)
            self.parts.append((o, starts))
        self.pred, self.stratified = pred, stratified
    def select(self, budget, c):
        w = np.zeros(len(c)); n = c.sum(); k = int(round(budget * n))
        ks = [k] if not self.stratified else [int(round(budget * c[self.pred == 0].sum())), None]
        if self.stratified: ks[1] = k - ks[0]
        for (o, starts), kk in zip(self.parts, ks):
            if kk <= 0 or not len(o): continue
            g = np.add.reduceat(c[o], starts); before = np.cumsum(g) - g
            frac = np.clip((kk - before) / np.maximum(g, 1e-12), 0, 1) * (g > 0)
            w[o] = np.repeat(frac, np.diff(np.r_[starts, len(o)]))
        return w                                                   # fraction of each row's copies that are reviewed

def metrics(s, y, pred, stratified, c=None):
    c = np.ones(len(y)) if c is None else c; r = Ranking(s, pred, stratified); out = {}
    for b in BUDGETS:
        w = r.select(b, c) * c; k = w.sum(); found = (w * y).sum(); t = f"{int(b*100)}"
        out[f"capture@{t}"] = found / (c * y).sum(); out[f"precision@{t}"] = found / k
        out[f"residual_error@{t}"] = ((c * y).sum() - found) / (c.sum() - k)
        for cls, nm in ((0, "missed_damage"), (1, "false_alarm")):
            den = (c * y * (pred == cls)).sum(); out[f"{nm}_capture@{t}"] = (w * y * (pred == cls)).sum() / den if den else np.nan
    if stratified:
        for cls, nm in ((0, "pred_undamaged"), (1, "pred_damaged")):
            m = pred == cls; out[f"AUROC_{nm}"] = roc_auc_score(y[m], s[m]) if 0 < y[m].sum() < m.sum() else np.nan
    else:
        out["AUROC"] = roc_auc_score(y, s); out["AUPRC"] = average_precision_score(y, s)
    return out

def blocks(P, size):
    return pd.factorize(pd.Series(np.floor(P[:, 0] / size).astype(int).astype(str) + "_" + np.floor(P[:, 1] / size).astype(int).astype(str)))[0]

def multiplicities(bid, n_boot=1000, seed=0):
    """paired spatial-block bootstrap: the same resamples are used for every method"""
    nb = bid.max() + 1; rng = np.random.RandomState(seed)
    return [np.bincount(rng.randint(0, nb, nb), minlength=nb)[bid].astype(float) for _ in range(n_boot)]
