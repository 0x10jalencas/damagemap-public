"""Deployment-population tables: one row per building outline, predictions frozen where the old pipeline already made them."""
import json
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from . import harness as h, spatial as sp

D = h.ROOT / "data/deploy"

def load(fire):
    inv = pd.read_csv(D / fire / "inventory.csv"); lab = pd.read_csv(D / fire / "labels.csv")
    new = np.load(D / fire / "pred_original.npz"); old = np.load(h.ROOT / f"data/emb/{fire}_tta.npz")
    L = new["logits"].astype(np.float64); has = new["status"] == "ok"; frozen = np.zeros(len(inv), bool)
    pos = {int(i): n for n, i in enumerate(old["index"])}
    for n, o in enumerate(inv.old_index.values):
        if not np.isnan(o) and int(o) in pos: L[n] = old["resnet"][pos[int(o)]][:8]; has[n] = True; frozen[n] = True
    d = sp.from_logits(np.nan_to_num(L))
    table = pd.read_csv(h.FIRES[fire] / "wildfire_ALL.csv").set_index("INDEX").DAMAGE
    old_truth = inv.old_index.map(table.map(sp.BINARY)).values.astype(float)
    d.update(P=inv[["x_m", "y_m"]].values, group=np.zeros(len(inv), int), has=has, frozen=frozen, truth=lab.truth.values.astype(float),
             state=lab.state.values, old=inv.old_rows.values > 0, within_100m=inv.within_100m.values.astype(bool),
             status=np.where(frozen, "ok", new["status"]), inv=inv, old_truth=old_truth)
    d["common"] = frozen & (d["state"] == "matched") & (d["truth"] == old_truth)
    return d

def neighbour_score(d, pool, k=10):
    """disagreement with the k nearest pool buildings that have a prediction"""
    nb, dist = sp.neighbours(d, pool=pool & d["has"], k=k, exclude_m=1.0)
    return sp.disagreement(d, nb, d["p_dam"]), nb, dist

def old_study_score(fire, d):
    """the previous (row-level, inspection-restricted) neighbour score, carried over to buildings"""
    o = sp.load_all(fire); nb, _ = sp.neighbours(o); s = sp.disagreement(o, nb, o["p_dam"])
    idx = np.load(h.ROOT / f"data/emb/{fire}_tta.npz")["index"]
    return d["inv"].old_index.map(pd.Series(s, index=idx)).values.astype(float)

def point_neighbours(d, xy, pool, k=10, exclude_m=10.0):
    """neighbour mean p(damaged) around arbitrary points (inspection-centred stratum)"""
    cand = np.where(pool & d["has"])[0]; tree = cKDTree(d["P"][cand]); dist, j = tree.query(xy, k=k + 20); out = np.zeros(len(xy))
    for a in range(len(xy)): out[a] = d["p_dam"][cand[j[a][dist[a] > exclude_m][:k]]].mean()
    return out
