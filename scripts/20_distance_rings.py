#!/usr/bin/env python3
"""ADDED to the brief: at what distance do neighbours stop helping? Up to 10 nearest neighbours restricted to a ring.
Writes to results/spatial."""
import sys, warnings
import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h
from damagemap_review import spatial as sp
warnings.filterwarnings("ignore")
RINGS = [(1, 50), (50, 150), (150, 400), (400, 1000), (1000, 3000)]

def ring_study(fire, D):
    n = len(D["pred"]); D["eval"] = ~np.isnan(D["truth"]); e = D["eval"]; y = (D["pred"] != np.nan_to_num(D["truth"])).astype(int)[e]; pr = D["pred"][e]
    flip = D["flip"]; rows = []
    for lo, hi in RINGS:
        value = np.full(n, np.nan)
        for g in np.unique(D["group"]):
            me = np.where(D["group"] == g)[0]; tree = cKDTree(D["P"][me])
            for a, near in enumerate(tree.query_ball_point(D["P"][me], hi)):
                near = np.array(near); d = np.linalg.norm(D["P"][me][near] - D["P"][me][a], axis=1); m = d > lo
                if m.any(): value[me[a]] = D["p_dam"][me][near[m][np.argsort(d[m])][:10]].mean()
        have = ~np.isnan(value)
        s = h.against(D["pred"], np.where(have, value, D["p_dam"].mean()))          # no neighbour in the ring: fire-wide average
        f = sp.fuse(flip, s, D["pred"], True)
        rows.append(dict(fire=fire, ring_m=f"{lo}-{hi}", share_with_a_neighbour=have[e].mean(), neighbours=sp.metrics(s[e], y, pr, True)["capture@10"],
                         flip_plus=sp.metrics(f[e], y, pr, True)["capture@10"], flip=sp.metrics(flip[e], y, pr, True)["capture@10"]))
    return rows

rows = [r for fire in h.FIRES for r in ring_study(fire, sp.load_all(fire))]
pd.DataFrame(rows).to_csv(h.ROOT / "results/spatial/rings.csv", index=False)
R = pd.DataFrame(rows)
for col in ("neighbours", "flip_plus", "share_with_a_neighbour"):
    print(f"\n{col} (capture@10, per class)" if col != "share_with_a_neighbour" else "\nshare of buildings with any neighbour in the ring")
    print(R.pivot_table(index="ring_m", columns="fire", values=col, sort=False).round(3).to_string())
print("\nflip alone:", R.groupby("fire").flip.first().round(3).to_dict())
