#!/usr/bin/env python3
"""Second opinions that do not look at the building's own picture: (P5) what DamageMap said about the neighbours,
(P6) the team's pre-fire vegetation model (out-of-fold, trained on the same fire's labels)."""
import sys, numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h

def xy(lon, lat, lat0): return np.c_[lon * np.cos(np.radians(lat0)) * 111320, lat * 110540]

for fire in h.FIRES:
    F = h.load(fire)
    p = h.FIRES[fire] / "inference_predictions.csv"
    if not p.exists(): p = h.FIRES[fire] / "wildfire_ALL.csv"
    d = pd.read_csv(p).set_index("INDEX").reindex(F["index"]); P = xy(d.LONGITUDE.values, d.LATITUDE.values, d.LATITUDE.mean())
    p_dam = np.where(F["pred"] == 1, 1 - F["doubt"][:, 0], F["doubt"][:, 0])
    dist, nb = cKDTree(P).query(P, k=16)
    neigh = np.array([p_dam[[j for j, r in zip(nb[i], dist[i]) if r > 1.0][:10]].mean() for i in range(len(P))])   # skip self and duplicates
    h.save("neighbours", fire, h.against(F["pred"], neigh))
    veg = h.DM / f"data/fires/{fire}-veg/vegetation_model_oof.csv"
    if veg.exists():
        v = pd.read_csv(veg); V = xy(v.LONGITUDE.values, v.LATITUDE.values, d.LATITUDE.mean())
        r, j = cKDTree(V).query(P); ok = r < 3.0
        for col, name in (("p_prefire_oof", "vegetation_prefire"), ("p_all_oof", "vegetation_all")):
            prob = np.where(ok, v[col].values[j], 0.5)
            h.save(name, fire, h.against(F["pred"], prob))
        print(f"{fire}: vegetation model matched {ok.mean():.1%} of buildings")
R = h.report(["conf", "flip", "neighbours", "vegetation_prefire", "vegetation_all"]); R.to_csv("results/context.csv", index=False)
print(R[R.method.isin(["neighbours", "vegetation_prefire"])][["fire", "method", "cap10", "with_flip", "adds_to_flip", "adds_lo", "adds_hi"]].round(3).to_string(index=False))
