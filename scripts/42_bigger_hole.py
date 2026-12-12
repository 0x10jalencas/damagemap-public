#!/usr/bin/env python3
"""Follow-up to E6: is 'surroundings only' just seeing the edges of the roof? Hide a 48x48 px (~15 m) center instead of 32x32.
Written after seeing E6. If accuracy falls toward the majority rate, the 32 px result was roof edges. Also reports footprint sizes."""
import json, sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h, experts as ex, torch_utils as tu

for f in ("eaton", "palisades"):
    g = json.load(open(f"data/deploy/{f}/outlines.geojson"))["features"]; side = []
    for ft in g:
        c = ft["geometry"]["coordinates"]; ring = np.array(c[0] if ft["geometry"]["type"] == "Polygon" else c[0][0], float)
        x = (ring[:, 0] - ring[0, 0]) * 111320 * np.cos(np.radians(ring[0, 1])); y = (ring[:, 1] - ring[0, 1]) * 110540
        side.append(max(np.ptp(x), np.ptp(y)))
    q = np.percentile(side, [25, 50, 75]); print("SIZE", f, "longest side m, quartiles:", q.round(1), "share over 15 m:", round(float(np.mean(np.array(side) > 15)), 2), flush=True)

D = {}
for f in ("eaton", "palisades", "maui"):
    F = h.load(f); _, ims = h.chips(f); D[f] = (F, ims[F["keep"]])
FILL = (tu.MEAN.view(3).numpy() * 255).round().astype(np.uint8)
def hide(ims):
    out = ims.copy(); out[:, 8:56, 8:56] = FILL; return out
rows = []
for src in ("eaton", "palisades"):
    x = hide(D[src][1]); tests = {f: hide(D[f][1]) for f in D if f != src}
    for seed in range(3):
        m = ex.train("damagemap", x, D[src][0]["truth"], seed=100 * seed + 9)
        for f, xt in tests.items():
            F = D[f][0]; new = ex.p_damaged(m, xt) > .5; t = F["truth"] == 1
            rows.append(dict(source=src, target=f, seed=seed, accuracy=(new == F["truth"]).mean(), balanced_accuracy=(new[t].mean() + (~new[~t]).mean()) / 2,
                             majority_rate=max(t.mean(), 1 - t.mean())))
        pd.DataFrame(rows).to_csv("results/v7/e6b_bigger_hole.csv", index=False); print("E6b", src, seed, flush=True)
print(pd.DataFrame(rows).groupby(["source", "target"])[["accuracy", "balanced_accuracy", "majority_rate"]].mean().round(3).to_string()); print("DONE")
