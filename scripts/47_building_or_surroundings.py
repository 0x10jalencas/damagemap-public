#!/usr/bin/env python3
"""Building or surroundings? 60 m chips with the real outline kept or hidden. Expectations: results/outline/PROTOCOL.md."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import experts as ex, torch_utils as tu
OUT = Path("results/outline" + ("_smoke" if tu.SMOKE else "")); OUT.mkdir(parents=True, exist_ok=True)
FILL = (tu.MEAN.view(3).numpy() * 255).round().astype(np.uint8)
D = {}
for f in ("eaton", "palisades"):
    z = np.load(f"data/chips_wide/{f}.npz"); step = 40 if tu.SMOKE else 1
    D[f] = (z["chips"][::step], z["mask"][::step], z["truth"][::step])

def variant(d, kind):
    ims, mask, _ = d
    if kind == "20 m": return ims[:, 64:128, 64:128].copy()
    if kind == "60 m": return ims
    out = ims.copy()
    if kind == "60 m, building only": out[~mask] = FILL
    elif kind == "60 m, building hidden": out[mask] = FILL
    else: out[:] = FILL; out[mask] = 255                     # silhouette only
    return out

KINDS = ("20 m", "60 m", "60 m, building only", "60 m, building hidden", "silhouette only")
rows = []
for seed in range(1 if tu.SMOKE else 3):
    for kind in KINDS:
        for src, tgt in (("eaton", "palisades"), ("palisades", "eaton")):
            x = variant(D[src], kind); m = ex.train("damagemap", x, D[src][2], seed=100 * seed + 9); del x
            p = ex.p_damaged(m, variant(D[tgt], kind)); new = p > .5; t = D[tgt][2] == 1
            rows.append(dict(source=src, target=tgt, input=kind, seed=seed, n=len(t), accuracy=(new == t).mean(),
                             balanced_accuracy=(new[t].mean() + (~new[~t]).mean()) / 2, majority_rate=max(t.mean(), 1 - t.mean())))
            np.save(OUT / f"p_{kind.replace(' ', '_').replace(',', '')}_{src}_s{seed}.npy", p)
            pd.DataFrame(rows).to_csv(OUT / "building_or_surroundings.csv", index=False); print(kind, "|", src, "->", tgt, seed, round(rows[-1]["accuracy"], 3), flush=True)
print(pd.DataFrame(rows).groupby(["source", "input"])[["accuracy", "balanced_accuracy", "majority_rate"]].mean().round(3).to_string()); print("DONE")
