#!/usr/bin/env python3
"""Train the second networks on inspected fires only (Eaton, Palisades, both) and save their weights for later evaluation."""
import sys, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h
from damagemap_review import experts as ex

D = {}
for fire in ("eaton", "palisades"):
    F = h.load(fire); _, ims = h.chips(fire); D[fire] = (ims[F["keep"]], F["truth"])
D["both"] = (np.concatenate([D["eaton"][0], D["palisades"][0]]), np.concatenate([D["eaton"][1], D["palisades"][1]]))
Path("data/emb/nets").mkdir(parents=True, exist_ok=True)
for src, (ims, y) in D.items():
    for seed in range(3):
        m = ex.train("damagemap", ims, y, seed=100 * seed + 9)
        torch.save({k: v.cpu() for k, v in m.state_dict().items()}, f"data/emb/nets/{src}_s{seed}.pt")
        print(src, seed, "saved", flush=True)
