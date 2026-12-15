#!/usr/bin/env python3
"""Does the building-versus-surroundings result survive longer training? Expectations: results/outline/PROTOCOL_long.md.
Resumable: finished rows are skipped."""
import sys, numpy as np, pandas as pd
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import experts as ex, torch_utils as tu
src47 = (Path(__file__).parent / "47_building_or_surroundings.py").read_text().split("KINDS = ")[0]     # same data and input variants
exec(compile(src47, "47_building_or_surroundings", "exec"))

f = OUT / "longer_training.csv"
rows = pd.read_csv(f).to_dict("records") if f.exists() else []
done = {(r["epochs"], r["seed"], r["input"], r["source"]) for r in rows}
for epochs in (2,) if tu.SMOKE else (10, 30):
    for seed in range(1 if tu.SMOKE else 3):
        for kind in ("20 m", "60 m, building only", "60 m, building hidden"):
            for src, tgt in (("eaton", "palisades"), ("palisades", "eaton")):
                if (epochs, seed, kind, src) in done: continue
                m = ex.train("damagemap", variant(D[src], kind), D[src][2], seed=100 * seed + 9, epochs=epochs)
                new = ex.p_damaged(m, variant(D[tgt], kind)) > .5; t = D[tgt][2] == 1
                rows.append(dict(epochs=epochs, source=src, target=tgt, input=kind, seed=seed, n=len(t), accuracy=(new == t).mean(),
                                 balanced_accuracy=(new[t].mean() + (~new[~t]).mean()) / 2))
                pd.DataFrame(rows).to_csv(f, index=False); print(epochs, "epochs |", kind, "|", src, "->", tgt, seed, round(rows[-1]["accuracy"], 3), flush=True)
print("DONE")
