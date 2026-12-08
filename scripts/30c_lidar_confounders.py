#!/usr/bin/env python3
"""Where height and the inspection disagree: vegetation overhang, tall ruins, low structures, slope."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import deploy as dp, harness as h
m = pd.read_csv(dp.D / "eaton/lidar_out/building_measurements.csv").set_index("building")
d = dp.load("eaton"); m = m.reindex(range(len(d["pred"]))); E = m.usable.fillna(False).astype(bool).values & d["common"]
t = m[E].assign(truth=d["truth"][E], area=d["inv"].area_m2.values[E])
t["group"] = np.select([(t.truth == 1) & (t.loss_share < .5), (t.truth == 1), (t.truth == 0) & (t.loss_share >= .5)], ["destroyed, kept height", "destroyed, lost height", "undamaged, lost height"], "undamaged, kept height")
g = t.groupby("group")[["multi_return_share_pre", "height_pre", "height_post", "median_loss", "slope", "area"]].median().assign(n=t.group.value_counts())
g.to_csv(h.ROOT / "results/deploy/lidar_confounders.csv"); print(g.round(2).T.to_string())
