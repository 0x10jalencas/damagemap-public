#!/usr/bin/env python3
"""Descriptive, added after test A: the roof rule used as a classifier by itself, next to DamageMap, same buildings."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import deploy as dp, harness as h
rows = []
for fire in ("palisades", "eaton"):
    d = dp.load(fire); m = pd.read_csv(dp.D / fire / "lidar_full/measurements.csv").set_index("building").reindex(range(len(d["pred"])))
    E = m.usable.fillna(False).astype(bool).values & d["common"]; truth = d["truth"][E].astype(int)
    rule = (m.loss_share.values[E] >= .5).astype(int); pred = d["pred"][E]
    rows.append(dict(fire=fire, buildings=int(E.sum()), damagemap_error=(pred != truth).mean(), roof_rule_error=(rule != truth).mean(), damagemap_errors=int((pred != truth).sum()), roof_rule_errors=int((rule != truth).sum()),
                     matched_left_out_by_lidar_filter=int((d["common"] & ~E).sum()), disagreements=int((rule != pred).sum()), roof_rule_right_when_they_disagree=(rule[rule != pred] == truth[rule != pred]).mean()))
t = pd.DataFrame(rows); t.to_csv(h.ROOT / "results/deploy/v2/A_classifier.csv", index=False); print(t.round(3).T.to_string())
