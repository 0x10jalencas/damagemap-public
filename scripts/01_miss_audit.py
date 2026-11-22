#!/usr/bin/env python3
"""Step 0 audit: build contact sheets of DamageMap errors vs matched controls.

Usage: python3 -I scripts/01_miss_audit.py FIRE_DIR OUT_DIR [--n 48] [--seed 0]
FIRE_DIR holds inference_predictions.csv and all_building_imgs/. Binary subset only
(No Damage vs Destroyed). Sheets are labeled with row INDEX so tags can be recorded.
"""
import argparse, os
import numpy as np, pandas as pd
from PIL import Image, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("fire_dir"); ap.add_argument("out_dir")
ap.add_argument("--n", type=int, default=48); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)

d = pd.read_csv(os.path.join(a.fire_dir, "inference_predictions.csv"))
d = d[d.DAMAGE.isin(["No Damage", "Destroyed (>50%)"])].copy()
d["truth"] = np.where(d.DAMAGE == "Destroyed (>50%)", "damaged", "undamaged")
d["error"] = d.truth != d.predicted_class
groups = {
    "miss_destroyed_pred_undamaged": d[(d.truth == "damaged") & d.error],
    "falsealarm_nodamage_pred_damaged": d[(d.truth == "undamaged") & d.error],
    "control_correct_damaged": d[(d.truth == "damaged") & ~d.error],
    "control_correct_undamaged": d[(d.truth == "undamaged") & ~d.error],
}
S, COLS = 3, 8
rows_out = []
for name, g in groups.items():
    n = a.n if name.startswith(("miss", "false")) else a.n // 2
    s = g.sample(min(n, len(g)), random_state=a.seed).sort_values("confidence")
    rows = (len(s) + COLS - 1) // COLS
    W = 64 * S
    sheet = Image.new("RGB", (COLS * W, rows * (W + 14)), "white")
    dr = ImageDraw.Draw(sheet)
    for k, (_, r) in enumerate(s.iterrows()):
        im = Image.open(os.path.join(a.fire_dir, "all_building_imgs", r.image_path)).convert("RGB")
        im = im.resize((W, W), Image.BICUBIC)
        x, y = (k % COLS) * W, (k // COLS) * (W + 14)
        sheet.paste(im, (x, y + 14))
        dr.text((x + 2, y + 1), f"{r.INDEX} p={r.confidence:.3f}", fill="black")
        rows_out.append(dict(group=name, INDEX=r.INDEX, image_path=r.image_path, confidence=r.confidence,
                             LONGITUDE=r.LONGITUDE, LATITUDE=r.LATITUDE))
    sheet.save(os.path.join(a.out_dir, f"{name}.png"))
    print(name, len(g), "->", len(s), "sheet")
pd.DataFrame(rows_out).to_csv(os.path.join(a.out_dir, "audit_sample.csv"), index=False)
print(d.groupby(["truth", "error"]).confidence.describe()[["count", "25%", "50%", "75%"]])
