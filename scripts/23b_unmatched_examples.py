#!/usr/bin/env python3
"""Look at a fixed random sample of unmatched inspections on PRE-fire NAIP aerial photos (public domain), outlines overlaid.
No model is run. Also: does the nearest outline already hold another inspection?"""
import json, time, urllib.request, urllib.error
from pathlib import Path
import numpy as np, pandas as pd, pyproj, rasterio, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from rasterio.windows import from_bounds
from shapely.geometry import shape, Point
from shapely.strtree import STRtree
from shapely.ops import transform as T

D = Path("data/deploy"); ALB = pyproj.Transformer.from_crs(4326, 3310, always_xy=True)
rows = []
for k in ("eaton", "palisades", "mountain", "park", "dixie", "caldor", "glass", "north_complex"):
    ins = pd.read_csv(D / f"{k}_inspections.csv"); feats = json.load(open(D / f"footprints/{k}.geojson"))["features"]
    polys = [T(ALB.transform, shape(f["geometry"])) for f in feats]; tree = STRtree(polys)
    X, Y = ALB.transform(ins.glon.values, ins.glat.values); pts = [Point(a, b) for a, b in zip(X, Y)]; near = tree.nearest(pts)
    held = set(near[ins.matched.values]); um = ~ins.matched.values; close = um & (ins.dist_m.values <= 20)
    rows.append(dict(fire=k, unmatched=int(um.sum()), within_20m=close.sum() / um.sum(), of_those_outline_already_has_an_inspection=np.mean([near[i] in held for i in np.where(close)[0]]) if close.any() else np.nan,
                     unmatched_minor_structures=(ins.STRUCTURECATEGORY[um] == "Other Minor Structure").mean(), matched_minor_structures=(ins.STRUCTURECATEGORY[~um] == "Other Minor Structure").mean()))
out = pd.DataFrame(rows); out.to_csv("results/deploy/unmatched_mechanisms.csv", index=False); print(out.round(3).to_string(index=False))

SIGNED = {}
def fetch(req):
    for t in range(6):
        try: return json.load(urllib.request.urlopen(req, timeout=60))
        except urllib.error.HTTPError as e:
            if e.code != 429 or t == 5: raise
            time.sleep(20 * (t + 1))

def naip(lon, lat, before):
    body = json.dumps({"collections": ["naip"], "intersects": {"type": "Point", "coordinates": [lon, lat]}, "datetime": f"2016-01-01T00:00:00Z/{before}T00:00:00Z", "limit": 20}).encode()
    r = fetch(urllib.request.Request("https://planetarycomputer.microsoft.com/api/stac/v1/search", body, {"Content-Type": "application/json"}))
    it = max(r["features"], key=lambda f: f["properties"]["datetime"])
    raw = it["assets"]["image"]["href"]
    if raw not in SIGNED: SIGNED[raw] = fetch("https://planetarycomputer.microsoft.com/api/sas/v1/sign?href=" + raw)["href"]
    href = SIGNED[raw]
    with rasterio.open(href) as ds:
        x, y = pyproj.Transformer.from_crs(4326, ds.crs, always_xy=True).transform(lon, lat)
        w = from_bounds(x - 35, y - 35, x + 35, y + 35, ds.transform)
        return np.moveaxis(ds.read([1, 2, 3], window=w, boundless=True), 0, -1), (x, y), ds.crs, it["properties"]["datetime"][:10]

starts = {"eaton": "2025-01-07", "palisades": "2025-01-07", "park": "2024-07-23", "caldor": "2021-08-13", "north_complex": "2020-08-16"}
fig, ax = plt.subplots(len(starts), 6, figsize=(15, 13))
for r, (k, start) in enumerate(starts.items()):
    ins = pd.read_csv(D / f"{k}_inspections.csv"); s = ins[~ins.matched].sample(6, random_state=1)
    feats = json.load(open(D / f"footprints/{k}.geojson"))["features"]; polys = [shape(f["geometry"]) for f in feats]; tree = STRtree(polys)
    for c, row in enumerate(s.itertuples()):
        a = ax[r, c]; a.axis("off")
        try: im, (x, y), crs, date = naip(row.glon, row.glat, start)
        except Exception as e: a.set_title(f"{k}: no photo", fontsize=8); print(k, "photo failed:", type(e).__name__, str(e)[:100]); continue
        a.imshow(im, extent=(x - 35, x + 35, y - 35, y + 35)); to = pyproj.Transformer.from_crs(4326, crs, always_xy=True).transform
        for j in tree.query(Point(row.glon, row.glat).buffer(.0007)):
            px, py = to(*np.array(polys[j].exterior.xy)); a.plot(px, py, color="yellow", lw=1)
        a.plot(x, y, "x", color="red", ms=9, mew=2); a.set_xlim(x - 35, x + 35); a.set_ylim(y - 35, y + 35)
        a.set_title(f"{k} | {row.STRUCTURECATEGORY[:14]} | {row.cls}\nphoto {date} | outline {row.dist_m:.0f} m", fontsize=8)
plt.tight_layout(); plt.savefig("docs/deploy/plots/unmatched_examples.png", dpi=110)
