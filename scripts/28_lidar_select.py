#!/usr/bin/env python3
"""Choose the Eaton LiDAR pilot square without labels or predictions' correctness: the 2 x 2 km UTM square holding the most
inventory buildings (inside perimeter + 100 m, with an image chip), among squares covered by both epochs. Writes the tile list."""
import json, sys, time, urllib.request, urllib.parse
from pathlib import Path
import numpy as np, pandas as pd, pyproj

D = Path("data/deploy"); inv = pd.read_csv(D / "eaton/inventory.csv"); st = np.load(D / "eaton/pred_original.npz")["status"]
m = inv.within_100m & (st == "ok")
U = pyproj.Transformer.from_crs(4326, 32611, always_xy=True); x, y = U.transform(inv.lon[m].values, inv.lat[m].values)
LL = pyproj.Transformer.from_crs(32611, 4326, always_xy=True)
H, xe, ye = np.histogram2d(x, y, bins=[np.arange(x.min() // 500 * 500, x.max() + 500, 500), np.arange(y.min() // 500 * 500, y.max() + 500, 500)])
S = sum(H[i:H.shape[0] - 3 + i, j:H.shape[1] - 3 + j] for i in range(4) for j in range(4))
i, j = np.unravel_index(S.argmax(), S.shape); box = (xe[i], ye[j], xe[i] + 2000, ye[j] + 2000)
(w, s), (e, n) = LL.transform(box[0], box[1]), LL.transform(box[2], box[3])
q = urllib.parse.urlencode({"bbox": f"{w},{s},{e},{n}", "datasets": "Lidar Point Cloud (LPC)", "max": 200})
for t in range(5):
    try: r = json.load(urllib.request.urlopen(urllib.request.Request("https://tnmaccess.nationalmap.gov/api/v1/products?" + q, headers={"User-Agent": "research-inventory"}), timeout=90)); break
    except Exception as ex: time.sleep(20)
rows = [dict(epoch="post" if "2025" in it["downloadURL"] else "pre", url=it["downloadURL"], bytes=it.get("sizeInBytes")) for it in r["items"]
        if "CA_2025LosAngelesPostWildfire" in it["downloadURL"] or "CA_LosAngeles_B23" in it["downloadURL"]]
t = pd.DataFrame(rows); t.to_csv(D / "eaton/lidar_tiles.csv", index=False)
json.dump(dict(crs="EPSG:32611", box=box, buildings=int(S[i, j])), open(D / "eaton/lidar_pilot.json", "w"))
print("pilot square (UTM 11):", box, "| buildings:", int(S[i, j])); print(t.groupby("epoch").bytes.agg(["count", "sum"]))
