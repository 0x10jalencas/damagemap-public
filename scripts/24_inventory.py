#!/usr/bin/env python3
"""Deployment inventory v1: every pre-fire building outline inside the official perimeter + 300 m.
inventory.csv  - what exists at deployment time (no inspection information)
labels.csv     - reference attached afterwards, with an explicit state per building
inspections.csv- every inspection of this fire with its state; unmatched ones are kept, never forced onto an outline"""
import json, re, hashlib
from pathlib import Path
import numpy as np, pandas as pd, pyproj
from scipy.spatial import cKDTree
from shapely.geometry import shape, Point
from shapely.ops import transform as T, unary_union
from shapely.strtree import STRtree
from shapely.prepared import prep

VERSION = "deploy-v1"; BUFFER_M = 300        # widened from 100 after checking inspection coverage (not performance); 100 m kept as a sensitivity run
DM = Path.home() / "WUI/damage-map-v2/data"; ROOT = Path("data/deploy")
FIRES = {"eaton": ("Eaton", DM / "fires/eaton-2025"), "palisades": ("Palisades", DM / "_from_CS_copy/fires/palisades-2025")}
ALB = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3310", always_xy=True); LL = pyproj.Transformer.from_crs("EPSG:3310", "EPSG:4326", always_xy=True)
area = {k: unary_union([T(ALB.transform, shape(f["geometry"])) for f in json.load(open(ROOT / f"perimeters/{k}.geojson"))["features"]]).buffer(BUFFER_M) for k in FIRES}
boxes = {k: T(LL.transform, a).bounds for k, a in area.items()}
num = re.compile(r"\[\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)")
lines = {k: [] for k in FIRES}
with open(DM / "California.geojson") as f:
    for line in f:
        m = num.search(line)
        if not m: continue
        x, y = float(m[1]), float(m[2])
        for k, (w, s, e, n) in boxes.items():
            if w - .003 < x < e + .003 and s - .003 < y < n + .003: lines[k].append(line.strip().rstrip(","))
raw = json.load(open(DM / "DINS_All_Fires.geojson")); g2ll = pyproj.Transformer.from_crs(raw["crs"]["properties"]["name"], "EPSG:4326", always_xy=True)

for k, (incident, fire_dir) in FIRES.items():
    seen, polys = set(), []
    for l in lines[k]:
        g = shape(json.loads(l)["geometry"])
        if g.wkb in seen: continue
        seen.add(g.wkb); polys.append(g)
    flat = [T(ALB.transform, g) for g in polys]; inside = prep(area[k])
    keep = [i for i, g in enumerate(flat) if inside.contains(g.centroid)]
    polys, flat = [polys[i] for i in keep], [flat[i] for i in keep]
    cx = np.array([g.centroid.x for g in flat]); cy = np.array([g.centroid.y for g in flat]); lon, lat = LL.transform(cx, cy)
    inv = pd.DataFrame(dict(building=np.arange(len(flat)), lon=lon, lat=lat, x_m=cx, y_m=cy, area_m2=[g.area for g in flat]))
    core = prep(area[k].buffer(-(BUFFER_M - 100))); inv["within_100m"] = [core.contains(g.centroid) for g in flat]
    old = pd.read_csv(fire_dir / "wildfire_ALL.csv"); ox, oy = ALB.transform(old.LONGITUDE.values, old.LATITUDE.values)
    d, j = cKDTree(np.c_[cx, cy]).query(np.c_[ox, oy]); hit = d < 0.5
    first = pd.Series(old.INDEX.values[hit]).groupby(j[hit]).first(); count = pd.Series(j[hit]).value_counts()
    inv["old_index"] = inv.building.map(first).astype("Int64"); inv["old_rows"] = inv.building.map(count).fillna(0).astype(int)
    out = ROOT / k; inv.to_csv(out / "inventory.csv", index=False)
    json.dump(dict(type="FeatureCollection", features=[dict(type="Feature", properties=dict(building=i), geometry=g.__geo_interface__) for i, g in enumerate(polys)]), open(out / "outlines.geojson", "w"))

    ins = pd.DataFrame([dict(f["properties"], gx=f["geometry"]["coordinates"][0], gy=f["geometry"]["coordinates"][1]) for f in raw["features"]
                        if f["properties"]["INCIDENTNAME"].strip().lower() == incident.lower() and "2025" in str(f["properties"]["INCIDENTSTARTDATE"])])
    ins["lon"], ins["lat"] = g2ll.transform(ins.gx.values, ins.gy.values); X, Y = ALB.transform(ins.lon.values, ins.lat.values)
    pts = [Point(a, b) for a, b in zip(X, Y)]; tree = STRtree(flat)
    hits = [list(tree.query(p, predicate="intersects")) for p in pts]; near = tree.nearest(pts)
    ins["building"] = [h[0] if len(h) == 1 else -1 for h in hits]
    ins["dist_to_outline_m"] = [flat[n].distance(p) for n, p in zip(near, pts)]
    within = np.array([area[k].contains(p) for p in pts])
    ins["state"] = np.where([len(h) == 1 for h in hits], "matched", np.where([len(h) > 1 for h in hits], "ambiguous_two_outlines", np.where(within, "unmatched", "outside_area")))
    ins["cls"] = ins.DAMAGE.str.split(" (", regex=False).str[0]
    ins[["lon", "lat", "cls", "STRUCTURECATEGORY", "state", "building", "dist_to_outline_m"]].to_csv(out / "inspections.csv", index=False)

    lab = pd.DataFrame(dict(building=inv.building, state="uninspected", truth=np.nan, n_inspections=0))
    for b, g in ins[ins.building >= 0].groupby("building"):
        kinds = set(g.cls); lab.loc[b, "n_inspections"] = len(g)
        if kinds == {"Destroyed"}: lab.loc[b, ["state", "truth"]] = ["matched", 1]
        elif kinds == {"No Damage"}: lab.loc[b, ["state", "truth"]] = ["matched", 0]
        elif kinds & {"Destroyed", "No Damage"}: lab.loc[b, "state"] = "ambiguous_conflicting"
        else: lab.loc[b, "state"] = "non_binary"
    um = ins[ins.state == "unmatched"]
    if len(um):
        ux, uy = ALB.transform(um.lon.values, um.lat.values); d, _ = cKDTree(np.c_[ux, uy]).query(np.c_[cx, cy])
        lab.loc[(lab.state == "uninspected") & (d < 20), "state"] = "uninspected_unmatched_inspection_nearby"
    lab.to_csv(out / "labels.csv", index=False)
    meta = dict(version=VERSION, fire=k, buffer_m=BUFFER_M, footprints="Microsoft California (capture 2018-2019)", buildings=len(inv),
                inventory_sha256=hashlib.sha256((out / "inventory.csv").read_bytes()).hexdigest())
    (out / "manifest.json").write_text(json.dumps(meta, indent=1))
    print(f"\n{k}: {len(inv)} buildings in area; old table rows {len(old)}, of which mapped to an inventory building {int(hit.sum())}")
    print("  building states:", lab.state.value_counts().to_dict())
    print("  inspection states:", ins.state.value_counts().to_dict())
