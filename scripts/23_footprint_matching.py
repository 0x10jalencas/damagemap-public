#!/usr/bin/env python3
"""Why do inspections fail to land on a building outline? Labels and outlines only; no imagery, no model.
Writes footprint extracts (data/deploy/footprints), per-inspection diagnostics (local) and aggregate tables."""
import json, re, hashlib
from pathlib import Path
import numpy as np, pandas as pd, pyproj
from shapely.geometry import shape, Point
from shapely.ops import transform as shp_transform
from shapely.strtree import STRtree

DM = Path.home() / "WUI/damage-map-v2/data"; OUT = Path("results/deploy"); FP = Path("data/deploy/footprints")
FIRES = {"eaton": ("EATON", 2025), "palisades": ("PALISADES", 2025), "mountain": ("MOUNTAIN", 2024), "park": ("PARK", 2024), "dixie": ("DIXIE", 2021),
         "caldor": ("CALDOR", 2021), "glass": ("GLASS", 2020), "mosquito": ("MOSQUITO", 2022), "north_complex": ("NORTH COMPLEX", 2020),
         "czu": ("CZU LIGHTNING CMPLX", 2020), "lnu": ("LNU LIGHTNING CMPLX", 2020), "creek": ("CREEK", 2020)}
ALB = pyproj.Transformer.from_crs("EPSG:4326", "EPSG:3310", always_xy=True)       # metres, equal-area California Albers
raw = json.load(open(DM / "DINS_All_Fires.geojson"))
g2ll = pyproj.Transformer.from_crs(raw["crs"]["properties"]["name"], "EPSG:4326", always_xy=True)
d = pd.DataFrame([dict(f["properties"], gx=f["geometry"]["coordinates"][0], gy=f["geometry"]["coordinates"][1]) for f in raw["features"]])
d["inc"] = d.INCIDENTNAME.str.upper().str.strip()
d["year"] = pd.to_datetime(d.INCIDENTSTARTDATE, errors="coerce", unit="ms" if pd.api.types.is_numeric_dtype(d.INCIDENTSTARTDATE) else None).dt.year
d["glon"], d["glat"] = g2ll.transform(d.gx.values, d.gy.values)                     # what the pipeline joins on
d["flon"], d["flat"] = d.LONGITUDE.astype(float), d.LATITUDE.astype(float)          # the record's own degree fields

fires = {}
for k, (inc, yr) in FIRES.items():
    p = d[(d.inc == inc) & (d.year == yr)].reset_index(drop=True)
    fires[k] = (p, (p.glon.min() - .01, p.glat.min() - .01, p.glon.max() + .01, p.glat.max() + .01))
num = re.compile(r"\[\s*(-?\d+\.\d+)\s*,\s*(-?\d+\.\d+)")
if not all((FP / f"{k}.geojson").exists() for k in fires):
    keep = {k: [] for k in fires}
    with open(DM / "California.geojson") as f:
        for line in f:
            m = num.search(line)
            if not m: continue
            x, y = float(m[1]), float(m[2])
            for k, (_, (w, s, e, n)) in fires.items():
                if w < x < e and s < y < n: keep[k].append(line.strip().rstrip(","))
    for k, lines in keep.items():
        (FP / f"{k}.geojson").write_text('{"type":"FeatureCollection","features":[' + ",".join(lines) + "]}")

summary, strata, samples = [], [], []
for k, (p, _) in fires.items():
    feats = json.load(open(FP / f"{k}.geojson"))["features"]
    polys = [shp_transform(ALB.transform, shape(f["geometry"])) for f in feats]; tree = STRtree(polys)
    cap = np.array([f["properties"].get("capture_dates_range", "") or "" for f in feats])
    res = []
    for src in ("g", "f"):
        X, Y = ALB.transform(p[f"{src}lon"].values, p[f"{src}lat"].values); pts = [Point(x, y) for x, y in zip(X, Y)]
        inside = [list(tree.query(q, predicate="intersects")) for q in pts]
        near = tree.nearest(pts); dist = np.array([polys[j].distance(q) for j, q in zip(near, pts)])
        res.append((inside, near, dist))
    inside, near, dist = res[0]
    p = p.assign(n_poly=[len(i) for i in inside], matched=[len(i) > 0 for i in inside], matched_fields=[len(i) > 0 for i in res[1][0]], dist_m=dist,
                 poly=[i[0] if i else -1 for i in inside], near=near)
    p["fp_capture"] = np.where(cap[near] == "", "undated", cap[near])
    share = p[p.matched].poly.value_counts()
    p["shares_footprint"] = p.poly.map(share).fillna(0) > 1
    apn = p.APN.fillna("").astype(str); counts = apn.map(apn[apn.str.len() > 3].value_counts()).fillna(0); p["parcel_inspections"] = np.where(counts > 3, "4+", counts.astype(int).astype(str))
    p["cls"] = p.DAMAGE.str.split(" (", regex=False).str[0]
    fdates = pd.Series(cap).replace("", "undated").value_counts().head(3).to_dict()
    um = p[~p.matched]
    summary.append(dict(fire=k, inspections=len(p), footprints_in_box=len(polys), match_rate=p.matched.mean(), match_rate_using_degree_fields=p.matched_fields.mean(),
                        destroyed_match=p[p.cls == "Destroyed"].matched.mean(), undamaged_match=p[p.cls == "No Damage"].matched.mean(),
                        unmatched_within_5m=(um.dist_m <= 5).mean(), unmatched_5_20m=((um.dist_m > 5) & (um.dist_m <= 20)).mean(), unmatched_20_50m=((um.dist_m > 20) & (um.dist_m <= 50)).mean(),
                        unmatched_over_50m=(um.dist_m > 50).mean(), inside_two_footprints=(p.n_poly > 1).mean(), matched_sharing_a_footprint=p[p.matched].shares_footprint.mean(),
                        footprint_capture_dates=str(fdates)))
    for col in ("cls", "STRUCTURECATEGORY", "parcel_inspections", "fp_capture"):
        for v, g in p.groupby(col):
            if len(g) >= 20:
                strata.append(dict(fire=k, stratifier=col, value=v, inspections=len(g), match_rate=g.matched.mean(), unmatched_median_dist_m=g[~g.matched].dist_m.median(),
                                   unmatched_over_50m=(g[~g.matched].dist_m > 50).mean() if (~g.matched).any() else np.nan))
    p[["glon", "glat", "flon", "flat", "cls", "STRUCTURECATEGORY", "STRUCTURETYPE", "matched", "n_poly", "dist_m", "shares_footprint", "fp_capture"]].to_csv(f"data/deploy/{k}_inspections.csv", index=False)
    s = um.sample(min(6, len(um)), random_state=0); samples += [dict(fire=k, lon=r.glon, lat=r.glat, dist_m=r.dist_m, category=r.STRUCTURECATEGORY, damage=r.cls) for r in s.itertuples()]
S = pd.DataFrame(summary); S.to_csv(OUT / "footprint_matching_summary.csv", index=False)
pd.concat([S.assign(stratifier="ALL", value="", stratum_table="summary"), pd.DataFrame(strata).assign(stratum_table="stratum")]).to_csv("docs/deploy/footprint_matching_results.csv", index=False)
pd.DataFrame(samples).to_csv(OUT / "unmatched_sample.csv", index=False)
pd.set_option("display.width", 230)
print(S.drop(columns=["footprint_capture_dates"]).round(3).to_string(index=False))
print("\nfootprint capture dates (top):"); [print(f"  {r.fire:14s} {r.footprint_capture_dates}") for r in S.itertuples()]
T = pd.DataFrame(strata)
print("\nmatch rate by structure category"); print(T[T.stratifier == "STRUCTURECATEGORY"].pivot_table(index="value", columns="fire", values="match_rate").round(2).to_string())
print("\nunmatched: share more than 50 m from any outline, by category"); print(T[T.stratifier == "STRUCTURECATEGORY"].pivot_table(index="value", columns="fire", values="unmatched_over_50m").round(2).to_string())
