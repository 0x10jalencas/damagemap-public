#!/usr/bin/env python3
"""Inventory of CAL FIRE DINS incidents as candidate evaluation fires. Reads labels and coordinates only; runs no model."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.spatial import cKDTree

src = Path.home() / "WUI/damage-map-v2/data/DINS_All_Fires.geojson"
d = pd.DataFrame([f["properties"] for f in json.load(open(src))["features"]])      # file geometry is projected; use the degree fields
d["x"], d["y"] = pd.to_numeric(d.LONGITUDE, errors="coerce"), pd.to_numeric(d.LATITUDE, errors="coerce")
d["year"] = pd.to_datetime(d.INCIDENTSTARTDATE, errors="coerce", unit="ms" if pd.api.types.is_numeric_dtype(d.INCIDENTSTARTDATE) else None).dt.year
d["incident"] = d.INCIDENTNAME.fillna("").str.strip().str.upper()
CLASSES = {"No Damage": "undamaged", "Destroyed (>50%)": "destroyed", "Affected (1-9%)": "affected", "Minor (10-25%)": "minor", "Major (26-50%)": "major", "Inaccessible": "inaccessible"}
d["cls"] = d.DAMAGE.map(lambda v: next((n for k, n in CLASSES.items() if str(v).startswith(k.split(" (")[0])), "other"))
out = []
for (name, year), g in d.groupby(["incident", "year"]):
    c = g.cls.value_counts()
    if c.get("destroyed", 0) < 50: continue
    xy = g[["x", "y"]].dropna().values; missing = 1 - len(xy) / len(g)
    ok = xy[(xy[:, 0] < -100) & (xy[:, 0] > -130) & (xy[:, 1] > 30) & (xy[:, 1] < 45)]      # inside California
    P = np.c_[ok[:, 0] * np.cos(np.radians(ok[:, 1].mean())) * 111320, ok[:, 1] * 110540]
    dist, _ = cKDTree(P).query(P, k=2)
    cells250 = len(np.unique(np.floor(P / 250).astype(int), axis=0))
    out.append(dict(incident=name, year=int(year), records=len(g), destroyed=int(c.get("destroyed", 0)), undamaged=int(c.get("undamaged", 0)),
                    affected=int(c.get("affected", 0)), minor=int(c.get("minor", 0)), major=int(c.get("major", 0)), inaccessible=int(c.get("inaccessible", 0)),
                    start_date=str(pd.to_datetime(g.INCIDENTSTARTDATE.dropna().iloc[0], unit="ms" if pd.api.types.is_numeric_dtype(d.INCIDENTSTARTDATE) else None).date()),
                    county=g.COUNTY.mode().iloc[0] if g.COUNTY.notna().any() else "", west=ok[:, 0].min(), east=ok[:, 0].max(), south=ok[:, 1].min(), north=ok[:, 1].max(),
                    extent_km_x=np.ptp(P[:, 0]) / 1000, extent_km_y=np.ptp(P[:, 1]) / 1000, occupied_250m_cells=cells250, occupied_area_km2=cells250 * .0625,
                    median_nearest_m=float(np.median(dist[:, 1])), duplicate_coord_rate=float(pd.DataFrame(np.round(ok, 5)).duplicated().mean()),
                    missing_coord_rate=float(missing + (len(xy) - len(ok)) / len(g)), residence_share=float(g.STRUCTURECATEGORY.fillna("").str.contains("Residence").mean())))
t = pd.DataFrame(out).sort_values("destroyed", ascending=False)
t.to_csv("docs/research/dins_incidents.csv", index=False)
pd.set_option("display.width", 220)
print(t[(t.undamaged >= 100)][["incident", "year", "start_date", "county", "destroyed", "undamaged", "affected", "minor", "major", "inaccessible", "median_nearest_m", "duplicate_coord_rate", "missing_coord_rate", "occupied_area_km2"]].head(34).round(3).to_string(index=False))
print("\nnewest incident in file:", d.year.max(), "| fields with 'date':", [c for c in d.columns if "DATE" in c.upper()])
