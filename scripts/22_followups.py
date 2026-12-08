#!/usr/bin/env python3
"""Outstanding evaluation questions. No model is run; no method is tuned.
(a) fusion/complementarity completion (development fires only) (b) what duplicate records are (c) unique-building vs row-level scores
(d) which buildings have no chip (f) bootstrap: re-selected vs fixed review lists
(g) distance of candidate fires from DamageMap's training/test fires."""
import json, sys, warnings
import numpy as np, pandas as pd
from pathlib import Path
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h
from damagemap_review import spatial as sp
warnings.filterwarnings("ignore")
OUT = h.ROOT / "results/followups"; OUT.mkdir(parents=True, exist_ok=True)
pd.set_option("display.width", 200)

def prep(D):
    D["nb"], _ = sp.neighbours(D, k=10); D["eval"] = ~np.isnan(D["truth"]); D["y"] = (D["pred"] != np.nan_to_num(D["truth"])).astype(int)
    D["S"] = {"confidence": D["conf_score"], "flip": D["flip"], "neighbours": sp.disagreement(D, D["nb"], D["p_dam"])}
    return D

def fused(D, names):
    out = np.zeros(len(D["pred"]))
    for c in (0, 1):
        m = D["pred"] == c; out[m] = np.mean([pd.Series(D["S"][n][m]).rank(pct=True).values for n in names], axis=0)
    return out

def cap(s, D, rows, budget=.1):
    y, pr = D["y"][rows], D["pred"][rows]; w = sp.Ranking(s[rows], pr, True).select(budget, np.ones(len(y)))
    return (w * y).sum() / y.sum()

FIRES = {f: prep(sp.load_all(f)) for f in h.FIRES}
fus, pair = [], []
for fire, D in FIRES.items():
    e = np.where(D["eval"])[0]
    for names in (("confidence",), ("flip",), ("neighbours",), ("confidence", "flip"), ("confidence", "neighbours"), ("flip", "neighbours"), ("confidence", "flip", "neighbours")):
        s = fused(D, names)
        fus.append(dict(fire=fire, signals=" + ".join(names), **{f"capture@{int(b*100)}": cap(s, D, e, b) for b in sp.BUDGETS}))
    y, pr = D["y"][e], D["pred"][e]; got = {n: (sp.Ranking(D["S"][n][e], pr, True).select(.1, np.ones(len(e))) >= .5) & (y == 1) for n in D["S"]}
    for a, b in (("flip", "confidence"), ("neighbours", "confidence"), ("neighbours", "flip")):
        pair.append(dict(fire=fire, pair=f"{a} vs {b}", errors=int(y.sum()), both=int((got[a] & got[b]).sum()), only_first=int((got[a] & ~got[b]).sum()),
                         only_second=int((~got[a] & got[b]).sum()), neither=int((~got[a] & ~got[b] & (y == 1)).sum())))
F = pd.DataFrame(fus); P = pd.DataFrame(pair); F.to_csv(OUT / "fusion.csv", index=False); P.to_csv(OUT / "pairs.csv", index=False)
print("(a) fusion, capture@10"); print(F.pivot_table(index="signals", columns="fire", values="capture@10", sort=False).round(3).to_string()); print(P.to_string(index=False))

print("\n(b) rows sharing identical coordinates in DINS")
dins = pd.DataFrame([f["properties"] for f in json.load(open(h.DM / "data/DINS_All_Fires.geojson"))["features"]])
dup = []
for name in ("EATON", "PALISADES"):
    g = dins[dins.INCIDENTNAME.str.upper().str.strip() == name].copy(); key = g.LATITUDE.round(6).astype(str) + "," + g.LONGITUDE.round(6).astype(str)
    grp = g[key.duplicated(keep=False)].groupby(key[key.duplicated(keep=False)])
    differ = lambda col: float((grp[col].nunique(dropna=False) > 1).mean())
    dup.append(dict(fire=name, rows=len(g), rows_in_shared_points=int(key.duplicated(keep=False).sum()), shared_points=grp.ngroups, median_rows_per_point=float(grp.size().median()),
                    groups_differing_structure_type=differ("STRUCTURETYPE"), groups_differing_category=differ("STRUCTURECATEGORY"), groups_differing_damage=differ("DAMAGE"),
                    groups_differing_year_built=differ("YEARBUILT"), groups_differing_parcel=differ("APN"), groups_differing_roof=differ("ROOFCONSTRUCTION")))
print(pd.DataFrame(dup).T.to_string(header=False)); pd.DataFrame(dup).to_csv(OUT / "duplicates.csv", index=False)

def unique_rows(D, e):
    key = pd.DataFrame(np.round(D["P"][e]), columns=["x", "y"]); key["g"] = D["group"][e]; key["t"] = D["truth"][e]
    conflict = key.groupby(["g", "x", "y"]).t.transform("nunique") > 1
    return e[(~key.duplicated(["g", "x", "y"]) & ~conflict).values]

def unit_eval(fire, D):
    e = np.where(D["eval"])[0]; u = unique_rows(D, e); sc = {"confidence": D["S"]["confidence"], "flip": D["S"]["flip"], "neighbours": D["S"]["neighbours"], "flip + neighbours": fused(D, ("flip", "neighbours"))}
    return [dict(fire=fire, method=m, rows=len(e), unique=len(u), row_level=cap(s, D, e), unique_building=cap(s, D, u)) for m, s in sc.items()]
U = [r for f, D in FIRES.items() for r in unit_eval(f, D)]
pd.DataFrame(U).to_csv(OUT / "units.csv", index=False)
print("\n(c) capture@10: every row vs one per location (conflicting labels dropped)"); print(pd.DataFrame(U).round(3).to_string(index=False))

print("\n(d) buildings with no chip")
miss = []
for fire, src in (("eaton", h.FIRES["eaton"] / "wildfire_ALL.csv"), ("palisades", h.FIRES["palisades"] / "wildfire_ALL.csv"), ("maui", h.DM / "data/_from_CS_copy/fires/maui-2023/wildfire_ALL.csv")):
    allr = pd.read_csv(src); have = set(np.load(h.ROOT / f"data/emb/{fire}_tta.npz")["index"]); allr["missing"] = ~allr.INDEX.isin(have)
    bid = sp.blocks(sp.to_xy(allr.LONGITUDE.values, allr.LATITUDE.values), 750); b = allr.groupby(bid).missing.mean()
    by = allr.groupby("DAMAGE").missing.agg(["size", "sum", "mean"])
    print(f" {fire}: {int(allr.missing.sum())} of {len(allr)} rows ({allr.missing.mean():.1%}) | 750 m blocks with over half missing: {int((b > .5).sum())} of {len(b)} | median block {b.median():.1%}")
    print(by.rename(columns={"size": "rows", "sum": "missing", "mean": "rate"}).round(3).to_string())
    miss.append(by.assign(fire=fire))
pd.concat(miss).to_csv(OUT / "missing_chips.csv")

print("\n(f) bootstrap: flip+neighbours minus flip, capture@10, 750 m, 1000 resamples")
for fire, D in FIRES.items():
    e = np.where(D["eval"])[0]; y, pr = D["y"][e], D["pred"][e]; a, b = fused(D, ("flip", "neighbours"))[e], D["S"]["flip"][e]
    Ra, Rb = sp.Ranking(a, pr, True), sp.Ranking(b, pr, True); one = np.ones(len(e)); fa, fb = Ra.select(.1, one), Rb.select(.1, one)
    re_, fx = [], []
    for c in sp.multiplicities(sp.blocks(D["P"][e], 750), 1000):
        t = (c * y).sum()
        re_.append(((Ra.select(.1, c) - Rb.select(.1, c)) * c * y).sum() / t); fx.append(((fa - fb) * c * y).sum() / t)
    q = lambda v: "[{:+.3f}, {:+.3f}]".format(*np.percentile(v, [2.5, 97.5]))
    print(f"  {fire}: list re-selected in each resample {q(re_)} | fixed review lists {q(fx)}")

print("\n(g) candidate inspections within 100 m of an inspection from a DamageMap training/test fire")
dins["inc"] = dins.INCIDENTNAME.str.upper().str.strip(); dins["x"] = pd.to_numeric(dins.LONGITUDE, errors="coerce"); dins["y_"] = pd.to_numeric(dins.LATITUDE, errors="coerce")
dins["year"] = pd.to_datetime(dins.INCIDENTSTARTDATE, errors="coerce", unit="ms" if pd.api.types.is_numeric_dtype(dins.INCIDENTSTARTDATE) else None).dt.year
good = dins.dropna(subset=["x", "y_", "year"]); xy = np.c_[good.x * np.cos(np.radians(38)) * 111320, good.y_ * 110540]
train = good.inc.isin(["TUBBS", "WOOLSEY", "CAMP", "CARR"]) & good.year.isin([2017, 2018]); tree = cKDTree(xy[train.values])
over = []
for name, year in (("DIXIE", 2021), ("MOUNTAIN", 2024), ("GLASS", 2020), ("CALDOR", 2021), ("PARK", 2024), ("MOSQUITO", 2022), ("NORTH COMPLEX", 2020), ("CZU LIGHTNING CMPLX", 2020), ("LNU LIGHTNING CMPLX", 2020), ("CREEK", 2020), ("KINCADE", 2019)):
    m = ((good.inc == name) & (good.year == year)).values; d, _ = tree.query(xy[m]); over.append(dict(incident=name, year=year, share_within_100m=float((d < 100).mean()), share_within_1km=float((d < 1000).mean())))
print(pd.DataFrame(over).round(3).to_string(index=False)); pd.DataFrame(over).to_csv(OUT / "training_overlap.csv", index=False)
