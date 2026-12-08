#!/usr/bin/env python3
"""The pilot's LiDAR method (29_lidar_measure.py, same constants) over a whole fire, one 1 km tile at a time. Resumable.
Usage: 31_lidar_full.py eaton|palisades. Reads outlines and LiDAR only."""
import sys, glob, io, json, time, functools, datetime as dt, urllib.request, concurrent.futures as cf
from pathlib import Path
import numpy as np, pandas as pd, laspy, pyproj, rasterio
from scipy import ndimage
from shapely.geometry import shape
from shapely.ops import transform as T
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.windows import from_bounds
from shapely.strtree import STRtree
from shapely.geometry import box as sbox

FIRE = sys.argv[1]
D = Path.home() / f"damagemap-review/data/deploy/{FIRE}"; OUT = D / "lidar_full"; (OUT / "tiles").mkdir(parents=True, exist_ok=True)
CELL = 0.5; LOSS = 2.0; M = 30; SIZE = 1000; W = H = int((SIZE + 2 * M) / CELL); left = top = 0.0; meta = {}
EPT = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_LosAngeles_1_B23"
OT = "/vsicurl/https://opentopography.s3.sdsc.edu/raster/CA25_Eaton/CA25_Eaton_{}.vrt"

def get(u):
    for t in range(6):
        try: return urllib.request.urlopen(u, timeout=120).read()
        except Exception:
            if t == 5: raise
            time.sleep(5 * (t + 1))

@functools.lru_cache(maxsize=4000)
def hierarchy(key): return json.loads(get(f"{EPT}/ept-hierarchy/{key}.json"))

def ept_nodes(box3857):
    meta_ = json.loads(get(EPT + "/ept.json")); x0_, y0_, z0_, x1_, _, _ = meta_["bounds"]; side = x1_ - x0_
    w, s_, e, n = box3857; out = []; todo = ["0-0-0-0"]
    while todo:
        h = hierarchy(todo.pop())
        for key, count in h.items():
            D_, X, Y, _ = map(int, key.split("-")); c = side / 2 ** D_
            if x0_ + X * c > e or x0_ + (X + 1) * c < w or y0_ + Y * c > n or y0_ + (Y + 1) * c < s_: continue
            if count == -1: todo.append(key)
            elif count: out.append(key)
    return out

def empty():
    return dict(top=np.full(H * W, -np.inf, np.float32), gs=np.zeros(H * W), gn=np.zeros(H * W), first=np.zeros(H * W), multi=np.zeros(H * W), all=np.zeros(H * W), classes={}, times=[])

def add(g, x, y, p):
    z = np.asarray(p.z, np.float32); col = ((x - left) / CELL).astype(int); row = ((top - y) / CELL).astype(int); m = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    if not m.any(): return
    cl = np.asarray(p.classification)[m]; k = row[m] * W + col[m]; z = z[m]
    for a_, b_ in zip(*np.unique(cl, return_counts=True)): g["classes"][int(a_)] = g["classes"].get(int(a_), 0) + int(b_)
    t = np.asarray(p.gps_time)[m]; g["times"] += [t.min(), t.max()]
    good = ~np.isin(cl, [7, 18]) & ~np.asarray(p.withheld, bool)[m]
    first = good & (np.asarray(p.return_number)[m] == 1); multi = first & (np.asarray(p.number_of_returns)[m] > 1)
    np.maximum.at(g["top"], k[good], z[good])          # highest hit, as in the post-fire "hh" product
    np.add.at(g["all"], k[good], 1); np.add.at(g["first"], k[first], 1); np.add.at(g["multi"], k[multi], 1)
    ground = good & (cl == 2); np.add.at(g["gs"], k[ground], z[ground]); np.add.at(g["gn"], k[ground], 1)

day = lambda v: str((dt.datetime(1980, 1, 6) + dt.timedelta(seconds=float(v) + 1e9)).date())

def finish(g, name):
    topz = g["top"]; topz[~np.isfinite(topz)] = np.nan
    ground = (g["gs"] / np.maximum(g["gn"], 1)).reshape(H, W); has = g["gn"].reshape(H, W) > 0
    idx = ndimage.distance_transform_edt(~has, return_distances=False, return_indices=True)
    area = (g["all"] > 0).sum() * CELL ** 2
    meta[name] = dict(classes=g["classes"], flown=[day(min(g["times"])), day(max(g["times"]))], points_per_m2=float(g["all"].sum() / area), ground_cells_share=float(has.mean()))
    return dict(top=topz.reshape(H, W), ground=ndimage.uniform_filter(ground[tuple(idx)], 5), has_ground=has, first=g["first"].reshape(H, W), multi=g["multi"].reshape(H, W), all=g["all"].reshape(H, W))


OT = f"/vsicurl/https://opentopography.s3.sdsc.edu/raster/CA25_{FIRE.title()}/CA25_{FIRE.title()}" + "_{}.vrt"
to3857 = pyproj.Transformer.from_crs(32611, 3857, always_xy=True); back = pyproj.Transformer.from_crs(3857, 32611, always_xy=True)
U = pyproj.Transformer.from_crs(4326, 32611, always_xy=True)
polys = {f["properties"]["building"]: T(U.transform, shape(f["geometry"])) for f in json.load(open(D / "outlines.geojson"))["features"]}
ids_all = np.array(sorted(polys)); geoms = [polys[b] for b in ids_all]; tree = STRtree(geoms)
cx = np.array([g.centroid.x for g in geoms]); cy = np.array([g.centroid.y for g in geoms])
tiles = sorted(set(zip((cx // SIZE).astype(int), (cy // SIZE).astype(int))))

def raster(kind):
    for t in range(5):
        try:
            with rasterio.open(OT.format(kind)) as ds:
                a_ = ds.read(1, window=from_bounds(left, top - H * CELL, left + W * CELL, top, ds.transform), boundless=True, fill_value=ds.nodata, out_shape=(H, W)).astype(np.float32)
                a_[a_ <= -9000] = np.nan; return a_
        except Exception:
            if t == 4: raise
            time.sleep(15)

for n_, (i, j) in enumerate(tiles):
    done = OUT / f"tiles/{i}_{j}.csv"
    if done.exists(): continue
    try:
        t0 = time.time(); left, top = i * SIZE - M, (j + 1) * SIZE + M; meta.clear()
        inside = ids_all[((cx // SIZE).astype(int) == i) & ((cy // SIZE).astype(int) == j)]
        ptop, pbe = raster("hh"), raster("be")
        if not np.isfinite(pbe).any():
            pd.DataFrame(dict(building=inside, cells=0, tile_status="no post-fire data")).to_csv(done, index=False); continue
        cx_, cy_ = to3857.transform([left, left + W * CELL, left, left + W * CELL], [top, top, top - H * CELL, top - H * CELL])
        nodes = ept_nodes((min(cx_), min(cy_), max(cx_), max(cy_))); g = empty()
        with cf.ThreadPoolExecutor(12) as ex:
            for raw in ex.map(lambda k: get(f"{EPT}/ept-data/{k}.laz"), nodes):
                p = laspy.read(io.BytesIO(raw)); x, y = back.transform(np.asarray(p.x), np.asarray(p.y)); add(g, x, y, p)
        if g["gn"].sum() == 0:
            pd.DataFrame(dict(building=inside, cells=0, tile_status="no pre-fire data")).to_csv(done, index=False); continue
        pre = finish(g, "pre")
        idx = ndimage.distance_transform_edt(np.isnan(pbe), return_distances=False, return_indices=True)
        post = dict(top=ptop, ground=pbe[tuple(idx)], has_ground=np.isfinite(pbe), multi=np.zeros((H, W)))
        tr = from_origin(left, top, CELL, CELL)
        near = tree.query(sbox(left - 50, top - H * CELL - 50, left + W * CELL + 50, top + 50))
        roofs = rasterize([(geoms[k].buffer(3), 1) for k in near], (H, W), transform=tr, fill=0).astype(bool)
        smooth = ndimage.maximum_filter(np.nan_to_num(pre["top"]), 5) - ndimage.minimum_filter(np.nan_to_num(pre["top"]), 5)
        stable = pre["has_ground"] & post["has_ground"] & ~roofs & (pre["multi"] == 0) & (smooth < 1.0)
        dz = (post["top"] - pre["top"])[stable]; dz = dz[np.isfinite(dz)]
        dz = dz[np.abs(dz - np.median(dz)) < 0.5] if len(dz) else dz
        offset = float(np.median(dz)) if len(dz) >= 1000 else 0.0
        post_top = post["top"] - offset; loss = pre["top"] - post_top
        lab = rasterize([(polys[b].buffer(-1.0), k + 1) for k, b in enumerate(inside) if not polys[b].buffer(-1.0).is_empty], (H, W), transform=tr, fill=0, dtype="int32")
        hpre = pre["top"] - pre["ground"]; hpost = post_top - post["ground"]; slices = ndimage.find_objects(lab, max_label=len(inside)); rows = []
        for k, b in enumerate(inside):
            s = slices[k]
            if s is None: rows.append(dict(building=b, cells=0)); continue
            m = lab[s] == k + 1; valid = m & np.isfinite(loss[s]); v = loss[s][valid]
            r = dict(building=b, cells=int(m.sum()), valid_cells=int(valid.sum()), valid_share=valid.sum() / m.sum(), density_pre=pre["all"][s][m].sum() / (m.sum() * CELL ** 2),
                     multi_return_share_pre=pre["multi"][s][m].sum() / max(pre["first"][s][m].sum(), 1))
            if valid.sum(): r.update(median_loss=np.median(v), q90_loss=np.quantile(v, .9), loss_share=(v > LOSS).mean(), height_pre=np.median(hpre[s][valid]), height_post=np.median(hpost[s][valid]))
            rows.append(r)
        pd.DataFrame(rows).assign(tile_status="ok", vertical_offset=offset, stable_cells=len(dz), pre_flown=meta["pre"]["flown"][0]).to_csv(done, index=False)
        print(f"tile {n_ + 1}/{len(tiles)} {i}_{j}: {len(inside)} buildings, offset {offset:+.2f} m on {len(dz)} cells, {time.time() - t0:.0f} s", flush=True)
    except Exception as ex_:
        print(f"tile {i}_{j} FAILED: {type(ex_).__name__} {str(ex_)[:150]}", flush=True)

have = list((OUT / "tiles").glob("*.csv"))
t = pd.concat([pd.read_csv(f) for f in have])
for c in ("valid_cells", "valid_share", "height_pre"):
    if c not in t: t[c] = np.nan
t["usable"] = (t.valid_cells >= 20) & (t.valid_share >= .8) & (t.height_pre >= 2.0)
t.to_csv(OUT / "measurements.csv", index=False)
print(f"{FIRE}: tiles {len(have)}/{len(tiles)}, buildings {len(t)}, usable {int(t.usable.sum())}")
print("COMPLETE" if len(have) == len(tiles) else "PARTIAL", flush=True)
