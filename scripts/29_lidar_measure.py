#!/usr/bin/env python3
"""Pre/post LiDAR height change per building in the Eaton pilot square. Reads outlines and LiDAR only: no labels, no predictions.
Pre-fire: USGS B23 points (AWS entwine copy). Post-fire: NV5 0.5 m highest-hit and bare-earth rasters (OpenTopography), checked against one raw tile.
Fixed beforehand: 0.5 m cells; surface = highest return per cell (noise/withheld removed); outline shrunk by 1 m;
'substantial' loss = more than 2 m; usable = at least 20 valid cells, at least 80 % of cells valid, pre-fire median height >= 2 m."""
import glob, io, json, time, datetime as dt, urllib.request, concurrent.futures as cf
from pathlib import Path
import numpy as np, pandas as pd, laspy, pyproj, rasterio, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage
from shapely.geometry import shape
from shapely.ops import transform as T
from rasterio.features import rasterize
from rasterio.windows import from_bounds
from rasterio.transform import from_origin

D = Path.home() / "damagemap-review/data/deploy/eaton"; OUT = D / "lidar_out"; OUT.mkdir(exist_ok=True)
CELL = 0.5; LOSS = 2.0; cfg = json.load(open(D / "lidar_pilot.json")); x0, y0, x1, y1 = cfg["box"]; M = 30
W, H = int((x1 - x0 + 2 * M) / CELL), int((y1 - y0 + 2 * M) / CELL); left, top = x0 - M, y1 + M
meta = {}

EPT = "https://s3-us-west-2.amazonaws.com/usgs-lidar-public/CA_LosAngeles_1_B23"
OT = "/vsicurl/https://opentopography.s3.sdsc.edu/raster/CA25_Eaton/CA25_Eaton_{}.vrt"

def get(u):
    for t in range(6):
        try: return urllib.request.urlopen(u, timeout=120).read()
        except Exception:
            if t == 5: raise
            time.sleep(5 * (t + 1))

def ept_nodes(box3857):
    meta_ = json.loads(get(EPT + "/ept.json")); x0_, y0_, z0_, x1_, _, _ = meta_["bounds"]; side = x1_ - x0_
    w, s_, e, n = box3857; out = []; todo = ["0-0-0-0"]
    while todo:
        h = json.loads(get(f"{EPT}/ept-hierarchy/{todo.pop()}.json"))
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

to3857 = pyproj.Transformer.from_crs(32611, 3857, always_xy=True); back = pyproj.Transformer.from_crs(3857, 32611, always_xy=True)
cx_, cy_ = to3857.transform([left, left + W * CELL, left, left + W * CELL], [top, top, top - H * CELL, top - H * CELL])
nodes = ept_nodes((min(cx_), min(cy_), max(cx_), max(cy_))); print("pre-fire nodes to read:", len(nodes), flush=True)
g = empty()
with cf.ThreadPoolExecutor(12) as ex:
    for i, raw in enumerate(ex.map(lambda k: get(f"{EPT}/ept-data/{k}.laz"), nodes)):
        p = laspy.read(io.BytesIO(raw)); x, y = back.transform(np.asarray(p.x), np.asarray(p.y)); add(g, x, y, p)
        if i % 500 == 0: print("  node", i, flush=True)
pre = finish(g, "pre")

def raster(kind):
    with rasterio.open(OT.format(kind)) as ds:
        a_ = ds.read(1, window=from_bounds(left, top - H * CELL, left + W * CELL, top, ds.transform), boundless=True, fill_value=ds.nodata, out_shape=(H, W)).astype(np.float32)
        a_[a_ <= -9000] = np.nan; meta.setdefault("post", {}).update(source="NV5/OpenTopography preliminary 0.5 m rasters (highest hit, bare earth)", crs=ds.crs.to_string()); return a_
ptop, pbe = raster("hh"), raster("be")
idx = ndimage.distance_transform_edt(np.isnan(pbe), return_distances=False, return_indices=True)
post = dict(top=ptop, ground=pbe[tuple(idx)], has_ground=np.isfinite(pbe), multi=np.zeros((H, W)))

# does my highest-hit processing of raw post-fire points agree with the raster product? (one complete point-cloud tile)
tile = sorted(glob.glob(str(D / "lidar/post/*.laz")), key=lambda f: -Path(f).stat().st_size)[0]
g = empty()
with laspy.open(tile) as r:
    crs_ = r.header.parse_crs(); meta["post"]["tile_crs"] = " + ".join(c.name for c in crs_.sub_crs_list) if crs_.sub_crs_list else crs_.name
    for p in r.chunk_iterator(4_000_000): add(g, np.asarray(p.x), np.asarray(p.y), p)
chk = finish(g, "post_tile_check")
both = np.isfinite(chk["top"]) & np.isfinite(ptop) & (chk["all"] >= 3); dif = chk["top"][both] - ptop[both]
dg = (chk["ground"] - pbe)[chk["has_ground"] & np.isfinite(pbe)]
meta["post_tile_check"].update(file=Path(tile).name, cells=int(both.sum()), surface_median_diff_m=float(np.median(dif)), surface_share_within_25cm=float((np.abs(dif) < .25).mean()),
                               surface_share_beyond_2m=float((np.abs(dif) > 2).mean()), ground_median_diff_m=float(np.median(dg)))
print("raw-vs-raster check:", {k: meta["post_tile_check"][k] for k in ("cells", "surface_median_diff_m", "surface_share_within_25cm", "surface_share_beyond_2m", "ground_median_diff_m", "flown")}, flush=True)

U = pyproj.Transformer.from_crs(4326, 32611, always_xy=True)
polys = {f["properties"]["building"]: T(U.transform, shape(f["geometry"])) for f in json.load(open(D / "outlines.geojson"))["features"]}
inside = {b: g for b, g in polys.items() if x0 <= g.centroid.x < x1 and y0 <= g.centroid.y < y1}
tr = from_origin(left, top, CELL, CELL)
all_roofs = rasterize([(g.buffer(3), 1) for g in polys.values() if x0 - 50 <= g.centroid.x < x1 + 50 and y0 - 50 <= g.centroid.y < y1 + 50], (H, W), transform=tr, fill=0).astype(bool)

# registration on stable bare surfaces: ground in both epochs, single returns, away from buildings, locally smooth
smooth = ndimage.maximum_filter(np.nan_to_num(pre["top"]), 5) - ndimage.minimum_filter(np.nan_to_num(pre["top"]), 5)
stable = pre["has_ground"] & post["has_ground"] & ~all_roofs & (pre["multi"] == 0) & (post["multi"] == 0) & (smooth < 1.0)
dz = (post["top"] - pre["top"])[stable]; ok = np.isfinite(dz) & (np.abs(dz - np.nanmedian(dz)) < 0.5)
gy, gx = np.gradient(ndimage.uniform_filter(pre["ground"], 3), CELL); gy = -gy          # north-positive
A = np.c_[gx[stable][ok], gy[stable][ok], np.ones(ok.sum())]; coef = np.linalg.lstsq(A, dz[ok], rcond=None)[0]
for _ in range(3):
    res = dz[ok] - A @ coef; w = np.abs(res) < 3 * np.median(np.abs(res)); coef = np.linalg.lstsq(A[w], dz[ok][w], rcond=None)[0]
offset = float(np.nanmedian(dz[ok]))
meta["registration"] = dict(stable_cells=int(ok.sum()), vertical_offset_m=offset, nmad_m=float(1.4826 * np.median(np.abs(dz[ok] - offset))),
                            horizontal_shift_estimate_m=dict(east=float(-coef[0]), north=float(-coef[1])), residual_nmad_after_m=float(1.4826 * np.median(np.abs(dz[ok] - A @ coef))))
post_top = post["top"] - offset          # vertical only; horizontal estimate is reported, not applied
loss = pre["top"] - post_top

ids = sorted(inside); lab = rasterize([(inside[b].buffer(-1.0), n + 1) for n, b in enumerate(ids) if not inside[b].buffer(-1.0).is_empty], (H, W), transform=tr, fill=0, dtype="int32")
hpre = pre["top"] - pre["ground"]; hpost = post_top - post["ground"]; rows = []; slices = ndimage.find_objects(lab, max_label=len(ids))
for n, b in enumerate(ids):
    s = slices[n]
    if s is None: rows.append(dict(building=b, cells=0)); continue
    m = lab[s] == n + 1; valid = m & np.isfinite(loss[s]); v = loss[s][valid]; area = m.sum() * CELL ** 2
    r = dict(building=b, cells=int(m.sum()), valid_cells=int(valid.sum()), valid_share=valid.sum() / m.sum(), pre_valid=np.isfinite(pre["top"][s][m]).mean(), post_valid=np.isfinite(post_top[s][m]).mean(),
             density_pre=pre["all"][s][m].sum() / area, multi_return_share_pre=pre["multi"][s][m].sum() / max(pre["first"][s][m].sum(), 1),
             slope=float(np.median(np.hypot(gx[s][m], gy[s][m]))))
    if valid.sum():
        r.update(median_loss=np.median(v), q90_loss=np.quantile(v, .9), loss_share=(v > LOSS).mean(), height_pre=np.median(hpre[s][valid]), height_post=np.median(hpost[s][valid]))
    rows.append(r)
t = pd.DataFrame(rows)
t["usable"] = (t.valid_cells >= 20) & (t.valid_share >= .8) & (t.height_pre >= 2.0)
t.to_csv(OUT / "building_measurements.csv", index=False); json.dump(meta, open(OUT / "lidar_meta.json", "w"), indent=1)

def crop(a, g):
    cx, cy = g.centroid.x, g.centroid.y; c = int((cx - left) / CELL); r = int((top - cy) / CELL); return a[r - 30:r + 30, c - 30:c + 30]
pick = np.random.RandomState(0).choice(t.building[t.usable].values, 8, replace=False)
fig, ax = plt.subplots(8, 3, figsize=(7.5, 19))
for i, b in enumerate(pick):
    g = inside[b]; vm = np.nanpercentile(crop(hpre, g), 98)
    for j, (a, name, kw) in enumerate(((hpre, "height before (m)", dict(vmin=0, vmax=vm)), (hpost, "height after (m)", dict(vmin=0, vmax=vm)), (loss, "loss (m)", dict(vmin=-6, vmax=6, cmap="RdBu_r")))):
        im = ax[i, j].imshow(crop(a, g), **kw); cx, cy = g.centroid.x, g.centroid.y
        px, py = np.array(g.exterior.xy); ax[i, j].plot((px - cx) / CELL + 30, (cy - py) / CELL + 30, "k", lw=.8); ax[i, j].axis("off")
        if i == 0: ax[i, j].set_title(name, fontsize=10)
        plt.colorbar(im, ax=ax[i, j], shrink=.7)
plt.tight_layout(); plt.savefig(OUT / "lidar_buildings.png", dpi=100)
fig, ax = plt.subplots(1, 3, figsize=(15, 5.4))
for a, (arr, name, kw) in zip(ax, ((hpre, "height before", dict(vmin=0, vmax=10)), (hpost, "height after", dict(vmin=0, vmax=10)), (loss, "height lost", dict(vmin=-6, vmax=6, cmap="RdBu_r")))):
    im = a.imshow(arr[::2, ::2], **kw); a.set_title(name); a.axis("off"); plt.colorbar(im, ax=a, shrink=.8)
plt.tight_layout(); plt.savefig(OUT / "lidar_pilot_map.png", dpi=130)
print(json.dumps(meta, indent=1)); print("buildings in square", len(t), "| usable", int(t.usable.sum()))
print(t[["valid_share", "density_pre", "height_pre", "median_loss", "loss_share"]].describe().round(2).to_string())
