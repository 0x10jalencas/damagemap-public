#!/usr/bin/env python3
"""Chips and DamageMap predictions for a list of points, with the ORIGINAL preprocessing. Reads no inspection information.
  chips_predict.py points.csv(id,lon,lat) IMAGE out.npz [--old-chips DIR --id-old old_index]
IMAGE is either an EPSG:4326 GeoTIFF or a directory of source tiles (mosaicked and warped as the pipeline does)."""
import argparse, io, os, glob, sys
from pathlib import Path
import numpy as np, pandas as pd, rasterio, torch
from PIL import Image
from rasterio.merge import merge
from rasterio.vrt import WarpedVRT
from rasterio.warp import calculate_default_transform, Resampling
from rasterio.windows import Window
from torchvision import transforms

ap = argparse.ArgumentParser(); ap.add_argument("points"); ap.add_argument("image"); ap.add_argument("out")
ap.add_argument("--model", default=str(Path.home() / "damagemap-review/data/models/DamageMap_Resnet_model_trained_on_xbd_.pth"))
ap.add_argument("--old-chips"); ap.add_argument("--method", choices=["grid4326", "metric"], default="grid4326"); a = ap.parse_args()

def utm_mosaic(image):
    if image.endswith(".tif"): return image
    mosaic = image.rstrip("/") + "_mosaic.tif"
    if not os.path.exists(mosaic):
        srcs = [rasterio.open(f) for f in sorted(glob.glob(image + "/*.tif"))]
        merge(srcs, indexes=[1, 2, 3], use_highest_res=True, dst_path=mosaic, dst_kwds=dict(compress="deflate", tiled=True, BIGTIFF="YES", photometric="RGB"), mem_limit=1500)
    return mosaic

def open_grid(image):
    if image.endswith(".tif"): return rasterio.open(image)
    mosaic = utm_mosaic(image)
    src = rasterio.open(mosaic)
    # the old Palisades chips match the warp of the UNCROPPED mosaic (zero pixel shift); cropping first moves the grid
    dt, w, h = calculate_default_transform(src.crs, "EPSG:4326", src.width, src.height, *src.bounds)
    return WarpedVRT(src, crs="EPSG:4326", transform=dt, width=w, height=h, resampling=Resampling.nearest)

P = pd.read_csv(a.points)
status = np.full(len(P), "ok", dtype=object); chips = np.zeros((len(P), 64, 64, 3), np.uint8)
def as_jpeg(x):
    buf = io.BytesIO(); Image.fromarray(x).save(buf, "JPEG"); return np.asarray(Image.open(buf).convert("RGB"))
if a.method == "metric":                                   # the portal's method: 20 m square from the projected image (made the old Eaton chips)
    sys.path.insert(0, str(Path(__file__).parent)); import raster as rst
    with rasterio.open(utm_mosaic(a.image)) as ds:
        for n, (st, c) in enumerate(rst.cut_chips(ds, list(zip(P.lon, P.lat)), [1, 2, 3], None)):
            if c is None: status[n] = st
            else: chips[n] = as_jpeg(c)
else:                                                      # the repo pipeline: 64 px on the lat/lon grid (made the old Palisades chips)
    ds = open_grid(a.image); gt = ds.transform
    X = ((P.lon.values - gt.c) / gt.a).astype(int); Y = -((gt.f - P.lat.values) / gt.e).astype(int)
    for n in np.argsort(Y // 256 * 10_000_000 + X):
        left, top = int(X[n] - 32), int(Y[n] - 32)
        if left < 0 or top < 0 or left + 64 > ds.width or top + 64 > ds.height: status[n] = "outside_image"; continue
        shard = np.moveaxis(ds.read([1, 2, 3], window=Window(left, top, 64, 64)), 0, -1)
        if shard.mean() < 2: status[n] = "no_image_data"; continue
        chips[n] = as_jpeg(shard)

ok = status == "ok"; dev = "cuda"
model = torch.load(a.model, map_location=dev, weights_only=False).eval()          # the team's own file
tf = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor()])
MEAN = torch.tensor([0.4597, 0.4655, 0.3800]).view(1, 3, 1, 1); STD = torch.tensor([0.1425, 0.1265, 0.1287]).view(1, 3, 1, 1)
logits = np.full((len(P), 8, 2), np.nan, np.float32); ids = np.where(ok)[0]
with torch.no_grad():
    for s in range(0, len(ids), 64):
        j = ids[s:s + 64]; x = torch.stack([tf(Image.fromarray(chips[i])) for i in j])
        v = [torch.rot90(x, k, (2, 3)) for k in range(4)]; v += [torch.flip(t, (3,)) for t in v]
        logits[j] = torch.stack([model(((t - MEAN) / STD).to(dev)) for t in v], 1).cpu().numpy()
np.savez_compressed(a.out, id=P.id.values, status=status.astype(str), logits=logits, chips=chips)
print(os.path.basename(a.out), dict(zip(*np.unique(status.astype(str), return_counts=True))))
if a.old_chips:
    diffs, same = [], 0
    have = [(i, int(o)) for i, o in enumerate(P.old_index.values) if not np.isnan(o) and ok[i] and os.path.exists(f"{a.old_chips}/{int(o)}.jpg")]
    for i, o in have:
        old = np.asarray(Image.open(f"{a.old_chips}/{o}.jpg").convert("RGB")).astype(int)
        d = np.abs(old - chips[i].astype(int)).mean() if old.shape == (64, 64, 3) else 255; diffs.append(d); same += d == 0
    d = np.array(diffs); print(f"  vs old chips: {len(d)} compared, identical {same / len(d):.3f}, mean abs pixel difference median {np.median(d):.2f}, 99th {np.percentile(d, 99):.2f}")
