#!/usr/bin/env python3
"""60 m chips (192 px at 0.3125 m) and building-outline masks, the same recipe for both fires, from the original source images.
Run on the GPU box, which holds the imagery and ~/deploy-study/raster.py."""
import json, sys, numpy as np, pandas as pd, rasterio
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
from rasterio.enums import Resampling
from rasterio.warp import transform as warp_transform
from rasterio.windows import from_bounds
sys.path.insert(0, str(Path.home() / "deploy-study")); import raster as rst

SOURCE = {"eaton": "data/deploy/eaton/RGB_EPSG4326.tif", "palisades": "data/deploy/palisades/tiles/103001010C7DD700_mosaic.tif"}
SIDE, M = 192, 60.0; PPM = SIDE / M
Path("data/chips_wide").mkdir(parents=True, exist_ok=True)
for fire, image in SOURCE.items():
    R = Path("data/deploy") / fire; z = np.load(R / "pred_original.npz"); P = pd.read_csv(R / "points.csv"); L = pd.read_csv(f"results/outline_labels/{fire}.csv")
    G = {}
    for f in json.load(open(R / "outlines.geojson"))["features"]:
        g = f["geometry"]; parts = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        G[f["properties"]["building"]] = [np.array(p[0], float) for p in parts]
    ids = np.where((z["status"] == "ok") & (L.state.values == "matched") & np.isfinite(L.truth.values))[0]
    chips = np.zeros((len(ids), SIDE, SIDE, 3), np.uint8); mask = np.zeros((len(ids), SIDE, SIDE), bool)
    with rasterio.open(image) as ds:
        src, vrt = rst.metric_source(ds)
        xs, ys = warp_transform("EPSG:4326", src.crs, list(P.lon.values[ids]), list(P.lat.values[ids]))
        for n in np.argsort(np.array(ys) // 200 * 1e7 + np.array(xs)):
            x, y, i = xs[n], ys[n], ids[n]
            l, t, bd = x - M / 2, y + M / 2, src.bounds                        # no boundless reads on a warped image: paste the overlap
            c0, c1 = max(0, int(np.ceil((bd.left - l) * PPM))), min(SIDE, int((bd.right - l) * PPM))
            r0, r1 = max(0, int(np.ceil((t - bd.top) * PPM))), min(SIDE, int((t - bd.bottom) * PPM))
            if c1 > c0 and r1 > r0:
                a = src.read([1, 2, 3], window=from_bounds(l + c0 / PPM, t - r1 / PPM, l + c1 / PPM, t - r0 / PPM, transform=src.transform),
                             out_shape=(3, r1 - r0, c1 - c0), resampling=Resampling.bilinear)
                chips[n, r0:r1, c0:c1] = np.moveaxis(a, 0, -1)
            im = Image.new("L", (SIDE, SIDE), 0); d = ImageDraw.Draw(im)
            for r in G[i]:
                px, py = warp_transform("EPSG:4326", src.crs, list(r[:, 0]), list(r[:, 1]))
                d.polygon([((a_ - (x - M / 2)) * PPM, ((y + M / 2) - b_) * PPM) for a_, b_ in zip(px, py)], fill=255)
            mask[n] = np.asarray(im.filter(ImageFilter.MaxFilter(17))) > 0          # outline grown by 8 px = 2.5 m
        if vrt is not None: vrt.close()
    centre = chips[:, 64:128, 64:128]
    print(fire, "buildings", len(ids), "dtype ok", chips.max() > 0, "| centre vs stored 20 m chip, median abs diff", round(float(np.median([np.abs(centre[k].astype(int) - z["chips"][ids[k]].astype(int)).mean() for k in range(0, len(ids), 100)])), 2),
          "| share hidden by outline, median", round(float(np.median(mask.mean((1, 2)))), 3), "| empty-image share, median", round(float(np.median((chips.sum(3) == 0).mean((1, 2)))), 3), flush=True)
    np.savez(f"data/chips_wide/{fire}.npz", chips=chips, mask=mask, truth=L.truth.values[ids].astype(np.int64), building=ids)
    pick = np.random.RandomState(1).choice(len(ids), 8, replace=False); sheet = Image.new("RGB", (4 * 390, 2 * 390), "white")
    for k, n in enumerate(pick):
        a = chips[n].copy(); edge = mask[n] ^ np.asarray(Image.fromarray((mask[n] * 255).astype(np.uint8)).filter(ImageFilter.MinFilter(3))).astype(bool); a[edge] = (255, 0, 255)
        sheet.paste(Image.fromarray(a).resize((384, 384), 0), ((k % 4) * 390, (k // 4) * 390))
    sheet.save(f"results/outline/wide_{fire}.png")
print("DONE")
