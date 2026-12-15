#!/usr/bin/env python3
"""Building versus surroundings within Eaton, at 3, 10 and 30 epochs, on a Mac. Expectations: results/mac/PROTOCOL.md.
Trains only while on mains power. Resumable: finished rows are skipped."""
import json, subprocess, sys, time, numpy as np, pandas as pd, rasterio
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_transform
from rasterio.windows import from_bounds
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import experts as ex, torch_utils as tu

DATA = Path(sys.argv[1])                                   # repo data/ folder that holds deploy/eaton
IMAGE = Path.home() / "WUI/damage-map-v2/data/fires/eaton-2025/RGB_EPSG4326.tif"
OUT = Path("results/mac"); CACHE = Path("data/chips_wide/eaton.npz")
FILL = (tu.MEAN.view(3).numpy() * 255).round().astype(np.uint8)
SIDE, M = 192, 60.0; PPM = SIDE / M

def wait_for_power():
    waited = False
    while "'AC Power'" not in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout:
        if not waited: print(time.strftime("%H:%M"), "on battery, paused until plugged in", flush=True)
        waited = True; time.sleep(60)
    if waited: print(time.strftime("%H:%M"), "plugged in, resuming", flush=True)

_augment, _calls = tu.augment, [0]
def augment(*a, **k):                                       # check the power source every 50 training steps
    if _calls[0] % 50 == 0: wait_for_power()
    _calls[0] += 1; return _augment(*a, **k)
tu.augment = augment

def cut():
    R = DATA / "deploy/eaton"; z = np.load(R / "pred_original.npz"); P = pd.read_csv(R / "points.csv"); L = pd.read_csv(R / "labels.csv")
    G = {}
    for f in json.load(open(R / "outlines.geojson"))["features"]:
        g = f["geometry"]; parts = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        G[f["properties"]["building"]] = [np.array(p[0], float) for p in parts]
    ids = np.where((z["status"] == "ok") & (L.state.values == "matched") & np.isfinite(L.truth.values))[0]
    chips = np.zeros((len(ids), SIDE, SIDE, 3), np.uint8); mask = np.zeros((len(ids), SIDE, SIDE), bool)
    with rasterio.open(IMAGE) as ds, WarpedVRT(ds, crs="EPSG:32611", resampling=Resampling.bilinear) as src:
        xs, ys = warp_transform("EPSG:4326", src.crs, list(P.lon.values[ids]), list(P.lat.values[ids]))
        for k, n in enumerate(np.argsort(np.array(ys) // 200 * 1e7 + np.array(xs))):
            x, y, i = xs[n], ys[n], ids[n]; l, t, bd = x - M / 2, y + M / 2, src.bounds
            c0, c1 = max(0, int(np.ceil((bd.left - l) * PPM))), min(SIDE, int((bd.right - l) * PPM))
            r0, r1 = max(0, int(np.ceil((t - bd.top) * PPM))), min(SIDE, int((t - bd.bottom) * PPM))
            if c1 > c0 and r1 > r0:
                a = src.read([1, 2, 3], window=from_bounds(l + c0 / PPM, t - r1 / PPM, l + c1 / PPM, t - r0 / PPM, transform=src.transform),
                             out_shape=(3, r1 - r0, c1 - c0), resampling=Resampling.bilinear)
                chips[n, r0:r1, c0:c1] = np.moveaxis(a, 0, -1)
            im = Image.new("L", (SIDE, SIDE), 0); d = ImageDraw.Draw(im)
            for r in G[i]:
                px, py = warp_transform("EPSG:4326", src.crs, list(r[:, 0]), list(r[:, 1]))
                d.polygon([((a_ - l) * PPM, (t - b_) * PPM) for a_, b_ in zip(px, py)], fill=255)
            mask[n] = np.asarray(im.filter(ImageFilter.MaxFilter(17))) > 0
            if k % 2000 == 0: print("cut", k, "of", len(ids), flush=True)
    diff = np.median([np.abs(chips[k, 64:128, 64:128].astype(int) - z["chips"][ids[k]].astype(int)).mean() for k in range(0, len(ids), 100)])
    print("buildings", len(ids), "| centre vs stored 20 m chip", round(float(diff), 2), "| median share hidden", round(float(np.median(mask.mean((1, 2)))), 3), flush=True)
    assert diff < 12, "chips do not line up with the stored ones"
    inv = pd.read_csv(R / "inventory.csv").set_index("building").loc[ids]
    block = pd.factorize(pd.Series(np.floor(inv.x_m / 750).astype(int).astype(str) + "_" + np.floor(inv.y_m / 750).astype(int).astype(str)))[0]
    CACHE.parent.mkdir(parents=True, exist_ok=True); np.savez(CACHE, chips=chips, mask=mask, truth=L.truth.values[ids].astype(np.int64), block=block)

if not CACHE.exists(): cut()
z = np.load(CACHE); chips, mask, truth, block = z["chips"], z["mask"], z["truth"], z["block"]

def variant(kind, idx):
    if kind == "20 m": return chips[idx, 64:128, 64:128].copy()
    out = chips[idx].copy()
    if kind == "building only": out[~mask[idx]] = FILL
    else: out[mask[idx]] = FILL
    return out

f = OUT / "surroundings_eaton.csv"
rows = pd.read_csv(f).to_dict("records") if f.exists() else []
done = {(r["epochs"], r["seed"], r["input"]) for r in rows}
for epochs in (3, 10, 30):
    for seed in range(3):
        held = np.isin(block, np.random.RandomState(seed).permutation(block.max() + 1)[:max(1, int(.2 * (block.max() + 1)))])
        tr, te = np.where(~held)[0], np.where(held)[0]
        for kind in ("20 m", "building only", "building hidden"):
            if (epochs, seed, kind) in done: continue
            t0 = time.time(); m = ex.train("damagemap", variant(kind, tr), truth[tr], seed=100 * seed + 9, epochs=epochs); wait_for_power()
            new = ex.p_damaged(m, variant(kind, te)) > .5; t = truth[te] == 1
            rows.append(dict(epochs=epochs, seed=seed, input=kind, n_train=len(tr), n_test=len(te), accuracy=(new == t).mean(),
                             balanced_accuracy=(new[t].mean() + (~new[~t]).mean()) / 2, majority_rate=max(t.mean(), 1 - t.mean()), minutes=(time.time() - t0) / 60))
            pd.DataFrame(rows).to_csv(f, index=False); print(time.strftime("%H:%M"), epochs, "epochs | seed", seed, "|", kind, round(rows[-1]["accuracy"], 3), f"{rows[-1]['minutes']:.1f} min", flush=True)
print("DONE")
