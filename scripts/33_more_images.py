#!/usr/bin/env python3
"""GPU box: (B) predictions from every other post-fire Maxar pass; (C) from crops of the original image moved 2 m.
Usage: 33_more_images.py eaton|palisades. Resumable. Reads no inspection information."""
import sys, json, subprocess, urllib.request, urllib.parse, concurrent.futures as cf
from pathlib import Path
import numpy as np, pandas as pd

FIRE = sys.argv[1]; D = Path.home() / f"damagemap-review/data/deploy/{FIRE}"; OUT = D / "more"; OUT.mkdir(exist_ok=True)
ORIGINAL = {"eaton": "1050010040277300", "palisades": "103001010C7DD700"}[FIRE]
METHOD = ["--method", "metric"] if FIRE == "eaton" else []
BASE = "https://maxar-opendata.s3.amazonaws.com/events/WildFires-LosAngeles-Jan-2025/"
get = lambda u: json.load(urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "research-inventory"}), timeout=90))
P = pd.read_csv(D / "points.csv")

def slim(npz, out):
    z = np.load(npz); ok = z["status"] == "ok"; g = z["chips"][ok].astype(np.float32).mean(3)
    lap = np.abs(4 * g[:, 1:-1, 1:-1] - g[:, :-2, 1:-1] - g[:, 2:, 1:-1] - g[:, 1:-1, :-2] - g[:, 1:-1, 2:]).mean((1, 2))
    sharp = np.full(len(ok), np.nan, np.float32); sharp[ok] = lap
    np.savez_compressed(out, id=z["id"], status=z["status"], logits=z["logits"], sharpness=sharp); Path(npz).unlink()

def predict(points, image, name):
    out = OUT / f"{name}.npz"
    if out.exists(): return
    tmp = OUT / f"{name}_full.npz"
    r = subprocess.run([sys.executable, str(Path.home() / "deploy-study/25_chips_predict.py"), str(points), str(image), str(tmp), *METHOD], capture_output=True, text=True)
    if r.returncode: print(name, "FAILED", r.stderr[-300:], flush=True); return
    slim(tmp, out); print(r.stdout.strip().splitlines()[-1], flush=True)

# C first (no downloads): the original image, crop moved 2 m
for k, (dx, dy) in enumerate([(1, 0), (-1, 0), (0, 1), (0, -1), (.707, .707), (-.707, .707), (.707, -.707), (-.707, -.707)]):
    f = OUT / f"points_shift{k}.csv"
    P.assign(lat=P.lat + 2 * dy / 110540, lon=P.lon + 2 * dx / (111320 * np.cos(np.radians(P.lat)))).to_csv(f, index=False)
    predict(f, D / f"tiles/{ORIGINAL}", f"shift{k}")

# B: every other post-fire pass with at least half the buildings inside its tiles
col = get(BASE + "collection.json"); info = []
for l in col["links"]:
    if l["rel"] != "child": continue
    cu = urllib.parse.urljoin(BASE, l["href"]); cid = l["href"].split("/")[-1].replace("_collection.json", "")
    if cid == ORIGINAL: continue
    try:
        c = get(cu)
        if c["extent"]["temporal"]["interval"][0][0][:10] < "2025-01-08": continue
        urls = [urllib.parse.urljoin(cu, x["href"]) for x in c["links"] if x["rel"] == "item"]
        with cf.ThreadPoolExecutor(8) as ex: its = list(ex.map(get, urls))
        inside = np.zeros(len(P), bool); need = []
        for u, it in zip(urls, its):
            w, s, e, n = it["bbox"]; m = (P.lon > w) & (P.lon < e) & (P.lat > s) & (P.lat < n)
            if m.any(): need.append((u, it)); inside |= m.values
        if inside.mean() < .5: continue
        folder = D / f"tiles/{cid}"; folder.mkdir(parents=True, exist_ok=True)
        for u, it in need:
            url = urllib.parse.urljoin(u, it["assets"]["visual"]["href"]); f = folder / f"{url.split('/')[-3]}_{url.split('/')[-1]}"
            if not f.exists():
                subprocess.run(["curl", "-s", "-f", "--retry", "4", "-m", "1200", "-o", str(f) + ".part", url], check=True); Path(str(f) + ".part").rename(f)
        p = its[0]["properties"]
        info.append(dict(catalog=cid, date=p["datetime"][:10], platform=p.get("platform"), gsd=p.get("gsd"), off_nadir=p.get("view:off_nadir"), tiles=len(need), share_in_tiles=float(inside.mean())))
        pd.DataFrame(info).to_csv(OUT / "passes.csv", index=False)
        predict(D / "points.csv", folder, f"pass_{cid}")
    except Exception as ex_:
        print(cid, "FAILED", type(ex_).__name__, str(ex_)[:200], flush=True)
print(FIRE, "COMPLETE", flush=True)
