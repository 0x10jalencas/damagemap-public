#!/usr/bin/env python3
"""Label-free review scores: test-time augmentation (flips, rotations, zooms) and a second DamageMap model.

Nothing is trained. Score = how much doubt there is about DamageMap's ORIGINAL prediction. Pre-chosen primary
comparison: 'flip/rotate average' vs 'confidence'. Block-bootstrap 95% intervals for the difference.
Usage: python scripts/07_label_free.py MODELS_DIR results/label_free name=FIRE_DIR [name=FIRE_DIR ...]
"""
import os, re, sys, warnings
import numpy as np, pandas as pd, torch
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision import transforms

warnings.filterwarnings("ignore")
models_dir, out, fires = sys.argv[1], sys.argv[2], dict(a.split("=", 1) for a in sys.argv[3:])
dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
MEAN = torch.tensor([0.4597, 0.4655, 0.3800]).view(1, 3, 1, 1); STD = torch.tensor([0.1425, 0.1265, 0.1287]).view(1, 3, 1, 1)
base_tf = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor()])
load_model = lambda f: torch.load(os.path.join(models_dir, f), map_location=dev, weights_only=False).eval()  # team's own files

def views(x):                      # x: (B,3,224,224) in [0,1]
    d = [torch.rot90(x, k, (2, 3)) for k in range(4)]
    d += [torch.flip(v, (3,)) for v in d]                                    # 8 dihedral, d[0] = original
    for frac in (0.9, 0.8):
        c = int(224 * frac); o = (224 - c) // 2
        d.append(torch.nn.functional.interpolate(x[:, :, o:o + c, o:o + c], 224, mode="bilinear", align_corners=False))
    return d

def extract(fire, fire_dir):
    cache = f"data/emb/{fire}_tta.npz"
    if os.path.exists(cache): return np.load(cache)
    res, sq = load_model("DamageMap_Resnet_model_trained_on_xbd_.pth"), load_model("SqueezeNet_model_trained_on_xbd.pth")
    imgdir = os.path.join(fire_dir, "all_building_imgs")
    ents = sorted((int(m.group(1)), f) for f in os.listdir(imgdir) if (m := re.fullmatch(r"(\d+)\.jpg", f)))
    R, S = [], []
    with torch.no_grad():
        for s in range(0, len(ents), 64):
            x = torch.stack([base_tf(Image.open(os.path.join(imgdir, f)).convert("RGB")) for _, f in ents[s:s + 64]])
            vs = [((v - MEAN) / STD).to(dev) for v in views(x)]
            R.append(torch.stack([res(v) for v in vs], 1).cpu().numpy()); S.append(sq(vs[0]).cpu().numpy())
    np.savez_compressed(cache, index=np.array([e[0] for e in ents]), resnet=np.concatenate(R), squeeze=np.concatenate(S))
    return np.load(cache)

def metrics(s, y, conf, pred):
    out = {"AUROC": roc_auc_score(y, s)}; o = np.argsort(-s, kind="stable")
    for b in (.05, .1, .2): out[f"cap@{int(b*100)}"] = y[o[:int(round(b * len(y)))]].sum() / y.sum()
    for nm, m in (("tail", conf >= .97), ("predU", pred == 0), ("predD", pred == 1)):
        ys, ss = y[m], s[m]
        if 3 <= ys.sum() < len(ys):
            out[f"AUROC_{nm}"] = roc_auc_score(ys, ss); out[f"cap10_{nm}"] = ys[np.argsort(-ss, kind="stable")[:int(round(.1 * len(ys)))]].sum() / ys.sum()
        else: out[f"AUROC_{nm}"] = out[f"cap10_{nm}"] = np.nan
    return out

rows, boots = [], []
for fire, fire_dir in fires.items():
    z = extract(fire, fire_dir)
    f = os.path.join(fire_dir, "inference_predictions.csv")
    if not os.path.exists(f): f = os.path.join(fire_dir, "wildfire_ALL.csv")
    d = pd.read_csv(f).set_index("INDEX").reindex(z["index"])
    keep = d.DAMAGE.isin(["No Damage", "Destroyed (>50%)"]).values; d = d[keep]
    L = z["resnet"][keep].astype(np.float64); m = L[:, :, 1] - L[:, :, 0]                     # (n, 10)
    pred = (m[:, 0] > 0).astype(int); y = (pred != (d.DAMAGE == "Destroyed (>50%)").values.astype(int)).astype(int)
    sign = np.where(pred == 1, 1.0, -1.0)[:, None]
    doubt = 1 / (1 + np.exp(np.clip(sign * m, -60, 60)))                                      # P(original prediction wrong), per view
    sq = z["squeeze"][keep].astype(np.float64); msq = sq[:, 1] - sq[:, 0]
    sq_doubt = 1 / (1 + np.exp(np.clip(sign[:, 0] * msq, -60, 60)))
    conf = 1 - doubt[:, 0]
    S = {"confidence": -sign[:, 0] * m[:, 0],
         "flip/rotate average": doubt[:, :8].mean(1),
         "zoom average": doubt[:, [0, 8, 9]].mean(1),
         "flip/rotate disagreement": (doubt[:, :8] > .5).mean(1) + 1e-3 * doubt[:, 0],
         "flip/rotate spread": (sign * m)[:, :8].std(1),
         "SqueezeNet doubts ResNet": sq_doubt,
         "average of all (ResNet views + SqueezeNet)": (doubt.mean(1) + sq_doubt) / 2}
    print(f"{fire}: n={len(y)} errors={y.sum()} | SqueezeNet accuracy "
          f"{((msq > 0).astype(int) == (d.DAMAGE == 'Destroyed (>50%)').values).mean():.3f} vs ResNet {1 - y.mean():.3f}")
    for nm, s in S.items(): rows.append(dict(fire=fire, scorer=nm, **metrics(s, y, conf, pred)))
    X = d.LONGITUDE.values * np.cos(np.radians(d.LATITUDE.mean())) * 111320; Y = d.LATITUDE.values * 110540
    bid = pd.factorize(pd.Series(np.floor(X / 750).astype(int).astype(str) + "_" + np.floor(Y / 750).astype(int).astype(str)))[0]
    by = [np.where(bid == b)[0] for b in range(bid.max() + 1)]; rng = np.random.RandomState(0)
    D = {nm: [] for nm in S if nm != "confidence"}
    for _ in range(1000):
        ii = np.concatenate([by[b] for b in rng.randint(0, len(by), len(by))])
        yy = y[ii]
        if yy.sum() < 10: continue
        k5, k10 = int(round(.05 * len(ii))), int(round(.1 * len(ii)))
        def quick(s):
            o = np.argsort(-s[ii], kind="stable"); return np.array([roc_auc_score(yy, s[ii]), yy[o[:k5]].sum() / yy.sum(), yy[o[:k10]].sum() / yy.sum()])
        b0 = quick(S["confidence"])
        for nm in D: D[nm].append(quick(S[nm]) - b0)
    for nm, v in D.items():
        q = np.percentile(np.array(v), [2.5, 50, 97.5], axis=0)
        for j, met in enumerate(("AUROC", "cap@5", "cap@10")):
            boots.append(dict(fire=fire, scorer=nm, metric=met, diff=q[1, j], lo=q[0, j], hi=q[2, j]))

R = pd.DataFrame(rows); B = pd.DataFrame(boots); os.makedirs(os.path.dirname(out), exist_ok=True)
R.to_csv(out + ".csv", index=False); B.to_csv(out + "_diff.csv", index=False)
pd.set_option("display.width", 200)
print(R.set_index(["fire", "scorer"]).round(3).to_string())
B["txt"] = B.apply(lambda r: f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]" + (" *" if r.lo > 0 else " (worse)" if r.hi < 0 else ""), axis=1)
print("\nDifference from confidence (* = interval above zero)\n" + B.pivot_table(index=["scorer", "fire"], columns="metric", values="txt", aggfunc="first").to_string())
