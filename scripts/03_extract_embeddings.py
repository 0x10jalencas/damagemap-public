#!/usr/bin/env python3
"""Extract frozen embeddings for every chip.

DamageMap: 512-d post-avgpool features + 2 logits, preprocessing identical to
ClassifyDamage.py (Resize 224, its mean/std). Task-agnostic: DINOv2 (CLS + mean patch).
Also per-chip brightness/contrast for nuisance checks.

Usage (on the box): python scripts/03_extract_embeddings.py data/eaton-2025 data/models/DamageMap_Resnet_model_trained_on_xbd_.pth data/emb/eaton
"""
import os, re, sys, warnings
import numpy as np, pandas as pd, torch
from PIL import Image
from torchvision import transforms

warnings.filterwarnings("ignore")
fire_dir, model_path, out = sys.argv[1:4]
os.makedirs(os.path.dirname(out), exist_ok=True)
dev = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
imgdir = os.path.join(fire_dir, "all_building_imgs")
ents = sorted((int(m.group(1)), f) for f in os.listdir(imgdir) if (m := re.fullmatch(r"(\d+)\.jpg", f)))
idx = np.array([e[0] for e in ents])

dm_tf = transforms.Compose([transforms.Resize(224), transforms.CenterCrop(224), transforms.ToTensor(),
                            transforms.Normalize([0.4597, 0.4655, 0.3800], [0.1425, 0.1265, 0.1287])])
dino_tf = transforms.Compose([transforms.Resize(224, interpolation=transforms.InterpolationMode.BICUBIC),
                              transforms.CenterCrop(224), transforms.ToTensor(),
                              transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

dm = torch.load(model_path, map_location=dev, weights_only=False).eval()  # team's own artifact
feats = {}
dm.avgpool.register_forward_hook(lambda m, i, o: feats.__setitem__("f", o.flatten(1)))
from transformers import AutoModel
dino = AutoModel.from_pretrained("facebook/dinov2-base").to(dev).eval()

DM, LG, DC, DP, ST = [], [], [], [], []
B = 128
with torch.no_grad():
    for s in range(0, len(ents), B):
        ims = [Image.open(os.path.join(imgdir, f)).convert("RGB") for _, f in ents[s:s + B]]
        x = torch.stack([dm_tf(i) for i in ims]).to(dev)
        lg = dm(x); DM.append(feats["f"].cpu().numpy()); LG.append(lg.cpu().numpy())
        h = dino(pixel_values=torch.stack([dino_tf(i) for i in ims]).to(dev)).last_hidden_state
        DC.append(h[:, 0].cpu().numpy()); DP.append(h[:, 1:].mean(1).cpu().numpy())
        g = np.stack([np.asarray(i.convert("L"), dtype=np.float32) / 255 for i in ims])
        ST.append(np.stack([g.mean((1, 2)), g.std((1, 2))], 1))
        print(f"{s + len(ims)}/{len(ents)}", flush=True)
np.savez_compressed(out + ".npz", index=idx, dm=np.concatenate(DM), logits=np.concatenate(LG),
                    dino_cls=np.concatenate(DC), dino_patch=np.concatenate(DP), stats=np.concatenate(ST))

lg_ = np.concatenate(LG)
pd.DataFrame({"INDEX": idx, "logit_undamaged": lg_[:, 0], "logit_damaged": lg_[:, 1],
              "prob_damaged": np.exp(lg_[:, 1] - np.logaddexp(lg_[:, 0], lg_[:, 1]))}).to_csv(out + "_predictions.csv", index=False)
ref_path = os.path.join(fire_dir, "inference_predictions.csv")
if os.path.exists(ref_path):
    z = np.load(out + ".npz"); lg = z["logits"]
    p = np.exp(lg[:, 1] - np.logaddexp(lg[:, 0], lg[:, 1]))
    ref = pd.read_csv(ref_path).set_index("INDEX").loc[idx]
    print("max |p_damaged - stored| =", float(np.abs(p - ref.prob_damaged.values).max()))
    print("label agreement =", float(((p >= .5) == (ref.predicted_label.values == 1)).mean()))
