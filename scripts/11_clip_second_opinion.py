#!/usr/bin/env python3
"""Zero-shot second opinion from CLIP (no training, prompts fixed in advance)."""
import sys, numpy as np, torch
from pathlib import Path
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import harness as h
from transformers import CLIPModel, CLIPProcessor

dev = "mps" if torch.backends.mps.is_available() else "cpu"
name = "openai/clip-vit-base-patch32"
model, proc = CLIPModel.from_pretrained(name).to(dev).eval(), CLIPProcessor.from_pretrained(name)
DAMAGED = ["an aerial photo of a house destroyed by wildfire", "a satellite image of burned building rubble",
           "an overhead view of a foundation covered in ash and debris"]
INTACT = ["an aerial photo of an intact house", "a satellite image of a building with an undamaged roof",
          "an overhead view of a standing house surrounded by trees"]
with torch.no_grad():
    t = model.get_text_features(**proc(text=DAMAGED + INTACT, return_tensors="pt", padding=True).to(dev))
    t = t / t.norm(dim=1, keepdim=True)
    text = torch.stack([t[:3].mean(0), t[3:].mean(0)]); text = text / text.norm(dim=1, keepdim=True)
    for fire in h.FIRES:
        _, ims = h.chips(fire); F = h.load(fire); ims = ims[F["keep"]]; feats = []
        for s in range(0, len(ims), 128):
            px = proc(images=[Image.fromarray(a) for a in ims[s:s + 128]], return_tensors="pt").pixel_values.to(dev)
            v = model.get_image_features(pixel_values=px); feats.append((v / v.norm(dim=1, keepdim=True)).cpu())
        v = torch.cat(feats)
        p_damaged = torch.softmax(100 * v @ text.cpu().T, 1)[:, 0].numpy()
        h.save("clip", fire, h.against(F["pred"], p_damaged))
        np.save(f"data/emb/{fire}_clip.npy", v.numpy())
        print(fire, "CLIP alone as a classifier: accuracy", round(float(((p_damaged > .5) == F["truth"]).mean()), 3))
h.report(["conf", "flip", "clip"])
