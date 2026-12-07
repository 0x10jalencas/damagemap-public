"""Apple GPUs have silently returned wrong pixels here before: compare augmentation ops against pure CPU results."""
import sys, numpy as np, torch
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from damagemap_review import torch_utils as tu

ims = np.random.RandomState(0).randint(0, 256, (16, 64, 64, 3), dtype=np.uint8)
ref = torch.from_numpy(ims.transpose(0, 3, 1, 2).copy()).float() / 255
x = tu.batch(ims, slice(0, 16))
err = {"batch": (x.cpu() - ref).abs().max()}
for k in range(8):
    r = torch.rot90(ref, k % 4, (2, 3)); r = torch.flip(r, (3,)) if k >= 4 else r
    err[f"dihedral {k}"] = (tu.dihedral(x, k).cpu() - r).abs().max()
a = tu.augment(x, crop=(1, 1), jitter=0).cpu()
err["augment (no crop, no jitter) is a pure rotation/flip"] = max(
    min((a[i] - (torch.flip(torch.rot90(ref[i], k % 4, (1, 2)), (2,)) if k >= 4 else torch.rot90(ref[i], k % 4, (1, 2)))).abs().max() for k in range(8)) for i in range(16))
cpu_in = ((torch.nn.functional.interpolate(ref, 224, mode="bilinear", align_corners=False) - tu.MEAN) / tu.STD)
err["DamageMap input"] = (tu.dm_input(x).cpu() - cpu_in).abs().max()
bad = {k: float(v) for k, v in err.items() if v > 1e-3}
print("device", tu.DEV, "|", "all match CPU" if not bad else f"MISMATCH: {bad}")
sys.exit(1 if bad else 0)
