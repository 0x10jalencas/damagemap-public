"""Small GPU helpers shared by the deep-learning experiments."""
import os, numpy as np, torch
import torch.nn.functional as F

DEV = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
SMOKE = bool(os.environ.get("SMOKE"))          # quick end-to-end check with tiny training
MEAN = torch.tensor([0.4597, 0.4655, 0.3800]).view(1, 3, 1, 1)
STD = torch.tensor([0.1425, 0.1265, 0.1287]).view(1, 3, 1, 1)

def batch(images, idx):
    """uint8 n x 64 x 64 x 3 -> float tensor b x 3 x 64 x 64 in [0,1] on device"""
    return torch.from_numpy(images[idx]).permute(0, 3, 1, 2).contiguous().float().div_(255).to(DEV)   # contiguous: Apple GPU ops misread other layouts

def dm_input(x):
    """DamageMap preprocessing: 224 px, its mean/std"""
    return ((F.interpolate(x.contiguous(), 224, mode="bilinear", align_corners=False) - MEAN.to(DEV)) / STD.to(DEV)).contiguous()

def dihedral(x, k):
    x = torch.rot90(x.contiguous(), k % 4, (2, 3))
    return (torch.flip(x, (3,)) if k >= 4 else x).contiguous()

def augment(x, crop=(0.8, 1.0), jitter=0.2):
    """random orientation, random resized crop, brightness/contrast jitter (per image)"""
    b = len(x); out = x.clone()
    ks = torch.randint(0, 8, (b,), device=x.device)
    for k in range(8):
        m = ks == k
        if m.any(): out[m] = dihedral(x[m], k)
    s = torch.rand(b, device=x.device) * (crop[1] - crop[0]) + crop[0]
    t = (torch.rand(b, 2, device=x.device) * 2 - 1) * (1 - s)[:, None]
    theta = torch.zeros(b, 2, 3, device=x.device); theta[:, 0, 0] = s; theta[:, 1, 1] = s; theta[:, :, 2] = t
    out = F.grid_sample(out.contiguous(), F.affine_grid(theta, out.shape, align_corners=False), align_corners=False, padding_mode="zeros")
    bright = 1 + (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1) * jitter
    contrast = 1 + (torch.rand(b, 1, 1, 1, device=x.device) * 2 - 1) * jitter
    m = out.mean((1, 2, 3), keepdim=True)
    return ((out - m) * contrast + m * bright).clamp_(0, 1)
