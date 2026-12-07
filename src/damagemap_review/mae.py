"""Small masked autoencoder for 64x64 chips (He et al. 2022)."""
import torch
from torch import nn
import torch.nn.functional as F

P, N = 8, 64                                  # patch size, patches per 64x64 chip
def patches(x): return F.unfold(x, P, stride=P).transpose(1, 2)           # b, 64, 192

class MAE(nn.Module):
    def __init__(self, d=192, depth=6, dd=96, ddepth=2):
        super().__init__()
        layer = lambda w: nn.TransformerEncoderLayer(w, w // 32 if w >= 128 else 3, w * 4, 0.0, "gelu", batch_first=True, norm_first=True)
        self.embed = nn.Linear(P * P * 3, d); self.pos = nn.Parameter(torch.randn(1, N, d) * .02)
        self.enc = nn.TransformerEncoder(layer(d), depth); self.norm = nn.LayerNorm(d)
        self.proj = nn.Linear(d, dd); self.mask_token = nn.Parameter(torch.zeros(1, 1, dd)); self.dpos = nn.Parameter(torch.randn(1, N, dd) * .02)
        self.dec = nn.TransformerEncoder(layer(dd), ddepth); self.dnorm = nn.LayerNorm(dd); self.head = nn.Linear(dd, P * P * 3)
    def forward(self, x, ratio):
        t = patches(x); b = len(t)
        tgt = (t - t.mean(-1, keepdim=True)) / (t.var(-1, keepdim=True) + 1e-2).sqrt()     # per-patch normalised target
        order = torch.rand(b, N, device=x.device).argsort(1); keep = order[:, :int(N * (1 - ratio))]
        z = self.embed(t) + self.pos
        z = self.norm(self.enc(torch.gather(z, 1, keep[..., None].expand(-1, -1, z.shape[-1]))))
        z = self.proj(z)
        full = self.mask_token.expand(b, N, -1).clone().scatter(1, keep[..., None].expand(-1, -1, z.shape[-1]), z)
        out = self.head(self.dnorm(self.dec(full + self.dpos)))
        hidden = torch.ones(b, N, device=x.device).scatter(1, keep, 0)
        return ((out - tgt) ** 2).mean(-1), hidden                                          # per-patch error, which were hidden
    def features(self, x): return self.norm(self.enc(self.embed(patches(x)) + self.pos)).mean(1)
