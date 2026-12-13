#!/usr/bin/env python3
"""Repeat the pretraining-length runs with two more seeds (initialisation, data order and masks all differ).
Written after seeing seed 0, where each length had a single pretraining run. MAE 80/320/1280 and SimCLR 80/320."""
import math, sys
from pathlib import Path
src = (Path(__file__).parent / "43_long_runs.py").read_text().rsplit('\nsay("chips', 1)[0]     # definitions only
exec(compile(src, "43_long_runs", "exec"))

def pretrain_seed(kind, epochs, seed):
    final = CK / f"{kind}_{epochs}_s{seed}.pt"; part = CK / f"{kind}_{epochs}_s{seed}.part"
    m = build(kind, seed)
    if final.exists(): m.load_state_dict(torch.load(final, map_location=DEV)); return m
    bs = 256; steps = 3 if SMOKE else len(POOL) // bs; n = 2 if SMOKE else epochs
    opt = torch.optim.AdamW(m.parameters(), lr=1.5e-3, weight_decay=0.05, betas=(0.9, 0.95)) if kind == "mae" else torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: max(0.0, min((s + 1) / (steps * 5), 0.5 * (1 + math.cos(math.pi * s / (steps * n))))))
    scaler = torch.amp.GradScaler("cuda", enabled=kind == "simclr" and DEV.type == "cuda"); start = 0
    if part.exists():
        c = torch.load(part, map_location=DEV); m.load_state_dict(c["m"]); opt.load_state_dict(c["o"]); sch.load_state_dict(c["s"]); scaler.load_state_dict(c["g"]); start = c["ep"]
    for ep in range(start, n):
        m.train(); order = np.random.RandomState(100000 * seed + ep).permutation(len(POOL)); tot = 0
        for i in range(steps):
            x = tu.batch(POOL, order[i * bs:(i + 1) * bs])
            if kind == "mae":
                err, hid = m(tu.augment(x, crop=(0.7, 1.0), jitter=0.2), 0.5); loss = (err * hid).sum() / hid.sum()
            else:
                pair = torch.cat([view(x), view(x)])
                with torch.autocast("cuda", enabled=DEV.type == "cuda"): z = m.head(m.enc(pair))
                z = F.normalize(z.float(), dim=1); sim = z @ z.T / 0.2; sim.fill_diagonal_(-1e9)
                target = torch.arange(len(x), device=DEV); target = torch.cat([target + len(x), target]); loss = F.cross_entropy(sim, target)
            opt.zero_grad(); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sch.step(); tot += loss.item()
        if not math.isfinite(tot): raise RuntimeError(f"{kind} {epochs} seed {seed}: loss is not finite at epoch {ep + 1}")
        if ep == start or ep % 20 == 19 or ep == n - 1:
            say(kind, epochs, "seed", seed, "epoch", ep + 1, f"loss {tot / steps:.3f}")
            torch.save(dict(m=m.state_dict(), o=opt.state_dict(), s=sch.state_dict(), g=scaler.state_dict(), ep=ep + 1), part)
    torch.save(m.state_dict(), final); part.unlink(missing_ok=True); return m

log = Log("l4_pretraining_seeds.csv", None)
for seed in (1, 2):
    for kind, epochs in (("mae", 80), ("mae", 320), ("simclr", 80), ("simclr", 320), ("mae", 1280)):
        tag = f"{kind} seed{seed}"                                   # kept apart from seed 0 in the method column
        evaluate(log, tag, epochs, pretrain_seed(kind, epochs, seed))
say("DONE")
