"""Train the compact backbones (train split only) for every dataset x horizon x seed.

ResMLP: Adam, L1 loss on instance-normalised targets, 'sandwich' LayerDrop (each step averages the
full-depth loss and the loss of one random block mask with keep-prob 0.7) so that static block masks
remain usable. The checkpoint with the lowest validation loss (every 250 steps) is kept; this uses
only the validation split. SmallLinear: closed-form ridge on instance-normalised windows.
"""
import os
import sys
import time
from multiprocessing import get_context

import numpy as np
import torch

import config as C
import data as D
from models import SD_FLOOR, ResMLP, SmallLinear


def model_path(ds, H, seed, kind):
    return os.path.join(C.CACHE, "models", f"{ds}_H{H}_s{seed}_{kind}.pt")


def sample_windows(series, tr, H, n, rng, L=C.CONTEXT):
    ch = rng.integers(0, series.shape[0], n)
    t = rng.integers(L, tr - H + 1, n)
    idx = t[:, None] + np.arange(-L, H)[None, :]
    W = series[ch[:, None], idx]
    return W[:, :L], W[:, L:]


def norm_xy(X, Y):
    mu = X.mean(1, keepdims=True)
    sd = np.maximum(X.std(1, keepdims=True, ddof=1), SD_FLOOR)
    return (X - mu) / sd, (Y - mu) / sd


def train_one(args):
    ds, H, seed = args
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(seed)
    out_big, out_small = model_path(ds, H, seed, "big"), model_path(ds, H, seed, "small")
    if os.path.exists(out_big) and os.path.exists(out_small):
        return ds, H, seed, "cached", 0.0
    t0 = time.time()
    d = D.load(ds)
    S = d["series"]
    tr, va, _ = d["borders"]
    rng = np.random.default_rng(1000 * seed + H + 17 * len(ds))
    # ---- small linear (ridge, closed form) ----
    Xs, Ys = sample_windows(S, tr, H, 60000, rng)
    Xn, Yn = norm_xy(Xs, Ys)
    A = Xn.T @ Xn + 10.0 * np.eye(Xn.shape[1])
    W = np.linalg.solve(A, Xn.T @ Yn)
    b = (Yn - Xn @ W).mean(0)
    small = SmallLinear(C.CONTEXT, H)
    with torch.no_grad():
        small.lin.weight.copy_(torch.from_numpy(W.T.astype(np.float32)))
        small.lin.bias.copy_(torch.from_numpy(b.astype(np.float32)))
    # ---- validation windows for checkpoint selection (all channels, val portion) ----
    vrng = np.random.default_rng(99 + seed)
    vch = vrng.integers(0, S.shape[0], 2000)
    vt = vrng.integers(tr, va - H + 1, 2000)
    vidx = vt[:, None] + np.arange(-C.CONTEXT, H)[None, :]
    VW = S[vch[:, None], vidx]
    VX = torch.from_numpy(VW[:, :C.CONTEXT].astype(np.float32))
    VY = torch.from_numpy(VW[:, C.CONTEXT:].astype(np.float32))
    # ---- ResMLP with sandwich LayerDrop ----
    big = ResMLP(C.CONTEXT, H)
    opt = torch.optim.Adam(big.parameters(), lr=C.LR)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, C.TRAIN_STEPS)
    best, best_state = 1e9, None
    for step in range(C.TRAIN_STEPS):
        Xb, Yb = sample_windows(S, tr, H, C.BATCH, rng)
        xb = torch.from_numpy(Xb.astype(np.float32))
        yb = torch.from_numpy(Yb.astype(np.float32))
        sd = xb.std(1, keepdim=True).clamp_min(SD_FLOOR)
        mask = (rng.random(C.N_BLOCKS) < C.LAYERDROP_KEEP).tolist()
        loss = 0.5 * ((big(xb) - yb).abs() / sd).mean() + 0.5 * ((big(xb, mask) - yb).abs() / sd).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if (step + 1) % 250 == 0:
            with torch.no_grad():
                vsd = VX.std(1, keepdim=True).clamp_min(SD_FLOOR)
                vl = ((big(VX) - VY).abs() / vsd).mean().item()
            if vl < best:
                best = vl
                best_state = {k: v.clone() for k, v in big.state_dict().items()}
    big.load_state_dict(best_state)
    os.makedirs(os.path.dirname(out_big), exist_ok=True)
    torch.save(big.state_dict(), out_big + ".tmp")
    os.replace(out_big + ".tmp", out_big)
    torch.save(small.state_dict(), out_small + ".tmp")
    os.replace(out_small + ".tmp", out_small)
    return ds, H, seed, f"val_l1={best:.4f}", time.time() - t0


def load_models(ds, H, seed):
    small = SmallLinear(C.CONTEXT, H)
    if C.BACKBONE.startswith("chronos"):
        from models import _chronos_singleton
        small.load_state_dict(torch.load(model_path(ds, H, seed, "small")))
        small.eval()
        return _chronos_singleton(H), small
    big = ResMLP(C.CONTEXT, H)
    big.load_state_dict(torch.load(model_path(ds, H, seed, "big")))
    small.load_state_dict(torch.load(model_path(ds, H, seed, "small")))
    big.eval()
    small.eval()
    return big, small


def main():
    datasets = sys.argv[1:] or C.DATASET_ORDER
    jobs = [(ds, H, s) for ds in datasets for H in C.HORIZONS for s in C.SEEDS]
    with get_context("spawn").Pool(8) as pool:
        for ds, H, seed, msg, dt in pool.imap_unordered(train_one, jobs):
            print(f"trained {ds} H={H} seed={seed}: {msg} ({dt:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
