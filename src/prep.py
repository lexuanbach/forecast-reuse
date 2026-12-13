"""Build Stream objects (contexts, targets, route predictions, features) for a split/regime."""
import os

import numpy as np

import config as C
import data as D
import ops
from models import predict
from sim import Stream

FULL = "full"


def mask_name(mask):
    if all(mask):
        return FULL
    return "m" + "".join("1" if b else "0" for b in mask)


def mask_of(name):
    if name == FULL:
        return [True] * C.N_BLOCKS
    return [c == "1" for c in name[1:]]


def depth_of_name(name):
    return C.N_BLOCKS if name == FULL else (0 if name == "small" else sum(mask_of(name)))


def candidate_masks(seed):
    """Per depth k: prefix, suffix, evenly spaced and 4 seeded random masks (deduplicated).
    Chronos extension: encoder prefixes only (early-exit routes; nested by construction)."""
    rng = np.random.default_rng(4242 + seed)
    B = C.N_BLOCKS
    if C.BACKBONE.startswith("chronos"):
        return [mask_name([i < k for i in range(B)]) for k in range(1, B + 1)]
    out = []
    for k in range(1, B + 1):
        cands = [[i < k for i in range(B)], [i >= B - k for i in range(B)]]
        ev = np.round(np.linspace(0, B - 1, k)).astype(int)
        cands.append([i in set(ev.tolist()) for i in range(B)])
        for _ in range(4):
            sel = set(rng.choice(B, k, replace=False).tolist())
            cands.append([i in sel for i in range(B)])
        for c in cands:
            nm = mask_name(c)
            if nm not in out:
                out.append(nm)
    return out


def build_stream(d, big, small, split, H, regime, stream_pos, route_names, feat_norm=None):
    ch = d["eval_idx"][stream_pos]
    y = d["series"][ch]
    cp = None
    if split == "test":
        y, cp = D.inject_shift(y, d["borders"], regime)
    orig = D.origins(d["borders"], split, H, d["stride"])
    X, Y = D.windows(y, orig, H)
    preds = {}
    for r in route_names:
        if r == "small":
            preds[r] = predict(small, X)
        elif C.BACKBONE.startswith("chronos"):
            # zero-shot backbone: identical for every seed, so forecasts are cached across seeds/runs
            cdir = os.path.join(C.CACHE, "chronos_preds")
            os.makedirs(cdir, exist_ok=True)
            fp = os.path.join(cdir, f"{d['name']}_H{H}_{split}_{regime}_{stream_pos}_{r}.npy")
            if os.path.exists(fp):
                preds[r] = np.load(fp)
            else:
                preds[r] = predict(big, X, mask_of(r))
                np.save(fp + ".tmp.npy", preds[r])
                os.replace(fp + ".tmp.npy", fp)
        else:
            preds[r] = predict(big, X, mask_of(r))
    Fraw, sig = ops.features_batch(X, d["season"], orig)
    F = Fraw if feat_norm is None else ops.standardize(Fraw, *feat_norm)
    tr = d["borders"][0]
    ytr = d["series"][ch][:tr]
    rngw = ytr.max() - ytr.min()
    fd = (ytr.min() - rngw, ytr.max() + rngw)
    S = Stream(orig, X, Y, sig, F, d["scale"][ch], preds, d["season"], d["stride"], H, fd, cp)
    S.Fraw = Fraw
    return S


def subset(S, lo, hi):
    """Chronological sub-stream [lo, hi) (used to split validation into val-A / val-B)."""
    preds = {r: P[lo:hi] for r, P in S.preds.items()}
    T = Stream(S.orig[lo:hi], S.X[lo:hi], S.Y[lo:hi], S.sig[lo:hi], S.F[lo:hi], S.scale, preds,
               S.season, S.stride, S.H, S.fd, S.cp)
    T.Fraw = S.Fraw[lo:hi]
    return T
