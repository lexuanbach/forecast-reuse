"""Compact forecasters: a residual-MLP backbone with controllable block masks, and a linear small model.

Both use per-window instance normalisation (subtract window mean, divide by window std; RevIN-style
without learned affine), so outputs are in the stream's (standardized) units.
"""
import hashlib
import os

import numpy as np
import torch
import torch.nn as nn

import config as C

SD_FLOOR = 0.05  # floor on the instance-normalisation scale (standardized units): near-constant
# windows (e.g. rain=0, flat sensor segments) would otherwise blow up normalised inputs/losses.


class Block(nn.Module):
    def __init__(self, d, e):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, e * d)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(e * d, d)

    def forward(self, h):
        return self.fc2(self.act(self.fc1(self.norm(h))))


class ResMLP(nn.Module):
    """N-BEATS/TSMixer-flavoured residual MLP; block i can be skipped (identity) via a mask."""

    def __init__(self, L, H, d=C.D_MODEL, n_blocks=C.N_BLOCKS, e=C.EXPANSION):
        super().__init__()
        self.inp = nn.Linear(L, d)
        self.blocks = nn.ModuleList([Block(d, e) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(d)
        self.head = nn.Linear(d, H)
        self.n_blocks = n_blocks

    def forward(self, x, mask=None):
        mu = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, keepdim=True).clamp_min(SD_FLOOR)
        h = self.inp((x - mu) / sd)
        for i, blk in enumerate(self.blocks):
            if mask is None or mask[i]:
                h = h + blk(h)
        return self.head(self.out_norm(h)) * sd + mu


class SmallLinear(nn.Module):
    """NLinear-style small model: one linear map on the instance-normalised context."""

    def __init__(self, L, H):
        super().__init__()
        self.lin = nn.Linear(L, H)

    def forward(self, x, mask=None):
        mu = x.mean(dim=1, keepdim=True)
        sd = x.std(dim=1, keepdim=True).clamp_min(SD_FLOOR)
        return self.lin((x - mu) / sd) * sd + mu


def model_hash(model):
    """Version id of a frozen model state (used to verify that replay reproduces the state)."""
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(v.detach().cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def macs(kind, L, H, depth=None, d=C.D_MODEL, e=C.EXPANSION):
    """Multiply-accumulate count of one forward (deterministic secondary cost measure)."""
    if kind == "small":
        return L * H
    return L * d + depth * (2 * d * e * d) + d * H


CHRONOS_NAME = "amazon/chronos-bolt-small"


class ChronosBackbone:
    """Pretrained Chronos-Bolt-small (Apache-2.0; weights from the Hugging Face hub, safetensors) used
    zero-shot as a stronger backbone (revision R5 extension). A route keeps a subset of the 6 encoder
    blocks (block 0, which holds the relative-position bias, is always kept); the decoder is unchanged.
    The point forecast is the 0.5 quantile."""

    def __init__(self, H):
        os.environ.setdefault("HF_HOME", os.path.join(C.DATA, "hf"))
        from chronos import BaseChronosPipeline
        self.pipe = BaseChronosPipeline.from_pretrained(os.path.join(C.DATA, "chronos-bolt-small"), device_map="cpu", dtype=torch.float32)
        self.pipe.model.eval()
        self.enc = self.pipe.model.encoder
        self.all_blocks = list(self.enc.block)
        self.H = H

    def set_mask(self, mask):
        keep = [b for b, m in zip(self.all_blocks, mask if mask is not None else [True] * len(self.all_blocks)) if m]
        assert mask is None or mask[0], "block 0 (relative-position bias) must be kept"
        self.enc.block = nn.ModuleList(keep)

    @torch.inference_mode()
    def __call__(self, xb, mask=None):
        self.set_mask(mask)
        q, _ = self.pipe.predict_quantiles(xb, prediction_length=self.H, quantile_levels=[0.5])
        self.set_mask(None)
        return q[:, :, 0].to(torch.float32)


def chronos_macs(H, k):
    """Multiply-accumulates of one batch-1 Chronos-Bolt-small forward with k encoder blocks, counted with
    torch's FlopCounterMode (FLOPs/2) on the real model."""
    from torch.utils.flop_counter import FlopCounterMode
    m = _chronos_singleton(H)
    x = torch.randn(1, C.CONTEXT).cumsum(-1)
    with FlopCounterMode(display=False) as fc:
        m(x, [i < k for i in range(len(m.all_blocks))])
    return fc.get_total_flops() // 2


def chronos_part_macs(H):
    """MACs of the non-encoder parts of one full forward: (exit head = decoder + output head, input embedding)."""
    from torch.utils.flop_counter import FlopCounterMode
    m = _chronos_singleton(H)
    x = torch.randn(1, C.CONTEXT).cumsum(-1)
    with FlopCounterMode(display=False, depth=2) as fc:
        m(x, [True] * len(m.all_blocks))
    fl = {k: sum(v.values()) // 2 for k, v in fc.get_flop_counts().items()}
    pre = "ChronosBoltModelForForecasting."
    return fl[pre + "decoder"] + fl[pre + "output_patch_embedding"], fl[pre + "input_patch_embedding"]


_CH = {}


def _chronos_singleton(H):
    if H not in _CH:
        _CH[H] = ChronosBackbone(H)
    return _CH[H]


@torch.inference_mode()
def predict(model, X, mask=None, batch=4096):
    out = []
    m = None if mask is None else list(mask)
    if isinstance(model, ChronosBackbone):
        batch = 512
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(np.ascontiguousarray(X[i:i + batch], dtype=np.float32))
        out.append(model(xb, m).numpy())
    return np.concatenate(out, axis=0).astype(np.float64)
