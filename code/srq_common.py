"""srq_common.py -- shared conventions for the super-resolution metric study.

OWNED BY THE LEAD. Import it, do not edit it. If something is missing, write your own helper module
(prefix it with your area name) and tell the lead in your report.

Conventions
-----------
* On disk: 8-bit sRGB PNG, lossless.  In memory: float32 torch tensors [B,3,H,W] with values in [0,1].
* Scale factor is x4 everywhere.  LR images are produced by `make_lr` (antialiased bicubic, then
  quantised to uint8), so every agent regenerates the *same* LR from the same HR.
* "Y channel" = ITU-R BT.601 studio-swing luma (identical to MATLAB rgb2ycbcr), the usual SR convention.
* Scripts must start with:  import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
  (python -I does not put the script directory on sys.path.)
"""
from __future__ import annotations
import os
import sys

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

# ----------------------------------------------------------------------------------------------
# Paths
# ----------------------------------------------------------------------------------------------
from srq_paths import (ROOT, REV, CODE, RESULTS, FIGS, DOCS, SCR, DATA, SRDIR, HUMAN, WORK, SCALE, IMG_EXT, BENCHMARKS)  # noqa: F401


# ----------------------------------------------------------------------------------------------
# I/O
# ----------------------------------------------------------------------------------------------
def list_images(d) -> list[Path]:
    """Sorted list of image files in directory d (non-recursive)."""
    d = Path(d)
    return sorted(p for p in d.iterdir() if p.suffix.lower() in IMG_EXT)


def load_rgb(path, device=None) -> torch.Tensor:
    """Load an image as float32 [1,3,H,W] in [0,1] (RGB; alpha dropped; grayscale replicated)."""
    im = Image.open(path).convert("RGB")
    x = torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1).float().div_(255.0)[None]
    return x if device is None else x.to(device)


def to_uint8(x: torch.Tensor) -> np.ndarray:
    """[1,3,H,W] or [3,H,W] float in [0,1] -> HxWx3 uint8 (clamped, rounded)."""
    if x.dim() == 4:
        assert x.shape[0] == 1, "to_uint8 expects a single image"
        x = x[0]
    return (x.detach().clamp(0, 1).mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy())


def save_rgb(x: torch.Tensor, path) -> None:
    """Save a [1,3,H,W]/[3,H,W] float tensor in [0,1] as a lossless 8-bit PNG."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(to_uint8(x)).save(path, format="PNG", compress_level=3)


def quantize(x: torch.Tensor) -> torch.Tensor:
    """Round to the 8-bit grid (what saving to PNG and reloading would do)."""
    return x.clamp(0, 1).mul(255.0).round().div(255.0)


def sha256_file(path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ----------------------------------------------------------------------------------------------
# Degradation / colour
# ----------------------------------------------------------------------------------------------
def crop_to_multiple(x: torch.Tensor, multiple: int = SCALE, max_size: int | None = None) -> torch.Tensor:
    """Centre-crop [B,3,H,W] so H and W are multiples of `multiple` and (optionally) <= max_size."""
    _, _, h, w = x.shape
    if max_size is not None:
        h, w = min(h, max_size), min(w, max_size)
    h, w = h - h % multiple, w - w % multiple
    top = (x.shape[2] - h) // 2
    left = (x.shape[3] - w) // 2
    return x[:, :, top:top + h, left:left + w]


def bicubic_down(x: torch.Tensor, scale: int = SCALE) -> torch.Tensor:
    """Antialiased bicubic downsampling (a=-0.5, MATLAB-imresize-like). H,W must be divisible by scale."""
    _, _, h, w = x.shape
    assert h % scale == 0 and w % scale == 0, f"size {h}x{w} not divisible by {scale}"
    return F.interpolate(x, size=(h // scale, w // scale), mode="bicubic", antialias=True, align_corners=False)


def bicubic_up(x: torch.Tensor, scale: int = SCALE) -> torch.Tensor:
    _, _, h, w = x.shape
    return F.interpolate(x, size=(h * scale, w * scale), mode="bicubic", align_corners=False).clamp(0, 1)


def make_lr(hr: torch.Tensor, scale: int = SCALE) -> torch.Tensor:
    """The canonical LR for a given HR: antialiased bicubic downsample, clamp, quantise to uint8 grid."""
    return quantize(bicubic_down(hr, scale))


def rgb_to_y(x: torch.Tensor) -> torch.Tensor:
    """[B,3,H,W] in [0,1] -> [B,1,H,W] BT.601 studio-swing luma scaled to [16/255, 235/255]."""
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return (16.0 + 65.481 * r + 128.553 * g + 24.966 * b) / 255.0


def shave(x: torch.Tensor, border: int) -> torch.Tensor:
    return x if border <= 0 else x[..., border:-border, border:-border]


def psnr_db(a: torch.Tensor, b: torch.Tensor, y_channel: bool = True, border: int = SCALE) -> float:
    """Reference PSNR (dB) for [1,3,H,W] tensors; Y channel + `border`-pixel shave by default (SR convention)."""
    if y_channel:
        a, b = rgb_to_y(a), rgb_to_y(b)
    a, b = shave(a, border), shave(b, border)
    mse = torch.mean((a.double() - b.double()) ** 2).item()
    return float("inf") if mse == 0 else float(10.0 * np.log10(1.0 / mse))
