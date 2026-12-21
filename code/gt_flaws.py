"""gt_flaws.py -- realistic reference-image flaws for the ground-truth-bias experiment (lead-owned).

DIV2K-like "GT" images are known to carry residual JPEG blocking, sensor noise and slight blur.  Starting from a
clean HR image we apply a *known* flaw to obtain a flawed reference, while the SR models keep receiving the LR
derived from the CLEAN HR.  Full-reference scores computed against the flawed reference can then be compared with
the clean-reference scores, isolating the effect of reference quality.

Flaws (strengths are on the 0-255 scale / pixel units at HR resolution):
    jpeg90 jpeg70 jpeg50 jpeg30      JPEG round trip (PIL, 4:2:0)
    noise2 noise4 noise8             i.i.d. Gaussian noise, sigma in 8-bit units
    blur0.6 blur1.0 blur1.5          isotropic Gaussian blur, sigma in px
    mix                              blur 0.8 -> noise 3 -> JPEG 60  (a "realistic mild GT" mixture)
All flaws are deterministic given (name, image id).
"""
from __future__ import annotations

import io
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srq_common import load_rgb, quantize, save_rgb, to_uint8, list_images  # noqa: E402

FLAWS = ["jpeg90", "jpeg70", "jpeg50", "jpeg30", "noise2", "noise4", "noise8", "blur0.6", "blur1.0", "blur1.5", "mix"]


def _seed(name: str, image_id: str) -> int:
    return zlib.crc32(f"{name}|{image_id}".encode()) % (2 ** 31)


def jpeg(x: torch.Tensor, quality: int) -> torch.Tensor:
    buf = io.BytesIO()
    Image.fromarray(to_uint8(x)).save(buf, format="JPEG", quality=int(quality), subsampling=2)  # 4:2:0
    buf.seek(0)
    y = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8).copy()
    return torch.from_numpy(y).permute(2, 0, 1).float().div(255.0)[None]


def gaussian_blur(x: torch.Tensor, sigma: float) -> torch.Tensor:
    r = max(1, int(np.ceil(3 * sigma)))
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    k = torch.exp(-(t ** 2) / (2 * sigma ** 2))
    k = k / k.sum()
    c = x.shape[1]
    kh = k.view(1, 1, 1, -1).repeat(c, 1, 1, 1)
    kv = k.view(1, 1, -1, 1).repeat(c, 1, 1, 1)
    y = F.pad(x, (r, r, 0, 0), mode="reflect")
    y = F.conv2d(y, kh, groups=c)
    y = F.pad(y, (0, 0, r, r), mode="reflect")
    return F.conv2d(y, kv, groups=c)


def gaussian_noise(x: torch.Tensor, sigma255: float, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    n = torch.randn(x.shape, generator=g, dtype=x.dtype) * (sigma255 / 255.0)
    return x + n


def apply_flaw(x: torch.Tensor, name: str, image_id: str) -> torch.Tensor:
    """x: [1,3,H,W] float in [0,1] (clean HR). Returns the flawed reference on the 8-bit grid."""
    s = _seed(name, image_id)
    if name.startswith("jpeg"):
        y = jpeg(x, int(name[4:]))
    elif name.startswith("noise"):
        y = gaussian_noise(x, float(name[5:]), s)
    elif name.startswith("blur"):
        y = gaussian_blur(x, float(name[4:]))
    elif name == "mix":
        y = gaussian_blur(x, 0.8)
        y = quantize(gaussian_noise(y, 3.0, s))
        y = jpeg(y, 60)
    else:
        raise ValueError(name)
    return quantize(y)


def build_flawed_references(hr_dir, out_root, names=FLAWS, ids=None) -> None:
    """Write out_root/<flaw>/<id>.png for every HR image (or only `ids`)."""
    hr_dir, out_root = Path(hr_dir), Path(out_root)
    for p in list_images(hr_dir):
        if ids is not None and p.stem not in ids:
            continue
        x = load_rgb(p)
        for n in names:
            dst = out_root / n / f"{p.stem}.png"
            if not dst.exists():
                save_rgb(apply_flaw(x, n, p.stem), dst)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--hr-dir", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--flaws", default=",".join(FLAWS))
    a = ap.parse_args()
    build_flawed_references(a.hr_dir, a.out_root, a.flaws.split(","))
