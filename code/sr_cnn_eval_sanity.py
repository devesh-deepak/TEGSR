"""sr_cnn_eval_sanity.py -- structural + PSNR/SSIM sanity checks of the SR outputs (owner: SR-CNN agent).

For every (model, dataset) it checks  #outputs == #HR (or reports how many exist),  size == 4 x LR,  and computes
per-image PSNR_Y / SSIM_Y (BT.601 luma, 4-px border shaved, 11x11 Gaussian window sigma=1.5, K=(0.01,0.03), data range 255)
against the stored HR crop, plus lr_cons_psnr (RGB PSNR of bicubic_down(SR) vs the LR input, no shave).

    python -I sr_cnn_eval_sanity.py [--models M ...] [--datasets D ...] [--out-prefix PREFIX]
writes  <prefix>_per_image.csv  and  <prefix>_summary.csv  (default prefix: results/sr_cnn_sanity).
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

import srq_common as C

DEFAULT_MODELS = ["bicubic", "rrdb_psnr", "edsr", "swinir_cls", "hat_l", "swin2sr_cls",
                  "esrgan", "realesrgan", "swinir_gan", "bsrgan"]


def _gauss_window(size: int = 11, sigma: float = 1.5) -> torch.Tensor:
    g = torch.arange(size, dtype=torch.float64) - (size - 1) / 2.0
    g = torch.exp(-(g ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


_WIN = _gauss_window()


def ssim_y(a: torch.Tensor, b: torch.Tensor, border: int = C.SCALE) -> float:
    """SSIM on the BT.601 Y channel (0..255 scale), `border`-px shave, valid 11x11 Gaussian windows (BasicSR/MATLAB-style)."""
    ya = C.shave(C.rgb_to_y(a).double() * 255.0, border)
    yb = C.shave(C.rgb_to_y(b).double() * 255.0, border)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    win = _WIN.to(ya.device)
    mu1, mu2 = F.conv2d(ya, win), F.conv2d(yb, win)
    s11 = F.conv2d(ya * ya, win) - mu1 ** 2
    s22 = F.conv2d(yb * yb, win) - mu2 ** 2
    s12 = F.conv2d(ya * yb, win) - mu1 * mu2
    m = ((2 * mu1 * mu2 + c1) * (2 * s12 + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (s11 + s22 + c2))
    return float(m.mean())


def lr_cons_psnr(sr: torch.Tensor, lr: torch.Tensor) -> float:
    """RGB PSNR (no shave) of bicubic_down(SR) vs the LR input."""
    d = C.bicubic_down(sr)
    mse = torch.mean((d.double() - lr.double()) ** 2).item()
    return float("inf") if mse == 0 else float(10 * np.log10(1.0 / mse))


def read_manifest() -> dict[tuple[str, str], int]:
    with open(C.DATA / "MANIFEST.csv", newline="") as f:
        return {(r["dataset"], r["id"]): int(r["core"]) for r in csv.DictReader(f)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None, help="default: every model dir that exists under $SCR/sr")
    ap.add_argument("--datasets", nargs="+", default=C.BENCHMARKS)
    ap.add_argument("--sr-root", default=str(C.SRDIR))
    ap.add_argument("--out-prefix", default=str(C.RESULTS / "sr_cnn_sanity"))
    ap.add_argument("--device", default="cpu", help="cuda makes the float64 SSIM ~100x faster on a loaded machine")
    a = ap.parse_args()
    torch.set_num_threads(8)
    dev = torch.device(a.device)
    sr_root = Path(a.sr_root)
    models = a.models or [m for m in DEFAULT_MODELS + ["realesrnet", "bsrnet"] if (sr_root / m).is_dir()]
    core = read_manifest()

    per_rows, sum_rows = [], []
    for m in models:
        for ds in a.datasets:
            hr_files = C.list_images(C.DATA / ds / "HR")
            lr_dir = C.DATA / ds / "LR"
            sr_dir = sr_root / m / ds
            have = {p.stem: p for p in C.list_images(sr_dir)} if sr_dir.is_dir() else {}
            vals = []
            n_bad_size = 0
            for hp in hr_files:
                if hp.stem not in have:
                    continue
                hr = C.load_rgb(hp, dev)
                lr = C.load_rgb(lr_dir / hp.name, dev)
                with Image.open(have[hp.stem]) as im:
                    sr_size, sr_mode = im.size, im.mode
                if sr_size != (hr.shape[-1], hr.shape[-2]) or sr_mode != "RGB":
                    n_bad_size += 1
                    continue
                sr = C.load_rgb(have[hp.stem], dev)
                p = C.psnr_db(sr, hr)
                s = ssim_y(sr, hr)
                lc = lr_cons_psnr(sr, lr)
                c = core.get((ds, hp.stem), 0)
                per_rows.append(dict(model=m, dataset=ds, id=hp.stem, core=c, psnr_y=p, ssim_y=s, lr_cons_psnr=lc))
                vals.append((c, p, s, lc))
            v = np.array(vals, dtype=np.float64) if vals else np.zeros((0, 4))
            for subset, mask in (("core", v[:, 0] == 1), ("all", np.ones(len(v), bool))):
                n = int(mask.sum())
                n_exp = int(sum(core.get((ds, p.stem), 0) for p in hr_files)) if subset == "core" else len(hr_files)
                fin = np.isfinite(v[mask, 1]) if n else np.array([], bool)
                sum_rows.append(dict(model=m, dataset=ds, subset=subset, n=n, n_expected=n_exp, n_bad_size=n_bad_size,
                                     psnr_y=float(np.mean(v[mask, 1][fin])) if n else float("nan"),
                                     ssim_y=float(np.mean(v[mask, 2])) if n else float("nan"),
                                     lr_cons_psnr=float(np.mean(v[mask, 3][np.isfinite(v[mask, 3])])) if n else float("nan")))
            print(f"{m:12s} {ds:10s} n={len(vals):3d}/{len(hr_files)}  bad_size={n_bad_size}  "
                  f"PSNR_Y(all)={np.mean(v[:, 1]) if len(v) else float('nan'):.3f}  SSIM_Y(all)={np.mean(v[:, 2]) if len(v) else float('nan'):.4f}",
                  flush=True)

    out = Path(a.out_prefix)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}_per_image.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "id", "core", "psnr_y", "ssim_y", "lr_cons_psnr"])
        w.writeheader()
        w.writerows(per_rows)
    with open(f"{out}_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "subset", "n", "n_expected", "n_bad_size", "psnr_y", "ssim_y", "lr_cons_psnr"])
        w.writeheader()
        w.writerows(sum_rows)
    print("wrote", f"{out}_per_image.csv", f"{out}_summary.csv")


if __name__ == "__main__":
    main()
