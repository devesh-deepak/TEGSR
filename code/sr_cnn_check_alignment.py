"""sr_cnn_check_alignment.py -- detect sub-pixel/pixel misalignment of SR outputs vs HR (SR-CNN agent).

For each model and each of the first N images of Set5/Set14/BSD100 (core), the Y-channel PSNR (8-px interior) is evaluated for
integer shifts (dy,dx) in [-2,2]^2 of the SR image against the HR image.  A correctly aligned model peaks at (0,0).
Prints, per model, the fraction of images whose argmax shift is (0,0) and the mean PSNR gain of the best shift over (0,0).

    python -I sr_cnn_check_alignment.py [--models ...] [--n 10] [--out-csv F]
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import csv
from pathlib import Path

import numpy as np
import torch

import srq_common as C


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["bicubic", "rrdb_psnr", "edsr", "swinir_cls", "hat_l", "swin2sr_cls", "esrgan",
                                                    "realesrgan", "swinir_gan", "bsrgan", "realesrnet", "bsrnet"])
    ap.add_argument("--datasets", nargs="+", default=["set5", "set14", "bsd100", "urban100", "div2k_val"])
    ap.add_argument("--n", type=int, default=8, help="images per dataset")
    ap.add_argument("--out-csv", default=str(C.RESULTS / "sr_cnn_alignment_check.csv"))
    a = ap.parse_args()
    R, B = 2, 8
    rows = []
    for m in a.models:
        stats = []
        for ds in a.datasets:
            for hp in C.list_images(C.DATA / ds / "HR")[: a.n]:
                sp = C.SRDIR / m / ds / hp.name
                if not sp.exists():
                    continue
                hr = C.rgb_to_y(C.load_rgb(hp)).double()
                sr = C.rgb_to_y(C.load_rgb(sp)).double()
                best, p0 = None, None
                for dy in range(-R, R + 1):
                    for dx in range(-R, R + 1):
                        s = torch.roll(sr, shifts=(dy, dx), dims=(2, 3))
                        mse = torch.mean((C.shave(s, B) - C.shave(hr, B)) ** 2).item()
                        p = 10 * np.log10(1 / mse)
                        if (dy, dx) == (0, 0):
                            p0 = p
                        if best is None or p > best[0]:
                            best = (p, dy, dx)
                stats.append((ds, hp.stem, best[1], best[2], best[0] - p0))
        n0 = sum(1 for s in stats if s[2] == 0 and s[3] == 0)
        gain = float(np.mean([s[4] for s in stats])) if stats else float("nan")
        rows.append(dict(model=m, n_images=len(stats), n_best_shift_is_zero=n0, mean_gain_db_of_best_shift=gain))
        print(f"{m:12s} images={len(stats):3d} best-shift==(0,0) in {n0:3d}  mean PSNR gain of best shift = {gain:.4f} dB", flush=True)
    Path(a.out_csv).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main()
