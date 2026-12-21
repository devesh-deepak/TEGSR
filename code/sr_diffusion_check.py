#!/usr/bin/env python
"""sr_diffusion_check.py -- sanity check of the diffusion-SR outputs written by run_sr_diffusion.py.

For every (model, dataset): number of outputs vs. number of LR inputs, exact-4x size / RGB / uint8 check, and on
the images present: Y-PSNR (BT.601, 4-px border shaved) and LPIPS-Alex (pyiqa `lpips`) against the HR image,
LR-consistency PSNR (bicubic_down(SR) vs LR, RGB, no shave).  Bicubic up-sampling of the LR is evaluated as the
reference row.  This is a sanity check only; the full metric panel is computed by the metric agents.

    CUDA_VISIBLE_DEVICES=1 $PY -I sr_diffusion_check.py --models ldm_sr sd_x4 seesr osediff resshift --subset core
"""
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import argparse
import csv
import json

import numpy as np
import torch
from PIL import Image

from srq_common import (DATA, SRDIR, RESULTS, SCALE, bicubic_down, bicubic_up, list_images, load_rgb, psnr_db,
                        rgb_to_y)


def appearance_stats(sr, hr):
    """Cheap appearance diagnostics of an SR output relative to its HR image (both [1,3,H,W] in [0,1]):
    colour_shift = mean_c |mean_c(SR) - mean_c(HR)| in 8-bit units; sat_shift = mean HSV saturation (SR) - (HR);
    lap_ratio = std(Laplacian of Y) of SR / of HR (>1: more high-frequency energy than the ground truth)."""
    cs = (sr.mean(dim=(2, 3)) - hr.mean(dim=(2, 3))).abs().mean().item() * 255.0

    def sat(x):
        mx, mn = x.max(dim=1).values, x.min(dim=1).values
        return ((mx - mn) / mx.clamp_min(1e-6)).mean().item()

    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
    lap = lambda x: torch.nn.functional.conv2d(rgb_to_y(x), k.to(x.device)).std().item()
    return cs, sat(sr) - sat(hr), lap(sr) / max(lap(hr), 1e-9)


def core_ids(dataset):
    ids = set()
    with open(DATA / "MANIFEST.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == dataset and r["core"].strip() in ("1", "True", "true"):
                ids.add(r["id"])
    return ids or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=["set5", "set14", "bsd100", "urban100", "div2k_val"])
    ap.add_argument("--subset", choices=["core", "all"], default="core")
    ap.add_argument("--out", default=str(RESULTS / "sr_diffusion_sanity.csv"))
    ap.add_argument("--no-lpips", action="store_true")
    a = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    lp = None
    if not a.no_lpips:
        import pyiqa
        lp = pyiqa.create_metric("lpips", device=dev)  # LPIPS-Alex, lower is better
    rows, status = [], []
    for model in ["bicubic_ref"] + a.models:
        for ds in a.datasets:
            lr_dir = DATA / ds / "LR"
            files = list_images(lr_dir)
            if a.subset == "core":
                c = core_ids(ds)
                files = [p for p in files if c is None or p.stem in c]
            found = bad = 0
            for p in files:
                lr = load_rgb(p)
                hr = load_rgb(DATA / ds / "HR" / (p.stem + ".png"))
                if model == "bicubic_ref":
                    sr = bicubic_up(lr)
                else:
                    op = SRDIR / model / ds / (p.stem + ".png")
                    if not op.exists():
                        continue
                    im = Image.open(op)
                    ok = im.mode == "RGB" and im.size == (lr.shape[3] * SCALE, lr.shape[2] * SCALE)
                    if not ok:
                        bad += 1
                        continue
                    sr = load_rgb(op)
                found += 1
                cs, ss, lr_ = appearance_stats(sr, hr)
                r = dict(model=model, dataset=ds, id=p.stem, psnr_y=psnr_db(sr, hr),
                         lr_cons_psnr=psnr_db(bicubic_down(sr), lr, y_channel=False, border=0),
                         colour_shift=cs, sat_shift=ss, lap_ratio=lr_)
                if lp is not None:
                    with torch.no_grad():
                        r["lpips_alex"] = float(lp(sr.to(dev), hr.to(dev)).item())
                rows.append(r)
            status.append(dict(model=model, dataset=ds, expected=len(files), found=found, bad_size_or_mode=bad))
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    keys = ["model", "dataset", "id", "psnr_y", "lpips_alex", "lr_cons_psnr", "colour_shift", "sat_shift", "lap_ratio"]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
    print("== completeness (subset=%s)" % a.subset)
    for s in status:
        print("  %-12s %-10s %3d/%3d  bad=%d" % (s["model"], s["dataset"], s["found"], s["expected"], s["bad_size_or_mode"]))
    import pandas as pd
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200)
    cols = ["psnr_y", "lpips_alex", "lr_cons_psnr", "colour_shift", "sat_shift", "lap_ratio"]
    cols = [c for c in cols if c in df.columns]
    print("== mean over images, per model x dataset")
    print(df.groupby(["model", "dataset"])[cols].mean().round(3).to_string())
    print("== mean over all images (image-weighted), per model")
    print(df.groupby("model")[cols].mean().round(3).assign(n=df.groupby("model").size()).to_string())
    json.dump(status, open(str(pathlib.Path(a.out).with_suffix(".status.json")), "w"), indent=1)


if __name__ == "__main__":
    main()
