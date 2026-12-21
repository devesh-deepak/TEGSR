#!/usr/bin/env python
"""sr_diffusion_seedvar.py -- sampling variance of SR outputs / metrics from two independent seeds.

For every model M that has a second-seed run M_s2 (core subset): per image
  * Y-PSNR / LPIPS-Alex / DISTS vs HR for seed 1 and seed 2 (FR metrics), MUSIQ / CLIP-IQA (NR) for both seeds,
  * seed-to-seed agreement: Y-PSNR(SR_s1, SR_s2), LPIPS(SR_s1, SR_s2), RMS difference (8-bit units).
Summary per model: mean metric for each seed, mean paired difference (s2 - s1), SD of the paired per-image
difference, mean |difference|, and the seed-to-seed Y-PSNR.  Writes results/sr_diffusion_seedvar.csv (per
image) and sr_diffusion_seedvar_summary.csv.

    CUDA_VISIBLE_DEVICES=1 $PY -I sr_diffusion_seedvar.py --models sd_x4 ldm_sr osediff resshift seesr
"""
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import argparse
import csv

import numpy as np
import pandas as pd
import torch

from srq_common import DATA, SRDIR, RESULTS, list_images, load_rgb, psnr_db


def core_ids(dataset):
    ids = set()
    with open(DATA / "MANIFEST.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["dataset"] == dataset and r["core"].strip() in ("1", "True", "true"):
                ids.add(r["id"])
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--datasets", nargs="+", default=["set5", "set14", "bsd100", "urban100", "div2k_val"])
    ap.add_argument("--no-nr", action="store_true")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import pyiqa
    fr = {"lpips_alex": pyiqa.create_metric("lpips", device=dev), "dists": pyiqa.create_metric("dists", device=dev)}
    nr = {} if a.no_nr else {"musiq": pyiqa.create_metric("musiq", device=dev),
                             "clipiqa": pyiqa.create_metric("clipiqa", device=dev)}
    rows = []
    for m in a.models:
        for ds in a.datasets:
            core = core_ids(ds)
            for p in list_images(DATA / ds / "LR"):
                if p.stem not in core:
                    continue
                o1, o2 = SRDIR / m / ds / (p.stem + ".png"), SRDIR / (m + "_s2") / ds / (p.stem + ".png")
                if not (o1.exists() and o2.exists()):
                    continue
                hr = load_rgb(DATA / ds / "HR" / (p.stem + ".png"))
                s1, s2 = load_rgb(o1), load_rgb(o2)
                r = dict(model=m, dataset=ds, id=p.stem)
                for tag, s in (("s1", s1), ("s2", s2)):
                    r["psnr_y_" + tag] = psnr_db(s, hr)
                    with torch.no_grad():
                        for k, f in fr.items():
                            r["%s_%s" % (k, tag)] = float(f(s.to(dev), hr.to(dev)).item())
                        for k, f in nr.items():
                            r["%s_%s" % (k, tag)] = float(f(s.to(dev)).item())
                r["agree_psnr_y"] = psnr_db(s1, s2)
                with torch.no_grad():
                    r["agree_lpips"] = float(fr["lpips_alex"](s1.to(dev), s2.to(dev)).item())
                r["rms_diff_u8"] = float(((s1.double() - s2.double()) ** 2).mean().sqrt().item() * 255.0)
                rows.append(r)
    df = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(RESULTS / "sr_diffusion_seedvar.csv", index=False)
    metrics = ["psnr_y", "lpips_alex", "dists"] + list(nr)
    out = []
    for m, g in df.groupby("model"):
        row = dict(model=m, n=len(g), agree_psnr_y=g.agree_psnr_y.replace(np.inf, np.nan).mean(),
                   agree_lpips=g.agree_lpips.mean(), rms_diff_u8=g.rms_diff_u8.mean())
        for k in metrics:
            d = g[k + "_s2"] - g[k + "_s1"]
            row.update({k + "_s1": g[k + "_s1"].mean(), k + "_s2": g[k + "_s2"].mean(), k + "_diff_mean": d.mean(),
                        k + "_diff_sd": d.std(ddof=1), k + "_absdiff_mean": d.abs().mean()})
        out.append(row)
    sm = pd.DataFrame(out)
    sm.to_csv(RESULTS / "sr_diffusion_seedvar_summary.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(sm.round(4).T.to_string())


if __name__ == "__main__":
    main()
