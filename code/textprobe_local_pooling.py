#!/usr/bin/env python
"""textprobe_local_pooling.py -- is the blindness of LPIPS to the one-glyph edit a *spatial pooling* effect?  (H3 diagnostic)

The semantic edit changes a few hundred pixels; the equal-MSE benign corruptions (blur / noise / shift / JPEG) touch every pixel a
little.  LPIPS averages its per-location feature distance over the whole image, which dilutes a local error.  Here the spatial LPIPS map
(AlexNet, v0.1, `lpips` package with spatial=True; same weights as pyiqa's `lpips`) of every variant against the GT is pooled in
different ways and the same statistic as in textprobe_edit_analysis.py is computed:

    frac_sem_better_or_equal = P( pool(LPIPS(sem, GT)) <= pool(LPIPS(variant, GT)) )     (small = sees the edit; 0.5 = blind)

Poolings: `mean` (the usual LPIPS), `max_patch32` / `max_patch16` (largest mean over 32x32 / 16x16 windows, stride 4), `top1pct`
(mean of the largest 1 % of the map) -- all of them *location-free* -- and `text_box_mean`, an ORACLE diagnostic that averages only
inside the (known) ink box of the text +- 4 px (not usable in practice; shows the ceiling when the pooling region is right).

Subset: OCR-verified pairs (keep_easy) with matched MSE per variant, as in the main analysis.  Output: results/textprobe_local_pooling.csv

  CUDA_VISIBLE_DEVICES=6 python -I textprobe_local_pooling.py
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import json

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from srq_common import DATA, RESULTS, load_rgb
import srq_metrics as M

EDITS = DATA / "textprobe_edits"
BENIGN = ["blur", "noise", "shift", "jpeg"]
TOL = {"blur": 0.02, "noise": 0.02, "shift": 0.02, "jpeg": 0.10}


def pools(dmap: torch.Tensor, box):
    """dmap [1,1,H,W] -> dict of scalar poolings."""
    out = {"mean": dmap.mean().item()}
    for k in (32, 16):
        out[f"max_patch{k}"] = F.avg_pool2d(dmap, kernel_size=k, stride=4).max().item()
    flat = dmap.flatten()
    out["top1pct"] = flat.topk(max(1, int(0.01 * flat.numel()))).values.mean().item()
    x0, y0, x1, y1 = box
    x0, y0, x1, y1 = max(0, x0 - 4), max(0, y0 - 4), min(dmap.shape[-1], x1 + 4), min(dmap.shape[-2], y1 + 4)
    out["text_box_mean"] = dmap[..., y0:y1, x0:x1].mean().item()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "textprobe_local_pooling.csv"))
    ap.add_argument("--per-image-out", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    M.setup_cache_overlay()
    import lpips
    net = lpips.LPIPS(net="alex", spatial=True, verbose=False).to(args.device).eval()
    pairs = pd.read_csv(EDITS / "pairs.csv", keep_default_na=False)
    pairs = pairs[(pairs.status == "ok") & (pairs.gt_rerender_identical == 1) & (pairs.keep_easyocr.astype(str).str.lower() == "true")]
    if args.limit:
        pairs = pairs.iloc[: args.limit]
    specs = {}
    for l in open(DATA / "textprobe" / "specs.jsonl"):
        d = json.loads(l)
        specs[d["id"]] = d["ink_bbox"]
    rows = []
    with torch.no_grad():
        for k, r in enumerate(pairs.itertuples()):
            gt = load_rgb(EDITS / "GT" / f"{r.id}.png", args.device)
            for v in ["sem"] + BENIGN:
                x = load_rgb(EDITS / v / f"{r.id}.png", args.device)
                d = net(x, gt, normalize=True)           # [1,1,H,W] spatial map
                rows.append(dict(id=r.id, variant=v, **pools(d, specs[r.id])))
            if (k + 1) % 100 == 0:
                print(f"  {k + 1}/{len(pairs)}", flush=True)
    per = pd.DataFrame(rows)
    if args.per_image_out:
        per.to_csv(args.per_image_out, index=False)
    rng = np.random.default_rng(20261210)
    P = per.set_index(["id", "variant"])
    res = []
    for pool in ["mean", "max_patch32", "max_patch16", "top1pct", "text_box_mean"]:
        ind_pooled = {}
        for v in BENIGN:
            ids = [r.id for r in pairs.itertuples() if abs(float(getattr(r, f"relerr_{v}"))) <= TOL[v]]
            bs = np.array([P.loc[(i, "sem"), pool] for i in ids])
            bv = np.array([P.loc[(i, v), pool] for i in ids])
            worse = (bs > bv + 1e-12).astype(float)
            boe = 1 - worse
            idx = rng.integers(0, len(boe), size=(args.boot, len(boe)))
            m = boe[idx].mean(axis=1)
            res.append(dict(metric="lpips_alex", pooling=pool, variant=v, n=len(ids), frac_sem_better_or_equal=boe.mean(),
                            ci_lo=np.percentile(m, 2.5), ci_hi=np.percentile(m, 97.5), SSI=1 - boe.mean()))
            ind_pooled[v] = dict(zip(ids, worse))
        all_ids = sorted(set().union(*[set(d) for d in ind_pooled.values()]))
        per_img = np.array([np.mean([d[i] for d in ind_pooled.values() if i in d]) for i in all_ids])
        boe = 1 - per_img
        idx = rng.integers(0, len(boe), size=(args.boot, len(boe)))
        m = boe[idx].mean(axis=1)
        res.append(dict(metric="lpips_alex", pooling=pool, variant="pooled", n=len(all_ids), frac_sem_better_or_equal=boe.mean(),
                        ci_lo=np.percentile(m, 2.5), ci_hi=np.percentile(m, 97.5), SSI=1 - boe.mean()))
    out = pd.DataFrame(res)
    out.to_csv(args.out, index=False)
    pd.set_option("display.width", 200)
    print(out[out.variant == "pooled"].round(3).to_string(index=False))
    print(out[out.variant != "pooled"].pivot(index="pooling", columns="variant", values="frac_sem_better_or_equal").round(3))


if __name__ == "__main__":
    main()
