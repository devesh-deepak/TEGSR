#!/usr/bin/env python
"""sr_diffusion_repro_timing.py -- (1) re-run check and (2) clean timing of the diffusion SR runner.

Builds a small LR folder (3 Set14 + 10 Urban100 images, symlinks), runs every model through run_sr_diffusion.py again
(ad-hoc output folder, same per-image seeds), then
  * compares the re-run with the production outputs (max / mean abs pixel difference, bit-identical?, PSNR between the
    two runs)  -> results/sr_diffusion_repro.csv      (are seeds + code deterministic on this GPU?)
  * reports the median seconds per 128x128-LR image of the re-run (first image of each model dropped as warm-up)
    -> results/sr_diffusion_timing.json  (run it while none of the agent's other jobs is on the GPU)
    $PY -I -B sr_diffusion_repro_timing.py [--models ldm_sr sd_x4 seesr osediff resshift]
"""
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import argparse
import json
import os
import statistics as st
import subprocess

import numpy as np
from PIL import Image

from srq_common import DATA, SRDIR, RESULTS, WORK

HERE = pathlib.Path(__file__).resolve().parent
PY = os.environ.get("PY", sys.executable)
WD = WORK / "sr_diffusion"
SET14 = ["baboon", "barbara", "ppt3"]
URBAN = ["img_%03d" % i for i in range(1, 11)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["resshift", "ldm_sr", "sd_x4", "osediff", "seesr"])
    a = ap.parse_args()
    base = WD / "repro"
    lr_dir = base / "mix" / "LR"
    lr_dir.mkdir(parents=True, exist_ok=True)
    origin = {}
    for ds, ids in (("set14", SET14), ("urban100", URBAN)):
        for i in ids:
            dst = lr_dir / (i + ".png")
            if dst.exists() or dst.is_symlink():
                dst.unlink()
            os.symlink(DATA / ds / "LR" / (i + ".png"), dst)
            origin[i] = ds
    rows, timing = [], {}
    env = dict(os.environ, OMP_NUM_THREADS="8", MKL_NUM_THREADS="8")
    for m in a.models:
        out_dir = base / m / "mix"
        log = WD / "logs" / ("%s__mix__adhoc.jsonl" % m)
        if log.exists():
            log.unlink()
        for f in out_dir.glob("*.png") if out_dir.exists() else []:
            f.unlink()
        cmd = [PY, "-I", "-B", str(HERE / "run_sr_diffusion.py"), "--model", m, "--lr-dir", str(lr_dir), "--out-dir", str(out_dir), "--threads", "8"]
        print("[repro] running", m, flush=True)
        r = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        if r.returncode != 0:
            print(r.stdout[-2000:])
            continue
        recs = [json.loads(l) for l in open(log)]
        secs = [x["sec"] for x in recs if x["lr_hw"] == [128, 128]]
        secs = secs[1:]  # drop warm-up (cudnn autotune / first kernels)
        timing[m] = dict(median_s=round(st.median(secs), 3), mean_s=round(st.mean(secs), 3), n=len(secs),
                         note="128x128 LR -> 512x512; first image dropped; GPU shared with other users' jobs")
        for i, ds in origin.items():
            a_ = np.asarray(Image.open(out_dir / (i + ".png")).convert("RGB"), dtype=np.int16)
            b_ = np.asarray(Image.open(SRDIR / m / ds / (i + ".png")).convert("RGB"), dtype=np.int16)
            d = np.abs(a_ - b_)
            mse = float(((a_ - b_) ** 2).mean())
            rows.append(dict(model=m, dataset=ds, id=i, bit_identical=bool((d == 0).all()), max_abs_diff=int(d.max()),
                             mean_abs_diff=float(d.mean()), psnr_between_runs=(float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))))
    import pandas as pd
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "sr_diffusion_repro.csv", index=False)
    json.dump(timing, open(RESULTS / "sr_diffusion_timing.json", "w"), indent=1)
    print(df.groupby("model").agg(n=("id", "size"), identical=("bit_identical", "sum"), max_abs=("max_abs_diff", "max"),
                                  mean_abs=("mean_abs_diff", "mean"), min_psnr=("psnr_between_runs", "min")).to_string())
    print(json.dumps(timing, indent=1))


if __name__ == "__main__":
    main()
