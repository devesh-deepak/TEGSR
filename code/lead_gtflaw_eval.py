"""lead_gtflaw_eval.py -- ground-truth-bias experiment driver (lead-owned).

1. builds flawed references (gt_flaws.py) of the core images into $SCR/data_flaw/<dataset>/<flaw>/<id>.png
2. FR metrics of existing SR outputs against each flawed reference  -> results/gtflaw/fr__<model>__<flaw>__<ds>.csv
3. NR metrics of the flawed references themselves (reference reliability)    -> results/gtflaw/refnr__<flaw>__<ds>.csv

    CUDA_VISIBLE_DEVICES=7 $PY -I lead_gtflaw_eval.py
The SR models always saw the LR of the CLEAN HR; only the reference changes.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_sr as ES  # noqa: E402
import gt_flaws as GF  # noqa: E402
import srq_metrics as M  # noqa: E402
from srq_common import BENCHMARKS, DATA, RESULTS, SCR, SRDIR  # noqa: E402

FLAWS = ["jpeg70", "jpeg30", "noise4", "noise8", "blur0.6", "blur1.5", "mix"]
MODELS = ["bicubic", "edsr", "swinir_cls", "hat_l", "esrgan", "realesrgan", "swinir_gan", "ldm_sr", "sd_x4", "seesr"]
FR = "psnr_y,ssim_y,ms_ssim,lpips_alex,dists,topiq_fr"
NR = "niqe,brisque,musiq,maniqa,clipiqa,liqe,topiq_nr,arniqa,qualiclip"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(RESULTS / "gtflaw"))
    ap.add_argument("--flawroot", default=str(SCR / "data_flaw"))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--flaws", default=",".join(FLAWS))
    a = ap.parse_args(argv)
    out, froot = Path(a.out_dir), Path(a.flawroot)
    flaws, models = a.flaws.split(","), a.models.split(",")
    t0 = time.time()
    for ds in BENCHMARKS:                                   # 1. build the flawed references (CPU, quick)
        ids = set(ES.core_ids(ds))
        for f in flaws:
            dst = froot / ds / f
            if not dst.is_dir() or len(list(dst.glob("*.png"))) < len(ids):
                GF.build_flawed_references(DATA / ds / "HR", froot / ds, names=[f], ids=ids)
    print(f"[gtflaw] flawed references ready ({time.time() - t0:.0f}s)", flush=True)
    eng = M.MetricEngine(device="cuda")
    for f in flaws:                                          # 3. reference reliability
        for ds in BENCHMARKS:
            ES.evaluate_dir(froot / ds / f, None, None, metrics=NR, out=out / f"refnr__{f}__{ds}.csv", engine=eng,
                            ids=ES.core_ids(ds), quiet=True)
    print(f"[gtflaw] reference NR done ({time.time() - t0:.0f}s)", flush=True)
    for m in models:                                         # 2. FR against flawed references
        for f in flaws:
            for ds in BENCHMARKS:
                sr = SRDIR / m / ds
                if sr.is_dir():
                    ES.evaluate_dir(sr, froot / ds / f, None, metrics=FR, out=out / f"fr__{m}__{f}__{ds}.csv",
                                    engine=eng, ids=ES.core_ids(ds), quiet=True)
        print(f"[gtflaw] {m} done ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
