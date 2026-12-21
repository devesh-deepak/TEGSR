"""human_rqi_prepare_gt.py -- assemble the ground-truth images for the RQI user-study data and write per-method statistics.

The RQI release (Datasets_SR_Evaluation.zip) contains the 7 SR outputs per content but NOT the GT images.  GT comes from the
public datasets (third-party HF mirrors, archives deleted after extraction; hashes in results/human_data_archives.csv):
    DIV2K   : DIV2K_valid_HR.zip            member  DIV2K_valid_HR/08xx.png                -> gt/DIV2K/08xx.png
    RealSR  : RealSR(V3).zip                member  {Canon,Nikon}/Test/4/<name>_HR.png      -> gt/RealSR/<name>.png      (100 images)
    DRealSR : Test_x4.zip                   member  Test_x4/test_HR/<name>_x4.png           -> gt/DRealSR/<name>.png     (93 images)
              The SR outputs of DRealSR are the exact centre crop (W/2 x H/2) of the x4 test HR (verified: PSNR_y 25-29 dB
              at zero offset, ~12 dB when the whole image is down-scaled instead) -> GT is centre-cropped to the SR size.

Usage:
    python -I human_rqi_prepare_gt.py extract <div2k|realsr|drealsr> <archive.zip>     (needs the archive; not kept on disk)
    python -I human_rqi_prepare_gt.py stats                                           (centre-crop DRealSR GT if still full size,
                                                                                       write results/human_rqi_method_stats.csv)
"""
import os
import pathlib
import re
import shutil
import sys
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

HUMAN = pathlib.Path(os.environ.get("SRQ_HUMAN_DIR", str(Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1])) / "workdir") + "/human"))
BASE = HUMAN / "rqi_data"
GT = BASE / "gt"
SR_ROOT = BASE / "extract" / "Datasets_SR"
OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "human_rqi_method_stats.csv"
METHODS = ["BSRGAN", "HAT", "PASD", "RealESRGAN", "SeeSR", "StableSR", "SwinIR"]
PATTERNS = {
    "div2k": (r"DIV2K_valid_HR/(0[89]\d\d)\.png", "DIV2K"),
    "realsr": (r"(?:Canon|Nikon)/Test/4/((?:Canon|Nikon)_\d{3})_HR\.png", "RealSR"),
    "drealsr": (r"Test_x4/test_HR/(.+)_x4\.png", "DRealSR"),
}


def extract(which, archive):
    pat, ds = PATTERNS[which]
    n = 0
    with zipfile.ZipFile(archive) as zf:
        for m in zf.namelist():
            mm = re.fullmatch(pat, m)
            if mm:
                tgt = GT / ds / f"{mm.group(1)}.png"
                tgt.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(m) as src, open(tgt, "wb") as dst:
                    shutil.copyfileobj(src, dst)
                n += 1
    print(which, "extracted", n)


def sr_path(ds, c, m):
    suffix = "_BSRGAN_BSRGAN.png" if (m == "BSRGAN" and ds != "DIV2K") else f"_{m}.png"   # naming quirk of the release
    return SR_ROOT / ds / f"{c}{suffix}"


def _y(a):
    a = a.astype(np.float64) / 255.0
    return 16 / 255 + (65.481 * a[..., 0] + 128.553 * a[..., 1] + 24.966 * a[..., 2]) / 255


def _lapvar(g):
    l = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return l.var()


def _job(args):
    ds, c = args
    gtp = GT / ds / f"{c}.png"
    gt = Image.open(gtp).convert("RGB")
    s0 = Image.open(sr_path(ds, c, "SeeSR")).size
    cropped = False
    if gt.size != s0:
        W, H = gt.size
        w, h = s0
        if ds == "DRealSR" and (W, H) == (2 * w, 2 * h):
            l, t = (W - w) // 2, (H - h) // 2
            gt = gt.crop((l, t, l + w, t + h))
            tmp = gtp.with_suffix(".tmp.png")
            gt.save(tmp, format="PNG", compress_level=3)
            os.replace(tmp, gtp)
            cropped = True
        else:
            return [dict(ds=ds, content=c, method="?", err=f"size mismatch GT {gt.size} SR {s0}")]
    G = np.asarray(gt)
    h, w = G.shape[:2]
    ch, cw = min(h, 1024), min(w, 1024)
    t, l = (h - ch) // 2, (w - cw) // 2
    Gy = _y(G[t:t + ch, l:l + cw])
    gl = _lapvar(Gy)
    out = []
    for m in METHODS:
        S = np.asarray(Image.open(sr_path(ds, c, m)).convert("RGB"))
        Sy = _y(S[t:t + ch, l:l + cw])
        out.append(dict(ds=ds, content=c, method=m, psnr_y_centre1024=10 * np.log10(1 / np.mean((Sy - Gy) ** 2)),
                        lap_ratio_vs_gt=_lapvar(Sy) / gl, cropped_now=cropped, err=""))
    return out


def stats():
    jobs = [(ds, p.stem) for ds in ("DIV2K", "RealSR", "DRealSR") for p in sorted((GT / ds).glob("*.png")) if not p.name.endswith(".tmp.png")]
    with Pool(8) as pool:
        res = pool.map(_job, jobs, chunksize=2)
    df = pd.DataFrame([r for rs in res for r in rs])
    OUT.parent.mkdir(exist_ok=True)
    df.to_csv(OUT, index=False, float_format="%.4f")
    ok = df[df.err == ""]
    print("errors:", int((df.err != "").sum()))
    print(ok.groupby(["ds", "method"]).agg(psnr_y=("psnr_y_centre1024", "median"), lap_ratio=("lap_ratio_vs_gt", "median")).unstack(0).round(2).to_string())
    print("NOTE: DIV2K PSNR is not meaningful (outputs are shifted w.r.t. GT, see human_rqi_align.py)")


if __name__ == "__main__":
    if len(sys.argv) >= 4 and sys.argv[1] == "extract":
        extract(sys.argv[2], sys.argv[3])
    elif sys.argv[1:] == ["stats"]:
        stats()
    else:
        print(__doc__)
