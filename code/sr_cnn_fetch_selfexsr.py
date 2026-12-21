"""sr_cnn_fetch_selfexsr.py -- fetch the x4 HR/LR files of the upstream benchmark distribution jbhuang0604/SelfExSR (SR-CNN agent).

Used only for the independent provenance / protocol cross-checks (sr_cnn_crosscheck_hr.py, sr_cnn_diag_standard.py); nothing
produced from these files enters $SCR/data.   Files: data/<Set5|Set14|BSD100|Urban100>/image_SRF_4/img_XXX_SRF_4_{HR,LR}.png
(HR = mod-4 cropped original, LR = MATLAB-bicubic).

    python -I sr_cnn_fetch_selfexsr.py --dest $SCR/work/sr_cnn/xcheck/selfexsr
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import time
import urllib.request
from pathlib import Path

BASE = "https://raw.githubusercontent.com/jbhuang0604/SelfExSR/master/data"
COUNTS = {"Set5": 5, "Set14": 14, "BSD100": 100, "Urban100": 100}


def get(job):
    url, dst = job
    if dst.exists() and dst.stat().st_size > 0:
        return 0
    err = None
    for _ in range(6):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "sr-research-client"}), timeout=60) as r:
                data = r.read()
            tmp = dst.with_name(dst.name + ".part")
            tmp.write_bytes(data)
            os.replace(tmp, dst)
            return 1
        except Exception as e:                       # transient GitHub hiccups
            err = e
            time.sleep(3)
    print("FAIL", url, err)
    return -1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", required=True)
    ap.add_argument("--threads", type=int, default=8)
    a = ap.parse_args()
    dest = Path(a.dest)
    jobs = []
    for ds, n in COUNTS.items():
        (dest / ds).mkdir(parents=True, exist_ok=True)
        for i in range(1, n + 1):
            for kind in ("HR", "LR"):
                fn = f"img_{i:03d}_SRF_4_{kind}.png"
                jobs.append((f"{BASE}/{ds}/image_SRF_4/{fn}", dest / ds / fn))
    with cf.ThreadPoolExecutor(a.threads) as ex:
        res = list(ex.map(get, jobs))
    print(f"downloaded {sum(r == 1 for r in res)}, already present {sum(r == 0 for r in res)}, failed {sum(r < 0 for r in res)} of {len(jobs)}")


if __name__ == "__main__":
    main()
