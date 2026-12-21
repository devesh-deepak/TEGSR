"""sr_cnn_crosscheck_hr.py -- independent provenance check of the benchmark HR images (SR-CNN agent).

Compares every HR image obtained from the HF `eugenesiow/*` mirrors (the source of $SCR/data) with the HR images of the
upstream benchmark distribution jbhuang0604/SelfExSR (data/<ds>/image_SRF_4/img_XXX_SRF_4_HR.png, mod-4 cropped), which the
caller has downloaded to a scratch directory.  A pair "matches" when the SelfExSR image is an exact pixel-for-pixel crop
(offset 0..3 px at the top/left) of the HF image.

    python -I sr_cnn_crosscheck_hr.py --selfexsr-dir DIR --work-dir $SCR/work/sr_cnn [--out-csv F]
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import csv
from pathlib import Path

import numpy as np
from PIL import Image

DS = {"Set5": ("set5", "ex_set5/Set5_HR"), "Set14": ("set14", "ex_set14/Set14_HR"),
      "BSD100": ("bsd100", "ex_bsd100/BSD100_HR"), "Urban100": ("urban100", "ex_urban100/Urban100_HR")}


def load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfexsr-dir", required=True)
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out-csv", default=None)
    a = ap.parse_args()
    root, work = Path(a.selfexsr_dir), Path(a.work_dir)
    rows = []
    for name, (_, rel) in DS.items():
        src = {p.stem: load(p) for p in sorted((work / rel).glob("*.png"))}
        ups = sorted((root / name).glob("img_*_SRF_4_HR.png"))
        n_match, unmatched = 0, []
        used = set()
        for up in ups:
            u = load(up)
            h, w = u.shape[:2]
            hit = None
            for stem, s in src.items():
                if stem in used or not (0 <= s.shape[0] - h < 4 and 0 <= s.shape[1] - w < 4):
                    continue
                for oy in range(s.shape[0] - h + 1):
                    for ox in range(s.shape[1] - w + 1):
                        if np.array_equal(s[oy:oy + h, ox:ox + w], u):
                            hit = (stem, oy, ox)
                            break
                    if hit:
                        break
                if hit:
                    break
            if hit:
                n_match += 1
                used.add(hit[0])
            else:
                unmatched.append(up.name)
        rows.append(dict(dataset=name, selfexsr_images=len(ups), hf_images=len(src), exact_crop_matches=n_match,
                         unmatched="|".join(unmatched[:10])))
        print(rows[-1], flush=True)
    if a.out_csv:
        with open(a.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
