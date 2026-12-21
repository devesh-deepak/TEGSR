#!/usr/bin/env python
"""textprobe_dataset_stats.py -- composition statistics of the text probe (written to results/textprobe_dataset_stats.json).

  python -I textprobe_dataset_stats.py
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import json

import numpy as np
import pandas as pd

from srq_common import DATA, RESULTS


def main():
    d = DATA / "textprobe"
    lab = pd.read_csv(d / "labels.csv", dtype={"twin": str}, keep_default_na=False)
    meta = json.loads((d / "textprobe_meta.json").read_text())
    out = dict(
        n_images=len(lab), image_size=[256, 256], lr_size=[64, 64], master_seed=meta["master_seed"],
        dataset_sha256=meta["dataset_sha256"], versions=meta["versions"],
        category=lab.category.value_counts().to_dict(), bg_type=lab.bg_type.value_counts().to_dict(),
        has_natural_bg=int(lab.has_natural_bg.sum()), case=lab.case.value_counts().to_dict(),
        n_chars=lab.n_chars.value_counts().sort_index().to_dict(), split=lab.split.value_counts().to_dict(),
        n_fonts=int(lab.font.nunique()), n_font_families=int(len({meta["fonts"][f]["family"] for f in lab.font.unique()})),
        font_counts=lab.font.value_counts().to_dict(),
        font_licences={f: dict(family=v["family"], style=v["style"], licence=v["licence"], source=v["licence_source"],
                               sha256=v["sha256"], n_images=v["n_images"]) for f, v in meta["fonts"].items()},
        letter_h_lr=dict(zip(["min", "p10", "median", "p90", "max", "mean"],
                             [float(x) for x in (lab.letter_h_lr.min(), lab.letter_h_lr.quantile(.1), lab.letter_h_lr.median(),
                                                 lab.letter_h_lr.quantile(.9), lab.letter_h_lr.max(), lab.letter_h_lr.mean())])),
        letter_h_hr_mean=float(lab.letter_h_hr.mean()),
        noise_sigma_mean=float(lab.noise_sigma.mean()), blur_sigma_nonzero_frac=float((lab.blur_sigma > 0).mean()),
        unique_strings=int(lab.text.nunique()), n_with_twin=int((lab.twin != "").sum()),
        natural_sources=len(meta["natural_sources"]),
        natural_source_datasets=pd.Series([s.split("/")[0] for s in meta["natural_sources"]]).value_counts().to_dict(),
    )
    (RESULTS / "textprobe_dataset_stats.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k not in ("font_licences", "font_counts", "versions")}, indent=1))


if __name__ == "__main__":
    main()
