#!/usr/bin/env python
"""textprobe_calibrate.py -- letter-height calibration of the text probe.

Generates a calibration grid (textprobe_gen.py --calib: 11 LR letter heights between 3.5 and 10 px, 40 images per
height, same vocabulary / fonts / backgrounds as the probe), runs the OCR engines (EasyOCR, TrOCR, RapidOCR) on the HR images and on
bicubic_up(LR), bins by the *realised* LR letter height and writes results/textprobe_calibration.csv.

The final probe samples the LR letter height uniformly in [4.0, 7.5] px: that is where bicubic-upsampled LR gives a
substantial but not total OCR error rate (see docs/halluc_probe_report.md).

  CUDA_VISIBLE_DEVICES=6 python -I textprobe_calibrate.py
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from srq_common import RESULTS, WORK
import ocr_eval as O

BINS = [0, 4.25, 4.75, 5.25, 5.75, 6.25, 6.75, 7.5, 8.5, 9.5, 11]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(WORK / "halluc" / "calib"))
    ap.add_argument("--per", type=int, default=40)
    ap.add_argument("--out", default=str(RESULTS / "textprobe_calibration.csv"))
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    d = Path(args.dir)
    if not (d / "labels.csv").exists():
        subprocess.run([sys.executable, "-I", str(Path(__file__).with_name("textprobe_gen.py")), "--calib",
                        "--calib-per", str(args.per), "--out", str(d)], check=True)
    labels = pd.read_csv(d / "labels.csv", dtype={"twin": str}, keep_default_na=False)
    engines = O.make_engines(["easyocr", "rapidocr", "trocr"], args.device, "detect")
    frames = [O.evaluate(engines, labels, "HR", d / "HR", None), O.evaluate(engines, labels, "bicubic", None, d / "LR")]
    df = pd.concat(frames).merge(labels[["id", "letter_h_lr", "category"]], on="id")
    df["lh_bin"] = pd.cut(df.letter_h_lr, BINS).astype(str)
    g = df.groupby(["engine", "model", "lh_bin"], observed=True).agg(
        n=("id", "count"), lh_mean=("letter_h_lr", "mean"), cer_ci=("cer_ci", "mean"), exact_ci=("exact_ci", "mean"),
        cer_cs=("cer_cs", "mean"), exact_cs=("exact_cs", "mean")).reset_index().rename(columns={"model": "view"})
    g["bin_lo"] = g.lh_bin.str.extract(r"\((.*),")[0].astype(float)
    g = g.sort_values(["engine", "view", "bin_lo"]).drop(columns="bin_lo")
    g.to_csv(args.out, index=False)
    tot = df.groupby(["engine", "model"]).agg(n=("id", "count"), cer_ci=("cer_ci", "mean"), exact_ci=("exact_ci", "mean")).reset_index()
    print(g.round(3).to_string(index=False))
    print(tot.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
