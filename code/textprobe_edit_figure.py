#!/usr/bin/env python
"""textprobe_edit_figure.py -- figures/textprobe_edit_response.{png,pdf}

Forest plot of results/textprobe_edit_metric_response.csv: for every metric, the fraction of edit pairs for which the metric
rates the one-glyph semantic edit at least as good as a benign corruption of EQUAL MSE (pooled over blur / noise / shift / JPEG).
0 = the metric always rates the wrong text worse (perfect semantic sensitivity), 0.5 = blind (chance), >0.5 = prefers the wrong text.
Filled markers = held-out `test` split, hollow = `dev` split (OCR-verified pairs, keep_easy); whiskers = bootstrap 95 % CI over images.
The reference-conditioned VLM judge of the VLM agent (results/vlm_iqa_judge_textprobe_summary.json) is shown as an external row.

  python -I textprobe_edit_figure.py
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from srq_common import FIGS, RESULTS

INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
KIND_COL = {"FR": "#257de0", "NR": "#f47230", "EXTRA": "#00b894", "CONTROL": "#8c8c8c"}       # categorical slots 1-3 (validated all-pairs set)
KIND_NAME = {"FR": "full-reference (pixel / perceptual)", "EXTRA": "reference embedding / LR consistency", "NR": "no-reference", "CONTROL": "RGB MSE (matching control, blind by design)"}
KIND_ORDER = {"FR": 0, "EXTRA": 1, "NR": 2, "CONTROL": 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(RESULTS / "textprobe_edit_metric_response.csv"))
    ap.add_argument("--out", default=str(FIGS / "textprobe_edit_response"))
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42})
    d = pd.read_csv(args.csv)
    d = d[d.variant == "pooled"]
    allr = d[d.subset == "keep_easy"]
    tst = d[d.subset == "keep_easy|split=test"].set_index("metric")
    dev = d[d.subset == "keep_easy|split=dev"].set_index("metric")
    allr = allr.set_index("metric")
    metrics = sorted(allr.index, key=lambda m: (KIND_ORDER[allr.loc[m, "kind"]], allr.loc[m, "frac_sem_better_or_equal"]))
    n = len(metrics)
    vlm = None
    pj = RESULTS / "vlm_iqa_judge_textprobe_summary.json"
    if pj.exists():
        vlm = 1.0 - json.loads(pj.read_text())["auroc_sem_vs_all_benign"]

    n_rows = n + (2 if vlm is not None else 0) + 3
    fig, ax = plt.subplots(figsize=(4.6, 0.185 * n_rows + 1.25), dpi=300)
    ypos = {}
    y = 0.0
    last = None
    for m in metrics:
        k = allr.loc[m, "kind"]
        if last is not None and k != last:
            y += 0.55
        ypos[m] = y
        y += 1.0
        last = k
    for m in metrics:
        k = allr.loc[m, "kind"]
        c = KIND_COL[k]
        for tab, off, filled in ((tst, -0.17, True), (dev, 0.17, False)):
            if m in tab.index:
                r = tab.loc[m]
                yy = ypos[m] + off
                ax.plot([r.ci_lo, r.ci_hi], [yy, yy], color=c, lw=1.0, solid_capstyle="round", zorder=2)
                ax.plot([r.frac_sem_better_or_equal], [yy], marker="o", ms=3.6, mfc=c if filled else "white", mec=c, mew=0.9, zorder=3)
    if vlm is not None:
        yv = y + 0.9
        ax.plot([vlm], [yv], marker="D", ms=4.2, mfc=INK, mec=INK, zorder=3)
        ypos["VLM judge (reference-conditioned)"] = yv
    ax.axvline(0.5, color=INK2, lw=0.6, ls=(0, (3, 2)), zorder=1)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(max(ypos.values()) + 0.9, -0.9)
    ax.set_yticks(list(ypos.values()))
    ax.set_yticklabels([k + ("*" if k == "psnr_y" else "") for k in ypos.keys()], fontsize=6.4, color=INK)
    ax.set_xlabel("P(wrong-text edit rated at least as good as\nthe equal-MSE benign corruption)", fontsize=6.2, color=INK2, labelpad=3, linespacing=1.2)
    ax.grid(axis="x", color=GRID, lw=0.5, zorder=0)
    ax.tick_params(axis="x", labelsize=6.4, colors=INK2, length=2)
    ax.tick_params(axis="y", length=0)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(INK2)
    for xx, ha, txt in ((0.0, "left", "sees the edit"), (0.5, "center", "blind (chance)"), (1.0, "right", "prefers the wrong text")):
        ax.text(xx, 1.0, txt, transform=ax.get_xaxis_transform(), ha=ha, va="bottom", fontsize=6.0, color=INK2)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", mfc=KIND_COL[k], mec=KIND_COL[k], ms=4, label=KIND_NAME[k]) for k in ("FR", "EXTRA", "NR", "CONTROL")]
    h += [Line2D([], [], marker="o", ls="", mfc=INK2, mec=INK2, ms=4, label="test split (filled)"),
          Line2D([], [], marker="o", ls="", mfc="white", mec=INK2, ms=4, label="dev split (hollow)")]
    if vlm is not None:
        h.append(Line2D([], [], marker="D", ls="", mfc=INK, mec=INK, ms=4, label="1 - AUROC of the VLM judge (VLM agent)"))
    fig.tight_layout(rect=(0, 0.115, 1, 0.985))
    fig.legend(handles=h, loc="lower center", bbox_to_anchor=(0.5, 0.013), ncol=2, fontsize=5.8, frameon=False, handletextpad=0.3,
               columnspacing=1.2)
    fig.text(0.01, 0.004, "* Y-channel PSNR is not the quantity the corruptions were matched on (RGB MSE).", fontsize=5.2, color=INK2, va="bottom")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".png", dpi=300)
    fig.savefig(str(out) + ".pdf")
    print("saved", str(out) + ".png", f"({n} metrics)")


if __name__ == "__main__":
    main()
