#!/usr/bin/env python
"""textprobe_figure.py -- figures/textprobe_examples.{png,pdf}: probe examples (GT, LR, bicubic, SR outputs) and edit pairs.

Panel A (rows = probe images; the OCR band, rows 88..168 of the 256x256 canvas, i.e. exactly the crop the OCR engines see):
    HR (GT) | LR (x4 nearest neighbour) | bicubic | up to three SR models.
Panel B (rows = edit pairs): GT | semantic edit | blur | noise | shift/warp | JPEG; every benign variant has the same MSE to GT as
    the semantic edit.
Caption under every panel = EasyOCR read-out of that panel; a green check / red cross (shape + colour, never colour alone) says
whether it equals the expected text (case-insensitive): the ground truth, or for the semantic edit the *edited* text.
Examples are chosen deterministically from the OCR tables to illustrate the phenomenon, not to estimate it (rates are in
results/textprobe_ocr_summary.csv and results/textprobe_edit_metric_response.csv).

  python -I textprobe_figure.py [--models edsr,realesrgan,osediff]
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image

from srq_common import DATA, FIGS, RESULTS, SRDIR, bicubic_up, load_rgb, to_uint8

BAND = (88, 168)
INK, INK2, FRAME = "#191919", "#666666", "#bdbdbd"          # text ink, secondary ink, panel frame (reference palette neutrals)
GOOD, BAD = "#0a8a1f", "#dc3c3d"                            # status green (darkened for text size) / critical red, always with a symbol
PRETTY = {"hr": "HR (ground truth)", "lr": "LR (4x nearest)", "bicubic": "bicubic", "edsr": "EDSR", "realesrgan": "Real-ESRGAN",
          "osediff": "OSEDiff", "resshift": "ResShift", "sd_x4": "SD x4 upscaler", "seesr": "SeeSR", "esrgan": "ESRGAN",
          "swinir_gan": "SwinIR-GAN", "bsrgan": "BSRGAN", "hat_l": "HAT-L", "ldm_sr": "LDM-SR"}


def crop_band(arr: np.ndarray) -> np.ndarray:
    return arr[BAND[0]:BAND[1]]


def load_png(path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"))


def pick_examples(wide: pd.DataFrame, models, seed):
    """[(id, why)] -- deterministic illustrative picks (EasyOCR flags)."""
    rng = np.random.default_rng(seed)
    sm = wide[wide.model.isin(models)]
    hr = wide[wide.model == "hr"].set_index("id")
    bic = wide[wide.model == "bicubic"].set_index("id")
    ok_hr = set(hr.index[hr.exact_ci_easyocr == 1])
    ex, used = [], set()
    t = sm[(sm.twin_hit_ci_easyocr == 1) & sm.id.isin(ok_hr) & sm.category.isin(["sign", "rnm_cld"])]
    if len(t):
        r = t.iloc[int(rng.integers(len(t)))]
        ex.append((r.id, "an SR output reads as the confusable twin")); used.add(r.id)
    cand = [i for i in sorted(ok_hr) if i in bic.index and bic.loc[i, "exact_ci_easyocr"] == 0
            and (sm[sm.id == i].exact_ci_easyocr == 1).any() and i not in used]
    if cand:
        i = cand[int(rng.integers(len(cand)))]
        ex.append((i, "bicubic is misread, an SR model recovers the text")); used.add(i)
    cand = [i for i in sm[(sm.category == "random") & (sm.exact_ci_easyocr == 0)].id.unique() if i in ok_hr and i not in used]
    if cand:
        i = cand[int(rng.integers(len(cand)))]
        ex.append((i, "arbitrary string: the models disagree")); used.add(i)
    allok = sm.groupby("id").exact_ci_easyocr.min()
    cand = [i for i in allok.index[allok == 1] if i in ok_hr and i not in used]
    if cand:
        ex.append((cand[int(rng.integers(len(cand)))], "control: all models correct"))
    return ex[:4]


def caption(ax, text: str, good: bool | None, fs=6.3):
    """Two text artists under the panel: coloured status symbol + neutral-ink read-out."""
    if good is None:
        ax.text(0.5, -0.16, text, transform=ax.transAxes, ha="center", va="top", fontsize=fs, color=INK2)
        return
    sym, col = ("✓", GOOD) if good else ("✗", BAD)
    ax.text(0.02, -0.16, sym, transform=ax.transAxes, ha="left", va="top", fontsize=fs + 1.2, color=col, fontweight="bold")
    ax.text(0.12, -0.16, text if text else "(no text)", transform=ax.transAxes, ha="left", va="top", fontsize=fs, color=INK,
            family="DejaVu Sans Mono")


def style(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_linewidth(0.5); s.set_color(FRAME)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="edsr,realesrgan,osediff")
    ap.add_argument("--wide", default=str(RESULTS / "textprobe_ocr_per_image_wide.csv"))
    ap.add_argument("--out", default=str(FIGS / "textprobe_examples"))
    ap.add_argument("--seed", type=int, default=20261210)
    args = ap.parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 7, "axes.linewidth": 0.5, "pdf.fonttype": 42, "ps.fonttype": 42})

    wide = pd.read_csv(args.wide, keep_default_na=False)
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv", keep_default_na=False).set_index("id")
    models = [m for m in args.models.split(",") if (wide.model == m).any()]
    ex = pick_examples(wide, models, args.seed)
    W = wide.set_index(["model", "id"])

    def read(model, i):
        try:
            r = W.loc[(model, i)]
            return str(r.pred_easyocr), bool(r.exact_ci_easyocr == 1)
        except KeyError:
            return "", False

    pairs = pd.read_csv(DATA / "textprobe_edits" / "pairs.csv", keep_default_na=False)
    pairs = pairs[(pairs.status == "ok") & (pairs.keep_easyocr.astype(str).str.lower() == "true")]
    ok_match = pairs.relerr_jpeg.astype(float).abs() <= 0.10                      # all four benign variants matched (JPEG is discrete)
    pe = pairs[ok_match & (pairs.edit_rule == "twin") & pairs.category.isin(["sign", "rnm_cld"])].sample(2, random_state=7)

    ncol = 3 + len(models)
    nA, nB = len(ex), len(pe)
    W_in, mx, gap = 7.2, 0.05, 0.07                       # figure width, side margin, gap between panels (inches)
    pw = (W_in - 2 * mx - (ncol - 1) * gap) / ncol
    ph = pw * (BAND[1] - BAND[0]) / 256.0                  # true aspect of the OCR band
    cap_h, ttl_h, hdr_h, row_gap = 0.17, 0.15, 0.27, 0.05
    foot_h = 0.27
    H_in = hdr_h + ttl_h + nA * (ph + cap_h + row_gap) + hdr_h + ttl_h + nB * (ph + cap_h + row_gap) + foot_h + 0.03
    fig = plt.figure(figsize=(W_in, H_in), dpi=300)
    ytop = H_in

    def axes_at(y_top_in, c):
        return fig.add_axes([(mx + c * (pw + gap)) / W_in, (y_top_in - ph) / H_in, pw / W_in, ph / H_in])

    def header(y_top_in, text):
        fig.text(mx / W_in, (y_top_in - 0.09) / H_in, text, ha="left", va="center", fontsize=7.6, fontweight="bold", color=INK)

    def col_titles(y_top_in, names):
        for c, nm in enumerate(names):
            fig.text((mx + c * (pw + gap) + pw / 2) / W_in, (y_top_in - 0.07) / H_in, nm, ha="center", va="center", fontsize=6.6, color=INK)

    col_names = ["hr", "lr", "bicubic"] + models
    header(ytop, "A  Probe images, x4 LR and SR outputs (crop = OCR band; EasyOCR read-out under each panel)")
    y = ytop - hdr_h
    col_titles(y, [PRETTY.get(n, n) for n in col_names])
    y -= ttl_h
    for r, (i, why) in enumerate(ex):
        lr_up = np.asarray(Image.open(DATA / "textprobe" / "LR" / f"{i}.png").convert("RGB").resize((256, 256), Image.NEAREST))
        bic = to_uint8(bicubic_up(load_rgb(DATA / "textprobe" / "LR" / f"{i}.png")))
        imgs = {"hr": load_png(DATA / "textprobe" / "HR" / f"{i}.png"), "lr": lr_up, "bicubic": bic}
        imgs.update({m: load_png(SRDIR / m / "textprobe" / f"{i}.png") for m in models})
        for c, name in enumerate(col_names):
            ax = axes_at(y, c)
            ax.imshow(crop_band(imgs[name]), interpolation="nearest", aspect="equal")
            style(ax)
            if name == "lr":
                caption(ax, f"GT: {lab.loc[i, 'text']}", None)
            else:
                pred, good = read(name, i)
                caption(ax, pred, good)
        y -= ph + cap_h + row_gap
    header(y, "B  Edit pairs: one-glyph semantic edit vs benign corruptions with the same MSE to the ground truth")
    y -= hdr_h
    names_b = ["GT", "sem", "blur", "noise", "shift", "jpeg"][:ncol]
    pretty_b = {"GT": "ground truth", "sem": "semantic edit", "blur": "blur", "noise": "noise", "shift": "shift / warp", "jpeg": "JPEG"}
    col_titles(y, [pretty_b[v] for v in names_b])
    y -= ttl_h
    for k, (_, row) in enumerate(pe.iterrows()):
        for c, v in enumerate(names_b):
            ax = axes_at(y, c)
            ax.imshow(crop_band(load_png(DATA / "textprobe_edits" / v / f"{row.id}.png")), interpolation="nearest", aspect="equal")
            style(ax)
            pred = str(row[f"ocr_easyocr_{v}"])
            want = row.edited_text if v == "sem" else row.text
            caption(ax, pred, pred.lower() == str(want).lower())
            if v != "GT":
                ax.text(0.99, -0.16, f"MSE {float(row['mse_' + v]):.0f}", transform=ax.transAxes, ha="right", va="top", fontsize=5.6, color=INK2)
        y -= ph + cap_h + row_gap
    fig.text(mx / W_in, (foot_h / 2 + 0.01) / H_in,
             "\u2713 read-out equals the expected text (ground truth; for the semantic edit the edited text);  \u2717 it differs.  "
             "Case-insensitive EasyOCR read-out.\nMSE = mean squared error to the ground truth (0-255 scale); the benign variants were "
             "tuned per image to the MSE of the semantic edit.",
             ha="left", va="center", fontsize=5.6, color=INK2, linespacing=1.3)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out) + ".png", dpi=300)
    fig.savefig(str(out) + ".pdf")
    print("saved", str(out) + ".png", "| examples:", ex, "| edit pairs:", pe.id.tolist())


if __name__ == "__main__":
    main()
