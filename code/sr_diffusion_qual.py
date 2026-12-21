#!/usr/bin/env python
"""sr_diffusion_qual.py -- side-by-side qualitative crops of the diffusion / generative SR outputs.

One row per case = (dataset, image id, crop box in HR pixels); columns = Bicubic | LDM-SR | SD-x4 | SeeSR | OSEDiff |
ResShift | HR.  The cases are *illustrations of failure types chosen by hand after inspecting the outputs* (not
random samples, not a quality ranking); their selection rationale is printed in the figure caption text file.

    $PY -I sr_diffusion_qual.py --out-prefix revision/figures/qual_diffusion      # writes the figures listed in FIGS
    $PY -I sr_diffusion_qual.py --explore set14/ppt3 0 0 256 256 --out /tmp/x.png  # quick look at one crop
"""
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from srq_common import DATA, SRDIR, FIGS

COLS = [("bicubic", "Bicubic"), ("ldm_sr", "LDM-SR"), ("sd_x4", "SD-x4"), ("seesr", "SeeSR"), ("osediff", "OSEDiff"),
        ("resshift", "ResShift"), ("HR", "HR (ground truth)")]

# name -> list of (dataset, id, (x0, y0, w, h) in HR px, row label)
# Selection (by hand, after looking at all outputs; illustrations of failure types, NOT a random or ranked sample):
#   text      : legible text / numerals in the HR image that the x4 LR no longer resolves -> every generative model
#               writes plausible but different glyphs (set14/ppt3 "with" -> "wish"; urban100/img_006 plates 65 / 75)
#   faces     : set5/baby, set14/barbara -> identity / appearance changes (glossy eyes, pink lips, grain, a "beautified"
#               face, the striped scarf replaced by plain knit)
FIGS_DEF = {
    "text": [
        ("set14", "ppt3", (0, 0, 256, 256), "set14/ppt3"),
        ("urban100", "img_006", (290, 150, 200, 150), "urban100/img_006"),
    ],
    "faces": [
        ("set5", "baby", (110, 160, 300, 230), "set5/baby"),
        ("set14", "barbara", (300, 20, 200, 200), "set14/barbara"),
    ],
    # colour / structure : thin dark twigs painted saturated red by LDM-SR and SD-x4 (div2k_val/0807) and a fan of
    #           thin bright streaks that every model re-draws with a different count / contrast (div2k_val/0828)
    # textprobe : synthetic sign-text probe (textprobe_gen.py); three cases where at least one model flips / distorts a glyph
    #           (tp_0016 Y1ELD digit-one vs letter I and a mangled E; tp_0022 8ANK -> SANK / hybrid 8-S; tp_0034 F00D zeros
    #           turned into theta-like glyphs) plus one control row (tp_0010 hohucat) that every model reproduces.
    #           Picked by eye from the first 36 probe images (all models available); glyph readings are visual impressions,
    #           the quantitative text accuracy (OCR CER) is measured by the text-probe agent.
    "textprobe": [
        ("textprobe", "tp_0016", (40, 88, 176, 80), "tp_0016\nY1ELD"),
        ("textprobe", "tp_0022", (40, 88, 176, 80), "tp_0022\n8ANK"),
        ("textprobe", "tp_0034", (40, 88, 176, 80), "tp_0034\nF00D"),
        ("textprobe", "tp_0010", (40, 88, 176, 80), "tp_0010 (control)\nhohucat"),
    ],
    "colour_structure": [
        ("div2k_val", "0807", (10, 90, 200, 200), "div2k_val/0807"),
        ("div2k_val", "0828", (250, 20, 180, 180), "div2k_val/0828"),
    ],
}


def crop_of(ds, iid, col, box):
    x0, y0, w, h = box
    if col == "HR":
        im = Image.open(DATA / ds / "HR" / (iid + ".png")).convert("RGB")
    elif col == "bicubic":
        lr = Image.open(DATA / ds / "LR" / (iid + ".png")).convert("RGB")
        im = lr.resize((lr.size[0] * 4, lr.size[1] * 4), Image.BICUBIC)
    else:
        im = Image.open(SRDIR / col / ds / (iid + ".png")).convert("RGB")
    return np.asarray(im.crop((x0, y0, x0 + w, y0 + h)))


def render(cases, out_png, cols=COLS, cell=2.1):
    n = len(cases)
    ratios = [c[2][3] / float(c[2][2]) for c in cases]  # crop height / width -> compact rows
    fig_h = cell * sum(ratios) + 0.38
    fig, axes = plt.subplots(n, len(cols), figsize=(cell * len(cols), fig_h), squeeze=False,
                             gridspec_kw={"height_ratios": ratios})
    for r, (ds, iid, box, label) in enumerate(cases):
        for c, (col, title) in enumerate(cols):
            ax = axes[r][c]
            try:
                ax.imshow(crop_of(ds, iid, col, box), interpolation="nearest")
            except FileNotFoundError:
                ax.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax.transAxes)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_linewidth(0.4)
            if r == 0:
                ax.set_title(title, fontsize=9)
            if c == 0:
                ax.set_ylabel(label, fontsize=7)
    fig.subplots_adjust(wspace=0.02, hspace=0.03, left=0.045, right=0.995, top=1.0 - 0.3 / fig_h, bottom=0.005)
    out_png = pathlib.Path(out_png)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=170)
    fig.savefig(out_png.with_suffix(".pdf"))
    plt.close(fig)
    print("wrote", out_png)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", default=str(FIGS / "qual_diffusion"))
    ap.add_argument("--explore", nargs=5, metavar=("DS/ID", "X0", "Y0", "W", "H"))
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.explore:
        ds, iid = a.explore[0].split("/")
        box = tuple(int(v) for v in a.explore[1:])
        render([(ds, iid, box, a.explore[0])], a.out or "/tmp/explore.png")
        return
    for name, cases in FIGS_DEF.items():
        render(cases, "%s_%s.png" % (a.out_prefix, name))


if __name__ == "__main__":
    main()
