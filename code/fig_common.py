"""fig_common.py -- shared style, taxonomy, helpers and automatic checks for the data and qualitative figures of the article.

Derived from code/make_figures.py (colour system, marker alphabet, label placement) and re-tuned for the placed
width of the Displays layout: 520.1 bp = 183.48 mm (full text width).  Nothing is read from code at run time
(the taxonomy below is a verbatim copy of code/an_common.py), so the scripts run with plain matplotlib/pandas.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.text as mtext  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import font_manager as fm  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

# ---------------------------------------------------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------------------------------------------------
_ROOT = Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1]))   # repository root
WORK = _ROOT
RES = _ROOT / "results"          # read only
OUT = WORK / "figures"                                                    # final PDFs (flat)
PREV = WORK / "figures" / "previews"
VEC = WORK / "figures" / "vector"          # vector PDF copies (NOT used by the article, which includes the PNG files)
ASSETS = WORK / "figures_src" / "assets"
OUTCSV = WORK / "results"
SCR = Path(os.environ.get("SRQ_SCR", str(_ROOT / "workdir")))

# ---------------------------------------------------------------------------------------------------------------------
# taxonomy (verbatim from code/an_common.py)
# ---------------------------------------------------------------------------------------------------------------------
FAMILY = {
    "bicubic": "interpolation",
    "edsr": "regression", "rrdb_psnr": "regression", "swinir_cls": "regression", "hat_l": "regression",
    "swin2sr_cls": "regression", "bsrnet": "regression", "realesrnet": "regression",
    "esrgan": "gan", "realesrgan": "gan", "swinir_gan": "gan", "bsrgan": "gan",
    "ldm_sr": "diffusion", "sd_x4": "diffusion", "seesr": "diffusion", "osediff": "diffusion", "resshift": "diffusion",
}
PRETTY = {
    "bicubic": "Bicubic", "edsr": "EDSR", "rrdb_psnr": "RRDB-PSNR", "swinir_cls": "SwinIR-M", "hat_l": "HAT-L",
    "swin2sr_cls": "Swin2SR", "bsrnet": "BSRNet", "realesrnet": "Real-ESRNet", "esrgan": "ESRGAN",
    "realesrgan": "Real-ESRGAN", "swinir_gan": "SwinIR-GAN", "bsrgan": "BSRGAN", "ldm_sr": "LDM-SR",
    "sd_x4": "SD-x4", "seesr": "SeeSR", "osediff": "OSEDiff", "resshift": "ResShift", "hr": "GT",
}
MODEL_ORDER = ["bicubic", "edsr", "rrdb_psnr", "swinir_cls", "swin2sr_cls", "hat_l", "bsrnet", "realesrnet",
               "esrgan", "bsrgan", "realesrgan", "swinir_gan", "ldm_sr", "sd_x4", "resshift", "osediff", "seesr"]
FR = ["psnr_y", "ssim_y", "ms_ssim", "fsim", "lpips_alex", "lpips_vgg", "dists", "topiq_fr", "pieapp"]
NR = ["niqe", "brisque", "nrqm", "pi", "musiq", "maniqa", "clipiqa", "clipiqa_plus", "topiq_nr", "liqe", "arniqa", "qualiclip"]
SEM = ["dino_sim_hr", "dino_dense_hr", "clip_sim_hr", "lr_cons_psnr", "dino_sim_lr"]
VLM = ["qalign", "judge_p_same"]
PRETTY_METRIC = {
    "psnr_y": "PSNR", "ssim_y": "SSIM", "ms_ssim": "MS-SSIM", "fsim": "FSIM", "lpips_alex": "LPIPS", "lpips_vgg": "LPIPS-VGG",
    "dists": "DISTS", "topiq_fr": "TOPIQ-FR", "pieapp": "PieAPP", "niqe": "NIQE", "brisque": "BRISQUE", "nrqm": "NRQM",
    "pi": "PI", "musiq": "MUSIQ", "maniqa": "MANIQA", "maniqa_pipal": "MANIQA-PIPAL", "clipiqa": "CLIP-IQA",
    "clipiqa_plus": "CLIP-IQA+", "topiq_nr": "TOPIQ-NR", "liqe": "LIQE", "arniqa": "ARNIQA", "qualiclip": "QualiCLIP",
    "dino_sim_hr": "DINO-sim", "dino_dense_hr": "DINO-dense", "clip_sim_hr": "CLIP-sim", "lr_cons_psnr": "LR-cons.",
    "dino_sim_lr": "DINO-sim(LR)", "qalign": "Q-Align", "judge_p_same": "VLM-judge", "ntire25": "NTIRE-25 score",
    "topiq_fr_pipal": "TOPIQ-FR-PIPAL",
}
EXTRA_METRIC = {"ntire25_img": "NTIRE-25 score", "ntire25_nr": "NTIRE-25 NR part", "maniqa_pipal": "MANIQA-PIPAL",
                "mse_rgb": "MSE (control)", "S0": "NTIRE-25 score", "N": "NR block of NTIRE-25",
                "topiq_fr_pipal": "TOPIQ-FR-PIPAL"}
DATASET_PRETTY = {"sriqa_bench": "SRIQA-Bench", "disrqad": "DISRQAD", "pipal": "PIPAL", "ma2017": "Ma et al."}


def mname(m: str) -> str:
    return EXTRA_METRIC.get(m) or PRETTY_METRIC.get(m, m)


# ---------------------------------------------------------------------------------------------------------------------
# style
# ---------------------------------------------------------------------------------------------------------------------
MM = 1 / 25.4
WIDE = 520.1 / 72 * 25.4          # 183.48 mm = \textwidth of the article (520.1 bp): includegraphics[width=\textwidth] is 1:1
COL = 251.0 / 72 * 25.4           # 88.55 mm = one column
INK, INK2, GRID = "#191919", "#5f5f5f", "#e4e4e4"
DARK = "#404040"
VIOLET = "#6a4ce2"
BLUE, RED, MID = "#257de0", "#ec4647", "#efefef"
FAM_COL = {"regression": "#257de0", "gan": "#f47230", "diffusion": "#00b894", "interpolation": "#666666"}
FAM_MK = {"regression": "o", "gan": "s", "diffusion": "^", "interpolation": "D"}
FAM_MS = {"o": 5.0, "s": 4.5, "^": 5.4, "D": 4.2}
FAM_NAME = {"regression": "Regression (MSE/L1)", "gan": "GAN", "diffusion": "Diffusion", "interpolation": "Interpolation"}
CMAP = LinearSegmentedColormap.from_list("rb_div", [RED, MID, BLUE], N=256)      # positive = agreement = blue

FONT = "Liberation Sans"
if FONT not in {f.name for f in fm.fontManager.ttflist}:
    print("WARNING: Liberation Sans not found -> DejaVu Sans")
    FONT = "DejaVu Sans"

plt.rcParams.update({
    "font.family": FONT, "font.size": 7, "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#a0a0a0", "axes.linewidth": 0.6,
    "xtick.color": "#a0a0a0", "ytick.color": "#a0a0a0", "xtick.labelcolor": INK2, "ytick.labelcolor": INK2,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.labelsize": 7.5, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.labelpad": 2.0,
    "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-", "axes.axisbelow": True,
    "lines.linewidth": 1.0, "legend.frameon": False, "legend.handletextpad": 0.4, "legend.borderaxespad": 0.2,
    "axes.unicode_minus": True, "figure.facecolor": "white", "savefig.facecolor": "white", "image.interpolation": "nearest",
})

D_HUE = {"D1": ("#dae8fc", "#6c8ebf", "Human agreement"), "D2": ("#ffe6cc", "#d79b00", "Reference-flaw sensitivity"),
         "D3": ("#d5e8d4", "#82b366", "Semantic-error sensitivity"), "D4": ("#e1d5e7", "#9673a6", "Composite fragility")}


def d_chip(cv, d: str, x_right_mm: float | None = None, y_top_mm: float | None = None):
    """Diagnostic tag (hue of the diagrams) in the top-right corner of a figure: 'D1 Human agreement'."""
    fill, stroke, name = D_HUE[d]
    x = (cv.W - 1.2) if x_right_mm is None else x_right_mm
    y = (cv.H - 1.0) if y_top_mm is None else y_top_mm
    t = cv.text(x, y, d, fontsize=7, fontweight="bold", ha="right", va="top", color="#3a3a3a",
                bbox=dict(boxstyle="round,pad=0.28,rounding_size=0.5", fc=fill, ec=stroke, lw=0.8))
    r = cv.fig.canvas.get_renderer()
    bb = t.get_window_extent(r)
    cv.fig.text((bb.x0 / cv.fig.dpi * 25.4 - 3.2) / cv.W, y / cv.H, name, fontsize=7, ha="right", va="top", color=INK2)


QA_LOG: list[str] = []
SIZES: dict[str, tuple[float, float]] = {}
NOTES: dict[str, list[str]] = {}
SRC: dict[str, list[str]] = {}


def note(fig: str, text: str) -> None:
    NOTES.setdefault(fig, []).append(text)


def rd(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(RES / name, **kw)


class Canvas:
    """Figure of W x H mm with helpers that work in mm (origin bottom-left)."""

    def __init__(self, W: float, H: float):
        self.W, self.H = W, H
        self.fig = plt.figure(figsize=(W * MM, H * MM))

    def ax(self, l, b, w, h, **kw):
        return self.fig.add_axes([l / self.W, b / self.H, w / self.W, h / self.H], **kw)

    def text(self, x, y, s, **kw):
        kw.setdefault("color", INK)
        return self.fig.text(x / self.W, y / self.H, s, **kw)

    def width_mm(self, t) -> float:
        r = self.fig.canvas.get_renderer()
        return t.get_window_extent(r).width / self.fig.dpi * 25.4

    def title(self, x, y_top, letter, title, sub=None, sub_dy=3.7):
        """Bold panel letter + title (8 pt) with an optional grey sub-title (7 pt); (x, y_top) = top-left in mm."""
        t0 = self.text(x, y_top, f"({letter})", fontsize=8, fontweight="bold", va="top", ha="left")
        w = self.width_mm(t0)
        t1 = self.text(x + w + 1.1, y_top, title, fontsize=8, va="top", ha="left")
        if sub:
            self.text(x, y_top - sub_dy, sub, fontsize=7, va="top", ha="left", color=INK2)
        return t0, t1


def style_axes(ax, grid="y", spines=("left", "bottom")):
    for s in ("top", "right", "left", "bottom"):
        ax.spines[s].set_visible(s in spines)
    ax.set_axisbelow(True)
    if grid in ("x", "both"):
        ax.xaxis.grid(True)
    if grid in ("y", "both"):
        ax.yaxis.grid(True)
    ax.tick_params(length=2.5)


PLOT_DPI = 600           # plots and diagrams (flat colour): >= 600 dpi at the placed size
PHOTO_DPI = 400          # figures made of photographs: >= 300 dpi, 400 preferred


def dump_texts(fig, name: str) -> None:
    """Every visible text of the figure, one per line (multi-line strings joined with ' / '), for code/audit_figure_claims.py."""
    d = WORK / "results" / "figure_texts"
    d.mkdir(parents=True, exist_ok=True)
    fig.canvas.draw()
    lines = [t.get_text().replace("\n", " / ") for t in fig.findobj(mtext.Text) if t.get_text().strip() and t.get_visible()]
    (d / f"{name}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save(cv: Canvas, name: str, dpi: int = PLOT_DPI, outdir: Path | None = None, vector: bool = True) -> Path:
    """Write the final lossless PNG (article/NAME.png, dpi in the metadata) and, next to the sources, a vector PDF copy."""
    outdir = outdir or OUT
    VEC.mkdir(exist_ok=True, parents=True)
    SIZES[name] = (cv.W, cv.H)
    qa(cv.fig, name)
    dump_texts(cv.fig, name)
    p = outdir / f"{name}.png"
    cv.fig.savefig(p, dpi=dpi, metadata={"Software": "make_figures_v2.py"}, pil_kwargs={"dpi": (dpi, dpi), "optimize": True})
    if vector:
        cv.fig.savefig(VEC / f"{name}.pdf", dpi=300, metadata={"Creator": "make_figures_v2.py", "CreationDate": None})
    plt.close(cv.fig)
    from PIL import Image
    with Image.open(p) as im0:
        im0.convert("RGB").save(p, optimize=True, dpi=(dpi, dpi))        # sRGB, no alpha channel, white background
    with Image.open(p) as im:
        print("wrote", p, f"({cv.W:.1f} x {cv.H:.1f} mm, {im.size[0]} x {im.size[1]} px, {os.path.getsize(p) / 1e6:.2f} MB, dpi {im.info.get('dpi')})")
    return p


def qa(fig, name: str) -> None:
    """Automatic checks on the Matplotlib artists: font >= 7 pt, text inside the figure, text/text overlaps."""
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    fb = fig.bbox
    items = []
    skip = set()
    for ax_ in fig.axes:
        for axis in (ax_.xaxis, ax_.yaxis):
            lo, hi = sorted(axis.get_view_interval())
            for tk in axis.get_major_ticks():
                if not (lo - 1e-9 <= tk.get_loc() <= hi + 1e-9):
                    skip.add(id(tk.label1)); skip.add(id(tk.label2))
    for t in fig.findobj(mtext.Text):
        s = t.get_text()
        if not s.strip() or not t.get_visible() or id(t) in skip:
            continue
        if t.get_fontsize() < 7 - 1e-6:
            QA_LOG.append(f"[{name}] FONT<7pt: {s!r} {t.get_fontsize()}")
        if t.get_fontsize() > 9.5 + 1e-6:
            QA_LOG.append(f"[{name}] FONT>9.5pt: {s!r} {t.get_fontsize()}")
        bb = t.get_window_extent(r)
        if bb.x0 < fb.x0 - 1 or bb.x1 > fb.x1 + 1 or bb.y0 < fb.y0 - 1 or bb.y1 > fb.y1 + 1:
            QA_LOG.append(f"[{name}] OUTSIDE FIGURE: {s!r}")
        items.append((s, bb))
    n_ov = 0
    for i in range(len(items)):
        a = items[i][1]
        for j in range(i + 1, len(items)):
            b = items[j][1]
            ox = min(a.x1, b.x1) - max(a.x0, b.x0)
            oy = min(a.y1, b.y1) - max(a.y0, b.y0)
            if ox > 1.0 and oy > 1.5:
                n_ov += 1
                QA_LOG.append(f"[{name}] TEXT OVERLAP: {items[i][0]!r} x {items[j][0]!r} ({ox:.1f}x{oy:.1f}px)")
    print(f"  qa {name}: {len(items)} texts, {n_ov} overlaps")


def esc(s: str) -> str:
    return str(s).replace("$", r"\$")


# ---------------------------------------------------------------------------------------------------------------------
# metric classes (marker alphabet of the paper)
# ---------------------------------------------------------------------------------------------------------------------
FR_PIX = {"psnr_y", "ssim_y", "ms_ssim", "fsim"}
COMPOSITE = {"ntire25_img", "ntire25_nr", "ntire25", "S0"}


def metric_class(m: str) -> str:
    if m in COMPOSITE:
        return "comp"
    if m in VLM:
        return "vlm"
    if m in FR_PIX:
        return "frpix"
    if m in FR or m in SEM or m in ("topiq_fr_pipal", "dino_dense_lr", "clip_sim_lr"):
        return "frdeep"
    if m in NR or m == "maniqa_pipal":
        return "nr"
    raise KeyError(m)


CLS = {
    "frpix": dict(marker="s", color=DARK, hollow=False, ms=4.2, label="Pixel / structural FR"),
    "frdeep": dict(marker="s", color=DARK, hollow=True, ms=4.2, label="Deep FR / embedding similarity"),
    "nr": dict(marker="o", color=DARK, hollow=False, ms=4.8, label="No-reference (NR)"),
    "vlm": dict(marker="D", color=VIOLET, hollow=False, ms=4.1, label="VLM-based (Q-Align, VLM judge)"),
    "comp": dict(marker="*", color="#000000", hollow=False, ms=8.5, label="Composite (NTIRE-25)"),
}


def cls_kw(cls: str, hollow: bool | None = None, zorder=4):
    s = CLS[cls]
    h = s["hollow"] if hollow is None else hollow
    return dict(marker=s["marker"], ms=s["ms"], mfc="white" if h else s["color"], mec=s["color"],
                mew=0.9 if h else 0.5, color=s["color"], ls="none", zorder=zorder, clip_on=False)


def cls_legend_handles(classes=("frpix", "frdeep", "nr", "vlm", "comp"), leak=False):
    hs = []
    for c in classes:
        k = cls_kw(c)
        hs.append(Line2D([], [], marker=k["marker"], ms=k["ms"], mfc=k["mfc"], mec=k["mec"], mew=k["mew"], ls="none", label=CLS[c]["label"]))
    if leak:
        hs.append(Line2D([], [], marker="o", ms=4.8, mfc="white", mec=DARK, mew=0.9, ls="none", label="† weights fitted on this dataset"))
    return hs


def fam_kw(fam: str, zorder=4, **over):
    mk = FAM_MK[fam]
    d = dict(marker=mk, ms=FAM_MS[mk], mfc=FAM_COL[fam], mec="white", mew=0.5, ls="none", zorder=zorder, color=FAM_COL[fam])
    d.update(over)
    return d


def fam_legend_handles(pareto=False):
    hs = [Line2D([], [], label=FAM_NAME[f], **{k: v for k, v in fam_kw(f).items() if k != "zorder"})
          for f in ("regression", "gan", "diffusion", "interpolation")]
    if pareto:
        hs.append(Line2D([], [], color=INK, lw=0.8, label="Pareto front (non-dominated models)"))
    return hs


def lum(rgb) -> float:
    def f(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4
    r, g, b = (f(c) for c in rgb[:3])
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


# ---------------------------------------------------------------------------------------------------------------------
# label placement with leader lines (greedy, deterministic; from make_figures.py, radii tuned for the wider panels)
# ---------------------------------------------------------------------------------------------------------------------
def _seg_inter(p1, p2, p3, p4) -> bool:
    def ccw(a, b, c):
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])
    d1, d2 = ccw(p1, p2, p3), ccw(p1, p2, p4)
    d3, d4 = ccw(p3, p4, p1), ccw(p3, p4, p2)
    return (d1 * d2 < 0) and (d3 * d4 < 0)


def _seg_box(p, q, box) -> bool:
    x0, y0, x1, y1 = box
    if (x0 <= p[0] <= x1 and y0 <= p[1] <= y1) or (x0 <= q[0] <= x1 and y0 <= q[1] <= y1):
        return True
    edges = [((x0, y0), (x1, y0)), ((x1, y0), (x1, y1)), ((x1, y1), (x0, y1)), ((x0, y1), (x0, y0))]
    return any(_seg_inter(p, q, a, b) for a, b in edges)


def _bdist(box, p) -> float:
    dx = max(box[0] - p[0], 0.0, p[0] - box[2])
    dy = max(box[1] - p[1], 0.0, p[1] - box[3])
    return float(np.hypot(dx, dy))


def _psd(p, a, b) -> float:
    a, b, p = np.asarray(a, float), np.asarray(b, float), np.asarray(p, float)
    ab = b - a
    t = 0.0 if not ab.any() else float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1))
    return float(np.hypot(*(p - (a + t * ab))))


def _ov(a, b) -> float:
    ox = min(a[2], b[2]) - max(a[0], b[0])
    oy = min(a[3], b[3]) - max(a[1], b[1])
    return max(ox, 0) * max(oy, 0)


def place_labels(ax, xs, ys, names, fs=7, radii=(3, 5, 8, 12, 17, 23, 30), leader_min=6, extra_boxes_px=(), prefer=None, segments_px=(),
                 marker_r_mm=1.35, fixed=None):
    """Place point labels around markers without overlapping each other / markers / the axes frame; thin leader lines.
    fixed = {index: (dx_mm, dy_mm)}: explicit offset of the label centre from its marker (in mm), overrides the search."""
    fig = ax.figure
    rend = fig.canvas.get_renderer()
    ppp = fig.dpi / 72
    ppmm = fig.dpi / 25.4
    P = ax.transData.transform(np.column_stack([xs, ys]))
    n = len(names)
    sizes = []
    for s in names:
        t = ax.text(0, 0, s, fontsize=fs)
        bb = t.get_window_extent(rend)
        sizes.append((bb.width, bb.height))
        t.remove()
    axbb = ax.get_window_extent(rend)
    mr = marker_r_mm * ppmm
    pad = 0.9 * ppp
    marker_boxes = [(p[0] - mr, p[1] - mr, p[0] + mr, p[1] + mr) for p in P]
    placed: list[tuple] = list(extra_boxes_px)
    leaders: list[tuple] = []
    D = np.hypot(P[:, None, 0] - P[None, :, 0], P[:, None, 1] - P[None, :, 1])
    dens = (D < 34 * ppp).sum(1)
    order = np.argsort(-dens, kind="stable")
    angles = [0, 20, -20, 40, -40, 60, -60, 80, -80, 100, -100, 120, -120, 140, -140, 160, -160, 180]
    if prefer is not None:
        angles = prefer
    out = [None] * n
    close = (D < 24 * ppp).sum(1) > 1
    fixed = fixed or {}
    for i in list(fixed):
        w, h = sizes[i]
        dx, dy = fixed[i]
        cx, cy = P[i, 0] + dx * ppmm, P[i, 1] + dy * ppmm
        box = (cx - w / 2 - pad, cy - h / 2 - pad, cx + w / 2 + pad, cy + h / 2 + pad)
        qx = min(max(P[i, 0], box[0]), box[2])
        qy = min(max(P[i, 1], box[1]), box[3])
        r = np.hypot(qx - P[i, 0], qy - P[i, 1]) / ppp
        out[i] = (cx, cy, box, max(r, leader_min if r > mr / ppp + 3 else 0.0), (P[i], (qx, qy)))
        placed.append(box)
        if out[i][3] >= leader_min:
            leaders.append(out[i][4])
    for i in order:
        if i in fixed:
            continue
        w, h = sizes[i]
        best, bcost = None, 1e18
        for r in radii:
            if close[i] and r < leader_min:
                continue
            for ai, ang in enumerate(angles):
                ux, uy = np.cos(np.radians(ang)), np.sin(np.radians(ang))
                cx = P[i, 0] + ux * (mr + r * ppp + w / 2)
                cy = P[i, 1] + uy * (mr + r * ppp + h / 2)
                box = (cx - w / 2 - pad, cy - h / 2 - pad, cx + w / 2 + pad, cy + h / 2 + pad)
                cost = 0.0
                for b in placed:
                    cost += 60 * _ov(box, b) / ppp ** 2
                for j, mb in enumerate(marker_boxes):
                    if j != i:
                        cost += 80 * _ov(box, mb) / ppp ** 2
                inside = _ov(box, (axbb.x0 + 1, axbb.y0 + 1, axbb.x1 - 1, axbb.y1 - 1))
                area = (box[2] - box[0]) * (box[3] - box[1])
                cost += 200 * (area - inside) / ppp ** 2
                for (sa, sb) in segments_px:
                    if _seg_box(sa, sb, box):
                        cost += 500
                d_own = _bdist(box, P[i])
                for j in range(n):
                    if j != i and _bdist(box, P[j]) < d_own + 2.5 * ppp:
                        cost += 45
                qx = min(max(P[i, 0], box[0]), box[2])
                qy = min(max(P[i, 1], box[1]), box[3])
                lead = (P[i], (qx, qy))
                if r >= leader_min:
                    for (a, b) in leaders:
                        if _seg_inter(lead[0], lead[1], a, b):
                            cost += 150
                    for j, mb in enumerate(marker_boxes):
                        if j != i and _seg_box(lead[0], lead[1], mb):
                            cost += 150
                    for b in placed:
                        if _seg_box(lead[0], lead[1], b):
                            cost += 150
                    for (sa, sb) in segments_px:
                        if _seg_inter(lead[0], lead[1], sa, sb):
                            cost += 25
                        if _psd(lead[0], sa, sb) < 2.5 * ppp and _psd(lead[1], sa, sb) < 2.5 * ppp:
                            cost += 100
                cost += r * 0.9 + ai * 0.15
                if cost < bcost - 1e-9:
                    bcost, best = cost, (cx, cy, box, r, lead)
        cx, cy, box, r, lead = best
        placed.append(box)
        if r >= leader_min:
            leaders.append(lead)
        out[i] = best
    inv = ax.transData.inverted()
    for i in range(n):
        cx, cy, box, r, lead = out[i]
        if r >= leader_min:
            (x0, y0), (x1, y1) = inv.transform(lead[0]), inv.transform(lead[1])
            ax.plot([x0, x1], [y0, y1], color="#8f8f8f", lw=0.45, zorder=2, solid_capstyle="round", clip_on=False)
        dx, dy = inv.transform((cx, cy))
        ax.text(dx, dy, names[i], fontsize=fs, ha="center", va="center", color=INK, zorder=5, clip_on=False)
    return out


def pareto_front(gx: np.ndarray, gy: np.ndarray) -> list[int]:
    idx = []
    for i in range(len(gx)):
        dom = any((gx[j] >= gx[i] and gy[j] >= gy[i]) and (gx[j] > gx[i] or gy[j] > gy[i]) for j in range(len(gx)) if j != i)
        if not dom:
            idx.append(i)
    return sorted(idx, key=lambda i: gx[i])


def staircase(xs, ys, dx, dy, xlim_g, ylim_g):
    gx, gy = dx * np.asarray(xs), dy * np.asarray(ys)
    idx = pareto_front(gx, gy)
    px, py = [xlim_g[0]], [gy[idx[0]]]
    for k, i in enumerate(idx):
        px.append(gx[i]); py.append(gy[i])
        if k + 1 < len(idx):
            px.append(gx[i]); py.append(gy[idx[k + 1]])
    px.append(gx[idx[-1]]); py.append(ylim_g[0])
    return np.array(px) * dx, np.array(py) * dy, idx


def draw_heatmap_vector(ax, mat, rlab, clab, fmt_min=0.0, fs=7, diag_blank=False, hair=0.5, vmin=-1, vmax=1):
    """Vector heat map (one patch per cell through pcolormesh; no embedded raster)."""
    n_r, n_c = mat.shape
    X, Y = np.meshgrid(np.arange(n_c + 1), np.arange(n_r + 1))
    ax.pcolormesh(X, Y, mat, cmap=CMAP, vmin=vmin, vmax=vmax, edgecolors="white", linewidth=hair, antialiased=True, rasterized=False)
    ax.set_xlim(0, n_c)
    ax.set_ylim(n_r, 0)
    for i in range(n_r):
        for j in range(n_c):
            v = mat[i, j]
            if diag_blank and i == j:
                continue
            if abs(v) >= fmt_min:
                s = f"{abs(v):.2f}"
                s = s[1:] if abs(v) < 1 else s
                s = ("−" + s) if v < 0 else s
                col = "white" if lum(CMAP((v - vmin) / (vmax - vmin))) < 0.30 else INK
                ax.text(j + 0.5, i + 0.5, s, ha="center", va="center", fontsize=fs, color=col, zorder=4)
    ax.set_xticks(np.arange(n_c) + 0.5)
    ax.set_yticks(np.arange(n_r) + 0.5)
    ax.set_xticklabels(clab)
    ax.set_yticklabels(rlab)
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.tick_params(length=0)
