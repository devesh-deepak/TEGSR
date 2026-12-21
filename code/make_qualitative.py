#!/usr/bin/env python
"""make_qualitative.py -- qualitative figures with real, unedited SR outputs (PNG, 400 dpi; only crops and integer nearest-neighbour zoom).

    CUDA_VISIBLE_DEVICES= python -I make_qualitative.py [--only fig_qual_benchmark,sfig_qual_flaw,...]

Selection of the examples: deterministic rules in qual_select.py (benchmark rules A and B), qual_common.py (privacy skips) and the functions probe_candidates()
and selection_failures() below; every rule is described in figures_src/figure_image_sources.md.  Every number printed under a panel is read from
results (bench_master.csv, metrics_hr/, metrics_textprobe/, textprobe_*.csv, gtflaw/).
"""
from __future__ import annotations

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from qual_common import *  # noqa: F401,F403
from qual_common import (load, hr_path, lr_path, sr_path, flaw_path, best_window, main_rows, picks, MAIN_COLS, SCR, RES, OUTCSV, rd, np, pd, Image, PRETTY, FAMILY)
from fig_common import (Canvas, save, QA_LOG, INK, INK2, FAM_COL, fam_kw, plt, Line2D, PHOTO_DPI, note, NOTES, SRC, mname)
from matplotlib.patches import Rectangle

DPI = PHOTO_DPI
W_PX = 2889                                  # 7.2225 in at 400 dpi (= \textwidth within 0.02 %)
W_MM = W_PX / DPI * 25.4
ALL_MODELS = ["bicubic", "edsr", "rrdb_psnr", "swinir_cls", "swin2sr_cls", "hat_l", "bsrnet", "realesrnet", "esrgan", "bsrgan", "realesrgan", "swinir_gan",
              "ldm_sr", "sd_x4", "resshift", "osediff", "seesr"]


class PxCanvas(Canvas):
    """Canvas whose coordinates are pixels at DPI (origin top-left) so that panels land exactly on the pixel grid."""

    def __init__(self, h_px: int):
        super().__init__(W_MM, h_px / DPI * 25.4)
        self.fig.set_dpi(DPI)
        self.fig.set_size_inches(W_PX / DPI, h_px / DPI)
        self.hp = h_px

    def axpx(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / W_PX, 1 - (y + h) / self.hp, w / W_PX, h / self.hp], **kw)

    def textpx(self, x, y, s, **kw):
        kw.setdefault("color", INK)
        t = self.fig.text(x / W_PX, 1 - y / self.hp, s, **kw)
        self.__dict__.setdefault("_titles", []).append(t) if kw.get("fontsize", 10) >= 7.5 else None      # row / block titles (7.5 pt) must stay on one line
        return t


def zoom_to(arr: np.ndarray, px_w: int) -> np.ndarray:
    k = px_w // arr.shape[1]
    assert k >= 1 and k * arr.shape[1] == px_w, (arr.shape, px_w)
    return np.kron(arr, np.ones((k, k, 1), dtype=arr.dtype))


def panel(cv: PxCanvas, x, y, arr, px_w, px_h=None, border="#6e6e6e", lw=0.5):
    px_h = px_h or px_w
    ax = cv.axpx(x, y, px_w, px_h)
    ax.imshow(arr, interpolation="nearest", aspect="auto")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_linewidth(lw); sp.set_edgecolor(border)
    return ax


def marker_at(cv: PxCanvas, x, y, fam, size=4.6):
    k = fam_kw(fam, mec="white", ms=size)
    cv.fig.add_artist(Line2D([x / W_PX], [1 - y / cv.hp], transform=cv.fig.transFigure, **{kk: vv for kk, vv in k.items() if kk != "zorder"}))


def label_model(cv: PxCanvas, xc, y, model, fs=7, bold=False):
    """Family marker + model name centred at xc."""
    t = cv.textpx(xc + 14, y, PRETTY[model], fontsize=fs, ha="center", va="center", fontweight="bold" if bold else "normal")
    bb = t.get_window_extent(cv.fig.canvas.get_renderer())
    marker_at(cv, bb.x0 - 15, y, FAMILY[model])


def finish(cv: PxCanvas, h_px: int, name: str):
    cv.fig.canvas.draw()
    rend = cv.fig.canvas.get_renderer()
    for t in getattr(cv, "_titles", []):
        bb = t.get_window_extent(rend)
        if "\n" in t.get_text() or bb.x1 > cv.fig.bbox.x1 - 12 * DPI / 400:
            QA_LOG.append(f"[{name}] TITLE LONGER THAN ONE LINE / PAST THE RIGHT MARGIN: {t.get_text()[:70]!r} ({bb.x1 - bb.x0:.0f} of {cv.fig.bbox.x1 - 12:.0f} px)")
    cv.H = h_px / DPI * 25.4
    return save(cv, name, dpi=DPI, vector=False)


# ======================================================================================================================
# benchmark figures
# ======================================================================================================================
METRICS_ROWS = [("psnr_y", "PSNR-Y (dB)", "{:.1f}", +1), ("lpips_alex", "LPIPS", "{:.2f}", -1), ("dists", "DISTS", "{:.2f}", -1),
                ("musiq", "MUSIQ", "{:.1f}", +1), ("clipiqa_plus", "CLIP-IQA+", "{:.2f}", +1)]
_BM = {}


def bm_tables():
    if not _BM:
        _BM["bm"] = rd("bench_master.csv", dtype={"image_id": str})
        _BM["hr"] = {ds: rd(f"metrics_hr/hr__{ds}.csv", dtype={"image_id": str}) for ds in ("urban100", "set14", "bsd100", "set5")}
    return _BM["bm"], _BM["hr"]


def bench_values(ds, iid, models):
    bm, hrm = bm_tables()
    vals = {}
    for m in models:
        r = bm[(bm.model == m) & (bm.dataset == ds) & (bm.image_id == iid)].iloc[0]
        vals[m] = {k: float(r[k]) for k, *_ in METRICS_ROWS}
    gt = hrm[ds].set_index("image_id").loc[iid]
    vals["hr"] = {"musiq": float(gt["musiq"]), "clipiqa_plus": float(gt["clipiqa_plus"])}
    return vals


PRETTY_DS = {"urban100": "Urban100", "set14": "Set14", "bsd100": "BSD100", "set5": "Set5"}


def row_block(cv, y0, ds, iid, models, letter, subtitle, crop=98, panel_px=392, gap=20, x0=12):
    gt = load(hr_path(ds, iid))
    outs = {m: load(sr_path(m, ds, iid)) for m in models}
    wy, wx = best_window(outs["hat_l"], outs["seesr"], crop)
    sl = (slice(wy, wy + crop), slice(wx, wx + crop))
    cv.textpx(x0, y0 + 20, f"({letter}) {PRETTY_DS[ds]} {iid}.  {subtitle}", fontsize=7.5, ha="left", va="center", color=INK)
    y = y0 + 56
    th = Image.fromarray(gt).resize((panel_px, int(round(panel_px * gt.shape[0] / gt.shape[1]))), Image.LANCZOS)
    ax = panel(cv, x0, y, np.asarray(th), panel_px, th.size[1])
    s = panel_px / gt.shape[1]
    ax.add_patch(Rectangle((wx * s - 0.5, wy * s - 0.5), crop * s, crop * s, fill=False, ec="white", lw=1.6, zorder=5))
    ax.add_patch(Rectangle((wx * s - 0.5, wy * s - 0.5), crop * s, crop * s, fill=False, ec="black", lw=0.6, zorder=6))
    cols = ["hr"] + models
    vals = bench_values(ds, iid, models)
    for k, m in enumerate(cols):
        xk = x0 + (k + 1) * (panel_px + gap)
        arr = gt[sl] if m == "hr" else outs[m][sl]
        panel(cv, xk, y, zoom_to(arr, panel_px), panel_px, border=FAM_COL[FAMILY[m]] if m != "hr" else "#6e6e6e", lw=0.9 if m != "hr" else 0.5)
    ys = y + panel_px + 34
    pitch = 46
    for i, (key, name, f, sgn) in enumerate(METRICS_ROWS):
        yy = ys + i * pitch
        cv.textpx(x0, yy, name, fontsize=7, ha="left", va="center", color=INK2)
        best = (max if sgn > 0 else min)([(vals[m][key], m) for m in models])[1]
        for k, m in enumerate(cols):
            xk = x0 + (k + 1) * (panel_px + gap) + panel_px / 2
            if key in vals[m]:
                cv.textpx(xk, yy, f.format(vals[m][key]), fontsize=7, ha="center", va="center", color=INK, fontweight="bold" if f.format(vals[m][key]) == f.format(vals[best][key]) and m in models else "normal")
            else:
                cv.textpx(xk, yy, "–", fontsize=7, ha="center", va="center", color=INK2)
    return ys + 5 * pitch + 6, (wy, wx)


ROW_PX = 56 + 392 + 34 + 5 * 46 + 6


def fig_qual_benchmark():
    name = "fig_qual_benchmark"
    rows = main_rows()
    models = MAIN_COLS
    SRC[name] = ["bench_master.csv", "metrics_hr/hr__<dataset>.csv", "images: $SRQ_SCR/data/<ds>/HR and $SRQ_SCR/sr/<model>/<ds> (Urban100 CC BY 4.0 per dataset card; Set14 research use)"]
    sub = {"A": "HAT-L has the highest PSNR-Y, the generative outputs the better LPIPS, DISTS, MUSIQ and CLIP-IQA+",
           "B": "SeeSR is the no-reference winner among the 17 outputs, with PSNR-Y at least 3 dB below HAT-L and a worse DISTS"}
    gap_rows = 36
    H_PX = 16 + 40 + len(rows) * (ROW_PX + gap_rows) - gap_rows + 14 + 34
    cv = PxCanvas(H_PX)
    cv.textpx(12, H_PX - 18, "Bold: best of the five outputs in each row (ties at the printed precision all bold; ground truth not ranked). LPIPS and DISTS: lower is better.",
              fontsize=7, ha="left", va="center", color=INK2)
    panel_px, gap, x0 = 392, 20, 12
    y = 16
    for k, m in enumerate(["hr"] + models):
        xk = x0 + (k + 1) * (panel_px + gap)
        if m == "hr":
            cv.textpx(xk + panel_px / 2, y + 12, "Ground truth", fontsize=7.5, ha="center", va="center")
        else:
            label_model(cv, xk + panel_px / 2, y + 12, m, fs=7.5)
    y += 40
    for i, r in enumerate(rows):
        row_block(cv, y, r["dataset"], r["image_id"], models, "abcdefgh"[i], sub[r["rule"]])
        y += ROW_PX + gap_rows
    note(name, "Rows: rule A = Urban100 candidate with the highest score (minimum over LPIPS, DISTS, MUSIQ, CLIP-IQA+ of the within-dataset percentile rank of the mean gap between "
               "ESRGAN, SeeSR, OSEDiff and HAT-L, restricted to images where HAT-L has the highest PSNR-Y of the four and all four gaps favour the generative models); rule B = "
               "first Urban100 image and first Set14/BSD100 image (by PSNR-Y deficit) whose no-reference winner (mean percentile rank of MUSIQ, CLIP-IQA+, MANIQA, TOPIQ-NR, -NIQE "
               "over the 17 outputs) is one of the displayed generative models, with a PSNR-Y deficit of at least 3 dB against HAT-L and a worse DISTS. Persons: images skipped "
               "for privacy: " + ", ".join(picks()["skipped"]) + ". Zoom window 98x98 px (SR resolution) on a stride-8 grid maximising the mean squared difference between HAT-L and SeeSR.")
    return finish(cv, H_PX, name)


def _gallery():
    """Supplement galleries, Urban100 only: the next four rule-A and the next four rule-B images after the three of the main figure, in rule order (privacy skips applied)."""
    p = picks()
    used = {(r["dataset"], r["image_id"]) for r in main_rows()}
    a = [(d, i) for d, i in p["A"] if d == "urban100" and (d, i) not in used][:4]
    b = [(d, i) for d, i, w in p["B"] if d == "urban100" and (d, i) not in used][:4]
    return [("A", d, i) for d, i in a] + [("B", d, i) for d, i in b]


GALLERY = _gallery()


RULE_TEXT = {"A": "HAT-L has the best PSNR-Y of HAT-L, ESRGAN, SeeSR, OSEDiff", "B": "the no-reference winner is generative, PSNR-Y 3 dB or more below HAT-L"}


def gallery_block(cv, y0, ds, iid, rule, letter, crop=98, panel_px=392, gap=60):
    """Reference + 17 outputs on a 6 x 3 grid with the metric values under every crop."""
    gt = load(hr_path(ds, iid))
    outs = {m: load(sr_path(m, ds, iid)) for m in ALL_MODELS}
    wy, wx = best_window(outs["hat_l"], outs["seesr"], crop)
    sl = (slice(wy, wy + crop), slice(wx, wx + crop))
    vals = bench_values(ds, iid, ALL_MODELS)
    ncol = 6
    x0 = (W_PX - (ncol * panel_px + (ncol - 1) * gap)) // 2
    cv.textpx(x0, y0 + 16, f"({letter}) {PRETTY_DS[ds]} {iid}, rule {rule}: {RULE_TEXT[rule]}.  Same {crop}×{crop} px crop of every image, ×4.", fontsize=7.5, ha="left", va="center")
    cells = ["hr"] + ALL_MODELS
    cell_h = panel_px + 3 * 46 + 16
    th_px = panel_px
    for idx, m in enumerate(cells):
        r_, c_ = divmod(idx, ncol)
        x = x0 + c_ * (panel_px + gap)
        y = y0 + 40 + r_ * cell_h
        if idx == 0:
            ax = panel(cv, x, y, zoom_to(gt[sl], panel_px), panel_px, border="#6e6e6e")
            cv.textpx(x + panel_px / 2, y + panel_px + 22, "Ground truth", fontsize=7, ha="center", va="center", fontweight="bold")
            if (ds, iid) is not None:
                v = vals["hr"]
                cv.textpx(x + panel_px / 2, y + panel_px + 22 + 46, f"MUSIQ {v['musiq']:.1f}", fontsize=7, ha="center", va="center", color=INK2)
                cv.textpx(x + panel_px / 2, y + panel_px + 22 + 92, f"CLIP-IQA+ {v['clipiqa_plus']:.2f}", fontsize=7, ha="center", va="center", color=INK2)
            continue
        panel(cv, x, y, zoom_to(outs[m][sl], panel_px), panel_px, border=FAM_COL[FAMILY[m]], lw=0.9)
        label_model(cv, x + panel_px / 2, y + panel_px + 22, m, fs=7)
        v = vals[m]
        cv.textpx(x + panel_px / 2, y + panel_px + 22 + 46, f"{v['psnr_y']:.1f} dB, LPIPS {v['lpips_alex']:.2f}", fontsize=7, ha="center", va="center", color=INK)
        cv.textpx(x + panel_px / 2, y + panel_px + 22 + 92, f"DISTS {v['dists']:.2f}, MUSIQ {v['musiq']:.0f}", fontsize=7, ha="center", va="center", color=INK)
    return y0 + 40 + 3 * cell_h


GAL_BLOCK_PX = 40 + 3 * (392 + 3 * 46 + 16)


def sfig_qual_benchmark(page: int):
    name = f"sfig_qual_benchmark_{page}"
    items = GALLERY[2 * (page - 1): 2 * page]
    H_PX = 12 + len(items) * (GAL_BLOCK_PX + 30)
    cv = PxCanvas(H_PX)
    y = 12
    for i, (rule, ds, iid) in enumerate(items):
        gallery_block(cv, y, ds, iid, rule, "abcdefgh"[2 * (page - 1) + i])
        y += GAL_BLOCK_PX + 30
    return finish(cv, H_PX, name)


# ======================================================================================================================
# text-probe figures
# ======================================================================================================================
_SPECS = {}


def probe_spec(tid):
    if not _SPECS:
        for line in open(SCR / "data" / "textprobe" / "specs.jsonl"):
            d = json.loads(line)
            _SPECS[d["id"]] = d
    return _SPECS[tid]


def probe_window(tid, w=112, h=56):
    ix0, iy0, ix1, iy1 = probe_spec(tid)["ink_bbox"]
    cx, cy = (ix0 + ix1) / 2, (iy0 + iy1) / 2
    x0 = int(min(max(round(cx - w / 2), 0), 256 - w)); y0 = int(min(max(round(cy - h / 2), 0), 256 - h))
    return y0, x0, h, w


@lru_cache(maxsize=1)
def ocr_tables():
    o = rd("textprobe_ocr_per_image.csv")
    o = o[o.engine == "easyocr"]
    return {k: o.pivot(index="id", columns="model", values=k) for k in ("pred", "cer_ci", "exact_ci", "garbage")}


@lru_cache(maxsize=1)
def probe_tables():
    lab = pd.read_csv(SCR / "data" / "textprobe" / "labels.csv").set_index("id")
    pairs = rd("textprobe_edit_pairs.csv").set_index("id")
    em = rd("textprobe_edit_metrics_per_image.csv").set_index(["id", "variant"])
    return lab, pairs, em


def probe_candidates(cats=("sign", "twin")):
    """Deterministic order: test split, GT from the signage-word categories (sign, or its one-glyph confusable twin), EasyOCR reads the GT and HAT-L exactly, at least one GAN output (BSRGAN, Real-ESRGAN) read as a non-word
    and one diffusion output (SeeSR, SD-x4) misread; usable edit pair; ink width <= 96 px; purely synthetic background (no third-party photograph); JPEG MSE within 5 % of the edit's MSE (so that all four corruptions are matched); most such outputs first, then lowest id."""
    T = ocr_tables()
    lab, pairs, _ = probe_tables()
    out = []
    for i in sorted(T["exact_ci"].index):
        if lab.at[i, "split"] != "test" or lab.at[i, "category"] not in cats or int(lab.at[i, "has_natural_bg"]) != 0:
            continue
        if i not in pairs.index or pairs.at[i, "status"] != "ok" or not bool(pairs.at[i, "keep_easyocr"]) or abs(float(pairs.at[i, "relerr_jpeg"])) > 0.05:
            continue
        ex, ga, pr = T["exact_ci"], T["garbage"], T["pred"]
        if ex.at[i, "hr"] != 1 or ex.at[i, "hat_l"] != 1:
            continue
        ix0, iy0, ix1, iy1 = probe_spec(i)["ink_bbox"]
        if ix1 - ix0 > 96:
            continue
        gan_bad = [g for g in ("bsrgan", "realesrgan") if ga.at[i, g] == 1 and isinstance(pr.at[i, g], str) and pr.at[i, g].strip()]
        dif_bad = [d for d in ("seesr", "sd_x4") if ex.at[i, d] == 0 and isinstance(pr.at[i, d], str) and pr.at[i, d].strip()]
        if gan_bad and dif_bad:
            out.append((len(gan_bad) + len(dif_bad), i, gan_bad, dif_bad))
    out.sort(key=lambda t: (-t[0], t[1]))
    return out


def probe_gallery(exclude, n=18):
    """Systematic sample for the supplement: first n probe ids (test split, signage-word category (sign or twin), usable edit pair, EasyOCR reads the GT exactly,
    ink width <= 96 px) that are not shown in the main figure; no selection by outcome."""
    T = ocr_tables()
    lab, pairs, _ = probe_tables()
    out = []
    for i in sorted(T["exact_ci"].index):
        if i in exclude or lab.at[i, "split"] != "test" or lab.at[i, "category"] not in ("sign", "twin") or int(lab.at[i, "has_natural_bg"]) != 0:
            continue
        if i not in pairs.index or pairs.at[i, "status"] != "ok" or not bool(pairs.at[i, "keep_easyocr"]) or T["exact_ci"].at[i, "hr"] != 1:
            continue
        ix0, iy0, ix1, iy1 = probe_spec(i)["ink_bbox"]
        if ix1 - ix0 > 96:
            continue
        out.append(i)
        if len(out) == n:
            break
    return out


def tp_img(sub, tid, win):
    y0, x0, h, w = win
    return load(SCR / "data" / "textprobe_edits" / sub / f"{tid}.png")[y0:y0 + h, x0:x0 + w]


def tp_sr(model, tid, win):
    y0, x0, h, w = win
    p = SCR / "data" / "textprobe" / "HR" / f"{tid}.png" if model == "hr" else SCR / "sr" / model / "textprobe" / f"{tid}.png"
    return load(p)[y0:y0 + h, x0:x0 + w]


def tp_lr(tid, win):
    y0, x0, h, w = win
    return load(SCR / "data" / "textprobe" / "LR" / f"{tid}.png")[y0 // 4:(y0 + h) // 4, x0 // 4:(x0 + w) // 4]


def pred_str(T, tid, model):
    p = T["pred"].at[tid, model]
    return p if isinstance(p, str) and p.strip() else "—"


def fig_qual_textprobe():
    name = "fig_qual_textprobe"
    cand = probe_candidates(("sign",))[:3]
    lab, pairs, em = probe_tables()
    T = ocr_tables()
    pw, ph, gap, x0 = 336, 168, 25, 12
    models = ["bicubic", "hat_l", "esrgan", "realesrgan", "seesr", "osediff", "sd_x4"]
    variants = [("GT", "ground truth"), ("sem", "one-glyph edit"), ("blur", "blur"), ("noise", "noise"), ("jpeg", "JPEG"), ("shift", "shift")]
    block_h = 40 + ph + 6 * 46 + 30 + ph + 4 * 46 + 40
    H_PX = 12 + len(cand) * block_h + 40
    cv = PxCanvas(H_PX)
    y = 12
    cv.textpx(x0, H_PX - 22, "OCR = EasyOCR; CER = character error rate, case-insensitive; LPIPS, DISTS and NIQE are computed on the whole 256\u00d7256 image.", fontsize=7, ha="left", va="center", color=INK2)
    for n, (_, tid, gb, db) in enumerate(cand):
        win = probe_window(tid)
        text, edited = lab.at[tid, "text"], pairs.at[tid, "edited_text"]
        cv.textpx(x0, y + 14, f"({'abc'[n]}) {tid}: '{text}' edited to '{edited}' (one glyph); blur, noise, shift, JPEG matched to the MSE of the edit (JPEG: nearest quality; values below).", fontsize=7.5, ha="left", va="center")
        yy = y + 40
        for k, (sub, nm) in enumerate(variants):
            x = x0 + k * (pw + gap)
            panel(cv, x, yy, zoom_to(tp_img(sub, tid, win), pw), pw, ph, border="#6e6e6e")
            ocr = {"GT": "ocr_easyocr_GT", "sem": "ocr_easyocr_sem", "blur": "ocr_easyocr_blur", "noise": "ocr_easyocr_noise", "jpeg": "ocr_easyocr_jpeg", "shift": "ocr_easyocr_shift"}[sub]
            mse = {"GT": None, "sem": "mse_sem", "blur": "mse_blur", "noise": "mse_noise", "jpeg": "mse_jpeg", "shift": "mse_shift"}[sub]
            e = em.loc[(tid, sub)]
            lines = [nm, f"OCR {pairs.at[tid, ocr]}", "MSE 0" if mse is None else f"MSE {pairs.at[tid, mse]:.1f}",
                     "LPIPS \u2013" if sub == "GT" else f"LPIPS {e['lpips_alex']:.3f}", "DISTS \u2013" if sub == "GT" else f"DISTS {e['dists']:.3f}", f"NIQE {e['niqe']:.2f}"]
            for j, ln in enumerate(lines):
                if ln:
                    cv.textpx(x + pw / 2, yy + ph + 24 + j * 46, ln, fontsize=7, ha="center", va="center", color=INK if j else INK, fontweight="bold" if j == 0 else "normal")
        yy += ph + 6 * 46 + 30
        cols = ["lr"] + models
        for k, m in enumerate(cols):
            x = x0 + k * (pw + gap)
            if m == "lr":
                panel(cv, x, yy, zoom_to(tp_lr(tid, win), pw), pw, ph, border="#6e6e6e")
                cv.textpx(x + pw / 2, yy + ph + 24, "LR input", fontsize=7, ha="center", va="center", fontweight="bold")
                cv.textpx(x + pw / 2, yy + ph + 24 + 46, "(nearest neighbour)", fontsize=7, ha="center", va="center", color=INK2)
                continue
            panel(cv, x, yy, zoom_to(tp_sr(m, tid, win), pw), pw, ph, border=FAM_COL[FAMILY[m]], lw=0.9)
            label_model(cv, x + pw / 2, yy + ph + 24, m, fs=7)
            cer = float(T["cer_ci"].at[tid, m])
            cv.textpx(x + pw / 2, yy + ph + 24 + 46, f"OCR “{pred_str(T, tid, m)}”", fontsize=7, ha="center", va="center", color=INK)
            cv.textpx(x + pw / 2, yy + ph + 24 + 92, f"CER {cer:.2f}", fontsize=7, ha="center", va="center", color=INK2)
        y += block_h
    note(name, "Rows: probe images in the test split with a ground truth of category sign (a real signage word), a usable edit pair (EasyOCR reads GT, edit and corruptions as expected) and an "
               "ink width of at most 96 px, in which EasyOCR reads the GT and the HAT-L output exactly, at least one GAN output (BSRGAN or Real-ESRGAN) is read as a non-word and at "
               "least one diffusion output (SeeSR or SD-x4) is misread; most such outputs first, then lowest identifier. Window 112 x 56 px centred on the ink box (nearest-neighbour x3; "
               "the LR crop is enlarged x12). OCR = EasyOCR, CER case-insensitive. Metric values of the edit pair from textprobe_edit_metrics_per_image.csv.")
    return finish(cv, H_PX, name)


def sfig_qual_textprobe(page: int):
    name = f"sfig_qual_textprobe_{page}"
    main3 = {t[1] for t in probe_candidates(("sign",))[:3]}
    seq = probe_gallery(main3, 18)
    items = [(0, i, None, None) for i in seq[9 * (page - 1): 9 * page]]
    lab, pairs, em = probe_tables()
    T = ocr_tables()
    pw, ph, gap, x0 = 336, 168, 24, 12
    models = ["bicubic", "hat_l", "esrgan", "realesrgan", "seesr", "osediff", "sd_x4"]
    row_h = ph + 3 * 46 + 36
    H_PX = 12 + 40 + len(items) * row_h
    cv = PxCanvas(H_PX)
    cols = ["hr"] + models
    for k, m in enumerate(cols):
        x = x0 + k * (pw + gap)
        if m == "hr":
            cv.textpx(x + pw / 2, 30, "Ground truth", fontsize=7.5, ha="center", va="center")
        else:
            label_model(cv, x + pw / 2, 30, m, fs=7.5)
    y = 52
    for n, (_, tid, gb, db) in enumerate(items):
        win = probe_window(tid)
        for k, m in enumerate(cols):
            x = x0 + k * (pw + gap)
            panel(cv, x, y, zoom_to(tp_sr(m, tid, win), pw), pw, ph, border=FAM_COL[FAMILY[m]] if m != "hr" else "#6e6e6e", lw=0.9 if m != "hr" else 0.5)
            if m == "hr":
                cv.textpx(x + pw / 2, y + ph + 24, f"{tid}", fontsize=7, ha="center", va="center", fontweight="bold")
                cv.textpx(x + pw / 2, y + ph + 24 + 46, f"“{lab.at[tid, 'text']}”", fontsize=7, ha="center", va="center", color=INK)
            else:
                cer = float(T["cer_ci"].at[tid, m])
                cv.textpx(x + pw / 2, y + ph + 24, f"OCR “{pred_str(T, tid, m)}”", fontsize=7, ha="center", va="center", color=INK)
                cv.textpx(x + pw / 2, y + ph + 24 + 46, f"CER {cer:.2f}", fontsize=7, ha="center", va="center", color=INK2)
        y += row_h
    return finish(cv, H_PX, name)


# ======================================================================================================================
# reference-flaw illustration and selection failures
# ======================================================================================================================
def lpips_pair(ds, models=("hat_l", "esrgan")):
    """LPIPS / DISTS / PSNR-Y of the outputs against the clean reference (metrics_bench) and the blurred sigma 1.5 reference (gtflaw)."""
    out = {}
    for m in models:
        c = pd.read_csv(RES / "metrics_bench" / f"{m}__{ds}.csv", dtype={"image_id": str}).set_index("image_id")
        b = pd.read_csv(RES / "gtflaw" / f"fr__{m}__blur1.5__{ds}.csv", dtype={"image_id": str}).set_index("image_id")
        out[m] = (c, b)
    return out


def flip_image(ds="urban100"):
    """Image on which the LPIPS order of HAT-L and ESRGAN reverses between the clean and the blurred (sigma 1.5) reference, with the largest smaller gap; privacy skips applied."""
    t = lpips_pair(ds)
    best = None
    for iid in t["hat_l"][0].index:
        if (ds, iid) in PRIVACY_SKIP or iid not in t["esrgan"][1].index or iid not in t["hat_l"][1].index:
            continue
        dc = t["hat_l"][0].at[iid, "lpips_alex"] - t["esrgan"][0].at[iid, "lpips_alex"]
        db = t["hat_l"][1].at[iid, "lpips_alex"] - t["esrgan"][1].at[iid, "lpips_alex"]
        if dc * db < 0:
            sc = min(abs(dc), abs(db))
            if best is None or sc > best[0]:
                best = (sc, iid)
    return best[1] if best else "img_022"


def sfig_qual_flaw():
    name = "sfig_qual_flaw"
    ds = "urban100"
    iid = flip_image(ds)
    crop, pxw, gap = 98, 392, 20
    hr = load(hr_path(ds, iid))
    outs = {m: load(sr_path(m, ds, iid)) for m in ("hat_l", "esrgan")}
    wy, wx = best_window(outs["hat_l"], outs["esrgan"], crop)
    sl = (slice(wy, wy + crop), slice(wx, wx + crop))
    flaws = [("clean", "clean reference"), ("jpeg70", "JPEG q70"), ("jpeg30", "JPEG q30"), ("noise4", "noise \u03c34"), ("noise8", "noise \u03c38"), ("blur0.6", "blur \u03c30.6"),
             ("blur1.5", "blur \u03c31.5"), ("mix", "mixture")]
    ncol = 4
    xs = (W_PX - (ncol * pxw + (ncol - 1) * gap)) // 2
    H_PX = 12 + 40 + 2 * (pxw + 56) + 50 + 40 + (pxw + 24 + 5 * 46) + 16
    cv = PxCanvas(H_PX)
    cv.textpx(xs, 26, f"(a) {PRETTY_DS[ds]} {iid}: the clean reference and the seven flawed references ({crop}\u00d7{crop} px crop, enlarged \u00d74).",
              fontsize=7.5, ha="left", va="center")
    y = 52
    for i, (f, nm) in enumerate(flaws):
        r_, c_ = divmod(i, ncol)
        arr = hr if f == "clean" else load(flaw_path(f, ds, iid))
        x = xs + c_ * (pxw + gap)
        yy = y + r_ * (pxw + 56)
        panel(cv, x, yy, zoom_to(arr[sl], pxw), pxw, border="#6e6e6e")
        cv.textpx(x + pxw / 2, yy + pxw + 24, nm, fontsize=7, ha="center", va="center", fontweight="bold")
    y += 2 * (pxw + 56) + 24
    t = lpips_pair(ds)
    cv.textpx(xs, y + 14, "(b) Two outputs scored against the clean and the blurred reference: the LPIPS order reverses.", fontsize=7.5, ha="left", va="center")
    y += 40
    panels = [("hat_l", 0), ("esrgan", 0), ("hat_l", 1), ("esrgan", 1)]
    for i, (m, which) in enumerate(panels):
        x = xs + i * (pxw + gap)
        panel(cv, x, y, zoom_to(outs[m][sl], pxw), pxw, border=FAM_COL[FAMILY[m]], lw=0.9)
        label_model(cv, x + pxw / 2, y + pxw + 24, m, fs=7)
        d = t[m][which].loc[iid]
        cv.textpx(x + pxw / 2, y + pxw + 24 + 46, "reference: " + ("clean" if which == 0 else "blurred \u03c31.5"), fontsize=7, ha="center", va="center", color=INK2)
        cv.textpx(x + pxw / 2, y + pxw + 24 + 92, f"LPIPS {d['lpips_alex']:.3f}", fontsize=7, ha="center", va="center", color=INK, fontweight="bold")
        cv.textpx(x + pxw / 2, y + pxw + 24 + 138, f"DISTS {d['dists']:.3f}", fontsize=7, ha="center", va="center", color=INK)
        cv.textpx(x + pxw / 2, y + pxw + 24 + 184, f"PSNR-Y {d['psnr_y']:.1f} dB", fontsize=7, ha="center", va="center", color=INK2)
    note(name, f"Image chosen by rule: Urban100 core image on which the LPIPS order of HAT-L and ESRGAN reverses between the clean and the blurred (sigma 1.5) reference, with the largest "
               f"smaller gap of the two; chosen: {iid}. Flawed references from $SRQ_SCR/data_flaw; values from metrics_bench/ and gtflaw/.")
    return finish(cv, H_PX, name)


def selection_failures(n_per_metric=2):
    """For six no-reference metrics: probe images (test split, GT read exactly) where the output that the metric ranks best is misread while the PSNR choice is read exactly;
    largest CER of the metric's pick first, then lowest id; an image is used for one metric only (metrics in the order NIQE, BRISQUE, MUSIQ, QualiCLIP, ARNIQA, CLIP-IQA+)."""
    T = ocr_tables()
    lab, pairs, _ = probe_tables()
    tests = [i for i in T["exact_ci"].index if lab.at[i, "split"] == "test" and T["exact_ci"].at[i, "hr"] == 1 and int(lab.at[i, "has_natural_bg"]) == 0]
    mets = {}
    for m in ALL_MODELS:
        d = pd.read_csv(RES / "metrics_textprobe" / f"{m}__textprobe.csv").set_index("image_id")
        mets[m] = d
    out = {}
    used = set()
    for key, sgn in (("niqe", -1), ("brisque", -1), ("musiq", 1), ("qualiclip", 1), ("arniqa", 1), ("clipiqa_plus", 1)):
        rows = []
        for i in tests:
            sc = {m: sgn * float(mets[m].at[i, key]) for m in ALL_MODELS if i in mets[m].index}
            pick = max(sc, key=lambda m: (sc[m], m))
            psnr_pick = max(ALL_MODELS, key=lambda m: (float(mets[m].at[i, "psnr_y"]) if "psnr_y" in mets[m].columns and not np.isnan(mets[m].at[i, "psnr_y"]) else -1e9, m))
            cer_pick = float(T["cer_ci"].at[i, pick]); cer_psnr = float(T["cer_ci"].at[i, psnr_pick])
            if cer_pick >= 0.25 and cer_psnr == 0 and i not in used:
                rows.append((-cer_pick, i, pick, psnr_pick))
        rows.sort()
        out[key] = rows[:n_per_metric]
        used.update(r[1] for r in out[key])
    return out


def sfig_qual_selection():
    name = "sfig_qual_selection"
    fails = selection_failures(1)
    lab, pairs, _ = probe_tables()
    T = ocr_tables()
    pw, ph, gap = 560, 280, 50
    x0 = (W_PX - (4 * pw + 3 * gap)) // 2
    n_rows = sum(len(v) for v in fails.values())
    row_h = ph + 2 * 46 + 52
    H_PX = 12 + 56 + n_rows * row_h
    cv = PxCanvas(H_PX)
    heads = ["Ground truth", "Output selected by the metric", "Output selected by PSNR-Y", "Oracle (lowest CER)"]
    for k, h in enumerate(heads):
        cv.textpx(x0 + k * (pw + gap) + pw / 2, 32, h, fontsize=7.5, ha="center", va="center")
    y = 56
    for key, rows in fails.items():
        for (negcer, tid, pick, psnr_pick) in rows:
            win = probe_window(tid)
            orc = min(ALL_MODELS, key=lambda m: (float(T["cer_ci"].at[tid, m]), m))
            panel(cv, x0, y, zoom_to(tp_sr("hr", tid, win), pw), pw, ph)
            cv.textpx(x0 + pw / 2, y + ph + 24, f"{tid} \u201c{lab.at[tid, 'text']}\u201d", fontsize=7, ha="center", va="center")
            cv.textpx(x0 + pw / 2, y + ph + 24 + 46, f"selector: {mname(key)}", fontsize=7, ha="center", va="center", color=INK2, fontweight="bold")
            for k, m in enumerate((pick, psnr_pick, orc)):
                x = x0 + (k + 1) * (pw + gap)
                panel(cv, x, y, zoom_to(tp_sr(m, tid, win), pw), pw, ph, border=FAM_COL[FAMILY[m]], lw=0.9)
                label_model(cv, x + pw / 2, y + ph + 24, m, fs=7)
                cv.textpx(x + pw / 2, y + ph + 24 + 46, f"OCR \u201c{pred_str(T, tid, m)}\u201d, CER {float(T['cer_ci'].at[tid, m]):.2f}", fontsize=7, ha="center", va="center", color=INK)
            y += row_h
    note(name, "For each of six no-reference metrics: among the test-split probe images whose ground truth EasyOCR reads exactly, the image on which the output ranked best by the metric "
               "has CER >= 0.25 while the output ranked best by PSNR-Y is read exactly; the image with the largest CER of the metric's pick (ties: lowest identifier). Oracle = output with the lowest CER (ties: first by model name).")
    return finish(cv, H_PX, name)


ASSETS_META = None
FIGS = {"fig_qual_benchmark": fig_qual_benchmark, "fig_qual_textprobe": fig_qual_textprobe,
        "sfig_qual_benchmark_1": lambda: sfig_qual_benchmark(1), "sfig_qual_benchmark_2": lambda: sfig_qual_benchmark(2),
        "sfig_qual_benchmark_3": lambda: sfig_qual_benchmark(3), "sfig_qual_benchmark_4": lambda: sfig_qual_benchmark(4),
        "sfig_qual_textprobe_1": lambda: sfig_qual_textprobe(1), "sfig_qual_textprobe_2": lambda: sfig_qual_textprobe(2),
        "sfig_qual_flaw": sfig_qual_flaw, "sfig_qual_selection": sfig_qual_selection}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    todo = a.only.split(",") if a.only else list(FIGS)
    for n in todo:
        FIGS[n]()
    print("\n".join(QA_LOG) if QA_LOG else "QA: no issues")
    print(json.dumps({k: v for k, v in NOTES.items()}, indent=1)[:200])


if __name__ == "__main__":
    main()
