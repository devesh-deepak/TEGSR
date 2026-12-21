#!/usr/bin/env python
"""make_figures.py -- the data figures of the Displays version (vector PDF, TrueType fonts embedded), written into article/.

Run (CPU only):
    cd code
    CUDA_VISIBLE_DEVICES= python -I make_figures.py [--only fig_pd_plane,fig_profile]

Rules followed (same as code/make_figures.py, which this file replaces for the article)
* every plotted number is read from results/*.csv|json exactly as before; nothing is typed;
* natural size = placed size: the wide figures are exactly 520.1 bp (= \\textwidth) wide, so includegraphics[width=\\textwidth] is a 1:1 placement;
* all text >= 7 pt and <= 9.5 pt at that size (checked for every text object), Liberation Sans (Arial metrics);
* colour system of the study: family colours + marker shapes, grey/violet metric-class accents, blue-grey-red diverging maps.
Names of the old figures: fig_gtflaw -> fig_reference_flaw, fig_halluc -> fig_semantic_blindness, fig_tau_heatmap -> sfig_tau_heatmap.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_common import *  # noqa: F401,F403,E402
from fig_common import (Canvas, rd, save, style_axes, note, SRC, QA_LOG, SIZES, NOTES, WIDE, COL, INK, INK2, GRID, DARK, VIOLET, BLUE, RED,  # noqa: E402
                        FAM_COL, FAM_MK, FAM_MS, FAM_NAME, CMAP, FAMILY, PRETTY, PRETTY_METRIC, DATASET_PRETTY, mname, metric_class,
                        CLS, cls_kw, cls_legend_handles, fam_kw, fam_legend_handles, place_labels, staircase, draw_heatmap_vector, lum, esc,
                        plt, np, pd, Line2D, OUT, RES, OUTCSV, MM, d_chip)
import matplotlib.ticker  # noqa: E402
from matplotlib.transforms import ScaledTranslation  # noqa: E402


def better_arrows(ax, h_mm, ylab_x=-0.1, xoff_mm=6.6):
    """'better' arrows next to the axis labels (x: right end of the label line; y: upper end), axes-fraction coordinates."""
    ap = dict(arrowstyle="-|>", lw=0.8, color=INK2, mutation_scale=6, shrinkA=0, shrinkB=0)
    yy = -xoff_mm / h_mm
    ax.annotate("", xy=(1.0, yy), xytext=(0.87, yy), xycoords="axes fraction", arrowprops=ap, annotation_clip=False)
    ax.text(0.86, yy, "better", transform=ax.transAxes, ha="right", va="center", fontsize=7, color=INK2, clip_on=False)
    ax.annotate("", xy=(ylab_x, 1.0), xytext=(ylab_x, 0.88), xycoords="axes fraction", arrowprops=ap, annotation_clip=False)
    ax.text(ylab_x, 0.865, "better", transform=ax.transAxes, ha="center", va="top", fontsize=7, color=INK2, rotation=90, clip_on=False)


# ======================================================================================================================
# fig_pd_plane
# ======================================================================================================================
FRONTS: dict = {}


def fig_pd_plane():
    name = "fig_pd_plane"
    m = rd("bench_model_means.csv")
    m["name"] = m["model"].map(PRETTY)
    n_models = len(m)
    bm = rd("bench_master.csv", usecols=["dataset", "image_id"])
    n_img = bm.drop_duplicates().shape[0]
    SRC[name] = ["bench_model_means.csv", "bench_master.csv (image count only)"]
    pi_all = rd("bench_master.csv", usecols=["model", "pi"]).groupby("model")["pi"].count()
    note(name, f"PI is available for {int((pi_all > 0).sum())} of {len(pi_all)} models in bench_master.csv (missing for "
               f"{', '.join(PRETTY[k] for k in pi_all.index[pi_all == 0])}), so panel (b) uses NIQE (all models, all images) instead of PI.")
    W, H = WIDE, 84.0
    cv = Canvas(W, H)
    specs = [
        dict(x="psnr_y", y="musiq", xl="PSNR-Y (dB)", yl="MUSIQ", dx=+1, dy=+1, l=14.0, w=72.0, letter="a", tl=1.0,
             title="PSNR-Y against MUSIQ", sub=f"{n_models} models, mean over {n_img} images", ylx=-0.105),
        dict(x="lpips_alex", y="niqe", xl="LPIPS (AlexNet, reversed)", yl="NIQE (reversed)", dx=-1, dy=-1, l=107.0, w=72.0,
             letter="b", tl=94.0, title="LPIPS against NIQE", sub="same models and images", ylx=-0.118),
    ]
    b, h = 20.0, 55.0
    for sp in specs:
        ax = cv.ax(sp["l"], b, sp["w"], h)
        xs, ys = m[sp["x"]].to_numpy(), m[sp["y"]].to_numpy()
        px = 0.075 * (xs.max() - xs.min()); py = 0.075 * (ys.max() - ys.min())
        xl = (xs.min() - px, xs.max() + px * 1.6); yl = (ys.min() - py, ys.max() + py * 1.6)
        if sp["dx"] < 0:
            xl = (xs.max() + px, xs.min() - px * 1.6)
        if sp["dy"] < 0:
            yl = (ys.max() + py, ys.min() - py * 1.6)
        ax.set_xlim(*xl); ax.set_ylim(*yl)
        style_axes(ax, "both")
        gxl = tuple(sorted([sp["dx"] * v for v in xl]))
        gyl = tuple(sorted([sp["dy"] * v for v in yl]))
        sx, sy, idx = staircase(xs, ys, sp["dx"], sp["dy"], gxl, gyl)
        ax.plot(sx, sy, color=INK, lw=0.8, zorder=2, solid_joinstyle="miter")
        sp["stair"] = (sx, sy)
        FRONTS[sp["letter"]] = [str(m["model"].iloc[i_]) for i_ in idx]
        for fam in ("interpolation", "regression", "gan", "diffusion"):
            mm_ = m[m["family"] == fam]
            ax.plot(mm_[sp["x"]], mm_[sp["y"]], **fam_kw(fam))
        ax.set_xlabel(sp["xl"]); ax.set_ylabel(sp["yl"])
        ax.yaxis.set_label_coords(sp["ylx"], 0.34)
        better_arrows(ax, h, ylab_x=sp["ylx"])
        sp["ax"], sp["xs"], sp["ys"] = ax, xs, ys
    for sp in specs:
        ax = sp["ax"]
        sx_, sy_ = sp["stair"]
        segs = [(ax.transData.transform((sx_[k], sy_[k])), ax.transData.transform((sx_[k + 1], sy_[k + 1]))) for k in range(len(sx_) - 1)]
        # panel (a): the four bicubic-trained regression networks lie within 2 mm of each other, so their labels form a comb below
        # the cluster (right-aligned at the marker, leader straight up); everything else is placed by the search.
        names = list(m["name"])
        fixed = {}
        if sp["letter"] == "a":
            fixed = {names.index("EDSR"): (-3.8, -5.2), names.index("RRDB-PSNR"): (-7.8, -8.8),
                     names.index("Swin2SR"): (-5.6, -12.4), names.index("SwinIR-M"): (-6.2, -16.0)}
        place_labels(ax, sp["xs"], sp["ys"], names, segments_px=segs, fixed=fixed)
        cv.title(sp["tl"], H - 1.0, sp["letter"], sp["title"], sp["sub"])
    cv.fig.legend(handles=fam_legend_handles(pareto=True), loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0), columnspacing=1.8,
                  handlelength=1.4, borderaxespad=0.3)
    note(name, "Pareto front = non-dominated models (both coordinates better-or-equal and one strictly better); in (b) one model (ESRGAN) "
               "has the lowest LPIPS and the lowest NIQE, so its front is a single corner.")
    (OUTCSV / "figure_texts").mkdir(parents=True, exist_ok=True)
    json.dump(FRONTS, open(OUTCSV / "figure_texts" / "fig_pd_plane_fronts.json", "w"))
    save(cv, name)


# ======================================================================================================================
# fig_human_forest  (D1)
# ======================================================================================================================
GROUPS = [("frpix", "Pixel / structural FR"), ("frlearn", "Learned FR"), ("sim", "Similarity"), ("nr", "No-reference"),
          ("vlm", "Vision-language"), ("comp", "Composite")]


def metric_group(m: str) -> str:
    c = metric_class(m)
    if c == "frdeep":
        return "sim" if m in ("dino_sim_hr", "dino_dense_hr", "clip_sim_hr", "lr_cons_psnr", "dino_sim_lr") else "frlearn"
    return c


def fig_human_forest():
    name = "fig_human_forest"
    h = rd("human_alignment.csv")
    h = h[(h.split == "all") & h.srcc.notna()]
    SRC[name] = ["human_alignment.csv (split == all; columns metric, srcc, srcc_lo, srcc_hi, leak, n, n_contents)"]
    panels = ["sriqa_bench", "disrqad", "pipal"]
    # shared row order: metric group first, then mean SRCC over the datasets in which the weights did not see the data
    h = h.assign(grp=h.metric.map(metric_group))
    g_idx = {g: i for i, (g, _) in enumerate(GROUPS)}
    mean = h[~h.leak.astype(bool) & h.dataset.isin(panels)].groupby("metric").srcc.mean()
    rows = sorted(h[h.dataset.isin(panels)].metric.unique(), key=lambda m_: (g_idx[metric_group(m_)], -mean.get(m_, -9.0), m_))
    n_rows = len(rows)
    W = WIDE
    pitch = 3.45
    top, bot = 13.0, 17.5
    H = top + n_rows * pitch + bot
    cv = Canvas(W, H)
    lab_w, gap = 25.0, 3.2
    plot_w = (W - 0.6 - lab_w - 2 * gap - 1.4) / 3
    ah = n_rows * pitch
    xlim = (-0.52, 0.92)
    y_of = {m_: i for i, m_ in enumerate(rows)}
    grp_rows = {}
    for m_ in rows:
        grp_rows.setdefault(metric_group(m_), []).append(y_of[m_])
    axes = {}
    for k, ds in enumerate(panels):
        l = 0.6 + lab_w + k * (plot_w + gap)
        ax = cv.ax(l, bot, plot_w, ah)
        ax.set_xlim(*xlim); ax.set_ylim(n_rows - 0.5, -0.5)
        style_axes(ax, "x", spines=("bottom",))
        ax.set_xticks([-0.4, 0, 0.4, 0.8]); ax.set_xticklabels(["\u22120.4", "0", "0.4", "0.8"])
        for gi, (g, _) in enumerate(GROUPS):
            if g in grp_rows and gi % 2 == 0:
                ax.axhspan(min(grp_rows[g]) - 0.5, max(grp_rows[g]) + 0.5, color="#f3f3f3", zorder=0, lw=0)
        ax.axvspan(xlim[0], 0, color="#fbeceb", zorder=0, lw=0)
        ax.axvline(0, color=INK, lw=0.7, zorder=1)
        ax.text(0.0, -0.066, "\u2190 disagrees", transform=ax.transAxes, ha="left", va="center", fontsize=7, color=INK2)
        ax.text(1.0, -0.066, "agrees \u2192", transform=ax.transAxes, ha="right", va="center", fontsize=7, color=INK2)
        d = h[h.dataset == ds].set_index("metric")
        for m_ in rows:
            if m_ not in d.index:
                continue
            r = d.loc[m_]
            c = metric_class(m_)
            leak = bool(r.leak)
            kw = cls_kw(c, hollow=True if leak else None)
            i = y_of[m_]
            ax.plot([r.srcc_lo, r.srcc_hi], [i, i], color=CLS[c]["color"], lw=0.8, zorder=3, solid_capstyle="butt")
            ax.plot([r.srcc], [i], **kw)
            if leak:
                ax.text(r.srcc_hi + 0.03, i, "\u2020", fontsize=7, ha="left", va="center", color=INK2)
        ax.set_yticks(range(n_rows))
        ax.set_yticklabels([mname(m_) for m_ in rows] if k == 0 else [], color=INK)
        ax.tick_params(axis="y", length=0, pad=2.0)
        ax.set_xlabel("SRCC (95% CI)")
        axes[ds] = (l, ax, d)
        n_img, n_con = int(d.n.max()), int(d.n_contents.max())        # largest n over the metrics of the panel; checked against human_data_summary.csv in audit_figure_claims.py
        cv.title(l - (lab_w if k == 0 else 0) * 0, H - 1.0, "abc"[k], DATASET_PRETTY[ds], f"{n_img:,} images, {n_con:,} contents")
    # panel (b) has no reference images: say so in the blank block of the full-reference rows
    l_b, ax_b, d_b = axes["disrqad"]
    blank = [y_of[m_] for m_ in rows if metric_group(m_) == "frlearn"]
    ax_b.text(0.50, (min(blank) + max(blank)) / 2, "no reference images,\nfull-reference metrics\nnot applicable", fontsize=7, color=INK2, ha="center",
              va="center", linespacing=1.15)
    from matplotlib.legend_handler import HandlerTuple
    _h = cls_legend_handles(leak=False)
    _leak = (Line2D([], [], marker="o", ms=4.8, mfc="white", mec=DARK, mew=0.9, ls="none"), Line2D([], [], marker="s", ms=4.4, mfc="white", mec=DARK, mew=0.9, ls="none"))
    _lab = [h_.get_label() for h_ in _h] + ["hollow marker with \u2020: weights fitted on this dataset"]
    cv.fig.legend(handles=_h + [_leak], labels=_lab, handler_map={tuple: HandlerTuple(ndivide=None, pad=1.0)}, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), columnspacing=1.6,
                  handlelength=2.3, borderaxespad=0.1, labelspacing=0.5)
    d_chip(cv, "D1")
    note(name, "Rows are shared by the three panels: metric group first (pixel/structural FR, learned FR, similarity, no-reference, vision-language, composite), then the mean SRCC "
               "over the datasets whose metric weights did not see that dataset (descending). Hollow marker + dagger = the metric's published weights were trained on this "
               "dataset (leak flag of human_alignment.csv; MANIQA-PIPAL and TOPIQ-FR-PIPAL on PIPAL). 'NTIRE-25 NR part' = the four no-reference terms of the NTIRE-25 composite "
               "(ntire25_nr); 'NTIRE-25 score' = the full composite (ntire25_img). SRCC is computed on the sign-oriented score (higher = better).")
    save(cv, name)


# ======================================================================================================================
# fig_reference_flaw  (D2)
# ======================================================================================================================
FLAW_LABEL = {"jpeg70": "JPEG\nq70", "jpeg30": "JPEG\nq30", "noise4": "noise\n\u03c34", "noise8": "noise\n\u03c38", "blur0.6": "blur\n\u03c30.6",
              "blur1.5": "blur\n\u03c31.5", "mix": "mixed"}
FLAW_SHORT = {"jpeg30": "JPEG q30", "noise8": "noise \u03c38", "blur0.6": "blur \u03c30.6", "mix": "mixed"}


def fig_reference_flaw():
    name = "fig_reference_flaw"
    g = rd("gtflaw_rank_prr.csv")
    comp = rd("gtflaw_composite_prr.csv")
    ev = rd("gtflaw_human_evidence.csv")
    SRC[name] = ["gtflaw_rank_prr.csv", "gtflaw_human_evidence.csv", "robust_gtflaw.csv (validation of panel b)",
                 "results/robust_gtflaw_ci.csv (make_d2_intervals.py: rates WITHOUT bicubic pairs, 95 % image-bootstrap intervals, seed noise floor)"]
    n_mod, n_img = int(g.n_models.iloc[0]), int(g.n_images.iloc[0])
    cpath = OUTCSV / "robust_gtflaw_ci.csv"
    if not cpath.exists():
        import make_d2_intervals
        make_d2_intervals.main()
    ci = pd.read_csv(cpath)
    frate = ci[ci.kind == "flaw_rate"].set_index(["metric", "flaw"])
    floor_ci = ci[ci.kind == "seed_noise_floor_flaw_models"].set_index("metric")        # like-for-like floor: 18 pairs (LDM-SR, SD-x4, SeeSR x six non-diffusion models)
    W, H = WIDE, 90.0
    cv = Canvas(W, H)
    top = 17.0
    # ---------------------------------------------------------------- (a) heat map (vector)
    metrics = ["psnr_y", "ssim_y", "ms_ssim", "lpips_alex", "dists", "topiq_fr"]
    flaws = ["jpeg70", "jpeg30", "noise4", "noise8", "blur0.6", "blur1.5", "mix"]
    mat = np.array([[g[(g.metric == m_) & (g.flaw == f)].tau_models.iloc[0] for f in flaws] for m_ in metrics])
    la, wa, ha_ = 15.5, 49.0, 6 * 7.4
    ba = H - top - ha_
    axa = cv.ax(la, ba, wa, ha_)
    draw_heatmap_vector(axa, mat, [mname(m_) for m_ in metrics], [FLAW_LABEL[f] for f in flaws], fmt_min=-9, fs=7, hair=0.7)
    axa.xaxis.tick_bottom()
    axa.tick_params(axis="x", pad=2.0, length=0); axa.tick_params(axis="y", pad=2.0, length=0)
    cax = cv.ax(la + 6.0, 7.0, wa - 12.0, 2.4)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-1, 1))
    cb = plt.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-1, 0, 1]); cb.set_ticklabels(["\u22121", "0", "1"]); cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=7, color="#a0a0a0", pad=1.5)
    cb.set_label("Kendall \u03c4, clean vs. flawed reference", fontsize=7, labelpad=1.0)
    for i_, r_ in enumerate(mat):
        for j_, v_ in enumerate(r_):
            if v_ < -0.5:
                axa.add_patch(plt.Rectangle((j_, i_), 1, 1, fill=False, ec=INK, lw=1.3, zorder=6))
    d_chip(cv, "D2", y_top_mm=4.4)
    cv.title(1.0, H - 1.0, "a", "Ranking under a flawed reference", f"{n_mod} models, {n_img} images, 1 = ranking unchanged")
    # ---------------------------------------------------------------- (b) grouped lollipops
    rows = [("psnr_y", "PSNR"), ("ssim_y", "SSIM"), ("lpips_alex", "LPIPS"), ("dists", "DISTS"), ("S0", "NTIRE-25\ncomposite"), ("F", "Fidelity block\nof NTIRE-25"),
            ("N", "NR block of\nNTIRE-25")]
    fl_b = ["mix", "blur0.6", "noise8", "jpeg30"]
    lb, wb, bb = 99.0, 40.0, 14.0
    hb = H - top - bb
    axb = cv.ax(lb, bb, wb, hb)
    sub_pitch, grp_gap = 1.0, 0.9
    ypos, yt, ylab = {}, [], []
    y = 0.0
    for key, lab_ in rows:
        for j, f in enumerate(fl_b):
            ypos[(key, f)] = y + j * sub_pitch
        yt.append(y + (len(fl_b) - 1) * sub_pitch / 2); ylab.append(lab_)
        y += len(fl_b) * sub_pitch + grp_gap
    axb.set_ylim(y - grp_gap + 0.45, -0.95)
    axb.set_xlim(0, 0.6)
    style_axes(axb, "x", spines=("bottom",))
    mk_b = {"mix": ("o", 3.7), "blur0.6": ("s", 3.4), "noise8": ("^", 4.0), "jpeg30": ("D", 3.1)}
    for gi, (key, lab_) in enumerate(rows):
        y0_, y1_ = ypos[(key, fl_b[0])] - 0.5, ypos[(key, fl_b[-1])] + 0.5
        if gi % 2 == 0:
            axb.axhspan(y0_ - 0.05, y1_ + 0.05, color="#f3f3f3", zorder=0, lw=0)
        fr_ = floor_ci.loc[key]
        axb.fill_betweenx([y0_, y1_], fr_.lo, fr_.hi, color="#d6d6d6", zorder=1, lw=0)               # 95 % image-bootstrap interval of the seed noise floor
        axb.plot([fr_.rate] * 2, [y0_, y1_], color=INK, lw=0.7, ls=(0, (2.2, 1.6)), zorder=3)
        for f in fl_b:
            r_ = frate.loc[(key, f)]                                                                      # cross-family pairs WITHOUT the bicubic model, as in Table 7
            axb.plot([0, r_.rate], [ypos[(key, f)]] * 2, color="#b5b5b5", lw=0.5, zorder=2)
            axb.plot([r_.lo, r_.hi], [ypos[(key, f)]] * 2, color=INK, lw=0.7, zorder=3, solid_capstyle="butt")
            axb.plot([r_.rate], [ypos[(key, f)]], marker=mk_b[f][0], ms=mk_b[f][1], mfc=INK, mec="white", mew=0.3, ls="none", zorder=4, clip_on=False)
    axb.set_yticks(yt); axb.set_yticklabels(ylab, color=INK, linespacing=1.05)
    axb.tick_params(axis="y", length=0, pad=3.0)
    axb.set_xlabel("Cross-family reversal rate")
    axb.set_xticks([0, 0.2, 0.4, 0.6]); axb.set_xticklabels(["0", "20%", "40%", "60%"])
    hs = [Line2D([], [], marker=mk_b[f][0], ms=mk_b[f][1], mfc=INK, mec="white", mew=0.3, ls="none", label=FLAW_SHORT[f]) for f in fl_b]
    hs.append(Line2D([], [], color=INK, lw=0.7, ls=(0, (2.2, 1.6)), label="noise floor"))
    axb.legend(handles=hs, loc="upper right", bbox_to_anchor=(1.0, 1.0), handletextpad=0.4, labelspacing=0.3, borderaxespad=0.1, handlelength=1.5)
    axb.text(0.6, ypos[("N", fl_b[1])] + 0.5, "0 by construction,\nNR scores ignore\nthe reference", fontsize=7, ha="right", va="center", color=INK2, linespacing=1.15)
    cv.title(70.0, H - 1.0, "b", "Reversals between families", "share of cross-family model-pair orders that flip,\nbicubic pairs excluded; whiskers: 95 % intervals,\ndashed and band: seed noise floor, 18 diffusion pairs")
    # ---------------------------------------------------------------- (c) human evidence
    ev = ev.copy()
    ev["label"] = ev.dataset.map(lambda s_: DATASET_PRETTY.get(s_) or s_.replace("rqi/", "RQI "))
    ev = ev.sort_values("share_gt_not_best", ascending=False).reset_index(drop=True)
    lc, wc, bc = 158.0, 22.0, 14.0
    axc = cv.ax(lc, bc, wc, H - top - bc)
    axc.set_xlim(0, 0.6); axc.set_ylim(len(ev) - 0.35, -0.65)
    style_axes(axc, "x", spines=("bottom",))
    axc.barh(range(len(ev)), ev.share_gt_not_best, height=0.42, color=INK2, zorder=3)
    for i, r in ev.iterrows():
        axc.text(r.share_gt_not_best + 0.02, i, f"{100 * r.share_gt_not_best:.0f}%", va="center", ha="left", fontsize=7, color=INK)
    axc.set_yticks(range(len(ev)))
    axc.set_yticklabels([f"{r.label}\n{int(r.n_contents)} contents" for _, r in ev.iterrows()], color=INK, linespacing=1.05)
    axc.tick_params(axis="y", length=0, pad=2.0)
    axc.set_xticks([0, 0.2, 0.4]); axc.set_xticklabels(["0", "20%", "40%"])
    axc.set_xlabel("GT is not best-rated")
    cv.title(143.0, H - 1.0, "c", "Human evidence", "share of contents in which a\nrated SR output beats the GT")
    note(name, "Panel (b): every plotted rate, for all seven rows, is the cross-family preference-reversal rate WITHOUT bicubic pairs (27 model pairs of 9 models, 139 images), "
               "read from results/robust_gtflaw_ci.csv (make_d2_intervals.py; kind flaw_rate). PSNR, SSIM, LPIPS, DISTS reproduce results/robust_gtflaw.csv "
               "(prr_cross_no_bicubic) to 1e-16; the composite rows reproduce results/gtflaw_composite_prr.csv to 1e-16 when bicubic is kept and then drop it. "
               "Whiskers = 95 % percentile image bootstrap (B = 2000, seed 0, images resampled with replacement, pooled share of flipped orderings); hidden behind the marker where narrower. "
               "Dashed line and grey band = like-for-like seed noise floor with the same interval (kind seed_noise_floor_flaw_models: seed 1 vs seed 2 of the three diffusion models of the flaw design "
               "(LDM-SR, SD-x4, SeeSR) against the six non-diffusion models, 18 model pairs, 139 images; the stored 30-pair floor of results/robust_gtflaw.csv, which adds OSEDiff and ResShift, "
               "is kind seed_noise_floor in the same CSV). Panel (a) (tau_models of results/gtflaw_rank_prr.csv) ranks all ten "
               "models including bicubic, as in the table.")
    save(cv, name)


# ======================================================================================================================
# fig_semantic_blindness  (D3)
# ======================================================================================================================
def fig_semantic_blindness():
    name = "fig_semantic_blindness"
    e = rd("textprobe_edit_metric_response.csv")
    e = e[(e.subset == "keep_easy") & (e.variant == "pooled")].copy()
    js = json.load(open(RES / "vlm_iqa_judge_textprobe_summary.json"))
    auroc = float(js["auroc_sem_vs_all_benign"])
    d = rd("halluc_metric_detection.csv")
    d = d[d.split == "test"].copy()
    SRC[name] = ["textprobe_edit_metric_response.csv (subset keep_easy, variant pooled)", "vlm_iqa_judge_textprobe_summary.json (auroc_sem_vs_all_benign)",
                 "halluc_metric_detection.csv (split test)"]
    drop = {"psnr_y", "lr_cons_psnr", "dino_sim_lr"}
    note(name, "Panel (a) omits psnr_y, lr_cons_psnr and dino_sim_lr: PSNR-Y is computed on Y with a border shave while the benign corruptions were "
               "matched on RGB MSE (its SSI is an artefact, docs/halluc_probe_report.md caveat i), and the two LR-referenced scores respond because the "
               "one-glyph edit is visible in the LR image (caveat ii). The matched-MSE control mse_rgb is shown (0.5 by construction). All metrics are in the CSV.")
    n_judge_ids = int(js["meta"]["n_ids"])
    note(name, f"The VLM judge is plotted as AUROC of p_same separating the semantic edit from all benign variants ({n_judge_ids} test ids, no CI); SSI is the paired "
               "AUC over OCR-verified pairs - different pairs and different statistic, but the same quantity in spirit (0.5 = blind, 1 = always detects).")
    e = e[~e.metric.isin(drop)]
    n_cand = len(rd("bench_model_means.csv"))
    ea = e.sort_values("SSI", ascending=False).reset_index(drop=True)
    db = d[~d.metric.isin(["ORACLE", "RANDOM"])].sort_values("sel_cer").reset_index(drop=True)
    rand = float(d[d.metric == "RANDOM"].sel_cer.iloc[0]); orac = float(d[d.metric == "ORACLE"].sel_cer.iloc[0])
    W = WIDE
    pitch = 3.45
    top, bot = 17.0, 21.0
    n_rows = max(len(ea) + 1.7, len(db) + 0.5)
    ah = (n_rows + 1.0) * pitch
    H = top + ah + bot
    cv = Canvas(W, H)
    # ---------------------------------------------------------------- (a)
    la, wa = 27.5, 49.0
    axa = cv.ax(la, bot, wa, ah)
    axa.set_xlim(0, 1.0); axa.set_ylim(len(ea) + 0.5, -2.2)
    style_axes(axa, "x", spines=("bottom",))
    axa.axvspan(0, 0.5, color="#fbeceb", zorder=0, lw=0)
    axa.axvline(0.5, color=INK, lw=0.8, zorder=1)
    axa.axhline(-0.5, color="#c8c8c8", lw=0.5, zorder=1)
    ylabs, yt = [], []
    axa.plot([auroc], [-1.3], **cls_kw("vlm"))
    yt.append(-1.3); ylabs.append("VLM judge AUROC")
    for i, r in ea.iterrows():
        if r.metric == "mse_rgb":
            axa.plot([r.SSI_lo, r.SSI_hi], [i, i], color=INK2, lw=0.8, zorder=3)
            axa.plot([r.SSI], [i], marker="X", ms=4.8, mfc="white", mec=INK2, mew=0.9, ls="none", zorder=4)
        else:
            c = metric_class(r.metric)
            axa.plot([r.SSI_lo, r.SSI_hi], [i, i], color=CLS[c]["color"], lw=0.8, zorder=3, solid_capstyle="butt")
            axa.plot([r.SSI], [i], **cls_kw(c))
        yt.append(i); ylabs.append(mname(r.metric))
    axa.set_yticks(yt); axa.set_yticklabels(ylabs, color=INK)
    axa.tick_params(axis="y", length=0, pad=2.0)
    axa.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); axa.set_xticklabels(["0", "0.25", "0.5\nblind", "0.75", "1"])
    axa.set_xlabel("Semantic sensitivity index (SSI)", labelpad=5.0)
    axa.text(0.485, -1.95, "\u2190 edit rated better", fontsize=7, ha="right", va="center", color=INK2)
    axa.text(0.515, -1.95, "edit rated worse \u2192", fontsize=7, ha="left", va="center", color=INK2)
    cv.title(1.0, H - 1.0, "a", "Sensitivity to a one-glyph edit", f"against matched-MSE blur, noise, shift, JPEG\n{int(ea.n.iloc[0])} OCR-verified pairs, 95% CI")
    # ---------------------------------------------------------------- (b)
    lb, wb = 112.0, 69.0
    axb = cv.ax(lb, bot, wb, ah)
    axb.set_xlim(-0.004, 0.125); axb.set_ylim(len(ea) + 0.5, -2.2)
    style_axes(axb, "x", spines=("bottom",))
    axb.axvspan(rand, 0.125, color="#fbeceb", zorder=0, lw=0)
    axb.axvline(orac, color=INK, lw=0.8, zorder=1)
    axb.axvline(rand, color=INK, lw=0.8, zorder=1)
    for i, r in db.iterrows():
        c = metric_class(r.metric)
        axb.plot([r.sel_lo, r.sel_hi], [i, i], color=CLS[c]["color"], lw=0.8, zorder=3, solid_capstyle="butt")
        axb.plot([r.sel_cer], [i], **cls_kw(c))
    axb.set_yticks(range(len(db))); axb.set_yticklabels([mname(m_) for m_ in db.metric], color=INK)
    axb.tick_params(axis="y", length=0, pad=2.0)
    axb.set_xticks([0, 0.025, 0.05, 0.075, 0.1]); axb.set_xticklabels(["0", "0.025", "0.05", "0.075", "0.10"])
    axb.set_xlabel("CER of the selected output (lower is safer)", labelpad=5.0)
    axb.text(orac + 0.002, -1.45, "oracle", fontsize=7, ha="left", va="center", color=INK)
    axb.text(rand + 0.002, -1.45, "random", fontsize=7, ha="left", va="center", color=INK)
    axb.text(0.1235, -1.45, "worse than random \u2192", fontsize=7, ha="right", va="center", color=INK2)
    cv.title(83.0, H - 1.0, "b", "OCR error of the selected output", f"{int(db.n_images.iloc[0])} test images, {n_cand} candidates each, 95% CI")
    cv.fig.legend(handles=cls_legend_handles(("frpix", "frdeep", "nr", "vlm", "comp")), loc="lower center", ncol=5, bbox_to_anchor=(0.5, 0.0),
                  columnspacing=1.5, handlelength=1.0, borderaxespad=0.1)
    d_chip(cv, "D3")
    save(cv, name)


# ======================================================================================================================
# fig_fragility  (D4)
# ======================================================================================================================
def fig_fragility():
    name = "fig_fragility"
    w = rd("fragility_winners.csv")
    w = w[(w.scaling == "raw") & (w.aggregator == "arith")].sort_values("p_win", ascending=False).reset_index(drop=True)
    fw = rd("fragility_weights.csv")
    fw = fw[(fw.scaling == "raw") & (fw.aggregator == "arith")].iloc[0]
    base = str(fw.base_winner)
    rr = rd("fragility_rank_ranges.csv")
    rr = rr[rr.scaling == "raw"].sort_values("rank_base").reset_index(drop=True)
    n_models = len(rr)
    SRC[name] = ["fragility_winners.csv (raw, arith)", "fragility_weights.csv (base_winner)", "fragility_rank_ranges.csv (raw)"]
    note(name, "Random weights = Dirichlet(1) draws over the six NTIRE terms on the raw term scale (code/an_fragility.py); only models that win at least once appear in (a).")
    pitch = 3.5
    top, bot = 15.5, 11.5
    H = top + n_models * pitch + bot
    W = WIDE
    cv = Canvas(W, H)
    # ---------------------------------------------------------------- (a)
    la, wa = 17.5, 42.0
    ah = 3 * 8.0
    axa = cv.ax(la, H - top - ah, wa, ah)
    axa.set_xlim(0, 1.0); axa.set_ylim(len(w) - 0.4, -0.6)
    style_axes(axa, "x", spines=("bottom",))
    star_pos = None
    for i, r in w.iterrows():
        fam = FAMILY[r.model]
        axa.barh(i, r.p_win, height=0.46, color=FAM_COL[fam], zorder=3)
        txt = f"{r.p_win:.2f}" if r.p_win >= 0.01 else ("<0.001" if r.p_win < 0.001 else f"{r.p_win:.3f}")
        t = axa.text(r.p_win + 0.02, i, txt, va="center", ha="left", fontsize=7, color=INK)
        if r.model == base:
            cv.fig.canvas.draw()
            bb = t.get_window_extent(cv.fig.canvas.get_renderer())
            star_pos = axa.transData.inverted().transform((bb.x1 + 0.9 * cv.fig.dpi / 25.4 * 1.6, (bb.y0 + bb.y1) / 2))
    if star_pos is not None:
        axa.plot([star_pos[0]], [star_pos[1]], marker="*", ms=8.5, mfc="black", mec="white", mew=0.4, ls="none", zorder=6, clip_on=False)
    axa.set_yticks(range(len(w))); axa.set_yticklabels([PRETTY[m_] for m_ in w.model], color=INK)
    axa.tick_params(axis="y", length=0, pad=3)
    axa.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); axa.set_xticklabels(["0", "0.25", "0.5", "0.75", "1"])
    axa.set_xlabel("Probability of winning")
    n_zero = n_models - len(w)
    axa.text(1.0, len(w) - 0.52, f"{n_zero} other models never win", fontsize=7, ha="right", va="bottom", color=INK2)
    p_flip = float(fw.p_winner_changes)                       # fragility_weights.csv (raw, arith); equals 1 - p_win(base winner), checked in audit_figure_claims.py
    axa.annotate("", xy=(0.80, 0.0), xytext=(0.80, 1.0), arrowprops=dict(arrowstyle="<->", lw=0.8, color=INK2, shrinkA=0, shrinkB=0))
    axa.text(0.83, 0.5, f"winner differs from the\nequal-weight winner in\n{100 * p_flip:.0f}% of the draws", fontsize=7, ha="left", va="center", color=INK2, linespacing=1.1)
    cv.title(1.0, H - 1.0, "a", "Who wins the composite?", "NTIRE-style score, random term weights")
    kh = [Line2D([], [], marker="*", ms=8.5, mfc="black", mec="white", mew=0.4, ls="none", label="winner under the published (equal) weights")]
    cv.fig.legend(handles=kh + fam_legend_handles(), loc="lower left", ncol=1, bbox_to_anchor=(0.002, 0.012), handlelength=1.3, labelspacing=0.45, borderaxespad=0.2)
    # ---------------------------------------------------------------- (b)
    lb, wb = 99.0, 81.5
    axb = cv.ax(lb, bot, wb, n_models * pitch)
    axb.set_xlim(0.2, n_models + 0.8); axb.set_ylim(n_models - 0.4, -0.6)
    style_axes(axb, "x", spines=("bottom",))
    axb.set_xticks(range(1, n_models + 1, 2))
    for i, r in rr.iterrows():
        fam = FAMILY[r.model]
        col = FAM_COL[fam]
        axb.plot([r.rank_min, r.rank_max], [i, i], color=col, lw=1.8, solid_capstyle="round", zorder=3, alpha=0.5)
        axb.plot([r.rank_base], [i], **fam_kw(fam, zorder=5))
    axb.set_yticks(range(n_models)); axb.set_yticklabels([PRETTY[m_] for m_ in rr.model], color=INK)
    axb.tick_params(axis="y", length=0, pad=2.5)
    axb.set_xlabel("Rank under random weights (1 = best)")
    cv.title(66.0, H - 1.0, "b", "How far does each rank move?", "bar = range of ranks over all weight draws, marker = rank under equal weights")
    d_chip(cv, "D4", y_top_mm=H - 12.5)
    save(cv, name)


# ======================================================================================================================
# fig_profile  (negative result / quality-trust profile)
# ======================================================================================================================
def fig_profile():
    name = "fig_profile"
    p_all = rd("profile_policies.csv")
    p_all = p_all[p_all.split == "test"]
    p = p_all[p_all.trust == "judge"]
    SRC[name] = ["profile_policies.csv (split test; trust judge and clip_sim; random / oracle rows)", "halluc_metric_detection.csv (psnr_y selection CER, not drawn)"]
    sc = p[p.policy == "scalar_arith"].sort_values("param")
    pg = p[p.policy == "profile_gate"].sort_values("param")
    pc = p_all[p_all.trust == "clip_sim"]
    sc_c = pc[pc.policy == "scalar_arith"].sort_values("param")
    pg_c = pc[pc.policy == "profile_gate"].sort_values("param")
    rnd = p_all[p_all.policy == "random"].iloc[0]
    orc = p_all[p_all.policy == "oracle"].iloc[0]
    note(name, "x axis is a square-root scale (both curves start at quality regret 0 and bunch up near it on a linear axis); y axis is logarithmic. "
               f"The oracle (CER = {orc.cer:g}) cannot be drawn on a log axis and its q_regret is undefined in the CSV, so it is only stated in the legend. "
               "scalar_harm (a single point) is not drawn. Thin grey curves = the same two policies with CLIP-sim as the trust score (trust == clip_sim; no CI drawn). "
               "A PSNR-selection point is not drawn: halluc_metric_detection.csv gives its CER (psnr_y sel_cer) but no quality regret, and none is invented.")
    n_cand = len(rd("bench_model_means.csv"))
    W, H = WIDE, 71.0
    cv = Canvas(W, H)
    ax = cv.ax(17.5, 13.0, 111.0, 51.5)
    xmax = float(max(sc.q_regret.max(), pg.q_regret.max(), rnd.q_regret))
    ax.set_xscale("function", functions=(lambda v: np.sqrt(np.clip(v, 0, None)), lambda v: np.square(v)))
    ax.set_xlim(0.0, xmax * 1.06)
    ax.set_yscale("log")
    ax.set_ylim(0.0036, 0.1)
    style_axes(ax, "both")
    ax.set_xticks([0, 0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5])
    ax.set_xticklabels(["0", "0.01", "0.05", "0.1", "0.2", "0.3", "0.4", "0.5"])
    ax.set_yticks([0.005, 0.01, 0.02, 0.05]); ax.set_yticklabels(["0.005", "0.01", "0.02", "0.05"])
    ax.yaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.axhline(float(rnd.cer), color="#a0a0a0", lw=0.6, zorder=1)
    GREY2 = "#9c9c9c"
    ax.plot(sc_c.q_regret, sc_c.cer, color=GREY2, lw=0.6, zorder=2, clip_on=False)
    ax.plot(sc_c.q_regret, sc_c.cer, marker="s", ms=3.0, mfc="white", mec=GREY2, mew=0.6, ls="none", zorder=2, clip_on=False)
    ax.plot(pg_c.q_regret, pg_c.cer, color=GREY2, lw=0.6, zorder=2, clip_on=False)
    ax.plot(pg_c.q_regret, pg_c.cer, marker="o", ms=3.0, mfc=GREY2, mec="white", mew=0.3, ls="none", zorder=2, clip_on=False)
    for d, col in ((sc, INK2), (pg, INK)):
        ax.vlines(d.q_regret, d.cer_lo, d.cer_hi, color=col, lw=0.7, alpha=0.30, zorder=2)
    ax.plot(sc.q_regret, sc.cer, color=INK2, lw=1.0, zorder=3, clip_on=False)
    ax.plot(sc.q_regret, sc.cer, marker="s", ms=4.2, mfc="white", mec=INK2, mew=0.9, ls="none", zorder=4, clip_on=False)
    ax.plot(pg.q_regret, pg.cer, color=INK, lw=1.0, zorder=3, clip_on=False)
    ax.plot(pg.q_regret, pg.cer, marker="o", ms=4.6, mfc=INK, mec="white", mew=0.5, ls="none", zorder=5, clip_on=False)
    ax.plot([rnd.q_regret], [rnd.cer], marker="X", ms=5.4, mfc=INK2, mec="white", mew=0.5, ls="none", zorder=5)
    want = [(sc, v, "\u03bb={:g}") for v in (0.0, 0.25, 0.5, 0.9, 1.0)] + [(pg, v, "\u03b8={:g}") for v in (0.05, 0.2, 0.5, 0.7, 0.9)]
    xs, ys, names = [], [], []
    for d, v, f in want:
        r = d[np.isclose(d.param, v)].iloc[0]
        xs.append(r.q_regret); ys.append(r.cer); names.append(f.format(v))
    segs = []
    for d in (sc, pg):
        P = ax.transData.transform(np.column_stack([d.q_regret.to_numpy(), d.cer.to_numpy()]))
        segs += [(P[k], P[k + 1]) for k in range(len(P) - 1)]
    place_labels(ax, xs, ys, names, segments_px=segs, radii=(5, 9, 14, 20))
    import matplotlib.patheffects as pe
    for t_ in ax.texts:                                                   # white halo: the labels sit on grey policy lines
        if t_.get_text()[:2] in ("\u03bb=", "\u03b8="):
            t_.set_path_effects([pe.withStroke(linewidth=1.9, foreground="white")]); t_.set_zorder(7)
    ax.set_xlabel("Quality regret, share of the achievable quality range given up (lower is better, square-root axis)")
    ax.set_ylabel("CER of the selected output (log, lower is better)")
    cv.text(1.0, H - 1.0, f"Test split, {n_cand} SR candidates per image, trust = VLM judge, thin bars = 95% CI of the CER", fontsize=7, va="top", ha="left", color=INK2)
    # legend column on the right (outside the data region)
    handles = [Line2D([], [], color=INK2, lw=1.0, marker="s", ms=4.2, mfc="white", mec=INK2, mew=0.9, label="scalar score\nbest \u03bb\u00b7trust + (1\u2212\u03bb)\u00b7quality"),
               Line2D([], [], color=INK, lw=1.0, marker="o", ms=4.6, mfc=INK, mec="white", mew=0.5, label="profile gate\nbest quality with trust \u2265 \u03b8"),
               Line2D([], [], color=GREY2, lw=0.6, marker="o", ms=3.0, mfc=GREY2, mec="white", mew=0.3, label="same policies with\nCLIP-sim as trust"),
               Line2D([], [], ls="none", marker="X", ms=5.4, mfc=INK2, mec="white", mew=0.5, label="random selection\n(grey line)"),
               Line2D([], [], ls="none", label=f"oracle CER = {orc.cer:g}\n(off the log axis)")]
    cv.fig.legend(handles=handles, loc="center left", ncol=1, bbox_to_anchor=(133.0 / W, 0.46), handlelength=2.2, labelspacing=0.95, borderaxespad=0.0)
    save(cv, name)


# ======================================================================================================================
# sfig_tau_heatmap  (supplement)
# ======================================================================================================================
def sfig_tau_heatmap():
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform
    name = "sfig_tau_heatmap"
    t = pd.read_csv(RES / "bench_tau_matrix.csv", index_col=0)
    SRC[name] = ["bench_tau_matrix.csv", "bench_master.csv (model/image counts for the lite-subset footnote)"]
    t = (t + t.T) / 2
    D = 1 - t.to_numpy().copy()
    np.fill_diagonal(D, 0)
    D = np.clip((D + D.T) / 2, 0, None)
    Z = linkage(squareform(D, checks=False), method="average", optimal_ordering=True)
    order = leaves_list(Z)
    cols = [t.columns[i] for i in order]
    mat = t.loc[cols, cols].to_numpy()
    bm = rd("bench_master.csv", usecols=["model", "dataset", "image_id", "pi"])
    lite = bm[bm.pi.notna()]
    n_lite_img, n_lite_mod = lite[["dataset", "image_id"]].drop_duplicates().shape[0], lite["model"].nunique()
    lite_set = {"pi", "nrqm"}
    labels = [mname(c) + ("\u2021" if c in lite_set else "") for c in cols]
    n = len(cols)
    W = WIDE
    l, r_, tp = 25.5, 1.0, 29.0
    cell = (W - l - r_) / n
    ah = cell * n
    b = 27.0
    H = b + ah + tp
    cv = Canvas(W, H)
    ax = cv.ax(l, b, W - l - r_, ah)
    draw_heatmap_vector(ax, mat, labels, labels, fmt_min=0.3, diag_blank=True, hair=0.5)
    ax.xaxis.tick_top()
    ax.set_xticklabels(labels, rotation=90, ha="center", va="bottom")
    ax.tick_params(axis="x", pad=7.5)
    ax.tick_params(axis="y", pad=7.5)
    off_top = ScaledTranslation(0, 3.4 / 72, cv.fig.dpi_scale_trans)
    off_left = ScaledTranslation(-3.4 / 72, 0, cv.fig.dpi_scale_trans)
    for k, c in enumerate(cols):
        kw = cls_kw(metric_class(c))
        ax.plot([k + 0.5], [1.0], transform=ax.get_xaxis_transform() + off_top, **kw)
        ax.plot([0.0], [k + 0.5], transform=ax.get_yaxis_transform() + off_left, **kw)
    cax = cv.ax(l + 28.0, 17.5, W - l - r_ - 56.0, 2.4)
    sm = plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(-1, 1))
    cb = plt.colorbar(sm, cax=cax, orientation="horizontal")
    cb.set_ticks([-1, -0.5, 0, 0.5, 1]); cb.set_ticklabels(["\u22121", "\u22120.5", "0", "0.5", "1"])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=2, labelsize=7, color="#a0a0a0", pad=1.5)
    cb.set_label("Kendall \u03c4 between model rankings", fontsize=7.5, labelpad=1.0)
    cv.text(l + 26.5, 18.8, "opposite\nranking", fontsize=7, ha="right", va="center", color=INK2, linespacing=1.1)
    cv.text(W - r_ - 26.5, 18.8, "same\nranking", fontsize=7, ha="left", va="center", color=INK2, linespacing=1.1)
    cv.fig.legend(handles=cls_legend_handles(("frpix", "frdeep", "nr", "comp")), loc="lower left", ncol=4, bbox_to_anchor=(0.0, 0.0), columnspacing=1.4,
                  handlelength=1.1, borderaxespad=0.2)
    cv.text(1.0, 6.4, f"\u2021 PI and NRQM: lite subset ({n_lite_img} images, {n_lite_mod} models)", fontsize=7, ha="left", va="bottom", color=INK2)
    note(name, f"Metrics are ordered by hierarchical clustering (average linkage on 1 - tau); values are printed where |tau| >= 0.3. PI and NRQM exist only on the "
               f"{n_lite_img}-image lite subset and {n_lite_mod} models; their tau uses those models only. Class markers follow the taxonomy of the study "
               "(LR-consistency PSNR and DINO/CLIP similarities are grouped with the open-square class).")
    save(cv, name)


FIGS = {f.__name__: f for f in (fig_pd_plane, fig_human_forest, fig_reference_flaw, fig_semantic_blindness, fig_fragility, fig_profile, sfig_tau_heatmap)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="", help="comma-separated figure names")
    a = ap.parse_args()
    names = [n for n in FIGS if (not a.only or n in a.only.split(","))]
    with warnings.catch_warnings(record=True) as wl:
        warnings.simplefilter("always")
        for n in names:
            FIGS[n]()
    for w in wl:
        if "Glyph" in str(w.message) or "missing" in str(w.message):
            QA_LOG.append(f"WARNING: {w.message}")
    print("\n".join(QA_LOG) if QA_LOG else "QA: no issues")


if __name__ == "__main__":
    main()
