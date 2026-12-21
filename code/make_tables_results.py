#!/usr/bin/env python
"""make_tables_results.py -- LaTeX tables and numeric macros for Sections 4-6 of the manuscript (writer-owned).

Every number in the tables is read from the CSV files that docs/results_digest.md is generated from; nothing is typed by hand.
Only short row labels / descriptions are written here.

Inputs (results/): bench_model_means.csv, bench_h1_tau_vs_psnr.csv, human_alignment.csv, human_alignment_groups.csv,
  human_alignment_paired.csv, gtflaw_rank_prr.csv, gtflaw_composite_prr.csv, textprobe_edit_metric_response.csv,
  halluc_metric_detection.csv, halluc_model_summary.csv, fragility_weights.csv, fragility_leave_one_out.csv,
  fragility_variance_share.csv, fragility_ntire_scores.csv, composite_human.csv, composite_textprobe.csv, profile_policies.csv,
  metrics_seed2/*.csv, robust_h1.csv, robust_gtflaw.csv, robust_fragility_priors.csv, robust_halluc.csv,
  vlm_iqa_judge_textprobe_summary.json, textprobe OCR/metric files (only for the unfiltered selection check)
Outputs (results/tables/, copied to the flat manuscript folder): res_*.tex and res_numbers.tex

Usage:   .venv/bin/python -I code/make_tables_results.py [--copy-to DIR] [--no-copy]
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_ROOT = Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1]))   # repository root
REVCODE = _ROOT / "code"      # read-only analysis code of the study
sys.path.insert(0, str(REVCODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from srq_paths import REV, RESULTS  # noqa: E402
import an_common as AC  # noqa: E402
import table_cites as TC  # noqa: E402  (single name -> BibTeX key dictionary, author's comment 22)

WORK = Path(__file__).resolve().parent.parent                       # repository root
TABLES = Path(os.environ.get("TABLES_OUT", WORK / "paper_tables"))       # output: the flat LaTeX folder (never revision/)
OUT_FILES: list[str] = []

# ---------------------------------------------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------------------------------------------
PM = dict(AC.PRETTY_METRIC)
PM.update({"ntire25_img": "NTIRE-25 score (per image)", "ntire25_nr": "NTIRE-25, NR terms only", "maniqa_pipal": "MANIQA (PIPAL)",
           "topiq_fr_pipal": "TOPIQ-FR (PIPAL)", "judge_p_same": "VLM judge", "qalign": "Q-Align", "mse_rgb": "RGB MSE (control)",
           "lr_cons_psnr": "LR-cons.", "dino_sim_lr": "DINO-sim (LR)", "clip_sim_hr": "CLIP-sim", "lpips_alex": "LPIPS",
           "lpips_vgg": "LPIPS-VGG", "psnr_y": "PSNR", "ssim_y": "SSIM"})
CLASS = {}
for m in ("psnr_y", "ssim_y", "ms_ssim", "fsim"):
    CLASS[m] = "FR, pixel / structure"
for m in ("lpips_alex", "lpips_vgg", "dists", "topiq_fr", "pieapp", "topiq_fr_pipal"):
    CLASS[m] = "FR, learned"
for m in ("niqe", "brisque", "musiq", "maniqa", "maniqa_pipal", "clipiqa", "clipiqa_plus", "topiq_nr", "liqe", "arniqa", "qualiclip", "nrqm", "pi"):
    CLASS[m] = "NR"
for m in ("dino_sim_hr", "dino_dense_hr", "clip_sim_hr", "lr_cons_psnr", "dino_sim_lr"):
    CLASS[m] = "Similarity / consistency"
for m in ("qalign", "judge_p_same"):
    CLASS[m] = "VLM"
for m in ("ntire25_img", "ntire25_nr"):
    CLASS[m] = "Composite"
CLASS_ORDER = ["FR, pixel / structure", "FR, learned", "NR", "Similarity / consistency", "VLM", "Composite"]
METRIC_ORDER = ["psnr_y", "ssim_y", "ms_ssim", "fsim", "lpips_alex", "lpips_vgg", "dists", "topiq_fr", "pieapp", "topiq_fr_pipal",
                "niqe", "brisque", "musiq", "maniqa", "maniqa_pipal", "clipiqa", "clipiqa_plus", "topiq_nr", "liqe", "arniqa", "qualiclip",
                "dino_sim_hr", "dino_dense_hr", "clip_sim_hr", "lr_cons_psnr", "dino_sim_lr", "qalign", "judge_p_same", "ntire25_img", "ntire25_nr"]
LOWER_BETTER = {"lpips_alex", "lpips_vgg", "dists", "pieapp", "niqe", "brisque"}


def esc(s) -> str:
    out = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        out = out.replace(a, b)
    return out


def nf(x, d: int = 3) -> str:
    """number with a typographic minus sign; '--' for missing."""
    if x is None or (isinstance(x, (float, np.floating)) and not np.isfinite(x)):
        return "--"
    s = f"{abs(float(x)):.{d}f}"
    return ("$-$" + s) if (float(x) < 0 and float(s) != 0) else s


def ci(lo, hi, d: int = 3) -> str:
    if lo is None or hi is None or not np.isfinite(lo) or not np.isfinite(hi):
        return ""
    return f"[{nf(lo, d)}, {nf(hi, d)}]"


def bold(s: str) -> str:
    return r"\textbf{" + s + "}"


def write(name: str, text: str) -> None:
    (TABLES / name).write_text(text)
    OUT_FILES.append(name)
    print("wrote", TABLES / name)


def longtable(colspec: str, ncols: int, caption_macro: str, label: str, header: str, body: list[str], font: str = r"\scriptsize",
              short_caption: str = "", tabcolsep: str = "2.5pt") -> str:
    cont = rf"\multicolumn{{{ncols}}}{{r}}{{\scriptsize\emph{{(continued on the next page)}}}} \\"
    lines = [font, rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}", r"\renewcommand{\arraystretch}{1.08}", rf"\begin{{longtable}}{{{colspec}}}",
             rf"\caption{{\{caption_macro}}}\label{{{label}}}\\", r"\toprule", header + r" \\", r"\midrule", r"\endfirsthead",
             (rf"\caption[]{{{short_caption} (continued)}}\\" if short_caption else rf"\caption[]{{\{caption_macro}\ (continued)}}\\"),
             r"\toprule", header + r" \\", r"\midrule", r"\endhead",
             r"\midrule", cont, r"\endfoot", r"\bottomrule", r"\endlastfoot"]
    return "\n".join(lines + body + [r"\end{longtable}", r"\normalsize"]) + "\n"


def tabular(colspec: str, header: str, body: list[str], font: str = r"\scriptsize", tabcolsep: str = "2.5pt") -> str:
    lines = [font, rf"\setlength{{\tabcolsep}}{{{tabcolsep}}}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule", header + r" \\", r"\midrule"]
    return "\n".join(lines + body + [r"\bottomrule", r"\end{tabular}", r"\normalsize"]) + "\n"


R_ = lambda c: ">{\\raggedright\\arraybackslash}p{" + c + "}"  # noqa: E731


# ---------------------------------------------------------------------------------------------------------------
# 4.1 benchmark
# ---------------------------------------------------------------------------------------------------------------
def bench_table() -> str:
    w = pd.read_csv(RESULTS / "bench_model_means.csv", index_col=0)
    cols = [("psnr_y", "PSNR", 2, 1), ("ssim_y", "SSIM", 3, 1), ("lpips_alex", "LPIPS", 3, -1), ("dists", "DISTS", 3, -1), ("niqe", "NIQE", 2, -1),
            ("musiq", "MUSIQ", 1, 1), ("maniqa", "MANIQA", 3, 1), ("clipiqa", "CLIP-IQA", 3, 1), ("ntire25_official", "NTIRE-25", 3, 1)]
    ref = w.drop(index="bicubic")
    best = {c: (ref[c].max() if s > 0 else ref[c].min()) for c, _, _, s in cols}
    body, last = [], None
    for mid in AC.MODEL_ORDER:
        fam = AC.FAMILY[mid]
        if last is not None and fam != last:
            body.append(r"\midrule")
        last = fam
        cells = [esc(AC.PRETTY[mid]) + TC.kcite(mid), {"interpolation": "interp.", "regression": "regr.", "gan": "GAN", "diffusion": "diff."}[fam]]
        for c, _, d, s in cols:
            v = w.loc[mid, c]
            t = nf(v, d)
            if mid != "bicubic" and abs(v - best[c]) < 1e-12:
                t = bold(t)
            cells.append(t)
        body.append(" & ".join(cells) + r" \\")
    colspec = "l l " + " ".join(["r"] * len(cols))
    header = "Model & Family & " + " & ".join(
        f"{n}{r'$\uparrow$' if s > 0 else r'$\downarrow$'}" for _, n, _, s in cols)
    header += " \\\\\n Metric reference & & " + " & ".join(TC.mcite("ntire25" if c == "ntire25_official" else c).lstrip("~") for c, _, _, _ in cols)
    return tabular(colspec, header, body)


# ---------------------------------------------------------------------------------------------------------------
# 4.1 benchmark: full H1 table (supplement) and the robustness table (main text)
# ---------------------------------------------------------------------------------------------------------------
NR_TEN = ["niqe", "brisque", "musiq", "maniqa", "clipiqa", "clipiqa_plus", "topiq_nr", "liqe", "arniqa", "qualiclip"]


def h1_robust_table() -> tuple[str, dict]:
    r = pd.read_csv(RESULTS / "robust_h1.csv")
    b = pd.read_csv(RESULTS / "bench_h1_tau_vs_psnr.csv").set_index("metric")
    r = r.sort_values("tau_all").reset_index(drop=True)
    body = []
    for _, x in r.iterrows():
        m = x.metric
        lo_i, hi_i = b.loc[m, "lo"], b.loc[m, "hi"]
        t = nf(x.tau_all, 2)
        t = bold(t) if x.model_boot_hi < 0 else t
        cls = {"FR, pixel / structure": "FR", "FR, learned": "FR", "NR": "NR", "Composite": "Comp."}.get(CLASS.get(m if m != "ntire25_img" else "ntire25_img", ""), "")
        body.append(" & ".join([esc(PM.get(m, m)) + TC.mcite(m), cls, t, ci(lo_i, hi_i, 2), ci(x.model_boot_lo, x.model_boot_hi, 2),
                                f"{nf(x.loo_min, 2)} to {nf(x.loo_max, 2)}", nf(x.tau_matched9, 2)]) + r" \\")
    nr = r[r.metric.isin(NR_TEN)]
    cnt = dict(hOneNNR=len(nr), hOneAllNeg=int((nr.tau_all < 0).sum()), hOneModelNeg=int((nr.model_boot_hi < 0).sum()),
               hOneMatchedNeg=int((nr.tau_matched9 < -0.005).sum()),
               hOneModelNegList=", ".join(PM[m] for m in nr.sort_values("tau_all").metric if nr.set_index("metric").loc[m, "model_boot_hi"] < 0))
    header = "Metric & Class & $\\tau$, 17 models & CI, resampling images & CI, resampling models & Leave-one-model-out range & $\\tau$, 9 matched models"
    colspec = R_("3.6cm") + " l r " + R_("2.2cm") + " " + R_("2.2cm") + " " + R_("2.4cm") + " r"
    return tabular(colspec, header, body, tabcolsep="2pt"), cnt


def h1_table() -> str:
    d = pd.read_csv(RESULTS / "bench_h1_tau_vs_psnr.csv")
    d = d.sort_values("tau_vs_psnr").reset_index(drop=True)
    half = (len(d) + 1) // 2
    rows = []
    for i in range(half):
        cells = []
        for j in (i, i + half):
            if j < len(d):
                r = d.iloc[j]
                name = esc(PM.get(r.metric, r.metric)) + TC.mcite(r.metric)
                t = nf(r.tau_vs_psnr, 2)
                cells += [name, CLASS.get(r.metric, "").split(",")[0].replace("Similarity / consistency", "Sim.").replace("Composite", "Comp."),
                          (bold(t) if bool(r.h1_neg) else t), ci(r.lo, r.hi, 2)]
            else:
                cells += ["", "", "", ""]
        rows.append(" & ".join(cells) + r" \\")
    colspec = "l l r l @{\\hspace{14pt}} l l r l"
    header = " & ".join(["Metric & Class & $\\tau$ & 95\\% CI"] * 2)
    return tabular(colspec, header, rows)


# ---------------------------------------------------------------------------------------------------------------
# 4.2 human agreement (ALL contents = dev + test is the primary number; the test split is printed next to it)
# ---------------------------------------------------------------------------------------------------------------
HUMAN_SETS = [("sriqa_bench", "SRIQA-Bench"), ("disrqad", "DISRQAD"), ("pipal", "PIPAL"), ("ma2017", "Ma et al.\\ 2017")]
LEAK = {("pipal", "maniqa_pipal"), ("pipal", "topiq_fr_pipal")}
COMPOSITE = {"ntire25_img", "ntire25_nr"}
COMPACT = ["psnr_y", "ssim_y", "lr_cons_psnr", "lpips_alex", "dists", "pieapp", "topiq_fr", "niqe", "musiq", "maniqa", "clipiqa_plus",
           "topiq_nr", "qualiclip", "qalign", "judge_p_same", "ntire25_img"]


def _human(split: str) -> pd.DataFrame:
    h = pd.read_csv(RESULTS / "human_alignment.csv")
    return h[h.split == split]


def _best(hall: pd.DataFrame) -> dict:
    best = {}
    for ds, _ in HUMAN_SETS:
        x = hall[(hall.dataset == ds) & (~hall.metric.isin(COMPOSITE))]
        x = x[[(ds, m) not in LEAK for m in x.metric]]
        best[ds] = x.srcc.max()
    return best


def human_table() -> str:
    ha, ht = _human("all"), _human("test")
    best = _best(ha)
    body = []
    for cls in CLASS_ORDER:
        mets = [m for m in METRIC_ORDER if CLASS.get(m) == cls and (ha.metric == m).any()]
        if not mets:
            continue
        body.append(rf"\multicolumn{{13}}{{l}}{{\emph{{{cls}}}}} \\")
        for m in mets:
            cells = [esc({"ntire25_img": "NTIRE-25 score", "ntire25_nr": "NTIRE-25, NR terms"}.get(m, PM.get(m, m))) + TC.mcite(m)]
            for ds, _ in HUMAN_SETS:
                r = ha[(ha.dataset == ds) & (ha.metric == m)]
                rt = ht[(ht.dataset == ds) & (ht.metric == m)]
                if r.empty:
                    cells += ["n/a", "--", "--"]
                    continue
                r, rt = r.iloc[0], rt.iloc[0]
                s = nf(r.srcc, 3) + " " + ci(r.srcc_lo, r.srcc_hi, 2)
                t_, p_ = nf(rt.srcc, 3), nf(r.pair_acc, 2)
                if (ds, m) in LEAK:
                    s, t_, p_ = [r"\textcolor{gray}{" + z + r"$^{\dagger}$}" if i == 0 else r"\textcolor{gray}{" + z + "}" for i, z in enumerate((s, t_, p_))]
                elif m not in COMPOSITE and abs(r.srcc - best[ds]) < 1e-12:
                    s = bold(nf(r.srcc, 3)) + " " + ci(r.srcc_lo, r.srcc_hi, 2)
                cells += [s, t_, p_]
            body.append(" & ".join(cells) + r" \\")
    colspec = "l " + " ".join(["r r r"] * 4)
    sub = " & ".join(r"\multicolumn{3}{c}{" + n + TC.dcite(ds) + "}" for ds, n in HUMAN_SETS)
    header = ("Metric & " + sub + r" \\ " + r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}\cmidrule(lr){8-10}\cmidrule(lr){11-13}" + "\n"
              + " & " + " & ".join(["SRCC, all [95\\% CI] & SRCC, test & pair acc., all"] * 4))
    return longtable(colspec, 13, "humantablecaption", "tab:human", header, body, short_caption="Agreement of each metric with human opinion", tabcolsep="1pt", font=r"\fontsize{6.5}{8}\selectfont")


def human_compact_table() -> str:
    ha, ht = _human("all"), _human("test")
    best = _best(ha)
    body = []
    for m in COMPACT:
        cells = [esc({"ntire25_img": "NTIRE-25 score"}.get(m, PM.get(m, m))) + TC.mcite(m)]
        for ds, _ in HUMAN_SETS:
            r, rt = ha[(ha.dataset == ds) & (ha.metric == m)], ht[(ht.dataset == ds) & (ht.metric == m)]
            if r.empty:
                cells += ["n/a", "--"]
                continue
            r, rt = r.iloc[0], rt.iloc[0]
            s = nf(r.srcc, 3) + " " + ci(r.srcc_lo, r.srcc_hi, 2)
            if m not in COMPOSITE and abs(r.srcc - best[ds]) < 1e-12:
                s = bold(nf(r.srcc, 3)) + " " + ci(r.srcc_lo, r.srcc_hi, 2)
            cells += [s, nf(rt.srcc, 2)]
        body.append(" & ".join(cells) + r" \\")
        if m in ("lr_cons_psnr", "topiq_fr", "qualiclip", "judge_p_same"):
            body.append(r"\midrule")
    colspec = "l " + " ".join(["r r"] * 4)
    sub = " & ".join(r"\multicolumn{2}{c}{" + n + TC.dcite(ds) + "}" for ds, n in HUMAN_SETS)
    header = ("Metric & " + sub + r" \\ " + r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}" + "\n"
              + " & " + " & ".join(["SRCC, all [95\\% CI] & test"] * 4))
    return tabular(colspec, header, body, tabcolsep="5pt")      # natural size (6.5 pt), centred in the table* float


PAIR_LABEL = {"qalign": "Q-Align", "musiq": "MUSIQ", "dists": "DISTS", "lpips_alex": "LPIPS", "ntire25_img": "NTIRE-25 score", "maniqa": "MANIQA",
              "pieapp": "PieAPP", "clipiqa_plus": "CLIP-IQA+", "judge_p_same": "VLM judge", "topiq_fr": "TOPIQ-FR"}


def paired_table() -> str:
    p = pd.read_csv(RESULTS / "human_alignment_paired.csv")
    body = []
    for (ds, a, b), g in p.groupby(["dataset", "a", "b"], sort=False):
        ga, gt = g[g.split == "all"], g[g.split == "test"]
        cells = [dict(HUMAN_SETS)[ds] + TC.dcite(ds), f"{PAIR_LABEL[a]}{TC.mcite(a)} $-$ {PAIR_LABEL[b]}{TC.mcite(b)}"]
        for x in (ga, gt):
            if len(x):
                x = x.iloc[0]
                cells += [nf(x["diff"], 3) + " " + ci(x.ci_lo, x.ci_hi, 3), nf(x.p_holm, 3)]
            else:
                cells += ["--", "--"]
        body.append(" & ".join(cells) + r" \\")
    header = "Dataset & Comparison (SRCC difference) & All contents [95\\% CI] & Holm $p$ & Test split [95\\% CI] & Holm $p$"
    return tabular("l l r r r r", header, body)


def family_table() -> str:
    g = pd.read_csv(RESULTS / "human_alignment_groups.csv")
    g = g[(g.dataset == "sriqa_bench") & (g.split == "all")]
    mets = ["psnr_y", "ssim_y", "dists", "lpips_alex", "musiq", "maniqa", "clipiqa_plus", "qalign", "judge_p_same", "ntire25_img"]
    body = []
    for m in mets:
        cells = [esc(PM.get(m, m)) + TC.mcite(m)]
        for grp in ("psnr_oriented", "gan", "diffusion"):
            r = g[(g.metric == m) & (g.group == grp)]
            cells.append(nf(r.srcc.iloc[0], 3) if len(r) else "--")
        body.append(" & ".join(cells) + r" \\")
    n = {grp: int(g[g.group == grp].n.iloc[0]) for grp in ("psnr_oriented", "gan", "diffusion")}
    header = f"Metric & PSNR-oriented ($n={n['psnr_oriented']}$) & GAN ($n={n['gan']}$) & diffusion ($n={n['diffusion']}$)"
    return tabular("l r r r", header, body)


# ---------------------------------------------------------------------------------------------------------------
# 4.3 reference bias
# ---------------------------------------------------------------------------------------------------------------
FLAW_ORDER = ["jpeg70", "jpeg30", "noise4", "noise8", "blur0.6", "blur1.5", "mix"]


D2_CI = WORK / "results" / "robust_gtflaw_ci.csv"       # written by code/make_d2_intervals.py (95 % image bootstrap, B = 2000)
D2_ROWS = [("psnr_y", None), ("ssim_y", None), ("lpips_alex", None), ("dists", None), ("S0", "NTIRE-25 composite"), ("N", "NR block of NTIRE-25"), ("F", "Fidelity block of NTIRE-25")]


def _d2_name(m: str, label: str | None) -> str:
    if label is None:
        return esc(PM[m]) + TC.mcite(m)
    return label + TC.mcite("ntire25")


def gtflaw_main_table() -> str:
    """Table 7: cross-family reversal rate in percent with 95 % image-bootstrap intervals, bicubic dropped (27 pairs); noise floor = like-for-like floor on the 18 pairs
    of the three diffusion models of the flaw design with the six non-diffusion models (kind seed_noise_floor_flaw_models), as decided by the lead."""
    c = pd.read_csv(D2_CI)
    fl = c[c.kind == "flaw_rate"].set_index(["metric", "flaw"])
    nfl = c[c.kind == "seed_noise_floor_flaw_models"].set_index("metric")
    two = lambda r: r"\shortstack[r]{" + f"{100 * r.rate:.1f}" + r"\\{\tiny[" + f"{100 * r.lo:.1f}, {100 * r.hi:.1f}" + r"]}}"       # noqa: E731
    body = []
    for m, lab in D2_ROWS:
        cells = [_d2_name(m, lab)]
        for f in FLAW_ORDER:
            cells.append(r"\shortstack[r]{0\\{\tiny\phantom{[0.0, 0.0]}}}" if m == "N" else two(fl.loc[(m, f)]))        # NR block: zero by construction, same two-line stack
        cells.append(two(nfl.loc[m]))
        body.append(" & ".join(cells) + r" \\[3pt]")
    header = "Metric & " + " & ".join(f"\\texttt{{{esc(f)}}}" for f in FLAW_ORDER) + " & Noise floor"
    return tabular("l " + "r" * 8, header, body, tabcolsep="3pt")


def gtflaw_diffusion_pairs_table() -> str:
    """Supplement: the same rates restricted to the 18 pairs of a diffusion model with a non-diffusion model, and the floor of the same pairs."""
    c = pd.read_csv(D2_CI)
    fl = c[c.kind == "flaw_rate_diffusion_pairs"].set_index(["metric", "flaw"])
    nfl = c[c.kind == "seed_noise_floor_flaw_models"].set_index("metric")
    one = lambda r: r"\shortstack[r]{" + f"{100 * r.rate:.1f}" + r"\\{\tiny[" + f"{100 * r.lo:.1f}, {100 * r.hi:.1f}" + r"]}}"        # noqa: E731
    body = []
    for m, lab in D2_ROWS:
        cells = [_d2_name(m, lab)]
        for f in FLAW_ORDER:
            cells.append("0" if m == "N" else one(fl.loc[(m, f)]))
        cells.append(one(nfl.loc[m]))
        body.append(" & ".join(cells) + r" \\[2pt]")
    header = "Metric & " + " & ".join(f"\\texttt{{{esc(f)}}}" for f in FLAW_ORDER) + " & Noise floor"
    return tabular("l " + "r" * 8, header, body, tabcolsep="3pt")


def gtflaw_table() -> str:
    g = pd.read_csv(RESULTS / "gtflaw_rank_prr.csv")
    c = pd.read_csv(RESULTS / "gtflaw_composite_prr.csv")
    mets = ["psnr_y", "ssim_y", "ms_ssim", "topiq_fr", "lpips_alex", "dists"]
    body = [r"\multicolumn{8}{l}{\emph{(a) Kendall rank correlation between the model rankings under the clean and the flawed reference}} \\"]
    for m in mets:
        cells = [esc(PM[m]) + TC.mcite(m)]
        for f in FLAW_ORDER:
            r = g[(g.metric == m) & (g.flaw == f)].iloc[0]
            cells.append(nf(r.tau_models, 2))
        body.append(" & ".join(cells) + r" \\")
    body.append(r"\midrule")
    body.append(r"\multicolumn{8}{l}{\emph{(b) Share of cross-family model-pair orderings (per image) that flip, all pairs including bicubic}} \\")
    for m in mets:
        cells = [esc(PM[m]) + TC.mcite(m)]
        for f in FLAW_ORDER:
            r = g[(g.metric == m) & (g.flaw == f)].iloc[0]
            cells.append(nf(r.prr_cross, 2))
        body.append(" & ".join(cells) + r" \\")
    body.append(r"\midrule")
    body.append(r"\multicolumn{8}{l}{\emph{(c) Same as (b), for the composite and its blocks (S0 = NTIRE-25 score; N = NR terms; F = fidelity terms)}} \\")
    for sc, nm in (("S0", "S0, NTIRE-25 score" + TC.mcite("ntire25")), ("N", "N, NR terms"), ("F", "F, $1-$mean(LPIPS, DISTS)")):
        cells = [nm]
        for f in FLAW_ORDER:
            r = c[(c.score == sc) & (c.flaw == f)].iloc[0]
            cells.append(nf(r.prr_cross, 3 if sc == "S0" else 2))
        body.append(" & ".join(cells) + r" \\")
    header = "Metric & " + " & ".join(f"\\texttt{{{esc(f)}}}" for f in FLAW_ORDER)
    return tabular("l " + "r" * 7, header, body)


# ---------------------------------------------------------------------------------------------------------------
# 4.4 hallucination
# ---------------------------------------------------------------------------------------------------------------
def judge_paired_ssi() -> tuple[float, float]:
    import json
    j = json.load(open(RESULTS / "vlm_iqa_judge_textprobe_summary.json"))
    v = [j[f"paired_acc_sem_lower_than_{k}"] for k in ("blur", "noise", "shift", "jpeg")]
    return min(v), max(v)


def halluc_table() -> str:
    e = pd.read_csv(RESULTS / "textprobe_edit_metric_response.csv")
    e = e[e.subset == "keep_easy"]
    pooled = e[e.variant == "pooled"].set_index("metric")
    gt = e[e.variant == "GT"].set_index("metric")
    d = pd.read_csv(RESULTS / "halluc_metric_detection.csv")
    d = d[d.split == "test"].set_index("metric")
    rb = pd.read_csv(RESULTS / "robust_halluc.csv")
    rb = rb[rb.analysis == "sel_cer_minus_random"].set_index("metric")
    jlo, jhi = judge_paired_ssi()
    mets = [m for m in METRIC_ORDER if m in d.index or m in pooled.index]
    mets = [m for m in mets if m not in ("maniqa_pipal", "topiq_fr_pipal", "ntire25_nr", "dino_sim_lr")]
    body = []
    for cls in CLASS_ORDER:
        ms = [m for m in mets if CLASS.get(m) == cls]
        ms = sorted(ms, key=lambda m: (d.sel_cer.get(m, np.inf)))
        if not ms:
            continue
        body.append(rf"\multicolumn{{7}}{{l}}{{\emph{{{cls}}}}} \\")
        for m in ms:
            cells = [esc(PM.get(m, m)) + TC.mcite(m)]
            if m in pooled.index:
                r = pooled.loc[m]
                dag = r"$^{\ddagger}$" if m in ("psnr_y", "lr_cons_psnr") else ""
                cells.append(nf(r.SSI, 3) + dag + " " + ci(r.SSI_lo, r.SSI_hi, 2))
            elif m == "judge_p_same":
                cells.append(f"{jlo:.3f}--{jhi:.3f}" + r"$^{\S}$")
            else:
                cells.append("--")
            cells.append(nf(gt.loc[m].SSI, 3) if m in gt.index else "--")
            if m in d.index:
                r = d.loc[m]
                cells += [nf(r.pair_acc, 3) + " " + ci(r.pair_lo, r.pair_hi, 2), nf(r.sel_cer, 3), nf(r.sel_cer_gen, 3)]
            else:
                cells += ["--"] * 3
            key = {"ntire25_img": "S0_ntire"}.get(m, m)
            cells.append(nf(rb.loc[key, "value"], 3) + " " + ci(rb.loc[key, "lo"], rb.loc[key, "hi"], 3) if key in rb.index else "--")
            body.append(" & ".join(cells) + r" \\")
    body.append(r"\midrule")
    for b, nm in (("ORACLE", "Oracle (best output)"), ("RANDOM", "Random selection")):
        r = d.loc[b]
        body.append(" & ".join([nm, "", "", "", nf(r.sel_cer, 3), nf(r.sel_cer_gen, 3), ""]) + r" \\")
    header = ("Metric & SSI vs.\\ matched benign [95\\% CI] & SSI vs.\\ unedited & Pairwise accuracy [95\\% CI] & "
              "Sel.\\ CER, all & Sel.\\ CER, gen.\\ only & Sel.\\ CER minus random, paired [95\\% CI]")
    colspec = R_("2.2cm") + " " + R_("2.7cm") + " " + R_("1.2cm") + " " + R_("2.6cm") + " " + R_("1.1cm") + " " + R_("1.3cm") + " " + R_("3.5cm")
    return tabular(colspec, header, body, tabcolsep="2pt")


def halluc_filter_table() -> tuple[str, dict]:
    """(a) SSI with and without the OCR keep filter; (b) selection CER with and without the readable-GT filter."""
    e = pd.read_csv(RESULTS / "textprobe_edit_metric_response.csv")
    e = e[e.variant == "pooled"]
    sub = {"keep_easy": "OCR-verified (primary)", "matched": "all usable pairs", "keep_literal": "second OCR filter"}
    mets = ["lpips_alex", "dists", "ssim_y", "dino_dense_hr", "clip_sim_hr", "niqe", "musiq", "maniqa", "clipiqa_plus", "qualiclip"]
    body = [r"\multicolumn{4}{l}{\emph{(a) SSI against MSE-matched benign corruptions}} \\"]
    n = {s: int(e[(e.subset == s) & (e.metric == "lpips_alex")].n.iloc[0]) for s in sub}
    for m in mets:
        cells = [esc(PM.get(m, m)) + TC.mcite(m)]
        for s in sub:
            r = e[(e.subset == s) & (e.metric == m)].iloc[0]
            cells.append(nf(r.SSI, 3) + " " + ci(r.SSI_lo, r.SSI_hi, 2))
        body.append(" & ".join(cells) + r" \\")
    body.append(" & ".join(["Pairs"] + [str(n[s]) for s in sub]) + r" \\")
    t1 = tabular("l r r r", "Metric & " + " & ".join(sub.values()), body)
    un = unfiltered_selection()
    fl = pd.read_csv(RESULTS / "halluc_metric_detection.csv")
    fl = fl[fl.split == "test"].set_index("metric")
    un = un.set_index("metric")
    body2 = []
    for m in ["psnr_y", "clip_sim_hr", "judge_p_same", "ntire25_img", "lpips_alex", "niqe", "brisque", "musiq", "maniqa", "qualiclip"]:
        body2.append(" & ".join([esc(PM.get(m, m)) + TC.mcite(m), nf(fl.loc[m, "sel_cer"], 3), nf(un.loc[m, "sel_cer"], 3)]) + r" \\")
    for b, nm in (("ORACLE", "Oracle"), ("RANDOM", "Random selection")):
        body2.append(" & ".join([nm, nf(fl.loc[b, "sel_cer"], 3), nf(un.loc[b, "sel_cer"], 3)]) + r" \\")
    n_f, n_u = int(fl.loc["psnr_y", "n_images"]), int(un.loc["psnr_y", "n_images"])
    body2.append(" & ".join(["Images", str(n_f), str(n_u)]) + r" \\")
    t2 = tabular("l r r", "Metric & Selection CER, readable ground truth (primary) & Selection CER, all images", body2)
    return t1 + "\n%%SPLIT%%\n" + t2, dict(nUnfilteredTest=n_u, nFilteredTest=n_f)


def unfiltered_selection() -> pd.DataFrame:
    """Selection CER on ALL test images (no readable-ground-truth filter); same code path as code/an_halluc.py."""
    import an_halluc as AH
    import srq_stats as S
    from srq_paths import DATA
    ocr = AH.load_ocr(["easyocr", "rapidocr"])
    met = AH.load_metrics()
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv", dtype={"id": str})[["id", "split", "category", "text"]]
    models = [m for m in AC.MODEL_ORDER if m in set(met.model) and m in set(ocr.model)]
    d = met[met.model.isin(models)].merge(ocr[ocr.model.isin(models)][["model", "id", "cer"]], on=["model", "id"], how="inner").merge(lab, on="id")
    cnt = d.groupby("id").model.nunique()
    d = d[d.id.isin(cnt[cnt == len(models)].index)]
    ds = d[d.split == "test"]
    ids = sorted(ds.id.unique())
    metrics = [m for m in ["psnr_y", "clip_sim_hr", "judge_p_same", "ntire25_img", "lpips_alex", "niqe", "brisque", "musiq", "maniqa", "qualiclip"]
               if m in ds.columns and ds[m].notna().all()]
    for m in metrics:
        S.register_direction(m, S.DIRECTION.get(m, 1))
    C = ds.pivot(index="id", columns="model", values="cer").reindex(index=ids, columns=models).to_numpy(float)
    Mx = {m: ds.pivot(index="id", columns="model", values=m).reindex(index=ids, columns=models).to_numpy(float) * S.DIRECTION[m] for m in metrics}
    fam = np.array([AC.FAMILY[m] for m in models])
    res = AH.analyse(Mx, C, fam, "test_unfiltered", np.random.default_rng(0))
    return res


def ocr_table() -> str:
    m = pd.read_csv(RESULTS / "halluc_model_summary.csv", index_col=0)
    body, last = [], None
    for mid in AC.MODEL_ORDER:
        if mid not in m.index:
            continue
        fam = AC.FAMILY[mid]
        if last is not None and fam != last:
            body.append(r"\midrule")
        last = fam
        r = m.loc[mid]
        body.append(" & ".join([esc(AC.PRETTY[mid]) + TC.kcite(mid), {"interpolation": "interpolation", "regression": "regression", "gan": "GAN", "diffusion": "diffusion"}[fam],
                                nf(r.cer, 3), nf(r.exact, 3), nf(r.twin, 3)]) + r" \\")
    return tabular("l l r r r", "Model & Family & CER & Exact read & Read as the twin", body)


def letter_table() -> str:
    r = pd.read_csv(RESULTS / "robust_halluc.csv")
    keys = [("psnr_y", "PSNR" + TC.mcite("psnr_y")), ("clip_sim_hr", "CLIP-sim" + TC.mcite("clip_sim_hr")), ("judge_p_same", "VLM judge" + TC.mcite("judge_p_same")),
            ("S4_harm", "S4 (harmonic score)"), ("S0_ntire", "NTIRE-25 score" + TC.mcite("ntire25")),
            ("niqe", "NIQE" + TC.mcite("niqe")), ("musiq", "MUSIQ" + TC.mcite("musiq")), ("RANDOM", "Random selection")]
    body = []
    for k, nm in keys:
        cells = [nm]
        for t in ("small", "medium", "large"):
            x = r[(r.analysis == f"sel_cer_by_letter_height_{t}") & (r.metric == k)]
            cells.append(nf(x.value.iloc[0], 3))
        body.append(" & ".join(cells) + r" \\")
    nn = int(r[r.analysis == "sel_cer_by_letter_height_small"].n.iloc[0])
    body.append(" & ".join(["Images"] + [str(int(r[r.analysis == f"sel_cer_by_letter_height_{t}"].n.iloc[0])) for t in ("small", "medium", "large")]) + r" \\")
    return tabular("l r r r", "Selection by & small letters & medium & large", body)


# ---------------------------------------------------------------------------------------------------------------
# 4.5 fragility
# ---------------------------------------------------------------------------------------------------------------
def fragility_table() -> str:
    w = pd.read_csv(RESULTS / "fragility_weights.csv")
    body = []
    for _, r in w.iterrows():
        body.append(" & ".join([{"raw": "official constants", "minmax": "min--max over models", "zscore01": "$z$-score"}[r.scaling],
                                {"arith": "arithmetic", "geo": "geometric", "harm": "harmonic"}[r.aggregator], esc(AC.PRETTY.get(r.base_winner, r.base_winner)) + TC.kcite(r.base_winner),
                                nf(r.p_winner_changes, 3), str(int(r.n_distinct_winners)), nf(r.tau_mean, 3) + " (" + nf(r.tau_p05, 3) + ")",
                                nf(r.median_rank_range, 0), nf(r.max_rank_range, 0)]) + r" \\")
    header = "Scaling & Aggregation & Winner at equal weights & $P$(winner changes) & Distinct winners & $\\bar\\tau$ ($\\tau_{5\\%}$) & Median rank range & Max.\\ rank range"
    t1 = tabular(R_("2.9cm") + " " + R_("1.7cm") + " " + R_("1.7cm") + " " + R_("1.7cm") + " " + R_("1.4cm") + " " + R_("2.3cm") + " " + R_("1.4cm") + " " + R_("1.4cm"), header, body, tabcolsep="2pt")
    lo = pd.read_csv(RESULTS / "fragility_leave_one_out.csv").set_index("dropped")
    vs = pd.read_csv(RESULTS / "fragility_variance_share.csv").set_index("term")
    names = {"t_lpips": "$1-$LPIPS" + TC.mcite("lpips_alex"), "t_dists": "$1-$DISTS" + TC.mcite("dists"), "t_clipiqa": "CLIP-IQA" + TC.mcite("clipiqa"),
             "t_maniqa": "MANIQA" + TC.mcite("maniqa"), "t_musiq": "MUSIQ/100" + TC.mcite("musiq"), "t_niqe": "NIQE term" + TC.mcite("niqe")}
    body2 = []
    for t in names:
        body2.append(" & ".join([names[t], nf(vs.loc[t, "share_of_score_variance"], 3), esc(AC.PRETTY.get(lo.loc[t, "winner"], lo.loc[t, "winner"])) + TC.kcite(lo.loc[t, "winner"]),
                                 nf(lo.loc[t, "tau_vs_full"], 3), nf(lo.loc[t, "max_rank_shift"], 0)]) + r" \\")
    header2 = "Term & Share of between-model variance & Winner without the term & $\\tau$ to full ranking & Max.\\ rank shift"
    t2 = tabular(R_("2.2cm") + " " + R_("2.9cm") + " " + R_("2.9cm") + " " + R_("2.5cm") + " " + R_("2.2cm"), header2, body2, tabcolsep="2pt")
    return t1 + "\n%%SPLIT%%\n" + t2



def prior_table() -> str:
    p = pd.read_csv(RESULTS / "robust_fragility_priors.csv").set_index("analysis")
    lab = {"dirichlet_alpha=1": r"Flat prior, Dirichlet($\alpha{=}1$) (main analysis)", "dirichlet_alpha=5": r"Dirichlet($\alpha{=}5$)",
           "dirichlet_alpha=10": r"Dirichlet($\alpha{=}10$)", "dirichlet_alpha=30": r"Dirichlet($\alpha{=}30$)"}
    body = []
    for k, v in lab.items():
        body.append(" & ".join([v, f"{100 * p.loc[k, 'p_winner_changes']:.1f}", nf(p.loc[k, "weight_sd_around_equal"], 3)]) + r" \\")
    body.append(r"\midrule")
    body.append(" & ".join(["Image bootstrap at equal weights (sampling noise)", f"{100 * p.loc['image_bootstrap_equal_weights', 'p_winner_changes']:.1f}", "0"]) + r" \\")
    body.append(" & ".join([r"Score gap between the top two models, ESRGAN" + TC.kcite("esrgan") + " and SeeSR" + TC.kcite("seesr") + ", with the NIQE term clipped per image", nf(p.loc["gap_top2 (esrgan vs seesr)", "p_winner_changes"], 3) + r" (score units)", ""]) + r" \\")
    return tabular(">{\\raggedright\\arraybackslash}p{9.0cm} >{\\raggedleft\\arraybackslash}p{3.9cm} >{\\raggedleft\\arraybackslash}p{2.6cm}", "Source of variation & Winner of the NTIRE-25 score" + TC.mcite("ntire25") + " changes (\\%) & SD of one weight from the draws", body)


# ---------------------------------------------------------------------------------------------------------------
# 5 candidates (main: reduced) 
# ---------------------------------------------------------------------------------------------------------------
CAND_CITE_SHORT = {"psnr_y": "psnr_y", "clip_sim_hr": "clip_sim_hr", "dists": "dists", "qalign": "qalign"}     # baselines named in the first cell
CAND_CITE_DESC = {"S0_ntire": "ntire25", "S2_geo6": "ntire25", "T_blk": "judge_p_same", "S4_dino": "dino_dense_hr"}   # methods named in the definition
CAND_MAIN = [("S0_ntire", "S0", "NTIRE-25 sum of six terms"), ("S3_arith", "S3", "mean of F, N, T"), ("S4_harm", "S4", "harmonic mean of F, N, T"),
             ("S4_noT", "S4$-$T", "harmonic mean of F, N"), ("S4_dino", "S4 (T$_{\\mathrm{DINO}}$)", "S4 with DINO-dense trust"),
             ("T_blk", "T", "VLM judge $p_{\\mathrm{same}}$ alone"), ("psnr_y", "PSNR", "baseline"), ("clip_sim_hr", "CLIP-sim", "baseline")]


def candidates_table() -> str:
    h = pd.read_csv(RESULTS / "composite_human.csv")
    h = h[h.split == "test"]
    ht = _human("test")
    t = pd.read_csv(RESULTS / "composite_textprobe.csv")
    t = t[t.split == "test"].set_index("metric")
    d = pd.read_csv(RESULTS / "halluc_metric_detection.csv")
    d = d[d.split == "test"].set_index("metric")
    body = []
    for key, short, desc in CAND_MAIN:
        cells = [short + TC.mcite(CAND_CITE_SHORT.get(key, "")), desc + TC.mcite(CAND_CITE_DESC.get(key, ""))]
        for ds in ("sriqa_bench", "pipal"):
            r = h[(h.dataset == ds) & (h.metric == key)]
            if r.empty and key == "T_blk":
                r = h[(h.dataset == ds) & (h.metric == "judge_p_same")]
            if r.empty:
                r = ht[(ht.dataset == ds) & (ht.metric == key)]
            cells.append(nf(r.srcc.iloc[0], 3) + " " + ci(r.srcc_lo.iloc[0], r.srcc_hi.iloc[0], 2) if len(r) else "--")
        src = t if key in t.index else d
        r = src.loc[key]
        cells += [nf(r.sel_cer, 3) + " " + ci(r.sel_lo, r.sel_hi, 3), nf(r.sel_cer_gen, 3)]
        body.append(" & ".join(cells) + r" \\")
    body.append(r"\midrule")
    for b, nm in (("ORACLE", "Oracle"), ("RANDOM", "Random selection")):
        body.append(" & ".join([nm, "", "", "", nf(t.loc[b].sel_cer, 3), nf(t.loc[b].sel_cer_gen, 3)]) + r" \\")
    header = ("Score & Definition & SRIQA-Bench" + TC.dcite("sriqa_bench") + " SRCC [95\\% CI] & PIPAL" + TC.dcite("pipal") + " SRCC [95\\% CI] & Text-probe selection CER [95\\% CI] & Sel.\\ CER, generative only")
    return tabular(R_("1.7cm") + " " + R_("3.0cm") + " " + R_("2.4cm") + " " + R_("2.4cm") + " " + R_("2.5cm") + " " + R_("1.4cm"), header, body, tabcolsep="2pt")


# ---------------------------------------------------------------------------------------------------------------
# 5 candidates and profile
# ---------------------------------------------------------------------------------------------------------------
CAND_ROWS = [("S0_ntire", "S0", "NTIRE-25 sum of six terms"), ("S1_N", "S1", "N, the mean of the four NR terms"), ("S2_geo6", "S2", "geometric mean of the six terms"),
             ("S3_arith", "S3", "mean of F, N, T"), ("S4_harm", "S4", "harmonic mean of F, N, T"), ("S5_min", "S5", "min of F, N, T"),
             ("S4_noT", "S4$-$T", "harmonic mean of F, N"), ("S4_noF", "S4$-$F", "harmonic mean of N, T"), ("S4_noN", "S4$-$N", "harmonic mean of F, T"),
             ("S4_dino", "S4 (T$_{\\mathrm{DINO}}$)", "harmonic mean of F, N, DINO-dense trust"),
             ("S4_rho", "S4 ($w_{\\mathrm{ref}}$)", "S4 with reference-reliability weighting of F"),
             ("F_blk", "F", "$1-$mean(LPIPS, DISTS), rescaled"), ("T_blk", "T", "VLM judge $p_{\\mathrm{same}}$"),
             ("dists", "DISTS", "reference metric"), ("qalign", "Q-Align", "reference metric")]


def candidates_full_table() -> str:
    h = pd.read_csv(RESULTS / "composite_human.csv")
    h = h[h.split == "test"]
    t = pd.read_csv(RESULTS / "composite_textprobe.csv")
    t = t[t.split == "test"].set_index("metric")
    tp_alias = {"T_blk": "T_blk", "dists": "dists", "qalign": "qalign", "F_blk": "F_blk"}
    body = []
    for key, short, desc in CAND_ROWS:
        cells = [short + TC.mcite(CAND_CITE_SHORT.get(key, "")), desc + TC.mcite(CAND_CITE_DESC.get(key, ""))]
        for ds in ("sriqa_bench", "pipal"):
            r = h[(h.dataset == ds) & (h.metric == key)]
            if r.empty and key == "T_blk":
                r = h[(h.dataset == ds) & (h.metric == "judge_p_same")]
            cells.append(nf(r.srcc.iloc[0], 3) + " " + ci(r.srcc_lo.iloc[0], r.srcc_hi.iloc[0], 2) if len(r) else "--")
        if key in t.index:
            r = t.loc[key]
            cells += [nf(r.sel_cer, 3) + " " + ci(r.sel_lo, r.sel_hi, 3), nf(r.sel_cer_gen, 3)]
        else:
            cells += ["--", "--"]
        body.append(" & ".join(cells) + r" \\")
    body.append(r"\midrule")
    for b, nm in (("ORACLE", "Oracle"), ("RANDOM", "Random selection")):
        body.append(" & ".join([nm, "", "", "", nf(t.loc[b].sel_cer, 3), nf(t.loc[b].sel_cer_gen, 3)]) + r" \\")
    header = ("Score & Definition & SRIQA-Bench" + TC.dcite("sriqa_bench") + " SRCC [95\\% CI] & PIPAL" + TC.dcite("pipal") + " SRCC [95\\% CI] & Text-probe selection CER [95\\% CI] & Sel.\\ CER, generative only")
    return tabular(R_("1.7cm") + " " + R_("3.3cm") + " " + R_("2.4cm") + " " + R_("2.4cm") + " " + R_("2.5cm") + " " + R_("1.6cm"), header, body, tabcolsep="2pt")


def profile_table() -> str:
    p = pd.read_csv(RESULTS / "profile_policies.csv")
    p = p[(p.split == "test") & (p.trust == "judge")]
    body = []
    for pol, label in (("scalar_arith", "Scalar mix $\\lambda\\blkT+(1-\\lambda)Q$"), ("scalar_harm", "Scalar harmonic mean of $\\blkT$ and $Q$"),
                       ("profile_gate", "Constrained, best $Q$ among outputs with $\\blkT\\geq\\theta$")):
        x = p[p.policy == pol].sort_values("param")
        pn = "$\\lambda$" if pol.startswith("scalar") else "$\\theta$"
        for _, r in x.iterrows():
            body.append(" & ".join([label if r.name == x.index[0] else "", pn + "=" + nf(r.param, 2), nf(r.cer, 3) + " " + ci(r.cer_lo, r.cer_hi, 3), nf(r.q_regret, 3)]) + r" \\")
        body.append(r"\midrule")
    rnd = pd.read_csv(RESULTS / "profile_policies.csv")
    rnd = rnd[(rnd.split == "test") & (rnd.policy == "random")].iloc[0]
    body.append(" & ".join(["Random selection", "", nf(rnd.cer, 3), nf(rnd.q_regret, 3)]) + r" \\")
    return tabular("l l " + R_("3.0cm") + " r", "Policy & Parameter & OCR error of the selection (CER) [95\\% CI] & Quality regret", body)


# ---------------------------------------------------------------------------------------------------------------
# numbers quoted in the text that need a computation
# ---------------------------------------------------------------------------------------------------------------
def numbers(extra: dict | None = None) -> str:
    m = dict(extra or {})
    h = pd.read_csv(RESULTS / "halluc_metric_detection.csv")
    m["nHallucTest"] = int(h[h.split == "test"].n_images.max())
    m["nHallucDev"] = int(h[h.split == "dev"].n_images.max())
    m["nHallucAll"] = int(h[h.split == "all"].n_images.max())
    m["nHallucPairs"] = f"{int(h[h.split == 'test'].n_pairs.max()):,}".replace(",", "{,}")
    # NTIRE-25: official vs per-image aggregation
    f = pd.read_csv(RESULTS / "fragility_ntire_scores.csv")
    m["ntireOrderTau"] = f"{stats.kendalltau(f.official, f.per_image_mean).statistic:.3f}"
    m["ntireMaxAggDiff"] = f"{(f.official - f.per_image_mean).abs().max():.3f}"
    # seed variance of the diffusion models (second-seed runs, core subset)
    bench = AC.load_bench()
    s2 = []
    for fn in sorted(glob.glob(str(RESULTS / "metrics_seed2" / "*__*.csv"))):
        mdl, ds = os.path.basename(fn)[:-4].split("__")
        x = pd.read_csv(fn, dtype={"image_id": str})
        x["model"], x["dataset"] = mdl.replace("_s2", ""), ds
        s2.append(x)
    s2 = pd.concat(s2)
    s2["key"] = s2.dataset + "/" + s2.image_id
    mets = [c for c in ("psnr_y", "lpips_alex", "dists", "musiq", "maniqa", "clipiqa", "niqe") if c in s2.columns]
    dm, rho, taus = {}, [], []
    base_means = bench.groupby("model")[mets].mean()
    for mdl, g in s2.groupby("model"):
        g1 = bench[bench.model == mdl].set_index("key")
        for c in mets:
            a, b = g1.loc[g.key, c].to_numpy(float), g[c].to_numpy(float)
            dm[(mdl, c)] = b.mean() - a.mean()
            rho.append((stats.spearmanr(a, b).statistic, mdl, c))
    alt = base_means.copy()
    for mdl, g in s2.groupby("model"):
        alt.loc[mdl, mets] = g[mets].mean().to_numpy()
    for c in mets:
        taus.append(stats.kendalltau(base_means[c], alt[c]).statistic)
    m["nSeedModels"] = s2.model.nunique()
    m["seedMaxDPsnr"] = f"{max(abs(v) for (k, c), v in dm.items() if c == 'psnr_y'):.3f}"
    m["seedMaxDLpips"] = f"{max(abs(v) for (k, c), v in dm.items() if c == 'lpips_alex'):.3f}"
    m["seedMaxDMusiq"] = f"{max(abs(v) for (k, c), v in dm.items() if c == 'musiq'):.2f}"
    m["seedTauMin"] = f"{min(taus):.3f}"
    r_min = min(rho)
    m["seedRhoMin"] = f"{r_min[0]:.2f}"
    m["seedRhoMinModel"] = AC.PRETTY[r_min[1]]
    m["seedRhoMinMetric"] = PM.get(r_min[2], r_min[2])
    # what kind of OCR errors do the SR outputs produce? (readable-GT images, both engines, erroneous readings only)
    ocr = pd.concat([pd.read_csv(RESULTS / "textprobe_ocr_per_image.csv", dtype={"id": str}),
                     pd.read_csv(RESULTS / "textprobe_ocr_per_image_rapidocr.csv", dtype={"id": str})])
    ocr = ocr[ocr.engine.isin(["easyocr", "rapidocr"])]
    hrx = ocr[ocr.model == "hr"].groupby("id").exact_ci.min()
    ok = set(hrx.index[hrx == 1])
    e = ocr[(ocr.model != "hr") & ocr.id.isin(ok) & (ocr.exact_ci == 0)]
    m["ocrErrGarbledPct"] = f"{100 * e.garbage.mean():.0f}"
    m["ocrErrPlausiblePct"] = f"{100 * e.plaus_wrong.mean():.0f}"
    m["ocrErrTwinPct"] = f"{100 * e.twin_hit_ci.mean():.0f}"
    m["nOcrErrReadings"] = f"{len(e):,}".replace(",", "{,}")
    out = [r"% generated by code/make_tables_results.py -- do not edit by hand"]
    for k, v in m.items():
        out.append(rf"\newcommand{{\{k}}}{{{v}}}")
    print(m)
    return "\n".join(out) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="write the result tables and numeric macros into the flat LaTeX folder (paper_tables/)")
    ap.parse_args(argv)
    TC.check_keys()
    TABLES.mkdir(parents=True, exist_ok=True)
    extra: dict = {}
    write("res_bench_table.tex", bench_table())
    t, c = h1_robust_table()
    extra.update(c)
    write("res_h1_robust_table.tex", t)
    write("res_h1_table.tex", h1_table())
    write("res_human_table.tex", human_table())
    write("res_human_compact_table.tex", human_compact_table())
    write("res_paired_table.tex", paired_table())
    write("res_family_table.tex", family_table())
    write("res_gtflaw_main_table.tex", gtflaw_main_table())
    write("res_gtflaw_diffpairs_table.tex", gtflaw_diffusion_pairs_table())
    write("res_gtflaw_table.tex", gtflaw_table())
    write("res_halluc_table.tex", halluc_table())
    hf, c = halluc_filter_table()
    extra.update(c)
    hf = hf.split("\n%%SPLIT%%\n")
    write("res_halluc_filter_ssi_table.tex", hf[0])
    write("res_halluc_filter_sel_table.tex", hf[1])
    write("res_ocr_table.tex", ocr_table())
    write("res_letter_table.tex", letter_table())
    fr = fragility_table().split("\n%%SPLIT%%\n")
    write("res_fragility_table.tex", fr[0])
    write("res_fragility_terms_table.tex", fr[1])
    write("res_prior_table.tex", prior_table())
    write("res_candidates_table.tex", candidates_table())
    write("res_candidates_full_table.tex", candidates_full_table())
    write("res_profile_table.tex", profile_table())
    write("res_numbers.tex", numbers(extra))
    return 0


if __name__ == "__main__":
    sys.exit(main())
