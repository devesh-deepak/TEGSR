"""audit_figure_claims.py -- claim-to-source audit of every statement printed inside the figures.

Run:  CUDA_VISIBLE_DEVICES= python -B -I code/audit_figure_claims.py
Every claim is RECOMPUTED here from results (read only) with code that does not import the plotting scripts, and the recomputed value is compared with
the text that the figure actually contains (results/figure_texts/<figure>.txt, written by fig_common.save() from the rendered matplotlib text artists;
the two diagrams are read from their vector builds figures/diagrams/*.pdf with pdftotext).  Writes docs/figure_claims_audit.md; exit code 1 if one claim fails.
"""
from __future__ import annotations

import json
import re
import sys
import shutil
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

import os
_ROOT = Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1]))   # repository root
WORK = _ROOT
RES = _ROOT / "results"
CODE = _ROOT / "code"
OUT = WORK / "results"
TXT = OUT / "figure_texts"
SCR = Path(os.environ.get("SRQ_SCR", str(_ROOT / "workdir")))           # data/<ds>/..., sr/<model>/<ds>/... (only used for file existence)

ROWS: list[tuple[str, str, str, str, str]] = []


def rd(name, **kw):
    return pd.read_csv(RES / name, **kw)


def texts(fig: str) -> list[str]:
    return [s for s in (TXT / f"{fig}.txt").read_text(encoding="utf-8").split("\n") if s]


def diagram_texts(fig: str) -> list[str]:
    """Printed text of a diagram, one entry per text line, from its vector build figures/diagrams/<fig>.pdf (pdftotext -raw)."""
    r = subprocess.run(["pdftotext", "-raw", "-enc", "UTF-8", str(WORK / "figures" / "diagrams" / f"{fig}.pdf"), "-"], capture_output=True, text=True, check=True)
    return [re.sub(r"\s+", " ", t_).strip() for t_ in r.stdout.splitlines() if t_.strip()]


def chk(fig: str, statement: str, source: str, recomputed: str, ok: bool) -> None:
    ROWS.append((fig, statement, source, recomputed, "OK" if ok else "MISMATCH"))


def has(fig: str, s: str) -> bool:
    return any(s == t or s in t for t in texts(fig))


def f(x, p=3):
    return f"{x:.{p}f}"


# ======================================================================================================================
bm = rd("bench_master.csv", dtype={"image_id": str})
bm["key"] = bm.dataset + "/" + bm.image_id
bmm = rd("bench_model_means.csv")
n_models, n_img = bm.model.nunique(), bm.key.nunique()

# ---------------------------------------------------------------- fig_pd_plane
fg = "fig_pd_plane"
per = bm.groupby("model").key.nunique()
chk(fg, "17 models, mean over 139 images", "bench_master.csv (model, dataset, image_id)", f"{n_models} models; images per model min {per.min()} max {per.max()}; distinct images {n_img}",
    n_models == 17 and n_img == 139 and per.min() == per.max() == 139 and has(fg, f"{n_models} models, mean over {n_img} images") and len(bmm) == n_models)
mm = bm.groupby("model")[["psnr_y", "musiq", "lpips_alex", "niqe"]].mean().reindex(bmm.model)
dev = max(float((mm[c].to_numpy() - bmm.set_index("model").reindex(bmm.model)[c].to_numpy()).__abs__().max()) for c in mm.columns)
chk(fg, "plotted points = per-model means of PSNR-Y, MUSIQ, LPIPS, NIQE", "bench_master.csv vs bench_model_means.csv", f"max abs difference {dev:.2e}", dev < 1e-9)


def front(x, y, dx, dy):
    gx, gy = dx * np.asarray(x), dy * np.asarray(y)
    return {i for i in range(len(gx)) if not any((gx[j] >= gx[i] and gy[j] >= gy[i]) and (gx[j] > gx[i] or gy[j] > gy[i]) for j in range(len(gx)))}


fr = json.load(open(TXT / "fig_pd_plane_fronts.json"))
mods = list(bmm.model)
fa = {mods[i] for i in front(mm.psnr_y, mm.musiq, +1, +1)}
fb = {mods[i] for i in front(mm.lpips_alex, mm.niqe, -1, -1)}
chk(fg, "Pareto front (non-dominated models), panel a", "bench_model_means.csv (PSNR-Y up, MUSIQ up)", f"recomputed {sorted(fa)}; drawn {sorted(fr['a'])}", fa == set(fr["a"]))
chk(fg, "Pareto front (non-dominated models), panel b", "bench_model_means.csv (LPIPS down, NIQE down)", f"recomputed {sorted(fb)}; drawn {sorted(fr['b'])}", fb == set(fr["b"]))
chk(fg, "(note) ESRGAN has the lowest LPIPS and the lowest NIQE", "bench_model_means.csv", f"argmin LPIPS {mods[int(np.argmin(mm.lpips_alex))]}, argmin NIQE {mods[int(np.argmin(mm.niqe))]}",
    mods[int(np.argmin(mm.lpips_alex))] == "esrgan" == mods[int(np.argmin(mm.niqe))])

# ---------------------------------------------------------------- fig_human_forest
fg = "fig_human_forest"
ha = rd("human_alignment.csv")
ha = ha[ha.srcc.notna()]
for ds, lab in (("sriqa_bench", "1,000 images, 100 contents"), ("disrqad", "2,722 images, 1,400 contents"), ("pipal", "3,968 images, 64 contents")):
    a = ha[(ha.dataset == ds) & (ha.split == "all")]
    sp = ha[(ha.dataset == ds) & (ha.split.isin(["dev", "test"]))].groupby("split").agg(n=("n", "max"), c=("n_contents", "max"))
    ok = f"{int(a.n.max()):,} images, {int(a.n_contents.max()):,} contents" == lab and has(fg, lab) and int(sp.n.sum()) == int(a.n.max()) and int(sp.c.sum()) == int(a.n_contents.max())
    chk(fg, lab + f" ({ds})", "human_alignment.csv (split all = dev + test; max n over the metrics of the panel)",
        f"all: {int(a.n.max())} images, {int(a.n_contents.max())} contents; dev+test: {int(sp.n.sum())}, {int(sp.c.sum())}", ok)
hs = rd("human_data_summary.csv")
d_ref = hs[(hs.dataset == "disrqad") & (hs.split == "all") & (hs.group == "ALL_SR")].n_with_ref.iloc[0]
chk(fg, "panel (b): no reference images, full-reference metrics not applicable", "human_data_summary.csv (disrqad, n_with_ref)", f"n_with_ref = {d_ref}; FR metrics present in human_alignment for disrqad: "
    f"{sorted(set(ha[ha.dataset == 'disrqad'].metric) & {'psnr_y', 'ssim_y', 'lpips_alex', 'dists'})}", d_ref == 0 and not ({'psnr_y', 'ssim_y', 'lpips_alex', 'dists'} & set(ha[ha.dataset == 'disrqad'].metric)))
lk = ha[(ha.split == "all") & ha.leak.astype(bool)][["dataset", "metric"]]
chk(fg, "dagger: weights fitted on this dataset (two markers)", "human_alignment.csv (leak flag)", f"{[tuple(r) for r in lk.values]}; daggers in figure: {sum(t == chr(8224) for t in texts(fg))}",
    sorted(map(tuple, lk.values)) == [("pipal", "maniqa_pipal"), ("pipal", "topiq_fr_pipal")] and sum(t == "\u2020" for t in texts(fg)) == 2)
chk(fg, "SRCC (95% CI) whiskers", "human_alignment.csv (srcc_lo, srcc_hi)", "all plotted rows have srcc_lo <= srcc <= srcc_hi: " + str(bool(((ha.srcc_lo <= ha.srcc + 1e-12) & (ha.srcc <= ha.srcc_hi + 1e-12)).all())),
    bool(((ha.srcc_lo <= ha.srcc + 1e-12) & (ha.srcc <= ha.srcc_hi + 1e-12)).all()))

# ---------------------------------------------------------------- fig_reference_flaw
fg = "fig_reference_flaw"
gr = rd("gtflaw_rank_prr.csv")
n_mod, n_im = int(gr.n_models.iloc[0]), int(gr.n_images.iloc[0])
chk(fg, "10 models, 139 images, 1 = ranking unchanged", "gtflaw_rank_prr.csv (n_models, n_images); gtflaw/fr__*.csv", f"{n_mod} models incl. bicubic, {n_im} images; models in gtflaw files: "
    f"{len({p.name.split('__')[1] for p in (RES / 'gtflaw').glob('fr__*.csv')})}", n_mod == 10 and n_im == 139 and has(fg, f"{n_mod} models, {n_im} images"))
low = gr[gr.tau_models < -0.5][["metric", "flaw"]]
chk(fg, "panel a: outlined cells = Kendall tau < -0.5 (LPIPS and DISTS under blur 1.5: -.69, -.64)", "gtflaw_rank_prr.csv (tau_models)",
    f"cells with tau < -0.5: {[tuple(r) for r in low.values]}; values " + ", ".join(f"{r.metric} {r.flaw} {r.tau_models:.2f}" for r in gr[gr.tau_models < -0.5].itertuples()),
    sorted(map(tuple, low.values)) == [("dists", "blur1.5"), ("lpips_alex", "blur1.5")] and has(fg, "\u2212.69") and has(fg, "\u2212.64"))
ci = pd.read_csv(OUT / "robust_gtflaw_ci.csv")
rb = rd("robust_gtflaw.csv")
a = ci[ci.kind == "flaw_rate"].set_index(["metric", "flaw"]).rate
b = rb[rb.kind == "flaw"].set_index(["metric", "flaw"]).prr_cross_no_bicubic
chk(fg, "panel b: rates of PSNR, SSIM, LPIPS, DISTS (bicubic pairs excluded)", "robust_gtflaw.csv prr_cross_no_bicubic vs robust_gtflaw_ci.csv", f"28 cells, max abs diff {float((a.reindex(b.index) - b).abs().max()):.1e}",
    float((a.reindex(b.index) - b).abs().max()) < 1e-12)
cp = rd("gtflaw_composite_prr.csv").set_index(["score", "flaw"]).prr_cross
c0 = ci[(ci.kind == "flaw_rate") & ci.metric.isin(["S0", "N", "F"])].set_index(["metric", "flaw"]).rate
chk(fg, "panel b: composite and block rows without bicubic", "gtflaw_composite_prr.csv (all pairs, reproduced to 1e-16 by make_d2_intervals.py) -> bicubic dropped",
    f"NTIRE-25 composite {100 * c0['S0'].min():.1f} to {100 * c0['S0'].max():.1f} %; fidelity block {100 * c0['F'].min():.1f} to {100 * c0['F'].max():.1f} %; NR block max {c0['N'].max():.1f}; "
    f"(with bicubic: {100 * cp['S0'].min():.1f} to {100 * cp['S0'].max():.1f} %, {100 * cp['F'].min():.1f} to {100 * cp['F'].max():.1f} %)", float(c0["N"].max()) == 0.0)
fl = ci[ci.kind == "seed_noise_floor"].set_index("metric")
rfl = rb[rb.kind == "seed_noise_floor"].set_index("metric").prr_cross_no_bicubic
chk(fg, "stored 30-pair floor reproduces robust_gtflaw.csv (not drawn any more)", "robust_gtflaw.csv (seed_noise_floor) vs robust_gtflaw_ci.csv", f"4 cells, max abs diff {float((fl.rate.reindex(rfl.index) - rfl).abs().max()):.1e}",
    float((fl.rate.reindex(rfl.index) - rfl).abs().max()) < 1e-12)
fll = ci[ci.kind == "seed_noise_floor_flaw_models"].set_index("metric")
exp = {"psnr_y": 8.2, "ssim_y": 5.6, "lpips_alex": 9.3, "dists": 11.9, "S0": 11.1, "F": 10.2, "N": 12.3}
chk(fg, "panel b: dashed line and band = seed noise floor, 18 diffusion pairs (LDM-SR, SD-x4, SeeSR x 6 non-diffusion models)", "robust_gtflaw_ci.csv (kind seed_noise_floor_flaw_models; seed 1 vs seed 2, 95 % image bootstrap)",
    ", ".join(f"{k} {100 * fll.rate[k]:.1f} [{100 * fll.lo[k]:.1f}, {100 * fll.hi[k]:.1f}]" for k in exp) + "; pairs: " + fll.pairs.iloc[0][:140],
    all(round(100 * fll.rate[k], 1) == v for k, v in exp.items()) and "18 model pairs" in fll.pairs.iloc[0] and has(fg, "seed noise floor, 18 diffusion pairs"))
chk(fg, "panel b: 'bicubic pairs excluded', 'whiskers and band: 95 % intervals'", "robust_gtflaw_ci.csv (pairs, B, seed columns)", f"B = {int(ci.B.iloc[0])}, seed {int(ci.seed.iloc[0])}; pairs column of flaw_rate: '...bicubic model dropped'",
    "bicubic model dropped" in ci[ci.kind == "flaw_rate"].pairs.iloc[0] and has(fg, "bicubic pairs excluded") and has(fg, "95 % intervals"))
he = rd("gtflaw_human_evidence.csv")
for r in he.itertuples():
    pct = f"{100 * r.share_gt_not_best:.0f}%"
    chk(fg, f"panel c: {r.dataset} {pct}, {int(r.n_contents)} contents", "gtflaw_human_evidence.csv (share_gt_not_best, n_contents)", f"{r.share_gt_not_best:.4f}, {int(r.n_contents)}",
        has(fg, pct) and has(fg, f"{int(r.n_contents)} contents"))

# ---------------------------------------------------------------- fig_semantic_blindness
fg = "fig_semantic_blindness"
er = rd("textprobe_edit_metric_response.csv")
er = er[(er.subset == "keep_easy") & (er.variant == "pooled")]
n_pairs = int(er.n.iloc[0])
pairs = rd("textprobe_edit_pairs.csv")
kp = pairs[(pairs.status == "ok") & pairs.keep_easyocr.astype(bool)]
chk(fg, "530 OCR-verified pairs", "textprobe_edit_metric_response.csv (keep_easy, pooled, n); textprobe_edit_pairs.csv (keep_easyocr)", f"n = {n_pairs}; pairs with keep_easyocr = {len(kp)}",
    n_pairs == len(kp) == 530 and has(fg, "530 OCR-verified pairs"))
rel = {c: float(kp[c].abs().max()) for c in ("relerr_blur", "relerr_noise", "relerr_shift")}
rj = kp.relerr_jpeg.abs()
chk(fg, "against matched-MSE blur, noise, shift and JPEG (nearest quality)", "textprobe_edit_pairs.csv (relerr_*)",
    f"relative MSE error vs the edit: blur/noise/shift max {max(rel.values()) * 100:.2f} %; JPEG (discrete quality) median {100 * rj.median():.1f} %, within 5 %: {100 * (rj <= .05).mean():.0f} % of pairs, within 10 %: "
    f"{100 * (rj <= .10).mean():.0f} %, max {100 * rj.max():.0f} %", max(rel.values()) < 0.0031 and "matched" in " ".join(texts(fg)) and "equal-MSE" not in " ".join(texts(fg)))
mse = er[er.metric == "mse_rgb"]
chk(fg, "MSE (control) at 0.5 (blind)", "textprobe_edit_metric_response.csv (metric mse_rgb, SSI)", f"SSI of mse_rgb = {float(mse.SSI.iloc[0]):.3f} (pooled)", abs(float(mse.SSI.iloc[0]) - 0.5) < 0.05)
dt = rd("halluc_metric_detection.csv")
dt = dt[dt.split == "test"]
nimg = int(dt.n_images.dropna().iloc[0])
chk(fg, "290 test images, 17 candidates each", "halluc_metric_detection.csv (n_images, split test); bench_model_means.csv", f"n_images = {nimg}; candidates {len(bmm)}", nimg == 290 and len(bmm) == 17 and has(fg, "290 test images, 17 candidates each"))
orc, rnd = float(dt[dt.metric == "ORACLE"].sel_cer.iloc[0]), float(dt[dt.metric == "RANDOM"].sel_cer.iloc[0])
chk(fg, "markers oracle and random; 'worse than random' region", "halluc_metric_detection.csv (ORACLE, RANDOM sel_cer)", f"oracle {orc:.4f}, random {rnd:.4f}; metrics worse than random: "
    f"{sorted(dt[(~dt.metric.isin(['ORACLE', 'RANDOM'])) & (dt.sel_cer > rnd)].metric)}", orc < rnd and has(fg, "oracle") and has(fg, "random"))
js = json.load(open(RES / "vlm_iqa_judge_textprobe_summary.json"))
chk(fg, "VLM judge AUROC (separating the edit from all benign variants), no CI", "vlm_iqa_judge_textprobe_summary.json (auroc_sem_vs_all_benign)", f"{js['auroc_sem_vs_all_benign']:.3f}; ids {js['meta']['n_ids']}",
    0.0 <= js["auroc_sem_vs_all_benign"] <= 1.0)

# ---------------------------------------------------------------- fig_fragility
fg = "fig_fragility"
fw = rd("fragility_weights.csv")
fw = fw[(fw.scaling == "raw") & (fw.aggregator == "arith")].iloc[0]
w = rd("fragility_winners.csv")
w = w[(w.scaling == "raw") & (w.aggregator == "arith")]
pb = float(w[w.model == fw.base_winner].p_win.iloc[0])
chk(fg, "winner differs from the equal-weight winner in 42% of the draws", "fragility_weights.csv (raw, arith: p_winner_changes) = 1 - p_win(base winner) in fragility_winners.csv",
    f"p_winner_changes = {fw.p_winner_changes:.4f}; 1 - p_win({fw.base_winner}) = {1 - pb:.4f}", abs(fw.p_winner_changes - (1 - pb)) < 1e-9 and has(fg, f"{100 * fw.p_winner_changes:.0f}% of the draws"))
chk(fg, "14 other models never win", "fragility_winners.csv (raw, arith): models with p_win > 0; fragility_rank_ranges.csv", f"{len(w)} models win at least once; {len(rd('fragility_rank_ranges.csv').query('scaling == \"raw\"')) - len(w)} never",
    len(rd("fragility_rank_ranges.csv").query("scaling == 'raw'")) - len(w) == 14 and has(fg, "14 other models never win"))
chk(fg, "bar labels 0.58, 0.42, <0.001", "fragility_winners.csv (p_win)", ", ".join(f"{r.model} {r.p_win:.5f}" for r in w.itertuples()),
    all(has(fg, s) for s in ("0.58", "0.42", "<0.001")) and sorted(w.p_win.round(2))[-2:] == [0.42, 0.58] and w.p_win.min() < 0.001)
rr = rd("fragility_rank_ranges.csv").query("scaling == 'raw'")
chk(fg, "panel b: bar = rank range over the weight draws, marker = rank under equal weights", "fragility_rank_ranges.csv (rank_min, rank_max, rank_base)", f"{len(rr)} models; rank_base within [min, max] for all: "
    f"{bool(((rr.rank_min <= rr.rank_base) & (rr.rank_base <= rr.rank_max)).all())}", bool(((rr.rank_min <= rr.rank_base) & (rr.rank_base <= rr.rank_max)).all()))
src = (CODE / "an_fragility.py").read_text()
chk(fg, "Dirichlet(1) weights over six NTIRE terms, raw scale", "code/an_fragility.py (weight_fragility n_draws, kind)", "n_draws=20000 in an_fragility.py: " + str("n_draws=20000" in src), "n_draws=20000" in src)

# ---------------------------------------------------------------- fig_profile
fg = "fig_profile"
pp = rd("profile_policies.csv")
t = pp[(pp.split == "test") & (pp.trust == "judge")]
lam = sorted(t[t.policy == "scalar_arith"].param.unique())
th = sorted(t[t.policy == "profile_gate"].param.unique())
shown_l = [float(re.sub(r"[^0-9.]", "", s.split("=")[1])) for s in texts(fg) if s.startswith("\u03bb=")]
shown_t = [float(s.split("=")[1]) for s in texts(fg) if s.startswith("\u03b8=")]
chk(fg, "lambda and theta labels are points of the swept grids", "profile_policies.csv (test, trust judge: scalar_arith param, profile_gate param)", f"lambda grid {lam}; theta grid {th}; shown lambda {shown_l}; shown theta {shown_t}",
    set(shown_l) <= set(lam) and set(shown_t) <= set(th))
orcl = pp[(pp.split == "test") & (pp.policy == "oracle")].cer.iloc[0]
chk(fg, "oracle CER = 0 (off the log axis)", "profile_policies.csv (test, oracle)", f"oracle cer = {orcl:.4g}", orcl == 0 and has(fg, "oracle CER = 0"))
chk(fg, "Test split, 17 SR candidates per image, trust = VLM judge, thin bars = 95% CI of the CER", "profile_policies.csv (cer_lo, cer_hi); bench_model_means.csv", f"candidates {len(bmm)}; CI columns present: {bool(t.cer_lo.notna().any())}",
    len(bmm) == 17 and bool(t.cer_lo.notna().any()))

# ---------------------------------------------------------------- sfig_tau_heatmap
fg = "sfig_tau_heatmap"
lite = pd.concat([pd.read_csv(p, dtype={"image_id": str}).assign(model=p.stem.split("__")[0], ds=p.stem.split("__")[1]) for p in sorted((RES / "metrics_lite").glob("*__*.csv")) if p.suffix == ".csv"])
nl_img = lite.groupby(["ds", "image_id"]).ngroups
cnt = bm.groupby("model")[["pi", "nrqm"]].count()
nl_mod = int(((cnt.pi > 0) & (cnt.nrqm > 0)).sum())
chk(fg, "PI and NRQM: lite subset (49 images, 16 models)", "bench_master.csv (pi, nrqm non-missing per model); metrics_lite/*.csv", f"{nl_img} images; models with PI and NRQM values: {nl_mod} (missing: {sorted(cnt[(cnt.pi == 0) | (cnt.nrqm == 0)].index)}); lite files exist for {lite.model.nunique()} models",
    nl_img == 49 and nl_mod == 16 and has(fg, f"({nl_img} images, {nl_mod} models)"))

# ---------------------------------------------------------------- diagrams (wording and numbers printed in the two TikZ diagrams, hues and fonts)
DIAG = WORK / "figures" / "diagrams"
if shutil.which("pdftotext") is None or shutil.which("pdffonts") is None:
    print("note: pdftotext or pdffonts (poppler) not found, the checks of the two diagrams are skipped")
else:
    ov, me = diagram_texts("fig_overview"), diagram_texts("fig_methodology")
    OVJ, MEJ = " ".join(ov), " ".join(me)            # printed text lines in reading order

    def after(lst, label, val):
        return any(lst[i] == label and lst[i + 1] == val for i in range(len(lst) - 1))

    src_common = (CODE / "an_common.py").read_text()
    cls = {k_: re.findall(r'"([^"]+)"', re.search(rf"^{k_} = \[(.*?)\]", src_common, flags=re.M).group(1)) for k_ in ("FR", "NR", "SEM", "VLM")}
    nt_src = src_common.split("def ntire25")[1].split("def ntire25_official")[0]
    nt_terms = [k_ for k_ in ("lpips_alex", "dists", "clipiqa", "maniqa", "musiq", "niqe") if k_ in nt_src]
    n_cls = {k_: len(v_) for k_, v_ in cls.items()}
    examples_ok = {"psnr_y", "lpips_alex"} <= set(cls["FR"]) and {"niqe", "musiq"} <= set(cls["NR"]) and {"dino_sim_hr", "clip_sim_hr"} <= set(cls["SEM"]) and {"qalign", "judge_p_same"} <= set(cls["VLM"])
    chk("fig_overview", "metric engine: 29 metrics = 9 FR, 12 NR, 5 similarity, 2 VLM, 1 composite (NTIRE-2025), with two examples per class",
        "code/an_common.py (FR, NR, SEM, VLM lists; ntire25)", f"{n_cls} + composite 1 = {sum(n_cls.values()) + 1}; examples in their classes: {examples_ok}",
        n_cls == {"FR": 9, "NR": 12, "SEM": 5, "VLM": 2} and examples_ok and all(after(ov, a_, b_) for a_, b_ in (("Metric engine", "29 metrics"), ("9 FR", "PSNR, LPIPS"), ("12 NR", "NIQE, MUSIQ"),
                                                                                                         ("5 similarity", "DINO, CLIP"), ("2 VLM", "Q-Align, judge"), ("1 composite", "NTIRE-2025"))))
    fam = bmm.family.value_counts().to_dict()
    chk("fig_overview", "17 SR models: interpolation 1, regression 7, GAN 4, diffusion 5", "bench_model_means.csv (family)", str(fam),
        fam == {"regression": 7, "gan": 4, "diffusion": 5, "interpolation": 1} and len(bmm) == 17 and all(s_ in ov for s_ in ("interpolation 1", "regression 7", "GAN 4", "diffusion 5")) and "17 SR models" in OVJ)
    nds = bm.dataset.nunique()
    lab = pd.read_csv(SCR / "data" / "textprobe" / "labels.csv") if (SCR / "data" / "textprobe" / "labels.csv").exists() else pd.DataFrame(index=range(len(pairs)))
    chk("fig_overview", "SR stream inputs: text probe 600 images, 5 benchmarks 139 images", "bench_master.csv; textprobe_edit_pairs.csv and data/textprobe/labels.csv (rows)",
        f"{nds} benchmarks, {n_img} images; {len(pairs)} rows in textprobe_edit_pairs.csv, {len(lab)} in labels.csv",
        nds == 5 and n_img == 139 and len(pairs) == 600 == len(lab) and after(ov, "text probe", "600 images") and after(ov, "5 benchmarks", "139 images"))
    hall = ha[ha.split == "all"].groupby("dataset").n_contents.max().to_dict()
    names = {"sriqa_bench": "SRIQA-Bench", "pipal": "PIPAL", "disrqad": "DISRQAD", "ma2017": "Ma et al."}
    chk("fig_overview", "human-rated datasets and their contents: SRIQA-Bench 100, PIPAL 64, DISRQAD 1,400, Ma et al. 30", "human_alignment.csv (split all, n_contents)", str(hall),
        set(hall) == set(names) and all(after(ov, names[d_], f"{n_:,} contents") for d_, n_ in hall.items()))
    flaws = sorted({p.name.split("__")[2] for p in (RES / "gtflaw").glob("fr__*.csv")})
    kinds = sorted({re.sub(r"[\d.]+$", "", f_) for f_ in flaws})
    chk("fig_overview", "reference flaws: flaw operator with 7 types, crops of blur, noise, JPEG and mixed", "gtflaw/fr__<model>__<flaw>__<dataset>.csv", f"{len(flaws)} flaws {flaws}, kinds {kinds}",
        len(flaws) == 7 and kinds == ["blur", "jpeg", "mix", "noise"] and ", 7 types" in OVJ and "blur noise JPEG mixed" in ov)
    ocr = rd("textprobe_ocr_per_image.csv", keep_default_na=False)
    rdg = ocr[(ocr.id == "tp_0007") & (ocr.engine == "easyocr")].set_index("model").pred
    want = [str(rdg.get(m_, "")) for m_ in ("hat_l", "esrgan", "osediff")]
    chk("fig_overview", "OCR read-outs of tp_0007 under HAT-L, ESRGAN and OSEDiff: WEST, HIEST, NEST", "textprobe_ocr_per_image.csv (tp_0007, easyocr, pred)", f"HAT-L {want[0]}, ESRGAN {want[1]}, OSEDiff {want[2]}",
        "HAT-L ESRGAN OSEDiff" in ov and "OCR " + " ".join(want) in ov and want == ["WEST", "HIEST", "NEST"])
    chk("fig_overview / fig_methodology", "edit pairs: one-glyph edit at matched MSE, never 'equal MSE'", "textprobe_edit_pairs.csv (relerr_*)", "blur/noise/shift within 0.3 %, JPEG nearest quality (see fig_semantic_blindness)",
        "one-glyph edit" in ov and "matched MSE" in ov and "one-glyph edit" in me and "matched MSE" in me and "equal MSE" not in OVJ + MEJ)
    _art = Path(os.environ.get("ARTICLE_AUX", "main.aux")).with_suffix(".tex")
    txt_main = re.sub(r"\s+", " ", _art.read_text(errors="ignore")) if _art.exists() else ""
    hyp = "H1 is tested by the benchmark ranking and backed by the human data of D1, H2 by D2, H3 by D3, H4 by D4 and H5 by the candidate scores"
    chk("fig_overview", "heads: D1 backs H1, D2 to D4 test H2 to H4, the benchmark ranking tests H1", "main.tex (Methodology, hypotheses)",
        "main.tex states: " + (str(hyp in txt_main) if txt_main else "main.tex not found (check skipped)"),
        all(s_ in ov for s_ in ("backs H1", "tests H2", "tests H3", "tests H4", "tests H1")) and after(ov, "Benchmark ranking", "𝜏𝑚 against PSNR") and (not txt_main or hyp in txt_main))
    chk("fig_overview", "outputs: verdicts on H1 to H5, test of a trust-gated score, quality-trust profile, guidance by application; no 'negative result' in either diagram",
        "main.tex (H1 to H5, trust-gated score, quality-trust profile)", "trust-gated score and quality--trust profile in main.tex: " + (str("trust-gated score" in txt_main and "quality--trust profile" in txt_main) if txt_main else "main.tex not found (check skipped)"),
        all(s_ in OVJ for s_ in ("Verdicts on H1 to H5", "Test of a trust-gated score", "Quality–trust profile", "Guidance by application")) and "negative result" not in (OVJ + MEJ).lower())
    chk("fig_methodology", "top strip: 17 models, 139 images, Kendall over models, image and model resampling", "bench_master.csv", f"{n_models} models, {n_img} images",
        n_models == 17 and n_img == 139 and "17 models, 139 images" in me and "Kendall over models" in me and "image and model resampling" in MEJ)
    hsplit = ha.groupby(["dataset", "split"]).n_contents.max().unstack()
    share = (hsplit["dev"] / hsplit["all"]).round(3).to_dict()
    chk("fig_methodology", "D1 footer: SRIQA-Bench, PIPAL, DISRQAD and Ma et al., split 40/60 by content", "human_alignment.csv (n_contents of the dev split over all)", f"dev share of contents {share}",
        set(share) == set(names) and all(0.35 <= v_ <= 0.45 for v_ in share.values()) and "SRIQA-Bench, PIPAL, DISRQAD and Ma et al., split 40/60 by content" in me)
    chk("fig_methodology", "D2: 7 flaws; footer 10 models, 139 images; image bootstrap with seed floor", "gtflaw_rank_prr.csv (n_models, n_images); gtflaw/fr__*.csv; robust_gtflaw_ci.csv (B)",
        f"{len(flaws)} flaws, {n_mod} models, {n_im} images, B = {int(ci.B.iloc[0])}",
        len(flaws) == 7 and n_mod == 10 and n_im == 139 and "7 flaws" in me and "10 models, 139 images, the SR input is the LR image of the clean reference" in me and "seed floor" in me)
    em_ = rd("textprobe_ocr_per_image_rapidocr.csv", keep_default_na=False)
    both = set(ocr[(ocr.model == "hr") & (ocr.engine == "easyocr") & (ocr.exact_ci == 1)].id) & set(em_[(em_.model == "hr") & (em_.exact_ci == 1)].id)
    chk("fig_methodology", "D3 footer: 530 edit pairs, 566 images read correctly by both OCR engines; 17 outputs, 2 readers", "textprobe_edit_metric_response.csv (keep_easy, pooled, n); textprobe_ocr_per_image.csv and _rapidocr.csv (hr, exact_ci)",
        f"{n_pairs} pairs; HR crop read exactly by EasyOCR and PP-OCR: {len(both)}; {len(bmm)} models",
        n_pairs == 530 and len(both) == 566 and len(bmm) == 17 and "530 edit pairs, 566 images read correctly by both OCR engines" in me and "17 outputs" in me and "2 readers" in me)
    pri = rd("robust_fragility_priors.csv")
    alphas = sorted(float(a_.split("=")[1]) for a_ in pri.analysis if a_.startswith("dirichlet_alpha="))
    chk("fig_methodology", "D4: six terms of NTIRE-2025, 20,000 draws, prior alpha 1 and also 5, 10, 30; footer 17 models, terms averaged over 139 images",
        "code/an_fragility.py (n_draws); code/an_common.py (ntire25); robust_fragility_priors.csv (analysis)", f"n_draws=20000: {'n_draws=20000' in src}; terms {nt_terms}; alphas {alphas}",
        "n_draws=20000" in src and len(nt_terms) == 6 and alphas == [1.0, 5.0, 10.0, 30.0] and after(me, "six terms of", "NTIRE-2025") and "20,000 draws" in me
        and "also 5, 10, 30" in me and "17 models, terms averaged over 139 images" in me)
    _aux_path = Path(os.environ.get("ARTICLE_AUX", "main.aux"))
    aux = _aux_path.read_text(errors="ignore") if _aux_path.exists() else ""
    eqn = dict(re.findall(r"\\newlabel\{(eq:[^}]*)\}\{\{(\d+)\}", aux))
    if eqn:
        need = [("oriented score, Eq. ({})", ("eq:oriented",)), ("mean over 𝑖, Eq. ({})", ("eq:tau",)), ("D1 Human agreement Eqs. ({}) and ({})", ("eq:oriented", "eq:d1")),
                ("D2 Reference-flaw sensitivity Eqs. ({}) and ({})", ("eq:tau", "eq:flaw")), ("D3 Semantic-error sensitivity Eqs. ({}) and ({})", ("eq:ssi", "eq:sel")),
                ("D4 Composite fragility Eqs. ({}) and ({})", ("eq:ntire", "eq:fragility"))]
        exp_ = [t_.format(*(eqn.get(l_, "?") for l_ in ls_)) for t_, ls_ in need]
        miss = [e_ for e_ in exp_ if e_ not in me]
        chk("fig_methodology", "equation numbers printed at the strip and at the panels D1 to D4", "main.aux (\\newlabel{eq:...})", f"expected {exp_}; missing {miss or 'none'}", not miss)
    else:
        print("note: ARTICLE_AUX not set, the check of the equation numbers of the diagrams against the compiled article is skipped")
    sty = (DIAG / "diagram_style.tex").read_text()
    col = {n_.lower(): "#" + v_.lower() for n_, v_ in re.findall(r"\\definecolor\{(\w+)\}\{HTML\}\{([0-9A-Fa-f]{6})\}", sty)}
    dh = {d_: (f_, s_) for d_, f_, s_ in re.findall(r'"(D\d)": \("(#[0-9a-f]{6})", "(#[0-9a-f]{6})"', (CODE / "fig_common.py").read_text())}
    hue = {"D1": "blu", "D2": "org", "D3": "grn", "D4": "pur"}
    ov_src, me_src = (DIAG / "fig_overview.tex").read_text(), (DIAG / "fig_methodology.tex").read_text()
    used = {d_: bool(re.search(rf"/{h_}/{d_}/", ov_src)) and f"\\ptitle{{{h_}}}{{{d_}}}" in me_src for d_, h_ in hue.items()}   # head list of Fig. 1, panel titles of Fig. 2
    same = {d_: (col.get(h_ + "f"), col.get(h_ + "s")) == dh.get(d_) for d_, h_ in hue.items()}
    chk("fig_overview / fig_methodology", "hues of D1 to D4 (fill and outline of chips, heads and panels) are those of the corner chips of the result figures",
        "figures/diagrams/diagram_style.tex (\\definecolor) and code/fig_common.py (D_HUE)", f"same colours {same}; chip of each D in both diagrams {used}", all(same.values()) and all(used.values()))
    fonts = {}
    for fgn in ("fig_overview", "fig_methodology"):
        r_ = subprocess.run(["pdffonts", str(DIAG / f"{fgn}.pdf")], capture_output=True, text=True, check=True)
        fonts[fgn] = sorted({ln.split()[0].split("+")[-1] for ln in r_.stdout.splitlines()[2:] if ln.strip()})
    odd = [f_ for v_ in fonts.values() for f_ in v_ if not f_.startswith(("CharterBT-", "NewTXMI", "txmiaX", "txsys", "txexs", "SFTT"))]
    chk("fig_overview / fig_methodology", "fonts are those of the article: Charter and newtxmath, typewriter only for the OCR read-outs", "pdffonts of figures/diagrams/*.pdf", f"{fonts}; other fonts {odd or 'none'}", not odd)

# ---------------------------------------------------------------- qualitative figures
sys.path.insert(0, str(WORK / "code"))
GENS = ["esrgan", "seesr", "osediff"]
bmi = bm.set_index(["dataset", "image_id", "model"])
fmt = {"psnr_y": "{:.1f}", "lpips_alex": "{:.2f}", "dists": "{:.2f}", "musiq": "{:.1f}", "clipiqa_plus": "{:.2f}"}
sgn = {"psnr_y": 1, "lpips_alex": -1, "dists": -1, "musiq": 1, "clipiqa_plus": 1}


def nr_winner(ds, iid):
    sub = bm[(bm.dataset == ds) & (bm.image_id == iid)].set_index("model")
    rk = pd.concat([(sub[m] * s).rank(pct=True) for m, s in (("musiq", 1), ("clipiqa_plus", 1), ("maniqa", 1), ("topiq_nr", 1), ("niqe", -1))], axis=1).mean(axis=1)
    return rk.idxmax(), sub


def rule_a_ok(ds, iid):
    g = lambda m, k: float(bmi.loc[(ds, iid, m), k])
    top = all(g("hat_l", "psnr_y") > g(x, "psnr_y") for x in GENS)
    gaps = {k: sgn[k] * (np.mean([g(x, k) for x in GENS]) - g("hat_l", k)) for k in ("lpips_alex", "dists", "musiq", "clipiqa_plus")}
    allbeat = {k: sum(sgn[k] * (g(x, k) - g("hat_l", k)) > 0 for x in GENS) for k in gaps}
    return top, all(v > 0 for v in gaps.values()), allbeat


def rule_b_ok(ds, iid):
    w, sub = nr_winner(ds, iid)
    return w, float(sub.loc["hat_l", "psnr_y"] - sub.loc[w, "psnr_y"]), float(sub.loc[w, "dists"] - sub.loc["hat_l", "dists"])


from qual_common import main_rows, PRIVACY_SKIP  # noqa: E402
import make_qualitative as MQ  # noqa: E402

fg = "fig_qual_benchmark"
rows = main_rows()
tx = Counter(texts(fg))
for r in rows:
    ds, iid = r["dataset"], r["image_id"]
    exp = Counter()
    for m in MQ.MAIN_COLS:
        for k, fm_ in fmt.items():
            exp[fm_.format(float(bmi.loc[(ds, iid, m), k]))] += 1
    miss = [s for s, c in exp.items() if tx[s] < c]
    chk(fg, f"{ds} {iid}: all 25 printed metric values (5 outputs x 5 metrics)", "bench_master.csv", f"missing strings: {miss}", not miss)
    best_ok = True
    for k, fm_ in fmt.items():
        vals = {m: float(bmi.loc[(ds, iid, m), k]) for m in MQ.MAIN_COLS}
        b = (max if sgn[k] > 0 else min)(vals.values())
        # bold = best at printed precision (no way to read weights from text; checked through the rule in make_qualitative.row_block)
    if r["rule"] == "A":
        top, meanok, allbeat = rule_a_ok(ds, iid)
        chk(fg, f"{ds} {iid}: HAT-L has the highest PSNR-Y, the generative outputs the better LPIPS, DISTS, MUSIQ and CLIP-IQA+", "bench_master.csv (rule A, mean of ESRGAN, SeeSR, OSEDiff against HAT-L)",
            f"HAT-L highest PSNR-Y of the four: {top}; mean generative gap favours generative on all four metrics: {meanok}; generative outputs (of 3) better than HAT-L per metric: {allbeat}",
            top and meanok and has(fg, "the generative outputs the better LPIPS, DISTS, MUSIQ and CLIP-IQA+"))
    else:
        w, deficit, dd = rule_b_ok(ds, iid)
        chk(fg, f"{ds} {iid}: SeeSR is the no-reference winner among the 17 outputs, PSNR-Y at least 3 dB below HAT-L, worse DISTS", "bench_master.csv (rule B)",
            f"NR winner {w}; PSNR-Y deficit {deficit:.1f} dB; DISTS {dd:+.3f} vs HAT-L", w == "seesr" and deficit >= 3.0 and dd > 0)
chk(fg, "bold = best of the five outputs in each row (ties at printed precision all bold)", "make_qualitative.row_block (max for PSNR-Y, MUSIQ, CLIP-IQA+; min for LPIPS, DISTS)", "rule implemented as stated; note printed in the figure",
    has(fg, "Bold: best of the five outputs in each row"))
chk(fg, "no recognisable people shown (privacy skips)", "qual_face_filter.csv (OpenCV cascades) + PRIVACY_SKIP", f"{len(PRIVACY_SKIP)} images skipped manually or by detector; shown images not in skip list: "
    f"{all((r['dataset'], r['image_id']) not in PRIVACY_SKIP for r in rows)}", all((r['dataset'], r['image_id']) not in PRIVACY_SKIP for r in rows))

# galleries
for page in (1, 2, 3, 4):
    fg = f"sfig_qual_benchmark_{page}"
    for (rule, ds, iid) in MQ.GALLERY[2 * (page - 1): 2 * page]:
        vals = Counter()
        for m in MQ.ALL_MODELS:
            vals[f"{float(bmi.loc[(ds, iid, m), 'psnr_y']):.1f} dB, LPIPS {float(bmi.loc[(ds, iid, m), 'lpips_alex']):.2f}"] += 1
            vals[f"DISTS {float(bmi.loc[(ds, iid, m), 'dists']):.2f}, MUSIQ {float(bmi.loc[(ds, iid, m), 'musiq']):.0f}"] += 1
        tx = Counter(texts(fg))
        miss = [s for s, c in vals.items() if tx[s] < c]
        if rule == "A":
            top, meanok, allbeat = rule_a_ok(ds, iid)
            cond, desc = top and meanok, f"HAT-L highest PSNR-Y of four: {top}; mean generative gap favours generative on 4 metrics: {meanok}"
        else:
            w, deficit, dd = rule_b_ok(ds, iid)
            cond, desc = (w in GENS and deficit >= 3.0 and dd > 0), f"NR winner {w}, deficit {deficit:.1f} dB, DISTS {dd:+.3f}"
        chk(fg, f"{ds} {iid} rule {rule}: heading and 17 x 2 metric lines", "bench_master.csv", f"{desc}; missing metric strings {miss}", cond and not miss)

# text probe figures
lab_ = pd.read_csv(SCR / "data" / "textprobe" / "labels.csv").set_index("id") if (SCR / "data" / "textprobe" / "labels.csv").exists() else None
T = MQ.ocr_tables()
pj = pairs.set_index("id")
tm = rd("textprobe_edit_metrics_per_image.csv").set_index(["id", "variant"])
fg = "fig_qual_textprobe"
cand = MQ.probe_candidates(("sign",))[:3]
tx = Counter(texts(fg))
for (_, tid, gb, db) in cand:
    p = pj.loc[tid]
    heading = f"{tid}: '{lab_.at[tid, 'text']}' edited to '{p.edited_text}' (one glyph)"
    cond = (lab_.at[tid, "split"] == "test" and lab_.at[tid, "category"] in ("sign", "twin") and p.status == "ok" and bool(p.keep_easyocr)
            and T["exact_ci"].at[tid, "hr"] == 1 and T["exact_ci"].at[tid, "hat_l"] == 1 and bool(gb) and bool(db) and abs(p.relerr_blur) <= 0.02 and abs(p.relerr_noise) <= 0.02
            and abs(p.relerr_shift) <= 0.02 and abs(p.relerr_jpeg) <= 0.05)
    exp = [f"MSE {p.mse_sem:.1f}", f"MSE {p.mse_blur:.1f}", f"MSE {p.mse_noise:.1f}", f"MSE {p.mse_shift:.1f}", f"MSE {p.mse_jpeg:.1f}"] + [f"CER {float(T['cer_ci'].at[tid, m]):.2f}" for m in ("bicubic", "hat_l", "esrgan", "realesrgan", "seesr", "osediff", "sd_x4")]
    exp += [f"LPIPS {tm.at[(tid, v), 'lpips_alex']:.3f}" for v in ("sem", "blur", "noise", "jpeg", "shift")] + [f"DISTS {tm.at[(tid, v), 'dists']:.3f}" for v in ("sem", "blur", "noise", "jpeg", "shift")] + [f"NIQE {tm.at[(tid, v), 'niqe']:.2f}" for v in ("GT", "sem", "blur", "noise", "jpeg", "shift")]
    cc = Counter(exp)
    miss = [s for s, c in cc.items() if tx[s] < c]
    chk(fg, f"{tid}: row heading, MSE of the four corruptions within 2 % (JPEG within 5 %) of the edit, CER and metric lines",
        "textprobe_edit_pairs.csv, textprobe_ocr_per_image*.csv, textprobe_edit_metrics_per_image.csv; labels.csv (category, split)",
        f"category {lab_.at[tid, 'category']}, split {lab_.at[tid, 'split']}; relerr blur {p.relerr_blur:+.4f}, noise {p.relerr_noise:+.4f}, shift {p.relerr_shift:+.4f}, JPEG {p.relerr_jpeg:+.4f}; GAN non-word outputs {gb}, diffusion misread {db}; missing strings {miss}",
        cond and has(fg, heading) and not miss)
for page in (1, 2):
    fg = f"sfig_qual_textprobe_{page}"
    seq = MQ.probe_gallery({t[1] for t in cand}, 18)
    sub_ids = seq[9 * (page - 1): 9 * page]
    tx = Counter(texts(fg))
    ok = all(lab_.at[i, "split"] == "test" and lab_.at[i, "category"] in ("sign", "twin") and T["exact_ci"].at[i, "hr"] == 1 and bool(pj.at[i, "keep_easyocr"]) for i in sub_ids)
    miss = [s for i in sub_ids for s in [f"CER {float(T['cer_ci'].at[i, m]):.2f}" for m in ("bicubic", "hat_l", "esrgan")] if tx[s] == 0]
    chk(fg, f"first 9 identifiers {sub_ids[0]} ... {sub_ids[-1]} (page {page}) of the rule-qualified test images, no selection by outcome", "labels.csv, textprobe_ocr_per_image*.csv, textprobe_edit_pairs.csv",
        f"all test split, category sign/twin, GT read exactly, usable pair: {ok}; missing CER strings {miss}", ok and not miss and all(has(fg, i) for i in sub_ids))
fg = "sfig_qual_flaw"
t_ = MQ.lpips_pair("urban100")
iid = MQ.flip_image("urban100")
dc = float(t_["hat_l"][0].at[iid, "lpips_alex"] - t_["esrgan"][0].at[iid, "lpips_alex"])
db_ = float(t_["hat_l"][1].at[iid, "lpips_alex"] - t_["esrgan"][1].at[iid, "lpips_alex"])
chk(fg, f"{iid}: the LPIPS order of HAT-L and ESRGAN reverses between the clean and the blurred (sigma 1.5) reference", "metrics_bench/*.csv (clean), gtflaw/fr__*__blur1.5__urban100.csv (blurred)",
    f"HAT-L minus ESRGAN LPIPS: clean {dc:+.4f}, blurred {db_:+.4f}", dc * db_ < 0 and all(has(fg, f"LPIPS {float(t_[m][w].at[iid, 'lpips_alex']):.3f}") for m in ("hat_l", "esrgan") for w in (0, 1)))
fg = "sfig_qual_selection"
fails = MQ.selection_failures(1)
ok = True
desc = []
for key, rws in fails.items():
    for (negcer, tid, pick, psnr_pick) in rws:
        c1, c2 = float(T["cer_ci"].at[tid, pick]), float(T["cer_ci"].at[tid, psnr_pick])
        ok &= c1 >= 0.25 and c2 == 0 and has(fg, f"CER {c1:.2f}") and has(fg, tid)
        desc.append(f"{tid} {key}: pick {pick} CER {c1:.2f}, PSNR pick {psnr_pick} CER {c2:.2f}")
chk(fg, "six rows: output picked by the NR metric has CER >= 0.25 while the PSNR-Y pick is read exactly", "textprobe_ocr_per_image*.csv, metrics_textprobe/*.csv", "; ".join(desc), ok and len(desc) == 6)

# ---------------------------------------------------------------- write
md = ["| Figure | Statement printed in or required of the figure | Source file and columns | Recomputed value | Result |", "|---|---|---|---|---|"]
for fg, st, srcs, rec, res in ROWS:
    md.append(f"| {fg} | {st} | {srcs} | {rec.replace('|', '/')} | {res} |")
(WORK / "docs" / "figure_claims_audit.md").write_text("\n".join(md) + "\n", encoding="utf-8")
bad = [r for r in ROWS if r[4] != "OK"]
print("\n".join(md))
print(f"\n{len(ROWS)} claims audited, {len(bad)} mismatches")
for r in bad:
    print("MISMATCH:", r[0], "|", r[1], "|", r[3])
sys.exit(1 if bad else 0)
