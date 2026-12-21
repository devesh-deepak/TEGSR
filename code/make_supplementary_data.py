"""make_supplementary_data.py -- builds Supplementary Data S1 of the article, a package of documented CSV evidence files.

    SRQ_SCR=<folder with data/ and human/> python -B -I code/make_supplementary_data.py --out <folder> [--zip <file.zip>] [--article <article folder>]

The package re-organises the per-item and summary result files of results/ by the structure of the article (design, benchmark and H1, D1 to D4,
candidate scores, robustness), adds four exploratory analyses that were not in the analysis plan, and adds three synthesis files: a claim ledger
that recomputes the numbers printed in the article from the package files, the evidence per hypothesis and the flow of items through each
analysis.  Every file is described column by column in 00_data_dictionary.csv and listed with its size and SHA-256 in 00_file_manifest.csv.

Rules kept by the script
  * Numbers come from results/ or are recomputed from the package files; every recomputation is compared with the stored value
    (00_package_validation.csv) and the script stops if one differs by more than its tolerance.
  * Human opinion scores are NOT written: they are read only to check that the exported per-item metric values reproduce the published
    correlations and for the exploratory transfer analysis, whose output holds correlations only.
  * No image data are written.  Identifiers of third-party images are file names of the public datasets.
Needs results/ (always) and, for D1 and the probe metadata, the human-data index files of SRQ_SCR/human (code/human_data.py).
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import re
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CODE = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE))
os.environ.setdefault("SRQ_SCR", str(CODE.parent / "workdir"))
os.environ.setdefault("SRQ_HUMAN_DIR", os.environ["SRQ_SCR"] + "/human")
from srq_paths import RESULTS, ROOT  # noqa: E402
from an_common import FAMILY, MODEL_ORDER, PRETTY, PRETTY_METRIC, FR, NR, SEM, VLM  # noqa: E402
import srq_stats as S  # noqa: E402

OUT: Path = ROOT / "supplementary_data"
FILES: list[dict] = []          # manifest rows
DICT: list[dict] = []           # data-dictionary rows
CHECKS: list[dict] = []         # package validation rows
TABLES: dict[str, pd.DataFrame] = {}

# ---------------------------------------------------------------------------------------------------------------- taxonomy
MATCHED9 = ["edsr", "rrdb_psnr", "swinir_cls", "swin2sr_cls", "hat_l", "esrgan", "ldm_sr", "sd_x4", "resshift"]
MISMATCHED7 = ["bsrnet", "realesrnet", "bsrgan", "realesrgan", "swinir_gan", "osediff", "seesr"]
MATCHED_GEN4 = ["esrgan", "ldm_sr", "sd_x4", "resshift"]
SEED5 = ["ldm_sr", "osediff", "resshift", "sd_x4", "seesr"]
METRICS29 = FR + NR + SEM + VLM + ["ntire25_img"]
AFINE = ["afine_all", "afine_fr", "afine_nr"]
PRETTY_METRIC = dict(PRETTY_METRIC, ntire25_img="NTIRE-25 score", ntire25_nr="NTIRE-25 NR half", afine_all="A-FINE", afine_fr="A-FINE fidelity term",
                     afine_nr="A-FINE naturalness term", afine_all_scale="A-FINE, 0-100 scale", mse_rgb="RGB MSE (matching control)", S0="NTIRE-25 score (S0)",
                     N="naturalness block N", F="fidelity block F", maniqa_pipal="MANIQA-PIPAL", topiq_fr_pipal="TOPIQ-FR-PIPAL")
for _m in AFINE + ["afine_all_scale", "afine_nr_ref"]:
    S.register_direction(_m, -1)
for _m, _d in {"ntire25_nr": 1, "S0": 1, "N": 1, "F": 1, "mse_rgb": -1}.items():
    S.register_direction(_m, _d)


def metric_class(m: str) -> str:
    if m in FR or m == "topiq_fr_pipal":
        return "FR"
    if m in NR or m == "maniqa_pipal":
        return "NR"
    if m in SEM:
        return "similarity or consistency"
    if m in VLM:
        return "VLM"
    if m.startswith("afine"):
        return "A-FINE"
    if m.startswith("ntire25") or m in ("S0", "N", "F"):
        return "composite"
    return "other"


# ---------------------------------------------------------------------------------------------------------------- column documentation
def metric_doc(m: str) -> str | None:
    base = m
    for suf in ("_seed1", "_seed2"):
        if m.endswith(suf):
            base = m[: -len(suf)]
    if base not in S.DIRECTION and base not in PRETTY_METRIC:
        return None
    d = S.DIRECTION.get(base, 1)
    tail = {"_seed1": " for sampling seed 1", "_seed2": " for sampling seed 2"}.get(m[len(base):], "")
    return f"{PRETTY_METRIC.get(base, base)} ({metric_class(base)}), raw value{tail}, {'higher' if d > 0 else 'lower'} is better"


COMMON = {
    "model": "SR model key, see M_01_models.csv (hr = the ground truth itself)",
    "family": "model family, interpolation, regression, gan or diffusion",
    "dataset": "dataset key",
    "image_id": "image file name without extension within the dataset",
    "id": "item identifier (file name in the public dataset, or probe image id tp_NNNN)",
    "metric": "metric key, see M_02_metrics.csv",
    "metric_name": "display name of the metric as in the article",
    "metric_class": "FR, NR, similarity or consistency, VLM, A-FINE or composite",
    "split": "content split, dev (40 percent of contents) or test (60 percent), or all",
    "n": "number of rows (items) used",
    "n_images": "number of images used",
    "n_contents": "number of contents (reference scenes) used",
    "B": "number of bootstrap resamples",
    "seed": "seed of numpy default_rng for the bootstrap resamples",
    "lo": "lower bound of the 95 percent percentile bootstrap interval",
    "hi": "upper bound of the 95 percent percentile bootstrap interval",
    "source": "result file of the code release from which the row is taken",
    "flaw": "reference flaw key, see D2_01_flaw_definitions.csv",
    "kind": "kind of row, see the description of the file",
    "content_id": "content (reference scene) identifier; bootstrap intervals resample contents",
    "group": "family or method group of the item as given by the dataset (human data) or by the audit",
    "method": "SR method that produced the item, as named by the dataset",
    "is_exploratory": "True if the analysis was not in the analysis plan",
    "pool": "candidate pool of the selection analysis, all17, matched10, matched_gen4 or generative_all, see M_01_models.csv",
}


def doc(file: str, col: str, extra: dict) -> str:
    if col in extra:
        return extra[col]
    if col in COMMON:
        return COMMON[col]
    md = metric_doc(col)
    if md:
        return md
    raise KeyError(f"{file}: column {col!r} has no description")


def emit(name: str, df: pd.DataFrame, part: str, title: str, description: str, sources: str, cols: dict | None = None, exploratory: bool = False):
    """Write one CSV of the package and register it in the manifest and in the data dictionary (every column must be described)."""
    cols = cols or {}
    df = df.reset_index(drop=True)
    path = OUT / name
    df.to_csv(path, index=False, lineterminator="\n")
    for c in df.columns:
        dt = df[c].dtype
        typ = "integer" if pd.api.types.is_integer_dtype(dt) else "number" if pd.api.types.is_float_dtype(dt) else "boolean" if pd.api.types.is_bool_dtype(dt) else "text"
        DICT.append(dict(file=name, column=c, type=typ, description=doc(name, c, cols)))
    FILES.append(dict(file=name, part=part, title=title, description=description, exploratory=exploratory, sources=sources))
    TABLES[name] = df
    print(f"  wrote {name}: {len(df)} rows x {df.shape[1]} columns", flush=True)


def check(name: str, new, old, tol: float = 1e-12, note: str = ""):
    new, old = np.asarray(new, float).ravel(), np.asarray(old, float).ravel()
    assert new.shape == old.shape, (name, new.shape, old.shape)
    both_nan = np.isnan(new) & np.isnan(old)
    diff = np.abs(new - old)
    diff[both_nan] = 0.0
    d = float(np.nanmax(diff)) if len(diff) else 0.0
    if np.isnan(diff).any():
        d = float("inf")
    ok = d <= tol
    CHECKS.append(dict(check=name, n_values=int(len(new)), max_abs_difference=d, tolerance=tol, passed=ok, note=note))
    print(f"  [check] {name}: {len(new)} values, max |diff| = {d:.3e} -> {'OK' if ok else 'FAILED'}", flush=True)
    if not ok:
        raise SystemExit(f"STOP: {name} does not reproduce the stored values")


def rd(f: str, **kw) -> pd.DataFrame:
    return pd.read_csv(RESULTS / f, **kw)


# ================================================================================================================ A. design
def registry() -> dict:
    tree = ast.parse((CODE / "srq_metrics.py").read_text())
    reg = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_S":
            kw = {}
            for k in node.keywords:
                try:
                    kw[k.arg] = ast.literal_eval(k.value)
                except ValueError:
                    kw[k.arg] = None
            reg[kw["id"]] = kw
    return reg


def part_design():
    print("A. design", flush=True)
    flaw_models = sorted({f.stem.split("__")[1] for f in (RESULTS / "gtflaw").glob("fr__*.csv")})
    seed_models = sorted({f.stem.split("__")[0].replace("_s2", "") for f in (RESULTS / "metrics_seed2").glob("*__*.csv")})
    assert seed_models == sorted(SEED5), seed_models
    cnn = rd("sr_cnn_model_table.csv").set_index("id")
    rows = []
    for m in MODEL_ORDER:
        r = dict(model=m, model_name=PRETTY[m], family=FAMILY[m],
                 degradation=("not learned" if m == "bicubic" else "matched" if m in MATCHED9 else "mismatched"),
                 in_benchmark=True, in_text_probe=True, in_flaw_experiment=m in flaw_models, second_seed=m in SEED5,
                 pool_matched_gen4=m in MATCHED_GEN4, pool_generative9=FAMILY[m] in ("gan", "diffusion"),
                 pool_matched10=(m == "bicubic" or m in MATCHED9), pool_all17=True)
        c = cnn.loc[m] if m in cnn.index else None
        r.update(architecture=None if c is None else c["architecture"], params_M=None if c is None else c["params_M"],
                 training_data=None if c is None else c["training_data"], training_loss=None if c is None else c["training_loss"],
                 licence=None if c is None else c["licence"])
        rows.append(r)
    models = pd.DataFrame(rows)
    assert models.pool_generative9.sum() == 9 and models.pool_matched10.sum() == 10 and models.in_flaw_experiment.sum() == 10
    emit("M_01_models.csv", models, "design", "SR models", "The 17 SR systems of the audit with family, degradation match, membership in each experiment and pool, "
         "and for the regression and GAN networks the architecture, size, training data and licence of the released checkpoint. Diffusion models are "
         "described in the supplementary model catalogue.", "results/sr_cnn_model_table.csv, results/gtflaw/, results/metrics_seed2/, code/an_common.py",
         dict(model_name="display name", degradation="matched = trained for the bicubic x4 degradation of the benchmark, mismatched = trained for blind or real-world degradations",
              in_benchmark="run on the 139 core benchmark images", in_text_probe="run on the 600 text-probe images",
              in_flaw_experiment="one of the 10 models scored against flawed references (D2)", second_seed="run a second time with sampling seed 2 (noise floor of D2, seed stability of H1)",
              pool_matched_gen4="member of the selection pool of the four matched generative models", pool_generative9="member of the pool of the nine generative models",
              pool_matched10="member of the pool of the ten matched models", pool_all17="member of the pool of all 17 models",
              architecture="network architecture (regression and GAN networks)", params_M="parameters in millions", training_data="training data of the released weights",
              training_loss="training loss of the released weights", licence="licence of the released weights"))

    reg = registry()
    rows = []
    used = METRICS29 + ["maniqa_pipal", "topiq_fr_pipal"]
    for m in used:
        g = reg.get(m)
        row = dict(metric=m, metric_name=PRETTY_METRIC.get(m, m), metric_class=metric_class(m), direction=S.DIRECTION[m],
                   counted_in_29=m in METRICS29, leakage_control=m in ("maniqa_pipal", "topiq_fr_pipal"))
        if g:
            row.update(implementation=g["impl"] + (f" ({g['pyiqa_key']})" if g.get("pyiqa_key") else ""), what=g["what"], inputs=g["inputs"], weights=g["weights"],
                       training_data=g["train_data"], leakage=";".join(g["leakage"] or ()))
        rows.append(row)
    extra = {
        "qalign": dict(implementation="q-future/one-align checkpoint", what="Q-Align scorer, expected quality level from the VLM", inputs="whole RGB image",
                       weights="q-future/one-align", training_data="KonIQ-10k, SPAQ, KADID-10k, AVA and LSVQ (the Q-Align training mix)", leakage="KonIQ;KADID"),
        "judge_p_same": dict(implementation="Qwen3.5-9B, zero-shot", what="probability of Yes to the question whether reference and candidate contain exactly the same text and objects",
                             inputs="reference first, candidate second", weights="open-weight Qwen3.5-9B", training_data="not an IQA model", leakage=""),
        "ntire25_img": dict(implementation="code/an_common.py ntire25", what="NTIRE-2025 perceptual score (1-LPIPS)+(1-DISTS)+CLIP-IQA+MANIQA+MUSIQ/100+max(0,(10-NIQE)/10), per image",
                            inputs="as its six terms", weights="as its six terms", training_data="as its six terms", leakage="KonIQ;KADID;BAPPS;BSDsrc"),
    }
    for m, e in extra.items():
        i = [r["metric"] for r in rows].index(m)
        rows[i].update(e)
    for m in AFINE:
        rows.append(dict(metric=m, metric_name=PRETTY_METRIC[m], metric_class="A-FINE", direction=-1, counted_in_29=False, leakage_control=False,
                         implementation="pyiqa 0.1.17 " + m, what={"afine_all": "A-FINE score, fidelity and naturalness combined adaptively",
                                                                   "afine_fr": "fidelity term of A-FINE", "afine_nr": "naturalness term of A-FINE"}[m],
                         inputs="SR output and reference, RGB, native size", weights="pyiqa 0.1.17 A-FINE release", training_data="see the A-FINE paper (Chen et al. 2025)",
                         leakage="PIPAL"))
    met = pd.DataFrame(rows)
    assert met.counted_in_29.sum() == 29
    emit("M_02_metrics.csv", met, "design", "Metrics", "The 29 audited metrics, the two PIPAL-trained leakage controls and the three outputs of A-FINE, with class, direction, "
         "implementation, weights, training data and the datasets on which the weights were fitted (leakage).", "code/srq_metrics.py (registry), code/an_common.py, article",
         dict(direction="+1 if higher is better, -1 if lower is better; analyses multiply by the direction so that higher is better",
              counted_in_29="one of the 29 metrics counted in the article", leakage_control="PIPAL-trained variant used as leakage control on PIPAL",
              implementation="engine and pyiqa key", what="what the metric measures", inputs="input conventions", weights="weight files loaded",
              training_data="training data of the weights", leakage="datasets whose images or labels the weights were fitted on, separated by semicolons"))


# ================================================================================================================ B. benchmark and H1
def bench_frame() -> pd.DataFrame:
    bm = rd("bench_master.csv", dtype={"image_id": str})
    af = rd("afine/bench.csv", dtype={"image_id": str})[["model", "dataset", "image_id"] + AFINE]
    d = bm.merge(af, on=["model", "dataset", "image_id"], how="left")
    assert len(d) == len(bm) == 17 * 139 and d[AFINE].notna().all().all()
    return d


def part_bench():
    print("B. benchmark and H1", flush=True)
    d = bench_frame()
    mcols = [m for m in FR + NR + SEM if m in d.columns] + ["ntire25_img"] + AFINE
    out = d[["model", "family", "dataset", "image_id"] + mcols].copy()
    out.insert(4, "in_lite_subset", d["nrqm"].notna())
    emit("H1_01_benchmark_per_image.csv", out, "benchmark and H1", "Benchmark, per-image metric values",
         "Every metric for every output of the 17 models on the 139 core benchmark images (2,363 outputs). NRQM and PI exist for the 49-image lite subset. "
         "The NTIRE-25 score is the per-image variant, and A-FINE was computed with pyiqa 0.1.17.",
         "results/bench_master.csv, results/afine/bench.csv", dict(in_lite_subset="True for the 49 lite images on which NRQM and PI were computed"))

    # validation: model means, H1 tau with the published bootstrap convention (image bootstrap, default_rng(1), B = 2000)
    d["key"] = d["dataset"] + "/" + d["image_id"]
    models = [m for m in MODEL_ORDER if m in set(d.model)]
    pub = rd("bench_model_means_ci.csv")
    piv = {m: d.pivot(index="key", columns="model", values=m).reindex(columns=models) for m in mcols + ["nrqm", "pi"]}
    re_means = [float(piv[r.metric].dropna(axis=0, how="any")[r.model].mean()) for r in pub.itertuples()]
    check("benchmark model means recomputed from H1_01_benchmark_per_image.csv vs results/bench_model_means_ci.csv", re_means, pub["mean"])
    h1 = rd("bench_h1_tau_vs_psnr.csv")
    keys = piv["psnr_y"].index
    idx = np.random.default_rng(1).integers(0, len(keys), (2000, len(keys)))
    base_b = piv["psnr_y"].to_numpy()[idx].mean(axis=1)
    base = piv["psnr_y"].to_numpy().mean(0)
    rec = []
    for r in h1.itertuples():
        sg = S.DIRECTION[r.metric]
        X = piv[r.metric].to_numpy()
        xb = X[idx].mean(axis=1) * sg
        pt = stats.kendalltau(base, X.mean(0) * sg).statistic
        bs = np.array([stats.kendalltau(base_b[i], xb[i]).statistic for i in range(2000)])
        rec.append([pt, np.nanpercentile(bs, 2.5), np.nanpercentile(bs, 97.5)])
    check("H1 Kendall tau with the PSNR ranking and its image-bootstrap interval, recomputed from H1_01_benchmark_per_image.csv vs results/bench_h1_tau_vs_psnr.csv",
          np.array(rec), h1[["tau_vs_psnr", "lo", "hi"]].to_numpy())

    means = pub.rename(columns={"mean": "mean_raw"}).assign(B=2000, seed=0, source="results/bench_model_means_ci.csv")
    am = rd("afine/bench_model_means.csv")
    am = am[am.metric.isin(AFINE + ["afine_all_scale"])][["metric", "model", "mean_raw", "lo", "hi", "n_images"]].assign(B=5000, seed=0, source="results/afine/bench_model_means.csv")
    means = pd.concat([means, am], ignore_index=True)
    means.insert(2, "family", means.model.map(FAMILY))
    means["rank"] = np.nan
    for m, g in means.groupby("metric"):
        means.loc[g.index, "rank"] = (-(g.mean_raw * S.DIRECTION[m])).rank(method="average")
    means.insert(1, "metric_name", means.metric.map(PRETTY_METRIC))
    emit("H1_02_benchmark_model_means.csv", means, "benchmark and H1", "Benchmark, model means",
         "Mean of every metric for each model over the core images with 95 percent image-bootstrap intervals, and the rank of the model (1 = best after orientation).",
         "results/bench_model_means_ci.csv, results/afine/bench_model_means.csv",
         dict(mean_raw="mean of the raw metric over the images", rank="rank of the model among the 17 by the oriented mean, 1 = best, ties averaged"))

    rb = rd("robust_h1.csv").set_index("metric")
    bd = rd("bench_tau_vs_psnr_by_dataset.csv").set_index("metric")
    rows = []
    for r in h1.itertuples():
        x = dict(metric=r.metric, metric_name=PRETTY_METRIC.get(r.metric, r.metric), metric_class=metric_class(r.metric),
                 nr_metric_of_h1=r.metric in ("niqe", "brisque", "musiq", "maniqa", "clipiqa", "clipiqa_plus", "topiq_nr", "liqe", "arniqa", "qualiclip"),
                 tau_vs_psnr=r.tau_vs_psnr, image_boot_lo=r.lo, image_boot_hi=r.hi, image_boot_excludes_0_negative=bool(r.hi < 0))
        if r.metric in rb.index:
            q = rb.loc[r.metric]
            x.update(model_boot_lo=q.model_boot_lo, model_boot_hi=q.model_boot_hi, model_boot_excludes_0_negative=bool(q.model_boot_hi < 0),
                     leave_one_model_out_min=q.loo_min, leave_one_model_out_max=q.loo_max, tau_matched9=q.tau_matched9)
        for ds in ("set5", "set14", "bsd100", "urban100", "div2k_val"):
            x[f"tau_{ds}"] = bd.loc[r.metric, ds] if r.metric in bd.index else np.nan
        x["source"] = "results/bench_h1_tau_vs_psnr.csv, robust_h1.csv, bench_tau_vs_psnr_by_dataset.csv"
        rows.append(x)
    at = rd("afine/bench_tau_vs_psnr.csv")
    for r in at[at.boot == "B5000"].itertuples():
        rows.append(dict(metric=r.metric, metric_name=PRETTY_METRIC.get(r.metric, r.metric), metric_class="A-FINE", nr_metric_of_h1=False, tau_vs_psnr=r.tau_vs_psnr,
                         image_boot_lo=r.lo, image_boot_hi=r.hi, image_boot_excludes_0_negative=bool(r.hi < 0), source="results/afine/bench_tau_vs_psnr.csv (B = 5,000, seed 1)"))
    h = pd.DataFrame(rows)
    emit("H1_03_rank_correlations.csv", h, "benchmark and H1", "H1, rank correlation with the PSNR ranking",
         "Kendall tau between the model ranking of PSNR and that of each metric over the 17 models, with the image-bootstrap interval (B = 2,000, default_rng(1)), "
         "the model-bootstrap interval, the leave-one-model-out range, the value on the nine matched models and the value on each benchmark. "
         "H1 is supported for a metric if the interval lies below zero.", "results/bench_h1_tau_vs_psnr.csv, results/robust_h1.csv, results/bench_tau_vs_psnr_by_dataset.csv, results/afine/bench_tau_vs_psnr.csv",
         dict(nr_metric_of_h1="one of the ten NR metrics evaluated on every core image, the population of the H1 criterion",
              tau_vs_psnr="Kendall tau between the PSNR ranking and the oriented ranking of the metric over the 17 models",
              image_boot_lo="lower bound, bootstrap over images", image_boot_hi="upper bound, bootstrap over images",
              image_boot_excludes_0_negative="True if the image-bootstrap interval lies below zero",
              model_boot_lo="lower bound, bootstrap over models (exploratory)", model_boot_hi="upper bound, bootstrap over models (exploratory)",
              model_boot_excludes_0_negative="True if the model-bootstrap interval lies below zero",
              leave_one_model_out_min="smallest tau when one model is left out", leave_one_model_out_max="largest tau when one model is left out",
              tau_matched9="tau on the nine matched learned models (exploratory)",
              tau_set5="tau on Set5 only", tau_set14="tau on Set14 only", tau_bsd100="tau on the BSD100 core images only",
              tau_urban100="tau on the Urban100 core images only", tau_div2k_val="tau on the DIV2K core images only"))

    # seed stability: seed 1 (benchmark) and seed 2 per image for the five diffusion models
    s2 = []
    for f in sorted((RESULTS / "metrics_seed2").glob("*__*.csv")):
        mdl, ds = f.stem.split("__")
        x = pd.read_csv(f, dtype={"image_id": str})
        x.insert(0, "model", mdl.replace("_s2", ""))
        x.insert(1, "dataset", ds)
        s2.append(x)
    s2 = pd.concat(s2, ignore_index=True)
    mm = [c for c in s2.columns if c not in ("model", "dataset", "image_id")]
    a2 = rd("afine/seed2.csv", dtype={"image_id": str})[["model", "dataset", "image_id", "afine_all"]].rename(columns={"afine_all": "afine_all_seed2"})
    a2["model"] = a2.model.str.replace("_s2", "", regex=False)
    s1 = d[d.model.isin(SEED5)][["model", "dataset", "image_id"] + mm + ["afine_all"]].rename(columns={c: c + "_seed1" for c in mm + ["afine_all"]})
    seed = s1.merge(s2.rename(columns={c: c + "_seed2" for c in mm}), on=["model", "dataset", "image_id"], how="inner").merge(a2, on=["model", "dataset", "image_id"], how="left")
    assert len(seed) == 5 * 139, len(seed)
    order = ["model", "dataset", "image_id"] + [c + s for c in mm + ["afine_all"] for s in ("_seed1", "_seed2")]
    emit("H1_04_seed_stability_per_image.csv", seed[order], "benchmark and H1", "Second sampling seed of the diffusion models",
         "Per-image values of the metrics recomputed for the second sampling seed of the five diffusion models, next to the values of the first seed. "
         "These rows give the noise floor of D2 and the seed stability of the rankings.", "results/metrics_seed2/*.csv, results/bench_master.csv, results/afine/seed2.csv, results/afine/bench.csv")


# ================================================================================================================ D2. reference flaws
FLAWS7 = ["blur0.6", "blur1.5", "jpeg30", "jpeg70", "mix", "noise4", "noise8"]


def part_d2():
    print("D2. reference flaws", flush=True)
    import flaw_prr_nobicubic as FB
    import make_d2_intervals as D2
    D2.DIRECTION.update({"afine_all": -1, "afine_fr": -1})
    flaw_def = pd.DataFrame([
        dict(flaw="jpeg70", operation="JPEG round trip, PIL, 4:2:0 chroma subsampling", parameters="quality 70"),
        dict(flaw="jpeg30", operation="JPEG round trip, PIL, 4:2:0 chroma subsampling", parameters="quality 30"),
        dict(flaw="noise4", operation="additive i.i.d. Gaussian noise, seeded by flaw and image id", parameters="sigma 4 on the 0-255 scale"),
        dict(flaw="noise8", operation="additive i.i.d. Gaussian noise, seeded by flaw and image id", parameters="sigma 8 on the 0-255 scale"),
        dict(flaw="blur0.6", operation="isotropic Gaussian blur", parameters="sigma 0.6 px"),
        dict(flaw="blur1.5", operation="isotropic Gaussian blur", parameters="sigma 1.5 px"),
        dict(flaw="mix", operation="Gaussian blur, then Gaussian noise, then JPEG round trip", parameters="blur sigma 0.8 px, noise sigma 3, JPEG quality 60"),
    ])
    flaw_def["quantised_to_8_bit"] = True
    flaw_def["applied_to"] = "clean HR reference only; the SR models keep receiving the LR image of the clean HR image"
    emit("D2_01_flaw_definitions.csv", flaw_def, "D2 reference flaws", "Reference flaws", "The seven reference flaws that were run. The flawed reference replaces the clean "
         "reference in every FR metric, while the SR outputs stay the same.", "code/gt_flaws.py",
         dict(operation="image operation", parameters="parameters of the operation", quantised_to_8_bit="the flawed reference is rounded to 8 bits",
              applied_to="what the flaw is applied to"))

    bench = D2.add_scores(FB.load_bench())
    long = FB.load_long(bench)
    nr = bench[["model", "key", "clipiqa", "maniqa", "musiq", "niqe"]]
    long = D2.add_scores(long.merge(nr, on=["model", "key"], how="left"))
    af = rd("afine/gtflaw.csv", dtype={"image_id": str})[["model", "flaw", "dataset", "image_id", "afine_all", "afine_fr"]]
    ab = rd("afine/bench.csv", dtype={"image_id": str})[["model", "dataset", "image_id", "afine_all", "afine_fr"]].assign(flaw="clean")
    long = long.merge(pd.concat([af, ab], ignore_index=True), on=["model", "flaw", "dataset", "image_id"], how="left")
    long_out = long[["model", "dataset", "image_id", "flaw", "psnr_y", "ssim_y", "ms_ssim", "lpips_alex", "dists", "topiq_fr", "afine_all", "afine_fr"]].rename(columns={"flaw": "reference"})
    long_out = long_out.sort_values(["model", "reference", "dataset", "image_id"]).reset_index(drop=True)
    long_out.insert(1, "family", long_out.model.map(FAMILY))
    assert len(long_out) == 10 * 139 * 8 and long_out[["afine_all", "afine_fr"]].notna().all().all()
    emit("D2_02_fr_values_per_image.csv", long_out, "D2 reference flaws", "FR values against clean and flawed references",
         "Per-image FR metric values of the ten models of the flaw experiment on the 139 core images, scored against the clean reference and against each of the "
         "seven flawed references. The NTIRE-25 score S0, the naturalness block N and the fidelity block F under a flawed reference combine the LPIPS and DISTS "
         "values of this file with the NR values of the output in H1_01_benchmark_per_image.csv.",
         "results/gtflaw/fr__*.csv, results/metrics_bench/*.csv, results/afine/gtflaw.csv, results/afine/bench.csv",
         dict(reference="clean, or the key of the flaw applied to the reference"))

    # per-image flip counts for every kind of the article, validated against robust_gtflaw_ci.csv (rates and bootstrap intervals)
    long_nb = long[long.model != "bicubic"]
    models = [m for m in FB.MODEL_ORDER if m in set(long_nb.model)]
    fam = np.array([FB.FAMILY[m] for m in models])
    iu = np.triu_indices(len(models), 1)
    cross_all = (fam[:, None] != fam[None, :])[iu]
    diff = [m for m in models if FB.FAMILY[m] == "diffusion"]
    others = [m for m in models if FB.FAMILY[m] != "diffusion"]
    isdiff = np.array([m in diff for m in models])
    floor_mask = (isdiff[:, None] != isdiff[None, :])[iu]
    keys = sorted(long_nb.key.unique())
    n = len(keys)
    names = D2.NAMES + ["afine_all", "afine_fr"]
    recs = []
    for name in names:
        for flaw in FLAWS7:
            for kind, mask in (("flaw_rate", cross_all), ("flaw_rate_diffusion_pairs", floor_mask)):
                r_i, t_i, kk, npairs = D2.flaw_counts(long_nb, name, flaw, models, lambda ms, m_=mask: m_)
                assert kk == keys
                recs.append(pd.DataFrame(dict(kind=kind, metric=name, flaw=flaw, key=keys, n_flips=r_i.astype(int), n_comparisons=t_i.astype(int), n_model_pairs=npairs)))
    # seed floors (same logic as make_d2_intervals.floor_counts)
    s2 = []
    for f in sorted((RESULTS / "metrics_seed2").glob("*__*.csv")):
        mdl, ds = f.stem.split("__")
        x = pd.read_csv(f, dtype={"image_id": str})
        x["model"] = mdl.replace("_s2", "")
        x["key"] = ds + "/" + x["image_id"]
        s2.append(x)
    s2 = D2.add_scores(pd.concat(s2, ignore_index=True))
    a2 = rd("afine/seed2.csv", dtype={"image_id": str})
    a2["model"] = a2.model.str.replace("_s2", "", regex=False)
    a2["key"] = a2.dataset + "/" + a2.image_id
    s2 = s2.merge(a2[["model", "key", "afine_all", "afine_fr"]], on=["model", "key"], how="left")
    b1 = bench[bench.model.isin(set(models) | set(SEED5))].merge(ab.assign(key=ab.dataset + "/" + ab.image_id)[["model", "key", "afine_all", "afine_fr"]], on=["model", "key"], how="left")
    kfl = pd.Index(keys)

    def floor_counts(dlist):
        per = {nm: (pd.Series(0.0, index=kfl), pd.Series(0.0, index=kfl)) for nm in names}
        for dm in dlist:
            a1 = b1[b1.model == dm].set_index("key")
            a2_ = s2[s2.model == dm].set_index("key")
            kk = a1.index.intersection(a2_.index)
            for om in others:
                o = b1[b1.model == om].set_index("key").reindex(kk)
                for nm in names:
                    sg = D2.DIRECTION[nm]
                    d1 = ((a1.loc[kk, nm] - o[nm]) * sg).to_numpy()
                    d2_ = ((a2_.loc[kk, nm] - o[nm]) * sg).to_numpy()
                    nt = np.abs(d1) > 1e-9
                    rv = (np.sign(d1) != np.sign(d2_)) & nt
                    tot, rev = per[nm]
                    tot.loc[kk] += nt.astype(float)
                    rev.loc[kk] += rv.astype(float)
        return per

    floor_sets = [("seed_noise_floor", "seed2_vs_seed1", SEED5), ("seed_noise_floor_flaw_models", "seed2_vs_seed1", diff)] + [("seed_noise_floor_model", dm, [dm]) for dm in SEED5]
    for kind, flaw_label, dl in floor_sets:
        per = floor_counts(dl)
        for nm in names:
            tot, rev = per[nm]
            recs.append(pd.DataFrame(dict(kind=kind, metric=nm, flaw=flaw_label, key=keys, n_flips=rev.reindex(keys).to_numpy().astype(int),
                                          n_comparisons=tot.reindex(keys).to_numpy().astype(int), n_model_pairs=len(dl) * len(others))))
    fc = pd.concat(recs, ignore_index=True)
    fc[["dataset", "image_id"]] = fc.key.str.split("/", n=1, expand=True)
    # validation: pooled rate and bootstrap interval of every row of robust_gtflaw_ci.csv (B = 2000, default_rng(0), images sorted by key)
    idx = np.random.default_rng(0).integers(0, n, (2000, n))
    pub = rd("robust_gtflaw_ci.csv")
    got = []
    for r in pub.itertuples():
        g = fc[(fc.kind == r.kind) & (fc.metric == r.metric) & (fc.flaw == r.flaw)].set_index("key").reindex(keys)
        got.append(D2.boot(g.n_flips.to_numpy(float), g.n_comparisons.to_numpy(float), idx))
    check("D2 reversal rates and 95 percent intervals recomputed from D2_03_flip_counts_per_image.csv vs results/robust_gtflaw_ci.csv (all rows)",
          np.array(got), pub[["rate", "lo", "hi"]].to_numpy())
    pa = rd("afine/d2_reversal_rates.csv")
    pa = pa[pa.metric.isin(["afine_all", "afine_fr"])]
    idx5 = np.random.default_rng(0).integers(0, n, (5000, n))
    got = []
    for r in pa.itertuples():
        g = fc[(fc.kind == r.kind) & (fc.metric == r.metric) & (fc.flaw == r.flaw)].set_index("key").reindex(keys)
        got.append(D2.boot(g.n_flips.to_numpy(float), g.n_comparisons.to_numpy(float), idx5))
    check("A-FINE reversal rates and intervals (B = 5,000) recomputed from D2_03_flip_counts_per_image.csv vs results/afine/d2_reversal_rates.csv",
          np.array(got), pa[["rate", "lo", "hi"]].to_numpy())
    fc_out = fc[["kind", "metric", "flaw", "dataset", "image_id", "n_flips", "n_comparisons", "n_model_pairs"]]
    emit("D2_03_flip_counts_per_image.csv", fc_out, "D2 reference flaws", "Flip counts per image",
         "For each kind of rate, metric, flaw and image, the number of model-pair orderings that flip and the number of non-tied comparisons. Summing both "
         "columns over the images and dividing gives every reversal rate of the article, and resampling the images with numpy default_rng(0).integers(0, 139, (B, 139)) "
         "over the images sorted by dataset/image_id gives its interval, with B = 2,000 for the metrics of the article and B = 5,000 for A-FINE.",
         "recomputed from results/gtflaw/, results/metrics_bench/, results/metrics_seed2/ and results/afine/ with the code of code/make_d2_intervals.py",
         dict(kind="flaw_rate = 27 cross-family pairs of the nine non-bicubic models; flaw_rate_diffusion_pairs = the 18 pairs of the three diffusion models of the flaw "
                   "experiment with the six non-diffusion models; seed_noise_floor = seed 1 against seed 2 of the five diffusion models against the six non-diffusion models "
                   "(30 pairs); seed_noise_floor_flaw_models = the same for the three diffusion models of the flaw experiment (18 pairs, the like-for-like floor); "
                   "seed_noise_floor_model = one diffusion model (its key in column flaw)",
              flaw="flaw key, seed2_vs_seed1 for the floors, or the diffusion model of a per-model floor",
              metric="metric key; S0 = NTIRE-25 score, N = naturalness block, F = fidelity block",
              n_flips="number of model pairs whose order differs between the clean and the flawed reference (or between the two seeds) on this image",
              n_comparisons="number of model pairs with a non-tied score under the clean reference (or seed 1) on this image",
              n_model_pairs="number of model pairs of the kind"))

    rates = pub.rename(columns={"pairs": "pairs_description"}).copy()
    rates["n_model_pairs"] = rates.kind.map({"flaw_rate": 27, "flaw_rate_diffusion_pairs": 18, "seed_noise_floor": 30, "seed_noise_floor_flaw_models": 18, "seed_noise_floor_model": 6})
    pa_all = rd("afine/d2_reversal_rates.csv")
    pa_all = pa_all.assign(source="results/afine/d2_reversal_rates.csv", pairs_description="as for the other metrics of the same kind")[
        ["metric", "flaw", "kind", "rate", "lo", "hi", "n_images", "B", "seed", "pairs_description", "source", "n_model_pairs"]]
    rates = pd.concat([rates[["metric", "flaw", "kind", "rate", "lo", "hi", "n_images", "B", "seed", "pairs_description", "source", "n_model_pairs"]], pa_all], ignore_index=True)
    floor = rates[rates.kind == "seed_noise_floor_flaw_models"].set_index("metric")
    rates["floor_rate_like_for_like"] = rates.metric.map(floor.rate)
    rates["floor_hi_like_for_like"] = rates.metric.map(floor.hi)
    rates["exceeds_floor"] = np.where(rates.kind == "flaw_rate_diffusion_pairs", rates.lo > rates.floor_hi_like_for_like, pd.NA)
    rates.insert(1, "metric_name", rates.metric.map(PRETTY_METRIC))
    emit("D2_04_reversal_rates.csv", rates, "D2 reference flaws", "Reversal rates with intervals and noise floors",
         "Pooled cross-family reversal rate of every metric under every flaw with its 95 percent image-bootstrap interval, the sampling-seed noise floors, and the "
         "comparison of each rate on the 18 diffusion pairs with the like-for-like floor of the same 18 pairs.",
         "results/robust_gtflaw_ci.csv, results/afine/d2_reversal_rates.csv",
         dict(rate="pooled share of flipped orderings, flips summed over images divided by non-tied comparisons summed over images",
              pairs_description="model pairs and images over which the rate is pooled", n_model_pairs="number of model pairs",
              floor_rate_like_for_like="rate of the like-for-like seed floor (18 pairs) of the same metric",
              floor_hi_like_for_like="upper bound of the interval of that floor",
              exceeds_floor="for rows on the 18 diffusion pairs, True if the lower bound of the rate exceeds the upper bound of the floor"))

    rk = rd("gtflaw_rank_prr.csv").assign(source="results/gtflaw_rank_prr.csv")
    ra = rd("afine/d2_rank_stability_tau.csv").assign(source="results/afine/d2_rank_stability_tau.csv")
    rk = pd.concat([rk, ra], ignore_index=True)
    rk.insert(1, "metric_name", rk.metric.map(PRETTY_METRIC).fillna(rk.metric))
    emit("D2_05_rank_stability.csv", rk, "D2 reference flaws", "Rank stability under flawed references",
         "Kendall tau between the model ranking with the clean and with the flawed reference, with image-bootstrap intervals, and the preference-reversal rates over "
         "all model pairs and over cross-family pairs with the interpolation baseline kept.", "results/gtflaw_rank_prr.csv, results/afine/d2_rank_stability_tau.csv",
         dict(tau_models="Kendall tau between the clean-reference and the flawed-reference model ranking (1 = unchanged)", tau_lo="lower bound of tau", tau_hi="upper bound of tau",
              prr="preference-reversal rate over all model pairs, bicubic kept", prr_lo="lower bound", prr_hi="upper bound",
              prr_cross="reversal rate over cross-family pairs, bicubic kept", prrx_lo="lower bound", prrx_hi="upper bound", n_models="number of models ranked"))

    # exploratory: the rates of the article per benchmark
    rows = []
    fcb = fc[fc.kind == "flaw_rate"]
    for (ds, nm, flaw), g in fcb.groupby(["dataset", "metric", "flaw"]):
        g = g.sort_values("image_id")
        nn = len(g)
        ib = np.random.default_rng(0).integers(0, nn, (2000, nn))
        rate, lo, hi = D2.boot(g.n_flips.to_numpy(float), g.n_comparisons.to_numpy(float), ib)
        rows.append(dict(dataset=ds, metric=nm, flaw=flaw, n_images=nn, n_flips=int(g.n_flips.sum()), n_comparisons=int(g.n_comparisons.sum()), rate=rate, lo=lo, hi=hi, B=2000, seed=0))
    pb = pd.DataFrame(rows)
    allr = pub[pub.kind == "flaw_rate"].set_index(["metric", "flaw"])
    pb["rate_all_benchmarks"] = [allr.loc[(r.metric, r.flaw), "rate"] if (r.metric, r.flaw) in allr.index else
                                 pa_all[(pa_all.kind == "flaw_rate") & (pa_all.metric == r.metric) & (pa_all.flaw == r.flaw)].rate.iloc[0] for r in pb.itertuples()]
    tot = pb.groupby(["metric", "flaw"])[["n_flips", "n_comparisons"]].sum()
    check("D2 per-benchmark flips and comparisons sum to the pooled rates of all 139 images", (tot.n_flips / tot.n_comparisons).to_numpy(),
          [allr.loc[i, "rate"] if i in allr.index else pa_all[(pa_all.kind == "flaw_rate") & (pa_all.metric == i[0]) & (pa_all.flaw == i[1])].rate.iloc[0] for i in tot.index])
    pb.insert(2, "metric_name", pb.metric.map(PRETTY_METRIC))
    emit("D2_06_rates_by_benchmark.csv", pb, "D2 reference flaws", "Reversal rates by benchmark (exploratory)",
         "The cross-family reversal rate of the article computed separately on each benchmark, with an image bootstrap within the benchmark. Set5 has five images, "
         "so its intervals are wide.", "D2_03_flip_counts_per_image.csv", dict(n_flips="flips summed over the images of the benchmark", n_comparisons="non-tied comparisons summed over the images",
                                                                              rate="pooled reversal rate on the benchmark", rate_all_benchmarks="pooled rate over all 139 images, as in the article"),
         exploratory=True)

    he = rd("gtflaw_human_evidence.csv")
    emit("D2_07_human_ground_truth_evidence.csv", he, "D2 reference flaws", "Human evidence on the ground truth",
         "Share of contents in which the ground truth is not the best-rated image, in SRIQA-Bench and in the RQI user study.", "results/gtflaw_human_evidence.csv",
         dict(share_gt_not_best="share of contents in which an SR output is rated above the ground truth", median_gt_rank="median rank of the ground truth among the rated images of a content",
              note="data subset and rating type"))
    ns = rd("gtflaw_natural_strata.csv")
    emit("D2_08_natural_strata.csv", ns, "D2 reference flaws", "Natural variation of ground-truth quality",
         "Spearman correlation between the NR quality of the clean ground truth and the FR score of each model over the benchmark images, and the mean score on images whose "
         "ground truth has a high or a low NR quality.", "results/gtflaw_natural_strata.csv",
         dict(spearman_gtquality_vs_score="Spearman correlation between the NR quality of the ground truth and the FR score of the model, over images",
              mean_high_gt="mean FR score on images whose ground truth has an NR quality above the median", mean_low_gt="mean FR score on images below the median",
              delta_high_minus_low_oriented="difference high minus low after orientation, positive = better score with a higher-quality ground truth"))
    fr_ = rd("robustness/c7_flaw_realism_summary.csv")
    emit("D2_09_flaw_realism.csv", fr_, "D2 reference flaws", "Realism of the flaws",
         "NR quality of the flawed references against the range of the clean ground truths, for NIQE, MUSIQ and CLIP-IQA+. A flaw is inside the natural range when the "
         "median of its images lies between the 5th and 95th percentile of the clean ground truths and at most 10 percent of its images lie beyond the worse limit.",
         "results/robustness/c7_flaw_realism_summary.csv",
         dict(n="number of flawed references", median="median NR value of the flawed references", mean="mean NR value of the flawed references",
              clean_p5="5th percentile of the clean ground truths", clean_median="median of the clean ground truths", clean_p95="95th percentile of the clean ground truths",
              share_beyond_worse_limit="share of flawed references beyond the worse percentile limit", share_of_clean_images_worse_than_median="share of clean ground truths worse than the median flawed reference",
              mean_paired_change_vs_clean="mean change of the NR value from the clean to the flawed reference of the same image", inside_natural_range="True if the flaw is inside the natural range"))


# ================================================================================================================ D4. composite fragility
TERMS = ["t_lpips", "t_dists", "t_clipiqa", "t_maniqa", "t_musiq", "t_niqe"]


def part_d4():
    print("D4. composite fragility", flush=True)
    import an_fragility as AF
    d = bench_frame()
    d["key"] = d.dataset + "/" + d.image_id
    models = [m for m in MODEL_ORDER if m in set(d.model)]
    t = pd.concat([d, AF.terms(d)], axis=1)
    mt = t.groupby("model")[TERMS].mean().reindex(models)
    m_off = t.groupby("model")[["lpips_alex", "dists", "clipiqa", "maniqa", "musiq", "niqe"]].mean().reindex(models)
    official = (1 - m_off.lpips_alex) + (1 - m_off.dists) + m_off.clipiqa + m_off.maniqa + m_off.musiq / 100 + np.maximum(0, (10 - m_off.niqe) / 10)
    pub = rd("fragility_ntire_scores.csv").set_index("model").reindex(models)
    check("NTIRE-25 official score per model recomputed from H1_01_benchmark_per_image.csv vs results/fragility_ntire_scores.csv", official, pub.official)
    check("NTIRE-25 per-image mean per model vs results/fragility_ntire_scores.csv", t.groupby("model").ntire25_img.mean().reindex(models), pub.per_image_mean)
    out = mt.reset_index().rename(columns={"index": "model"})
    out.insert(1, "family", out.model.map(FAMILY))
    out["score_equal_weights_clipped_per_image"] = mt.sum(axis=1).to_numpy()
    out["score_official"] = official.to_numpy()
    out["rank_official"] = pub.rank_official.to_numpy()
    out["score_per_image_mean"] = pub.per_image_mean.to_numpy()
    emit("D4_01_ntire_terms.csv", out, "D4 composite fragility", "NTIRE-25 terms per model",
         "The six terms of the NTIRE-2025 score per model, averaged over the 139 core images, the equal-weight sum used in the weight analysis (NIQE term clipped per "
         "image), the official score (formula applied to the dataset means) and the mean of the per-image score.", "H1_01_benchmark_per_image.csv, results/fragility_ntire_scores.csv",
         dict(t_lpips="mean of 1 - LPIPS", t_dists="mean of 1 - DISTS", t_clipiqa="mean of CLIP-IQA", t_maniqa="mean of MANIQA", t_musiq="mean of MUSIQ / 100",
              t_niqe="mean of max(0, (10 - NIQE) / 10), clipped per image", score_equal_weights_clipped_per_image="sum of the six term means, the equal-weight score of the weight analysis",
              score_official="official NTIRE-2025 aggregation, formula applied once to the dataset means", rank_official="rank by the official score, 1 = best",
              score_per_image_mean="mean over images of the per-image score"))

    # every Dirichlet draw of the flat prior (raw scale, arithmetic aggregation), regenerated exactly as srq_stats.weight_fragility does
    X = mt.to_numpy()
    W = np.random.default_rng(0).dirichlet(np.ones(6), size=20000)
    sc = W @ X.T
    order = np.argsort(-sc, axis=1, kind="stable")
    win = np.array(models)[order[:, 0]]
    second = np.array(models)[order[:, 1]]
    margin = sc[np.arange(len(sc)), order[:, 0]] - sc[np.arange(len(sc)), order[:, 1]]
    base_w = mt.sum(axis=1).idxmax()
    fw = rd("fragility_weights.csv").set_index(["scaling", "aggregator"])
    check("share of flat Dirichlet draws whose winner differs from the equal-weight winner, from D4_02_weight_draws.csv vs results/fragility_weights.csv (raw, arith)",
          [float((win != base_w).mean())], [fw.loc[("raw", "arith"), "p_winner_changes"]])
    pw = rd("fragility_winners.csv")
    pw = pw[(pw.scaling == "raw") & (pw.aggregator == "arith")].set_index("model").p_win
    vc = pd.Series(win).value_counts(normalize=True).reindex(pw.index)
    check("winner probabilities of the flat draws vs results/fragility_winners.csv (raw, arith)", vc, pw)
    draws = pd.DataFrame(W, columns=["w_" + c[2:] for c in TERMS])
    draws.insert(0, "draw", np.arange(len(W)))
    draws["winner"] = win
    draws["runner_up"] = second
    draws["winner_margin"] = margin
    draws["winner_changes"] = win != base_w
    emit("D4_02_weight_draws.csv", draws, "D4 composite fragility", "Every weight draw of the flat prior",
         "The 20,000 weight vectors drawn from the flat Dirichlet distribution with numpy default_rng(0), applied to the term means of D4_01_ntire_terms.csv with arithmetic "
         "aggregation, with the winner, the runner-up and the score margin of each draw. The share of draws whose winner is not ESRGAN is the 42.1 percent of the article.",
         "regenerated from D4_01_ntire_terms.csv with the procedure of code/srq_stats.py weight_fragility, validated against results/fragility_weights.csv and fragility_winners.csv",
         dict(draw="index of the draw", w_lpips="weight of the LPIPS term", w_dists="weight of the DISTS term", w_clipiqa="weight of the CLIP-IQA term", w_maniqa="weight of the MANIQA term",
              w_musiq="weight of the MUSIQ term", w_niqe="weight of the NIQE term", winner="model with the highest weighted score", runner_up="model with the second-highest weighted score",
              winner_margin="weighted score of the winner minus that of the runner-up", winner_changes="True if the winner is not the equal-weight winner"))

    rows = []
    for r in rd("fragility_weights.csv").itertuples():
        for q in ("p_winner_changes", "tau_mean", "tau_p05", "n_distinct_winners", "max_rank_range", "median_rank_range"):
            rows.append(dict(analysis="dirichlet_flat_prior", setting=f"{r.scaling}/{r.aggregator}", subject=r.base_winner if q == "p_winner_changes" else "all models", quantity=q, value=float(getattr(r, q))))
    for r in rd("fragility_winners.csv").itertuples():
        rows.append(dict(analysis="dirichlet_flat_prior", setting=f"{r.scaling}/{r.aggregator}", subject=r.model, quantity="p_win", value=float(r.p_win)))
    for r in rd("fragility_rank_ranges.csv").itertuples():
        for q in ("rank_min", "rank_max", "rank_mean", "rank_base"):
            rows.append(dict(analysis="dirichlet_flat_prior", setting=f"{r.scaling}/arith", subject=r.model, quantity=q, value=float(getattr(r, q))))
    for r in rd("robust_fragility_priors.csv").itertuples():
        rows.append(dict(analysis="prior_and_bootstrap", setting=r.analysis, subject="esrgan", quantity="p_winner_changes" if "gap" not in r.analysis else "score_gap", value=float(r.p_winner_changes)))
        if not np.isnan(r.weight_sd_around_equal):
            rows.append(dict(analysis="prior_and_bootstrap", setting=r.analysis, subject="all terms", quantity="weight_sd_around_equal", value=float(r.weight_sd_around_equal)))
    for r in rd("fragility_leave_one_out.csv").itertuples():
        rows.append(dict(analysis="leave_one_term_out", setting=f"without {r.dropped}", subject="all models", quantity="tau_vs_full", value=float(r.tau_vs_full)))
        rows.append(dict(analysis="leave_one_term_out", setting=f"without {r.dropped}", subject="all models", quantity="max_rank_shift", value=float(r.max_rank_shift)))
        rows.append(dict(analysis="leave_one_term_out", setting=f"without {r.dropped}", subject=r.winner, quantity="winner", value=np.nan))
    for r in rd("fragility_variance_share.csv").itertuples():
        rows.append(dict(analysis="variance_share", setting="raw scale, equal weights", subject=r.term, quantity="share_of_score_variance", value=float(r.share_of_score_variance)))
        rows.append(dict(analysis="variance_share", setting="raw scale, equal weights", subject=r.term, quantity="between_model_var", value=float(r.between_model_var)))
    emit("D4_03_fragility_results.csv", pd.DataFrame(rows), "D4 composite fragility", "Fragility of the NTIRE-25 ranking",
         "All results of the weight analysis in long form, namely the winner-change probability, winner probabilities and rank ranges for three scalings and three aggregators, "
         "the concentrated priors, the image bootstrap at equal weights, leave-one-term-out and the share of the between-model variance carried by each term.",
         "results/fragility_weights.csv, fragility_winners.csv, fragility_rank_ranges.csv, robust_fragility_priors.csv, fragility_leave_one_out.csv, fragility_variance_share.csv",
         dict(analysis="family of the analysis", setting="scaling/aggregator, prior or term left out", subject="model, term or all", quantity="name of the quantity",
              value="value of the quantity; for the quantity winner the model is in subject and the value is empty"))

    # exploratory: smallest shift of weight away from equal weights that changes the winner (arithmetic aggregation, raw scale)
    rows = []
    w0 = np.ones(6) / 6
    xb = X[models.index(base_w)]
    for j, m in enumerate(models):
        if m == base_w:
            continue
        dlt = xb - X[j]                        # winner minus competitor, per term; the competitor wins when sum_k w_k dlt_k < 0
        gap = float(w0 @ dlt)
        to = int(np.argmin(dlt))               # all moved weight goes to the term that favours the competitor most
        can_win = bool(dlt[to] < 0)
        need, src, left = 0.0, [], gap
        if can_win:                            # fractional knapsack: take weight first from the terms that favour the winner most (optimal for a linear score)
            for i in np.argsort(-dlt, kind="stable"):
                if i == to or left <= 0:
                    continue
                gain = dlt[i] - dlt[to]
                take = min(w0[i], left / gain)
                need += take
                left -= take * gain
                src.append(TERMS[i][2:])
        rows.append(dict(competitor=m, family=FAMILY[m], equal_weight_gap_mean_term=gap, equal_weight_gap_sum=float(dlt.sum()), can_win=can_win,
                         terms_moved_from=";".join(src) if can_win else "", term_moved_to=TERMS[to][2:] if can_win else "",
                         weight_to_move=need if can_win else np.nan))
    mg = pd.DataFrame(rows).sort_values("weight_to_move", na_position="last").reset_index(drop=True)
    # brute-force check of the smallest change for the runner-up on a fine grid of two-term moves
    r0 = mg.iloc[0]
    j = models.index(r0.competitor)
    best = min(t / 10000 for a in range(6) for b in range(6) if a != b for t in range(1, 1667)
               if (w0 + np.eye(6)[b] * t / 10000 - np.eye(6)[a] * t / 10000) @ (xb - X[j]) < 0)
    check("smallest weight change for the runner-up, greedy solution vs a grid search over two-term moves (step 0.0001)", [r0.weight_to_move], [best], tol=1e-4)
    emit("D4_04_winner_margin.csv", mg, "D4 composite fragility", "Smallest weight change that changes the winner (exploratory)",
         "For each competitor of the equal-weight winner, the smallest share of the total weight that must move away from the equal weights of 1/6 to let the competitor "
         "win, with arithmetic aggregation of the term means on the raw scale. For a linear score the optimum moves weight to the term that favours the competitor most, "
         "taken first from the terms that favour the winner most.", "D4_01_ntire_terms.csv",
         dict(competitor="model that would become the winner", equal_weight_gap_mean_term="score of the winner minus that of the competitor with weights 1/6 each",
              equal_weight_gap_sum="the same gap with weights 1 each, the scale of the NTIRE-25 score",
              can_win="False if the winner is better on every term, so that no weighting lets the competitor win",
              terms_moved_from="terms from which weight is taken, separated by semicolons", term_moved_to="term to which the weight is given",
              weight_to_move="total-variation distance from the equal weights, the share of the total weight that must move, 0 to 1"), exploratory=True)


# ================================================================================================================ D1. human agreement
D1_DATASETS = ["sriqa_bench", "disrqad", "pipal", "ma2017"]
FRAMES: dict[str, pd.DataFrame] = {}      # per-item tables of the human data, opinion scores included, kept in memory only


def human_frames() -> dict[str, pd.DataFrame]:
    if not FRAMES:
        import an_human as AH
        for ds in D1_DATASETS:
            d = AH.load_ds(ds)
            if ds in ("sriqa_bench", "pipal"):
                a = rd(f"afine/human_{ds}.csv", dtype={"id": str})[["id"] + AFINE]
                d = d.merge(a, on="id", how="left")
            FRAMES[ds] = d.reset_index(drop=True)
    return FRAMES


PLANNED_FAMILY = "planned and exploratory comparisons of the article"


def part_d1():
    print("D1. human agreement", flush=True)
    import an_human as AH
    frames = human_frames()
    pub = rd("human_alignment.csv")
    cols_exact = ["n", "n_contents", "srcc", "krcc", "plcc_raw", "srcc_lo", "srcc_hi", "within_srcc", "within_lo", "within_hi", "pair_acc", "pair_lo", "pair_hi"]
    rec, ref, rec4, ref4, lab4 = [], [], [], [], []
    for (ds, sp), g in pub.groupby(["dataset", "split"], sort=False):
        d0 = frames[ds]
        d = d0 if sp == "all" else d0[d0.split == sp]
        res = AH.evaluate(d, list(g.metric), 1000).set_index("metric").reindex(g.metric)
        rec.append(res[cols_exact].to_numpy(float))
        ref.append(g.set_index("metric")[cols_exact].to_numpy(float))
        rec4.append(res["plcc_4pl"].to_numpy(float))
        ref4.append(g["plcc_4pl"].to_numpy(float))
        dsn = {"sriqa_bench": "SRIQA-Bench", "disrqad": "DISRQAD", "pipal": "PIPAL", "ma2017": "Ma et al."}.get(ds, ds)
        lab4 += [f"{PRETTY_METRIC.get(m, m)} on {'all' if sp == 'all' else 'the ' + sp} contents of {dsn}" for m in g.metric]
    check("every rank statistic and bootstrap bound of results/human_alignment.csv recomputed from D1_04_item_metric_values.csv and the licensed opinion scores "
          "(n_boot 1,000, seed 0, as code/an_human.py)", np.vstack(rec), np.vstack(ref), note="opinion scores read from the human-data index files, not exported")
    r4, f4 = np.concatenate(rec4), np.concatenate(ref4)
    ok4 = ~(np.isnan(r4) & np.isnan(f4))
    n_e6 = int((np.abs(r4 - f4)[ok4] > 1e-6).sum())
    same3 = bool((np.round(r4[ok4], 3) == np.round(f4[ok4], 3)).all())
    assert same3, "a logistic-mapped Pearson correlation changes at three decimals"
    worst = lab4[int(np.nanargmax(np.where(ok4, np.abs(r4 - f4), -1.0)))]
    check("Pearson correlation after the four-parameter logistic mapping, same recomputation", r4, f4, tol=5e-4,
          note=f"iterative nonlinear least-squares fit whose end point depends on the numerical library. {int(ok4.sum()) - n_e6} of {int(ok4.sum())} values agree "
               f"within 1e-6, and the largest difference, for {worst}, changes no value at three decimals")
    ad = rd("afine/d1_human.csv")
    rec = []
    for r in ad.itertuples():
        d0 = frames[r.dataset]
        d = d0 if r.split == "all" else d0[d0.split == r.split]
        x = d[r.metric].to_numpy(float) * S.DIRECTION[r.metric]
        rec.append(S.srcc(x, d.mos.to_numpy(float)))
    check("A-FINE SRCC recomputed from D1_04_item_metric_values.csv and the licensed opinion scores vs results/afine/d1_human.csv", rec, ad.srcc)

    agr = pub.assign(B=1000, seed=0, source="results/human_alignment.csv")
    agr = pd.concat([agr, ad[list(pub.columns)].assign(B=5000, seed=0, source="results/afine/d1_human.csv")], ignore_index=True)
    agr.insert(3, "metric_name", agr.metric.map(PRETTY_METRIC).fillna(agr.metric))
    agr.insert(4, "metric_class", agr.metric.map(metric_class))
    agr["srcc_ci_halfwidth"] = (agr.srcc_hi - agr.srcc_lo) / 2
    emit("D1_01_agreement.csv", agr, "D1 human agreement", "Agreement with human opinion",
         "SRCC, KRCC, Pearson correlation after the VQEG four-parameter logistic mapping, raw Pearson correlation, mean within-content SRCC and pairwise accuracy of every "
         "metric on every human-rated dataset and split, with 95 percent cluster-bootstrap intervals over contents. Metric values are oriented so that a positive "
         "correlation means agreement. Rows with leak = True are leakage controls and are excluded from claims about the highest SRCC.",
         "results/human_alignment.csv, results/afine/d1_human.csv",
         dict(srcc="Spearman rank correlation with the opinion scores over all items", krcc="Kendall rank correlation", plcc_4pl="Pearson correlation after the four-parameter logistic mapping",
              plcc_raw="Pearson correlation without mapping", srcc_lo="lower bound of the SRCC", srcc_hi="upper bound of the SRCC", within_srcc="mean over contents of the SRCC within a content",
              within_lo="lower bound of the within-content SRCC", within_hi="upper bound of the within-content SRCC",
              pair_acc="pairwise accuracy, share of item pairs of the same content whose opinion scores differ by at least half a standard deviation that the metric orders as the humans do, ties count one half",
              pair_lo="lower bound of the pairwise accuracy", pair_hi="upper bound of the pairwise accuracy", leak="True if the weights of the metric were fitted on this dataset",
              srcc_ci_halfwidth="half the width of the SRCC interval"))

    pt = rd("human_alignment_paired.csv").assign(test_family=PLANNED_FAMILY, source="results/human_alignment_paired.csv")
    c2 = rd("robustness/c2_best_vs_all.csv").rename(columns={"best": "a", "other": "b", "srcc_best_minus_other": "diff"})
    c2 = c2.assign(split="all", test_family="highest SRCC against every other metric of the dataset, Holm over the family", source="results/robustness/c2_best_vs_all.csv")
    ap = rd("afine/d1_paired_vs_best_published.csv").assign(test_family="A-FINE against the best published metric", source="results/afine/d1_paired_vs_best_published.csv")
    if "split" not in ap.columns:
        ap["split"] = "all"
    keep = ["dataset", "split", "test_family", "a", "b", "diff", "ci_lo", "ci_hi", "p", "p_holm", "source"]
    pp = pd.concat([pt[keep], c2[keep + ["srcc_best", "srcc_other", "distinguishable_from_best_holm05"]], ap[keep]], ignore_index=True)
    emit("D1_02_paired_tests.csv", pp, "D1 human agreement", "Paired tests of SRCC differences",
         "Paired bootstrap tests of the difference of SRCC between two metrics on the rows where both are defined, with Holm-adjusted two-sided p-values within each "
         "family of tests. The smallest attainable p-value is one over the number of resamples.",
         "results/human_alignment_paired.csv, results/robustness/c2_best_vs_all.csv, results/afine/d1_paired_vs_best_published.csv",
         dict(test_family="family of tests within which the Holm adjustment is made", a="first metric", b="second metric", diff="SRCC of a minus SRCC of b",
              ci_lo="lower bound of the difference", ci_hi="upper bound of the difference", p="two-sided bootstrap p-value", p_holm="Holm-adjusted p-value",
              srcc_best="SRCC of the metric with the highest SRCC", srcc_other="SRCC of the other metric",
              distinguishable_from_best_holm05="True if the Holm-adjusted p-value is below 0.05"))
    gr = rd("human_alignment_groups.csv")
    emit("D1_03_agreement_by_group.csv", gr, "D1 human agreement", "Agreement within method groups",
         "SRCC and KRCC of every metric within each family or method group of each human-rated dataset.", "results/human_alignment_groups.csv",
         dict(srcc="Spearman rank correlation within the group", krcc="Kendall rank correlation within the group"))

    meta = ["dataset", "id", "content_id", "split", "group", "method"]
    mcols = FR + ["topiq_fr_pipal"] + NR + ["maniqa_pipal"] + SEM + VLM + ["ntire25_img", "ntire25_nr"] + AFINE
    parts = []
    for ds, d in frames.items():
        x = d.reindex(columns=meta + mcols).copy()
        x["dataset"] = ds
        parts.append(x)
    items = pd.concat(parts, ignore_index=True)
    items = items[[c for c in items.columns if c in meta or items[c].notna().any()]]
    assert "mos" not in items.columns and not any("mos" in c for c in items.columns)
    emit("D1_04_item_metric_values.csv", items, "D1 human agreement", "Per-item metric values of the human-rated data",
         "Every metric value behind the agreement analysis, one row per rated SR image, with its content, split and method. The opinion scores are not included "
         "because their licences do not allow redistribution, and joining this file with the scores of the public datasets by id reproduces D1_01_agreement.csv. "
         "Ground-truth images are not part of the analysis and are not listed.", "results/human_metrics/*.csv, results/vlm/qalign__*.csv, results/vlm/judge__sriqa_bench.csv, "
         "results/afine/human_*.csv, split and content from code/human_data.py",
         dict(group="family or group of the SR method as given by the dataset", method="SR method as named by the dataset", ntire25_nr="NR half of the NTIRE-25 score, CLIP-IQA + MANIQA + MUSIQ/100 + max(0,(10-NIQE)/10)"))

    c3 = rd("robustness/c3_threshold_pairacc.csv")
    emit("D1_05_pairwise_accuracy_thresholds.csv", c3, "D1 human agreement", "Pairwise accuracy at four thresholds",
         "Pairwise accuracy of every metric when the minimum gap of opinion scores that defines a clearly separated pair is none, 0.25, 0.5 or 1 standard deviation.",
         "results/robustness/c3_threshold_pairacc.csv",
         dict(threshold="minimum absolute difference of opinion scores, in the units of the dataset", threshold_in_sd="the same threshold in standard deviations of the opinion scores",
              n_pairs="number of item pairs of the same content above the threshold", pair_acc="pairwise accuracy", pair_lo="lower bound", pair_hi="upper bound"))
    c9 = rd("robustness/c9_effect_size.csv")
    emit("D1_06_effect_size.csv", c9, "D1 human agreement", "Yardsticks for SRCC differences",
         "Spread of the SRCC values of the metrics of each dataset and the half-width of their intervals, the yardstick used in the article to judge a difference.",
         "results/robustness/c9_effect_size.csv",
         dict(n_metrics="number of metrics compared", srcc_best="highest SRCC", srcc_worst="lowest SRCC", srcc_range="highest minus lowest",
              median_gap_adjacent_ranks="median SRCC difference between metrics of adjacent rank", mean_n_metrics_within_0_05="average number of other metrics within 0.05 of a metric",
              share_metric_pairs_within_0_05="share of metric pairs whose SRCC differ by at most 0.05", median_ci_halfwidth="median half-width of the SRCC intervals",
              max_ci_halfwidth="largest half-width"))
    hs = rd("human_data_summary.csv")[["dataset", "split", "group", "n_images", "n_contents", "n_methods", "mos_mean", "mos_sd", "mos_median", "mos_scale", "methods"]]
    emit("D1_07_human_score_summary.csv", hs, "D1 human agreement", "Summary of the human-rated data",
         "Number of images, contents and methods and the mean, standard deviation and median opinion score of each dataset, split and method group. These summary "
         "statistics are reported in the article, the individual scores are not redistributed.", "results/human_data_summary.csv",
         dict(n_methods="number of SR methods", mos_mean="mean opinion score of the group", mos_sd="standard deviation of the opinion scores",
              mos_median="median opinion score", mos_scale="rating scale of the dataset", methods="methods of the group, separated by semicolons"))

    # exploratory: does the ordering of the metrics by agreement transfer between datasets?
    B = 2000
    boot = {}
    for ds in D1_DATASETS:
        d = frames[ds]
        sel = pub[(pub.dataset == ds) & (pub.split == "all") & (~pub.leak.astype(bool))]
        ms = [m for m in sel.metric if not m.startswith("ntire25")]
        y = d.mos.to_numpy(float)
        contents = d.content_id.astype(str).to_numpy()
        gi = [np.asarray(ix) for ix in pd.Series(contents).groupby(contents).indices.values()]
        picks = np.random.default_rng(0).integers(0, len(gi), (B, len(gi)))
        X = {m: d[m].to_numpy(float) * S.DIRECTION[m] for m in ms}
        point = np.array([S.srcc(X[m], y) for m in ms])
        check(f"SRCC of the transfer analysis on {ds} vs results/human_alignment.csv", point, sel.set_index("metric").loc[ms, "srcc"])
        bs = np.empty((B, len(ms)))
        for b in range(B):
            ix = np.concatenate([gi[i] for i in picks[b]])
            yb = y[ix]
            for k, m in enumerate(ms):
                bs[b, k] = S.srcc(X[m][ix], yb)
        boot[ds] = (ms, point, bs)
        print(f"  transfer bootstrap {ds}: {len(ms)} metrics", flush=True)
    rows = []

    def disc_share(a, b):
        i, j = np.triu_indices(len(a), 1)
        s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j])
        return float((s < 0).mean())

    for ia_, a in enumerate(D1_DATASETS):
        for b in D1_DATASETS[ia_ + 1:]:
            ma, pa, ba = boot[a]
            mb, pb_, bb = boot[b]
            common = [m for m in ma if m in mb]
            if len(common) < 5:
                continue
            ka, kb = [ma.index(m) for m in common], [mb.index(m) for m in common]
            tau = stats.kendalltau(pa[ka], pb_[kb]).statistic
            taus = np.array([stats.kendalltau(ba[i, ka], bb[i, kb]).statistic for i in range(B)])
            dis = disc_share(pa[ka], pb_[kb])
            diss = np.array([disc_share(ba[i, ka], bb[i, kb]) for i in range(B)])
            lo, hi = np.nanpercentile(taus, [2.5, 97.5])
            rows.append(dict(statistic="kendall_tau_of_metric_orderings", dataset_a=a, dataset_b=b, n_metrics=len(common), value=tau, lo=lo, hi=hi, metrics=";".join(common), B=B, seed=0))
            lo, hi = np.nanpercentile(diss, [2.5, 97.5])
            rows.append(dict(statistic="share_of_metric_pairs_reordered", dataset_a=a, dataset_b=b, n_metrics=len(common), value=dis, lo=lo, hi=hi, metrics=";".join(common), B=B, seed=0))
    gaps = {}
    for ds in ("sriqa_bench", "pipal"):
        ms, point, bs = boot[ds]
        nr = [k for k, m in enumerate(ms) if m in NR]
        fr = [k for k, m in enumerate(ms) if m in FR]
        g = point[nr].mean() - point[fr].mean()
        gb = bs[:, nr].mean(axis=1) - bs[:, fr].mean(axis=1)
        gaps[ds] = (g, gb)
        lo, hi = np.percentile(gb, [2.5, 97.5])
        rows.append(dict(statistic="mean_srcc_nr_minus_fr", dataset_a=ds, dataset_b="", n_metrics=len(nr) + len(fr), value=g, lo=lo, hi=hi,
                         metrics="NR " + ";".join(ms[k] for k in nr) + " | FR " + ";".join(ms[k] for k in fr), B=B, seed=0))
    dg = gaps["sriqa_bench"][1] - gaps["pipal"][1]
    lo, hi = np.percentile(dg, [2.5, 97.5])
    rows.append(dict(statistic="difference_of_class_gaps", dataset_a="sriqa_bench", dataset_b="pipal", n_metrics=np.nan, value=gaps["sriqa_bench"][0] - gaps["pipal"][0],
                     lo=lo, hi=hi, metrics="mean_srcc_nr_minus_fr of SRIQA-Bench minus that of PIPAL", B=B, seed=0))
    tr = pd.DataFrame(rows)
    emit("D1_08_transfer_between_datasets.csv", tr, "D1 human agreement", "Transfer of agreement between datasets (exploratory)",
         "Whether the ordering of the metrics by SRCC carries over from one human-rated dataset to another. For each pair of datasets the Kendall tau between the SRCC "
         "values of their common metrics and the share of metric pairs whose order differs, and for the two datasets with a reference the mean SRCC of the NR metrics "
         "minus that of the FR metrics. Intervals resample the contents of each dataset independently, and leakage controls and composites are left out.",
         "recomputed from D1_04_item_metric_values.csv and the licensed opinion scores; point SRCC values equal results/human_alignment.csv",
         dict(statistic="kendall_tau_of_metric_orderings, share_of_metric_pairs_reordered, mean_srcc_nr_minus_fr or difference_of_class_gaps",
              dataset_a="first dataset", dataset_b="second dataset, empty for a statistic of one dataset", n_metrics="number of metrics entering the statistic",
              value="value of the statistic", metrics="metrics entering the statistic, separated by semicolons"), exploratory=True)


# ================================================================================================================ D3. semantic errors
D3_METRICS = ["psnr_y", "ssim_y", "lpips_alex", "dists", "dino_sim_hr", "dino_dense_hr", "clip_sim_hr", "lr_cons_psnr", "niqe", "brisque", "musiq", "maniqa",
              "clipiqa", "clipiqa_plus", "liqe", "topiq_nr", "arniqa", "qualiclip", "qalign", "judge_p_same", "ntire25_img"]


def ocr_long() -> pd.DataFrame:
    a = rd("textprobe_ocr_per_image.csv", dtype={"id": str})
    b = rd("textprobe_ocr_per_image_rapidocr.csv", dtype={"id": str})
    return pd.concat([a, b], ignore_index=True)


def part_d3():
    print("D3. semantic errors", flush=True)
    import robust_probe as RP
    reg = registry()
    o = ocr_long()
    wide = rd("textprobe_ocr_per_image_wide.csv", dtype={"id": str})
    meta = wide.drop_duplicates("id").set_index("id")[["text", "category", "split", "twin", "font", "letter_h_lr", "bg_type", "case"]].sort_index()
    hr = o[o.model == "hr"].pivot(index="id", columns="engine", values="exact_ci").reindex(meta.index)
    items = meta.reset_index()
    items["n_chars"] = items.text.str.len()
    for e in ("easyocr", "rapidocr", "trocr"):
        items[f"gt_read_exactly_{e}"] = items.id.map(hr[e]).astype(bool)
    items["in_selection_analysis"] = items.gt_read_exactly_easyocr & items.gt_read_exactly_rapidocr
    ep = rd("textprobe_edit_pairs.csv", dtype={"id": str}, keep_default_na=False)
    ep["usable"] = (ep.status == "ok") & (ep.gt_rerender_identical.astype(int) == 1)
    ep["keep_easy"] = ep.keep_easyocr.astype(str).str.lower() == "true"
    ep["in_primary_ssi"] = ep.usable & ep.keep_easy
    items["edit_pair_usable"] = items.id.map(ep.set_index("id").usable)
    items["in_primary_ssi"] = items.id.map(ep.set_index("id").in_primary_ssi)
    n_sel = items.groupby("split").in_selection_analysis.sum()
    n_ssi = items.groupby("split").in_primary_ssi.sum()
    check("text-probe counts of the article: images, readable ground truths (all, dev, test), usable and kept edit pairs (all, dev, test)",
          [len(items), items.in_selection_analysis.sum(), n_sel["dev"], n_sel["test"], items.edit_pair_usable.sum(), items.in_primary_ssi.sum(), n_ssi["dev"], n_ssi["test"]],
          [600, 566, 276, 290, 599, 530, 252, 278])
    emit("D3_01_probe_items.csv", items, "D3 semantic errors", "Text-probe images",
         "The 600 images of the synthetic text probe with their string, category, split, font, letter height and background, whether each OCR engine reads the ground "
         "truth exactly, and whether the image enters the selection analysis and the primary analysis of the semantic sensitivity index.",
         "results/textprobe_ocr_per_image_wide.csv, results/textprobe_ocr_per_image*.csv, results/textprobe_edit_pairs.csv",
         dict(text="rendered string, the ground truth of the OCR", category="string family, sign, twin, rnm_cld, confstr or random", twin="designated confusable twin of the string",
              font="font face", letter_h_lr="letter height in the LR image in pixels", bg_type="background, synthetic or natural (crop of BSD100 or Urban100)", case="letter case",
              n_chars="number of characters", gt_read_exactly_easyocr="EasyOCR reads the ground-truth image exactly, case-insensitive",
              gt_read_exactly_rapidocr="PP-OCR (RapidOCR runtime) reads the ground-truth image exactly, case-insensitive",
              gt_read_exactly_trocr="TrOCR reads the ground-truth image exactly, case-insensitive (used only to verify the edit pairs)",
              in_selection_analysis="ground truth read exactly by EasyOCR and PP-OCR, the 566 images of the OCR-grounded analysis",
              edit_pair_usable="the edit pair was generated and the re-rendered ground truth is identical (599 of 600)",
              in_primary_ssi="usable and passed the EasyOCR check of the edit pair, the 530 images of the primary sensitivity index"))

    epc = {}
    for c in ep.columns:
        mo = re.fullmatch(r"ocr_(easyocr|trocr|rapidocr)_(GT|sem|blur|noise|shift|jpeg)", c)
        if mo:
            epc[c] = f"string read by {mo.group(1)} from the {mo.group(2)} version"
        mo = re.fullmatch(r"(easyocr|trocr|rapidocr)_(gt|sem|blur|noise|shift|jpeg)_reads_(text|edited|orig)", c)
        if mo:
            epc[c] = f"True if {mo.group(1)} reads the {mo.group(2)} version as the {'original' if mo.group(3) in ('text', 'orig') else 'edited'} text"
        mo = re.fullmatch(r"(mse|psnr|relerr)_(sem|blur|noise|shift|jpeg)", c)
        if mo:
            epc[c] = {"mse": "RGB mean squared error to the ground truth", "psnr": "RGB PSNR to the ground truth",
                      "relerr": "relative difference between the MSE of this corruption and that of the edit"}[mo.group(1)] + f", {mo.group(2)} version"
    epc.update(text="original string", category="string family", font="font face", gt_rerender_identical="1 if the re-rendered ground truth is pixel-identical to the probe image",
               edited_text="string after the edit", edit_rule="edit rule, twin, glyph or span", edit_pos="position of the edited character", edit_orig="replaced glyph or glyphs",
               edit_new="new glyph or glyphs", blur_sigma="Gaussian blur sigma that matches the MSE of the edit", noise_sigma="Gaussian noise sigma that matches the MSE",
               shift_amp="sub-pixel shift that matches the MSE", jpeg_q="JPEG quality with the closest MSE", status="generation status",
               keep_easyocr="the pair passes the EasyOCR check", keep_trocr="the pair passes the TrOCR check", keep_both="passes EasyOCR and TrOCR",
               keep_rapidocr="the pair passes the PP-OCR check", keep_literal="passes EasyOCR and PP-OCR", keep_all="passes all three engines",
               usable="status ok and identical re-rendering", keep_easy="keep_easyocr as a boolean", in_primary_ssi="usable and keep_easy, the 530 pairs of the primary analysis")
    emit("D3_02_edit_pairs.csv", ep, "D3 semantic errors", "One-glyph edits and matched corruptions",
         "For each probe image the semantic edit, the four benign corruptions whose strength was bisected so that their RGB MSE matches that of the edit, the matching "
         "errors, and the OCR read-outs of every version by EasyOCR, TrOCR and PP-OCR that decide whether the pair enters the analysis.", "results/textprobe_edit_pairs.csv", epc)

    per = rd("textprobe_edit_metrics_per_image.csv", dtype={"id": str})
    ae = rd("afine/edits.csv", dtype={"id": str})[["id", "variant"] + AFINE]
    jp = rd("vlm_iqa_judge_textprobe_pairs.csv", dtype={"id": str})[["id", "variant", "p_same"]].rename(columns={"p_same": "judge_p_same"})
    em = per.merge(ae, on=["id", "variant"], how="left").merge(jp, on=["id", "variant"], how="left")
    assert len(em) == len(per)
    # validation: pooled SSI of the primary analysis from the package files
    direction = {k: v["direction"] for k, v in reg.items()}
    direction.update({"mse_rgb": "down", "afine_all": "down", "afine_fr": "down", "afine_nr": "down"})
    pairs = ep[ep.in_primary_ssi].copy()
    for v in RP.BENIGN_ALL:
        pairs[f"relerr_{v}"] = pairs[f"relerr_{v}"].astype(float)
    resp = rd("textprobe_edit_metric_response.csv")
    pooled = resp[(resp.subset == "keep_easy") & (resp.variant == "pooled")]
    got = [RP.ssi_pooled(em, pairs, m, direction, RP.TOL_PUBLISHED, RP.BENIGN_ALL, B=10)[0] for m in pooled.metric]
    check("semantic sensitivity index of the primary analysis recomputed from D3_02_edit_pairs.csv and D3_03_edit_metric_values.csv vs results/textprobe_edit_metric_response.csv",
          got, pooled.SSI, note="point estimates; the intervals of the article use seed 20261210")
    emit("D3_03_edit_metric_values.csv", em, "D3 semantic errors", "Metric values of the edited and corrupted images",
         "Every metric for the ground truth and for the edited, blurred, noisy, shifted and JPEG versions of each probe image, each scored against the clean ground "
         "truth, with A-FINE and the VLM judge. The judge was run on the 306 test images.", "results/textprobe_edit_metrics_per_image.csv, results/afine/edits.csv, results/vlm_iqa_judge_textprobe_pairs.csv",
         dict(variant="GT (the ground truth itself), sem (one-glyph edit), blur, noise, shift or jpeg", mse_rgb="RGB mean squared error to the ground truth, the matching variable"))
    ssi = resp.copy()
    ssi.insert(0, "source", "results/textprobe_edit_metric_response.csv")
    ad3 = rd("afine/d3_ssi.csv").rename(columns={"n_images": "n"}).assign(subset="keep_easy", source="results/afine/d3_ssi.csv")
    ssi = pd.concat([ssi, ad3.drop(columns=["n_comparisons", "excludes_0.5"])], ignore_index=True)
    ssi.insert(2, "metric_name", ssi.metric.map(PRETTY_METRIC).fillna(ssi.metric))
    emit("D3_04_sensitivity_index.csv", ssi, "D3 semantic errors", "Semantic sensitivity index",
         "The semantic sensitivity index SSI of every metric, the share of comparisons in which the metric rates the edit strictly worse than a benign corruption of the "
         "same RGB error, for the primary subset and for the strata and filters of the supplement, with 95 percent bootstrap intervals over images (B = 5,000), "
         "sign-test p-values and Holm adjustment. 0.5 means blind, below 0.5 means the edit is preferred.", "results/textprobe_edit_metric_response.csv, results/afine/d3_ssi.csv",
         dict(subset="subset of pairs, keep_easy is the primary analysis of 530 pairs; other values are strata or filters", kind="FR, NR, EXTRA (similarity or consistency) or CONTROL",
              direction="up if higher is better, down if lower is better", variant="benign corruption compared with the edit, pooled = mean over the four, GT = against the unedited image",
              frac_sem_better_or_equal="share of comparisons in which the edit is rated at least as good as the corruption", ci_lo="lower bound of that share", ci_hi="upper bound of that share",
              SSI="semantic sensitivity index", SSI_lo="lower bound of the SSI", SSI_hi="upper bound of the SSI", frac_ties="share of tied comparisons",
              n_worse="comparisons in which the edit is rated worse", n_nontied="non-tied comparisons", median_bad_delta="median score difference in the direction of the edit being worse",
              mean_bad_sem="mean oriented score of the edit", mean_bad_other="mean oriented score of the corruption", p_sign="two-sided sign-test p-value", p_holm="Holm-adjusted p-value"))

    keep = ["model", "id", "engine", "text", "pred", "exact_ci", "cer_ci", "ed_ci", "twin_hit_ci", "plaus_wrong", "garbage", "one_edit_wrong"]
    ol = o[keep].copy()
    ol.insert(1, "family", ol.model.map(FAMILY).fillna("ground truth"))
    ol["used_for_cer"] = ol.engine.isin(["easyocr", "rapidocr"])
    emit("D3_05_ocr_readouts.csv", ol, "D3 semantic errors", "OCR read-outs of every output",
         "What each OCR engine reads from the ground truth and from the output of each of the 17 models for every probe image, with the case-insensitive character "
         "error rate and the type of error. The CER of the article is the mean over EasyOCR and PP-OCR (engine rapidocr).", "results/textprobe_ocr_per_image.csv, results/textprobe_ocr_per_image_rapidocr.csv",
         dict(engine="easyocr, rapidocr (PP-OCR models run with RapidOCR) or trocr", text="ground-truth string", pred="string read by the engine",
              exact_ci="1 if the reading equals the ground truth, case-insensitive", cer_ci="character error rate, Levenshtein distance divided by the length of the ground truth, case-insensitive",
              ed_ci="Levenshtein distance, case-insensitive", twin_hit_ci="1 if the reading is the designated confusable twin", plaus_wrong="1 if the reading is a different plausible word",
              garbage="1 if the reading is a non-word", one_edit_wrong="1 if the reading is wrong by exactly one edit", used_for_cer="True for the two engines averaged in the CER"))

    # error types and the CER per model, from the read-outs
    readable = set(items.id[items.in_selection_analysis])
    models = [m for m in MODEL_ORDER]
    oo = o[o.engine.isin(["easyocr", "rapidocr"]) & o.model.isin(models) & o.id.isin(readable)]
    wrong = oo[oo.exact_ci == 0]
    ms = rd("halluc_model_summary.csv").set_index("model").reindex(models)
    cer_m = oo.groupby(["model", "id"]).cer_ci.mean().groupby("model").mean().reindex(models)
    check("CER per model on the 566 readable images recomputed from D3_05_ocr_readouts.csv vs results/halluc_model_summary.csv", cer_m, ms.cer)
    err = pd.DataFrame([dict(quantity="erroneous_readings", value=len(wrong)), dict(quantity="share_garbled_non_words", value=wrong.garbage.mean()),
                        dict(quantity="share_plausible_wrong_words", value=wrong.plaus_wrong.mean()), dict(quantity="share_designated_twin", value=wrong.twin_hit_ci.mean())])
    check("number of erroneous readings and the shares of the article (3,354, 95, 5 and 3 percent) from D3_05_ocr_readouts.csv",
          [err.value[0], round(err.value[1] * 100), round(err.value[2] * 100), round(err.value[3] * 100)], [3354, 95, 5, 3], tol=0)
    summ = ms.reset_index()[["model", "family", "cer", "exact", "twin"]]
    summ.insert(1, "model_name", summ.model.map(PRETTY))
    err_rows = pd.DataFrame([dict(model="all 17 models", model_name="", family="", cer=np.nan, exact=np.nan, twin=np.nan)])
    summ = pd.concat([summ, err_rows], ignore_index=True)
    for r in err.itertuples():
        summ.loc[summ.index[-1], r.quantity] = r.value
    emit("D3_06_ocr_error_summary.csv", summ, "D3 semantic errors", "OCR error per model and error types",
         "Mean CER, share of exact readings and share of twin readings per model on the 566 images with a readable ground truth, and in the last row the number of "
         "erroneous readings of the two engines over all 17 models with the shares of garbled non-words, plausible wrong words and designated twins.",
         "results/halluc_model_summary.csv; last row recomputed from D3_05_ocr_readouts.csv",
         dict(model_name="display name", cer="mean CER of the model, mean over EasyOCR and PP-OCR", exact="share of images read exactly by both engines",
              twin="share of images read as the designated twin", erroneous_readings="number of readings (model, image, engine) that are not exact",
              share_garbled_non_words="share of the erroneous readings that are non-words", share_plausible_wrong_words="share that are other plausible words",
              share_designated_twin="share that are the designated confusable twin"))

    # metric values of the SR outputs on the probe
    parts = []
    for f in sorted((RESULTS / "metrics_textprobe").glob("*__textprobe.csv")):
        m = f.name.split("__")[0]
        if m == "hr":
            continue
        x = pd.read_csv(f, dtype={"image_id": str}).rename(columns={"image_id": "id"})
        x.insert(0, "model", m)
        parts.append(x)
    sm = pd.concat(parts, ignore_index=True)
    q = pd.read_csv(RESULTS / "vlm" / "qalign__textprobe.csv", dtype={"id": str})
    j = pd.read_csv(RESULTS / "vlm" / "judge__textprobe.csv", dtype={"id": str})[["model", "id", "p_same"]].rename(columns={"p_same": "judge_p_same"})
    at = rd("afine/textprobe.csv", dtype={"image_id": str}).rename(columns={"image_id": "id"})[["model", "id"] + AFINE]
    sm = sm.merge(q, on=["model", "id"], how="left").merge(j, on=["model", "id"], how="left").merge(at, on=["model", "id"], how="left")
    sm["ntire25_img"] = ((1 - sm.lpips_alex) + (1 - sm.dists) + sm.clipiqa + sm.maniqa + sm.musiq / 100.0 + np.maximum(0.0, (10.0 - sm.niqe) / 10.0))
    sm.insert(1, "family", sm.model.map(FAMILY))
    assert len(sm) == 17 * 600
    emit("D3_07_sr_metric_values.csv", sm, "D3 semantic errors", "Metric values of the SR outputs on the probe",
         "Every metric for the output of each of the 17 models on each probe image, scored against the clean ground truth, with Q-Align, the VLM judge, A-FINE and "
         "the per-image NTIRE-25 score. Joined with D3_05_ocr_readouts.csv by model and id, these values give every selection result of D3.",
         "results/metrics_textprobe/*.csv, results/vlm/qalign__textprobe.csv, results/vlm/judge__textprobe.csv, results/afine/textprobe.csv")

    # selection, validated against results/robustness/c5_matched_selection.csv (B = 5,000, seed 0)
    cer = oo.groupby(["model", "id"]).cer_ci.mean().rename("cer").reset_index()
    d = sm[sm.id.isin(readable)].merge(cer, on=["model", "id"], how="inner")
    d = d.merge(items[["id", "split"]], on="id")
    cnt = d.groupby("id").model.nunique()
    d = d[d.id.isin(cnt[cnt == 17].index)]
    mets = [m for m in D3_METRICS if d[m].notna().all()]
    pools = {"all17": models, "matched10": ["bicubic"] + MATCHED9, "matched_gen4": MATCHED_GEN4, "generative_all": [m for m in models if FAMILY[m] in ("gan", "diffusion")]}
    c5 = rd("robustness/c5_matched_selection.csv")
    got, ref = [], []
    sel_store = {}
    for sp in ("test", "all"):
        ds_ = d if sp == "all" else d[d.split == sp]
        ids = sorted(ds_.id.unique())
        for pname, pm in pools.items():
            pm = [m for m in models if m in pm]
            C = ds_.pivot(index="id", columns="model", values="cer").reindex(index=ids, columns=pm).to_numpy(float)
            for m in mets:
                Mx = ds_.pivot(index="id", columns="model", values=m).reindex(index=ids, columns=pm).to_numpy(float) * S.DIRECTION[m]
                r = RP.select_with_random(Mx, C, 5000)
                sel_store[(sp, pname, m)] = r
                pr = c5[(c5.split == sp) & (c5.pool == pname) & (c5.metric == m)]
                if len(pr):
                    got.append([r["sel_cer"], r["random_cer"], r["diff_vs_random"], r["diff_lo"], r["diff_hi"], r["oracle_cer"]])
                    ref.append(pr[["sel_cer", "random_cer", "diff_vs_random", "diff_lo", "diff_hi", "oracle_cer"]].to_numpy(float)[0])
    check("selection CER, random CER, paired difference with interval and oracle CER of every pool, recomputed from D3_05_ocr_readouts.csv and D3_07_sr_metric_values.csv "
          "vs results/robustness/c5_matched_selection.csv", np.array(got), np.array(ref))
    sp_ = c5.assign(source="results/robustness/c5_matched_selection.csv")
    a3 = rd("afine/d3_selection.csv").assign(source="results/afine/d3_selection.csv")
    a3["n_models"] = a3.pool.map({k: len(v) for k, v in pools.items()})
    a3["better_than_random"] = a3.diff_hi < 0
    sp_ = pd.concat([sp_, a3[[c for c in a3.columns if c in sp_.columns]]], ignore_index=True)
    sp_["worse_than_random"] = sp_.diff_lo > 0
    sp_.insert(3, "metric_name", sp_.metric.map(PRETTY_METRIC).fillna(sp_.metric))
    emit("D3_08_selection_pools.csv", sp_, "D3 semantic errors", "Selection by each metric in four candidate pools",
         "For each metric, split and pool of candidate models, the CER of the output that the metric selects per image, the CER of random selection, their paired "
         "difference with a 95 percent bootstrap interval over images (B = 5,000), the oracle CER, the within-image Spearman correlation with -CER and the pairwise "
         "accuracy on pairs of a correct and a wrong output of the same image.", "results/robustness/c5_matched_selection.csv, results/afine/d3_selection.csv",
         dict(pool="all17, matched10, matched_gen4 or generative_all, see M_01_models.csv", n_models="models in the pool",
              sel_cer="mean CER of the selected output, ties give the mean CER of the tied outputs", random_cer="mean CER of random selection, the mean CER of the pool",
              diff_vs_random="mean of the per-image difference selected minus random", diff_lo="lower bound of the difference", diff_hi="upper bound of the difference",
              oracle_cer="mean of the lowest CER of the pool", rho_within="mean within-image Spearman correlation between the oriented metric and -CER",
              rho_lo="lower bound", rho_hi="upper bound", pair_acc="pairwise accuracy on pairs of an output with CER 0 and an output with CER of at least 0.25",
              pair_lo="lower bound", pair_hi="upper bound", n_pairs="number of such pairs", sel_lo="lower bound of the selection CER", sel_hi="upper bound of the selection CER",
              diff_excludes_0="True if the interval of the difference excludes 0", better_than_random="True if the interval of the difference lies below 0",
              worse_than_random="True if the interval of the difference lies above 0", sel_cer_gen="selection CER over the generative candidates",
              selg_lo="lower bound", selg_hi="upper bound"))
    hd = rd("halluc_metric_detection.csv")
    hd.insert(1, "metric_name", hd.metric.map(PRETTY_METRIC).fillna(hd.metric))
    emit("D3_09_detection_summary.csv", hd, "D3 semantic errors", "OCR-grounded detection table",
         "The table of the semantic-error results with B = 2,000, per metric and split, including the rows RANDOM and ORACLE.", "results/halluc_metric_detection.csv",
         dict(sel_cer="selection CER over all 17 models", sel_cer_gen="selection CER over the generative candidates", rho_within="mean within-image Spearman correlation with -CER",
              rho_lo="lower bound", rho_hi="upper bound", pair_acc="pairwise accuracy", pair_lo="lower bound", pair_hi="upper bound", n_pairs="number of correct and wrong pairs",
              sel_lo="lower bound of the selection CER", sel_hi="upper bound", selg_lo="lower bound of the generative selection CER", selg_hi="upper bound"))
    rh = rd("robust_halluc.csv")
    emit("D3_10_paired_selection_differences.csv", rh, "D3 semantic errors", "Paired selection differences",
         "Paired differences between selectors and the selection CER of the candidate scores used in the article, with bootstrap intervals over images (B = 4,000).",
         "results/robust_halluc.csv", dict(analysis="name of the comparison", value="value of the statistic", n="number of images"))

    # exploratory: does the selection result depend on the OCR engine? CER of one engine at a time, same images and pools
    rows = []
    for eng in ("easyocr", "rapidocr"):
        ce = oo[oo.engine == eng][["model", "id", "cer_ci"]].rename(columns={"cer_ci": "cer"})
        de = d.drop(columns=["cer"]).merge(ce, on=["model", "id"], how="inner")
        ds_ = de[de.split == "test"]
        ids = sorted(ds_.id.unique())
        for pname, pm in pools.items():
            pm = [m for m in models if m in pm]
            C = ds_.pivot(index="id", columns="model", values="cer").reindex(index=ids, columns=pm).to_numpy(float)
            for m in mets:
                Mx = ds_.pivot(index="id", columns="model", values=m).reindex(index=ids, columns=pm).to_numpy(float) * S.DIRECTION[m]
                r = RP.select_with_random(Mx, C, 5000)
                both = sel_store[("test", pname, m)]
                rows.append(dict(engine=eng, pool=pname, metric=m, n_images=len(ids), **r, better_than_random=r["diff_hi"] < 0, worse_than_random=r["diff_lo"] > 0,
                                 diff_vs_random_both_engines=both["diff_vs_random"], better_both_engines=both["diff_hi"] < 0, worse_both_engines=both["diff_lo"] > 0))
    pe = pd.DataFrame(rows)
    pe["same_verdict_as_both_engines"] = (pe.better_than_random == pe.better_both_engines) & (pe.worse_than_random == pe.worse_both_engines)
    pe.insert(3, "metric_name", pe.metric.map(PRETTY_METRIC).fillna(pe.metric))
    emit("D3_11_selection_by_ocr_engine.csv", pe, "D3 semantic errors", "Selection with one OCR engine at a time (exploratory)",
         "The selection analysis of D3_08_selection_pools.csv on the 290 test images repeated with the CER of EasyOCR alone and of PP-OCR alone instead of their mean, "
         "and whether the verdict better than, worse than or indistinguishable from random selection stays the same.", "recomputed from D3_05_ocr_readouts.csv and D3_07_sr_metric_values.csv",
         dict(engine="OCR engine whose CER is used", sel_cer="selection CER with this engine", random_cer="random CER with this engine", diff_vs_random="paired difference selected minus random",
              diff_lo="lower bound", diff_hi="upper bound", oracle_cer="oracle CER with this engine", better_than_random="interval below 0", worse_than_random="interval above 0",
              diff_vs_random_both_engines="the difference of the article, CER averaged over both engines", better_both_engines="better than random with both engines averaged",
              worse_both_engines="worse than random with both engines averaged", same_verdict_as_both_engines="True if the verdict is the same as with the averaged CER"), exploratory=True)


# ================================================================================================================ H5. candidate scores
CANDIDATES = {"S0_ntire": "S0, NTIRE-25 sum of the six terms", "S1_N": "S1, naturalness block N alone", "S2_geo6": "S2, geometric mean of the six NTIRE terms",
              "S3_arith": "S3, arithmetic mean of the blocks F, N and T", "S4_harm": "S4, harmonic mean of F, N and T, the pre-specified trust-gated score",
              "S5_min": "S5, minimum of F, N and T", "S4_noT": "S4 without the trust block T", "S4_noF": "S4 without the fidelity block F",
              "S4_noN": "S4 without the naturalness block N", "S4_dino": "S4 with the DINO-dense similarity as trust block",
              "S4_rho": "S4 with F down-weighted when the reference looks less natural than the output", "S4_clip": "S4 with the CLIP similarity as trust block",
              "N_blk": "naturalness block N", "F_blk": "fidelity block F", "T_blk": "trust block T, the judge", "T_clip_blk": "CLIP similarity as trust block",
              "RANDOM": "random selection, expected CER", "ORACLE": "oracle selection, the lowest CER of the pool"}
C8_ROWS = ["S4_clip", "T_clip_blk", "clip_sim_hr"]


def part_h5():
    print("H5. candidate scores", flush=True)
    ch = rd("composite_human.csv").assign(B=500, seed=0, source="results/composite_human.csv")
    c8 = rd("robustness/c8_trust_clip_human.csv")
    c8 = c8[c8.metric.isin(C8_ROWS)].assign(B=5000, seed=0, source="results/robustness/c8_trust_clip_human.csv")
    h = pd.concat([ch, c8[list(ch.columns)]], ignore_index=True)
    h.insert(3, "candidate", h.metric.map(CANDIDATES).fillna(h.metric.map(PRETTY_METRIC)).fillna(h.metric))
    emit("H5_01_candidates_human.csv", h, "H5 candidate scores", "Candidate scores on the human-rated data",
         "Agreement with human opinion of the candidate scores S0 to S5, their ablations and their blocks on SRIQA-Bench and PIPAL with 95 percent cluster-bootstrap "
         "intervals. The rows of results/composite_human.csv were computed with 500 resamples and the rows with the CLIP similarity as trust block with 5,000. "
         "The judge was not run on PIPAL, and the anchors and the trust block were fixed on the development contents.",
         "results/composite_human.csv, results/robustness/c8_trust_clip_human.csv",
         dict(candidate="description of the candidate score", srcc="Spearman rank correlation with the opinion scores", krcc="Kendall rank correlation",
              plcc_4pl="Pearson correlation after the four-parameter logistic mapping", plcc_raw="Pearson correlation without mapping", srcc_lo="lower bound of the SRCC",
              srcc_hi="upper bound of the SRCC", within_srcc="mean within-content SRCC", within_lo="lower bound", within_hi="upper bound", pair_acc="pairwise accuracy",
              pair_lo="lower bound", pair_hi="upper bound"))
    ct = rd("composite_textprobe.csv").assign(B=2000, seed=0, source="results/composite_textprobe.csv")
    t8 = rd("robustness/c8_trust_clip_textprobe.csv")
    t8 = t8[t8.metric.isin(C8_ROWS)].assign(B=5000, seed=0, source="results/robustness/c8_trust_clip_textprobe.csv")
    t = pd.concat([ct, t8[list(ct.columns)]], ignore_index=True)
    t.insert(1, "candidate", t.metric.map(CANDIDATES).fillna(t.metric.map(PRETTY_METRIC)).fillna(t.metric))
    emit("H5_02_candidates_textprobe.csv", t, "H5 candidate scores", "Candidate scores on the text probe",
         "Selection CER among all 17 models and among the generative models, mean within-image correlation with the negative CER and pairwise accuracy of the "
         "candidate scores on the development and test images of the probe, with bootstrap intervals over images.",
         "results/composite_textprobe.csv, results/robustness/c8_trust_clip_textprobe.csv",
         dict(candidate="description of the candidate score", sel_cer="mean CER of the output selected among the 17 models",
              sel_cer_gen="mean CER of the output selected among the nine generative models", rho_within="mean within-image Spearman correlation with the negative CER",
              rho_lo="lower bound", rho_hi="upper bound", pair_acc="pairwise accuracy on pairs of a correct and a wrong output", pair_lo="lower bound", pair_hi="upper bound",
              n_pairs="number of pairs of a correct and a wrong output", sel_lo="lower bound of sel_cer", sel_hi="upper bound of sel_cer", selg_lo="lower bound of sel_cer_gen",
              selg_hi="upper bound of sel_cer_gen"))
    pp = rd("profile_policies.csv").assign(B=1000)
    emit("H5_03_profile_policies.csv", pp, "H5 candidate scores", "Quality and trust selection policies",
         "Selection CER and quality regret on the test images of the probe for the scalar mix of the quality axis Q, the naturalness block, with a trust axis and for "
         "constrained selection, which takes the best Q among the outputs whose trust reaches a threshold. The trust axis is the judge, the CLIP similarity or the "
         "DINO-dense similarity.", "results/profile_policies.csv",
         dict(trust="trust axis", policy="scalar_arith = arithmetic mix with weight param on trust, scalar_harm = harmonic mix with weight param, profile_gate = best Q among "
                                         "the outputs with trust of at least param", param="weight of the trust axis or threshold of the trust axis",
              cer="selection CER", cer_lo="lower bound", cer_hi="upper bound", q_regret="share of the achievable range of Q that is lost",
              frac_fallback="share of images in which no output reaches the threshold and the best Q is taken"))
    an = rd("composite_anchors.csv").rename(columns={"Unnamed: 0": "block", "lo": "anchor_lo", "hi": "anchor_hi"})
    emit("H5_04_anchors.csv", an, "H5 candidate scores", "Anchors of the blocks",
         "The 5th and 95th percentile of the pooled development rows that map each raw block to the interval from 0 to 1, frozen before the test split was evaluated.",
         "results/composite_anchors.csv",
         dict(block="raw block or term", anchor_lo="value mapped to 0, the 5th percentile", anchor_hi="value mapped to 1, the 95th percentile"))


# ================================================================================================================ R. robustness and validation
def published_psnr() -> dict:
    src = (CODE / "sr_cnn_report_tables.py").read_text()
    return ast.literal_eval(re.search(r"PUBLISHED = (\{.*?\n\})", src, flags=re.S).group(1))


def part_robust():
    print("R. robustness and validation", flush=True)
    emit("R_01_bootstrap_count.csv", rd("robustness/c1_summary.csv").assign(B_recomputed=5000), "R robustness",
         "Recomputation of the intervals with 5,000 resamples",
         "How far the interval bounds of D1 to D3 move when they are recomputed with 5,000 resamples instead of the published number, and how many decisions change. "
         "A decision is whether an interval excludes 0 or 0.5.", "results/robustness/c1_summary.csv",
         dict(part="diagnostic", scope="dataset or family of rows, ALL for the total", n_intervals="interval bounds compared", max_abs_bound_change="largest change of a bound",
              mean_abs_bound_change="mean change of a bound", decisions_checked="decisions compared", decisions_changed="decisions that change",
              B_recomputed="resamples of the recomputation"))
    c3 = rd("robustness/c3_threshold_summary.csv")
    d3 = {}
    for c in c3.columns:
        if c.startswith("tau_"):
            d3[c] = "Kendall tau between the orderings of the metrics by pairwise accuracy at the two thresholds named"
        elif c.startswith("n_pixel_below"):
            d3[c] = "number of pixel-fidelity metrics with a pairwise accuracy below 0.5 at the threshold named"
        elif c.startswith("pixel_below"):
            d3[c] = "pixel-fidelity metrics with a pairwise accuracy below 0.5 at the threshold named, with the accuracy"
        elif c.startswith("best_metric"):
            d3[c] = "metric with the highest pairwise accuracy at the threshold named"
    d3["n_metrics"] = "number of metrics"
    emit("R_02_threshold_summary.csv", c3, "R robustness", "Threshold of the pairwise accuracy",
         "Agreement of the orderings of the metrics by pairwise accuracy when the minimum gap of opinion scores is none, 0.25, 0.5 or 1 standard deviation, and the "
         "pixel-fidelity metrics below 0.5. The per-metric values are in D1_05_pairwise_accuracy_thresholds.csv.", "results/robustness/c3_threshold_summary.csv", d3)
    emit("R_03_jpeg_matching.csv", rd("robustness/c4_jpeg_ssi.csv"), "R robustness", "Matching of the JPEG corruption",
         "The semantic sensitivity index when the JPEG comparisons are limited to matches within 10, 5 or 2 percent of the MSE of the edit or left out, against "
         "the published index, which uses the 10 percent limit.", "results/robustness/c4_jpeg_ssi.csv",
         {"scenario": "published_jpeg10, jpeg5, jpeg2 or no_jpeg", "n_comparisons": "comparisons of the edit with a corruption", "SSI": "semantic sensitivity index",
          "SSI_lo": "lower bound", "SSI_hi": "upper bound", "SSI_published": "index of the article", "delta_vs_published": "SSI minus SSI_published",
          "excludes_0.5": "True if the interval excludes 0.5"})
    emit("R_04_jpeg_matching_summary.csv", rd("robustness/c4_jpeg_summary.csv"), "R robustness", "Matching of the JPEG corruption, summary",
         "The largest change of any index for each JPEG scenario, the number of indices that change their side of 0.5 and the agreement of the orderings.",
         "results/robustness/c4_jpeg_summary.csv",
         dict(scenario="scenario", n_pairs_jpeg_used="edit pairs whose JPEG version is used", n_metrics="metrics", max_abs_SSI_change="largest change of an index",
              mean_abs_SSI_change="mean change of an index", metric_of_max_change="metric with the largest change", n_side_of_05_changed="indices that change their side of 0.5",
              n_excl05_status_changed="intervals that change whether they exclude 0.5", kendall_tau_ordering_vs_published="Kendall tau between the orderings of the metrics"))
    emit("R_05_probe_backgrounds_ssi.csv", rd("robustness/c6_background_ssi.csv"), "R robustness", "Sensitivity index by probe background",
         "The semantic sensitivity index on all edit pairs and separately on the probe images with a synthetic and with a natural background.",
         "results/robustness/c6_background_ssi.csv",
         {"background": "all, synthetic_background or natural_background", "n_comparisons": "comparisons", "SSI": "semantic sensitivity index", "SSI_lo": "lower bound",
          "SSI_hi": "upper bound", "excludes_0.5": "True if the interval excludes 0.5"})
    c6 = rd("robustness/c6_background_selection.csv")
    c6["worse_than_random"] = c6.diff_lo > 0
    c6["better_than_random"] = c6.diff_hi < 0
    emit("R_06_probe_backgrounds_selection.csv", c6, "R robustness", "Selection by probe background",
         "Selection among all 17 models on the probe images with a synthetic and with a natural background, as paired differences from random selection.",
         "results/robustness/c6_background_selection.csv",
         dict(background="all, synthetic_background or natural_background", sel_cer="selection CER", random_cer="expected CER of random selection",
              diff_vs_random="sel_cer minus random_cer, paired over images", diff_lo="lower bound", diff_hi="upper bound", oracle_cer="lowest CER of the pool",
              rho_within="mean within-image Spearman correlation with the negative CER", rho_lo="lower bound", rho_hi="upper bound", pair_acc="pairwise accuracy",
              pair_lo="lower bound", pair_hi="upper bound", n_pairs="pairs of a correct and a wrong output", diff_excludes_0="True if the interval of the difference excludes 0",
              worse_than_random="True if the interval of the difference lies above 0", better_than_random="True if it lies below 0"))
    emit("R_07_recomputation_checks.csv", rd("robustness/validation_checks.csv"), "R robustness", "Recomputation checks of the revision scripts",
         "Each analysis script of the revision first recomputes a published quantity with the same code and stops unless it agrees with the stored value.",
         "results/robustness/validation_checks.csv",
         dict(script="analysis script of the code release", check="quantity recomputed", max_abs_difference="largest absolute difference", tolerance="tolerance",
              passed="True if within the tolerance"))
    pub = published_psnr()
    std = ["Set5", "Set14", "BSD100", "Urban100"]
    d = pd.concat([rd(f).assign(source="results/" + f) for f in ("sr_cnn_diag_standard_set5_set14.csv", "sr_cnn_diag_standard_bsd100_urban100.csv")], ignore_index=True)
    d["psnr_published"] = [pub[m][std.index(s)][0] if m in pub and s in std else np.nan for m, s in zip(d.model, d.dataset)]
    d["ssim_published"] = [pub[m][std.index(s)][1] if m in pub and s in std else np.nan for m, s in zip(d.model, d.dataset)]
    d["psnr_minus_published"] = np.where(d.lr_source == "matlab_official", d.psnr_y - d.psnr_published, np.nan)
    d["in_published_comparison"] = (d.lr_source == "matlab_official") & d.model.isin([m for m in pub if m != "bicubic"])
    emit("R_08_published_psnr_reproduction.csv", d, "R robustness", "Reproduction of published PSNR values",
         "Y-channel PSNR and SSIM of the SR systems on the full images of Set5, Set14, BSD100 and Urban100 with the official MATLAB LR images and, for Set5 and Set14, "
         "with the LR images of this study, against the values published by the authors of the five bicubic-trained regression networks. The bicubic rows of the "
         "audit use the PyTorch kernel with a = -0.75, which is why they lie above the published bicubic values.",
         "results/sr_cnn_diag_standard_set5_set14.csv, results/sr_cnn_diag_standard_bsd100_urban100.csv, code/sr_cnn_report_tables.py (published values)",
         dict(dataset="benchmark", lr_source="matlab_official = official MATLAB bicubic LR images, torch_make_lr = LR images of this study",
              n="number of images", psnr_y="Y-channel PSNR in dB, border cropped by the scale", ssim_y="Y-channel SSIM", psnr_published="PSNR published by the authors of the model",
              ssim_published="SSIM published by the authors of the model", psnr_minus_published="psnr_y minus psnr_published, for the MATLAB LR images",
              in_published_comparison="True for the rows of the comparison of the article, the five regression networks with the MATLAB LR images"))


# ================================================================================================================ datasets
def part_datasets():
    print("M. datasets", flush=True)
    items = TABLES["D1_04_item_metric_values.csv"]
    core = TABLES["H1_01_benchmark_per_image.csv"]
    hs = TABLES["D1_07_human_score_summary.csv"]
    pr = TABLES["D3_01_probe_items.csv"]
    rows = []
    for ds, n in {"set5": 5, "set14": 14, "bsd100": 100, "urban100": 100, "div2k_val": 100}.items():
        k = int(core[core.dataset == ds].image_id.nunique())
        rows.append(dict(dataset=ds, role="benchmark of H1, D2 and D4", n_images_total=n, n_items_used=int((core.dataset == ds).sum()), n_contents_used=k,
                         n_dev_contents=np.nan, n_test_contents=np.nan, reference="HR image, cropped to a multiple of 4", ground_truth="none, metric scores only",
                         in_this_package="per-image metric values, no images"))
    rows.append(dict(dataset="textprobe", role="controlled probe of D3", n_images_total=len(pr), n_items_used=len(pr) * 17, n_contents_used=len(pr),
                     n_dev_contents=int((pr.split == "dev").sum()), n_test_contents=int((pr.split == "test").sum()), reference="rendered ground truth",
                     ground_truth="OCR character error rate against the rendered string",
                     in_this_package="strings, metadata, metric values and OCR read-outs; the images are regenerated by the code release"))
    for ds in D1_DATASETS:
        it = items[items.dataset == ds]
        tot = hs[(hs.dataset == ds) & (hs.split == "all") & (hs.group == "ALL_SR")].iloc[0]
        rows.append(dict(dataset=ds, role="human-rated data of D1", n_images_total=int(tot.n_images), n_items_used=len(it), n_contents_used=int(it.content_id.nunique()),
                         n_dev_contents=int(it[it.split == "dev"].content_id.nunique()), n_test_contents=int(it[it.split == "test"].content_id.nunique()),
                         reference={"sriqa_bench": "ground truth of the content", "pipal": "reference image of the content", "disrqad": "none", "ma2017": "none"}[ds],
                         ground_truth=str(tot.mos_scale), in_this_package="per-item metric values with content and split, no images and no opinion scores"))
    rq = hs[(hs.dataset == "rqi") & (hs.split == "all") & (hs.group == "ALL_SR")].iloc[0]
    rows.append(dict(dataset="rqi", role="human evidence on the ground truth of D2", n_images_total=int(rq.n_images), n_items_used=np.nan, n_contents_used=int(rq.n_contents),
                     n_dev_contents=np.nan, n_test_contents=np.nan, reference="ground truth, rated as one of the candidates", ground_truth=str(rq.mos_scale),
                     in_this_package="share of contents in which the ground truth is not best-rated"))
    emit("M_03_datasets.csv", pd.DataFrame(rows), "design", "Datasets",
         "Every dataset of the audit with its role, its size, the items and contents that enter the analyses, the split and what this package holds of it.",
         "results/bench_master.csv, results/human_data_summary.csv, D1_04_item_metric_values.csv, D3_01_probe_items.csv",
         dict(role="analyses that use the dataset", n_images_total="SR images of the dataset, or HR images for a benchmark, or images of the probe",
              n_items_used="items that enter the analyses, an item being one image scored by the metrics", n_contents_used="contents (scenes or HR images) that enter the analyses",
              n_dev_contents="contents of the development split", n_test_contents="contents of the test split", reference="reference available to the FR metrics",
              ground_truth="what serves as ground truth", in_this_package="what this package holds of the dataset"))


# ================================================================================================================ synthesis: claim ledger
TRACE: list[str] = []
C5 = "results/robustness/c5_matched_selection.csv"
HA = "results/human_alignment.csv"
D1F, D2F, D3F, H1F = "D1_01_agreement.csv", "D2_04_reversal_rates.csv", "D3_08_selection_pools.csv", "H1_03_rank_correlations.csv"
PIX = ["psnr_y", "ssim_y", "ms_ssim", "fsim"]
NR10 = ["niqe", "brisque", "musiq", "maniqa", "clipiqa", "clipiqa_plus", "topiq_nr", "liqe", "arniqa", "qualiclip"]
C2FAM = "highest SRCC against every other metric of the dataset, Holm over the family"


def _sel(file: str, **flt) -> pd.DataFrame:
    df = TABLES[file]
    m = pd.Series(True, index=df.index)
    for k, x in flt.items():
        if k.endswith("__ne"):
            m &= df[k[:-4]] != x
        elif isinstance(x, (list, tuple, set)):
            m &= df[k].isin(list(x))
        else:
            m &= df[k] == x
    return df[m]


def _note(file, col, flt, how=""):
    f = ", ".join(f"{k.replace('__ne', ' !')}={'|'.join(map(str, x)) if isinstance(x, (list, tuple, set)) else x}" for k, x in flt.items())
    TRACE.append(f"{file} [{f}] {how}{col}".replace(" []", ""))


def V(file, col, **flt) -> float:
    q = _sel(file, **flt)
    assert len(q) == 1, (file, col, flt, len(q))
    _note(file, col, flt)
    return float(q[col].iloc[0])


def VMIN(file, col, **flt) -> float:
    q = _sel(file, **flt)
    assert len(q) >= 1, (file, col, flt)
    _note(file, col, flt, "min of ")
    return float(q[col].min())


def VMAX(file, col, **flt) -> float:
    q = _sel(file, **flt)
    assert len(q) >= 1, (file, col, flt)
    _note(file, col, flt, "max of ")
    return float(q[col].max())


def VMEAN(file, col, **flt) -> float:
    q = _sel(file, **flt)
    assert len(q) >= 1, (file, col, flt)
    _note(file, col, flt, "mean of ")
    return float(q[col].mean())


def VCOUNT(file, **flt) -> float:
    q = _sel(file, **flt)
    _note(file, "rows", flt, "number of ")
    return float(len(q))


def VTRUE(file, col, **flt) -> float:
    q = _sel(file, **flt)
    _note(file, col, flt, "rows with True in ")
    return float((q[col] == True).sum())  # noqa: E712


def VSET(file, col, key, **flt) -> str:
    q = _sel(file, **flt)
    _note(file, col, flt, f"{key} of the rows with True in ")
    return ";".join(sorted(map(str, q[q[col] == True][key])))  # noqa: E712


def VALL(file, col, **flt) -> bool:
    q = _sel(file, **flt)
    assert len(q) >= 1, (file, col, flt)
    _note(file, col, flt, "all rows True in ")
    return bool((q[col] == True).all())  # noqa: E712


def VDERIVED(text: str, value):
    TRACE.append(text)
    return value


WORDS = {0: "no", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}
ORDINALS = {1: "first", 2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth", 7: "seventh", 8: "eighth", 9: "ninth", 10: "tenth"}


def fmt(x, f: str) -> str:
    """Rounding of the article.  d = decimals, pN = percent with N decimals, aN = absolute value, i = integer, w = number word, o = ordinal."""
    if f == "bool":
        return str(bool(x))
    if f == "set":
        return str(x)
    if f == "w":
        return WORDS[int(round(x))]
    if f == "o":
        return ORDINALS[int(round(x))]
    if f == "i":
        return f"{int(round(x)):,}"
    if f[0] == "p":
        return f"{100 * x:.{int(f[1:])}f}"
    if f[0] == "a":
        return f"{abs(x):.{int(f[1:])}f}"
    return f"{x:.{int(f)}f}"


def sr(ds, m, col="srcc", sp="all"):
    return V(D1F, col, dataset=ds, split=sp, metric=m, source="results/afine/d1_human.csv" if m.startswith("afine") else HA)


def fl(m, flaw, kind="flaw_rate", col="rate"):
    return V(D2F, col, metric=m, flaw=flaw, kind=kind)


def floor(m, col="rate"):
    return V(D2F, col, metric=m, kind="seed_noise_floor_flaw_models")


def sel(pool, m, col="sel_cer", sp="test"):
    return V(D3F, col, split=sp, pool=pool, metric=m, source=C5)


def ssi(m, variant="pooled", col="SSI"):
    return V("D3_04_sensitivity_index.csv", col, subset="keep_easy", metric=m, variant=variant, source="results/textprobe_edit_metric_response.csv")


def h1(m, col="tau_vs_psnr"):
    return V(H1F, col, metric=m) if m.startswith("afine") else V(H1F, col, metric=m, metric_class__ne="A-FINE")


PLANNED = PLANNED_FAMILY


def paired(ds, a_, b_, col="diff", sp="all", fam=None):
    """A paired test of D1_02; a comparison that is both planned and part of a best-against-all family is taken from the planned family unless fam is given."""
    f = dict(dataset=ds, split=sp, a=a_, b=b_)
    if fam is None:
        fams = set(_sel("D1_02_paired_tests.csv", **f).test_family)
        fam = PLANNED if PLANNED in fams else (fams.pop() if len(fams) == 1 else None)
    f["test_family"] = fam
    return V("D1_02_paired_tests.csv", col, **f)


def seed_tau_min() -> float:
    b = TABLES["H1_01_benchmark_per_image.csv"]
    s = TABLES["H1_04_seed_stability_per_image.csv"]
    taus = []
    for m in ["psnr_y", "lpips_alex", "dists", "musiq", "maniqa", "clipiqa", "niqe"]:
        base = b.groupby("model")[m].mean()
        alt = base.copy()
        g = s.groupby("model")[m + "_seed2"].mean()
        alt.loc[g.index] = g
        taus.append(stats.kendalltau(base, alt.reindex(base.index)).statistic)
    TRACE.append("H1_01_benchmark_per_image.csv and H1_04_seed_stability_per_image.csv: model means over the 139 core images, with the seed-2 means of the "
                 "five diffusion models in place of their seed-1 means, Kendall tau with the seed-1 ranking for PSNR, LPIPS, DISTS, MUSIQ, MANIQA, CLIP-IQA and NIQE, "
                 "minimum over the seven")
    return float(min(taus))


def claims() -> list[tuple]:
    """(location label, statement, printed value, function, format).  The printed value is copied from the article, the function recomputes it."""
    S1, P, DQ, MA = "sriqa_bench", "pipal", "disrqad", "ma2017"
    G4, G9, M10, A17 = "matched_gen4", "generative_all", "matched10", "all17"
    T4, F4, R10, O = "D4_01_ntire_terms.csv", "D4_03_fragility_results.csv", "D3_10_paired_selection_differences.csv", "D3_06_ocr_error_summary.csv"
    C2, H5H, PP, J = "H5_02_candidates_textprobe.csv", "H5_01_candidates_human.csv", "H5_03_profile_policies.csv", "D3_12_judge_edit_summary.csv"
    EP, HC = "D3_02_edit_pairs.csv", "results/composite_human.csv"
    four = ["niqe", "brisque", "arniqa", "qualiclip"]
    c = []
    a = c.append
    # ------------------------------------------------------------------------------------------------ abstract
    ab = "abstract"
    a((ab, "SRIQA-Bench, pairwise accuracy of PSNR, the lowest of the pixel-fidelity metrics, in percent", "17", lambda: VMIN(D1F, "pair_acc", dataset=S1, split="all", metric=PIX, source=HA), "p0"))
    a((ab, "SRIQA-Bench, pairwise accuracy of FSIM, the highest of the pixel-fidelity metrics, in percent", "27", lambda: VMAX(D1F, "pair_acc", dataset=S1, split="all", metric=PIX, source=HA), "p0"))
    a((ab, "SRIQA-Bench, highest SRCC of the NR and VLM metrics", "0.63", lambda: VMAX(D1F, "srcc", dataset=S1, split="all", metric=NR + VLM, source=HA), "2"))
    a((ab, "SRIQA-Bench, the paired test separates Q-Align from the highest NR metric", "False", lambda: paired(S1, "clipiqa_plus", "qalign", "distinguishable_from_best_holm05", fam=C2FAM), "bool"))
    a((ab, "PIPAL, highest SRCC of the FR metrics whose weights were not fitted on PIPAL", "0.73", lambda: VMAX(D1F, "srcc", dataset=P, split="all", metric=FR, leak=False, source=HA), "2"))
    a((ab, "mixture flaw, reversal rate of DISTS in percent", "45", lambda: fl("dists", "mix"), "p0"))
    a((ab, "mixture flaw, reversal rate of LPIPS in percent", "55", lambda: fl("lpips_alex", "mix"), "p0"))
    a((ab, "noise floor, lowest of PSNR, SSIM, LPIPS and DISTS, in percent", "6", lambda: VMIN(D2F, "rate", kind="seed_noise_floor_flaw_models", metric=["psnr_y", "ssim_y", "lpips_alex", "dists"]), "p0"))
    a((ab, "noise floor, highest of PSNR, SSIM, LPIPS and DISTS, in percent", "12", lambda: VMAX(D2F, "rate", kind="seed_noise_floor_flaw_models", metric=["psnr_y", "ssim_y", "lpips_alex", "dists"]), "p0"))
    a((ab, "mixture flaw, lowest reversal rate of PSNR, SSIM and A-FINE, in percent", "5", lambda: VMIN(D2F, "rate", kind="flaw_rate", flaw="mix", metric=["psnr_y", "ssim_y", "afine_all"]), "p0"))
    a((ab, "mixture flaw, highest reversal rate of PSNR, SSIM and A-FINE, in percent", "6", lambda: VMAX(D2F, "rate", kind="flaw_rate", flaw="mix", metric=["psnr_y", "ssim_y", "afine_all"]), "p0"))
    for m in four:
        a((ab, f"nine generative models, selection with {PRETTY_METRIC[m]} gives more character errors than random choice", "True", lambda m=m: sel(G9, m, "worse_than_random"), "bool"))
    for m in ("clip_sim_hr", "judge_p_same"):
        a((ab, f"nine generative models, {PRETTY_METRIC[m]} selects better than random choice", "True", lambda m=m: sel(G9, m, "better_than_random"), "bool"))
    a((ab, "NTIRE-25 winner changes, concentration 30, in percent of the weight draws", "17", lambda: V(F4, "value", analysis="prior_and_bootstrap", setting="dirichlet_alpha=30", quantity="p_winner_changes"), "p0"))
    a((ab, "NTIRE-25 winner changes, flat prior, in percent of the weight draws", "42", lambda: V(F4, "value", analysis="prior_and_bootstrap", setting="dirichlet_alpha=1", quantity="p_winner_changes"), "p0"))
    a((ab, "the trust-gated score S4 has a lower SRCC than S0 on the SRIQA-Bench test split", "True",
       lambda: V(H5H, "srcc", dataset=S1, split="test", metric="S4_harm") < V(H5H, "srcc", dataset=S1, split="test", metric="S0_ntire"), "bool"))
    a((ab, "metrics audited besides A-FINE", "29", lambda: VTRUE("M_02_metrics.csv", "counted_in_29"), "i"))
    a((ab, "SR models", "17", lambda: VCOUNT("M_01_models.csv"), "i"))
    a((ab, "benchmarks", "5", lambda: VDERIVED("H1_01_benchmark_per_image.csv [all rows] number of datasets", float(_sel("H1_01_benchmark_per_image.csv").dataset.nunique())), "i"))
    a((ab, "human-rated datasets of the agreement analysis", "4", lambda: VDERIVED("D1_04_item_metric_values.csv [all rows] number of datasets", float(_sel("D1_04_item_metric_values.csv").dataset.nunique())), "i"))
    # ------------------------------------------------------------------------------------------------ 3 methodology
    a(("sec:models", "largest deviation from the published Y-PSNR of the five regression networks, in dB", "0.057",
       lambda: VDERIVED("R_08_published_psnr_reproduction.csv [in_published_comparison=True] max of |psnr_minus_published|",
                        float(_sel("R_08_published_psnr_reproduction.csv", in_published_comparison=True).psnr_minus_published.abs().max())), "3"))
    MO, BM = "M_01_models.csv", "H1_01_benchmark_per_image.csv"
    a(("sec:models", "SR systems", "17", lambda: VCOUNT(MO), "i"))
    a(("sec:models", "families, interpolation included", "four", lambda: VDERIVED(f"{MO} [all rows] number of families", float(_sel(MO).family.nunique())), "w"))
    for fam, v in (("regression", "7"), ("gan", "4"), ("diffusion", "5")):
        a(("sec:models", f"models of the family {fam}", v, lambda fam=fam: VCOUNT(MO, family=fam), "i"))
    a(("sec:models", "diffusion models also run with a second seed", "five", lambda: VTRUE(MO, "second_seed"), "w"))
    a(("sec:models", "models trained for blind or real-world degradations, called mismatched", "Seven", lambda: VCOUNT(MO, degradation="mismatched"), "W"))
    a(("sec:models", "learned models trained for the bicubic degradation, called matched", "nine", lambda: VCOUNT(MO, degradation="matched"), "w"))
    a(("sec:models", "HR images of the five benchmarks", "319",
       lambda: VDERIVED("M_03_datasets.csv [role starts with benchmark] sum of n_images_total",
                        float(_sel("M_03_datasets.csv").query("role.str.startswith('benchmark')", engine="python").n_images_total.sum())), "i"))
    a(("sec:models", "core images", "139", lambda: VDERIVED(f"{BM} [all rows] number of distinct dataset and image_id", float(_sel(BM).groupby(["dataset", "image_id"]).ngroups)), "i"))
    a(("sec:models", "core images of each of BSD100, Urban100 and DIV2K", "40",
       lambda: VDERIVED(f"{BM} [dataset=bsd100|urban100|div2k_val] images per dataset, the same for all three",
                        (lambda n: float(n.iloc[0]) if n.nunique() == 1 else float("nan"))(_sel(BM, dataset=["bsd100", "urban100", "div2k_val"]).groupby("dataset").image_id.nunique())), "i"))
    a(("sec:models", "core images with NRQM and PI", "49", lambda: VDERIVED(f"{BM} [in_lite_subset=True] number of distinct dataset and image_id",
                                                                                float(_sel(BM, in_lite_subset=True).groupby(["dataset", "image_id"]).ngroups)), "i"))
    a(("sec:models", "models with NRQM and PI", "16", lambda: VDERIVED(f"{BM} [in_lite_subset=True] number of models", float(_sel(BM, in_lite_subset=True).model.nunique())), "i"))
    rel = lambda v: np.abs(TABLES[EP][f"relerr_{v}"].astype(float))  # noqa: E731
    a(("sec:probes", "median relative MSE error of the blur, noise and shift matches, in percent", "0.13",
       lambda: VDERIVED(f"{EP} [all rows] median of |relerr_blur|, |relerr_noise| and |relerr_shift|", float(np.median(np.concatenate([rel(v) for v in ("blur", "noise", "shift")])))), "p2"))
    a(("sec:probes", "largest relative MSE error of the blur, noise and shift matches, in percent", "0.30",
       lambda: VDERIVED(f"{EP} [all rows] max of |relerr_blur|, |relerr_noise| and |relerr_shift|", float(np.max(np.concatenate([rel(v) for v in ("blur", "noise", "shift")])))), "p2"))
    a(("sec:probes", "median relative MSE error of the JPEG matches, in percent", "1.5", lambda: VDERIVED(f"{EP} [all rows] median of |relerr_jpeg|", float(rel("jpeg").median())), "p1"))
    a(("sec:probes", "share of JPEG matches within 10 percent, in percent", "88", lambda: VDERIVED(f"{EP} [all rows] share of |relerr_jpeg| <= 0.10", float((rel("jpeg") <= 0.10).mean())), "p0"))
    for rule, n in (("twin", "266"), ("glyph", "321"), ("span", "13")):
        a(("sec:probes", f"edit pairs made by the rule {rule}", n, lambda rule=rule: VCOUNT(EP, edit_rule=rule), "i"))
    a(("sec:probes", "probe images of the random and confusable-string categories", "224", lambda: VCOUNT("D3_01_probe_items.csv", category=["random", "confstr"]), "i"))
    a(("sec:probes", "usable edit pairs", "599", lambda: VTRUE("D3_01_probe_items.csv", "edit_pair_usable"), "i"))
    a(("sec:probes", "edit pairs of the primary sensitivity index", "530", lambda: VTRUE("D3_01_probe_items.csv", "in_primary_ssi"), "i"))
    a(("sec:probes", "probe images whose ground truth both engines read exactly", "566", lambda: VTRUE("D3_01_probe_items.csv", "in_selection_analysis"), "i"))
    a(("sec:probes", "of these on the development split", "276", lambda: VTRUE("D3_01_probe_items.csv", "in_selection_analysis", split="dev"), "i"))
    a(("sec:probes", "of these on the test split", "290", lambda: VTRUE("D3_01_probe_items.csv", "in_selection_analysis", split="test"), "i"))
    a(("sec:probes", "pairs of a correct and a wrong output of the same test image", "3,502", lambda: V("D3_09_detection_summary.csv", "n_pairs", split="test", metric="psnr_y"), "i"))
    PI_ = "D3_01_probe_items.csv"
    a(("sec:probes", "probe images", "600", lambda: VCOUNT(PI_), "i"))
    a(("sec:probes", "fewest characters of a string", "4", lambda: VMIN(PI_, "n_chars"), "i"))
    a(("sec:probes", "most characters of a string", "8", lambda: VMAX(PI_, "n_chars"), "i"))
    a(("sec:probes", "font faces", "22", lambda: VDERIVED(f"{PI_} [all rows] number of distinct font", float(_sel(PI_).font.nunique())), "i"))
    a(("sec:probes", "images on a sign plate over a crop of BSD100 or Urban100", "208", lambda: VCOUNT(PI_, bg_type=["natural_plate", "natural_translucent"]), "i"))
    a(("sec:probes", "distinct strings", "412", lambda: VDERIVED(f"{PI_} [all rows] number of distinct text", float(_sel(PI_).text.nunique())), "i"))
    a(("sec:probes", "smallest letter height in the LR image, in px", "4.0", lambda: VMIN(PI_, "letter_h_lr"), "1"))
    a(("sec:probes", "largest letter height in the LR image, in px", "7.5", lambda: VMAX(PI_, "letter_h_lr"), "1"))
    for sp_, v in (("dev", "294"), ("test", "306")):
        a(("sec:probes", f"probe images of the {sp_} split", v, lambda sp_=sp_: VCOUNT(PI_, split=sp_), "i"))
    # ------------------------------------------------------------------------------------------------ 4.1 human agreement
    L = "sec:res-human"
    for g, v in (("diffusion", "63.9"), ("gan", "39.1"), ("psnr_oriented", "15.2")):
        a((L, f"SRIQA-Bench, mean opinion score of the {g} outputs", v, lambda g=g: V("D1_07_human_score_summary.csv", "mos_mean", dataset=S1, split="all", group=g), "1"))
    for g, v in (("diffusion", "2.57"), ("gan", "1.76"), ("other", "1.84")):
        a((L, f"DISRQAD, mean opinion score of the {g} outputs", v, lambda g=g: V("D1_07_human_score_summary.csv", "mos_mean", dataset=DQ, split="all", group=g), "2"))
    for g, v in (("psnr_oriented", "1482"), ("other", "1462"), ("gan", "1441")):
        a((L, f"PIPAL, mean Elo score of the {g} outputs", v, lambda g=g: V("D1_07_human_score_summary.csv", "mos_mean", dataset=P, split="all", group=g), "0"))
    for ds, v in ((S1, "False"), (DQ, "True"), (P, "False"), (MA, "False")):
        a((L, f"{ds}, the Holm-adjusted paired test separates the highest SRCC from every other metric", v,
           lambda ds=ds: VALL("D1_02_paired_tests.csv", "distinguishable_from_best_holm05", dataset=ds, test_family=C2FAM), "bool"))
    a((L, "SRIQA-Bench, mean within-content SRCC of PSNR", "-0.68", lambda: sr(S1, "psnr_y", "within_srcc"), "2"))
    a((L, "SRIQA-Bench, mean within-content SRCC of FSIM", "-0.48", lambda: sr(S1, "fsim", "within_srcc"), "2"))
    a((L, "SRIQA-Bench, pairwise accuracy of PSNR", "0.17", lambda: sr(S1, "psnr_y", "pair_acc"), "2"))
    a((L, "SRIQA-Bench, pairwise accuracy of FSIM", "0.27", lambda: sr(S1, "fsim", "pair_acc"), "2"))
    a((L, "SRIQA-Bench, share of clearly separated pairs that FSIM orders wrongly, in percent", "73", lambda: 1 - sr(S1, "fsim", "pair_acc"), "p0"))
    a((L, "SRIQA-Bench, share of clearly separated pairs that PSNR orders wrongly, in percent", "83", lambda: 1 - sr(S1, "psnr_y", "pair_acc"), "p0"))
    for m in ("topiq_nr", "qalign", "qualiclip", "maniqa", "liqe", "clipiqa", "ntire25_img"):
        a((L, f"SRIQA-Bench, the Holm-adjusted paired test separates CLIP-IQA+ from {PRETTY_METRIC[m]}", "False",
           lambda m=m: paired(S1, "clipiqa_plus", m, "distinguishable_from_best_holm05", fam=C2FAM), "bool"))
    a((L, "SRIQA-Bench, NTIRE-25 composite on the test split", "0.663", lambda: sr(S1, "ntire25_img", sp="test"), "3"))
    a((L, "SRIQA-Bench, NTIRE-25 composite minus MANIQA", "0.044", lambda: paired(S1, "ntire25_img", "maniqa"), "3"))
    a((L, "SRIQA-Bench, Holm-adjusted p of that difference", "0.048", lambda: paired(S1, "ntire25_img", "maniqa", "p_holm"), "3"))
    a((L, "SRIQA-Bench, VLM judge on the test split", "-0.194", lambda: sr(S1, "judge_p_same", sp="test"), "3"))
    a((L, "SRIQA-Bench, CLIP-IQA+ minus PieAPP, all contents", "0.204", lambda: paired(S1, "pieapp", "clipiqa_plus"), "a3"))
    a((L, "SRIQA-Bench, CLIP-IQA+ minus PieAPP, test split", "0.185", lambda: paired(S1, "pieapp", "clipiqa_plus", sp="test"), "a3"))
    a((L, "SRIQA-Bench, Q-Align minus MUSIQ", "0.078", lambda: paired(S1, "qalign", "musiq"), "3"))
    a((L, "DISRQAD, SRCC of BRISQUE", "0.293", lambda: sr(DQ, "brisque"), "3"))
    a((L, "PIPAL, the paired test separates TOPIQ-FR from PieAPP", "False", lambda: paired(P, "topiq_fr", "pieapp", "distinguishable_from_best_holm05", fam=C2FAM), "bool"))
    a((L, "PIPAL, SRCC of FSIM", "0.611", lambda: sr(P, "fsim"), "3"))
    for m, v in (("maniqa_pipal", "0.814"), ("topiq_fr_pipal", "0.824")):
        a((L, f"PIPAL, SRCC of the PIPAL-trained {PRETTY_METRIC[m]}", v, lambda m=m: sr(P, m), "3"))
    a((L, "PIPAL, TOPIQ-FR minus MUSIQ", "0.332", lambda: paired(P, "topiq_fr", "musiq"), "3"))
    a((L, "PIPAL, PieAPP minus MUSIQ on the test split", "0.337", lambda: paired(P, "pieapp", "musiq", sp="test"), "3"))
    a((L, "Ma et al., SRCC of BRISQUE", "0.581", lambda: sr(MA, "brisque"), "3"))
    a((L, "Ma et al., the paired test separates QualiCLIP from Q-Align", "False", lambda: paired(MA, "qualiclip", "qalign", "distinguishable_from_best_holm05", fam=C2FAM), "bool"))
    for ds, v in ((S1, "True"), (DQ, "True"), (MA, "True"), (P, "False")):
        a((L, f"{ds}, Q-Align has a higher SRCC than MUSIQ", v, lambda ds=ds: sr(ds, "qalign") > sr(ds, "musiq"), "bool"))
    a((L, "PIPAL, Q-Align below MUSIQ", "0.054", lambda: paired(P, "qalign", "musiq"), "a3"))
    a((L, "PIPAL, gap between the highest FR and the highest NR SRCC of the metrics not fitted on PIPAL", "0.3",
       lambda: VMAX(D1F, "srcc", dataset=P, split="all", metric=FR, leak=False, source=HA) - VMAX(D1F, "srcc", dataset=P, split="all", metric=NR, leak=False, source=HA), "1"))
    a((L, "PIPAL, Holm-adjusted p of that difference", "0.028", lambda: paired(P, "qalign", "musiq", "p_holm"), "3"))
    for ds, v in ((S1, "0.067"), (DQ, "0.035"), (P, "0.038"), (MA, "0.035")):
        a((L, f"{ds}, median half-width of the SRCC intervals", v, lambda ds=ds: V("D1_06_effect_size.csv", "median_ci_halfwidth", dataset=ds), "3"))
    a((L, "SRIQA-Bench, other metrics within 0.05 of an average metric", "3.5", lambda: V("D1_06_effect_size.csv", "mean_n_metrics_within_0_05", dataset=S1), "1"))
    a((L, "SRIQA-Bench, number of metrics compared", "27", lambda: V("D1_06_effect_size.csv", "n_metrics", dataset=S1), "i"))
    a((L, "PIPAL, DISTS minus LPIPS", "0.045", lambda: paired(P, "dists", "lpips_alex"), "3"))
    a((L, "smallest Kendall tau between the orderings of the metrics by pairwise accuracy at two thresholds", "0.85",
       lambda: min(VMIN("R_02_threshold_summary.csv", c_) for c_ in TABLES["R_02_threshold_summary.csv"].columns if c_.startswith("tau_")), "2"))
    a((L, "SRIQA-Bench, every pixel-fidelity metric below 0.5 at every threshold", "True",
       lambda: VMAX("D1_05_pairwise_accuracy_thresholds.csv", "pair_acc", dataset=S1, metric=PIX) < 0.5, "bool"))
    # ------------------------------------------------------------------------------------------------ 4.2 reference flaws
    L = "sec:res-gt"
    GE = "D2_07_human_ground_truth_evidence.csv"
    a((L, "SRIQA-Bench, share of contents in which the ground truth is not best-rated, in percent", "40", lambda: V(GE, "share_gt_not_best", dataset=S1), "p0"))
    a((L, "SRIQA-Bench, contents", "100", lambda: V(GE, "n_contents", dataset=S1), "i"))
    for ds, v in (("rqi/DIV2K", "6.0"), ("rqi/RealSR", "14.0"), ("rqi/DRealSR", "45.2")):
        a((L, f"{ds}, share of contents in which the ground truth is not best-rated, in percent", v, lambda ds=ds: V(GE, "share_gt_not_best", dataset=ds), "p1"))
    a((L, "rqi/DRealSR, contents", "93", lambda: V(GE, "n_contents", dataset="rqi/DRealSR"), "i"))
    a((L, "cross-family model pairs of the reversal rate", "27", lambda: VMAX(D2F, "n_model_pairs", kind="flaw_rate"), "i"))
    a((L, "model pairs of the noise floor", "18", lambda: VMAX(D2F, "n_model_pairs", kind="seed_noise_floor_flaw_models"), "i"))
    for m, v in (("lpips_alex", "55"), ("dists", "45"), ("psnr_y", "5"), ("ssim_y", "6")):
        a((L, f"mixture flaw, reversal rate of {PRETTY_METRIC[m]} in percent", v, lambda m=m: fl(m, "mix"), "p0"))
    for m, v in (("lpips_alex", "67"), ("dists", "63"), ("psnr_y", "13"), ("ssim_y", "11")):
        a((L, f"blur of 1.5 px, reversal rate of {PRETTY_METRIC[m]} in percent", v, lambda m=m: fl(m, "blur1.5"), "p0"))
    a((L, "widest extension of an interval beyond its rate for PSNR, SSIM, LPIPS and DISTS, in points", "four",
       lambda: VDERIVED(f"{D2F} [kind=flaw_rate, metric=psnr_y|ssim_y|lpips_alex|dists] max of rate - lo and hi - rate",
                        (lambda q: float(np.maximum(q.rate - q.lo, q.hi - q.rate).max() * 100))(_sel(D2F, kind="flaw_rate", metric=["psnr_y", "ssim_y", "lpips_alex", "dists"]))), "w"))
    a((L, "noise floor of PSNR, SSIM, LPIPS and DISTS, lowest, in percent", "6", lambda: VMIN(D2F, "rate", kind="seed_noise_floor_flaw_models", metric=["psnr_y", "ssim_y", "lpips_alex", "dists"]), "p0"))
    a((L, "noise floor of PSNR, SSIM, LPIPS and DISTS, highest, in percent", "12", lambda: VMAX(D2F, "rate", kind="seed_noise_floor_flaw_models", metric=["psnr_y", "ssim_y", "lpips_alex", "dists"]), "p0"))
    for m, v in (("lpips_alex", "blur0.6;blur1.5;jpeg30;mix;noise8"), ("dists", "blur0.6;blur1.5;jpeg30;jpeg70;mix;noise8"), ("psnr_y", "blur1.5"), ("ssim_y", "blur1.5;mix"),
                 ("S0", ""), ("afine_all", "")):
        a((L, f"flaws for which {PRETTY_METRIC[m]} lies above its noise floor on the same 18 pairs", v,
           lambda m=m: VSET(D2F, "exceeds_floor", "flaw", metric=m, kind="flaw_rate_diffusion_pairs"), "set"))
    a((L, "NTIRE-25 composite, lowest reversal rate in percent", "1.3", lambda: VMIN(D2F, "rate", metric="S0", kind="flaw_rate"), "p1"))
    a((L, "NTIRE-25 composite, highest reversal rate in percent", "12.2", lambda: VMAX(D2F, "rate", metric="S0", kind="flaw_rate"), "p1"))
    a((L, "NTIRE-25 composite, noise floor in percent", "11.1", lambda: floor("S0"), "p1"))
    a((L, "NTIRE-25 composite, blur of 1.5 px on the 18 pairs, in percent", "12.8", lambda: fl("S0", "blur1.5", "flaw_rate_diffusion_pairs"), "p1"))
    a((L, "lower bound of that rate", "10.9", lambda: fl("S0", "blur1.5", "flaw_rate_diffusion_pairs", "lo"), "p1"))
    a((L, "upper bound of that rate", "14.6", lambda: fl("S0", "blur1.5", "flaw_rate_diffusion_pairs", "hi"), "p1"))
    a((L, "lower bound of the floor of the composite", "9.5", lambda: floor("S0", "lo"), "p1"))
    a((L, "upper bound of the floor of the composite", "12.8", lambda: floor("S0", "hi"), "p1"))
    a((L, "naturalness block N flips no comparison", "True", lambda: VMAX(D2F, "rate", metric="N", kind="flaw_rate") == 0, "bool"))
    a((L, "fidelity block F, lowest reversal rate in percent", "7.1", lambda: VMIN(D2F, "rate", metric="F", kind="flaw_rate"), "p1"))
    a((L, "fidelity block F, highest reversal rate in percent", "68.0", lambda: VMAX(D2F, "rate", metric="F", kind="flaw_rate"), "p1"))
    for m, v in (("lpips_alex", "-0.69"), ("dists", "-0.64"), ("psnr_y", "0.24"), ("ssim_y", "0.29"), ("topiq_fr", "-0.07")):
        a((L, f"blur of 1.5 px, Kendall tau between the clean and the flawed ranking of {PRETTY_METRIC[m]}", v,
           lambda m=m: V("D2_05_rank_stability.csv", "tau_models", metric=m, flaw="blur1.5", source="results/gtflaw_rank_prr.csv"), "2"))
    FRL = "D2_09_flaw_realism.csv"
    a((L, "flaws inside the natural range for NIQE, MUSIQ and CLIP-IQA+ together", "No",
       lambda: VDERIVED(f"{FRL} [flaw !clean] number of flaws with inside_natural_range True for all three metrics",
                        float(_sel(FRL, flaw__ne="clean").groupby("flaw").inside_natural_range.all().sum())), "W"))
    for f_ in ("noise8", "blur1.5"):
        a((L, f"{f_} lies outside the natural range for all three metrics", "True",
           lambda f_=f_: VDERIVED(f"{FRL} [flaw={f_}] inside_natural_range False for all three metrics", not bool(_sel(FRL, flaw=f_).inside_natural_range.any())), "bool"))
    for m, v in (("lpips_alex", "-0.063"), ("dists", "0.046"), ("psnr_y", "-0.281"), ("ssim_y", "-0.212"), ("ms_ssim", "-0.178"), ("topiq_fr", "-0.252")):
        a((L, f"mean over models of the Spearman correlation between the NR quality of the ground truth and the {PRETTY_METRIC[m]} score", v,
           lambda m=m: VMEAN("D2_08_natural_strata.csv", "spearman_gtquality_vs_score", metric=m), "3"))
    a((L, "PSNR difference between images with a high and a low NR quality of the ground truth, in dB", "2.16", lambda: VMEAN("D2_08_natural_strata.csv", "delta_high_minus_low_oriented", metric="psnr_y"), "a2"))
    # ------------------------------------------------------------------------------------------------ 4.3 semantic errors
    L = "sec:res-halluc"
    a((L, "readable-ground-truth images of the probe", "566", lambda: VTRUE("D3_01_probe_items.csv", "in_selection_analysis"), "i"))
    a((L, "test images of the selection analysis", "290", lambda: VTRUE("D3_01_probe_items.csv", "in_selection_analysis", split="test"), "i"))
    a((L, "CER of HAT-L", "0.002", lambda: V(O, "cer", model="hat_l"), "3"))
    grp = ["edsr", "rrdb_psnr", "swinir_cls", "swin2sr_cls", "esrgan", "resshift", "osediff", "seesr"]
    a((L, "lowest CER of the other bicubic-trained regression models, ESRGAN, ResShift, OSEDiff and SeeSR", "0.009", lambda: VMIN(O, "cer", model=grp), "3"))
    a((L, "highest CER of that group", "0.031", lambda: VMAX(O, "cer", model=grp), "3"))
    for m, v in (("ldm_sr", "0.058"), ("sd_x4", "0.071"), ("bicubic", "0.081")):
        a((L, f"CER of {PRETTY[m]}", v, lambda m=m: V(O, "cer", model=m), "3"))
    mis = ["bsrgan", "realesrgan", "bsrnet", "realesrnet", "swinir_gan"]
    a((L, "lowest CER of the five models that read worse than bicubic", "0.086", lambda: VMIN(O, "cer", model=mis), "3"))
    a((L, "highest CER of those five", "0.205", lambda: VMAX(O, "cer", model=mis), "3"))
    a((L, "the five read worse than bicubic", "True", lambda: VMIN(O, "cer", model=mis) > V(O, "cer", model="bicubic"), "bool"))
    a((L, "erroneous readings", "3,354", lambda: V(O, "erroneous_readings", model="all 17 models"), "i"))
    for q, v in (("share_garbled_non_words", "95"), ("share_plausible_wrong_words", "5"), ("share_designated_twin", "3")):
        a((L, f"{q.replace('share_', 'share of ').replace('_', ' ')}, in percent", v, lambda q=q: V(O, q, model="all 17 models"), "p0"))
    a((L, "four matched generative models, CER of random selection", "0.039", lambda: sel(G4, "psnr_y", "random_cer"), "3"))
    a((L, "four matched generative models, oracle CER", "0.005", lambda: sel(G4, "psnr_y", "oracle_cer"), "3"))
    for m, v in (("judge_p_same", "0.012"), ("clip_sim_hr", "0.016"), ("dists", "0.018"), ("psnr_y", "0.019"), ("lpips_alex", "0.019")):
        a((L, f"four matched generative models, selection CER of {PRETTY_METRIC[m]}", v, lambda m=m: sel(G4, m), "3"))
    a((L, "four matched generative models, judge minus random", "-0.027", lambda: sel(G4, "judge_p_same", "diff_vs_random"), "3"))
    a((L, "four matched generative models, NIQE minus random", "0.018", lambda: sel(G4, "niqe", "diff_vs_random"), "3"))
    a((L, "four matched generative models, MUSIQ minus random", "0.014", lambda: sel(G4, "musiq", "diff_vs_random"), "3"))
    a((L, "four matched generative models, NR metrics that select worse than random", "musiq;niqe", lambda: VSET(D3F, "worse_than_random", "metric", split="test", pool=G4, metric=NR10, source=C5), "set"))
    a((L, "nine generative models, CER of random selection", "0.071", lambda: sel(G9, "psnr_y", "random_cer"), "3"))
    a((L, "nine generative models, oracle CER", "0.002", lambda: sel(G9, "psnr_y", "oracle_cer"), "3"))
    for m, v in (("judge_p_same", "0.006"), ("clip_sim_hr", "0.009"), ("dists", "0.017"), ("psnr_y", "0.018"), ("ssim_y", "0.018"), ("lpips_alex", "0.021")):
        a((L, f"nine generative models, selection CER of {PRETTY_METRIC[m]}", v, lambda m=m: sel(G9, m), "3"))
    a((L, "nine generative models, NR metrics that select worse than random", "arniqa;brisque;niqe;qualiclip", lambda: VSET(D3F, "worse_than_random", "metric", split="test", pool=G9, metric=NR10, source=C5), "set"))
    a((L, "nine generative models, smallest paired difference of those four", "0.023", lambda: VMIN(D3F, "diff_vs_random", split="test", pool=G9, metric=four, source=C5), "3"))
    a((L, "nine generative models, largest paired difference of those four", "0.028", lambda: VMAX(D3F, "diff_vs_random", split="test", pool=G9, metric=four, source=C5), "3"))
    a((L, "ten matched models, CER of random selection", "0.026", lambda: sel(M10, "psnr_y", "random_cer"), "3"))
    a((L, "ten matched models, selection CER of PSNR", "0.001", lambda: sel(M10, "psnr_y"), "3"))
    a((L, "ten matched models, selection CER of SSIM", "0.001", lambda: sel(M10, "ssim_y"), "3"))
    six = ["niqe", "musiq", "qualiclip", "topiq_nr", "brisque", "arniqa"]
    a((L, "ten matched models, NR metrics that select worse than random", ";".join(sorted(six)), lambda: VSET(D3F, "worse_than_random", "metric", split="test", pool=M10, metric=NR10, source=C5), "set"))
    a((L, "ten matched models, smallest paired difference of the six", "0.016", lambda: VMIN(D3F, "diff_vs_random", split="test", pool=M10, metric=six, source=C5), "3"))
    a((L, "ten matched models, largest paired difference of the six", "0.032", lambda: VMAX(D3F, "diff_vs_random", split="test", pool=M10, metric=six, source=C5), "3"))
    a((L, "all 17 models, selection CER of PSNR", "0.001", lambda: sel(A17, "psnr_y"), "3"))
    a((L, "all 17 models, selection CER of SSIM", "0.001", lambda: sel(A17, "ssim_y"), "3"))
    a((L, "all 17 models, CER of random selection", "0.055", lambda: sel(A17, "psnr_y", "random_cer"), "3"))
    a((L, "all 17 models, the four NR metrics of the nine-model pool select worse than random", "True", lambda: VALL(D3F, "worse_than_random", split="test", pool=A17, metric=four, source=C5), "bool"))
    a((L, "all 17 models, smallest paired difference of the four", "0.035", lambda: VMIN(D3F, "diff_vs_random", split="test", pool=A17, metric=four, source=C5), "3"))
    a((L, "all 17 models, largest paired difference of the four", "0.041", lambda: VMAX(D3F, "diff_vs_random", split="test", pool=A17, metric=four, source=C5), "3"))
    for col, v in (("value", "-0.009"), ("lo", "-0.015"), ("hi", "-0.004")):
        a((L, f"all outputs, PSNR minus judge, {col}", v, lambda col=col: V(R10, col, analysis="sel_cer_paired_difference", metric="psnr_y - judge_p_same"), "3"))
    for col, v in (("value", "-0.001"), ("lo", "-0.006"), ("hi", "0.004")):
        a((L, f"all outputs, CLIP similarity minus S4, {col}", v, lambda col=col: V(R10, col, analysis="sel_cer_paired_difference", metric="clip_sim_hr - S4_harm"), "3"))
    for pool, v in ((A17, "-0.025"), (G9, "-0.041"), (G4, "-0.011")):
        a((L, f"pool {pool}, MANIQA minus random", v, lambda pool=pool: sel(pool, "maniqa", "diff_vs_random"), "3"))
        a((L, f"pool {pool}, MANIQA selects better than random", "True", lambda pool=pool: sel(pool, "maniqa", "better_than_random"), "bool"))
    for m in ("clipiqa", "clipiqa_plus", "topiq_nr", "liqe"):
        a((L, f"all 17 models, the interval of {PRETTY_METRIC[m]} minus random excludes zero", "False", lambda m=m: sel(A17, m, "diff_excludes_0"), "bool"))
    nrq = lambda: _sel(D3F, split="test", pool=A17, metric=NR10, source=C5)  # noqa: E731
    a((L, "all 17 models, NR metrics whose pairwise-accuracy interval lies above 0.5", "Six",
       lambda: VDERIVED(f"{D3F} [split=test, pool=all17, NR metrics, source={C5}] number with pair_lo > 0.5", float((nrq().pair_lo > 0.5).sum())), "W"))
    a((L, "lowest pairwise accuracy of those six", "0.585", lambda: VDERIVED(f"{D3F} [same rows, pair_lo > 0.5] min of pair_acc", float(nrq().query("pair_lo > 0.5").pair_acc.min())), "3"))
    a((L, "highest pairwise accuracy of those six", "0.695", lambda: VDERIVED(f"{D3F} [same rows, pair_lo > 0.5] max of pair_acc", float(nrq().query("pair_lo > 0.5").pair_acc.max())), "3"))
    for m, v in (("judge_p_same", "0.913"), ("clip_sim_hr", "0.925"), ("lpips_alex", "0.781"), ("dists", "0.777")):
        a((L, f"all outputs, pairwise accuracy of {PRETTY_METRIC[m]}", v, lambda m=m: sel(A17, m, "pair_acc"), "3"))
    for m, v in (("lpips_alex", "0.009"), ("dists", "0.012"), ("ntire25_img", "0.034")):
        a((L, f"all outputs, selection CER of {PRETTY_METRIC[m]}", v, lambda m=m: sel(A17, m), "3"))
    a((L, "all outputs, NTIRE-25 composite minus random", "-0.022", lambda: sel(A17, "ntire25_img", "diff_vs_random"), "3"))
    a((L, "edit pairs of the semantic sensitivity index", "530",
       lambda: V("D3_04_sensitivity_index.csv", "n", subset="keep_easy", metric="psnr_y", variant="blur", source="results/textprobe_edit_metric_response.csv"), "i"))
    a((L, "semantic sensitivity index of the matched RGB error", "0.503", lambda: ssi("mse_rgb"), "3"))
    sem5 = ["ssim_y", "fsim", "dino_sim_hr", "dino_dense_hr", "lpips_vgg"]
    a((L, "lowest index of SSIM, FSIM, the two DINOv2 similarities and LPIPS-VGG", "0.009", lambda: min(ssi(m) for m in sem5), "3"))
    a((L, "highest index of that group", "0.017", lambda: max(ssi(m) for m in sem5), "3"))
    for m, v in (("dists", "0.060"), ("lpips_alex", "0.089"), ("niqe", "0.532"), ("psnr_y", "0.924"), ("lr_cons_psnr", "0.952"), ("dino_sim_lr", "0.605"), ("clip_sim_hr", "0.738")):
        a((L, f"semantic sensitivity index of {PRETTY_METRIC[m]}", v, lambda m=m: ssi(m), "3"))
    nine = [m for m in NR10 if m != "niqe"]
    a((L, "lowest index of the nine other NR metrics", "0.151", lambda: min(ssi(m) for m in nine), "3"))
    a((L, "highest index of the nine other NR metrics", "0.398", lambda: max(ssi(m) for m in nine), "3"))
    a((L, "lowest index of the NR metrics against the unedited text", "0.468", lambda: min(ssi(m, "GT") for m in NR10), "3"))
    a((L, "highest index of the NR metrics against the unedited text", "0.555", lambda: max(ssi(m, "GT") for m in NR10), "3"))
    for q, v, f_ in (("paired_acc_sem_lower_than_blur", "99.7", "p1"), ("paired_acc_sem_lower_than_noise", "99.7", "p1"), ("paired_acc_sem_lower_than_shift", "100", "p0"),
                     ("paired_acc_sem_lower_than_jpeg", "99.7", "p1")):
        a((L, f"judge, share of test images whose edit has a lower p_same than the {q.rsplit('_', 1)[1]} version, in percent", v, lambda q=q: V(J, "value", quantity=q), f_))
    a((L, "judge, AUROC of the edit against all matched corruptions", "0.992", lambda: V(J, "value", quantity="auroc_sem_vs_all_benign"), "3"))
    a((L, "judge, test images of the probe", "306", lambda: V(J, "value", quantity="n_test_images"), "i"))
    a((L, "judge, SRCC on SRIQA-Bench", "-0.115", lambda: sr(S1, "judge_p_same"), "3"))
    a((L, "judge, mean p_same over the 1,000 SRIQA-Bench outputs", "0.145", lambda: VMEAN("D1_04_item_metric_values.csv", "judge_p_same", dataset=S1), "3"))
    a((L, "SRIQA-Bench outputs scored by the judge", "1,000", lambda: VDERIVED("D1_04_item_metric_values.csv [dataset=sriqa_bench] number of non-empty judge_p_same",
                                                                                float(_sel("D1_04_item_metric_values.csv", dataset=S1).judge_p_same.notna().sum())), "i"))
    a((L, "judge, mean p_same over the SR outputs on the probe", "0.62", lambda: VMEAN("D3_07_sr_metric_values.csv", "judge_p_same"), "2"))
    a((L, "largest change of an index when JPEG matches above 5 percent are removed", "0.008", lambda: V("R_04_jpeg_matching_summary.csv", "max_abs_SSI_change", scenario="jpeg5"), "3"))
    a((L, "largest change of an index without the JPEG corruption", "0.098", lambda: V("R_04_jpeg_matching_summary.csv", "max_abs_SSI_change", scenario="no_jpeg"), "3"))
    a((L, "indices that move to the other side of 0.5 in any JPEG scenario, none", "True", lambda: VMAX("R_04_jpeg_matching_summary.csv", "n_side_of_05_changed") == 0, "bool"))
    a((L, "test images with a natural background", "93", lambda: V("R_06_probe_backgrounds_selection.csv", "n_images", split="test", background="natural_background", metric="psnr_y"), "i"))
    for m in ("niqe", "brisque", "qualiclip"):
        a((L, f"natural backgrounds, {PRETTY_METRIC[m]} selects worse than random", "True",
           lambda m=m: V("R_06_probe_backgrounds_selection.csv", "worse_than_random", split="test", background="natural_background", metric=m), "bool"))
    a((L, "SSIM, LPIPS, DISTS and the DINO similarities stay below 0.1 on both backgrounds", "True",
       lambda: VMAX("R_05_probe_backgrounds_ssi.csv", "SSI", background=["synthetic_background", "natural_background"], metric=["ssim_y", "lpips_alex", "dists", "dino_sim_hr", "dino_dense_hr"]) < 0.1, "bool"))
    # ------------------------------------------------------------------------------------------------ 4.4 composite fragility
    L = "sec:res-composite"
    a((L, "ESRGAN, NTIRE-25 score", "4.162", lambda: V(T4, "score_official", model="esrgan"), "3"))
    a((L, "SeeSR, NTIRE-25 score", "4.135", lambda: V(T4, "score_official", model="seesr"), "3"))
    a((L, "ESRGAN and SeeSR are the two highest", "True",
       lambda: VDERIVED(f"{T4} [all rows] models of rank_official 1 and 2", set(_sel(T4).sort_values("rank_official").model.iloc[:2]) == {"esrgan", "seesr"}), "bool"))
    a((L, "gap of the official aggregation", "0.027", lambda: V(T4, "score_official", model="esrgan") - V(T4, "score_official", model="seesr"), "3"))
    a((L, "gap with the NIQE term clipped per image", "0.026",
       lambda: V(T4, "score_equal_weights_clipped_per_image", model="esrgan") - V(T4, "score_equal_weights_clipped_per_image", model="seesr"), "3"))
    a((L, "image bootstrap at equal weights, SeeSR wins, in percent", "12.6", lambda: V(F4, "value", analysis="prior_and_bootstrap", setting="image_bootstrap_equal_weights", quantity="p_winner_changes"), "p1"))
    a((L, "Dirichlet draws per setting", "20,000", lambda: VCOUNT("D4_02_weight_draws.csv"), "i"))
    a((L, "flat prior, arithmetic aggregation, winner changes, in percent", "42.1", lambda: V(F4, "value", analysis="dirichlet_flat_prior", setting="raw/arith", quantity="p_winner_changes"), "p1"))
    a((L, "the same counted in the weight draws of this package, in percent", "42.1", lambda: VMEAN("D4_02_weight_draws.csv", "winner_changes"), "p1"))
    a((L, "geometric aggregation, in percent", "47.1", lambda: V(F4, "value", analysis="dirichlet_flat_prior", setting="raw/geo", quantity="p_winner_changes"), "p1"))
    a((L, "harmonic aggregation, in percent", "37.6", lambda: V(F4, "value", analysis="dirichlet_flat_prior", setting="raw/harm", quantity="p_winner_changes"), "p1"))
    resc = [f"{r}/{g}" for r in ("minmax", "zscore01") for g in ("arith", "geo", "harm")]
    a((L, "min-max or z-score rescaling with any of the three aggregations, lowest, in percent", "31.9", lambda: VMIN(F4, "value", analysis="dirichlet_flat_prior", setting=resc, quantity="p_winner_changes"), "p1"))
    a((L, "min-max or z-score rescaling with any of the three aggregations, highest, in percent", "35.7", lambda: VMAX(F4, "value", analysis="dirichlet_flat_prior", setting=resc, quantity="p_winner_changes"), "p1"))
    for al, v in (("5", "34.7"), ("10", "29.3"), ("30", "17.2")):
        a((L, f"concentration {al}, winner changes, in percent", v, lambda al=al: V(F4, "value", analysis="prior_and_bootstrap", setting=f"dirichlet_alpha={al}", quantity="p_winner_changes"), "p1"))
    for m, v, f_ in (("esrgan", "57.9", "p1"), ("seesr", "42.0", "p1"), ("resshift", "0.06", "p2")):
        a((L, f"flat prior, {PRETTY[m]} wins, in percent", v, lambda m=m: V(F4, "value", analysis="dirichlet_flat_prior", setting="raw/arith", subject=m, quantity="p_win"), f_))
    for t, v in (("t_niqe", "22.4"), ("t_clipiqa", "20.7"), ("t_dists", "7.8")):
        a((L, f"share of the between-model variance of the score carried by the {t[2:].upper()} term, in percent", v,
           lambda t=t: V(F4, "value", analysis="variance_share", subject=t, quantity="share_of_score_variance"), "p1"))
    a((L, "largest rank shift when one term is removed", "four", lambda: VMAX(F4, "value", analysis="leave_one_term_out", quantity="max_rank_shift"), "w"))
    a((L, "winners when one term is removed", "esrgan;seesr",
       lambda: VDERIVED(f"{F4} [analysis=leave_one_term_out, quantity=winner] subject", ";".join(sorted(set(_sel(F4, analysis="leave_one_term_out", quantity="winner").subject)))), "set"))
    a((L, "selection CER of the composite over all outputs", "0.034", lambda: V(C2, "sel_cer", split="test", metric="S0_ntire"), "3"))
    a((L, "selection CER of random choice over all outputs", "0.055", lambda: V(C2, "sel_cer", split="test", metric="RANDOM"), "3"))
    a((L, "selection CER of PSNR over all outputs", "0.001", lambda: sel(A17, "psnr_y"), "3"))
    a((L, "selection CER of the NR block alone", "0.062", lambda: V(C2, "sel_cer", split="test", metric="N_blk"), "3"))
    a((L, "selection CER of the fidelity block alone", "0.015", lambda: V(C2, "sel_cer", split="test", metric="F_blk"), "3"))
    # ------------------------------------------------------------------------------------------------ 4.5 benchmark and H1
    L = "sec:res-pd"
    M2 = "H1_02_benchmark_model_means.csv"
    a((L, "HAT-L, PSNR in dB", "29.14", lambda: V(M2, "mean_raw", metric="psnr_y", model="hat_l"), "2"))
    a((L, "HAT-L, SSIM", "0.814", lambda: V(M2, "mean_raw", metric="ssim_y", model="hat_l"), "3"))
    a((L, "HAT-L has the highest PSNR and SSIM", "True", lambda: V(M2, "rank", metric="psnr_y", model="hat_l") == 1 and V(M2, "rank", metric="ssim_y", model="hat_l") == 1, "bool"))
    a((L, "OSEDiff, PSNR in dB, the lowest of the GAN and diffusion models", "23.56", lambda: VMIN(M2, "mean_raw", metric="psnr_y", family=["gan", "diffusion"]), "2"))
    a((L, "ResShift, PSNR in dB, the highest of the GAN and diffusion models", "26.89", lambda: VMAX(M2, "mean_raw", metric="psnr_y", family=["gan", "diffusion"]), "2"))
    a((L, "HAT-L, NTIRE-25 score", "3.530", lambda: V(T4, "score_official", model="hat_l"), "3"))
    a((L, "HAT-L, rank by the NTIRE-25 score", "ninth", lambda: V(T4, "rank_official", model="hat_l"), "o"))
    a((L, "BSRNet, NTIRE-25 score", "3.024", lambda: V(T4, "score_official", model="bsrnet"), "3"))
    a((L, "Real-ESRNet, NTIRE-25 score", "3.038", lambda: V(T4, "score_official", model="realesrnet"), "3"))
    reg5 = ["edsr", "rrdb_psnr", "swinir_cls", "swin2sr_cls", "hat_l"]
    a((L, "other regression models, lowest NTIRE-25 score", "3.42", lambda: VMIN(T4, "score_official", model=reg5), "2"))
    a((L, "other regression models, highest NTIRE-25 score", "3.53", lambda: VMAX(T4, "score_official", model=reg5), "2"))
    a((L, "NR metrics of the criterion", "10", lambda: VTRUE(H1F, "nr_metric_of_h1"), "i"))
    a((L, "all NR metrics of the criterion have a negative tau with the PSNR ranking", "True",
       lambda: VDERIVED(f"{H1F} [nr_metric_of_h1=True] tau_vs_psnr < 0 for all", bool((_sel(H1F, nr_metric_of_h1=True).tau_vs_psnr < 0).all())), "bool"))
    a((L, "tau of QualiCLIP with the PSNR ranking, the lowest", "-0.46", lambda: h1("qualiclip"), "2"))
    a((L, "QualiCLIP has the lowest tau", "True", lambda: h1("qualiclip") == VMIN(H1F, "tau_vs_psnr", nr_metric_of_h1=True), "bool"))
    a((L, "tau of MANIQA with the PSNR ranking, the highest", "-0.07", lambda: h1("maniqa"), "2"))
    a((L, "MANIQA has the highest tau", "True", lambda: h1("maniqa") == VMAX(H1F, "tau_vs_psnr", nr_metric_of_h1=True), "bool"))
    a((L, "tau of the NTIRE-25 score with the PSNR ranking", "-0.18", lambda: h1("ntire25_img"), "2"))
    a((L, "NR metrics whose image-bootstrap interval lies below zero", "nine", lambda: VTRUE(H1F, "image_boot_excludes_0_negative", nr_metric_of_h1=True), "w"))
    a((L, "tau of LPIPS with the PSNR ranking", "-0.06", lambda: h1("lpips_alex"), "2"))
    a((L, "tau of DISTS with the PSNR ranking", "-0.06", lambda: h1("dists"), "2"))
    a((L, "NR metrics whose model-bootstrap interval lies below zero, number", "3", lambda: VTRUE(H1F, "model_boot_excludes_0_negative", nr_metric_of_h1=True), "i"))
    a((L, "NR metrics whose model-bootstrap interval lies below zero", "brisque;clipiqa_plus;qualiclip", lambda: VSET(H1F, "model_boot_excludes_0_negative", "metric", nr_metric_of_h1=True), "set"))
    a((L, "NR metrics with a negative tau on the nine matched models", "5",
       lambda: VDERIVED(f"{H1F} [nr_metric_of_h1=True] number with tau_matched9 < 0", float((_sel(H1F, nr_metric_of_h1=True).tau_matched9 < 0).sum())), "i"))
    a((L, "NR metrics that turn positive on the nine matched models", "arniqa;liqe;maniqa;musiq",
       lambda: VDERIVED(f"{H1F} [nr_metric_of_h1=True] metrics with tau_matched9 > 0", ";".join(sorted(_sel(H1F, nr_metric_of_h1=True).query("tau_matched9 > 0").metric))), "set"))
    a((L, "smallest Kendall tau between the seed-1 and seed-2 rankings of seven metrics", "0.985", seed_tau_min, "3"))
    # ------------------------------------------------------------------------------------------------ 4.6 A-FINE and its table
    L = "sec:res-afine"
    for col, v in (("srcc", "0.559"), ("srcc_lo", "0.505"), ("srcc_hi", "0.617"), ("pair_acc", "0.892"), ("pair_lo", "0.871"), ("pair_hi", "0.911")):
        a((L, f"A-FINE on SRIQA-Bench, {col}", v, lambda col=col: sr(S1, "afine_all", col), "3"))
    a((L, "A-FINE has the highest SRCC of the FR metrics on SRIQA-Bench", "True", lambda: sr(S1, "afine_all") > VMAX(D1F, "srcc", dataset=S1, split="all", metric=FR, source=HA), "bool"))
    for col, v, f_ in (("diff", "0.070", "a3"), ("ci_lo", "-0.132", "3"), ("ci_hi", "-0.005", "3")):
        a((L, f"A-FINE minus CLIP-IQA+ on SRIQA-Bench, {col}", v, lambda col=col: paired(S1, "afine_all", "clipiqa_plus", col), f_))
    for col, v in (("srcc", "0.711"), ("srcc_lo", "0.676"), ("srcc_hi", "0.746")):
        a((L, f"A-FINE on PIPAL, {col}", v, lambda col=col: sr(P, "afine_all", col), "3"))
    a((L, "A-FINE and TOPIQ-FR on PIPAL are not separated, Holm-adjusted p above 0.05", "True", lambda: paired(P, "afine_all", "topiq_fr", "p_holm") > 0.05, "bool"))
    a((L, "A-FINE, lowest reversal rate in percent", "1.2", lambda: VMIN(D2F, "rate", metric="afine_all", kind="flaw_rate"), "p1"))
    a((L, "A-FINE, highest reversal rate in percent", "6.3", lambda: VMAX(D2F, "rate", metric="afine_all", kind="flaw_rate"), "p1"))
    a((L, "A-FINE, noise floor in percent", "14.7", lambda: floor("afine_all"), "p1"))
    a((L, "A-FINE, every reversal rate on the same 18 pairs lies below its noise floor", "True",
       lambda: VMAX(D2F, "rate", metric="afine_all", kind="flaw_rate_diffusion_pairs") < floor("afine_all"), "bool"))
    a((L, "A-FINE fidelity term, highest reversal rate in percent", "63.5", lambda: VMAX(D2F, "rate", metric="afine_fr", kind="flaw_rate"), "p1"))
    for f_, cols in (("mix", (("rate", "4.8"), ("lo", "3.9"), ("hi", "5.7"))), ("blur1.5", (("rate", "6.3"), ("lo", "5.3"), ("hi", "7.4")))):
        for col, v in cols:
            a((L, f"A-FINE, {f_}, {col} in percent", v, lambda f_=f_, col=col: fl("afine_all", f_, col=col), "p1"))
    for m, f_, v in (("psnr_y", "mix", "4.6"), ("ssim_y", "mix", "5.6"), ("psnr_y", "blur1.5", "13.5"), ("ssim_y", "blur1.5", "11.5"), ("lpips_alex", "mix", "54.9"),
                     ("dists", "mix", "44.9"), ("lpips_alex", "blur1.5", "67.1"), ("dists", "blur1.5", "63.1")):
        a((L, f"{PRETTY_METRIC[m]}, {f_}, reversal rate in percent", v, lambda m=m, f_=f_: fl(m, f_), "p1"))
    for col, v in (("SSI", "0.379"), ("SSI_lo", "0.355"), ("SSI_hi", "0.403")):
        a((L, f"A-FINE, semantic sensitivity index, {col}", v,
           lambda col=col: V("D3_04_sensitivity_index.csv", col, subset="keep_easy", metric="afine_all", variant="pooled", source="results/afine/d3_ssi.csv"), "3"))
    for col, v in (("diff_vs_random", "-0.011"), ("diff_lo", "-0.021"), ("diff_hi", "-0.002")):
        a((L, f"A-FINE, four matched generative models, {col}", v, lambda col=col: V(D3F, col, split="test", pool=G4, metric="afine_all", source="results/afine/d3_selection.csv"), "3"))
    for m, v in (("lpips_alex", "-0.020"), ("dists", "-0.021")):
        a((L, f"{PRETTY_METRIC[m]}, four matched generative models, minus random", v, lambda m=m: sel(G4, m, "diff_vs_random"), "3"))
    for col, v in (("tau_vs_psnr", "-0.16"), ("image_boot_lo", "-0.28"), ("image_boot_hi", "-0.10")):
        a((L, f"A-FINE on the 0-100 scale, Kendall tau with the PSNR ranking, {col}", v, lambda col=col: h1("afine_all_scale", col), "2"))
    for m, v in (("lpips_alex", "0.693"), ("dists", "0.740"), ("clipiqa_plus", "0.897")):
        a((L, f"SRIQA-Bench, pairwise accuracy of {PRETTY_METRIC[m]}", v, lambda m=m: sr(S1, m, "pair_acc"), "3"))
    for m, v in (("lpips_alex", "0.231"), ("dists", "0.322"), ("clipiqa_plus", "0.629")):
        a((L, f"Table of A-FINE, SRIQA-Bench, SRCC of {PRETTY_METRIC[m]}", v, lambda m=m: sr(S1, m), "3"))
    for m, v in (("lpips_alex", "0.607"), ("dists", "0.652"), ("topiq_fr", "0.734")):
        a((L, f"Table of A-FINE, PIPAL, SRCC of {PRETTY_METRIC[m]}", v, lambda m=m: sr(P, m), "3"))
    for m, v in (("lpips_alex", "-0.06"), ("dists", "-0.06"), ("qualiclip", "-0.46")):
        a((L, f"Table of A-FINE, Kendall tau with the PSNR ranking over the 17 models, {PRETTY_METRIC[m]}", v, lambda m=m: h1(m), "2"))
    for m, v in (("lpips_alex", "0.089"), ("dists", "0.060"), ("clip_sim_hr", "0.738")):
        a((L, f"Table of A-FINE, semantic sensitivity index of {PRETTY_METRIC[m]}", v, lambda m=m: ssi(m), "3"))
    a((L, "Table of A-FINE, four matched generative models, VLM judge minus random", "-0.027", lambda: sel(G4, "judge_p_same", "diff_vs_random"), "3"))
    a((L, "noise floor of PSNR, SSIM, LPIPS and DISTS, lowest, in percent", "6", lambda: VMIN(D2F, "rate", kind="seed_noise_floor_flaw_models", metric=["psnr_y", "ssim_y", "lpips_alex", "dists"]), "p0"))
    a((L, "noise floor of PSNR, SSIM, LPIPS and DISTS, highest, in percent", "12", lambda: VMAX(D2F, "rate", kind="seed_noise_floor_flaw_models", metric=["psnr_y", "ssim_y", "lpips_alex", "dists"]), "p0"))
    # ------------------------------------------------------------------------------------------------ 5 candidate scores
    L = "sec:gate-design"
    a((L, "development split, selection CER of S4 with the judge", "0.016", lambda: V(C2, "sel_cer", split="dev", metric="S4_harm"), "3"))
    a((L, "development split, selection CER of S4 with DINO-dense", "0.032", lambda: V(C2, "sel_cer", split="dev", metric="S4_dino"), "3"))
    L = "sec:gate-results"
    for m, v in (("S0_ntire", "0.034"), ("S4_harm", "0.005"), ("S3_arith", "0.007"), ("S4_noT", "0.033"), ("T_blk", "0.010"), ("N_blk", "0.062"), ("RANDOM", "0.055")):
        a((L, f"test split, selection CER of {m}", v, lambda m=m: V(C2, "sel_cer", split="test", metric=m), "3"))
    for col, v in (("value", "0.029"), ("lo", "0.016"), ("hi", "0.045")):
        a((L, f"S0 minus S4, {col}", v, lambda col=col: V(R10, col, analysis="sel_cer_paired_difference", metric="S0_ntire - S4_harm"), "3"))
    a((L, "PSNR alone, selection CER", "0.001", lambda: V("D3_09_detection_summary.csv", "sel_cer", split="test", metric="psnr_y"), "3"))
    a((L, "CLIP similarity alone, selection CER", "0.004", lambda: V("D3_09_detection_summary.csv", "sel_cer", split="test", metric="clip_sim_hr"), "3"))
    for col, v in (("value", "-0.004"), ("lo", "-0.008"), ("hi", "-0.001")):
        a((L, f"PSNR minus S4, {col}", v, lambda col=col: V(R10, col, analysis="sel_cer_paired_difference", metric="psnr_y - S4_harm"), "3"))
    for col, v in (("value", "-0.001"), ("lo", "-0.006"), ("hi", "0.004")):
        a((L, f"CLIP similarity minus S4, {col}", v, lambda col=col: V(R10, col, analysis="sel_cer_paired_difference", metric="clip_sim_hr - S4_harm"), "3"))
    for m, v in (("S4_harm", "0.175"), ("S0_ntire", "0.663"), ("S3_arith", "0.538"), ("S5_min", "0.089"), ("T_blk", "-0.196"), ("S4_noT", "0.450"), ("S4_dino", "0.449"), ("N_blk", "0.682")):
        a((L, f"SRIQA-Bench test split, SRCC of {m}", v, lambda m=m: V(H5H, "srcc", dataset=S1, split="test", metric=m, source=HC), "3"))
    a((L, "SRIQA-Bench test split, N has the highest SRCC of the scores evaluated", "True",
       lambda: V(H5H, "srcc", dataset=S1, split="test", metric="N_blk", source=HC) == VMAX(H5H, "srcc", dataset=S1, split="test", source=HC), "bool"))
    for m, v in (("S4_dino", "0.684"), ("S0_ntire", "0.502")):
        a((L, f"PIPAL test split, SRCC of {m}", v, lambda m=m: V(H5H, "srcc", dataset=P, split="test", metric=m, source=HC), "3"))
    cand = [k for k in CANDIDATES if k.startswith("S")]
    a((L, "PIPAL test split, S4 with DINO-dense is the highest of the candidates", "True",
       lambda: V(H5H, "srcc", dataset=P, split="test", metric="S4_dino", source=HC) == VMAX(H5H, "srcc", dataset=P, split="test", source=HC, metric=cand), "bool"))
    a((L, "S4 with CLIP similarity, SRIQA-Bench test split", "0.451", lambda: V(H5H, "srcc", dataset=S1, split="test", metric="S4_clip"), "3"))
    a((L, "S4 with CLIP similarity, PIPAL test split", "0.632", lambda: V(H5H, "srcc", dataset=P, split="test", metric="S4_clip"), "3"))
    a((L, "S4 with CLIP similarity, selection CER", "0.013", lambda: V(C2, "sel_cer", split="test", metric="S4_clip"), "3"))
    a((L, "mean p_same of the judge on SRIQA-Bench", "0.145", lambda: VMEAN("D1_04_item_metric_values.csv", "judge_p_same", dataset=S1), "3"))
    a((L, "quality axis alone, selection CER", "0.064", lambda: V(PP, "cer", split="test", trust="judge", policy="scalar_arith", param=0.0), "3"))
    for col, v in (("cer", "0.005"), ("cer_lo", "0.002"), ("cer_hi", "0.010"), ("q_regret", "0.101")):
        a((L, f"scalar mix with weight 0.5, {col}", v, lambda col=col: V(PP, col, split="test", trust="judge", policy="scalar_arith", param=0.5), "3"))
    for col, v in (("cer", "0.005"), ("q_regret", "0.155")):
        a((L, f"constrained selection with threshold 0.7, {col}", v, lambda col=col: V(PP, col, split="test", trust="judge", policy="profile_gate", param=0.7), "3"))
    # ------------------------------------------------------------------------------------------------ discussion and conclusion
    IT = "D1_04_item_metric_values.csv"
    nr_worse_g9 = lambda: VDERIVED(f"{D3F} [split=test, pool=generative_all, NR metrics, source={C5}] number with worse_than_random True",  # noqa: E731
                                   float(_sel(D3F, split="test", pool=G9, metric=NR10, source=C5).worse_than_random.sum()))
    nr_above_fr = lambda ds: VMAX(D1F, "srcc", dataset=ds, split="all", metric=NR + VLM, leak=False, source=HA) > VMAX(D1F, "srcc", dataset=ds, split="all", metric=FR, leak=False, source=HA)  # noqa: E731
    afine_in_floor = lambda: VMAX(D2F, "rate", metric="afine_all", kind="flaw_rate_diffusion_pairs") < floor("afine_all")  # noqa: E731

    def deep_above_pixel():
        q = _sel(D2F, kind="flaw_rate", metric=["lpips_alex", "dists", "psnr_y", "ssim_y"]).pivot(index="flaw", columns="metric", values="rate")
        return VDERIVED(f"{D2F} [kind=flaw_rate] for every flaw, the lower rate of LPIPS and DISTS minus the higher rate of PSNR and SSIM, smallest over the flaws, is above 0",
                        bool((q[["lpips_alex", "dists"]].min(axis=1) - q[["psnr_y", "ssim_y"]].max(axis=1)).min() > 0))
    L = "sec:discussion"
    a((L, "A-FINE has the highest SRCC of the FR metrics on SRIQA-Bench", "True", lambda: sr(S1, "afine_all") > VMAX(D1F, "srcc", dataset=S1, split="all", metric=FR, source=HA), "bool"))
    a((L, "A-FINE stays within its noise floor under every flaw on the 18 pairs of the floor", "True", afine_in_floor, "bool"))
    a((L, "LPIPS and DISTS each lie above their noise floor for at least one flaw", "True",
       lambda: VTRUE(D2F, "exceeds_floor", kind="flaw_rate_diffusion_pairs", metric="lpips_alex") > 0 and VTRUE(D2F, "exceeds_floor", kind="flaw_rate_diffusion_pairs", metric="dists") > 0, "bool"))
    a((L, "A-FINE, semantic sensitivity index", "0.379", lambda: V("D3_04_sensitivity_index.csv", "SSI", subset="keep_easy", metric="afine_all", variant="pooled", source="results/afine/d3_ssi.csv"), "3"))
    for m, v in (("lpips_alex", "0.089"), ("dists", "0.060")):
        a((L, f"semantic sensitivity index of {PRETTY_METRIC[m]}", v, lambda m=m: ssi(m), "3"))
    a((L, "number of SR models", "17", lambda: VCOUNT("M_01_models.csv"), "i"))
    a((L, "NR metrics and Q-Align have a higher SRCC than every FR metric on SRIQA-Bench", "True", lambda: nr_above_fr(S1), "bool"))
    for ds, v in ((S1, "False"), (DQ, "True"), (P, "False"), (MA, "False")):
        a((L, f"{ds}, the Holm-adjusted paired test separates the highest SRCC from every other metric", v,
           lambda ds=ds: VALL("D1_02_paired_tests.csv", "distinguishable_from_best_holm05", dataset=ds, test_family=C2FAM), "bool"))
    a((L, "DISRQAD, the metric that the paired tests separate from all others", "qalign",
       lambda: VDERIVED(f"D1_02_paired_tests.csv [dataset=disrqad, test_family={C2FAM}] distinct values of a, the metric with the highest SRCC",
                        ";".join(sorted(set(_sel("D1_02_paired_tests.csv", dataset=DQ, test_family=C2FAM).a)))), "set"))
    a((L, "SRIQA-Bench, PSNR-oriented methods behind the comparison of families", "two",
       lambda: V("D1_07_human_score_summary.csv", "n_methods", dataset=S1, split="all", group="psnr_oriented"), "w"))
    a((L, "smallest number of contents of a human-rated dataset", "30",
       lambda: VDERIVED(f"{IT} [all rows] smallest number of contents of a dataset", float(_sel(IT).groupby("dataset").content_id.nunique().min())), "i"))
    a((L, "largest number of contents of a human-rated dataset", "1,400",
       lambda: VDERIVED(f"{IT} [all rows] largest number of contents of a dataset", float(_sel(IT).groupby("dataset").content_id.nunique().max())), "i"))
    a((L, "models mismatched to the bicubic benchmark", "seven", lambda: VCOUNT("M_01_models.csv", degradation="mismatched"), "w"))
    a((L, "nine generative models, NR metrics that select worse than random", "four", nr_worse_g9, "w"))
    a((L, "four matched generative models, NR metrics that select worse than random", "musiq;niqe", lambda: VSET(D3F, "worse_than_random", "metric", split="test", pool=G4, metric=NR10, source=C5), "set"))
    a((L, "share of garbled non-words among the erroneous readings, in percent", "95", lambda: V(O, "share_garbled_non_words", model="all 17 models"), "p0"))
    a((L, "PSNR, SSIM and LR-consistency are anti-aligned with human opinion on SRIQA-Bench", "True",
       lambda: VMAX(D1F, "srcc", dataset=S1, split="all", metric=["psnr_y", "ssim_y", "lr_cons_psnr"], source=HA) < 0, "bool"))
    a((L, "NTIRE-25 winner changes, concentration 30, in percent of the weight draws", "17", lambda: V(F4, "value", analysis="prior_and_bootstrap", setting="dirichlet_alpha=30", quantity="p_winner_changes"), "p0"))
    a((L, "NTIRE-25 winner changes, flat prior, in percent of the weight draws", "42", lambda: V(F4, "value", analysis="prior_and_bootstrap", setting="dirichlet_alpha=1", quantity="p_winner_changes"), "p0"))
    a((L, "SRIQA-Bench, SRCC of LR-consistency", "-0.33", lambda: sr(S1, "lr_cons_psnr"), "2"))
    L = "sec:conclusion"
    a((L, "number of SR models", "17", lambda: VCOUNT("M_01_models.csv"), "i"))
    a((L, "number of human-rated datasets of the agreement analysis", "four", lambda: VDERIVED(f"{IT} [all rows] number of datasets", float(_sel(IT).dataset.nunique())), "w"))
    a((L, "the pixel-fidelity metrics are anti-aligned with human preference on SRIQA-Bench", "True", lambda: VMAX(D1F, "srcc", dataset=S1, split="all", metric=PIX, source=HA) < 0, "bool"))
    a((L, "NR metrics and Q-Align have a higher SRCC than every FR metric on SRIQA-Bench", "True", lambda: nr_above_fr(S1), "bool"))
    a((L, "the order is reversed on PIPAL, an FR metric not fitted on PIPAL has a higher SRCC than every NR and VLM metric not fitted on PIPAL", "True", lambda: not nr_above_fr(P), "bool"))
    a((L, "for every flaw LPIPS and DISTS reverse more comparisons than PSNR and SSIM", "True", deep_above_pixel, "bool"))
    a((L, "A-FINE stays within its noise floor", "True", afine_in_floor, "bool"))
    a((L, "A-FINE rates the one-glyph edit better than a matched corruption, upper bound of its index below 0.5", "True",
       lambda: V("D3_04_sensitivity_index.csv", "SSI_hi", subset="keep_easy", metric="afine_all", variant="pooled", source="results/afine/d3_ssi.csv") < 0.5, "bool"))
    a((L, "LPIPS and DISTS rate the edit better than a matched corruption, index below 0.5", "True", lambda: max(ssi("lpips_alex"), ssi("dists")) < 0.5, "bool"))
    a((L, "nine generative models, several NR metrics select worse than random", "True", lambda: nr_worse_g9() >= 2, "bool"))
    a((L, "the trust-gated score S4 has a lower SRCC than S0 on the SRIQA-Bench test split", "True",
       lambda: V(H5H, "srcc", dataset=S1, split="test", metric="S4_harm") < V(H5H, "srcc", dataset=S1, split="test", metric="S0_ntire"), "bool"))
    a((L, "metrics audited besides A-FINE", "29", lambda: VTRUE("M_02_metrics.csv", "counted_in_29"), "i"))
    a((L, "S4 with a similarity trust term, DINO-dense or CLIP, has a higher SRCC than S0 on the PIPAL test split", "True",
       lambda: min(V(H5H, "srcc", dataset=P, split="test", metric="S4_dino", source=HC), V(H5H, "srcc", dataset=P, split="test", metric="S4_clip"))
       > V(H5H, "srcc", dataset=P, split="test", metric="S0_ntire", source=HC), "bool"))
    return c


TABLE1_NAMES = {"PSNR": "psnr_y", "SSIM": "ssim_y", "LR-cons.": "lr_cons_psnr", "LPIPS": "lpips_alex", "DISTS": "dists", "PieAPP": "pieapp", "TOPIQ-FR": "topiq_fr",
                "NIQE": "niqe", "MUSIQ": "musiq", "MANIQA": "maniqa", "CLIP-IQA+": "clipiqa_plus", "TOPIQ-NR": "topiq_nr", "QualiCLIP": "qualiclip", "Q-Align": "qalign",
                "VLM judge": "judge_p_same", "NTIRE-25 score": "ntire25_img"}


def table1_claims(tex: str) -> list[tuple]:
    """Every number of the table of agreement with human opinion (tab:human), parsed from main.tex: SRCC with interval on all contents and SRCC on the test split."""
    dss = ["sriqa_bench", "disrqad", "pipal", "ma2017"]
    blk = tex[tex.index("\\label{tab:human}"):]
    blk = blk[: blk.index("\\end{tabular}")]
    out, n_rows = [], 0
    for line in blk.splitlines():
        cells = [x.strip() for x in line.strip().removesuffix("\\\\").split("&")]
        if len(cells) != 9:
            continue
        nm = re.sub(r"~?\\cite\{[^}]*\}", "", cells[0]).strip()
        if nm not in TABLE1_NAMES:
            continue
        n_rows += 1
        m = TABLE1_NAMES[nm]
        for k, ds in enumerate(dss):
            allc, test = norm_tex(cells[1 + 2 * k]), norm_tex(cells[2 + 2 * k])
            if allc == "n/a":
                assert test == "--", (nm, ds, test)
                out.append(("tab:human", f"{nm} on {ds}, a value exists", "False",
                            lambda m=m, ds=ds: VDERIVED(f"{D1F} [dataset={ds}, split=all, metric={m}, source={HA}] row exists",
                                                        len(_sel(D1F, dataset=ds, split="all", metric=m, source=HA)) == 1), "bool"))
                continue
            mo = re.fullmatch(r"(-?\d\.\d{3}) \[(-?\d\.\d{2}), (-?\d\.\d{2})\]", allc)
            assert mo, (nm, ds, allc)
            for col, v, f_ in (("srcc", mo.group(1), "3"), ("srcc_lo", mo.group(2), "2"), ("srcc_hi", mo.group(3), "2")):
                out.append(("tab:human", f"{nm} on {ds}, all contents, {col}", v, lambda m=m, ds=ds, col=col: sr(ds, m, col), f_))
            out.append(("tab:human", f"{nm} on {ds}, test split, srcc", test, lambda m=m, ds=ds: sr(ds, m, "srcc", "test"), "2"))
    assert n_rows == len(TABLE1_NAMES), f"table of agreement: parsed {n_rows} rows of {len(TABLE1_NAMES)}"
    return out


def strip_comments(tex: str) -> str:
    return "\n".join(re.sub(r"(?<!\\)%.*", "", ln) for ln in tex.splitlines())


def norm_tex(s: str) -> str:
    s = s.replace("\\%", "%").replace("$-$", "-").replace("$", "").replace("{,}", ",").replace("\\,", " ").replace("~", " ").replace("\u2212", "-")
    s = re.sub(r"\\textbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def tex_sections(tex: str) -> dict[str, tuple[str, str]]:
    """label -> (numbered title, normalised text) for the abstract, the sections and subsections and the table of agreement of main.tex.  Number macros are expanded."""
    tex = strip_comments(tex)
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^{}#]*(?:\{,\}[^{}#]*)*)\}", tex))
    for name in sorted(macros, key=len, reverse=True):
        tex = re.sub(r"\\" + name + r"(?![A-Za-z])(\\ |\{\})?", lambda _m, v=macros[name]: v + (" " if _m.group(1) else ""), tex)
    out = {}
    a0 = re.search(r"^\\dabstract\{", tex, flags=re.M).start()
    out["abstract"] = ("Abstract", norm_tex(tex[a0: tex.index("\\hypersetup", a0)]))
    body = tex[tex.index("\\begin{document}"):]
    heads = [(mo.start(), mo.group(1), mo.group(2), mo.group(3)) for mo in re.finditer(r"\\(section|subsection)\{([^}]*)\}\\label\{([^}]*)\}", body)]
    sec = sub = 0
    for i, (pos, kind, title, lab) in enumerate(heads):
        if kind == "section":
            sec, sub = sec + 1, 0
            num = f"{sec}"
        else:
            sub += 1
            num = f"{sec}.{sub}"
        end = heads[i + 1][0] if i + 1 < len(heads) else len(body)
        out[lab] = (f"Section {num} {norm_tex(title)}", norm_tex(body[pos:end]))
    tabs = re.findall(r"\\label\{(tab:[^}]*)\}", body)        # tables are numbered in the order of their captions in the source
    out["tab:human"] = (f"Table {tabs.index('tab:human') + 1} in " + out["sec:res-human"][0], out["sec:res-human"][1])
    return out


def ledger(article: Path) -> pd.DataFrame:
    tex = (article / "main.tex").read_text()
    secs = tex_sections(tex)
    spec = claims() + table1_claims(strip_comments(tex))
    rows = []
    for k, (loc, stmt, printed, fn, fm) in enumerate(spec, 1):
        TRACE.clear()
        val = fn()
        got = fmt(val, fm.lower())
        if fm == "W":                                   # number word at the start of a sentence
            got = got.capitalize()
        title, text = secs[loc]
        if fm in ("bool", "set"):
            found = "not applicable"
        else:
            pat = (r"\b" + re.escape(printed) + r"\b") if fm.lower() in ("w", "o") else (r"(?<![0-9.])" + re.escape(printed) + r"(?![0-9])")
            found = "yes" if re.search(pat, text) else "no"
        rec = float(val) if isinstance(val, (int, float, np.floating, np.integer)) and not isinstance(val, (bool, np.bool_)) else np.nan
        ok, note = got == printed, ""
        if not ok and fm[0] in "0123456789pa" and np.isfinite(rec):
            scale, dec = (100.0, int(fm[1:])) if fm[0] == "p" else (1.0, int(fm[1:]) if fm[0] == "a" else int(fm))
            x = abs(rec) * scale if fm[0] == "a" else rec * scale
            if abs(abs(x - float(printed)) - 0.5 * 10 ** -dec) < 1e-9:
                ok, note = True, "the value lies exactly halfway between two printed values, and the article rounds it the other way"
        rows.append(dict(claim_id=f"C{k:03d}", location=title, statement=stmt, printed_value=printed, recomputed_value=rec, recomputed_display=got,
                         matches=bool(ok), rounding_note=note, printed_value_found_in_section=found, evidence=" ; ".join(TRACE)))
    return pd.DataFrame(rows)


# ================================================================================================================ synthesis: judge summary, item flow, hypotheses
def part_judge_summary():
    js = json.loads((RESULTS / "vlm_iqa_judge_textprobe_summary.json").read_text())
    rows = [dict(quantity=k, value=float(v)) for k, v in js.items() if isinstance(v, (int, float))]
    rows += [dict(quantity=f"mean_p_same_{k}", value=float(v)) for k, v in js["mean_p_same_by_variant"].items()]
    rows += [dict(quantity=f"median_p_same_{k}", value=float(v)) for k, v in js["median_p_same_by_variant"].items()]
    rows += [dict(quantity=f"auroc_category_{k}", value=float(v["auroc"])) for k, v in js["auroc_by_category"].items()]
    rows += [dict(quantity=f"n_test_images_category_{k}", value=float(v["n_ids"])) for k, v in js["auroc_by_category"].items()]
    rows += [dict(quantity=f"auroc_letter_height_{k}", value=float(v)) for k, v in js["auroc_by_letter_height_tercile"].items()]
    rows.append(dict(quantity="n_test_images", value=float(js["meta"]["n_ids"])))
    emit("D3_12_judge_edit_summary.csv", pd.DataFrame(rows), "D3 semantic errors", "VLM judge on the edit pairs",
         "The VLM judge on the edit pairs of the 306 test images of the probe, computed from p_same at full precision. The values of p_same in "
         "D3_03_edit_metric_values.csv are rounded to five decimals, which ties the edit and the shifted version of tp_0506 there, so the share for the shift "
         "computed from that file is 99.67 percent instead of 100 percent.", "results/vlm_iqa_judge_textprobe_summary.json",
         dict(quantity="paired_acc_sem_lower_than_X = share of test images whose edit has a lower p_same than the version with corruption X; auroc_sem_vs_X = area under "
                        "the ROC curve of p_same between the edits and the versions with corruption X; frac_sem_p_gt_0.5 and frac_benign_p_gt_0.5 = share of edits and of "
                        "corrupted versions with p_same above 0.5; mean_p_same_X and median_p_same_X per version; auroc_category_X and auroc_letter_height_X by "
                        "category and letter-height tercile", value="value"))


def part_item_flow():
    it = TABLES["D1_04_item_metric_values.csv"]
    pr = TABLES["D3_01_probe_items.csv"]
    bm = TABLES["H1_01_benchmark_per_image.csv"]
    fc = TABLES["D2_03_flip_counts_per_image.csv"]
    ag = TABLES[D1F]
    rows = []

    def f(analysis, step, n, unit, note, source):
        rows.append(dict(analysis=analysis, step=step, n=int(n), unit=unit, note=note, file=source))
    nb = TABLES["M_03_datasets.csv"]
    f("benchmark", "01 HR images of the five benchmarks", nb[nb.role.str.startswith("benchmark")].n_images_total.sum(), "images", "Set5 5, Set14 14, BSD100 100, Urban100 100, DIV2K validation 100", "M_03_datasets.csv")
    f("benchmark", "02 core images run by all 17 models", bm.groupby(["dataset", "image_id"]).ngroups, "images", "all of Set5 and Set14 and the first 40 images by file name of BSD100, Urban100 and DIV2K", "H1_01_benchmark_per_image.csv")
    f("benchmark", "03 SR outputs on the core images", len(bm), "outputs", "17 models times 139 images", "H1_01_benchmark_per_image.csv")
    f("benchmark", "04 core images with NRQM and PI", bm[bm.in_lite_subset].groupby(["dataset", "image_id"]).ngroups, "images", "NRQM and PI are slow and were run on a subset", "H1_01_benchmark_per_image.csv")
    f("benchmark", "05 models with NRQM and PI", bm[bm.in_lite_subset].model.nunique(), "models", "", "H1_01_benchmark_per_image.csv")
    f("H1", "01 NR metrics of the criterion", int(TABLES[H1F].nr_metric_of_h1.sum()), "metrics", "NR metrics evaluated on every core image", H1F)
    f("H1", "02 diffusion models run with a second seed", TABLES["H1_04_seed_stability_per_image.csv"].model.nunique(), "models", "LDM-SR, SD-x4, ResShift, OSEDiff and SeeSR", "H1_04_seed_stability_per_image.csv")
    for ds in D1_DATASETS:
        g = it[it.dataset == ds]
        f("D1", f"{ds} 01 rated SR images analysed", len(g), "items", "ground-truth images are not analysed", "D1_04_item_metric_values.csv")
        f("D1", f"{ds} 02 contents", g.content_id.nunique(), "contents", "", "D1_04_item_metric_values.csv")
        f("D1", f"{ds} 03 development contents", g[g.split == "dev"].content_id.nunique(), "contents", "split by content with a fixed seed", "D1_04_item_metric_values.csv")
        f("D1", f"{ds} 04 test contents", g[g.split == "test"].content_id.nunique(), "contents", "", "D1_04_item_metric_values.csv")
        f("D1", f"{ds} 05 metric variants evaluated", int(((ag.dataset == ds) & (ag.split == "all") & (ag.source == HA)).sum()), "metrics", "including leakage controls and composites", D1F)
    fr_ = fc[fc.kind == "flaw_rate"]
    nfm = TABLES["D2_02_fr_values_per_image.csv"].model.nunique()
    f("D2", "01 models of the flaw experiment", nfm, "models", "Bicubic, EDSR, SwinIR-M, HAT-L, ESRGAN, Real-ESRGAN, SwinIR-GAN, LDM-SR, SD-x4 and SeeSR", "D2_02_fr_values_per_image.csv")
    f("D2", "02 models after dropping the interpolation baseline", nfm - 1, "models", "", "D2_03_flip_counts_per_image.csv")
    f("D2", "03 cross-family model pairs of the reversal rate", int(fr_.n_model_pairs.iloc[0]), "pairs", "regression-GAN, regression-diffusion and GAN-diffusion", "D2_03_flip_counts_per_image.csv")
    f("D2", "04 model pairs of the noise floor", int(fc[fc.kind == "seed_noise_floor_flaw_models"].n_model_pairs.iloc[0]), "pairs", "LDM-SR, SD-x4 and SeeSR with the six non-diffusion models", "D2_03_flip_counts_per_image.csv")
    f("D2", "05 images", fc.groupby(["dataset", "image_id"]).ngroups, "images", "core images", "D2_03_flip_counts_per_image.csv")
    f("D2", "06 flaws", fr_.flaw.nunique(), "flaws", "", "D2_01_flaw_definitions.csv")
    f("D3", "01 probe images", len(pr), "images", "", "D3_01_probe_items.csv")
    f("D3", "02 development images", (pr.split == "dev").sum(), "images", "split by string family", "D3_01_probe_items.csv")
    f("D3", "03 test images", (pr.split == "test").sum(), "images", "", "D3_01_probe_items.csv")
    f("D3", "04 ground truth read exactly by EasyOCR and PP-OCR", pr.in_selection_analysis.sum(), "images", "images of the OCR-grounded analysis", "D3_01_probe_items.csv")
    f("D3", "05 of these on the test split", (pr.in_selection_analysis & (pr.split == "test")).sum(), "images", "the selection results of the article", "D3_01_probe_items.csv")
    f("D3", "06 SR outputs per image", TABLES["D3_07_sr_metric_values.csv"].model.nunique(), "outputs", "", "D3_07_sr_metric_values.csv")
    f("D3", "07 pairs of a correct and a wrong output on the test split", V("D3_09_detection_summary.csv", "n_pairs", split="test", metric="psnr_y"), "pairs", "CER of 0 against a CER of at least 0.25", "D3_09_detection_summary.csv")
    f("D3", "08 edit pairs generated", len(TABLES["D3_02_edit_pairs.csv"]), "pairs", "one per probe image", "D3_02_edit_pairs.csv")
    f("D3", "09 usable edit pairs", pr.edit_pair_usable.sum(), "pairs", "re-rendered ground truth identical to the probe image", "D3_02_edit_pairs.csv")
    f("D3", "10 edit pairs of the primary sensitivity index", pr.in_primary_ssi.sum(), "pairs", "EasyOCR reads the ground truth and every corruption as the text and the edit as the edited text", "D3_02_edit_pairs.csv")
    f("D4", "01 models ranked by the NTIRE-25 score", len(TABLES["D4_01_ntire_terms.csv"]), "models", "", "D4_01_ntire_terms.csv")
    f("D4", "02 terms of the score", len(TERMS), "terms", "", "D4_01_ntire_terms.csv")
    f("D4", "03 weight draws of the flat prior", len(TABLES["D4_02_weight_draws.csv"]), "draws", "numpy default_rng(0)", "D4_02_weight_draws.csv")
    f("H5", "01 candidate scores", 6, "scores", "S0 to S5, with five ablations and the three blocks", "H5_01_candidates_human.csv")
    TRACE.clear()
    emit("00_item_flow.csv", pd.DataFrame(rows), "synthesis", "Flow of items through the analyses",
         "How many images, items, contents, pairs and models enter each analysis, step by step, with the file of this package in which the count can be checked.",
         "this package", dict(analysis="analysis", step="step, numbered in order", n="count", unit="unit of the count", note="what defines the step",
                              file="file of this package in which the count can be checked"))


def part_hypotheses(led: pd.DataFrame):
    def cid(*parts):
        ids = []
        for p_ in parts:
            m = led[led.statement.str.contains(p_, regex=False)]
            assert len(m) >= 1, p_
            ids += list(m.claim_id)
        return ";".join(dict.fromkeys(ids))
    S1 = "sriqa_bench"
    nr = _sel(H1F, nr_metric_of_h1=True)
    rows = []

    def h(hyp, role, item, result, outcome, ids, files):
        rows.append(dict(hypothesis=hyp, role=role, evidence=item, result=result, outcome=outcome, claim_ids=ids, files=files))
    h("H1", "statement", "PSNR and SSIM rank PSNR-oriented models above GAN and diffusion models whereas NR metrics rank them the other way", "", "", "", "")
    h("H1", "pre-specified criterion", "Kendall tau between the PSNR ranking and each NR ranking negative with an interval excluding zero for the majority of the NR metrics, images resampled",
      f"{int(nr.image_boot_excludes_0_negative.sum())} of {len(nr)} NR metrics", "met", cid("image-bootstrap interval lies below zero"), H1F)
    h("H1", "robustness, exploratory", "the same criterion with the models resampled", f"{int(nr.model_boot_excludes_0_negative.sum())} of {len(nr)} NR metrics", "not met",
      cid("model-bootstrap interval lies below zero"), H1F)
    h("H1", "robustness, exploratory", "negative point estimate on the nine matched models", f"{int((nr.tau_matched9 < 0).sum())} of {len(nr)} NR metrics", "not met",
      cid("negative tau on the nine matched models", "turn positive on the nine matched models"), H1F)
    h("H1", "robustness", "second sampling seed of the five diffusion models", "Kendall tau of at least 0.985 between the rankings of seven metrics", "rankings stable",
      cid("seed-1 and seed-2"), "H1_04_seed_stability_per_image.csv")
    h("H1", "verdict", "", "", "supported for the NR block under the full set of 17 models and not robust to model selection", "", "")
    h("H2", "statement", "flaws in the reference change FR model rankings, NR metrics are unaffected, and ground truths of low NR quality shift FR scores", "", "", "", "")
    h("H2", "evidence", "mixture flaw, reversal rate of LPIPS and DISTS against the noise floor",
      f"{fl('lpips_alex', 'mix'):.3f} and {fl('dists', 'mix'):.3f} against floors of {floor('lpips_alex'):.3f} and {floor('dists'):.3f}", "above the floor",
      cid("mixture flaw, reversal rate of LPIPS", "mixture flaw, reversal rate of DISTS"), D2F)
    for m in ("lpips_alex", "dists", "psnr_y", "ssim_y", "S0", "afine_all"):
        q = _sel(D2F, metric=m, kind="flaw_rate_diffusion_pairs")
        k = int((q.exceeds_floor == True).sum())  # noqa: E712
        h("H2", "evidence", f"flaws for which {PRETTY_METRIC[m]} lies above its noise floor on the same 18 pairs", f"{k} of {len(q)} flaws",
          "most flaws" if k > len(q) / 2 else "few flaws" if k else "no flaw", cid(f"flaws for which {PRETTY_METRIC[m]} lies above"), D2F)
    h("H2", "evidence", "NR metrics under flawed references", "the naturalness block flips no comparison", "unaffected by construction", cid("naturalness block N flips no comparison"), D2F)
    h("H2", "evidence", "natural variation of the NR quality of the ground truth",
      f"mean Spearman correlation with the LPIPS and DISTS scores of {VMEAN('D2_08_natural_strata.csv', 'spearman_gtquality_vs_score', metric='lpips_alex'):.3f} and "
      f"{VMEAN('D2_08_natural_strata.csv', 'spearman_gtquality_vs_score', metric='dists'):.3f}", "no visible effect on LPIPS and DISTS", cid("NR quality of the ground truth"),
      "D2_08_natural_strata.csv")
    h("H2", "evidence", "ground truth not best-rated in human data", "6.0 to 45.2 percent of the contents of the RQI study and 40 percent on SRIQA-Bench", "reference bias depends on the data",
      cid("ground truth is not best-rated"), "D2_07_human_ground_truth_evidence.csv")
    h("H2", "qualification", "realism of the flaws", "no flaw lies inside the natural range of clean ground truths for all three NR metrics", "the flaws are harsher than typical defects",
      cid("natural range"), "D2_09_flaw_realism.csv")
    h("H2", "verdict", "", "", "supported in part", "", "")
    h("H3", "statement", "LPIPS, DISTS, NR metrics and CLIP-IQA do not track semantic correctness", "", "", "", "")
    pa = _sel(D3F, split="test", pool="all17", metric=NR10, source=C5)
    h("H3", "pre-specified criterion", "NR metrics have a semantic sensitivity index and a pairwise accuracy not significantly above 0.5",
      f"{int((pa.pair_lo > 0.5).sum())} of 10 NR metrics have a pairwise-accuracy interval above 0.5", "not met", cid("pairwise-accuracy interval lies above 0.5"), D3F)
    h("H3", "evidence", "FR and similarity metrics against the one-glyph edit at matched pixel error", "indices of 0.009 to 0.089 for SSIM, FSIM, DINOv2, LPIPS-VGG, LPIPS and DISTS",
      "the edit is rated better than the corruption", cid("index of SSIM, FSIM", "index of that group", "semantic sensitivity index of LPIPS", "semantic sensitivity index of DISTS"),
      "D3_04_sensitivity_index.csv")
    for pool, nm in (("generative_all", "nine generative models"), ("matched_gen4", "four matched generative models"), ("matched10", "ten matched models")):
        w = _sel(D3F, split="test", pool=pool, metric=NR10, source=C5)
        ww = w[w.worse_than_random == True]  # noqa: E712
        h("H3", "evidence", f"NR metrics that select worse than random, {nm}", ";".join(sorted(ww.metric)), f"{len(ww)} of 10",
          cid(f"{nm}, NR metrics that select worse than random"), D3F)
    h("H3", "evidence", "MANIQA selects better than random", "in the pools of all 17 models, the nine generative models and the four matched generative models", "three of four pools",
      cid("MANIQA selects better than random"), D3F)
    h("H3", "qualification", "comparison with the unedited text", "indices of the NR metrics from 0.468 to 0.555", "a weak control, without weight in the verdict", cid("against the unedited text"),
      "D3_04_sensitivity_index.csv")
    h("H3", "verdict", "", "", "partially supported", "", "")
    h("H4", "statement", "the equal-weight NTIRE-style composite changes its ranking under re-weighting and re-normalisation, and arithmetic composites let naturalness offset semantic errors",
      "", "", "", "")
    T4 = "D4_01_ntire_terms.csv"
    h("H4", "evidence", "gap between the two best models of the NTIRE-25 score", f"{V(T4, 'score_official', model='esrgan') - V(T4, 'score_official', model='seesr'):.3f}", "near-tie",
      cid("gap of the official aggregation"), T4)
    h("H4", "evidence", "winner changes under Dirichlet weight draws", "17.2 to 42.1 percent of the draws, depending on the prior", "the ranking is sensitive",
      cid("winner changes"), "D4_03_fragility_results.csv")
    h("H4", "evidence", "winner changes under an image bootstrap at equal weights", "12.6 percent of the resamples", "the ranking is sensitive", cid("image bootstrap at equal weights"),
      "D4_03_fragility_results.csv")
    wm = V("D4_04_winner_margin.csv", "weight_to_move", competitor="seesr")
    h("H4", "evidence, exploratory", "smallest shift of weight between terms that makes SeeSR the winner", f"{100 * wm:.1f} percent of the total weight", "small", "", "D4_04_winner_margin.csv")
    h("H4", "evidence on compensation", "selection CER of the composite against random selection and PSNR", "0.034 against 0.055 and 0.001", "compensation not tested directly",
      cid("selection CER of the composite"), "H5_02_candidates_textprobe.csv")
    h("H4", "verdict", "", "", "supported for ranking sensitivity, compensation not tested", "", "")
    H5H = "H5_01_candidates_human.csv"
    s4 = V(H5H, "srcc", dataset=S1, split="test", metric="S4_harm", source="results/composite_human.csv")
    s0 = V(H5H, "srcc", dataset=S1, split="test", metric="S0_ntire", source="results/composite_human.csv")
    h("H5", "statement", "a non-compensatory trust-gated score improves hallucination detection or human alignment over the arithmetic composite", "", "", "", "")
    h("H5", "criterion 1", "S4 loses no more human agreement than the half-width of the interval of S0, SRIQA-Bench test split", f"SRCC {s4:.3f} against {s0:.3f}", "not met",
      cid("SRIQA-Bench test split, SRCC of S4_harm", "SRIQA-Bench test split, SRCC of S0_ntire"), H5H)
    h("H5", "criterion 2", "S4 selects with a lower CER than S0, paired interval excluding zero", "0.029 with an interval from 0.016 to 0.045", "met", cid("S0 minus S4"),
      "D3_10_paired_selection_differences.csv")
    h("H5", "criterion 3", "lower weight fragility than S0", "the harmonic mean has no weights", "met by construction", "", "")
    h("H5", "criterion 4", "smaller reversal rate under flawed references than the FR terms", "S4 was not run against flawed references", "not assessed", "", "")
    h("H5", "qualification", "the trust term is not special", "PSNR alone selects with 0.001 and CLIP-sim with 0.004, and CLIP-sim as trust term gives the same loss of agreement",
      "", cid("PSNR alone", "CLIP similarity alone", "S4 with CLIP similarity"), "H5_01_candidates_human.csv;H5_02_candidates_textprobe.csv")
    h("H5", "verdict", "", "", "not supported as a scalar score", "", "")
    emit("00_hypothesis_evidence.csv", pd.DataFrame(rows), "synthesis", "Evidence per hypothesis",
         "For each of the five hypotheses its statement, the pre-specified criterion, the evidence for and against it, the outcome and the verdict of the article, with "
         "the claims of 00_claims_ledger.csv that hold the numbers and the files they come from.", "this package",
         dict(hypothesis="H1 to H5", role="statement, pre-specified criterion, evidence, robustness, qualification or verdict", evidence="what is tested or shown",
              result="result", outcome="outcome against the criterion, or the verdict of the article", claim_ids="claims of 00_claims_ledger.csv, separated by semicolons",
              files="files of this package with the numbers, separated by semicolons"))


def part_synthesis(article: Path):
    print("S. synthesis", flush=True)
    part_judge_summary()
    part_item_flow()
    led = ledger(article)
    bad = led[~led.matches]
    nf = led[led.printed_value_found_in_section == "no"]
    print(f"  claims: {len(led)}, matching {int(led.matches.sum())}, printed value not found in its section {len(nf)}", flush=True)
    with pd.option_context("display.width", 250, "display.max_colwidth", 90):
        if len(bad):
            print(bad[["claim_id", "location", "statement", "printed_value", "recomputed_display"]].to_string())
        if len(nf):
            print(nf[["claim_id", "location", "statement", "printed_value"]].to_string())
    check("claims of the article recomputed from the package files that differ from the printed value after rounding", [len(bad)], [0], tol=0,
          note=f"{len(led)} claims, see 00_claims_ledger.csv")
    check("printed values of the claim ledger that do not occur in the section of main.tex they are assigned to", [len(nf)], [0], tol=0)
    emit("00_claims_ledger.csv", led, "synthesis", "Claim ledger",
         "Numbers and statements of the article, each recomputed from the CSV files of this package and compared with the value printed in the article after the "
         "rounding of the article. The column evidence names the file, the rows and the column behind each value, and every number of the table of agreement with "
         "human opinion is included.", "this package and article/main.tex",
         dict(claim_id="identifier of the claim", location="section or table of the article", statement="what the number or statement says",
              printed_value="value as printed in the article, True or False for a statement, a list separated by semicolons for a set",
              recomputed_value="value recomputed from the package before rounding, empty for a statement or a set", recomputed_display="recomputed value rounded as in the article",
              matches="True if recomputed_display equals printed_value, or if the value lies exactly halfway between two printed values",
              rounding_note="remark on a value that lies exactly halfway between two printed values", printed_value_found_in_section="yes if the printed value occurs in the text of that section of main.tex, "
              "not applicable for a statement or a set", evidence="file, row filter and column from which the value is recomputed"))
    part_hypotheses(led)


# ================================================================================================================ output
PART_ORDER = ["synthesis", "design", "benchmark and H1", "D1 human agreement", "D2 reference flaws", "D3 semantic errors", "D4 composite fragility", "H5 candidate scores", "R robustness"]


def readme(article_title: str) -> str:
    groups: dict[str, list] = {}
    for f in FILES:
        groups.setdefault(f["part"], []).append(f)
    unknown = set(groups) - set(PART_ORDER)
    assert not unknown, unknown
    L = ["Supplementary Data S1", "", "Article", f"  {article_title}", "",
         "Content",
         "  This package holds the evidence behind the article as CSV files. Each file is described column by column in 00_data_dictionary.csv and listed with its",
         "  size and SHA-256 checksum in 00_file_manifest.csv. The file 00_claims_ledger.csv recomputes the numbers of the article from these files and names for",
         "  each number the file, the rows and the column it comes from. The file 00_package_validation.csv lists every comparison of a recomputed value with the",
         "  stored result of the code release, and 00_hypothesis_evidence.csv gathers the evidence on each hypothesis.", "",
         "Conventions",
         "  Files are comma-separated UTF-8 text with one header row. An empty cell means that the value does not exist, for example for a metric that was not run.",
         "  Metric values are raw values. M_02_metrics.csv gives the direction of each metric, and the analyses orient every metric so that higher is better.",
         "  Intervals are 95 percent percentile bootstrap intervals. The number of resamples and the seed are given in the file or in its description.",
         "  Model keys are explained in M_01_models.csv, metric keys in M_02_metrics.csv and datasets in M_03_datasets.csv.",
         "  Files marked exploratory hold analyses that were not in the analysis plan and were added with this package.", "",
         "Not included",
         "  Images of the benchmarks and of the human-rated datasets, SR outputs, human opinion scores and model weights are not included, because their licences do",
         "  not allow redistribution. D1_04_item_metric_values.csv names every rated image by its file name in the public dataset, so that joining it with the",
         "  opinion scores obtained from the dataset owners reproduces the agreement results. The images of the text probe are regenerated by the code release.", "",
         "Files"]
    for g in PART_ORDER:
        if g not in groups:
            continue
        L.append(f"  {g}")
        for f in sorted(groups[g], key=lambda x: x["file"]):
            L.append(f"    {f['file']}{' (exploratory)' if f['exploratory'] else ''}")
            L.append(f"      {f['title']}")
    L += ["", "Licence",
          "  The files of this package are derived results released under the Creative Commons Attribution 4.0 International licence (CC BY 4.0).",
          "  Identifiers of third-party images are file names of the public datasets, whose terms continue to apply to the images.", "",
          "Reproduction",
          "  The package is written by code/make_supplementary_data.py of the code release from the result files of the release, and the script stops if any",
          "  recomputation in 00_package_validation.csv differs from the stored value by more than its tolerance.", ""]
    return "\n".join(L)


def finish(zip_path: Path | None, article_title: str):
    vc = pd.DataFrame(CHECKS)
    vc.insert(0, "check_id", [f"V{i:02d}" for i in range(1, len(vc) + 1)])
    emit("00_package_validation.csv", vc, "synthesis", "Validation of the package",
         "Every comparison of a value recomputed from the files of this package, or from the licensed opinion scores, with the stored result of the code release, "
         "with the largest absolute difference and the tolerance.", "this script",
         dict(check_id="identifier of the check", check="what is recomputed and against which stored file", n_values="number of values compared",
              max_abs_difference="largest absolute difference", tolerance="tolerance", passed="True if the difference is within the tolerance", note="remark"))
    man_cols = ["file", "part", "title", "description", "exploratory", "rows", "columns", "bytes", "sha256", "derived_from"]
    DICT.extend([dict(file="00_data_dictionary.csv", column=c, type="text", description=d_) for c, d_ in
                 (("file", "file of this package"), ("column", "column of the file"), ("type", "integer, number, boolean or text"), ("description", "meaning of the column"))])
    DICT.extend([dict(file="00_file_manifest.csv", column=c, type="text", description=d_) for c, d_ in zip(man_cols, (
        "file of this package", "part of the article the file belongs to", "title", "content of the file", "True if the file holds an analysis that was not in the analysis plan",
        "data rows", "columns", "size in bytes, empty for the manifest itself", "SHA-256 checksum of the file, empty for the manifest itself",
        "result files of the code release from which the file is derived"))])
    FILES.append(dict(file="00_data_dictionary.csv", part="synthesis", title="Data dictionary", description="Every column of every file with its type and meaning.",
                      exploratory=False, sources="this script"))
    FILES.append(dict(file="00_file_manifest.csv", part="synthesis", title="File manifest", description="Every file of the package with its size and checksum.",
                      exploratory=False, sources="this script"))
    FILES.append(dict(file="README.txt", part="synthesis", title="Read me", description="Overview of the package.", exploratory=False, sources="this script"))
    pd.DataFrame(DICT).to_csv(OUT / "00_data_dictionary.csv", index=False, lineterminator="\n")
    (OUT / "README.txt").write_text(readme(article_title))
    files = sorted(FILES, key=lambda f: (PART_ORDER.index(f["part"]), f["file"]))
    man = []
    for f in files:
        p = OUT / f["file"]
        if f["file"] == "00_file_manifest.csv":
            man.append(dict(file=f["file"], part=f["part"], title=f["title"], description=f["description"], exploratory=False, rows=len(files), columns=len(man_cols),
                            bytes=None, sha256="", derived_from=f["sources"]))
            continue
        csv = p.suffix == ".csv"
        man.append(dict(file=f["file"], part=f["part"], title=f["title"], description=f["description"], exploratory=bool(f["exploratory"]),
                        rows=(sum(1 for _ in open(p)) - 1) if csv else None, columns=len(pd.read_csv(p, nrows=0).columns) if csv else None,
                        bytes=p.stat().st_size, sha256=hashlib.sha256(p.read_bytes()).hexdigest(), derived_from=f["sources"]))
    mf = pd.DataFrame(man, columns=man_cols)
    for c in ("rows", "columns", "bytes"):
        mf[c] = mf[c].astype("Int64")
    mf.to_csv(OUT / "00_file_manifest.csv", index=False, lineterminator="\n")
    total = sum(p.stat().st_size for p in OUT.iterdir())
    print(f"package: {len(list(OUT.iterdir()))} files, {total / 1e6:.1f} MB", flush=True)
    if zip_path:
        zip_path.unlink(missing_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for p in sorted(OUT.iterdir()):
                z.write(p, arcname=f"{zip_path.stem}/{p.name}")
        print(f"zip: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)", flush=True)


def main(argv=None) -> int:
    global OUT
    ap = argparse.ArgumentParser(description="Builds Supplementary Data S1 of the article.")
    ap.add_argument("--out", default=str(ROOT / "supplementary_data"), help="output folder; its CSV and TXT files are replaced")
    ap.add_argument("--zip", default="", help="optional zip file of the package")
    ap.add_argument("--article", default=str(ROOT.parent / "article"), help="folder with main.tex, for the claim ledger")
    a = ap.parse_args(argv)
    OUT = Path(a.out)
    article = Path(a.article)
    if not (article / "main.tex").is_file():
        raise SystemExit(f"main.tex not found in {article}")
    OUT.mkdir(parents=True, exist_ok=True)
    for p in OUT.iterdir():
        if p.is_file() and p.suffix in (".csv", ".txt"):
            p.unlink()
    mo = re.search(r"^\\dtitle\{(.*)\}\s*$", (article / "main.tex").read_text(), flags=re.M)
    title = mo.group(1) if mo else ""
    part_design()
    part_bench()
    part_d1()
    part_d2()
    part_d3()
    part_d4()
    part_h5()
    part_robust()
    part_datasets()
    part_synthesis(article)
    finish(Path(a.zip) if a.zip else None, title)
    return 0


if __name__ == "__main__":
    sys.exit(main())
