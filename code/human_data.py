"""human_data.py -- unified loaders for the HUMAN-RATED super-resolution quality datasets.

Owner: HUMAN-DATA agent.  Import it; do not edit it (tell the owner / lead if something is missing).

Why this file exists
--------------------
The paper needs metric-vs-human agreement (SRCC / KRCC / PLCC, pairwise accuracy) on SR outputs.  Every dataset
below has its own folder layout and its own score scale; each `load_<name>()` returns ONE tidy
`pandas.DataFrame` with the same columns so that metric code never needs to know the layout:

    id           unique, stable row id ("<dataset>/<...>")
    dataset      dataset key (sriqa_bench | pipal | rqi | disrqad | ma2017)
    ref_path     path of the reference / ground-truth image, or None  (nullable; FR metrics need it)
    dist_path    path of the image that humans rated (the SR output)
    mos          human score, HIGHER = BETTER in every dataset (original scale: see `mos_scale`)
    mos_scale    one-line description of the original scale / normalisation of `mos`
    group        'psnr_oriented' | 'gan' | 'diffusion' | 'other'  (+ 'reference' for rated GT rows when requested)
    method       SR method / distortion label as published (see per-loader notes)
    content_id   id of the CONTENT (reference image / scene); splits and bootstraps must be done over this
    split        'dev' (40 % of the contents) | 'test' (60 %)  -- deterministic, see `assign_split`
    + dataset specific extras (subtype, lr_path, scale, is_gt, ...)

Dev/test discipline (brief, section 4): tune anything ONLY on split == 'dev'; report on split == 'test'.
Splits are made over CONTENTS (never over rows), stratified with a content-level covariate, with the fixed seed
`SPLIT_SEED`; `describe(df)` prints the family balance across the splits.

IMPORTANT caveats that apply to all loaders
-------------------------------------------
* `mos` is NOT comparable across datasets and, for SRIQA-Bench / RQI, not even across contents (they are
  per-content normalised: min-max resp. zero-mean Thurstone).  Use within-content statistics (mean per-content SRCC)
  and/or pooled statistics with the caveats in docs/human_data_report.md.
* Images are only referenced by path (never copied into the project).  Datasets live in HUMAN (= $SCR/human).
* No image of these datasets may be redistributed (see the licence table in the report).
* Leakage: several metrics were trained on these datasets (PIPAL: maniqa-pipal, topiq_fr-pipal, ahiq, RQI;
  Ma 2017: NRQM, PI; see report).  `leakage_table()` lists them -- do not evaluate those on those data
  without flagging them.

Typical use
-----------
    import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from human_data import load_sriqa_bench, load_pipal, load_rqi, load_disrqad, load_ma2017, describe
    df = load_sriqa_bench();  describe(df);  dev = df[df.split == "dev"]
"""
from __future__ import annotations
import sys

import json
import os
import re
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------------------------------------------
# Paths / constants
# ----------------------------------------------------------------------------------------------------------------
HUMAN = Path(os.environ.get("SRQ_HUMAN_DIR", str(Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1])) / "workdir") + "/human"))
SPLIT_SEED = 1234          # fixed seed of every dev/test split in this file
DEV_FRAC = 0.40            # fraction of CONTENTS that go to 'dev'
GROUPS = ("psnr_oriented", "gan", "diffusion", "other")
CORE_COLS = ["id", "dataset", "ref_path", "dist_path", "mos", "mos_scale", "group", "method", "content_id", "split"]

# Training-data overlap of metrics with the datasets (evaluating a metric on data it was trained on leaks).
# `evidence` says where the statement comes from; "pyiqa source" = read in the installed pyiqa 0.1.14.1 (archs/*.py,
# default_model_configs.py); "paper" = read in the cited paper; UNVERIFIED = not checked.
LEAKAGE = [
    # dataset, metric (pyiqa name or model), relation, evidence
    ("pipal", "maniqa-pipal", "TRAINED on PIPAL (NTIRE-2021 winner weights MANIQA_PIPAL)", "pyiqa source: maniqa_arch default_model_urls['pipal']"),
    ("pipal", "topiq_fr-pipal", "TRAINED on PIPAL (CFANet FR, model_name cfanet_fr_pipal_res50)", "pyiqa source: default_model_configs"),
    ("pipal", "ahiq", "TRAINED on PIPAL (AHIQ_vit_p8_epoch33 'pipal' weights)", "pyiqa source: ahiq_arch default_model_urls['pipal']"),
    ("pipal", "rqi (CVC-Color/rqi, rqi_weights.pt)", "TRAINED on PIPAL (+ Kadid-10k, PieAPP per the paper; 8:2 scene split)", "repo README notice + arXiv 2503.13074 HTML"),
    ("pipal", "topiq_fr, wadiqam_fr, maniqa-kadid", "trained on KADID-10k, not PIPAL (no direct overlap)", "pyiqa source: default_model_configs"),
    ("pipal", "NRQM / PI", "no overlap with PIPAL; PIPAL paper reports them as weak on GAN SR", "n/a"),
    ("rqi", "rqi", "authors' own metric, trained on PIPAL (not on this study); data = authors' test bed", "repo README + paper"),
    ("rqi", "maniqa-pipal / topiq_fr-pipal / ahiq", "PIPAL-trained; PIPAL crops come from DIV2K-train/Flickr2K, the DIV2K-VAL contents here are different images", "PIPAL paper (reference-image collection)"),
    ("sriqa_bench", "DSR-IQA (visualprior/DSR-IQA)", "fine-tuned on SRIQA-Bench -> do not evaluate", "DISRQAD dataset card"),
    ("sriqa_bench", "A-FINE", "designed together with SRIQA-Bench (its test set); training data = DiffIQA + public IQA sets (UNVERIFIED which)", "A-FINE paper/README"),
    ("sriqa_bench", "rqi", "zero-shot test only (repo script scripts/test_SRIQA.py)", "repo"),
    ("disrqad", "musiq, liqe, dbcnn, cnniqa, tres, topiq_nr, maniqa (default), arniqa regressor", "KonIQ-10k-trained; only ~1 % of the DISRQAD contents are KonIQ-10k images", "pyiqa source + hr_source_links.csv"),
    ("disrqad", "paq2piq, musiq-paq2piq", "trained on FLIVE/LIVE-FB; ~11 % of the DISRQAD contents are FLIVE images", "hr_source_links.csv"),
    ("disrqad", "nima, musiq-ava, topiq_iaa, laion_aes", "aesthetics models; ~44 % of the contents come from AVA (DPChallenge)", "hr_source_links.csv"),
    ("disrqad", "DSR-IQA", "student distilled on KonIQ/KADID/SPAQ + SRIQA-Bench, not on DISRQAD MOS", "DISRQAD card"),
    ("ma2017", "nrqm", "NRQM(Ma) regressors were trained on exactly this database's scores -> leakage", "Ma et al. 2017 (repo chaoma99/sr-metric)"),
    ("ma2017", "pi", "PI = 0.5*((10 - Ma) + NIQE) contains the Ma score -> leakage", "PIRM definition"),
]


def leakage_table(dataset: str | None = None) -> pd.DataFrame:
    t = pd.DataFrame(LEAKAGE, columns=["dataset", "metric", "relation", "evidence"])
    return t if dataset is None else t[t.dataset == dataset].reset_index(drop=True)


def _p(root: Path, *parts) -> str:
    return str(root.joinpath(*parts))


# ----------------------------------------------------------------------------------------------------------------
# Splits
# ----------------------------------------------------------------------------------------------------------------
def assign_split(contents: Iterable[str], strata: Mapping[str, str] | None = None,
                 dev_frac: float = DEV_FRAC, seed: int = SPLIT_SEED) -> dict[str, str]:
    """Deterministic content-level dev/test assignment.

    contents : content ids (duplicates ignored; sorted internally, so row order never matters)
    strata   : optional content_id -> stratum label.  Inside every stratum (visited in sorted label order) the sorted
               contents are permuted with one RandomState(seed) stream and the first round(dev_frac*n) become 'dev'.
    Returns {content_id: 'dev'|'test'}.
    """
    contents = sorted(set(map(str, contents)))
    strata = {str(k): str(v) for k, v in (strata.items() if strata is not None else [])}
    by: dict[str, list[str]] = {}
    for c in contents:
        by.setdefault(strata.get(c, "_all"), []).append(c)
    rng = np.random.RandomState(seed)
    out: dict[str, str] = {}
    for label in sorted(by):
        cs = by[label]
        perm = rng.permutation(len(cs))
        n_dev = int(np.floor(dev_frac * len(cs) + 0.5))
        dev = {cs[i] for i in perm[:n_dev]}
        for c in cs:
            out[c] = "dev" if c in dev else "test"
    return out


def _apply_split(df: pd.DataFrame, strata: Mapping[str, str] | None = None) -> pd.DataFrame:
    sp = assign_split(df["content_id"].unique(), strata)
    df["split"] = df["content_id"].map(sp)
    return df


def _finalise(df: pd.DataFrame, extra: Sequence[str] = ()) -> pd.DataFrame:
    cols = CORE_COLS + [c for c in extra if c in df.columns]
    cols += [c for c in df.columns if c not in cols]
    return df[cols].reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------------------
# 1) SRIQA-Bench  (Chen, Wu, Ma, Zhang, CVPR 2025)   -- full reference, regression / GAN / diffusion SR, pairwise MOS
# ----------------------------------------------------------------------------------------------------------------
SRIQA_ROOT = HUMAN / "sriqa_bench" / "extract" / "SRIQA-Bench"
SRIQA_METHODS = {  # folder name -> (group, display name, family note)
    "SwinIRx4": ("psnr_oriented", "SwinIR", "regression-based (Real-ESRGAN-style blind degradations, L1-type loss)"),
    "RealESRNetx4": ("psnr_oriented", "RealESRNet", "regression-based RRDB, no GAN loss"),
    "BSRGANx4": ("gan", "BSRGAN", "GAN"),
    "RealESRGANx4": ("gan", "Real-ESRGAN", "GAN"),
    "HGGTx4": ("gan", "HGGT", "GAN (trained on human-guided GT)"),
    "StableSRx4": ("diffusion", "StableSR", "diffusion"),
    "SUPIRx4": ("diffusion", "SUPIR", "diffusion (SDXL based)"),
    "SeeSRx4": ("diffusion", "SeeSR", "diffusion"),
    "SinSRx4": ("diffusion", "SinSR", "diffusion (single step)"),
    "OSEDiffx4": ("diffusion", "OSEDiff", "diffusion (one step)"),
}
SRIQA_MOS_SCALE = "0-100, min-max normalised within each content over the 11 images (GT + 10 SR) from complete paired comparisons; higher=better"


def load_sriqa_bench(include_gt: bool = False, root: str | Path | None = None, check_files: bool = False) -> pd.DataFrame:
    """SRIQA-Bench: 100 contents x (1 GT + 10 SR outputs), x4, 512x512 GT / 128x128 LR.

    mos      : 0-100 per-content normalised (see SRIQA_MOS_SCALE); `mos_raw` is identical (kept for symmetry).
    ref_path : the GT ('Original') image; GT rows (include_gt=True) have group='reference', method='GT', is_gt=True.
    extras   : lr_path, is_gt, family_note, gt_rank (rank of the GT inside its content by mos; 1 = GT best),
               gt_best (bool, content-level: GT has the highest mos).
    split    : stratified by `gt_best` (so the 'GT is beaten' contents -- the GT-bias evidence -- are in both splits).
    """
    root = Path(root) if root else SRIQA_ROOT
    rows = []
    contents = sorted(p.name[: -len("_Original.png")] for p in (root / "images" / "Original").glob("*_Original.png"))
    for c in contents:
        mos = {}
        for line in (root / "MOS" / f"{c}.txt").read_text().splitlines():
            if line.strip():
                name, val = line.strip().rsplit(",", 1)
                mos[name] = float(val)
        gt = root / "images" / "Original" / f"{c}_Original.png"
        lr = root / "LRImages" / f"{c}_Original.png"
        for folder, (grp, disp, note) in SRIQA_METHODS.items():
            fn = f"{c}_{folder}.png"
            rows.append(dict(id=f"sriqa_bench/{c}/{disp}", dataset="sriqa_bench", ref_path=str(gt),
                             dist_path=str(root / "images" / folder / fn), mos=mos[fn], mos_scale=SRIQA_MOS_SCALE,
                             group=grp, method=disp, content_id=c, lr_path=str(lr), is_gt=False, family_note=note))
        rows.append(dict(id=f"sriqa_bench/{c}/GT", dataset="sriqa_bench", ref_path=str(gt), dist_path=str(gt),
                         mos=mos[f"{c}_Original.png"], mos_scale=SRIQA_MOS_SCALE, group="reference", method="GT",
                         content_id=c, lr_path=str(lr), is_gt=True, family_note="ground-truth image (rated as a candidate)"))
    df = pd.DataFrame(rows)
    df["mos_raw"] = df["mos"]
    gt_mos = df[df.is_gt].set_index("content_id")["mos"]
    sr_max = df[~df.is_gt].groupby("content_id")["mos"].max()
    df["gt_best"] = df["content_id"].map(gt_mos.ge(sr_max.reindex(gt_mos.index)))
    df["gt_rank"] = df.groupby("content_id")["mos"].rank(ascending=False, method="min").where(df.is_gt)
    df["gt_rank"] = df.groupby("content_id")["gt_rank"].transform("max")
    strata = df.drop_duplicates("content_id").set_index("content_id")["gt_best"].map(lambda b: "gt_best" if b else "gt_beaten")
    df = _apply_split(df, strata)
    if not include_gt:
        df = df[~df.is_gt]
    if check_files:
        _check_paths(df)
    return _finalise(df, ["lr_path", "is_gt", "family_note", "gt_best", "gt_rank", "mos_raw"])


_SRIQA_PAIRS_CACHE = HUMAN / "sriqa_bench" / "pairs_cache.csv"


def load_sriqa_pairs(root: str | Path | None = None, rebuild: bool = False, consensus: bool = False) -> pd.DataFrame:
    """SRIQA-Bench raw paired-comparison labels: 10 annotators (A..J) x 55 pairs x 100 contents = 55,000 label files
    (4 of them are EMPTY files in the release and are skipped -> 54,996 usable rows; 3,126 of the rows are 'Similar').

    columns: pair_id, content_id, ref_path (GT), img_a, img_b, method_a, method_b, group_a, group_b,
             label (1 = a preferred, 0 = b preferred, 0.5 = annotator said 'Similar'), annotator, time_cost_s, split.
    Pairs that involve the GT image have method 'GT' / group 'reference' and img_x = the GT path.
    pair_id is canonical (content|algoA|algoB with algoA <= algoB alphabetically); `label` is relative to the DISPLAYED order
    (img_a = left/Picture_01).  consensus=True -> one row per (content, unordered pair), a = alphabetically first algo:
    `p_a` = share of the NON-tie votes preferring a,
    `n_votes`, `p_tie` (share of 'Similar'), `label` = majority vote of the non-tie votes (pairs with p_a == 0.5 or
    only ties are dropped).
    """
    root = Path(root) if root else SRIQA_ROOT
    if _SRIQA_PAIRS_CACHE.exists() and not rebuild and root == SRIQA_ROOT:
        df = pd.read_csv(_SRIQA_PAIRS_CACHE)
    else:
        rows = []
        for ann in sorted(p.name for p in (root / "labels").iterdir() if p.is_dir()):
            for cdir in sorted((root / "labels" / ann).iterdir()):
                for f in sorted(cdir.glob("*.json")):
                    txt = f.read_text()
                    if not txt.strip():          # 4 empty files in the release
                        continue
                    d = json.loads(txt)
                    a, b = d["Picture_01"], d["Picture_02"]
                    la, lb = a["Label"], b["Label"]
                    if la == "Similar" and lb == "Similar":
                        lab = 0.5
                    else:
                        assert {la, lb} == {"Positive", "Negative"}, f
                        lab = 1.0 if la == "Positive" else 0.0
                    rows.append((cdir.name, a["Name"], b["Name"], a["Algo"], b["Algo"], lab, ann,
                                 d.get("Time_cost", {}).get("Total", np.nan)))
        df = pd.DataFrame(rows, columns=["content_id", "name_a", "name_b", "algo_a", "algo_b", "label", "annotator", "time_cost_s"])
        if root == SRIQA_ROOT:
            df.to_csv(_SRIQA_PAIRS_CACHE, index=False)
    grp = {k: v[0] for k, v in SRIQA_METHODS.items()}
    grp["Original"] = "reference"
    disp = {k: v[1] for k, v in SRIQA_METHODS.items()}
    disp["Original"] = "GT"
    c = df["content_id"]
    first = df["algo_a"] <= df["algo_b"]                      # canonical (unordered) pair id
    pid = c + "|" + np.where(first, df["algo_a"], df["algo_b"]) + "|" + np.where(first, df["algo_b"], df["algo_a"])
    out = pd.DataFrame({
        "pair_id": pid,
        "content_id": c,
        "ref_path": [str(root / "images" / "Original" / f"{x}_Original.png") for x in c],
        "img_a": [str(root / "images" / al / n) for al, n in zip(df["algo_a"], df["name_a"])],
        "img_b": [str(root / "images" / al / n) for al, n in zip(df["algo_b"], df["name_b"])],
        "method_a": df["algo_a"].map(disp), "method_b": df["algo_b"].map(disp),
        "group_a": df["algo_a"].map(grp), "group_b": df["algo_b"].map(grp),
        "label": df["label"], "annotator": df["annotator"], "time_cost_s": df["time_cost_s"],
    })
    sp = load_sriqa_bench(include_gt=True, root=root).drop_duplicates("content_id").set_index("content_id")["split"]
    out["split"] = out["content_id"].map(sp)
    if consensus:
        sw = ~first.to_numpy()                                 # put the alphabetically-first algo in slot a for every vote
        for ca, cb in (("img_a", "img_b"), ("method_a", "method_b"), ("group_a", "group_b")):
            tmp = out.loc[sw, ca].copy()
            out.loc[sw, ca] = out.loc[sw, cb].to_numpy()
            out.loc[sw, cb] = tmp.to_numpy()
        out.loc[sw, "label"] = 1.0 - out.loc[sw, "label"]
        key = out[["pair_id", "content_id", "ref_path", "img_a", "img_b", "method_a", "method_b", "group_a", "group_b", "split"]]
        out["_win"] = (out["label"] == 1.0).astype(float)
        out["_nt"] = (out["label"] != 0.5).astype(float)
        agg = out.groupby("pair_id").agg(wins=("_win", "sum"), non_tie=("_nt", "sum"), n_votes=("label", "size")).reset_index()
        agg["p_a"] = agg["wins"] / agg["non_tie"].where(agg["non_tie"] > 0)
        agg["p_tie"] = 1 - agg["non_tie"] / agg["n_votes"]
        out = key.drop_duplicates("pair_id").merge(agg[["pair_id", "p_a", "p_tie", "n_votes"]], on="pair_id")
        out = out[out.p_a.notna() & (out.p_a != 0.5)].copy()
        out["label"] = (out.p_a > 0.5).astype(int)
    return out.reset_index(drop=True)


# ----------------------------------------------------------------------------------------------------------------
# 2) PIPAL training set (Gu et al., ECCV 2020; NTIRE 2021 release)  -- full reference, SR-related types only
# ----------------------------------------------------------------------------------------------------------------
PIPAL_ROOT = HUMAN / "pipal" / "data"
# type index of the file name A####_<type>_<level>.bmp -> (subtype, group).  Derived by matching the number of
# distortion levels per type (12,16,10,24,13,14,27) to Table 10 of the PIPAL journal version (arXiv 2011.15002) and
# confirmed on the images (PSNR / sharpness / Elo per type; see docs/human_data_report.md).  Levels inside a type are
# NOT mapped to individual algorithms (not published with the data).
PIPAL_TYPES = {
    0: ("traditional_sr", "other"),             # interpolation (bicubic x2,x3), A+, YY, TSG, YWHM  (12 levels)
    1: ("psnr_oriented_sr", "psnr_oriented"),   # SRCNN, FSRCNN, VDSR, EDSR, RCAN                    (16 levels)
    2: ("sr_kernel_mismatch", "psnr_oriented"), # SFTMD with mismatched blur kernel (L1-trained)     (10 levels)
    3: ("gan_sr", "gan"),                       # EnhanceNet, SRGAN, SFTGAN, ESRGAN, BOE, EPSR, PESR, EUSR, MCML, RankSRGAN (24)
    4: ("denoising", "other"),                  # not extracted locally
    5: ("sr_denoise_joint", "other"),           # not extracted locally
    6: ("traditional_distortion", "other"),     # not extracted locally
}
PIPAL_MOS_SCALE = "Elo score (initialised at 1400, ~1.13M pairwise judgements; observed range ~1200-1800); higher=better"


def load_pipal(types: Sequence[int] = (0, 1, 2, 3), root: str | Path | None = None, check_files: bool = False) -> pd.DataFrame:
    """PIPAL NTIRE-2021 training set: 200 reference crops (288x288) x SR-related distortion types.

    Only types present on disk are returned (default 0..3 = 12,400 images = 62 per reference):
      0 traditional SR (group 'other'), 1 PSNR-oriented SR, 2 SR with kernel mismatch (both 'psnr_oriented'),
      3 GAN-based SR ('gan').
    mos      : Elo score (higher = better), `mos_raw` identical.   method = '<subtype>:<level>'.
    split    : stratified over content by the quartile of the content's mean Elo (all kept types).
    LEAKAGE  : PIPAL-trained metrics (maniqa-pipal, topiq_fr-pipal, ahiq, RQI) saw these images (see leakage_table()).
    """
    root = Path(root) if root else PIPAL_ROOT
    rows = []
    for lab in sorted((root / "Train_Label").glob("A*.txt")):
        ref = lab.stem
        for line in lab.read_text().splitlines():
            if not line.strip():
                continue
            name, elo = line.strip().split(",")
            m = re.fullmatch(r"(A\d{4})_(\d{2})_(\d{2})\.bmp", name)
            t, lv = int(m.group(2)), int(m.group(3))
            if t not in types:
                continue
            sub, grp = PIPAL_TYPES[t]
            dist = root / f"Distortion_{_pipal_zip_index(root, name)}" / name
            rows.append(dict(id=f"pipal/{name[:-4]}", dataset="pipal", ref_path=_p(root, "Train_Ref", f"{ref}.bmp"),
                             dist_path=str(dist), mos=float(elo), mos_scale=PIPAL_MOS_SCALE, group=grp,
                             method=f"{sub}:{lv:02d}", content_id=ref, subtype=sub, type_idx=t, level_idx=lv))
    df = pd.DataFrame(rows)
    df["mos_raw"] = df["mos"]
    cm = df.groupby("content_id")["mos"].mean()
    q = pd.qcut(cm, 4, labels=False, duplicates="drop")
    df = _apply_split(df, q.map(lambda v: f"q{int(v)}").to_dict())
    if check_files:
        _check_paths(df)
    return _finalise(df, ["subtype", "type_idx", "level_idx", "mos_raw"])


_PIPAL_DIR_CACHE: dict[Path, dict[str, int]] = {}


def _pipal_zip_index(root: Path, name: str) -> int:
    """Which Distortion_<k> folder holds `name` (built once from a directory scan)."""
    if root not in _PIPAL_DIR_CACHE:
        idx = {}
        for k in (1, 2, 3, 4):
            d = root / f"Distortion_{k}"
            if d.is_dir():
                for f in d.iterdir():
                    idx[f.name] = k
        _PIPAL_DIR_CACHE[root] = idx
    return _PIPAL_DIR_CACHE[root].get(name, 1)


# ----------------------------------------------------------------------------------------------------------------
# 3) RQI user study (Su et al., CVPR 2026 / arXiv 2503.13074) -- 2AFC -> Thurstone Case V, real-world SR, GT rated too
# ----------------------------------------------------------------------------------------------------------------
RQI_ROOT = HUMAN / "rqi_data" / "extract" / "Datasets_SR"
RQI_GT_ROOT = HUMAN / "rqi_data" / "gt"      # DRealSR GT here = x4 test HR centre-cropped (W/2 x H/2) to the SR-output size
RQI_SHIFT_CSV = Path(__file__).resolve().parent.parent / "results" / "human_rqi_gt_shift_by_method.csv"
RQI_METHODS = {  # column in user_scores.csv -> (group, family note)
    "BSRGAN": ("gan", "GAN (BSRGAN)"),
    "RealESRGAN": ("gan", "GAN (Real-ESRGAN)"),
    "SwinIR": ("other", "transformer-based; checkpoint (real-world GAN-trained vs bicubic PSNR-oriented) not stated in the paper"),
    "HAT": ("other", "transformer-based; checkpoint (real-world GAN-trained vs bicubic PSNR-oriented) not stated in the paper"),
    "StableSR": ("diffusion", "diffusion"),
    "SeeSR": ("diffusion", "diffusion"),
    "PASD": ("diffusion", "diffusion"),
}
RQI_MOS_SCALE = ("Thurstone Case-V z-score from 2AFC (>=15 observers/comparison), zero-mean within content over 8 candidates "
                 "(GT + 7 SR); higher=better")


def _rqi_name_index(root: Path) -> dict[str, tuple[str, dict[str, str]]]:
    """content -> (source dataset, {method: path}) from the extracted folders."""
    out: dict[str, tuple[str, dict[str, str]]] = {}
    pat = re.compile(r"^(?P<c>.+?)_(?P<m>BSRGAN|HAT|PASD|RealESRGAN|SeeSR|StableSR|SwinIR)(?:_BSRGAN)?\.png$")
    for ds in ("DIV2K", "RealSR", "DRealSR"):
        d = root / ds
        if not d.is_dir():
            continue
        for f in sorted(d.iterdir()):
            m = pat.match(f.name)
            if m:
                key = f"{ds}/{m.group('c')}"
                out.setdefault(key, (ds, {}))[1][m.group("m")] = str(f)
    return out


def load_rqi(include_gt: bool = False, require_ref: bool = False, require_aligned: bool = False,
             root: str | Path | None = None, check_files: bool = False) -> pd.DataFrame:
    """RQI user-study data: 293 contents (DIV2K val 100, RealSR test 100, DRealSR test 93) x 7 SR models (x4, real-world).

    mos      : Thurstone Case-V score, zero-mean per content (higher = better); GT rows: group 'reference'.
    ref_path : GT image if extracted under HUMAN/rqi_data/gt (DIV2K / RealSR / DRealSR); else None.
    extras   : source ('DIV2K'|'RealSR'|'DRealSR'), is_gt, has_ref, family_note, and the GT registration columns
               ref_shift_x / ref_shift_y / shift_peak / ref_aligned (see below), gt_best.
    split    : stratified by source dataset.

    GT ALIGNMENT WARNING (measured, results/human_rqi_gt_shift_by_method.csv): the SR outputs of the DIV2K part are NOT
    pixel aligned with the DIV2K ground truth (only 1/100 contents at zero shift; median |shift| 4-5 px, up to 30+ px),
    RealSR / DRealSR are aligned within +-1-2 px (77 % / 46 % exactly 0).  Convention: dist[y+dy, x+dx] ~ ref[y, x] with
    (dx, dy) = (ref_shift_x, ref_shift_y).  `ref_aligned` = max(|dx|,|dy|) <= 2.  FR metrics must either use only
    `ref_aligned` rows (require_aligned=True) or crop both images with `aligned_pair(...)`.
    """
    root = Path(root) if root else RQI_ROOT
    sc = pd.read_csv(root / "user_scores.csv")
    idx = _rqi_name_index(root)
    stem2key = {}
    for key in idx:
        stem2key.setdefault(key.split("/", 1)[1], []).append(key)
    rows = []
    for _, r in sc.iterrows():
        stem = r["ImageName"][:-4]
        keys = stem2key.get(stem, [])
        if len(keys) != 1:
            raise RuntimeError(f"cannot uniquely resolve {stem}: {keys}")
        ds, paths = idx[keys[0]]
        gt = RQI_GT_ROOT / ds / f"{stem}.png"
        gt_path = str(gt) if gt.exists() else None
        for m, (grp, note) in RQI_METHODS.items():
            rows.append(dict(id=f"rqi/{ds}/{stem}/{m}", dataset="rqi", ref_path=gt_path, dist_path=paths[m], mos=float(r[m]),
                             mos_scale=RQI_MOS_SCALE, group=grp, method=m, content_id=f"{ds}/{stem}", source=ds,
                             is_gt=False, family_note=note))
        rows.append(dict(id=f"rqi/{ds}/{stem}/GT", dataset="rqi", ref_path=gt_path, dist_path=gt_path, mos=float(r["GT"]),
                         mos_scale=RQI_MOS_SCALE, group="reference", method="GT", content_id=f"{ds}/{stem}", source=ds,
                         is_gt=True, family_note="ground-truth image (rated as a candidate)"))
    df = pd.DataFrame(rows)
    df["mos_raw"] = df["mos"]
    df["has_ref"] = df["ref_path"].notna()
    if RQI_SHIFT_CSV.exists():
        sh = pd.read_csv(RQI_SHIFT_CSV).rename(columns={"dx": "ref_shift_x", "dy": "ref_shift_y", "peak": "shift_peak"})
        df = df.merge(sh[["content_id", "method", "ref_shift_x", "ref_shift_y", "shift_peak"]], on=["content_id", "method"], how="left")
        df.loc[df.is_gt, ["ref_shift_x", "ref_shift_y"]] = 0
        df["ref_aligned"] = (df["ref_shift_x"].abs() <= 2) & (df["ref_shift_y"].abs() <= 2)
    else:
        df["ref_shift_x"] = np.nan
        df["ref_shift_y"] = np.nan
        df["shift_peak"] = np.nan
        df["ref_aligned"] = False
    gt_mos = df[df.is_gt].set_index("content_id")["mos"]
    sr_max = df[~df.is_gt].groupby("content_id")["mos"].max()
    df["gt_best"] = df["content_id"].map(gt_mos.ge(sr_max.reindex(gt_mos.index)))
    strata = df.drop_duplicates("content_id").set_index("content_id")["source"]
    df = _apply_split(df, strata)
    if not include_gt:
        df = df[~df.is_gt]
    if require_ref:
        df = df[df.has_ref]
    if require_aligned:
        df = df[df.has_ref & df.ref_aligned]
    if check_files:
        _check_paths(df)
    return _finalise(df, ["source", "is_gt", "has_ref", "ref_aligned", "ref_shift_x", "ref_shift_y", "shift_peak",
                          "family_note", "gt_best", "mos_raw"])


def aligned_pair(ref_path, dist_path, dx: int = 0, dy: int = 0):
    """Load (ref, dist) as uint8 HxWx3 arrays cropped to their common window under dist[y+dy, x+dx] ~ ref[y, x]."""
    from PIL import Image
    R = np.asarray(Image.open(ref_path).convert("RGB"))
    D = np.asarray(Image.open(dist_path).convert("RGB"))
    dx, dy = int(dx), int(dy)
    H, W = R.shape[:2]
    x0, x1 = max(0, -dx), min(W, W - dx)
    y0, y1 = max(0, -dy), min(H, H - dy)
    return R[y0:y1, x0:x1], D[y0 + dy:y1 + dy, x0 + dx:x1 + dx]


# ----------------------------------------------------------------------------------------------------------------
# 4) DISRQAD (Kukuzei et al., arXiv 2610.09077)  -- NO-reference MOS, diffusion + classic SR, x2/x4, degraded LR
# ----------------------------------------------------------------------------------------------------------------
DISRQAD_ROOT = HUMAN / "disrqad" / "data"
DISRQAD_DIFFUSION = ("ResShift", "SinSR", "SeeSR", "PASD", "SPASD", "DiT4SR", "SUPIR", "CODSR", "InvSR", "PassionSR")
DISRQAD_CLASSIC = {  # family of the 4 non-diffusion methods is NOT stated in the paper's visible text -> flagged
    "Real-ESRGAN": ("gan", "GAN-trained real-world model (by design)"),
    "RealSR": ("gan", "real-world SR (kernel-estimation + noise-injection); GAN-based in the original work; checkpoint UNVERIFIED"),
    "HAT": ("other", "checkpoint UNVERIFIED (classic bicubic-trained, i.e. PSNR-oriented, or real-world GAN)"),
    "SwinIR": ("other", "checkpoint UNVERIFIED (classic or real-world GAN)"),
}
DISRQAD_MOS_SCALE = "MOS 1-5 (ACR, >=13 ratings/image, observers saw neither LR nor HR), as exported; higher=better"
_DISRQAD_RE = re.compile(r"^(?P<method>.+?)_x(?P<sr>[24])_(?P<sid>\d{5})_vg_dsr_(?P<dist>[a-z]+)_x(?P<lrs>[24])\.(?P<ext>\w+)$")


def load_disrqad(family: str = "both", only_existing: bool = True, root: str | Path | None = None) -> pd.DataFrame:
    """DISRQAD public part, restricted to the locally downloaded subset (see report for the selection rule).

    ref_path is None: the HR images are NOT redistributed (only source links) -> NR metrics only; `lr_path` holds the
    degraded LR input (x2/x4 bicubic + {resized, blur, noise, jpeg}) for LR-consistency style checks.
    mos      : 1-5 (higher = better).   family: 'diffusion' (10 methods) | 'classic' (4 non-diffusion methods).
    split    : by source content id, stratified by source collection (COCO / AVA / FLIVE / KonIQ-10k).
    NOTE     : content ids are shared by the two families; most contents have only 1-3 rated outputs, so use POOLED
               statistics (per family / per method), not per-content ones.
    """
    root = Path(root) if root else DISRQAD_ROOT
    meta = root / "metadata"
    links = pd.read_csv(meta / "hr_source_links.csv", dtype={"source_id": str})
    coll = links.set_index("source_id")["source_collection"]
    parts = []
    for fam, fn in (("diffusion", "mos_diffusion_SR.csv"), ("classic", "mos_classic_SR.csv")):
        if family not in ("both", fam):
            continue
        m = pd.read_csv(meta / fn, index_col=0)
        m["family"] = fam
        parts.append(m)
    m = pd.concat(parts, ignore_index=True)
    info = m["img_name"].str.extract(_DISRQAD_RE.pattern)
    m = pd.concat([m, info], axis=1)
    m["sr_scale"] = m["sr"].astype(int)
    m["lr_scale"] = m["lrs"].astype(int)
    m["prefix"] = m["sid"].str[:3]
    m["dist_path"] = [str(root / "images" / "sr" / f / p / n) for f, p, n in zip(m.family, m.prefix, m.img_name)]
    m["lr_path"] = [str(root / "images" / "lr" / f"x{s}" / p / f"{sid}_vg_dsr_{d}_x{s}.jpg")
                    for s, p, sid, d in zip(m.lr_scale, m.prefix, m.sid, m.dist)]
    if only_existing:
        m = m[[os.path.exists(p) for p in m["dist_path"]]]
    m = m.rename(columns={"sid": "content_id", "mos": "mos_raw", "dist": "degradation"})
    m["mos"] = m["mos_raw"]
    m["dataset"] = "disrqad"
    m["ref_path"] = None
    m["mos_scale"] = DISRQAD_MOS_SCALE
    def _grp(row):
        if row.family == "diffusion":
            return "diffusion"
        return DISRQAD_CLASSIC[row.method][0]
    m["group"] = [_grp(r) for r in m.itertuples()]
    m["family_note"] = [("diffusion" if r.family == "diffusion" else DISRQAD_CLASSIC[r.method][1]) for r in m.itertuples()]
    m["id"] = "disrqad/" + m["img_name"].str.rsplit(".", n=1).str[0]
    m["source_collection"] = m["content_id"].map(coll)
    strata = m.drop_duplicates("content_id").set_index("content_id")["source_collection"]
    # split over ALL public contents of the subset so that both families agree on a content's split
    m = _apply_split(m, strata)
    return _finalise(m, ["family", "lr_path", "sr_scale", "lr_scale", "degradation", "source_collection", "family_note", "mos_raw"])


# ----------------------------------------------------------------------------------------------------------------
# 5) Ma et al. 2017 (CVIU) -- legacy SR database, 30 BSD200 contents x 9 classic SR methods x 6 scales
# ----------------------------------------------------------------------------------------------------------------
MA_ROOT = HUMAN / "ma2017" / "extract"
# column order of `subject_scores_mean40` == this list; verified by matching Table 1 of the paper (SR images of Fig. 1,
# s=4, BSD image 368037: subject scores 5.65 6.13 4.13 4.78 5.48 6.10 6.55 6.63 6.72) with row 65 of the matrix.
MA_METHODS = ["Bicubic", "BP", "Shan08", "Glasner09", "Yang10", "Dong11", "Yang13", "Timofte13", "SRCNN"]
MA_SFS = [2, 3, 4, 5, 6, 8]
MA_MOS_SCALE = "0-10 (mean of the middle 40 of 50 absolute ratings; observers saw the SR image only); higher=better"


def load_ma2017(root: str | Path | None = None) -> pd.DataFrame:
    """Ma, Yang, Yang, Yang (CVIU 2017) SR database: 1,620 SR images = 30 BSD200 contents x 9 methods x 6 scales
    s in {2,3,4,5,6,8} (one blur width sigma per scale: 0.8,1.0,1.2,1.6,1.8,2.0).  480x320 images, NR scores.
    The archive has no GT -> ref_path None (NR / dataset-level analysis only).  All methods are pre-GAN
    (interpolation, back-projection, sparse coding, SRCNN) -> group 'other' ('psnr_oriented' for SRCNN).
    LEAKAGE: NRQM(Ma) and PI were trained / built on exactly these scores.
    """
    import scipy.io as sio
    root = Path(root) if root else MA_ROOT
    mat = sio.loadmat(root / "scores" / "sr_metric_data.mat", squeeze_me=True)
    names = [str(n) for n in mat["SR_image_names"]]
    S = np.asarray(mat["subject_scores_mean40"], dtype=float)            # (180, 9): rows = scale-major x 30 images
    pat = re.compile(r"\\([^\\]+)\\sf(\d)\\sigma([0-9.]+)\\(\d+)\.png$")
    df = pd.DataFrame([pat.search(n).groups() for n in names], columns=["method", "sf", "sigma", "img"])
    df["sf"] = df["sf"].astype(int)
    df["sigma_s"] = df["sigma"]                       # keep the folder spelling ("2.0", "0.8", ...)
    df["sigma"] = df["sigma"].astype(float)
    img_order = {sf: list(df[(df.method == "Bicubic") & (df.sf == sf)].img) for sf in MA_SFS}   # same order for every method
    rowidx = [MA_SFS.index(sf) * 30 + img_order[sf].index(img) for sf, img in zip(df.sf, df.img)]
    col = df["method"].map({m: i for i, m in enumerate(MA_METHODS)}).to_numpy()
    df["mos"] = S[rowidx, col]
    df["mos_raw"] = df["mos"]
    df["dist_path"] = [str(root / "SRimages" / r.method / f"sf{r.sf}" / f"sigma{r.sigma_s}" / f"{r.img}.png") for r in df.itertuples()]
    df["id"] = [f"ma2017/{r.method}/sf{r.sf}/{r.img}" for r in df.itertuples()]
    df["dataset"] = "ma2017"
    df["ref_path"] = None
    df["mos_scale"] = MA_MOS_SCALE
    df["group"] = np.where(df.method == "SRCNN", "psnr_oriented", "other")
    df["content_id"] = df["img"]
    df = _apply_split(df)
    df = df.drop(columns=["sigma_s", "row"], errors="ignore")
    return _finalise(df, ["sf", "sigma", "mos_raw"])


# ----------------------------------------------------------------------------------------------------------------
# Generic helpers
# ----------------------------------------------------------------------------------------------------------------
def pairs_from_scores(df: pd.DataFrame, min_gap: float = 0.0, by: str = "content_id") -> pd.DataFrame:
    """All within-`by` pairs implied by `mos` (label 1 = a better).  Ties / |gap| <= min_gap dropped.

    Useful for pairwise-accuracy on datasets that only publish scores (PIPAL, RQI, ...).  Columns: pair_id,
    content_id, ref_path, img_a, img_b, method_a, method_b, group_a, group_b, mos_a, mos_b, label, split.
    NOTE: pairs made from noisy scores include pairs whose human order is statistically uncertain; use `min_gap`.
    """
    out = []
    for cid, g in df.groupby(by, sort=True):
        g = g.sort_values("id")
        v = g[["id", "ref_path", "dist_path", "method", "group", "mos", "split"]].to_numpy(dtype=object)
        n = len(v)
        for i in range(n):
            for j in range(i + 1, n):
                gap = float(v[i][5]) - float(v[j][5])
                if abs(gap) <= min_gap:
                    continue
                out.append((f"{v[i][0]}|{v[j][0]}", cid, v[i][1], v[i][2], v[j][2], v[i][3], v[j][3], v[i][4], v[j][4],
                            float(v[i][5]), float(v[j][5]), int(gap > 0), v[i][6]))
    return pd.DataFrame(out, columns=["pair_id", "content_id", "ref_path", "img_a", "img_b", "method_a", "method_b",
                                      "group_a", "group_b", "mos_a", "mos_b", "label", "split"])


def _check_paths(df: pd.DataFrame) -> None:
    missing = [p for col in ("dist_path", "ref_path") for p in df[col].dropna().unique() if not os.path.exists(p)]
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing files, e.g. {missing[:3]}")


def describe(df: pd.DataFrame, show: bool = True) -> pd.DataFrame:
    """One row per (group): rows, contents, MOS mean/sd/min/max, and the dev/test row counts.  Also prints the
    family balance across the splits (share of every group in dev vs test) and basic coverage info."""
    g = df.groupby("group", sort=True)
    t = g.agg(n=("mos", "size"), contents=("content_id", "nunique"), methods=("method", "nunique"),
              mos_mean=("mos", "mean"), mos_sd=("mos", "std"), mos_min=("mos", "min"), mos_max=("mos", "max"))
    t["n_dev"] = g["split"].apply(lambda s: int((s == "dev").sum()))
    t["n_test"] = g["split"].apply(lambda s: int((s == "test").sum()))
    t["dev_share"] = t["n_dev"] / t["n"]
    if show:
        ds = ",".join(sorted(df["dataset"].unique()))
        nc = df["content_id"].nunique()
        ncd = df.loc[df.split == "dev", "content_id"].nunique()
        print(f"[{ds}] rows={len(df)} contents={nc} (dev {ncd} / test {nc - ncd})  with ref_path: {int(df.ref_path.notna().sum())}")
        print(f"mos scale: {df['mos_scale'].iloc[0]}")
        with pd.option_context("display.width", 200, "display.max_columns", 30, "display.float_format", "{:.3f}".format):
            print(t.to_string())
    return t


__all__ = ["HUMAN", "SPLIT_SEED", "DEV_FRAC", "LEAKAGE", "leakage_table", "assign_split", "load_sriqa_bench", "load_sriqa_pairs", "load_pipal",
           "load_rqi", "aligned_pair", "load_disrqad", "load_ma2017", "pairs_from_scores", "describe"]
