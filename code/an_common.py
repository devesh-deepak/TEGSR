"""an_common.py -- loaders and constants shared by the analysis scripts (lead-owned)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srq_paths import BENCHMARKS, FIGS, RESULTS  # noqa: E402
import srq_stats as S  # noqa: E402

TABLES = RESULTS / "tables"
TABLES.mkdir(exist_ok=True, parents=True)

# ---- model taxonomy ---------------------------------------------------------------------------------------------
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
FAMILY_PRETTY = {"interpolation": "Interpolation", "regression": "Regression (MSE/L1)", "gan": "GAN", "diffusion": "Diffusion"}
MODEL_ORDER = ["bicubic", "edsr", "rrdb_psnr", "swinir_cls", "swin2sr_cls", "hat_l", "bsrnet", "realesrnet",
               "esrgan", "bsrgan", "realesrgan", "swinir_gan", "ldm_sr", "sd_x4", "resshift", "osediff", "seesr"]

# ---- metric taxonomy --------------------------------------------------------------------------------------------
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
# register directions of ids that srq_stats does not know yet (checked against the engine registry by an_check_directions)
for _m, _d in {"ms_ssim": 1, "fsim": 1, "topiq_fr": 1, "pieapp": -1, "dino_dense_hr": 1, "dino_dense_lr": 1, "clip_sim_lr": 1,
               "qalign": 1, "judge_p_same": 1, "topiq_fr_pipal": 1, "ntire25": 1, "ntire25_img": 1, "vif": 1}.items():
    S.register_direction(_m, _d)


def ntire25(df: pd.DataFrame) -> pd.Series:
    """NTIRE-2025 x4 perception score computed row-wise (per-image variant)."""
    return ((1 - df["lpips_alex"]) + (1 - df["dists"]) + df["clipiqa"] + df["maniqa"] + df["musiq"] / 100.0
            + np.maximum(0.0, (10.0 - df["niqe"]) / 10.0))


def ntire25_official(means: pd.Series) -> float:
    """Official aggregation: dataset means of the six metrics first, then the formula."""
    return float((1 - means["lpips_alex"]) + (1 - means["dists"]) + means["clipiqa"] + means["maniqa"]
                 + means["musiq"] / 100.0 + max(0.0, (10.0 - means["niqe"]) / 10.0))


def _read_dir(d: Path, split_name: str = "__") -> pd.DataFrame:
    parts = []
    for f in sorted(d.glob("*.csv")):
        if split_name not in f.stem:
            continue
        stem = f.stem.split("__")
        model, ds = stem[0], stem[-1]
        x = pd.read_csv(f, dtype={"image_id": str})
        x.insert(0, "model", model)
        x.insert(1, "dataset", ds)
        parts.append(x)
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def load_bench() -> pd.DataFrame:
    """Per-image benchmark table (core subset): columns model, dataset, image_id, family, key + metrics (+ nrqm, pi on the
    49-image lite subset, NaN elsewhere) + ntire25_img (per-image variant of the challenge score)."""
    df = _read_dir(RESULTS / "metrics_bench")
    lite = _read_dir(RESULTS / "metrics_lite")
    if len(lite):
        df = df.merge(lite, on=["model", "dataset", "image_id"], how="left")
    df["family"] = df["model"].map(FAMILY)
    df["key"] = df["dataset"] + "/" + df["image_id"]
    if {"lpips_alex", "dists", "clipiqa", "maniqa", "musiq", "niqe"} <= set(df.columns):
        df["ntire25_img"] = ntire25(df)
    return df


def load_hr_nr() -> pd.DataFrame:
    """NR metrics of the ground-truth (HR) crops themselves (core subset)."""
    d = _read_dir(RESULTS / "metrics_hr")
    if len(d):
        d["key"] = d["dataset"] + "/" + d["image_id"]
    return d


def model_means(df: pd.DataFrame, metrics, by="model") -> pd.DataFrame:
    return df.groupby(by)[list(metrics)].mean()


def boot_model_means(df: pd.DataFrame, metric: str, n_boot: int = 2000, seed: int = 0):
    """Bootstrap over images (key): returns (point DataFrame model->mean, lo, hi)."""
    piv = df.pivot(index="key", columns="model", values=metric)
    piv = piv.dropna(axis=0, how="any")
    arr = piv.to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), (n_boot, len(arr)))
    boots = arr[idx].mean(axis=1)                       # [n_boot, n_models]
    pt = arr.mean(0)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return pd.DataFrame({"mean": pt, "lo": lo, "hi": hi}, index=piv.columns)


# ---- dependency-free LaTeX table writer (pandas.to_latex needs a newer jinja2 than this environment has) ---------------
def _esc(s) -> str:
    s = str(s)
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"), ("_", r"\_"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


def df_to_latex(df: pd.DataFrame, path, float_fmt: str = "{:.3f}", index: bool = True, bold_best: dict | None = None,
                col_format: str | None = None, index_label: str = "") -> str:
    """booktabs tabular (no caption/label: put those in the .tex that \\input's it).
    bold_best = {column: 'max'|'min'} marks the best value of that column in bold."""
    d = df.reset_index() if index else df.copy()
    if index and d.columns[0] in ("index", df.index.name):
        d = d.rename(columns={d.columns[0]: index_label})
    cols = list(d.columns)
    best = {}
    for c, how in (bold_best or {}).items():
        if c in d.columns and pd.api.types.is_numeric_dtype(d[c]):
            best[c] = d[c].max() if how == "max" else d[c].min()
    fmt = col_format or ("l" * (1 if index else 0) + "".join("l" if not pd.api.types.is_numeric_dtype(d[c]) else "r" for c in cols[(1 if index else 0):]))
    lines = [r"\begin{tabular}{" + fmt + "}", r"\toprule", " & ".join(_esc(c) for c in cols) + r" \\", r"\midrule"]
    for _, r in d.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                s = "--" if not np.isfinite(v) else float_fmt.format(v)
                if c in best and np.isfinite(v) and abs(v - best[c]) < 1e-12:
                    s = r"\textbf{" + s + "}"
            else:
                s = _esc(v)
            cells.append(s)
        lines.append(" & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    txt = "\n".join(lines) + "\n"
    Path(path).write_text(txt)
    return txt
