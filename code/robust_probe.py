"""robust_probe.py -- helpers shared by C4, C5, C6 (text probe): the pooled semantic sensitivity index (SSI) of textprobe_edit_analysis.analyse for one subset of pairs,
and the selection statistics of an_halluc.analyse with a paired difference to random selection."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_common import DATA, RESULTS  # noqa: E402

BENIGN_ALL = ["blur", "noise", "shift", "jpeg"]
TOL_PUBLISHED = {"blur": 0.02, "noise": 0.02, "shift": 0.02, "jpeg": 0.10}


def load_edit_inputs():
    """(per-image metric table with variant, pairs of the primary analysis, kind, direction) exactly as textprobe_edit_analysis.analyse sees them."""
    import srq_metrics as M
    per = pd.read_csv(RESULTS / "textprobe_edit_metrics_per_image.csv")
    pairs = pd.read_csv(DATA / "textprobe_edits" / "pairs.csv", keep_default_na=False)
    pairs = pairs[(pairs.status == "ok") & (pairs.gt_rerender_identical == 1)].copy()
    pairs["keep_easy"] = pairs["keep_easyocr"].astype(str).str.lower() == "true"
    for v in BENIGN_ALL:
        pairs[f"relerr_{v}"] = pairs[f"relerr_{v}"].astype(float)
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv", keep_default_na=False).set_index("id")
    pairs["split"] = pairs.id.map(lab["split"])
    pairs["has_natural_bg"] = pairs.id.map(lab["has_natural_bg"]).astype(int)
    kind = {k: v.kind for k, v in M.REGISTRY.items()}
    direction = {k: v.direction for k, v in M.REGISTRY.items()}
    kind["mse_rgb"], direction["mse_rgb"] = "CONTROL", "down"          # the matched-MSE positive control of the published analysis
    return per, pairs, kind, direction


def ssi_pooled(per: pd.DataFrame, pairs: pd.DataFrame, metric: str, direction: dict, tol: dict, benign: list, B: int = 5000, seed: int = 0):
    """Pooled SSI of one metric over the pairs given (the 'keep_easy' primary subset is selected by the caller): per image the mean over the benign variants whose MSE
    match is within `tol` of the indicator 'the edit is rated strictly worse than the benign corruption'; 95 % percentile bootstrap over images.
    Returns (SSI, lo, hi, n_images, n_comparisons)."""
    sign = 1.0 if direction[metric] == "down" else -1.0
    P = per.set_index(["id", "variant"])[metric]
    ind: dict[str, list[float]] = {}
    ncmp = 0
    for v in benign:
        sel = pairs[pairs[f"relerr_{v}"].abs() <= tol[v]]
        for i in sel.id:
            try:
                bs, bv = sign * float(P.loc[(i, "sem")]), sign * float(P.loc[(i, v)])
            except KeyError:
                continue
            if np.isfinite(bs) and np.isfinite(bv):
                ind.setdefault(i, []).append(float(bs > bv + 1e-12))
                ncmp += 1
    if not ind:
        return np.nan, np.nan, np.nan, 0, 0
    x = np.array([np.mean(v) for v in ind.values()])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(B, len(x)))
    bm = x[idx].mean(axis=1)
    return float(x.mean()), float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5)), len(x), ncmp


def select_with_random(X: np.ndarray, C: np.ndarray, B: int, seed: int = 0):
    """Selection CER of the metric (X higher = better, ties -> expected CER of the tied best), the random-selection CER and their paired per-image difference with 95 % bootstrap."""
    n_img = C.shape[0]
    sel = np.empty(n_img)
    for i in range(n_img):
        best = X[i].max()
        tied = X[i] >= best - 1e-12
        sel[i] = C[i, tied].mean()
    rand = C.mean(axis=1)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_img, (B, n_img))
    diff = sel - rand
    bs = diff[idx].mean(axis=1)
    return dict(sel_cer=float(sel.mean()), random_cer=float(rand.mean()), diff_vs_random=float(diff.mean()), diff_lo=float(np.percentile(bs, 2.5)), diff_hi=float(np.percentile(bs, 97.5)),
                oracle_cer=float(C.min(axis=1).mean()))
