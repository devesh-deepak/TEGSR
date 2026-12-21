"""composites.py -- composite SR-quality scores and helpers for the weight-fragility analysis (METRICS agent).

Everything here works on plain tables of per-image metric values (pandas DataFrame / Series / dict) as produced
by ``evaluate_sr.py``; column names are the canonical metric ids of ``srq_metrics.REGISTRY``.  Aliases used by the
NTIRE-2025 evaluation script (``LPIPS``, ``DISTS``, ``CLIP-IQA``, ``MANIQA``, ``MUSIQ``, ``NIQE``) are accepted too.

Official definitions
--------------------
NTIRE 2025 x4 SR challenge, perceptual track (report: arXiv 2504.14582; public script
https://github.com/zhengchen1999/NTIRE2025_ImageSR_x4, ``eval.py``/README, read and cross-checked on 2026-12-10)::

    Score = (1 - LPIPS) + (1 - DISTS) + CLIPIQA + MANIQA + MUSIQ/100 + max(0, (10 - NIQE)/10)

* "The score is calculated on the **averaged** IQA scores": every metric is first averaged over the images of the
  test set, then the formula is applied once (so ``max(0, .)`` acts on the mean NIQE).  Use :func:`ntire25_official`
  for that procedure.  :func:`ntire25_score` applies the same formula to *whatever row you give it* -- a per-image row
  gives the "per-image variant" (clipping acts per image), a dataset-mean row gives the official number.
* The official script calls the pyiqa *default* metrics ``lpips`` (AlexNet), ``dists``, ``niqe``, ``musiq`` (KonIQ),
  ``maniqa`` (pyiqa default = KonIQ weights, NOT the PIPAL ones) and ``clipiqa`` (RN50) on the full RGB image with no
  border shave -- exactly the registry entries ``lpips_alex, dists, niqe, musiq, maniqa, clipiqa`` of ``srq_metrics``.

PIRM-2018 perceptual index (Blau et al., ECCV-W 2018)::  PI = 0.5 * ((10 - NRQM_Ma) + NIQE)   (lower is better)
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

__all__ = [
    "load_tables",
    "NTIRE25_COLUMNS", "NTIRE25_TERMS", "ntire25_score", "ntire25_terms", "ntire25_official", "perceptual_index",
    "NOMINAL_BOUNDS", "fit_minmax", "apply_minmax", "fit_zscore", "apply_zscore", "orient_table", "power_mean",
    "build_composite", "composite_variants", "random_weights", "weight_simplex_grid", "model_ranking",
    "kendall_tau_matrix", "rank_table",
]

# canonical column -> aliases accepted for it
_ALIASES: Dict[str, Tuple[str, ...]] = {
    "lpips_alex": ("lpips_alex", "lpips", "LPIPS"),
    "dists": ("dists", "DISTS"),
    "clipiqa": ("clipiqa", "CLIP-IQA", "CLIPIQA"),
    "maniqa": ("maniqa", "MANIQA"),
    "musiq": ("musiq", "MUSIQ"),
    "niqe": ("niqe", "NIQE"),
    "nrqm": ("nrqm", "NRQM", "ma"),
}
NTIRE25_COLUMNS: Tuple[str, ...] = ("lpips_alex", "dists", "clipiqa", "maniqa", "musiq", "niqe")
NTIRE25_TERMS: Tuple[str, ...] = ("t_lpips", "t_dists", "t_clipiqa", "t_maniqa", "t_musiq", "t_niqe")


def _get(row, canon: str):
    """Fetch metric `canon` from a Mapping / Series / DataFrame, trying the known aliases."""
    for name in _ALIASES.get(canon, (canon,)):
        try:
            if isinstance(row, pd.DataFrame):
                if name in row.columns:
                    return row[name]
            elif name in row:
                return row[name]
        except TypeError:
            pass
    raise KeyError(f"metric {canon!r} (aliases {_ALIASES.get(canon, (canon,))}) not found in the given row/table")


# --------------------------------------------------------------------------------------------------
# Official composites
# --------------------------------------------------------------------------------------------------
def ntire25_terms(row):
    """The six NTIRE-2025 terms (each ~[0,1], higher is better) for a row / table.

    t_lpips = 1-LPIPS, t_dists = 1-DISTS, t_clipiqa = CLIPIQA, t_maniqa = MANIQA, t_musiq = MUSIQ/100,
    t_niqe = max(0, (10-NIQE)/10).  Returns a dict (for Mapping/Series input) or a DataFrame (for DataFrame input).
    """
    lp, di, ci = _get(row, "lpips_alex"), _get(row, "dists"), _get(row, "clipiqa")
    ma, mu, nq = _get(row, "maniqa"), _get(row, "musiq"), _get(row, "niqe")
    terms = {
        "t_lpips": 1.0 - lp,
        "t_dists": 1.0 - di,
        "t_clipiqa": ci,
        "t_maniqa": ma,
        "t_musiq": mu / 100.0,
        "t_niqe": np.maximum(0.0, (10.0 - nq) / 10.0),
    }
    if isinstance(row, pd.DataFrame):
        return pd.DataFrame(terms, index=row.index)
    return {k: float(v) for k, v in terms.items()}


def ntire25_score(row):
    """NTIRE-2025 x4 perceptual-track score of ``row`` (see module doc; equal weights, higher is better).

    Scalar for Mapping/Series input, Series for DataFrame input.  NOTE: the *official* number averages the metrics over
    the test set first -- feed a dataset-mean row, or call :func:`ntire25_official`.
    """
    t = ntire25_terms(row)
    if isinstance(t, pd.DataFrame):
        return t.sum(axis=1)
    return float(sum(t.values()))


def ntire25_official(table: pd.DataFrame, by: Optional[Union[str, Sequence[str]]] = None):
    """Official procedure: average every metric over the images (per group ``by``, e.g. 'model'), then apply the
    formula once.  Returns a float (no ``by``) or a Series indexed by the group."""
    cols = [next(n for n in _ALIASES[c] if n in table.columns) for c in NTIRE25_COLUMNS]
    if by is None:
        return ntire25_score(table[cols].mean())
    means = table.groupby(by)[cols].mean()
    return ntire25_score(means)


def perceptual_index(row):
    """PIRM-2018 perceptual index ``0.5 * ((10 - NRQM) + NIQE)`` from the standalone ``nrqm`` and ``niqe`` columns
    (lower is better).  pyiqa's own ``pi`` metric uses YCbCr luma with a 4-px crop for both terms (the PIRM setting)
    and therefore differs slightly -- keep both and report which one is used."""
    return 0.5 * ((10.0 - _get(row, "nrqm")) + _get(row, "niqe"))


# --------------------------------------------------------------------------------------------------
# Orientation / normalisation (fit on dev, apply on test!)
# --------------------------------------------------------------------------------------------------
# nominal bounds (lo, hi) used when no data-driven bounds are fitted (same spirit as the NTIRE normalisations)
NOMINAL_BOUNDS: Dict[str, Tuple[float, float]] = {
    "psnr_y": (15.0, 40.0), "ssim_y": (0.0, 1.0), "lpips_alex": (0.0, 1.0), "lpips_vgg": (0.0, 1.0),
    "dists": (0.0, 1.0), "niqe": (0.0, 10.0), "brisque": (0.0, 100.0), "nrqm": (0.0, 10.0), "pi": (0.0, 10.0),
    "musiq": (0.0, 100.0), "maniqa": (0.0, 1.0), "maniqa_pipal": (0.0, 1.0), "clipiqa": (0.0, 1.0),
    "clipiqa_plus": (0.0, 1.0), "topiq_nr": (0.0, 1.0), "liqe": (1.0, 5.0), "arniqa": (0.0, 1.0),
    "qualiclip": (0.0, 1.0), "dino_sim_hr": (0.0, 1.0), "dino_sim_lr": (0.0, 1.0), "clip_sim_hr": (0.0, 1.0),
    "lr_cons_psnr": (20.0, 60.0),
}


def _direction(col: str) -> str:
    try:
        from srq_metrics import REGISTRY
        if col in REGISTRY:
            return REGISTRY[col].direction
    except Exception:  # pragma: no cover
        pass
    return "down" if col.lower() in ("lpips", "dists", "niqe", "brisque", "pi", "pieapp") else "up"


def orient_table(df: pd.DataFrame, cols: Optional[Sequence[str]] = None) -> pd.DataFrame:
    """Multiply lower-is-better columns by -1 (registry directions) so that larger is better everywhere."""
    cols = list(cols) if cols is not None else list(df.columns)
    out = df[cols].astype(float).copy()
    for c in cols:
        if _direction(c) == "down":
            out[c] = -out[c]
    return out


def fit_minmax(df: pd.DataFrame, cols: Optional[Sequence[str]] = None, q: Tuple[float, float] = (0.0, 1.0),
               nominal: bool = False) -> Dict[str, Tuple[float, float]]:
    """Per-column (lo, hi) on the *oriented* values (higher = better).  ``q`` = quantiles (robust bounds, e.g.
    (0.01, 0.99)); ``nominal=True`` uses NOMINAL_BOUNDS (oriented) instead of data.  Fit on DEV data only."""
    cols = list(cols) if cols is not None else [c for c in df.columns if c in NOMINAL_BOUNDS or c in _ALIASES]
    ori = orient_table(df, cols)
    bounds = {}
    for c in cols:
        if nominal:
            lo, hi = NOMINAL_BOUNDS[c]
            bounds[c] = (-hi, -lo) if _direction(c) == "down" else (lo, hi)
        else:
            lo, hi = float(ori[c].quantile(q[0])), float(ori[c].quantile(q[1]))
            bounds[c] = (lo, hi)
    return bounds


def apply_minmax(df: pd.DataFrame, bounds: Mapping[str, Tuple[float, float]], clip: bool = True) -> pd.DataFrame:
    """Oriented + min-max scaled to [0,1] (1 = best) with the given bounds (typically fitted on dev)."""
    cols = list(bounds)
    ori = orient_table(df, cols)
    out = pd.DataFrame(index=df.index)
    for c in cols:
        lo, hi = bounds[c]
        v = (ori[c] - lo) / (hi - lo if hi > lo else 1.0)
        out[c] = v.clip(0.0, 1.0) if clip else v
    return out


def fit_zscore(df: pd.DataFrame, cols: Optional[Sequence[str]] = None) -> Dict[str, Tuple[float, float]]:
    cols = list(cols) if cols is not None else list(df.columns)
    ori = orient_table(df, cols)
    return {c: (float(ori[c].mean()), float(ori[c].std(ddof=0)) or 1.0) for c in cols}


def apply_zscore(df: pd.DataFrame, params: Mapping[str, Tuple[float, float]]) -> pd.DataFrame:
    ori = orient_table(df, list(params))
    return pd.DataFrame({c: (ori[c] - m) / s for c, (m, s) in params.items()}, index=df.index)


# --------------------------------------------------------------------------------------------------
# Generic composites on oriented / normalised sub-scores
# --------------------------------------------------------------------------------------------------
def power_mean(X: pd.DataFrame, w: Optional[Sequence[float]] = None, p: float = 1.0, eps: float = 1e-6) -> pd.Series:
    """Weighted power mean  (sum_i w_i x_i^p)^(1/p)  of the columns (weights normalised to sum 1).

    p=1 arithmetic, p->0 geometric, p=-1 harmonic, p->-inf minimum (``p=-np.inf`` returns the row minimum over columns
    with positive weight).  Inputs must be >= 0 for p<=0; values are floored at ``eps`` (a zero sub-score therefore
    drives geometric / harmonic / min composites to ~0 -- the non-compensatory behaviour)."""
    A = X.to_numpy(dtype=float)
    k = A.shape[1]
    w = np.ones(k) if w is None else np.asarray(w, dtype=float)
    if w.shape != (k,) or (w < 0).any() or w.sum() <= 0:
        raise ValueError("weights must be non-negative, one per column, not all zero")
    w = w / w.sum()
    if p == -np.inf:
        out = np.min(np.where(w > 0, A, np.inf), axis=1)
    elif abs(p) < 1e-12:
        out = np.exp(np.sum(w * np.log(np.maximum(A, eps)), axis=1))
    else:
        base = np.maximum(A, eps) if p < 0 else A
        out = np.power(np.sum(w * np.power(base, p), axis=1), 1.0 / p)
    return pd.Series(out, index=X.index)


_KIND_P = {"arith": 1.0, "arithmetic": 1.0, "geom": 0.0, "geometric": 0.0, "harm": -1.0, "harmonic": -1.0,
           "min": -np.inf}


def build_composite(norm: pd.DataFrame, weights: Optional[Union[Mapping[str, float], Sequence[float]]] = None,
                    kind: str = "arith", p: Optional[float] = None, eps: float = 1e-6) -> pd.Series:
    """Composite of already oriented/normalised sub-scores (columns in [0,1], 1 = best).

    ``weights``: mapping column -> weight (columns not mentioned get weight 0) or a sequence aligned with the columns;
    None = equal weights.  ``kind``: 'arith' | 'geom' | 'harm' | 'min' | 'power' (with ``p``)."""
    if isinstance(weights, Mapping):
        cols = [c for c in norm.columns if weights.get(c, 0.0) > 0]
        w = [weights[c] for c in cols]
    else:
        cols = list(norm.columns)
        w = None if weights is None else list(weights)
    if not cols:
        raise ValueError("no column with positive weight")
    pp = p if kind == "power" else _KIND_P[kind]
    if pp is None:
        raise ValueError("kind='power' needs p")
    return power_mean(norm[cols], w, pp, eps)


def composite_variants(norm: pd.DataFrame, weight_sets: Mapping[str, Union[Mapping[str, float], Sequence[float]]],
                       kinds: Sequence[str] = ("arith", "geom", "harm", "min")) -> pd.DataFrame:
    """All (weight set x aggregation kind) composites as columns named ``<set>|<kind>``."""
    out = {}
    for (name, w), kind in itertools.product(weight_sets.items(), kinds):
        out[f"{name}|{kind}"] = build_composite(norm, w, kind)
    return pd.DataFrame(out, index=norm.index)


def random_weights(k: int, n: int, seed: int = 0, alpha: float = 1.0) -> np.ndarray:
    """n weight vectors from Dirichlet(alpha,...,alpha) over k components (rows sum to 1); seeded."""
    return np.random.default_rng(seed).dirichlet(np.full(k, alpha), size=n)


def weight_simplex_grid(k: int, step: float = 0.25) -> np.ndarray:
    """All k-vectors of non-negative multiples of ``step`` that sum to 1 (deterministic grid on the simplex)."""
    m = int(round(1.0 / step))
    rows = [c for c in itertools.product(range(m + 1), repeat=k) if sum(c) == m]
    return np.array(rows, dtype=float) / m


# --------------------------------------------------------------------------------------------------
# Rankings
# --------------------------------------------------------------------------------------------------
def model_ranking(per_image: pd.DataFrame, score_col: str, model_col: str = "model", higher_better: bool = True,
                  agg: str = "mean") -> pd.Series:
    """Mean (or median) of a per-image score per model, sorted best first."""
    s = per_image.groupby(model_col)[score_col].agg(agg)
    return s.sort_values(ascending=not higher_better)


def rank_table(scores: pd.DataFrame, higher_better: bool = True) -> pd.DataFrame:
    """Rank (1 = best) of every row (model) within each column (variant); ties get the average rank."""
    return scores.rank(ascending=not higher_better, method="average")


def kendall_tau_matrix(scores: pd.DataFrame) -> pd.DataFrame:
    """Pairwise Kendall tau-b between the columns (variants) of a models x variants score table."""
    from scipy.stats import kendalltau
    cols = list(scores.columns)
    m = pd.DataFrame(np.eye(len(cols)), index=cols, columns=cols)
    for a, b in itertools.combinations(cols, 2):
        t = kendalltau(scores[a], scores[b]).statistic
        m.loc[a, b] = m.loc[b, a] = t
    return m


# --------------------------------------------------------------------------------------------------
# Loading the per-(model, dataset) CSVs written by evaluate_sr.py / metrics_run_all.py
# --------------------------------------------------------------------------------------------------
def load_tables(directory, pattern: str = "*__*.csv", sep: str = "__") -> pd.DataFrame:
    """Concatenate ``<model>__<dataset>.csv`` files into one long table with columns ``model, dataset, image_id, <metrics>``."""
    from pathlib import Path
    frames = []
    for f in sorted(Path(directory).glob(pattern)):
        model, dataset = f.stem.split(sep, 1)
        df = pd.read_csv(f, dtype={"image_id": str})
        df.insert(0, "dataset", dataset)
        df.insert(0, "model", model)
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"no files matching {pattern} in {directory}")
    return pd.concat(frames, ignore_index=True)
