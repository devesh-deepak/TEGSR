"""srq_stats.py -- statistics for the SR-metric study (lead-owned).

All functions are pure numpy/scipy/pandas, deterministic given `seed`.

Conventions
-----------
* `direction`: +1 if a higher metric value means better quality, -1 if lower is better.  Correlations
  are always computed on the *signed* metric (metric * direction) so that a positive correlation with MOS /
  a positive Kendall tau between two metrics means "agree".
* Cluster bootstrap: rows are resampled by *group* (content / reference image / model-independent unit),
  never row-by-row, because rows of the same content are not independent.
"""
from __future__ import annotations

import itertools
from typing import Callable, Dict, Iterable, Sequence

import numpy as np
import pandas as pd
from scipy import optimize, stats

# --------------------------------------------------------------------------------------
# Metric directions (extended at runtime via register_direction)
# --------------------------------------------------------------------------------------
DIRECTION: Dict[str, int] = {
    # FR
    "psnr_y": 1, "ssim_y": 1, "lpips_alex": -1, "lpips_vgg": -1, "dists": -1,
    # NR
    "niqe": -1, "brisque": -1, "nrqm": 1, "pi": -1, "musiq": 1, "maniqa": 1, "maniqa_pipal": 1,
    "clipiqa": 1, "clipiqa_plus": 1, "topiq_nr": 1, "liqe": 1, "arniqa": 1, "qualiclip": 1,
    # extras / composites / semantic
    "lr_cons_psnr": 1, "dino_sim_hr": 1, "dino_sim_lr": 1, "clip_sim_hr": 1, "ntire25_score": 1,
    # task-level
    "cer": -1, "exact": 1,
}


def register_direction(name: str, direction: int) -> None:
    assert direction in (-1, 1)
    DIRECTION[name] = direction


def signed(x, metric: str):
    return np.asarray(x, dtype=float) * DIRECTION[metric]


# --------------------------------------------------------------------------------------
# Basic correlations
# --------------------------------------------------------------------------------------
def _clean(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    m = np.isfinite(x) & np.isfinite(y)
    return x[m], y[m]


def srcc(x, y) -> float:
    x, y = _clean(x, y)
    return float(stats.spearmanr(x, y).statistic) if len(x) > 2 and np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan


def krcc(x, y) -> float:
    x, y = _clean(x, y)
    return float(stats.kendalltau(x, y).statistic) if len(x) > 2 and np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan


def plcc(x, y) -> float:
    x, y = _clean(x, y)
    return float(stats.pearsonr(x, y).statistic) if len(x) > 2 and np.ptp(x) > 0 and np.ptp(y) > 0 else np.nan


def logistic4(x, b1, b2, b3, b4):
    """VQEG 4-parameter monotonic logistic: (b1-b2)/(1+exp(-(x-b3)/|b4|)) + b2."""
    return (b1 - b2) / (1.0 + np.exp(-(x - b3) / (abs(b4) + 1e-12))) + b2


def fit_logistic4(x, y):
    """Fit the 4PL mapping of objective scores x to subjective scores y. Returns params or None."""
    x, y = _clean(x, y)
    if len(x) < 8 or np.ptp(x) == 0:
        return None
    p0 = [np.max(y), np.min(y), np.mean(x), max(np.std(x) / 4.0, 1e-6)]
    try:
        popt, _ = optimize.curve_fit(logistic4, x, y, p0=p0, maxfev=20000)
        return popt
    except Exception:
        return None


def plcc_mapped(x, y, params=None) -> float:
    """PLCC after 4PL mapping (falls back to raw PLCC if the fit fails). `params` fixes the mapping."""
    x, y = _clean(x, y)
    p = params if params is not None else fit_logistic4(x, y)
    if p is None:
        return plcc(x, y)
    return plcc(logistic4(x, *p), y)


# --------------------------------------------------------------------------------------
# Cluster bootstrap
# --------------------------------------------------------------------------------------
def _group_index(groups: Sequence) -> list[np.ndarray]:
    groups = pd.Series(np.asarray(groups))
    return [np.asarray(ix) for ix in groups.groupby(groups, sort=True).indices.values()]


def cluster_bootstrap_stat(groups: Sequence, fn: Callable[[np.ndarray], float], n_boot: int = 5000,
                           seed: int = 0, alpha: float = 0.05):
    """Resample groups with replacement; fn receives the concatenated row indices. Returns (point, lo, hi, boots)."""
    gi = _group_index(groups)
    n = len(gi)
    rng = np.random.default_rng(seed)
    point = fn(np.concatenate(gi))
    boots = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n, n)
        boots[b] = fn(np.concatenate([gi[i] for i in pick]))
    lo, hi = np.nanpercentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi), boots


def corr_with_ci(df: pd.DataFrame, metric: str, target: str = "mos", group: str = "content_id",
                 kind: str = "srcc", n_boot: int = 2000, seed: int = 0, direction: int | None = None) -> dict:
    """Correlation of signed `metric` with `target`, cluster-bootstrap 95 % CI over `group`."""
    d = DIRECTION[metric] if direction is None else direction
    x = df[metric].to_numpy(float) * d
    y = df[target].to_numpy(float)
    f = {"srcc": srcc, "krcc": krcc, "plcc": plcc}[kind]
    if kind == "plcc_mapped":
        pass
    pt, lo, hi, _ = cluster_bootstrap_stat(df[group].to_numpy(), lambda ix: f(x[ix], y[ix]), n_boot, seed)
    return {"metric": metric, "kind": kind, "value": pt, "ci_lo": lo, "ci_hi": hi, "n": len(df)}


def paired_corr_diff(df: pd.DataFrame, metric_a: str, metric_b: str, target: str = "mos",
                     group: str = "content_id", kind: str = "srcc", n_boot: int = 2000, seed: int = 0) -> dict:
    """Bootstrap the difference corr(a,target)-corr(b,target) on the SAME resamples. Two-sided bootstrap p."""
    df = df[np.isfinite(df[metric_a].to_numpy(float)) & np.isfinite(df[metric_b].to_numpy(float)) & np.isfinite(df[target].to_numpy(float))]
    xa = df[metric_a].to_numpy(float) * DIRECTION[metric_a]
    xb = df[metric_b].to_numpy(float) * DIRECTION[metric_b]
    y = df[target].to_numpy(float)
    f = {"srcc": srcc, "krcc": krcc, "plcc": plcc}[kind]
    pt, lo, hi, boots = cluster_bootstrap_stat(df[group].to_numpy(), lambda ix: f(xa[ix], y[ix]) - f(xb[ix], y[ix]),
                                               n_boot, seed)
    p = 2 * min(np.nanmean(boots <= 0), np.nanmean(boots >= 0))
    return {"a": metric_a, "b": metric_b, "diff": pt, "ci_lo": lo, "ci_hi": hi, "p": float(min(1.0, max(p, 1.0 / n_boot)))}


def holm(pvals: Iterable[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values (same order as input)."""
    p = np.asarray(list(pvals), dtype=float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    m = len(p)
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


# --------------------------------------------------------------------------------------
# Pairwise agreement
# --------------------------------------------------------------------------------------
def pairwise_accuracy(df: pd.DataFrame, metric: str, target: str = "mos", group: str = "content_id",
                      min_gap: float = 0.0, direction: int | None = None, target_direction: int = 1) -> dict:
    """Within each `group`, over all pairs whose targets differ by >= min_gap: fraction of pairs in which the
    metric orders the pair the same way as the target. Ties in the metric count as 0.5."""
    d = DIRECTION[metric] if direction is None else direction
    agree = total = 0.0
    for _, g in df.groupby(group, sort=False):
        x = g[metric].to_numpy(float) * d
        y = g[target].to_numpy(float) * target_direction
        dx = x[:, None] - x[None, :]
        dy = y[:, None] - y[None, :]
        iu = np.triu_indices(len(g), 1)
        dx, dy = dx[iu], dy[iu]
        m = np.abs(dy) >= max(min_gap, 1e-12)
        if not m.any():
            continue
        s = np.sign(dx[m]) * np.sign(dy[m])
        agree += float((s > 0).sum() + 0.5 * (s == 0).sum())
        total += float(m.sum())
    return {"metric": metric, "acc": agree / total if total else np.nan, "n_pairs": int(total)}


# --------------------------------------------------------------------------------------
# Rankings and agreement between metrics
# --------------------------------------------------------------------------------------
def ranking_from_means(df: pd.DataFrame, metric: str, by: str = "model") -> pd.Series:
    """Model ranks (1 = best) from per-model mean of the signed metric."""
    m = df.groupby(by)[metric].mean() * DIRECTION[metric]
    return m.rank(ascending=False, method="average")


def kendall_between_rankings(r1: pd.Series, r2: pd.Series) -> float:
    idx = r1.index.intersection(r2.index)
    return krcc(r1.loc[idx].to_numpy(), r2.loc[idx].to_numpy())


def ranking_agreement_matrix(df: pd.DataFrame, metrics: Sequence[str], by: str = "model") -> pd.DataFrame:
    """Kendall tau between model rankings induced by each pair of metrics (signed so + = agree)."""
    R = {m: ranking_from_means(df, m, by) for m in metrics}
    M = pd.DataFrame(index=metrics, columns=metrics, dtype=float)
    for a, b in itertools.product(metrics, metrics):
        M.loc[a, b] = kendall_between_rankings(R[a], R[b])
    return M


def per_image_rank_agreement(df: pd.DataFrame, metric_a: str, metric_b: str, by: str = "model",
                             image: str = "image") -> tuple[float, float, float]:
    """Mean Kendall tau between metric_a and metric_b model rankings computed *within each image*;
    returns (mean, lo, hi) with an image-level bootstrap 95 % CI."""
    taus = []
    for _, g in df.groupby(image, sort=False):
        taus.append(krcc(g[metric_a].to_numpy(float) * DIRECTION[metric_a], g[metric_b].to_numpy(float) * DIRECTION[metric_b]))
    taus = np.asarray(taus, float)
    taus = taus[np.isfinite(taus)]
    rng = np.random.default_rng(0)
    boots = [np.mean(rng.choice(taus, len(taus))) for _ in range(2000)]
    return float(np.mean(taus)), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


# --------------------------------------------------------------------------------------
# Composite scores and weight fragility
# --------------------------------------------------------------------------------------
def aggregate(S: np.ndarray, w: np.ndarray, kind: str = "arith", eps: float = 1e-6) -> np.ndarray:
    """S: [n_items, n_terms] in [0,1] (higher=better); w: [n_terms] (sums to 1). kind in arith|geo|harm|min."""
    S = np.clip(S, eps, 1.0)
    if kind == "arith":
        return S @ w
    if kind == "geo":
        return np.exp(np.log(S) @ w)
    if kind == "harm":
        return 1.0 / ((1.0 / S) @ w)
    if kind == "min":
        return np.where(w > 0, S, np.inf).min(axis=1)
    raise ValueError(kind)


def weight_fragility(S: pd.DataFrame, n_draws: int = 20000, kind: str = "arith", seed: int = 0,
                     base_weights: np.ndarray | None = None, concentration: float = 1.0) -> dict:
    """How much does the model ranking depend on the (arbitrary) term weights?

    S: DataFrame index=model, columns=terms, values in [0,1], higher = better.
    Draw weights from Dirichlet(concentration) on the simplex; for each draw rank the models.
    Returns winner probabilities, per-model rank range / mean rank, and the distribution of Kendall tau to
    the base (equal-weight by default) ranking."""
    rng = np.random.default_rng(seed)
    k = S.shape[1]
    base_w = np.ones(k) / k if base_weights is None else np.asarray(base_weights, float) / np.sum(base_weights)
    base_score = aggregate(S.to_numpy(), base_w, kind)
    base_rank = stats.rankdata(-base_score)
    W = rng.dirichlet(np.full(k, concentration), size=n_draws)
    ranks = np.empty((n_draws, len(S)))
    taus = np.empty(n_draws)
    for i, w in enumerate(W):
        sc = aggregate(S.to_numpy(), w, kind)
        ranks[i] = stats.rankdata(-sc)
        taus[i] = stats.kendalltau(ranks[i], base_rank).statistic
    winners = pd.Series(np.argmin(ranks, axis=1)).map(dict(enumerate(S.index))).value_counts(normalize=True)
    out = {
        "base_ranking": pd.Series(base_rank, index=S.index).sort_values(),
        "winner_prob": winners,
        "rank_min": pd.Series(ranks.min(0), index=S.index),
        "rank_max": pd.Series(ranks.max(0), index=S.index),
        "rank_mean": pd.Series(ranks.mean(0), index=S.index),
        "tau_mean": float(np.nanmean(taus)),
        "tau_p05": float(np.nanpercentile(taus, 5)),
        "p_base_winner_changes": float(1.0 - winners.get(S.index[int(np.argmin(base_rank))], 0.0)),
    }
    return out


def minmax(s: pd.Series, lo: float | None = None, hi: float | None = None, invert: bool = False) -> pd.Series:
    lo = s.min() if lo is None else lo
    hi = s.max() if hi is None else hi
    z = (s - lo) / (hi - lo + 1e-12)
    z = z.clip(0, 1)
    return 1 - z if invert else z
