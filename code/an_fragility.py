"""an_fragility.py -- RQ5 / H4: how arbitrary is a composite perception score?  (lead-owned)

    $PY -I an_fragility.py

Uses the six NTIRE-2025 terms per model (dataset means over the core subset, as in the official script):
  t1=1-LPIPS  t2=1-DISTS  t3=CLIP-IQA  t4=MANIQA  t5=MUSIQ/100  t6=max(0,(10-NIQE)/10)
(a) re-aggregation order: mean-then-formula (official) vs formula-then-mean (per image);
(b) weight fragility: Dirichlet(1) random weights on the 6 terms (20,000 draws), three term scalings (raw NTIRE scale,
    min-max over models, z-score), three aggregators (arithmetic / geometric / harmonic);
(c) leave-one-term-out;  (d) which term contributes most of the between-model variance of the official score.
Outputs: results/fragility_*.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from an_common import FAMILY, MODEL_ORDER, PRETTY, RESULTS, load_bench, ntire25  # noqa: E402
import srq_stats as S  # noqa: E402

TERMS = ["t_lpips", "t_dists", "t_clipiqa", "t_maniqa", "t_musiq", "t_niqe"]


def terms(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"t_lpips": 1 - df["lpips_alex"], "t_dists": 1 - df["dists"], "t_clipiqa": df["clipiqa"],
                         "t_maniqa": df["maniqa"], "t_musiq": df["musiq"] / 100.0,
                         "t_niqe": np.maximum(0.0, (10.0 - df["niqe"]) / 10.0)}, index=df.index)


def main() -> int:
    df = load_bench()
    models = [m for m in MODEL_ORDER if m in set(df.model)]
    cnt = df.groupby("key").model.nunique()
    d = df[df.key.isin(cnt[cnt == len(models)].index)].copy()
    d = pd.concat([d, terms(d)], axis=1)
    print(f"{len(models)} models, {d.key.nunique()} images")

    # (a) aggregation order
    mt = d.groupby("model")[TERMS].mean().reindex(models)
    official = mt.sum(axis=1)                                   # mean-then-formula (max(0,.) already inside t_niqe of the per-image terms;
    mt_off = d.groupby("model")[["lpips_alex", "dists", "clipiqa", "maniqa", "musiq", "niqe"]].mean().reindex(models)
    official = ((1 - mt_off.lpips_alex) + (1 - mt_off.dists) + mt_off.clipiqa + mt_off.maniqa + mt_off.musiq / 100
                + np.maximum(0, (10 - mt_off.niqe) / 10))        # official order: clip applied to the dataset-mean NIQE
    per_img = d.groupby("model")["ntire25_img"].mean().reindex(models)
    agg = pd.DataFrame({"official": official, "per_image_mean": per_img, "family": [FAMILY[m] for m in models]})
    agg["rank_official"] = agg["official"].rank(ascending=False)
    agg["rank_per_image"] = agg["per_image_mean"].rank(ascending=False)
    agg.to_csv(RESULTS / "fragility_ntire_scores.csv")
    print(agg.round(3).sort_values("official", ascending=False).to_string())
    print("tau(official, per-image) =", round(stats.kendalltau(agg.official, agg.per_image_mean).statistic, 3))

    # (b) weight fragility under three scalings x three aggregators
    scalings = {
        "raw": mt.copy(),
        "minmax": (mt - mt.min()) / (mt.max() - mt.min()),
        "zscore01": ((mt - mt.mean()) / mt.std()).pipe(lambda z: (z - z.min().min()) / (z.max().max() - z.min().min())),
    }
    rows, win_rows, rank_rows = [], [], []
    for sc, Sdf in scalings.items():
        for kind in ("arith", "geo", "harm"):
            fr = S.weight_fragility(Sdf, n_draws=20000, kind=kind, seed=0)
            rows.append(dict(scaling=sc, aggregator=kind, base_winner=fr["base_ranking"].index[0],
                             p_winner_changes=fr["p_base_winner_changes"], tau_mean=fr["tau_mean"], tau_p05=fr["tau_p05"],
                             n_distinct_winners=int((fr["winner_prob"] > 0).sum()),
                             max_rank_range=float((fr["rank_max"] - fr["rank_min"]).max()),
                             median_rank_range=float((fr["rank_max"] - fr["rank_min"]).median())))
            for mdl, p in fr["winner_prob"].items():
                win_rows.append(dict(scaling=sc, aggregator=kind, model=mdl, p_win=float(p)))
            if kind == "arith":
                for mdl in models:
                    rank_rows.append(dict(scaling=sc, model=mdl, rank_min=fr["rank_min"][mdl], rank_max=fr["rank_max"][mdl],
                                          rank_mean=fr["rank_mean"][mdl], rank_base=fr["base_ranking"][mdl]))
    fragility = pd.DataFrame(rows)
    fragility.to_csv(RESULTS / "fragility_weights.csv", index=False)
    pd.DataFrame(win_rows).to_csv(RESULTS / "fragility_winners.csv", index=False)
    pd.DataFrame(rank_rows).to_csv(RESULTS / "fragility_rank_ranges.csv", index=False)
    print(fragility.round(3).to_string(index=False))

    # (c) leave-one-term-out (raw scale, equal weights)
    base_rank = mt.sum(axis=1).rank(ascending=False)
    lo = []
    for t in TERMS:
        r = mt.drop(columns=[t]).sum(axis=1).rank(ascending=False)
        lo.append(dict(dropped=t, tau_vs_full=stats.kendalltau(base_rank, r).statistic, winner=r.idxmin(), max_rank_shift=float((r - base_rank).abs().max())))
    pd.DataFrame(lo).to_csv(RESULTS / "fragility_leave_one_out.csv", index=False)
    print(pd.DataFrame(lo).round(3).to_string(index=False))

    # (d) variance decomposition of the official score across models
    var = mt.var()
    cov_share = {t: float(np.cov(mt[t], mt.sum(axis=1))[0, 1] / mt.sum(axis=1).var()) for t in TERMS}
    pd.DataFrame({"term": TERMS, "between_model_var": var.values, "share_of_score_variance": [cov_share[t] for t in TERMS]}).to_csv(
        RESULTS / "fragility_variance_share.csv", index=False)
    print({t: round(v, 3) for t, v in cov_share.items()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
