"""robust_c9_effect_size.py -- C9 (extra, for review comment 20): what does a difference of 0.05 in SRCC mean for the ranking of metrics?

    python -I robust_c9_effect_size.py

From results/human_alignment.csv (split 'all', default-weight metrics): per dataset the median gap in pooled SRCC between metrics that are adjacent in the ranking, the number of rank
positions a difference of 0.05 corresponds to (mean over metrics of the number of other metrics whose SRCC lies within +-0.05), the median half-width of the 95 % interval of the SRCC
and the share of metric pairs whose SRCC differs by less than 0.05.  Output: results/robustness/c9_effect_size.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_common import DATASETS, NOT_DEFAULT, OUT, RESULTS  # noqa: E402


def main():
    h = pd.read_csv(RESULTS / "human_alignment.csv")
    rows = []
    for ds in DATASETS:
        d = h[(h.dataset == ds) & (h.split == "all") & ~h.metric.isin(NOT_DEFAULT) & (h.metric != "ntire25_nr")].dropna(subset=["srcc"]).sort_values("srcc", ascending=False)
        s = d.srcc.to_numpy()
        gaps = -np.diff(s)
        within = [(np.abs(s - v) <= 0.05).sum() - 1 for v in s]
        iu = np.triu_indices(len(s), 1)
        pair_gap = np.abs(s[:, None] - s[None, :])[iu]
        rows.append(dict(dataset=ds, n_metrics=len(s), srcc_best=float(s[0]), srcc_worst=float(s[-1]), srcc_range=float(s[0] - s[-1]), median_gap_adjacent_ranks=float(np.median(gaps)),
                         mean_n_metrics_within_0_05=float(np.mean(within)), share_metric_pairs_within_0_05=float((pair_gap < 0.05).mean()),
                         median_ci_halfwidth=float(((d.srcc_hi - d.srcc_lo) / 2).median()), max_ci_halfwidth=float(((d.srcc_hi - d.srcc_lo) / 2).max())))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "c9_effect_size.csv", index=False)
    pd.set_option("display.width", 220)
    print(r.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
