"""robust_c2_multiplicity.py -- C2: which 'best metric' claims survive a multiplicity correction?

    python -I robust_c2_multiplicity.py

For every human dataset (split 'all', SR outputs only) the default-weight metric with the highest pooled SRCC is compared with every other default-weight metric
by a paired cluster bootstrap over contents (srq_stats.paired_corr_diff, B = 5,000, the same resamples for both correlations, two-sided bootstrap p), and the
K - 1 p-values of the dataset are Holm-adjusted.  'default-weight' = library default weights (the PIPAL-trained MANIQA and TOPIQ-FR variants and the NR part of
the NTIRE-25 score are not candidates; the NTIRE-25 composite is).  A metric is 'not distinguishable from the best' when its Holm p >= 0.05.
Outputs: results/robustness/c2_best_vs_all.csv (one row per comparison), c2_best_summary.csv (one row per dataset).
The point estimate of every SRCC is checked against the published results/human_alignment.csv first.
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_common import B_ALL, DATASETS, NOT_DEFAULT, OUT, check_equal, published_human  # noqa: E402


def _cmp(args):
    ds, best, m = args
    import an_human as AH
    import srq_stats as S
    d = AH.load_ds(ds)
    r = S.paired_corr_diff(d, best, m, target="mos", group="content_id", kind="srcc", n_boot=B_ALL)
    r["dataset"] = ds
    return r


def main():
    import an_human as AH
    rows, summ = [], []
    for ds in DATASETS:
        d0 = AH.load_ds(ds)
        pub = published_human(ds, "all")
        metrics = [m for m in pub.index if m not in NOT_DEFAULT and m != "ntire25_nr" and m in d0.columns and d0[m].notna().sum() > 40]
        new = AH.evaluate(d0, metrics, 50).set_index("metric")             # point estimates only (B irrelevant)
        check_equal(f"C2 {ds} pooled SRCC", new.loc[metrics, "srcc"], pub.loc[metrics, "srcc"])
        best = new.srcc.idxmax()
        others = [m for m in metrics if m != best]
        with ProcessPoolExecutor(max_workers=16) as ex:
            res = list(ex.map(_cmp, [(ds, best, m) for m in others]))
        t = pd.DataFrame(res).rename(columns={"a": "best", "b": "other", "diff": "srcc_best_minus_other"})
        t["srcc_best"] = new.loc[best, "srcc"]
        t["srcc_other"] = new.loc[t.other, "srcc"].to_numpy()
        from srq_stats import holm
        t["p_holm"] = holm(t["p"])
        t["distinguishable_from_best_holm05"] = t["p_holm"] < 0.05
        rows.append(t)
        nd = t[~t.distinguishable_from_best_holm05]
        summ.append(dict(dataset=ds, n_metrics=len(metrics), best_metric=best, srcc_best=float(new.loc[best, "srcc"]), n_not_distinguishable=int(len(nd)),
                         not_distinguishable=";".join(nd.sort_values("srcc_other", ascending=False).other),
                         n_significantly_worse=int(t.distinguishable_from_best_holm05.sum()), best_survives_all=bool(len(nd) == 0)))
        print(f"[C2] {ds}: best {best} ({new.loc[best, 'srcc']:.3f}); not distinguishable (Holm p >= 0.05): {len(nd)} of {len(others)}: {list(nd.other)[:10]}", flush=True)
    pd.concat(rows, ignore_index=True).to_csv(OUT / "c2_best_vs_all.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "c2_best_summary.csv", index=False)


if __name__ == "__main__":
    main()
