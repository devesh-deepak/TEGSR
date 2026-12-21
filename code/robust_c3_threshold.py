"""robust_c3_threshold.py -- C3: does the pairwise accuracy A_m depend on the threshold of the human-score difference?

    python -I robust_c3_threshold.py

A_m is recomputed with the threshold |dMOS| >= t with t = any difference (0, ties excluded), 0.25 sd, 0.5 sd (published) and 1.0 sd of the human scores of the dataset,
as in an_human.content_stats (pairs inside one content, ties of the metric count 0.5); 95 % cluster bootstrap over contents (B = 5,000).  The values at 0.5 sd are checked against the
published results/human_alignment.csv.  Kendall tau between the orderings of the metrics by A_m at the thresholds is reported per dataset, and whether the four pixel
metrics (PSNR, SSIM, MS-SSIM, FSIM) stay below 0.5 on SRIQA-Bench.
Outputs: results/robustness/c3_threshold_pairacc.csv, c3_threshold_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_common import B_ALL, DATASETS, NOT_DEFAULT, OUT, check_equal, published_human  # noqa: E402

THR = [("any", 0.0), ("0.25sd", 0.25), ("0.5sd", 0.5), ("1.0sd", 1.0)]
PIXEL = ["psnr_y", "ssim_y", "ms_ssim", "fsim"]


def main():
    import an_human as AH
    import srq_stats as S
    rows, summ = [], []
    for ds in DATASETS:
        d = AH.load_ds(ds)
        pub = published_human(ds, "all")
        metrics = [m for m in pub.index if m not in NOT_DEFAULT and m != "ntire25_nr" and m in d.columns and d[m].notna().sum() > 40]
        y = d["mos"].to_numpy(float)
        contents = d["content_id"].astype(str).to_numpy()
        nc = len(set(contents))
        rng = np.random.default_rng(0)
        picks = rng.integers(0, nc, (B_ALL, nc))
        sd = np.nanstd(y)
        acc = {}
        for m in metrics:
            x = d[m].to_numpy(float) * S.DIRECTION[m]
            for tname, t in THR:
                gap = max(t * sd, 1e-12)
                _, ag, tot = AH.content_stats(d, x, y, gap)
                a = float(ag.sum() / max(tot.sum(), 1.0))
                bs = np.array([ag[p].sum() / max(tot[p].sum(), 1.0) for p in picks])
                lo, hi = np.nanpercentile(bs, [2.5, 97.5])
                rows.append(dict(dataset=ds, metric=m, threshold=tname, threshold_in_sd=t, n_pairs=int(tot.sum()), pair_acc=a, pair_lo=lo, pair_hi=hi))
                acc[(m, tname)] = a
        t05 = pd.DataFrame([r for r in rows if r["dataset"] == ds and r["threshold"] == "0.5sd"]).set_index("metric")
        check_equal(f"C3 {ds} A_m at 0.5 sd", t05.loc[metrics, "pair_acc"], pub.loc[metrics, "pair_acc"])
        A = pd.DataFrame({tn: [acc[(m, tn)] for m in metrics] for tn, _ in THR}, index=metrics)
        taus = {f"tau_{a}_vs_{b}": float(stats.kendalltau(A[a], A[b]).statistic) for i, (a, _) in enumerate(THR) for (b, _) in THR[i + 1:]}
        s = dict(dataset=ds, n_metrics=len(metrics), **taus)
        px = [m for m in PIXEL if m in metrics]
        for tn, _ in THR:
            s[f"pixel_below_0.5_{tn}"] = ";".join(f"{m}:{A.loc[m, tn]:.3f}" for m in px) if px else ""
            s[f"n_pixel_below_0.5_{tn}"] = int(sum(A.loc[m, tn] < 0.5 for m in px)) if px else np.nan
        s["best_metric_by_A_any"] = A["any"].idxmax()
        s["best_metric_by_A_0.5sd"] = A["0.5sd"].idxmax()
        s["best_metric_by_A_1.0sd"] = A["1.0sd"].idxmax()
        summ.append(s)
        print(f"[C3] {ds}: " + ", ".join(f"{k}={v:.3f}" for k, v in taus.items()), flush=True)
    pd.DataFrame(rows).to_csv(OUT / "c3_threshold_pairacc.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "c3_threshold_summary.csv", index=False)


if __name__ == "__main__":
    main()
