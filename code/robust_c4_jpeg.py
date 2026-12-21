"""robust_c4_jpeg.py -- C4: does the semantic sensitivity index (SSI) depend on how well the JPEG corruptions match the MSE of the edit?

    python -I robust_c4_jpeg.py

Pooled SSI (primary subset keep_easy, 530 pairs) of every metric, recomputed with the JPEG comparison restricted to pairs whose relative MSE error is within 10 % (the published rule,
blur, noise and shift within 2 %), within 5 %, within 2 %, and with the JPEG corruption left out altogether.  The published rule is reproduced first (point estimates must equal
results/textprobe_edit_metric_response.csv); intervals are 95 % bootstrap over images with B = 5,000 and an independent seed (the published intervals came from one random stream shared
by all subsets).  Outputs: results/robustness/c4_jpeg_ssi.csv, c4_jpeg_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_common import B_ALL, OUT, RESULTS, check_equal  # noqa: E402
from robust_probe import BENIGN_ALL, TOL_PUBLISHED, load_edit_inputs, ssi_pooled  # noqa: E402

SCEN = {"published_jpeg10": (dict(TOL_PUBLISHED), BENIGN_ALL), "jpeg5": (dict(TOL_PUBLISHED, jpeg=0.05), BENIGN_ALL), "jpeg2": (dict(TOL_PUBLISHED, jpeg=0.02), BENIGN_ALL),
        "no_jpeg": (dict(TOL_PUBLISHED), ["blur", "noise", "shift"])}


def main():
    per, pairs, kind, direction = load_edit_inputs()
    ke = pairs[pairs.keep_easy]
    pub = pd.read_csv(RESULTS / "textprobe_edit_metric_response.csv")
    pub = pub[(pub.subset == "keep_easy") & (pub.variant == "pooled")].set_index("metric")
    metrics = [m for m in pub.index if m in per.columns]
    rows = []
    for sc, (tol, benign) in SCEN.items():
        for m in metrics:
            s, lo, hi, n, ncmp = ssi_pooled(per, ke, m, direction, tol, benign, B_ALL)
            rows.append(dict(scenario=sc, metric=m, kind=kind.get(m, "CONTROL"), n_images=n, n_comparisons=ncmp, SSI=s, SSI_lo=lo, SSI_hi=hi))
    res = pd.DataFrame(rows)
    p0 = res[res.scenario == "published_jpeg10"].set_index("metric")
    mm = [m for m in metrics if m in p0.index]
    check_equal("C4 published rule: pooled SSI of keep_easy", p0.loc[mm, "SSI"], pub.loc[mm, "SSI"])
    check_equal("C4 published rule: n images", p0.loc[mm, "n_images"], pub.loc[mm, "n"])
    res["SSI_published"] = res.metric.map(pub["SSI"])
    res["delta_vs_published"] = res.SSI - res.SSI_published
    res["excludes_0.5"] = (res.SSI_lo > 0.5) | (res.SSI_hi < 0.5)
    res.to_csv(OUT / "c4_jpeg_ssi.csv", index=False)
    summ = []
    base = res[res.scenario == "published_jpeg10"].set_index("metric")
    for sc in SCEN:
        g = res[res.scenario == sc].set_index("metric")
        common = g.index.intersection(base.index)
        r = dict(scenario=sc, n_pairs_jpeg_used=int((ke.relerr_jpeg.abs() <= SCEN[sc][0]["jpeg"]).sum()) if "jpeg" in SCEN[sc][1] else 0, n_metrics=len(common),
                 max_abs_SSI_change=float((g.loc[common, "SSI"] - base.loc[common, "SSI"]).abs().max()), mean_abs_SSI_change=float((g.loc[common, "SSI"] - base.loc[common, "SSI"]).abs().mean()),
                 metric_of_max_change=str((g.loc[common, "SSI"] - base.loc[common, "SSI"]).abs().idxmax()),
                 n_side_of_05_changed=int((np.sign(g.loc[common, "SSI"] - 0.5) != np.sign(base.loc[common, "SSI"] - 0.5)).sum()),
                 n_excl05_status_changed=int((g.loc[common, "excludes_0.5"] != base.loc[common, "excludes_0.5"]).sum()),
                 kendall_tau_ordering_vs_published=float(stats.kendalltau(g.loc[common, "SSI"], base.loc[common, "SSI"]).statistic))
        summ.append(r)
    S = pd.DataFrame(summ)
    S.to_csv(OUT / "c4_jpeg_summary.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
