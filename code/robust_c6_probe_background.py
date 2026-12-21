"""robust_c6_probe_background.py -- C6: are the text-probe results the same on natural-background probe images and on synthetic-background ones?

    python -I robust_c6_probe_background.py

The 600 probe images have either a synthetic background (392) or a natural photograph behind the text (208, labels.csv has_natural_bg).
(a) SSI (pooled, primary subset keep_easy, published matching rule) per metric for the two backgrounds and for all pairs; bootstrap over images, B = 5,000.
(b) Selection CER, paired difference to random selection, pairwise accuracy and within-image Spearman per metric for the two backgrounds (all 17 candidates; splits 'all' and 'test').
Outputs: results/robustness/c6_background_ssi.csv, c6_background_selection.csv, c6_background_summary.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_common import B_ALL, DATA, OUT, RESULTS, check_equal  # noqa: E402
from robust_c1_bootstrap import _halluc_inputs  # noqa: E402
from robust_probe import BENIGN_ALL, TOL_PUBLISHED, load_edit_inputs, select_with_random, ssi_pooled  # noqa: E402


def main():
    per, pairs, kind, direction = load_edit_inputs()
    ke = pairs[pairs.keep_easy]
    pub = pd.read_csv(RESULTS / "textprobe_edit_metric_response.csv")
    pub = pub[(pub.subset == "keep_easy") & (pub.variant == "pooled")].set_index("metric")
    metrics = [m for m in pub.index if m in per.columns]
    rows = []
    for name, sub in (("all", ke), ("synthetic_background", ke[ke.has_natural_bg == 0]), ("natural_background", ke[ke.has_natural_bg == 1])):
        for m in metrics:
            s, lo, hi, n, ncmp = ssi_pooled(per, sub, m, direction, TOL_PUBLISHED, BENIGN_ALL, B_ALL)
            rows.append(dict(background=name, metric=m, kind=kind.get(m, "CONTROL"), n_images=n, n_comparisons=ncmp, SSI=s, SSI_lo=lo, SSI_hi=hi))
    R = pd.DataFrame(rows)
    a = R[R.background == "all"].set_index("metric")
    check_equal("C6 pooled SSI of all keep_easy pairs vs published", a.loc[metrics, "SSI"], pub.loc[metrics, "SSI"])
    R["excludes_0.5"] = (R.SSI_lo > 0.5) | (R.SSI_hi < 0.5)
    R.to_csv(OUT / "c6_background_ssi.csv", index=False)

    AL, S, FAMILY, models, d, mets = _halluc_inputs()
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv", keep_default_na=False).set_index("id")
    d = d.assign(bg=d.id.map(lab["has_natural_bg"]).astype(int))
    pubh = pd.read_csv(RESULTS / "halluc_metric_detection.csv").set_index(["split", "metric"])
    rows2, summ = [], []
    for sp in ("test", "all"):
        for bg, bname in ((None, "all"), (0, "synthetic_background"), (1, "natural_background")):
            ds = d if sp == "all" else d[d.split == sp]
            if bg is not None:
                ds = ds[ds.bg == bg]
            ids = sorted(ds.id.unique())
            C = ds.pivot(index="id", columns="model", values="cer").reindex(index=ids, columns=models).to_numpy(float)
            fam = np.array([FAMILY[m] for m in models])
            Mx = {m: ds.pivot(index="id", columns="model", values=m).reindex(index=ids, columns=models).to_numpy(float) * S.DIRECTION[m] for m in mets}
            AL.N_BOOT = B_ALL
            res = AL.analyse(Mx, C, fam, sp, np.random.default_rng(0)).set_index("metric")
            summ.append(dict(split=sp, background=bname, n_images=len(ids), random_cer=float(C.mean()), oracle_cer=float(C.min(axis=1).mean()),
                             mean_cer_of_hat_l=float(C[:, models.index("hat_l")].mean())))
            for m in mets:
                r = select_with_random(Mx[m], C, B_ALL)
                rows2.append(dict(split=sp, background=bname, metric=m, n_images=len(ids), **r, rho_within=res.loc[m, "rho_within"], rho_lo=res.loc[m, "rho_lo"], rho_hi=res.loc[m, "rho_hi"],
                                  pair_acc=res.loc[m, "pair_acc"], pair_lo=res.loc[m, "pair_lo"], pair_hi=res.loc[m, "pair_hi"], n_pairs=int(res.loc[m, "n_pairs"])))
    R2 = pd.DataFrame(rows2)
    a2 = R2[R2.background == "all"].set_index(["split", "metric"])
    check_equal("C6 selection CER / pair accuracy / rho of all images vs published halluc_metric_detection.csv", a2.loc[pubh.index.intersection(a2.index), ["sel_cer", "pair_acc", "rho_within"]],
                pubh.loc[pubh.index.intersection(a2.index), ["sel_cer", "pair_acc", "rho_within"]])
    R2["diff_excludes_0"] = (R2.diff_lo > 0) | (R2.diff_hi < 0)
    R2.to_csv(OUT / "c6_background_selection.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "c6_background_summary.csv", index=False)
    # agreement between the two backgrounds
    s1 = R[R.background == "synthetic_background"].set_index("metric").SSI
    s2 = R[R.background == "natural_background"].set_index("metric").SSI
    c = s1.index.intersection(s2.index)
    print("SSI tau synthetic vs natural:", round(float(stats.kendalltau(s1[c], s2[c]).statistic), 3), "max |diff|", round(float((s1[c] - s2[c]).abs().max()), 3))
    print(pd.DataFrame(summ).to_string(index=False))


if __name__ == "__main__":
    main()
