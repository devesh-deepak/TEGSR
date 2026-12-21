"""robust_c5_matched.py -- C5: text-probe selection and pairwise accuracy restricted to models that were trained for the bicubic LR input of the probe.

    python -I robust_c5_matched.py

Candidate pools (the 290 test images with a readable ground truth, EasyOCR + RapidOCR; split 'test' as in Table of the paper, plus 'all' = dev + test):
  all17            the 17 outputs of the audit (reproduces results/halluc_metric_detection.csv, checked)
  matched10        bicubic + EDSR, RRDB-PSNR, SwinIR-M, Swin2SR, HAT-L, ESRGAN, LDM-SR, SD-x4, ResShift (trained for bicubic LR)
  matched_gen4     ESRGAN, LDM-SR, SD-x4, ResShift (matched generative models only)
  generative_all   the nine generative models (GAN + diffusion), all of them
Per metric: selection CER (an_halluc convention), random-selection CER of the pool, oracle CER, the paired per-image difference selection - random with a 95 % bootstrap over images
(B = 5,000), pairwise accuracy (correct vs wrong outputs of the same image) with 95 % CI, within-image Spearman with -CER.
Outputs: results/robustness/c5_matched_selection.csv, c5_matched_summary.csv (pool statistics)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_common import B_ALL, OUT, RESULTS, check_equal  # noqa: E402
from robust_c1_bootstrap import _halluc_inputs  # noqa: E402
from robust_probe import select_with_random  # noqa: E402

POOLS = {"all17": None,
         "matched10": ["bicubic", "edsr", "rrdb_psnr", "swinir_cls", "swin2sr_cls", "hat_l", "esrgan", "ldm_sr", "sd_x4", "resshift"],
         "matched_gen4": ["esrgan", "ldm_sr", "sd_x4", "resshift"]}


def main():
    AL, S, FAMILY, models, d, metrics = _halluc_inputs()
    pools = dict(POOLS)
    pools["all17"] = list(models)
    pools["generative_all"] = [m for m in models if FAMILY[m] in ("gan", "diffusion")]
    pub = pd.read_csv(RESULTS / "halluc_metric_detection.csv").set_index(["split", "metric"])
    rows, summ = [], []
    for sp in ("test", "all"):
        ds = d if sp == "all" else d[d.split == sp]
        ids = sorted(ds.id.unique())
        for pname, pm in pools.items():
            pm = [m for m in models if m in pm]                        # keep the audit order
            C = ds.pivot(index="id", columns="model", values="cer").reindex(index=ids, columns=pm).to_numpy(float)
            fam = np.array([FAMILY[m] for m in pm])
            Mx = {m: ds.pivot(index="id", columns="model", values=m).reindex(index=ids, columns=pm).to_numpy(float) * S.DIRECTION[m] for m in metrics}
            AL.N_BOOT = B_ALL
            rng = np.random.default_rng(0)
            res = AL.analyse(Mx, C, fam, sp, rng).set_index("metric")
            n_correct_wrong = int(((C <= 1e-9).any(axis=1) & (C >= AL.WRONG_CER).any(axis=1)).sum())
            summ.append(dict(split=sp, pool=pname, n_models=len(pm), n_images=len(ids), models=";".join(pm), random_cer=float(C.mean()), oracle_cer=float(C.min(axis=1).mean()),
                             images_with_correct_and_wrong_output=n_correct_wrong, mean_cer_of_pool=float(C.mean())))
            for m in metrics:
                r = select_with_random(Mx[m], C, B_ALL)
                rows.append(dict(split=sp, pool=pname, metric=m, n_images=len(ids), n_models=len(pm), **r, rho_within=res.loc[m, "rho_within"], rho_lo=res.loc[m, "rho_lo"], rho_hi=res.loc[m, "rho_hi"],
                                 pair_acc=res.loc[m, "pair_acc"], pair_lo=res.loc[m, "pair_lo"], pair_hi=res.loc[m, "pair_hi"], n_pairs=int(res.loc[m, "n_pairs"]),
                                 sel_lo=res.loc[m, "sel_lo"], sel_hi=res.loc[m, "sel_hi"]))
    R = pd.DataFrame(rows)
    a = R[(R.pool == "all17")].set_index(["split", "metric"])
    check_equal("C5 all17 pool: selection CER, pair accuracy, within-image rho (point estimates) vs published halluc_metric_detection.csv",
                a.loc[[i for i in a.index if i in pub.index], ["sel_cer", "pair_acc", "rho_within"]], pub.loc[[i for i in a.index if i in pub.index], ["sel_cer", "pair_acc", "rho_within"]], tol=1e-9)
    R["diff_excludes_0"] = (R.diff_lo > 0) | (R.diff_hi < 0)
    R["better_than_random"] = R.diff_hi < 0
    R.to_csv(OUT / "c5_matched_selection.csv", index=False)
    pd.DataFrame(summ).to_csv(OUT / "c5_matched_summary.csv", index=False)
    t = R[(R.split == "test")].pivot(index="metric", columns="pool", values="diff_vs_random")
    pd.set_option("display.width", 200)
    print(t.round(4).sort_values("all17").to_string())


if __name__ == "__main__":
    main()
