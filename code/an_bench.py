"""an_bench.py -- RQ1 / H1: do fidelity and perception metrics disagree on real SR models?  (lead-owned)

    $PY -I an_bench.py            -> results/bench_*.csv  (+ results/tables/*.tex)

Pre-registered tests (docs/analysis_plan_prespecified.md): per-model means with image-level bootstrap CIs; Kendall tau
between the model rankings induced by every pair of metrics; tau(PSNR ranking, metric ranking) with bootstrap CI.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from an_common import (FAMILY, FAMILY_PRETTY, FR, MODEL_ORDER, NR, PRETTY, PRETTY_METRIC, RESULTS, SEM, TABLES,  # noqa: E402
                       boot_model_means, df_to_latex, load_bench, ntire25_official)
import srq_stats as S  # noqa: E402

N_BOOT = 2000


def main() -> int:
    df = load_bench()
    models = [m for m in MODEL_ORDER if m in set(df.model)]
    n_models = len(models)
    cnt = df.groupby("key").model.nunique()
    keys_ok = cnt[cnt == n_models].index
    d = df[df.key.isin(keys_ok)].copy()
    print(f"models={n_models}  images with all models={len(keys_ok)} (of {df.key.nunique()})")
    d.to_csv(RESULTS / "bench_master.csv", index=False)
    metrics = [m for m in FR + NR + SEM if m in d.columns and d[m].notna().any()] + ["ntire25_img"]

    # ---- 1. per-model means with image-bootstrap CIs ---------------------------------------------------------------
    rows = []
    for m in metrics:
        sub = d.dropna(subset=[m])
        cnt_m = sub.groupby("key").model.nunique()
        sub = sub[sub.key.isin(cnt_m[cnt_m == n_models].index)]
        b = boot_model_means(sub, m, N_BOOT)
        for model, r in b.iterrows():
            rows.append(dict(metric=m, model=model, mean=r["mean"], lo=r["lo"], hi=r["hi"], n_images=sub.key.nunique()))
    means = pd.DataFrame(rows)
    means.to_csv(RESULTS / "bench_model_means_ci.csv", index=False)
    wide = means.pivot(index="model", columns="metric", values="mean").reindex(models)
    # official NTIRE aggregation (dataset means first, formula afterwards)
    wide["ntire25_official"] = [ntire25_official(wide.loc[m]) for m in models]
    wide.insert(0, "family", [FAMILY[m] for m in models])
    wide.to_csv(RESULTS / "bench_model_means.csv")

    # ---- 2. Kendall tau between metric-induced model rankings ------------------------------------------------------
    S.register_direction("ntire25_img", 1)
    tau = S.ranking_agreement_matrix(d, metrics, by="model")
    tau.to_csv(RESULTS / "bench_tau_matrix.csv")

    # ---- 3. H1: tau(PSNR, metric) with bootstrap CI over images ---------------------------------------------------
    piv = {m: d.pivot(index="key", columns="model", values=m).reindex(columns=models) for m in metrics if m not in ("nrqm", "pi")}
    keys = piv["psnr_y"].index
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(keys), (N_BOOT, len(keys)))
    sign = {m: S.DIRECTION[m] for m in piv}
    boot_means = {m: piv[m].to_numpy()[idx].mean(axis=1) * sign[m] for m in piv}      # [n_boot, n_models]
    base = piv["psnr_y"].to_numpy().mean(0)
    out = []
    for m in piv:
        if m == "psnr_y":
            continue
        pt = stats.kendalltau(base, piv[m].to_numpy().mean(0) * sign[m]).statistic
        bs = np.array([stats.kendalltau(boot_means["psnr_y"][i], boot_means[m][i]).statistic for i in range(N_BOOT)])
        out.append(dict(metric=m, tau_vs_psnr=pt, lo=np.nanpercentile(bs, 2.5), hi=np.nanpercentile(bs, 97.5),
                        h1_neg=bool(np.nanpercentile(bs, 97.5) < 0)))
    h1 = pd.DataFrame(out).sort_values("tau_vs_psnr")
    h1.to_csv(RESULTS / "bench_h1_tau_vs_psnr.csv", index=False)
    print(h1.to_string(index=False, float_format=lambda x: f"{x:+.2f}"))

    # ---- 4. family means (equal weight per model) and per-dataset tau ---------------------------------------------
    fam = d.groupby(["family", "key"])[metrics].mean().groupby("family").mean()
    fam.to_csv(RESULTS / "bench_family_means.csv")
    rows = []
    for ds, g in d.groupby("dataset"):
        for m in metrics:
            if m in ("psnr_y", "nrqm", "pi"):
                continue
            a = g.groupby("model")["psnr_y"].mean()
            b = g.groupby("model")[m].mean() * S.DIRECTION[m]
            rows.append(dict(dataset=ds, metric=m, tau_vs_psnr=stats.kendalltau(a.loc[models], b.loc[models]).statistic))
    pd.DataFrame(rows).pivot(index="metric", columns="dataset", values="tau_vs_psnr").to_csv(RESULTS / "bench_tau_vs_psnr_by_dataset.csv")

    # ---- 5. seed variance of the diffusion models -----------------------------------------------------------------
    seed2 = []
    for f in sorted((RESULTS / "metrics_seed2").glob("*__*.csv")):
        mdl, ds = f.stem.split("__")
        x = pd.read_csv(f, dtype={"image_id": str})
        x["model"] = mdl.replace("_s2", "")
        x["dataset"] = ds
        seed2.append(x)
    if seed2:
        s2 = pd.concat(seed2)
        s2["key"] = s2["dataset"] + "/" + s2["image_id"]
        rows = []
        for mdl, g2 in s2.groupby("model"):
            g1 = d[d.model == mdl].set_index("key")
            for m in [c for c in g2.columns if c in g1.columns and c in S.DIRECTION]:
                a = g1.loc[g2["key"], m].to_numpy(float)
                b = g2[m].to_numpy(float)
                ok = np.isfinite(a) & np.isfinite(b)
                if ok.sum() < 5:
                    continue
                rows.append(dict(model=mdl, metric=m, n=int(ok.sum()), mean_abs_diff=float(np.mean(np.abs(a[ok] - b[ok]))),
                                 sd_between_images=float(np.std(a[ok])), rel_noise=float(np.mean(np.abs(a[ok] - b[ok])) / (np.std(a[ok]) + 1e-12)),
                                 spearman_between_seeds=float(stats.spearmanr(a[ok], b[ok]).statistic)))
        sv = pd.DataFrame(rows)
        sv.to_csv(RESULTS / "bench_seed_variance.csv", index=False)
        print("\nseed variance (mean over diffusion models):")
        print(sv.groupby("metric")[["rel_noise", "spearman_between_seeds"]].mean().round(3).to_string())

    # ---- 6. compact LaTeX table of model means (main text) --------------------------------------------------------
    cols = [c for c in ["psnr_y", "ssim_y", "lpips_alex", "dists", "niqe", "musiq", "maniqa", "clipiqa", "ntire25_official"] if c in wide.columns]
    t = wide[["family"] + cols].copy()
    t.index = [PRETTY[m] for m in t.index]
    t["family"] = t["family"].map(FAMILY_PRETTY)
    t.columns = ["Family"] + [PRETTY_METRIC.get(c, "NTIRE-25 score" if c == "ntire25_official" else c) for c in cols]
    df_to_latex(t, TABLES / "bench_model_means.tex", index=True, bold_best={c: ("max" if S.DIRECTION.get(k, 1) > 0 else "min") for c, k in zip(t.columns[1:], cols)}, index_label="Model")
    print(f"\nwrote tables to {TABLES}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
