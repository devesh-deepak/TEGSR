"""vlm_iqa_summarize.py -- quick per-model summaries and a human-MOS sanity table from the per-image CSVs in results/vlm/.

  $REV/.venv/bin/python -I vlm_iqa_summarize.py
Writes results/vlm/summary_by_model.csv and results/vlm/human_sanity_srcc.csv (small).  Sanity numbers are descriptive only; the
paper's statistics (bootstrap, Holm, 4PL) are done by the lead's engine on the per-image files.
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

import srq_stats as ST
from srq_common import RESULTS

V = RESULTS / "vlm"
FAMILY = {"bicubic": "interp", "edsr": "psnr", "rrdb_psnr": "psnr", "swinir_cls": "psnr", "hat_l": "psnr", "swin2sr_cls": "psnr",
          "bsrnet": "psnr", "realesrnet": "psnr", "esrgan": "gan", "realesrgan": "gan", "swinir_gan": "gan", "bsrgan": "gan",
          "ldm_sr": "diffusion", "sd_x4": "diffusion", "seesr": "diffusion", "osediff": "diffusion", "resshift": "diffusion", "hr": "gt"}


def per_model(df: pd.DataFrame, col: str, name: str, extra=()) -> pd.DataFrame:
    g = df.groupby("model")[col]
    t = pd.DataFrame({"n": g.size(), "mean": g.mean(), "sd": g.std()})
    t["se"] = t["sd"] / np.sqrt(t["n"])
    if col == "p_same":
        t["frac_p_gt_0.5"] = df.assign(h=(df[col] > 0.5)).groupby("model")["h"].mean()
    t.insert(0, "metric", name)
    t["family"] = [FAMILY.get(m.replace("_s2", ""), "?") for m in t.index]
    return t.reset_index()


def main() -> None:
    rows = []
    for fn, col, name in [("qalign__bench.csv", "qalign", "qalign/bench"), ("qalign__textprobe.csv", "qalign", "qalign/textprobe"),
                          ("judge__bench.csv", "p_same", "judge/bench"), ("judge__textprobe.csv", "p_same", "judge/textprobe")]:
        f = V / fn
        if f.exists():
            df = pd.read_csv(f)
            t = per_model(df, col, name)
            rows.append(t)
            print(f"\n== {name}  ({len(df)} rows)")
            print(t.drop(columns="metric").sort_values("mean", ascending=False).round(3).to_string(index=False))
    if rows:
        pd.concat(rows).to_csv(V / "summary_by_model.csv", index=False, float_format="%.5g")
    # human sanity: SRCC(qalign, MOS) on exactly the rows scored
    import lead_eval_human as L
    out = []
    for ds in ["sriqa_bench", "disrqad", "ma2017", "pipal"]:
        f = V / f"qalign__{ds}.csv"
        if not f.exists():
            continue
        q = pd.read_csv(f)
        d = L.load(ds).merge(q, on="id")
        x, y, g = d["qalign"].to_numpy(), d["mos"].to_numpy(), d["content_id"].to_numpy()
        pt, lo, hi, _ = ST.cluster_bootstrap_stat(g, lambda ix: ST.srcc(x[ix], y[ix]), n_boot=2000, seed=0)
        per = [ST.srcc(x[g == c], y[g == c]) for c in sorted(set(g)) if (g == c).sum() >= 5]
        rec = dict(dataset=ds, n_rows=len(d), n_contents=len(set(g)), pooled_srcc=pt, ci_lo=lo, ci_hi=hi, mean_within_content_srcc=float(np.nanmean(per)) if per else np.nan,
                   n_contents_used_within=len(per))
        if ds == "sriqa_bench":
            sr = d[~d["is_gt"].astype(bool)]
            rec["pooled_srcc_sr_rows_only"] = ST.srcc(sr["qalign"], sr["mos"])
            rec["gt_rows_mean_qalign"] = float(d.loc[d["is_gt"].astype(bool), "qalign"].mean())
            rec["sr_rows_mean_qalign"] = float(sr["qalign"].mean())
        out.append(rec)
        print("\n[human sanity]", rec)
    # judge vs SRIQA-Bench MOS (SR rows, reference = GT) and judge-vs-qalign agreement on the SR outputs
    f = V / "judge__sriqa_bench.csv"
    if f.exists():
        d = L.load("sriqa_bench").merge(pd.read_csv(f), on="id")
        x, y, g = d["p_same"].to_numpy(), d["mos"].to_numpy(), d["content_id"].to_numpy()
        pt, lo, hi, _ = ST.cluster_bootstrap_stat(g, lambda ix: ST.srcc(x[ix], y[ix]), n_boot=2000, seed=0)
        per = [ST.srcc(x[g == c], y[g == c]) for c in sorted(set(g)) if (g == c).sum() >= 5]
        rec = dict(dataset="sriqa_bench[judge p_same, SR rows]", n_rows=len(d), n_contents=len(set(g)), pooled_srcc=pt, ci_lo=lo, ci_hi=hi,
                   mean_within_content_srcc=float(np.nanmean(per)), n_contents_used_within=len(per))
        out.append(rec)
        print("\n[human sanity]", rec)
    for fj, fq, keys, name in [("judge__textprobe.csv", "qalign__textprobe.csv", ["model", "id"], "textprobe"),
                               ("judge__bench.csv", "qalign__bench.csv", ["model", "dataset", "image_id"], "bench")]:
        if (V / fj).exists() and (V / fq).exists():
            j = pd.read_csv(V / fj).merge(pd.read_csv(V / fq), on=keys)
            print(f"\n[{name}] SRCC(judge p_same, qalign) over {len(j)} SR outputs: {ST.srcc(j['p_same'], j['qalign']):.3f}")
    if out:
        pd.DataFrame(out).to_csv(V / "human_sanity_srcc.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
