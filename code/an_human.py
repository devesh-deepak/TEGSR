"""an_human.py -- RQ2: agreement of every metric with human opinion on SR outputs (lead-owned).

    $PY -I an_human.py [--datasets sriqa_bench,disrqad,pipal,ma2017] [--splits test,dev,all]

Per (dataset, split, metric): pooled SRCC / KRCC / PLCC (4-parameter-logistic mapped), mean within-content SRCC,
within-content pairwise accuracy (|dMOS| >= 0.5 sd), cluster-bootstrap 95 % CIs over CONTENTS; sub-group (family) SRCC;
paired bootstrap tests (Holm-adjusted) for the pre-registered comparisons.  GT rows are excluded (SR outputs only).
Outputs: results/human_alignment.csv, results/human_alignment_groups.csv, results/human_alignment_paired.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from an_common import FR, NR, RESULTS, SEM, VLM, ntire25  # noqa: E402
import human_data as H  # noqa: E402
import srq_stats as S  # noqa: E402

LOADERS = {
    "pipal": H.load_pipal,
    "sriqa_bench": lambda: H.load_sriqa_bench(include_gt=True),
    "disrqad": H.load_disrqad,
    "ma2017": H.load_ma2017,
}
# metrics whose published weights saw the dataset (leakage) -- see docs / human_data.leakage_table()
LEAK = {"pipal": {"maniqa_pipal", "topiq_fr_pipal"}, "ma2017": {"nrqm", "pi"}}
NTIRE_PARTS = ["lpips_alex", "dists", "clipiqa", "maniqa", "musiq", "niqe"]


def load_ds(ds: str) -> pd.DataFrame:
    meta = LOADERS[ds]()
    fs = sorted((RESULTS / "human_metrics").glob(f"{ds}__*.csv"))
    if not fs:
        raise SystemExit(f"no metric files for {ds}")
    mt = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in fs]).drop_duplicates("id", keep="last")
    d = meta.merge(mt.drop(columns=[c for c in ["dataset", "is_gt"] if c in mt.columns]), on="id", how="inner")
    for kind in ("qalign", "judge"):
        for f in sorted((RESULTS / "vlm").glob(f"{kind}__{ds}.csv")):
            q = pd.read_csv(f, dtype={"id": str})
            col = {"qalign": "qalign", "judge": "p_same"}[kind]
            if col in q.columns:
                d = d.merge(q[["id", col]].rename(columns={col: "judge_p_same" if kind == "judge" else "qalign"}), on="id", how="left")
    if "is_gt" in d.columns:
        d = d[~d["is_gt"].astype(bool)]
    d = d[d["group"] != "reference"].copy()
    if all(c in d.columns for c in NTIRE_PARTS) and d["lpips_alex"].notna().any():
        d["ntire25_img"] = ntire25(d)
    nr4 = ["clipiqa", "maniqa", "musiq", "niqe"]
    if all(c in d.columns for c in nr4):
        d["ntire25_nr"] = d["clipiqa"] + d["maniqa"] + d["musiq"] / 100.0 + np.maximum(0.0, (10.0 - d["niqe"]) / 10.0)
        S.register_direction("ntire25_nr", 1)
    S.register_direction("ntire25_img", 1)
    return d


def content_stats(d: pd.DataFrame, x: np.ndarray, y: np.ndarray, min_gap: float):
    """Per-content within-content Spearman and pairwise agree/total counts."""
    wc, ag, tot = [], [], []
    for _, ix in d.groupby("content_id").indices.items():
        xi, yi = x[ix], y[ix]
        ok = np.isfinite(xi) & np.isfinite(yi)
        xi, yi = xi[ok], yi[ok]
        if len(xi) >= 3 and np.ptp(xi) > 0 and np.ptp(yi) > 0:
            wc.append(stats.spearmanr(xi, yi).statistic)
        else:
            wc.append(np.nan)
        if len(xi) >= 2:
            dx = (xi[:, None] - xi[None, :])[np.triu_indices(len(xi), 1)]
            dy = (yi[:, None] - yi[None, :])[np.triu_indices(len(xi), 1)]
            m = np.abs(dy) >= min_gap
            s = np.sign(dx[m]) * np.sign(dy[m])
            ag.append(float((s > 0).sum() + 0.5 * (s == 0).sum()))
            tot.append(float(m.sum()))
        else:
            ag.append(0.0)
            tot.append(0.0)
    return np.array(wc), np.array(ag), np.array(tot)


def evaluate(d: pd.DataFrame, metrics, n_boot: int, seed: int = 0) -> pd.DataFrame:
    y = d["mos"].to_numpy(float)
    contents = d["content_id"].astype(str).to_numpy()
    gi = [np.asarray(ix) for ix in pd.Series(contents).groupby(contents).indices.values()]
    nc = len(gi)
    rng = np.random.default_rng(seed)
    picks = rng.integers(0, nc, (n_boot, nc))
    min_gap = 0.5 * np.nanstd(y)
    rows = []
    for m in metrics:
        x = d[m].to_numpy(float) * S.DIRECTION[m]
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.sum() < 40 or np.ptp(x[ok]) == 0:
            continue
        pooled = dict(srcc=S.srcc(x, y), krcc=S.krcc(x, y), plcc_4pl=S.plcc_mapped(x, y), plcc_raw=S.plcc(x, y))
        wc, ag, tot = content_stats(d, x, y, min_gap)
        # bootstrap over contents: pooled SRCC, mean within-content SRCC, pairwise accuracy
        bs, bw, bp = np.empty(n_boot), np.empty(n_boot), np.empty(n_boot)
        for b in range(n_boot):
            p = picks[b]
            ix = np.concatenate([gi[i] for i in p])
            bs[b] = S.srcc(x[ix], y[ix])
            w = wc[p]
            bw[b] = np.nanmean(w) if np.isfinite(w).any() else np.nan
            bp[b] = ag[p].sum() / max(tot[p].sum(), 1.0)
        lo, hi = np.nanpercentile(bs, [2.5, 97.5])
        wlo, whi = np.nanpercentile(bw, [2.5, 97.5])
        plo, phi = np.nanpercentile(bp, [2.5, 97.5])
        rows.append(dict(metric=m, n=int(ok.sum()), n_contents=int(pd.Series(contents[ok]).nunique()), **pooled, srcc_lo=lo, srcc_hi=hi,
                         within_srcc=float(np.nanmean(wc)), within_lo=wlo, within_hi=whi,
                         pair_acc=float(ag.sum() / max(tot.sum(), 1.0)), pair_lo=plo, pair_hi=phi))
    return pd.DataFrame(rows)


def group_table(d: pd.DataFrame, metrics) -> pd.DataFrame:
    rows = []
    for g, dg in d.groupby("group"):
        if len(dg) < 40:
            continue
        y = dg["mos"].to_numpy(float)
        for m in metrics:
            x = dg[m].to_numpy(float) * S.DIRECTION[m]
            if np.isfinite(x).sum() >= 40 and np.ptp(x[np.isfinite(x)]) > 0:
                rows.append(dict(group=g, metric=m, n=len(dg), srcc=S.srcc(x, y), krcc=S.krcc(x, y)))
    return pd.DataFrame(rows)


def paired_tests(d: pd.DataFrame, res: pd.DataFrame, n_boot: int) -> pd.DataFrame:
    """Pre-registered paired comparisons (Holm-adjusted within this table)."""
    have = set(res.metric)
    r = res.set_index("metric")
    comps = []
    if {"dists", "lpips_alex"} <= have:
        comps.append(("dists", "lpips_alex"))
    comps_best = []
    parts = [c for c in NTIRE_PARTS if c in have]
    if "ntire25_img" in have and parts:
        comps.append(("ntire25_img", max(parts, key=lambda c: r.loc[c, "srcc"])))
    if {"qalign", "musiq"} <= have:
        comps.append(("qalign", "musiq"))
    fr = [c for c in FR if c in have and c not in LEAK.get("x", set())]
    nr = [c for c in NR if c in have]
    if fr and nr:
        comps.append((max(fr, key=lambda c: r.loc[c, "srcc"]), max(nr, key=lambda c: r.loc[c, "srcc"])))
    if "judge_p_same" in have and fr:
        comps.append(("judge_p_same", max(fr, key=lambda c: r.loc[c, "srcc"])))
    out = []
    for a, b in comps:
        out.append(S.paired_corr_diff(d, a, b, target="mos", group="content_id", kind="srcc", n_boot=n_boot))
    if out:
        t = pd.DataFrame(out)
        t["p_holm"] = S.holm(t["p"])
        return t
    return pd.DataFrame()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="sriqa_bench,disrqad,pipal,ma2017")
    ap.add_argument("--splits", default="test,dev,all")
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)
    allres, allgrp, allpair = [], [], []
    for ds in a.datasets.split(","):
        try:
            d0 = load_ds(ds)
        except SystemExit as e:
            print(f"[skip] {ds}: {e}")
            continue
        metrics = [m for m in FR + NR + SEM + VLM + ["ntire25_img", "ntire25_nr", "maniqa_pipal", "topiq_fr_pipal"]
                   if m in d0.columns and d0[m].notna().sum() > 40]
        for sp in a.splits.split(","):
            d = d0 if sp == "all" else d0[d0["split"] == sp]
            if len(d) < 60:
                continue
            print(f"== {ds}/{sp}: n={len(d)} contents={d['content_id'].nunique()} metrics={len(metrics)}", flush=True)
            res = evaluate(d, metrics, a.n_boot)
            res.insert(0, "split", sp)
            res.insert(0, "dataset", ds)
            res["leak"] = res["metric"].isin(LEAK.get(ds, set()))
            allres.append(res)
            g = group_table(d, metrics)
            g.insert(0, "split", sp)
            g.insert(0, "dataset", ds)
            allgrp.append(g)
            if sp in ("test", "all"):
                pt = paired_tests(d, res, a.n_boot)
                if len(pt):
                    pt.insert(0, "split", sp)
                    pt.insert(0, "dataset", ds)
                    allpair.append(pt)
    for ds in a.datasets.split(","):
        pass
    if allres:
        tag = a.datasets.replace(",", "+")
        pd.concat(allres).to_csv(RESULTS / f"human_alignment__{tag}.csv", index=False)
        pd.concat(allgrp).to_csv(RESULTS / f"human_alignment_groups__{tag}.csv", index=False)
        if allpair:
            pd.concat(allpair).to_csv(RESULTS / f"human_alignment_paired__{tag}.csv", index=False)
    # aggregate every per-dataset file written so far
    for kind in ("human_alignment", "human_alignment_groups", "human_alignment_paired"):
        fs = sorted(RESULTS.glob(f"{kind}__*.csv"))
        if fs:
            pd.concat([pd.read_csv(f) for f in fs], ignore_index=True).to_csv(RESULTS / f"{kind}.csv", index=False)
    if allres:
        R = pd.concat(allres)
        top = R[(R.split.isin(["test", "all"]))].sort_values(["dataset", "split", "srcc"], ascending=[True, True, False])
        print(top.groupby(["dataset", "split"]).head(8)[["dataset", "split", "metric", "srcc", "srcc_lo", "srcc_hi", "within_srcc", "pair_acc", "leak"]]
              .to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
