"""an_gtflaw.py -- RQ3 / H2: ground-truth bias (lead-owned).

    $PY -I an_gtflaw.py

A. Controlled: the SAME SR outputs are scored against the clean HR and against flawed copies of it (gt_flaws.py).
   -> rank stability (Kendall tau of model rankings, bootstrap over images) and the preference-reversal rate
      (share of (image, model-pair) orderings that flip), overall and for cross-family pairs only.
B. Natural: images are stratified by the NR quality of their own GT (within dataset); FR scores of every model are
   compared between low- and high-quality-GT images (confounded by content -> reported with that caveat).
C. Human evidence that the GT is not always the best image: share of contents in which a human-rated SR output
   outranks the GT (SRIQA-Bench, RQI user study).
Outputs: results/gtflaw_*.csv
"""
from __future__ import annotations

import itertools
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from an_common import FAMILY, MODEL_ORDER, RESULTS, load_bench, load_hr_nr  # noqa: E402
import srq_stats as S  # noqa: E402

FRM = ["psnr_y", "ssim_y", "ms_ssim", "lpips_alex", "dists", "topiq_fr"]
N_BOOT = 1000


def load_long() -> pd.DataFrame:
    parts = []
    for f in sorted((RESULTS / "gtflaw").glob("fr__*.csv")):
        _, model, flaw, ds = f.stem.split("__")
        x = pd.read_csv(f, dtype={"image_id": str})
        x["model"], x["flaw"], x["dataset"] = model, flaw, ds
        parts.append(x)
    fl = pd.concat(parts, ignore_index=True)
    models = sorted(fl.model.unique())
    clean = load_bench()
    clean = clean[clean.model.isin(models)][["model", "dataset", "image_id"] + FRM].copy()
    clean["flaw"] = "clean"
    long = pd.concat([clean, fl[["model", "dataset", "image_id", "flaw"] + FRM]], ignore_index=True)
    long["key"] = long["dataset"] + "/" + long["image_id"]
    # keep images that are complete for every (model, flaw)
    n = long.groupby("key").apply(lambda g: g[["model", "flaw"]].drop_duplicates().shape[0], include_groups=False)
    ok = n[n == n.max()].index
    return long[long.key.isin(ok)].copy()


def rank_stability_and_prr(long: pd.DataFrame) -> pd.DataFrame:
    models = [m for m in MODEL_ORDER if m in set(long.model)]
    fam = np.array([FAMILY[m] for m in models])
    cross = fam[:, None] != fam[None, :]
    iu = np.triu_indices(len(models), 1)
    cross_pairs = cross[iu]
    rng = np.random.default_rng(0)
    rows = []
    flaws = [f for f in long.flaw.unique() if f != "clean"]
    for metric in FRM:
        sgn = S.DIRECTION[metric]
        piv = {f: long[long.flaw == f].pivot(index="key", columns="model", values=metric).reindex(columns=models) for f in ["clean"] + flaws}
        keys = piv["clean"].index
        idx = rng.integers(0, len(keys), (N_BOOT, len(keys)))
        clean = piv["clean"].to_numpy() * sgn
        for f in flaws:
            flawed = piv[f].reindex(keys).to_numpy() * sgn
            # preference-reversal rate per image (over all pairs / cross-family pairs)
            dc = (clean[:, :, None] - clean[:, None, :])[:, iu[0], iu[1]]
            df_ = (flawed[:, :, None] - flawed[:, None, :])[:, iu[0], iu[1]]
            nontie = np.abs(dc) > 1e-9
            rev = (np.sign(dc) != np.sign(df_)) & nontie
            prr_img = rev.sum(1) / np.maximum(nontie.sum(1), 1)
            prr_x_img = (rev & cross_pairs).sum(1) / np.maximum((nontie & cross_pairs).sum(1), 1)
            # ranking stability of the model means
            tau_pt = stats.kendalltau(clean.mean(0), flawed.mean(0)).statistic
            taus = np.array([stats.kendalltau(clean[i].mean(0), flawed[i].mean(0)).statistic for i in idx])
            boot_prr = prr_img[idx].mean(1)
            boot_prrx = prr_x_img[idx].mean(1)
            rows.append(dict(metric=metric, flaw=f, tau_models=tau_pt, tau_lo=np.nanpercentile(taus, 2.5), tau_hi=np.nanpercentile(taus, 97.5),
                             prr=prr_img.mean(), prr_lo=np.percentile(boot_prr, 2.5), prr_hi=np.percentile(boot_prr, 97.5),
                             prr_cross=prr_x_img.mean(), prrx_lo=np.percentile(boot_prrx, 2.5), prrx_hi=np.percentile(boot_prrx, 97.5),
                             n_images=len(keys), n_models=len(models)))
    return pd.DataFrame(rows)


def flaw_curves(long: pd.DataFrame) -> pd.DataFrame:
    g = long.groupby(["flaw", "model"])[FRM].mean().reset_index()
    g["family"] = g.model.map(FAMILY)
    return g


def natural_strata(long: pd.DataFrame) -> pd.DataFrame:
    hr = load_hr_nr()
    if hr.empty:
        return pd.DataFrame()
    nr = [c for c in ["musiq", "maniqa", "clipiqa", "niqe", "liqe", "topiq_nr"] if c in hr.columns]
    z = hr.copy()
    for c in nr:                                                 # within-dataset z-scores, oriented higher=better
        z[c] = z.groupby("dataset")[c].transform(lambda s: (s - s.mean()) / (s.std() + 1e-9)) * S.DIRECTION.get(c, 1)
    z["gt_quality"] = z[nr].mean(axis=1)
    q = z[["key", "dataset", "gt_quality"]].drop_duplicates("key")
    c = long[long.flaw == "clean"].merge(q, on=["key", "dataset"])
    rows = []
    for model, g in c.groupby("model"):
        for m in FRM:
            rs = []
            for ds, gd in g.groupby("dataset"):
                if len(gd) >= 10:
                    rs.append((len(gd), stats.spearmanr(gd["gt_quality"], gd[m] * S.DIRECTION[m]).statistic))
            w = np.array([a for a, _ in rs], float)
            r = np.array([b for _, b in rs], float)
            hi = g[g.gt_quality >= g.groupby("dataset").gt_quality.transform("median")]
            lo = g[g.gt_quality < g.groupby("dataset").gt_quality.transform("median")]
            rows.append(dict(model=model, family=FAMILY[model], metric=m, spearman_gtquality_vs_score=float((w * r).sum() / w.sum()),
                             mean_high_gt=float(hi[m].mean()), mean_low_gt=float(lo[m].mean()),
                             delta_high_minus_low_oriented=float((hi[m].mean() - lo[m].mean()) * S.DIRECTION[m])))
    return pd.DataFrame(rows)


def human_gt_evidence() -> pd.DataFrame:
    import human_data as H
    rows = []
    try:
        s = H.load_sriqa_bench(include_gt=True)
        c = s[s["is_gt"].astype(bool)][["content_id", "gt_best", "gt_rank"]].drop_duplicates("content_id")
        rows.append(dict(dataset="sriqa_bench", n_contents=len(c), share_gt_not_best=float(1 - c["gt_best"].astype(bool).mean()),
                         median_gt_rank=float(c["gt_rank"].median()), note="GT ranked among GT + 10 SR outputs by complete pairwise comparisons"))
    except Exception as e:  # noqa: BLE001
        rows.append(dict(dataset="sriqa_bench", note=f"ERR {e}"))
    try:
        r = H.load_rqi(include_gt=True)
        for src, g in r.groupby("source"):
            c = g[g["is_gt"].astype(bool)][["content_id", "gt_best"]].drop_duplicates("content_id")
            rows.append(dict(dataset=f"rqi/{src}", n_contents=len(c), share_gt_not_best=float(1 - c["gt_best"].astype(bool).mean()),
                             note="Thurstone scores; GT is one of 8 items"))
    except Exception as e:  # noqa: BLE001
        rows.append(dict(dataset="rqi", note=f"ERR {e}"))
    return pd.DataFrame(rows)


def main() -> int:
    ev = human_gt_evidence()
    ev.to_csv(RESULTS / "gtflaw_human_evidence.csv", index=False)
    print(ev.to_string(index=False))
    if not list((RESULTS / "gtflaw").glob("fr__*.csv")):
        print("no controlled-flaw results yet")
        return 0
    long = load_long()
    print(f"controlled set: {long.key.nunique()} images x {long.model.nunique()} models x {long.flaw.nunique()} references")
    res = rank_stability_and_prr(long)
    res.to_csv(RESULTS / "gtflaw_rank_prr.csv", index=False)
    flaw_curves(long).to_csv(RESULTS / "gtflaw_model_means.csv", index=False)
    print(res.pivot(index="metric", columns="flaw", values="tau_models").round(2).to_string())
    print(res.pivot(index="metric", columns="flaw", values="prr_cross").round(3).to_string())
    ns = natural_strata(long)
    if len(ns):
        ns.to_csv(RESULTS / "gtflaw_natural_strata.csv", index=False)
        print(ns.groupby("metric")[["spearman_gtquality_vs_score", "delta_high_minus_low_oriented"]].mean().round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
