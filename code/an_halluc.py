"""an_halluc.py -- RQ4 / H3: do quality metrics notice that SR turned correct text into wrong text?  (lead-owned)

    $PY -I an_halluc.py [--engines easyocr,trocr] [--tag hr-readable]

Data: 600 synthetic text images x 17 SR models.  Semantic correctness of an output = OCR character error rate (CER,
case-insensitive, mean over the OCR engines).  Only images whose GROUND-TRUTH crop is read correctly by every engine are used
('readable'), so an OCR error is attributable to the SR model, not to the recogniser.
Per metric (signed so that higher = better):
  rho_within  mean within-image Spearman between the metric and -CER over the 17 outputs of an image
  pair_acc    among output pairs of the same image with one OCR-correct (CER = 0) and one wrong (CER >= 0.25): P(metric prefers the correct one)
  sel_cer     CER of the output the metric ranks best for each image (oracle / random / family-agnostic bounds reported);
              also restricted to generative candidates (GAN + diffusion) only
All with image-level bootstrap 95 % CIs; dev and test splits (family-level split of the probe) reported separately.
Outputs: results/halluc_*.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from an_common import FAMILY, MODEL_ORDER, RESULTS, ntire25  # noqa: E402
from srq_paths import DATA  # noqa: E402
import srq_stats as S  # noqa: E402

N_BOOT = 2000
WRONG_CER = 0.25


def load_ocr(engines) -> pd.DataFrame:
    parts = [pd.read_csv(RESULTS / "textprobe_ocr_per_image.csv", dtype={"id": str})]
    rf = RESULTS / "textprobe_ocr_per_image_rapidocr.csv"
    if rf.exists():
        parts.append(pd.read_csv(rf, dtype={"id": str}))
    o = pd.concat(parts, ignore_index=True)
    o = o[o.engine.isin(engines)]
    g = o.groupby(["model", "id"]).agg(cer=("cer_ci", "mean"), exact=("exact_ci", "min"), n_eng=("engine", "nunique"),
                                       twin_hit=("twin_hit_ci", "max")).reset_index()
    return g[g.n_eng == len(engines)]


def load_metrics() -> pd.DataFrame:
    parts = []
    for f in sorted((RESULTS / "metrics_textprobe").glob("*__textprobe.csv")):
        m = f.name.split("__")[0]
        x = pd.read_csv(f, dtype={"image_id": str})
        x["model"] = m
        parts.append(x.rename(columns={"image_id": "id"}))
    d = pd.concat(parts, ignore_index=True)
    for kind, col in (("qalign", "qalign"), ("judge", "p_same")):
        f = RESULTS / "vlm" / f"{kind}__textprobe.csv"
        if f.exists():
            q = pd.read_csv(f, dtype={"id": str})
            q = q.rename(columns={col: "judge_p_same" if kind == "judge" else "qalign"})
            keep = ["model", "id", "judge_p_same" if kind == "judge" else "qalign"]
            d = d.merge(q[keep], on=["model", "id"], how="left")
    if {"lpips_alex", "dists", "clipiqa", "maniqa", "musiq", "niqe"} <= set(d.columns):
        d["ntire25_img"] = ntire25(d)
    return d


def boot_mean(v: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    b = v[idx].mean(axis=1)
    return float(np.nanmean(v)), float(np.nanpercentile(b, 2.5)), float(np.nanpercentile(b, 97.5))


def analyse(M: dict, C: np.ndarray, fam: np.ndarray, split_tag: str, rng) -> pd.DataFrame:
    """M: metric -> [n_img, n_models] signed arrays (higher = better); C: CER [n_img, n_models]."""
    n_img, n_mod = C.shape
    idx = rng.integers(0, n_img, (N_BOOT, n_img))
    correct = C <= 1e-9
    wrong = C >= WRONG_CER
    gen = np.isin(fam, ["gan", "diffusion"])
    oracle = C.min(axis=1)
    rand = C.mean(axis=1)
    oracle_g = np.where(gen[None, :], C, np.inf).min(axis=1)
    rand_g = C[:, gen].mean(axis=1)
    rows = [dict(metric="ORACLE", split=split_tag, sel_cer=boot_mean(oracle, idx)[0], sel_cer_gen=boot_mean(oracle_g, idx)[0]),
            dict(metric="RANDOM", split=split_tag, sel_cer=boot_mean(rand, idx)[0], sel_cer_gen=boot_mean(rand_g, idx)[0])]
    iu = np.triu_indices(n_mod, 1)
    for name, X in M.items():
        # within-image Spearman with -CER
        rho = np.full(n_img, np.nan)
        for i in range(n_img):
            if np.ptp(C[i]) > 0 and np.ptp(X[i]) > 0:
                rho[i] = stats.spearmanr(X[i], -C[i]).statistic
        # pairwise accuracy: correct vs wrong outputs of the same image
        ag = np.zeros(n_img)
        tt = np.zeros(n_img)
        for i in range(n_img):
            ci, wi = np.where(correct[i])[0], np.where(wrong[i])[0]
            if len(ci) and len(wi):
                d = X[i, ci][:, None] - X[i, wi][None, :]
                ag[i] = (d > 0).sum() + 0.5 * (d == 0).sum()
                tt[i] = d.size
        # selection CER (ties -> expected CER over the tied best candidates), all candidates and generative-only
        def select(mask):
            out = np.empty(n_img)
            for i in range(n_img):
                x = np.where(mask, X[i], -np.inf)
                best = x.max()
                tied = x >= best - 1e-12
                out[i] = C[i, tied].mean()
            return out
        sel_all, sel_gen = select(np.ones(n_mod, bool)), select(gen)
        r_ok = np.isfinite(rho)
        bs_rho = np.array([np.nanmean(rho[j]) for j in idx])
        bs_pair = np.array([ag[j].sum() / max(tt[j].sum(), 1) for j in idx])
        sa, lo_a, hi_a = boot_mean(sel_all, idx)
        sg, lo_g, hi_g = boot_mean(sel_gen, idx)
        rows.append(dict(metric=name, split=split_tag, n_images=n_img, rho_within=float(np.nanmean(rho)),
                         rho_lo=float(np.nanpercentile(bs_rho, 2.5)), rho_hi=float(np.nanpercentile(bs_rho, 97.5)),
                         pair_acc=float(ag.sum() / max(tt.sum(), 1)), pair_lo=float(np.percentile(bs_pair, 2.5)),
                         pair_hi=float(np.percentile(bs_pair, 97.5)), n_pairs=int(tt.sum()),
                         sel_cer=sa, sel_lo=lo_a, sel_hi=hi_a, sel_cer_gen=sg, selg_lo=lo_g, selg_hi=hi_g))
    return pd.DataFrame(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--engines", default="easyocr,rapidocr")
    a = ap.parse_args(argv)
    engines = a.engines.split(",")
    ocr = load_ocr(engines)
    met = load_metrics()
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv", dtype={"id": str})[["id", "split", "category", "text"]]
    models = [m for m in MODEL_ORDER if m in set(met.model) and m in set(ocr.model)]
    print(f"models with metrics+OCR: {len(models)} -> {models}")
    hr = ocr[ocr.model == "hr"].set_index("id")
    readable = set(hr.index[hr.exact == 1])
    print(f"readable ground-truth images: {len(readable)} / {hr.shape[0]}")
    d = met[met.model.isin(models)].merge(ocr[ocr.model.isin(models)][["model", "id", "cer", "exact", "twin_hit"]], on=["model", "id"], how="inner")
    d = d.merge(lab, on="id")
    d = d[d.id.isin(readable)]
    cnt = d.groupby("id").model.nunique()
    d = d[d.id.isin(cnt[cnt == len(models)].index)]
    print(f"images complete for all models: {d.id.nunique()}")
    # per-model summary
    ms = d.groupby("model").agg(cer=("cer", "mean"), exact=("exact", "mean"), twin=("twin_hit", "mean")).reindex(models)
    ms["family"] = [FAMILY[m] for m in models]
    ms.to_csv(RESULTS / "halluc_model_summary.csv")
    print(ms.round(3).to_string())
    metrics = [m for m in ["psnr_y", "ssim_y", "lpips_alex", "dists", "dino_sim_hr", "dino_dense_hr", "clip_sim_hr", "lr_cons_psnr",
                           "niqe", "brisque", "musiq", "maniqa", "clipiqa", "clipiqa_plus", "liqe", "topiq_nr", "arniqa", "qualiclip",
                           "qalign", "judge_p_same", "ntire25_img"] if m in d.columns and d[m].notna().all()]
    for m in metrics:
        S.register_direction(m, S.DIRECTION.get(m, 1))
    rng = np.random.default_rng(0)
    out = []
    for sp in ("test", "dev", "all"):
        ds = d if sp == "all" else d[d.split == sp]
        ids = sorted(ds.id.unique())
        if len(ids) < 20:
            continue
        piv_c = ds.pivot(index="id", columns="model", values="cer").reindex(index=ids, columns=models)
        C = piv_c.to_numpy(float)
        Mx = {m: ds.pivot(index="id", columns="model", values=m).reindex(index=ids, columns=models).to_numpy(float) * S.DIRECTION[m] for m in metrics}
        fam = np.array([FAMILY[m] for m in models])
        out.append(analyse(Mx, C, fam, sp, rng))
    res = pd.concat(out, ignore_index=True)
    res.to_csv(RESULTS / "halluc_metric_detection.csv", index=False)
    print(res[res.split == "test"].sort_values("sel_cer")[["metric", "rho_within", "pair_acc", "sel_cer", "sel_cer_gen"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
