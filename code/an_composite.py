"""an_composite.py -- RQ6 / H5: non-compensatory trust-gated score vs the arithmetic composite  (lead-owned)

    $PY -I an_composite.py [--n-boot 1000]

Blocks (each mapped to [0,1]; anchors = 5th/95th percentile of the pooled DEV rows, then frozen):
  N  naturalness (reference-free) = mean(MUSIQ/100, MANIQA, CLIP-IQA, max(0,(10-NIQE)/10))     [NR half of the NTIRE-25 score]
  F  fidelity to the reference     = 1 - mean(LPIPS, DISTS)                                       [FR half of the NTIRE-25 score]
  T  semantic trust                = reference-conditioned VLM judge p_same  (T_dino = dense DINOv2 similarity as ablation)
Candidates (pre-registered):  S0 NTIRE-25 (arithmetic sum of 6 terms) | S1 = N | S2 geometric mean of the 6 terms |
  S3 arithmetic mean(F,N,T) | S4 harmonic mean(F,N,T)  [PROPOSED] | S5 min(F,N,T) | ablations S4_noT, S4_noF, S4_noN, S4_dino |
  S4_rho: F replaced by rho*F + (1-rho)*F_LR with rho = min(1, N(reference)/N(SR)) (reference-reliability weighting; needs LR + reference NR)
Evaluation on TEST splits only: human alignment (SRIQA-Bench, PIPAL), text-probe hallucination selection / pairwise detection.
Outputs: results/composite_*.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import an_halluc as AL  # noqa: E402
import an_human as AH  # noqa: E402
from an_common import FAMILY, MODEL_ORDER, RESULTS, ntire25  # noqa: E402
from srq_paths import DATA  # noqa: E402
import srq_stats as S  # noqa: E402

CANDS = ["S0_ntire", "S1_N", "S2_geo6", "S3_arith", "S4_harm", "S5_min", "S4_noT", "S4_noF", "S4_noN", "S4_dino", "S4_rho"]
for _c in CANDS + ["N_blk", "F_blk", "T_blk"]:
    S.register_direction(_c, 1)
EPS = 0.02


def raw_blocks(d: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=d.index)
    out["N_raw"] = (d["musiq"] / 100.0 + d["maniqa"] + d["clipiqa"] + np.maximum(0.0, (10.0 - d["niqe"]) / 10.0)) / 4.0
    if "lpips_alex" in d.columns and "dists" in d.columns:
        out["F_raw"] = 1.0 - (d["lpips_alex"] + d["dists"]) / 2.0
    if "dino_dense_hr" in d.columns:
        out["Tdino_raw"] = d["dino_dense_hr"]
    if "lr_cons_psnr" in d.columns:
        out["FLR_raw"] = d["lr_cons_psnr"]
    return out


def fit_anchors(frames: list[pd.DataFrame]) -> dict:
    """5th/95th percentiles of each raw block over the pooled DEV rows (frozen afterwards)."""
    pooled = pd.concat([raw_blocks(f) for f in frames], ignore_index=True)
    return {c: (float(pooled[c].quantile(0.05)), float(pooled[c].quantile(0.95))) for c in pooled.columns if pooled[c].notna().sum() > 20}


def scale(x: pd.Series, lo_hi) -> pd.Series:
    lo, hi = lo_hi
    return ((x - lo) / (hi - lo)).clip(EPS, 1.0)


def candidates(d: pd.DataFrame, anch: dict, ref_N: pd.Series | None = None) -> pd.DataFrame:
    """Return d with block and candidate columns added (columns missing inputs are simply absent)."""
    d = d.copy()
    rb = raw_blocks(d)
    d["N_blk"] = scale(rb["N_raw"], anch["N_raw"])
    has_f = "F_raw" in rb and rb["F_raw"].notna().any()
    if has_f:
        d["F_blk"] = scale(rb["F_raw"], anch["F_raw"])
    if "judge_p_same" in d.columns and d["judge_p_same"].notna().any():
        d["T_blk"] = d["judge_p_same"].clip(EPS, 1.0)
    if "Tdino_raw" in rb:
        d["Tdino_blk"] = scale(rb["Tdino_raw"], anch["Tdino_raw"])
    if {"lpips_alex", "dists", "clipiqa", "maniqa", "musiq", "niqe"} <= set(d.columns) and has_f:
        d["S0_ntire"] = ntire25(d)
        terms = np.stack([1 - d["lpips_alex"], 1 - d["dists"], d["clipiqa"], d["maniqa"], d["musiq"] / 100.0,
                          np.maximum(0.0, (10.0 - d["niqe"]) / 10.0)], axis=1).clip(1e-3, None)
        d["S2_geo6"] = np.exp(np.log(terms).mean(axis=1))
    d["S1_N"] = d["N_blk"]
    harm = lambda *a: len(a) / sum(1.0 / x for x in a)  # noqa: E731
    if has_f and "T_blk" in d:
        d["S3_arith"] = (d["F_blk"] + d["N_blk"] + d["T_blk"]) / 3.0
        d["S4_harm"] = harm(d["F_blk"], d["N_blk"], d["T_blk"])
        d["S5_min"] = np.minimum(np.minimum(d["F_blk"], d["N_blk"]), d["T_blk"])
        d["S4_noF"] = harm(d["N_blk"], d["T_blk"])
    if has_f:
        d["S4_noT"] = harm(d["F_blk"], d["N_blk"])
    if has_f and "T_blk" in d:
        d["S4_noN"] = harm(d["F_blk"], d["T_blk"])
    if has_f and "Tdino_blk" in d:
        d["S4_dino"] = harm(d["F_blk"], d["N_blk"], d["Tdino_blk"])
    if has_f and "T_blk" in d and ref_N is not None and "FLR_raw" in rb and "FLR_raw" in anch:
        rho = (ref_N.reindex(d.index) / (d["N_blk"] + 1e-9)).clip(0, 1)
        flr = scale(rb["FLR_raw"], anch["FLR_raw"])
        f_eff = rho * d["F_blk"] + (1 - rho) * flr
        d["S4_rho"] = harm(f_eff, d["N_blk"], d["T_blk"])
    return d


# ---------------------------------------------------------------------------------------------------------------
def human_block(ds: str, anch_frames_out: list, n_boot: int):
    d0 = AH.load_ds(ds)
    return d0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args(argv)

    # ---- load everything ---------------------------------------------------------------------------------------
    hum = {}
    for ds in ("sriqa_bench", "pipal"):
        try:
            hum[ds] = AH.load_ds(ds)
        except SystemExit as e:
            print(f"[skip human {ds}] {e}")
    ocr = AL.load_ocr(["easyocr", "rapidocr"])
    met = AL.load_metrics()
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv", dtype={"id": str})[["id", "split", "category", "text"]]
    models = [m for m in MODEL_ORDER if m in set(met.model) and m in set(ocr.model)]
    hr_ocr = ocr[ocr.model == "hr"].set_index("id")
    readable = set(hr_ocr.index[hr_ocr.exact == 1])
    tp = met[met.model.isin(models)].merge(ocr[ocr.model.isin(models)][["model", "id", "cer", "exact"]], on=["model", "id"]).merge(lab, on="id")
    tp = tp[tp.id.isin(readable)]
    cnt = tp.groupby("id").model.nunique()
    tp = tp[tp.id.isin(cnt[cnt == len(models)].index)].reset_index(drop=True)

    # ---- anchors from DEV rows only ------------------------------------------------------------------------------
    dev_frames = []
    for ds, d in hum.items():
        dv = d[d["split"] == "dev"]
        if len(dv):
            dev_frames.append(dv)
    dev_frames.append(tp[tp.split == "dev"])
    anch = fit_anchors(dev_frames)
    pd.DataFrame(anch, index=["lo", "hi"]).T.to_csv(RESULTS / "composite_anchors.csv")
    print("anchors (dev, frozen):", {k: tuple(round(x, 3) for x in v) for k, v in anch.items()})

    # ---- human alignment (TEST) -----------------------------------------------------------------------------------
    rows = []
    for ds, d in hum.items():
        ref_n = None
        if ds == "sriqa_bench":
            # reference N from the GT rows' NR metrics (GT rows are dropped by load_ds -> reload quickly)
            import human_data as H
            g = H.load_sriqa_bench(include_gt=True)
            gm = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in sorted((RESULTS / "human_metrics").glob("sriqa_bench__*.csv"))]).drop_duplicates("id")
            gm = g[g["is_gt"].astype(bool)].merge(gm, on="id", how="inner")
            gN = raw_blocks(gm)["N_raw"].groupby(gm["content_id"].values).first()
            ref_N_content = (gN - anch["N_raw"][0]) / (anch["N_raw"][1] - anch["N_raw"][0])
            ref_n = d["content_id"].map(ref_N_content.clip(EPS, 1.0))
            ref_n.index = d.index
        dd = candidates(d, anch, ref_n)
        for sp in ("test", "dev"):
            x = dd[dd["split"] == sp]
            cands = [c for c in CANDS + ["N_blk", "F_blk", "T_blk", "ntire25_img", "dists", "lpips_alex", "judge_p_same", "qalign"] if c in x.columns and x[c].notna().sum() > 40]
            if len(x) < 60:
                continue
            res = AH.evaluate(x, cands, a.n_boot)
            res.insert(0, "split", sp)
            res.insert(0, "dataset", ds)
            rows.append(res)
            if ds == "sriqa_bench" and "gt_best" in x.columns and sp == "test":
                for flag, g2 in x.groupby(x["gt_best"].astype(bool)):
                    if len(g2) >= 60:
                        r2 = AH.evaluate(g2, [c for c in cands if c in ("S0_ntire", "S4_harm", "S4_rho", "S3_arith", "dists", "judge_p_same") ], max(300, a.n_boot // 3))
                        r2.insert(0, "split", f"test|gt_best={flag}")
                        r2.insert(0, "dataset", ds)
                        rows.append(r2)
    if rows:
        R = pd.concat(rows)
        R.to_csv(RESULTS / "composite_human.csv", index=False)
        t = R[R.split == "test"]
        print(t.pivot(index="metric", columns="dataset", values="srcc").round(3).sort_values(t.dataset.iloc[0], ascending=False).to_string())

    # ---- text probe (TEST) -----------------------------------------------------------------------------------------
    tpc = candidates(tp, anch, None)
    rng = np.random.default_rng(0)
    out = []
    for sp in ("test", "dev"):
        ds_ = tpc[tpc.split == sp]
        ids = sorted(ds_.id.unique())
        if len(ids) < 20:
            continue
        C = ds_.pivot(index="id", columns="model", values="cer").reindex(index=ids, columns=models).to_numpy(float)
        cl = [c for c in CANDS + ["N_blk", "F_blk", "T_blk", "ntire25_img", "dists", "lpips_alex", "judge_p_same", "qalign", "dino_dense_hr"] if c in ds_.columns and ds_[c].notna().all()]
        Mx = {c: ds_.pivot(index="id", columns="model", values=c).reindex(index=ids, columns=models).to_numpy(float) * S.DIRECTION.get(c, 1) for c in cl}
        out.append(AL.analyse(Mx, C, np.array([FAMILY[m] for m in models]), sp, rng))
    if out:
        O = pd.concat(out)
        O.to_csv(RESULTS / "composite_textprobe.csv", index=False)
        print(O[O.split == "test"].sort_values("sel_cer")[["metric", "rho_within", "pair_acc", "sel_cer", "sel_cer_gen"]].round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
