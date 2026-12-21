"""vlm_iqa_judge_order_check.py -- two cheap robustness checks of the reference-conditioned judge (vlm_iqa.PairJudge).

  --mode order   swapped-order (position-bias) check:
                 (a) 200 random (model, id) textprobe SR pairs of the production run (judge__textprobe.csv): p_same(ref, cand) vs p_same(cand, ref);
                 (b) 100 labelled one-glyph-edit pairs (sem, label 0) + 100 benign MSE-matched pairs (label 1) of textprobe_edits (test split):
                     AUROC with the order (GT, variant), the swapped order (variant, GT) and the average of the two.
  --mode kernel  kernel-equivalence check: re-computes the 200 production pairs of (a) with the pure-torch Gated-DeltaNet kernels
                 (VLM_IQA_DISABLE_FLA=1; the path used for the validation runs) and compares with the values of the production run
                 (flash-linear-attention Triton kernels).

  CUDA_VISIBLE_DEVICES=3 $REV/.venv_vlm/bin/python -I vlm_iqa_judge_order_check.py --mode order
  CUDA_VISIBLE_DEVICES=3 $REV/.venv_vlm/bin/python -I vlm_iqa_judge_order_check.py --mode kernel      (sets VLM_IQA_DISABLE_FLA itself)
Outputs: results/vlm/judge_order_check.json, results/vlm/judge_kernel_check.json
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import json
import os
import time

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from sklearn.metrics import roc_auc_score

from srq_common import DATA, RESULTS, SCR

OUT = RESULTS / "vlm"
SRD = SCR / "sr"


def rgb(p):
    with Image.open(p) as im:
        return im.convert("RGB")


def prod_sample(n=200, seed=0) -> pd.DataFrame:
    """random (model, id) pairs of the production judge run (main file + worker part files, de-duplicated)"""
    df = pd.concat([pd.read_csv(f) for f in sorted(OUT.glob("judge__textprobe*.csv"))]).drop_duplicates(["model", "id"])
    df = df.sort_values(["model", "id"]).reset_index(drop=True)
    return df.sample(n=min(n, len(df)), random_state=seed).reset_index(drop=True)


def run(judge, refs, cands, bs=16):
    p = []
    for i in range(0, len(refs), bs):
        p.append(judge.p_same_batch(refs[i:i + bs], cands[i:i + bs]))
    return np.concatenate(p)


def mode_order(a):
    import vlm_iqa
    judge = vlm_iqa.PairJudge("cuda")
    res = {"judge": {k: v for k, v in judge.info().items() if k != "text"}, "date": time.strftime("%F %T")}
    s = prod_sample(a.n)
    refs = [rgb(DATA / "textprobe" / "HR" / f"{i}.png") for i in s["id"]]
    cands = [rgb(SRD / m / "textprobe" / f"{i}.png") for m, i in zip(s["model"], s["id"])]
    p_fwd, p_swp = run(judge, refs, cands), run(judge, cands, refs)
    res["production_pairs"] = {
        "n": len(s), "mean_p_ref_first": float(p_fwd.mean()), "mean_p_cand_first": float(p_swp.mean()),
        "mean_abs_diff": float(np.abs(p_fwd - p_swp).mean()), "spearman": float(stats.spearmanr(p_fwd, p_swp)[0]),
        "pearson": float(stats.pearsonr(p_fwd, p_swp)[0]), "decision_flip_rate_at_0.5": float(((p_fwd > 0.5) != (p_swp > 0.5)).mean()),
        "frac_p>0.5_ref_first": float((p_fwd > 0.5).mean()), "frac_p>0.5_cand_first": float((p_swp > 0.5).mean()),
        "paired_diff_swapped_minus_forward_mean": float((p_swp - p_fwd).mean()),
        "wilcoxon_p": float(stats.wilcoxon(p_fwd, p_swp).pvalue),
        "fla_reference_values_in_csv_vs_recomputed_max_abs_diff": float(np.abs(p_fwd - s["p_same"].to_numpy()).max()),
        "by_model_mean_abs_diff": {m: float(np.abs(p_fwd - p_swp)[s["model"].to_numpy() == m].mean()) for m in sorted(s["model"].unique())},
    }
    print("[order] production pairs:", json.dumps({k: v for k, v in res["production_pairs"].items() if k != "by_model_mean_abs_diff"}), flush=True)
    # labelled edit pairs
    root = DATA / "textprobe_edits"
    pairs = pd.read_csv(root / "pairs.csv")
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv")[["id", "split"]]
    d = pairs.merge(lab, on="id", suffixes=("", "_l")); d = d[(d.status == "ok") & (d.split == "test")].sort_values("id")
    rng = np.random.default_rng(0)
    ids = list(rng.choice(d["id"].to_numpy(), size=a.n // 2, replace=False))
    ben = rng.choice(["blur", "noise", "shift", "jpeg"], size=len(ids))
    R = [rgb(root / "GT" / f"{i}.png") for i in ids] * 2
    C = [rgb(root / "sem" / f"{i}.png") for i in ids] + [rgb(root / b / f"{i}.png") for i, b in zip(ids, ben)]
    y = np.r_[np.zeros(len(ids)), np.ones(len(ids))]
    pf, ps = run(judge, R, C), run(judge, C, R)
    res["edit_pairs"] = {"n_sem": len(ids), "n_benign": len(ids), "auroc_ref_first": float(roc_auc_score(y, pf)), "auroc_cand_first": float(roc_auc_score(y, ps)),
                         "auroc_average_of_both_orders": float(roc_auc_score(y, 0.5 * (pf + ps))),
                         "mean_p_sem_fwd_swapped": [float(pf[:len(ids)].mean()), float(ps[:len(ids)].mean())],
                         "mean_p_benign_fwd_swapped": [float(pf[len(ids):].mean()), float(ps[len(ids):].mean())]}
    print("[order] edit pairs:", json.dumps(res["edit_pairs"]), flush=True)
    (OUT / "judge_order_check.json").write_text(json.dumps(res, indent=1))


def mode_kernel(a):
    os.environ["VLM_IQA_DISABLE_FLA"] = "1"
    import vlm_iqa
    judge = vlm_iqa.PairJudge("cuda")
    assert judge.linear_attention_kernels == "torch-fallback", judge.linear_attention_kernels
    s = prod_sample(a.n)
    refs = [rgb(DATA / "textprobe" / "HR" / f"{i}.png") for i in s["id"]]
    cands = [rgb(SRD / m / "textprobe" / f"{i}.png") for m, i in zip(s["model"], s["id"])]
    t0 = time.time()
    p = run(judge, refs, cands)
    ref = s["p_same"].to_numpy()
    res = {"n": len(s), "seconds_torch_kernels": round(time.time() - t0, 1), "kernels_check": judge.linear_attention_kernels,
           "max_abs_dp": float(np.abs(p - ref).max()), "mean_abs_dp": float(np.abs(p - ref).mean()), "pearson": float(np.corrcoef(p, ref)[0, 1]),
           "spearman": float(stats.spearmanr(p, ref)[0]), "decision_flip_rate_at_0.5": float(((p > 0.5) != (ref > 0.5)).mean()),
           "note": "reference values = production run (fla Triton kernels); recomputed here with the pure-torch kernels used for the validation runs"}
    print("[kernel]", json.dumps(res), flush=True)
    (OUT / "judge_kernel_check.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["order", "kernel"])
    ap.add_argument("--n", type=int, default=200)
    a = ap.parse_args()
    {"order": mode_order, "kernel": mode_kernel}[a.mode](a)
