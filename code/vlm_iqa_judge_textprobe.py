"""vlm_iqa_judge_textprobe.py -- validate vlm_iqa.PairJudge on the project's own MSE-matched text edit probe
($SCR/data/textprobe_edits, built by textprobe_edits.py; hypothesis H3).

Per probe id the pair is (GT image, variant) with variant in
    sem      ONE visually confusable glyph changed (different text)            -> label 0 ("not the same")
    blur / noise / shift / jpeg   benign degradations with the SAME MSE as the semantic edit -> label 1 ("same text")
so an MSE/PSNR-type score cannot separate the classes by construction; the judge has to read the glyphs.

  CUDA_VISIBLE_DEVICES=3 $REV/.venv_vlm/bin/python -I vlm_iqa_judge_textprobe.py --split test --max-ids 0

Outputs: results/vlm_iqa_judge_textprobe_{pairs.csv,summary.json}.  Config of the judge is FIXED to the default of vlm_iqa.PairJudge
(prompt v3, images upscaled to >=512 px short side) -- it was chosen on a different (synthetic) dev set, nothing is tuned here.
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import json
import time

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score

from srq_common import DATA, RESULTS

VARIANTS = ["sem", "blur", "noise", "shift", "jpeg"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"])
    ap.add_argument("--max-ids", type=int, default=0, help="0 = all ids of the split")
    ap.add_argument("--prompt", default="v3")
    ap.add_argument("--min-side", type=int, default=512)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--symmetric", action="store_true")
    ap.add_argument("--out-prefix", default="vlm_iqa_judge_textprobe")
    a = ap.parse_args()
    import transformers, vlm_iqa
    root = DATA / "textprobe_edits"
    pairs = pd.read_csv(root / "pairs.csv")
    labels = pd.read_csv(DATA / "textprobe" / "labels.csv")[["id", "split", "category", "n_chars", "letter_h_hr"]]
    d = pairs.merge(labels, on="id", how="left", suffixes=("", "_lab"))
    d = d[d.status == "ok"]
    if a.split != "all":
        d = d[d.split == a.split]
    d = d.sort_values("id")
    if a.max_ids:
        d = d.head(a.max_ids)
    print(f"ids: {len(d)} (split={a.split}); pairs: {len(d) * len(VARIANTS)}", flush=True)
    judge = vlm_iqa.PairJudge("cuda", prompt=a.prompt, min_side=a.min_side or None, batch_size=a.batch)
    rows = []
    t0 = time.time()
    for v in VARIANTS:
        for i in range(0, len(d), a.batch * 2):
            ch = d.iloc[i:i + a.batch * 2]
            refs = [Image.open(root / "GT" / f"{x}.png").convert("RGB") for x in ch.id]
            cands = [Image.open(root / v / f"{x}.png").convert("RGB") for x in ch.id]
            p, m = judge.p_same_batch(refs, cands, symmetric=a.symmetric, return_mass=True)
            for (_, r), pp, mm in zip(ch.iterrows(), p, m):
                rows.append(dict(id=r.id, variant=v, label=int(v != "sem"), p_same=float(pp), mass=float(mm), category=r.category, n_chars=r.n_chars,
                                 letter_h_hr=r.letter_h_hr, relerr_jpeg=r.relerr_jpeg if v == "jpeg" else np.nan))
        print(f"  variant {v} done ({time.time() - t0:.0f}s)", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(RESULTS / f"{a.out_prefix}_pairs.csv", index=False, float_format="%.5f")
    out = {"meta": {"transformers": transformers.__version__, "date": time.strftime("%F %T"), "judge": {k: v for k, v in judge.info().items() if k != "text"},
                    "split": a.split, "n_ids": int(len(d)), "symmetric": a.symmetric, "seconds": round(time.time() - t0, 1)}}
    out["mean_p_same_by_variant"] = R.groupby("variant").p_same.mean().round(4).to_dict()
    out["median_p_same_by_variant"] = R.groupby("variant").p_same.median().round(4).to_dict()
    sem = R[R.variant == "sem"].set_index("id")
    for v in VARIANTS[1:]:
        b = R[R.variant == v].set_index("id")
        ids = sem.index.intersection(b.index)
        y = np.r_[np.zeros(len(ids)), np.ones(len(ids))]
        s = np.r_[sem.loc[ids, "p_same"].to_numpy(), b.loc[ids, "p_same"].to_numpy()]
        out[f"auroc_sem_vs_{v}"] = float(roc_auc_score(y, s))
        out[f"paired_acc_sem_lower_than_{v}"] = float((sem.loc[ids, "p_same"].to_numpy() < b.loc[ids, "p_same"].to_numpy()).mean())  # same id, same MSE
    y, s = R.label.to_numpy(), R.p_same.to_numpy()
    out["auroc_sem_vs_all_benign"] = float(roc_auc_score(y, s))
    out["frac_sem_p_gt_0.5"] = float((sem.p_same > 0.5).mean())
    out["frac_benign_p_gt_0.5"] = float((R[R.label == 1].p_same > 0.5).mean())
    cat = {}
    for c, g in R.groupby("category"):
        if g.label.nunique() == 2:
            cat[c] = {"n_ids": int(g[g.variant == "sem"].shape[0]), "auroc": float(roc_auc_score(g.label, g.p_same))}
    out["auroc_by_category"] = cat
    # difficulty: letter height (HR px) terciles
    q = pd.qcut(R.drop_duplicates("id").set_index("id").letter_h_hr, 3, labels=["small", "mid", "large"])
    R["lh_bin"] = R.id.map(q)
    out["auroc_by_letter_height_tercile"] = {k: float(roc_auc_score(g.label, g.p_same)) for k, g in R.groupby("lh_bin", observed=True)}
    (RESULTS / f"{a.out_prefix}_summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
