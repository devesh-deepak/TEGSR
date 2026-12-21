"""vlm_iqa_pipal_baselines.py -- context for the PIPAL *smoke test* of the LMM scorers: a few conventional NR metrics on the very
same 320-image subset (same sampling as vlm_iqa_validate.test_pipal: 8 held-out 'test' contents x 40 random distortions, seed 0).

  CUDA_VISIBLE_DEVICES=3 $REV/.venv/bin/python -I vlm_iqa_pipal_baselines.py

Output: results/vlm_iqa_pipal_smoke_baselines.json  (SRCC / KRCC / PLCC with content-cluster bootstrap CIs; direction-corrected).
Not part of the metric engine (owned by another agent); only meant to put the LMM numbers in perspective.
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import json
import time

import numpy as np
import pandas as pd
import torch

import human_data
import srq_stats as ST
from srq_common import RESULTS, load_rgb

METRICS = ["musiq", "clipiqa", "niqe", "topiq_nr", "maniqa", "liqe", "arniqa", "qualiclip"]


def sample(n_contents=8, per_content=40, seed=0) -> pd.DataFrame:
    df = human_data.load_pipal()
    d = df[df.split == "test"]
    rng = np.random.default_rng(seed)
    contents = sorted(d.content_id.unique())
    sel = list(rng.choice(contents, size=n_contents, replace=False))
    return pd.concat([d[d.content_id == c].sample(n=min(per_content, int((d.content_id == c).sum())), random_state=seed) for c in sel]).reset_index(drop=True)


def main() -> None:
    import pyiqa
    sub = sample()
    dev = torch.device("cuda")
    out = {"n_images": len(sub), "contents": sorted(sub.content_id.unique().tolist()), "metrics": {}, "SMOKE_TEST": True}
    g, y = sub.content_id.to_numpy(), sub.mos.to_numpy()
    for name in METRICS:
        try:
            m = pyiqa.create_metric(name, device=dev)
            sign = -1.0 if getattr(m, "lower_better", False) else 1.0
            t0 = time.time()
            with torch.no_grad():
                s = np.array([float(m(load_rgb(p, dev)).item()) for p in sub.dist_path])
            x = sign * s
            r = {"direction": int(sign), "seconds": round(time.time() - t0, 1)}
            for kind, f in (("srcc", ST.srcc), ("krcc", ST.krcc), ("plcc_raw", ST.plcc)):
                pt, lo, hi, _ = ST.cluster_bootstrap_stat(g, lambda ix, f=f: f(x[ix], y[ix]), n_boot=5000, seed=0)
                r[kind] = {"value": pt, "ci95": [lo, hi]}
            r["mean_per_content_srcc"] = float(np.nanmean([ST.srcc(x[g == c], y[g == c]) for c in sorted(set(g))]))
            out["metrics"][name] = r
            print(f"{name:10s} SRCC {r['srcc']['value']:+.3f}  KRCC {r['krcc']['value']:+.3f}  PLCC {r['plcc_raw']['value']:+.3f}  per-content {r['mean_per_content_srcc']:+.3f}", flush=True)
            del m
            torch.cuda.empty_cache()
        except Exception as e:  # keep going; record the failure
            out["metrics"][name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            print(name, "FAILED", type(e).__name__, str(e)[:200], flush=True)
    (RESULTS / "vlm_iqa_pipal_smoke_baselines.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
