"""metrics_run_all.py -- run the metric engine over every (model, dataset) folder of $SCR/sr with ONE resident engine.

    CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=8 $PY -I metrics_run_all.py --models all --datasets all --metrics core \
        --core-only --out-dir $REV/results/metrics

Writes ``<out-dir>/<model>__<dataset>.csv`` (+ ``.meta.json``) with evaluate_sr.evaluate_dir (resumable, per-image rows).
Folders that do not exist are skipped (and listed).  ``--shard K/N`` splits the images of every folder; give every
shard its own ``--out-dir``.  This script only *drives* the engine -- the lead launches the full benchmark.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srq_common import BENCHMARKS, DATA, RESULTS, SRDIR  # noqa: E402
import evaluate_sr as ES  # noqa: E402
import srq_metrics as M  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sr-root", default=str(SRDIR))
    ap.add_argument("--models", default="all", help="comma list or 'all' (every folder of --sr-root)")
    ap.add_argument("--datasets", default="all", help="comma list or 'all' (set5,set14,bsd100,urban100,div2k_val)")
    ap.add_argument("--metrics", default="core")
    ap.add_argument("--core-only", action="store_true", help="only the Protocol-v1 core subset of each dataset")
    ap.add_argument("--out-dir", default=str(RESULTS / "metrics"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--allow-missing", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.sr_root)
    models = sorted(p.name for p in root.iterdir() if p.is_dir()) if a.models == "all" else a.models.split(",")
    datasets = list(BENCHMARKS) if a.datasets == "all" else a.datasets.split(",")
    eng = M.MetricEngine(device=a.device)
    skipped, t0 = [], time.time()
    for model in models:
        for ds in datasets:
            sr_dir = root / model / ds
            if not sr_dir.is_dir() or not any(sr_dir.iterdir()):
                skipped.append(f"{model}/{ds}")
                continue
            out = Path(a.out_dir) / f"{model}__{ds}.csv"
            ids = ES.core_ids(ds) if a.core_only else None
            print(f"[run_all] {model}/{ds} -> {out}", flush=True)
            ES.evaluate_dir(sr_dir, DATA / ds / "HR", DATA / ds / "LR", metrics=a.metrics, out=out, engine=eng, ids=ids,
                            shard=a.shard, limit=a.limit, quiet=True, allow_missing=a.allow_missing)
    print(f"[run_all] done in {time.time() - t0:.0f}s; skipped (no SR folder): {skipped}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
