"""lead_run_lite.py -- expensive metrics (nrqm, pi) on a fixed 49-image 'lite' subset of the core set (lead-owned).

lite = set5 (5) + set14 (14) + the first 10 core ids of bsd100, urban100, div2k_val  = 49 images.
    CUDA_VISIBLE_DEVICES=6 $PY -I lead_run_lite.py --models all --out-dir results/metrics_lite
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluate_sr as ES  # noqa: E402
import srq_metrics as M  # noqa: E402
from srq_common import BENCHMARKS, DATA, RESULTS, SRDIR  # noqa: E402


def lite_ids(ds: str):
    ids = ES.core_ids(ds)
    return ids if ds in ("set5", "set14") else ids[:10]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="all")
    ap.add_argument("--metrics", default="nrqm,pi")
    ap.add_argument("--out-dir", default=str(RESULTS / "metrics_lite"))
    ap.add_argument("--sr-root", default=str(SRDIR))
    a = ap.parse_args(argv)
    root = Path(a.sr_root)
    models = sorted(p.name for p in root.iterdir() if p.is_dir() and not p.name.endswith("_s2")) if a.models == "all" else a.models.split(",")
    eng = M.MetricEngine(device="cuda")
    t0 = time.time()
    for m in models:
        for ds in BENCHMARKS:
            d = root / m / ds
            if not d.is_dir():
                continue
            ES.evaluate_dir(d, DATA / ds / "HR", None, metrics=a.metrics, out=Path(a.out_dir) / f"{m}__{ds}.csv",
                            engine=eng, ids=lite_ids(ds), quiet=True)
        print(f"[lite] {m} done ({time.time() - t0:.0f}s)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
