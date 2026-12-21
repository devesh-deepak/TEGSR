"""metrics_bench.py -- time per image and peak GPU memory of every metric on a 512x512 pair (METRICS agent).

    CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=8 $PY -I metrics_bench.py --out ../results/metrics_speed.csv

Each metric is measured in isolation: a fresh MetricEngine is created, the model is built (``load_s``), 2 warm-up calls
are made (``first_call_ms`` = the very first call, which includes CUDA/cuDNN initialisation), then ``--repeats`` timed
calls with CUDA synchronisation (median/mean/std/min in ms) while ``torch.cuda.max_memory_allocated`` is tracked
(``peak_alloc_mib`` includes the weights; ``model_mib`` = memory held after loading).
NOTE: the GPUs of this machine are shared with other users' jobs running at ~100 % utilisation, so absolute times are
pessimistic and noisy; use the *ratios* between metrics and the memory numbers.
"""
from __future__ import annotations

import argparse
import gc
import platform
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srq_common import DATA, RESULTS, bicubic_up, load_rgb, make_lr, quantize  # noqa: E402
import srq_metrics as M  # noqa: E402


def bench_image(size: int):
    """A real 512x512 (or `size`) HR crop and a realistic SR candidate (bicubic up of the 4x LR, 8-bit)."""
    p = DATA / "div2k_val" / "HR" / "0801.png"
    if not p.exists():
        import numpy as np
        hr = torch.from_numpy(np.random.default_rng(0).random((1, 3, size, size), dtype="float32"))
    else:
        hr = load_rgb(p)
        _, _, h, w = hr.shape
        t, l = max(0, (h - size) // 2), max(0, (w - size) // 2)
        hr = hr[:, :, t:t + size, l:l + size].contiguous()
    lr = make_lr(hr)
    sr = quantize(bicubic_up(lr))
    return sr, hr, lr


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS / "metrics_speed.csv"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--warmup", type=int, default=2)
    ap.add_argument("--metrics", default="all")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    sr, hr, lr = (t.to(dev) for t in bench_image(a.size))
    rows = []
    gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu"
    free0, total0 = torch.cuda.mem_get_info() if dev.type == "cuda" else (0, 0)
    print(f"[bench] {a.size}x{a.size} on {gpu}; free {free0 / 2**30:.1f}/{total0 / 2**30:.1f} GiB at start", flush=True)
    for mid in M.resolve_metrics(a.metrics):
        spec = M.REGISTRY[mid]
        gc.collect()
        if dev.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
        eng = M.MetricEngine(device=dev, strict=True)
        t0 = time.perf_counter()
        eng.preload([mid])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        load_s = time.perf_counter() - t0
        model_mib = (torch.cuda.memory_allocated() - base) / 2**20 if dev.type == "cuda" else 0.0
        times = []
        for i in range(a.warmup + a.repeats):
            t0 = time.perf_counter()
            eng.compute(sr, hr=hr, lr=lr, metrics=[mid])
            if dev.type == "cuda":
                torch.cuda.synchronize()
            times.append((time.perf_counter() - t0) * 1000.0)
        first = times[0]
        timed = times[a.warmup:]
        peak = (torch.cuda.max_memory_allocated() - base) / 2**20 if dev.type == "cuda" else 0.0
        peak_res = (torch.cuda.max_memory_reserved()) / 2**20 if dev.type == "cuda" else 0.0
        rows.append(dict(metric=mid, kind=spec.kind, impl=spec.impl, load_s=round(load_s, 2), first_call_ms=round(first, 1),
                         median_ms=round(statistics.median(timed), 1), mean_ms=round(statistics.mean(timed), 1),
                         std_ms=round(statistics.pstdev(timed), 1), min_ms=round(min(timed), 1),
                         peak_alloc_mib=round(peak, 0), model_mib=round(model_mib, 0), peak_reserved_mib_incl_context=round(peak_res, 0),
                         image=f"{a.size}x{a.size}", repeats=a.repeats))
        print(f"[bench] {mid:15s} median {rows[-1]['median_ms']:8.1f} ms  min {rows[-1]['min_ms']:8.1f} ms  "
              f"peak {rows[-1]['peak_alloc_mib']:6.0f} MiB  model {rows[-1]['model_mib']:6.0f} MiB  load {load_s:5.1f}s", flush=True)
        eng.free()
        del eng
    df = pd.DataFrame(rows)
    df["gpu"] = gpu
    df["torch"] = torch.__version__
    df["date"] = datetime.now().strftime("%Y-%m-%d")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    core = df[df.metric.isin(M.CORE_IDS)]
    print(f"[bench] sum of medians: core {core.median_ms.sum() / 1000:.1f} s, all {df.median_ms.sum() / 1000:.1f} s per image pair "
          f"(shared GPU, see docstring); wrote {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
