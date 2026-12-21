"""sr_cnn_summarize.py -- model table + timing summary for the SR-CNN report (owner: SR-CNN agent).

Reads the per-image timing logs written by run_sr.py ($SCR/logs/sr_cnn/timing_<model>__<set>.csv), instantiates every model on
the CPU to count parameters, and writes
    results/sr_cnn_model_table.csv      (id, family, arch, params, training data, loss, url, sha256, licence, timing)
    results/sr_cnn_timing_summary.csv   (per model x set: n, median/IQR forward time per image, median at 128x128 LR)
    results/sr_cnn_weights_manifest.json
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import csv
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

import srq_common as C
import sr_cnn_models as M


def main() -> None:
    torch.set_num_threads(8)
    logs = sorted((C.SCR / "logs" / "sr_cnn").glob("timing_*__*.csv"))
    rows = []
    for p in logs:
        with open(p, newline="") as f:
            rows += list(csv.DictReader(f))
    by_m = defaultdict(list)
    by_ms = defaultdict(list)
    for r in rows:
        if int(r["tile"]) != 0 or r["set"] not in C.BENCHMARKS:     # other agents (e.g. textprobe) log into the same dir
            continue
        t = float(r["t_infer_s"])
        by_m[r["model"]].append((int(r["lr_h"]), int(r["lr_w"]), t))
        by_ms[(r["model"], r["set"])].append((int(r["lr_h"]), int(r["lr_w"]), t))

    def stats(v):
        t = np.array([x[2] for x in v])
        sq = np.array([x[2] for x in v if (x[0], x[1]) == (128, 128)])
        return dict(n=len(t), median_s=float(np.median(t)), q25_s=float(np.percentile(t, 25)), q75_s=float(np.percentile(t, 75)),
                    n_128=len(sq), median_128_s=float(np.median(sq)) if len(sq) else float("nan"))

    out_dir = C.RESULTS
    with open(out_dir / "sr_cnn_timing_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["model", "set", "n", "median_s", "q25_s", "q75_s", "n_128x128", "median_128x128_s"])
        for (m, s), v in sorted(by_ms.items()):
            st = stats(v)
            w.writerow([m, s, st["n"], f"{st['median_s']:.4f}", f"{st['q25_s']:.4f}", f"{st['q75_s']:.4f}", st["n_128"], f"{st['median_128_s']:.4f}"])

    man_src = M.WEIGHTS_DIR / "weights_manifest.json"
    manifest = json.loads(man_src.read_text()) if man_src.exists() else []
    sha = {x["model"]: x for x in manifest}
    with open(out_dir / "sr_cnn_model_table.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "extra", "family", "architecture", "params_M", "training_data", "training_loss", "weights_url", "sha256",
                    "file_bytes", "licence", "median_fwd_s_128x128_LR", "n_timed_128x128", "median_fwd_s_all", "n_timed_all"])
        for mid, spec in M.ALL_MODELS.items():
            if mid in M.EXTRAS and mid not in by_m:
                continue
            pm = 0.0
            if mid != "bicubic":
                pm = M.load_model(mid, "cpu").n_params / 1e6
            st = stats(by_m[mid]) if by_m.get(mid) else dict(n=0, median_s=float("nan"), n_128=0, median_128_s=float("nan"))
            w.writerow([mid, int(mid in M.EXTRAS), spec["family"], spec["arch"], f"{pm:.3f}", spec["training_data"], spec["loss"],
                        spec["url"], sha.get(mid, {}).get("sha256", spec.get("sha256", "-")), sha.get(mid, {}).get("bytes", ""),
                        spec["licence"], f"{st['median_128_s']:.4f}", st["n_128"], f"{st['median_s']:.4f}", st["n"]])
    (out_dir / "sr_cnn_weights_manifest.json").write_text(json.dumps(manifest, indent=2))
    print("wrote", out_dir / "sr_cnn_model_table.csv", out_dir / "sr_cnn_timing_summary.csv")


if __name__ == "__main__":
    main()
