"""evaluate_sr.py -- per-image metric evaluation of a directory of SR outputs (METRICS agent).

    PY=python
    CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=8 $PY -I evaluate_sr.py \
        --sr-dir $SCR/sr/swinir_gan/set5 --hr-dir $SCR/data/set5/HR --lr-dir $SCR/data/set5/LR \
        --metrics core --out $REV/results/metrics/swinir_gan__set5.csv

* one CSV row per image: ``image_id`` + one column per metric (registry ids, see ``srq_metrics.py list``)
* resumable: re-running with the same ``--out`` only computes (image, metric) cells that are missing / NaN
  (``--no-retry-nan`` keeps NaNs); the CSV is rewritten atomically after every image
* batch size 1 (variable image sizes), fp32, deterministic; ``<out>.meta.json`` records versions, weights (sha256),
  per-metric mean runtime, NaN counts and the last error per metric
* ``--metrics``: comma list of ids and/or groups ``core`` (Protocol v1) | ``optional`` | ``all`` | ``fr`` | ``nr`` |
  ``extra`` (non-pyiqa: lr_cons_psnr, dino_*, clip_*)
* HR is only needed for FR / extra metrics; LR (``--lr-dir``) only for lr_cons_psnr / dino_*_lr / clip_sim_lr and is
  derived as ``make_lr(HR)`` when absent.  ``--hr-crop auto`` applies the Protocol-v1 centre crop
  (``crop_to_multiple(HR, 4, max_size=512)``) to HR when -- and only when -- that makes it match the SR size.
* ``--core`` restricts to the Protocol-v1 core subset of ``--dataset`` (default: name of the SR folder; MANIFEST.csv)
* ``--shard K/N`` processes images with index % N == K (write each shard to its own CSV and concatenate).
* image-size behaviour of the NR metrics (NaN is written when an image is below a metric's minimum side) is documented
  in docs/metrics_catalog.md and in ``REGISTRY[m].min_side``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srq_common import IMG_EXT, SCALE, crop_to_multiple, list_images, load_rgb, make_lr  # noqa: E402
import srq_metrics as M  # noqa: E402


def _versions() -> Dict[str, str]:
    from importlib import metadata
    out = {"python": platform.python_version()}
    for pkg in ("torch", "torchvision", "pyiqa", "numpy", "pandas", "scipy", "timm", "lpips", "openai-clip",
                "scikit-image", "pillow"):
        try:
            out[pkg] = metadata.version(pkg)
        except Exception:
            out[pkg] = "n/a"
    out["cuda"] = str(torch.version.cuda)
    if torch.cuda.is_available():
        out["gpu"] = torch.cuda.get_device_name(0)
    return out


def core_ids(dataset: str) -> List[str]:
    """Image ids of the Protocol-v1 'core' subset of `dataset` (MANIFEST.csv column core == 1)."""
    from srq_common import DATA
    man = pd.read_csv(DATA / "MANIFEST.csv", dtype=str)
    return man[(man["dataset"] == dataset) & (man["core"] == "1")]["id"].tolist()


def _index_dir(d: Optional[str]) -> Dict[str, Path]:
    if d is None:
        return {}
    return {p.stem: p for p in list_images(d)}


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp{os.getpid()}")
    df.to_csv(tmp, index=False)          # pandas writes the shortest round-trip repr of every float
    os.replace(tmp, path)


def evaluate_dir(sr_dir, hr_dir=None, lr_dir=None, metrics="core", out=None, device="cuda", limit: Optional[int] = None,
                 ids: Optional[Sequence[str]] = None, shard: Optional[str] = None, hr_crop: str = "auto",
                 retry_nan: bool = True, strict: bool = False, quiet: bool = False, allow_missing: bool = False,
                 engine: Optional[M.MetricEngine] = None) -> pd.DataFrame:
    """Evaluate every image of ``sr_dir``; returns the (also saved, if ``out``) per-image DataFrame."""
    t_start = time.time()
    mids = M.resolve_metrics(metrics)
    specs = [M.REGISTRY[m] for m in mids]
    hr_metrics = [s.id for s in specs if s.kind == "FR" or "hr" in s.needs]
    need_lr = any("lr" in s.needs for s in specs)
    if hr_metrics and hr_dir is None:
        raise SystemExit("--hr-dir is required for the requested FR/extra metrics: " + ",".join(hr_metrics))
    if need_lr and lr_dir is None and hr_dir is None:
        raise SystemExit("LR-based metrics need --lr-dir or --hr-dir (LR is then derived with make_lr)")

    sr_idx, hr_idx, lr_idx = _index_dir(sr_dir), _index_dir(hr_dir), _index_dir(lr_dir)
    stems = sorted(sr_idx)
    if ids:
        keep = set(ids)
        stems = [s for s in stems if s in keep]
    if shard:
        k, n = (int(x) for x in shard.split("/"))
        stems = [s for i, s in enumerate(stems) if i % n == k]
    if limit is not None:
        stems = stems[:limit]
    missing = {s for s in stems if (hr_metrics and s not in hr_idx) or (lr_dir is not None and need_lr and s not in lr_idx)}
    if missing and not allow_missing:
        raise SystemExit(f"{len(missing)} SR images have no HR/LR partner (first: {sorted(missing)[:5]}); "
                         f"use --allow-missing to skip them")
    stems = [s for s in stems if s not in missing]
    if not stems:
        raise SystemExit("no images to evaluate")

    out_path = Path(out) if out else None
    rows: Dict[str, Dict[str, float]] = {}      # image_id -> {column: value}; insertion order = file order
    extra_cols: List[str] = []                   # columns of an older CSV that are not requested now (kept)
    if out_path is not None and out_path.exists():
        old = pd.read_csv(out_path, dtype={"image_id": str})
        extra_cols = [c for c in old.columns if c != "image_id" and c not in mids]
        for rec in old.to_dict(orient="records"):
            rows[str(rec.pop("image_id"))] = rec
        if not quiet:
            print(f"[evaluate_sr] resuming from {out_path} ({len(rows)} rows)", flush=True)

    def is_missing(stem: str, m: str) -> bool:
        row = rows.get(stem)
        if row is None or m not in row:
            return True
        v = row[m]
        return bool(retry_nan and isinstance(v, float) and math.isnan(v))

    todo = [(s, [m for m in mids if is_missing(s, m)]) for s in stems]
    todo = [(s, mm) for s, mm in todo if mm]
    if not quiet:
        print(f"[evaluate_sr] {len(stems)} images, {len(mids)} metrics, {len(todo)} images need computation "
              f"({sum(len(mm) for _, mm in todo)} cells)", flush=True)

    def table() -> pd.DataFrame:
        recs = []
        for sid in sorted(rows):
            r = rows[sid]
            recs.append({"image_id": sid, **{m: r.get(m, np.nan) for m in mids}, **{c: r.get(c, np.nan) for c in extra_cols}})
        return pd.DataFrame(recs, columns=["image_id"] + mids + extra_cols)

    eng = engine or M.MetricEngine(device=device, strict=strict)
    for i, (stem, mm) in enumerate(todo):
        t0 = time.time()
        try:
            sr = load_rgb(sr_idx[stem])
            need_h = any(M.REGISTRY[m].kind == "FR" or "hr" in M.REGISTRY[m].needs for m in mm)
            need_l = any("lr" in M.REGISTRY[m].needs for m in mm)
            hr = lr = None
            if need_h or (need_l and stem not in lr_idx):
                hr = load_rgb(hr_idx[stem])
                if hr.shape != sr.shape:
                    hc = M.protocol_crop(hr)
                    if hr_crop == "auto" and hc.shape == sr.shape:
                        hr = hc
                    else:
                        raise ValueError(f"size mismatch: SR {tuple(sr.shape[-2:])} vs HR {tuple(hr.shape[-2:])} "
                                         f"(protocol crop {tuple(hc.shape[-2:])})")
            if need_l and stem in lr_idx:
                lr = load_rgb(lr_idx[stem])
            vals = eng.compute(sr, hr=hr, lr=lr, metrics=mm)
        except Exception as e:  # noqa: BLE001  (corrupt file / size mismatch): record NaNs, keep going
            if strict:
                raise
            vals = {m: float("nan") for m in mm}
            eng.errors["<io>"] = f"{stem}: {type(e).__name__}: {str(e)[:160]}"
            print(f"[evaluate_sr] WARNING {stem}: {eng.errors['<io>']}", flush=True)
        rows.setdefault(stem, {}).update(vals)
        if out_path is not None:
            _atomic_csv(table(), out_path)
        if not quiet and (i % 10 == 0 or i == len(todo) - 1):
            print(f"[evaluate_sr] {i + 1}/{len(todo)} {stem} ({time.time() - t0:.1f}s)", flush=True)

    df = table()
    if out_path is not None:
        _atomic_csv(df, out_path)
    sel = df[df["image_id"].isin(stems)]
    if out_path is not None:
        meta = dict(
            engine_version=M.ENGINE_VERSION, date=datetime.now().isoformat(timespec="seconds"), argv=sys.argv,
            sr_dir=str(sr_dir), hr_dir=str(hr_dir) if hr_dir else None, lr_dir=str(lr_dir) if lr_dir else None,
            metrics=mids, n_images=int(len(sel)), seconds_total=round(time.time() - t_start, 1),
            versions=_versions(), mean_seconds_per_metric={k: round(v, 4) for k, v in eng.mean_times().items()},
            nan_counts={m: int(sel[m].isna().sum()) for m in mids},
            last_error_per_metric=eng.errors,
            weights={m: [dict(name=Path(f).name, sha256=M._sha256_cached(f)) for f in eng.weight_files.get(m, [])]
                     for m in mids if m in eng.weight_files},
            weights_only_fallbacks={k: [x[0] for x in v] for k, v in eng.weights_only_fallbacks.items()},
            psnr_cap_db=M.PSNR_CAP_DB,
        )
        with open(str(out_path) + ".meta.json", "w") as f:
            json.dump(meta, f, indent=1, default=str)
    if not quiet:
        stats = sel[mids].agg(["mean", "std", "count"]).T
        stats["nan"] = sel[mids].isna().sum()
        print(stats.to_string(float_format=lambda x: f"{x:.4f}"), flush=True)
    return sel.reset_index(drop=True)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sr-dir", required=True)
    ap.add_argument("--hr-dir")
    ap.add_argument("--lr-dir")
    ap.add_argument("--metrics", default="core", help="comma list of ids / groups (core, optional, all, fr, nr, extra)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--ids", help="comma separated image ids (file stems) to evaluate")
    ap.add_argument("--core", action="store_true", help="restrict to the Protocol-v1 core subset of --dataset (MANIFEST.csv)")
    ap.add_argument("--dataset", help="dataset id for --core (default: name of the SR directory)")
    ap.add_argument("--shard", help="K/N: evaluate images with index %% N == K")
    ap.add_argument("--hr-crop", choices=["auto", "none"], default="auto")
    ap.add_argument("--no-retry-nan", action="store_true")
    ap.add_argument("--strict", action="store_true", help="raise on the first metric failure")
    ap.add_argument("--allow-missing", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    ids = a.ids.split(",") if a.ids else None
    if a.core:
        ids = core_ids(a.dataset or Path(a.sr_dir).name)
    evaluate_dir(a.sr_dir, a.hr_dir, a.lr_dir, metrics=a.metrics, out=a.out, device=a.device, limit=a.limit,
                 ids=ids, shard=a.shard, hr_crop=a.hr_crop,
                 retry_nan=not a.no_retry_nan, strict=a.strict, quiet=a.quiet, allow_missing=a.allow_missing)
    return 0


if __name__ == "__main__":
    sys.exit(main())
