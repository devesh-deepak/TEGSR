"""run_sr.py -- dataset-agnostic x4 super-resolution runner (owner: SR-CNN agent).

    python -I run_sr.py --model M --lr-dir D --out-dir O [--device cuda]
    python -I run_sr.py --model M --dataset set5 set14 ...  [--core-only]       # $SCR/data/<id>/LR -> $SCR/sr/M/<id>/

* output = exact 4x uint8 PNG with the same file stem as the LR file; already-finished files (same size) are skipped,
  files are written atomically (<name>.png.part -> rename), so concurrent readers never see half-written PNGs;
* fp32 everywhere, TF32 disabled; VRAM capped at ~20 GiB per process; per-image timing (forward pass only, CUDA-synchronised,
  plus total incl. file I/O) is appended to a CSV (default $SCR/logs/sr_cnn/timing_<model>__<dataset-or-outdir>.csv);
* models: see sr_cnn_models.MODELS  (python -I run_sr.py --list).
* `--core-only` restricts benchmark datasets to the `core` rows of $SCR/data/MANIFEST.csv (Protocol v1 core subset).
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import srq_common as C
import sr_cnn_models as M

VRAM_CAP_GIB = 20.0


def core_ids(dataset: str) -> set[str] | None:
    man = C.DATA / "MANIFEST.csv"
    if not man.exists():
        return None
    with open(man, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == dataset]
    if not rows:
        return None
    return {r["id"] for r in rows if int(r["core"]) == 1}


def png_size(path: Path):
    try:
        with Image.open(path) as im:
            return im.size, im.mode                      # (W, H), header only (no decode)
    except Exception:
        return None, None


def is_done(out_path: Path, lr_size: tuple[int, int], scale: int) -> bool:
    if not out_path.exists():
        return False
    size, mode = png_size(out_path)
    return size == (lr_size[0] * scale, lr_size[1] * scale) and mode == "RGB"


def save_png_atomic(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / (path.name + ".part")
    Image.fromarray(arr).save(tmp, format="PNG", compress_level=3)
    os.replace(tmp, path)


def setup_device(device: str) -> torch.device:
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "8")))
    torch.backends.cuda.matmul.allow_tf32 = False       # strict fp32
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.manual_seed(0)
    dev = torch.device(device)
    if dev.type == "cuda":
        free, total = torch.cuda.mem_get_info()
        print(f"[gpu] {torch.cuda.get_device_name(dev)} free={free / 2**30:.1f} GiB / {total / 2**30:.1f} GiB", flush=True)
        if free < 4 * 2**30:
            raise RuntimeError(f"only {free / 2**30:.1f} GiB free on the GPU -- refusing to start")
        torch.cuda.set_per_process_memory_fraction(min(0.95, VRAM_CAP_GIB * 2**30 / total))
    return dev


def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def run_dir(model: M.SRModel, lr_dir: Path, out_dir: Path, dev: torch.device, *, only_ids: set[str] | None, limit: int,
            tile: int, overlap: int, force: bool, log_csv: Path, tag: str) -> dict:
    files = C.list_images(lr_dir)
    if only_ids is not None:
        files = [p for p in files if p.stem in only_ids]
    if limit:
        files = files[:limit]
    out_dir.mkdir(parents=True, exist_ok=True)
    log_csv.parent.mkdir(parents=True, exist_ok=True)
    new_log = not log_csv.exists()
    n_done = n_skip = 0
    t_inf: list[float] = []
    warmed = False
    with open(log_csv, "a", newline="") as lf:
        wr = csv.writer(lf)
        if new_log:
            wr.writerow(["model", "set", "id", "lr_h", "lr_w", "t_infer_s", "t_total_s", "peak_mem_mib", "device", "tile"])
        for k, p in enumerate(files, 1):
            out_path = out_dir / f"{p.stem}.png"
            with Image.open(p) as im:
                lr_size = im.size
            if not force and is_done(out_path, lr_size, M_SCALE):
                n_skip += 1
                continue
            t0 = time.perf_counter()
            x = C.load_rgb(p, dev)
            if dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(dev)
            cur_tile = tile
            if dev.type == "cuda" and not warmed:        # untimed warm-up (cudnn/cublas init) on the first image
                try:
                    model(x, tile=cur_tile, overlap=overlap)
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                sync(dev)
                warmed = True
            sync(dev)
            t1 = time.perf_counter()
            while True:
                try:
                    y = model(x, tile=cur_tile, overlap=overlap)
                    break
                except torch.cuda.OutOfMemoryError:       # fall back to tiling, only if needed
                    torch.cuda.empty_cache()
                    cur_tile = 256 if cur_tile == 0 else cur_tile // 2
                    if cur_tile < 64:
                        raise
                    print(f"  OOM on {p.stem}: retry with tile={cur_tile}", flush=True)
            sync(dev)
            t2 = time.perf_counter()
            if y.shape[-2:] != (x.shape[-2] * M_SCALE, x.shape[-1] * M_SCALE):
                raise RuntimeError(f"{model.id}: bad output size {tuple(y.shape)} for input {tuple(x.shape)}")
            arr = C.to_uint8(y)
            save_png_atomic(arr, out_path)
            t3 = time.perf_counter()
            peak = torch.cuda.max_memory_allocated(dev) / 2**20 if dev.type == "cuda" else 0.0
            wr.writerow([model.id, tag, p.stem, x.shape[-2], x.shape[-1], f"{t2 - t1:.4f}", f"{t3 - t0:.4f}", f"{peak:.0f}", str(dev), cur_tile])
            lf.flush()
            t_inf.append(t2 - t1)
            n_done += 1
            if n_done <= 2 or n_done % 25 == 0:
                print(f"  [{model.id}/{tag}] {k}/{len(files)} {p.stem}: {x.shape[-1]}x{x.shape[-2]} -> {arr.shape[1]}x{arr.shape[0]}  "
                      f"infer {t2 - t1:.3f}s  peak {peak:.0f} MiB", flush=True)
    med = float(np.median(t_inf)) if t_inf else float("nan")
    print(f"[{model.id}/{tag}] done={n_done} skipped={n_skip} total_in_dir={len(files)} median_infer={med:.3f}s", flush=True)
    return dict(done=n_done, skipped=n_skip, n=len(files), median_infer_s=med)


M_SCALE = C.SCALE


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="model id (see --list)")
    ap.add_argument("--lr-dir", help="directory with LR images")
    ap.add_argument("--out-dir", help="output directory for the x4 PNGs")
    ap.add_argument("--dataset", nargs="+", help="dataset id(s): reads $SCR/data/<id>/LR, writes $SCR/sr/<model>/<id>/")
    ap.add_argument("--core-only", action="store_true", help="benchmark datasets: only the Protocol-v1 core subset")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tile", type=int, default=0, help="LR tile size (0 = no tiling; automatic fallback on CUDA OOM)")
    ap.add_argument("--tile-overlap", type=int, default=24)
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (debug)")
    ap.add_argument("--force", action="store_true", help="recompute even if the output already exists")
    ap.add_argument("--weights-dir", default=None)
    ap.add_argument("--no-verify", action="store_true", help="skip the SHA-256 check of the checkpoint")
    ap.add_argument("--log-csv", default=None)
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list:
        for k, v in M.ALL_MODELS.items():
            print(f"{k:12s} {v['family']:13s} {v['arch']}")
        return
    if not a.model:
        ap.error("--model is required")
    if a.dataset and (a.lr_dir or a.out_dir):
        ap.error("use either --dataset or --lr-dir/--out-dir")
    if not a.dataset and not (a.lr_dir and a.out_dir):
        ap.error("give --dataset or both --lr-dir and --out-dir")

    dev = setup_device(a.device)
    t0 = time.perf_counter()
    model = M.load_model(a.model, dev, a.weights_dir, verify=not a.no_verify)
    print(f"[model] {a.model}: {model.n_params / 1e6:.3f} M params, loaded in {time.perf_counter() - t0:.1f}s", flush=True)

    jobs = []
    if a.dataset:
        for ds in a.dataset:
            only = core_ids(ds) if a.core_only else None
            jobs.append((C.DATA / ds / "LR", C.SRDIR / a.model / ds, only, ds))
    else:
        out = Path(a.out_dir)
        jobs.append((Path(a.lr_dir), out, None, out.name))
    for lr_dir, out_dir, only, tag in jobs:
        if not lr_dir.is_dir():
            print(f"[skip] {lr_dir} does not exist", flush=True)
            continue
        log_csv = Path(a.log_csv) if a.log_csv else C.SCR / "logs" / "sr_cnn" / f"timing_{a.model}__{tag}.csv"
        run_dir(model, lr_dir, out_dir, dev, only_ids=only, limit=a.limit, tile=a.tile, overlap=a.tile_overlap,
                force=a.force, log_csv=log_csv, tag=tag)
    if dev.type == "cuda":
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
