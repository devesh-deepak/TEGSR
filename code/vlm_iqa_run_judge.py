"""vlm_iqa_run_judge.py -- run the reference-conditioned semantic-consistency judge (vlm_iqa.PairJudge) at scale.

Protocol = the validated one (docs/vlm_iqa_report.md): Qwen3.5-9B, prompt "v3" ("Do these two images contain exactly the same text and
objects? Answer Yes or No."), thinking disabled, both images bicubically upscaled to a short side >= 512 px, order (reference, candidate),
p_same = P("Yes") / (P("Yes") + P("No")) at the first answer token, bf16, no symmetrisation.

Stages (resumable, rows appended per chunk; re-running skips finished keys):
  textprobe    17 SR models x 600 ids        reference = $SCR/data/textprobe/HR/<id>.png   -> results/vlm/judge__textprobe.csv   (model,id,p_same,mass)
  sriqa_bench  1000 SR rows (GT rows skipped) reference = the row's GT (`ref_path`)          -> results/vlm/judge__sriqa_bench.csv (id,p_same,mass)
  bench        17 SR models x 139 core ids   reference = $SCR/data/<ds>/HR/<id>.png        -> results/vlm/judge__bench.csv       (model,dataset,image_id,p_same,mass)
`mass` = probability mass the model puts on the Yes/No tokens (diagnostic; ~1.0 when the answer format is respected).

  CUDA_VISIBLE_DEVICES=7 $REV/.venv_vlm/bin/python -I vlm_iqa_run_judge.py --stages textprobe,sriqa_bench,bench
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
import torch
from PIL import Image

from srq_common import DATA, RESULTS, SCR

OUT = RESULTS / "vlm"
SRD = SCR / "sr"
MODELS17 = ["bicubic", "edsr", "rrdb_psnr", "swinir_cls", "hat_l", "swin2sr_cls", "bsrnet", "realesrnet", "esrgan", "realesrgan",
            "swinir_gan", "bsrgan", "ldm_sr", "sd_x4", "seesr", "osediff", "resshift"]
DATASETS = ["set5", "set14", "bsd100", "urban100", "div2k_val"]


class Sink:
    """Append-only, resumable CSV (clean re-write of the parsed rows at start so a torn last line cannot poison the file)."""

    def __init__(self, path: pathlib.Path, cols: list[str], keys: list[str]):
        self.path, self.cols, self.keys = path, cols, keys
        path.parent.mkdir(parents=True, exist_ok=True)
        self.done: set = set()
        if path.exists() and path.stat().st_size > 0:
            old = pd.read_csv(path, dtype=str, on_bad_lines="skip")
            old = old.dropna(subset=cols).drop_duplicates(keys)
            old[cols].to_csv(path, index=False)
            self.done = set(map(tuple, old[keys].astype(str).to_numpy()))
        else:
            path.write_text(",".join(cols) + "\n")
        self.f = open(path, "a", buffering=1)
        self.n_new = 0

    def has(self, *key) -> bool:
        return tuple(map(str, key)) in self.done

    def add(self, rows: list[list]):
        self.f.write("".join(",".join(str(v) if not isinstance(v, float) else f"{v:.6g}" for v in r) + "\n" for r in rows))
        self.f.flush()
        self.n_new += len(rows)
        for r in rows:
            self.done.add(tuple(str(r[self.cols.index(k)]) for k in self.keys))


CLAIMS = SCR / "work" / "vlm_iqa" / "claims"


def claim(name: str) -> bool:
    """Atomically claim a unit of work (model) so that two workers on different GPUs never process the same one."""
    CLAIMS.mkdir(parents=True, exist_ok=True)
    try:
        os.close(os.open(CLAIMS / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY))
        return True
    except FileExistsError:
        return False


def open_rgb(p) -> Image.Image:
    with Image.open(p) as im:
        return im.convert("RGB")


def run_pairs(judge, refs_paths, cands_paths, tag, t0_global, total_hint, retries=30):
    """p_same for aligned lists of (reference path, candidate path); returns (p, mass); retries on CUDA OOM (shared GPU)."""
    refs = [open_rgb(p) for p in refs_paths]
    cands = [open_rgb(p) for p in cands_paths]
    for attempt in range(retries):
        try:
            return judge.p_same_batch(refs, cands, return_mass=True)
        except torch.OutOfMemoryError:
            torch.cuda.empty_cache()
            print(f"[{tag}] CUDA OOM (shared GPU), retry {attempt + 1}/{retries} in 30 s", flush=True)
            time.sleep(30)
    raise RuntimeError("persistent CUDA OOM")


def log_stage(rec: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / "judge_run_log.json"
    old = json.loads(f.read_text()) if f.exists() else []
    old.append(rec)
    f.write_text(json.dumps(old, indent=1))


def stage_textprobe(judge, a):
    """17 models x 600 ids.  With --worker NAME the rows go to judge__textprobe.part_NAME.csv (merge afterwards); with --claim, a model is
    processed only if this worker could claim it (several workers can then share the 17 models, e.g. one forward, one --reverse)."""
    ids = sorted(p.stem for p in (DATA / "textprobe" / "HR").glob("*.png"))
    fname = "judge__textprobe.csv" if not a.worker else f"judge__textprobe.part_{a.worker}.csv"
    sink = Sink(OUT / fname, ["model", "id", "p_same", "mass"], ["model", "id"])
    models = MODELS17[::-1] if a.reverse else MODELS17
    total = len(models) * len(ids)
    t0, n0 = time.time(), sink.n_new
    for m in models:
        if a.claim and not claim(f"judge_textprobe__{m}"):
            print(f"[textprobe] {m}: claimed by another worker, skipping", flush=True)
            continue
        todo = [i for i in ids if not sink.has(m, i)]
        for k in range(0, len(todo), a.chunk):
            ch = todo[k:k + a.chunk]
            p, mass = run_pairs(judge, [DATA / "textprobe" / "HR" / f"{i}.png" for i in ch], [SRD / m / "textprobe" / f"{i}.png" for i in ch], "textprobe", t0, total)
            sink.add([[m, i, float(pp), float(mm)] for i, pp, mm in zip(ch, p, mass)])
            if (k // a.chunk) % 5 == 0:
                el = time.time() - t0; done_now = sink.n_new - n0
                print(f"[textprobe] {m}: {len(sink.done)} rows in {fname}  {done_now / max(el, 1e-9):.2f} pairs/s  elapsed {el / 60:.1f} min", flush=True)
    el = time.time() - t0
    log_stage({"stage": "textprobe" + (f"[{a.worker}]" if a.worker else ""), "pairs_computed_this_run": sink.n_new - n0, "pairs_in_file": len(sink.done), "seconds": round(el, 1),
               "pairs_per_s": round((sink.n_new - n0) / max(el, 1e-9), 3), "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "gpu": torch.cuda.get_device_name(0), "date": time.strftime("%F %T")})


def stage_sriqa(judge, a):
    import human_data as H
    df = H.load_sriqa_bench(include_gt=True).sort_values("id").reset_index(drop=True)
    df = df[~df["is_gt"].astype(bool)].reset_index(drop=True)
    sink = Sink(OUT / "judge__sriqa_bench.csv", ["id", "p_same", "mass"], ["id"])
    todo = df[[not sink.has(i) for i in df["id"]]]
    t0, n0 = time.time(), sink.n_new
    for k in range(0, len(todo), a.chunk):
        ch = todo.iloc[k:k + a.chunk]
        p, mass = run_pairs(judge, list(ch["ref_path"]), list(ch["dist_path"]), "sriqa_bench", t0, len(df))
        sink.add([[i, float(pp), float(mm)] for i, pp, mm in zip(ch["id"], p, mass)])
        if (k // a.chunk) % 5 == 0:
            el = time.time() - t0
            print(f"[sriqa_bench] {len(sink.done)}/{len(df)} pairs  {(sink.n_new - n0) / max(el, 1e-9):.2f} pairs/s", flush=True)
    el = time.time() - t0
    log_stage({"stage": "sriqa_bench", "pairs_computed_this_run": sink.n_new - n0, "pairs_total": len(sink.done), "seconds": round(el, 1),
               "pairs_per_s": round((sink.n_new - n0) / max(el, 1e-9), 3), "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "date": time.strftime("%F %T")})


def stage_bench(judge, a):
    man = pd.read_csv(DATA / "MANIFEST.csv", dtype=str)
    man = man[man["core"] == "1"]
    items = [(ds, i) for ds in DATASETS for i in man[man["dataset"] == ds]["id"].tolist()]
    sink = Sink(OUT / "judge__bench.csv", ["model", "dataset", "image_id", "p_same", "mass"], ["model", "dataset", "image_id"])
    total = len(items) * len(MODELS17)
    t0, n0 = time.time(), sink.n_new
    judge.batch_size = max(judge.batch_size, 9)  # 17 models of one image = 9 + 8 (same size -> same token length)
    for n, (ds, i) in enumerate(items):
        ms = [m for m in MODELS17 if not sink.has(m, ds, i)]
        if not ms:
            continue
        p, mass = run_pairs(judge, [DATA / ds / "HR" / f"{i}.png"] * len(ms), [SRD / m / ds / f"{i}.png" for m in ms], "bench", t0, total)
        sink.add([[m, ds, i, float(pp), float(mm)] for m, pp, mm in zip(ms, p, mass)])
        if n % 10 == 0:
            el = time.time() - t0
            print(f"[bench] {len(sink.done)}/{total} pairs  {(sink.n_new - n0) / max(el, 1e-9):.2f} pairs/s", flush=True)
    el = time.time() - t0
    log_stage({"stage": "bench", "pairs_computed_this_run": sink.n_new - n0, "pairs_total": len(sink.done), "seconds": round(el, 1),
               "pairs_per_s": round((sink.n_new - n0) / max(el, 1e-9), 3), "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "date": time.strftime("%F %T")})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="textprobe,sriqa_bench,bench")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=16, help="pairs per call of PairJudge.p_same_batch")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--worker", default="", help="textprobe: write to judge__textprobe.part_<worker>.csv instead of the main file")
    ap.add_argument("--reverse", action="store_true", help="textprobe: iterate the models in reverse order")
    ap.add_argument("--claim", action="store_true", help="textprobe: claim each model before processing it (multi-worker mode)")
    a = ap.parse_args()
    import transformers, vlm_iqa
    judge = vlm_iqa.PairJudge(a.device, batch_size=a.batch_size)  # defaults == validated protocol (prompt v3, min_side 512)
    assert judge.prompt_id == "v3" and judge.min_side == 512
    info = {k: v for k, v in judge.info().items() if k != "text"}
    print("judge:", json.dumps(info)[:600], flush=True)
    log_stage({"stage": "start", "judge": info, "transformers": transformers.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0),
               "weights_resident_GiB": round(torch.cuda.memory_allocated() / 2**30, 2), "date": time.strftime("%F %T")})
    for st in a.stages.split(","):
        print(f"=== stage {st}", flush=True)
        {"textprobe": stage_textprobe, "sriqa_bench": stage_sriqa, "bench": stage_bench}[st](judge, a)


if __name__ == "__main__":
    main()
