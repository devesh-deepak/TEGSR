"""vlm_iqa_run_qalign.py -- run Q-Align (one-align, 1-5, higher = better) at scale; resumable, per-image CSVs in results/vlm/.

Protocol = vlm_iqa.QAlignScorer defaults (fp16, official pad-to-square + 448 bicubic preprocessing, official prompt, 5-level softmax
expectation with weights 5..1), batch size 8 (fixed -> bitwise reproducible), images decoded/preprocessed in a small thread pool.

Stages
  bench      17 SR models + 5 seed-2 dirs (*_s2) + 'hr' on the 139 core ids of 5 benchmarks   -> qalign__bench.csv     (model,dataset,image_id,qalign)
  textprobe  17 SR models + 'hr' on 600 text-probe ids                                         -> qalign__textprobe.csv (model,id,qalign)
  human      sriqa_bench (all rows incl. GT rows), disrqad, ma2017 (all), pipal (test split: 60 contents, dev split: 40 contents; the
             lead's deterministic RandomState(0) content subsample, see lead_eval_human.py)   -> qalign__<dataset>.csv  (id,qalign)

  CUDA_VISIBLE_DEVICES=3 $REV/.venv/bin/python -I vlm_iqa_run_qalign.py --stages bench,textprobe,human [--wait-gib 17]
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import json
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import torch

from srq_common import DATA, RESULTS, SCR
from vlm_iqa_run_judge import DATASETS, MODELS17, OUT, SRD, Sink, log_stage  # same helpers / constants as the judge driver

S2_DIRS = ["ldm_sr_s2", "osediff_s2", "resshift_s2", "sd_x4_s2", "seesr_s2"]
LOG = "qalign_run_log.json"


def log_q(rec: dict):
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / LOG
    old = json.loads(f.read_text()) if f.exists() else []
    old.append(rec)
    f.write_text(json.dumps(old, indent=1))


def score_all(scorer, keys: list[tuple], paths: list, sink: Sink, tag: str, bs: int = 8, workers: int = 6, depth: int = 12):
    """Score `paths` (aligned with `keys`) -> rows appended to `sink` as [*key, score]; bounded prefetch of preprocessed batches."""
    t0, n0 = time.time(), sink.n_new
    batches = [(keys[i:i + bs], paths[i:i + bs]) for i in range(0, len(paths), bs)]

    def load(b):
        out = []
        for p in b[1]:
            try:
                out.append(scorer.prepare(str(p)))
            except Exception as e:  # unreadable image -> NaN row, run continues
                print(f"[{tag}] cannot read {p}: {type(e).__name__}: {e}", flush=True)
                out.append(None)
        return out

    with ThreadPoolExecutor(workers) as ex:
        q: deque = deque()
        it = iter(batches)
        for _ in range(depth):
            b = next(it, None)
            if b is not None:
                q.append((b, ex.submit(load, b)))
        nb = 0
        while q:
            b, fut = q.popleft()
            nxt = next(it, None)
            if nxt is not None:
                q.append((nxt, ex.submit(load, nxt)))
            arrs = fut.result()
            ok = [a is not None for a in arrs]
            sc = np.full(len(arrs), np.nan)
            if any(ok):
                for attempt in range(30):
                    try:
                        s, _ = scorer.score_pix(np.stack([a for a in arrs if a is not None]))
                        sc[np.array(ok)] = s
                        break
                    except torch.OutOfMemoryError:
                        torch.cuda.empty_cache()
                        print(f"[{tag}] CUDA OOM (shared GPU), retry {attempt + 1}/30 in 30 s", flush=True)
                        time.sleep(30)
                else:
                    raise RuntimeError("persistent CUDA OOM")
            sink.add([list(k) + [float(v)] for k, v in zip(b[0], sc)])
            nb += 1
            if nb % 25 == 0:
                el = time.time() - t0
                print(f"[{tag}] {len(sink.done)} rows done  {(sink.n_new - n0) / max(el, 1e-9):.1f} img/s  elapsed {el / 60:.1f} min", flush=True)
    el = time.time() - t0
    n = sink.n_new - n0
    if n:
        log_q({"stage": tag, "images_computed_this_run": n, "seconds": round(el, 1), "img_per_s": round(n / max(el, 1e-9), 2),
               "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "date": time.strftime("%F %T")})
        print(f"[{tag}] DONE {n} images in {el:.0f}s = {n / max(el, 1e-9):.1f} img/s", flush=True)


def stage_bench(scorer, a):
    man = pd.read_csv(DATA / "MANIFEST.csv", dtype=str)
    man = man[man["core"] == "1"]
    sink = Sink(OUT / "qalign__bench.csv", ["model", "dataset", "image_id", "qalign"], ["model", "dataset", "image_id"])
    keys, paths = [], []
    for m in MODELS17 + S2_DIRS + ["hr"]:
        for ds in DATASETS:
            for i in man[man["dataset"] == ds]["id"].tolist():
                if sink.has(m, ds, i):
                    continue
                keys.append((m, ds, i))
                paths.append(DATA / ds / "HR" / f"{i}.png" if m == "hr" else SRD / m / ds / f"{i}.png")
    print(f"[bench] to do: {len(keys)} images (already done: {len(sink.done)})", flush=True)
    score_all(scorer, keys, paths, sink, "bench", a.batch_size)


def stage_textprobe(scorer, a):
    ids = sorted(p.stem for p in (DATA / "textprobe" / "HR").glob("*.png"))
    sink = Sink(OUT / "qalign__textprobe.csv", ["model", "id", "qalign"], ["model", "id"])
    keys, paths = [], []
    for m in MODELS17 + ["hr"]:
        for i in ids:
            if sink.has(m, i):
                continue
            keys.append((m, i))
            paths.append(DATA / "textprobe" / "HR" / f"{i}.png" if m == "hr" else SRD / m / "textprobe" / f"{i}.png")
    print(f"[textprobe] to do: {len(keys)} images (already done: {len(sink.done)})", flush=True)
    score_all(scorer, keys, paths, sink, "textprobe", a.batch_size)


def lead_rows(name: str) -> pd.DataFrame:
    """Exactly the rows of the lead's driver (lead_eval_human.py): sorted by id; pipal = test split with 60 contents + dev split with 40."""
    import lead_eval_human as L
    df = L.load(name).sort_values("id").reset_index(drop=True)
    if name == "pipal":
        import glob
        ids = set()
        for f in glob.glob(str(pathlib.Path(__file__).resolve().parent.parent / "results" / "human_metrics" / "pipal__*.csv")):
            ids |= set(pd.read_csv(f, dtype={"id": str})["id"])
        df = df[df["id"].astype(str).isin(ids)].reset_index(drop=True)
    return df


def stage_human(scorer, a):
    for name in a.human.split(","):
        df = lead_rows(name)
        sink = Sink(OUT / f"qalign__{name}.csv", ["id", "qalign"], ["id"])
        todo = df[[not sink.has(i) for i in df["id"]]]
        print(f"[{name}] rows {len(df)}, to do {len(todo)}", flush=True)
        score_all(scorer, [(i,) for i in todo["id"]], list(todo["dist_path"]), sink, name, a.batch_size)


def wait_for_memory(gib: float):
    t0 = time.time()
    while True:
        free = torch.cuda.mem_get_info()[0] / 2**30
        if free >= gib:
            print(f"GPU free {free:.1f} GiB >= {gib}: starting (waited {time.time() - t0:.0f}s)", flush=True)
            return
        if int(time.time() - t0) % 300 < 20:
            print(f"waiting for GPU memory: free {free:.1f} GiB < {gib}", flush=True)
        time.sleep(20)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="bench,textprobe,human")
    ap.add_argument("--human", default="sriqa_bench,disrqad,ma2017,pipal")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--wait-gib", type=float, default=0.0, help="wait until this much GPU memory is free before loading the model")
    a = ap.parse_args()
    if a.wait_gib:
        wait_for_memory(a.wait_gib)
    import vlm_iqa
    scorer = vlm_iqa.QAlignScorer(a.device, batch_size=a.batch_size)
    log_q({"stage": "start", "scorer": {k: v for k, v in scorer.info().items() if k not in ("prefix_ids", "suffix_ids")}, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(0), "weights_resident_GiB": round(torch.cuda.memory_allocated() / 2**30, 2), "date": time.strftime("%F %T")})
    for st in a.stages.split(","):
        print(f"=== stage {st}", flush=True)
        {"bench": stage_bench, "textprobe": stage_textprobe, "human": stage_human}[st](scorer, a)


if __name__ == "__main__":
    main()
