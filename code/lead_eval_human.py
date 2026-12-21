"""lead_eval_human.py -- per-image metric table for the human-rated datasets (lead-owned, uses the METRICS engine).

    CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=8 $PY -I lead_eval_human.py --dataset sriqa_bench --split all [--shard 0/2]

For every row of a `human_data` loader the applicable metrics are computed with srq_metrics.MetricEngine:
  * FR metrics only when a reference exists, has the same size as the distorted image, and the row is not a GT row;
  * LR-based metrics only when a true LR input exists (SRIQA-Bench, DISRQAD): never derived for PIPAL;
  * NR metrics always.
Resumable (per-row, per-metric), atomic CSV writes, deterministic order.  Output: results/human_metrics/<ds>__<split>[__shardK].csv
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import human_data as H  # noqa: E402
import srq_metrics as M  # noqa: E402
from srq_common import RESULTS, load_rgb  # noqa: E402

METRICS = ("psnr_y,ssim_y,ms_ssim,fsim,lpips_alex,lpips_vgg,dists,topiq_fr,pieapp,topiq_fr_pipal,"
           "niqe,brisque,musiq,maniqa,maniqa_pipal,clipiqa,clipiqa_plus,topiq_nr,liqe,arniqa,qualiclip,"
           "dino_sim_hr,dino_dense_hr,clip_sim_hr,lr_cons_psnr,dino_sim_lr")


def load(name: str) -> pd.DataFrame:
    if name == "pipal":
        return H.load_pipal()
    if name == "sriqa_bench":
        return H.load_sriqa_bench(include_gt=True)
    if name == "disrqad":
        return H.load_disrqad()
    if name == "ma2017":
        return H.load_ma2017()
    raise SystemExit(f"unknown dataset {name}")


def atomic_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="all", choices=["all", "dev", "test"])
    ap.add_argument("--metrics", default=METRICS)
    ap.add_argument("--shard")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--content-order", action="store_true",
                    help="process whole contents in a fixed random order and shard by content (any prefix = unbiased subset)")
    ap.add_argument("--max-contents", type=int, help="keep a deterministic random subset of this many contents (per split)")
    ap.add_argument("--out-dir", default=str(RESULTS / "human_metrics"))
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)

    df = load(a.dataset).sort_values("id").reset_index(drop=True)
    if a.split != "all":
        df = df[df["split"] == a.split].reset_index(drop=True)
    if a.content_order:
        import numpy as np
        cs_all = sorted(df["content_id"].astype(str).unique())
        order = np.random.RandomState(1).permutation(len(cs_all))
        crank = {cs_all[i]: r for r, i in enumerate(order)}              # random rank of every content
        df["_crank"] = df["content_id"].astype(str).map(crank)
        parts = []
        for sp in sorted(df["split"].unique()):
            d_sp = df[df["split"] == sp]
            cs_sp = sorted(d_sp["content_id"].astype(str).unique(), key=lambda c: crank[c])
            if a.max_contents:
                cs_sp = cs_sp[: a.max_contents]
            if a.shard:
                k, n = (int(x) for x in a.shard.split("/"))
                cs_sp = [c for j, c in enumerate(cs_sp) if j % n == k]
            parts.append(d_sp[d_sp["content_id"].astype(str).isin(set(cs_sp))])
        df = pd.concat(parts).sort_values(["_crank", "id"]).reset_index(drop=True)
    else:
        if a.max_contents:
            import numpy as np
            keep = []
            for sp in sorted(df["split"].unique()):
                cs = sorted(df.loc[df["split"] == sp, "content_id"].astype(str).unique())
                perm = np.random.RandomState(0).permutation(len(cs))[: a.max_contents]
                keep += [cs[i] for i in sorted(perm)]
            df = df[df["content_id"].astype(str).isin(set(keep))].reset_index(drop=True)
        if a.shard:
            k, n = (int(x) for x in a.shard.split("/"))
            df = df.iloc[k::n].reset_index(drop=True)
    if a.limit:
        df = df.iloc[: a.limit]
    mids = M.resolve_metrics(a.metrics)
    spec = {m: M.REGISTRY[m] for m in mids}
    out = Path(a.out_dir) / f"{a.dataset}__{a.split}{"__c" + str(a.max_contents) if a.max_contents else ""}{"__co" if a.content_order else ""}{'__shard' + a.shard.replace('/', 'of') if a.shard else ''}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    rows = {}
    if out.exists():
        old = pd.read_csv(out, dtype={"id": str})
        rows = {str(r["id"]): r for r in old.to_dict(orient="records")}
        print(f"[human] resuming {out.name}: {len(rows)} rows", flush=True)

    eng = M.MetricEngine(device=a.device)
    t0, done = time.time(), 0
    for i, r in df.iterrows():
        rid = str(r["id"])
        is_gt = bool(r.get("is_gt", False)) if "is_gt" in df.columns else False
        ref = r.get("ref_path") if isinstance(r.get("ref_path"), str) else None
        lrp = r.get("lr_path") if "lr_path" in df.columns and isinstance(r.get("lr_path"), str) else None
        sr = load_rgb(r["dist_path"])
        hr = load_rgb(ref) if (ref and not is_gt and Path(ref).exists()) else None
        if hr is not None and hr.shape != sr.shape:
            hr = None                              # misaligned / different size -> no FR metrics for this row
        lr = load_rgb(lrp) if (lrp and Path(lrp).exists()) else None
        if lr is not None and (sr.shape[-2] // 4 != lr.shape[-2] or sr.shape[-1] // 4 != lr.shape[-1]):
            lr = None                              # LR is not the x4 input of this SR image
        todo = []
        for m in mids:
            s = spec[m]
            need_hr = s.kind == "FR" or "hr" in s.needs
            need_lr = "lr" in s.needs
            if need_hr and hr is None:
                continue
            if need_lr and lr is None:
                continue
            prev = rows.get(rid, {}).get(m)
            if prev is None or (isinstance(prev, float) and math.isnan(prev)):
                todo.append(m)
        if todo:
            vals = eng.compute(sr, hr, lr, metrics=todo)
            rec = dict(rows.get(rid, {}))
            rec.update({"id": rid, "dataset": a.dataset, "has_ref": hr is not None, "has_lr": lr is not None,
                        "is_gt": is_gt})
            rec.update(vals)
            rows[rid] = rec
            done += 1
        if done and done % 50 == 0:
            atomic_csv(pd.DataFrame(list(rows.values())), out)
            print(f"[human] {a.dataset}/{a.split}: {i + 1}/{len(df)} rows, {done} computed, {time.time() - t0:.0f}s", flush=True)
    atomic_csv(pd.DataFrame(list(rows.values())), out)
    print(f"[human] DONE {out} rows={len(rows)} computed_now={done} in {time.time() - t0:.0f}s; engine errors: "
          f"{ {k: len(v) for k, v in getattr(eng, 'errors', {}).items()} if isinstance(getattr(eng, 'errors', None), dict) else len(getattr(eng, 'errors', []))}",
          flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
