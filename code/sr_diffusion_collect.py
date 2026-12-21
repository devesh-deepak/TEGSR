#!/usr/bin/env python
"""sr_diffusion_collect.py -- aggregate the per-image logs of run_sr_diffusion.py.

Reads $SCR/work/sr_diffusion/logs/<model>__<dataset>.jsonl (ad-hoc test logs `*__adhoc.jsonl` are ignored; the last
record per (model, dataset, id) wins), checks which outputs really exist on disk (exact 4x size, RGB), and writes
  results/sr_diffusion_runlog.csv        one row per image: model, dataset, id, seed, lr_h, lr_w, sec, tags/prompt
  results/sr_diffusion_summary.json      per model: completion per dataset (all / core), seconds per image, settings
Prints a completion table.  Pure python (no GPU).   $PY -I sr_diffusion_collect.py
"""
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import csv
import glob
import json
import os
import statistics as st
from collections import defaultdict

from PIL import Image

from srq_common import DATA, SRDIR, RESULTS, WORK, SCALE, BENCHMARKS, list_images

LOGDIR = WORK / "sr_diffusion" / "logs"


def core_map():
    m = defaultdict(set)
    with open(DATA / "MANIFEST.csv", newline="") as f:
        for r in csv.DictReader(f):
            if r["core"].strip() in ("1", "True", "true"):
                m[r["dataset"]].add(r["id"])
    return m


def main():
    cores = core_map()
    recs = {}
    for fp in sorted(glob.glob(str(LOGDIR / "*__*.jsonl"))):
        if fp.endswith("__adhoc.jsonl"):
            continue
        for line in open(fp):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            recs[(r["model"], r["dataset"], r["id"])] = r  # last wins
    models = sorted({k[0] for k in recs})
    datasets = BENCHMARKS + sorted({k[1] for k in recs} - set(BENCHMARKS))
    summary = {"models": {}}
    rows = []
    for model in models:
        ms = {"completion": {}, "sec_per_img": {}}
        for ds in datasets:
            lr_dir = DATA / ds / "LR"
            if not lr_dir.exists():
                continue
            files = list_images(lr_dir)
            core = cores.get(ds, set())
            n_all = n_core = 0
            for p in files:
                op = SRDIR / model / ds / (p.stem + ".png")
                ok = False
                if op.exists():
                    try:
                        with Image.open(op) as im, Image.open(p) as lr:
                            ok = im.mode == "RGB" and im.size == (lr.size[0] * SCALE, lr.size[1] * SCALE)
                    except Exception:
                        ok = False
                if ok:
                    n_all += 1
                    n_core += p.stem in core
            ms["completion"][ds] = {"done": n_all, "total": len(files), "core_done": n_core, "core_total": len(core)}
            secs = [r["sec"] for (m, d, i), r in recs.items() if m == model and d == ds]
            if secs:
                ms["sec_per_img"][ds] = {"mean": round(st.mean(secs), 3), "median": round(st.median(secs), 3), "n": len(secs)}
        allsecs = [r["sec"] for (m, d, i), r in recs.items() if m == model]
        if allsecs:
            ms["sec_per_img"]["all"] = {"mean": round(st.mean(allsecs), 3), "median": round(st.median(allsecs), 3), "n": len(allsecs)}
        sf = LOGDIR / ("%s_settings.json" % model)
        if sf.exists():
            ms["settings"] = json.load(open(sf))
        summary["models"][model] = ms
    for (m, d, i), r in sorted(recs.items()):
        rows.append(dict(model=m, dataset=d, id=i, seed=r["seed"], lr_h=r["lr_hw"][0], lr_w=r["lr_hw"][1], sec=r["sec"],
                         peak_gib=r.get("peak_gib", ""), tags=r.get("tags", ""), prompt=r.get("prompt", ""),
                         pre_resized=r.get("pre_resized", ""), finished=r.get("time", "")))
    RESULTS.mkdir(parents=True, exist_ok=True)
    with open(RESULTS / "sr_diffusion_runlog.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "id", "seed", "lr_h", "lr_w", "sec", "peak_gib", "tags",
                                          "prompt", "pre_resized", "finished"])
        w.writeheader()
        w.writerows(rows)
    json.dump(summary, open(RESULTS / "sr_diffusion_summary.json", "w"), indent=1)
    print("%-12s " % "model" + " ".join("%-18s" % d for d in datasets) + "  s/img(mean,all)")
    for model, ms in summary["models"].items():
        cells = []
        for ds in datasets:
            c = ms["completion"].get(ds)
            cells.append("%-18s" % ("-" if c is None else "%d/%d (core %d/%d)" % (c["done"], c["total"], c["core_done"], c["core_total"])))
        sp = ms["sec_per_img"].get("all", {})
        print("%-12s " % model + " ".join(cells) + "  %s" % (sp.get("mean", "-")))


if __name__ == "__main__":
    main()
