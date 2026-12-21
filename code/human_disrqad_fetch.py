"""human_disrqad_fetch.py -- download a seeded random CONTENT subset of the public DISRQAD part (HF visualprior/DISRQAD).

Selection rule (recorded in <out>/subset_manifest.csv and docs/human_data_report.md):
  * public part = items with a public MOS (60 % of the SR images: 6,000 diffusion + 2,400 classic, 4,380 source contents);
  * draw N_CONTENTS source contents uniformly without replacement with numpy RandomState(SEED) from the sorted ids;
  * keep every public rated SR image of the drawn contents (both families) + their LR inputs (x2/x4, 4 degradations).
Pinned to the repository commit that was current when the script ran (printed + written to the manifest).

Usage: python -I human_disrqad_fetch.py --out <dir> [--n-contents 1400] [--seed 7] [--dry-run]
"""
import argparse
import hashlib
import json
import os
import re
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from huggingface_hub import HfApi

REPO = "visualprior/DISRQAD"
RE = re.compile(r"^(?P<method>.+?)_x(?P<sr>[24])_(?P<sid>\d{5})_vg_dsr_(?P<dist>[a-z]+)_x(?P<lrs>[24])\.(?P<ext>\w+)$")


def fetch(url, dst, tries=4):
    dst.parent.mkdir(parents=True, exist_ok=True)
    for t in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(dst, "wb") as f:
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
            return True
        except Exception as e:  # noqa: BLE001
            err = e
    print("FAILED", url, err, file=sys.stderr)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-contents", type=int, default=1400)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    a = ap.parse_args()
    out = Path(a.out)
    api = HfApi()
    sha = api.dataset_info(REPO).sha
    print("repo commit", sha)
    base = f"https://huggingface.co/datasets/{REPO}/resolve/{sha}/"

    # file listing with sizes (pinned commit)
    files = {e.path: e.size for e in api.list_repo_tree(REPO, repo_type="dataset", recursive=True, revision=sha) if hasattr(e, "size")}
    meta_files = ["metadata/mos_diffusion_SR.csv", "metadata/mos_classic_SR.csv", "metadata/votes_diffusion_SR.csv",
                  "metadata/votes_classic_SR.csv", "metadata/hr_source_links.csv", "README.md", "LICENSE"]
    for m in meta_files:
        if not (out / m).exists():
            assert fetch(base + m, out / m), m
    md = pd.read_csv(out / "metadata/mos_diffusion_SR.csv", index_col=0).assign(family="diffusion")
    mc = pd.read_csv(out / "metadata/mos_classic_SR.csv", index_col=0).assign(family="classic")
    m = pd.concat([md, mc], ignore_index=True)
    info = m["img_name"].str.extract(RE.pattern)
    m = pd.concat([m, info], axis=1)
    ids = sorted(m["sid"].unique())
    rng = np.random.RandomState(a.seed)
    chosen = set(rng.choice(ids, size=min(a.n_contents, len(ids)), replace=False))
    sub = m[m["sid"].isin(chosen)].copy()
    sub["prefix"] = sub["sid"].str[:3]
    sub["sr_rel"] = "images/sr/" + sub["family"] + "/" + sub["prefix"] + "/" + sub["img_name"]
    sub["lr_rel"] = "images/lr/x" + sub["lrs"] + "/" + sub["prefix"] + "/" + sub["sid"] + "_vg_dsr_" + sub["dist"] + "_x" + sub["lrs"] + ".jpg"
    lr_unique = sorted(sub["lr_rel"].unique())
    assert all(p in files for p in sub["sr_rel"]), "missing SR file in repo listing"
    assert all(p in files for p in lr_unique), "missing LR file in repo listing"
    sr_bytes = sum(files[p] for p in sub["sr_rel"])
    lr_bytes = sum(files[p] for p in lr_unique)
    print(f"contents {len(chosen)}  SR images {len(sub)} (diffusion {int((sub.family=='diffusion').sum())}, classic {int((sub.family=='classic').sum())})"
          f"  SR {sr_bytes/1e9:.2f} GB  LR files {len(lr_unique)} {lr_bytes/1e9:.2f} GB")
    man = sub[["img_name", "family", "sid", "mos", "sr_rel", "lr_rel"]].copy()
    man["sr_bytes"] = [files[p] for p in man["sr_rel"]]
    man["commit"] = sha
    out.mkdir(parents=True, exist_ok=True)
    man.to_csv(out / "subset_manifest.csv", index=False)
    json.dump({"repo": REPO, "commit": sha, "seed": a.seed, "n_contents": len(chosen), "n_sr": len(sub), "n_lr": len(lr_unique),
               "sr_gb": sr_bytes / 1e9, "lr_gb": lr_bytes / 1e9}, open(out / "subset_info.json", "w"), indent=1)
    if a.dry_run:
        return
    todo = [p for p in list(sub["sr_rel"]) + lr_unique if not (out / p).exists() or (out / p).stat().st_size != files[p]]
    print("to download", len(todo))
    with ThreadPoolExecutor(a.workers) as ex:
        ok = list(ex.map(lambda p: fetch(base + p, out / p), todo))
    print("downloaded ok", sum(ok), "failed", len(ok) - sum(ok))
    bad = [p for p in list(sub["sr_rel"]) + lr_unique if not (out / p).exists() or (out / p).stat().st_size != files[p]]
    print("size mismatches / missing:", len(bad), bad[:3])


if __name__ == "__main__":
    main()
