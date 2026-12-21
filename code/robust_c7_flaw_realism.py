"""robust_c7_flaw_realism.py -- C7: how natural are the flawed references of the reference-flaw experiment?

    CUDA_VISIBLE_DEVICES=5 SRQ_SCR=<images> python -I robust_c7_flaw_realism.py

No-reference quality (NIQE, MUSIQ, CLIP-IQA+) of the seven flawed copies of the 139 core ground-truth images (data_flaw/<dataset>/<flaw>/<id>.png) is compared with the distribution of the
same metrics over the clean core ground-truth images (results/metrics_hr/hr__<dataset>.csv).  NIQE and MUSIQ of the flawed references are the stored values of results/gtflaw/refnr__<flaw>__<dataset>.csv
(engine pyiqa 0.1.14.1).  CLIP-IQA+ was not stored for the flawed references: it is computed here with pyiqa 'clipiqa+' (0.1.17, default configuration, native resolution) on GPU, after the same call on the 139 clean
images has been checked against the stored clean values (results/metrics_hr, pyiqa 0.1.14.1; the maximum difference is printed and written to c7_clipiqa_plus_check.csv).
A flaw is called 'inside the natural range' for a metric when the median of its 139 values lies between the 5th and the 95th percentile of the clean distribution and at most 10 % of its values lie beyond the
worse-side limit (5th percentile of MUSIQ and CLIP-IQA+, 95th of NIQE).
Outputs: results/robustness/c7_clipiqa_plus_flawed_refs.csv (per image), c7_flaw_nr_per_image.csv, c7_flaw_realism_summary.csv
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_common import DATA, OUT, RESULTS  # noqa: E402

FLAWS = ["jpeg70", "jpeg30", "noise4", "noise8", "blur0.6", "blur1.5", "mix"]
DS = ["set5", "set14", "bsd100", "urban100", "div2k_val"]
METRICS = {"niqe": -1, "musiq": 1, "clipiqa_plus": 1}          # direction: +1 higher = better


def compute_clipiqa_plus():
    import torch
    import pyiqa
    from PIL import Image
    f = OUT / "c7_clipiqa_plus_flawed_refs.csv"
    if f.exists():
        return pd.read_csv(f, dtype={"image_id": str})
    dev = torch.device("cuda")
    m = pyiqa.create_metric("clipiqa+", device=dev)
    scr = Path(os.environ["SRQ_SCR"])
    ld = lambda p: torch.from_numpy(np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8).copy()).permute(2, 0, 1).float().div(255)[None].to(dev)  # noqa: E731
    rows = []
    with torch.no_grad():
        for ds in DS:
            ids = pd.read_csv(RESULTS / "metrics_hr" / f"hr__{ds}.csv", dtype={"image_id": str}).image_id.tolist()
            for i in ids:
                rows.append(dict(flaw="clean", dataset=ds, image_id=i, clipiqa_plus_pyiqa017=float(m(ld(DATA / ds / "HR" / f"{i}.png")))))
                for fl in FLAWS:
                    rows.append(dict(flaw=fl, dataset=ds, image_id=i, clipiqa_plus_pyiqa017=float(m(ld(scr / "data_flaw" / ds / fl / f"{i}.png")))))
    r = pd.DataFrame(rows)
    r.to_csv(f, index=False)
    return r


def main():
    cp = compute_clipiqa_plus()
    clean = pd.concat([pd.read_csv(RESULTS / "metrics_hr" / f"hr__{ds}.csv", dtype={"image_id": str}).assign(dataset=ds) for ds in DS], ignore_index=True)
    c = cp[cp.flaw == "clean"].merge(clean[["dataset", "image_id", "clipiqa_plus"]], on=["dataset", "image_id"])
    dmax = float((c.clipiqa_plus_pyiqa017 - c.clipiqa_plus).abs().max())
    print(f"[check] CLIP-IQA+ clean GT, pyiqa 0.1.17 vs stored (0.1.14.1): max |diff| = {dmax:.2e} over {len(c)} images", flush=True)
    pd.DataFrame([dict(n_images=len(c), max_abs_diff=dmax, mean_abs_diff=float((c.clipiqa_plus_pyiqa017 - c.clipiqa_plus).abs().mean()), pyiqa_stored="0.1.14.1", pyiqa_recomputed="0.1.17")]).to_csv(
        OUT / "c7_clipiqa_plus_check.csv", index=False)
    if dmax > 1e-3:
        raise SystemExit(f"STOP: pyiqa 0.1.17 CLIP-IQA+ does not reproduce the stored clean values (max diff {dmax:.2e})")
    # per-image table: clean + flawed
    long = [clean.assign(flaw="clean")[["flaw", "dataset", "image_id", "niqe", "musiq", "clipiqa_plus"]]]
    for fl in FLAWS:
        nr = pd.concat([pd.read_csv(RESULTS / "gtflaw" / f"refnr__{fl}__{ds}.csv", dtype={"image_id": str}).assign(dataset=ds) for ds in DS], ignore_index=True)
        nr = nr[["dataset", "image_id", "niqe", "musiq"]].merge(cp[cp.flaw == fl][["dataset", "image_id", "clipiqa_plus_pyiqa017"]].rename(columns={"clipiqa_plus_pyiqa017": "clipiqa_plus"}), on=["dataset", "image_id"])
        long.append(nr.assign(flaw=fl)[["flaw", "dataset", "image_id", "niqe", "musiq", "clipiqa_plus"]])
    L = pd.concat(long, ignore_index=True)
    L.to_csv(OUT / "c7_flaw_nr_per_image.csv", index=False)
    cl = L[L.flaw == "clean"]
    rows = []
    for m, sgn in METRICS.items():
        q5, q50, q95 = np.percentile(cl[m], [5, 50, 95])
        worse_lim = q5 if sgn > 0 else q95
        for fl in ["clean"] + FLAWS:
            g = L[L.flaw == fl].merge(cl[["dataset", "image_id", m]], on=["dataset", "image_id"], suffixes=("", "_clean"))
            v = g[m].to_numpy(float)
            beyond = float(((v < worse_lim) if sgn > 0 else (v > worse_lim)).mean())
            med = float(np.median(v))
            pct = float((cl[m] <= med).mean() * 100) if sgn > 0 else float((cl[m] >= med).mean() * 100)      # share of clean images that are worse than the flawed median
            inside = bool(q5 <= med <= q95 and beyond <= 0.10)
            rows.append(dict(metric=m, flaw=fl, n=len(v), median=med, mean=float(v.mean()), clean_p5=q5, clean_median=q50, clean_p95=q95, share_beyond_worse_limit=beyond,
                             share_of_clean_images_worse_than_median=pct, mean_paired_change_vs_clean=float((g[m] - g[m + "_clean"]).mean()), inside_natural_range=inside))
    S = pd.DataFrame(rows)
    S.to_csv(OUT / "c7_flaw_realism_summary.csv", index=False)
    piv = S.pivot(index="flaw", columns="metric", values="inside_natural_range")
    pd.set_option("display.width", 200)
    print(S[S.flaw != "clean"].pivot(index="flaw", columns="metric", values="share_beyond_worse_limit").round(3).to_string())
    print(piv.to_string())


if __name__ == "__main__":
    main()
