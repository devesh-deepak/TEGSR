"""flaw_prr_nobicubic.py -- cross-family preference-reversal rate WITHOUT the bicubic model for the composite rows of fig_reference_flaw (panel b).

Re-implements, from the per-image files only, the logic of code/an_gtflaw.py (load_long), an_extra.py (composite_prr) and an_robust.py (part_c):
  * all-pairs version (bicubic included) -> must reproduce results/gtflaw_composite_prr.csv (prr_cross) EXACTLY (check printed below);
  * no-bicubic version (bicubic dropped from the model set, as in robust_gtflaw.csv) -> written to results/gtflaw_composite_prr_no_bicubic.csv.
The four full-reference metrics (PSNR, SSIM, LPIPS, DISTS) are checked against results/robust_gtflaw.csv (prr_cross_no_bicubic) in the same run.
Nothing under revision/ is written.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1]))   # repository root
RES = _ROOT / "results"
OUT = _ROOT / "results"
FAMILY = {"bicubic": "interpolation", "edsr": "regression", "rrdb_psnr": "regression", "swinir_cls": "regression", "hat_l": "regression", "swin2sr_cls": "regression",
          "bsrnet": "regression", "realesrnet": "regression", "esrgan": "gan", "realesrgan": "gan", "swinir_gan": "gan", "bsrgan": "gan", "ldm_sr": "diffusion",
          "sd_x4": "diffusion", "seesr": "diffusion", "osediff": "diffusion", "resshift": "diffusion"}
MODEL_ORDER = ["bicubic", "edsr", "rrdb_psnr", "swinir_cls", "swin2sr_cls", "hat_l", "bsrnet", "realesrnet", "esrgan", "bsrgan", "realesrgan", "swinir_gan", "ldm_sr",
               "sd_x4", "resshift", "osediff", "seesr"]
FRM = ["psnr_y", "ssim_y", "ms_ssim", "lpips_alex", "dists", "topiq_fr"]
DIRECTION = {"psnr_y": 1, "ssim_y": 1, "ms_ssim": 1, "lpips_alex": -1, "dists": -1, "topiq_fr": 1}


def load_bench() -> pd.DataFrame:
    parts = []
    for f in sorted((RES / "metrics_bench").glob("*.csv")):
        if "__" not in f.stem:
            continue
        model, ds = f.stem.split("__")[0], f.stem.split("__")[-1]
        x = pd.read_csv(f, dtype={"image_id": str})
        x.insert(0, "model", model)
        x.insert(1, "dataset", ds)
        parts.append(x)
    df = pd.concat(parts, ignore_index=True)
    df["key"] = df["dataset"] + "/" + df["image_id"]
    return df


def load_long(bench: pd.DataFrame) -> pd.DataFrame:
    parts = []
    for f in sorted((RES / "gtflaw").glob("fr__*.csv")):
        _, model, flaw, ds = f.stem.split("__")
        x = pd.read_csv(f, dtype={"image_id": str})
        x["model"], x["flaw"], x["dataset"] = model, flaw, ds
        parts.append(x)
    fl = pd.concat(parts, ignore_index=True)
    models = sorted(fl.model.unique())
    clean = bench[bench.model.isin(models)][["model", "dataset", "image_id"] + FRM].copy()
    clean["flaw"] = "clean"
    long = pd.concat([clean, fl[["model", "dataset", "image_id", "flaw"] + FRM]], ignore_index=True)
    long["key"] = long["dataset"] + "/" + long["image_id"]
    n = long.groupby("key").apply(lambda g: g[["model", "flaw"]].drop_duplicates().shape[0], include_groups=False)
    ok = n[n == n.max()].index
    return long[long.key.isin(ok)].copy()


def rates(long: pd.DataFrame, names: list[str], drop_bicubic: bool) -> pd.DataFrame:
    if drop_bicubic:
        long = long[long.model != "bicubic"]
    models = [m for m in MODEL_ORDER if m in set(long.model)]
    fam = np.array([FAMILY[m] for m in models])
    iu = np.triu_indices(len(models), 1)
    cross = (fam[:, None] != fam[None, :])[iu]
    out = []
    for name in names:
        sg = DIRECTION.get(name, 1)
        piv = {f: long[long.flaw == f].pivot(index="key", columns="model", values=name).reindex(columns=models) for f in long.flaw.unique()}
        clean = piv["clean"].to_numpy() * sg
        for f, p in piv.items():
            if f == "clean":
                continue
            fl = p.reindex(piv["clean"].index).to_numpy() * sg
            dc = (clean[:, :, None] - clean[:, None, :])[:, iu[0], iu[1]]
            df_ = (fl[:, :, None] - fl[:, None, :])[:, iu[0], iu[1]]
            nt = np.abs(dc) > 1e-9
            rev = (np.sign(dc) != np.sign(df_)) & nt
            out.append(dict(score=name, flaw=f, prr_cross=float((rev & cross).sum() / max((nt & cross).sum(), 1)),
                            n_models=len(models), n_images=clean.shape[0]))
    return pd.DataFrame(out)


def main() -> int:
    bench = load_bench()
    long = load_long(bench)
    nr = bench[["model", "key", "clipiqa", "maniqa", "musiq", "niqe"]]
    long = long.merge(nr, on=["model", "key"], how="left")
    long["S0"] = ((1 - long.lpips_alex) + (1 - long.dists) + long.clipiqa + long.maniqa + long.musiq / 100.0 + np.maximum(0.0, (10.0 - long.niqe) / 10.0))
    long["N"] = (long.musiq / 100 + long.maniqa + long.clipiqa + np.maximum(0, (10 - long.niqe) / 10)) / 4
    long["F"] = 1 - (long.lpips_alex + long.dists) / 2
    names = ["S0", "N", "F", "psnr_y", "ssim_y", "lpips_alex", "dists"]
    allp = rates(long, names, drop_bicubic=False)
    nob = rates(long, names, drop_bicubic=True)
    # ---- checks against the stored CSVs
    cp = pd.read_csv(RES / "gtflaw_composite_prr.csv")
    rb = pd.read_csv(RES / "robust_gtflaw.csv")
    rb = rb[rb.kind == "flaw"].rename(columns={"metric": "score", "prr_cross_no_bicubic": "csv_nob"})
    gr = pd.read_csv(RES / "gtflaw_rank_prr.csv").rename(columns={"metric": "score", "prr_cross": "csv_all"})
    m1 = allp[allp.score.isin(["S0", "N", "F"])].merge(cp.rename(columns={"prr_cross": "csv_all"}), on=["score", "flaw"])
    m2 = nob[nob.score.isin(["psnr_y", "ssim_y", "lpips_alex", "dists"])].merge(rb[["score", "flaw", "csv_nob"]], on=["score", "flaw"])
    m3 = allp[allp.score.isin(["psnr_y", "ssim_y", "lpips_alex", "dists"])].merge(gr[["score", "flaw", "csv_all"]], on=["score", "flaw"])
    print("composite all-pairs recomputed vs results/gtflaw_composite_prr.csv: max abs diff", float((m1.prr_cross - m1.csv_all).abs().max()), "over", len(m1), "cells")
    print("FR metrics no-bicubic recomputed vs results/robust_gtflaw.csv:      max abs diff", float((m2.prr_cross - m2.csv_nob).abs().max()), "over", len(m2), "cells")
    print("FR metrics all-pairs recomputed vs results/gtflaw_rank_prr.csv:     max abs diff", float((m3.prr_cross - m3.csv_all).abs().max()), "over", len(m3), "cells")
    res = nob[nob.score.isin(["S0", "N", "F"])].rename(columns={"prr_cross": "prr_cross_no_bicubic"})
    res["prr_cross_all_pairs_recomputed"] = allp[allp.score.isin(["S0", "N", "F"])].set_index(["score", "flaw"]).loc[list(zip(res.score, res.flaw)), "prr_cross"].to_numpy()
    OUT.mkdir(exist_ok=True, parents=True)
    res.to_csv(OUT / "gtflaw_composite_prr_no_bicubic.csv", index=False)
    print(res.pivot(index="score", columns="flaw", values="prr_cross_no_bicubic").round(4).to_string())
    print(res.pivot(index="score", columns="flaw", values="prr_cross_all_pairs_recomputed").round(4).to_string())
    for sc in ("S0", "F"):
        v = res[res.score == sc]
        print(f"{sc} range over the 7 flaws: no bicubic %.1f %% to %.1f %% ; all pairs (stored CSV) %.1f %% to %.1f %%" % (
            100 * v.prr_cross_no_bicubic.min(), 100 * v.prr_cross_no_bicubic.max(), 100 * v.prr_cross_all_pairs_recomputed.min(), 100 * v.prr_cross_all_pairs_recomputed.max()))
    rb2 = nob[nob.score.isin(["psnr_y", "ssim_y", "lpips_alex", "dists"])].pivot(index="score", columns="flaw", values="prr_cross")
    print("FR metrics, no bicubic (= robust_gtflaw.csv):"); print((100 * rb2).round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
