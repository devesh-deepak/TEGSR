"""an_robust.py -- robustness analyses requested by the scientific review (lead-owned).

 A  H1 with MODEL as the resampling unit (bootstrap over the 17 models) + leave-one-model-out range + the 9 models trained for the
    benchmark's bicubic degradation only
 B  composite fragility under Dirichlet priors alpha in {1,5,10,30} + image-bootstrap flip rate at equal weights (near-tie evidence)
 C  reference-flaw reversal rate excluding bicubic, and the sampling-noise floor (seed 1 vs seed 2 of the 5 diffusion models, clean reference)
 D  paired selection-CER differences on the text probe (test split): S0 - S4, PSNR - S4, PSNR - judge, NR metrics - random
 E  text-probe results by LR letter-height tercile (test split) and the case-sensitive / unfiltered sensitivity
Outputs: results/robust_*.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import an_composite as AC  # noqa: E402
import an_gtflaw as G  # noqa: E402
import an_halluc as AL  # noqa: E402
from an_common import FAMILY, MODEL_ORDER, RESULTS, load_bench  # noqa: E402
from srq_paths import DATA  # noqa: E402
import srq_stats as S  # noqa: E402

MATCHED = ["edsr", "rrdb_psnr", "swinir_cls", "swin2sr_cls", "hat_l", "esrgan", "ldm_sr", "sd_x4", "resshift"]   # trained for bicubic LR
NRM = ["niqe", "brisque", "musiq", "maniqa", "clipiqa", "clipiqa_plus", "topiq_nr", "liqe", "arniqa", "qualiclip"]


def part_a() -> pd.DataFrame:
    d = pd.read_csv(RESULTS / "bench_master.csv")
    models = [m for m in MODEL_ORDER if m in set(d.model)]
    mm = d.groupby("model")[["psnr_y", "ssim_y", "lpips_alex", "dists", "ntire25_img"] + NRM].mean().reindex(models)
    rng = np.random.default_rng(0)
    rows = []
    for m in ["ssim_y", "lpips_alex", "dists", "ntire25_img"] + NRM:
        sg = S.DIRECTION.get(m, 1)
        x, y = mm["psnr_y"].to_numpy(), mm[m].to_numpy() * sg
        pt = stats.kendalltau(x, y).statistic
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(models), len(models))
            if len(set(i)) > 3:
                bs.append(stats.kendalltau(x[i], y[i]).statistic)
        loo = [stats.kendalltau(np.delete(x, k), np.delete(y, k)).statistic for k in range(len(models))]
        sub = mm.loc[MATCHED]
        tm = stats.kendalltau(sub["psnr_y"], sub[m] * sg).statistic
        rows.append(dict(metric=m, tau_all=pt, model_boot_lo=np.nanpercentile(bs, 2.5), model_boot_hi=np.nanpercentile(bs, 97.5),
                         loo_min=min(loo), loo_max=max(loo), tau_matched9=tm))
    return pd.DataFrame(rows)


def part_b() -> pd.DataFrame:
    d = pd.read_csv(RESULTS / "bench_master.csv")
    models = [m for m in MODEL_ORDER if m in set(d.model)]
    t = pd.DataFrame({"model": d.model, "a": 1 - d.lpips_alex, "b": 1 - d.dists, "c": d.clipiqa, "d": d.maniqa, "e": d.musiq / 100,
                      "f": np.maximum(0, (10 - d.niqe) / 10), "key": d.key})
    cols = list("abcdef")
    mt = t.groupby("model")[cols].mean().reindex(models)
    base = mt.sum(axis=1)
    win0 = base.idxmax()
    rows = []
    rng = np.random.default_rng(0)
    for alpha in (1, 5, 10, 30):
        W = rng.dirichlet(np.full(6, alpha), 20000)
        scores = W @ mt.to_numpy().T
        rows.append(dict(analysis=f"dirichlet_alpha={alpha}", p_winner_changes=float((np.array(models)[scores.argmax(1)] != win0).mean()),
                         weight_sd_around_equal=float(W.std(0).mean())))
    # image-bootstrap flip at equal weights
    piv = {c: t.pivot(index="key", columns="model", values=c).reindex(columns=models).to_numpy() for c in cols}
    arr = sum(piv.values())                       # per-image NTIRE-style score
    n = arr.shape[0]
    flips = 0
    for _ in range(2000):
        i = rng.integers(0, n, n)
        flips += models[int(np.nanmean(arr[i], 0).argmax())] != win0
    rows.append(dict(analysis="image_bootstrap_equal_weights", p_winner_changes=flips / 2000, weight_sd_around_equal=0.0))
    s = base.sort_values(ascending=False)
    rows.append(dict(analysis=f"gap_top2 ({s.index[0]} vs {s.index[1]})", p_winner_changes=float(s.iloc[0] - s.iloc[1]), weight_sd_around_equal=np.nan))
    return pd.DataFrame(rows)


def part_c() -> pd.DataFrame:
    long = G.load_long()
    long = long[long.model != "bicubic"]
    models = [m for m in MODEL_ORDER if m in set(long.model)]
    fam = np.array([FAMILY[m] for m in models])
    iu = np.triu_indices(len(models), 1)
    cross = (fam[:, None] != fam[None, :])[iu]
    rows = []
    for metric in ["psnr_y", "ssim_y", "lpips_alex", "dists"]:
        sg = S.DIRECTION[metric]
        piv = {f: long[long.flaw == f].pivot(index="key", columns="model", values=metric).reindex(columns=models) for f in long.flaw.unique()}
        clean = piv["clean"].to_numpy() * sg
        for f, p in piv.items():
            if f == "clean":
                continue
            fl = p.reindex(piv["clean"].index).to_numpy() * sg
            dc = (clean[:, :, None] - clean[:, None, :])[:, iu[0], iu[1]]
            df_ = (fl[:, :, None] - fl[:, None, :])[:, iu[0], iu[1]]
            nt = np.abs(dc) > 1e-9
            rev = (np.sign(dc) != np.sign(df_)) & nt
            rows.append(dict(kind="flaw", metric=metric, flaw=f, prr_cross_no_bicubic=float((rev & cross).sum() / max((nt & cross).sum(), 1))))
    # noise floor: seed 1 vs seed 2 of diffusion models, clean reference, pairs (diffusion model vs non-diffusion model)
    b = load_bench()
    diff2 = [m for m in ["ldm_sr", "osediff", "resshift", "sd_x4", "seesr"]]
    s2 = []
    for f in sorted((RESULTS / "metrics_seed2").glob("*__*.csv")):
        mdl, ds = f.stem.split("__")
        x = pd.read_csv(f, dtype={"image_id": str})
        x["model"] = mdl.replace("_s2", "")
        x["key"] = ds + "/" + x["image_id"]
        s2.append(x)
    s2 = pd.concat(s2)
    others = [m for m in models if FAMILY[m] != "diffusion"]
    for metric in ["psnr_y", "ssim_y", "lpips_alex", "dists"]:
        sg = S.DIRECTION[metric]
        tot = rev = 0
        for dm in diff2:
            a1 = b[b.model == dm].set_index("key")[metric]
            a2 = s2[s2.model == dm].set_index("key")[metric]
            keys = a1.index.intersection(a2.index)
            for om in others:
                o = b[b.model == om].set_index("key")[metric].reindex(keys)
                d1 = (a1.loc[keys] - o) * sg
                d2 = (a2.loc[keys] - o) * sg
                nt = np.abs(d1.to_numpy()) > 1e-9
                tot += int(nt.sum())
                rev += int((np.sign(d1.to_numpy()) != np.sign(d2.to_numpy()))[nt].sum())
        rows.append(dict(kind="seed_noise_floor", metric=metric, flaw="seed2_vs_seed1", prr_cross_no_bicubic=rev / max(tot, 1)))
    return pd.DataFrame(rows)


def part_de() -> pd.DataFrame:
    ocr = AL.load_ocr(["easyocr", "rapidocr"])
    met = AL.load_metrics()
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv", dtype={"id": str})
    models = [m for m in MODEL_ORDER if m in set(met.model) and m in set(ocr.model)]
    hr = ocr[ocr.model == "hr"].set_index("id")
    readable = set(hr.index[hr.exact == 1])
    d = met[met.model.isin(models)].merge(ocr[ocr.model.isin(models)][["model", "id", "cer"]], on=["model", "id"]).merge(lab[["id", "split", "letter_h_lr"]], on="id")
    d = d[d.id.isin(readable)]
    cnt = d.groupby("id").model.nunique()
    d = d[d.id.isin(cnt[cnt == len(models)].index)]
    anch = pd.read_csv(RESULTS / "composite_anchors.csv", index_col=0)
    d = AC.candidates(d, {k: (r.lo, r.hi) for k, r in anch.iterrows()})
    out = []
    rng = np.random.default_rng(0)

    def sel(x, c, ids, mask=None):
        X = x.pivot(index="id", columns="model", values=c).reindex(index=ids, columns=models).to_numpy(float) * S.DIRECTION.get(c, 1)
        if mask is not None:
            X = np.where(mask[None, :], X, -np.inf)
        best = X.max(1, keepdims=True)
        tied = X >= best - 1e-12
        return tied, X

    te = d[d.split == "test"]
    ids = sorted(te.id.unique())
    C = te.pivot(index="id", columns="model", values="cer").reindex(index=ids, columns=models).to_numpy(float)
    rand = C.mean(1)
    sel_cer = {}
    for c in ["psnr_y", "clip_sim_hr", "judge_p_same", "S0_ntire", "S4_harm", "niqe", "brisque", "arniqa", "qualiclip", "musiq", "clipiqa", "clipiqa_plus", "topiq_nr", "liqe", "maniqa", "dists", "lpips_alex"]:
        if c in te.columns:
            tied, _ = sel(te, c, ids)
            sel_cer[c] = (tied * C).sum(1) / tied.sum(1)
    idx = rng.integers(0, len(ids), (4000, len(ids)))
    for c, v in sel_cer.items():
        diff = v - rand
        b = diff[idx].mean(1)
        out.append(dict(analysis="sel_cer_minus_random", metric=c, value=float(diff.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5))))
    for a, bb in (("S0_ntire", "S4_harm"), ("psnr_y", "S4_harm"), ("psnr_y", "judge_p_same"), ("clip_sim_hr", "S4_harm")):
        if a in sel_cer and bb in sel_cer:
            diff = sel_cer[a] - sel_cer[bb]
            b = diff[idx].mean(1)
            out.append(dict(analysis="sel_cer_paired_difference", metric=f"{a} - {bb}", value=float(diff.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5))))
    # terciles of LR letter height
    lh = te.drop_duplicates("id").set_index("id").loc[ids, "letter_h_lr"].to_numpy(float)
    qs = np.quantile(lh, [1 / 3, 2 / 3])
    terc = np.digitize(lh, qs)
    for t, name in enumerate(["small", "medium", "large"]):
        m_ = terc == t
        for c, v in sel_cer.items():
            if c in ("psnr_y", "judge_p_same", "S0_ntire", "niqe", "musiq", "clip_sim_hr", "S4_harm"):
                out.append(dict(analysis=f"sel_cer_by_letter_height_{name}", metric=c, value=float(v[m_].mean()), lo=np.nan, hi=np.nan, n=int(m_.sum())))
        out.append(dict(analysis=f"sel_cer_by_letter_height_{name}", metric="RANDOM", value=float(rand[m_].mean()), lo=np.nan, hi=np.nan, n=int(m_.sum())))
    return pd.DataFrame(out)


def main() -> int:
    for name, fn in (("robust_h1", part_a), ("robust_fragility_priors", part_b), ("robust_gtflaw", part_c), ("robust_halluc", part_de)):
        df = fn()
        df.to_csv(RESULTS / f"{name}.csv", index=False)
        print("\n==", name)
        print(df.round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
