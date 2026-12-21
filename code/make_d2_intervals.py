"""make_d2_intervals.py -- D2 statistical completion: image-bootstrap intervals for the reference-flaw reversal rates WITHOUT bicubic pairs.

CPU only.  Run:  python -B -I code/make_d2_intervals.py
Reads  results (gtflaw/fr__*.csv, metrics_bench/*.csv, metrics_seed2/*.csv, robust_gtflaw.csv, gtflaw_composite_prr.csv); nothing under revision/ is written.
Writes results/robust_gtflaw_ci.csv with columns
    metric, flaw, kind, rate, lo, hi, n_images, B, seed, pairs, source
kinds
    flaw_rate                  cross-family reversal rate, bicubic model dropped (the Table 7 population), pooled over images and model pairs
    seed_noise_floor           reversal rate between seed 1 and seed 2 of the FIVE diffusion models (ldm_sr, osediff, resshift, sd_x4, seesr) against the six
                               non-diffusion, non-bicubic models of the flaw design = 30 model pairs (the population of robust_gtflaw.csv, kind seed_noise_floor);
                               it is NOT a subset of the flaw pairs, because osediff and resshift were not run in the flaw experiment
    flaw_rate_diffusion_pairs  the flaw rate restricted to the 18 pairs (3 diffusion models of the flaw design x 6 non-diffusion models)
    seed_noise_floor_flaw_models   the floor restricted to the same 18 pairs (like-for-like partner of flaw_rate_diffusion_pairs)
    seed_noise_floor_model     the floor of each of the five diffusion models alone (6 pairs each); the model name is in the flaw column
Statistic of every row: the pooled share of flipped model-pair orderings, sum over images of flips / sum over images of non-tied comparisons.
Interval: 95 % percentile image bootstrap, B = 2000 resamples of the images with replacement, numpy default_rng(SEED); the SAME resample is used for every
row that rests on the same image set, so rates can be compared across rows.

Validation (printed; the script stops with exit code 1 if one of them fails):
    PSNR, SSIM, LPIPS, DISTS flaw rates      == results/robust_gtflaw.csv  prr_cross_no_bicubic (kind flaw)             (exact, 1e-12)
    PSNR, SSIM, LPIPS, DISTS seed floors     == results/robust_gtflaw.csv  prr_cross_no_bicubic (kind seed_noise_floor)  (exact, 1e-12)
    S0, N, F all-pairs (bicubic kept)        == results/gtflaw_composite_prr.csv prr_cross                               (exact, 1e-12)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flaw_prr_nobicubic as FB  # noqa: E402  (loaders and the model/family tables, identical to code)

RES = FB.RES
OUT = FB.OUT
B, SEED = 2000, 0
DIRECTION = {"psnr_y": 1, "ssim_y": 1, "lpips_alex": -1, "dists": -1, "S0": 1, "N": 1, "F": 1}
NAMES = ["psnr_y", "ssim_y", "lpips_alex", "dists", "S0", "N", "F"]
FLAWS = ["blur0.6", "blur1.5", "jpeg30", "jpeg70", "mix", "noise4", "noise8"]


def add_scores(df: pd.DataFrame) -> pd.DataFrame:
    df["S0"] = ((1 - df.lpips_alex) + (1 - df.dists) + df.clipiqa + df.maniqa + df.musiq / 100.0 + np.maximum(0.0, (10.0 - df.niqe) / 10.0))
    df["N"] = (df.musiq / 100 + df.maniqa + df.clipiqa + np.maximum(0, (10 - df.niqe) / 10)) / 4
    df["F"] = 1 - (df.lpips_alex + df.dists) / 2
    return df


def boot(rev_i: np.ndarray, nt_i: np.ndarray, idx: np.ndarray) -> tuple[float, float, float]:
    rate = rev_i.sum() / max(nt_i.sum(), 1)
    r, t = rev_i[idx].sum(1), nt_i[idx].sum(1)
    br = r / np.maximum(t, 1)
    return float(rate), float(np.percentile(br, 2.5)), float(np.percentile(br, 97.5))


def flaw_counts(long: pd.DataFrame, name: str, flaw: str, models: list[str], pair_mask_fn):
    """per-image flip counts and non-tie counts of the model pairs selected by pair_mask_fn(models) (boolean over np.triu_indices(len(models), 1))."""
    iu = np.triu_indices(len(models), 1)
    sel = pair_mask_fn(models)
    sg = DIRECTION[name]
    piv_c = long[long.flaw == "clean"].pivot(index="key", columns="model", values=name).reindex(columns=models)
    piv_f = long[long.flaw == flaw].pivot(index="key", columns="model", values=name).reindex(index=piv_c.index, columns=models)
    c, f = piv_c.to_numpy() * sg, piv_f.to_numpy() * sg
    dc = (c[:, :, None] - c[:, None, :])[:, iu[0], iu[1]]
    df_ = (f[:, :, None] - f[:, None, :])[:, iu[0], iu[1]]
    nt = np.abs(dc) > 1e-9
    rev = (np.sign(dc) != np.sign(df_)) & nt
    return (rev & sel).sum(1).astype(float), (nt & sel).sum(1).astype(float), list(piv_c.index), int(sel.sum())


def main() -> int:
    bench = add_scores(FB.load_bench())
    long = FB.load_long(bench)
    nr = bench[["model", "key", "clipiqa", "maniqa", "musiq", "niqe"]]
    long = add_scores(long.merge(nr, on=["model", "key"], how="left"))
    long_nb = long[long.model != "bicubic"]
    models = [m for m in FB.MODEL_ORDER if m in set(long_nb.model)]
    fam = np.array([FB.FAMILY[m] for m in models])
    iu = np.triu_indices(len(models), 1)
    cross_all = (fam[:, None] != fam[None, :])[iu]
    keys = sorted(long_nb.key.unique())
    n = len(keys)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, n, (B, n))                      # one resample shared by every flaw-rate row
    diff = [m for m in models if FB.FAMILY[m] == "diffusion"]                    # diffusion models of the flaw design (3)
    diff5 = ["ldm_sr", "osediff", "resshift", "sd_x4", "seesr"]                   # diffusion models of the seed-noise floor (an_robust.part_c)
    others = [m for m in models if FB.FAMILY[m] != "diffusion"]
    n_cross = int(cross_all.sum())
    pairs_cross = (f"cross-family model pairs (regression-GAN, regression-diffusion, GAN-diffusion) among the {len(models)} non-bicubic models: {n_cross} of "
                   f"{len(models) * (len(models) - 1) // 2} pairs; pooled over {n} images; (image, pair) comparisons with a tied clean score excluded; bicubic model dropped")
    # floor pair set as a mask over the triu pairs of the flaw design
    isdiff = np.array([m in diff for m in models])
    floor_mask = (isdiff[:, None] != isdiff[None, :])[iu]                    # diffusion vs non-diffusion (all cross-family by construction)
    assert (floor_mask & ~cross_all).sum() == 0
    pairs_floor_sub = (f"the {int(floor_mask.sum())} pairs diffusion model vs non-diffusion model of the flaw design ({len(diff)} diffusion ({', '.join(diff)}) x {len(others)} regression/GAN "
                       f"models ({', '.join(others)}), bicubic dropped); pooled over {n} images; tied clean scores excluded")
    rows = []
    # ------------------------------------------------------------------ (i) flaw rates, all cross-family pairs, no bicubic
    for name in NAMES:
        for flaw in FLAWS:
            r_i, t_i, kk, _ = flaw_counts(long_nb, name, flaw, models, lambda ms: cross_all)
            assert kk == keys
            rate, lo, hi = boot(r_i, t_i, idx)
            rows.append(dict(metric=name, flaw=flaw, kind="flaw_rate", rate=rate, lo=lo, hi=hi, n_images=n, B=B, seed=SEED, pairs=pairs_cross,
                             source="results/gtflaw/fr__*.csv + metrics_bench/*.csv (image bootstrap in make_d2_intervals.py)"))
            r_i, t_i, kk, _ = flaw_counts(long_nb, name, flaw, models, lambda ms: floor_mask)
            rate, lo, hi = boot(r_i, t_i, idx)
            rows.append(dict(metric=name, flaw=flaw, kind="flaw_rate_diffusion_pairs", rate=rate, lo=lo, hi=hi, n_images=n, B=B, seed=SEED, pairs=pairs_floor_sub,
                             source="results/gtflaw/fr__*.csv + metrics_bench/*.csv (image bootstrap in make_d2_intervals.py)"))
    # ------------------------------------------------------------------ (ii) seed noise floor
    s2 = []
    for f in sorted((RES / "metrics_seed2").glob("*__*.csv")):
        mdl, ds = f.stem.split("__")
        x = pd.read_csv(f, dtype={"image_id": str})
        x["model"] = mdl.replace("_s2", "")
        x["key"] = ds + "/" + x["image_id"]
        s2.append(x)
    s2 = add_scores(pd.concat(s2, ignore_index=True))
    b1 = bench[bench.model.isin(set(models) | set(diff5))]
    kfl = pd.Index(keys)

    def floor_counts(dlist: list[str]):
        per = {nm: (pd.Series(0.0, index=kfl), pd.Series(0.0, index=kfl)) for nm in NAMES}
        keysets = []
        for dm in dlist:
            a1 = b1[b1.model == dm].set_index("key")
            a2 = s2[s2.model == dm].set_index("key")
            kk = a1.index.intersection(a2.index)
            keysets.append(set(kk))
            for om in others:
                o = b1[b1.model == om].set_index("key").reindex(kk)
                for nm in NAMES:
                    sg = DIRECTION[nm]
                    d1 = ((a1.loc[kk, nm] - o[nm]) * sg).to_numpy()
                    d2 = ((a2.loc[kk, nm] - o[nm]) * sg).to_numpy()
                    nt = np.abs(d1) > 1e-9
                    rv = (np.sign(d1) != np.sign(d2)) & nt
                    tot, rev = per[nm]
                    tot.loc[kk] += nt.astype(float)
                    rev.loc[kk] += rv.astype(float)
        return per, set.intersection(*keysets), set.union(*keysets)

    for kind, dlist in (("seed_noise_floor", diff5), ("seed_noise_floor_flaw_models", diff)):
        per, kf, union = floor_counts(dlist)
        same_images = (kf == set(keys)) and (union == set(keys))
        print(f"{kind}: seed-2 image sets: intersection {len(kf)}, union {len(union)}, flaw-rate image set {n}; identical: {same_images}")
        assert same_images, "image sets differ: the shared resample would be wrong"
        npairs = len(dlist) * len(others)
        pairs_floor = (f"seed 1 vs seed 2 of {len(dlist)} diffusion models ({', '.join(dlist)}), each against the {len(others)} non-diffusion, non-bicubic models of the flaw design "
                       f"({', '.join(others)}) = {npairs} model pairs, clean reference; a reversal is a sign change of the score difference between the two seeds; "
                       f"pooled over {n} images; tied comparisons excluded"
                       + ("; as in robust_gtflaw.csv (includes osediff and resshift, which were not run in the flaw experiment)" if kind == "seed_noise_floor" else "; the diffusion models of the flaw experiment only (subset of the flaw pairs)"))
        for nm in NAMES:
            tot, rev = per[nm]
            rate, lo, hi = boot(rev.reindex(keys).to_numpy(), tot.reindex(keys).to_numpy(), idx)
            rows.append(dict(metric=nm, flaw="seed2_vs_seed1", kind=kind, rate=rate, lo=lo, hi=hi, n_images=n, B=B, seed=SEED, pairs=pairs_floor,
                             source="results/metrics_seed2/*.csv + metrics_bench/*.csv (image bootstrap in make_d2_intervals.py)"))
    for dm in diff5:                                       # per-model floors (kind seed_noise_floor_model; the model name is in the flaw column)
        per, kf, union = floor_counts([dm])
        for nm in NAMES:
            tot, rev = per[nm]
            rate, lo, hi = boot(rev.reindex(keys).to_numpy(), tot.reindex(keys).to_numpy(), idx)
            rows.append(dict(metric=nm, flaw=dm, kind="seed_noise_floor_model", rate=rate, lo=lo, hi=hi, n_images=n, B=B, seed=SEED,
                             pairs=f"seed 1 vs seed 2 of {dm} against the {len(others)} non-diffusion, non-bicubic models of the flaw design ({len(others)} model pairs); pooled over {n} images; tied comparisons excluded",
                             source="results/metrics_seed2/*.csv + metrics_bench/*.csv (image bootstrap in make_d2_intervals.py)"))
    res = pd.DataFrame(rows, columns=["metric", "flaw", "kind", "rate", "lo", "hi", "n_images", "B", "seed", "pairs", "source"])
    OUT.mkdir(parents=True, exist_ok=True)
    res.to_csv(OUT / "robust_gtflaw_ci.csv", index=False)

    # ------------------------------------------------------------------ validation against the stored CSVs
    ok = True
    rb = pd.read_csv(RES / "robust_gtflaw.csv")
    fl = res[res.kind == "flaw_rate"].set_index(["metric", "flaw"]).rate
    ref = rb[rb.kind == "flaw"].set_index(["metric", "flaw"]).prr_cross_no_bicubic
    d = (fl.reindex(ref.index) - ref).abs()
    print(f"[1] flaw rates PSNR/SSIM/LPIPS/DISTS vs robust_gtflaw.csv: {len(ref)} cells, max abs diff {d.max():.3e}")
    ok &= bool(d.max() < 1e-12)
    flo = res[res.kind == "seed_noise_floor"].set_index("metric").rate
    refl = rb[rb.kind == "seed_noise_floor"].set_index("metric").prr_cross_no_bicubic
    d2 = (flo.reindex(refl.index) - refl).abs()
    print(f"[2] seed floors vs robust_gtflaw.csv: {len(refl)} cells, max abs diff {d2.max():.3e}")
    ok &= bool(d2.max() < 1e-12)
    # all-pairs composites (bicubic kept) must reproduce gtflaw_composite_prr.csv before bicubic is dropped
    allp = FB.rates(long, ["S0", "N", "F"], drop_bicubic=False).set_index(["score", "flaw"]).prr_cross
    cp = pd.read_csv(RES / "gtflaw_composite_prr.csv").set_index(["score", "flaw"]).prr_cross
    d3 = (allp.reindex(cp.index) - cp).abs()
    print(f"[3] composites with bicubic kept vs gtflaw_composite_prr.csv: {len(cp)} cells, max abs diff {d3.max():.3e}")
    ok &= bool(d3.max() < 1e-12)
    # the plain point estimates of the composite rows are the point estimates of results/gtflaw_composite_prr_no_bicubic.csv
    cn = pd.read_csv(OUT / "gtflaw_composite_prr_no_bicubic.csv").set_index(["score", "flaw"]).prr_cross_no_bicubic
    d4 = (fl.reindex(cn.index.set_names(["metric", "flaw"])) - cn.set_axis(cn.index.set_names(["metric", "flaw"]))).abs()
    print(f"[4] composite no-bicubic point estimates vs results/gtflaw_composite_prr_no_bicubic.csv: max abs diff {d4.max():.3e}")
    ok &= bool(d4.max() < 1e-12)
    print("VALIDATION", "PASSED" if ok else "FAILED")
    if not ok:
        return 1

    # ------------------------------------------------------------------ report
    pd.set_option("display.width", 250)
    pct = lambda r: f"{100 * r.rate:5.1f} [{100 * r.lo:5.1f}, {100 * r.hi:5.1f}]"  # noqa: E731
    for kind in ("flaw_rate", "flaw_rate_diffusion_pairs"):
        t = res[res.kind == kind]
        print(f"\n{kind}  (% with 95 % image-bootstrap interval; B={B}, seed={SEED}, {n} images)")
        print(pd.DataFrame({fl_: {nm: pct(t[(t.metric == nm) & (t.flaw == fl_)].iloc[0]) for nm in NAMES} for fl_ in FLAWS}).to_string())
    print("\nseed_noise_floor_model (LPIPS, DISTS, PSNR-Y): " + "; ".join(f"{d}: " + ", ".join(f"{nm} {100 * res[(res.kind == 'seed_noise_floor_model') & (res.flaw == d) & (res.metric == nm)].rate.iloc[0]:.1f}" for nm in ('lpips_alex', 'dists', 'psnr_y')) for d in diff5))
    for kind in ("seed_noise_floor", "seed_noise_floor_flaw_models"):
        print(f"\n{kind}")
        for nm in NAMES:
            r = res[(res.kind == kind) & (res.metric == nm)].iloc[0]
            print(f"  {nm:11s} {pct(r)}   ({r.n_images} images)")
    for sc in ("S0", "F"):
        v = res[(res.kind == "flaw_rate") & (res.metric == sc)]
        print(f"{sc}: no-bicubic range over the 7 flaws {100 * v.rate.min():.1f} % to {100 * v.rate.max():.1f} %")
    print("\npairs (flaw_rate):", pairs_cross)
    print("pairs (seed_noise_floor):", res[res.kind == "seed_noise_floor"].pairs.iloc[0])
    print("pairs (flaw_rate_diffusion_pairs / seed_noise_floor_flaw_models):", pairs_floor_sub)
    return 0


if __name__ == "__main__":
    sys.exit(main())
