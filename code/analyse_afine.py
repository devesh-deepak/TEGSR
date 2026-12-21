"""analyse_afine.py -- A-FINE through the four diagnostics, with the analysis code and the conventions of the audit.

    SRQ_SCR=<images> SRQ_HUMAN_DIR=<images>/human python -I analyse_afine.py [--part d1,bench,d2,d3]     (CPU only; needs results/afine/*.csv of run_afine.py)

Orientation: pyiqa marks every A-FINE output 'lower is better'; all statistics below use -value (higher = better) like LPIPS, DISTS and NIQE.
Metrics: afine_all (the final adaptive score, primary), afine_fr (fidelity term), afine_nr (naturalness term of the distorted image; reference-free).
Bootstrap count B = 5,000 (revision standard); every reproduction check uses the bootstrap count and the seed of the published analysis.

d1     pooled SRCC / within-content SRCC / pairwise accuracy (an_human.evaluate, cluster bootstrap over contents) on SRIQA-Bench (1,000 SR images, test-only data for A-FINE) and on the PIPAL
       evaluated subset (3,968 images, 64 contents; PIPAL belongs to the A-FINE training mix -> leakage flag), paired bootstrap test against the best published default-weight metric (Holm over the comparisons)
bench  model means and Kendall tau with the PSNR-Y ranking of the 17 models (an_bench convention; B = 2,000 with seed 1 as published and B = 5,000)
d2     cross-family reversal rate without bicubic pairs, interval, seed-noise floor (make_d2_intervals conventions; the LPIPS rows of the same code are checked against the published CSV) and Kendall tau of
       the rankings under clean and flawed references (an_gtflaw convention, ten models)
d3     semantic sensitivity index (pooled, keep_easy, matched pairs as published), pairwise accuracy / selection CER / paired difference to random selection on the 290 test probe images
Outputs: results/afine/d1_human.csv, d1_paired.csv, bench_*.csv, d2_*.csv, d3_*.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_common import B_ALL, DATA, RESULTS, check_equal  # noqa: E402

AF = RESULTS / "afine"
NAMES = ["afine_all", "afine_fr", "afine_nr"]
FAMILY_NOTE = "A-FINE: Chen, Wu, Ma, Zhang, CVPR 2025; pyiqa 0.1.17 afine_all / afine_fr / afine_nr; lower = better, analysed as -value"


def afine_scale(x):
    """pyiqa scale_finalscore of A-FINE (yita1 = 100, yita2 = 0, yita3 = -1.9710, yita4 = -2.3734): the official 0-100 score (lower = better); a monotone function of afine_all, so
    every rank-based result (SRCC, pairwise accuracy, reversal rates, SSI, selection) is identical for the two; only means over images and rankings of model means differ."""
    return 100.0 / (1.0 + np.exp(-(np.asarray(x, float) + 1.9710) / 2.3734))


def register(S):
    for n in NAMES + ["afine_nr_ref", "afine_all_scale"]:
        S.register_direction(n, -1)


# ----------------------------------------------------------------------------------------------------------------------
def part_d1():
    import an_human as AH
    import srq_stats as S
    register(S)
    rows, paired = [], []
    for ds in ("sriqa_bench", "pipal"):
        d0 = AH.load_ds(ds)
        a = pd.read_csv(AF / f"human_{ds}.csv", dtype={"id": str})
        d0 = d0.merge(a[["id"] + NAMES], on="id", how="inner")
        print(f"[d1] {ds}: {len(d0)} rows with A-FINE, {d0.content_id.nunique()} contents", flush=True)
        pub = pd.read_csv(RESULTS / "human_alignment.csv")
        for sp in ("all", "test", "dev"):
            d = d0 if sp == "all" else d0[d0.split == sp]
            res = AH.evaluate(d, NAMES, B_ALL)
            res.insert(0, "split", sp)
            res.insert(0, "dataset", ds)
            res["leak"] = (ds == "pipal")
            p = pub[(pub.dataset == ds) & (pub.split == sp) & ~pub.metric.isin(["maniqa_pipal", "topiq_fr_pipal", "ntire25_nr"])].sort_values("srcc", ascending=False)
            for i, r in res.iterrows():
                res.loc[i, "rank_pooled_srcc_among_published"] = int((p.srcc > r.srcc).sum()) + 1
                res.loc[i, "n_published_metrics"] = len(p)
                res.loc[i, "best_published_metric"] = p.iloc[0].metric
                res.loc[i, "best_published_srcc"] = p.iloc[0].srcc
                res.loc[i, "rank_pair_acc_among_published"] = int((p.pair_acc > r.pair_acc).sum()) + 1
            rows.append(res)
            if sp == "all":
                best = p.iloc[0].metric
                if best in d0.columns:
                    tests = []
                    for n in NAMES:
                        t = S.paired_corr_diff(d0, n, best, target="mos", group="content_id", kind="srcc", n_boot=B_ALL)
                        t["dataset"] = ds
                        tests.append(t)
                    tt = pd.DataFrame(tests)
                    tt["p_holm"] = S.holm(tt["p"])
                    paired.append(tt)
    pd.concat(rows, ignore_index=True).to_csv(AF / "d1_human.csv", index=False)
    if paired:
        pd.concat(paired, ignore_index=True).to_csv(AF / "d1_paired_vs_best_published.csv", index=False)
    r = pd.concat(rows)
    print(r[r.split == "all"][["dataset", "metric", "n", "srcc", "srcc_lo", "srcc_hi", "within_srcc", "pair_acc", "pair_lo", "pair_hi", "rank_pooled_srcc_among_published"]].round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------------------------------------
def part_bench():
    from an_common import FAMILY, MODEL_ORDER
    import srq_stats as S
    register(S)
    bm = pd.read_csv(RESULTS / "bench_master.csv", dtype={"image_id": str})
    a = pd.read_csv(AF / "bench.csv", dtype={"image_id": str})
    d = bm.merge(a[["model", "dataset", "image_id"] + NAMES + ["afine_nr_ref"]], on=["model", "dataset", "image_id"], how="inner")
    assert len(d) == len(bm), (len(d), len(bm))
    d["afine_all_scale"] = afine_scale(d["afine_all"])
    NM = ["afine_all_scale"] + NAMES
    models = [m for m in MODEL_ORDER if m in set(d.model)]
    # model means (image bootstrap CI, as boot_model_means)
    piv = {m: d.pivot(index="key", columns="model", values=m).reindex(columns=models) for m in NM + ["psnr_y", "lpips_alex", "dists", "musiq", "niqe", "ntire25_img"]}
    keys = piv["psnr_y"].index
    means = []
    rng0 = np.random.default_rng(0)
    idx0 = rng0.integers(0, len(keys), (B_ALL, len(keys)))
    for n in NM:
        X = piv[n].to_numpy()
        bs = X[idx0].mean(axis=1)
        for j, m in enumerate(models):
            means.append(dict(metric=n, model=m, family=FAMILY[m], mean_raw=float(X[:, j].mean()), lo=float(np.percentile(bs[:, j], 2.5)), hi=float(np.percentile(bs[:, j], 97.5)), n_images=len(keys)))
    M = pd.DataFrame(means)
    M["rank_oriented"] = M.groupby("metric").mean_raw.rank(ascending=True, method="average")          # 1 = best (lower raw = better)
    M.to_csv(AF / "bench_model_means.csv", index=False)
    # tau vs PSNR ranking, published convention: image bootstrap, seed 1
    pub = pd.read_csv(RESULTS / "bench_h1_tau_vs_psnr.csv").set_index("metric")
    out = []
    for N_BOOT, seed, tag in ((2000, 1, "B2000_seed1_published_convention"), (B_ALL, 1, "B5000")):
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(keys), (N_BOOT, len(keys)))
        base_b = piv["psnr_y"].to_numpy()[idx].mean(axis=1)
        base = piv["psnr_y"].to_numpy().mean(0)
        # validation: LPIPS row reproduces the published row at B = 2000 / seed 1
        for n in NM + ["lpips_alex"]:
            sg = S.DIRECTION[n]
            X = piv[n].to_numpy()
            xb = X[idx].mean(axis=1) * sg
            pt = stats.kendalltau(base, X.mean(0) * sg).statistic
            bs = np.array([stats.kendalltau(base_b[i], xb[i]).statistic for i in range(N_BOOT)])
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            if n == "lpips_alex" and N_BOOT == 2000:
                check_equal("bench: tau(PSNR, LPIPS) and interval vs published bench_h1_tau_vs_psnr.csv", [pt, lo, hi], pub.loc["lpips_alex", ["tau_vs_psnr", "lo", "hi"]].to_numpy(float))
            else:
                out.append(dict(metric=n, boot=tag, tau_vs_psnr=float(pt), lo=float(lo), hi=float(hi), h1_neg=bool(hi < 0)))
    pd.DataFrame(out).to_csv(AF / "bench_tau_vs_psnr.csv", index=False)
    # tau with the rankings of other metrics (model means, point estimates)
    wide = pd.read_csv(RESULTS / "bench_model_means.csv").set_index("model").reindex(models)
    rows = []
    for n in NM:
        ra = -M[M.metric == n].set_index("model").mean_raw.reindex(models)
        for m in ["psnr_y", "ssim_y", "lpips_alex", "dists", "niqe", "musiq", "maniqa", "clipiqa", "clipiqa_plus", "topiq_fr", "topiq_nr", "liqe", "arniqa", "qualiclip", "dino_sim_hr", "ntire25_img"]:
            sg = S.DIRECTION.get(m, 1)
            rows.append(dict(afine=n, other=m, tau=float(stats.kendalltau(ra, wide[m] * sg).statistic)))
    pd.DataFrame(rows).to_csv(AF / "bench_tau_with_other_metrics.csv", index=False)
    fam = d.groupby(["family", "key"])[NM].mean().groupby("family").mean()
    fam.to_csv(AF / "bench_family_means.csv")
    print(pd.DataFrame(out).round(3).to_string(index=False))
    print(M[M.metric == "afine_all_scale"].sort_values("rank_oriented")[["model", "family", "mean_raw", "rank_oriented"]].round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------------------------------------
def part_d2():
    import make_d2_intervals as MD
    import flaw_prr_nobicubic as FB
    MD.DIRECTION.update(afine_all=-1, afine_fr=-1)
    bm = pd.read_csv(RESULTS / "bench_master.csv", dtype={"image_id": str})
    bench = FB.load_bench()
    long_pub = FB.load_long(bench)                                           # published inputs (lpips etc.), used for the validation of the code path
    # --- A-FINE long table: clean (bench) + flawed (gtflaw)
    ab = pd.read_csv(AF / "bench.csv", dtype={"image_id": str})
    ag = pd.read_csv(AF / "gtflaw.csv", dtype={"image_id": str})
    models10 = sorted(ag.model.unique())
    clean = ab[ab.model.isin(models10)][["model", "dataset", "image_id"] + NAMES].assign(flaw="clean")
    long = pd.concat([clean, ag[["model", "dataset", "image_id", "flaw"] + NAMES]], ignore_index=True)
    long["key"] = long.dataset + "/" + long.image_id
    n = long.groupby("key").apply(lambda g: g[["model", "flaw"]].drop_duplicates().shape[0], include_groups=False)
    long = long[long.key.isin(n[n == n.max()].index)].copy()
    long_nb = long[long.model != "bicubic"]
    models = [m for m in FB.MODEL_ORDER if m in set(long_nb.model)]
    fam = np.array([FB.FAMILY[m] for m in models])
    iu = np.triu_indices(len(models), 1)
    cross = (fam[:, None] != fam[None, :])[iu]
    keys = sorted(long_nb.key.unique())
    assert len(keys) == 139, len(keys)
    diff = [m for m in models if FB.FAMILY[m] == "diffusion"]
    others = [m for m in models if FB.FAMILY[m] != "diffusion"]
    isdiff = np.array([m in diff for m in models])
    fmask = (isdiff[:, None] != isdiff[None, :])[iu]
    FLAWS = ["blur0.6", "blur1.5", "jpeg30", "jpeg70", "mix", "noise4", "noise8"]
    # --- validation of the code path with LPIPS (B = 2000, seed 0, as published)
    pubci = pd.read_csv(RESULTS / "robust_gtflaw_ci.csv").set_index(["metric", "flaw", "kind"])
    lp = long_pub[long_pub.model != "bicubic"]
    idx_pub = np.random.default_rng(0).integers(0, len(keys), (2000, len(keys)))
    chk = []
    for fl in FLAWS:
        r_i, t_i, _, _ = MD.flaw_counts(lp, "lpips_alex", fl, models, lambda ms: cross)
        rate, lo, hi = MD.boot(r_i, t_i, idx_pub)
        chk.append([rate, lo, hi] + list(pubci.loc[("lpips_alex", fl, "flaw_rate"), ["rate", "lo", "hi"]]))
    chk = np.array(chk)
    check_equal("D2 code path: LPIPS flaw rates and intervals (B=2000, seed 0) vs published robust_gtflaw_ci.csv", chk[:, :3], chk[:, 3:])
    idx = np.random.default_rng(0).integers(0, len(keys), (B_ALL, len(keys)))
    rows = []
    for name in ("afine_all", "afine_fr"):
        for fl in FLAWS:
            for kind_, mask in (("flaw_rate", cross), ("flaw_rate_diffusion_pairs", fmask)):
                r_i, t_i, _, npairs = MD.flaw_counts(long_nb, name, fl, models, lambda ms, m_=mask: m_)
                rate, lo, hi = MD.boot(r_i, t_i, idx)
                rows.append(dict(metric=name, flaw=fl, kind=kind_, rate=rate, lo=lo, hi=hi, n_images=139, B=B_ALL, seed=0, n_model_pairs=npairs))
    rows.append(dict(metric="afine_nr", flaw="all", kind="flaw_rate", rate=0.0, lo=0.0, hi=0.0, n_images=139, B=B_ALL, seed=0, n_model_pairs=int(cross.sum())))
    # --- seed noise floor from the clean bench (seed 1) and the seed-2 outputs
    s2 = pd.read_csv(AF / "seed2.csv", dtype={"image_id": str})
    s2["key"] = s2.dataset + "/" + s2.image_id
    b1 = ab.assign(key=ab.dataset + "/" + ab.image_id)
    diff5 = ["ldm_sr", "osediff", "resshift", "sd_x4", "seesr"]

    def floor(dlist, name):
        tot = pd.Series(0.0, index=pd.Index(keys))
        rev = pd.Series(0.0, index=pd.Index(keys))
        sg = -1
        for dm in dlist:
            a1 = b1[b1.model == dm].set_index("key")[name]
            a2 = s2[s2.model == dm].set_index("key")[name]
            kk = a1.index.intersection(a2.index)
            for om in others:
                o = b1[b1.model == om].set_index("key")[name].reindex(kk)
                d1 = ((a1.loc[kk] - o) * sg).to_numpy()
                d2 = ((a2.loc[kk] - o) * sg).to_numpy()
                nt = np.abs(d1) > 1e-9
                tot.loc[kk] += nt.astype(float)
                rev.loc[kk] += ((np.sign(d1) != np.sign(d2)) & nt).astype(float)
        return MD.boot(rev.reindex(keys).to_numpy(), tot.reindex(keys).to_numpy(), idx)

    # validation: the same function on LPIPS reproduces the stored floors
    b1_pub = bench.assign(key=bench.dataset + "/" + bench.image_id)
    s2p = pd.concat([pd.read_csv(f, dtype={"image_id": str}).assign(model=f.stem.split("__")[0].replace("_s2", ""), key=f.stem.split("__")[1] + "/" + pd.read_csv(f, dtype={"image_id": str}).image_id)
                     for f in sorted((RESULTS / "metrics_seed2").glob("*__*.csv"))], ignore_index=True)
    tot = pd.Series(0.0, index=pd.Index(keys)); rev = tot.copy()
    for dm in diff5:
        a1 = b1_pub[b1_pub.model == dm].set_index("key")["lpips_alex"]
        a2 = s2p[s2p.model == dm].set_index("key")["lpips_alex"]
        kk = a1.index.intersection(a2.index)
        for om in others:
            o = b1_pub[b1_pub.model == om].set_index("key")["lpips_alex"].reindex(kk)
            d1, d2 = ((a1.loc[kk] - o) * -1).to_numpy(), ((a2.loc[kk] - o) * -1).to_numpy()
            nt = np.abs(d1) > 1e-9
            tot.loc[kk] += nt.astype(float); rev.loc[kk] += ((np.sign(d1) != np.sign(d2)) & nt).astype(float)
    r0 = MD.boot(rev.reindex(keys).to_numpy(), tot.reindex(keys).to_numpy(), idx_pub)
    check_equal("D2 floor code path: LPIPS seed-noise floor (B=2000) vs published", list(r0), list(pubci.loc[("lpips_alex", "seed2_vs_seed1", "seed_noise_floor"), ["rate", "lo", "hi"]]))
    for name in ("afine_all", "afine_fr"):
        for kind_, dl in (("seed_noise_floor", diff5), ("seed_noise_floor_flaw_models", diff)):
            rate, lo, hi = floor(dl, name)
            rows.append(dict(metric=name, flaw="seed2_vs_seed1", kind=kind_, rate=rate, lo=lo, hi=hi, n_images=139, B=B_ALL, seed=0, n_model_pairs=len(dl) * len(others)))
    R = pd.DataFrame(rows)
    fl_f = R[R.kind == "seed_noise_floor_flaw_models"].set_index("metric")
    R["floor_hi_like_for_like"] = R.metric.map(fl_f.hi)
    R["clearly_above_floor"] = np.where(R.kind == "flaw_rate_diffusion_pairs", R.lo > R.floor_hi_like_for_like, np.nan)
    R.to_csv(AF / "d2_reversal_rates.csv", index=False)
    # --- Kendall tau of the model-mean rankings under the clean and the flawed reference (an_gtflaw convention, ten models incl. bicubic)
    models10_ord = [m for m in FB.MODEL_ORDER if m in set(long.model)]
    keys_all = sorted(long.key.unique())
    rng = np.random.default_rng(0)
    idxt = rng.integers(0, len(keys_all), (B_ALL, len(keys_all)))
    long["afine_all_scale"] = afine_scale(long["afine_all"])
    trow = []
    for name in ("afine_all_scale", "afine_all", "afine_fr"):
        clean_m = long[long.flaw == "clean"].pivot(index="key", columns="model", values=name).reindex(index=keys_all, columns=models10_ord).to_numpy() * -1
        for fl in FLAWS:
            fm = long[long.flaw == fl].pivot(index="key", columns="model", values=name).reindex(index=keys_all, columns=models10_ord).to_numpy() * -1
            pt = stats.kendalltau(clean_m.mean(0), fm.mean(0)).statistic
            bs = np.array([stats.kendalltau(clean_m[i].mean(0), fm[i].mean(0)).statistic for i in idxt])
            trow.append(dict(metric=name, flaw=fl, tau_models=float(pt), tau_lo=float(np.nanpercentile(bs, 2.5)), tau_hi=float(np.nanpercentile(bs, 97.5)), n_models=len(models10_ord), n_images=len(keys_all), B=B_ALL))
    pd.DataFrame(trow).to_csv(AF / "d2_rank_stability_tau.csv", index=False)
    print(R[R.kind.isin(["flaw_rate", "seed_noise_floor", "seed_noise_floor_flaw_models"])].round(4).to_string(index=False))
    print(pd.DataFrame(trow).round(3).to_string(index=False))


# ----------------------------------------------------------------------------------------------------------------------
def part_d3():
    import robust_probe as RP
    from robust_c1_bootstrap import _halluc_inputs
    import srq_stats as S
    register(S)
    per, pairs, kind, direction = RP.load_edit_inputs()
    ed = pd.read_csv(AF / "edits.csv", dtype={"id": str})
    tx = pd.read_csv(AF / "textprobe.csv", dtype={"image_id": str})
    # per-image edit table with A-FINE (variant GT: naturalness of the clean image = afine_nr_ref of any row of the id)
    gt = ed.groupby("id").afine_nr_ref.first().reset_index().rename(columns={"afine_nr_ref": "afine_nr"})
    gt["variant"] = "GT"
    for n in ("afine_all", "afine_fr"):
        gt[n] = np.nan
    per_af = pd.concat([ed[["id", "variant"] + NAMES], gt[["id", "variant"] + NAMES]], ignore_index=True)
    direction = dict(direction, afine_all="down", afine_fr="down", afine_nr="down")
    ke = pairs[pairs.keep_easy]
    rows = []
    for name in ("afine_all", "afine_fr", "afine_nr"):
        s, lo, hi, n, ncmp = RP.ssi_pooled(per_af, ke, name, direction, RP.TOL_PUBLISHED, RP.BENIGN_ALL, B_ALL)
        rows.append(dict(metric=name, kind="FR" if name != "afine_nr" else "NR", variant="pooled", n_images=n, n_comparisons=ncmp, SSI=s, SSI_lo=lo, SSI_hi=hi))
        for v in RP.BENIGN_ALL:
            s, lo, hi, n, ncmp = RP.ssi_pooled(per_af, ke, name, direction, RP.TOL_PUBLISHED, [v], B_ALL)
            rows.append(dict(metric=name, kind="FR" if name != "afine_nr" else "NR", variant=v, n_images=n, n_comparisons=ncmp, SSI=s, SSI_lo=lo, SSI_hi=hi))
    # naturalness term: edit versus the clean GT (is the edit visible to a reference-free score at all?)
    P = per_af.set_index(["id", "variant"])["afine_nr"]
    w = np.array([float(-P.loc[(i, "sem")] < -P.loc[(i, "GT")] - 1e-12) for i in ke.id])
    idx = np.random.default_rng(0).integers(0, len(w), (B_ALL, len(w)))
    bm = w[idx].mean(axis=1)
    rows.append(dict(metric="afine_nr", kind="NR", variant="GT", n_images=len(w), n_comparisons=len(w), SSI=float(w.mean()), SSI_lo=float(np.percentile(bm, 2.5)), SSI_hi=float(np.percentile(bm, 97.5))))
    ssi = pd.DataFrame(rows)
    ssi["excludes_0.5"] = (ssi.SSI_lo > 0.5) | (ssi.SSI_hi < 0.5)
    ssi.to_csv(AF / "d3_ssi.csv", index=False)
    # published SSI of the other metrics for context (pooled, keep_easy)
    pub = pd.read_csv(RESULTS / "textprobe_edit_metric_response.csv")
    pub = pub[(pub.subset == "keep_easy") & (pub.variant == "pooled")][["metric", "kind", "n", "SSI", "SSI_lo", "SSI_hi"]]
    # selection / pairwise accuracy on the probe images, an_halluc conventions (readable ground truth, 17 candidates)
    AL, S2, FAMILY, models, d, mets = _halluc_inputs()
    d = d.merge(tx.rename(columns={"image_id": "id"})[["model", "id"] + NAMES], on=["model", "id"], how="left")
    assert d[NAMES].notna().all().all(), "A-FINE missing for some probe outputs"
    allm = mets + NAMES
    pubh = pd.read_csv(RESULTS / "halluc_metric_detection.csv")
    out, outd = [], []
    pools = {"all17": models, "matched10": [m for m in models if m in ["bicubic", "edsr", "rrdb_psnr", "swinir_cls", "swin2sr_cls", "hat_l", "esrgan", "ldm_sr", "sd_x4", "resshift"]],
             "matched_gen4": [m for m in models if m in ["esrgan", "ldm_sr", "sd_x4", "resshift"]]}
    for sp in ("test", "all"):
        ds = d if sp == "all" else d[d.split == sp]
        ids = sorted(ds.id.unique())
        for pname, pm in pools.items():
            C = ds.pivot(index="id", columns="model", values="cer").reindex(index=ids, columns=pm).to_numpy(float)
            Mx = {m: ds.pivot(index="id", columns="model", values=m).reindex(index=ids, columns=pm).to_numpy(float) * S2.DIRECTION[m] for m in allm}
            AL.N_BOOT = B_ALL
            res = AL.analyse(Mx, C, np.array([FAMILY[m] for m in pm]), sp, np.random.default_rng(0)).set_index("metric")
            for m in allm:
                r = RP.select_with_random(Mx[m], C, B_ALL)
                out.append(dict(split=sp, pool=pname, metric=m, n_images=len(ids), **r, rho_within=res.loc[m, "rho_within"], rho_lo=res.loc[m, "rho_lo"], rho_hi=res.loc[m, "rho_hi"],
                                pair_acc=res.loc[m, "pair_acc"], pair_lo=res.loc[m, "pair_lo"], pair_hi=res.loc[m, "pair_hi"], n_pairs=int(res.loc[m, "n_pairs"]),
                                sel_cer_gen=res.loc[m, "sel_cer_gen"], selg_lo=res.loc[m, "selg_lo"], selg_hi=res.loc[m, "selg_hi"]))
    O = pd.DataFrame(out)
    # reproduction check of existing metrics (point estimates, all17, B-independent)
    a = O[O.pool == "all17"].set_index(["split", "metric"])
    ph = pubh.set_index(["split", "metric"])
    cm = [i for i in ph.index if i in a.index and i[1] not in ("ORACLE", "RANDOM") and i[0] in ("test", "all")]
    check_equal("D3 selection: point estimates of the existing metrics vs published halluc_metric_detection.csv", a.loc[cm, ["sel_cer", "pair_acc", "rho_within"]], ph.loc[cm, ["sel_cer", "pair_acc", "rho_within"]])
    O["diff_excludes_0"] = (O.diff_lo > 0) | (O.diff_hi < 0)
    O.to_csv(AF / "d3_selection.csv", index=False)
    print(ssi.round(3).to_string(index=False))
    show = O[(O.split == "test") & (O.pool == "all17") & O.metric.isin(NAMES + ["lpips_alex", "dists", "psnr_y", "niqe", "ntire25_img", "judge_p_same", "dino_dense_hr"])]
    print(show[["metric", "rho_within", "pair_acc", "sel_cer", "sel_cer_gen", "random_cer", "diff_vs_random", "diff_lo", "diff_hi"]].round(4).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="d1,bench,d2,d3")
    a = ap.parse_args()
    for p in a.part.split(","):
        {"d1": part_d1, "bench": part_bench, "d2": part_d2, "d3": part_d3}[p]()


if __name__ == "__main__":
    main()
