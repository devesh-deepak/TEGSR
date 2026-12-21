"""robust_c1_bootstrap.py -- C1: do the 95 % intervals and the decisions of the audit change when the bootstrap count is raised to B = 5,000 everywhere?

    python -I robust_c1_bootstrap.py [--part d1,d3,d2]

d1  D1 intervals (pooled SRCC, within-content SRCC, pairwise accuracy) of every metric on the four human datasets, split 'all', an_human.evaluate with B = 5,000
    against the published B = 1,000 (results/human_alignment.csv).  Point estimates must be identical (stop otherwise).
d3  D3 selection / pairwise-accuracy / within-image Spearman intervals (an_halluc.analyse) with B = 5,000 against the published B = 2,000
    (results/halluc_metric_detection.csv); the semantic sensitivity index (textprobe_edit_analysis.analyse) was published with B = 5,000 and seed 20261210:
    it is recomputed and must reproduce results/textprobe_edit_metric_response.csv exactly.
d2  D2 reversal-rate and noise-floor intervals (make_d2_intervals.py) with B = 5,000 against the published B = 2,000 (results/robust_gtflaw_ci.csv).
Decisions: D1 'SRCC interval excludes 0' and 'pairwise-accuracy interval excludes 0.5'; D3 'within-image rho interval excludes 0', 'pair-accuracy interval excludes 0.5',
'selection CER interval below the random selection'; D2 'flaw-rate interval above the upper bound of the noise-floor interval' (floor of the same kind).
Outputs: results/robustness/c1_d1_B5000.csv, c1_d3_selection_B5000.csv, c1_d3_ssi_B5000_check.csv, c1_d2_B5000.csv, c1_summary.csv
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_common import B_ALL, DATASETS, NOT_DEFAULT, OUT, RESULTS, check_equal, published_human, DATA  # noqa: F401


def _d1(ds: str) -> pd.DataFrame:
    import an_human as AH
    d0 = AH.load_ds(ds)
    metrics = [m for m in AH.FR + AH.NR + AH.SEM + AH.VLM + ["ntire25_img", "ntire25_nr", "maniqa_pipal", "topiq_fr_pipal"] if m in d0.columns and d0[m].notna().sum() > 40]
    new = AH.evaluate(d0, metrics, B_ALL).set_index("metric")
    pub = published_human(ds, "all")
    both = new.index.intersection(pub.index)
    for c in ("srcc", "within_srcc", "pair_acc", "n"):
        check_equal(f"D1 {ds} point estimate {c}", new.loc[both, c], pub.loc[both, c])
    rows = []
    for m in both:
        r = dict(dataset=ds, metric=m, n=int(new.loc[m, "n"]), srcc=new.loc[m, "srcc"], within_srcc=new.loc[m, "within_srcc"], pair_acc=new.loc[m, "pair_acc"])
        for c in ("srcc_lo", "srcc_hi", "within_lo", "within_hi", "pair_lo", "pair_hi"):
            r[c + "_pub"], r[c + "_B5000"] = pub.loc[m, c], new.loc[m, c]
            r[c + "_delta"] = new.loc[m, c] - pub.loc[m, c]
        r["srcc_excl0_pub"] = bool(pub.loc[m, "srcc_lo"] > 0 or pub.loc[m, "srcc_hi"] < 0)
        r["srcc_excl0_B5000"] = bool(new.loc[m, "srcc_lo"] > 0 or new.loc[m, "srcc_hi"] < 0)
        r["within_excl0_pub"] = bool(pub.loc[m, "within_lo"] > 0 or pub.loc[m, "within_hi"] < 0)
        r["within_excl0_B5000"] = bool(new.loc[m, "within_lo"] > 0 or new.loc[m, "within_hi"] < 0)
        r["pair_excl05_pub"] = bool(pub.loc[m, "pair_lo"] > 0.5 or pub.loc[m, "pair_hi"] < 0.5)
        r["pair_excl05_B5000"] = bool(new.loc[m, "pair_lo"] > 0.5 or new.loc[m, "pair_hi"] < 0.5)
        rows.append(r)
    return pd.DataFrame(rows)


def part_d1() -> pd.DataFrame:
    with ProcessPoolExecutor(max_workers=4) as ex:
        res = pd.concat(list(ex.map(_d1, DATASETS)), ignore_index=True)
    res.to_csv(OUT / "c1_d1_B5000.csv", index=False)
    return res


def _halluc_inputs():
    import an_halluc as AL
    from an_common import FAMILY, MODEL_ORDER
    import srq_stats as S
    ocr = AL.load_ocr(["easyocr", "rapidocr"])
    met = AL.load_metrics()
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv", dtype={"id": str})[["id", "split", "category", "text"]]
    models = [m for m in MODEL_ORDER if m in set(met.model) and m in set(ocr.model)]
    hr = ocr[ocr.model == "hr"].set_index("id")
    readable = set(hr.index[hr.exact == 1])
    d = met[met.model.isin(models)].merge(ocr[ocr.model.isin(models)][["model", "id", "cer", "exact", "twin_hit"]], on=["model", "id"], how="inner")
    d = d.merge(lab, on="id")
    d = d[d.id.isin(readable)]
    cnt = d.groupby("id").model.nunique()
    d = d[d.id.isin(cnt[cnt == len(models)].index)]
    metrics = [m for m in ["psnr_y", "ssim_y", "lpips_alex", "dists", "dino_sim_hr", "dino_dense_hr", "clip_sim_hr", "lr_cons_psnr", "niqe", "brisque", "musiq", "maniqa",
                           "clipiqa", "clipiqa_plus", "liqe", "topiq_nr", "arniqa", "qualiclip", "qalign", "judge_p_same", "ntire25_img"] if m in d.columns and d[m].notna().all()]
    for m in metrics:
        S.register_direction(m, S.DIRECTION.get(m, 1))
    return AL, S, FAMILY, models, d, metrics


def run_halluc(n_boot: int) -> pd.DataFrame:
    AL, S, FAMILY, models, d, metrics = _halluc_inputs()
    AL.N_BOOT = n_boot
    rng = np.random.default_rng(0)
    out = []
    for sp in ("test", "dev", "all"):
        ds = d if sp == "all" else d[d.split == sp]
        ids = sorted(ds.id.unique())
        if len(ids) < 20:
            continue
        C = ds.pivot(index="id", columns="model", values="cer").reindex(index=ids, columns=models).to_numpy(float)
        Mx = {m: ds.pivot(index="id", columns="model", values=m).reindex(index=ids, columns=models).to_numpy(float) * S.DIRECTION[m] for m in metrics}
        out.append(AL.analyse(Mx, C, np.array([FAMILY[m] for m in models]), sp, rng))
    return pd.concat(out, ignore_index=True)


def part_d3() -> pd.DataFrame:
    pub = pd.read_csv(RESULTS / "halluc_metric_detection.csv")
    chk = run_halluc(2000)
    cols = ["rho_within", "rho_lo", "rho_hi", "pair_acc", "pair_lo", "pair_hi", "sel_cer", "sel_lo", "sel_hi", "sel_cer_gen", "selg_lo", "selg_hi"]
    a, b = chk.set_index(["split", "metric"]), pub.set_index(["split", "metric"])
    check_equal("D3 selection table (B=2000) vs published halluc_metric_detection.csv", a.loc[b.index, cols].to_numpy(float), b[cols].to_numpy(float))
    new = run_halluc(B_ALL)
    n = new.set_index(["split", "metric"])
    rows = []
    for (sp, m), r in n.iterrows():
        o = b.loc[(sp, m)]
        rec = dict(split=sp, metric=m)
        for c in cols:
            rec[c + "_pub"], rec[c + "_B5000"], rec[c + "_delta"] = o[c], r[c], r[c] - o[c]
        if m not in ("ORACLE", "RANDOM"):
            rnd_p, rnd_n = b.loc[(sp, "RANDOM"), "sel_cer"], n.loc[(sp, "RANDOM"), "sel_cer"]
            rec["rho_excl0_pub"] = bool(o.rho_lo > 0 or o.rho_hi < 0)
            rec["rho_excl0_B5000"] = bool(r.rho_lo > 0 or r.rho_hi < 0)
            rec["pair_excl05_pub"] = bool(o.pair_lo > 0.5 or o.pair_hi < 0.5)
            rec["pair_excl05_B5000"] = bool(r.pair_lo > 0.5 or r.pair_hi < 0.5)
            rec["sel_below_random_pub"] = bool(o.sel_hi < rnd_p)
            rec["sel_below_random_B5000"] = bool(r.sel_hi < rnd_n)
        rows.append(rec)
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "c1_d3_selection_B5000.csv", index=False)
    # semantic sensitivity index: published with B = 5,000 already; recompute and require exact reproduction
    import textprobe_edit_analysis as T
    import srq_metrics as M
    per = pd.read_csv(RESULTS / "textprobe_edit_metrics_per_image.csv")
    kind = dict({k: v.kind for k, v in M.REGISTRY.items()}, mse_rgb="CONTROL")
    direction = dict({k: v.direction for k, v in M.REGISTRY.items()}, mse_rgb="down")
    pairs = pd.read_csv(DATA / "textprobe_edits" / "pairs.csv", keep_default_na=False)
    ssi = T.analyse(per.drop(columns=["mse_rgb"], errors="ignore").assign(mse_rgb=per.get("mse_rgb")), pairs, kind, direction, B=5000)
    pubs = pd.read_csv(RESULTS / "textprobe_edit_metric_response.csv")
    key = ["subset", "metric", "variant"]
    A, Bp = ssi.set_index(key), pubs.set_index(key)
    common = A.index.intersection(Bp.index)
    d = check_equal("D3 SSI table (B=5000, seed 20261210) vs published textprobe_edit_metric_response.csv", A.loc[common, ["SSI", "SSI_lo", "SSI_hi"]].to_numpy(float),
                    Bp.loc[common, ["SSI", "SSI_lo", "SSI_hi"]].to_numpy(float))
    pd.DataFrame([dict(rows_compared=len(common), max_abs_diff_SSI_and_bounds=d, note="published SSI intervals already use B = 5000 (seed 20261210); the recomputation reproduces them exactly")]
                 ).to_csv(OUT / "c1_d3_ssi_B5000_check.csv", index=False)
    return res


def part_d2() -> pd.DataFrame:
    import make_d2_intervals as MD
    tmp = OUT / "_d2_B5000"
    tmp.mkdir(exist_ok=True)
    shutil.copy(RESULTS / "gtflaw_composite_prr_no_bicubic.csv", tmp / "gtflaw_composite_prr_no_bicubic.csv")
    old_out, old_b = MD.OUT, MD.B
    MD.OUT, MD.B = tmp, B_ALL
    try:
        rc = MD.main()
    finally:
        MD.OUT, MD.B = old_out, old_b
    if rc != 0:
        raise SystemExit("STOP: D2 validation inside make_d2_intervals failed")
    new = pd.read_csv(tmp / "robust_gtflaw_ci.csv")
    pub = pd.read_csv(RESULTS / "robust_gtflaw_ci.csv")
    key = ["metric", "flaw", "kind"]
    a, b = new.set_index(key), pub.set_index(key)
    check_equal("D2 point estimates (B=5000) vs published robust_gtflaw_ci.csv", a.loc[b.index, "rate"], b["rate"])
    res = b[["rate", "lo", "hi"]].join(a[["lo", "hi"]], rsuffix="_B5000").reset_index()
    res = res.rename(columns={"lo": "lo_pub", "hi": "hi_pub", "lo_B5000": "lo_B5000", "hi_B5000": "hi_B5000"})
    res["lo_delta"], res["hi_delta"] = res.lo_B5000 - res.lo_pub, res.hi_B5000 - res.hi_pub
    fl = {k: (r.hi_pub, r.hi_B5000) for k, r in res[res.kind == "seed_noise_floor_flaw_models"].set_index("metric").iterrows()}
    mask = res.kind == "flaw_rate_diffusion_pairs"
    res["above_floor_pub"] = pd.Series([bool(r.lo_pub > fl[r.metric][0]) if m_ else None for r, m_ in zip(res.itertuples(), mask)], index=res.index, dtype=object)
    res["above_floor_B5000"] = pd.Series([bool(r.lo_B5000 > fl[r.metric][1]) if m_ else None for r, m_ in zip(res.itertuples(), mask)], index=res.index, dtype=object)
    res.to_csv(OUT / "c1_d2_B5000.csv", index=False)
    shutil.rmtree(tmp)
    return res


def summarise(d1, d3, d2) -> pd.DataFrame:
    rows = []
    if d1 is not None:
        for ds, g in list(d1.groupby("dataset")) + [("ALL", d1)]:
            deltas = g[[c for c in g.columns if c.endswith("_delta")]].abs()
            flips = sum(int((g[f"{k}_pub"] != g[f"{k}_B5000"]).sum()) for k in ("srcc_excl0", "within_excl0", "pair_excl05"))
            rows.append(dict(part="D1", scope=ds, n_intervals=int(deltas.size), max_abs_bound_change=float(deltas.max().max()), mean_abs_bound_change=float(deltas.stack().mean()),
                             decisions_checked=3 * len(g), decisions_changed=flips))
    if d3 is not None:
        x = d3[~d3.metric.isin(["ORACLE", "RANDOM"])]
        deltas = x[[c for c in x.columns if c.endswith("_delta")]].abs()
        flips = sum(int((x[f"{k}_pub"] != x[f"{k}_B5000"]).sum()) for k in ("rho_excl0", "pair_excl05", "sel_below_random"))
        rows.append(dict(part="D3 selection", scope="all splits", n_intervals=int(deltas.size), max_abs_bound_change=float(deltas.max().max()),
                         mean_abs_bound_change=float(deltas.stack().mean()), decisions_checked=3 * len(x), decisions_changed=flips))
    if d2 is not None:
        x = d2[d2.kind.isin(["flaw_rate", "seed_noise_floor", "flaw_rate_diffusion_pairs", "seed_noise_floor_flaw_models"])]
        deltas = x[["lo_delta", "hi_delta"]].abs()
        y = x[x.kind == "flaw_rate_diffusion_pairs"]
        rows.append(dict(part="D2", scope="flaw rates and floors", n_intervals=int(deltas.size), max_abs_bound_change=float(deltas.max().max()),
                         mean_abs_bound_change=float(deltas.stack().mean()), decisions_checked=len(y), decisions_changed=int((y.above_floor_pub.astype(bool) != y.above_floor_B5000.astype(bool)).sum())))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "c1_summary.csv", index=False)
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", default="d1,d3,d2")
    a = ap.parse_args()
    parts = a.part.split(",")
    d1 = part_d1() if "d1" in parts else (pd.read_csv(OUT / "c1_d1_B5000.csv") if (OUT / "c1_d1_B5000.csv").exists() else None)
    d3 = part_d3() if "d3" in parts else (pd.read_csv(OUT / "c1_d3_selection_B5000.csv") if (OUT / "c1_d3_selection_B5000.csv").exists() else None)
    d2 = part_d2() if "d2" in parts else (pd.read_csv(OUT / "c1_d2_B5000.csv") if (OUT / "c1_d2_B5000.csv").exists() else None)
    s = summarise(d1, d3, d2)
    pd.set_option("display.width", 220)
    print(s.to_string(index=False))


if __name__ == "__main__":
    main()
