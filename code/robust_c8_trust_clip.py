"""robust_c8_trust_clip.py -- C8: is the trust-gated result specific to the VLM judge?  S4 with CLIP image-image similarity as the trust term.

    python -I robust_c8_trust_clip.py

The composites of an_composite.py (S0 NTIRE-25, S1 = N, S3 arithmetic mean, S4 harmonic mean of F, N and T with T = judge p_same, S4_dino with T = dense DINOv2 similarity) are rebuilt with the
same frozen anchors (5th/95th percentile of the pooled DEV rows) and one more trust term, T_clip = CLIP image-image similarity to the reference (clip_sim_hr, scaled with its own dev anchors):
S4_clip = harmonic mean of F, N and T_clip.  Evaluation on the TEST splits of SRIQA-Bench and PIPAL (pooled SRCC, within-content SRCC, pairwise accuracy) and on the text probe (selection CER, pairwise
accuracy, within-image rho) exactly as in an_composite.main.  The published rows (S0, S1, S3, S4, S4_dino, blocks) are reproduced first at the published bootstrap counts
(human 500 for composite_human.csv, probe 2,000) and must be identical (results/composite_human.csv, composite_textprobe.csv); the reported table uses B = 5,000 and lists the published B = 500 bounds next to the new ones.
Outputs: results/robustness/c8_trust_clip_human.csv, c8_trust_clip_textprobe.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robust_common import B_ALL, DATA, OUT, RESULTS, check_equal  # noqa: E402

NEW = ["S4_clip", "T_clip_blk"]


def patch(AC, S):
    orig_raw, orig_cand = AC.raw_blocks, AC.candidates

    def raw_blocks(d):
        out = orig_raw(d)
        if "clip_sim_hr" in d.columns:
            out["Tclip_raw"] = d["clip_sim_hr"]
        return out

    def candidates(d, anch, ref_N=None):
        d = orig_cand(d, anch, ref_N)
        rb = raw_blocks(d)
        if "Tclip_raw" in rb and "Tclip_raw" in anch and "F_blk" in d:
            d["T_clip_blk"] = AC.scale(rb["Tclip_raw"], anch["Tclip_raw"])
            d["S4_clip"] = 3.0 / (1.0 / d["F_blk"] + 1.0 / d["N_blk"] + 1.0 / d["T_clip_blk"])
        return d

    AC.raw_blocks, AC.candidates = raw_blocks, candidates
    for c in NEW:
        S.register_direction(c, 1)


def load_inputs(AC, AH, AL):
    from an_common import MODEL_ORDER
    hum = {ds: AH.load_ds(ds) for ds in ("sriqa_bench", "pipal")}
    ocr = AL.load_ocr(["easyocr", "rapidocr"])
    met = AL.load_metrics()
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv", dtype={"id": str})[["id", "split", "category", "text"]]
    models = [m for m in MODEL_ORDER if m in set(met.model) and m in set(ocr.model)]
    hr_ocr = ocr[ocr.model == "hr"].set_index("id")
    readable = set(hr_ocr.index[hr_ocr.exact == 1])
    tp = met[met.model.isin(models)].merge(ocr[ocr.model.isin(models)][["model", "id", "cer", "exact"]], on=["model", "id"]).merge(lab, on="id")
    tp = tp[tp.id.isin(readable)]
    cnt = tp.groupby("id").model.nunique()
    tp = tp[tp.id.isin(cnt[cnt == len(models)].index)].reset_index(drop=True)
    return hum, tp, models


def human_rows(AC, AH, hum, anch, n_boot):
    import human_data as H
    rows = []
    for ds, d in hum.items():
        ref_n = None
        if ds == "sriqa_bench":
            g = H.load_sriqa_bench(include_gt=True)
            gm = pd.concat([pd.read_csv(f, dtype={"id": str}) for f in sorted((RESULTS / "human_metrics").glob("sriqa_bench__*.csv"))]).drop_duplicates("id")
            gm = g[g["is_gt"].astype(bool)].merge(gm, on="id", how="inner")
            gN = AC.raw_blocks(gm)["N_raw"].groupby(gm["content_id"].values).first()
            ref_N_content = (gN - anch["N_raw"][0]) / (anch["N_raw"][1] - anch["N_raw"][0])
            ref_n = d["content_id"].map(ref_N_content.clip(AC.EPS, 1.0))
            ref_n.index = d.index
        dd = AC.candidates(d, anch, ref_n)
        x = dd[dd["split"] == "test"]
        cands = [c for c in AC.CANDS + NEW + ["N_blk", "F_blk", "T_blk", "ntire25_img", "dists", "lpips_alex", "judge_p_same", "qalign", "clip_sim_hr"] if c in x.columns and x[c].notna().sum() > 40]
        res = AH.evaluate(x, cands, n_boot)
        res.insert(0, "split", "test")
        res.insert(0, "dataset", ds)
        rows.append(res)
    return pd.concat(rows, ignore_index=True)


def probe_rows(AC, AL, S, tp, models, anch, n_boot):
    from an_common import FAMILY
    tpc = AC.candidates(tp, anch, None)
    AL.N_BOOT = n_boot
    rng = np.random.default_rng(0)
    out = []
    for sp in ("test", "dev"):
        ds_ = tpc[tpc.split == sp]
        ids = sorted(ds_.id.unique())
        C = ds_.pivot(index="id", columns="model", values="cer").reindex(index=ids, columns=models).to_numpy(float)
        cl = [c for c in AC.CANDS + NEW + ["N_blk", "F_blk", "T_blk", "ntire25_img", "dists", "lpips_alex", "judge_p_same", "qalign", "dino_dense_hr", "clip_sim_hr"] if c in ds_.columns and ds_[c].notna().all()]
        for c in cl:
            S.register_direction(c, S.DIRECTION.get(c, 1))
        Mx = {c: ds_.pivot(index="id", columns="model", values=c).reindex(index=ids, columns=models).to_numpy(float) * S.DIRECTION.get(c, 1) for c in cl}
        out.append(AL.analyse(Mx, C, np.array([FAMILY[m] for m in models]), sp, rng))
    return pd.concat(out, ignore_index=True)


def main():
    import an_composite as AC
    import an_halluc as AL
    import an_human as AH
    import srq_stats as S
    patch(AC, S)
    hum, tp, models = load_inputs(AC, AH, AL)
    dev_frames = [d[d["split"] == "dev"] for d in hum.values() if (d["split"] == "dev").any()] + [tp[tp.split == "dev"]]
    anch = AC.fit_anchors(dev_frames)
    pa = pd.read_csv(RESULTS / "composite_anchors.csv", index_col=0)
    for k in pa.index:
        check_equal(f"C8 anchor {k}", [anch[k][0], anch[k][1]], pa.loc[k, ["lo", "hi"]].to_numpy(float))
    # validation at the published bootstrap counts
    h1000 = human_rows(AC, AH, hum, anch, 500)                 # composite_human.csv was written with B = 500 (found by matching the intervals)
    ph = pd.read_csv(RESULTS / "composite_human.csv")
    ph = ph[ph.split == "test"].set_index(["dataset", "metric"])
    a = h1000.set_index(["dataset", "metric"])
    common = ph.index.intersection(a.index)
    check_equal("C8 composite_human.csv (test rows, B=500) vs published", a.loc[common, ["srcc", "srcc_lo", "srcc_hi", "within_srcc", "pair_acc"]].to_numpy(float),
                ph.loc[common, ["srcc", "srcc_lo", "srcc_hi", "within_srcc", "pair_acc"]].to_numpy(float))
    p2000 = probe_rows(AC, AL, S, tp, models, anch, 2000)
    pt = pd.read_csv(RESULTS / "composite_textprobe.csv")
    pt = pt[pt.split == "test"].set_index("metric")
    b = p2000[p2000.split == "test"].set_index("metric")
    cm = [i for i in pt.index if i in b.index]
    check_equal("C8 composite_textprobe.csv (test rows, B=2000) vs published", b.loc[cm, ["rho_within", "pair_acc", "sel_cer", "sel_cer_gen", "sel_lo", "sel_hi"]].to_numpy(float),
                pt.loc[cm, ["rho_within", "pair_acc", "sel_cer", "sel_cer_gen", "sel_lo", "sel_hi"]].to_numpy(float))
    # reported tables at B = 5,000
    H = human_rows(AC, AH, hum, anch, B_ALL)
    pub_cols = ["srcc_lo", "srcc_hi", "within_lo", "within_hi", "pair_lo", "pair_hi"]
    Hp = H.set_index(["dataset", "metric"])
    for c in pub_cols:
        Hp[c + "_published_B500"] = ph[c].reindex(Hp.index)
    H = Hp.reset_index()
    H["srcc_ci_excludes_0"] = (H.srcc_lo > 0) | (H.srcc_hi < 0)
    H["pair_ci_excludes_0.5"] = (H.pair_lo > 0.5) | (H.pair_hi < 0.5)
    H.to_csv(OUT / "c8_trust_clip_human.csv", index=False)
    P = probe_rows(AC, AL, S, tp, models, anch, B_ALL)
    P.to_csv(OUT / "c8_trust_clip_textprobe.csv", index=False)
    pd.set_option("display.width", 220)
    show = ["S0_ntire", "S1_N", "S3_arith", "S4_harm", "S4_dino", "S4_clip", "F_blk", "N_blk", "T_blk", "T_clip_blk", "judge_p_same", "clip_sim_hr", "dists"]
    print(H[H.metric.isin(show)].pivot(index="metric", columns="dataset", values="srcc").reindex(show).round(3).to_string())
    print(P[(P.split == "test") & P.metric.isin(show)].set_index("metric").reindex(show)[["rho_within", "pair_acc", "sel_cer", "sel_cer_gen"]].round(4).to_string())


if __name__ == "__main__":
    main()
