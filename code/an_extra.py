"""an_extra.py -- (1) quality-trust profile vs scalar scores on the text probe; (2) composite sensitivity to flawed references. (lead-owned)

(1) Policies that choose one of the 17 SR outputs per image (TEST split, readable GT):
    scalar   : argmax of lam*T + (1-lam)*Q  (arithmetic)  and of the harmonic mean, for lam in a grid
    profile  : argmax Q among outputs with T >= tau (fallback argmax T when none passes), tau in a grid
    Q = naturalness block N (reference-free; best human-aligned family), T in {VLM judge p_same, CLIP-sim, DINO-dense}
    Reported: mean OCR CER of the selected output (safety) and Q-regret = mean (Qmax-Qsel)/(Qmax-Qmin) (quality loss).
(2) preference-reversal rate (cross-family pairs) of the NTIRE composite and of N, F blocks when the reference is flawed.
Outputs: results/profile_policies.csv, results/gtflaw_composite_prr.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import an_composite as AC  # noqa: E402
import an_halluc as AL  # noqa: E402
import an_gtflaw as G  # noqa: E402
from an_common import FAMILY, MODEL_ORDER, RESULTS, load_bench, ntire25  # noqa: E402
from srq_paths import DATA  # noqa: E402
import srq_stats as S  # noqa: E402


def profile_policies(n_boot: int = 1000) -> pd.DataFrame:
    ocr = AL.load_ocr(["easyocr", "rapidocr"])
    met = AL.load_metrics()
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv", dtype={"id": str})[["id", "split"]]
    models = [m for m in MODEL_ORDER if m in set(met.model) and m in set(ocr.model)]
    hr = ocr[ocr.model == "hr"].set_index("id")
    readable = set(hr.index[hr.exact == 1])
    d = met[met.model.isin(models)].merge(ocr[ocr.model.isin(models)][["model", "id", "cer"]], on=["model", "id"]).merge(lab, on="id")
    d = d[d.id.isin(readable)]
    cnt = d.groupby("id").model.nunique()
    d = d[d.id.isin(cnt[cnt == len(models)].index)]
    anch = pd.read_csv(RESULTS / "composite_anchors.csv", index_col=0)
    anch = {k: (r.lo, r.hi) for k, r in anch.iterrows()}
    d = AC.candidates(d, anch)
    rows = []
    rng = np.random.default_rng(0)
    for sp in ("test", "dev"):
        x = d[d.split == sp]
        ids = sorted(x.id.unique())
        piv = lambda c: x.pivot(index="id", columns="model", values=c).reindex(index=ids, columns=models).to_numpy(float)  # noqa: E731
        C, Q = piv("cer"), piv("N_blk")
        Qn = (Q - Q.min(1, keepdims=True)) / (np.ptp(Q, axis=1, keepdims=True) + 1e-9)
        idx = rng.integers(0, len(ids), (n_boot, len(ids)))
        for tname, tcol in (("judge", "judge_p_same"), ("clip_sim", "clip_sim_hr"), ("dino_dense", "dino_dense_hr")):
            if tcol not in x.columns:
                continue
            T = piv(tcol)
            if tname != "judge":                     # rescale similarity-type trust to [0,1] with dev anchors of the pooled column
                lo, hi = np.percentile(T, 5), np.percentile(T, 95)
                T = np.clip((T - lo) / (hi - lo), 0, 1)
            Tn = T
            def evaluate(sel):
                cer = C[np.arange(len(ids)), sel]
                reg = 1 - Qn[np.arange(len(ids)), sel]
                return cer.mean(), np.percentile(cer[idx].mean(1), 2.5), np.percentile(cer[idx].mean(1), 97.5), reg.mean()
            for lam in (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0):
                sa = (lam * Tn + (1 - lam) * Qn).argmax(1)
                m, lo, hi, rg = evaluate(sa)
                rows.append(dict(split=sp, trust=tname, policy="scalar_arith", param=lam, cer=m, cer_lo=lo, cer_hi=hi, q_regret=rg))
                eps = 1e-3
                hm = 2 / (1 / np.clip(Qn, eps, 1) + 1 / np.clip(Tn, eps, 1)) if 0 < lam < 1 else None
                if lam in (0.5,):
                    m, lo, hi, rg = evaluate(hm.argmax(1))
                    rows.append(dict(split=sp, trust=tname, policy="scalar_harm", param=lam, cer=m, cer_lo=lo, cer_hi=hi, q_regret=rg))
            for tau in (0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9):
                ok = Tn >= tau
                score = np.where(ok, Qn, -np.inf)
                sel = np.where(ok.any(1), score.argmax(1), Tn.argmax(1))
                m, lo, hi, rg = evaluate(sel)
                rows.append(dict(split=sp, trust=tname, policy="profile_gate", param=tau, cer=m, cer_lo=lo, cer_hi=hi, q_regret=rg,
                                 frac_fallback=float((~ok.any(1)).mean())))
        # references
        rows.append(dict(split=sp, trust="-", policy="random", param=np.nan, cer=C.mean(), q_regret=(1 - Qn).mean()))
        rows.append(dict(split=sp, trust="-", policy="oracle", param=np.nan, cer=C.min(1).mean(), q_regret=np.nan))
    return pd.DataFrame(rows)


def composite_prr() -> pd.DataFrame:
    long = G.load_long()
    bench = load_bench()
    # NR terms of the (clean) SR outputs
    nr = bench[["model", "key", "clipiqa", "maniqa", "musiq", "niqe"]]
    long = long.merge(nr, on=["model", "key"], how="left")
    models = [m for m in MODEL_ORDER if m in set(long.model)]
    fam = np.array([FAMILY[m] for m in models])
    iu = np.triu_indices(len(models), 1)
    cross = (fam[:, None] != fam[None, :])[iu]
    out = []
    long["S0"] = ntire25(long.rename(columns={"lpips_alex": "lpips_alex"}))
    long["N"] = (long.musiq / 100 + long.maniqa + long.clipiqa + np.maximum(0, (10 - long.niqe) / 10)) / 4
    long["F"] = 1 - (long.lpips_alex + long.dists) / 2
    for name in ("S0", "N", "F", "dists", "lpips_alex", "psnr_y"):
        sg = S.DIRECTION.get(name, 1)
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
                            prr_all=float(rev.sum() / max(nt.sum(), 1))))
    return pd.DataFrame(out)


def main() -> int:
    pr = profile_policies()
    pr.to_csv(RESULTS / "profile_policies.csv", index=False)
    t = pr[(pr.split == "test") & (pr.trust == "judge")]
    print(t.round(3).to_string(index=False))
    cp = composite_prr()
    cp.to_csv(RESULTS / "gtflaw_composite_prr.csv", index=False)
    print(cp.pivot(index="score", columns="flaw", values="prr_cross").round(3).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
