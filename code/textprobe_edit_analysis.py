#!/usr/bin/env python
"""textprobe_edit_analysis.py -- do IQA metrics notice a one-character SEMANTIC edit?  (hypothesis H3, part B2)

Input : $SCR/data/textprobe_edits/{GT,sem,blur,noise,shift,jpeg}/<id>.png + pairs.csv (from textprobe_edits.py)
Method: every variant is scored by the metric engine (code/srq_metrics.py; falls back to pyiqa directly for
        lpips/dists/musiq/clipiqa/niqe if the engine cannot be imported).  FR / EXTRA metrics treat the variant as an
        "SR output" with HR = GT and LR = make_lr(GT) (stored textprobe LR); NR metrics score the variant alone.
Outcome (direction-aware): "badness" = value for lower-is-better metrics, -value for higher-is-better ones.
        frac_sem_better_or_equal = P(badness(sem) <= badness(benign))   (a metric that sees semantic damage should
                                    rate sem WORSE, i.e. this fraction should be small);
        SSI = 1 - frac_sem_better_or_equal = P(sem strictly worse)  (pre-registered "semantic sensitivity index":
                                    0.5 = blind, 1 = always sees the edit).
        95 % CIs: percentile bootstrap over images (5,000 resamples, fixed seed).
Subsets (rows of the output):
        keep_easy  (primary) images whose edit passed the OCR check with EasyOCR (GT reads as text, sem as edited text,
                   all benign variants as text) AND whose MSE match for that variant is within tolerance
        keep_literal  same, additionally required to pass with RapidOCR (PaddleOCR models; both are language-model free)
        keep_both  same as keep_easy, additionally required to pass with TrOCR
        matched    no OCR filter, only the MSE-match tolerance (and bit-exact GT re-render)
Rows with variant == 'GT' (NR metrics only) compare sem with the clean GT image (is the edit visible to a
        reference-free metric at all?); variant == 'pooled' averages the indicator over the benign variants per image.

Usage:  CUDA_VISIBLE_DEVICES=6 python -I textprobe_edit_analysis.py --tier 1 [--tier 2] [--analyse-only]
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

from srq_paths import DATA, RESULTS, SCR, WORK

EDITS = DATA / "textprobe_edits"
VARIANTS = ["GT", "sem", "blur", "noise", "shift", "jpeg"]
BENIGN = ["blur", "noise", "shift", "jpeg"]
TIER1 = ["psnr_y", "ssim_y", "lpips_alex", "lpips_vgg", "dists", "niqe", "brisque", "musiq", "clipiqa", "topiq_nr",
         "lr_cons_psnr", "dino_sim_hr", "dino_sim_lr", "clip_sim_hr"]
TIER2 = ["dino_dense_hr", "maniqa", "clipiqa_plus", "liqe", "arniqa", "qualiclip"]
TIER3 = ["topiq_fr", "ms_ssim", "fsim"]
TOL = {"blur": 0.02, "noise": 0.02, "shift": 0.02, "jpeg": 0.10}      # |relative MSE error| tolerance of the matching
FALLBACK = {"lpips_alex": ("lpips", "FR", "down"), "dists": ("dists", "FR", "down"), "musiq": ("musiq", "NR", "up"),
            "clipiqa": ("clipiqa", "NR", "up"), "niqe": ("niqe", "NR", "down")}


class _Engine:
    """Thin wrapper: srq_metrics.MetricEngine when importable, else pyiqa for the five fallback metrics."""

    def __init__(self, device):
        self.fallback = False
        try:
            import srq_metrics as M
            self.M = M
            self.eng = M.MetricEngine(device=device)
            self.kind = {k: v.kind for k, v in M.REGISTRY.items()}
            self.direction = {k: v.direction for k, v in M.REGISTRY.items()}
        except Exception as e:  # noqa: BLE001
            print("srq_metrics unavailable (%r) -> pyiqa fallback" % (e,))
            import pyiqa
            self.fallback = True
            self.models = {k: pyiqa.create_metric(v[0], device=device) for k, v in FALLBACK.items()}
            self.kind = {k: v[1] for k, v in FALLBACK.items()}
            self.direction = {k: v[2] for k, v in FALLBACK.items()}
            self.device = device

    def compute(self, sr, hr, lr, metrics):
        if not self.fallback:
            return self.eng.compute(sr, hr=hr, lr=lr, metrics=metrics)
        from srq_common import load_rgb
        import torch
        out = {}
        x, h = load_rgb(sr, self.device), load_rgb(hr, self.device)
        for m in metrics:
            with torch.no_grad():
                out[m] = float((self.models[m](x, h) if self.kind[m] == "FR" else self.models[m](x)).reshape(-1)[0])
        return out


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    tmp = path.with_name(path.name + ".part")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def load_all(cache: Path) -> pd.DataFrame:
    """Merge the base cache and any shard caches (<stem>.<tag><K>.csv); per (id, variant) the last non-null value wins."""
    files = ([cache] if cache.exists() else []) + sorted(cache.parent.glob(cache.stem + ".*.csv"))
    if not files:
        return pd.DataFrame(columns=["id", "variant"])
    frames = []
    for f in files:
        for attempt in range(8):                     # another shard may be rewriting its file at this very moment
            try:
                frames.append(pd.read_csv(f))
                break
            except (pd.errors.EmptyDataError, pd.errors.ParserError):
                time.sleep(1.5)
        else:
            print(f"WARNING: could not read {f}")
    df = pd.concat(frames, ignore_index=True)
    return df.groupby(["id", "variant"], sort=False).last().reset_index()


def compute_metrics(ids, metrics, cache: Path, device, out_cache: Path | None = None):
    """Per-image metric table (long over variants), resumable.  The table is read from `cache` (+ shard files) and written to
    `out_cache` (default: `cache`); columns id, variant, <metrics>."""
    out_cache = out_cache or cache
    eng = _Engine(device)
    metrics = [m for m in metrics if m in eng.kind]
    df = load_all(cache)
    rows = {(r["id"], r["variant"]): r for r in df.to_dict("records")}
    t0, n = time.time(), 0
    for i, id_ in enumerate(ids):
        for v in VARIANTS:
            key = (id_, v)
            row = rows.get(key, dict(id=id_, variant=v))
            todo = [m for m in metrics if m not in row or pd.isna(row.get(m, np.nan))]
            if v == "GT":
                todo = [m for m in todo if eng.kind[m] == "NR"]          # FR(GT, GT) is trivial
            if not todo:
                rows[key] = row
                continue
            res = eng.compute(str(EDITS / v / f"{id_}.png"), str(EDITS / "GT" / f"{id_}.png"),
                              str(DATA / "textprobe" / "LR" / f"{id_}.png"), todo)
            row.update(res)
            rows[key] = row
            n += 1
        if (i + 1) % 10 == 0:
            _atomic_csv(pd.DataFrame([r for k, r in rows.items() if k[0] in set(ids)]), out_cache)
            print(f"  {i + 1}/{len(ids)} images, {(time.time() - t0) / 60:.1f} min", flush=True)
    out = pd.DataFrame([r for k, r in rows.items() if k[0] in set(ids)])
    _atomic_csv(out, out_cache)
    return out, eng


def bootstrap_ci(x: np.ndarray, B: int, rng: np.random.Generator):
    n = len(x)
    idx = rng.integers(0, n, size=(B, n))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def analyse(per: pd.DataFrame, pairs: pd.DataFrame, kind: dict, direction: dict, B=5000, seed=20261210):
    rng = np.random.default_rng(seed)
    pairs = pairs[(pairs.status == "ok") & (pairs.gt_rerender_identical == 1)].copy()
    for v in BENIGN:
        pairs[f"matched_{v}"] = pairs[f"relerr_{v}"].astype(float).abs() <= TOL[v]
    keep_easy = pairs["keep_easyocr"].astype(str).str.lower() == "true" if "keep_easyocr" in pairs else pd.Series(False, index=pairs.index)
    keep_both = pairs["keep_both"].astype(str).str.lower() == "true" if "keep_both" in pairs else pd.Series(False, index=pairs.index)
    keep_lit = pairs["keep_literal"].astype(str).str.lower() == "true" if "keep_literal" in pairs else pd.Series(False, index=pairs.index)
    pairs["_keep_easy"], pairs["_keep_both"] = keep_easy, keep_both
    # strata of the primary subset: tertiles of the semantic edit's MSE (dose-response) and edit direction w.r.t. a word list
    import ocr_eval as _O
    words = _O.load_wordlist()
    isw = lambda t: str(t).lower() in words
    pairs["_dir"] = [("w" if isw(a) else "n") + "2" + ("w" if isw(b) else "n") for a, b in zip(pairs.text, pairs.edited_text)]
    subset_masks = {"keep_easy": keep_easy, "keep_literal": keep_lit, "keep_both": keep_both,
                    "matched": pd.Series(True, index=pairs.index)}
    if keep_easy.sum() >= 30:
        tert = pd.qcut(pairs.loc[keep_easy, "mse_sem"].astype(float), 3, labels=["mse_low", "mse_mid", "mse_high"])
        for lab in ["mse_low", "mse_mid", "mse_high"]:
            subset_masks[f"keep_easy|{lab}"] = keep_easy & (tert.reindex(pairs.index) == lab)
        for d_, nm in (("w2n", "word_to_nonword"), ("n2w", "nonword_to_word"), ("n2n", "nonword_to_nonword"), ("w2w", "word_to_word")):
            subset_masks[f"keep_easy|{nm}"] = keep_easy & (pairs["_dir"] == d_)
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv", keep_default_na=False).set_index("id")
    pairs["_split"] = pairs.id.map(lab["split"])
    for sp_ in ("dev", "test"):
        subset_masks[f"keep_easy|split={sp_}"] = keep_easy & (pairs["_split"] == sp_)
    for cat_ in ("sign", "twin", "rnm_cld", "confstr", "random"):
        subset_masks[f"keep_easy|cat={cat_}"] = keep_easy & (pairs["category"] == cat_)
    P = per.set_index(["id", "variant"])
    metrics = [c for c in per.columns if c not in ("id", "variant")]
    rows = []
    for subset, smask in subset_masks.items():
        for m in metrics:
            sign = 1.0 if direction[m] == "down" else -1.0          # badness = sign * value
            ind_worse = {}
            for v in BENIGN + (["GT"] if kind[m] == "NR" else []):
                sel = pairs.copy()
                if v in BENIGN:
                    sel = sel[sel[f"matched_{v}"]]
                sel = sel[smask.reindex(sel.index).fillna(False)]
                ids = sel.id.tolist()
                try:
                    bs = np.array([sign * P.loc[(i, "sem"), m] for i in ids], float)
                    bv = np.array([sign * P.loc[(i, v), m] for i in ids], float)
                except KeyError:
                    continue
                ok = np.isfinite(bs) & np.isfinite(bv)
                ids = [i for i, o in zip(ids, ok) if o]
                bs, bv = bs[ok], bv[ok]
                if len(bs) < 10:
                    continue
                if v == "GT":
                    # sem vs the clean image: "worse" = NR metric lowers the score after the edit
                    worse = (bs > bv + 1e-12).astype(float)
                else:
                    worse = (bs > bv + 1e-12).astype(float)
                boe = 1.0 - worse
                lo, hi = bootstrap_ci(boe, B, rng)
                ties = float((np.abs(bs - bv) <= 1e-12).mean())
                rows.append(dict(subset=subset, metric=m, kind=kind[m], direction=direction[m], variant=v, n=len(bs),
                                 frac_sem_better_or_equal=float(boe.mean()), ci_lo=lo, ci_hi=hi,
                                 SSI=float(worse.mean()), SSI_lo=1 - hi, SSI_hi=1 - lo, frac_ties=ties,
                                 n_worse=int(worse.sum()), n_nontied=int((np.abs(bs - bv) > 1e-12).sum()),
                                 median_bad_delta=float(np.median(bs - bv)), mean_bad_sem=float(bs.mean()), mean_bad_other=float(bv.mean())))
                if v in BENIGN:
                    ind_worse[v] = dict(zip(ids, worse))
            # pooled over benign variants (per-image mean of the indicator; images need >= 1 matched variant)
            if ind_worse:
                all_ids = sorted(set().union(*[set(d) for d in ind_worse.values()]))
                per_img = np.array([np.mean([d[i] for d in ind_worse.values() if i in d]) for i in all_ids])
                boe = 1.0 - per_img
                lo, hi = bootstrap_ci(boe, B, rng)
                rows.append(dict(subset=subset, metric=m, kind=kind[m], direction=direction[m], variant="pooled", n=len(per_img),
                                 frac_sem_better_or_equal=float(boe.mean()), ci_lo=lo, ci_hi=hi, SSI=float(per_img.mean()),
                                 SSI_lo=1 - hi, SSI_hi=1 - lo, frac_ties=np.nan, median_bad_delta=np.nan, mean_bad_sem=np.nan,
                                 mean_bad_other=np.nan))
    res = pd.DataFrame(rows)
    # two-sided exact sign test of H0: P(sem worse | not tied) = 0.5 (a blind metric), Holm-adjusted across metrics within
    # (subset, variant); not defined for the 'pooled' rows (indicators of the same image are dependent)
    from scipy.stats import binomtest
    from statsmodels.stats.multitest import multipletests
    res["p_sign"] = np.nan
    res["p_holm"] = np.nan
    for (sub, var), g in res.groupby(["subset", "variant"]):
        if var == "pooled":
            continue
        pv = [binomtest(int(r.n_worse), int(r.n_nontied), 0.5).pvalue if r.n_nontied > 0 else 1.0 for r in g.itertuples()]
        res.loc[g.index, "p_sign"] = pv
        res.loc[g.index, "p_holm"] = multipletests(pv, method="holm")[1]
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--edits", default=str(EDITS))
    ap.add_argument("--tier", type=int, action="append", default=[], help="1 = fast metrics (all images), 2 = slow NR/dense metrics, 3 = optional FR metrics (tiers 2-3: keep_easy images only)")
    ap.add_argument("--metrics", default=None, help="explicit comma list (overrides --tier)")
    ap.add_argument("--cache", default=str(WORK / "halluc" / "edit_metrics_per_image.csv"))
    ap.add_argument("--out", default=str(RESULTS / "textprobe_edit_metric_response.csv"))
    ap.add_argument("--per-image-out", default=str(RESULTS / "textprobe_edit_metrics_per_image.csv"))
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--boot", type=int, default=5000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard", default=None, help="K/N: score only ids[K::N]; writes <cache stem>.<shard-tag>K.csv, no analysis")
    ap.add_argument("--shard-tag", default="s")
    ap.add_argument("--which", default="keep_easy", help="which ids to score: keep_easy|matched|all")
    args = ap.parse_args()

    pairs = pd.read_csv(Path(args.edits) / "pairs.csv", keep_default_na=False)
    pairs = pairs[(pairs.status == "ok") & (pairs.gt_rerender_identical == 1)]
    if args.which == "keep_easy" and "keep_easyocr" in pairs:
        # primary subset only (keep_literal / keep_both are subsets of keep_easy); 'matched' rows of these metrics then have the same n
        ids_all = sorted(pairs[pairs.keep_easyocr.astype(str).str.lower() == "true"].id.tolist())
    else:
        ids_all = sorted(pairs.id.tolist())
    if args.limit:
        ids_all = ids_all[: args.limit]
    cache = Path(args.cache)
    cache.parent.mkdir(parents=True, exist_ok=True)
    metrics = args.metrics.split(",") if args.metrics else sum([{1: TIER1, 2: TIER2, 3: TIER3}[t] for t in args.tier], [])
    if args.shard and not args.analyse_only and metrics:
        k, n = (int(x) for x in args.shard.split("/"))
        compute_metrics(ids_all[k::n], metrics, cache, args.device, cache.with_name(f"{cache.stem}.{args.shard_tag}{k}.csv"))
        print(f"shard {k}/{n} done")
        return
    if not args.analyse_only and metrics:
        per, eng = compute_metrics(ids_all, metrics, cache, args.device)
        kind, direction = eng.kind, eng.direction
    else:
        per = load_all(cache)
        import srq_metrics as M
        kind = {k: v.kind for k, v in M.REGISTRY.items()}
        direction = {k: v.direction for k, v in M.REGISTRY.items()}
    pairs_all = pd.read_csv(Path(args.edits) / "pairs.csv", keep_default_na=False)
    # positive control for the matching: the RGB MSE that the benign variants were bisected on ("blind by construction", ~0.5)
    mse_cols = {"GT": None, "sem": "mse_sem", "blur": "mse_blur", "noise": "mse_noise", "shift": "mse_shift", "jpeg": "mse_jpeg"}
    mse_map = {(r.id, v): (0.0 if c is None else float(getattr(r, c))) for r in pairs_all[pairs_all.status == "ok"].itertuples()
               for v, c in mse_cols.items()}
    per = per.copy()
    per["mse_rgb"] = [mse_map.get((i, v), np.nan) for i, v in zip(per.id, per.variant)]
    kind = dict(kind, mse_rgb="CONTROL")
    direction = dict(direction, mse_rgb="down")
    per.to_csv(args.per_image_out, index=False)
    res = analyse(per, pairs_all, kind, direction, B=args.boot)
    res.to_csv(args.out, index=False)
    pd.set_option("display.width", 250)
    show = res[(res.subset == "keep_easy") & (res.variant == "pooled")][["metric", "kind", "n", "frac_sem_better_or_equal", "ci_lo", "ci_hi", "SSI"]]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
