"""vlm_iqa_validate.py -- sanity validation of the LMM scorers in vlm_iqa.py.

Tests (select with --tests, default mono,det,speed):
  mono   monotonic response to Gaussian blur / additive Gaussian noise / JPEG compression on 10 diverse natural images
         (2 per benchmark from $SCR/data/<ds>/HR; 7 levels each, level 0 = pristine);
  det    determinism: repeated forward passes, batch-size (1 vs 8) dependence;
  speed  throughput (img/s, end-to-end incl. PIL preprocessing, and GPU-only) and peak GPU memory at 512x512;
  pipal  (needs $SCR/human/READY + human_data.py) SRCC/PLCC/KRCC vs MOS on a PIPAL subset -- a *smoke test* only.

Usage (always `python -I`; use the interpreter that matches the model, see vlm_iqa.py docstring):
  CUDA_VISIBLE_DEVICES=3 $PY -I vlm_iqa_validate.py --model qalign --tests mono,det,speed --out-prefix vlm_iqa_qalign
Outputs (small): $REV/results/<out-prefix>_validation.json, <out-prefix>_monotonic.csv
"""
from __future__ import annotations

import argparse
import io
import json
import pathlib
import platform
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import cv2
import numpy as np
import torch
from PIL import Image
from scipy import stats

from srq_common import DATA, RESULTS, SCR, list_images  # noqa: E402

# ----------------------------------------------------------------------------------------------------------------
BLUR_SIGMAS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0]          # px, Gaussian blur
NOISE_SIGMAS = [0, 2, 4, 8, 12, 20, 30]                    # /255, additive white Gaussian noise
JPEG_QUALS = [None, 90, 70, 50, 30, 15, 5]                 # None = pristine (lossless PNG source)
FAMILIES = {"blur": BLUR_SIGMAS, "noise": NOISE_SIGMAS, "jpeg": JPEG_QUALS}
TRAIN_MIX = {  # documented training data of the LMM scorers (official READMEs; see docs/vlm_iqa_report.md)
    "qalign": "one-align: IQA = KonIQ-10k + SPAQ + KADID-10k; IAA = AVA; VQA = LSVQ (github.com/Q-Future/Q-Align README)",
    "qrealign": "ONE-ALIGN mix = KonIQ + SPAQ + KADID + AGIQA-20K + AVA + LSVQ (github.com/Q-Future/Q-ReAlign README)",
}


def pick_images(n_per_ds: int = 2) -> list[pathlib.Path]:
    out = []
    for ds, idx in [("set5", [0, 1]), ("set14", [0, 13]), ("bsd100", [0, 50]), ("urban100", [0, 50]), ("div2k_val", [0, 50])]:
        files = list_images(DATA / ds / "HR")
        out += [files[i] for i in idx[:n_per_ds]]
    return out


def degrade(arr: np.ndarray, family: str, level, rng: np.random.Generator) -> Image.Image:
    """arr uint8 HxWx3 -> degraded PIL RGB image (8-bit)."""
    if family == "blur":
        if level == 0:
            return Image.fromarray(arr)
        k = int(2 * np.ceil(3 * level) + 1)
        return Image.fromarray(cv2.GaussianBlur(arr, (k, k), sigmaX=level, sigmaY=level, borderType=cv2.BORDER_REFLECT))
    if family == "noise":
        if level == 0:
            return Image.fromarray(arr)
        x = arr.astype(np.float32) + rng.normal(0.0, level, arr.shape).astype(np.float32)
        return Image.fromarray(np.clip(np.rint(x), 0, 255).astype(np.uint8))
    if family == "jpeg":
        if level is None:
            return Image.fromarray(arr)
        buf = io.BytesIO()
        Image.fromarray(arr).save(buf, format="JPEG", quality=int(level))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    raise ValueError(family)


def run_scores(scorer, imgs, bs=8) -> np.ndarray:
    out = []
    for i in range(0, len(imgs), bs):
        out += list(scorer.score(list(imgs[i:i + bs]), batch_size=bs))  # list input -> list output (also for 1 item)
    return np.asarray(out, dtype=np.float64)


# ----------------------------------------------------------------------------------------------------------------
def test_mono(scorer, name, tol, out_csv) -> dict:
    paths = pick_images()
    arrs = [np.asarray(Image.open(p).convert("RGB")) for p in paths]
    res = {"images": [str(p.relative_to(DATA)) for p in paths], "tolerance": tol, "families": {}}
    rows = ["family,level_index,level,image,score"]
    for fam, levels in FAMILIES.items():
        S = np.zeros((len(paths), len(levels)))
        for li, lv in enumerate(levels):
            imgs = [degrade(a, fam, lv, np.random.default_rng(1000 * (ii + 1) + li)) for ii, a in enumerate(arrs)]
            S[:, li] = run_scores(scorer, imgs)
            for ii, p in enumerate(paths):
                rows.append(f"{fam},{li},{lv},{p.relative_to(DATA)},{S[ii, li]:.5f}")
        rho = np.array([stats.spearmanr(np.arange(len(levels)), S[i])[0] for i in range(len(paths))])
        d = np.diff(S, axis=1)
        res["families"][fam] = {
            "levels": [None if v is None else float(v) for v in levels],
            "mean_score_per_level": S.mean(0).round(4).tolist(),
            "sd_score_per_level": S.std(0, ddof=1).round(4).tolist(),
            "per_image_spearman_level_vs_score": rho.round(3).tolist(),
            "mean_spearman": float(rho.mean()),
            "n_images_spearman_le_-0.9": int((rho <= -0.9).sum()),
            "n_images_strictly_decreasing": int((d < 0).all(axis=1).sum()),
            f"n_images_nonincreasing_within_tol_{tol}": int((d <= tol).all(axis=1).sum()),
            "frac_steps_decreasing": float((d < 0).mean()),
            "n_images_decreasing_at_each_step": (d < 0).sum(0).tolist(),
            "mean_step_delta": d.mean(0).round(4).tolist(),
            "mean_score_first_vs_last": [float(S[:, 0].mean()), float(S[:, -1].mean())],
        }
        print(f"[mono:{fam}] mean score per level {S.mean(0).round(3).tolist()}  mean rho {rho.mean():.3f}  "
              f"strictly-decreasing images {(d < 0).all(axis=1).sum()}/{len(paths)}", flush=True)
    pathlib.Path(out_csv).write_text("\n".join(rows) + "\n")
    return res


def test_det(scorer, name) -> dict:
    paths = pick_images()
    imgs = [Image.open(p).convert("RGB") for p in paths]
    for fam in ("blur", "noise", "jpeg"):  # add some degraded variants to cover the score range
        imgs += [degrade(np.asarray(im), fam, FAMILIES[fam][4], np.random.default_rng(7)) for im in imgs[:10]]
    a1 = run_scores(scorer, imgs, bs=8)
    a2 = run_scores(scorer, imgs, bs=8)
    b1 = run_scores(scorer, imgs, bs=1)
    b8 = run_scores(scorer, imgs, bs=8)
    perm = np.random.default_rng(0).permutation(len(imgs))
    pp = run_scores(scorer, [imgs[i] for i in perm], bs=8)
    pp = pp[np.argsort(perm)]
    res = {
        "n_images": len(imgs),
        "repeat_same_batching_max_abs_diff": float(np.abs(a1 - a2).max()),
        "repeat_bitwise_identical": bool(np.array_equal(a1, a2)),
        "batch1_vs_batch8_max_abs_diff": float(np.abs(b1 - b8).max()),
        "batch1_vs_batch8_mean_abs_diff": float(np.abs(b1 - b8).mean()),
        "batch1_vs_batch8_srcc": float(stats.spearmanr(b1, b8)[0]),
        "shuffled_batches_max_abs_diff": float(np.abs(a1 - pp).max()),
        "score_range": [float(a1.min()), float(a1.max())],
    }
    print("[det]", json.dumps(res), flush=True)
    return res


def test_speed(scorer, name, bss=(1, 2, 4, 8, 16, 32), n=64) -> dict:
    files = list_images(DATA / "div2k_val" / "HR")[:n]
    imgs = [Image.open(p).convert("RGB") for p in files]
    assert all(im.size == (512, 512) for im in imgs), "expected 512x512 DIV2K crops"
    res = {"image_size": [512, 512], "n_images": len(imgs), "device": torch.cuda.get_device_name(0), "by_batch_size": {}}
    scorer.score(imgs[:2])  # warm-up (cudnn / kernels); images are pre-decoded, so timings exclude PNG decoding
    for bs in bss:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        for i in range(0, len(imgs), bs):
            scorer.score(list(imgs[i:i + bs]), batch_size=bs)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        res["by_batch_size"][str(bs)] = {"img_per_s": round(len(imgs) / dt, 2), "sec_per_img": round(dt / len(imgs), 4),
                                         "peak_alloc_GiB": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                                         "peak_reserved_GiB": round(torch.cuda.max_memory_reserved() / 2**30, 2)}
        print(f"[speed] bs={bs:2d}: {len(imgs) / dt:6.2f} img/s  peak alloc {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    res["weights_resident_GiB"] = round(torch.cuda.memory_allocated() / 2**30, 2)
    return res


def test_pipal(scorer, name, n_contents=8, per_content=40, seed=0, n_boot=5000, require_ready=True) -> dict:
    """SMOKE TEST: agreement with PIPAL Elo-MOS on ~320 images (8 held-out 'test' contents x 40 random distortions).
    PIPAL = 288x288 crops with traditional / PSNR-SR / GAN-SR distortions (human_data.load_pipal).  Not a benchmark."""
    flag = SCR / "human" / "READY"
    if require_ready and not flag.exists():
        return {"skipped": f"{flag} not present"}
    import pandas as pd
    import human_data  # noqa: E402  (owned by the human-data agent)
    import srq_stats as ST
    df = human_data.load_pipal()
    d = df[df.split == "test"]
    rng = np.random.default_rng(seed)
    contents = sorted(d.content_id.unique())
    sel = list(rng.choice(contents, size=min(n_contents, len(contents)), replace=False))
    sub = pd.concat([d[d.content_id == c].sample(n=min(per_content, int((d.content_id == c).sum())), random_state=seed) for c in sel]).reset_index(drop=True)
    t0 = time.time()
    sub[name] = np.asarray(scorer.score([str(x) for x in sub.dist_path], batch_size=8), dtype=float)
    dt = time.time() - t0
    ST.register_direction(name, 1)
    x, y, g = sub[name].to_numpy(), sub.mos.to_numpy(), sub.content_id.to_numpy()
    out = {"SMOKE_TEST": True, "n_images": len(sub), "contents": sel, "seconds": round(dt, 1),
           "composition_by_subtype": sub.subtype.value_counts().to_dict(),
           "training_data_per_official_readme": TRAIN_MIX.get(name, "UNVERIFIED"),
           "note": "PIPAL train-set labels (Elo). PIPAL is not part of the model's documented training mixture (no PIPAL leakage)."}
    for kind, f in (("srcc", ST.srcc), ("krcc", ST.krcc), ("plcc_raw", ST.plcc)):
        pt, lo, hi, _ = ST.cluster_bootstrap_stat(g, lambda ix, f=f: f(x[ix], y[ix]), n_boot=n_boot, seed=seed)
        out[kind] = {"value": pt, "ci95": [lo, hi]}
    out["plcc_4pl"] = ST.plcc_mapped(x, y)
    per = [ST.srcc(x[g == c], y[g == c]) for c in sel]
    out["per_content_srcc"] = {c: round(v, 3) for c, v in zip(sel, per)}
    out["mean_per_content_srcc"] = float(np.nanmean(per))
    out["srcc_by_subtype"] = {st: ST.srcc(x[(sub.subtype == st).to_numpy()], y[(sub.subtype == st).to_numpy()]) for st in sorted(sub.subtype.unique())}
    sub[["id", "content_id", "subtype", "method", "mos", name]].to_csv(RESULTS / f"vlm_iqa_{name}_pipal_smoke.csv", index=False)
    print("[pipal smoke]", json.dumps({k: out[k] for k in ("n_images", "srcc", "krcc", "plcc_raw", "plcc_4pl", "mean_per_content_srcc")}), flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="qalign", choices=["qalign", "qrealign"])
    ap.add_argument("--tests", default="mono,det,speed")
    ap.add_argument("--out-prefix", default=None)
    ap.add_argument("--tol", type=float, default=0.01, help="tolerance for 'non-increasing' monotonicity (score units)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--speed-bs", default="1,2,4,8,16,32", help="batch sizes for the throughput test")
    ap.add_argument("--no-require-ready", action="store_true", help="run the PIPAL smoke test even if $SCR/human/READY is absent")
    a = ap.parse_args()
    import vlm_iqa
    cls = {"qalign": vlm_iqa.QAlignScorer, "qrealign": getattr(vlm_iqa, "QReAlignScorer", None)}[a.model]
    prefix = a.out_prefix or f"vlm_iqa_{a.model}"
    scorer = cls(a.device)
    import transformers
    meta = {"model": a.model, "torch": torch.__version__, "transformers": transformers.__version__, "python": platform.python_version(),
            "gpu": torch.cuda.get_device_name(0), "date": time.strftime("%F %T"), "scorer_info": scorer.info()}
    out = {"meta": meta}
    tests = a.tests.split(",")
    RESULTS.mkdir(parents=True, exist_ok=True)
    if "mono" in tests:
        out["monotonic"] = test_mono(scorer, a.model, a.tol, RESULTS / f"{prefix}_monotonic.csv")
    if "det" in tests:
        out["determinism"] = test_det(scorer, a.model)
    if "speed" in tests:
        out["throughput"] = test_speed(scorer, a.model, bss=tuple(int(b) for b in a.speed_bs.split(",")))
    if "pipal" in tests:
        out["pipal_smoke"] = test_pipal(scorer, a.model, require_ready=not a.no_require_ready)
    (RESULTS / f"{prefix}_validation.json").write_text(json.dumps(out, indent=1))
    print("wrote", RESULTS / f"{prefix}_validation.json")


if __name__ == "__main__":
    main()
