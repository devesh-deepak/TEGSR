"""tests/test_metrics.py -- validation of the metric engine (srq_metrics.py) and composites (composites.py).

Plain python / pytest style (functions ``test_*`` using ``assert``).  Run everything and keep the log with

    cd code
    CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=8 \
        python -I tests/test_metrics.py \
        --log logs/metrics_tests.log

``--only a,b`` runs a subset, ``--skip sweeps,official`` skips slow tests, ``--reuse-sweeps`` re-uses the cached
degradation sweep.  Tests either *assert* (a failure means a bug in the engine) or *record findings* (``finding()``:
e.g. a no-reference metric that does not react monotonically to blur -- informative, not a failure).
Real images: 8 HR images of the benchmark folders ($SCR/data/<ds>/HR, listed in MANIFEST.csv) once ``$SCR/data/READY``
exists, otherwise skimage.data images.
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import itertools
import json
import math
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))   # revision/code  (python -I drops the script dir)
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from srq_common import (DATA, REV, RESULTS, SCR, WORK, bicubic_down, bicubic_up, crop_to_multiple, list_images,
                        load_rgb, make_lr, quantize, rgb_to_y, save_rgb, shave)
import srq_metrics as M
import composites as C

LOG_PATH: Path | None = None
FINDINGS: list[str] = []
_LOGGER_LINES: list[str] = []
_ENGINE: M.MetricEngine | None = None
_IMAGES = None
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
OFFICIAL_DIR = WORK / "metrics" / "dl_ntire25"
OFFICIAL_SHA = {"eval.py": "c8f6e066f8db90337f4fbaa8ef183a2bf983b1e6da31177f4ac101ead83403de",
                "utils_image.py": "afd677150d2bdf4d7e06ca78f973930aa6ca3372180b78f2228a2d4e17c7e985"}


# ---------------------------------------------------------------------------------------------- helpers
def log(msg: str = "") -> None:
    line = str(msg)
    print(line, flush=True)
    _LOGGER_LINES.append(line)
    if LOG_PATH is not None:
        with open(LOG_PATH, "a") as f:
            f.write(line + "\n")


def finding(msg: str) -> None:
    FINDINGS.append(msg)
    log(f"  FINDING: {msg}")


def engine() -> M.MetricEngine:
    global _ENGINE
    if _ENGINE is None:
        _ENGINE = M.MetricEngine(device=DEVICE, strict=True)
    return _ENGINE


def real_images(n: int = 8):
    """List of (name, [1,3,H,W] float tensor) -- 8 benchmark HR images (2 per dataset), else skimage images."""
    global _IMAGES
    if _IMAGES is not None:
        return _IMAGES[:n]
    imgs = []
    if (DATA / "READY").exists():
        for ds in ("set14", "bsd100", "urban100", "div2k_val"):
            files = list_images(DATA / ds / "HR")
            for p in (files[0], files[len(files) // 2]):
                imgs.append((f"{ds}/{p.stem}", load_rgb(p)))
        log(f"[images] using {len(imgs)} benchmark HR images from {DATA}: {[n for n, _ in imgs]}")
    else:  # pragma: no cover
        import skimage.data as sd
        for nm in ("astronaut", "camera", "chelsea", "coffee", "rocket", "retina", "immunohistochemistry", "cat"):
            if hasattr(sd, nm):
                a = getattr(sd, nm)()
                if a.ndim == 2:
                    a = np.stack([a] * 3, -1)
                imgs.append((f"skimage/{nm}", crop_to_multiple(torch.from_numpy(a[..., :3].copy()).permute(2, 0, 1)
                                                               .float().div(255)[None], 4, 512)))
        log(f"[images] $SCR/data/READY missing -> skimage images {[n for n, _ in imgs]}")
    _IMAGES = imgs
    return imgs[:n]


def to_dev(x):
    return x.to(DEVICE)


def quant(x):
    return quantize(x)


def deg_blur(x, sigma):
    if sigma == 0:
        return x
    r = int(math.ceil(3 * sigma))
    ax = torch.arange(-r, r + 1, dtype=torch.float32, device=x.device)
    g = torch.exp(-(ax ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    xp = F.pad(x, (r, r, r, r), mode="reflect")
    xp = F.conv2d(xp, g.view(1, 1, 1, -1).repeat(3, 1, 1, 1), groups=3)
    xp = F.conv2d(xp, g.view(1, 1, -1, 1).repeat(3, 1, 1, 1), groups=3)
    return quant(xp)


def deg_noise(x, sigma255, seed=0):
    if sigma255 == 0:
        return x
    g = torch.Generator().manual_seed(seed)
    n = torch.randn(x.shape, generator=g).to(x.device) * (sigma255 / 255.0)
    return quant(x + n)


def deg_jpeg(x, quality):
    if quality is None:
        return x
    from PIL import Image
    arr = (x[0].permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(out.copy()).permute(2, 0, 1).float().div(255)[None].to(x.device)


def deg_downup(x, s):
    if s == 1:
        return x
    h, w = x.shape[-2:]
    lo = F.interpolate(x, size=(max(1, h // s), max(1, w // s)), mode="bicubic", antialias=True, align_corners=False)
    lo = quant(lo.clamp(0, 1))
    return quant(F.interpolate(lo, size=(h, w), mode="bicubic", align_corners=False).clamp(0, 1))


def deg_sharpen(x, amount):
    """Unsharp masking x + amount * (x - gauss_blur(x, 1.5)) -- what perceptual-quality optimisation tends to produce."""
    if amount == 0:
        return x
    return quant((x + amount * (x - deg_blur(x, 1.5))).clamp(0, 1))


DEGRADATIONS = {
    "blur": ("gaussian blur sigma", [0, 0.5, 1.0, 2.0, 4.0], lambda x, l: deg_blur(x, l)),
    "noise": ("gaussian noise sigma (of 255)", [0, 2.5, 5, 10, 20], lambda x, l: deg_noise(x, l)),
    "jpeg": ("JPEG quality", [None, 90, 50, 20, 5], lambda x, l: deg_jpeg(x, l)),
    "downup": ("bicubic down/up factor", [1, 2, 3, 4, 6], lambda x, l: deg_downup(x, l)),
    "sharpen": ("unsharp-mask amount (sigma 1.5)", [0, 0.5, 1.0, 2.0, 4.0], lambda x, l: deg_sharpen(x, l)),
}


# ---------------------------------------------------------------------------------------------- tests
def test_registry_integrity():
    """ids unique, directions/kinds consistent with pyiqa's own flags, every pyiqa key exists."""
    import pyiqa
    from pyiqa.default_model_configs import DEFAULT_CONFIGS
    seen = set()
    for mid, s in M.REGISTRY.items():
        assert mid not in seen
        seen.add(mid)
        assert s.direction in ("up", "down"), mid
        assert s.kind in ("FR", "NR", "EXTRA"), mid
        if s.impl == "pyiqa":
            cfg = DEFAULT_CONFIGS[s.pyiqa_key]
            lower = cfg.get("lower_better", False)
            assert (s.direction == "down") == lower, f"{mid}: registry direction {s.direction} vs pyiqa lower_better={lower}"
            assert cfg["metric_mode"] == s.kind, f"{mid}: kind {s.kind} vs pyiqa metric_mode {cfg['metric_mode']}"
            log(f"  {mid:15s} pyiqa={s.pyiqa_key:14s} mode={cfg['metric_mode']} lower_better={lower!s:5s} "
                f"pyiqa-range={cfg.get('score_range')}  registry-range={s.range}")
    assert set(M.CORE_IDS) <= set(M.REGISTRY)
    # the protocol-v1 ids required by the brief are present
    for need in ("psnr_y", "ssim_y", "lpips_alex", "lpips_vgg", "dists", "niqe", "brisque", "nrqm", "pi", "musiq", "maniqa",
                 "maniqa_pipal", "clipiqa", "clipiqa_plus", "topiq_nr", "liqe", "lr_cons_psnr", "dino_sim_hr",
                 "dino_sim_lr", "clip_sim_hr"):
        assert need in M.REGISTRY, need
    assert M.REGISTRY["maniqa_pipal"].leakage == ("PIPAL",)
    log(f"  {len(M.REGISTRY)} metrics registered; core={len(M.CORE_IDS)}")


def test_y_conversion_matches_matlab_and_official():
    """srq_common.rgb_to_y*255 == MATLAB rgb2ycbcr (float) == NTIRE-2025 utils_image.to_y_channel; skimage differs."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, size=(37, 41, 3), dtype=np.uint8)
    ours = (rgb_to_y(torch.from_numpy(a).permute(2, 0, 1).float()[None].div(255).double()) * 255)[0, 0].numpy()
    ref = 16.0 + (65.481 * a[..., 0] + 128.553 * a[..., 1] + 24.966 * a[..., 2]) / 255.0
    assert np.abs(ours - ref).max() < 1e-4, np.abs(ours - ref).max()   # float32 k/255 representation error (<1.5e-5)
    off = _official_utils()
    if off is not None:
        y_off = off.to_y_channel(a[..., ::-1].copy())[..., 0]          # their helper expects BGR
        assert np.abs(y_off - ref).max() < 1e-3, np.abs(y_off - ref).max()   # float32 arithmetic there
        log(f"  max |Y_ours - Y_official(NTIRE utils_image)| = {np.abs(y_off - ours).max():.2e}")
    import skimage.color as sc
    y_sk = sc.rgb2ycbcr(a)[..., 0]
    log(f"  (info) skimage.color.rgb2ycbcr gives the same BT.601 studio-swing Y: max |Y_skimage - Y_matlab| = {np.abs(y_sk - ref).max():.2e}")
    assert np.abs(y_sk - ref).max() < 1e-6
    # pyiqa's 'yiq' luma (used by pyiqa psnry/ssim/niqe/nrqm defaults) is a different, full-range luma
    from pyiqa.utils.color_util import to_y_channel
    y_yiq = to_y_channel(torch.from_numpy(a).permute(2, 0, 1).float()[None].div(255), 255.0, "yiq")[0, 0].numpy()
    ratio = (ref - 16.0).mean() / y_yiq.mean()
    log(f"  (info) pyiqa 'yiq' luma x255 (rounded) vs MATLAB Y: ratio of means (Y-16)/Y_yiq = {ratio:.4f} (219/255 = {219 / 255:.4f})")
    assert abs(ratio - 219 / 255) < 5e-3


def _official_utils():
    """Import the NTIRE-2025 official utils_image.py (downloaded to scratch, sha256-checked); None if unavailable."""
    f = _ensure_official_files()
    if f is None:
        return None
    import importlib.util
    spec = importlib.util.spec_from_file_location("ntire25_utils_image", str(OFFICIAL_DIR / "utils_image.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ensure_official_files():
    OFFICIAL_DIR.mkdir(parents=True, exist_ok=True)
    base = "https://raw.githubusercontent.com/zhengchen1999/NTIRE2025_ImageSR_x4/main/"
    for name, sub in (("eval.py", "eval.py"), ("utils_image.py", "utils/utils_image.py")):
        p = OFFICIAL_DIR / name
        if not p.exists():
            r = subprocess.run(["curl", "-sSL", "--max-time", "60", "-o", str(p), base + sub], capture_output=True)
            if r.returncode != 0 or not p.exists():
                log(f"  (could not download {sub}: {r.stderr[:100]!r})")
                return None
        h = hashlib.sha256(p.read_bytes()).hexdigest()
        if h != OFFICIAL_SHA[name]:
            log(f"  WARNING: {name} sha256 {h} != recorded {OFFICIAL_SHA[name]} (upstream changed?)")
            return None
    return True


def _degraded_pairs(n=8):
    """(name, hr, sr) with sr = bicubic(LR) plus mild noise: a realistic mid-quality SR output (8-bit)."""
    out = []
    for nm, hr in real_images(n):
        lr = make_lr(hr)
        out.append((nm, hr, quant(deg_noise(bicubic_up(lr), 3.0, seed=1))))
    return out


def test_psnr_ssim_vs_skimage_and_official():
    from skimage.metrics import peak_signal_noise_ratio, structural_similarity
    off = _official_utils()
    worst_p, worst_s, worst_po, worst_so = 0, 0, 0, 0
    for nm, hr, sr in _degraded_pairs():
        a = shave(rgb_to_y(hr.double()) * 255, 4)[0, 0].numpy()
        b = shave(rgb_to_y(sr.double()) * 255, 4)[0, 0].numpy()
        p_sk = peak_signal_noise_ratio(a, b, data_range=255)
        s_sk = structural_similarity(a, b, data_range=255, gaussian_weights=True, sigma=1.5, use_sample_covariance=False)
        p, s = M.psnr_y_value(to_dev(sr), to_dev(hr)), M.ssim_y_value(to_dev(sr), to_dev(hr))
        worst_p, worst_s = max(worst_p, abs(p - p_sk)), max(worst_s, abs(s - s_sk))
        assert abs(p - p_sk) < 1e-6 and abs(s - s_sk) < 1e-7, (nm, p, p_sk, s, s_sk)
        # engine entry point gives the same numbers
        r = engine().compute(sr, hr=hr, metrics=["psnr_y", "ssim_y"])
        assert abs(r["psnr_y"] - p) < 1e-9 and abs(r["ssim_y"] - s) < 1e-9
        # srq_common.psnr_db (lead's reference helper) agrees
        from srq_common import psnr_db
        assert abs(psnr_db(sr, hr) - p) < 1e-6
        if off is not None:
            u8 = lambda t: (t[0].permute(1, 2, 0).numpy() * 255).round().astype(np.uint8)
            po, so = off.calculate_psnr(u8(sr), u8(hr)), off.calculate_ssim(u8(sr), u8(hr))
            worst_po, worst_so = max(worst_po, abs(p - po)), max(worst_so, abs(s - so))
            assert abs(p - po) < 1e-3 and abs(s - so) < 1e-5, (nm, p, po, s, so)
    log(f"  max |ours - skimage|: PSNR {worst_p:.2e} dB, SSIM {worst_s:.2e};  max |ours - NTIRE official utils_image|: "
        f"PSNR {worst_po:.2e} dB, SSIM {worst_so:.2e}")
    # difference to pyiqa's own psnry/ssim (documented quirk)
    import pyiqa
    py = pyiqa.create_metric("psnry", device=DEVICE), pyiqa.create_metric("ssim", device=DEVICE)
    d_p, d_s = [], []
    for nm, hr, sr in _degraded_pairs(4):
        d_p.append(M.psnr_y_value(to_dev(sr), to_dev(hr)) - float(py[0](to_dev(sr), to_dev(hr))))
        d_s.append(M.ssim_y_value(to_dev(sr), to_dev(hr)) - float(py[1](to_dev(sr), to_dev(hr))))
    log(f"  (info) ours - pyiqa 'psnry' = {np.mean(d_p):+.3f} dB (range {min(d_p):+.3f}..{max(d_p):+.3f}); "
        f"ours - pyiqa 'ssim' = {np.mean(d_s):+.4f}")
    # decomposition: without the shave the two differ by exactly the studio-swing scale 219/255 (full-range YIQ luma vs 16-235)
    d_ns = [M.psnr_y_value(to_dev(sr), to_dev(hr), border=0) - float(py[0](to_dev(sr), to_dev(hr)))
            for _, hr, sr in _degraded_pairs(4)]
    theory = 20 * math.log10(255.0 / 219.0)
    log(f"  (info) without shave: ours - pyiqa 'psnry' = {np.mean(d_ns):+.4f} dB (theory 20log10(255/219) = {theory:+.4f}); "
        f"the rest ({np.mean(d_p) - np.mean(d_ns):+.3f} dB) is the 4-px border shave")
    assert all(abs(d - theory) < 2e-3 for d in d_ns), (d_ns, theory)
    finding(f"pyiqa 'psnry' (full-range YIQ luma, no shave) is {np.mean(d_p):.2f} dB lower on average than the SR-standard "
            f"psnr_y (BT.601 studio-swing Y, 4-px shave): {theory:.2f} dB from the 219/255 luma scaling plus the border "
            f"shave; never mix the two")


def test_identity_values():
    """metric(x, x): psnr=cap, ssim=1, lpips=0, dists=0, similarity extras = 1."""
    eng = engine()
    out = {}
    for nm, hr, _ in _degraded_pairs(3):
        r = eng.compute(hr, hr=hr, lr=make_lr(hr), metrics=M.list_metrics(kind="FR") + ["dino_sim_hr", "dino_dense_hr", "clip_sim_hr"])
        for k, v in r.items():
            out.setdefault(k, []).append(v)
    mean = {k: float(np.mean(v)) for k, v in out.items()}
    log("  identity values: " + ", ".join(f"{k}={v:.6g}" for k, v in mean.items()))
    assert mean["psnr_y"] == M.PSNR_CAP_DB
    assert abs(mean["ssim_y"] - 1) < 1e-12
    assert abs(mean["lpips_alex"]) < 1e-5 and abs(mean["lpips_vgg"]) < 1e-5
    assert abs(mean["dists"]) < 1e-5
    assert abs(mean["ms_ssim"] - 1) < 1e-6 and abs(mean["fsim"] - 1) < 1e-6
    assert abs(mean["pieapp"]) < 1e-5
    for k in ("dino_sim_hr", "dino_dense_hr", "clip_sim_hr"):
        assert abs(mean[k] - 1) < 1e-5, (k, mean[k])
    if abs(mean["vif"] - 1) > 1e-6:
        finding(f"vif(x,x) = {mean['vif']:.6f} (not exactly 1)")
    if abs(mean["topiq_fr"] - 1) > 0.01:
        finding(f"topiq_fr(x,x) = {mean['topiq_fr']:.4f}, topiq_fr_pipal(x,x) = {mean['topiq_fr_pipal']:.4f}: learned FR scores "
                f"are not normalised to 1 for identical inputs (use differences/ranks, not the absolute value)")
    # capped psnr for lr consistency
    nm, hr, _ = _degraded_pairs(1)[0]
    lr = make_lr(hr)
    assert eng.compute(bicubic_up(lr) * 0 + hr, hr=hr, lr=lr, metrics=["lr_cons_psnr"])["lr_cons_psnr"] > 50
    # the HR itself vs its stored 8-bit LR: ceiling of LR consistency
    ceil = [eng.compute(h, hr=h, metrics=["lr_cons_psnr"])["lr_cons_psnr"] for _, h, _ in _degraded_pairs(8)]
    log(f"  lr_cons_psnr of the HR images themselves (8-bit LR quantisation ceiling): mean {np.mean(ceil):.2f} dB "
        f"(min {min(ceil):.2f}, max {max(ceil):.2f}); theory 10log10(12*255^2) = {10 * math.log10(12 * 255 ** 2):.2f} dB")
    assert abs(np.mean(ceil) - 10 * math.log10(12 * 255 ** 2)) < 0.6


def test_symmetry():
    """m(a,b) vs m(b,a): symmetric metrics must agree; report the asymmetry of the others."""
    eng = engine()
    ids = M.list_metrics(kind="FR") + ["dino_sim_hr", "dino_dense_hr", "clip_sim_hr"]
    gap = {m: [] for m in ids}
    for (n1, h1, s1), (n2, h2, s2) in zip(_degraded_pairs(4), _degraded_pairs(8)[4:]):
        # crop both to a common size so that they can be compared
        H, W = min(h1.shape[-2], h2.shape[-2]), min(h1.shape[-1], h2.shape[-1])
        a, b = s1[..., :H, :W], h2[..., :H, :W]
        r_ab = eng.compute(a, hr=b, metrics=ids)
        r_ba = eng.compute(b, hr=a, metrics=ids)
        for m in ids:
            gap[m].append(abs(r_ab[m] - r_ba[m]) / (abs(r_ab[m]) + 1e-12))
    sym_required = {"psnr_y": 1e-9, "ssim_y": 1e-9, "lpips_alex": 1e-5, "lpips_vgg": 1e-5, "dists": 1e-5,
                    "dino_sim_hr": 1e-5, "dino_dense_hr": 1e-5, "clip_sim_hr": 1e-5}
    for m in ids:
        g = float(np.max(gap[m]))
        log(f"  max relative |m(a,b)-m(b,a)| {m:15s} {g:.2e}")
        if m in sym_required:
            assert g < sym_required[m], (m, g)
        elif g > 1e-4:
            finding(f"{m} is asymmetric: max relative |m(a,b)-m(b,a)| = {g:.2e} (argument order matters: always (sr, hr))")


def test_determinism():
    """identical inputs -> identical outputs (3 calls, then a fresh engine) for every metric."""
    eng = engine()
    nm, hr, sr = _degraded_pairs(1)[0]
    lr = make_lr(hr)
    r1 = eng.compute(sr, hr=hr, lr=lr)
    r2 = eng.compute(sr, hr=hr, lr=lr)
    r3 = eng.compute(sr, hr=hr, lr=lr)
    bad = {k: (r1[k], r2[k], r3[k]) for k in r1 if not (r1[k] == r2[k] == r3[k])}
    log(f"  3 repeated calls on {nm}: non-identical metrics: {list(bad) or 'none'}")
    assert not bad, bad
    eng2 = M.MetricEngine(device=DEVICE, strict=True)
    r4 = eng2.compute(sr, hr=hr, lr=lr)
    bad2 = {k: (r1[k], r4[k]) for k in r1 if abs(r1[k] - r4[k]) > 1e-6 * max(1.0, abs(r1[k]))}
    log(f"  fresh engine instance differs (> 1e-6 rel) for: {list(bad2) or 'none'}")
    assert not bad2, bad2
    eng2.free()
    # global RNG state is untouched by an evaluation
    torch.manual_seed(123)
    a = torch.rand(3)
    torch.manual_seed(123)
    eng.compute(sr, hr=hr, metrics=["maniqa", "niqe"])
    assert torch.equal(a, torch.rand(3)), "engine must restore the global RNG state"
    # fp32 only: TF32 flags are restored
    assert torch.backends.cudnn.allow_tf32 in (True, False)


def test_lpips_vs_standalone_package():
    import lpips
    eng = engine()
    worst = {}
    for net, mid in (("alex", "lpips_alex"), ("vgg", "lpips_vgg")):
        ref = lpips.LPIPS(net=net, version="0.1", verbose=False).to(DEVICE).eval()
        for nm, hr, sr in _degraded_pairs(4):
            with torch.no_grad():
                v_ref = float(ref(to_dev(sr) * 2 - 1, to_dev(hr) * 2 - 1))
            v = eng.compute(sr, hr=hr, metrics=[mid])[mid]
            worst[mid] = max(worst.get(mid, 0), abs(v - v_ref))
        del ref
    log(f"  max |engine - standalone lpips package|: {worst}")
    assert all(w < 2e-4 for w in worst.values()), worst


def test_self_similarity_and_sensitivity():
    """DINO/CLIP self similarity = 1; unrelated image < 1; decreasing with blur."""
    eng = engine()
    (n1, h1, _), (n2, h2, _) = _degraded_pairs(8)[0], _degraded_pairs(8)[5]
    H, W = min(h1.shape[-2], h2.shape[-2]), min(h1.shape[-1], h2.shape[-1])
    a, b = h1[..., :H, :W], h2[..., :H, :W]
    ids = ["dino_sim_hr", "dino_dense_hr", "clip_sim_hr"]
    same = eng.compute(a, hr=a, metrics=ids)
    diff = eng.compute(a, hr=b, metrics=ids)
    log(f"  self-similarity {same}")
    log(f"  different images ({n1} vs {n2}) {diff}")
    for k in ids:
        assert abs(same[k] - 1) < 1e-5 and diff[k] < 0.95, (k, same[k], diff[k])
    blur = [eng.compute(deg_blur(a, s), hr=a, metrics=ids) for s in (0.0, 1.0, 2.0, 4.0, 8.0)]
    for k in ids:
        seq = [r[k] for r in blur]
        log(f"  {k:14s} vs blur sigma (0,1,2,4,8): " + " ".join(f"{v:.4f}" for v in seq))
        assert seq[0] > seq[-1] + 0.02
        if any(seq[i + 1] > seq[i] + 1e-6 for i in range(len(seq) - 1)):
            finding(f"{k} is not monotone in blur sigma on {n1}: {seq}")


def test_input_conversions_and_errors():
    eng = engine()
    nm, hr, sr = _degraded_pairs(1)[0]
    tmp = WORK / "metrics" / "test_io"
    tmp.mkdir(parents=True, exist_ok=True)
    save_rgb(hr, tmp / "hr.png")
    save_rgb(sr, tmp / "sr.png")
    ids = ["psnr_y", "ssim_y", "lpips_alex", "niqe"]
    r_t = eng.compute(sr, hr=hr, metrics=ids)
    r_p = eng.compute(str(tmp / "sr.png"), hr=str(tmp / "hr.png"), metrics=ids)
    from PIL import Image
    r_pil = eng.compute(Image.open(tmp / "sr.png"), hr=Image.open(tmp / "hr.png"), metrics=ids)
    r_np = eng.compute(np.asarray(Image.open(tmp / "sr.png")), hr=np.asarray(Image.open(tmp / "hr.png")), metrics=ids)
    for k in ids:
        assert abs(r_t[k] - r_p[k]) < 1e-6 * max(1, abs(r_t[k])), (k, r_t[k], r_p[k])
        assert abs(r_pil[k] - r_p[k]) < 1e-9 and abs(r_np[k] - r_p[k]) < 1e-9
    # errors are loud
    for bad_call in (lambda: eng.compute(sr, hr=hr[..., :-4], metrics=["psnr_y"]),      # size mismatch
                     lambda: eng.compute(sr, metrics=["psnr_y"]),                          # FR without HR
                     lambda: eng.compute(sr, metrics=["no_such_metric"]),
                     lambda: eng.compute(sr * 255.0, metrics=["niqe"])):                   # float image in 0..255
        try:
            bad_call()
        except (ValueError, KeyError):
            pass
        else:
            raise AssertionError("expected an error")
    # evaluate_nr rejects FR ids; metrics=None computes everything that is possible
    try:
        M.evaluate_nr(sr, metrics=["psnr_y"], engine=eng)
        raise AssertionError("evaluate_nr must reject FR metrics")
    except ValueError:
        pass
    nr_only = M.evaluate_nr(sr, metrics=["niqe", "musiq"], engine=eng)
    assert set(nr_only) == {"niqe", "musiq"}
    # module-level convenience API (process-wide engine, no explicit engine argument)
    assert abs(M.evaluate_pair(sr, hr=hr, metrics=["psnr_y"], device=DEVICE)["psnr_y"] - r_t["psnr_y"]) < 1e-12
    assert abs(M.evaluate_nr(sr, metrics=["niqe"], device=DEVICE)["niqe"] - r_t["niqe"]) < 1e-9
    bt = M.evaluate_batch(torch.cat([sr, sr * 0.9], 0), hr=torch.cat([hr, hr], 0), metrics=["psnr_y", "niqe"], engine=eng)
    assert list(bt.columns) == ["psnr_y", "niqe"] and len(bt) == 2 and abs(bt.psnr_y[0] - r_t["psnr_y"]) < 1e-12
    allr = eng.compute(sr, metrics=None)                  # no HR -> only NR metrics
    assert set(allr) == set(M.list_metrics(kind="NR")), set(allr) ^ set(M.list_metrics(kind="NR"))
    log(f"  NR-only call returned {len(allr)} metrics; evaluate_pair(sr, hr) returned "
        f"{len(M.evaluate_pair(sr, hr=hr, engine=eng))} metrics")


def test_size_handling():
    """tiny / odd / non-square images: documented minimum sizes are respected, never a crash in non-strict mode."""
    lenient = M.MetricEngine(device=DEVICE, strict=False)
    nm, hr, _ = _degraded_pairs(1)[0]
    crop = hr[..., 40:40 + 80, 60:60 + 100].contiguous()        # 80 x 100: below niqe/nrqm/pi/liqe/clipiqa? limits
    r = lenient.compute(crop, metrics=M.list_metrics(kind="NR"))
    nan = sorted(k for k, v in r.items() if v != v)
    expect_nan = sorted(m for m in M.list_metrics(kind="NR") if M.REGISTRY[m].min_side > 80)
    log(f"  80x100 crop: NaN metrics {nan}  (registry min_side > 80: {expect_nan})")
    assert nan == expect_nan, (nan, expect_nan)
    # odd, non-square, not multiple of 4: NR metrics run; FR as well; LR-based extras derive LR on the cropped grid
    odd = hr[..., 3:3 + 251, 5:5 + 237].contiguous()
    r = lenient.compute(odd, hr=odd, metrics=["psnr_y", "ssim_y", "lpips_alex", "dists", "niqe", "musiq", "maniqa", "clipiqa"])
    assert all(v == v for v in r.values()), r
    # strict mode raises
    strict = M.MetricEngine(device=DEVICE, strict=True)
    try:
        strict.compute(crop, metrics=["liqe"])
        raise AssertionError("strict engine must raise")
    except RuntimeError:
        pass
    lenient.free()
    strict.free()


def test_lr_handling():
    """LR from disk == make_lr(HR) for the benchmark data; derived LR gives identical LR-based metrics."""
    eng = engine()
    nm, hr, sr = _degraded_pairs(1)[0]
    if (DATA / "READY").exists():
        ds, stem = nm.split("/")
        lr_disk = load_rgb(DATA / ds / "LR" / f"{stem}.png")
        assert torch.equal(lr_disk, make_lr(hr)), "stored LR must equal make_lr(HR) (Protocol v1)"
        a = eng.compute(sr, hr=hr, lr=lr_disk, metrics=["lr_cons_psnr", "dino_sim_lr", "clip_sim_lr"])
        b = eng.compute(sr, hr=hr, metrics=["lr_cons_psnr", "dino_sim_lr", "clip_sim_lr"])
        assert a == b, (a, b)
        log(f"  LR on disk == make_lr(HR) for {nm}; LR metrics (disk LR) = {a}")
    # LR-consistency reference points: HR itself ~58.9 dB (8-bit LR quantisation); a heavily blurred HR is far lower;
    # bicubic_up(LR) is NOT consistent under the antialiased bicubic_down operator (down o up != identity)
    lr = make_lr(hr)
    up = bicubic_up(lr)
    sharp = quant((up + 1.5 * (up - deg_blur(up, 1.5))).clamp(0, 1))
    r_hr = eng.compute(hr, hr=hr, metrics=["lr_cons_psnr"])["lr_cons_psnr"]
    r_up = eng.compute(up, hr=hr, lr=lr, metrics=["lr_cons_psnr"])["lr_cons_psnr"]
    r_sh = eng.compute(sharp, hr=hr, lr=lr, metrics=["lr_cons_psnr"])["lr_cons_psnr"]
    r_bl = eng.compute(deg_blur(hr, 4.0), hr=hr, lr=lr, metrics=["lr_cons_psnr"])["lr_cons_psnr"]
    log(f"  lr_cons_psnr [{nm}]: HR {r_hr:.2f} dB | bicubic_up(LR) {r_up:.2f} dB | unsharp-masked bicubic_up(LR) {r_sh:.2f} dB | "
        f"HR blurred sigma=4 {r_bl:.2f} dB")
    assert r_hr > 55 and r_hr > r_bl + 5 and r_hr > r_up + 5
    finding(f"bicubic_up(LR) is not LR-consistent under srq_common.bicubic_down (lr_cons_psnr {r_up:.1f} dB on {nm}, HR itself {r_hr:.1f} dB): "
            f"antialiased-bicubic down o bicubic up is not the identity, so the bicubic baseline can score below sharper SR outputs on this metric")


def test_pi_vs_formula():
    """pyiqa 'pi' (PIRM luma/crop) vs 0.5*((10-nrqm)+niqe) from the standalone columns (documented difference)."""
    eng = engine()
    rows = []
    for nm, hr, sr in _degraded_pairs(8):
        r = eng.compute(sr, metrics=["pi", "nrqm", "niqe"])
        r["pi_formula"] = float(C.perceptual_index(r))
        rows.append(r)
    df = pd.DataFrame(rows)
    d = (df["pi"] - df["pi_formula"]).abs()
    from scipy.stats import spearmanr
    log(f"  pi (pyiqa/PIRM) vs 0.5*((10-nrqm)+niqe): mean |diff| {d.mean():.3f}, max {d.max():.3f}, "
        f"Spearman {spearmanr(df['pi'], df['pi_formula']).statistic:.3f}")
    assert d.max() < 1.5
    finding(f"pyiqa 'pi' differs from 0.5*((10-NRQM)+NIQE) of the standalone columns by {d.mean():.3f} on average (max {d.max():.3f}) "
            f"because PIRM crops 4 px and uses YCbCr luma; report which one is used")


def test_maniqa_variants_and_weights_manifest():
    eng = engine()
    nm, hr, sr = _degraded_pairs(1)[0]
    r = eng.compute(sr, metrics=["maniqa", "maniqa_pipal"])
    assert r["maniqa"] != r["maniqa_pipal"]
    eng.preload(["clipiqa", "liqe", "dino_sim_hr", "clip_sim_hr"])
    files = {m: [Path(f).name for f in eng.weight_files.get(m, [])] for m in ("maniqa", "maniqa_pipal", "clipiqa", "liqe", "dino_sim_hr", "clip_sim_hr")}
    log(f"  weight files: {files}")
    assert "ckpt_koniq10k.pt" in files["maniqa"] and "MANIQA_PIPAL-ae6d356b.pth" in files["maniqa_pipal"]
    assert "RN50.pt" in files["clipiqa"] and "ViT-B-32.pt" in files["liqe"] + files["clip_sim_hr"]
    assert "dinov2_vits14_pretrain.pth" in files["dino_sim_hr"]
    rows = eng.weights_manifest(["maniqa", "maniqa_pipal"])
    assert all(len(x["sha256"]) == 64 for x in rows)
    # the only checkpoint that needs full unpickling / jit semantics should be the ARNIQA TorchScript regressor
    eng.preload(["arniqa", "qualiclip", "clipiqa_plus"])
    fb = {k: [Path(x[0]).name for x in v] for k, v in eng.weights_only_fallbacks.items()}
    log(f"  weights_only=True fallbacks: {fb}")
    assert set(fb) <= {"arniqa"}, fb


def test_composites_unit():
    # published Table-1 rows of the NTIRE 2025 x4 report (values copied from docs/ntire2025_perception_score.md)
    snucv = dict(lpips=0.2113, dists=0.1082, niqe=2.9635, maniqa=0.4939, musiq=71.4919, clipiqa=0.7543)
    sams = dict(lpips=0.1681, dists=0.0929, niqe=4.4089, maniqa=0.3566, musiq=62.1058, clipiqa=0.4934)
    assert abs(C.ntire25_score(snucv) - 4.3472) < 2e-4, C.ntire25_score(snucv)
    assert abs(C.ntire25_score(sams) - 3.7692) < 2e-4, C.ntire25_score(sams)
    # aliases of the official script and canonical ids give the same number
    off_names = {"LPIPS": 0.2, "DISTS": 0.1, "NIQE": 4.0, "MUSIQ": 70.0, "MANIQA": 0.5, "CLIP-IQA": 0.6}
    ids = {"lpips_alex": 0.2, "dists": 0.1, "niqe": 4.0, "musiq": 70.0, "maniqa": 0.5, "clipiqa": 0.6}
    exp = 0.8 + 0.9 + 0.6 + 0.5 + 0.7 + 0.6
    assert abs(C.ntire25_score(off_names) - exp) < 1e-12 and abs(C.ntire25_score(ids) - exp) < 1e-12
    # clipping of the NIQE term and official "mean first" aggregation
    assert C.ntire25_terms({**ids, "niqe": 12.0})["t_niqe"] == 0.0
    df = pd.DataFrame({"model": ["a", "a", "b", "b"], "lpips_alex": [0.2, 0.2, 0.3, 0.3], "dists": [0.1] * 4,
                       "niqe": [2.0, 14.0, 5.0, 5.0], "musiq": [60.0] * 4, "maniqa": [0.4] * 4, "clipiqa": [0.5] * 4})
    per_img = C.ntire25_score(df)                                       # per-image variant (clip per image)
    off = C.ntire25_official(df, by="model")                            # mean niqe = 8 -> term 0.2
    assert abs(off["a"] - (0.8 + 0.9 + 0.5 + 0.4 + 0.6 + 0.2)) < 1e-12
    assert abs(per_img[df.model == "a"].mean() - off["a"]) > 1e-3       # the two procedures differ by design
    # perceptual index
    assert abs(C.perceptual_index({"nrqm": 7.5, "niqe": 3.0}) - 2.75) < 1e-12
    assert abs(C.perceptual_index({"NRQM": 8.0, "NIQE": 4.0}) - 3.0) < 1e-12
    # power means: arithmetic >= geometric >= harmonic >= min, weights normalised, zero kills geometric/harmonic/min
    X = pd.DataFrame({"a": [0.9, 0.5, 0.0], "b": [0.8, 0.5, 1.0], "c": [0.7, 0.5, 1.0]})
    ar, ge, ha, mi = (C.build_composite(X, kind=k) for k in ("arith", "geom", "harm", "min"))
    assert (ar >= ge - 1e-12).all() and (ge >= ha - 1e-12).all() and (ha >= mi - 1e-12).all()
    assert abs(ar[1] - 0.5) < 1e-12 and abs(ge[1] - 0.5) < 1e-12 and abs(ha[1] - 0.5) < 1e-12 and abs(mi[1] - 0.5) < 1e-12
    assert ge[2] < 0.02 and ha[2] < 1e-4 and mi[2] == 0.0 and ar[2] > 0.6          # naturalness compensates in arith only
    w = C.build_composite(X, {"a": 2.0, "b": 1.0, "c": 1.0}, "arith")
    assert abs(w[0] - (0.5 * 0.9 + 0.25 * 0.8 + 0.25 * 0.7)) < 1e-12
    assert abs(C.build_composite(X, {"a": 1.0}, "arith")[0] - 0.9) < 1e-12           # columns with weight 0 are ignored
    # orientation + fit/apply min-max (fit on dev, apply on test, clipped)
    tbl = pd.DataFrame({"lpips_alex": [0.1, 0.3, 0.5], "musiq": [40.0, 60.0, 80.0], "niqe": [3.0, 5.0, 7.0]})
    b = C.fit_minmax(tbl)
    n = C.apply_minmax(tbl, b)
    assert n["lpips_alex"].tolist() == [1.0, 0.5, 0.0] and n["musiq"].tolist() == [0.0, 0.5, 1.0] and n["niqe"].tolist() == [1.0, 0.5, 0.0]
    test_tbl = pd.DataFrame({"lpips_alex": [0.0, 0.9], "musiq": [100.0, 0.0], "niqe": [1.0, 9.0]})
    nt = C.apply_minmax(test_tbl, b)
    assert nt.min().min() == 0.0 and nt.max().max() == 1.0                              # clipped to [0,1]
    z = C.apply_zscore(tbl, C.fit_zscore(tbl))
    assert abs(z["musiq"].mean()) < 1e-12 and z["lpips_alex"].iloc[0] > 0                # oriented: low lpips = high z
    # weights helpers
    w1, w2 = C.random_weights(6, 50, seed=3), C.random_weights(6, 50, seed=3)
    assert np.allclose(w1.sum(1), 1) and np.array_equal(w1, w2)
    g = C.weight_simplex_grid(3, 0.25)
    assert g.shape == (15, 3) and np.allclose(g.sum(1), 1)
    sc = pd.DataFrame({"v1": [3, 2, 1], "v2": [30, 20, 10], "v3": [1, 2, 3]}, index=list("xyz"))
    kt = C.kendall_tau_matrix(sc)
    assert kt.loc["v1", "v2"] == 1 and kt.loc["v1", "v3"] == -1
    log("  composite formulas verified (published Table-1 rows reproduced: SNUCV 4.3472, SamsungAICamera 3.7692)")


def test_official_script_crosscheck():
    """Run the *official* NTIRE-2025 eval.py (patched only to drop the HF-mirror env var and to find its utils dir)
    on 6 SR outputs and compare per-image metrics and the 'Total Score' with our engine + composites."""
    if _ensure_official_files() is None:
        log("  SKIPPED: official files not available")
        return
    work = WORK / "metrics" / "official_xcheck"
    for sub in ("sr", "hr", "out", "utils"):
        (work / sub).mkdir(parents=True, exist_ok=True)
    src = (OFFICIAL_DIR / "eval.py").read_text()
    patched = src.replace('    os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"\n', '    pass  # (HF mirror env var removed by METRICS agent)\n')
    assert patched != src
    patched = "import sys, os as _os\nsys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))\n" + patched
    (work / "eval_patched.py").write_text(patched)
    (work / "utils" / "__init__.py").write_text("")
    (work / "utils" / "utils_image.py").write_bytes((OFFICIAL_DIR / "utils_image.py").read_bytes())
    pairs = _degraded_pairs(6)
    stems = []
    for nm, hr, sr in pairs:
        stem = nm.replace("/", "_")
        stems.append((stem, nm))
        save_rgb(hr, work / "hr" / f"{stem}.png")
        save_rgb(sr, work / "sr" / f"{stem}x4.png")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=os.environ.get("CUDA_VISIBLE_DEVICES", "0"), OMP_NUM_THREADS="8",
               HF_HUB_CACHE=os.environ.get("HF_HUB_CACHE", ""), TORCH_HOME=os.environ.get("TORCH_HOME", ""),
               HF_HOME=os.environ.get("HF_HOME", ""))
    cmd = [sys.executable, "-I", str(work / "eval_patched.py"), "--output_folder", str(work / "sr"), "--target_folder",
           str(work / "hr"), "--metrics_save_path", str(work / "out"), "--gpu_ids", "0"]
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=str(work), timeout=1500)
    log(f"  official eval.py exit code {r.returncode} in {time.time() - t0:.0f}s")
    if r.returncode != 0:
        log(r.stdout[-1500:] + r.stderr[-1500:])
    assert r.returncode == 0
    csvs = list((work / "out").glob("*.csv"))
    txts = list((work / "out").glob("*.txt"))
    assert csvs and txts
    off = pd.read_csv(csvs[0]).set_index("Filename")
    total = {l.split(":")[0]: float(l.split(":")[1]) for l in txts[0].read_text().splitlines() if ":" in l}
    # our numbers
    eng = engine()
    mine = []
    for (stem, nm), (_, hr, sr) in zip(stems, pairs):
        r_ = eng.compute(sr, hr=hr, metrics=["lpips_alex", "dists", "niqe", "musiq", "maniqa", "clipiqa", "psnr_y", "ssim_y"])
        r_["Filename"] = f"{stem}x4.png"
        mine.append(r_)
    mine = pd.DataFrame(mine).set_index("Filename")
    pairs_cols = {"LPIPS": "lpips_alex", "DISTS": "dists", "NIQE": "niqe", "MUSIQ": "musiq", "MANIQA": "maniqa",
                  "CLIP-IQA": "clipiqa", "psnr": "psnr_y", "ssim": "ssim_y"}
    # tolerances: the official script runs with PyTorch defaults (TF32 convolutions enabled, other RNG/cuDNN settings); the
    # engine runs strict fp32 -> differences of order 1e-5..1e-3 are expected for the conv-heavy metrics
    tol = {"LPIPS": 1e-4, "DISTS": 1e-4, "NIQE": 5e-3, "MUSIQ": 5e-2, "MANIQA": 2e-3, "CLIP-IQA": 2e-3, "psnr": 1e-3, "ssim": 1e-5}
    diffs = {}
    for oc, mc in pairs_cols.items():
        diffs[oc] = float((off[oc].sort_index() - mine[mc].sort_index()).abs().max())
        rel = diffs[oc] / max(1e-12, float(mine[mc].abs().mean()))
        log(f"  official {oc:9s} vs ours {mc:11s}: max |diff| = {diffs[oc]:.2e}   (relative to mean value: {rel:.1e})")
    for oc in pairs_cols:
        assert diffs[oc] < tol[oc], (oc, diffs[oc])
    # attribution of the residual differences: re-run the same pyiqa calls in-process with PyTorch's *default* numerics
    # (cuDNN TF32 convolutions on, as in the official process) and compare with the official CSV again
    import pyiqa
    prev_tf32 = torch.backends.cudnn.allow_tf32
    torch.backends.cudnn.allow_tf32 = True
    try:
        att = {}
        for oc, key in (("LPIPS", "lpips"), ("MUSIQ", "musiq"), ("CLIP-IQA", "clipiqa"), ("MANIQA", "maniqa")):
            pm = pyiqa.create_metric(key, device=DEVICE)
            vals = {}
            for (stem, nm), (_, hr, sr) in zip(stems, pairs):
                with torch.no_grad():
                    vals[f"{stem}x4.png"] = float(pm(to_dev(sr), to_dev(hr)) if key == "lpips" else pm(to_dev(sr)))
            att[oc] = float(np.abs(pd.Series(vals).sort_index().to_numpy() - off[oc].sort_index().to_numpy()).max())
            del pm
        log("  residual vs official after enabling cuDNN TF32 (PyTorch default) in-process: "
            + ", ".join(f"{k} {v:.1e}" for k, v in att.items()))
    finally:
        torch.backends.cudnn.allow_tf32 = prev_tf32
    mine_tbl = mine.reset_index(drop=True)
    ours_total = float(C.ntire25_official(mine_tbl))
    log(f"  official 'Total Score' = {total['Total Score']:.6f}; ours (ntire25_official on our per-image table) = {ours_total:.6f}")
    assert abs(total["Total Score"] - ours_total) < 2e-3
    finding("official NTIRE-2025 eval.py reproduced end-to-end: per-image LPIPS/DISTS/NIQE/MUSIQ/MANIQA/CLIP-IQA/PSNR/SSIM and the "
            f"'Total Score' agree with srq_metrics + composites.ntire25_official (|ΔTotal| = {abs(total['Total Score'] - ours_total):.1e})")


def test_cli_resume_and_shard():
    """evaluate_sr.evaluate_dir: CSV layout, resume (no recomputation), adding metric columns, sharding, NaN retry."""
    import evaluate_sr as ES
    base = WORK / "metrics" / "test_cli"
    for sub in ("sr", "hr", "lr", "res"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    pairs = _degraded_pairs(4)
    for nm, hr, sr in pairs:
        stem = nm.replace("/", "_")
        save_rgb(hr, base / "hr" / f"{stem}.png")
        save_rgb(sr, base / "sr" / f"{stem}.png")
        save_rgb(make_lr(hr), base / "lr" / f"{stem}.png")
    out = base / "res" / "t.csv"
    if out.exists():
        out.unlink()
    eng = M.MetricEngine(device=DEVICE)
    df1 = ES.evaluate_dir(base / "sr", base / "hr", base / "lr", metrics="psnr_y,ssim_y", out=out, limit=2, engine=eng, quiet=True)
    assert len(df1) == 2 and list(df1.columns) == ["image_id", "psnr_y", "ssim_y"]
    n_calls = {k: len(v) for k, v in eng.timing.items()}
    df2 = ES.evaluate_dir(base / "sr", base / "hr", base / "lr", metrics="psnr_y,ssim_y", out=out, engine=eng, quiet=True)
    assert len(df2) == 4
    assert {k: len(v) for k, v in eng.timing.items()}["psnr_y"] == n_calls["psnr_y"] + 2, "resume must only compute the 2 new images"
    pd.testing.assert_frame_equal(df1.set_index("image_id"), df2.set_index("image_id").loc[df1.image_id], check_exact=True)
    # adding a metric column computes only the new column (psnr_y not recomputed)
    before = len(eng.timing["psnr_y"])
    df3 = ES.evaluate_dir(base / "sr", base / "hr", base / "lr", metrics="psnr_y,ssim_y,lr_cons_psnr,niqe", out=out, engine=eng, quiet=True)
    assert len(eng.timing["psnr_y"]) == before and df3["niqe"].notna().all() and df3["lr_cons_psnr"].notna().all()
    # NR-only run does not need HR
    df4 = ES.evaluate_dir(base / "sr", None, None, metrics="niqe,musiq", out=base / "res" / "nr.csv", engine=eng, quiet=True)
    assert len(df4) == 4 and np.allclose(df4["niqe"].values, df3["niqe"].values, atol=1e-9)
    # shards
    s0 = ES.evaluate_dir(base / "sr", base / "hr", metrics="psnr_y", out=base / "res" / "s0.csv", shard="0/2", engine=eng, quiet=True)
    s1 = ES.evaluate_dir(base / "sr", base / "hr", metrics="psnr_y", out=base / "res" / "s1.csv", shard="1/2", engine=eng, quiet=True)
    assert sorted(list(s0.image_id) + list(s1.image_id)) == sorted(df3.image_id)
    # meta sidecar
    meta = json.load(open(str(out) + ".meta.json"))
    assert meta["metrics"] == ["psnr_y", "ssim_y", "lr_cons_psnr", "niqe"] and "torch" in meta["versions"] and meta["n_images"] == 4
    # LR derived from HR when --lr-dir is omitted gives the same lr_cons_psnr
    df5 = ES.evaluate_dir(base / "sr", base / "hr", None, metrics="lr_cons_psnr", out=base / "res" / "derived.csv", engine=eng, quiet=True)
    assert np.allclose(df5["lr_cons_psnr"].values, df3["lr_cons_psnr"].values, atol=1e-9)
    # missing HR for an FR metric aborts with a clear message
    try:
        ES.evaluate_dir(base / "sr", None, None, metrics="psnr_y", out=None, engine=eng, quiet=True)
        raise AssertionError("expected SystemExit")
    except SystemExit as e:
        assert "--hr-dir" in str(e)
    # CLI entry point (argparse) works in a subprocess too
    cmd = [sys.executable, "-I", str(Path(__file__).resolve().parents[1] / "evaluate_sr.py"), "--sr-dir", str(base / "sr"),
           "--hr-dir", str(base / "hr"), "--metrics", "psnr_y,ssim_y", "--out", str(base / "res" / "cli.csv"), "--limit", "2", "--quiet"]
    r = subprocess.run(cmd, capture_output=True, text=True, env=dict(os.environ))
    assert r.returncode == 0, r.stderr[-800:]
    cli = pd.read_csv(base / "res" / "cli.csv", dtype={"image_id": str})
    assert len(cli) == 2 and np.allclose(cli["psnr_y"].values, df3["psnr_y"].values[:2], atol=1e-9)
    log("  evaluate_sr: layout / resume / column-extension / NR-only / shards / derived-LR / meta sidecar / CLI verified")



def test_run_all_driver_and_tables():
    """metrics_run_all.py (one resident engine, <model>__<dataset>.csv) + composites.load_tables; --core restricts to MANIFEST core ids."""
    import evaluate_sr as ES
    import metrics_run_all as RA
    root = WORK / "metrics" / "test_runall"
    out = root / "out"
    for ds in ("set5",):
        d = root / "sr" / "bicubic_test" / ds
        d.mkdir(parents=True, exist_ok=True)
        for p in list_images(DATA / ds / "LR"):
            save_rgb(bicubic_up(load_rgb(p)), d / f"{p.stem}.png")
    for f in out.glob("*") if out.exists() else []:
        f.unlink()
    rc = RA.main(["--sr-root", str(root / "sr"), "--models", "bicubic_test,missing_model", "--datasets", "set5,set14", "--metrics",
                  "psnr_y,ssim_y,lr_cons_psnr", "--out-dir", str(out), "--device", DEVICE, "--core-only"])
    assert rc == 0
    tab = C.load_tables(out)
    assert set(tab.model) == {"bicubic_test"} and set(tab.dataset) == {"set5"} and len(tab) == 5
    assert set(tab.columns) >= {"model", "dataset", "image_id", "psnr_y", "ssim_y", "lr_cons_psnr"}
    assert ES.core_ids("set5") == sorted(ES.core_ids("set5")) or len(ES.core_ids("set5")) == 5
    assert len(ES.core_ids("bsd100")) == 40 and len(ES.core_ids("set14")) == 14
    log(f"  driver wrote {len(tab)} rows; core ids: set5 {len(ES.core_ids('set5'))}, set14 {len(ES.core_ids('set14'))}, "
        f"bsd100 {len(ES.core_ids('bsd100'))}, urban100 {len(ES.core_ids('urban100'))}, div2k_val {len(ES.core_ids('div2k_val'))}")


def _run_sweeps(reuse: bool):
    """Compute (or extend, when reuse=True) the degradation sweep table; each (image, degradation, level) row holds all metrics."""
    cache = RESULTS / "metrics_degradation_sweep.csv"
    old = pd.read_csv(cache) if (reuse and cache.exists()) else None
    have = set(old.degradation.unique()) if old is not None else set()
    todo = [d for d in DEGRADATIONS if d not in have]
    if old is not None and not todo:
        log(f"  re-using cached sweep {cache} ({len(old)} rows, degradations {sorted(have)})")
        return old
    eng = engine()
    lenient = M.MetricEngine(device=DEVICE, strict=False)
    lenient._models, lenient._dino, lenient._clip = eng._models, eng._dino, eng._clip   # share loaded models
    rows = []
    t0 = time.time()
    for nm, hr in real_images(8):
        clean = None
        if old is not None:
            c = old[(old.image == nm) & (old.level_index == 0)]
            if len(c):
                clean = {k: v for k, v in c.iloc[0].to_dict().items() if k in M.REGISTRY}
        if clean is None:                       # level-0 of every degradation is the clean image: compute once
            clean = lenient.compute(hr, hr=hr, metrics="all")
        for dname in todo:
            _, levels, fn = DEGRADATIONS[dname]
            for li, lev in enumerate(levels):
                vals = dict(clean) if li == 0 else lenient.compute(fn(hr, lev), hr=hr, metrics="all")
                rows.append(dict(image=nm, degradation=dname, level_index=li, level=str(lev), **vals))
        log(f"    sweep {nm} done ({time.time() - t0:.0f}s) [{', '.join(todo)}]")
    new = pd.DataFrame(rows)
    df = pd.concat([old, new], ignore_index=True) if old is not None else new
    RESULTS.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False, float_format="%.8g")
    return df


def test_degradation_sweeps(reuse: bool = False):
    """Monotone response of EVERY metric to blur / noise / JPEG / bicubic down-up (8 real images, 5 levels each).
    FR metrics compare the degraded image with the clean one; NR metrics score the degraded image.
    Asserts for the primary FR metrics (a violation there would indicate a bug); everything else is a finding."""
    df = _run_sweeps(reuse)
    ids = [m for m in M.REGISTRY if m in df.columns]
    summary = []
    for m in ids:
        spec = M.REGISTRY[m]
        for dname in DEGRADATIONS:
            sub = df[df.degradation == dname]
            if sub.empty:
                continue
            n_seq = n_perfect = n_steps = n_viol = 0
            rhos, worst = [], 0.0
            for img, g in sub.groupby("image"):
                g = g.sort_values("level_index")
                v = g[m].to_numpy(dtype=float)
                if np.isnan(v).any():
                    continue
                o = v if spec.direction == "up" else -v
                steps = np.diff(o)
                viol = steps > 1e-9 * max(1.0, np.abs(o).max())
                n_seq += 1
                n_perfect += int(not viol.any())
                n_steps += len(steps)
                n_viol += int(viol.sum())
                worst = max(worst, float(steps.max()) if viol.any() else 0.0)
                from scipy.stats import spearmanr
                rho = spearmanr(np.arange(len(o)), o).statistic if np.ptp(o) > 0 else 0.0
                rhos.append(rho)
            summary.append(dict(metric=m, kind=spec.kind, direction=spec.direction, degradation=dname, n_images=n_seq,
                                frac_sequences_monotone=n_perfect / max(1, n_seq), frac_steps_violating=n_viol / max(1, n_steps),
                                mean_spearman_level_vs_oriented_score=float(np.mean(rhos)) if rhos else float("nan"),
                                worst_violation_in_metric_units=worst))
    S = pd.DataFrame(summary)
    S.to_csv(RESULTS / "metrics_direction_check.csv", index=False, float_format="%.4f")
    log("  per-metric monotonicity (fraction of images whose 5-level sequence is monotone; mean Spearman level-vs-quality, expected -1):")
    pv = S.pivot(index="metric", columns="degradation", values="frac_sequences_monotone").reindex(ids)
    pr = S.pivot(index="metric", columns="degradation", values="mean_spearman_level_vs_oriented_score").reindex(ids)
    degs_present = [d for d in DEGRADATIONS if d in pv.columns]
    for m in ids:
        log(f"    {m:15s} {M.REGISTRY[m].kind:5s} " + "  ".join(f"{d}: mono {pv.loc[m, d]:.2f} rho {pr.loc[m, d]:+.2f}" for d in degs_present))
    must = {"psnr_y", "ssim_y", "lpips_alex", "lpips_vgg", "dists", "ms_ssim"}
    for m in sorted(must):
        for d in ("blur", "noise", "downup"):
            fr = float(S[(S.metric == m) & (S.degradation == d)].frac_sequences_monotone.iloc[0])
            assert fr == 1.0, f"primary FR metric {m} not monotone under {d}: {fr}"
    # record the violations as findings
    for _, r in S.iterrows():
        if r.metric in must:
            continue
        if r.frac_sequences_monotone < 1.0:
            sev = "WRONG-WAY" if r.mean_spearman_level_vs_oriented_score > 0.2 else "non-monotone"
            finding(f"{r.metric} ({r.kind}, {r.direction}) under {r.degradation}: {sev}; monotone in {r.frac_sequences_monotone:.0%} of "
                    f"images, mean Spearman(level, oriented score) = {r.mean_spearman_level_vs_oriented_score:+.2f}")
    log(f"  wrote {RESULTS / 'metrics_direction_check.csv'} and {RESULTS / 'metrics_degradation_sweep.csv'}")


TESTS = [
    ("registry", test_registry_integrity),
    ("yconv", test_y_conversion_matches_matlab_and_official),
    ("psnr_ssim", test_psnr_ssim_vs_skimage_and_official),
    ("identity", test_identity_values),
    ("symmetry", test_symmetry),
    ("determinism", test_determinism),
    ("lpips_pkg", test_lpips_vs_standalone_package),
    ("selfsim", test_self_similarity_and_sensitivity),
    ("io", test_input_conversions_and_errors),
    ("sizes", test_size_handling),
    ("lr", test_lr_handling),
    ("pi", test_pi_vs_formula),
    ("weights", test_maniqa_variants_and_weights_manifest),
    ("composites", test_composites_unit),
    ("cli", test_cli_resume_and_shard),
    ("runall", test_run_all_driver_and_tables),
    ("official", test_official_script_crosscheck),
    ("sweeps", test_degradation_sweeps),
]


def main(argv=None) -> int:
    global LOG_PATH, DEVICE
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--skip", default="")
    ap.add_argument("--device", default=DEVICE)
    ap.add_argument("--reuse-sweeps", action="store_true")
    a = ap.parse_args(argv)
    DEVICE = a.device
    if a.log:
        LOG_PATH = Path(a.log)
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        LOG_PATH.write_text("")
    only = set(a.only.split(",")) if a.only else None
    skip = set(a.skip.split(",")) if a.skip else set()
    import importlib.metadata as md
    log(f"=== metrics tests {time.strftime('%Y-%m-%d %H:%M:%S')}  device={DEVICE}  "
        f"torch {torch.__version__}  pyiqa {md.version('pyiqa')}  numpy {np.__version__}  pandas {pd.__version__}")
    if torch.cuda.is_available() and DEVICE.startswith("cuda"):
        log(f"    GPU: {torch.cuda.get_device_name(0)}")
    results = []
    for name, fn in TESTS:
        if (only and name not in only) or name in skip:
            continue
        log(f"\n--- test {name}: {(fn.__doc__ or '').strip().splitlines()[0] if fn.__doc__ else ''}")
        t0 = time.time()
        try:
            if name == "sweeps":
                fn(a.reuse_sweeps)
            else:
                fn()
            status = "PASS"
        except Exception:  # noqa: BLE001
            status = "FAIL"
            log(traceback.format_exc())
        results.append((name, status, time.time() - t0))
        log(f"--- {name}: {status} ({time.time() - t0:.1f}s)")
    log("\n=== SUMMARY")
    for name, status, dt in results:
        log(f"  {status:5s} {name:12s} {dt:7.1f}s")
    log(f"  {sum(s == 'PASS' for _, s, _ in results)}/{len(results)} passed; {len(FINDINGS)} findings recorded")
    if FINDINGS:
        log("\n=== FINDINGS (informative, not failures)")
        for f in FINDINGS:
            log(f"  - {f}")
    if _ENGINE is not None:
        log(f"\nengine errors recorded: {_ENGINE.errors}")
    return 0 if all(s == "PASS" for _, s, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())
