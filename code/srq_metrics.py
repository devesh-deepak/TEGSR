"""srq_metrics.py -- the single metric engine for the SR-quality study (METRICS agent).

Every number in the paper must come from this module (directly, or via ``evaluate_sr.py`` / ``composites.py``).

Public API
----------
``REGISTRY``            ordered dict  metric id -> :class:`MetricSpec` (direction, range, weights, training data, ...)
``list_metrics(...)``   ids by kind / tier / group
``MetricEngine``        lazy-loading evaluator (one image pair at a time, fp32, deterministic)
``evaluate_pair(sr, hr=None, lr=None, metrics=None)``   -> {metric_id: float}
``evaluate_nr(img, metrics=None)``                       -> {metric_id: float}   (no-reference metrics only)
``evaluate_batch(srs, hrs, lrs, metrics)``                -> DataFrame, one row per image (sequential, batch size 1)
``orient(mid, value)``  multiply by -1 for lower-is-better metrics (so that "higher = better" everywhere)

Conventions (Evaluation Protocol v1, see docs/PROJECT_BRIEF.md)
----------------------------------------------------------------
* images: float32 ``[1,3,H,W]`` RGB in [0,1] (from 8-bit PNG: exact k/255).  SR output has exactly the HR size.
* FR metrics compare ``sr`` (distorted) against ``hr`` (reference).  ``psnr_y``/``ssim_y`` use the standard SR
  convention (BT.601 studio-swing Y, 4-px border shave); all other metrics see the full RGB image, no shave.
* pyiqa metrics are used with their *default* configuration (the same calls as the official NTIRE-2025 x4 SR
  evaluation script for lpips/dists/niqe/musiq/maniqa/clipiqa), except where a registry note says otherwise.
* fp32 everywhere (TF32 disabled), cuDNN deterministic, RNGs re-seeded per call (state restored afterwards).
* Failures never crash a batch: ``MetricEngine(strict=False)`` returns ``nan`` and records the reason in
  ``engine.errors``; ``strict=True`` raises.

Weights cache
-------------
The project rules forbid writing into ``~/.cache``.  On first use this module builds an *overlay* cache under
``$SCR/work/metrics/cache`` that symlinks every already-cached weight (read-only use) and makes it the torch-hub /
HuggingFace cache for this process; anything that has to be downloaded lands in the overlay, not in ``~/.cache``.
``torch.load`` calls issued while building a metric are forced to ``weights_only=True`` first; if a vetted cached
checkpoint needs full unpickling the fallback is logged in ``engine.weights_only_fallbacks``.
"""
from __future__ import annotations

import contextlib
import dataclasses
import io
import logging
import math
import os
import random
import sys
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))  # python -I does not add the script dir
from srq_common import (RESULTS, SCALE, WORK, bicubic_down, bicubic_up, crop_to_multiple, load_rgb, make_lr,  # noqa: E402
                        rgb_to_y, sha256_file, shave)

__all__ = [
    "REGISTRY", "MetricSpec", "MetricEngine", "list_metrics", "get_engine", "evaluate_pair", "evaluate_nr", "evaluate_batch",
    "orient", "higher_is_better", "protocol_crop", "to_tensor", "psnr_y_value", "ssim_y_value", "PSNR_CAP_DB",
    "CORE_IDS", "setup_cache_overlay", "ENGINE_VERSION",
]

ENGINE_VERSION = "1.0"
PSNR_CAP_DB = 100.0          # psnr_y / lr_cons_psnr are capped here (identical images -> 100 dB instead of inf)
DINO_RES = 448               # DINOv2 input resolution (both images are squashed to DINO_RES x DINO_RES)
CLIP_RES = 224               # CLIP input resolution (squash, no centre crop)

# --------------------------------------------------------------------------------------------------
# 0. Cache overlay (never write to ~/.cache)
# --------------------------------------------------------------------------------------------------
CACHE_ROOT = WORK / "metrics" / "cache"
_REAL_TORCH_HUB = Path.home() / ".cache" / "torch" / "hub"
_REAL_HF_HUB = Path.home() / ".cache" / "huggingface" / "hub"
_OVERLAY_DONE = False


def _safe_symlink(link: Path, target: Path) -> int:
    """Create link -> target unless it exists (race-safe: several processes may build the overlay concurrently)."""
    if link.exists() or link.is_symlink():
        return 0
    try:
        link.symlink_to(target)
        return 1
    except FileExistsError:
        return 0
    except OSError:
        return 0


def _link_children(src: Path, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    if src.is_dir():
        for p in src.iterdir():
            n += _safe_symlink(dst / p.name, p)
    return n


def setup_cache_overlay(force: bool = False) -> Path:
    """Create (idempotently, race-safe) the symlink overlay and point torch-hub / HuggingFace at it.
    Returns the torch hub dir.  Set SRQ_NO_OVERLAY=1 to use the default caches instead."""
    global _OVERLAY_DONE
    hub = CACHE_ROOT / "torch" / "hub"
    if _OVERLAY_DONE and not force:
        return hub
    if os.environ.get("SRQ_NO_OVERLAY") == "1":
        _OVERLAY_DONE = True
        return Path(torch.hub.get_dir())
    try:
        hub.mkdir(parents=True, exist_ok=True)
        for sub in ("pyiqa", "checkpoints", "clip"):
            _link_children(_REAL_TORCH_HUB / sub, hub / sub)
        if _REAL_TORCH_HUB.is_dir():
            for p in _REAL_TORCH_HUB.iterdir():          # whole repos (facebookresearch_dinov2_main, trusted_list, ...)
                if p.name not in ("pyiqa", "checkpoints", "clip"):
                    _safe_symlink(hub / p.name, p)
        hf = CACHE_ROOT / "hf" / "hub"
        hf.mkdir(parents=True, exist_ok=True)
        if _REAL_HF_HUB.is_dir():
            for p in _REAL_HF_HUB.iterdir():
                if p.name.startswith(("models--", "datasets--", "spaces--")):
                    _safe_symlink(hf / p.name, p)
        os.environ["TORCH_HOME"] = str(CACHE_ROOT / "torch")
        os.environ["HF_HOME"] = str(CACHE_ROOT / "hf")
        os.environ["HF_HUB_CACHE"] = str(hf)          # only effective if huggingface_hub is not imported yet
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(hf)
        torch.hub.set_dir(str(hub))
    except Exception as e:  # pragma: no cover - fall back to the default cache (reading still works)
        warnings.warn(f"srq_metrics: cache overlay failed ({e!r}); falling back to default caches")
    _OVERLAY_DONE = True
    return hub


def _fix_pyiqa_cache_constants(hub: Path) -> None:
    """pyiqa evaluates DEFAULT_CACHE_DIR at import time; make sure every module sees the overlay."""
    target = os.path.join(str(hub), "pyiqa")
    for name, mod in list(sys.modules.items()):
        if name.startswith("pyiqa") and getattr(mod, "DEFAULT_CACHE_DIR", target) != target:
            try:
                mod.DEFAULT_CACHE_DIR = target
            except Exception:
                pass


# --------------------------------------------------------------------------------------------------
# 1. Registry
# --------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class MetricSpec:
    id: str
    kind: str                 # 'FR' | 'NR' | 'EXTRA'  (EXTRA = not in pyiqa; needs HR and/or LR)
    impl: str                 # 'native' | 'pyiqa' | 'dino' | 'clip'
    pyiqa_key: Optional[str]
    direction: str            # 'up' (higher better) | 'down' (lower better)
    range: str                # nominal output range (as observed / documented)
    needs: Tuple[str, ...]    # extra inputs required besides sr: subset of ('hr', 'lr')
    tier: str                 # 'core' (Protocol v1) | 'optional' (supplementary)
    what: str                 # what it measures
    inputs: str               # input conventions / pre-processing
    weights: str              # weight files actually loaded
    train_data: str           # training data of those weights (leakage tracking)
    leakage: Tuple[str, ...]  # data sets whose images/labels the weights were fitted on (see catalog)
    min_side: int             # smallest image side (px) the metric accepts; 0 = no known limit
    notes: str = ""

    @property
    def higher_is_better(self) -> bool:
        return self.direction == "up"


def _S(**kw) -> MetricSpec:
    return MetricSpec(**kw)


_REG: List[MetricSpec] = [
    # ---------------------------------------------------------------- full-reference, pixel / structure
    _S(id="psnr_y", kind="FR", impl="native", pyiqa_key=None, direction="up", range="0-100 dB (capped)", needs=("hr",),
       tier="core", what="Peak signal-to-noise ratio on luma",
       inputs="RGB->Y' (ITU-R BT.601 studio swing 16-235, float, no rounding; = MATLAB rgb2ycbcr / BasicSR / NTIRE-2025 "
              "utils_image), 4-px border shave, MSE on the 0-255 scale",
       weights="none", train_data="none (closed-form)", leakage=(), min_side=9,
       notes="identical images -> 100 dB (cap) instead of inf. NOT equal to pyiqa 'psnry' (YIQ luma, no shave)."),
    _S(id="ssim_y", kind="FR", impl="native", pyiqa_key=None, direction="up", range="-1..1 (typ. 0-1)", needs=("hr",),
       tier="core", what="Structural similarity on luma (Wang et al. 2004)",
       inputs="same Y' + 4-px shave as psnr_y; Gaussian 11x11 sigma=1.5, K1=0.01, K2=0.03, L=255, valid region, "
              "population covariance (== skimage gaussian_weights=True, use_sample_covariance=False)",
       weights="none", train_data="none (closed-form)", leakage=(), min_side=19,
       notes="pyiqa 'ssim' differs (YIQ luma rounded to uint8, no shave, relu on the cs term)."),
    # ---------------------------------------------------------------- full-reference, learned perceptual
    _S(id="lpips_alex", kind="FR", impl="pyiqa", pyiqa_key="lpips", direction="down", range="0-~1", needs=("hr",),
       tier="core", what="Learned perceptual image patch similarity (AlexNet, v0.1 linear calibration)",
       inputs="RGB [0,1] -> internal [-1,1]; full image, no resize / shave", weights="LPIPS_v0.1_alex-df73285e.pth "
       "(+ torchvision alexnet-owt-7be5be79.pth)",
       train_data="linear layers on frozen ImageNet-1k AlexNet; trained on BAPPS 2AFC train split "
                  "(traditional + CNN-based distortions, human 2AFC judgments)", leakage=("BAPPS",), min_side=32,
       notes="AlexNet needs >= ~64 px (strides)."),
    _S(id="lpips_vgg", kind="FR", impl="pyiqa", pyiqa_key="lpips-vgg", direction="down", range="0-~1", needs=("hr",),
       tier="core", what="LPIPS with VGG16 trunk (v0.1)", inputs="as lpips_alex",
       weights="LPIPS_v0.1_vgg-a78928a0.pth (+ torchvision vgg16-397923af.pth)",
       train_data="linear layers on frozen ImageNet-1k VGG16; BAPPS 2AFC train split", leakage=("BAPPS",),
       min_side=16, notes="~3x the memory of lpips_alex"),
    _S(id="dists", kind="FR", impl="pyiqa", pyiqa_key="dists", direction="down", range="0-~1", needs=("hr",),
       tier="core", what="Deep image structure & texture similarity (Ding et al. 2020)",
       inputs="RGB [0,1]; full image (the official DISTS code optionally resizes large images, pyiqa does not)",
       weights="DISTS_weights-f5e65c96.pth (+ torchvision vgg16-397923af.pth)",
       train_data="alpha/beta weights on frozen ImageNet VGG16, fitted on KADID-10k (quality term) + DTD textures "
                  "(texture-invariance term)", leakage=("KADID",), min_side=8),
    _S(id="ms_ssim", kind="FR", impl="pyiqa", pyiqa_key="ms_ssim", direction="up", range="0-1", needs=("hr",),
       tier="optional", what="Multi-scale SSIM (pyiqa: YIQ luma, product form)", inputs="pyiqa default (YIQ luma, no shave)",
       weights="none", train_data="none", leakage=(), min_side=176,
       notes="5 scales with an 11x11 window need min side > 160 px"),
    _S(id="fsim", kind="FR", impl="pyiqa", pyiqa_key="fsim", direction="up", range="0-1", needs=("hr",),
       tier="optional", what="Feature similarity (FSIMc, chromatic)", inputs="pyiqa default (RGB->YIQ, chromatic)",
       weights="none", train_data="none", leakage=(), min_side=8),
    _S(id="vif", kind="FR", impl="pyiqa", pyiqa_key="vif", direction="up", range="0-~1", needs=("hr",),
       tier="optional", what="Visual information fidelity (pixel domain)", inputs="pyiqa default",
       weights="none", train_data="none", leakage=(), min_side=48,
       notes="identity gives 0.99999, not exactly 1"),
    _S(id="topiq_fr", kind="FR", impl="pyiqa", pyiqa_key="topiq_fr", direction="up", range="~0-1", needs=("hr",),
       tier="optional", what="TOPIQ full-reference (CFANet, ResNet50), KADID-10k weights", inputs="RGB [0,1], native size",
       weights="cfanet_fr_kadid_res50-2c4cc61d.pth (+ timm/torchvision ResNet50 ImageNet weights)",
       train_data="KADID-10k (pyiqa/TOPIQ authors' training)", leakage=("KADID",), min_side=8,
       notes="identity gives ~0.94, not 1 (regressor output, not a calibrated similarity)"),
    _S(id="topiq_fr_pipal", kind="FR", impl="pyiqa", pyiqa_key="topiq_fr-pipal", direction="up", range="~0-1",
       needs=("hr",), tier="optional", what="TOPIQ full-reference trained on PIPAL", inputs="as topiq_fr",
       weights="cfanet_fr_pipal_res50-69bbe5ba.pth", train_data="PIPAL (incl. GAN-SR outputs): LEAKAGE FLAG",
       leakage=("PIPAL",), min_side=8),
    _S(id="pieapp", kind="FR", impl="pyiqa", pyiqa_key="pieapp", direction="down", range="~0-5", needs=("hr",),
       tier="optional", what="PieAPP perceptual image-error (pairwise-preference trained)", inputs="RGB [0,1], dense patches",
       weights="PieAPPv0.1-0937b014.pth", train_data="PieAPP dataset (Prashnani et al. 2018) pairwise preferences",
       leakage=("PieAPP",), min_side=64),
    # ---------------------------------------------------------------- no-reference, opinion-unaware
    _S(id="niqe", kind="NR", impl="pyiqa", pyiqa_key="niqe", direction="down", range="~0-100", needs=(),
       tier="core", what="Natural image quality evaluator (Mittal et al. 2013), pyiqa/BasicSR port",
       inputs="YIQ luma x255 (rounded), no border crop; image cropped to whole 96x96 blocks (top-left), 2 scales",
       weights="niqe_modelparameters.mat",
       train_data="multivariate Gaussian fitted to NSS features of 125 pristine natural images (copyright-free Flickr + "
                  "Berkeley Segmentation DB); no human opinion scores", leakage=("BSDsrc",), min_side=96,
       notes="uses only the top-left floor(H/96)*96 x floor(W/96)*96 region. The BSD source images of the NIQE corpus "
             "may overlap BSD100 content (UNVERIFIED)."),
    _S(id="brisque", kind="NR", impl="pyiqa", pyiqa_key="brisque", direction="down", range="~0-150", needs=(),
       tier="core", what="Blind/referenceless image spatial quality evaluator (Mittal et al. 2012)",
       inputs="YIQ luma x255 (rounded), whole image, 2 scales (pyiqa/piq port)", weights="brisque_svm_weights.pth (piq port of the MATLAB model)",
       train_data="SVR trained on LIVE IQA (DMOS) per the BRISQUE paper; exact split of the released MATLAB model "
                  "UNVERIFIED", leakage=("LIVE",), min_side=16,
       notes="opinion-aware (LIVE) despite the 'blind' name"),
    _S(id="nrqm", kind="NR", impl="pyiqa", pyiqa_key="nrqm", direction="up", range="~0-10", needs=(),
       tier="core", what="No-reference quality metric for SR images (Ma et al. 2017)",
       inputs="YIQ luma (pyiqa default), no crop, whole image", weights="NRQM_model.mat",
       train_data="two-stage regression on perceptual scores of 1,620 SR images (180 LR inputs from 30 BSD200 images, "
                  "9 SR algorithms) collected by Ma et al.", leakage=("Ma", "BSDsrc"), min_side=96,
       notes="trained on outputs of 9 early SR methods (2008-2014: Bicubic, BP, Shan08, Glasner09, Yang10, Dong11, Yang13, "
             "Timofte13, SRCNN; 50 human subjects) -- no GAN/diffusion SR; its 30 source images come from the Berkeley "
             "segmentation set (possible content overlap with BSD100: UNVERIFIED)"),
    _S(id="pi", kind="NR", impl="pyiqa", pyiqa_key="pi", direction="down", range="~0-10", needs=(),
       tier="core", what="PIRM-2018 perceptual index = 0.5*((10 - NRQM) + NIQE)",
       inputs="pyiqa PI: NRQM and NIQE on YCbCr luma with crop_border=4 (PIRM setting)",
       weights="NRQM_model.mat + niqe_modelparameters.mat", train_data="NRQM (Ma) + NIQE corpus", leakage=("Ma",),
       min_side=104,
       notes="NOT equal to 0.5*((10-nrqm)+niqe) from the standalone columns (different luma and crop); "
             "composites.perceptual_index uses the standalone columns, 'pi' is the PIRM-exact variant"),
    # ---------------------------------------------------------------- no-reference, learned (opinion-aware)
    _S(id="musiq", kind="NR", impl="pyiqa", pyiqa_key="musiq", direction="up", range="~0-100", needs=(),
       tier="core", what="Multi-scale image quality transformer, KonIQ-10k weights",
       inputs="RGB [0,1]->[-1,1]; native resolution patches (32 px) + 224 and 384 resized copies; whole image",
       weights="musiq_koniq_ckpt-e95806b9.pth", train_data="KonIQ-10k MOS (ImageNet-pretrained ResNet root)",
       leakage=("KonIQ",), min_side=8),
    _S(id="maniqa", kind="NR", impl="pyiqa", pyiqa_key="maniqa", direction="up", range="~0-1", needs=(),
       tier="core", what="MANIQA, pyiqa default = KonIQ-10k weights (scale 0.8)",
       inputs="Inception-normalised RGB; 20 deterministic 224x224 crops on a grid (first 4 of 5 crop rows only), "
              "images with min side <= 224 are bilinearly upscaled",
       weights="ckpt_koniq10k.pt (+ timm vit_base_patch8_224.augreg2_in21k_ft_in1k)",
       train_data="KonIQ-10k MOS (8,058 train images); ViT-B/8 backbone pretrained ImageNet-21k->1k",
       leakage=("KonIQ",), min_side=8,
       notes="NTIRE-2025 'MANIQA' = pyiqa default = this one. The bottom ~(H-224)/4 rows are never seen by the crops."),
    _S(id="maniqa_pipal", kind="NR", impl="pyiqa", pyiqa_key="maniqa-pipal", direction="up", range="~0-1", needs=(),
       tier="core", what="MANIQA architecture (NTIRE-2022 NR-track winner) with PIPAL-trained weights", inputs="as maniqa (scale 0.13)",
       weights="MANIQA_PIPAL-ae6d356b.pth (+ timm ViT-B/8)",
       train_data="PIPAL 2022 training set (200 refs, 23,200 distorted incl. GAN-based SR outputs, MOS): "
                  "LEAKAGE FLAG vs SR-GAN outputs", leakage=("PIPAL",), min_side=8,
       notes="exact provenance of the pyiqa PIPAL file (official vs re-trained) UNVERIFIED"),
    _S(id="clipiqa", kind="NR", impl="pyiqa", pyiqa_key="clipiqa", direction="up", range="0-1", needs=(),
       tier="core", what="CLIP-IQA (zero-shot antonym prompts, CLIP RN50, pyiqa 10-prompt ensemble)",
       inputs="OpenAI-CLIP normalised RGB at NATIVE resolution (no resize, no positional embedding), softmax over "
              "good/bad prompt pairs", weights="RN50.pt (OpenAI CLIP, no IQA fine-tuning)",
       train_data="none for IQA (CLIP: 400M web image-text pairs)", leakage=(), min_side=32,
       notes="pyiqa uses 5 antonym pairs, differs from the paper's single 'Good photo./Bad photo.' pair"),
    _S(id="clipiqa_plus", kind="NR", impl="pyiqa", pyiqa_key="clipiqa+", direction="up", range="0-1", needs=(),
       tier="core", what="CLIP-IQA+ (CoOp-learned prompts on CLIP RN50)", inputs="as clipiqa",
       weights="CLIP-IQA+_learned_prompts-603f3273.pth (+ RN50.pt)",
       train_data="prompt vectors fitted on KonIQ-10k MOS (CLIP frozen)", leakage=("KonIQ",), min_side=32),
    _S(id="topiq_nr", kind="NR", impl="pyiqa", pyiqa_key="topiq_nr", direction="up", range="~0-1", needs=(),
       tier="core", what="TOPIQ no-reference (CFANet, ResNet50), KonIQ-10k weights", inputs="RGB [0,1], native size",
       weights="cfanet_nr_koniq_res50-9a73138b.pth (+ ResNet50 ImageNet weights)", train_data="KonIQ-10k MOS",
       leakage=("KonIQ",), min_side=8),
    _S(id="liqe", kind="NR", impl="pyiqa", pyiqa_key="liqe", direction="up", range="1-5", needs=(),
       tier="core", what="LIQE (CLIP ViT-B/32 multitask), KonIQ-10k weights",
       inputs="224x224 patches (stride 32) from the native-size image, 15 patches at equal index stride (top-left "
              "biased), CLIP normalisation", weights="liqe_koniq.pt (+ ViT-B-32.pt, cached text features)",
       train_data="re-trained on the official KonIQ-10k split (pyiqa 'liqe'); 'liqe_mix' = multi-dataset",
       leakage=("KonIQ",), min_side=224, notes="raises an assertion for images with a side < 224 px"),
    _S(id="arniqa", kind="NR", impl="pyiqa", pyiqa_key="arniqa", direction="up", range="0-1", needs=(),
       tier="core", what="ARNIQA (self-supervised distortion-manifold encoder + KonIQ ridge regressor)",
       inputs="ImageNet-normalised RGB, full image + bilinear half-scale copy through ResNet-50",
       weights="ARNIQA.pth + regressor_koniq10k.pth (+ torchvision resnet50 IMAGENET1K_V1)",
       train_data="encoder: SimCLR-style on the 140K pristine KADIS-700k images with synthetic distortions (no MOS); "
                  "regressor: KonIQ-10k MOS", leakage=("KonIQ", "KADIS"), min_side=8),
    _S(id="qualiclip", kind="NR", impl="pyiqa", pyiqa_key="qualiclip", direction="up", range="0-1", needs=(),
       tier="core", what="QualiCLIP (opinion-unaware, CLIP RN50 fine-tuned by quality-aware ranking)",
       inputs="CLIP-normalised RGB at native resolution", weights="QualiCLIP.pth",
       train_data="self-supervised on the 140K pristine KADIS-700k images with synthetic degradations; no MOS labels",
       leakage=("KADIS",), min_side=32),
    _S(id="qualiclip_plus", kind="NR", impl="pyiqa", pyiqa_key="qualiclip+", direction="up", range="0-1", needs=(),
       tier="optional", what="QualiCLIP+ (learned prompts, KonIQ)", inputs="as qualiclip",
       weights="QualiCLIP+_koniq.pth", train_data="QualiCLIP backbone + prompts fitted on KonIQ-10k MOS",
       leakage=("KonIQ", "KADIS"), min_side=32),
    # ---------------------------------------------------------------- extras that are not in pyiqa
    _S(id="lr_cons_psnr", kind="EXTRA", impl="native", pyiqa_key=None, direction="up", range="0-100 dB (capped)",
       needs=("lr",), tier="core", what="Low-resolution consistency: PSNR(bicubic_down(SR), LR input)",
       inputs="RGB, 3-channel MSE on [0,1], no shave; bicubic_down = srq_common (antialiased bicubic, a=-0.5) followed by "
              "clamp to [0,1] (as in make_lr; NOT quantised); LR from --lr-dir or make_lr(HR) when absent",
       weights="none", train_data="none", leakage=(), min_side=8,
       notes="the clamp matters: without it the bicubic overshoot on saturated edges lowers the score of the HR image itself "
             "(min 54.0 dB instead of ~58.9 dB over 8 test images). The HR image scores ~58.9 dB (8-bit quantisation of the "
             "stored LR) -> ceiling for LR-consistent SR"),
    _S(id="dino_sim_hr", kind="EXTRA", impl="dino", pyiqa_key=None, direction="up", range="-1..1 (typ. 0.3-1)",
       needs=("hr",), tier="core", what="DINOv2 ViT-S/14 CLS-token cosine similarity, SR vs HR (semantic fidelity)",
       inputs=f"both images squashed to {DINO_RES}x{DINO_RES} (bicubic, antialias), ImageNet mean/std, CLS of last layer "
              "(x_norm_clstoken)", weights="dinov2_vits14_pretrain.pth (official facebookresearch/dinov2 hub repo)",
       train_data="DINOv2 self-supervised on LVD-142M (no IQA data)", leakage=(), min_side=8,
       notes="squash ignores aspect ratio identically for both images"),
    _S(id="dino_dense_hr", kind="EXTRA", impl="dino", pyiqa_key=None, direction="up", range="-1..1", needs=("hr",),
       tier="optional", what="DINOv2 dense similarity: mean over the 32x32 patch grid of cos(patch_SR, patch_HR)",
       inputs="as dino_sim_hr (x_norm_patchtokens)", weights="dinov2_vits14_pretrain.pth", train_data="LVD-142M",
       leakage=(), min_side=8, notes="spatially aligned comparison -> also penalises shifted/hallucinated content"),
    _S(id="dino_sim_lr", kind="EXTRA", impl="dino", pyiqa_key=None, direction="up", range="-1..1", needs=("lr",),
       tier="core", what="DINOv2 CLS cosine similarity, SR vs bicubic_up(LR input) (consistency with the observation)",
       inputs="as dino_sim_hr; reference = srq_common.bicubic_up(LR)", weights="dinov2_vits14_pretrain.pth",
       train_data="LVD-142M", leakage=(), min_side=8),
    _S(id="dino_dense_lr", kind="EXTRA", impl="dino", pyiqa_key=None, direction="up", range="-1..1", needs=("lr",),
       tier="optional", what="DINOv2 dense patch similarity, SR vs bicubic_up(LR)", inputs="as dino_dense_hr",
       weights="dinov2_vits14_pretrain.pth", train_data="LVD-142M", leakage=(), min_side=8),
    _S(id="clip_sim_hr", kind="EXTRA", impl="clip", pyiqa_key=None, direction="up", range="-1..1 (typ. 0.5-1)",
       needs=("hr",), tier="core", what="CLIP ViT-B/32 image-embedding cosine similarity, SR vs HR",
       inputs=f"both images squashed to {CLIP_RES}x{CLIP_RES} (bicubic, antialias), OpenAI CLIP mean/std, fp32",
       weights="ViT-B-32.pt (OpenAI, sha256 40d36571...)", train_data="CLIP: 400M web image-text pairs; no IQA data",
       leakage=(), min_side=8),
    _S(id="clip_sim_lr", kind="EXTRA", impl="clip", pyiqa_key=None, direction="up", range="-1..1", needs=("lr",),
       tier="optional", what="CLIP ViT-B/32 cosine similarity, SR vs bicubic_up(LR)", inputs="as clip_sim_hr",
       weights="ViT-B-32.pt", train_data="CLIP 400M pairs", leakage=(), min_side=8),
]

REGISTRY: Dict[str, MetricSpec] = {s.id: s for s in _REG}
assert len(REGISTRY) == len(_REG), "duplicate metric ids"

# Protocol-v1 canonical set (brief section 4); used by `--metrics core`
CORE_IDS: Tuple[str, ...] = tuple(s.id for s in _REG if s.tier == "core")

# Metrics that were considered but are NOT in the registry (reason documented in docs/metrics_catalog.md)
EXCLUDED: Dict[str, str] = {
    "qalign": "pyiqa Q-Align import fails (transformers 4.56 'Cache' NameError) -- see docs/metrics_catalog.md; VLM "
              "judges are handled by the VLM agent",
}


def list_metrics(kind: Optional[str] = None, tier: Optional[str] = None, group: Optional[str] = None) -> List[str]:
    """Ids in registry order.  ``group`` in {'core','optional','all','fr','nr','extra','pyiqa','native'} overrides
    kind/tier ('extra' = metrics that are not in pyiqa: lr_cons_psnr, dino_*, clip_*)."""
    out = []
    for s in _REG:
        if group is not None:
            g = group.lower()
            ok = ((g == "all") or (g == "core" and s.tier == "core") or (g == "optional" and s.tier == "optional")
                  or (g == "fr" and s.kind == "FR") or (g == "nr" and s.kind == "NR")
                  or (g == "extra" and s.kind == "EXTRA")
                  or (g == "pyiqa" and s.impl == "pyiqa") or (g == "native" and s.impl != "pyiqa"))
            if not ok:
                continue
        else:
            if kind is not None and s.kind != kind.upper():
                continue
            if tier is not None and s.tier != tier:
                continue
        out.append(s.id)
    return out


def higher_is_better(mid: str) -> bool:
    return REGISTRY[mid].higher_is_better


def orient(mid: str, value):
    """Return ``value`` oriented so that larger is always better (negates lower-is-better metrics)."""
    return value if REGISTRY[mid].higher_is_better else -value


def resolve_metrics(spec: Union[None, str, Sequence[str]], available: Optional[Sequence[str]] = None) -> List[str]:
    """Expand 'core'/'optional'/'all'/'fr'/'nr'/'extra'/'a,b,c' / list into registry ids (order preserved, unique)."""
    if spec is None:
        spec = "all"
    items: List[str] = []
    if isinstance(spec, str):
        items = [t.strip() for t in spec.split(",") if t.strip()]
    else:
        items = list(spec)
    out: List[str] = []
    for t in items:
        if t.lower() in ("all", "core", "optional", "fr", "nr", "extra", "pyiqa", "native"):
            out.extend(list_metrics(group=t))
        elif t in REGISTRY:
            out.append(t)
        else:
            raise KeyError(f"unknown metric id {t!r}; valid ids: {sorted(REGISTRY)} or groups core/optional/all/fr/nr/extra")
    seen, res = set(), []
    for m in out:
        if m not in seen:
            seen.add(m)
            res.append(m)
    return res


# --------------------------------------------------------------------------------------------------
# 2. Image helpers
# --------------------------------------------------------------------------------------------------
def protocol_crop(x: torch.Tensor) -> torch.Tensor:
    """Evaluation crop of Protocol v1: centre crop to multiples of 4, at most 512 px per side."""
    return crop_to_multiple(x, SCALE, max_size=512)


def to_tensor(x, device=None) -> torch.Tensor:
    """Anything image-like -> float32 [1,3,H,W] in [0,1] (RGB).  uint8 is divided by 255; float input must lie in
    [0,1] (tiny overshoot <= 0.02 is clamped); a float array in 0..255 raises."""
    from PIL import Image
    if isinstance(x, (str, os.PathLike)):
        t = load_rgb(x)
    elif isinstance(x, Image.Image):
        t = torch.from_numpy(np.asarray(x.convert("RGB"), dtype=np.uint8).copy()).permute(2, 0, 1).float().div_(255)[None]
    else:
        if isinstance(x, np.ndarray):
            a = x
            if a.ndim == 2:
                a = a[..., None]
            if a.ndim != 3:
                raise ValueError(f"numpy image must be HxW or HxWxC, got shape {x.shape}")
            if a.shape[-1] not in (1, 3, 4) and a.shape[0] in (1, 3, 4):
                a = np.transpose(a, (1, 2, 0))
            t = torch.from_numpy(np.ascontiguousarray(a)).permute(2, 0, 1)[None]
        elif torch.is_tensor(x):
            t = x.detach()
            if t.dim() == 3:
                t = t[None]
            if t.dim() != 4:
                raise ValueError(f"tensor image must be CHW or BCHW, got {tuple(x.shape)}")
        else:
            raise TypeError(f"unsupported image type {type(x)}")
        if t.dtype == torch.uint8:
            t = t.float().div_(255.0)
        else:
            t = t.float()
            lo, hi = float(t.min()), float(t.max())
            if lo < -0.02 or hi > 1.02:
                raise ValueError(f"float image must be in [0,1] (got range {lo:.3f}..{hi:.3f}); pass uint8 or rescale")
        if t.shape[1] == 1:
            t = t.repeat(1, 3, 1, 1)
        elif t.shape[1] == 4:
            t = t[:, :3]
    if t.shape[0] != 1:
        raise ValueError("expected a single image (batch size 1)")
    t = t.clamp_(0.0, 1.0) if t.dtype.is_floating_point else t
    return t if device is None else t.to(device)


def _y255(x: torch.Tensor) -> torch.Tensor:
    """[1,3,H,W] -> BT.601 studio-swing luma in float64 on the 0-255 scale ([16,235])."""
    return rgb_to_y(x.double()) * 255.0


def psnr_y_value(sr: torch.Tensor, hr: torch.Tensor, border: int = SCALE, cap: float = PSNR_CAP_DB) -> float:
    """PSNR on Y' (BT.601), `border`-px shave, 8-bit peak (255); capped at `cap` dB (mse == 0 -> cap)."""
    a, b = shave(_y255(sr), border), shave(_y255(hr), border)
    if a.numel() == 0:
        raise ValueError(f"image too small for a {border}-px border shave: {tuple(sr.shape[-2:])}")
    mse = float(torch.mean((a - b) ** 2))
    if mse <= 0.0:
        return float(cap)
    return float(min(cap, 10.0 * math.log10(255.0 ** 2 / mse)))


def _gauss1d(size: int, sigma: float, dtype, device) -> torch.Tensor:
    ax = torch.arange(size, dtype=dtype, device=device) - (size - 1) / 2.0
    g = torch.exp(-(ax ** 2) / (2.0 * sigma ** 2))
    return g / g.sum()


def ssim_y_value(sr: torch.Tensor, hr: torch.Tensor, border: int = SCALE) -> float:
    """SSIM (Wang 2004) on Y' with 4-px shave: 11x11 Gaussian (sigma 1.5), valid region, L=255, K=(0.01,0.03)."""
    x, y = shave(_y255(sr), border), shave(_y255(hr), border)
    if min(x.shape[-2:]) < 11:
        raise ValueError(f"image too small for SSIM (11x11 window) after the {border}-px shave: {tuple(sr.shape[-2:])}")
    g = _gauss1d(11, 1.5, x.dtype, x.device)

    def filt(z):
        z = F.conv2d(z, g.view(1, 1, 1, -1))
        return F.conv2d(z, g.view(1, 1, -1, 1))

    c1, c2 = (0.01 * 255.0) ** 2, (0.03 * 255.0) ** 2
    mx, my = filt(x), filt(y)
    sxx, syy, sxy = filt(x * x) - mx * mx, filt(y * y) - my * my, filt(x * y) - mx * my
    ssim_map = ((2 * mx * my + c1) * (2 * sxy + c2)) / ((mx * mx + my * my + c1) * (sxx + syy + c2))
    return float(ssim_map.mean())


def _mse_psnr(a: torch.Tensor, b: torch.Tensor, cap: float = PSNR_CAP_DB) -> float:
    mse = float(torch.mean((a.double() - b.double()) ** 2))
    if mse != mse:
        raise ValueError("empty image in PSNR")
    return float(cap) if mse <= 0.0 else float(min(cap, 10.0 * math.log10(1.0 / mse)))


_SHA_CACHE_FILE = CACHE_ROOT / "sha256_cache.json"


def _sha256_cached(path) -> str:
    """sha256 of a (large) weight file, cached on disk keyed by realpath + size + mtime (hashing 500 MB takes seconds)."""
    import json
    p = Path(os.path.realpath(str(path)))
    if not p.is_file():
        return ""
    st = p.stat()
    key = f"{p}|{st.st_size}|{st.st_mtime_ns}"
    cache = {}
    try:
        cache = json.loads(_SHA_CACHE_FILE.read_text())
    except Exception:
        pass
    if key not in cache:
        cache[key] = sha256_file(p)
        try:
            _SHA_CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
            tmp = _SHA_CACHE_FILE.with_suffix(f".tmp{os.getpid()}")
            tmp.write_text(json.dumps(cache))
            os.replace(tmp, _SHA_CACHE_FILE)
        except Exception:
            pass
    return cache[key]



def _source_url(path: str) -> str:
    """Best-effort provenance URL of a cached weight file (derived from the code that downloads it; see catalog)."""
    from urllib.parse import unquote
    p = Path(path)
    name, parent = p.name, p.parent.name
    if name.startswith("liqe_text_feat"):
        return "generated locally by pyiqa (CLIP ViT-B/32 text features of the LIQE prompts; not downloaded)"
    if parent == "pyiqa":
        return "https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/" + unquote(name)
    if parent == "clip":
        try:
            from clip import clip as _clipmod
            for url in _clipmod._MODELS.values():
                if url.endswith("/" + name):
                    return url
        except Exception:
            pass
        return "https://github.com/openai/CLIP (OpenAI CLIP release files)"
    if parent == "checkpoints":
        if name.startswith("dinov2_"):
            return f"https://dl.fbaipublicfiles.com/dinov2/{name.split('_pretrain')[0]}/{name} (URL pattern of dinov2/hub/backbones.py)"
        try:
            import torchvision.models as tvm
            for obj in vars(tvm).values():
                if isinstance(obj, type) and hasattr(obj, "__members__") and obj.__name__.endswith("_Weights"):
                    for w in obj:
                        if w.url.endswith("/" + name):
                            return w.url
        except Exception:
            pass
        for mname, mod in list(sys.modules.items()):          # pyiqa archs that fetch via torch.hub (e.g. ARNIQA)
            urls = getattr(mod, "default_model_urls", None) if mname.startswith("pyiqa.archs") else None
            if isinstance(urls, dict):
                for u in urls.values():
                    if isinstance(u, str) and unquote(u.rsplit("/", 1)[-1]) == unquote(name):
                        return u
        return "torch.hub checkpoint (url unknown)"
    if "models--" in str(p):
        repo = [x for x in p.parts if x.startswith("models--")][0].split("--")
        return f"https://huggingface.co/{repo[1]}/{'--'.join(repo[2:])} (HF hub blob {name})"
    return ""


# --------------------------------------------------------------------------------------------------
# 3. Weight sniffer / safe loading
# --------------------------------------------------------------------------------------------------
class _LoadGuard:
    """Context manager used while *building* a metric: records every weight file opened and forces
    torch.load(weights_only=True) first (falling back, with a log entry, if the checkpoint needs full unpickling)."""

    def __init__(self):
        self.files: List[str] = []
        self.fallbacks: List[Tuple[str, str]] = []
        self._orig = {}

    def _rec(self, f):
        name = f if isinstance(f, (str, os.PathLike)) else getattr(f, "name", None)   # opened file objects have .name
        if isinstance(name, (str, os.PathLike)):
            try:
                self.files.append(os.path.realpath(str(name)))
            except Exception:
                pass

    def __enter__(self):
        guard = self
        self._orig["torch.load"] = torch.load
        self._orig["torch.jit.load"] = torch.jit.load
        orig_load = torch.load
        orig_jit = torch.jit.load

        def load(f, *a, **kw):
            guard._rec(f)
            requested = kw.pop("weights_only", None)
            try:
                return orig_load(f, *a, weights_only=True, **kw)
            except Exception as e:  # noqa: BLE001
                if requested is False:        # the library explicitly asked for full unpickling: allow, but log it
                    guard.fallbacks.append((str(f) if isinstance(f, (str, os.PathLike)) else "<file-object>",
                                            f"{type(e).__name__}: {str(e)[:120]}"))
                    if hasattr(f, "seek"):
                        f.seek(0)
                    return orig_load(f, *a, weights_only=False, **kw)
                raise

        def jit_load(f, *a, **kw):
            guard._rec(f)
            return orig_jit(f, *a, **kw)

        torch.load = load
        torch.jit.load = jit_load
        try:
            import scipy.io as sio
            self._orig["loadmat"] = sio.loadmat
            orig_mat = sio.loadmat

            def loadmat(f, *a, **kw):
                guard._rec(f)
                return orig_mat(f, *a, **kw)

            sio.loadmat = loadmat
        except Exception:
            pass
        try:
            import safetensors.torch as st
            self._orig["st.load_file"] = st.load_file
            orig_st = st.load_file

            def load_file(f, *a, **kw):
                guard._rec(f)
                return orig_st(f, *a, **kw)

            st.load_file = load_file
        except Exception:
            pass
        return self

    def __exit__(self, *exc):
        torch.load = self._orig["torch.load"]
        torch.jit.load = self._orig["torch.jit.load"]
        if "loadmat" in self._orig:
            import scipy.io as sio
            sio.loadmat = self._orig["loadmat"]
        if "st.load_file" in self._orig:
            import safetensors.torch as st
            st.load_file = self._orig["st.load_file"]
        return False


# --------------------------------------------------------------------------------------------------
# 4. Backbones for the non-pyiqa extras
# --------------------------------------------------------------------------------------------------
class _Dino:
    """DINOv2 ViT-S/14 from the official local hub repo + cached official checkpoint (weights_only load)."""

    def __init__(self, device, hub: Path, guard: _LoadGuard):
        repo = hub / "facebookresearch_dinov2_main"
        ckpt = hub / "checkpoints" / "dinov2_vits14_pretrain.pth"
        if not repo.exists() or not ckpt.exists():
            raise FileNotFoundError(f"DINOv2 repo/checkpoint not found under {hub}")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = torch.hub.load(str(repo), "dinov2_vits14", source="local", pretrained=False)
            sd = torch.load(str(ckpt), map_location="cpu", weights_only=True)
            model.load_state_dict(sd, strict=True)
        guard.files.append(os.path.realpath(str(ckpt)))
        self.model = model.float().eval().to(device)
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
        self.device = device

    @torch.no_grad()
    def tokens(self, x: torch.Tensor):
        x = F.interpolate(x, size=(DINO_RES, DINO_RES), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        out = self.model.forward_features((x - self.mean) / self.std)
        return out["x_norm_clstoken"].float(), out["x_norm_patchtokens"].float()


class _Clip:
    """OpenAI CLIP ViT-B/32 (cached official .pt, sha256-verified), fp32."""
    SHA256 = "40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af"

    def __init__(self, device, hub: Path, guard: _LoadGuard):
        import clip as openai_clip
        path = hub / "clip" / "ViT-B-32.pt"
        if not path.exists():
            raise FileNotFoundError(f"{path} not found")
        if sha256_file(path) != self.SHA256:
            raise RuntimeError(f"{path}: sha256 mismatch (expected the official OpenAI ViT-B-32.pt)")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with guard:
                model, _ = openai_clip.load(str(path), device="cpu", jit=False)
        guard.files.append(os.path.realpath(str(path)))
        self.model = model.float().eval().to(device)
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def embed(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=(CLIP_RES, CLIP_RES), mode="bicubic", align_corners=False, antialias=True).clamp(0, 1)
        f = self.model.encode_image((x - self.mean) / self.std).float()
        return F.normalize(f, dim=-1)


# --------------------------------------------------------------------------------------------------
# 5. Engine
# --------------------------------------------------------------------------------------------------
@contextlib.contextmanager
def _deterministic_fp32(seed: int = 0, device: Optional[torch.device] = None):
    """Strict fp32 + deterministic cuDNN + fixed RNG seeds for the duration of one metric call (state restored)."""
    b = torch.backends
    prev = (b.cudnn.allow_tf32, b.cuda.matmul.allow_tf32, b.cudnn.deterministic, b.cudnn.benchmark,
            torch.get_float32_matmul_precision())
    py_state, np_state = random.getstate(), np.random.get_state()
    try:
        b.cudnn.allow_tf32 = False
        b.cuda.matmul.allow_tf32 = False
        b.cudnn.deterministic = True
        b.cudnn.benchmark = False
        torch.set_float32_matmul_precision("highest")
        cuda_devs = [] if (device is None or device.type != "cuda") else [device.index if device.index is not None else torch.cuda.current_device()]
        with torch.random.fork_rng(devices=cuda_devs):
            torch.manual_seed(seed)
            random.seed(seed)
            np.random.seed(seed)
            yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        (b.cudnn.allow_tf32, b.cuda.matmul.allow_tf32, b.cudnn.deterministic, b.cudnn.benchmark) = prev[:4]
        torch.set_float32_matmul_precision(prev[4])


class MetricEngine:
    """Lazy-loading evaluator.  One image (pair) per call; models stay resident on ``device`` until :meth:`free`.

    Parameters
    ----------
    device : 'cuda' (default if available) | 'cpu' | torch.device
    strict : raise on any metric failure (default: record the error, return nan)
    seed   : RNG seed re-applied before every metric call
    """

    def __init__(self, device=None, strict: bool = False, seed: int = 0, verbose: bool = False):
        self.hub = setup_cache_overlay()
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            warnings.warn("CUDA not available -> CPU")
            self.device = torch.device("cpu")
        self.strict, self.seed, self.verbose = strict, seed, verbose
        self._models: Dict[str, object] = {}
        self._dino: Optional[_Dino] = None
        self._clip: Optional[_Clip] = None
        self._backbone_files: Dict[str, List[str]] = {}
        self.errors: Dict[str, str] = {}
        self.timing: Dict[str, List[float]] = {}
        self.weight_files: Dict[str, List[str]] = {}
        self.weights_only_fallbacks: Dict[str, List[Tuple[str, str]]] = {}
        self.warnings_seen: List[str] = []

    # ------------------------------------------------------------------ model construction
    def _pyiqa(self, key: str):
        hub = setup_cache_overlay()
        import pyiqa  # noqa: F401  (imported lazily so that the overlay is in place first)
        _fix_pyiqa_cache_constants(hub)
        logging.getLogger("pyiqa").setLevel(logging.WARNING)
        buf = io.StringIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            with contextlib.redirect_stdout(buf), _LoadGuard() as guard:
                m = pyiqa.create_metric(key, device=self.device)
        return m, guard

    def _build(self, mid: str):
        spec = REGISTRY[mid]
        t0 = time.perf_counter()
        guard = _LoadGuard()
        if spec.impl == "pyiqa":
            m, guard = self._pyiqa(spec.pyiqa_key)
            self._models[mid] = m
        elif spec.impl == "dino":
            if self._dino is None:
                self._dino = _Dino(self.device, self.hub, guard)
                self._backbone_files["dino"] = list(guard.files)
            guard.files = list(self._backbone_files["dino"])          # shared backbone: every dino_* metric lists it
            self._models[mid] = self._dino
        elif spec.impl == "clip":
            if self._clip is None:
                self._clip = _Clip(self.device, self.hub, guard)
                self._backbone_files["clip"] = list(guard.files)
            guard.files = list(self._backbone_files["clip"])
            self._models[mid] = self._clip
        else:  # native: nothing to load
            self._models[mid] = None
        self.weight_files[mid] = sorted(set(guard.files))
        if guard.fallbacks:
            self.weights_only_fallbacks[mid] = guard.fallbacks
        if self.verbose:
            print(f"[srq_metrics] built {mid} in {time.perf_counter() - t0:.1f}s", flush=True)

    def preload(self, metrics: Union[str, Sequence[str], None] = None) -> None:
        for mid in resolve_metrics(metrics):
            if mid not in self._models:
                self._build(mid)

    def free(self) -> None:
        self._models.clear()
        self._dino = None
        self._clip = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ------------------------------------------------------------------ computation
    def _sync(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _one(self, mid: str, sr, hr, lr):
        spec = REGISTRY[mid]
        if mid not in self._models:
            self._build(mid)
        m = self._models[mid]
        if spec.impl == "pyiqa":
            with torch.no_grad():
                out = m(sr, hr) if spec.kind == "FR" else m(sr)
            return float(out.reshape(-1)[0])
        if mid == "psnr_y":
            return psnr_y_value(sr, hr)
        if mid == "ssim_y":
            return ssim_y_value(sr, hr)
        if mid == "lr_cons_psnr":
            return _mse_psnr(bicubic_down(crop_to_multiple(sr, SCALE)).clamp(0, 1), lr)
        if spec.impl == "dino":
            ref, sr_ = (hr, sr) if mid.endswith("_hr") else (bicubic_up(lr), crop_to_multiple(sr, SCALE))
            cs, ps = m.tokens(sr_)
            cr, pr = m.tokens(ref)
            if mid.startswith("dino_sim"):
                return float(F.cosine_similarity(cs, cr, dim=-1).mean())
            return float(F.cosine_similarity(ps, pr, dim=-1).mean())
        if spec.impl == "clip":
            ref, sr_ = (hr, sr) if mid.endswith("_hr") else (bicubic_up(lr), crop_to_multiple(sr, SCALE))
            return float((m.embed(sr_) * m.embed(ref)).sum(-1).mean())
        raise AssertionError(mid)

    def compute(self, sr, hr=None, lr=None, metrics: Union[str, Sequence[str], None] = None) -> Dict[str, float]:
        """Compute ``metrics`` for one image.  ``metrics=None`` -> every registered metric whose inputs are available.

        ``lr`` is optional: when an LR-based metric is requested and ``lr`` is None it is derived as ``make_lr(hr)``
        (Protocol v1 degradation).  An explicit list that needs inputs which are missing raises ValueError.
        """
        explicit = metrics is not None
        ids = resolve_metrics(metrics)
        sr_t = to_tensor(sr, self.device)
        hr_t = to_tensor(hr, self.device) if hr is not None else None
        lr_t = to_tensor(lr, self.device) if lr is not None else None
        if hr_t is not None and hr_t.shape != sr_t.shape:
            raise ValueError(f"SR/HR size mismatch: sr {tuple(sr_t.shape[-2:])} vs hr {tuple(hr_t.shape[-2:])} "
                             f"(Protocol v1: SR output must have exactly the HR size)")
        if lr_t is None and hr_t is not None:
            # derive on the CPU: the stored benchmark LR files were produced there (GPU bicubic can differ by 1 LSB)
            lr_t = make_lr(crop_to_multiple(hr_t.cpu(), SCALE)).to(self.device)
        if lr_t is not None:
            H, W = sr_t.shape[-2] // SCALE * SCALE, sr_t.shape[-1] // SCALE * SCALE
            if lr_t.shape[-2:] != (H // SCALE, W // SCALE):
                raise ValueError(f"LR size {tuple(lr_t.shape[-2:])} != SR size/4 {(H // SCALE, W // SCALE)}")
        out: Dict[str, float] = {}
        for mid in ids:
            spec = REGISTRY[mid]
            miss = [n for n in spec.needs if (n == "hr" and hr_t is None) or (n == "lr" and lr_t is None)]
            if spec.kind == "FR" and hr_t is None and "hr" not in miss:
                miss.append("hr")
            if miss:
                if explicit:
                    raise ValueError(f"metric {mid!r} needs {miss} which was not provided")
                continue
            if spec.min_side and min(sr_t.shape[-2:]) < spec.min_side:
                self._fail(mid, f"image side {min(sr_t.shape[-2:])} < min_side {spec.min_side}", None)
                out[mid] = float("nan")
                continue
            try:
                self._sync()
                t0 = time.perf_counter()
                with _deterministic_fp32(self.seed, self.device):
                    v = self._one(mid, sr_t, hr_t, lr_t)
                self._sync()
                self.timing.setdefault(mid, []).append(time.perf_counter() - t0)
                if not math.isfinite(v):
                    self._fail(mid, f"non-finite value {v}", None)
                    v = float("nan")
                out[mid] = v
            except Exception as e:  # noqa: BLE001
                self._fail(mid, f"{type(e).__name__}: {str(e)[:200]}", e)
                out[mid] = float("nan")
        return out

    def compute_batch(self, sr, hr=None, lr=None, metrics: Union[str, Sequence[str], None] = None) -> List[Dict[str, float]]:
        """Evaluate a batch: ``sr`` (and ``hr``/``lr``) are lists of images or [B,3,H,W] tensors; one dict per item.
        Items are processed one at a time on purpose (variable sizes, results bit-identical to single-image calls)."""
        def items(x):
            if x is None:
                return None
            if torch.is_tensor(x) and x.dim() == 4:
                return [x[i:i + 1] for i in range(x.shape[0])]
            return list(x)
        S, H, L = items(sr), items(hr), items(lr)
        for name, seq in (("hr", H), ("lr", L)):
            if seq is not None and len(seq) != len(S):
                raise ValueError(f"{name}: {len(seq)} items for {len(S)} sr images")
        return [self.compute(S[i], hr=None if H is None else H[i], lr=None if L is None else L[i], metrics=metrics)
                for i in range(len(S))]

    def _fail(self, mid: str, msg: str, exc: Optional[BaseException]):
        self.errors[mid] = msg
        if self.strict:
            if exc is not None:
                raise exc
            raise RuntimeError(f"{mid}: {msg}")
        if self.verbose:
            print(f"[srq_metrics] WARNING {mid}: {msg}", flush=True)

    # ------------------------------------------------------------------ bookkeeping
    def weights_manifest(self, metrics: Union[str, Sequence[str], None] = None, hash_files: bool = True):
        """Rows (metric id, real file path, size, sha256, sources) of every weight file loaded for ``metrics``."""
        rows = []
        for mid in resolve_metrics(metrics):
            if mid not in self._models:
                self._build(mid)
            for f in self.weight_files.get(mid, []):
                p = Path(f)
                rows.append(dict(metric=mid, file=str(p).replace(str(Path.home()), "~"), name=p.name, source_url=_source_url(f),
                                 size_bytes=p.stat().st_size if p.exists() else -1,
                                 sha256=_sha256_cached(p) if (hash_files and p.is_file()) else "",
                                 weights_only_fallback=any(f == x[0] or os.path.realpath(x[0]) == f
                                                           for x in self.weights_only_fallbacks.get(mid, []))))
        return rows

    def mean_times(self) -> Dict[str, float]:
        return {k: float(np.mean(v)) for k, v in self.timing.items() if v}


# --------------------------------------------------------------------------------------------------
# 6. Convenience API (process-wide engines)
# --------------------------------------------------------------------------------------------------
_ENGINES: Dict[str, MetricEngine] = {}


def get_engine(device=None, strict: bool = False) -> MetricEngine:
    key = str(torch.device(device)) if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    eng = _ENGINES.get(key)
    if eng is None:
        eng = MetricEngine(device=key, strict=strict)
        _ENGINES[key] = eng
    eng.strict = strict
    return eng


def evaluate_pair(sr, hr=None, lr=None, metrics: Union[str, Sequence[str], None] = None, device=None,
                  engine: Optional[MetricEngine] = None, strict: bool = False) -> Dict[str, float]:
    """Evaluate one SR image against its HR reference (and/or LR input).  Inputs: paths, PIL, numpy, torch.

    >>> evaluate_pair('sr.png', 'hr.png', metrics=['psnr_y', 'lpips_alex', 'niqe'])
    """
    eng = engine or get_engine(device, strict=strict)
    return eng.compute(sr, hr=hr, lr=lr, metrics=metrics)


def evaluate_batch(sr, hr=None, lr=None, metrics: Union[str, Sequence[str], None] = None, device=None,
                   engine: Optional[MetricEngine] = None, strict: bool = False):
    """Evaluate several images; returns a pandas DataFrame with one row per image (columns = metric ids)."""
    import pandas as pd
    eng = engine or get_engine(device, strict=strict)
    return pd.DataFrame(eng.compute_batch(sr, hr=hr, lr=lr, metrics=metrics))


def evaluate_nr(img, metrics: Union[str, Sequence[str], None] = None, device=None,
                engine: Optional[MetricEngine] = None, strict: bool = False) -> Dict[str, float]:
    """No-reference metrics only.  ``metrics=None`` -> every NR metric in the registry."""
    ids = list_metrics(kind="NR") if metrics is None else resolve_metrics(metrics)
    bad = [m for m in ids if REGISTRY[m].kind != "NR"]
    if bad:
        raise ValueError(f"evaluate_nr only accepts NR metrics; got {bad}")
    eng = engine or get_engine(device, strict=strict)
    return eng.compute(img, metrics=ids)


# --------------------------------------------------------------------------------------------------
# 7. Small CLI:  python -I srq_metrics.py list | manifest OUT.csv [ids]
# --------------------------------------------------------------------------------------------------
def _main(argv: Sequence[str]) -> int:
    import argparse
    import csv
    ap = argparse.ArgumentParser(description="srq_metrics utilities")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="print the registry")
    mp = sub.add_parser("manifest", help="load metrics and write the weight-file manifest (path, size, sha256)")
    mp.add_argument("out")
    mp.add_argument("--metrics", default="all")
    mp.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    if a.cmd == "list":
        for s in _REG:
            print(f"{s.id:16s} {s.kind:5s} {s.impl:6s} {s.direction:4s} tier={s.tier:5s} needs={','.join(s.needs) or '-':3s} "
                  f"leak={','.join(s.leakage) or '-'}")
        return 0
    eng = MetricEngine(device=a.device)
    rows = eng.weights_manifest(a.metrics)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {len(rows)} rows -> {a.out}")
    if eng.weights_only_fallbacks:
        print("weights_only=True fallbacks:", {k: [x[0] for x in v] for k, v in eng.weights_only_fallbacks.items()})
    return 0


if __name__ == "__main__":
    sys.exit(_main(sys.argv[1:]))
