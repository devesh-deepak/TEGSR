"""metrics_make_catalog.py -- builds docs/metrics_catalog.md from the registry + measured result files (METRICS agent).

    $PY -I metrics_make_catalog.py            # reads results/metrics_*.csv, writes docs/metrics_catalog.md

The static statements below were each verified by reading the cited source / code or by a measurement made with this
engine (see docs/metrics_report.md and logs/metrics_tests.log); anything not verified is marked UNVERIFIED.
"""
from __future__ import annotations

import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srq_common import DOCS, RESULTS  # noqa: E402
import srq_metrics as M  # noqa: E402

# ------------------------------------------------------------------------------------------------ static knowledge
# implementation facts (verified by reading pyiqa 0.1.14.1 sources) and measurements made with this engine
FAIL = {
    "psnr_y": "pixel-wise: penalises every misaligned-but-plausible texture; luma only (chroma errors invisible); capped at 100 dB. "
              "pyiqa 'psnry' is a different quantity (-1.9 dB on average).",
    "ssim_y": "luma only; no shave in pyiqa 'ssim' (+0.03 on average vs ours, see quirk 1-2).",
    "lpips_alex": "trained on 64x64 patches, applied to the whole image; AlexNet needs >= 32 px. Symmetric (measured).",
    "lpips_vgg": "as lpips_alex (needs >= 16 px); ~3x the memory of lpips_alex.",
    "dists": "run at native size (pyiqa/NTIRE); the original DISTS demo code resizes images with shorter side > 256 to 256 "
             "(DISTS_pt.py prepare_image(resize=True)) -> values on 512-px images are not comparable with such papers.",
    "ms_ssim": "needs side >= 176 px (probe: 160 fails, 192 works); pyiqa YIQ luma, no shave.",
    "fsim": "pyiqa default chromatic FSIMc (YIQ).",
    "vif": "needs side >= 48 px; identity gives 0.999999; NOT symmetric (measured: relative gap up to 2.0).",
    "topiq_fr": "identity gives ~0.92 (not 1); NOT symmetric (measured gap up to 21 %); KADID weights -> leakage on KADID.",
    "topiq_fr_pipal": "identity gives ~0.84; NOT symmetric (gap up to 44 %); PIPAL weights -> leakage on PIPAL.",
    "pieapp": "needs >= 64 px; NOT symmetric (gap up to 100 %); identity ~ -4e-9 (can be slightly negative).",
    "niqe": "scores only the top-left floor(H/96)*96 x floor(W/96)*96 pixels; luma = YIQ Y x255 rounded; needs >= 96 px; "
            "opinion-unaware (corpus of 125 natural images) -> favours 'natural statistics', not fidelity.",
    "brisque": "needs >= 16 px; trained on LIVE IQA distortions (JPEG, JP2K, noise, blur, fast fading), not on SR artefacts.",
    "nrqm": "needs >= 96 px; CPU-heavy (~2-3 s/img); trained on outputs of 9 early SR methods (2008-2014, Bicubic ... SRCNN) rated by 50 subjects -- never saw GAN/diffusion SR artefacts.",
    "pi": "needs >= 104 px (4-px crop + NIQE blocks); equals 0.5*((10-NRQM)+NIQE) only up to luma/crop differences "
          "(mean |diff| 0.175 on 8 images, Spearman 0.95); inherits NIQE's top-left-blocks and NRQM's SR-algorithm training.",
    "musiq": "multi-scale of the native image: result depends on image size/content layout; KonIQ (in-the-wild photos) prior.",
    "maniqa": "20 crops of the first 4 rows of a 5x5 grid: the bottom ~(H-224)/4 rows are never scored; images with side <= 224 "
              "are bilinearly upscaled first; KonIQ prior.",
    "maniqa_pipal": "PIPAL-trained (contains GAN-SR outputs): LEAKAGE FLAG; same crop quirks as maniqa; scale differs from maniqa "
                    "(not comparable in absolute value).",
    "clipiqa": "RN50 on the NATIVE-resolution image without positional embedding -> scores depend on image size; 5 prompt pairs "
               "(pyiqa) not the single pair of the paper; semantic content influences the score.",
    "clipiqa_plus": "prompts fitted on KonIQ MOS (leakage vs KonIQ-derived data); otherwise as clipiqa.",
    "topiq_nr": "KonIQ prior; native resolution, no resize.",
    "liqe": "hard requirement: both sides >= 224 px (assertion); uses 15 of the 224x224 patches (stride 32) picked by index "
            "stride -> top-left biased; output range 1-5 saturates (see sweep).",
    "arniqa": "regressor is a TorchScript archive (the only weight file that cannot be loaded with weights_only=True); "
              "regressor fitted on KonIQ.",
    "qualiclip": "needs >= 32 px; opinion-unaware (no MOS), trained on KADIS-700k pristine images + synthetic degradations.",
    "qualiclip_plus": "prompts fitted on KonIQ MOS.",
    "lr_cons_psnr": "bicubic_up(LR) itself only reaches ~37 dB because bicubic_down o bicubic_up is not the identity; "
                    "ceiling for the HR image ~58.9 dB (8-bit LR); clamp to [0,1] matters (without it min 54.0 dB on HR).",
    "dino_sim_hr": "global CLS similarity: insensitive to small local/text changes (see H3 text probe); aspect ratio squashed.",
    "dino_dense_hr": "spatially aligned token-wise cosine; sensitive to shifts; aspect ratio squashed.",
    "dino_sim_lr": "reference is bicubic_up(LR): a blurry image, so a sharp correct SR scores < 1 here.",
    "dino_dense_lr": "as dino_sim_lr (dense).",
    "clip_sim_hr": "224x224 squash of the whole image; coarse semantic similarity only.",
    "clip_sim_lr": "as clip_sim_hr; reference bicubic_up(LR).",
}

LEAK_COLUMNS = ["PIPAL", "KADID", "KonIQ", "BAPPS", "Ma", "QADS"]
LEAK_OTHER = ["LIVE", "PieAPP", "KADIS", "BSDsrc"]

QUIRKS = [
    "**pyiqa `psnry` / `ssim` are not the SR-standard PSNR-Y / SSIM-Y.** They use the full-range YIQ luma (0.299R+0.587G+0.114B, "
    "rounded for SSIM) without border shave; the SR convention (MATLAB `rgb2ycbcr`, BasicSR, NTIRE `utils_image.py`, "
    "`srq_common.rgb_to_y`) is BT.601 studio-swing Y' (16-235) with a 4-px shave. Measured on 4 images: `psnr_y` - pyiqa `psnry` = "
    "+1.32 dB without shave (exactly 20log10(255/219)) and +1.89 dB on average with the shave. The native `psnr_y`/`ssim_y` "
    "agree with skimage to 0 dB / 4e-15 and with the NTIRE-2025 `calculate_psnr/ssim` to 4e-6 dB / 5e-9.",
    "pyiqa `ssim` additionally applies a ReLU to the contrast-structure term and (for `test_y_channel`) rounds Y to integers; "
    "ours follows the textbook/skimage definition (population covariance, valid window).",
    "**Argument order.** pyiqa FR metrics are called `metric(distorted, reference)`; the engine always passes `(sr, hr)`. LPIPS, "
    "DISTS, PSNR/SSIM, MS-SSIM, FSIM, DINO/CLIP similarities are symmetric (measured gap <= 1e-7 relative); VIF, TOPIQ-FR "
    "and PieAPP are not.",
    "Identity inputs: `lpips` 0, `dists` 1.2e-7, `pieapp` -4e-9, `ms_ssim`/`fsim` 1, `vif` 0.999999, **`topiq_fr` 0.92 and "
    "`topiq_fr_pipal` 0.84** (learned regressors are not calibrated to 1), DINO/CLIP 1 +- 1e-7, `psnr_y` capped at 100 dB.",
    "**`pi` (pyiqa) != 0.5*((10-nrqm)+niqe)** computed from the standalone columns: pyiqa's `pi` uses YCbCr luma and a 4-px crop for both "
    "terms (the PIRM setting), the standalone `nrqm`/`niqe` use YIQ luma and no crop. composites.perceptual_index uses the formula on the "
    "standalone columns; `pi` is available as its own column. Mean |diff| 0.175 (max 0.279) on 8 images.",
    "**NIQE** evaluates only whole 96x96 blocks anchored at the top-left corner (a 512x512 image -> 480x480 region); it fails for "
    "sides < 96 px. NRQM needs >= 96 px, PI >= 104 px.",
    "**MANIQA default is the KonIQ model** (`ckpt_koniq10k.pt`, scale 0.8) -- also what the NTIRE-2025 script uses; "
    "`maniqa_pipal` is a different checkpoint (PIPAL). At test time MANIQA scores 20 uniformly spaced 224x224 crops, but because "
    "pyiqa keeps the first 20 of a 5x5 grid the last crop row is dropped: the bottom (H-224)/4 pixel rows are never seen.",
    "**LIQE** asserts that both sides are >= 224 px and averages 15 patches taken at an index stride of floor(n/15) over the "
    "row-major patch grid -> the lower part of the image is under-sampled (512x512: 100 patches, indices 0,6,...,84).",
    "**CLIP-IQA** in pyiqa feeds the NATIVE-resolution image to CLIP RN50 (no resize, positional embedding disabled) and averages "
    "5 antonym prompt pairs; the original paper uses one pair at 224 px. The NTIRE-2025 score uses exactly this pyiqa default.",
    "**DISTS** is computed at native resolution (pyiqa and NTIRE); the DISTS authors' demo code resizes images whose shorter side is "
    "> 256 px to 256 px.",
    "**TF32.** PyTorch enables cuDNN TF32 convolutions by default; the engine disables TF32 (strict fp32). Against the official "
    "NTIRE-2025 `eval.py` on 6 images this costs: LPIPS <= 2.0e-5, DISTS <= 1.0e-5, MUSIQ <= 1.4e-2, MANIQA <= 2.3e-5, CLIP-IQA <= 6.4e-4 per image "
    "(NIQE, PSNR, SSIM identical) and 2.5e-5 in the 'Total Score'. With cuDNN TF32 enabled in-process, plain pyiqa calls reproduce "
    "the official script's per-image numbers bit-for-bit (residual 0.0), i.e. the whole difference is TF32 rounding.",
    "The official `eval.py` sets `HF_ENDPOINT=https://hf-mirror.com` at start-up; the cross-check ran a copy without that line "
    "(a patched *copy* in `$SCR/work/metrics/official_xcheck`, the original is untouched, sha256 c8f6e066...). It also needs "
    "`sys.path` to contain its own directory (not the case under `python -I`) -- patched the same way.",
    "**ARNIQA**'s KonIQ regressor is a TorchScript archive; `torch.load(weights_only=True)` refuses it, the engine then falls back to "
    "`weights_only=False` and logs it (`engine.weights_only_fallbacks`). It is the only fallback among all 32 metrics. "
    "All other checkpoints load with `weights_only=True`.",
    "**Weight cache.** Nothing is ever written to `~/.cache`: the engine builds a symlink overlay in `$SCR/work/metrics/cache` "
    "(torch-hub + HuggingFace) and uses it as the cache of the process. All 32 metrics ran from already-cached weights (no download).",
    "**LR consistency.** `bicubic_up(LR)` obtains only ~37 dB because the antialiased bicubic downsampler is not the inverse of "
    "bicubic upsampling; the HR image reaches 58.9-59.3 dB (8-bit quantisation of the stored LR, theory 58.92 dB). The clamp to [0,1] "
    "of `bicubic_down(SR)` is needed: without it the HR image of one test image scored 54.0 dB because the bicubic kernel overshoots on "
    "saturated edges while the stored LR was clamped. The derived LR (`make_lr(HR)`) is computed on the CPU: the GPU version differs by "
    "1 LSB in rare pixels (4e-7 dB effect).",
    "**DINOv2 / CLIP similarities** squash both images to 448x448 (DINO) / 224x224 (CLIP) irrespective of aspect ratio; DINO "
    "uses the official `facebookresearch/dinov2` hub repo + `dinov2_vits14_pretrain.pth` (loaded with `weights_only=True`), CLIP the "
    "OpenAI `ViT-B-32.pt` (sha256 verified), both in fp32.",
    "Inputs: PNG -> float32 k/255; float inputs must be in [0,1] (overshoot <= 0.02 is clamped, a 0..255 float array is rejected). "
    "SR and HR must have identical size (Protocol v1) -- a mismatch raises. `evaluate_sr.py --hr-crop auto` applies "
    "`crop_to_multiple(HR,4,512)` only when that makes HR match the SR size.",
    "pyiqa `create_metric` prints to stdout and logs; `openai-clip` (PyPI) imports the deprecated `pkg_resources`; both are silenced in the engine.",
]

EXCLUDED = [
    ("qalign (pyiqa)", "VLM scorer (7B) loaded with `trust_remote_code=True`; the project brief records that pyiqa's Q-Align import "
                       "is broken with transformers 4.56 (`Cache` NameError). Not re-tested by the METRICS agent (it would execute "
                       "remote code); VLM judges are the VLM agent's slice (`code/vlm_iqa.py`)."),
    ("everything else in `pyiqa.list_models()` (93 names)", "not requested; the 20 canonical ids of Protocol v1 plus arniqa, qualiclip, "
                       "qualiclip+ and six optional FR extras (ms_ssim, fsim, vif, topiq_fr, topiq_fr_pipal, pieapp) were all loaded and run "
                       "successfully -- no requested metric had to be dropped."),
]

SOURCES = [
    ("LPIPS: linear layers on frozen ImageNet nets, trained on BAPPS 2AFC `train/traditional`+`train/cnn` (superres/deblur/color/frameinterp are validation-only sets)",
     "https://github.com/richzhang/PerceptualSimilarity (README, dataset section) ; arXiv:1801.03924 (Sec. 'Does training on traditional and CNN-based distortions transfer...')"),
    ("DISTS: weights fitted on KADID-10k (+ DTD textures for the texture-invariance term)", "arXiv:2004.07728, Sec. 2.4 'Model Training'"),
    ("TOPIQ-FR/NR: KADID-10k, PIPAL (FR) and KonIQ-10k (NR) training sets", "arXiv:2308.03060 (Tab. I/III); pyiqa model names cfanet_fr_kadid / cfanet_fr_pipal / cfanet_nr_koniq"),
    ("NIQE: MVG fitted to 125 pristine natural images (copyright-free Flickr + Berkeley segmentation DB), no human scores", "Mittal et al., IEEE SPL 2013, Sec. III-B (live.ece.utexas.edu/publications/2013/mittal2013.pdf)"),
    ("BRISQUE: SVR calibrated on LIVE IQA (DMOS) per the paper; the pyiqa weights are piq's port of the MATLAB model", "Mittal et al., IEEE TIP 2012; piq/brisque.py header comments"),
    ("NRQM (Ma): regression on perceptual scores of 1,620 SR images (180 LR inputs from 30 BSD200 images, 9 SR methods: Bicubic, BP, Shan08, Glasner09, Yang10, Dong11, Yang13, Timofte13, SRCNN; 50 subjects)", "arXiv:1612.05890 Sec. 3 and 5; github.com/chaoma99/sr-metric"),
    ("MUSIQ koniq / MANIQA koniq|pipal|kadid checkpoints", "github.com/google-research/google-research/tree/master/musiq (README); github.com/IIGROUP/MANIQA (README, 'Checkpoints' table); arXiv:2204.08958"),
    ("CLIP-IQA zero-shot / CLIP-IQA+ prompts fitted with CoOp on KonIQ-10k", "arXiv:2207.12396 (Sec. 'CLIP-IQA+', training details)"),
    ("LIQE (`liqe` = re-trained on the official KonIQ-10k split; `liqe_mix` = multi-dataset)", "github.com/zwx8981/LIQE README (as quoted from the pyiqa usage snippet)"),
    ("ARNIQA: encoder trained on the 140K pristine KADIS-700k images (synthetic distortions, no MOS); ridge regressor on KonIQ-10k (pyiqa default)", "arXiv:2310.14918; github.com/miccunifi/ARNIQA README"),
    ("QualiCLIP: self-supervised on the 140K pristine KADIS-700k images; no MOS", "arXiv:2403.11176 (Sec. 3.2)"),
    ("DINOv2 trained on LVD-142M (Apache-2.0)", "local hub repo MODEL_CARD.md; arXiv:2304.07193"),
    ("CLIP trained on 400M image-text pairs; MIT licence", "arXiv:2103.00020; github.com/openai/CLIP LICENSE"),
    ("pyiqa code: PolyForm Noncommercial 1.0.0; pyiqa weight repo `chaofengc/IQA-PyTorch-Weights`: cc-by-nc-sa-4.0 (some weights are redistributed official weights with their own licences)",
     "github.com/chaofengc/IQA-PyTorch LICENSE; huggingface.co/chaofengc/IQA-PyTorch-Weights model card"),
    ("NTIRE-2025 x4 SR perceptual score definition and official script", "arXiv:2504.14582; github.com/zhengchen1999/NTIRE2025_ImageSR_x4 (eval.py sha256 c8f6e066...); docs/ntire2025_perception_score.md"),
]


def _fmt(x, nd=1):
    return "n/a" if pd.isna(x) else f"{x:.{nd}f}"


def main() -> int:
    speed = pd.read_csv(RESULTS / "metrics_speed.csv").set_index("metric") if (RESULTS / "metrics_speed.csv").exists() else None
    dirchk = pd.read_csv(RESULTS / "metrics_direction_check.csv") if (RESULTS / "metrics_direction_check.csv").exists() else None
    sweep = pd.read_csv(RESULTS / "metrics_degradation_sweep.csv") if (RESULTS / "metrics_degradation_sweep.csv").exists() else None
    manifest = pd.read_csv(RESULTS / "metrics_weights_manifest.csv") if (RESULTS / "metrics_weights_manifest.csv").exists() else None
    import torch
    from importlib import metadata
    L = []
    w = L.append
    w("# Metric catalog (METRICS agent)")
    w("")
    w(f"Generated {datetime.now():%Y-%m-%d %H:%M} by `code/metrics_make_catalog.py` from `srq_metrics.REGISTRY` and the measured result files "
      f"in `results/` (`metrics_speed.csv`, `metrics_direction_check.csv`, `metrics_degradation_sweep.csv`, `metrics_weights_manifest.csv`). "
      f"Engine v{M.ENGINE_VERSION}; pyiqa {metadata.version('pyiqa')}; torch {torch.__version__}. "
      f"Every metric listed here was loaded and run on real images by the engine ({len(M.REGISTRY)} metrics; "
      f"{len(M.CORE_IDS)} in the 'core' tier). Statements not verified are marked UNVERIFIED.")
    w("")
    w("## 1. Conventions of the engine")
    w("")
    w("* Inputs: RGB float32 [0,1] from 8-bit PNG; SR output has exactly the HR size (Protocol v1). FR metrics are called with `(sr, hr)`. "
      "`psnr_y`/`ssim_y`: BT.601 studio-swing Y', 4-px shave. Every other metric: full RGB image, no resize/shave, pyiqa defaults "
      "(= the calls of the official NTIRE-2025 script for lpips/dists/niqe/musiq/maniqa/clipiqa).")
    w("* Direction: `up` = higher is better, `down` = lower is better (`srq_metrics.orient()` flips the sign). "
      "`psnr_y`/`lr_cons_psnr` are capped at 100 dB (identical images).")
    w("* fp32 (TF32 off), deterministic cuDNN, RNG re-seeded per call (state restored); two calls give bit-identical results (tested for all metrics).")
    w("* Batch size 1. Minimum image sides (px) are enforced: smaller images give `nan` (strict mode: error). Our benchmark images are >= 228 px.")
    w("")
    w("## 2. The catalog")
    w("")
    w("Runtime = median wall-clock per call on one 512x512 pair incl. the metric's CPU parts, **on a shared GPU** "
      "(MIG slice of an H100 NVL running other users' jobs at ~100 % utilisation: pessimistic and noisy; use ratios). "
      "Peak = `torch.cuda.max_memory_allocated` during the call, incl. weights (MiB).")
    w("")
    w("| id | measures | mode | dir | nominal range | implementation (pyiqa key) & weight files | training data of the weights | leakage flags | known failure modes / quirks | ms @512² | peak MiB | min side |")
    w("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for s in M.REGISTRY.values():
        impl = f"pyiqa `{s.pyiqa_key}`" if s.impl == "pyiqa" else f"native ({s.impl})"
        ms = _fmt(speed.loc[s.id, "median_ms"], 0) if speed is not None and s.id in speed.index else "n/a"
        pk = _fmt(speed.loc[s.id, "peak_alloc_mib"], 0) if speed is not None and s.id in speed.index else "n/a"
        leak = ", ".join(s.leakage) if s.leakage else "none"
        tier = "" if s.tier == "core" else " (optional)"
        w(f"| `{s.id}`{tier} | {s.what}. *Input:* {s.inputs} | {s.kind} | {'↑' if s.direction == 'up' else '↓'} | {s.range} | {impl}; {s.weights} | "
          f"{s.train_data} | {leak} | {FAIL.get(s.id, '')}{(' ' + s.notes) if s.notes else ''} | {ms} | {pk} | {s.min_side or '-'} |")
    w("")
    w("## 3. Leakage matrix (weights fitted on data of the evaluation sets of this literature)")
    w("")
    w("`X` = the released weights were fitted on (images and/or labels of) that data set; `(x)` = partial/indirect (only a regressor or only prompts; "
      "or possible content overlap, UNVERIFIED). No weight file in the registry is documented (in the sources listed in Sec. 7) as trained on QADS. "
      "The data sets of *this study* (Set5, Set14, BSD100, Urban100, DIV2K-val) are not used for fitting by any of the weights, with the possible "
      "exception of content overlap with Berkeley-segmentation images (`BSDsrc`: NIQE corpus and NRQM source images are drawn from "
      "that database; overlap with BSD100 is UNVERIFIED).")
    w("")
    hdr = LEAK_COLUMNS + LEAK_OTHER
    w("| id | " + " | ".join(hdr) + " |")
    w("|---|" + "---|" * len(hdr))
    partial = {("arniqa", "KonIQ"): "(x) regressor", ("clipiqa_plus", "KonIQ"): "(x) prompts", ("qualiclip_plus", "KonIQ"): "(x) prompts",
               ("arniqa", "KADIS"): "X (encoder)", ("qualiclip", "KADIS"): "X (images only)", ("qualiclip_plus", "KADIS"): "X (images only)",
               ("niqe", "BSDsrc"): "(x)", ("nrqm", "BSDsrc"): "(x)", ("topiq_nr", "KonIQ"): "X", ("pi", "Ma"): "X (via NRQM)", ("pi", "BSDsrc"): "(x)"}
    for s in M.REGISTRY.values():
        cells = []
        for c in hdr:
            v = partial.get((s.id, c))
            if v is None:
                v = "X" if c in s.leakage else ""
            cells.append(v)
        if any(cells):
            w(f"| `{s.id}` | " + " | ".join(cells) + " |")
    w("")
    w("Metrics with no X in this matrix are fit-free (psnr_y, ssim_y, ms_ssim, fsim, vif, lr_cons_psnr), zero-shot (clipiqa) or built on "
      "self-supervised backbones without IQA data (dino_*, clip_*). Note that *every* learned metric also inherits its ImageNet / web-scale pretraining "
      "(listed in the 'training data' column).")
    w("")
    w("## 4. Direction / monotonicity audit (measured)")
    w("")
    if dirchk is not None:
        w("8 benchmark HR images (2 each from Set14, BSD100, Urban100, DIV2K-val; native <=512 px), 5 degradations x 5 levels "
          "(blur sigma 0/0.5/1/2/4; Gaussian noise sigma 0/2.5/5/10/20 of 255; JPEG quality clean/90/50/20/5; bicubic down-up factor 1/2/3/4/6; "
          "unsharp-mask amount 0/0.5/1/2/4 at sigma 1.5). "
          "FR metrics compare the degraded image with the clean one, NR metrics score the degraded image. "
          "Cell = fraction of the 8 images whose 5-level sequence is monotone in the expected direction / mean Spearman(level, oriented score) "
          "(expected -1). Raw numbers: `results/metrics_degradation_sweep.csv`, summary `results/metrics_direction_check.csv`.")
        w("")
        degs = ["blur", "noise", "jpeg", "downup", "sharpen"]
        w("| id | mode | dir | " + " | ".join(degs) + " |")
        w("|---|---|---|" + "---|" * len(degs))
        for mid in M.REGISTRY:
            sub = dirchk[dirchk.metric == mid]
            if sub.empty:
                continue
            cells = []
            for d in degs:
                r = sub[sub.degradation == d]
                if r.empty:
                    cells.append("n/a")
                    continue
                r = r.iloc[0]
                flag = "" if r.frac_sequences_monotone == 1.0 else " **!**"
                cells.append(f"{r.frac_sequences_monotone:.2f} / {r.mean_spearman_level_vs_oriented_score:+.2f}{flag}")
            w(f"| `{mid}` | {M.REGISTRY[mid].kind} | {'↑' if M.REGISTRY[mid].direction == 'up' else '↓'} | " + " | ".join(cells) + " |")
        w("")
        w("`!` = at least one image shows a violation. The per-image raw values are in the sweep CSV; interpretation in `docs/metrics_report.md`.")
    else:
        w("(sweep not run yet)")
    w("")
    w("## 5. Quirks encountered")
    w("")
    for i, q in enumerate(QUIRKS, 1):
        w(f"{i}. {q}")
    w("")
    w("## 6. Considered but not in the registry")
    w("")
    for a, b in EXCLUDED:
        w(f"* **{a}** -- {b}")
    w("")
    w("## 7. Sources of the training-data / licence statements")
    w("")
    for a, b in SOURCES:
        w(f"* {a} -- {b}")
    w("")
    w("## 8. Weight files actually loaded (sha256) and reproduction")
    w("")
    if manifest is not None:
        w("| metric | file | size MiB | sha256 | source |")
        w("|---|---|---|---|---|")
        for _, r in manifest.iterrows():
            w(f"| `{r['metric']}` | `{r['name']}` | {r['size_bytes'] / 2**20:.1f} | `{r['sha256'][:16]}…` | {str(r.get('source_url', ''))[:110]} |")
        w("")
        w("Full sha256 values: `results/metrics_weights_manifest.csv`.")
    w("")
    w("```bash")
    w("PY=python; cd code")
    w("CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=8 $PY -I tests/test_metrics.py --log ../logs/metrics_tests.log       # all validation tests")
    w("CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=8 $PY -I metrics_bench.py --out ../results/metrics_speed.csv        # speed/memory")
    w("$PY -I srq_metrics.py manifest ../results/metrics_weights_manifest.csv                                      # weight hashes")
    w("$PY -I metrics_make_catalog.py                                                                               # this file")
    w("```")
    out = DOCS / "metrics_catalog.md"
    out.write_text("\n".join(L) + "\n")
    print(f"wrote {out} ({len(L)} lines)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
