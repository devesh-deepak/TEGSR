# Metric catalog (METRICS agent)

Generated 2026-12-11 03:54 by `code/metrics_make_catalog.py` from `srq_metrics.REGISTRY` and the measured result files in `results/` (`metrics_speed.csv`, `metrics_direction_check.csv`, `metrics_degradation_sweep.csv`, `metrics_weights_manifest.csv`). Engine v1.0; pyiqa 0.1.14.1; torch 2.10.0+cu128. Every metric listed here was loaded and run on real images by the engine (32 metrics; 22 in the 'core' tier). Statements not verified are marked UNVERIFIED.

## 1. Conventions of the engine

* Inputs: RGB float32 [0,1] from 8-bit PNG; SR output has exactly the HR size (Protocol v1). FR metrics are called with `(sr, hr)`. `psnr_y`/`ssim_y`: BT.601 studio-swing Y', 4-px shave. Every other metric: full RGB image, no resize/shave, pyiqa defaults (= the calls of the official NTIRE-2025 script for lpips/dists/niqe/musiq/maniqa/clipiqa).
* Direction: `up` = higher is better, `down` = lower is better (`srq_metrics.orient()` flips the sign). `psnr_y`/`lr_cons_psnr` are capped at 100 dB (identical images).
* fp32 (TF32 off), deterministic cuDNN, RNG re-seeded per call (state restored); two calls give bit-identical results (tested for all metrics).
* Batch size 1. Minimum image sides (px) are enforced: smaller images give `nan` (strict mode: error). Our benchmark images are >= 228 px.

## 2. The catalog

Runtime = median wall-clock per call on one 512x512 pair incl. the metric's CPU parts, **on a shared GPU** (MIG slice of an H100 NVL running other users' jobs at ~100 % utilisation: pessimistic and noisy; use ratios). Peak = `torch.cuda.max_memory_allocated` during the call, incl. weights (MiB).

| id | measures | mode | dir | nominal range | implementation (pyiqa key) & weight files | training data of the weights | leakage flags | known failure modes / quirks | ms @512² | peak MiB | min side |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `psnr_y` | Peak signal-to-noise ratio on luma. *Input:* RGB->Y' (ITU-R BT.601 studio swing 16-235, float, no rounding; = MATLAB rgb2ycbcr / BasicSR / NTIRE-2025 utils_image), 4-px border shave, MSE on the 0-255 scale | FR | ↑ | 0-100 dB (capped) | native (native); none | none (closed-form) | none | pixel-wise: penalises every misaligned-but-plausible texture; luma only (chroma errors invisible); capped at 100 dB. pyiqa 'psnry' is a different quantity (-1.9 dB on average). identical images -> 100 dB (cap) instead of inf. NOT equal to pyiqa 'psnry' (YIQ luma, no shave). | 36 | 14 | 9 |
| `ssim_y` | Structural similarity on luma (Wang et al. 2004). *Input:* same Y' + 4-px shave as psnr_y; Gaussian 11x11 sigma=1.5, K1=0.01, K2=0.03, L=255, valid region, population covariance (== skimage gaussian_weights=True, use_sample_covariance=False) | FR | ↑ | -1..1 (typ. 0-1) | native (native); none | none (closed-form) | none | luma only; no shave in pyiqa 'ssim' (+0.03 on average vs ours, see quirk 1-2). pyiqa 'ssim' differs (YIQ luma rounded to uint8, no shave, relu on the cs term). | 36 | 21 | 19 |
| `lpips_alex` | Learned perceptual image patch similarity (AlexNet, v0.1 linear calibration). *Input:* RGB [0,1] -> internal [-1,1]; full image, no resize / shave | FR | ↓ | 0-~1 | pyiqa `lpips`; LPIPS_v0.1_alex-df73285e.pth (+ torchvision alexnet-owt-7be5be79.pth) | linear layers on frozen ImageNet-1k AlexNet; trained on BAPPS 2AFC train split (traditional + CNN-based distortions, human 2AFC judgments) | BAPPS | trained on 64x64 patches, applied to the whole image; AlexNet needs >= 32 px. Symmetric (measured). AlexNet needs >= ~64 px (strides). | 46 | 76 | 32 |
| `lpips_vgg` | LPIPS with VGG16 trunk (v0.1). *Input:* as lpips_alex | FR | ↓ | 0-~1 | pyiqa `lpips-vgg`; LPIPS_v0.1_vgg-a78928a0.pth (+ torchvision vgg16-397923af.pth) | linear layers on frozen ImageNet-1k VGG16; BAPPS 2AFC train split | BAPPS | as lpips_alex (needs >= 16 px); ~3x the memory of lpips_alex. ~3x the memory of lpips_alex | 86 | 681 | 16 |
| `dists` | Deep image structure & texture similarity (Ding et al. 2020). *Input:* RGB [0,1]; full image (the official DISTS code optionally resizes large images, pyiqa does not) | FR | ↓ | 0-~1 | pyiqa `dists`; DISTS_weights-f5e65c96.pth (+ torchvision vgg16-397923af.pth) | alpha/beta weights on frozen ImageNet VGG16, fitted on KADID-10k (quality term) + DTD textures (texture-invariance term) | KADID | run at native size (pyiqa/NTIRE); the original DISTS demo code resizes images with shorter side > 256 to 256 (DISTS_pt.py prepare_image(resize=True)) -> values on 512-px images are not comparable with such papers. | 90 | 428 | 8 |
| `ms_ssim` (optional) | Multi-scale SSIM (pyiqa: YIQ luma, product form). *Input:* pyiqa default (YIQ luma, no shave) | FR | ↑ | 0-1 | pyiqa `ms_ssim`; none | none | none | needs side >= 176 px (probe: 160 fails, 192 works); pyiqa YIQ luma, no shave. 5 scales with an 11x11 window need min side > 160 px | 99 | 60 | 176 |
| `fsim` (optional) | Feature similarity (FSIMc, chromatic). *Input:* pyiqa default (RGB->YIQ, chromatic) | FR | ↑ | 0-1 | pyiqa `fsim`; none | none | none | pyiqa default chromatic FSIMc (YIQ). | 76 | 45 | 8 |
| `vif` (optional) | Visual information fidelity (pixel domain). *Input:* pyiqa default | FR | ↑ | 0-~1 | pyiqa `vif`; none | none | none | needs side >= 48 px; identity gives 0.999999; NOT symmetric (measured: relative gap up to 2.0). identity gives 0.99999, not exactly 1 | 757 | 56 | 48 |
| `topiq_fr` (optional) | TOPIQ full-reference (CFANet, ResNet50), KADID-10k weights. *Input:* RGB [0,1], native size | FR | ↑ | ~0-1 | pyiqa `topiq_fr`; cfanet_fr_kadid_res50-2c4cc61d.pth (+ timm/torchvision ResNet50 ImageNet weights) | KADID-10k (pyiqa/TOPIQ authors' training) | KADID | identity gives ~0.92 (not 1); NOT symmetric (measured gap up to 21 %); KADID weights -> leakage on KADID. identity gives ~0.94, not 1 (regressor output, not a calibrated similarity) | 95 | 357 | 8 |
| `topiq_fr_pipal` (optional) | TOPIQ full-reference trained on PIPAL. *Input:* as topiq_fr | FR | ↑ | ~0-1 | pyiqa `topiq_fr-pipal`; cfanet_fr_pipal_res50-69bbe5ba.pth | PIPAL (incl. GAN-SR outputs): LEAKAGE FLAG | PIPAL | identity gives ~0.84; NOT symmetric (gap up to 44 %); PIPAL weights -> leakage on PIPAL. | 93 | 356 | 8 |
| `pieapp` (optional) | PieAPP perceptual image-error (pairwise-preference trained). *Input:* RGB [0,1], dense patches | FR | ↓ | ~0-5 | pyiqa `pieapp`; PieAPPv0.1-0937b014.pth | PieAPP dataset (Prashnani et al. 2018) pairwise preferences | PieAPP | needs >= 64 px; NOT symmetric (gap up to 100 %); identity ~ -4e-9 (can be slightly negative). | 128 | 1840 | 64 |
| `niqe` | Natural image quality evaluator (Mittal et al. 2013), pyiqa/BasicSR port. *Input:* YIQ luma x255 (rounded), no border crop; image cropped to whole 96x96 blocks (top-left), 2 scales | NR | ↓ | ~0-100 | pyiqa `niqe`; niqe_modelparameters.mat | multivariate Gaussian fitted to NSS features of 125 pristine natural images (copyright-free Flickr + Berkeley Segmentation DB); no human opinion scores | BSDsrc | scores only the top-left floor(H/96)*96 x floor(W/96)*96 pixels; luma = YIQ Y x255 rounded; needs >= 96 px; opinion-unaware (corpus of 125 natural images) -> favours 'natural statistics', not fidelity. uses only the top-left floor(H/96)*96 x floor(W/96)*96 region. The BSD source images of the NIQE corpus may overlap BSD100 content (UNVERIFIED). | 218 | 24 | 96 |
| `brisque` | Blind/referenceless image spatial quality evaluator (Mittal et al. 2012). *Input:* YIQ luma x255 (rounded), whole image, 2 scales (pyiqa/piq port) | NR | ↓ | ~0-150 | pyiqa `brisque`; brisque_svm_weights.pth (piq port of the MATLAB model) | SVR trained on LIVE IQA (DMOS) per the BRISQUE paper; exact split of the released MATLAB model UNVERIFIED | LIVE | needs >= 16 px; trained on LIVE IQA distortions (JPEG, JP2K, noise, blur, fast fading), not on SR artefacts. opinion-aware (LIVE) despite the 'blind' name | 189 | 23 | 16 |
| `nrqm` | No-reference quality metric for SR images (Ma et al. 2017). *Input:* YIQ luma (pyiqa default), no crop, whole image | NR | ↑ | ~0-10 | pyiqa `nrqm`; NRQM_model.mat | two-stage regression on perceptual scores of 1,620 SR images (180 LR inputs from 30 BSD200 images, 9 SR algorithms) collected by Ma et al. | Ma, BSDsrc | needs >= 96 px; CPU-heavy (~2-3 s/img); trained on outputs of 9 early SR methods (2008-2014, Bicubic ... SRCNN) rated by 50 subjects -- never saw GAN/diffusion SR artefacts. trained on outputs of 9 early SR methods (2008-2014: Bicubic, BP, Shan08, Glasner09, Yang10, Dong11, Yang13, Timofte13, SRCNN; 50 human subjects) -- no GAN/diffusion SR; its 30 source images come from the Berkeley segmentation set (possible content overlap with BSD100: UNVERIFIED) | 1330 | 2266 | 96 |
| `pi` | PIRM-2018 perceptual index = 0.5*((10 - NRQM) + NIQE). *Input:* pyiqa PI: NRQM and NIQE on YCbCr luma with crop_border=4 (PIRM setting) | NR | ↓ | ~0-10 | pyiqa `pi`; NRQM_model.mat + niqe_modelparameters.mat | NRQM (Ma) + NIQE corpus | Ma | needs >= 104 px (4-px crop + NIQE blocks); equals 0.5*((10-NRQM)+NIQE) only up to luma/crop differences (mean |diff| 0.175 on 8 images, Spearman 0.95); inherits NIQE's top-left-blocks and NRQM's SR-algorithm training. NOT equal to 0.5*((10-nrqm)+niqe) from the standalone columns (different luma and crop); composites.perceptual_index uses the standalone columns, 'pi' is the PIRM-exact variant | 1510 | 2188 | 104 |
| `musiq` | Multi-scale image quality transformer, KonIQ-10k weights. *Input:* RGB [0,1]->[-1,1]; native resolution patches (32 px) + 224 and 384 resized copies; whole image | NR | ↑ | ~0-100 | pyiqa `musiq`; musiq_koniq_ckpt-e95806b9.pth | KonIQ-10k MOS (ImageNet-pretrained ResNet root) | KonIQ | multi-scale of the native image: result depends on image size/content layout; KonIQ (in-the-wild photos) prior. | 115 | 208 | 8 |
| `maniqa` | MANIQA, pyiqa default = KonIQ-10k weights (scale 0.8). *Input:* Inception-normalised RGB; 20 deterministic 224x224 crops on a grid (first 4 of 5 crop rows only), images with min side <= 224 are bilinearly upscaled | NR | ↑ | ~0-1 | pyiqa `maniqa`; ckpt_koniq10k.pt (+ timm vit_base_patch8_224.augreg2_in21k_ft_in1k) | KonIQ-10k MOS (8,058 train images); ViT-B/8 backbone pretrained ImageNet-21k->1k | KonIQ | 20 crops of the first 4 rows of a 5x5 grid: the bottom ~(H-224)/4 rows are never scored; images with side <= 224 are bilinearly upscaled first; KonIQ prior. NTIRE-2025 'MANIQA' = pyiqa default = this one. The bottom ~(H-224)/4 rows are never seen by the crops. | 650 | 2702 | 8 |
| `maniqa_pipal` | MANIQA architecture (NTIRE-2022 NR-track winner) with PIPAL-trained weights. *Input:* as maniqa (scale 0.13) | NR | ↑ | ~0-1 | pyiqa `maniqa-pipal`; MANIQA_PIPAL-ae6d356b.pth (+ timm ViT-B/8) | PIPAL 2022 training set (200 refs, 23,200 distorted incl. GAN-based SR outputs, MOS): LEAKAGE FLAG vs SR-GAN outputs | PIPAL | PIPAL-trained (contains GAN-SR outputs): LEAKAGE FLAG; same crop quirks as maniqa; scale differs from maniqa (not comparable in absolute value). exact provenance of the pyiqa PIPAL file (official vs re-trained) UNVERIFIED | 653 | 2702 | 8 |
| `clipiqa` | CLIP-IQA (zero-shot antonym prompts, CLIP RN50, pyiqa 10-prompt ensemble). *Input:* OpenAI-CLIP normalised RGB at NATIVE resolution (no resize, no positional embedding), softmax over good/bad prompt pairs | NR | ↑ | 0-1 | pyiqa `clipiqa`; RN50.pt (OpenAI CLIP, no IQA fine-tuning) | none for IQA (CLIP: 400M web image-text pairs) | none | RN50 on the NATIVE-resolution image without positional embedding -> scores depend on image size; 5 prompt pairs (pyiqa) not the single pair of the paper; semantic content influences the score. pyiqa uses 5 antonym pairs, differs from the paper's single 'Good photo./Bad photo.' pair | 84 | 453 | 32 |
| `clipiqa_plus` | CLIP-IQA+ (CoOp-learned prompts on CLIP RN50). *Input:* as clipiqa | NR | ↑ | 0-1 | pyiqa `clipiqa+`; CLIP-IQA+_learned_prompts-603f3273.pth (+ RN50.pt) | prompt vectors fitted on KonIQ-10k MOS (CLIP frozen) | KonIQ | prompts fitted on KonIQ MOS (leakage vs KonIQ-derived data); otherwise as clipiqa. | 84 | 454 | 32 |
| `topiq_nr` | TOPIQ no-reference (CFANet, ResNet50), KonIQ-10k weights. *Input:* RGB [0,1], native size | NR | ↑ | ~0-1 | pyiqa `topiq_nr`; cfanet_nr_koniq_res50-9a73138b.pth (+ ResNet50 ImageNet weights) | KonIQ-10k MOS | KonIQ | KonIQ prior; native resolution, no resize. | 74 | 293 | 8 |
| `liqe` | LIQE (CLIP ViT-B/32 multitask), KonIQ-10k weights. *Input:* 224x224 patches (stride 32) from the native-size image, 15 patches at equal index stride (top-left biased), CLIP normalisation | NR | ↑ | 1-5 | pyiqa `liqe`; liqe_koniq.pt (+ ViT-B-32.pt, cached text features) | re-trained on the official KonIQ-10k split (pyiqa 'liqe'); 'liqe_mix' = multi-dataset | KonIQ | hard requirement: both sides >= 224 px (assertion); uses 15 of the 224x224 patches (stride 32) picked by index stride -> top-left biased; output range 1-5 saturates (see sweep). raises an assertion for images with a side < 224 px | 79 | 647 | 224 |
| `arniqa` | ARNIQA (self-supervised distortion-manifold encoder + KonIQ ridge regressor). *Input:* ImageNet-normalised RGB, full image + bilinear half-scale copy through ResNet-50 | NR | ↑ | 0-1 | pyiqa `arniqa`; ARNIQA.pth + regressor_koniq10k.pth (+ torchvision resnet50 IMAGENET1K_V1) | encoder: SimCLR-style on the 140K pristine KADIS-700k images with synthetic distortions (no MOS); regressor: KonIQ-10k MOS | KonIQ, KADIS | regressor is a TorchScript archive (the only weight file that cannot be loaded with weights_only=True); regressor fitted on KonIQ. | 81 | 146 | 8 |
| `qualiclip` | QualiCLIP (opinion-unaware, CLIP RN50 fine-tuned by quality-aware ranking). *Input:* CLIP-normalised RGB at native resolution | NR | ↑ | 0-1 | pyiqa `qualiclip`; QualiCLIP.pth | self-supervised on the 140K pristine KADIS-700k images with synthetic degradations; no MOS labels | KADIS | needs >= 32 px; opinion-unaware (no MOS), trained on KADIS-700k pristine images + synthetic degradations. | 68 | 453 | 32 |
| `qualiclip_plus` (optional) | QualiCLIP+ (learned prompts, KonIQ). *Input:* as qualiclip | NR | ↑ | 0-1 | pyiqa `qualiclip+`; QualiCLIP+_koniq.pth | QualiCLIP backbone + prompts fitted on KonIQ-10k MOS | KonIQ, KADIS | prompts fitted on KonIQ MOS. | 83 | 456 | 32 |
| `lr_cons_psnr` | Low-resolution consistency: PSNR(bicubic_down(SR), LR input). *Input:* RGB, 3-channel MSE on [0,1], no shave; bicubic_down = srq_common (antialiased bicubic, a=-0.5) followed by clamp to [0,1] (as in make_lr; NOT quantised); LR from --lr-dir or make_lr(HR) when absent | EXTRA | ↑ | 0-100 dB (capped) | native (native); none | none | none | bicubic_up(LR) itself only reaches ~37 dB because bicubic_down o bicubic_up is not the identity; ceiling for the HR image ~58.9 dB (8-bit LR); clamp to [0,1] matters (without it min 54.0 dB on HR). the clamp matters: without it the bicubic overshoot on saturated edges lowers the score of the HR image itself (min 54.0 dB instead of ~58.9 dB over 8 test images). The HR image scores ~58.9 dB (8-bit quantisation of the stored LR) -> ceiling for LR-consistent SR | 34 | 1 | 8 |
| `dino_sim_hr` | DINOv2 ViT-S/14 CLS-token cosine similarity, SR vs HR (semantic fidelity). *Input:* both images squashed to 448x448 (bicubic, antialias), ImageNet mean/std, CLS of last layer (x_norm_clstoken) | EXTRA | ↑ | -1..1 (typ. 0.3-1) | native (dino); dinov2_vits14_pretrain.pth (official facebookresearch/dinov2 hub repo) | DINOv2 self-supervised on LVD-142M (no IQA data) | none | global CLS similarity: insensitive to small local/text changes (see H3 text probe); aspect ratio squashed. squash ignores aspect ratio identically for both images | 82 | 106 | 8 |
| `dino_dense_hr` (optional) | DINOv2 dense similarity: mean over the 32x32 patch grid of cos(patch_SR, patch_HR). *Input:* as dino_sim_hr (x_norm_patchtokens) | EXTRA | ↑ | -1..1 | native (dino); dinov2_vits14_pretrain.pth | LVD-142M | none | spatially aligned token-wise cosine; sensitive to shifts; aspect ratio squashed. spatially aligned comparison -> also penalises shifted/hallucinated content | 81 | 106 | 8 |
| `dino_sim_lr` | DINOv2 CLS cosine similarity, SR vs bicubic_up(LR input) (consistency with the observation). *Input:* as dino_sim_hr; reference = srq_common.bicubic_up(LR) | EXTRA | ↑ | -1..1 | native (dino); dinov2_vits14_pretrain.pth | LVD-142M | none | reference is bicubic_up(LR): a blurry image, so a sharp correct SR scores < 1 here. | 76 | 110 | 8 |
| `dino_dense_lr` (optional) | DINOv2 dense patch similarity, SR vs bicubic_up(LR). *Input:* as dino_dense_hr | EXTRA | ↑ | -1..1 | native (dino); dinov2_vits14_pretrain.pth | LVD-142M | none | as dino_sim_lr (dense). | 77 | 110 | 8 |
| `clip_sim_hr` | CLIP ViT-B/32 image-embedding cosine similarity, SR vs HR. *Input:* both images squashed to 224x224 (bicubic, antialias), OpenAI CLIP mean/std, fp32 | EXTRA | ↑ | -1..1 (typ. 0.5-1) | native (clip); ViT-B-32.pt (OpenAI, sha256 40d36571...) | CLIP: 400M web image-text pairs; no IQA data | none | 224x224 squash of the whole image; coarse semantic similarity only. | 48 | 584 | 8 |
| `clip_sim_lr` (optional) | CLIP ViT-B/32 cosine similarity, SR vs bicubic_up(LR). *Input:* as clip_sim_hr | EXTRA | ↑ | -1..1 | native (clip); ViT-B-32.pt | CLIP 400M pairs | none | as clip_sim_hr; reference bicubic_up(LR). | 48 | 587 | 8 |

## 3. Leakage matrix (weights fitted on data of the evaluation sets of this literature)

`X` = the released weights were fitted on (images and/or labels of) that data set; `(x)` = partial/indirect (only a regressor or only prompts; or possible content overlap, UNVERIFIED). No weight file in the registry is documented (in the sources listed in Sec. 7) as trained on QADS. The data sets of *this study* (Set5, Set14, BSD100, Urban100, DIV2K-val) are not used for fitting by any of the weights, with the possible exception of content overlap with Berkeley-segmentation images (`BSDsrc`: NIQE corpus and NRQM source images are drawn from that database; overlap with BSD100 is UNVERIFIED).

| id | PIPAL | KADID | KonIQ | BAPPS | Ma | QADS | LIVE | PieAPP | KADIS | BSDsrc |
|---|---|---|---|---|---|---|---|---|---|---|
| `lpips_alex` |  |  |  | X |  |  |  |  |  |  |
| `lpips_vgg` |  |  |  | X |  |  |  |  |  |  |
| `dists` |  | X |  |  |  |  |  |  |  |  |
| `topiq_fr` |  | X |  |  |  |  |  |  |  |  |
| `topiq_fr_pipal` | X |  |  |  |  |  |  |  |  |  |
| `pieapp` |  |  |  |  |  |  |  | X |  |  |
| `niqe` |  |  |  |  |  |  |  |  |  | (x) |
| `brisque` |  |  |  |  |  |  | X |  |  |  |
| `nrqm` |  |  |  |  | X |  |  |  |  | (x) |
| `pi` |  |  |  |  | X (via NRQM) |  |  |  |  | (x) |
| `musiq` |  |  | X |  |  |  |  |  |  |  |
| `maniqa` |  |  | X |  |  |  |  |  |  |  |
| `maniqa_pipal` | X |  |  |  |  |  |  |  |  |  |
| `clipiqa_plus` |  |  | (x) prompts |  |  |  |  |  |  |  |
| `topiq_nr` |  |  | X |  |  |  |  |  |  |  |
| `liqe` |  |  | X |  |  |  |  |  |  |  |
| `arniqa` |  |  | (x) regressor |  |  |  |  |  | X (encoder) |  |
| `qualiclip` |  |  |  |  |  |  |  |  | X (images only) |  |
| `qualiclip_plus` |  |  | (x) prompts |  |  |  |  |  | X (images only) |  |

Metrics with no X in this matrix are fit-free (psnr_y, ssim_y, ms_ssim, fsim, vif, lr_cons_psnr), zero-shot (clipiqa) or built on self-supervised backbones without IQA data (dino_*, clip_*). Note that *every* learned metric also inherits its ImageNet / web-scale pretraining (listed in the 'training data' column).

## 4. Direction / monotonicity audit (measured)

8 benchmark HR images (2 each from Set14, BSD100, Urban100, DIV2K-val; native <=512 px), 5 degradations x 5 levels (blur sigma 0/0.5/1/2/4; Gaussian noise sigma 0/2.5/5/10/20 of 255; JPEG quality clean/90/50/20/5; bicubic down-up factor 1/2/3/4/6; unsharp-mask amount 0/0.5/1/2/4 at sigma 1.5). FR metrics compare the degraded image with the clean one, NR metrics score the degraded image. Cell = fraction of the 8 images whose 5-level sequence is monotone in the expected direction / mean Spearman(level, oriented score) (expected -1). Raw numbers: `results/metrics_degradation_sweep.csv`, summary `results/metrics_direction_check.csv`.

| id | mode | dir | blur | noise | jpeg | downup | sharpen |
|---|---|---|---|---|---|---|---|
| `psnr_y` | FR | ↑ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `ssim_y` | FR | ↑ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `lpips_alex` | FR | ↓ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `lpips_vgg` | FR | ↓ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `dists` | FR | ↓ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `ms_ssim` | FR | ↑ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `fsim` | FR | ↑ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `vif` | FR | ↑ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `topiq_fr` | FR | ↑ | 0.88 / -0.99 **!** | 0.00 / -0.79 **!** | 0.12 / -0.89 **!** | 1.00 / -1.00 | n/a |
| `topiq_fr_pipal` | FR | ↑ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `pieapp` | FR | ↓ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `niqe` | NR | ↓ | 0.38 / -0.91 **!** | 0.75 / -0.97 **!** | 0.00 / -0.65 **!** | 0.88 / -0.99 **!** | n/a |
| `brisque` | NR | ↓ | 0.62 / -0.96 **!** | 0.62 / -0.86 **!** | 0.50 / -0.79 **!** | 1.00 / -1.00 | n/a |
| `nrqm` | NR | ↑ | 0.50 / -0.95 **!** | 0.12 / -0.12 **!** | 0.00 / -0.82 **!** | 1.00 / -1.00 | n/a |
| `pi` | NR | ↓ | 0.50 / -0.95 **!** | 0.62 / -0.94 **!** | 0.00 / -0.66 **!** | 0.88 / -0.99 **!** | n/a |
| `musiq` | NR | ↑ | 1.00 / -1.00 | 0.88 / -0.99 **!** | 0.38 / -0.89 **!** | 1.00 / -1.00 | n/a |
| `maniqa` | NR | ↑ | 0.75 / -0.97 **!** | 1.00 / -1.00 | 0.12 / -0.64 **!** | 1.00 / -1.00 | n/a |
| `maniqa_pipal` | NR | ↑ | 1.00 / -1.00 | 0.75 / -0.95 **!** | 0.12 / -0.60 **!** | 1.00 / -1.00 | n/a |
| `clipiqa` | NR | ↑ | 0.75 / -0.97 **!** | 0.25 / -0.64 **!** | 0.75 / -0.97 **!** | 0.62 / -0.96 **!** | n/a |
| `clipiqa_plus` | NR | ↑ | 1.00 / -1.00 | 0.62 / -0.94 **!** | 0.25 / -0.89 **!** | 0.88 / -0.99 **!** | n/a |
| `topiq_nr` | NR | ↑ | 1.00 / -1.00 | 1.00 / -1.00 | 0.50 / -0.95 **!** | 1.00 / -1.00 | n/a |
| `liqe` | NR | ↑ | 0.75 / -0.97 **!** | 0.62 / -0.96 **!** | 0.62 / -0.96 **!** | 0.62 / -0.96 **!** | n/a |
| `arniqa` | NR | ↑ | 0.25 / -0.90 **!** | 0.38 / -0.89 **!** | 0.25 / -0.93 **!** | 1.00 / -1.00 | n/a |
| `qualiclip` | NR | ↑ | 0.50 / -0.93 **!** | 0.75 / -0.97 **!** | 0.38 / -0.78 **!** | 0.88 / -0.96 **!** | n/a |
| `qualiclip_plus` | NR | ↑ | 1.00 / -1.00 | 0.75 / -0.97 **!** | 0.50 / -0.85 **!** | 0.62 / -0.94 **!** | n/a |
| `lr_cons_psnr` | EXTRA | ↑ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `dino_sim_hr` | EXTRA | ↑ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `dino_dense_hr` | EXTRA | ↑ | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `dino_sim_lr` | EXTRA | ↑ | 0.00 / +0.45 **!** | 0.00 / +0.20 **!** | 0.00 / -0.14 **!** | 0.00 / +0.50 **!** | n/a |
| `dino_dense_lr` | EXTRA | ↑ | 0.00 / +0.51 **!** | 0.12 / +0.10 **!** | 0.00 / -0.23 **!** | 0.00 / +0.57 **!** | n/a |
| `clip_sim_hr` | EXTRA | ↑ | 1.00 / -1.00 | 0.88 / -0.99 **!** | 1.00 / -1.00 | 1.00 / -1.00 | n/a |
| `clip_sim_lr` | EXTRA | ↑ | 0.00 / +0.05 **!** | 0.38 / -0.80 **!** | 0.50 / -0.95 **!** | 0.00 / +0.62 **!** | n/a |

`!` = at least one image shows a violation. The per-image raw values are in the sweep CSV; interpretation: see the direction-check discussion in the paper.

## 5. Quirks encountered

1. **pyiqa `psnry` / `ssim` are not the SR-standard PSNR-Y / SSIM-Y.** They use the full-range YIQ luma (0.299R+0.587G+0.114B, rounded for SSIM) without border shave; the SR convention (MATLAB `rgb2ycbcr`, BasicSR, NTIRE `utils_image.py`, `srq_common.rgb_to_y`) is BT.601 studio-swing Y' (16-235) with a 4-px shave. Measured on 4 images: `psnr_y` - pyiqa `psnry` = +1.32 dB without shave (exactly 20log10(255/219)) and +1.89 dB on average with the shave. The native `psnr_y`/`ssim_y` agree with skimage to 0 dB / 4e-15 and with the NTIRE-2025 `calculate_psnr/ssim` to 4e-6 dB / 5e-9.
2. pyiqa `ssim` additionally applies a ReLU to the contrast-structure term and (for `test_y_channel`) rounds Y to integers; ours follows the textbook/skimage definition (population covariance, valid window).
3. **Argument order.** pyiqa FR metrics are called `metric(distorted, reference)`; the engine always passes `(sr, hr)`. LPIPS, DISTS, PSNR/SSIM, MS-SSIM, FSIM, DINO/CLIP similarities are symmetric (measured gap <= 1e-7 relative); VIF, TOPIQ-FR and PieAPP are not.
4. Identity inputs: `lpips` 0, `dists` 1.2e-7, `pieapp` -4e-9, `ms_ssim`/`fsim` 1, `vif` 0.999999, **`topiq_fr` 0.92 and `topiq_fr_pipal` 0.84** (learned regressors are not calibrated to 1), DINO/CLIP 1 +- 1e-7, `psnr_y` capped at 100 dB.
5. **`pi` (pyiqa) != 0.5*((10-nrqm)+niqe)** computed from the standalone columns: pyiqa's `pi` uses YCbCr luma and a 4-px crop for both terms (the PIRM setting), the standalone `nrqm`/`niqe` use YIQ luma and no crop. composites.perceptual_index uses the formula on the standalone columns; `pi` is available as its own column. Mean |diff| 0.175 (max 0.279) on 8 images.
6. **NIQE** evaluates only whole 96x96 blocks anchored at the top-left corner (a 512x512 image -> 480x480 region); it fails for sides < 96 px. NRQM needs >= 96 px, PI >= 104 px.
7. **MANIQA default is the KonIQ model** (`ckpt_koniq10k.pt`, scale 0.8) -- also what the NTIRE-2025 script uses; `maniqa_pipal` is a different checkpoint (PIPAL). At test time MANIQA scores 20 uniformly spaced 224x224 crops, but because pyiqa keeps the first 20 of a 5x5 grid the last crop row is dropped: the bottom (H-224)/4 pixel rows are never seen.
8. **LIQE** asserts that both sides are >= 224 px and averages 15 patches taken at an index stride of floor(n/15) over the row-major patch grid -> the lower part of the image is under-sampled (512x512: 100 patches, indices 0,6,...,84).
9. **CLIP-IQA** in pyiqa feeds the NATIVE-resolution image to CLIP RN50 (no resize, positional embedding disabled) and averages 5 antonym prompt pairs; the original paper uses one pair at 224 px. The NTIRE-2025 score uses exactly this pyiqa default.
10. **DISTS** is computed at native resolution (pyiqa and NTIRE); the DISTS authors' demo code resizes images whose shorter side is > 256 px to 256 px.
11. **TF32.** PyTorch enables cuDNN TF32 convolutions by default; the engine disables TF32 (strict fp32). Against the official NTIRE-2025 `eval.py` on 6 images this costs: LPIPS <= 2.0e-5, DISTS <= 1.0e-5, MUSIQ <= 1.4e-2, MANIQA <= 2.3e-5, CLIP-IQA <= 6.4e-4 per image (NIQE, PSNR, SSIM identical) and 2.5e-5 in the 'Total Score'. With cuDNN TF32 enabled in-process, plain pyiqa calls reproduce the official script's per-image numbers bit-for-bit (residual 0.0), i.e. the whole difference is TF32 rounding.
12. The official `eval.py` sets `HF_ENDPOINT=https://hf-mirror.com` at start-up; the cross-check ran a copy without that line (a patched *copy* in `$SCR/work/metrics/official_xcheck`, the original is untouched, sha256 c8f6e066...). It also needs `sys.path` to contain its own directory (not the case under `python -I`) -- patched the same way.
13. **ARNIQA**'s KonIQ regressor is a TorchScript archive; `torch.load(weights_only=True)` refuses it, the engine then falls back to `weights_only=False` and logs it (`engine.weights_only_fallbacks`). It is the only fallback among all 32 metrics. All other checkpoints load with `weights_only=True`.
14. **Weight cache.** Nothing is ever written to `~/.cache`: the engine builds a symlink overlay in `$SCR/work/metrics/cache` (torch-hub + HuggingFace) and uses it as the cache of the process. All 32 metrics ran from already-cached weights (no download).
15. **LR consistency.** `bicubic_up(LR)` obtains only ~37 dB because the antialiased bicubic downsampler is not the inverse of bicubic upsampling; the HR image reaches 58.9-59.3 dB (8-bit quantisation of the stored LR, theory 58.92 dB). The clamp to [0,1] of `bicubic_down(SR)` is needed: without it the HR image of one test image scored 54.0 dB because the bicubic kernel overshoots on saturated edges while the stored LR was clamped. The derived LR (`make_lr(HR)`) is computed on the CPU: the GPU version differs by 1 LSB in rare pixels (4e-7 dB effect).
16. **DINOv2 / CLIP similarities** squash both images to 448x448 (DINO) / 224x224 (CLIP) irrespective of aspect ratio; DINO uses the official `facebookresearch/dinov2` hub repo + `dinov2_vits14_pretrain.pth` (loaded with `weights_only=True`), CLIP the OpenAI `ViT-B-32.pt` (sha256 verified), both in fp32.
17. Inputs: PNG -> float32 k/255; float inputs must be in [0,1] (overshoot <= 0.02 is clamped, a 0..255 float array is rejected). SR and HR must have identical size (Protocol v1) -- a mismatch raises. `evaluate_sr.py --hr-crop auto` applies `crop_to_multiple(HR,4,512)` only when that makes HR match the SR size.
18. pyiqa `create_metric` prints to stdout and logs; `openai-clip` (PyPI) imports the deprecated `pkg_resources`; both are silenced in the engine.

## 6. Considered but not in the registry

* **qalign (pyiqa)** -- VLM scorer (7B) loaded with `trust_remote_code=True`; the project brief records that pyiqa's Q-Align import is broken with transformers 4.56 (`Cache` NameError). Not re-tested by the METRICS agent (it would execute remote code); VLM judges are the VLM agent's slice (`code/vlm_iqa.py`).
* **everything else in `pyiqa.list_models()` (93 names)** -- not requested; the 20 canonical ids of Protocol v1 plus arniqa, qualiclip, qualiclip+ and six optional FR extras (ms_ssim, fsim, vif, topiq_fr, topiq_fr_pipal, pieapp) were all loaded and run successfully -- no requested metric had to be dropped.

## 7. Sources of the training-data / licence statements

* LPIPS: linear layers on frozen ImageNet nets, trained on BAPPS 2AFC `train/traditional`+`train/cnn` (superres/deblur/color/frameinterp are validation-only sets) -- https://github.com/richzhang/PerceptualSimilarity (README, dataset section) ; arXiv:1801.03924 (Sec. 'Does training on traditional and CNN-based distortions transfer...')
* DISTS: weights fitted on KADID-10k (+ DTD textures for the texture-invariance term) -- arXiv:2004.07728, Sec. 2.4 'Model Training'
* TOPIQ-FR/NR: KADID-10k, PIPAL (FR) and KonIQ-10k (NR) training sets -- arXiv:2308.03060 (Tab. I/III); pyiqa model names cfanet_fr_kadid / cfanet_fr_pipal / cfanet_nr_koniq
* NIQE: MVG fitted to 125 pristine natural images (copyright-free Flickr + Berkeley segmentation DB), no human scores -- Mittal et al., IEEE SPL 2013, Sec. III-B (live.ece.utexas.edu/publications/2013/mittal2013.pdf)
* BRISQUE: SVR calibrated on LIVE IQA (DMOS) per the paper; the pyiqa weights are piq's port of the MATLAB model -- Mittal et al., IEEE TIP 2012; piq/brisque.py header comments
* NRQM (Ma): regression on perceptual scores of 1,620 SR images (180 LR inputs from 30 BSD200 images, 9 SR methods: Bicubic, BP, Shan08, Glasner09, Yang10, Dong11, Yang13, Timofte13, SRCNN; 50 subjects) -- arXiv:1612.05890 Sec. 3 and 5; github.com/chaoma99/sr-metric
* MUSIQ koniq / MANIQA koniq|pipal|kadid checkpoints -- github.com/google-research/google-research/tree/master/musiq (README); github.com/IIGROUP/MANIQA (README, 'Checkpoints' table); arXiv:2204.08958
* CLIP-IQA zero-shot / CLIP-IQA+ prompts fitted with CoOp on KonIQ-10k -- arXiv:2207.12396 (Sec. 'CLIP-IQA+', training details)
* LIQE (`liqe` = re-trained on the official KonIQ-10k split; `liqe_mix` = multi-dataset) -- github.com/zwx8981/LIQE README (as quoted from the pyiqa usage snippet)
* ARNIQA: encoder trained on the 140K pristine KADIS-700k images (synthetic distortions, no MOS); ridge regressor on KonIQ-10k (pyiqa default) -- arXiv:2310.14918; github.com/miccunifi/ARNIQA README
* QualiCLIP: self-supervised on the 140K pristine KADIS-700k images; no MOS -- arXiv:2403.11176 (Sec. 3.2)
* DINOv2 trained on LVD-142M (Apache-2.0) -- local hub repo MODEL_CARD.md; arXiv:2304.07193
* CLIP trained on 400M image-text pairs; MIT licence -- arXiv:2103.00020; github.com/openai/CLIP LICENSE
* pyiqa code: PolyForm Noncommercial 1.0.0; pyiqa weight repo `chaofengc/IQA-PyTorch-Weights`: cc-by-nc-sa-4.0 (some weights are redistributed official weights with their own licences) -- github.com/chaofengc/IQA-PyTorch LICENSE; huggingface.co/chaofengc/IQA-PyTorch-Weights model card
* NTIRE-2025 x4 SR perceptual score definition and official script -- arXiv:2504.14582; github.com/zhengchen1999/NTIRE2025_ImageSR_x4 (eval.py sha256 c8f6e066...); docs/ntire2025_perception_score.md

## 8. Weight files actually loaded (sha256) and reproduction

| metric | file | size MiB | sha256 | source |
|---|---|---|---|---|
| `lpips_alex` | `alexnet-owt-7be5be79.pth` | 233.1 | `7be5be791159472b…` | https://download.pytorch.org/models/alexnet-owt-7be5be79.pth |
| `lpips_alex` | `LPIPS_v0.1_alex-df73285e.pth` | 0.0 | `df73285e35b22355…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/LPIPS_v0.1_alex-df73285e.pth |
| `lpips_vgg` | `vgg16-397923af.pth` | 527.8 | `397923af8e79cdbb…` | https://download.pytorch.org/models/vgg16-397923af.pth |
| `lpips_vgg` | `LPIPS_v0.1_vgg-a78928a0.pth` | 0.0 | `a78928a0af1e5f0f…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/LPIPS_v0.1_vgg-a78928a0.pth |
| `dists` | `vgg16-397923af.pth` | 527.8 | `397923af8e79cdbb…` | https://download.pytorch.org/models/vgg16-397923af.pth |
| `dists` | `DISTS_weights-f5e65c96.pth` | 0.0 | `f5e65c96230b7f6c…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/DISTS_weights-f5e65c96.pth |
| `topiq_fr` | `773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb` | 97.7 | `773525d5821de224…` | https://huggingface.co/timm/resnet50.a1_in1k (HF hub blob 773525d5821de224f8f30c33377b7a795d7863e08522698200d3 |
| `topiq_fr` | `cfanet_fr_kadid_res50-2c4cc61d.pth` | 137.9 | `2c4cc61d1377b16d…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/cfanet_fr_kadid_res50-2c4cc61d.pth |
| `topiq_fr_pipal` | `773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb` | 97.7 | `773525d5821de224…` | https://huggingface.co/timm/resnet50.a1_in1k (HF hub blob 773525d5821de224f8f30c33377b7a795d7863e08522698200d3 |
| `topiq_fr_pipal` | `cfanet_fr_pipal_res50-69bbe5ba.pth` | 137.9 | `69bbe5ba7a5a8903…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/cfanet_fr_pipal_res50-69bbe5ba.pth |
| `pieapp` | `PieAPPv0.1-0937b014.pth` | 260.8 | `0937b01480c7a637…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/PieAPPv0.1-0937b014.pth |
| `niqe` | `niqe_modelparameters.mat` | 0.0 | `fa2aa4d12dd9595c…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/niqe_modelparameters.mat |
| `brisque` | `brisque_svm_weights.pth` | 0.1 | `e5b048ef5325bae6…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/brisque_svm_weights.pth |
| `nrqm` | `NRQM_model.mat` | 66.2 | `4142385df9f7f3e9…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/NRQM_model.mat |
| `pi` | `NRQM_model.mat` | 66.2 | `4142385df9f7f3e9…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/NRQM_model.mat |
| `pi` | `niqe_modelparameters.mat` | 0.0 | `fa2aa4d12dd9595c…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/niqe_modelparameters.mat |
| `musiq` | `musiq_koniq_ckpt-e95806b9.pth` | 103.6 | `e95806b9eae5f381…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/musiq_koniq_ckpt-e95806b9.pth |
| `maniqa` | `45333d3cd3366ed0f57e94b93655eeb8895b4610ddf2a5a7ca7b2410874ea0c9` | 330.3 | `45333d3cd3366ed0…` | https://huggingface.co/timm/vit_base_patch8_224.augreg2_in21k_ft_in1k (HF hub blob 45333d3cd3366ed0f57e94b9365 |
| `maniqa` | `ckpt_koniq10k.pt` | 518.2 | `a207f8ab57322e6b…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/ckpt_koniq10k.pt |
| `maniqa_pipal` | `45333d3cd3366ed0f57e94b93655eeb8895b4610ddf2a5a7ca7b2410874ea0c9` | 330.3 | `45333d3cd3366ed0…` | https://huggingface.co/timm/vit_base_patch8_224.augreg2_in21k_ft_in1k (HF hub blob 45333d3cd3366ed0f57e94b9365 |
| `maniqa_pipal` | `MANIQA_PIPAL-ae6d356b.pth` | 518.2 | `ae6d356bcd583ae3…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/MANIQA_PIPAL-ae6d356b.pth |
| `clipiqa` | `RN50.pt` | 244.0 | `afeb0e10f9e5a86d…` | https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b676 |
| `clipiqa_plus` | `RN50.pt` | 244.0 | `afeb0e10f9e5a86d…` | https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b676 |
| `clipiqa_plus` | `CLIP-IQA%2B_learned_prompts-603f3273.pth` | 0.0 | `603f3273b6e8a75b…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/CLIP-IQA+_learned_prompts-603f3273.pth |
| `topiq_nr` | `773525d5821de224f8f30c33377b7a795d7863e08522698200d3217d3f2a41bb` | 97.7 | `773525d5821de224…` | https://huggingface.co/timm/resnet50.a1_in1k (HF hub blob 773525d5821de224f8f30c33377b7a795d7863e08522698200d3 |
| `topiq_nr` | `cfanet_nr_koniq_res50-9a73138b.pth` | 172.8 | `9a73138beb3748dd…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/cfanet_nr_koniq_res50-9a73138b.pth |
| `liqe` | `ViT-B-32.pt` | 337.6 | `40d365715913c9da…` | https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950a |
| `liqe` | `liqe_koniq.pt` | 337.2 | `404c1a20ccfa7565…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/liqe_koniq.pt |
| `liqe` | `liqe_text_feat.pt` | 0.0 | `bb6699c7610d1cf3…` | generated locally by pyiqa (CLIP ViT-B/32 text features of the LIQE prompts; not downloaded) |
| `arniqa` | `ARNIQA.pth` | 107.0 | `ad2022e59b1040d5…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/ARNIQA.pth |
| `arniqa` | `regressor_koniq10k.pth` | 0.0 | `af8f127aca38a8e1…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/regressor_koniq10k.pth |
| `arniqa` | `resnet50-0676ba61.pth` | 97.8 | `0676ba61b6795bbe…` | https://download.pytorch.org/models/resnet50-0676ba61.pth |
| `qualiclip` | `RN50.pt` | 244.0 | `afeb0e10f9e5a86d…` | https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b676 |
| `qualiclip` | `QualiCLIP.pth` | 389.6 | `5818e085ac4b3d29…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/QualiCLIP.pth |
| `qualiclip_plus` | `RN50.pt` | 244.0 | `afeb0e10f9e5a86d…` | https://openaipublic.azureedge.net/clip/models/afeb0e10f9e5a86da6080e35cf09123aca3b358a0c3e3b6c78a7b63bc04b676 |
| `qualiclip_plus` | `QualiCLIP%2B_koniq.pth` | 2.1 | `450292893e96f38d…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/QualiCLIP+_koniq.pth |
| `qualiclip_plus` | `QualiCLIP.pth` | 389.6 | `5818e085ac4b3d29…` | https://huggingface.co/chaofengc/IQA-PyTorch-Weights/resolve/main/QualiCLIP.pth |
| `dino_sim_hr` | `dinov2_vits14_pretrain.pth` | 84.2 | `b938bf1bc15cd2ec…` | https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth (URL pattern of dinov2/hub/back |
| `dino_dense_hr` | `dinov2_vits14_pretrain.pth` | 84.2 | `b938bf1bc15cd2ec…` | https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth (URL pattern of dinov2/hub/back |
| `dino_sim_lr` | `dinov2_vits14_pretrain.pth` | 84.2 | `b938bf1bc15cd2ec…` | https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth (URL pattern of dinov2/hub/back |
| `dino_dense_lr` | `dinov2_vits14_pretrain.pth` | 84.2 | `b938bf1bc15cd2ec…` | https://dl.fbaipublicfiles.com/dinov2/dinov2_vits14/dinov2_vits14_pretrain.pth (URL pattern of dinov2/hub/back |
| `clip_sim_hr` | `ViT-B-32.pt` | 337.6 | `40d365715913c9da…` | https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950a |
| `clip_sim_lr` | `ViT-B-32.pt` | 337.6 | `40d365715913c9da…` | https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950a |

Full sha256 values: `results/metrics_weights_manifest.csv`.

```bash
PY=$SRQ_ROOT/.venv/bin/python; cd $SRQ_ROOT/code
(validation tests: see code/tests/ -- not all were completed; the direction/degradation checks in results/metrics_direction_check.csv were)
CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=8 $PY -I metrics_bench.py --out ../results/metrics_speed.csv        # speed/memory
$PY -I srq_metrics.py manifest ../results/metrics_weights_manifest.csv                                      # weight hashes
$PY -I metrics_make_catalog.py                                                                               # this file
```
