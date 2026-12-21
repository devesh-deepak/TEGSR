# VLM / LMM-based quality scorers and judge — report (agent: VLM-IQA)

Status: **Q-Align = DONE** (standalone port validated against the unmodified official code; run at scale).
**Reference-conditioned judge = see section 4.6 (production status)**.  Q-ReAlign-Pro-9B = working + validated, *not* run at scale (not requested).
All numbers below come from files under `revision/results/` (paths given); anything not verified is marked UNVERIFIED.

## 0. One-paragraph summary

* `pyiqa`'s `qalign` cannot work in transformers 4.56 (verified root cause in 3.1).  Instead of patching the remote code I wrote a
  self-contained re-implementation of the mPLUG-Owl2 inference graph (`vlm_iqa.py::QAlignScorer`, plain PyTorch, same parameter names as
  the checkpoint) and checked it against the **unmodified official code run under transformers 4.36.1** (the model card's pin):
  identical token ids, max |Δscore| 0.0052 over 40 images (mean 0.0010 on the first 10, 0.0018 on the other 30; SRCC 1.0000), ≤ 1 fp16 ulp on the logits.  It runs in the shared venv,
  ≈ 31 img/s, 15.6 GiB, bitwise reproducible for a fixed batch composition.
* Q-Align scores (1–5, higher = better) now exist for **25,639 images**: benchmark core (17 SR models + 5 seed-2 dirs + HR), text probe
  (17 models + HR × 600), SRIQA-Bench, DISRQAD, Ma2017, PIPAL (the lead's 60-test + 40-dev content subset): `revision/results/vlm/qalign__*.csv`.
* The judge (`PairJudge`, Qwen3.5-9B, prompt v3, images upscaled to ≥ 512 px) separates one-glyph semantic edits from MSE-matched benign
  degradations on the project's own text probe with **AUROC 0.992** (test split, 306 ids × 5 variants, no tuning on that data; AUROC 0.999 averaged over both image orders on a 200-pair sample).
  It has been run on **13,563 pairs** (text probe 17 × 600, SRIQA-Bench 1,000 SR rows vs GT, bench core 17 × 139): `results/vlm/judge__*.csv`, ≈ 4–5.6 pairs/s per GPU.
* Important Q-Align caveats (section 8): not monotone at *mild* distortion (JPEG-90 and σ=2–4 noise score *higher* than pristine — also with
  the official code), saturates at both ends, and its 448² pad-and-resize protocol means 256/288-px inputs (text probe, PIPAL) are upsampled.

## 1. Files

Code (`revision/code/`)

| file | purpose |
|---|---|
| `vlm_iqa.py` | public API + CLI: `QAlignScorer`, `QReAlignScorer`, `PairJudge` (+ the mPLUG-Owl2 inference port) |
| `vlm_iqa_run_qalign.py`, `vlm_iqa_run_judge.py` | resumable production drivers (write `results/vlm/*.csv`) |
| `vlm_iqa_oracle.py` | runs the **unmodified official Q-Align code** (transformers 4.36.1 scratch venv) — numerical reference |
| `vlm_iqa_validate.py` | monotonicity (blur/noise/JPEG), determinism, throughput, PIPAL smoke test |
| `vlm_iqa_judge_validate.py`, `vlm_iqa_judge_textprobe.py`, `vlm_iqa_judge_order_check.py` | judge validation (synthetic dev/test probe; project text-probe edit pairs; swapped-order + kernel-equivalence checks) |
| `vlm_iqa_pipal_baselines.py`, `vlm_iqa_summarize.py` | context numbers for the PIPAL smoke test; per-model summaries / human-MOS sanity table |

Results (`revision/results/`): `vlm_iqa_qalign_validation.json`, `vlm_iqa_qalign_monotonic.csv`, `vlm_iqa_qalign_oracle_check.json`,
`vlm_iqa_qrealign_validation.json`, `vlm_iqa_qrealign_monotonic.csv`, `vlm_iqa_{qalign,qrealign}_pipal_{validation.json,smoke.csv}`,
`vlm_iqa_pipal_smoke_baselines.json`, `vlm_iqa_judge_validation.json` (+`_test_pairs.csv`; dev grid of 10 prompt/resolution configs),
`vlm_iqa_judge_default_validation.json` (+`_test_pairs.csv`; the default config), `vlm_iqa_judge_textprobe_{summary.json,pairs.csv}`.

Production outputs (`revision/results/vlm/`)

| file | rows | columns |
|---|---|---|
| `qalign__bench.csv` | 3,197 = (17 models + 5 `*_s2` + `hr`) × 139 core ids | model,dataset,image_id,qalign |
| `qalign__textprobe.csv` | 10,800 = (17 models + `hr`) × 600 | model,id,qalign |
| `qalign__sriqa_bench.csv` / `qalign__disrqad.csv` / `qalign__ma2017.csv` | 1,100 (incl. 100 GT rows) / 2,722 / 1,620 | id,qalign |
| `qalign__pipal.csv` | 6,200 = test split (60 contents) + dev split (40 contents), RandomState(0) subsample of `lead_eval_human.py` | id,qalign |
| `judge__textprobe.csv` | 17 × 600 | model,id,p_same,mass |
| `judge__sriqa_bench.csv` | 1,000 SR rows (GT rows skipped), reference = the row's GT | id,p_same,mass |
| `judge__bench.csv` | 17 × 139 | model,dataset,image_id,p_same,mass |
| `summary_by_model.csv`, `human_sanity_srcc.csv`, `*_run_log.json`, `judge_order_check.json`, `judge_kernel_check.json` | summaries / logs / robustness checks | |

`id` is the loader's id (`human_data`); `qalign` ∈ [1,5]; `p_same` ∈ [0,1]; `mass` = probability mass on the Yes/No tokens (diagnostic).
No NaNs, no duplicate keys in the Q-Align files (checked).

## 2. Environments (what runs where) and how to reproduce

| interpreter | contents | used for |
|---|---|---|
| `revision/.venv/bin/python` (shared) | torch 2.10.0+cu128, transformers 4.56.0, tokenizers 0.22.2, sentencepiece 0.2.1, huggingface_hub 0.36.2, Pillow 12.2.0, numpy 2.4.4 — **nothing added** | `QAlignScorer` (+ everything that is not Qwen3.5) |
| `revision/.venv_vlm/bin/python` (new) | same `.pth` trick as the shared venv + **transformers 5.3.0, huggingface_hub 1.33.0, opencv-python-headless 4.11.0.86, fla-core 0.6.1** (all `--no-deps`; logged in `docs/env_additions.txt`) | `QReAlignScorer`, `PairJudge` (Qwen3.5 needs transformers ≥ 5.2; 4.56 raises "model type qwen3_5 not recognised") |
| `$SCR/work/vlm_iqa/venv_ref/bin/python` (scratch) | transformers 4.36.1 + tokenizers 0.15.2 (`--no-deps`) | numerical oracle only |

```bash
REV=$SRQ_ROOT; cd $REV/code
# Q-Align, per-image CSV for any folder (main venv):
CUDA_VISIBLE_DEVICES=3 $REV/.venv/bin/python -I vlm_iqa.py --model qalign --img-dir DIR --out scores.csv
# judge for aligned folders (stem-matched):
CUDA_VISIBLE_DEVICES=3 $REV/.venv_vlm/bin/python -I vlm_iqa.py --model judge --ref-dir HR_DIR --cand-dir SR_DIR --out p_same.csv
# production runs (resumable):
$REV/.venv/bin/python     -I vlm_iqa_run_qalign.py --stages bench,textprobe,human
$REV/.venv_vlm/bin/python -I vlm_iqa_run_judge.py  --stages textprobe,sriqa_bench,bench --claim
# numerical oracle (official code, pinned stack):
$SCR/work/vlm_iqa/venv_ref/bin/python -I vlm_iqa_oracle.py --out ORACLE.json IMG [IMG ...]
```
Python API: `QAlignScorer("cuda").score(path | PIL | [3,H,W] or [1,3,H,W] tensor in [0,1])` → float; a list / `[B,3,H,W]` tensor → list of floats
(batched, 8 per forward); `.score_probs(...)` also returns the 5 level probabilities.  `PairJudge("cuda").p_same(ref, cand)` → float
(`p_same_batch` for lists; `symmetric=True` averages both image orders).  No file is written into `~/.cache`; the weights are read
from the local HF cache (`huggingface_hub.snapshot_download(local_files_only=True)`), `.bin` shards via `torch.load(weights_only=True, mmap=True)`.
Env switch: `VLM_IQA_DISABLE_FLA=1` forces the pure-torch Gated-DeltaNet path (section 4.4).

GPU use: Q-Align 15.6 GiB peak, judge 18.9–19.5 GiB peak (both ≤ 20 GiB per process).  GPU 3 (the assigned MIG slice) was filled by other jobs for most of the
production window (13–14 GiB free), so Q-Align and the main judge worker ran on GPU 2 and the first judge session on GPU 7 (the alternates named in my original assignment);
a second judge worker used GPU 3 once ≥ 21 GiB became free, and the robustness checks and PIPAL re-runs also ran on GPU 3.

## 3. Q-Align (`q-future/one-align`, mPLUG-Owl2)

### 3.1 Why `pyiqa.create_metric("qalign")` fails, and what I did instead
* Reproduced (scratch `HF_MODULES_CACHE`, nothing written to `~/.cache`): `modeling_llama2.py` line 219 `past_key_value: Optional[Cache] = None`
  → `NameError: name 'Cache' is not defined`.  Cause (verified): the remote file does `from transformers.models.llama.modeling_llama import *`
  and in 4.56 that module defines `__all__ = [LlamaForCausalLM, LlamaModel, ...]`, so `Cache`, `LlamaMLP`, `LlamaRMSNorm`,
  `apply_rotary_pos_emb`, `repeat_kv`, ... are no longer exported (checked: all `False`).
* A minimal import patch is **not** enough: `replace_llama_modality_adaptive()` monkey-patches `transformers.models.llama.modeling_llama`
  globally (`LlamaAttention`, `LlamaDecoderLayer`, `LlamaModel.forward`, `LlamaForCausalLM.forward`) with code for the 4.36 Llama internals
  (old rotary-embedding / cache API).  I did not attempt to patch it (it would also silently change every other Llama in the process).
* Chosen route: `vlm_iqa.py::_MPLUGOwl2` — ~250 lines of plain PyTorch with the checkpoint's parameter names (ViT-L/14@448 + 6-layer visual
  abstractor with 64 learnable queries + eos token + LLaMA-2-7B whose k/v projections and RMSNorms are duplicated for text/image tokens
  ("multiway")).  Weights: `pytorch_model-0000{1,2}-of-00002.bin`, loaded with `assign=True` onto a meta-initialised module (bf16 → fp16 as the official
  loader does with `torch_dtype=float16`).  No dependence on transformers internals (only `sentencepiece` for the tokenizer model).

### 3.2 Exact protocol (identical to the official `QAlignScorer` / model card)
* Prompt: `USER: How would you rate the quality of this image?\n<|image|>\nASSISTANT: The quality of the image is`.
  Token ids (identical to the official `tokenizer_image_token` output, checked): `[1, 3148, 1001, 29901, 1128, 723, 366, 6554, 278, 11029, 310, 445, 1967, 29973, 13]`
  + 65 image embeddings (64 abstractor queries + `vit_eos`) + `[29871, 13, 22933, 9047, 13566, 29901, 450, 11029, 310, 278, 1967, 338]`.
* Image: pad to a square with the CLIP-mean colour `(122,116,104)` (centred; `image_aspect_ratio: pad`), PIL-bicubic resize to 448×448,
  /255, CLIP mean/std normalisation, fp16 (equal to `CLIPImageProcessor` of transformers 4.56 up to 5e-7).  Tensor inputs are rounded to the 8-bit grid first.
* Score: next-token logits restricted to the level words `excellent, good, fair, poor, bad` (ids 15129, 1781, 6534, 6460, 4319),
  softmax (fp32), expectation with weights `[5,4,3,2,1]` → 1…5 (the GitHub scorer uses `[1,.75,.5,.25,0]`; `(s−1)/4` maps one onto the other, rankings identical).
* fp16 weights, batch size 8 for all production runs (fixed so that results are bitwise reproducible).

### 3.3 Verification against the unmodified official code (`results/vlm_iqa_qalign_oracle_check.json`)
Official code = the snapshot's remote code, unchanged, transformers 4.36.1, `attn_implementation="eager"`, fp16, `model.score()` (+ an `icecream` stub).

| set | n | max abs Δscore | mean abs Δscore | note |
|---|---|---|---|---|
| 10 diverse images (clean, blur σ6, noise σ25, JPEG-10, non-square, 2K-crop, real night photo) | 10 | 0.0020 | 0.0010 | max Δlogit 0.0156 (= 1 fp16 ulp at magnitude 16–18) |
| 10 benchmark crops × {orig, JPEG-90, noise σ4} | 30 | 0.0052 | 0.0018 | SRCC 1.0000 |

The model card says the example image (`singapore_flyer.jpg`, sha256 09f86ecd…c2c644) scores **1.911**.  I could **not** reproduce that number even with
the official code itself: 1.851 (eager) / 1.852 (sdpa); the port gives 1.850; pad/resize/crop preprocessing variants give 1.850/1.670/1.709, bf16 1.855.
Cause unknown (the cached snapshot *is* the repo head, `dcc603b9…`, last modified 2024-05-14); the port matches the official code, which is what matters here.

### 3.4 Validation numbers
*Monotonicity* (10 images = 2 per benchmark, 7 levels, `results/vlm_iqa_qalign_monotonic.csv`; "strict" = score decreases at every step):

| degradation | mean score per level | mean Spearman(level, score) | strictly decreasing images |
|---|---|---|---|
| Gaussian blur σ = 0, .5, 1, 1.5, 2, 3, 4 px | 4.041, 3.818, 2.847, 2.296, 1.922, 1.470, 1.175 | −1.000 | 10/10 |
| AWGN σ = 0, 2, 4, 8, 12, 20, 30 (/255) | 4.041, **4.052, 4.092**, 3.847, 3.414, 2.669, 2.079 | −0.893 | 2/10 |
| JPEG q = orig, 90, 70, 50, 30, 15, 5 | 4.041, **4.264**, 3.986, 4.021, 3.794, 3.039, 1.302 | −0.829 | 2/10 |

→ monotone for blur; **not monotone at mild noise / JPEG-90** (+0.22 for JPEG-90, 8/10 images higher than pristine; the official code gives the same: 8/10, mean 4.04 → 4.26).
Q-ReAlign-Pro-9B (same images): blur −0.993 (8/10 strict), noise −0.975 (5/10), JPEG −0.896 (3/10), and no JPEG-90 bump (4.121 → 4.119).
Q-Align vs Q-ReAlign on these 210 image/condition pairs: SRCC 0.858 (per-image mean 0.907).

*Determinism* (40 images): repeat in the same process bitwise identical; shuffled batch composition identical (max Δ 0.0); batch 1 vs 8: max Δ 0.0038, mean 5e-4, SRCC 1.000;
two separate processes of the CLI over 24 images: byte-identical CSVs.

*Throughput / memory* at 512×512 (MIG 3g.47gb, shared with other jobs): bs 1 → 16.6 img/s, bs 8 → 30.6, bs 32 → 32.4; peak 15.4–16.5 GiB; load 6–8 s.
Production run (GPU 2, shared): **31.5 img/s** at bs 8, peak 15.6 GiB (`results/vlm/qalign_run_log.json`).

*PIPAL smoke test* — **SMOKE TEST, 320 images** (8 test-split contents × 40 random distortions, seed 0; `results/vlm_iqa_*_pipal_validation.json`), SRCC vs Elo-MOS with
content-cluster bootstrap 95 % CI: Q-Align **0.294** [0.104, 0.519] (KRCC 0.197, PLCC 0.289, mean within-content SRCC 0.407); Q-ReAlign-Pro-9B 0.469 [0.254, 0.674] (KRCC 0.319, PLCC 0.440; 0.470 when run with the pure-torch kernels, before `fla-core` was installed — the Q-ReAlign validation files `vlm_iqa_qrealign_{validation,monotonic}` were produced that way; the Q-Align re-run reproduced SRCC 0.29375801839561455 exactly).
Same 320 images, conventional NR metrics (`vlm_iqa_pipal_smoke_baselines.json`): MUSIQ 0.320, CLIP-IQA 0.420, NIQE 0.125, TOPIQ-NR 0.391, MANIQA 0.421, LIQE 0.432, ARNIQA 0.347, QualiCLIP 0.424.
So Q-Align is *not* better than the CLIP-family NR metrics on PIPAL-style SR distortions in this small sample (CIs overlap heavily).

*Descriptive check on the rows actually scored at scale* (`results/vlm/human_sanity_srcc.csv`; pooled SRCC with content-cluster bootstrap 95 % CI, 2,000 resamples;
the paper's statistics are computed by the lead's engine): SRIQA-Bench 0.592 [0.544, 0.641] (SR rows only 0.601; mean within-content SRCC 0.696; GT rows mean Q-Align 3.91 vs SR rows 3.57);
DISRQAD 0.660 [0.634, 0.686]; Ma2017 0.844 [0.819, 0.866]; PIPAL (100 contents, 6,200 rows) 0.328 [0.279, 0.375] (mean within-content 0.443).

### 3.5 What Q-Align says on the SR benchmarks (descriptive, `results/vlm/summary_by_model.csv`)
Bench core (139 images; mean ± se): `hr` 4.06 ± 0.04; seesr 4.16 (above GT), osediff 4.03, resshift 3.74, esrgan/bsrgan 3.71, ldm_sr 3.69, realesrgan 3.52, hat_l 3.47, swinir_gan 3.45,
swinir_cls 3.37, swin2sr_cls 3.36, rrdb_psnr 3.31, edsr 3.28, sd_x4 3.09, bsrnet 2.92, realesrnet 2.79, bicubic 1.90; seed-2 runs reproduce the seed-1 means within 0.03.
Text probe (256 px, 600 ids): `hr` 2.76; seesr 2.96, osediff 2.90, PSNR-oriented 2.78–2.83, GAN 2.37–2.62, bsrnet/realesrnet 2.17–2.18, bicubic 1.36.
On the bench only seesr scores above the GT (4.16 vs 4.06); on the text probe 7 of 17 outputs outscore their own GT image (seesr, osediff, hat_l, swinir_cls, rrdb_psnr, swin2sr_cls, edsr; the probe GT carries synthetic camera blur and sensor noise by construction).  Q-Align, an NR score that never sees the reference, therefore cannot be read as a fidelity measure — which is the reason for the reference-conditioned judge.

## 4. Reference-conditioned judge (`PairJudge`, Qwen3.5-9B)

### 4.1 Protocol (frozen for the production runs)
* Model: `Qwen/Qwen3.5-9B` (post-trained, instruction following, Apache-2.0; HF snapshot `c2022362…`), bf16, transformers 5.3.0, thinking **disabled** (`enable_thinking=False`).
* Chat text (built with the model's own template): `<|im_start|>user\nImage 1:<|vision_start|><|image_pad|><|vision_end|>Image 2:<|vision_start|><|image_pad|><|vision_end|>`
  `Do these two images contain exactly the same text and objects? Answer Yes or No.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n` (prompt id **v3**).
  Image 1 = reference (HR / GT), Image 2 = candidate (SR output).  Other prompts tried: `PairJudge.PROMPTS` v1, v2, v4, v5 (section 4.2).
* Images: both bicubically upscaled (PIL) so that the short side is ≥ 512 px (no-op for ≥ 512-px images), then the Qwen processor (patch 16, merge 2, native resolution).
* Output: `p_same = sigmoid(logsumexp(logit[Yes, yes, " Yes", YES]) − logsumexp(logit[No, no, " No", NO]))` at the first answer token; `mass` = P(Yes-like)+P(No-like).
  Order (reference, candidate), no symmetrisation.  A p near 0.5 means "undecided", not "half the content matches".

### 4.2 Validation 1 — synthetic probe with dev/test discipline (`results/vlm_iqa_judge_validation.json`, `..._default_validation.json`)
450 pairs generated on CPU (`vlm_iqa_judge_validate.py`): 30 text bases (sign words / confusable-glyph strings, DejaVu Bold) + 20 natural bases (BSD/Urban/DIV2K crops),
candidates degraded by bicubic ×4 down-up, JPEG-50 or AWGN σ10 (same degradations for both classes); negatives = one confusable glyph changed, a 96×96 patch replaced by another image's patch, or different content.
Prompt / resolution chosen on the **dev** third only (10 configs: v1–v5 × {native 256 px, 2× upscaled to 512}):

| | native 256 px | upscaled to 512 px |
|---|---|---|
| dev AUROC, text one-glyph edit (v1…v5) | 0.53 – 0.60 | 0.85 – 0.92 |
| dev AUROC, overall | 0.85 – 0.90 | 0.95 – 0.97 |

Upscaling is therefore mandatory for small images (`min_side=512`).  Dev selection picked v5:512 (criterion 0.959) vs v3:512 (0.953) — a difference far inside the noise of 10 text bases;
I kept the literal question **v3** as the default because v5 only talks about text.  Held-out **test** (306 pairs), v3:512: AUROC overall **0.996**, text one-glyph edit 0.998, different text 1.000,
natural patch swap 1.000, different image 1.000 (v5:512: 0.994 / 0.996 / 1.0 / 0.981 / 0.998; v3 at native 256 px: 0.906 / 0.680 / 0.981 / 1.0 / 1.0).
Mean p_same: faithful text 0.84, edited text 0.034, natural-image positives only **0.55** (bicubic-blur candidates 0.34, JPEG/noise 0.66) → p_same is **not calibrated across content types**; use it comparatively.
Identity pairs (img, img): mean p 0.993.

### 4.3 Validation 2 — the project's own MSE-matched text probe (`results/vlm_iqa_judge_textprobe_summary.json`; nothing tuned on it)
`$SCR/data/textprobe_edits`, test split, 306 ids: label 0 = `sem` (one confusable glyph changed), label 1 = blur / noise / shift / jpeg variants with the *same MSE* as the edit
(so PSNR cannot separate them).  Pairs (GT, variant), 1,530 pairs:

| variant | mean p_same | AUROC(sem vs variant) | paired acc. (p_sem < p_variant, same id) |
|---|---|---|---|
| sem (label 0) | 0.027 (median 0.0003) | — | — |
| blur | 0.889 | 0.991 | 0.997 |
| noise | 0.925 | 0.991 | 0.997 |
| shift | 0.983 | 0.996 | 1.000 |
| jpeg | 0.847 | 0.989 | 0.997 |
| **all benign** | | **0.992** | |

By category AUROC: sign 1.000, rnm_cld 1.000, confstr 1.000, random 1.000, **twin 0.968** (hardest: sign word vs its confusable twin); by letter height (HR px): small 0.987, mid 0.990, large 1.000.
98.9 % of benign pairs get p > 0.5, 2.0 % of semantic edits do.  (Run with the pure-torch kernels, GPU 3, 383 s = 4.0 pairs/s.)

### 4.4 Kernel path used for production (fla Triton vs pure torch)
The validation runs above used the transformers fallback for Qwen3.5's Gated-DeltaNet layers.  For the production runs `fla-core==0.6.1` (Triton kernels) was installed in `.venv_vlm`
because it is 1.44× faster (3.11 vs 2.16 pairs/s on 48 pairs, same GPU).  On those 48 pairs max |Δp| = 0.019, mean 0.0022, r = 0.99993.
Equivalence on a 200-pair random sample of the production run (`results/vlm/judge_kernel_check.json`; recomputed with the pure-torch kernels):
Pearson 0.998, Spearman 0.998, mean |Δp| 0.012, **max |Δp| 0.087**, 2/200 (1 %) decisions flip at 0.5 (differences concentrate on pairs with p near 0.5, where bf16 logit noise is amplified).
Model-level means over 600 ids are unaffected at the 3rd decimal, but individual p values from the two paths are not interchangeable — do not mix them within one table.
The production file was computed entirely with the fla kernels.  `VLM_IQA_DISABLE_FLA=1` restores the exact validation path.

### 4.5 Swapped-order (position-bias) check (`results/vlm/judge_order_check.json`)
(a) 200 random (model, id) SR pairs of the production text-probe run, `p_same(ref, cand)` vs `p_same(cand, ref)`: mean 0.642 vs 0.691 (swapped − forward = +0.049, Wilcoxon p = 0.0007),
mean |Δp| 0.108, Spearman 0.863 / Pearson 0.858; the hard decision (p > 0.5) flips for 12 % of pairs (71.5 % "same" with the reference first, 77.5 % with the candidate first).
(b) 100 one-glyph edits + 100 MSE-matched benign variants (text-probe edit pairs, test split): AUROC **0.9915** (GT first) / **0.9991** (candidate first) / **0.9993** (mean of both orders);
mean p of the edits 0.026 / 0.021, of the benign variants 0.901 / 0.908 (forward / swapped).
→ There is a mild position bias towards "same" when the candidate is shown first; ranking quality is not harmed (on this probe slightly *better* when swapped, n = 100 + 100).
Production values use the single (reference, candidate) order; `PairJudge.p_same(..., symmetric=True)` averages both orders (2× cost) if a bias-free score is wanted.
(The recomputed forward values reproduce the production CSV to 5e-7 on a different GPU and in a different process, i.e. the runs are reproducible.)

### 4.6 Production status and throughput
All three judge stages are complete — **13,563 pairs**, every value computed with the same frozen protocol (prompt v3, `min_side` 512, bf16, order (reference, candidate), fla kernels;
`results/vlm/judge_run_log.json` records the model/prompt/kernel info of every session).  No NaNs / duplicate keys; `mass` ≥ 0.993 everywhere (the model always answers Yes/No).

| stage | pairs | time | pairs/s | notes |
|---|---|---|---|---|
| textprobe (17 × 600, ref = `$SCR/data/textprobe/HR`) | 10,200 | ≈ 48 min wall, 2 workers | worker A 4.36 (GPU 2), worker B 3.83 (GPU 3) | A: 8,400 pairs over several sessions (1,936 of them from sessions interrupted by GPU-memory contention), B: 1,800 pairs (resshift, osediff, seesr; reverse order, claim files, part file merged into `judge__textprobe.csv`) |
| sriqa_bench (1,000 SR rows vs their GT, 512²) | 1,000 | 207 s | 4.84 | GT rows skipped |
| bench (17 × 139 core ids; one image's 17 outputs form one batch of 9 + 8) | 2,363 | 421 s | 5.61 | batch 9, peak 19.5 GiB |

Memory: weights 17.5 GiB, peak 18.9 GiB (batch 8) / 19.5 GiB (batch 9).  Throughput is set by GPU sharing, not by batch size: the same code gave 2.2 (torch kernels) / 3.1 (fla) pairs/s on a loaded MIG slice and 4.0 on a quieter GPU,
and batch 8 → 16 / 24 / 32 gave 4.0 → 3.4 / 3.4 / 3.4 pairs/s.  GPU 3 had only 13–14 GiB free during most of the window, so workers ran on GPU 7 / GPU 2 (alternates of my assignment) and, once 21 GiB became free, on GPU 3.

### 4.7 What the judge says at scale (descriptive; `results/vlm/summary_by_model.csv`, `human_sanity_srcc.csv`)
* Text probe, mean p_same over 600 ids: hat_l 0.89, swin2sr_cls 0.85, swinir_cls 0.85, rrdb_psnr 0.84, edsr 0.78, bicubic 0.76, resshift 0.71, esrgan 0.67, osediff 0.56, seesr 0.54, realesrnet 0.54, sd_x4 0.54,
  bsrnet 0.50, ldm_sr 0.45, swinir_gan 0.44, bsrgan 0.32, realesrgan 0.32 — PSNR-oriented models are judged the most faithful, GAN/diffusion models the least.
* Bench core (natural images), mean p_same: esrgan 0.39, resshift 0.38, bicubic 0.36, hat_l 0.32, swinir_cls 0.31, swin2sr_cls 0.31, rrdb_psnr 0.30, edsr 0.29, realesrnet 0.20, ldm_sr 0.19, seesr 0.17, sd_x4 0.17,
  bsrnet 0.16, osediff 0.15, swinir_gan 0.13, realesrgan 0.12, bsrgan 0.09 (share of pairs with p > 0.5: ≤ 0.32 for every model).  The absolute scale is much lower than on text and the order differs: compare within a dataset only.
* SRIQA-Bench SR rows vs their GT: mean p 0.09–0.21 per SR method (RealESRNet 0.21, SwinIR 0.20 … SeeSR 0.09; the dataset's `HGGT` rows 0.27).
* Agreement with human opinion: SRCC(p_same, MOS) on the 1,000 SRIQA-Bench SR rows = **−0.115** [−0.197, −0.032] pooled, **−0.248** mean within content (100 contents): the judge measures *fidelity to the reference*,
  and the humans' quality preference does not follow it (consistent with the perception–distortion conflict) — it is a semantic *gate*, not a quality score.
* SRCC(p_same, Q-Align) over all SR outputs: 0.226 (text probe, 10,200), −0.136 (bench, 2,363).

## 5. Q-ReAlign-Pro-9B (`q-future/Q-ReAlign-Pro-9B`, Qwen3.5-VL, optional second scorer)
Protocol = its model card: chat prompt "How would you rate the quality of this image?" (template default, i.e. `<think>\n` open) + stem "The quality of the image is",
level tokens `" excellent"…" bad"` (ids 8800, 1603, 6415, 7604, 3743), weights `[1,.75,.5,.25,0]`, returned as `1+4s` by default (`scale="0-1"` for the card's value).
bf16, 18.2 GiB peak at bs 8, 7.8 img/s at 512² (bs 8; 3.4 img/s at bs 1), repeat bitwise identical, batch 1 vs 8: max Δ 0.014 (bf16).
Validation numbers are in 3.4 (monotonicity, PIPAL smoke) and `results/vlm_iqa_qrealign_validation.json`.  Not run at scale; `python -I vlm_iqa.py --model qrealign --img-dir DIR --out CSV` (in `.venv_vlm`) does it.

## 6. Training data and leakage notes
| model | documented training data | consequence |
|---|---|---|
| Q-Align `one-align` | IQA: **KonIQ-10k + SPAQ + KADID-10k**; IAA: **AVA**; VQA: **LSVQ** (official README: `scripts/iqa_mix.sh`, `onealign.sh`); model card marks LIVE-C, LIVE, CSIQ, AGIQA as unseen | no PIPAL / SRIQA-Bench / DISRQAD / Ma2017 / RQI data → no leakage on the human sets. KADID-10k contains synthetic blur/noise/JPEG distortions, so the synthetic monotonicity test above is partly in-distribution. Content overlap with DIV2K/Flickr2K/BSD (Flickr-sourced KonIQ photos) was not checked (UNVERIFIED). |
| Q-ReAlign-Pro-9B | KonIQ + SPAQ + KADID + **AGIQA-20K** + AVA + LSVQ (its GitHub README) | same; additionally saw AI-generated-image quality data |
| Qwen3.5-9B (judge) | general multimodal instruction-following model; training data not documented in the model card (UNVERIFIED) | not an IQA model; Set5/Set14/BSD100/Urban100 are public and may have appeared in its pre-training — irrelevant for a relative same/different judgement but not excluded |
Licences (HF model cards / READMEs): one-align MIT; Q-ReAlign Apache-2.0; Qwen3.5-9B Apache-2.0.  Weight files used (SHA-256 = HF LFS object id = cache blob name; not re-hashed locally):
`one-align` shards `ca4cdc96…0fe3` (9,991,591,698 B), `d445a506…0729` (6,417,830,970 B); `Q-ReAlign-Pro-9B` shards `796bd71b…4642`, `a826d787…8b8c`, `3d6d9e10…6ef8`, `1e59839e…1b91`;
`Qwen3.5-9B` shards `db6f444b…380e`, `31c7d7e2…0330`, `7ec36ba3…adec`, `b62b0c4c…0c6` (full hashes: `ls -l` of the snapshot symlinks).

## 7. Runtime summary
Q-Align: 25,639 images in 13.5 min of scoring (31.5 img/s, `results/vlm/qalign_run_log.json`; + 8 s model load).  Judge: ≈ 3–4 pairs/s per GPU, limited by GPU sharing with other jobs (the process sits at ~100 % of one CPU core, but batch 8 → 32 gave no speed-up: 4.0 → 3.4 pairs/s);
see 4.6 for the production totals.  Everything is resumable (`results/vlm/*.csv` are append-only, keys skipped on restart).

## 8. Caveats / validity threats
1. **Q-Align is not monotone at mild distortion**: JPEG q90 (+0.22) and AWGN σ 2–4 (+0.01…+0.05) *raise* the score (confirmed with the official code) — a mildly JPEG-compressed GT can outscore the pristine PNG; relevant for H2.
   Floor/ceiling: heavy blur / JPEG-5 → 1.2–1.3, best clean images ≈ 5 (max observed 4.997).  The score is an expectation over a 5-level distribution, so it is bimodal-ish for ambiguous images; the 5 level probabilities are available via `score_probs` / the CLI.
2. **Resolution / aspect ratio**: every image is padded to a square and resized to 448².  512-px SR outputs are shrunk by 0.875, 256-px (text probe) and 288-px (PIPAL) images are *upsampled* 1.75× / 1.56×, and 480×320-type images lose effective resolution through padding.  Compare scores within a dataset, not across datasets with different native sizes.
3. fp16 precision: ±0.002 on a score (1 ulp of the logits); batch composition can change a score by ≤ 0.004 (SRCC 1.0).  Production used batch 8 throughout.
4. The model-card example value (1.911) is not reproduced by the official code itself (section 3.3).
5. PIPAL smoke test: 320 images / 8 contents, wide CIs; Q-Align is no better than CLIP-IQA/LIQE there.  It is an NR score that never sees the reference — by design it can prefer hallucinated sharp output (see 3.5).
6. **Judge**: p_same is a *relative* signal. Faithful-but-degraded natural images get only ≈ 0.55 on average (bicubic-blurred ≈ 0.34); different content/patch swaps get ≈ 0.0002–0.005; do not use 0.5 as a cross-content threshold.
   Small images need the 512-px upscaling (native 256-px reading: one-glyph AUROC ≈ 0.55–0.68).  Prompt, resolution and order effects: sections 4.2, 4.5.  Single backbone, zero-shot, synthetic + one project probe; not a calibrated probability.
7. Two code paths for the Gated-DeltaNet layers (fla Triton vs torch): individual p values differ by up to 0.09 (mean 0.012) — see 4.4; the production files use fla only.
   Mild position bias (+0.05 in p when the candidate is shown first) — see 4.5.  The absolute p scale depends on the content type (text probe mean 0.62, bench 0.24, SRIQA-Bench 0.145) and p_same is *anti*-correlated with human MOS on SRIQA-Bench (4.7).
8. Production runs used GPU 2 / GPU 7 (and GPU 3 for one worker late on) instead of only the assigned GPU 3, because GPU 3 had 13–14 GiB free (other jobs) for most of the window; footprint ≤ 20 GiB per process, at most one of my processes per GPU at a time.

## 9. Decisions / notes for the lead
* Suggested metric ids: `qalign` (↑, 1–5), `judge_p_same` (↑, 0–1, reference-conditioned; FR-type, needs HR/GT).
* If a calibrated gate is needed, tune its threshold on dev splits only; p_same ranks are more trustworthy than its absolute values.
* The judge is only defined where a reference exists: textprobe, bench, SRIQA-Bench SR rows (reference = the row's `ref_path`).  PIPAL has references too (not requested; `ref_path` available) but was not run.
