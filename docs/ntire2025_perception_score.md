# NTIRE 2025 x4 SR challenge — perception score, as actually defined and as actually computed

Written by REFERENCE-AUDITOR. Everything below was read from the cited sources or run locally on
2026-12-10; nothing is quoted from memory. Items I could not verify are marked UNVERIFIED.

## 0. TL;DR (what the lead needs)

1. **Formula (verified, equal-weight sum of six terms, NOT a weighted average):**

   `Score = (1 - LPIPS) + (1 - DISTS) + CLIP-IQA + MANIQA + MUSIQ/100 + max(0, (10 - NIQE)/10)`

   I re-computed this formula from the per-metric columns of Table 1 of the 2025 report (26 rows) and of the
   2026 report (31 rows) and reproduced every published "Perceptual Score" to within 1.6e-4 (rounding of the
   4-decimal table entries). So the formula is correct as printed, and there are no hidden weights.
2. **Aggregation order:** the official script first averages each metric over the 100 DIV2K test images, and only
   then applies the formula (including the `max(0, .)` clip on NIQE) to the six dataset means. It is *not* the mean of
   per-image scores. (`eval.py` lines 240-267; README: "The score is calculated on the averaged IQA scores.")
3. **pyiqa names used by the official script (`eval.py` lines 51-58):**
   `lpips`, `dists`, `niqe`, `musiq`, `maniqa`, `clipiqa` — i.e. the *default* variants:
   LPIPS-AlexNet v0.1; DISTS; NIQE (pyiqa native, Y channel); MUSIQ trained on KonIQ-10k; **MANIQA trained on
   KonIQ-10k (`scale=0.8`) — NOT the PIPAL variant `maniqa-pipal`**; **CLIP-IQA = zero-shot, RN50, pyiqa's 5-prompt-pair
   ensemble — NOT `clipiqa+`, and NOT the single "Good photo./Bad photo." prompt of the original paper.**
4. **Preprocessing — the report text and the public script DISAGREE.**
   * Report text (Sec. 2.2): "a 4-pixel border around each image is excluded, and the calculations are performed on the Y
     channel of the YCbCr color space" (all eight metrics).
   * Public `eval.py`: this is true only for PSNR and SSIM (`utils/utils_image.py`: mod-crop to a multiple of 4, shave 4 px,
     BT.601 Y channel). The six perceptual metrics are computed on the **full-size RGB image** (`F.to_tensor(PIL image)`,
     range [0,1]); there is no border shave and no Y conversion (the helper `rgb_to_ycrcb`, `eval.py` lines 41-45, is
     defined but never called). The only Y-channel step is inside pyiqa's NIQE (`test_y_channel=True`).
   * The Codalab/Codabench server code that produced the official leaderboard is not public; the GitHub `eval.py` is the
     only public script. Whether the server used identical code is UNVERIFIED (the report says only that "results are
     primarily based on the submissions made to the Codalab server" and that the GitHub script "can be found" there).
5. **NTIRE 2026 did NOT change the score.** The 2026 report (arXiv 2604.14558) prints the identical Eq. (1) and the same
   eight-metric protocol sentence; the 2026 repository's `eval.py` is **byte-identical** to the 2025 one
   (SHA-256 `c8f6e066f8db90337f4fbaa8ef183a2bf983b1e6da31177f4ac101ead83403de` for both). Only the platform changed
   (Codalab -> Codabench) and the number of teams (31 valid).
6. **Which paper defines it:** Chen et al., "NTIRE 2025 Challenge on Image Super-Resolution (x4): Methods and Results",
   CVPRW 2025, pp. 1525-1535, arXiv:2504.14582. It is NOT defined in the *efficient* SR report (Ren et al.,
   arXiv:2504.10686; see `reference_audit.md`).

## 1. Sources (all fetched by me)

| id | what | URL | checked |
|---|---|---|---|
| S1 | NTIRE 2025 x4 SR report, arXiv v1/v2/v3 (v3 dated 16 Jun 2026) — Sec. 2.2, Eq. (1), Table 1 | https://arxiv.org/abs/2504.14582 (PDF https://arxiv.org/pdf/2504.14582) | text identical in v1, v2, v3 for Sec. 2.2 |
| S2 | Published version: CVPRW 2025, pp. 1525-1535 | https://openaccess.thecvf.com/content/CVPR2025W/NTIRE/html/Chen_NTIRE_2025_Challenge_on_Image_Super-Resolution_x4_Methods_and_Results_CVPRW_2025_paper.html | page metadata read |
| S3 | Official code + eval script (MIT licence), repo HEAD `4c857ebc8c62c52e42277678136bed03b79905d1` (2025-07-23); `eval.py` last changed in commit `bf75eafd22` "Publish score weights." (2025-03-18) | https://github.com/zhengchen1999/NTIRE2025_ImageSR_x4 | cloned, read |
| S4 | NTIRE 2026 x4 SR report, arXiv:2604.14558 (v1 2026-04-16) — Sec. 2.2, Eq. (1), Table 1 | https://arxiv.org/abs/2604.14558 | read |
| S5 | 2026 repo (`eval.py` identical to S3's) HEAD `4143d8ce96072920fb11ed70a1b089df23366234` (2026-06-16) | https://github.com/zhengchen1999/NTIRE2026_ImageSR_x4 | cloned, `cmp` = identical |
| S6 | pyiqa (IQA-PyTorch) 0.1.13 sdist (newest release when the challenge ran; released 2024-10-19) and 0.1.14.1 (installed in our venv; released 2025-06-23) | https://pypi.org/project/pyiqa/ ; https://github.com/chaofengc/IQA-PyTorch | read `default_model_configs.py` and arch files of both |

## 2. The definition, quoted

### 2.1 Track definitions (S1, Sec. 2.2 "Track and Competition")
> "This year, the competition features two tracks: the Restoration track and the Perceptual track.
> **Restoration Track.** Consistent with last year's challenge [5], all teams are ranked based on the PSNR of their enhanced HR
> images compared to the GT HR images from the DIV2K testing dataset.
> **Perceptual Track.** This year, a perceptual track has been introduced. For this track, seven widely used IQA metrics are
> collected to evaluate the restored results thoroughly. These metrics include LPIPS, DISTS, CLIP-IQA, MANIQA, MUSIQ, and NIQE.
> The teams are ultimately ranked based on the overall perceptual score:"
>
> `Score = (1 − LPIPS) + (1 − DISTS) + CLIP-IQA + MANIQA + MUSIQ/100 + max(0, (10 − NIQE)/10).`   (Eq. 1)

Internal inconsistencies in the source itself (worth knowing before citing it): the text says "seven" metrics but lists six and
Eq. (1) has six terms; the Table 1 caption calls the score "a weighted average of seven perceptual metrics" although it is an
unweighted sum (range roughly 0-6, not an average); the GitHub README also lists "NIQA" for NIQE.
The 2026 report says "six widely used IQA metrics" in the text but still says "weighted combination of seven perceptual
metrics" in the Table 1 caption.

### 2.2 Evaluation protocol sentence (S1, Sec. 2.2; identical in S4 apart from "Codabench")
> "Evaluation Protocol. The evaluation process involves eight standard metrics: PSNR, SSIM, LPIPS, DISTS, NIQE, ManIQA, MUSIQ,
> and CLIP-IQA. For the evaluation, a 4-pixel border around each image is excluded, and the calculations are performed on the Y
> channel of the YCbCr color space. The results are primarily based on the submissions made to the Codalab server. Code submitted
> by participants is used for reproduction and verification, with small discrepancies in precision being considered acceptable.
> A script for calculating these metrics can be found at https://github.com/zhengchen1999/NTIRE2025_ImageSR_x4"

### 2.3 Overall ranking rule and data (S1, Table 1 caption and Sec. 2.1/3)
* Test set: DIV2K testing split, 100 images (0901-1000), LR by bicubic x4 downsampling; training data DIV2K, Flickr2K, LSDIR.
* "The ranking mainly depends on the higher ranking among the two tracks, and secondly on the average value of the rankings in the
  two tracks."
* 286 registered participants, 25 teams with valid entries (24 ranked). Restoration winner SamsungAICamera 33.46 dB;
  perceptual winner SNUCV, score 4.3472, **with only 22.53 dB PSNR (rank 24 of 24 on the restoration track)**.
* Sanity numbers usable as a unit test of an implementation of the formula (from Table 1, 2025):
  SNUCV: LPIPS 0.2113, DISTS 0.1082, NIQE 2.9635, ManIQA 0.4939, MUSIQ 71.4919, CLIP-IQA 0.7543 -> score 4.3472 (formula gives 4.3473).
  SamsungAICamera: LPIPS 0.1681, DISTS 0.0929, NIQE 4.4089, ManIQA 0.3566, MUSIQ 62.1058, CLIP-IQA 0.4934 -> 3.7692 (formula 3.7692).

### 2.4 Official code (S3 `eval.py`; line numbers refer to the file at commit 4c857eb)
```python
51        self.iqa_metrics = {
52            'lpips': pyiqa.create_metric('lpips', device=self.device),
53            'dists': pyiqa.create_metric('dists', device=self.device),
54            'niqe': pyiqa.create_metric('niqe', device=self.device),
55            'musiq': pyiqa.create_metric('musiq', device=self.device),
56            'maniqa': pyiqa.create_metric('maniqa', device=self.device),
57            'clipiqa': pyiqa.create_metric('clipiqa', device=self.device)
...
94            output_tensor = F.to_tensor(output_image).unsqueeze(0).to(self.device)     # PIL -> RGB float [0,1], full size
...
155        values["psnr"], values["ssim"] = util.cal_psnr_ssim(output_image_path, target_image_path)
...
240        average_results = {}
241        for key in all_keys:
242            average_results[key] = np.mean([values.get(key, 0) for values in results.values()])   # dataset mean FIRST
244        average_results['Total Score'] = 0
248            if metric == 'DISTS':   average_results['Total Score'] += (1 - value)
251            elif metric == 'LPIPS': average_results['Total Score'] += (1 - value)
254            elif metric == 'NIQE':  average_results['Total Score'] += max(0, (10 - value) / 10)
257            elif metric == 'CLIP-IQA': average_results['Total Score'] += value
260            elif metric == 'MANIQA':   average_results['Total Score'] += value
263            elif metric == 'MUSIQ':    average_results['Total Score'] += value / 100
```
The README of S3 repeats the formula under "Weighted score for Perception Quality Track": "The score is calculated on the averaged IQA scores."
Other code facts: if SR and GT shapes differ both are resized to the smaller height/width (lines 100-106; irrelevant for exact x4 outputs);
the output file `0901x4.png` is matched to `0901.png` by `replace('x4','')`; `requirements.txt` does **not** pin or even list pyiqa,
so the exact pyiqa version used by the organisers is UNVERIFIED. The newest pyiqa release when the challenge ran was 0.1.13
(2024-10-19). I diffed (via Python `ast`, ignoring formatting and docstrings) the LPIPS, DISTS, NIQE, MUSIQ, MANIQA and
CLIP-IQA architecture files of 0.1.13 and 0.1.14.1: MANIQA/MUSIQ/NIQE/LPIPS/DISTS are AST-identical; CLIP-IQA differs only in a
docstring/`raise ValueError` fix; `default_model_configs.py` entries for the six names are the same. **So the venv's pyiqa 0.1.14.1
computes the same six metrics as 0.1.13.**

### 2.5 PSNR/SSIM in the official script (S3 `utils/utils_image.py`)
`cal_psnr_ssim`: read both images as RGB uint8 -> `modcrop(img, 4)` -> `_bord_img` (RGB->BGR, crop to multiple of 4, **shave 4 px each side**) ->
`to_y_channel` (BT.601 studio-swing Y = 16 + 65.481 R + 128.553 G + 24.966 B on [0,1], i.e. MATLAB `rgb2ycbcr`, rescaled to 0-255) ->
PSNR with peak 255 on the float Y; SSIM = 11x11 Gaussian (sigma 1.5), K1=0.01, K2=0.03, on Y. This matches our Protocol v1 `psnr_y`
(Y, 4-px shave) up to the float-vs-uint8 rounding of Y.

## 3. Variants of the six metrics used by the script (resolved in pyiqa 0.1.13 and 0.1.14.1 `default_model_configs.py`)

| term | pyiqa name | resolved configuration | weights / notes |
|---|---|---|---|
| LPIPS | `lpips` | `LPIPS(net='alex', version='0.1')`, FR, lower better; inputs in [0,1] internally mapped to [-1,1] (`normalize=True`) | AlexNet-LPIPS v0.1 |
| DISTS | `dists` | `DISTS`, FR, lower better | original authors' VGG16 weights |
| NIQE | `niqe` | `NIQE(test_y_channel=True, color_space='yiq', crop_border=0, version='original')`; pyiqa-native re-implementation (the separate `niqe_matlab` variant is *not* used) | luma = Y of **YIQ** (0.299 R + 0.587 G + 0.114 B) scaled to 0-255 and rounded to integers (not the studio-swing YCbCr Y used for PSNR/SSIM); pristine parameters `niqe_modelparameters.mat` |
| MUSIQ | `musiq` | `MUSIQ(pretrained='koniq10k')`, native resolution multi-scale (longer-side lengths 224, 384 + original) | `musiq_koniq_ckpt-e95806b9.pth` |
| MANIQA | `maniqa` | `MANIQA(train_dataset='koniq', scale=0.8)` ; at test time 20 uniformly spaced 224x224 crops (5x5 grid, first 20 kept) are averaged | `ckpt_koniq10k.pt` (**not** `maniqa-pipal`, **not** `maniqa-kadid`) |
| CLIP-IQA | `clipiqa` | `CLIPIQA(model_type='clipiqa', backbone='RN50', pos_embedding=False)`, zero-shot | pyiqa averages the softmax "good" probability over **five** prompt pairs (good/bad image, sharp/blurry image, sharp/blurry edges, high/low-resolution image, noise-free/noisy image); source comment: "Different from original paper, we assemble multiple prompts to improve performance" |

Consequence for us: `maniqa_pipal` (PIPAL-trained, leakage flag in our Protocol v1) and `clipiqa_plus`/`clipiqa+` are *not* part of the
challenge score. For `ntire25_score` use exactly `lpips`, `dists`, `niqe`, `musiq`, `maniqa`, `clipiqa`.

## 4. What the lead must decide because of the report/script mismatch (Section 2.4 vs 2.2)

* To reproduce **the official script** exactly: compute the six perceptual metrics on the full-size RGB SR image (and its HR) in [0,1], no shave;
  average each over the dataset; apply the formula to the means.
* To follow **the report text** instead: shave 4 px and (for the metrics where that makes sense) use Y — but pyiqa's LPIPS/DISTS/MUSIQ/MANIQA/CLIP-IQA
  take 3-channel input, so a "Y-channel LPIPS" is not a defined thing in the public code. I recommend: report `ntire25_score` as computed by the
  public script (full RGB, dataset-mean-then-formula), state this explicitly, and (optionally) add the per-image-mean variant as a sensitivity check.
  In the paper, say "following the public evaluation script of [Chen et al. 2025]" and avoid claiming the Y-channel/shave protocol for the perceptual terms.
* Note that `psnr_y`/`ssim_y` in Protocol v1 (Y, 4-px shave) do match the challenge's restoration-track PSNR protocol.

## 5. NTIRE 2026 (S4, S5)

* Same two tracks, same Eq. (1) ("Following last year's challenge [15], six widely used IQA metrics are employed ... The final ranking of
  teams is determined by the perceptual score:" followed by the identical formula), same eight-metric protocol sentence, same 4-px/Y-channel sentence.
* 194 registered participants, 31 teams with valid entries; top perceptual score 4.7853 (SamsungAICamera, also restoration PSNR 33.73 dB),
  then VEPG 4.7666 (PSNR 25.61 dB), HONORAICamera 4.4787. Evaluation platform "Codabench" instead of "Codalab".
* `eval.py` byte-identical to 2025 (`cmp` and identical SHA-256). `utils/utils_image.py` also identical.

## 6. Evidence in the challenge reports that the composite is being optimised directly (useful for H4 / the manuscript's argument)

Quotes (S1 and S4, Sec. 4 team descriptions):
* 2025, winner of the perceptual track (SNUCV, Sec. 4.2): fine-tunes with an L1 + LPIPS loss and "a no-reference CLIP-based image quality
  assessment (IQA) loss ... Two text prompts are defined: 'Good photo' and 'Bad photo'" on top of a one-step diffusion SR model (TSD-SR).
  Its PSNR is 22.53 dB.
* 2026, SamsungAICamera (Sec. 4.1): "To further improve perceptual quality and better align the model with the challenge evaluation criteria,
  they subsequently introduce a set of IQA-oriented loss functions, including LPIPS, DISTS, CLIP-IQA, MANIQA, MUSIQ, and NIQE."
* 2026, VEPG (Sec. 4.3): adds "no-reference image quality assessment (NR-IQA) losses ... L_MUSIQ, L_CLIPIQA, L_MANIQA" implemented with pyiqa.
* 2026, HONORAICamera (Sec. 4.5): "to further improve the CLIP-IQA score in the challenge setting, they introduce an extra CLIP loss ...
  According to the team, while this additional loss is effective for improving no-reference metrics, it may also introduce pseudo-textures and
  high-frequency artifacts. In practical applications, removing the CLIP loss leads to more natural textures and better visual quality,
  revealing a trade-off between metric-oriented optimization and perceptual fidelity."
These are statements by the participating teams as printed in the organisers' reports, not independent measurements.

## 7. Reproduction of my checks
* Formula vs Table 1: parse the "Team Name ... Perceptual Score" rows of `pdftotext -layout` output of arXiv 2504.14582 (26 rows) and 2604.14558
  (31 rows), recompute the formula, compare (max abs deviation 1.63e-4 and 1.34e-4). Script: `$SRQ_ROOT/code/refaudit_check_ntire_table1.py`
  (reads a PDF path given on the command line).
* `cmp /path/NTIRE2025_ImageSR_x4/eval.py /path/NTIRE2026_ImageSR_x4/eval.py` -> identical.
* Commit history of `eval.py` via the GitHub API: https://api.github.com/repos/zhengchen1999/NTIRE2025_ImageSR_x4/commits?path=eval.py
  (5 commits, 2025-03-14 to 2025-03-18; the one that adds the score is "Publish score weights.", 2025-03-18).
