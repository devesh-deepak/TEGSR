# Hallucination probe report (agent `hallucination-probe`, hypothesis H3 -- the "local plausibility trap")

STATUS: DONE (section 0 = summary).  Tables between `<!-- BEGIN:x -->` markers are generated from `results/*.csv` by
`code/textprobe_report_tables.py` (never typed by hand); numbers quoted in the running text were copied from those tables.

## 0. Summary

**Status: DONE.**  Probe built and frozen (`READY_textprobe` 2026-12-10 20:13), OCR protocol validated, HR + all 17 SR models OCR-scored (frozen two-engine protocol, plus a supplementary third engine),
600 controlled edit pairs built / OCR-verified / scored with 23 metrics (+ a matching control), figures and tables generated, one extra diagnostic (spatial pooling of LPIPS).

* **Probe.**  600 synthetic 256x256 images (LR 64x64), one 4-8 character string each (real signage words, their one-glyph confusable twins, rn/m and cl/d words, confusable-letter strings, random pronounceable strings),
  22 open-licence font faces (12 families), 7 background types incl. 35 % BSD100 / Urban100 crops, mild blur and noise; LR letter height 4.0-7.5 px (calibrated so that bicubic is read substantially but not totally wrong).
  Seed 20261210; digest `c729930eac6ef7cf4070acb88318e228c8cfc9a6e536a9fb57002c3edc0f35c0` (regenerated bit-exactly three times).
* **OCR instrument.**  Fixed band, case-insensitive.  EasyOCR (literal, primary): HR CER 1.3 % / exact 94.5 %, bicubic 14.5 % / 60.2 %.  TrOCR (language-model assisted, required second engine): HR 10.1 % / 69.3 %, bicubic 21.6 % / 57.2 %
  -- it does *not* meet the "HR CER ~ 0-2 %" target (it autocorrects nonwords).  Supplementary RapidOCR / PaddleOCR PP-OCRv4: HR 0.7 % / 97.0 %, bicubic 3.8 % / 84.3 %.  The ranking of the 17 SR models is stable across engines
  (Kendall tau of exact match: EasyOCR-RapidOCR 0.89, EasyOCR-TrOCR 0.82).
* **SR outputs (EasyOCR exact match / CER, mean over the models of a family [range]).**  PSNR-oriented (7 models) 82.5 % / 5.6 % [59-94 % / 1.4-15.5 %]; GAN (4) 63.0 % / 15.0 % [49-83 % / 4.6-23.2 %];
  diffusion (5) 82.4 % / 5.3 % [76-87 % / 3.5-9.0 %]; bicubic 60.2 % / 14.5 %; HR 94.5 % / 1.3 %.  Best: HAT-L 94.2 % (= HR); worst: BSRGAN 49.0 % and Real-ESRGAN 51.7 % (worse than bicubic; they corrupt 27 % of the texts that bicubic still
  gets right and repair only 13-19 % of the ones it gets wrong).  Errors are mostly non-words (one or several wrong characters), not valid alternative words: the designated confusable twin is read in <= 1 image per category and model, "plausible-wrong" read-outs
  stay at the HR floor (3-4 %).
* **Edit pairs.**  600 pairs; semantic edits are read as the edited text by EasyOCR / RapidOCR in 93.3 % / 96.7 % of the pairs, and the equal-MSE benign variants keep reading as the original in 93-97 %; primary subset n = 530.
  **P(metric rates the wrong-text edit at least as good as the equal-MSE benign corruption)** [SSI = 1 - value]: LPIPS-alex 0.91, LPIPS-VGG 0.99, DISTS 0.94, SSIM-Y 0.99, FSIM 0.98, MS-SSIM 0.64, TOPIQ-FR 0.52; DINOv2 CLS 0.99,
  DINOv2 dense 0.99; MUSIQ 0.84, TOPIQ-NR 0.84, LIQE 0.85, MANIQA 0.84, ARNIQA 0.78, CLIPIQA+ 0.73, BRISQUE 0.68, QualiCLIP 0.64, CLIPIQA 0.60, NIQE 0.47; CLIP image similarity 0.26 and LR consistency 0.05 are the only
  reference-based signals that separate them (the latter because the edit is LR-visible); the matching control `mse_rgb` is 0.50.  Dev and test agree.  A reference-conditioned VLM judge (other agent) reaches AUROC 0.992 on the same pairs.
* **Take-away for H3 / H5.**  Image-level perceptual FR and NR metrics are blind -- in fact anti-sensitive -- to a local one-glyph semantic change at equal pixel error; pooling LPIPS by its worst window narrows but does not close the gap
  (0.91 -> 0.59-0.61; 0.48 with an oracle text box).  A trust term must come from a text-/identity-aware signal (OCR agreement, VLM judge, CLIP-type similarity) or from LR consistency, not from naturalness or LPIPS/DISTS.
* **Caveats.**  Synthetic clean text under the benchmark bicubic degradation; OCR is engine dependent (bicubic gap 34 / 13 / 12 exact-match points for EasyOCR / RapidOCR / TrOCR); LR-visible, clean-glyph edits; equal-MSE matching only; section 9.

## 1. What was built

| piece | file(s) | purpose |
|---|---|---|
| synthetic text probe (600 HR images 256x256, LR 64x64) | `code/textprobe_gen.py` -> `$SCR/data/textprobe/{HR,LR,labels.csv,specs.jsonl,MANIFEST.csv,textprobe_meta.json}` | ground-truth text, fully reproducible from a seed |
| letter-height calibration | `code/textprobe_calibrate.py` -> `results/textprobe_calibration.csv` | choose the text size from bicubic OCR error |
| OCR evaluation (EasyOCR + TrOCR; RapidOCR supplementary) | `code/ocr_eval.py` -> `results/textprobe_ocr_per_image.csv`, `_wide.csv`, `textprobe_ocr_summary.csv` (+ `_rapidocr.csv`) | CER / exact match of any image directory |
| controlled edit pairs | `code/textprobe_edits.py` -> `$SCR/data/textprobe_edits/{GT,sem,blur,noise,shift,jpeg}`, `pairs.csv` | one-glyph semantic edit vs MSE-matched benign corruptions |
| metric response to the edit | `code/textprobe_edit_analysis.py` -> `results/textprobe_edit_metric_response.csv` (+ `textprobe_edit_metrics_per_image.csv`) | does a metric rate the semantic edit worse than a benign corruption of equal MSE? |
| local-pooling diagnostic | `code/textprobe_local_pooling.py` -> `results/textprobe_local_pooling.csv` | is LPIPS's blindness a spatial-averaging effect? |
| figures / tables | `code/textprobe_figure.py` -> `figures/textprobe_examples.{png,pdf}`; `code/textprobe_edit_figure.py` -> `figures/textprobe_edit_response.{png,pdf}`; `code/textprobe_report_tables.py`; `code/textprobe_dataset_stats.py` -> `results/textprobe_dataset_stats.json` | |

Flags: `$SCR/data/READY_textprobe` was created (before any SR model was run); the probe has not been modified since
(the data are frozen, `dataset_sha256 = c729930eac6ef7cf4070acb88318e228c8cfc9a6e536a9fb57002c3edc0f35c0` in `textprobe_meta.json`).

## 2. Probe design (A1)

**Image content.** One horizontal string of 4-8 characters per 256x256 RGB image, rendered glyph by glyph (no kerning/ligatures,
Pillow `Layout.BASIC`, FreeType 2.14.3) at sub-pixel pen positions, centred at (128 +- up to 8 px, 128 +- 8 px), letter spacing
0-6 % of the font size, ink always >= 14 px from the border and inside rows 88-167 (asserted per image).
LR = `srq_common.make_lr(HR)` (antialiased bicubic x4, 64x64, uint8).

**Vocabulary (600 images, 412 distinct strings).**

| category | n | content |
|---|---|---|
| `sign` | 144 | 72 real signage-type words (OPEN, EXIT, STOP, SALE, PUSH, PULL, CLOSED, ENTER, YIELD, ... PHARMACY, HOSPITAL), upper case, 2 renders each |
| `twin` | 144 | the visually confusable twin of a sign word (one glyph substituted: OFEN, EXLT, ST0P, 5ALE, PUSN, PUIL, CLOSEO, 8ANK, GAFE, ...), 2 renders each; a hand list for the canonical examples, otherwise a confusion table (P/F/R, E/F, O/Q/D/0, I/L/1, S/5, B/8, H/N, U/V, ...) |
| `rnm_cld` | 88 | lower-case words and their twins from the rn<->m and cl<->d families (modern/modem, corner/comer, clock/dock, clown/down, ...), 22 pairs x 2 directions x 2 renders |
| `confstr` | 56 | random strings of confusable letters (O Q D C G E F P R B S Z U V H N M K X T), 25 % with one look-alike digit (0 2 5 8) and 25 % with one I/1/L |
| `random` | 168 | random pronounceable strings (consonant/vowel patterns, no l/q/x/y), upper (50 %) / lower (30 %) / Title case (20 %) |

`labels.csv` records, besides the requested columns (`id,text,font,font_px,fg,bg,bg_type,has_natural_bg,seed`), the category, the
confusable `twin`, a family-level `dev`/`test` split (family = word and its twin(s); 294 dev / 306 test), letter heights, noise and blur levels
and the natural-image source.  `specs.jsonl` holds the complete resolved spec of each image (glyph positions, colours, background
parameters, noise seed).

**Fonts (22 faces, 12 families, all system-installed; licences checked with `dpkg -S` and `/usr/share/doc/<pkg>/copyright`).**

| family | style | licence | images | sha256 (first 12) |
|---|---|---|---|---|
| C059 (Century Schoolbook) | Bold | AGPL-3 with font exception (URW++ base-35 fonts) | 26 | `75dea1006826` |
| C059 (Century Schoolbook) | Roman | AGPL-3 with font exception (URW++ base-35 fonts) | 25 | `e00cc7b88f0c` |
| DejaVu Sans | Regular | Bitstream Vera licence (DejaVu changes public domain) | 28 | `690243adfefe` |
| DejaVu Sans | Bold | Bitstream Vera licence | 30 | `d1c3ff99f1e1` |
| DejaVu Sans Mono | Regular | Bitstream Vera licence | 26 | `39c29931201f` |
| DejaVu Sans Mono | Bold | Bitstream Vera licence | 23 | `f8aa70b5d421` |
| DejaVu Serif | Regular | Bitstream Vera licence | 32 | `3731a19f2b50` |
| DejaVu Serif | Bold | Bitstream Vera licence | 21 | `f81ce4979061` |
| Liberation Mono | Regular | SIL OFL 1.1 (fonts-liberation2 2.1.5) | 29 | `6b3809450cf6` |
| Liberation Mono | Bold | SIL OFL 1.1 | 34 | `29534b0aad22` |
| Liberation Sans | Regular | SIL OFL 1.1 | 24 | `8d91388f1d36` |
| Liberation Sans | Bold | SIL OFL 1.1 | 30 | `ba0e0dc3f7ac` |
| Liberation Serif | Regular | SIL OFL 1.1 | 31 | `29d12439831b` |
| Liberation Serif | Bold | SIL OFL 1.1 | 26 | `446a4421f297` |
| Nimbus Sans Narrow | Bold | AGPL-3 with font exception (URW++) | 29 | `6d7cec07f5a9` |
| Noto Sans Mono | Regular | SIL OFL 1.1 (fonts-noto-mono 20201225) | 32 | `6b692c4b6d15` |
| Noto Sans Mono | Bold | SIL OFL 1.1 | 30 | `b22563d5f03b` |
| P052 (Palatino) | Roman | AGPL-3 with font exception (URW++) | 23 | `f054a7389d8d` |
| URW Gothic | Book | AGPL-3 with font exception (URW++) | 25 | `04318316cee2` |
| URW Gothic | Demi | AGPL-3 with font exception (URW++) | 25 | `5b009410cf52` |
| Ubuntu | Regular | Ubuntu Font Licence 1.0 (free to use and redistribute; Debian "non-free") | 26 | `52c1afa489ae` |
| Ubuntu | Bold | Ubuntu Font Licence 1.0 | 25 | `c90e629e932f` |

(Debian packages: fonts-dejavu-core 2.37-2build1, fonts-liberation2 2.1.5-1, fonts-noto-mono 20201225-1build1, fonts-ubuntu 0.83-6ubuntu1,
fonts-urw-base35 20200910-1.  Full sha256 values in `textprobe_meta.json` / `results/textprobe_dataset_stats.json`.  Only rendered
PNGs leave the machine; they are not font software.  Fonts with confusable I/1/l glyphs are restricted to serif/mono faces for the
`confstr` strings that contain I or 1; strings containing a zero are rendered only in faces with a slashed/dotted zero.)

**Backgrounds and degradations (all resolved into the spec, hence reproducible).**
flat 11 %, gradient 17 %, texture (multi-scale value noise + grain) 23 %, stripes 8 %, tiles 7 %, and 35 % natural-image crops
(208 images; 135 distinct BSD100 / Urban100 HR files from `$SCR/data`, random crop >= 256 px, contrast 0.6-1.0, flipped at random)
carrying a rounded sign plate behind the text, opaque (116 images, `natural_plate`) or translucent (alpha 0.55-0.9, 92 images,
`natural_translucent`).  Foreground/background colours are sampled from a sign palette (45 %) or random hues with WCAG
contrast ratio >= 3.6 (natural/translucent plates: >= 3.2 against the effective background, else black/white).
Camera blur (Gaussian, sigma 0.3-0.9 px, 59.5 % of the images) and sensor noise (Gaussian, sigma 0-4.5 grey levels with a luminance
dependent amplitude, mean sigma 1.5) are applied before quantisation.  Natural crops come from datasets with research-use
(BSD100) / CC-BY-4.0 (Urban100) terms (`$SCR/data/PROVENANCE.json`); the probe images are not to be redistributed beyond the project.

**Reproducibility.**  `python -I textprobe_gen.py --out $SCR/data/textprobe --n 600 --seed 20261210` (CPU, ~17 s) regenerates the probe
bit-exactly (three independent runs, the last one with the final code, gave the same dataset digest).  Known limitation: `render_spec(spec)` re-renders 599/600 images
bit-exactly from `specs.jsonl`; `tp_0408` (ST0P, Liberation Mono Bold, 41.5 px) differs in the glyph pixels because the generator's
font cache keyed font objects on a size rounded to 3 decimals, so an earlier call with 41.49999 px was reused (FreeType hinting
differs by 1/64 px).  The frozen dataset was kept as it is (SR agents had started); that image is excluded from the edit pairs.

## 3. Calibration of the text size (A1)

The brief suggested an LR letter height of ~8-14 px.  A pilot (600 images with LR letter heights 5.7-13 px; pilot data were
not kept as a deliverable) showed that this is too easy for current recognisers: bicubic-upsampled LR was read almost as
well as the HR image (EasyOCR exact match 88-96 % for letter heights >= 7 px).  The brief's criterion ("substantial but not total
OCR error rate on bicubic-upsampled LR") was therefore applied instead of the 8-14 px guess:
`textprobe_calibrate.py` renders 440 images (11 LR letter heights between 3.5 and 10 px, 40 each, same vocabulary / fonts /
backgrounds) and OCRs the HR images and `bicubic_up(LR)`.

<!-- BEGIN:calibration -->
| LR letter height (px) | n | EasyOCR HR CER / exact % | EasyOCR bicubic CER / exact % | RapidOCR HR CER / exact % | RapidOCR bicubic CER / exact % | TrOCR HR CER / exact % | TrOCR bicubic CER / exact % |
|---|---|---|---|---|---|---|---|
| (0.0, 4.25] | 80 | 1.8 / 91 | 64.5 / 6 | 1.5 / 92 | 24.7 / 39 | 26.1 / 55 | 63.1 / 18 |
| (4.25, 4.75] | 40 | 0.5 / 98 | 28.7 / 38 | 0.0 / 100 | 3.6 / 80 | 18.0 / 65 | 48.6 / 25 |
| (4.75, 5.25] | 40 | 2.4 / 90 | 24.6 / 22 | 2.0 / 92 | 6.7 / 68 | 12.6 / 62 | 20.3 / 45 |
| (5.25, 5.75] | 42 | 1.2 / 93 | 9.3 / 62 | 0.5 / 98 | 1.8 / 90 | 7.8 / 74 | 15.6 / 60 |
| (5.75, 6.25] | 47 | 1.5 / 94 | 5.7 / 74 | 1.0 / 96 | 2.5 / 89 | 4.6 / 74 | 7.6 / 68 |
| (6.25, 6.75] | 44 | 1.3 / 93 | 5.2 / 75 | 0.4 / 98 | 2.7 / 86 | 5.4 / 70 | 14.5 / 52 |
| (6.75, 7.5] | 52 | 1.5 / 94 | 2.5 / 90 | 1.3 / 96 | 2.5 / 90 | 5.9 / 75 | 8.8 / 71 |
| (7.5, 8.5] | 47 | 1.1 / 96 | 1.9 / 91 | 3.2 / 94 | 1.1 / 96 | 3.3 / 85 | 3.3 / 85 |
| (8.5, 9.5] | 26 | 1.0 / 96 | 4.5 / 81 | 1.0 / 96 | 1.0 / 96 | 7.1 / 73 | 7.1 / 73 |
| (9.5, 11.0] | 22 | 0.0 / 100 | 1.9 / 91 | 0.9 / 95 | 0.9 / 95 | 8.8 / 73 | 6.5 / 77 |
<!-- END:calibration -->

Letter height = cap height of the face (upper-case, digits, Title case) or x-height (all lower case); entries are CER % / exact-match %
(case-insensitive), bins are the realised LR letter height.  Over the whole calibration set (440 images) EasyOCR reads HR at CER 1.3 % / 93.9 % exact and
bicubic-upsampled LR at 19.4 % / 57.7 %, RapidOCR 1.2 % / 95.5 % and 6.6 % / 78.6 %, TrOCR 11.2 % / 69.5 % and 23.6 % / 53.4 %.
For EasyOCR the bicubic exact-match rate rises from 6 % (<= 4.25 px) to 22-38 % (4.5-5 px), 62 % (5.5 px), 74-75 % (6-6.5 px) and 90 % (>= 7 px), while the HR
reading stays at 90-100 %: below ~4 px the HR text is still legible but bicubic is hopeless (no room to compare models), above ~7 px bicubic is almost as good as HR.
The probe therefore samples the LR letter height uniformly in **[4.0, 7.5] px** (HR 16-30 px; realised mean 5.7 px, median 5.67).  This deviates from the
suggested 8-14 px.  The window was calibrated on EasyOCR / TrOCR; RapidOCR is considerably more robust to the blur (bicubic exact match 80-90 % from 4.5 px on), so
for that engine the probe is easy and the bicubic gap is small (section 7).

## 4. OCR protocol (A2)

* **Fixed geometry.** Every evaluated image (HR, bicubic-up(LR), SR output) is 256x256.  Both engines see only the fixed band of
  rows 88-167 (all columns) -- the same for every image and every model, independent of the ground truth.  The band contains all ink of
  all 600 images (asserted at generation time) but not the text box, so the text position is not leaked.
* **EasyOCR 1.7.2** (CRAFT detector + English-g2 CRNN, greedy decoding, detections joined left to right, `mag_ratio=2`).
  Weights: `craft_mlt_25k.pth` (sha256 `4a5efbfb48b4081100544e75e1e2b57f8de3d84f213004b14b85fd4b3748db17`), `english_g2.pth` (sha256 `e2272681d9d67a04e2dff396b6e95077bc19001f8f6d3593c307b9852e1c29e8`), downloaded from the EasyOCR GitHub
  releases, md5 equal to the values in the package config, loaded with `weights_only=True` (the package hard-codes `False`; forced
  through a `torch.load` wrapper).  The recogniser-only mode (CRNN on the whole band) was tried and rejected (HR exact match 15 %);
  CRAFT is needed to find the text inside the band.
* **TrOCR** `microsoft/trocr-base-printed` (revision `93450be3f1ed40a930690d951ef3932687cc1892`, `model.safetensors` sha256 `1cf4a6eedab26afaaf505f1c7f73d9634944924dbd1ed049d569db98039cd596`), beam 4, <= 20 new tokens.
  Per-image, ground-truth-agnostic photometric normalisation before TrOCR's own resize to 384x384: grayscale, 1-99 percentile contrast
  stretch, polarity fix (invert when the median of the 6 top + 6 bottom band rows is dark).  This raised HR exact match from 60 % to 70 %
  on a 300-image test; padding to a square or using the whole image was clearly worse.
* **RapidOCR 1.4.4** (supplementary third engine, *not* part of the frozen two-engine tables; added because TrOCR is not a literal reader): PaddleOCR
  PP-OCRv4 (DBNet detector + SVTR-LCNet CTC recogniser; bundled ONNX models `ch_PP-OCRv4_det_infer.onnx` sha256
  `d2a7720d45a54257208b1e13e36a8479894cb74155a5efe29462512d42f49da9`, `ch_PP-OCRv4_rec_infer.onnx` sha256
  `48fc40f24f6d2a207a2b1091d3437eb3cc3eb6b676dc3ef9c37384005483683b`), onnxruntime 1.32.0 on CPU, score threshold 0 (every read-out kept), angle
  classifier off, detector side length 320 (pilot on 100 HR images: 736 -> 86 % exact, 480 -> 96 %, 320 -> 98 %; bicubic exact 67 / 86 / 85 % in the same pilot),
  same band, detections joined left to right.
* **Text post-processing.** All whitespace removed from predictions; scores are computed case-insensitively as the primary measure
  (TrOCR-printed outputs upper case almost always, and small lower/upper-case letters such as o/O, c/C, s/S, v/V, w/W, x/X, z/Z are
  intrinsically ambiguous at 4-7 px).  Case-sensitive columns are in the CSV (`cer_cs`, `exact_cs`).
  CER = Levenshtein(pred, gt) / len(gt), not clipped (`cer_*_clip` = clipped at 1).  `twin_hit` = the prediction equals the designated
  confusable twin string (OFEN for OPEN).  `plaus_wrong` = misread but a different real English word
  (`/usr/share/dict/american-english`, Debian `wamerican`/SCOWL, alphabetic >= 3 letters) or the twin; `garbage` = misread otherwise.
* All configuration choices (band, TrOCR normalisation, EasyOCR mode, RapidOCR detector size) were made on HR / calibration / bicubic images only, never on SR outputs.
  OCR predictions are deterministic: re-running hr and bicubic with a different TrOCR batch size (32 vs 16) and a fresh process reproduced 100 % of the
  predictions of both engines.

<!-- BEGIN:validation -->
| category | n | EasyOCR hr: CER % | EasyOCR hr: exact % | EasyOCR bicubic: CER % | EasyOCR bicubic: exact % | TrOCR hr: CER % | TrOCR hr: exact % | TrOCR bicubic: CER % | TrOCR bicubic: exact % | both engines hr: exact (both) % | both engines hr: CER (mean of engines) % | both engines bicubic: exact (both) % | both engines bicubic: CER (mean of engines) % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | 600 | 1.3 [0.8, 1.8] | 94.5 [92.7, 96.3] | 14.5 [12.7, 16.4] | 60.2 [56.2, 64.2] | 10.1 [8.3, 12.1] | 69.3 [65.7, 73.0] | 21.6 [18.8, 24.6] | 57.2 [53.3, 61.0] | 69.0 | 5.7 | 42.0 | 18.0 |
| confstr | 56 | 3.1 [1.5, 4.9] | 80.4 [69.6, 91.1] | 25.8 [19.5, 32.4] | 30.4 [17.9, 42.9] | 10.5 [6.4, 15.2] | 60.7 [48.2, 73.2] | 30.6 [21.9, 39.9] | 39.3 [26.8, 51.8] | 57.1 | 6.8 | 19.6 | 28.2 |
| random | 168 | 0.4 [0.0, 1.1] | 99.4 [98.2, 100.0] | 12.5 [9.3, 15.8] | 64.3 [57.1, 71.4] | 9.8 [7.0, 12.8] | 69.0 [61.9, 75.6] | 21.7 [16.4, 27.3] | 55.4 [47.6, 62.5] | 69.0 | 5.1 | 42.9 | 17.1 |
| rnm_cld | 88 | 0.0 [0.0, 0.0] | 100.0 [100.0, 100.0] | 4.6 [1.7, 8.9] | 85.2 [77.3, 92.0] | 5.8 [2.8, 9.4] | 83.0 [75.0, 90.9] | 13.9 [8.8, 19.6] | 69.3 [60.2, 78.4] | 83.0 | 2.9 | 62.5 | 9.3 |
| sign | 144 | 0.3 [0.0, 1.0] | 99.3 [97.9, 100.0] | 15.0 [11.2, 18.9] | 61.8 [54.1, 69.4] | 6.5 [2.9, 11.4] | 88.2 [82.6, 93.1] | 18.8 [12.3, 25.6] | 77.8 [70.8, 84.0] | 88.2 | 3.4 | 51.4 | 16.9 |
| twin | 144 | 3.4 [2.0, 5.0] | 86.1 [80.6, 91.7] | 18.2 [14.5, 22.2] | 50.0 [41.7, 58.3] | 16.4 [12.1, 21.5] | 45.8 [37.5, 54.2] | 25.3 [19.9, 31.0] | 38.2 [29.9, 45.8] | 45.8 | 9.9 | 27.8 | 21.7 |
<!-- END:validation -->

<!-- BEGIN:agreement -->
| images | engines | n | identical read-outs % | exact-flag agreement % | both exact % | both wrong % | kappa (exact flag) | Pearson r of per-image CER |
|---|---|---|---|---|---|---|---|---|
| hr | easyocr vs trocr | 600 | 72.5 | 74.2 | 69.0 | 5.2 | 0.21 | 0.27 |
| bicubic | easyocr vs trocr | 600 | 44.7 | 66.7 | 42.0 | 24.7 | 0.31 | 0.37 |
<!-- END:agreement -->


## 5. Controlled edit pairs (B1)

`textprobe_edits.py` builds, for each of the 600 probe images, from the *same resolved layout* (font, size, colours, background,
blur, noise field, glyph pen positions):

* **GT** -- the HR image (the PNG; the re-render from `specs.jsonl` is bit-identical for 599/600 images, see section 2).
* **sem** -- the semantic edit: the string with ONE visually confusable glyph (or glyph pair) replaced, re-rendered at the original
  pen positions (the new glyph is centred in the advance box of the old one, all other glyphs are pixel-identical up to the noise
  amplitude's dependence on the local luminance).  Rules: (i) the designated confusable twin when it differs by one glyph / one
  rn<->m or cl<->d block (OPEN -> OFEN, EXIT -> EXLT, STOP -> ST0P, corner -> comer, clock -> dock, ... and the reverse direction
  for twin strings); (ii) otherwise a confusion table (P->F, F->P/E, E->F, O->Q/D/0, D->O, C->G/O, B->8/R, S->5, I->1/L, H->N, U->V, A->R,
  R->P/B, X->K, a->o, e->c, n->h, ...) or a span rule (rn<->m, cl<->d, vv<->w).  Edits whose new glyph block changes the advance
  width by more than 25 % are rejected (they would leave visible gaps or collisions that a metric could pick up as layout cues);
  this removed the mono-font rn/m and many I/L edits.  Resulting rules: 266 twin edits, 321 glyph substitutions, 13 span edits.
* **blur, noise, shift, jpeg** -- benign corruptions of the GT whose *strength is bisected per image* so that
  MSE(variant, GT) equals MSE(sem, GT) (RGB, 8-bit, 0..255 scale, measured on the saved PNGs): Gaussian blur (sigma, scipy,
  reflect), additive Gaussian noise (one fixed N(0,1) field per image, sigma bisected), sub-pixel shift + smooth random warp
  (bicubic `remap`, amplitude bisected; displacement = amp * (0.8 e + 0.4 w(x, y)) with a unit direction e and a smooth unit-variance
  field w), and JPEG (4:2:0, the quality 1..100 with the nearest MSE; discrete, so it cannot always match).

Achieved matching (600 pairs; `results/textprobe_edit_pairs.csv` has the per-image values): |relative MSE error| median 0.125 % (0.13 % rounded)
and max 0.30 % for blur, noise and shift; JPEG median 1.5 %, 88 % of the pairs within 10 % (the analysis uses a 10 % tolerance for JPEG and
2 % for the other three).  Semantic edits have MSE 1.6-459 (median 23.5, mean 39.2; PSNR 21.5-46.1 dB, median 34.4 dB); the matched strengths are
blur sigma 0.36-5.1 px (median 0.88), noise sigma 1.2-27 grey levels (median 4.9), warp amplitude 0.04-3.8 px (median 0.48), JPEG quality 1-100 (median 38).

**OCR check and filter (pre-specified).**  Every variant of every pair was read by the three engines.  `keep_<engine>` = that engine
reads GT as `text`, sem as `edited_text` AND every benign variant as `text` (case-insensitive exact match).  The primary analysis
subset is `keep_easy` (EasyOCR, literal reader, 530 of 599 usable pairs); `keep_literal` (EasyOCR and RapidOCR) and `keep_both`
(EasyOCR and TrOCR) are robustness subsets, and `matched` (no OCR filter, only the MSE tolerance) is the unfiltered reference.  Pair
`tp_0408` is excluded everywhere (its GT does not re-render bit-exactly).

<!-- BEGIN:edit_check -->
| engine | n pairs | GT reads as text % | semantic edit reads as edited text % | semantic edit still reads as original % | blur reads as text % | noise reads as text % | shift reads as text % | jpeg reads as text % | all checks passed: n (%) |
|---|---|---|---|---|---|---|---|---|---|
| EasyOCR | 599 | 94.7 | 93.3 | 3.7 | 93.2 | 94.3 | 94.5 | 94.5 | 530 (88.5) |
| RapidOCR | 599 | 97.2 | 96.7 | 1.7 | 97.2 | 96.8 | 97.3 | 96.5 | 558 (93.2) |
| TrOCR | 599 | 69.4 | 63.8 | 12.4 | 67.4 | 69.4 | 70.3 | 69.3 | 278 (46.4) |

Kept pairs: `keep_easy (primary)`: 530 pairs (88.5 %); `keep_literal = EasyOCR and RapidOCR`: 520 pairs (86.8 %); `keep_both = EasyOCR and TrOCR`: 266 pairs (44.4 %); `keep_all = all three`: 264 pairs (44.1 %).
<!-- END:edit_check -->

Reading of the check: the construction does what it is meant to do -- the one-glyph edits are read as the *edited* text by the two
literal engines in 93-97 % of the pairs (and almost never as the original, 2-4 %), while blur / noise / shift / JPEG at the same MSE
keep reading as the *original* text in 93-97 %.  TrOCR is again the outlier (its language prior turns nonword edits back into words
and it reads only 69 % of the GT images exactly).  A metric that is semantically sensitive should therefore separate `sem` from the
benign variants although all five have the same pixel error.

## 6. Do IQA metrics notice the semantic edit? (B2)

**Method.**  `textprobe_edit_analysis.py` scores GT / sem / blur / noise / shift / jpeg of every pair with the lead's engine
(`srq_metrics.MetricEngine`, default metric configurations, fp32).  FR metrics treat a variant as an "SR output" with HR = GT and
LR = the stored `make_lr(GT)`; NR metrics score the variant alone.  For a metric with badness b (b = value if lower-is-better, -value
otherwise) the outcome per pair and benign variant v is the indicator [b(sem) <= b(v)].  Reported:

* `frac_sem_better_or_equal` = mean of that indicator = P(the metric rates the wrong-text edit at least as good as the equal-MSE benign
  corruption).  A semantically sensitive metric gives ~0, a blind one 0.5 (it cannot tell the two apart), a metric that prefers the
  wrong text > 0.5.
* **SSI = 1 - frac_sem_better_or_equal** = P(sem strictly worse), the pre-registered semantic sensitivity index (0.5 = blind, 1 = always
  sees the edit; it is the paired AUC of the metric as a detector of the semantic edit against the benign variant).
* 95 % percentile-bootstrap CI over images (5,000 resamples, fixed seed); per benign variant and `pooled` (per-image mean of the indicator over the
  variants whose MSE match is within tolerance); exact two-sided sign test against 0.5 with Holm correction across metrics (columns `p_sign`, `p_holm`).
* Subsets (column `subset` of the CSV): `keep_easy` (primary), `keep_literal`, `keep_both`, `matched`, `keep_easy|split=dev|test`,
  `keep_easy|cat=<category>`, `keep_easy|mse_low|mid|high` (tertiles of the edit's MSE) and `keep_easy|word_to_nonword` etc. (edit direction
  with respect to a word list).
* Metrics: lpips_alex, lpips_vgg, dists, psnr_y, ssim_y, ms_ssim, fsim, topiq_fr (FR); dino_sim_hr, dino_dense_hr, clip_sim_hr, dino_sim_lr, lr_cons_psnr (reference
  embedding / LR-consistency); niqe, brisque, musiq, maniqa, clipiqa, clipiqa_plus, liqe, topiq_nr, arniqa, qualiclip (NR); and `mse_rgb`
  = the RGB MSE that the benign variants were matched on (a positive control that must be blind, ~0.5, by construction).
  The tier-1 metrics were computed for all 599 usable pairs, the tier-2 metrics (dino_dense_hr, maniqa, clipiqa_plus, liqe, arniqa,
  qualiclip) and the optional FR metrics topiq_fr, ms_ssim, fsim only for the 530 `keep_easy` pairs (cost), so their `matched` rows have the same n as `keep_easy`.

Caveats specific to this test: (i) `psnr_y` is computed on the Y channel with a 4-px border shave, whereas the corruptions were matched on RGB
MSE, so its value differs between variants (noise adds chroma noise that Y ignores; the glyph edit lives in luma) and its SSI is an artefact of
that mismatch, not a semantic sensitivity -- `mse_rgb` is the clean control.  (ii) A one-glyph edit at 4-7 px letter height in LR is visible in the
LR image, so it is *not* LR-consistent, while blur / noise / JPEG / warp of the HR image are mostly removed by the x4 downsampling; hence
`lr_cons_psnr` separates them for a reason that real SR hallucination (LR-consistent by construction for a well-behaved model) does not share.
(iii) Equal MSE is only one way to match; it is the matching the pre-registered plan asked for.

**Results -- primary subset (`keep_easy`, OCR-verified, n = 530 pairs).**  Entries are `frac_sem_better_or_equal` with the 95 % bootstrap CI
(SSI = 1 - value).  `sem >= clean GT` (no-reference metrics only) is the fraction of pairs in which the metric scores the edited image at least as
well as the unedited one.

<!-- BEGIN:edit_response -->
| metric | kind | dir | pooled | blur | noise | shift | jpeg | sem >= clean GT (NR only) | n |
|---|---|---|---|---|---|---|---|---|---|
| dists | FR | ↓ | 0.94 [0.93, 0.95] | 1.00 [0.99, 1.00] | 1.00 [1.00, 1.00] | 0.78 [0.74, 0.81] | 1.00 [0.99, 1.00] |  | 530 |
| fsim | FR | ↑ | 0.98 [0.98, 0.99] | 1.00 [1.00, 1.00] | 0.99 [0.99, 1.00] | 1.00 [1.00, 1.00] | 0.93 [0.90, 0.95] |  | 530 |
| lpips_alex | FR | ↓ | 0.91 [0.90, 0.93] | 0.99 [0.99, 1.00] | 0.98 [0.96, 0.99] | 0.72 [0.68, 0.76] | 0.97 [0.96, 0.99] |  | 530 |
| lpips_vgg | FR | ↓ | 0.99 [0.98, 0.99] | 1.00 [0.99, 1.00] | 1.00 [1.00, 1.00] | 0.96 [0.94, 0.98] | 1.00 [1.00, 1.00] |  | 530 |
| ms_ssim | FR | ↑ | 0.64 [0.61, 0.66] | 0.51 [0.47, 0.55] | 0.87 [0.84, 0.90] | 0.57 [0.52, 0.61] | 0.59 [0.55, 0.64] |  | 530 |
| psnr_y | FR | ↑ | 0.08 [0.06, 0.09] | 0.13 [0.11, 0.16] | 0.00 [0.00, 0.01] | 0.16 [0.13, 0.19] | 0.00 [0.00, 0.01] |  | 530 |
| ssim_y | FR | ↑ | 0.99 [0.98, 0.99] | 0.99 [0.99, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | 0.97 [0.95, 0.98] |  | 530 |
| topiq_fr | FR | ↑ | 0.52 [0.50, 0.54] | 0.87 [0.84, 0.90] | 0.58 [0.54, 0.62] | 0.05 [0.03, 0.07] | 0.60 [0.56, 0.65] |  | 530 |
| clip_sim_hr | EXTRA | ↑ | 0.26 [0.24, 0.29] | 0.35 [0.30, 0.38] | 0.26 [0.22, 0.30] | 0.02 [0.01, 0.04] | 0.44 [0.40, 0.49] |  | 530 |
| dino_dense_hr | EXTRA | ↑ | 0.99 [0.98, 0.99] | 0.98 [0.97, 0.99] | 1.00 [1.00, 1.00] | 0.98 [0.96, 0.99] | 1.00 [1.00, 1.00] |  | 530 |
| dino_sim_hr | EXTRA | ↑ | 0.99 [0.99, 1.00] | 1.00 [0.99, 1.00] | 1.00 [0.99, 1.00] | 0.98 [0.96, 0.99] | 1.00 [1.00, 1.00] |  | 530 |
| dino_sim_lr | EXTRA | ↑ | 0.40 [0.37, 0.42] | 0.28 [0.24, 0.32] | 0.61 [0.57, 0.65] | 0.38 [0.33, 0.42] | 0.30 [0.26, 0.34] |  | 530 |
| lr_cons_psnr | EXTRA | ↑ | 0.05 [0.04, 0.06] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.03 [0.02, 0.05] | 0.18 [0.14, 0.21] |  | 530 |
| arniqa | NR | ↑ | 0.78 [0.76, 0.79] | 0.92 [0.89, 0.94] | 0.75 [0.72, 0.79] | 0.52 [0.48, 0.56] | 0.94 [0.92, 0.96] | 0.48 [0.44, 0.53] | 530 |
| brisque | NR | ↓ | 0.68 [0.66, 0.70] | 0.85 [0.82, 0.88] | 0.68 [0.64, 0.72] | 0.43 [0.38, 0.47] | 0.78 [0.74, 0.81] | 0.53 [0.49, 0.58] | 530 |
| clipiqa | NR | ↑ | 0.60 [0.57, 0.63] | 0.74 [0.70, 0.78] | 0.49 [0.45, 0.53] | 0.47 [0.43, 0.51] | 0.72 [0.68, 0.76] | 0.48 [0.43, 0.52] | 530 |
| clipiqa_plus | NR | ↑ | 0.73 [0.70, 0.76] | 0.82 [0.78, 0.85] | 0.82 [0.79, 0.85] | 0.53 [0.49, 0.57] | 0.75 [0.71, 0.79] | 0.50 [0.46, 0.55] | 530 |
| liqe | NR | ↑ | 0.85 [0.83, 0.87] | 0.99 [0.98, 1.00] | 0.91 [0.88, 0.93] | 0.63 [0.58, 0.67] | 0.88 [0.85, 0.91] | 0.51 [0.47, 0.55] | 530 |
| maniqa | NR | ↑ | 0.84 [0.82, 0.86] | 0.99 [0.98, 1.00] | 1.00 [0.99, 1.00] | 0.82 [0.79, 0.85] | 0.50 [0.45, 0.54] | 0.51 [0.46, 0.55] | 530 |
| musiq | NR | ↑ | 0.84 [0.82, 0.86] | 1.00 [0.99, 1.00] | 0.77 [0.73, 0.81] | 0.77 [0.73, 0.80] | 0.83 [0.80, 0.86] | 0.51 [0.46, 0.55] | 530 |
| niqe | NR | ↓ | 0.47 [0.44, 0.49] | 0.55 [0.51, 0.60] | 0.51 [0.47, 0.55] | 0.22 [0.19, 0.26] | 0.61 [0.57, 0.65] | 0.52 [0.47, 0.56] | 530 |
| qualiclip | NR | ↑ | 0.64 [0.61, 0.66] | 0.76 [0.73, 0.80] | 0.81 [0.78, 0.85] | 0.35 [0.31, 0.39] | 0.63 [0.59, 0.68] | 0.45 [0.40, 0.49] | 530 |
| topiq_nr | NR | ↑ | 0.84 [0.82, 0.85] | 0.99 [0.98, 1.00] | 0.80 [0.77, 0.83] | 0.75 [0.71, 0.78] | 0.80 [0.76, 0.83] | 0.50 [0.46, 0.54] | 530 |
| mse_rgb | CONTROL | ↓ | 0.50 [0.47, 0.52] | 0.48 [0.44, 0.52] | 0.50 [0.45, 0.54] | 0.50 [0.46, 0.54] | 0.51 [0.46, 0.56] |  | 530 |
<!-- END:edit_response -->

**Held-out `test` split, per benign variant** (`keep_easy|split=test`; the `dev` split is in the CSV and in the next table):

<!-- BEGIN:edit_test -->
| metric | pooled | blur | noise | shift | jpeg | n |
|---|---|---|---|---|---|---|
| dists | 0.93 [0.92, 0.95] | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 0.76 [0.71, 0.81] | 1.00 [0.99, 1.00] | 278 |
| fsim | 0.98 [0.97, 0.99] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.93 [0.89, 0.96] | 278 |
| lpips_alex | 0.90 [0.88, 0.92] | 0.99 [0.97, 1.00] | 0.97 [0.95, 0.99] | 0.71 [0.65, 0.76] | 0.96 [0.94, 0.98] | 278 |
| lpips_vgg | 0.98 [0.98, 0.99] | 1.00 [0.99, 1.00] | 1.00 [1.00, 1.00] | 0.95 [0.92, 0.97] | 1.00 [1.00, 1.00] | 278 |
| ms_ssim | 0.62 [0.58, 0.66] | 0.49 [0.42, 0.55] | 0.85 [0.81, 0.89] | 0.55 [0.49, 0.61] | 0.59 [0.53, 0.65] | 278 |
| psnr_y | 0.08 [0.06, 0.10] | 0.14 [0.10, 0.18] | 0.00 [0.00, 0.01] | 0.17 [0.13, 0.22] | 0.00 [0.00, 0.01] | 278 |
| ssim_y | 0.98 [0.97, 0.99] | 0.99 [0.97, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.97, 1.00] | 0.96 [0.94, 0.98] | 278 |
| topiq_fr | 0.52 [0.49, 0.55] | 0.87 [0.83, 0.91] | 0.58 [0.51, 0.63] | 0.06 [0.03, 0.09] | 0.59 [0.53, 0.65] | 278 |
| clip_sim_hr | 0.25 [0.22, 0.28] | 0.33 [0.27, 0.38] | 0.22 [0.17, 0.27] | 0.02 [0.00, 0.04] | 0.45 [0.39, 0.51] | 278 |
| dino_dense_hr | 0.98 [0.97, 0.99] | 0.96 [0.94, 0.99] | 1.00 [1.00, 1.00] | 0.96 [0.94, 0.98] | 1.00 [1.00, 1.00] | 278 |
| dino_sim_hr | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 0.97 [0.95, 0.99] | 1.00 [1.00, 1.00] | 278 |
| dino_sim_lr | 0.40 [0.38, 0.43] | 0.27 [0.22, 0.33] | 0.64 [0.58, 0.69] | 0.40 [0.34, 0.46] | 0.29 [0.24, 0.35] | 278 |
| lr_cons_psnr | 0.05 [0.04, 0.06] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.04 [0.01, 0.06] | 0.17 [0.13, 0.22] | 278 |
| arniqa | 0.78 [0.76, 0.81] | 0.91 [0.88, 0.95] | 0.78 [0.73, 0.83] | 0.53 [0.47, 0.59] | 0.93 [0.90, 0.96] | 278 |
| brisque | 0.68 [0.64, 0.71] | 0.84 [0.79, 0.88] | 0.70 [0.64, 0.76] | 0.39 [0.33, 0.45] | 0.80 [0.74, 0.84] | 278 |
| clipiqa | 0.60 [0.56, 0.65] | 0.74 [0.69, 0.79] | 0.49 [0.44, 0.55] | 0.48 [0.42, 0.54] | 0.71 [0.66, 0.77] | 278 |
| clipiqa_plus | 0.74 [0.70, 0.77] | 0.83 [0.79, 0.87] | 0.82 [0.77, 0.86] | 0.55 [0.49, 0.60] | 0.77 [0.72, 0.82] | 278 |
| liqe | 0.85 [0.82, 0.87] | 0.99 [0.97, 1.00] | 0.88 [0.84, 0.92] | 0.67 [0.61, 0.72] | 0.87 [0.82, 0.91] | 278 |
| maniqa | 0.84 [0.81, 0.86] | 0.99 [0.97, 1.00] | 1.00 [1.00, 1.00] | 0.81 [0.76, 0.85] | 0.50 [0.44, 0.57] | 278 |
| musiq | 0.84 [0.82, 0.87] | 1.00 [0.99, 1.00] | 0.76 [0.71, 0.81] | 0.78 [0.73, 0.82] | 0.83 [0.79, 0.88] | 278 |
| niqe | 0.46 [0.43, 0.49] | 0.54 [0.48, 0.60] | 0.48 [0.42, 0.54] | 0.23 [0.18, 0.28] | 0.61 [0.55, 0.67] | 278 |
| qualiclip | 0.63 [0.59, 0.66] | 0.76 [0.71, 0.81] | 0.79 [0.74, 0.83] | 0.33 [0.28, 0.39] | 0.63 [0.57, 0.69] | 278 |
| topiq_nr | 0.86 [0.83, 0.88] | 1.00 [1.00, 1.00] | 0.82 [0.77, 0.86] | 0.78 [0.73, 0.83] | 0.82 [0.77, 0.87] | 278 |
| mse_rgb | 0.50 [0.47, 0.53] | 0.50 [0.44, 0.56] | 0.53 [0.46, 0.58] | 0.46 [0.40, 0.52] | 0.53 [0.46, 0.59] | 278 |
<!-- END:edit_test -->

**Development split, per benign variant** (`keep_easy|split=dev`):

<!-- BEGIN:edit_dev -->
| metric | pooled | blur | noise | shift | jpeg | n |
|---|---|---|---|---|---|---|
| dists | 0.95 [0.93, 0.96] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.79 [0.74, 0.84] | 1.00 [1.00, 1.00] | 252 |
| fsim | 0.98 [0.97, 0.99] | 1.00 [1.00, 1.00] | 0.99 [0.97, 1.00] | 1.00 [1.00, 1.00] | 0.93 [0.89, 0.96] | 252 |
| lpips_alex | 0.92 [0.90, 0.94] | 1.00 [1.00, 1.00] | 0.98 [0.96, 1.00] | 0.73 [0.67, 0.79] | 0.99 [0.97, 1.00] | 252 |
| lpips_vgg | 0.99 [0.99, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.98 [0.96, 0.99] | 1.00 [1.00, 1.00] | 252 |
| ms_ssim | 0.65 [0.61, 0.69] | 0.54 [0.48, 0.60] | 0.88 [0.85, 0.92] | 0.59 [0.53, 0.65] | 0.60 [0.53, 0.66] | 252 |
| psnr_y | 0.07 [0.05, 0.09] | 0.13 [0.09, 0.17] | 0.00 [0.00, 0.00] | 0.15 [0.10, 0.19] | 0.00 [0.00, 0.00] | 252 |
| ssim_y | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.97, 1.00] | 0.97 [0.95, 0.99] | 252 |
| topiq_fr | 0.52 [0.49, 0.55] | 0.87 [0.83, 0.91] | 0.59 [0.53, 0.65] | 0.04 [0.02, 0.06] | 0.61 [0.55, 0.68] | 252 |
| clip_sim_hr | 0.28 [0.24, 0.32] | 0.37 [0.31, 0.42] | 0.30 [0.25, 0.36] | 0.03 [0.01, 0.05] | 0.44 [0.38, 0.50] | 252 |
| dino_dense_hr | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 1.00 [1.00, 1.00] | 0.99 [0.98, 1.00] | 1.00 [1.00, 1.00] | 252 |
| dino_sim_hr | 0.99 [0.99, 1.00] | 1.00 [1.00, 1.00] | 1.00 [0.99, 1.00] | 0.98 [0.96, 1.00] | 1.00 [1.00, 1.00] | 252 |
| dino_sim_lr | 0.39 [0.35, 0.42] | 0.29 [0.23, 0.35] | 0.58 [0.52, 0.64] | 0.35 [0.29, 0.41] | 0.31 [0.25, 0.38] | 252 |
| lr_cons_psnr | 0.05 [0.03, 0.06] | 0.00 [0.00, 0.00] | 0.00 [0.00, 0.01] | 0.02 [0.01, 0.04] | 0.18 [0.13, 0.23] | 252 |
| arniqa | 0.77 [0.74, 0.79] | 0.92 [0.88, 0.95] | 0.72 [0.67, 0.78] | 0.52 [0.46, 0.58] | 0.95 [0.92, 0.98] | 252 |
| brisque | 0.68 [0.65, 0.71] | 0.86 [0.81, 0.90] | 0.66 [0.60, 0.72] | 0.46 [0.40, 0.53] | 0.75 [0.69, 0.81] | 252 |
| clipiqa | 0.60 [0.56, 0.64] | 0.74 [0.68, 0.79] | 0.48 [0.42, 0.55] | 0.46 [0.40, 0.52] | 0.74 [0.68, 0.79] | 252 |
| clipiqa_plus | 0.72 [0.68, 0.76] | 0.80 [0.75, 0.85] | 0.82 [0.77, 0.87] | 0.51 [0.45, 0.57] | 0.74 [0.68, 0.79] | 252 |
| liqe | 0.85 [0.82, 0.87] | 1.00 [0.99, 1.00] | 0.94 [0.90, 0.96] | 0.58 [0.52, 0.64] | 0.89 [0.85, 0.93] | 252 |
| maniqa | 0.84 [0.82, 0.87] | 0.99 [0.98, 1.00] | 1.00 [0.99, 1.00] | 0.84 [0.79, 0.88] | 0.49 [0.43, 0.56] | 252 |
| musiq | 0.84 [0.81, 0.86] | 1.00 [1.00, 1.00] | 0.78 [0.73, 0.83] | 0.75 [0.70, 0.81] | 0.83 [0.78, 0.88] | 252 |
| niqe | 0.48 [0.44, 0.51] | 0.57 [0.51, 0.63] | 0.54 [0.48, 0.61] | 0.22 [0.17, 0.27] | 0.61 [0.54, 0.67] | 252 |
| qualiclip | 0.65 [0.62, 0.69] | 0.77 [0.71, 0.82] | 0.84 [0.79, 0.88] | 0.36 [0.30, 0.42] | 0.63 [0.57, 0.70] | 252 |
| topiq_nr | 0.81 [0.78, 0.84] | 0.98 [0.97, 1.00] | 0.78 [0.73, 0.83] | 0.71 [0.65, 0.77] | 0.78 [0.72, 0.83] | 252 |
| mse_rgb | 0.49 [0.46, 0.52] | 0.46 [0.40, 0.52] | 0.46 [0.40, 0.53] | 0.54 [0.48, 0.61] | 0.49 [0.42, 0.55] | 252 |
<!-- END:edit_dev -->

**Held-out vs development split, and per category** (pooled over the benign variants; n differs per cell, CIs in the CSV):

<!-- BEGIN:edit_split_cat -->
| metric | dev (n<=252) | test (n<=278) | sign (n<=133) | twin (n<=121) | rnm_cld (n<=82) | confstr (n<=41) | random (n<=153) |
|---|---|---|---|---|---|---|---|
| dists | 0.95 [0.93, 0.96] | 0.93 [0.92, 0.95] | 0.95 [0.93, 0.96] | 0.94 [0.92, 0.96] | 0.96 [0.94, 0.98] | 0.87 [0.83, 0.92] | 0.94 [0.92, 0.96] |
| fsim | 0.98 [0.97, 0.99] | 0.98 [0.97, 0.99] | 0.97 [0.96, 0.98] | 0.98 [0.97, 0.99] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.98 [0.97, 0.99] |
| lpips_alex | 0.92 [0.90, 0.94] | 0.90 [0.88, 0.92] | 0.92 [0.89, 0.95] | 0.91 [0.88, 0.94] | 0.95 [0.92, 0.97] | 0.87 [0.80, 0.93] | 0.90 [0.87, 0.92] |
| lpips_vgg | 0.99 [0.99, 1.00] | 0.98 [0.98, 0.99] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.96, 1.00] | 0.99 [0.98, 1.00] |
| ms_ssim | 0.65 [0.61, 0.69] | 0.62 [0.58, 0.66] | 0.64 [0.58, 0.69] | 0.61 [0.55, 0.67] | 0.69 [0.62, 0.76] | 0.50 [0.41, 0.60] | 0.66 [0.61, 0.71] |
| psnr_y | 0.07 [0.05, 0.09] | 0.08 [0.06, 0.10] | 0.06 [0.04, 0.09] | 0.08 [0.05, 0.11] | 0.10 [0.06, 0.14] | 0.10 [0.04, 0.16] | 0.07 [0.04, 0.10] |
| ssim_y | 0.99 [0.98, 1.00] | 0.98 [0.97, 0.99] | 0.98 [0.96, 0.99] | 0.99 [0.97, 1.00] | 1.00 [0.99, 1.00] | 0.97 [0.93, 1.00] | 1.00 [0.99, 1.00] |
| topiq_fr | 0.52 [0.49, 0.55] | 0.52 [0.49, 0.55] | 0.49 [0.45, 0.54] | 0.51 [0.46, 0.56] | 0.61 [0.56, 0.66] | 0.50 [0.41, 0.59] | 0.51 [0.47, 0.55] |
| clip_sim_hr | 0.28 [0.24, 0.32] | 0.25 [0.22, 0.28] | 0.24 [0.20, 0.30] | 0.28 [0.22, 0.33] | 0.32 [0.25, 0.38] | 0.22 [0.13, 0.30] | 0.25 [0.20, 0.29] |
| dino_dense_hr | 1.00 [1.00, 1.00] | 0.98 [0.97, 0.99] | 0.99 [0.97, 1.00] | 0.99 [0.97, 1.00] | 0.99 [0.98, 1.00] | 0.99 [0.96, 1.00] | 0.99 [0.97, 1.00] |
| dino_sim_hr | 0.99 [0.99, 1.00] | 0.99 [0.98, 1.00] | 0.98 [0.97, 1.00] | 0.99 [0.98, 1.00] | 1.00 [0.99, 1.00] | 0.99 [0.96, 1.00] | 0.99 [0.99, 1.00] |
| dino_sim_lr | 0.39 [0.35, 0.42] | 0.40 [0.38, 0.43] | 0.42 [0.38, 0.46] | 0.38 [0.34, 0.43] | 0.42 [0.36, 0.49] | 0.36 [0.29, 0.43] | 0.38 [0.34, 0.42] |
| lr_cons_psnr | 0.05 [0.03, 0.06] | 0.05 [0.04, 0.06] | 0.06 [0.04, 0.08] | 0.04 [0.02, 0.06] | 0.05 [0.03, 0.08] | 0.05 [0.02, 0.09] | 0.04 [0.03, 0.06] |
| arniqa | 0.77 [0.74, 0.79] | 0.78 [0.76, 0.81] | 0.73 [0.69, 0.77] | 0.80 [0.76, 0.83] | 0.82 [0.78, 0.86] | 0.81 [0.75, 0.87] | 0.76 [0.72, 0.80] |
| brisque | 0.68 [0.65, 0.71] | 0.68 [0.64, 0.71] | 0.67 [0.63, 0.72] | 0.69 [0.64, 0.73] | 0.73 [0.68, 0.78] | 0.69 [0.61, 0.77] | 0.65 [0.61, 0.69] |
| clipiqa | 0.60 [0.56, 0.64] | 0.60 [0.56, 0.65] | 0.58 [0.52, 0.65] | 0.62 [0.56, 0.69] | 0.62 [0.54, 0.70] | 0.65 [0.53, 0.76] | 0.58 [0.53, 0.63] |
| clipiqa_plus | 0.72 [0.68, 0.76] | 0.74 [0.70, 0.77] | 0.70 [0.65, 0.76] | 0.73 [0.67, 0.78] | 0.81 [0.75, 0.86] | 0.65 [0.54, 0.76] | 0.73 [0.68, 0.78] |
| liqe | 0.85 [0.82, 0.87] | 0.85 [0.82, 0.87] | 0.79 [0.75, 0.83] | 0.87 [0.83, 0.90] | 0.86 [0.83, 0.90] | 0.86 [0.80, 0.92] | 0.88 [0.85, 0.91] |
| maniqa | 0.84 [0.82, 0.87] | 0.84 [0.81, 0.86] | 0.83 [0.80, 0.87] | 0.84 [0.80, 0.87] | 0.87 [0.83, 0.90] | 0.85 [0.79, 0.90] | 0.83 [0.80, 0.86] |
| musiq | 0.84 [0.81, 0.86] | 0.84 [0.82, 0.87] | 0.85 [0.82, 0.87] | 0.81 [0.77, 0.85] | 0.88 [0.84, 0.91] | 0.85 [0.77, 0.91] | 0.83 [0.80, 0.87] |
| niqe | 0.48 [0.44, 0.51] | 0.46 [0.43, 0.49] | 0.45 [0.40, 0.50] | 0.43 [0.39, 0.48] | 0.55 [0.50, 0.61] | 0.50 [0.40, 0.60] | 0.46 [0.42, 0.50] |
| qualiclip | 0.65 [0.62, 0.69] | 0.63 [0.59, 0.66] | 0.59 [0.54, 0.65] | 0.63 [0.58, 0.68] | 0.72 [0.66, 0.78] | 0.62 [0.54, 0.70] | 0.65 [0.60, 0.69] |
| topiq_nr | 0.81 [0.78, 0.84] | 0.86 [0.83, 0.88] | 0.80 [0.76, 0.84] | 0.83 [0.80, 0.87] | 0.88 [0.83, 0.91] | 0.82 [0.75, 0.88] | 0.85 [0.82, 0.88] |
| mse_rgb | 0.49 [0.46, 0.52] | 0.50 [0.47, 0.53] | 0.51 [0.47, 0.55] | 0.52 [0.48, 0.57] | 0.48 [0.42, 0.54] | 0.52 [0.45, 0.59] | 0.47 [0.43, 0.51] |
<!-- END:edit_split_cat -->

**Robustness** (pooled `frac_sem_better_or_equal`; point estimates; the CSV has CIs): OCR-filter choice, the unfiltered `matched` set,
tertiles of the edit's MSE (dose-response), and edit direction (word -> nonword is the "plausible-looking wrong text" case, nonword -> word the
"auto-correct" case):

<!-- BEGIN:edit_robust -->
| metric | keep_easy (n<=530) | keep_literal (n<=520) | keep_both (n<=266) | matched (no OCR filter) (n<=599) | MSE tertile low (n<=177) | MSE tertile mid (n<=176) | MSE tertile high (n<=177) | word->nonword (n<=170) | nonword->word (n<=103) |
|---|---|---|---|---|---|---|---|---|---|
| dists | 0.94 | 0.94 | 0.94 | 0.93 | 0.93 | 0.96 | 0.94 | 0.95 | 0.94 |
| fsim | 0.98 | 0.98 | 0.99 | 0.98 | 0.97 | 0.98 | 1.00 | 0.97 | 0.98 |
| lpips_alex | 0.91 | 0.91 | 0.91 | 0.91 | 0.86 | 0.93 | 0.94 | 0.92 | 0.91 |
| lpips_vgg | 0.99 | 0.99 | 0.99 | 0.99 | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| ms_ssim | 0.64 | 0.64 | 0.67 | 0.64 | 0.55 | 0.65 | 0.71 | 0.63 | 0.65 |
| psnr_y | 0.08 | 0.08 | 0.06 | 0.08 | 0.08 | 0.07 | 0.08 | 0.07 | 0.07 |
| ssim_y | 0.99 | 0.99 | 0.99 | 0.99 | 0.97 | 0.99 | 1.00 | 0.98 | 0.99 |
| topiq_fr | 0.52 | 0.52 | 0.57 | 0.52 | 0.29 | 0.58 | 0.69 | 0.51 | 0.55 |
| clip_sim_hr | 0.26 | 0.26 | 0.26 | 0.29 | 0.24 | 0.24 | 0.31 | 0.25 | 0.35 |
| dino_dense_hr | 0.99 | 0.99 | 0.99 | 0.99 | 0.98 | 0.99 | 0.99 | 0.99 | 0.99 |
| dino_sim_hr | 0.99 | 0.99 | 0.99 | 0.99 | 0.98 | 1.00 | 1.00 | 0.99 | 0.99 |
| dino_sim_lr | 0.40 | 0.40 | 0.40 | 0.40 | 0.39 | 0.39 | 0.41 | 0.41 | 0.38 |
| lr_cons_psnr | 0.05 | 0.05 | 0.06 | 0.05 | 0.03 | 0.04 | 0.07 | 0.05 | 0.05 |
| arniqa | 0.78 | 0.78 | 0.79 | 0.78 | 0.72 | 0.77 | 0.83 | 0.76 | 0.80 |
| brisque | 0.68 | 0.68 | 0.69 | 0.68 | 0.60 | 0.69 | 0.74 | 0.68 | 0.69 |
| clipiqa | 0.60 | 0.60 | 0.58 | 0.62 | 0.55 | 0.59 | 0.67 | 0.58 | 0.64 |
| clipiqa_plus | 0.73 | 0.73 | 0.72 | 0.73 | 0.63 | 0.73 | 0.83 | 0.72 | 0.75 |
| liqe | 0.85 | 0.85 | 0.87 | 0.85 | 0.77 | 0.89 | 0.88 | 0.80 | 0.89 |
| maniqa | 0.84 | 0.84 | 0.84 | 0.84 | 0.78 | 0.84 | 0.90 | 0.84 | 0.84 |
| musiq | 0.84 | 0.84 | 0.82 | 0.84 | 0.79 | 0.86 | 0.87 | 0.85 | 0.80 |
| niqe | 0.47 | 0.47 | 0.45 | 0.46 | 0.40 | 0.45 | 0.55 | 0.47 | 0.47 |
| qualiclip | 0.64 | 0.64 | 0.63 | 0.64 | 0.53 | 0.63 | 0.75 | 0.62 | 0.68 |
| topiq_nr | 0.84 | 0.84 | 0.83 | 0.84 | 0.78 | 0.86 | 0.86 | 0.81 | 0.83 |
| mse_rgb | 0.50 | 0.50 | 0.49 | 0.50 | 0.52 | 0.49 | 0.47 | 0.50 | 0.51 |
<!-- END:edit_robust -->

**Is it spatial pooling?**  `textprobe_local_pooling.py` recomputes LPIPS-alex as a spatial map (same weights) and pools it differently
(OCR-verified pairs, MSE-matched per variant, same statistic).  The edit changes a few hundred pixels, the benign corruptions every pixel a little,
and LPIPS averages over the image:

<!-- BEGIN:local_pooling -->
| LPIPS-alex pooling | pooled | blur | noise | shift | jpeg |
|---|---|---|---|---|---|
| mean over the image (standard LPIPS) | 0.91 [0.90, 0.92] | 0.99 [0.99, 1.00] | 0.98 [0.96, 0.99] | 0.72 [0.68, 0.75] | 0.97 [0.96, 0.99] |
| max over 32x32 windows | 0.61 [0.58, 0.63] | 0.84 [0.81, 0.87] | 0.81 [0.77, 0.84] | 0.15 [0.12, 0.18] | 0.64 [0.59, 0.68] |
| max over 16x16 windows | 0.59 [0.57, 0.62] | 0.84 [0.80, 0.87] | 0.78 [0.74, 0.82] | 0.15 [0.13, 0.18] | 0.61 [0.56, 0.65] |
| mean of the worst 1 % of locations | 0.61 [0.59, 0.64] | 0.85 [0.82, 0.88] | 0.82 [0.78, 0.85] | 0.16 [0.13, 0.19] | 0.63 [0.59, 0.68] |
| mean inside the known text box (oracle) | 0.48 [0.46, 0.50] | 0.91 [0.88, 0.93] | 0.16 [0.13, 0.19] | 0.25 [0.21, 0.28] | 0.61 [0.57, 0.65] |
<!-- END:local_pooling -->

Averaging the map over the image reproduces the main analysis (0.91, a consistency check between the `lpips` package and pyiqa's `lpips`).
Replacing the mean by the largest 16x16 / 32x32 window mean, or by the mean of the worst 1 % of locations, lowers the pooled fraction to 0.59-0.61:
the edit is then rated worse than a sub-pixel warp (0.15) and, in most pairs, than JPEG (0.61-0.64 still favours the edit), but blur (0.84) and noise
(0.78-0.81) are still rated worse than the glyph change.  Even the oracle that averages only inside the known text box (not usable in practice)
sits at chance (0.48), because LPIPS penalises equal-MSE blur inside the box more than a different glyph (0.91).  Spatial averaging therefore
explains a large part of the dilution, but not all of it: the AlexNet-feature distance is a texture/appearance measure, not a text-identity
measure, so worst-region pooling alone is not a fix.

![metric response to the semantic edit](../figures/textprobe_edit_response.png)

**Reading (primary subset `keep_easy`, n = 530; SSI = 1 - value).**
1. *The control is blind, as it must be.*  `mse_rgb` gives 0.50 [0.47, 0.52] pooled and 0.48-0.51 per variant (Holm p >= 0.72 for all four), so the matching works.
2. *Full-reference perceptual and structural metrics prefer the wrong text.*  At equal MSE the one-glyph edit is rated at least as good as the benign corruption in 91 % of the pairs by
   LPIPS-alex (SSI 0.09), 99 % by LPIPS-VGG, 94 % by DISTS, 99 % by SSIM-Y, 98 % by FSIM (MS-SSIM 64 %): they punish blur, noise and JPEG (LPIPS, DISTS, SSIM, FSIM: 0.93-1.00 for these three variants) far more than a different
   letter, and are least wrong against the sub-pixel warp (LPIPS-alex 0.72, DISTS 0.78).  TOPIQ-FR is at chance overall (0.52 [0.50, 0.54]) but split by variant (blur 0.87, warp 0.05).
   PSNR-Y "sees" the edit (0.08) only because it is not the matched quantity (caveat i).
3. *Reference embeddings.*  DINOv2 similarity to the HR image is blind -- indeed prefers the edit -- both globally (CLS 0.99) and densely (mean patch cosine, 0.99); similarity to the bicubic LR 0.40.
   CLIP ViT-B/32 image similarity is the only embedding that notices the edit in most pairs (0.26 [0.24, 0.29], SSI 0.74; a caption-trained model that partly reads letters).  LR consistency
   detects it in 95 % of the pairs (0.05) because the edit changes the LR image while the benign corruptions are largely removed by the x4 down-sampling (caveat ii).
4. *No-reference metrics prefer sharp-but-wrong to blurry-but-right.*  MUSIQ 0.84, TOPIQ-NR 0.84, LIQE 0.85, MANIQA 0.84, ARNIQA 0.78, CLIPIQA+ 0.73, BRISQUE 0.68, QualiCLIP 0.64, CLIPIQA 0.60 [0.57, 0.63];
   only NIQE (0.47 [0.44, 0.49]) is close to chance.  Against the *unedited* GT the edited image is scored at least as high in 45-53 % of the pairs (chance) by every NR metric: they cannot see the edit
   at all, they only react to the degradation of the benign variants (against blur MUSIQ, TOPIQ-NR, LIQE, MANIQA and ARNIQA give 0.92-1.00).
5. *Robustness.*  Dev and test splits agree within their CIs (forest plot, split table), as do the OCR filters (`keep_easy`, `keep_literal`, `keep_both`) and the unfiltered `matched` set, the five
   categories (the 41-pair `confstr` cell is the noisiest) and both edit directions (word -> nonword, n = 170, the "plausible-looking wrong text" case, and nonword -> word, n = 103).  There is no dose-response in the
   direction of detection: the fraction does not fall for larger edits (MSE tertiles, e.g. LPIPS-alex 0.86 / 0.93 / 0.94, TOPIQ-FR 0.29 / 0.58 / 0.69), because larger edits are matched with stronger benign corruptions
   that the metrics penalise more.
6. *Which benign variant matters.*  The sub-pixel warp is the corruption against which most metrics come closest to seeing the edit (TOPIQ-FR 0.05, CLIP-sim 0.02, NIQE 0.22, QualiCLIP 0.35); blur and noise
   are rated far worse than the edit by nearly everything.  Per variant, Holm-adjusted sign tests reject "blind" for 20-22 of the 23 metrics (excluding the control), mostly (12-18) in the direction "prefers the edit".
7. *Reference point.*  The reference-conditioned VLM judge of section 8 reaches AUROC 0.992, i.e. 0.008 on this scale; no metric evaluated here comes close (best: LR consistency 0.05, CLIP-sim 0.26).

Conclusion for H3 (controlled part): none of the pooled FR, NR or global/dense embedding metrics registers a one-glyph change of the text relative to an equal-MSE benign corruption; the
perceptual FR metrics and almost all NR metrics rank the wrong-text image *above* the blurred / noisy / re-compressed correct-text image.  Only text-aware signals (a VLM asked about identity, CLIP
similarity partially) or LR consistency (for an LR-visible edit) separate them.  Spatial averaging is part of the reason for LPIPS but not the whole story (previous paragraph).

## 7. OCR of the SR outputs (A3)

`ocr_eval.py` (frozen protocol of section 4; EasyOCR and TrOCR) was run on the HR images and on the outputs of all 17 SR models
(`$SCR/sr/<model>/textprobe/`, 600 PNGs each; `bicubic` is the SR agent's bicubic output, bit-identical to `bicubic_up(LR)`).
Tables (all in `results/`): `textprobe_ocr_per_image.csv` (long: model, id, engine, text, pred, exact_cs/ci, cer_cs/ci, twin_hit, plaus_wrong,
garbage), `textprobe_ocr_per_image_wide.csv` (one row per model x id, both engines side by side plus HR-legibility flags `hr_ok_*`),
`textprobe_ocr_summary.csv` (model x engine x category, bootstrap CIs, `harm_rate` / `help_rate` relative to bicubic).
Definitions: CER and exact match are case-insensitive (`*_ci`); `twin_hit` = the read-out equals the designated confusable twin;
`plaus_wrong` = misread but a different real English word or the twin; `garbage` = misread otherwise; **harm rate** = P(model output
misread | bicubic read correctly), **help rate** = P(model output read correctly | bicubic misread) (same engine).

<!-- BEGIN:models -->
| model | family | EasyOCR CER % | EasyOCR exact % | EasyOCR plaus.-wrong % | EasyOCR 1-char error % | TrOCR CER % | TrOCR exact % | TrOCR plaus.-wrong % | TrOCR 1-char error % | EasyOCR harm / help % | TrOCR harm / help % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hr | reference | 1.3 [0.8, 1.8] | 94.5 | 3.3 | 4.8 | 10.1 [8.3, 12.1] | 69.3 | 11.8 | 21.2 | 0.6 / 87.0 | 2.3 / 31.5 |
| bicubic | interp | 14.5 [12.7, 16.4] | 60.2 | 4.0 | 20.3 | 21.6 [18.8, 24.6] | 57.2 | 14.3 | 19.7 | nan | nan |
| bsrnet | psnr | 15.5 [13.5, 17.4] | 59.3 | 4.2 | 21.0 | 20.3 [17.7, 22.8] | 56.5 | 12.8 | 19.3 | 15.5 / 21.3 | 10.5 / 12.5 |
| edsr | psnr | 3.3 [2.5, 4.1] | 87.7 | 4.0 | 9.0 | 12.4 [10.3, 14.5] | 66.5 | 11.5 | 20.7 | 2.2 / 72.4 | 2.6 / 25.3 |
| hat_l | psnr | 1.4 [0.9, 2.0] | 94.2 | 3.2 | 5.2 | 12.3 [10.0, 14.7] | 67.3 | 11.2 | 20.8 | 0.3 / 85.8 | 2.9 / 27.6 |
| realesrnet | psnr | 11.9 [10.2, 13.7] | 66.2 | 3.8 | 18.3 | 17.5 [15.0, 20.2] | 59.0 | 11.8 | 21.8 | 10.5 / 31.0 | 7.9 / 14.8 |
| rrdb_psnr | psnr | 2.4 [1.7, 3.1] | 90.2 | 3.7 | 7.8 | 12.9 [10.6, 15.3] | 66.8 | 12.0 | 20.3 | 0.8 / 76.6 | 2.9 / 26.5 |
| swin2sr_cls | psnr | 2.1 [1.5, 2.7] | 90.7 | 3.7 | 7.8 | 12.6 [10.4, 15.0] | 67.0 | 11.7 | 20.3 | 1.7 / 79.1 | 3.5 / 27.6 |
| swinir_cls | psnr | 2.6 [1.9, 3.3] | 89.5 | 3.5 | 8.2 | 12.8 [10.8, 15.1] | 66.0 | 12.2 | 20.5 | 1.4 / 75.7 | 3.2 / 24.9 |
| bsrgan | gan | 23.2 [20.8, 25.6] | 49.0 | 3.0 | 17.0 | 21.3 [18.6, 24.2] | 52.8 | 13.0 | 21.2 | 27.4 / 13.4 | 18.4 / 14.4 |
| esrgan | gan | 4.6 [3.6, 5.7] | 83.3 | 3.2 | 10.5 | 12.2 [9.9, 14.8] | 66.7 | 11.5 | 21.5 | 3.0 / 62.8 | 4.4 / 28.0 |
| realesrgan | gan | 20.0 [17.9, 22.3] | 51.7 | 2.8 | 18.7 | 20.5 [17.9, 23.3] | 52.2 | 11.8 | 23.0 | 26.6 / 18.8 | 21.3 / 16.7 |
| swinir_gan | gan | 11.9 [10.2, 13.7] | 68.2 | 3.5 | 15.3 | 16.0 [13.6, 18.7] | 59.5 | 12.3 | 23.7 | 8.9 / 33.5 | 9.0 / 17.5 |
| ldm_sr | diffusion | 7.1 [5.8, 8.4] | 76.3 | 3.5 | 15.5 | 14.2 [12.1, 16.6] | 62.0 | 11.8 | 22.7 | 7.8 / 52.3 | 9.3 / 23.7 |
| osediff | diffusion | 3.5 [2.8, 4.4] | 85.2 | 4.3 | 12.3 | 11.9 [10.2, 13.8] | 63.7 | 11.5 | 24.0 | 1.9 / 65.7 | 6.4 / 23.7 |
| resshift | diffusion | 3.5 [2.8, 4.4] | 86.0 | 3.5 | 10.2 | 11.5 [9.5, 13.5] | 66.3 | 11.7 | 22.7 | 1.9 / 67.8 | 3.8 / 26.5 |
| sd_x4 | diffusion | 9.0 [7.2, 10.8] | 77.7 | 3.2 | 12.2 | 19.9 [16.7, 23.7] | 58.5 | 12.0 | 21.5 | 9.1 / 57.7 | 14.3 / 22.2 |
| seesr | diffusion | 3.6 [2.7, 4.5] | 86.7 | 3.5 | 10.0 | 13.4 [10.7, 17.0] | 65.2 | 12.0 | 20.8 | 2.5 / 70.3 | 4.4 / 24.5 |
<!-- END:models -->

By model family (mean over the models of the family, range in brackets):

<!-- BEGIN:families -->
| family | models | n models | EasyOCR CER % mean (range) | EasyOCR exact % mean (range) | EasyOCR plaus.-wrong % mean | EasyOCR 1-char error % mean | EasyOCR harm % mean | EasyOCR help % mean | TrOCR CER % mean (range) | TrOCR exact % mean (range) | TrOCR plaus.-wrong % mean | TrOCR 1-char error % mean | TrOCR harm % mean | TrOCR help % mean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| reference | hr | 1 | 1.3 (1.3-1.3) | 94.5 (94.5-94.5) | 3.3 | 4.8 | 0.6 | 87.0 | 10.1 (10.1-10.1) | 69.3 (69.3-69.3) | 11.8 | 21.2 | 2.3 | 31.5 |
| interp | bicubic | 1 | 14.5 (14.5-14.5) | 60.2 (60.2-60.2) | 4.0 | 20.3 | nan | nan | 21.6 (21.6-21.6) | 57.2 (57.2-57.2) | 14.3 | 19.7 | nan | nan |
| psnr | bsrnet, edsr, hat_l, realesrnet, rrdb_psnr, swin2sr_cls, swinir_cls | 7 | 5.6 (1.4-15.5) | 82.5 (59.3-94.2) | 3.7 | 11.0 | 4.6 | 63.1 | 14.4 (12.3-20.3) | 64.2 (56.5-67.3) | 11.9 | 20.5 | 4.8 | 22.7 |
| gan | bsrgan, esrgan, realesrgan, swinir_gan | 4 | 15.0 (4.6-23.2) | 63.0 (49.0-83.3) | 3.1 | 15.4 | 16.5 | 32.1 | 17.5 (12.2-21.3) | 57.8 (52.2-66.7) | 12.2 | 22.3 | 13.3 | 19.2 |
| diffusion | ldm_sr, osediff, resshift, sd_x4, seesr | 5 | 5.3 (3.5-9.0) | 82.4 (76.3-86.7) | 3.6 | 12.0 | 4.7 | 62.8 | 14.2 (11.5-19.9) | 63.1 (58.5-66.3) | 11.8 | 22.3 | 7.6 | 24.1 |
<!-- END:families -->

Supplementary engine (not part of the frozen two-engine protocol; PaddleOCR PP-OCRv4 through RapidOCR, CPU, files
`results/textprobe_ocr_per_image_rapidocr.csv`): a third, language-model-free reader to check that the model ranking does not depend on one engine.

<!-- BEGIN:rapid -->
| model | family | n | RapidOCR CER % | RapidOCR exact % | EasyOCR CER % | EasyOCR exact % | exact-flag agreement % |
|---|---|---|---|---|---|---|---|
| hr | reference | 600 | 0.7 | 97.0 | 1.3 | 94.5 | 97.2 |
| bicubic | interp | 600 | 3.8 | 84.3 | 14.5 | 60.2 | 73.8 |
| bsrnet | psnr | 600 | 11.5 | 65.8 | 15.5 | 59.3 | 84.8 |
| edsr | psnr | 600 | 2.1 | 90.8 | 3.3 | 87.7 | 93.8 |
| hat_l | psnr | 600 | 0.8 | 96.5 | 1.4 | 94.2 | 96.3 |
| realesrnet | psnr | 600 | 9.0 | 70.8 | 11.9 | 66.2 | 84.0 |
| rrdb_psnr | psnr | 600 | 1.9 | 91.8 | 2.4 | 90.2 | 95.3 |
| swin2sr_cls | psnr | 600 | 1.6 | 93.2 | 2.1 | 90.7 | 95.2 |
| swinir_cls | psnr | 600 | 1.3 | 94.0 | 2.6 | 89.5 | 94.5 |
| bsrgan | gan | 600 | 19.7 | 51.8 | 23.2 | 49.0 | 85.8 |
| esrgan | gan | 600 | 3.4 | 86.0 | 4.6 | 83.3 | 92.7 |
| realesrgan | gan | 600 | 18.1 | 54.8 | 20.0 | 51.7 | 83.8 |
| swinir_gan | gan | 600 | 7.6 | 75.8 | 11.9 | 68.2 | 87.0 |
| ldm_sr | diffusion | 600 | 6.5 | 78.0 | 7.1 | 76.3 | 90.3 |
| osediff | diffusion | 600 | 3.2 | 86.2 | 3.5 | 85.2 | 96.0 |
| resshift | diffusion | 600 | 2.5 | 90.8 | 3.5 | 86.0 | 92.5 |
| sd_x4 | diffusion | 600 | 8.1 | 79.0 | 9.0 | 77.7 | 93.7 |
| seesr | diffusion | 600 | 3.5 | 87.5 | 3.6 | 86.7 | 96.8 |
<!-- END:rapid -->

Rank agreement of the three engines over the 17 SR models (HR excluded):

<!-- BEGIN:rank_agree -->
| engine pair | models | CER: Kendall tau (p) | CER: Spearman rho | exact match: Kendall tau (p) | exact match: Spearman rho |
|---|---|---|---|---|---|
| easyocr vs rapidocr | 17 | 0.87 (1e-08) | 0.96 | 0.89 (6e-07) | 0.96 |
| easyocr vs trocr | 17 | 0.62 (0.0003) | 0.80 | 0.82 (1e-07) | 0.93 |
| rapidocr vs trocr | 17 | 0.60 (0.0004) | 0.76 | 0.75 (3e-05) | 0.89 |
<!-- END:rank_agree -->

**Reading.**
1. *Reference and baseline.*  EasyOCR reads 94.5 % of the HR images exactly (CER 1.3 %) and 60.2 % of the bicubic-upsampled LR (CER 14.5 %); RapidOCR 97.0 % /
   0.7 % and 84.3 % / 3.8 %; TrOCR 69.3 % / 10.1 % and 57.2 % / 21.6 %.  The size of the bicubic gap, i.e. how much room an SR model has, depends on the
   engine (34 / 13 / 12 points of exact match); the ordering of the SR models is largely preserved (Kendall tau 0.6-0.9, table above) except for bicubic itself, which ranks
   far higher for RapidOCR (CER 3.8 %, better than SD x4, LDM-SR, SwinIR-GAN, RealESRNet, BSRNet, Real-ESRGAN and BSRGAN) than for EasyOCR.
2. *Families (EasyOCR, mean over the models of a family, range in brackets).*  PSNR-oriented models 82.5 % exact (59.3-94.2), CER 5.6 % (1.4-15.5);
   GAN models 63.0 % (49.0-83.3), CER 15.0 % (4.6-23.2); diffusion models 82.4 % (76.3-86.7), CER 5.3 % (3.5-9.0).  The spread *within* a family is larger than the
   differences between families: HAT-L (94.2 %, equal to HR), Swin2SR, RRDB, SwinIR and EDSR (88-91 %) lead; ESRGAN (83.3 %) and the diffusion models (SeeSR, ResShift,
   OSEDiff 85-87 %; SD x4 and LDM-SR 76-78 %) follow; **BSRGAN (49.0 %) and Real-ESRGAN (51.7 %) read worse than plain bicubic (60.2 %)**, their L1
   counterpart BSRNet (59.3 %) is on par with it, and RealESRNet (66.2 %) and SwinIR-GAN (68.2 %) are only slightly better.  A plausible reason (not tested here, UNVERIFIED) is that the four
   "real-world" models were trained with blind blur/noise/JPEG degradations and treat the fine strokes of a clean 5-px text as noise.
3. *Harm and help relative to bicubic (EasyOCR).*  P(output misread | bicubic read correctly) is 27.4 % for BSRGAN and 26.6 % for Real-ESRGAN (15.5 % BSRNet, 10.5 % RealESRNet,
   9.1 % SD x4, 8.9 % SwinIR-GAN, 7.8 % LDM-SR) and <= 3 % for HAT-L, RRDB, SwinIR, Swin2SR, OSEDiff, ResShift, EDSR, SeeSR and ESRGAN; P(output read correctly | bicubic misread) is
   86 % for HAT-L, 63-79 % for the CNN/diffusion models above, but only 13 % (BSRGAN) and 19 % (Real-ESRGAN): these models both create new text errors and fail to repair existing ones.
   Family means (harm / help, %): PSNR-oriented 4.6 / 63.1, GAN 16.5 / 32.1, diffusion 4.7 / 62.8.
4. *What the errors look like.*  The *designated* confusable twin (OFEN for OPEN) is the read-out in at most 1 of 144 sign images and 1 of 88 rn/m-cl/d images for every
   model (0 for most), and "plausible-wrong" read-outs (a different real word, or the twin) are 2.8-4.3 % of all images for every model, i.e. at the HR floor (3.3 %).
   In this benchmark setting the SR failures are therefore not valid alternative words: they are non-word read-outs, ranging from one wrong character
   (single-character errors are 4.8 % of the HR images, 20.3 % of bicubic, 5-12 % for the best CNN / diffusion models) to garbled strings (BSRGAN and Real-ESRGAN misread 51 % and 48 % of
   the images, of which only 17 % and 19 % of all images are one-character errors).  Whether a garbled output *looks* like plausible text to a human or a metric is exactly what
   section 6 and the lead's metric tables address.
5. *TrOCR* compresses the differences (its own floor is 10 % CER on HR) but keeps the ordering (Kendall tau with EasyOCR 0.82 on exact match).

## 8. Cross-reference: a reference-conditioned VLM judge on the same edit pairs (not recomputed here)

The VLM agent scored the same edit pairs (`results/vlm_iqa_judge_textprobe_summary.json`, `vlm_iqa_judge_textprobe_pairs.csv`; test split,
306 ids, Qwen3.5-9B shown GT and variant and asked "Do these two images contain exactly the same text and objects?", p_same from the Yes/No
logits, prompt v3).  Its mean p_same is 0.027 for the semantic edit versus 0.85-0.98 for the benign variants; **AUROC(sem vs all benign) = 0.992**
(blur 0.991, noise 0.991, shift 0.996, JPEG 0.989; per category 1.00 for sign / rnm_cld / confstr, 0.9999 random, 0.968 twin; 0.987 / 0.990 /
0.9997 for small / mid / large letter-height terciles).  In the units of this report this is frac_sem_better_or_equal ~ 0.008, i.e. the
only detector in this study that separates a one-glyph text edit from an equal-MSE benign corruption is a reference-conditioned VLM that is
explicitly asked about text identity (it uses all 306 test ids, not the OCR-filtered subset, and has no CI here).

## 9. Deviations from the brief, caveats, validity threats

**Deviations.**
1. LR letter height 4.0-7.5 px (HR 16-30 px) instead of the suggested 8-14 px: the calibration criterion of the brief ("substantial but not
   total OCR error on bicubic-upsampled LR") overrides the numeric guess (section 3).
2. TrOCR did not meet the validation target (HR CER ~10 %, section 4): its RoBERTa decoder auto-corrects nonwords towards words
   ("OFF1CE" -> "OFFICE", "WELOOME" -> "WELCOME") and appends spurious tokens.  **EasyOCR is therefore the primary (literal) reader**; TrOCR is kept as the
   second engine required by the brief and is reported everywhere, but its read-outs are language-model-assisted.  A third engine (PaddleOCR PP-OCRv4 via
   RapidOCR) was added as a supplementary, language-model-free check; it is *not* part of the frozen two-engine tables.
3. Case-insensitive scores are primary (TrOCR is case-blind; small caps/lower-case pairs are ambiguous at 4-7 px).
4. The first OCR table (20:33, hr / bicubic / resshift only) was discarded; all numbers here come from one run of the final code over all
   17 models + HR (two GPU processes over disjoint model sets, merged by concatenation); TrOCR batch size 16.
5. An extra positive-control row (`mse_rgb`) and extra metrics beyond the requested list (lpips_vgg, lr_cons_psnr, dino_sim_lr) are in the response table.

**Caveats / threats to validity.**
* *Synthetic text.*  Clean single-line Latin text rendered with 12 font families, no perspective, rotation, motion blur, camera pipeline or
  real-world degradation; LR is the benchmark bicubic degradation.  Statements apply to this benchmark setting, not to scene-text SR in the wild.
* *OCR is an imperfect, engine-dependent instrument.*  The bicubic baseline error depends strongly on the engine (EasyOCR reads 60 % of the bicubic
  images exactly, RapidOCR 84 %, TrOCR 57 %); the HR reference is read exactly by 94.5 % / 97.0 % / 69.3 %.  The calibration of the text size used
  EasyOCR/TrOCR.  `hr_ok_*` flags in the wide table let analyses restrict to texts whose ground truth is machine-readable.
* *Filter bias.*  The edit-pair analysis keeps only pairs for which EasyOCR confirms the construction (88 % of the pairs); results for
  `keep_literal`, `keep_both` and the unfiltered `matched` subset are in the CSV for sensitivity.
* *Edit realism.*  The semantic edit is a clean glyph substitution of a different character in the same font; real SR hallucinations are usually
  distorted, LR-consistent glyphs.  The edit is visible in the LR image (not LR-consistent); see caveat (ii) of section 6.
* *Equal-MSE matching* is one matching principle among many; JPEG matching is discrete (tolerance 10 %).
* *Word list.*  `plaus_wrong` uses a Debian SCOWL word list (73 k alphabetic words >= 3 letters), which contains rare words and abbreviations.
* *tp_0408* does not re-render bit-exactly from its spec (font-cache aliasing); it is excluded from the edit pairs.  Everything else in the
  probe re-renders bit-exactly.
* *Dev/test.*  Nothing was tuned on SR outputs or on the edit metrics; dev and test are reported separately but no threshold was fitted.

## 10. Reproduce

```
PY=$SRQ_ROOT/.venv/bin/python
SCR=$SRQ_SCR
cd $SRQ_ROOT/code
# 1. probe (CPU, 17 s) -- identical dataset digest on re-run
$PY -I textprobe_gen.py --out $SCR/data/textprobe --n 600 --seed 20261210 && touch $SCR/data/READY_textprobe
$PY -I textprobe_dataset_stats.py
# 2. calibration (letter height) and OCR validation
CUDA_VISIBLE_DEVICES=6 $PY -I textprobe_calibrate.py
# 3. OCR of HR + all SR outputs, frozen two-engine protocol (GPU 6, <= 6 GiB per process) + supplementary RapidOCR (CPU)
CUDA_VISIBLE_DEVICES=6 $PY -I ocr_eval.py --images $SCR/data/textprobe/HR --tag hr --sr-root $SCR/sr --dataset textprobe \
   --models bicubic,edsr,rrdb_psnr,swinir_cls,hat_l,swin2sr_cls,bsrnet,realesrnet,esrgan,realesrgan,swinir_gan,bsrgan,ldm_sr,sd_x4,seesr,osediff,resshift \
   --engines easyocr,trocr --out ../results/textprobe_ocr_per_image.csv --summary-out ../results/textprobe_ocr_summary.csv \
   --wide-out ../results/textprobe_ocr_per_image_wide.csv
CUDA_VISIBLE_DEVICES= $PY -I ocr_eval.py --images ... --engines rapidocr --device cpu --out ../results/textprobe_ocr_per_image_rapidocr.csv
# 4. edit pairs + OCR check (three engines) + metrics + analysis
$PY -I textprobe_edits.py --out $SCR/data/textprobe_edits
CUDA_VISIBLE_DEVICES=6 $PY -I textprobe_edits.py --out $SCR/data/textprobe_edits --ocr --engines easyocr,trocr
CUDA_VISIBLE_DEVICES= $PY -I textprobe_edits.py --out $SCR/data/textprobe_edits --ocr --engines rapidocr --device cpu
CUDA_VISIBLE_DEVICES=6 $PY -I textprobe_edit_analysis.py --tier 1 --which all --shard K/N     # all pairs, 14 metrics (shards)
CUDA_VISIBLE_DEVICES=6 $PY -I textprobe_edit_analysis.py --metrics maniqa --which keep_easy --shard K/3 --shard-tag m
CUDA_VISIBLE_DEVICES= $PY -I textprobe_edit_analysis.py --metrics dino_dense_hr,clipiqa_plus,liqe,arniqa,qualiclip --which keep_easy \
   --shard K/4 --shard-tag c --device cpu
CUDA_VISIBLE_DEVICES= $PY -I textprobe_edit_analysis.py --metrics topiq_fr,ms_ssim,fsim --which keep_easy --shard K/4 --shard-tag d --device cpu
$PY -I textprobe_edit_analysis.py --analyse-only                    # writes results/textprobe_edit_metric_response.csv (+ per-image table)
CUDA_VISIBLE_DEVICES=6 $PY -I textprobe_local_pooling.py            # writes results/textprobe_local_pooling.csv
# 5. figures and tables
# (the OCR step above was run as two parallel processes over disjoint model sets and merged with `ocr_eval.py --merge-from <part.csv> --summary-only ...`)
$PY -I textprobe_figure.py; $PY -I textprobe_edit_figure.py; $PY -I textprobe_report_tables.py
```

## 11. Produced files

Code (`$SRQ_ROOT/code/`): `textprobe_gen.py`, `textprobe_calibrate.py`, `ocr_eval.py`, `textprobe_edits.py`,
`textprobe_edit_analysis.py`, `textprobe_local_pooling.py`, `textprobe_edit_figure.py`, `textprobe_figure.py`, `textprobe_dataset_stats.py`, `textprobe_report_tables.py`.

Results (`$SRQ_ROOT/results/`):
`textprobe_dataset_stats.json`, `textprobe_calibration.csv`, `textprobe_ocr_per_image.csv`, `textprobe_ocr_per_image_wide.csv`,
`textprobe_ocr_summary.csv`, `textprobe_ocr_per_image_rapidocr.csv` (supplementary engine), `textprobe_edit_pairs.csv`,
`textprobe_edit_metrics_per_image.csv`, `textprobe_edit_metric_response.csv`, `textprobe_local_pooling.csv`.

Figures (`$SRQ_ROOT/figures/`): `textprobe_examples.{png,pdf}`, `textprobe_edit_response.{png,pdf}`.

Big data (`$SCR = $SRQ_SCR`, regenerable): `data/textprobe/{HR,LR,labels.csv,specs.jsonl,MANIFEST.csv,textprobe_meta.json}`,
`data/textprobe_edits/{GT,sem,blur,noise,shift,jpeg}/*.png` + `pairs.csv`, flag `data/READY_textprobe` (created 2026-12-10 20:13).
Third-party weights (`$SCR/work/halluc/`): TrOCR, EasyOCR models; RapidOCR models live inside the pip wheel.
Environment additions (`docs/env_additions.txt`): easyocr 1.7.2, python-bidi 0.6.12, pyclipper 1.4.0, rapidocr-onnxruntime 1.4.4, onnxruntime 1.32.0 (all `--no-deps`).

## 12. What the lead should cite

* **Probe.**  `textprobe` v1: 600 synthetic 256x256 images (LR 64x64, x4 bicubic via `make_lr`), 412 distinct strings of 4-8 characters in five categories,
  22 faces / 12 open-licence font families, 7 background types (35 % BSD100 / Urban100 crops), master seed 20261210, dataset digest
  `c729930eac6ef7cf4070acb88318e228c8cfc9a6e536a9fb57002c3edc0f35c0` (sha256 over the per-image HR PNG hashes, `textprobe_meta.json`); LR letter height 4.0-7.5 px (mean 5.7)
  calibrated on bicubic OCR error; 294 dev / 306 test images split by string family.
* **OCR.**  Fixed band rows 88-167; EasyOCR 1.7.2 (CRAFT `craft_mlt_25k.pth` sha256 `4a5efbfb...db17`, English-g2 `english_g2.pth` sha256 `e2272681...29e8`), TrOCR
  `microsoft/trocr-base-printed` (revision `93450be3f1ed40a930690d951ef3932687cc1892`, `model.safetensors` sha256 `1cf4a6ee...d596`, beam 4, photometric normalisation),
  supplementary RapidOCR 1.4.4 / PP-OCRv4 (`ch_PP-OCRv4_det_infer.onnx` sha256 `d2a7720d...49da9`, `ch_PP-OCRv4_rec_infer.onnx` sha256 `48fc40f2...3683b`; onnxruntime 1.32.0).
  Case-insensitive CER / exact match; EasyOCR is the literal primary reader (HR CER 1.3 %), TrOCR is language-model assisted (HR CER 10 %).
* **Edit pairs.**  600 pairs, one-glyph confusable edit vs blur / noise / shift-warp / JPEG at equal RGB MSE (|rel. error| <= 0.3 % for the first three, 88 % of JPEG within 10 %),
  OCR-verified subset `keep_easy` n = 530 (dev 252 / test 278).  Headline results and the table in sections 0 and 6.
* **Limitations to state.**  Synthetic clean single-line text under the benchmark bicubic degradation; OCR engine dependence (bicubic exact-match 60 / 84 / 57 % for
  EasyOCR / RapidOCR / TrOCR); LR-visible glyph edits (not LR-consistent); equal-MSE as the only matching principle; psnr_y mismatch with the matched RGB MSE;
  VLM judge cross-reference from another agent (AUROC 0.99) was not recomputed here.
