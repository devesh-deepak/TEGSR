# Independent numerical audit of the headline results

Auditor recomputation from the raw per-image tables with its own numpy/scipy/pandas code (CPU only, `.venv/bin/python -I`).
None of `code/an_*.py`, `srq_stats.py`, `lead_*.py` was imported or copied; `code/human_data.py` was used only for its label loaders
(`load_sriqa_bench(include_gt=True)`, `load_disrqad()`, `load_pipal()`). The audited code was read only after my numbers existed,
to explain discrepancies. Compared against `docs/results_digest.md` and `results/*.csv`.

Scripts: `$SRQ_SCR/work/auditor/` (`run_all.sh` runs everything, about 1 min; logs in `.../auditor/logs/`).

## Verdict in one paragraph

Every recomputable headline number reproduces (differences at floating-point level, or within Monte-Carlo/bootstrap noise where a
random draw is involved). There is **no arithmetic bug** in items 1-5. I found one **statistical bug that changes a reported
inference** (paired Q-Align vs MUSIQ test on PIPAL uses different row sets), one **cosmetic reporting bug** (`n_contents` column),
one **data hole** (MANIQA is NaN for 118 PIPAL images) and three **definitional/labelling points** (what "dataset means" means for the
NTIRE-25 score; the per-model CER table is all-split, not test-split; `exact` is "both OCR engines exact"). Details in section 3.

## 1. Results table

Legend: AGREE = equal to the printed precision (or within the stated MC/bootstrap noise). "csv" = value in `results/*.csv`; the digest
and manuscript tables read these CSVs.

### Item 1 - H1 and the NTIRE-25 score (17 models x 139 core images; scripts `i1_h1.py`, `i1b_ntire_official.py`, `x3_h1ci.py`)

| quantity | mine | csv / paper | diff | verdict |
|---|---|---|---|---|
| tau(PSNR_Y, SSIM_Y) | +0.9118 | +0.9118 | <1e-15 | AGREE |
| tau(PSNR_Y, LPIPS-alex, negated) | -0.0588 | -0.0588 | 0 | AGREE |
| tau(PSNR_Y, DISTS, negated) | -0.0588 | -0.0588 | 0 | AGREE |
| tau(PSNR_Y, MUSIQ) | -0.2059 | -0.2059 | 0 | AGREE |
| tau(PSNR_Y, MANIQA) | -0.0735 | -0.0735 | 0 | AGREE |
| tau(PSNR_Y, CLIP-IQA) | -0.2794 | -0.2794 | 0 | AGREE |
| tau(PSNR_Y, NIQE, negated) | -0.3088 | -0.3088 | 0 | AGREE |
| tau(PSNR_Y, NTIRE-25 per-image mean) | -0.1765 | -0.1765 | 0 | AGREE |
| same, 11 further metrics (LIQE, BRISQUE, CLIP-IQA+, QualiCLIP, TOPIQ-NR/FR, ARNIQA, MS-SSIM, FSIM, LPIPS-VGG, PieAPP) | all identical | identical | 0 | AGREE |
| H1 95 % CIs (my own bootstrap over images, seed 0, 2000 draws) | e.g. DISTS [-0.162,+0.044] | [-0.162,+0.044] | 6 of 8 CIs identical; the other 2 (MUSIQ, MANIQA) differ by one tau step (0.015) at one end | AGREE (bootstrap noise; code uses seed 1) |
| NTIRE-25 "official" score, 17 models (formula applied to the 139-image pooled means) | e.g. ESRGAN 4.1620, SeeSR 4.1350, Bicubic 2.5399 | identical | max 4e-16 | AGREE |
| ranking by the official score | ESRGAN, SeeSR, OSEDiff, ResShift, LDM-SR, BSRGAN, SwinIR-GAN, Real-ESRGAN, HAT-L, SD-x4, ... | identical | 0 rank differences | AGREE |
| tau(official, per-image mean), max score difference | 1.000, 0.0074 | `ntireOrderTau` 1.000, `ntireMaxAggDiff` 0.007 | 0 | AGREE |
| official score if "dataset means" = mean over the 5 datasets (alternative reading) | -0.008 (SwinIR-GAN) to +0.056 (BSRNet) vs csv; BSRNet/Real-ESRNet rank 15/16 swapped | n/a | - | definitional, see F4 |

### Item 2 - agreement with humans (SRIQA-Bench test, 600 SR rows, 60 contents; DISRQAD test; scripts `i2_human.py`, `i2b_disrqad.py`)

Pooled Spearman (sign-oriented), mean within-content Spearman ("within") and within-content pairwise accuracy (pairs with |dMOS| >= 0.5 sd; 2020 pairs).
Mine equals csv to all printed digits for every cell below.

| metric | SRCC mine = csv | within mine = csv | pair acc mine = csv |
|---|---|---|---|
| PSNR_Y | -0.1294 | -0.7212 | 0.1480 |
| SSIM_Y | -0.1550 | -0.6394 | 0.1916 |
| LPIPS(alex) | +0.2404 | +0.3285 | 0.6644 |
| DISTS | +0.3553 | +0.4790 | 0.7342 |
| MUSIQ | +0.5601 | +0.7968 | 0.9054 |
| MANIQA | +0.6050 | +0.7786 | 0.8837 |
| CLIP-IQA+ | +0.6644 | +0.7994 | 0.9054 |
| Q-Align | +0.6330 | +0.7400 | 0.8703 |
| NTIRE-25 per-image score | +0.6630 | +0.8067 | 0.9114 |
| VLM judge p_same (raw, higher = same as GT) | -0.1945 | -0.3011 | 0.3554 (12 metric ties scored 0.5) |
| NIQE (extra) | +0.4893 | +0.5754 | 0.7738 |

DISRQAD test (n = 1595, 840 contents): Q-Align 0.6577 (csv 0.6577), MANIQA 0.5630 (0.5630), NIQE 0.1930 (0.1930); MUSIQ 0.4875 (0.4875). AGREE.
sd of MOS: ddof 0 or 1 gives the same 2020 pairs and identical accuracy.

### Item 3 - text probe (scripts `i3_textprobe.py`, `i3b_sel.py`, `x2_halluc.py`, `x7_cer_allsplit.py`)

Readable-GT filter (HR read exactly by both easyocr and rapidocr): 566 of 600 images, 290 test + 276 dev (paper: 290 / 276 / 566). AGREE.

| quantity (test split, 290 images) | mine | csv / paper | verdict |
|---|---|---|---|
| mean CER HAT-L / BSRGAN / Real-ESRGAN / SeeSR / bicubic, **test split** | 0.0011 / 0.1997 / 0.1693 / 0.0188 / 0.0718 | not published for test; paper/digest table = all 566 images: 0.002 / 0.205 / 0.180 / 0.023 / 0.081 | the same 17 numbers on all 566 images reproduce `halluc_model_summary.csv` to 1e-16: AGREE (F5) |
| selected-output CER, NIQE | 0.09431 | 0.09431 | AGREE |
| MUSIQ | 0.07629 | 0.07629 | AGREE |
| LPIPS(alex) | 0.00856 | 0.00856 | AGREE |
| PSNR_Y | 0.00107 | 0.00107 | AGREE |
| NTIRE-25 per-image | 0.03370 | 0.03370 | AGREE |
| RANDOM / ORACLE | 0.05535 / 0.00000 | 0.05535 / 0.0 | AGREE |
| same, GAN+diffusion candidates only (NIQE, MUSIQ, LPIPS, PSNR, NTIRE, random, oracle) | 0.0992, 0.0763, 0.0210, 0.0177, 0.0348, 0.0709, 0.0021 | identical | AGREE |
| extra: within-image rho with -CER (PSNR, LPIPS, NIQE, MUSIQ, NTIRE, DISTS) | 0.4180, 0.3114, -0.1050, 0.1161, 0.2203, 0.2998 | identical | AGREE |
| extra: pair accuracy (CER = 0 vs CER >= 0.25; 3502 pairs) | 0.8638, 0.7807, 0.3921, 0.5874, 0.7073, 0.7770 | identical | AGREE (threshold 0.25 is in the code docstring, not in the digest) |

No ties occurred in any selection. Per-image metrics, OCR rows, labels: 600 rows per model, 17 models + HR, no duplicates, no NaN.

### Item 4 - ground-truth flaws (10 models, 139 images, cross-family pairs, n = 5004 pairs/cell; script `i4_gtflaw.py`)

| flaw, metric | mine | csv `prr_cross` | verdict |
|---|---|---|---|
| mix, LPIPS | 0.4414 | 0.4414 | AGREE |
| mix, PSNR_Y | 0.0785 | 0.0785 | AGREE |
| blur0.6, LPIPS | 0.2164 | 0.2164 | AGREE |
| blur0.6, PSNR_Y | 0.0444 | 0.0444 | AGREE |
| extras: all-pairs flip rate / model-ranking tau (mix LPIPS 0.4448 / 0.0222; mix PSNR 0.1046 / 0.6444; blur0.6 LPIPS 0.2107 / 0.4222; blur0.6 PSNR 0.0502 / 0.7778) | identical | identical | AGREE |

Zero clean-value ties in the cross-family pairs; no tie handling matters.

### Item 5 - fragility (script `i5_frag.py`, `i5b_frag_extra.py`, `i5c_frag_aggs.py`)

P(winner differs from equal-weight winner), 20 000 Dirichlet(1^6) draws, raw scale, arithmetic. csv = 0.4209 (base winner ESRGAN). Monte-Carlo se at 20 000 draws = 0.0035.

| 17 x 6 matrix | mine, 5 seeds x 20k | mine, 2M draws | verdict |
|---|---|---|---|
| (C) mean over 139 images of per-image terms (what the code uses) | 0.416-0.424 | 0.4202 | AGREE |
| (A) terms of the 139-image pooled means (what the "official" column uses) | 0.413-0.420 | 0.4170 | AGREE (0.004 = 1 MC se) |
| (B) mean over the 5 datasets of per-dataset term means | 0.467-0.471 | 0.4677 | definitional difference, see F4 |

All nine scaling x aggregator cells of `fragility_weights.csv` reproduce within MC error (400k draws; e.g. geo 0.473 vs 0.4707, harm 0.377 vs 0.376, min-max arith 0.331 vs 0.334, z-score harm 0.343 vs 0.345; same base winners). tau_mean 0.919, tau_p05 0.838, 3 distinct winners, max rank range 13, median 3, and the leave-one-term-out table (tau 0.941/0.971/0.926/0.985/0.971/0.912; winners SeeSR/SeeSR/ESRGAN/ESRGAN/ESRGAN/SeeSR) all reproduce.

### Additional checks (not requested explicitly)

| quantity | result |
|---|---|
| 17 per-model means of 11 metrics vs `bench_model_means.csv`; 4 family means | max abs diff 2e-14; AGREE |
| `profile_policies.csv` (test, judge trust): 15 scalar_arith / profile_gate rows, cer and q_regret | exact (1e-16), once the 0.02 floor in the block scaling and the clip of p_same to [0.02, 1] are implemented as documented in `an_composite.py`; without the floor I get a visibly different lam = 0.25 row (a definitional detail, not a bug) |

### Item 6 - integrity of data and joins (scripts `i6_*.py`, `x4/x5/x8`)

| check | result |
|---|---|
| bench: images per model x dataset | 139 each; bsd100 40, div2k_val 40, urban100 40, set14 14, set5 5; identical image sets for all 17 models; 0 duplicates; 0 NaN in any of the 25 columns; `image_id` unique across datasets |
| `image_id` dtype | ids such as `0801` MUST be read as strings; read as numbers, 1360 of 2363 bench rows silently fail to join to `qalign__bench`/`judge__bench` (I hit this myself). The audited code reads `dtype=str` everywhere, so it is safe |
| `qalign__bench` / `judge__bench` | judge 2363 = 17 x 139, qalign 3197 (also has `_s2` seeds and `hr`); every bench row has a score, no duplicates |
| SRIQA-Bench | 1100 rows (100 contents x 11, 100 GT rows); split is content-disjoint (660 test / 440 dev rows; test SR rows 600, 10 per content); metrics file, qalign file: 1100 rows each, ids identical to the loader; judge file: 1000 rows = SR rows only (GT rows absent by design); FR metrics NaN exactly on the 100 GT rows |
| MOS direction | higher = better: mean MOS GT 86.8 > diffusion 63.9 > GAN 39.1 > PSNR-oriented 15.2 (SRIQA); DISRQAD diffusion 2.57 > other 1.84 > GAN 1.76 on a 1-5 scale; PSNR/DISTS correlate positively/negatively with PIPAL MOS as expected |
| DISRQAD | 2722 rows in 3 shards = loader ids = qalign ids, 0 duplicates; `disrqad__all.csv` is a 50-row smoke file fully contained in the shards (the code's `drop_duplicates(keep="last")` keeps the shard rows) ; LR-based metrics exist for 706 of 1595 test rows by construction |
| text probe | OCR: easyocr/trocr/rapidocr 600 rows per model, 18 models, no duplicates, no NaN; metrics 600 rows x 17 models; labels split 306 test / 294 dev; judge 17 x 600, qalign 18 x 600 |
| GT-flaw runs | 10 models x 139 images per flaw, no duplicates, no NaN, same image set as the clean bench |
| **PIPAL test (40 contents, 2480 rows)** | MANIQA / MANIQA-PIPAL are NaN for 118 rows (all in `pipal__test__c40__co__shard2of4.csv`; content A0058 57 of 62 rows, A0106 61 of 62 rows). All other metrics are complete. So `maniqa`, `maniqa_pipal`, `ntire25_img`, `ntire25_nr` are computed on 2362 rows (38 effective contents). Restricting the other metrics to the same rows moves their SRCC by at most 0.008 (PSNR 0.4235 -> 0.4280, MUSIQ 0.4082 -> 0.4151, DISTS 0.6628 -> 0.6624, NIQE 0.078 -> 0.069), so the effect is small |
| **Q-Align on PIPAL** | 1178 of 2480 test rows = exactly 19 of the 40 test contents (Q-Align was run on a different content subsample); disclosed in the manuscript. On that subset the other metrics change by up to 0.02 (MUSIQ 0.408 -> 0.387, DISTS 0.663 -> 0.679) |

## 2. Disagreements and their root causes

Strict numerical disagreements with the paper/CSV values: **none**. Findings that matter:

### F1 - BUG (statistical, changes one reported inference): paired SRCC difference computed on different row sets

`srq_stats.paired_corr_diff` evaluates `srcc(a)` on the rows where metric a is finite and `srcc(b)` on the rows where b is finite.
For PIPAL test, Q-Align is finite on 1178 rows (19 contents) and MUSIQ on 2480 rows (40 contents), so the reported
"Q-Align worse than MUSIQ by 0.118 [0.001, 0.230], Holm p = 0.048" (digest Sec. 2, manuscript Sec. 4 line "Q-Align ... is worse than MUSIQ by 0.118")
compares two different populations (0.2903 on 19 contents minus 0.4082 on 40 contents = -0.118; I reproduce it exactly).
On the common rows (`x9_paired_support.py`): diff = -0.097, 95 % cluster-bootstrap CI [-0.203, +0.006], two-sided p = 0.065 (my seed, 2000 draws).
The CI now includes zero, so this single "significant" difference is **not robust**; the Holm p (the largest of four, so equal to the raw p) would exceed 0.05.
Other pairs on PIPAL are not materially affected (NTIRE-25 vs DISTS: -0.1606 as coded vs -0.1602 on common rows). SRIQA-Bench, DISRQAD and Ma 2017 have complete columns. Fix: drop rows with a NaN in either metric before the paired bootstrap.

### F2 - BUG (cosmetic): `n_contents` is not recomputed after NaN filtering

In `an_human.evaluate`, `n_contents = nc` is the content count of the whole split, while `n` is the number of finite rows. Consequences in `human_alignment*.csv` and the digest headers:
Q-Align on PIPAL says 40 contents (actual 19); LR-based metrics on DISRQAD say 840 contents for 706 rows (actual 539); MANIQA/NTIRE-25 on PIPAL say 40 (actual 40 contents but two with at most 5 rows). The digest header "pipal (test split): n=2362 images, 40 contents" is the n of the MANIQA family, not of the table (Sec. 7 says 2480 rows). The manuscript table caption already states the true coverage (19 of 40 contents, 2362, 706), so no paper number is wrong; the CSV/digest columns are misleading. The Q-Align CI is almost unaffected (bootstrap over the 19 covered contents only: [0.173, 0.422] vs csv [0.171, 0.424]).

### F3 - DATA HOLE: MANIQA is NaN for 118 PIPAL images (two contents)

See Item 6. It is silently dropped listwise per metric, so on PIPAL the NR-composite results are on 2362 rows and the rest on 2480. The manuscript discloses "MANIQA-based entries on PIPAL 2,362 images" but not the cause (two contents, A0058 and A0106, nearly missing, from one shard). Recommended: re-run MANIQA on those 118 images, or evaluate all metrics on the same rows; effect on the numbers is below 0.01 SRCC.

### F4 - definitional (not a bug): what "dataset means first" means for the NTIRE-25 score

The code (`an_common.ntire25_official`, `an_fragility`) treats the 139-image core set as ONE test set: the six metrics are averaged over all 139 images and then the formula is applied (the official script does exactly this for its single 100-image DIV2K set).
The five benchmark datasets are therefore weighted by size (40/40/40/14/5 images). If "dataset means" is read as "average the formula (or the six metrics) over the 5 datasets with equal weight", the numbers change:
scores change by -0.008 to +0.056 (Bicubic +0.047, BSRNet +0.056), BSRNet and Real-ESRNet swap ranks 15/16, tau(PSNR, official) becomes -0.162 instead of -0.176, and `p_winner_changes` (raw, arithmetic) becomes 0.468 instead of 0.421 (ESRGAN stays the base winner; the same three winners). The conclusions (low tau with PSNR, winner fragile) are unchanged, but the digest/manuscript phrase "dataset means" is ambiguous and should say "pooled over the 139 core images".
A second, tiny inconsistency: the weight-fragility matrix is the mean of per-image terms (per-image `max(0, (10-NIQE)/10)` clip, variant C) while the "official" column applies the clip to the pooled mean NIQE (variant A). The two matrices differ by up to 0.007 in score; p_winner_changes is 0.4202 vs 0.4170 (below 1 MC standard error). The docstring says the matrix is "dataset means ... as in the official script", which is not literally true for the NIQE term.

### F5 - definitional: per-model CER table is all-split; `exact` is "both engines exact"

The OCR table (digest Sec. 4, `res_ocr_table.tex`, `halluc_model_summary.csv`) averages over all 566 readable images (dev + test). My test-split per-model CERs (item 3 table) differ accordingly (e.g. BSRGAN 0.1997 vs 0.205). The selection results (sel_cer) are test-split as labelled. The `exact` column is the share of images exactly read by BOTH engines (bicubic 0.624), not the mean of the two engines' exact rates (0.757); the digest text "mean of EasyOCR and RapidOCR" is true for `cer` only. Both are internally consistent.

## 3. Items checked

6 requested items (about 150 individual numbers recomputed, including 19 H1 taus, 17 NTIRE scores and ranks, 11 x 3 human-agreement statistics on SRIQA-Bench, 4 DISRQAD SRCCs, 17 per-model CERs, 7 selection CERs x 2 candidate sets, 4 GT-flaw rates + 4 taus, 9 fragility cells), plus the integrity checks of Item 6 (about 25 individual checks) and the extra checks (model means, profile policies, hallucination rho/pair accuracy). Disagreements with the paper/CSV numbers: 0. Findings: 1 statistical bug (F1), 1 cosmetic bug (F2), 1 data hole (F3), 2 definitional/labelling issues (F4, F5).

## 4. Script index (all under `$SRQ_SCR/work/auditor/`)

`common.py` (loader, model list, families), `run_all.sh`; `i1_h1.py`, `i1b_ntire_official.py`, `x3_h1ci.py` (item 1); `i2_human.py`, `i2b_disrqad.py` (item 2); `i3_textprobe.py`, `i3b_sel.py`, `x2_halluc.py`, `x7_cer_allsplit.py` (item 3); `i4_gtflaw.py` (item 4); `i5_frag.py`, `i5b_frag_extra.py`, `i5c_frag_aggs.py` (item 5); `i6_integrity_bench.py`, `i6_integrity_human.py`, `i6b_pipal.py`, `i6c_pipal_nan.py`, `i6d_vlm_bench.py`, `x4_pipal_ntire.py`, `x5_pipal_qalign.py`, `x8_ncontents.py` (item 6); `x9_paired_support.py` (F1); `x1_extra.py`, `x6_policies.py` (extras). Intermediate: `tp_M.pkl`, `tp_test_ids.csv`, `i2_sriqa_out.csv`. Logs: `logs/*.log`.
