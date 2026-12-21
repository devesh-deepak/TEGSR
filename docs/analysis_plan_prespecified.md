# Analysis plan (written 2026-12-10, BEFORE any benchmark result existed)

Purpose: fix the questions, tests, candidate scores and selection rules in advance so the proposed measure is not
tuned on the data it is later judged on. Deviations from this plan must be listed in the paper's limitations.

## RQ1 — Do fidelity and perception metrics disagree on real SR models? (H1)
* Data: core subset (139 images) of set5/set14/bsd100/urban100/div2k_val x all SR models (+bicubic).
* Per metric: per-image scores -> per-model means with 95 % image-level bootstrap CIs (5,000 resamples).
* Kendall-tau matrix between the model rankings induced by each metric pair (and mean of within-image taus).
* H1 is supported if tau(PSNR-ranking, NR-ranking) < 0 with a 95 % CI excluding 0 for the majority of NR metrics.
* Figures: measured perception-distortion plane (PSNR_Y vs PI, and LPIPS vs MUSIQ) replacing the schematic one.

## RQ2 — Which metrics agree with humans on SR outputs? 
* Data: the human-rated SR dataset(s) acquired by the human-data agent; split by CONTENT into dev/test; all
  numbers in the paper come from `test` (full-data numbers only reported as a robustness check).
* Per metric: SRCC, KRCC, PLCC (4-parameter-logistic mapped; raw in the appendix), pairwise accuracy at
  |dMOS| >= 0.5 sd; cluster-bootstrap CIs over contents; subgroup analysis (PSNR-oriented vs GAN vs other).
* Paired bootstrap tests (Holm-adjusted) for: composite vs best single metric; LPIPS vs DISTS; FR vs NR.
* Leakage rule: metrics whose released weights were trained on the evaluation dataset are shown but greyed out and
  excluded from "best metric" claims.

## RQ3 — GT bias (H2)
* Controlled: flawed references (gt_flaws.py: jpeg90/70/50/30, noise2/4/8, blur0.6/1.0/1.5, mix) vs the clean
  reference, same SR outputs. Outcomes: (a) Kendall tau between clean-reference and flawed-reference model rankings
  per FR metric; (b) preference-reversal rate: share of (image, model-pair) comparisons whose order flips;
  (c) the metric-vs-severity curve per model. NR metrics are reference-free controls (tau = 1 by construction).
* Natural: stratify images by NR quality of the GT (tertiles of MUSIQ/MANIQA on HR); report FR-score shifts
  between strata and the correlation between GT-NR-quality and FR score per model.
* Relative/pairwise alternative (Pillar 1): evaluate RQI if the authors' released model can be run (else state so);
  otherwise a transparent surrogate = pairwise comparison of NR block scores, labelled as a surrogate.

## RQ4 — Hallucination blindness (H3)
* Controlled edit pairs (text probe, no SR): semantic-sensitivity index SSI(metric) = P(metric rates the one-character
  semantic edit worse than the MSE-matched benign corruption) with CI; 0.5 = blind, 1 = always sees it.
* SR outputs on the text probe: (a) within-image Spearman between metric and OCR-CER; (b) pairwise accuracy on
  pairs where one output is OCR-correct and the other has CER >= 0.25; (c) "selection CER": choose, per image, the
  output ranked best by the metric and report the OCR error of that choice (oracle and random as bounds).
* H3 supported if NR metrics (and CLIP-IQA) have SSI and pairwise accuracy not significantly above 0.5.

## RQ5 — Composite fragility (H4)
* Terms = the six NTIRE-2025 terms rescaled to [0,1] with the official constants. Weights ~ Dirichlet(1),
  20,000 draws; report P(winner changes), per-model rank range, mean tau to equal-weight ranking.
  Also: alternative normalisations (min-max over models, z-score, fixed constants) and aggregation kinds
  (arithmetic / geometric / harmonic). Compensation case study on the text probe.

## RQ6 — Proposed trust-aware score (H5) — candidate family fixed now
Blocks, each mapped to [0,1] with anchors fixed from the dev split (5th/95th percentiles) and then frozen:
* N (naturalness, reference-free): mean of normalised {musiq, maniqa, clipiqa, niqe}.
* F (fidelity): F_GT = 1 - DISTS (reference-based); F_LR = LR-consistency (reference-free).
* T (semantic trust): dense DINOv2 similarity to the reference (T_GT) or to bicubic_up(LR) (T_LR).
* Reference reliability rho = min(1, N(ref)/N(SR)); F = rho*F_GT + (1-rho)*F_LR; T likewise (the "GT-aware" part).
Candidates: S0 NTIRE25 (arith, 6 terms); S1 NR-only arithmetic mean; S2 geometric mean of the six terms;
S3 arithmetic mean of (F,N,T); S4 = harmonic mean of (F,N,T) [PROPOSED, parameter-free aggregation];
S5 = min(F,N,T). Plus ablations dropping F, N or T, and with/without rho.
Selection rule: S4 is the proposal by design; anchors are tuned on dev only. Success criteria on held-out data
(all must be reported even if not met): (i) human alignment not worse than S0 by more than the CI half-width;
(ii) selection-CER on the text probe lower than S0 with a CI excluding 0 on the paired difference;
(iii) lower weight fragility (no weights to tune; sensitivity to anchors reported); (iv) smaller GT-flaw
preference-reversal rate than FR-only terms. Negative outcomes will be reported as such.

---
## AMENDMENT 1 (2026-12-11 03:15 IST) — written before any benchmark / human-alignment / text-probe-SR-output metric
## table had been analysed (only the VLM agent's validation files on the controlled edit pairs and the human-data
## agent's dataset summaries had been seen)

1. **New primitive available:** a reference-conditioned VLM judge `p_same` (Qwen3.5-9B, yes/no "do these two images
   contain exactly the same text and objects?") and Q-Align (`qalign`, 1-5). They enter the analysis as metrics like any other.
2. **T-block alternatives (semantic trust)** are now: T_dino = dense DINOv2 similarity (as pre-registered) and
   T_vlm = `p_same(reference, SR)`. The choice between them is made on the DEV splits only (text-probe dev, SRIQA-Bench dev,
   PIPAL dev) by the pre-specified rule "higher pooled hallucination-detection AUROC on text-probe dev, ties broken by
   SRIQA-Bench dev SRCC"; the other becomes an ablation. LR-similarity primitives (`dino_sim_lr`, `clip_sim_lr`)
   are reported but are NOT used as trust terms because the controlled degradation sweep showed they reward blur.
3. **Additional pre-specified analyses**: (i) human-evidence of GT bias = share of contents whose GT is not the best-rated
   image (SRIQA-Bench, RQI user study); (ii) seed-variance of the diffusion models' metric values; (iii) the
   challenge-report evidence that teams optimise the composite directly (descriptive, from the cited reports).
4. **Unchanged:** S0-S5 candidates, anchors tuned on dev only, success criteria (i)-(iv), reporting of negative outcomes.
5. **Known limitation recorded now:** PIPAL is evaluated on a deterministic content subsample (60 test / 40 dev contents of
   120 / 80) for compute reasons; DISRQAD and Ma2017 have no reference, so FR metrics are n/a there; RQI user-study data are
   used for the GT-bias evidence only (the DIV2K part is not pixel-aligned to its GT).
