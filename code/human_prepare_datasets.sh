#!/bin/bash
# human_prepare_datasets.sh -- RECIPE of what the HUMAN-DATA agent ran to build $SCR/human (documentation; each block was
# executed once, in its own fresh directory; archives were deleted after extraction -- their sha256 are in
# results/human_data_archives.csv).  Everything downloaded is untrusted data: python is always run with -I and scripts
# live in revision/code, not in the download directories.
#
#   total on disk after cleanup ~13.8 GB:  sriqa_bench 0.73  pipal 2.9  rqi_data 8.8  disrqad 1.1  ma2017 0.28
set -euo pipefail
SCR=${SRQ_SCR:-$REV/workdir}
PY=${PY:-python}
H=$SCR/human
HF=https://huggingface.co/datasets

# ---- 1. SRIQA-Bench (official Google-Drive file 1LhtLNDl6Jxwi6CPPVjX2_w4zIDRLFfbO was over quota -> HF mirror, same bytes)
mkdir -p $H/sriqa_bench/dl_hf_Anbinh93 $H/sriqa_bench/extract
curl -sS -L -C - -o $H/sriqa_bench/dl_hf_Anbinh93/SRIQA-Bench.zip "$HF/Anbinh93/diffIQA/resolve/main/SRIQA-Bench/SRIQA-Bench.zip"
sha256sum $H/sriqa_bench/dl_hf_Anbinh93/SRIQA-Bench.zip        # ac641f97...  == HF LFS oid
(cd $H/sriqa_bench/extract && unzip -o -q ../dl_hf_Anbinh93/SRIQA-Bench.zip)

# ---- 2. PIPAL NTIRE-2021 train set (HF mirror of the official release; official Drive folder 1G4fLeDcq6uQQmYdkjYUHhzyel4Pz81p-)
mkdir -p $H/pipal/dl_hf_Yarimasune $H/pipal/data
for f in Train_Ref.zip Train_Label.zip Distortion_1.zip Distortion_2.zip Distortion_3.zip Distortion_4.zip; do
  curl -sS -L -C - -o $H/pipal/dl_hf_Yarimasune/$f "$HF/Yarimasune/PIPAL/resolve/main/$f"
done
(cd $H/pipal/dl_hf_Yarimasune && sha256sum *.zip)              # all == HF LFS oids
(cd $H/pipal/data && unzip -o -q ../dl_hf_Yarimasune/Train_Ref.zip && unzip -o -q ../dl_hf_Yarimasune/Train_Label.zip
 for z in 1 2 3 4; do   # keep SR-related types only: 00 traditional SR, 01 PSNR-oriented SR, 02 SR kernel mismatch, 03 GAN SR
   unzip -o -q ../dl_hf_Yarimasune/Distortion_$z.zip 'Distortion_*/A*_00_*.bmp' 'Distortion_*/A*_01_*.bmp' 'Distortion_*/A*_02_*.bmp' 'Distortion_*/A*_03_*.bmp'
 done)

# ---- 3. RQI user-study data (Google Drive, link from the official repo CVC-Color/rqi) + GT from public datasets
mkdir -p $H/rqi_data/dl_gdrive $H/rqi_data/extract
$PY -I -m gdown "https://drive.google.com/uc?id=1PI1VctuKJNS4EmRZeieoAsrzCmR4CVEs" -O $H/rqi_data/dl_gdrive/Datasets_SR_Evaluation.zip
(cd $H/rqi_data/extract && unzip -o -q ../dl_gdrive/Datasets_SR_Evaluation.zip)     # -> Datasets_SR/{DIV2K,RealSR,DRealSR}/*.png + user_scores.csv
mkdir -p $H/rqi_data/gt_dl_div2k_deepinv $H/rqi_data/gt_dl_realsr_Xeno73 $H/rqi_data/gt_dl_drealsr_asksns
curl -sS -L -o $H/rqi_data/gt_dl_div2k_deepinv/DIV2K_valid_HR.zip "$HF/deepinv/DIV2K/resolve/main/DIV2K_valid_HR.zip"
curl -sS -L -o "$H/rqi_data/gt_dl_realsr_Xeno73/RealSR(V3).zip" "$HF/Xeno73/RealSR/resolve/main/RealSR(V3).zip"
curl -sS -L -o $H/rqi_data/gt_dl_drealsr_asksns/Test_x4.zip "$HF/asksnskksnfapjgwanga/DrealSR/resolve/main/Test_x4.zip"
cd "$(dirname "$0")"
$PY -I human_rqi_prepare_gt.py extract div2k   $H/rqi_data/gt_dl_div2k_deepinv/DIV2K_valid_HR.zip
$PY -I human_rqi_prepare_gt.py extract realsr  "$H/rqi_data/gt_dl_realsr_Xeno73/RealSR(V3).zip"
$PY -I human_rqi_prepare_gt.py extract drealsr $H/rqi_data/gt_dl_drealsr_asksns/Test_x4.zip
$PY -I human_rqi_prepare_gt.py stats                           # centre-crops DRealSR GT to the SR size, writes results/human_rqi_method_stats.csv
$PY -I human_rqi_align.py                                      # GT <-> SR translation per (content, method) -> results/human_rqi_gt_shift*.csv

# ---- 4. DISRQAD: seeded random subset of 1,400 public contents (seed 7), pinned commit
mkdir -p $H/disrqad/data
HF_HOME=$SCR/work/human_hf_home $PY -I human_disrqad_fetch.py --out $H/disrqad/data --n-contents 1400 --seed 7 --workers 12

# ---- 5. Ma et al. 2017 (Google Drive ids from https://sites.google.com/site/chaoma99/sr-metric)
mkdir -p $H/ma2017/dl_gdrive
$PY -I -m gdown "https://drive.google.com/uc?id=0B8-i_hZvGyZNTmpmeDdvc25zWW8" -O $H/ma2017/dl_gdrive/sr_metric_data.zip
$PY -I -m gdown "https://drive.google.com/uc?id=0B8-i_hZvGyZNNDc3NW1NaHZkTm8" -O $H/ma2017/dl_gdrive/SRimages.zip
$PY -I human_ma_extract.py $H/ma2017/dl_gdrive               # 1,620 scored images + the .mat -> ma2017/extract/{SRimages,scores}

# ---- 6. checks / tables / figure
$PY -I human_data_archives.py        # BEFORE deleting archives
$PY -I human_data_verify.py          # integrity summary figure smoke
