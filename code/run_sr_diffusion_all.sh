#!/usr/bin/env bash
# Driver: run diffusion SR models over the Protocol-v1 benchmarks, core subset first, then the remaining images.
#   usage:  GPU=1 ./run_sr_diffusion_all.sh "<model> [<model> ...]" [core|all|both] [datasets...]
#   e.g.    GPU=1 ./run_sr_diffusion_all.sh "ldm_sr sd_x4" both
#           GPU=1 ./run_sr_diffusion_all.sh "sd_x4_s2" core
# Models: ldm_sr sd_x4 seesr osediff (+ _s2 second-seed variants).  Logs: revision/logs/sr_diffusion_<model>_<pass>.log
set -u
GPU="${GPU:-1}"
MODELS="${1:?models}"
PASS="${2:-both}"
shift $(( $# < 2 ? $# : 2 ))
DATASETS="${*:-set5 set14 bsd100 urban100 div2k_val}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY=${PY:-python}
LOGS=${SRQ_LOGS:-$(cd "$(dirname "$0")/.." \&\& pwd)/logs}
export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 CUDA_VISIBLE_DEVICES="$GPU"
passes=""
[ "$PASS" = "core" ] || [ "$PASS" = "both" ] && passes="core"
[ "$PASS" = "all" ] || [ "$PASS" = "both" ] && passes="$passes all"
for p in $passes; do
  for m in $MODELS; do
    echo "[driver] $(date +%T) model=$m pass=$p datasets=$DATASETS"
    # shellcheck disable=SC2086
    $PY -I -B "$HERE/run_sr_diffusion.py" --model "$m" --dataset $DATASETS --subset "$p" --threads 4 \
        >> "$LOGS/sr_diffusion_${m}_${p}.log" 2>&1
    echo "[driver] $(date +%T) model=$m pass=$p exit=$?"
  done
done
