#!/usr/bin/env bash
# lead_launch_wave2.sh -- start every GPU metric job detached (nohup+setsid).  Idempotent: all drivers are resumable,
# so re-running this script after an interruption simply continues.  Logs: revision/logs/wave2/<job>.log  (+ <job>.done)
PY=${PY:-python}
REV=${SRQ_ROOT:-$(cd "$(dirname "$0")/.." \&\& pwd)}
SCR=${SRQ_SCR:-$REV/workdir}
LOG=$REV/logs/wave2
mkdir -p $LOG
cd $REV/code

BENCH="psnr_y,ssim_y,ms_ssim,fsim,lpips_alex,lpips_vgg,dists,topiq_fr,pieapp,niqe,brisque,musiq,maniqa,clipiqa,clipiqa_plus,topiq_nr,liqe,arniqa,qualiclip,lr_cons_psnr,dino_sim_hr,dino_dense_hr,dino_sim_lr,clip_sim_hr"
TEXTM="psnr_y,ssim_y,lpips_alex,dists,dino_sim_hr,dino_dense_hr,clip_sim_hr,lr_cons_psnr,niqe,brisque,musiq,maniqa,clipiqa,clipiqa_plus,liqe,topiq_nr,arniqa,qualiclip"
NRM="niqe,brisque,musiq,maniqa,clipiqa,clipiqa_plus,topiq_nr,liqe,arniqa,qualiclip"
SEEDM="psnr_y,ssim_y,lpips_alex,dists,musiq,maniqa,clipiqa,niqe"
SET1="bicubic,edsr,rrdb_psnr,swinir_cls,hat_l,swin2sr_cls,bsrnet,realesrnet"
SET2="esrgan,realesrgan,swinir_gan,bsrgan,ldm_sr,sd_x4,seesr,osediff,resshift"
HR=$SCR/work/lead/hrroot

job() {  # job <name> <cuda> <command lines...>   (commands run sequentially, each with its exit code logged)
  local name=$1 gpu=$2; shift 2
  local f=$LOG/$name.sh
  { echo "#!/usr/bin/env bash"; echo "cd $REV/code"
    echo "export CUDA_VISIBLE_DEVICES=$gpu OMP_NUM_THREADS=8 MKL_NUM_THREADS=8"
    for c in "$@"; do echo "echo \"[\$(date +%H:%M)] START: ${c//\"/\\\"}\" | cut -c1-200"; echo "$c"; echo "echo \"[\$(date +%H:%M)] exit=\$?\""; done
    echo "touch $LOG/$name.done"; } > $f
  rm -f $LOG/$name.done
  nohup setsid bash $f > $LOG/$name.log 2>&1 < /dev/null &
  echo "launched $name on cuda $gpu (pid $!)"
}

R="$PY -I metrics_run_all.py"
# ---- benchmark (core subset, all models) ------------------------------------------------------------------------
job bench1   0 "$R --models $SET1 --datasets all --core-only --metrics $BENCH --out-dir $REV/results/metrics_bench" \
               "$R --sr-root $HR --models hr --datasets all --core-only --metrics $NRM --out-dir $REV/results/metrics_hr" \
               "$R --models ldm_sr_s2,osediff_s2,resshift_s2,sd_x4_s2,seesr_s2 --datasets all --core-only --metrics $SEEDM --out-dir $REV/results/metrics_seed2"
job bench2   1 "$R --models $SET2 --datasets all --core-only --metrics $BENCH --out-dir $REV/results/metrics_bench"
# ---- text probe (600 images x 17 models) -------------------------------------------------------------------------
job tp1      0 "$R --models bicubic,edsr,rrdb_psnr,swinir_cls,hat_l --datasets textprobe --metrics $TEXTM --out-dir $REV/results/metrics_textprobe"
job tp2      1 "$R --models swin2sr_cls,bsrnet,realesrnet,esrgan --datasets textprobe --metrics $TEXTM --out-dir $REV/results/metrics_textprobe" \
               "$R --sr-root $HR --models hr --datasets textprobe --metrics $NRM --out-dir $REV/results/metrics_textprobe"
job tp3      2 "$R --models realesrgan,swinir_gan,bsrgan,ldm_sr --datasets textprobe --metrics $TEXTM --out-dir $REV/results/metrics_textprobe"
job tp4      2 "$R --models sd_x4,seesr,osediff,resshift --datasets textprobe --metrics $TEXTM --out-dir $REV/results/metrics_textprobe"
# ---- human-rated datasets ----------------------------------------------------------------------------------------
H="$PY -I lead_eval_human.py"
job human1   3 "$H --dataset sriqa_bench --split all" "$H --dataset ma2017 --split all"
job human2   5 "$H --dataset disrqad --split all"
job human3   6 "$PY -I lead_run_lite.py --models all" "$H --dataset pipal --split test --max-contents 60 --shard 0/2"
job human4   7 "$PY -I lead_gtflaw_eval.py" "$H --dataset pipal --split test --max-contents 60 --shard 1/2" "$H --dataset pipal --split dev --max-contents 40"
echo "all launched; follow with: tail -n2 $LOG/*.log"
