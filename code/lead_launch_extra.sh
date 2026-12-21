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


H="$PY -I lead_eval_human.py"
job disr0   5 "$H --dataset disrqad --split all --shard 0/3"
job disr1   6 "$H --dataset disrqad --split all --shard 1/3"
job disr2   7 "$H --dataset disrqad --split all --shard 2/3"
job pipal1  3 "$H --dataset pipal --split test --max-contents 60 --shard 1/2"
# PIPAL dev only after bench2 has finished (waits for the .done marker, then starts)
cat > $LOG/pipaldev.sh <<EOS
#!/usr/bin/env bash
cd $REV/code
while [ ! -e $LOG/bench2.done ]; do sleep 30; done
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
$H --dataset pipal --split dev --max-contents 40 --shard 0/2
touch $LOG/pipaldev.done
EOS
cat > $LOG/pipaldev1.sh <<EOS
#!/usr/bin/env bash
cd $REV/code
while [ ! -e $LOG/bench1.done ]; do sleep 30; done
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
$H --dataset pipal --split dev --max-contents 40 --shard 1/2
touch $LOG/pipaldev1.done
EOS
nohup setsid bash $LOG/pipaldev.sh > $LOG/pipaldev.log 2>&1 < /dev/null &
nohup setsid bash $LOG/pipaldev1.sh > $LOG/pipaldev1.log 2>&1 < /dev/null &
echo "queued pipal dev shards behind bench1/bench2"
