#!/usr/bin/env python
"""sr_diffusion_tables.py -- builds results/sr_diffusion_model_table.csv (same leading columns as the CNN
agent's sr_cnn_model_table.csv, plus the sampler settings) and prints the markdown tables used in
revision/docs/sr_diffusion_report.md.  Inputs: results/sr_diffusion_weights.json, sr_diffusion_summary.json,
sr_diffusion_timing.json (clean timing pass), sr_diffusion_sanity.csv.   Pure python/pandas (no GPU)."""
import sys, pathlib

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import csv
import json

import pandas as pd

from srq_common import RESULTS

W = json.load(open(RESULTS / "sr_diffusion_weights.json"))
S = json.load(open(RESULTS / "sr_diffusion_summary.json"))["models"]
TIM = json.load(open(RESULTS / "sr_diffusion_timing.json")) if (RESULTS / "sr_diffusion_timing.json").exists() else {}

# static description of each model (all numbers verified in the report: parameter counts from the weight files)
INFO = {
    "ldm_sr": dict(extra=0, family="diffusion (latent, LR-concat)", architecture="LDM-SR: UNet2DModel 113.6M + VQ-f4 55.3M, LR concatenated to the latent",
                   params_M=168.9, training_data="OpenImages (from the model id; the card gives no details)", training_loss="-",
                   steps=100, guidance="none", eta=1.0, noise_level="-", prompt="-", sampler="DDIM", dtype="fp32",
                   weights_url="https://huggingface.co/CompVis/ldm-super-resolution-4x-openimages @0b55ddf9", licence="Apache-2.0 (HF tag)"),
    "sd_x4": dict(extra=0, family="diffusion (latent, text-conditioned upscaler)", architecture="SD x4 upscaler: UNet 473.4M + VAE 55.3M + OpenCLIP-H text 340.4M",
                  params_M=869.1, training_data="10M LAION subset (>2048x2048), 512x512 crops, 1.25M steps (model card)", training_loss="v-prediction (scheduler config)",
                  steps=75, guidance="CFG 9.0", eta=0.0, noise_level=20, prompt="'a photo' (fixed; negative '')", sampler="DDIM (v-pred)", dtype="fp16",
                  weights_url="https://huggingface.co/stabilityai/stable-diffusion-x4-upscaler @572c9928", licence="CreativeML Open RAIL++-M (HF tag openrail++)"),
    "seesr": dict(extra=0, family="diffusion (latent, semantic prompt + ControlNet)", architecture="SeeSR: SD-2-base VAE/text enc. + SeeSR UNet 1126.8M + ControlNet 489.0M + RAM/DAPE 510.7M",
                  params_M=2550.6, training_data="LSDIR + FFHQ10k; DAPE: COCO (README)", training_loss="-",
                  steps=50, guidance="CFG 5.5 (neg. 'dotted, noise, blur, lowres, smooth'), ControlNet scale 1.0", eta="n/a (DDPM ancestral)", noise_level="start t=999 from LR latent",
                  prompt="RAM/DAPE tags + ', , clean, high-resolution, 8k' (automatic)", sampler="DDPM", dtype="fp16 autocast",
                  weights_url="https://huggingface.co/CSWRY/SeeSR @7bc487ab (+ SD-2-base mirror Manojb/stable-diffusion-2-base @64bf7b4f, RAM xinyu1205/recognize_anything_model @ebc52dc7)",
                  licence="Apache-2.0 (code+weights HF tag); SD-2-base: openrail++; RAM: MIT"),
    "osediff": dict(extra=0, family="diffusion (one-step, distilled)", architecture="OSEDiff: SD-2.1-base UNet 865.9M + VAE 83.7M + text 340.4M (LoRA r=4 on UNet and VAE encoder, 5.0M) + RAM/DAPE 510.7M",
                    params_M=1805.7, training_data="LSDIR (84,991) + first 10k FFHQ (README)", training_loss="L2 + 2*LPIPS-VGG + VSD (train_osediff.py defaults)",
                    steps=1, guidance="none", eta="n/a", noise_level="t=999 (single step)", prompt="RAM/DAPE tags + ',' (automatic)", sampler="one-step (DDPM x0 from t=999)",
                    dtype="fp16", weights_url="https://github.com/cswry/OSEDiff @cdd3b7b (preset/models/osediff.pkl; SD-2.1-base mirror Manojb/stable-diffusion-2-1-base @0094d483)",
                    licence="Apache-2.0 (code); SD-2.1-base: openrail++; RAM: MIT"),
    "resshift": dict(extra=0, family="diffusion (residual shifting, latent)", architecture="ResShift bicubic x4: UNetModelSwin 118.6M + VQ-f4 55.3M, 4 steps",
                     params_M=173.9, training_data="ImageNet + FFHQ256, Matlab-bicubic degradation (config bicx4_swinunet_lpips.yaml)", training_loss="MSE (x0) + LPIPS (config loss_coef [1,1])",
                     steps=4, guidance="none", eta="n/a (kappa 2.0)", noise_level="-", prompt="-", sampler="ResShift posterior sampling", dtype="fp16 autocast",
                     weights_url="https://github.com/zsyOAOA/ResShift/releases/tag/v2.0 (resshift_bicsrx4_s4.pth, autoencoder_vq_f4.pth)", licence="S-Lab License 1.0 (non-commercial)"),
}


def main():
    san = pd.read_csv(RESULTS / "sr_diffusion_sanity.csv")
    core = san.groupby("model")[["psnr_y", "lpips_alex", "lr_cons_psnr"]].mean()
    rows = []
    for m, d in INFO.items():
        wf = [w for w in W if m in w["models"].split(",")]
        sha = ";".join("%s=%s" % (w["component"].split(" (")[0].replace(" ", "_"), w["sha256"][:16]) for w in wf)
        size = sum(w["bytes"] for w in wf)
        sm = S.get(m, {})
        t_all = sm.get("sec_per_img", {}).get("all", {})
        tm = TIM.get(m, {})
        comp = sm.get("completion", {})
        comp_s = "; ".join("%s %d/%d (core %d/%d)" % (ds, c["done"], c["total"], c["core_done"], c["core_total"]) for ds, c in comp.items())
        r = dict(id=m, **d)
        r.update(sha256_prefixes=sha, file_bytes=size,
                 clean_median_s_128x128_LR=tm.get("median_s"), clean_n=tm.get("n"),
                 log_mean_s_all_under_load=t_all.get("mean"), completion=comp_s,
                 core_psnr_y=round(core.loc[m, "psnr_y"], 3) if m in core.index else None,
                 core_lpips_alex=round(core.loc[m, "lpips_alex"], 4) if m in core.index else None,
                 core_lr_cons_psnr=round(core.loc[m, "lr_cons_psnr"], 3) if m in core.index else None)
        rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS / "sr_diffusion_model_table.csv", index=False)
    print(df.drop(columns=["weights_url", "sha256_prefixes", "completion"]).T.to_string())


if __name__ == "__main__":
    main()
