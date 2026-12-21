#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""run_sr_diffusion.py -- x4 super-resolution with diffusion / generative models (Evaluation Protocol v1).

Dataset-agnostic runner: LR png folder in, exact 4x uint8 RGB png folder out, same file stems.

    # in the shared venv (ldm_sr, sd_x4):
    CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 $PY -I run_sr_diffusion.py --model ldm_sr --dataset set5 set14
    # seesr / osediff need the user's conda envs (pinned diffusers 0.21 / 0.25): the script re-executes itself with
    # the right interpreter, or call it explicitly:
    CUDA_VISIBLE_DEVICES=1 $PY_SEESR -I -B run_sr_diffusion.py --model seesr ...   # $PY_SEESR: interpreter of the SeeSR environment
    # explicit folders
    ... --model sd_x4 --lr-dir D/LR --out-dir O
    # core subset only (MANIFEST.csv `core` column) / second seed
    ... --model sd_x4 --dataset set5 --subset core
    ... --model sd_x4_s2 --dataset set5          (id suffix _sK = K-th independent seed, output dir sd_x4_s2)

--dataset ID maps to $SCR/data/ID/LR  ->  $SCR/sr/<model>/ID/ ; finished files are skipped (resumable), every file is
written atomically (tmp + rename); per-image seconds / seed / prompt-tags are appended to
$SCR/work/sr_diffusion/logs/<model>__<dataset>.jsonl.

Models (all settings fixed once, see MODELS below and revision/docs/sr_diffusion_report.md)
    ldm_sr   CompVis/ldm-super-resolution-4x-openimages   LDMSuperResolutionPipeline, 100 DDIM steps, eta=1 (model card)
    sd_x4    stabilityai/stable-diffusion-x4-upscaler     75 DDIM steps, CFG 9, noise_level 20, eta 0, fixed prompt
    seesr    SeeSR (CVPR 2024)                            official test_seesr.py flow, 50 steps, CFG 5.5, DAPE tags
    osediff  OSEDiff (NeurIPS 2024), one step             official test_osediff.py flow, DAPE tags
    resshift ResShift (NeurIPS 2023), bicubic x4 model    4 steps, VQ-f4 latent space, fp16 autocast
Per-image seed = zlib.crc32(stem) % 2**31 (variant sK: crc32(stem + '|sK')). Both the explicit torch.Generator and the
global RNGs (python / numpy / torch) are seeded before every image, so eta>0 samplers and VAE posterior samples are
reproducible too.

Output convention: sr/<model>/<dataset>/<stem>.png, exactly 4x the LR size (H*4, W*4), 8-bit RGB PNG.
LR images are never resized by the runner itself except where the *official* inference script of the method does so
(SeeSR / OSEDiff: LR with a side < 128 px is up-scaled before processing and the result is resized back; documented in
the report); LDM-SR / SD-x4 reflect-pad the LR at the bottom/right to the network's size multiple and crop the output.
"""
from __future__ import annotations

import sys

sys.dont_write_bytecode = True  # never write __pycache__ next to third-party code

import argparse
import csv
import json
import os
import random
import re
import socket
import time
import zlib
from pathlib import Path

import numpy as np
from PIL import Image

# ----------------------------------------------------------------------------------------------------------------------
# paths (same layout as srq_common.py; not imported so that the script also runs in the conda envs of SeeSR / OSEDiff)
# ----------------------------------------------------------------------------------------------------------------------
SCR = Path(os.environ.get("SRQ_SCR", str(Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1])) / "workdir")))
DATA = SCR / "data"
SRDIR = SCR / "sr"
WORK = SCR / "work" / "sr_diffusion"
LOGDIR = WORK / "logs"
EXT = WORK / "ext"  # local copies of the SeeSR / OSEDiff source trees (read-only originals untouched)
HFH = Path.home() / ".cache" / "huggingface" / "hub"
SCALE = 4
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _snap(repo_dir: str, rev: str) -> Path:
    p = HFH / repo_dir / "snapshots" / rev
    if not p.exists():  # fall back to whatever snapshot is there
        cand = sorted((HFH / repo_dir / "snapshots").glob("*"))
        if cand:
            p = cand[-1]
    return p


LDM_DIR = _snap("models--CompVis--ldm-super-resolution-4x-openimages", "0b55ddf931a8e3a1b426b3a50ddcf325ff84f668")
SDX4_DIR = WORK / "weights" / "sd_x4"  # stabilityai/stable-diffusion-x4-upscaler @572c9928, fp16 safetensors
SEESR_CODE = EXT / "SeeSR"
SEESR_W = _snap("models--CSWRY--SeeSR", "7bc487abbaeb6efb60565ec54755bbe149c57042")
SD2_BASE = _snap("models--Manojb--stable-diffusion-2-base", "64bf7b4f10eee35494b38d55c06c0c78cf8b44d0")
RAM_W = _snap("models--xinyu1205--recognize_anything_model", "ebc52dc741e86466202a5ab8ab22eae6e7d48bf1") / "ram_swin_large_14m.pth"
OSE_CODE = EXT / "OSEDiff"
SD21_BASE = _snap("models--Manojb--stable-diffusion-2-1-base", "0094d483a120f3f33dafbd187ea4aa60d10de75c")
RS_CODE = EXT / "ResShift"  # zsyOAOA/ResShift @ bb03b7d (models/, ldm/, utils/, configs/ only)
RS_W = WORK / "weights" / "resshift"  # GitHub release v2.0: resshift_bicsrx4_s4.pth, autoencoder_vq_f4.pth

ENV_PY = {
    "venv": os.environ.get("PY", sys.executable),
    "srx_seesr": os.environ.get("PY_SEESR", "python"),      # interpreter of the SeeSR environment (docs/sr_diffusion_report.md)
    "srx_osediff": os.environ.get("PY_OSEDIFF", "python"),  # interpreter of the OSEDiff environment (docs/sr_diffusion_report.md)
}

# ---- fixed sampler settings (decided once, before looking at any output) -----------------------------------------
LDM_STEPS, LDM_ETA = 100, 1.0  # model card: pipeline(img, num_inference_steps=100, eta=1)
SDX4_PROMPT = "a photo"  # one fixed, generic prompt for every image (no per-image prompting); negative prompt = ""
SDX4_STEPS, SDX4_GUIDANCE, SDX4_NOISE_LEVEL, SDX4_ETA = 75, 9.0, 20, 0.0  # diffusers pipeline defaults
SEESR_CFG = dict(num_inference_steps=50, guidance_scale=5.5, conditioning_scale=1.0, start_point="lr",
                 added_prompt="clean, high-resolution, 8k", negative_prompt="dotted, noise, blur, lowres, smooth",
                 prompt="", align_method="adain", process_size=512, upscale=4, mixed_precision="fp16",
                 vae_decoder_tiled_size=224, vae_encoder_tiled_size=1024, latent_tiled_size=96,
                 latent_tiled_overlap=4, start_steps=999, blending_alpha=1.0)  # = README command + argparse defaults
OSE_CFG = dict(prompt="", align_method="adain", process_size=512, upscale=4, mixed_precision="fp16",
               merge_and_unload_lora=False, vae_decoder_tiled_size=224, vae_encoder_tiled_size=1024,
               latent_tiled_size=96, latent_tiled_overlap=32)  # = official test_osediff.py defaults
RAM_MEAN, RAM_STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

MODELS = {
    "ldm_sr": dict(env="venv", need_gib=8, family="latent diffusion (LR-concat conditioned, VQ-f4)"),
    "sd_x4": dict(env="venv", need_gib=12, family="latent diffusion, text-conditioned x4 upscaler (SD 2 based)"),
    "seesr": dict(env="srx_seesr", need_gib=20, family="semantics-aware SD-2 + ControlNet (multi-step)"),
    "osediff": dict(env="srx_osediff", need_gib=16, family="one-step SD-2.1 + LoRA (distilled via VSD)"),
    "resshift": dict(env="venv", need_gib=6, family="residual-shifting diffusion in VQ-f4 latent space (4 steps)"),
}


# ----------------------------------------------------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------------------------------------------------
def split_model_id(mid: str):
    """'sd_x4_s2' -> ('sd_x4', 's2'); 'sd_x4' -> ('sd_x4', '')."""
    m = re.match(r"^(.*)_(s\d+)$", mid)
    if m and m.group(1) in MODELS:
        return m.group(1), m.group(2)
    return mid, ""


def seed_for(stem: str, variant: str = "") -> int:
    key = stem if not variant else "%s|%s" % (stem, variant)
    return zlib.crc32(key.encode("utf-8")) % (2 ** 31)


def pad_reflect_br(a: np.ndarray, mult: int) -> np.ndarray:
    """Reflect-pad (bottom/right only) HxWx3 so that H and W are multiples of `mult`."""
    h, w = a.shape[:2]
    ph, pw = (-h) % mult, (-w) % mult
    if ph == 0 and pw == 0:
        return a
    return np.pad(a, ((0, ph), (0, pw), (0, 0)), mode="reflect")


def to_u8(x: np.ndarray) -> np.ndarray:
    """float array in [0,1] (HxWx3) -> uint8 (clamp + round, as numpy_to_pil)."""
    return np.clip(np.rint(np.asarray(x, dtype=np.float32) * 255.0), 0, 255).astype(np.uint8)


def read_rgb(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"), dtype=np.uint8)


def save_png(arr: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + ".tmp.png")
    Image.fromarray(arr, mode="RGB").save(tmp, format="PNG", compress_level=3)
    os.replace(tmp, path)


def is_done(out: Path, lr_hw) -> bool:
    if not out.exists():
        return False
    try:
        with Image.open(out) as im:
            return im.size == (lr_hw[1] * SCALE, lr_hw[0] * SCALE) and im.mode == "RGB"
    except Exception:
        return False


def load_core_ids(dataset: str):
    mf = DATA / "MANIFEST.csv"
    if not mf.exists():
        return None
    ids = []
    with open(mf, newline="") as f:
        for r in csv.DictReader(f):
            if r.get("dataset") == dataset and str(r.get("core", "0")).strip() in ("1", "True", "true"):
                ids.append(r["id"])
    return set(ids) if ids else None


def seed_everything(seed: int):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # CPU + all CUDA generators (VAE posterior samples, DDIM eta noise ...)


def ensure_env(model: str):
    """Re-execute with the interpreter that has the right package versions (idempotent)."""
    env = MODELS[model]["env"]
    want = ENV_PY[env]
    root = os.path.realpath(str(Path(want).parent.parent))
    if os.path.realpath(sys.prefix) == root or os.environ.get("SRD_REEXEC") == "1":
        return
    os.environ["SRD_REEXEC"] = "1"
    sys.stdout.flush()
    os.execv(want, [want, "-I", "-B", os.path.abspath(__file__)] + sys.argv[1:])


# ----------------------------------------------------------------------------------------------------------------------
# models.  Each: load(), run(lr_uint8 HxWx3, seed) -> (sr_uint8 4Hx4Wx3, info dict), settings() -> dict
# ----------------------------------------------------------------------------------------------------------------------
class Model:
    def __init__(self, args):
        self.args = args

    def load(self):
        raise NotImplementedError

    def run(self, lr, seed):
        raise NotImplementedError

    def settings(self):
        return {}


class LDMSR(Model):
    pad_mult = 32  # the diffusers pipeline floors the LR to a multiple of 32 (we pad instead -> exact 4x)

    def load(self):
        import torch
        from diffusers import LDMSuperResolutionPipeline
        self.torch = torch
        dt = torch.float16 if self.args.fp16 else torch.float32
        self.pipe = LDMSuperResolutionPipeline.from_pretrained(str(LDM_DIR), torch_dtype=dt).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)
        self.dt = dt

    def run(self, lr, seed):
        torch = self.torch
        h, w = lr.shape[:2]
        pad = pad_reflect_br(lr, self.pad_mult)
        x = torch.from_numpy(np.ascontiguousarray(pad)).permute(2, 0, 1)[None].float().div(255.0).mul(2.0).sub(1.0)
        seed_everything(seed)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        with torch.no_grad():
            out = self.pipe(x, num_inference_steps=LDM_STEPS, eta=LDM_ETA, generator=gen, output_type="np").images[0]
        arr = to_u8(out)[: h * SCALE, : w * SCALE]
        return arr, {"pad_to": list(pad.shape[:2])}

    def settings(self):
        return dict(pipeline="diffusers LDMSuperResolutionPipeline", steps=LDM_STEPS, eta=LDM_ETA, scheduler="DDIM",
                    guidance="none (unconditional on text; conditioned on the LR image by channel concat)",
                    dtype="fp16" if self.args.fp16 else "fp32", pad_multiple=self.pad_mult,
                    weights=str(LDM_DIR))


class SDX4(Model):
    pad_mult = 8

    def load(self):
        import torch
        from diffusers import StableDiffusionUpscalePipeline
        self.torch = torch
        self.pipe = StableDiffusionUpscalePipeline.from_pretrained(
            str(SDX4_DIR), torch_dtype=torch.float16, variant="fp16",
            safety_checker=None, feature_extractor=None, watermarker=None).to("cuda")
        self.pipe.set_progress_bar_config(disable=True)

    def run(self, lr, seed):
        torch = self.torch
        h, w = lr.shape[:2]
        pad = pad_reflect_br(lr, self.pad_mult)
        seed_everything(seed)
        gen = torch.Generator(device="cuda").manual_seed(seed)
        with torch.no_grad():
            out = self.pipe(prompt=SDX4_PROMPT, image=Image.fromarray(pad), num_inference_steps=SDX4_STEPS,
                            guidance_scale=SDX4_GUIDANCE, noise_level=SDX4_NOISE_LEVEL, eta=SDX4_ETA, generator=gen,
                            output_type="np").images[0]
        arr = to_u8(out)[: h * SCALE, : w * SCALE]
        return arr, {"prompt": SDX4_PROMPT, "pad_to": list(pad.shape[:2])}

    def settings(self):
        return dict(pipeline="diffusers StableDiffusionUpscalePipeline", prompt=SDX4_PROMPT, negative_prompt="",
                    steps=SDX4_STEPS, guidance_scale=SDX4_GUIDANCE, noise_level=SDX4_NOISE_LEVEL, eta=SDX4_ETA,
                    scheduler="DDIM (v-prediction)", low_res_scheduler="DDPM", dtype="fp16 (VAE decode upcast to fp32)",
                    safety_checker=None, watermarker=None, pad_multiple=self.pad_mult, weights=str(SDX4_DIR))


class _SDRealWorld(Model):
    """Common pieces of the two SD-2 based real-world SR methods (official pre/post-processing)."""

    def _prepare(self, lr_pil, process_size, upscale, down_resample):
        """Official flow of test_seesr.py / test_osediff.py: LR side < process_size/upscale -> enlarge first; bicubic
        x4; (W4, H4) -> multiple of 8 by resize.  Returns (processed 'LQ' image, meta)."""
        ow, oh = lr_pil.size
        pre = False
        im = lr_pil
        if ow < process_size // upscale or oh < process_size // upscale:
            s = (process_size // upscale) / min(ow, oh)
            im = im.resize((int(s * ow), int(s * oh)))  # PIL default filter (BICUBIC)
            pre = True
        im = im.resize((im.size[0] * upscale, im.size[1] * upscale))  # PIL default filter (BICUBIC)
        im = im.resize((im.size[0] // 8 * 8, im.size[1] // 8 * 8), down_resample)
        return im, {"pre_resized": pre, "proc_wh": list(im.size)}


class SeeSR(_SDRealWorld):
    def load(self):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.chdir(SEESR_CODE)
        sys.path.insert(1, str(SEESR_CODE))
        import torch
        _orig = torch.load

        def _safe_load(*a, **k):  # untrusted-weights rule: tensors/primitives only
            k.setdefault("weights_only", True)
            return _orig(*a, **k)

        torch.load = _safe_load
        from accelerate import Accelerator
        from torchvision import transforms
        import test_seesr as T
        from ram.models.ram_lora import ram
        from ram import inference_ram
        from utils.wavelet_color_fix import adain_color_fix, wavelet_color_fix
        self.torch, self.T, self.inference_ram = torch, T, inference_ram
        self.adain, self.wavelet = adain_color_fix, wavelet_color_fix
        c = argparse.Namespace(**SEESR_CFG)
        c.pretrained_model_path, c.seesr_model_path = str(SD2_BASE), str(SEESR_W / "seesr")
        c.ram_ft_path, c.ram_path = str(SEESR_W / "DAPE.pth"), str(RAM_W)
        self.cfg = c
        acc = Accelerator(mixed_precision=c.mixed_precision)
        self.device = acc.device
        self.pipe = T.load_seesr_pipeline(c, acc, True)  # xformers attention as in the official script
        self.pipe.set_progress_bar_config(disable=True)
        self.dape = ram(pretrained=c.ram_path, pretrained_condition=c.ram_ft_path, image_size=384, vit="swin_l")
        self.dape.eval().to(self.device)
        # DAPE LoRA weights must really be inside the model (ram() loads them with strict=False)
        sd = torch.load(c.ram_ft_path, map_location="cpu")
        msd = self.dape.state_dict()
        bad = [k for k in sd if k not in msd or not torch.equal(msd[k].cpu(), sd[k].to(msd[k].dtype))]
        if bad:
            raise SystemExit("DAPE weights not loaded: %s" % bad[:5])
        # antialias=False = tensor Resize of torchvision<0.17 (the pinned torch 2.0.1 stack of the authors)
        self.ram_tf = transforms.Compose([transforms.Resize((384, 384), antialias=False),
                                          transforms.Normalize(mean=RAM_MEAN, std=RAM_STD)])
        self.to_tensor = transforms.ToTensor()
        self.generator = torch.Generator(device=self.device)

    def run(self, lr, seed):
        torch, c, T = self.torch, self.cfg, self.T
        lr_pil = Image.fromarray(lr)
        ow, oh = lr_pil.size
        with torch.no_grad():
            lq = self.ram_tf(self.to_tensor(lr_pil).unsqueeze(0).to(self.device))
            tags = self.inference_ram(lq, self.dape)[0]
            ram_hs = self.dape.generate_image_embeds(lq)
        prompt = "%s, %s," % (tags, c.prompt) + c.added_prompt
        im, meta = self._prepare(lr_pil, c.process_size, c.upscale, Image.BICUBIC)
        width, height = im.size
        seed_everything(seed)
        self.generator.manual_seed(seed)
        with torch.no_grad(), torch.autocast("cuda"):
            out = self.pipe(prompt, im, num_inference_steps=c.num_inference_steps, generator=self.generator,
                            height=height, width=width, guidance_scale=c.guidance_scale,
                            negative_prompt=c.negative_prompt, conditioning_scale=c.conditioning_scale,
                            start_point=c.start_point, ram_encoder_hidden_states=ram_hs,
                            latent_tiled_size=c.latent_tiled_size, latent_tiled_overlap=c.latent_tiled_overlap,
                            args=c).images[0]
        out = self.adain(out, im) if c.align_method == "adain" else (self.wavelet(out, im) if c.align_method == "wavelet" else out)
        out = out.resize((ow * c.upscale, oh * c.upscale))  # PIL default (BICUBIC), as test_seesr.py
        meta.update({"tags": tags, "prompt": prompt})
        return np.asarray(out.convert("RGB"), dtype=np.uint8), meta

    def settings(self):
        d = dict(SEESR_CFG)
        d.update(method="SeeSR (cswry/SeeSR)", code=str(SEESR_CODE), sd2_base=str(SD2_BASE), seesr_weights=str(SEESR_W),
                 ram=str(RAM_W), dtype="fp16 autocast + xformers", dape_resize="Resize((384,384), antialias=False)",
                 lr_small_side_rule="LR side < 128 -> enlarge by 128/min(side) first (official), output resized back (bicubic)")
        return d


class OSEDiff(_SDRealWorld):
    def load(self):
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        os.environ.setdefault("TQDM_DISABLE", "1")  # the tiled VAE prints a progress bar per stage
        os.chdir(OSE_CODE)
        sys.path.insert(1, str(OSE_CODE))
        import torch
        _orig = torch.load

        def _safe_load(*a, **k):
            k.setdefault("weights_only", True)
            return _orig(*a, **k)

        torch.load = _safe_load
        from torchvision import transforms
        from osediff import OSEDiff_test
        from my_utils.wavelet_color_fix import adain_color_fix, wavelet_color_fix
        from ram.models.ram_lora import ram
        from ram import inference_ram
        self.torch, self.inference_ram = torch, inference_ram
        self.adain, self.wavelet = adain_color_fix, wavelet_color_fix
        c = argparse.Namespace(**OSE_CFG)
        c.pretrained_model_name_or_path = str(SD21_BASE)
        c.osediff_path = str(OSE_CODE / "preset" / "models" / "osediff.pkl")
        c.ram_path = str(RAM_W)
        c.ram_ft_path = str(OSE_CODE / "preset" / "models" / "DAPE.pth")
        c.seed, c.save_prompts = 42, False
        self.cfg = c
        self.model = OSEDiff_test(c)
        self.wdt = torch.float16 if c.mixed_precision == "fp16" else torch.float32
        self.dape = ram(pretrained=c.ram_path, pretrained_condition=c.ram_ft_path, image_size=384, vit="swin_l")
        sd = torch.load(c.ram_ft_path, map_location="cpu")
        msd = self.dape.state_dict()
        bad = [k for k in sd if k not in msd or not torch.equal(msd[k].cpu(), sd[k].to(msd[k].dtype))]
        if bad:
            raise SystemExit("DAPE weights not loaded: %s" % bad[:5])
        self.dape.eval().to("cuda").to(dtype=self.wdt)
        self.ram_tf = transforms.Compose([transforms.Resize((384, 384), antialias=False),
                                          transforms.Normalize(mean=RAM_MEAN, std=RAM_STD)])
        self.to_tensor = transforms.ToTensor()
        self.to_pil = transforms.ToPILImage()

    def run(self, lr, seed):
        torch, c = self.torch, self.cfg
        lr_pil = Image.fromarray(lr)
        ow, oh = lr_pil.size
        im, meta = self._prepare(lr_pil, c.process_size, c.upscale, Image.LANCZOS)  # official: LANCZOS to mult. of 8
        with torch.no_grad():
            lq = self.to_tensor(im).unsqueeze(0).to("cuda")  # DAPE sees the processed (bicubic x4) image, as official
            tags = self.inference_ram(self.ram_tf(lq).to(dtype=self.wdt), self.dape)[0]
            prompt = "%s, %s," % (tags, c.prompt)
            seed_everything(seed)
            out = self.model(lq * 2 - 1, prompt=prompt)
            out_pil = self.to_pil(out[0].cpu() * 0.5 + 0.5)
        out_pil = self.adain(target=out_pil, source=im) if c.align_method == "adain" else (
            self.wavelet(target=out_pil, source=im) if c.align_method == "wavelet" else out_pil)
        # official script has `output_pil.resize(...)` without assignment (small-image branch); intended behaviour:
        out_pil = out_pil.resize((ow * c.upscale, oh * c.upscale))
        meta.update({"tags": tags, "prompt": prompt})
        return np.asarray(out_pil.convert("RGB"), dtype=np.uint8), meta

    def settings(self):
        d = dict(OSE_CFG)
        d.update(method="OSEDiff (cswry/OSEDiff), one step (t=999)", code=str(OSE_CODE), sd21_base=str(SD21_BASE),
                 osediff_pkl=str(OSE_CODE / "preset" / "models" / "osediff.pkl"), ram=str(RAM_W),
                 dtype="fp16", dape_resize="Resize((384,384), antialias=False)",
                 lr_small_side_rule="LR side < 128 -> enlarge by 128/min(side) first (official), output resized back (bicubic)")
        return d


class ResShift(Model):
    """ResShift (Yue et al., NeurIPS 2023 / TPAMI journal version), bicubic-x4 model `resshift_bicsrx4_s4` (4 steps).
    Re-statement of sampler.ResShiftSampler.sample_func (the module itself imports loguru/datapipe at import time):
    LR in [-1,1], reflect-pad to a multiple of lq_size=64, p_sample_loop with the LR as condition (fp16 autocast as
    in inference_resshift.py), crop, clamp.  LR larger than chop_size=512 would go through the official
    ImageSpliterTh (stride 448)."""
    pad_mult = 64
    chop, chop_stride = 512, 448

    def load(self):
        import types
        for name in ("loguru", "loralib"):  # imported at module level by the repo, never called on this path
            if name not in sys.modules:
                m = types.ModuleType(name)

                def _ga(attr, _n=name):
                    if attr.startswith("__"):
                        raise AttributeError(attr)

                    def _missing(*a, **k):
                        raise RuntimeError("%s stub called: %s" % (_n, attr))
                    return _missing

                m.__getattr__ = _ga
                sys.modules[name] = m
        sys.path.insert(0, str(RS_CODE))
        import torch
        from omegaconf import OmegaConf
        from utils import util_common, util_net
        self.torch = torch
        cfg = OmegaConf.load(str(RS_CODE / "configs" / "bicx4_swinunet_lpips.yaml"))
        cfg.diffusion.params.sf = SCALE
        self.steps = int(cfg.diffusion.params.steps)
        self.diffusion = util_common.instantiate_from_config(cfg.diffusion)
        model = util_common.instantiate_from_config(cfg.model).cuda()
        ck = torch.load(str(RS_W / "resshift_bicsrx4_s4.pth"), map_location="cuda", weights_only=True)
        util_net.reload_model(model, ck["state_dict"] if "state_dict" in ck else ck)
        for p in model.parameters():
            p.requires_grad = False
        self.model = model.eval()
        ae = util_common.get_obj_from_str(cfg.autoencoder.target)(**cfg.autoencoder.get("params", dict))
        st = torch.load(str(RS_W / "autoencoder_vq_f4.pth"), map_location="cuda", weights_only=True)
        util_net.reload_model(ae, st["state_dict"] if "state_dict" in st else st)
        self.ae = ae.cuda().eval()
        self.n_params = (sum(p.numel() for p in model.parameters()), sum(p.numel() for p in ae.parameters()))

    def _sample(self, y0, ori_hw):
        """y0: 1x3xhxw in [-1,1], already padded to a multiple of 64."""
        res = self.diffusion.p_sample_loop(y=y0, model=self.model, first_stage_model=self.ae, noise=None,
                                           noise_repeat=False, clip_denoised=False, denoised_fn=None,
                                           model_kwargs={"lq": y0}, progress=False)
        return res.clamp_(-1.0, 1.0)

    def run(self, lr, seed):
        torch = self.torch
        h, w = lr.shape[:2]
        seed_everything(seed)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
            if max(h, w) > self.chop:  # official tiled path for large LR
                from utils.util_image import ImageSpliterTh
                x = torch.from_numpy(np.ascontiguousarray(lr)).permute(2, 0, 1)[None].float().div(255.0).mul(2.0).sub(1.0).cuda()
                sp = ImageSpliterTh(x, self.chop, stride=self.chop_stride, sf=SCALE, extra_bs=1)
                for pch, idx in sp:
                    ph, pw = pch.shape[2:]
                    pp = torch.from_numpy(pad_reflect_br(pch[0].permute(1, 2, 0).float().cpu().numpy(), self.pad_mult).copy())
                    pp = pp.permute(2, 0, 1)[None].cuda()
                    sp.update(self._sample(pp, (ph, pw))[:, :, : ph * SCALE, : pw * SCALE], idx)
                y = sp.gather()
                pad_to = None
            else:
                pad = pad_reflect_br(lr, self.pad_mult)
                x = torch.from_numpy(np.ascontiguousarray(pad)).permute(2, 0, 1)[None].float().div(255.0).mul(2.0).sub(1.0).cuda()
                y = self._sample(x, (h, w))
                pad_to = list(pad.shape[:2])
        arr = to_u8(((y.float() * 0.5 + 0.5)[0].clamp(0, 1)).permute(1, 2, 0).cpu().numpy())[: h * SCALE, : w * SCALE]
        return arr, {"pad_to": pad_to}

    def settings(self):
        return dict(method="ResShift bicubic x4 (zsyOAOA/ResShift, config bicx4_swinunet_lpips.yaml)", steps=self.steps,
                    schedule="exponential power 0.3, kappa 2.0, etas_end 0.99, predict xstart, latent (VQ-f4)",
                    guidance="none", dtype="fp16 autocast", pad_multiple=self.pad_mult, chop_size=self.chop,
                    n_params_unet_and_vqae=list(self.n_params), code=str(RS_CODE), weights=str(RS_W))


CLASSES = {"ldm_sr": LDMSR, "sd_x4": SDX4, "seesr": SeeSR, "osediff": OSEDiff, "resshift": ResShift}


# ----------------------------------------------------------------------------------------------------------------------
# main
# ----------------------------------------------------------------------------------------------------------------------
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True,
                    help="ldm_sr | sd_x4 | seesr | osediff | resshift ; suffix _s2, _s3 .. = independent seed (e.g. sd_x4_s2)")
    ap.add_argument("--dataset", nargs="+", default=None,
                    help="dataset id(s): LR from $SCR/data/<id>/LR, output to $SCR/sr/<model>/<id>/")
    ap.add_argument("--lr-dir", default=None)
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--subset", choices=["all", "core"], default="all",
                    help="core = MANIFEST.csv core==1 ids of the dataset (Protocol v1)")
    ap.add_argument("--stems", nargs="*", default=None, help="only these image ids")
    ap.add_argument("--limit", type=int, default=0, help="only the first N (sorted) images of each dataset")
    ap.add_argument("--shard", default="0/1", help="k/n: process every n-th image starting at k")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--fp16", action="store_true", help="ldm_sr only: fp16 weights/activations (default fp32)")
    ap.add_argument("--max-minutes", type=float, default=0.0, help="stop (cleanly) after this much wall-clock time")
    ap.add_argument("--min-free-gib", type=float, default=0.0, help="override the free-VRAM precondition")
    ap.add_argument("--threads", type=int, default=8)
    return ap.parse_args()


def main():
    args = parse_args()
    base, variant = split_model_id(args.model)
    if base not in MODELS:
        raise SystemExit("unknown model %r (known: %s)" % (args.model, ", ".join(MODELS)))
    if bool(args.dataset) == bool(args.lr_dir):
        raise SystemExit("give either --dataset ID [ID ...] or --lr-dir D --out-dir O")
    if args.lr_dir and not args.out_dir:
        raise SystemExit("--lr-dir needs --out-dir")
    ensure_env(base)

    import torch
    torch.set_num_threads(max(1, args.threads))
    if not torch.cuda.is_available():
        raise SystemExit("CUDA not available (CUDA_VISIBLE_DEVICES=%s)" % os.environ.get("CUDA_VISIBLE_DEVICES"))
    free, total = torch.cuda.mem_get_info()
    need = args.min_free_gib or MODELS[base]["need_gib"]
    print("[sr_diffusion] %s | torch %s | %s | free %.1f / %.1f GiB (need >= %.0f) | python %s" % (
        args.model, torch.__version__, torch.cuda.get_device_name(0), free / 2 ** 30, total / 2 ** 30, need,
        sys.version.split()[0]), flush=True)
    if free / 2 ** 30 < need:
        raise SystemExit("not enough free VRAM on the assigned GPU (%.1f GiB < %.0f)" % (free / 2 ** 30, need))

    # work list ---------------------------------------------------------------------------------------------------
    jobs = []  # (dataset_label, lr_dir, out_dir)
    if args.dataset:
        for ds in args.dataset:
            jobs.append((ds, DATA / ds / "LR", SRDIR / args.model / ds))
    else:
        lr_dir = Path(args.lr_dir)
        jobs.append((lr_dir.parent.name, lr_dir, Path(args.out_dir)))
    k, n = (int(v) for v in args.shard.split("/"))

    t_load = time.time()
    model = CLASSES[base](args)
    model.load()
    t_load = time.time() - t_load
    print("[sr_diffusion] model loaded in %.1f s; GPU alloc %.2f GiB" % (t_load, torch.cuda.memory_allocated() / 2 ** 30),
          flush=True)

    LOGDIR.mkdir(parents=True, exist_ok=True)
    settings = dict(model_id=args.model, base=base, seed_variant=variant or "s1",
                    seed_rule="zlib.crc32(stem%s) %% 2**31" % ("" if not variant else " + '|%s'" % variant),
                    settings=model.settings(), host=socket.gethostname(), python=sys.version.split()[0],
                    torch=torch.__version__, cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                    gpu=torch.cuda.get_device_name(0), model_load_s=round(t_load, 1), started=time.strftime("%F %T"))
    for pkg in ("diffusers", "transformers", "accelerate", "xformers", "peft", "numpy", "PIL"):
        try:
            settings["ver_" + pkg] = __import__(pkg).__version__
        except Exception:
            pass
    (LOGDIR / ("%s_settings.json" % args.model)).write_text(json.dumps(settings, indent=1))

    t_start = time.time()
    n_done = n_skip = n_fail = 0
    stop = False
    for ds, lr_dir, out_dir in jobs:
        if not lr_dir.exists():
            print("[sr_diffusion] missing LR dir %s -- skipped" % lr_dir, flush=True)
            continue
        files = sorted(p for p in lr_dir.iterdir() if p.suffix.lower() in IMG_EXT)
        if args.subset == "core":
            core = load_core_ids(ds)
            if core is not None:
                files = [p for p in files if p.stem in core]
        if args.stems:
            files = [p for p in files if p.stem in set(args.stems)]
        if args.limit:
            files = files[: args.limit]
        files = files[k::n]
        official = str(out_dir.resolve()).startswith(str(SRDIR.resolve()))  # ad-hoc / test runs get their own log
        logf = LOGDIR / ("%s__%s%s.jsonl" % (args.model, ds, "" if official else "__adhoc"))
        secs = []
        print("[sr_diffusion] %s: %d images -> %s" % (ds, len(files), out_dir), flush=True)
        for i, p in enumerate(files):
            if args.max_minutes and (time.time() - t_start) / 60.0 > args.max_minutes:
                print("[sr_diffusion] --max-minutes reached; stopping", flush=True)
                stop = True
                break
            lr = read_rgb(p)
            out = out_dir / (p.stem + ".png")
            if not args.overwrite and is_done(out, lr.shape[:2]):
                n_skip += 1
                continue
            seed = seed_for(p.stem, variant)
            try:
                torch.cuda.synchronize()
                t0 = time.time()
                sr, info = model.run(lr, seed)
                torch.cuda.synchronize()
                dt = time.time() - t0
            except torch.cuda.OutOfMemoryError as e:  # log and go on (the file simply stays missing)
                n_fail += 1
                print("[sr_diffusion] OOM on %s/%s: %s" % (ds, p.stem, str(e)[:120]), flush=True)
                torch.cuda.empty_cache()
                continue
            assert sr.dtype == np.uint8 and sr.shape == (lr.shape[0] * SCALE, lr.shape[1] * SCALE, 3), (sr.shape, lr.shape)
            save_png(sr, out)
            n_done += 1
            secs.append(dt)
            rec = dict(model=args.model, dataset=ds, id=p.stem, seed=seed, out=str(out), lr_hw=list(lr.shape[:2]),
                       out_hw=list(sr.shape[:2]), sec=round(dt, 3), peak_gib=round(torch.cuda.max_memory_allocated() / 2 ** 30, 2),
                       time=time.strftime("%F %T"))
            rec.update(info)
            with open(logf, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            print("[sr_diffusion] %s %d/%d %s  %.2fs  seed %d" % (ds, i + 1, len(files), p.stem, dt, seed), flush=True)
        if secs:
            print("[sr_diffusion] %s: mean %.2f s/img (median %.2f) over %d new images" % (
                ds, float(np.mean(secs)), float(np.median(secs)), len(secs)), flush=True)
        if stop:
            break
    print("[sr_diffusion] done: %d new, %d skipped, %d failed in %.1f s" % (n_done, n_skip, n_fail, time.time() - t_start),
          flush=True)


if __name__ == "__main__":
    main()
