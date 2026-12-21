"""sr_cnn_models.py -- registry + loaders for the x4 SR models used in the metric study (owner: SR-CNN agent).

Every entry of MODELS is an *official* pretrained x4 checkpoint (URL + SHA-256 recorded), loaded with
`torch.load(weights_only=True)` / safetensors and instantiated through `spandrel` (architecture auto-detection;
no network code of our own except EDSR, which spandrel 0.4.2 does not ship), or through `transformers` (Swin2SR).

All models run in fp32.  Input = float32 [1,3,h,w] in [0,1]; output = float32 [1,3,4h,4w] (NOT clamped, the caller
clamps/rounds when writing 8-bit PNGs).  Window-attention networks (SwinIR, HAT, Swin2SR) pad the input on the
right/bottom (reflect) to a multiple of their window size inside the network and crop the output back; this wrapper
only adds (a) padding up to the architecture's minimum input size and (b) optional overlap-discard tiling.

Do NOT edit srq_common.py; this module only imports it.
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import math
from pathlib import Path

import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import srq_common as C

WEIGHTS_DIR = C.WORK / "sr_cnn" / "weights"          # WEIGHTS_DIR/<model_id>/<file>

_DRIVE = "https://drive.usercontent.google.com/download?id={id}&export=download&confirm=t"
_GH_ESRGAN_PAGE = "https://github.com/xinntao/ESRGAN"

# ------------------------------------------------------------------------------------------------------------
# Registry.  `family`: interpolation | psnr (PSNR-oriented regression, pixel losses only) | gan (adversarial+perceptual)
# `url`        : where the file was fetched from (official location of the authors);
# `sha256`     : SHA-256 of the file we used (verified at load time unless --no-verify);
# `licence`    : licence of the *repository / model card that distributes the weights* (no separate weight licence
#                is stated by any of the authors), as reported by the GitHub / HF metadata at fetch time.
# ------------------------------------------------------------------------------------------------------------
MODELS: dict[str, dict] = {
    "bicubic": dict(
        family="interpolation", arch="bicubic interpolation (torch bicubic_up, a=-0.75, no antialias)", loader="bicubic",
        params_m=0.0, training_data="-", loss="-", url="-", sha256="-", licence="-", file=None),
    "rrdb_psnr": dict(
        family="psnr", arch="RRDBNet (23 RRDB, 64 ch, gc 32)", loader="spandrel", file="RRDB_PSNR_x4.pth", ckpt_key=None,
        training_data="DF2K (DIV2K+Flickr2K)", loss="L1 only (PSNR-oriented)",
        url=_DRIVE.format(id="1pJ_T-V1dpb1ewoEra1TGSWl5e6H7M4NN"),
        url_page=_GH_ESRGAN_PAGE + "  (README -> Google Drive folder 17VYV_SoZZesU6mbxz2dMAIccSSlqLecY)",
        sha256="f372b59f22929e1bc83fa58d78215c96f976de3b2eaeee736da1b348913da6cc", licence="Apache-2.0 (xinntao/ESRGAN)"),
    "esrgan": dict(
        family="gan", arch="RRDBNet (23 RRDB, 64 ch, gc 32)", loader="spandrel", file="RRDB_ESRGAN_x4.pth", ckpt_key=None,
        training_data="DF2K + OST", loss="L1 + VGG19 perceptual (pre-activation) + relativistic GAN",
        url=_DRIVE.format(id="1TPrz5QKd8DHHt1k8SRtm6tMiPjz_Qene"),
        url_page=_GH_ESRGAN_PAGE + "  (README -> Google Drive folder 17VYV_SoZZesU6mbxz2dMAIccSSlqLecY)",
        sha256="65fece06e1ccb48853242aa972bdf00ad07a7dd8938d2dcbdf4221b59f6372ce", licence="Apache-2.0 (xinntao/ESRGAN)"),
    "edsr": dict(
        family="psnr", arch="EDSR (32 res-blocks, 256 ch, res_scale 0.1)", loader="edsr", file="edsr_x4-4f62e9ef.pt", ckpt_key=None,
        training_data="DIV2K train (800)", loss="L1 only",
        url="https://cv.snu.ac.kr/research/EDSR/models/edsr_x4-4f62e9ef.pt",
        url_page="https://github.com/sanghyun-son/EDSR-PyTorch",
        sha256="4f62e9ef1a4ec6a7d3da4ed837116cec641e4e1566f98187151d813e83a0c1c8", licence="MIT (sanghyun-son/EDSR-PyTorch)"),
    "swinir_cls": dict(
        family="psnr", arch="SwinIR-M (6 RSTB x 6 STL, 180 ch, window 8)", loader="spandrel",
        file="001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth", ckpt_key="params",
        training_data="DF2K (DIV2K+Flickr2K), 64-px patches", loss="L1 only",
        url="https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/001_classicalSR_DF2K_s64w8_SwinIR-M_x4.pth",
        sha256="4e78e33f22c1aa8a773db0cf4a7381bae97c2362c717f155439ebc690cbd9215", licence="Apache-2.0 (JingyunLiang/SwinIR)"),
    "hat_l": dict(
        family="psnr", arch="HAT-L (12 RHAG x 6 HAB, 180 ch, window 16)", loader="spandrel",
        file="HAT-L_SRx4_ImageNet-pretrain.pth", ckpt_key="params_ema",
        training_data="ImageNet pre-training, then DF2K fine-tuning", loss="L1 only",
        url=_DRIVE.format(id="1uefIctjoNE3Tg6GTzelesTTshVogQdUf"),
        url_page="https://github.com/XPixelGroup/HAT  (README -> Google Drive folder 1HpmReFfoUqUbnAOQ7rvOeNU3uf_m69w0)",
        sha256="5992bd38522f2b8faf11ea4bd8ee08de92465bb66892166576999afc36d60043", licence="Apache-2.0 (XPixelGroup/HAT)"),
    "swin2sr_cls": dict(
        family="psnr", arch="Swin2SR classical x4 (6 RSTB x 6 layers, 180 ch, window 8)", loader="hf_swin2sr",
        file="model.safetensors", ckpt_key=None, hf_repo="caidas/swin2SR-classical-sr-x4-64",
        hf_revision="c69ef3e2d2ac5777ff4a9f2f5afcd86d20604b7e",
        training_data="DF2K (DIV2K+Flickr2K), 64-px patches", loss="L1 only",
        url="https://huggingface.co/caidas/swin2SR-classical-sr-x4-64/resolve/c69ef3e2d2ac5777ff4a9f2f5afcd86d20604b7e/model.safetensors",
        sha256="e4e0680f28b663d62a64a3e1884336d0bac5b215da7903c618f41f58f4cc0ff4", licence="Apache-2.0 (HF model card caidas/swin2SR-classical-sr-x4-64)"),
    "realesrgan": dict(
        family="gan", arch="RRDBNet (23 RRDB, 64 ch, gc 32) + U-Net D", loader="spandrel", file="RealESRGAN_x4plus.pth", ckpt_key="params_ema",
        training_data="DF2K + OST, high-order synthetic degradations", loss="L1 + VGG19 perceptual + GAN (U-Net D, init. from RealESRNet)",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/RealESRGAN_x4plus.pth",
        sha256="4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1", licence="BSD-3-Clause (xinntao/Real-ESRGAN)"),
    "swinir_gan": dict(
        family="gan", arch="SwinIR-M (nearest+conv upsampler, window 8)", loader="spandrel",
        file="003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth", ckpt_key="params_ema",
        training_data="DIV2K+Flickr2K+OST (DFO), BSRGAN degradation model", loss="L1 + perceptual + GAN",
        url="https://github.com/JingyunLiang/SwinIR/releases/download/v0.0/003_realSR_BSRGAN_DFO_s64w8_SwinIR-M_x4_GAN.pth",
        sha256="b9afb61e65e04eb7f8aba5095d070bbe9af28df76acd0c9405aeb33b814bcfc6", licence="Apache-2.0 (JingyunLiang/SwinIR)"),
    "bsrgan": dict(
        family="gan", arch="RRDBNet (23 RRDB, 64 ch, gc 32)", loader="spandrel", file="BSRGAN.pth", ckpt_key=None,
        training_data="DIV2K+Flickr2K+WED+FFHQ(first 2000), BSRGAN degradation model", loss="L1 + VGG perceptual + GAN",
        url="https://github.com/cszn/KAIR/releases/download/v1.0/BSRGAN.pth",
        url_page="https://github.com/cszn/BSRGAN",
        sha256="5d505a0766160921e0388d76e1ddf08cb114303990f9080432bf2b1c988b1c54", licence="Apache-2.0 (cszn/BSRGAN); KAIR release host is MIT"),
}

# Optional extras (not part of Protocol v1's model list): the PSNR-oriented siblings of the two "real-world" GANs, which
# isolate the effect of the loss under an identical degradation model.
EXTRAS: dict[str, dict] = {
    "bicubic_a05": dict(
        family="interpolation", arch="bicubic interpolation (MATLAB-like cubic kernel a=-0.5, float64 resize matrices)", loader="bicubic_a05",
        training_data="-", loss="-", url="-", sha256="-", licence="-", file=None),
    "realesrnet": dict(
        family="psnr", arch="RRDBNet (23 RRDB, 64 ch, gc 32)", loader="spandrel", file="RealESRNet_x4plus.pth", ckpt_key="params_ema",
        training_data="DF2K + OST, high-order synthetic degradations", loss="L1 only (init. from official ESRGAN)",
        url="https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.1/RealESRNet_x4plus.pth",
        sha256="a820b9bde89a874d7599d545567308ce6c128fc8754a53208eda016d40aa81df", licence="BSD-3-Clause (xinntao/Real-ESRGAN)"),
    "bsrnet": dict(
        family="psnr", arch="RRDBNet (23 RRDB, 64 ch, gc 32)", loader="spandrel", file="BSRNet.pth", ckpt_key=None,
        training_data="DIV2K+Flickr2K+WED+FFHQ(first 2000), BSRGAN degradation model", loss="L1 only",
        url="https://github.com/cszn/KAIR/releases/download/v1.0/BSRNet.pth",
        sha256="fa633d80ff4db5a546740ae8e3baebe925fc84d3c03e3e9002493acc5e88c3ec", licence="Apache-2.0 (cszn/BSRGAN); KAIR release host is MIT"),
}
ALL_MODELS = {**MODELS, **EXTRAS}


# ------------------------------------------------------------------------------------------------------------
# EDSR (Lim et al., CVPRW 2017) -- re-implementation of sanghyun-son/EDSR-PyTorch src/model/{edsr,common}.py so the
# official checkpoint loads with strict=True.  Operates on the 0..255 range with RGB mean shift, like the original.
# ------------------------------------------------------------------------------------------------------------
class _MeanShift(nn.Conv2d):
    def __init__(self, rgb_range, rgb_mean=(0.4488, 0.4371, 0.4040), rgb_std=(1.0, 1.0, 1.0), sign=-1):
        super().__init__(3, 3, kernel_size=1)
        std = torch.Tensor(rgb_std)
        self.weight.data = torch.eye(3).view(3, 3, 1, 1) / std.view(3, 1, 1, 1)
        self.bias.data = sign * rgb_range * torch.Tensor(rgb_mean) / std
        for p in self.parameters():
            p.requires_grad = False


class _ResBlock(nn.Module):
    def __init__(self, n_feats, kernel_size=3, res_scale=1.0):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, kernel_size, padding=kernel_size // 2), nn.ReLU(True),
            nn.Conv2d(n_feats, n_feats, kernel_size, padding=kernel_size // 2))
        self.res_scale = res_scale

    def forward(self, x):
        return self.body(x).mul(self.res_scale) + x


class EDSR(nn.Module):
    def __init__(self, n_resblocks=32, n_feats=256, scale=4, res_scale=0.1, rgb_range=255, n_colors=3):
        super().__init__()
        self.rgb_range = rgb_range
        self.sub_mean = _MeanShift(rgb_range)
        self.add_mean = _MeanShift(rgb_range, sign=1)
        self.head = nn.Sequential(nn.Conv2d(n_colors, n_feats, 3, padding=1))
        body = [_ResBlock(n_feats, 3, res_scale) for _ in range(n_resblocks)]
        body.append(nn.Conv2d(n_feats, n_feats, 3, padding=1))
        self.body = nn.Sequential(*body)
        up = []
        for _ in range(int(math.log2(scale))):
            up += [nn.Conv2d(n_feats, 4 * n_feats, 3, padding=1), nn.PixelShuffle(2)]
        self.tail = nn.Sequential(nn.Sequential(*up), nn.Conv2d(n_feats, n_colors, 3, padding=1))

    def forward(self, x01):                       # x01 in [0,1]
        x = self.sub_mean(x01 * self.rgb_range)
        x = self.head(x)
        res = self.body(x) + x
        x = self.add_mean(self.tail(res))
        return x / self.rgb_range


# ---- MATLAB-style separable cubic resize (a = -0.5): reference implementation, also the optional `bicubic_a05` baseline
def _cubic(x: torch.Tensor, a: float = -0.5) -> torch.Tensor:
    ax = x.abs()
    ax2, ax3 = ax ** 2, ax ** 3
    return torch.where(ax <= 1, (a + 2) * ax3 - (a + 3) * ax2 + 1,
                       torch.where(ax < 2, a * ax3 - 5 * a * ax2 + 8 * a * ax - 4 * a, torch.zeros_like(ax)))


def _resize_matrix(n_in: int, n_out: int, a: float = -0.5, antialias: bool = True) -> torch.Tensor:
    """(n_out x n_in) float64 matrix of MATLAB imresize (method 'bicubic', replicate borders)."""
    scale = n_out / n_in
    kscale = min(scale, 1.0) if antialias else 1.0
    width = 4.0 / kscale
    u = (torch.arange(n_out, dtype=torch.float64) + 0.5) / scale - 0.5          # centre in input coordinates
    left = torch.floor(u - width / 2)                                           # MATLAB: left = floor(u - kernel_width/2)
    p = int(np.ceil(width)) + 2                                                 # MATLAB: P = ceil(kernel_width) + 2
    idx = left[:, None] + torch.arange(p, dtype=torch.float64)[None, :]
    w = kscale * _cubic(kscale * (u[:, None] - idx), a)
    w = w / w.sum(1, keepdim=True)
    idx = idx.clamp(0, n_in - 1).long()
    R = torch.zeros(n_out, n_in, dtype=torch.float64)
    R.scatter_add_(1, idx, w)
    return R


def matlab_resize(x: torch.Tensor, scale_num: int, scale_den: int, a: float = -0.5) -> torch.Tensor:
    """x: [1,3,H,W] in [0,1]; resize by scale_num/scale_den (e.g. 1/4 or 4/1) with MATLAB-like bicubic, float64 out."""
    _, _, h, w = x.shape
    ho, wo = h * scale_num // scale_den, w * scale_num // scale_den
    Rh, Rw = _resize_matrix(h, ho, a), _resize_matrix(w, wo, a)
    xd = x.double()
    return torch.einsum("oh,bchw,pw->bcop", Rh.to(x.device), xd, Rw.to(x.device))


# ------------------------------------------------------------------------------------------------------------
# Wrapper
# ------------------------------------------------------------------------------------------------------------
class SRModel:
    """Callable x4 SR model: float32 [1,3,h,w] in [0,1] -> float32 [1,3,4h,4w] (unclamped)."""

    def __init__(self, model_id: str, fn, module: nn.Module | None, n_params: int, min_size: int = 1, scale: int = 4):
        self.id, self.fn, self.module, self.n_params, self.min_size, self.scale = model_id, fn, module, n_params, min_size, scale

    def _forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        ph, pw = max(0, self.min_size - h), max(0, self.min_size - w)
        if ph or pw:                              # tiny inputs: pad up to the architecture's minimum, crop back
            mode = "reflect" if (ph < h and pw < w) else "replicate"
            x = F.pad(x, (0, pw, 0, ph), mode=mode)
        y = self.fn(x)
        return y[..., : h * self.scale, : w * self.scale]

    @torch.inference_mode()
    def __call__(self, x: torch.Tensor, tile: int = 0, overlap: int = 24) -> torch.Tensor:
        h, w = x.shape[-2:]
        if tile and (h > tile or w > tile):
            return self._tiled(x, tile, overlap)
        return self._forward(x)

    def _tiled(self, x: torch.Tensor, tile: int, overlap: int) -> torch.Tensor:
        """Overlap-discard tiling: every output pixel comes from a tile that has >= `overlap` px of context
        around it (except at the true image border)."""
        s = self.scale
        _, c, h, w = x.shape
        out = torch.empty(1, c, h * s, w * s, dtype=x.dtype, device=x.device)
        step = max(1, tile - 2 * overlap)
        for y0 in range(0, h, step):
            y1 = min(y0 + step, h)
            iy0, iy1 = max(y0 - overlap, 0), min(y1 + overlap, h)
            for x0 in range(0, w, step):
                x1 = min(x0 + step, w)
                ix0, ix1 = max(x0 - overlap, 0), min(x1 + overlap, w)
                t = self._forward(x[..., iy0:iy1, ix0:ix1])
                out[..., y0 * s:y1 * s, x0 * s:x1 * s] = t[..., (y0 - iy0) * s:(y1 - iy0) * s, (x0 - ix0) * s:(x1 - ix0) * s]
        return out


def weight_path(model_id: str, weights_dir: str | Path | None = None) -> Path:
    spec = ALL_MODELS[model_id]
    return Path(weights_dir or WEIGHTS_DIR) / model_id / spec["file"]


def load_model(model_id: str, device: str | torch.device = "cuda", weights_dir=None, verify: bool = True) -> SRModel:
    """Instantiate `model_id` (see MODELS) on `device`, fp32, eval mode, no grads."""
    if model_id not in ALL_MODELS:
        raise KeyError(f"unknown model '{model_id}'; known: {sorted(ALL_MODELS)}")
    spec = ALL_MODELS[model_id]
    dev = torch.device(device)
    if spec["loader"] == "bicubic":
        return SRModel(model_id, lambda x: C.bicubic_up(x), None, 0)
    if spec["loader"] == "bicubic_a05":
        return SRModel(model_id, lambda x: matlab_resize(x, 4, 1).float().clamp(0, 1), None, 0)

    path = weight_path(model_id, weights_dir)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing -- run sr_cnn_fetch_weights.py first")
    if verify and spec.get("sha256"):
        got = C.sha256_file(path)
        if got != spec["sha256"]:
            raise RuntimeError(f"SHA-256 mismatch for {path}: {got} != {spec['sha256']}")

    if spec["loader"] == "spandrel":
        from spandrel import ModelLoader
        sd = torch.load(path, map_location="cpu", weights_only=True)
        if spec.get("ckpt_key"):
            sd = sd[spec["ckpt_key"]]
        desc = ModelLoader().load_from_state_dict(sd)
        assert desc.scale == 4, f"{model_id}: scale {desc.scale}"
        module = desc.model.to(dev).eval().requires_grad_(False)
        return SRModel(model_id, module, module, sum(p.numel() for p in module.parameters()),
                       min_size=int(desc.size_requirements.minimum))
    if spec["loader"] == "edsr":
        module = EDSR()
        sd = torch.load(path, map_location="cpu", weights_only=True)
        module.load_state_dict(sd, strict=True)
        module = module.to(dev).eval().requires_grad_(False)
        return SRModel(model_id, module, module, sum(p.numel() for p in module.parameters()))
    if spec["loader"] == "hf_swin2sr":
        import os
        for k in ("USE_TF", "USE_FLAX", "USE_TORCH"):
            os.environ.setdefault(k, "0" if k != "USE_TORCH" else "1")
        os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
        from transformers import Swin2SRForImageSuperResolution
        module = Swin2SRForImageSuperResolution.from_pretrained(path.parent, torch_dtype=torch.float32, local_files_only=True)
        module = module.to(dev).eval().requires_grad_(False)
        ws = int(module.config.window_size)

        def fn(x):
            # transformers' Swin2SR does not pad; replicate the original Swin2SR/SwinIR test code and HF's image
            # processor: symmetric (flip) padding on the bottom/right to the next multiple of the window size
            # (always at least one pixel, i.e. a full extra window when already divisible), crop back afterwards.
            h, w = x.shape[-2:]
            ph, pw = (h // ws + 1) * ws - h, (w // ws + 1) * ws - w
            while x.shape[-2] < h + ph:
                x = torch.cat([x, torch.flip(x, [2])], 2)
            x = x[:, :, : h + ph, :]
            while x.shape[-1] < w + pw:
                x = torch.cat([x, torch.flip(x, [3])], 3)
            x = x[:, :, :, : w + pw]
            y = module(pixel_values=x).reconstruction
            return y[..., : h * 4, : w * 4]

        return SRModel(model_id, fn, module, sum(p.numel() for p in module.parameters()))
    raise ValueError(spec["loader"])
