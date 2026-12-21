"""vlm_iqa.py -- instruction-following large-multimodal-model (LMM) quality scorers / judges for the SR-quality study.

Everything here is *evaluation only* (the LMMs are never used to produce SR images).

Models
------
QAlignScorer      Q-Align "one-align" (mPLUG-Owl2: ViT-L/14@448 + visual abstractor + LLaMA-2-7B with modality-adaptive
                  k/v/norm "multiway" layers).  Score in [1, 5], higher = better quality.
                  Runs in the shared venv (transformers 4.56) because the mPLUG-Owl2 architecture is re-implemented
                  below in ~250 lines of plain PyTorch (the official remote code is written for transformers 4.36 and
                  monkey-patches transformers' Llama internals, which breaks on >= 4.40).  Weights are read from the
                  local HF cache (`q-future/one-align`, .bin shards, torch.load(weights_only=True)).
                  Validated numerically against the unmodified official code (see vlm_iqa_oracle.py and
                  docs/vlm_iqa_report.md).
QReAlignScorer    Q-ReAlign-Pro-9B (Qwen3.5-VL based Q-Align successor).  Needs transformers >= 5.2 -> run with the
                  `revision/.venv_vlm` interpreter (see docs/vlm_iqa_report.md).  Score in [0, 1] (weights
                  1, .75, .5, .25, 0 on excellent/good/fair/poor/bad).
PairJudge         Zero-shot instruction-following *reference-conditioned* semantic-consistency judge (Qwen3.5-9B, bf16,
                  transformers >= 5.2 -> `.venv_vlm`): shown a reference (HR/GT) and a candidate (SR) image, asked "Do these two
                  images contain exactly the same text and objects? Answer Yes or No." (prompt "v3"; thinking disabled; both
                  images bicubically upscaled to a short side >= 512 px); returns p_same = P(Yes) / (P(Yes) + P(No)).
                  Validated on a synthetic dev/test probe and on the project's MSE-matched one-glyph-edit text probe
                  (AUROC 0.992); a relative signal, not a calibrated probability (see docs/vlm_iqa_report.md).
                  Env switch VLM_IQA_DISABLE_FLA=1 forces the pure-torch Gated-DeltaNet kernels (default: fla Triton if installed).

Q-Align protocol (identical to the official `QAlignScorer` / HF model card)
---------------------------------------------------------------------------
  prompt  = "USER: How would you rate the quality of this image?\\n<|image|>\\nASSISTANT: The quality of the image is"
  image   = pad to a square with the CLIP-mean colour (122,116,104) (centred, 'image_aspect_ratio: pad'),
            bicubic-resize to 448x448 (PIL), scale to [0,1], normalise with the CLIP mean/std, fp16
  answer  = logits of the next token restricted to the 5 level tokens [excellent, good, fair, poor, bad]
            (sentence-piece ids 15129, 1781, 6534, 6460, 4319), softmax over those 5, expectation with weights
            [5, 4, 3, 2, 1] (HF card) -- the GitHub scorer uses [1, .75, .5, .25, 0]; the two are affinely related
            (score01 = (score15 - 1) / 4), so rankings / SRCC are identical.

Python API
----------
    from vlm_iqa import QAlignScorer
    s = QAlignScorer("cuda")                  # ~17 GiB VRAM in fp16
    s.score("img.png")                        # -> float in [1, 5]
    s.score(tensor_3HW_or_1_3HW_in_01)        # -> float
    s.score([p1, p2, ...])                    # -> list[float]  (batched, `batch_size` per forward)
    s.score_probs([p1, p2])                   # -> (scores[B], probs[B, 5])

    from vlm_iqa import PairJudge             # run with revision/.venv_vlm
    j = PairJudge("cuda")                     # ~19 GiB VRAM in bf16
    j.p_same(ref_path_or_tensor, sr_path_or_tensor)     # -> float in [0, 1]; j.p_same_batch(refs, cands, symmetric=False)

CLI (per-image scores -> CSV; run with the interpreter that matches the model, see above)
    CUDA_VISIBLE_DEVICES=3 $REV/.venv/bin/python     -I vlm_iqa.py --model qalign   --img-dir DIR --out scores.csv [--batch-size 8]
    CUDA_VISIBLE_DEVICES=3 $REV/.venv_vlm/bin/python -I vlm_iqa.py --model qrealign --img-dir DIR --out scores.csv
    CUDA_VISIBLE_DEVICES=3 $REV/.venv_vlm/bin/python -I vlm_iqa.py --model judge --ref-dir HR_DIR --cand-dir SR_DIR --out p_same.csv

NOTE: scripts run with `python -I`, so the script directory is added to sys.path explicitly by callers; this module only
needs torch / numpy / Pillow / sentencepiece / huggingface_hub (QAlign) and transformers>=5.2 (QReAlign, PairJudge).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Iterable, Sequence, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

ImageLike = Union[str, os.PathLike, Image.Image, torch.Tensor, np.ndarray]

# ==============================================================================================================
# generic helpers
# ==============================================================================================================
_IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}


def _list_images(d) -> list[Path]:
    return sorted(p for p in Path(d).iterdir() if p.suffix.lower() in _IMG_EXT)


def _to_pil(x: ImageLike) -> Image.Image:
    """path | PIL | float tensor [3,H,W]/[1,3,H,W] in [0,1] | uint8/float ndarray HxWx3 -> RGB PIL image (8-bit grid)."""
    if isinstance(x, (str, os.PathLike)):
        with Image.open(x) as im:
            return im.convert("RGB")
    if isinstance(x, Image.Image):
        return x.convert("RGB")
    if isinstance(x, torch.Tensor):
        t = x.detach()
        if t.dim() == 4:
            assert t.shape[0] == 1, "pass a list or use score_tensor_batch for batched tensors"
            t = t[0]
        assert t.dim() == 3 and t.shape[0] in (1, 3), f"expected [3,H,W] tensor, got {tuple(t.shape)}"
        if t.shape[0] == 1:
            t = t.expand(3, -1, -1)
        if t.dtype == torch.uint8:
            arr = t.permute(1, 2, 0).cpu().numpy()
        else:
            arr = t.float().clamp(0, 1).mul(255.0).round().byte().permute(1, 2, 0).cpu().numpy()
        return Image.fromarray(arr, mode="RGB")
    if isinstance(x, np.ndarray):
        arr = x
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).round().astype(np.uint8)
        return Image.fromarray(arr).convert("RGB")
    raise TypeError(f"unsupported image type {type(x)}")


def _as_list(x) -> tuple[list, bool]:
    """Return (list_of_items, was_single).  A 4-D tensor with B>1 is split into B items."""
    if isinstance(x, torch.Tensor) and x.dim() == 4:
        return [x[i] for i in range(x.shape[0])], x.shape[0] == 1
    if isinstance(x, (list, tuple)):
        return list(x), False
    return [x], True


def _hf_snapshot(repo_id: str, override: str | os.PathLike | None = None) -> Path:
    """Resolve a *locally cached* HF snapshot directory (read-only use of ~/.cache/huggingface)."""
    if override is not None:
        return Path(override)
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(repo_id, local_files_only=True))


# ==============================================================================================================
# mPLUG-Owl2 (Q-Align / one-align) -- inference-only re-implementation in plain PyTorch
#   parameter names are identical to the checkpoint, so state_dict loading needs no key mapping.
#   Reference: official remote code in the snapshot (modeling_mplug_owl2.py / modeling_llama2.py / visual_encoder.py).
# ==============================================================================================================
IMAGE_TOKEN_INDEX = -200
QALIGN_LEVELS = ("excellent", "good", "fair", "poor", "bad")
QALIGN_WEIGHTS_15 = (5.0, 4.0, 3.0, 2.0, 1.0)
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class _RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dt = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dt)


class _Multiway(nn.Module):
    """Two parallel copies of a module; copy 0 for text tokens, copy 1 for image tokens (modality indicator)."""

    def __init__(self, provider):
        super().__init__()
        self.multiway = nn.ModuleList([provider(), provider()])

    def forward(self, x, is_img):  # x [B,L,D], is_img [B,L,1] bool
        return torch.where(is_img, self.multiway[1](x), self.multiway[0](x))


def _rotate_half(x):
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


class _LlamaAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, self.h = cfg["hidden_size"], cfg["num_attention_heads"]
        self.hd = d // self.h
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = _Multiway(lambda: nn.Linear(d, d, bias=False))
        self.v_proj = _Multiway(lambda: nn.Linear(d, d, bias=False))
        self.o_proj = nn.Linear(d, d, bias=False)

    def forward(self, x, is_img, cos, sin):
        b, l, d = x.shape
        q = self.q_proj(x).view(b, l, self.h, self.hd).transpose(1, 2)
        k = self.k_proj(x, is_img).view(b, l, self.h, self.hd).transpose(1, 2)
        v = self.v_proj(x, is_img).view(b, l, self.h, self.hd).transpose(1, 2)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        o = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(o.transpose(1, 2).reshape(b, l, d))


class _LlamaMLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, i = cfg["hidden_size"], cfg["intermediate_size"]
        self.gate_proj = nn.Linear(d, i, bias=False)
        self.up_proj = nn.Linear(d, i, bias=False)
        self.down_proj = nn.Linear(i, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _LlamaLayer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        d, eps = cfg["hidden_size"], cfg["rms_norm_eps"]
        self.self_attn = _LlamaAttention(cfg)
        self.mlp = _LlamaMLP(cfg)
        self.input_layernorm = _Multiway(lambda: _RMSNorm(d, eps))
        self.post_attention_layernorm = _Multiway(lambda: _RMSNorm(d, eps))

    def forward(self, x, is_img, cos, sin):
        x = x + self.self_attn(self.input_layernorm(x, is_img), is_img, cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x, is_img))
        return x


class _VisionLayer(nn.Module):
    """CLIP-style pre-LN ViT block with fused qkv ('query_key_value'), quick-GELU MLP."""

    def __init__(self, c):
        super().__init__()
        d, eps = c["hidden_size"], c["layer_norm_eps"]
        self.h = c["num_attention_heads"]
        self.input_layernorm = nn.LayerNorm(d, eps=eps)
        self.post_attention_layernorm = nn.LayerNorm(d, eps=eps)
        self.self_attn = nn.Module()
        self.self_attn.query_key_value = nn.Linear(d, 3 * d)
        self.self_attn.dense = nn.Linear(d, d)
        self.mlp = nn.Module()
        self.mlp.fc1 = nn.Linear(d, c["intermediate_size"])
        self.mlp.fc2 = nn.Linear(c["intermediate_size"], d)

    def forward(self, x):
        b, l, d = x.shape
        qkv = self.self_attn.query_key_value(self.input_layernorm(x))
        qkv = qkv.reshape(b, l, self.h, 3, d // self.h).permute(3, 0, 2, 1, 4)  # [3,b,h,l,hd]
        o = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])
        x = x + self.self_attn.dense(o.permute(0, 2, 1, 3).reshape(b, l, d))
        y = self.mlp.fc1(self.post_attention_layernorm(x))
        y = y * torch.sigmoid(1.702 * y)  # QuickGELU
        return x + self.mlp.fc2(y)


class _VisionModel(nn.Module):
    def __init__(self, c):
        super().__init__()
        d, eps = c["hidden_size"], c["layer_norm_eps"]
        n = (c["image_size"] // c["patch_size"]) ** 2
        self.embeddings = nn.Module()
        self.embeddings.cls_token = nn.Parameter(torch.zeros(1, 1, d))
        self.embeddings.patch_embed = nn.Conv2d(3, d, c["patch_size"], c["patch_size"], bias=False)
        self.embeddings.position_embedding = nn.Parameter(torch.zeros(1, n + 1, d))
        self.embeddings.pre_layernorm = nn.LayerNorm(d, eps=eps)
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([_VisionLayer(c) for _ in range(c["num_hidden_layers"])])
        self.post_layernorm = nn.LayerNorm(d, eps=eps)

    def forward(self, pix):
        e = self.embeddings
        x = e.patch_embed(pix).flatten(2).transpose(1, 2)
        x = torch.cat([e.cls_token.expand(x.shape[0], -1, -1).to(x.dtype), x], dim=1)
        x = e.pre_layernorm(x + e.position_embedding[:, : x.shape[1]].to(x.dtype))
        for layer in self.encoder.layers:
            x = layer(x)
        return self.post_layernorm(x)  # [B, 1025, 1024] (CLS + 32x32 patches)


class _AbstractorLayer(nn.Module):
    """Cross-attention of 64 learnable queries over [queries ; ViT tokens] (keys get fixed sin-cos pos-embeds)."""

    def __init__(self, c):
        super().__init__()
        d, ff = c["hidden_size"], c["intermediate_size"]
        self.h = c["num_attention_heads"]
        ca = nn.Module()
        ca.norm1 = nn.LayerNorm(d)  # default eps=1e-5 in the original code
        ca.normk = nn.LayerNorm(d)
        ca.attention = nn.Module()
        ca.attention.query = nn.Linear(d, d)
        ca.attention.key = nn.Linear(c["encoder_hidden_size"], d)
        ca.attention.value = nn.Linear(c["encoder_hidden_size"], d)
        nq, n_tok = c["num_learnable_queries"], (c["grid_size"] ** 2 + 1)
        ca.attention.register_buffer("q_pos_embed", torch.zeros(nq, d))
        ca.attention.register_buffer("k_pos_embed", torch.zeros(n_tok, d))
        ca.output = nn.Module()
        ca.output.out_proj = nn.Linear(d, d)
        ca.output.norm2 = nn.LayerNorm(d)
        ca.output.mlp = nn.Module()
        ca.output.mlp.w1 = nn.Linear(d, ff)
        ca.output.mlp.w2 = nn.Linear(ff, d)
        ca.output.mlp.w3 = nn.Linear(d, ff)
        ca.output.mlp.ffn_ln = nn.LayerNorm(ff, eps=c["layer_norm_eps"])
        self.crossattention = ca

    def forward(self, q, enc):
        ca, at = self.crossattention, self.crossattention.attention
        b, nq, d = q.shape
        q = ca.norm1(q)  # NB: the *normalised* queries are the residual stream (as in the original code)
        kv_in = torch.cat([q, ca.normk(enc)], dim=1)
        pos = torch.cat([at.q_pos_embed, at.k_pos_embed], dim=0).unsqueeze(0).to(q.dtype)
        k = at.key(kv_in + pos)
        v = at.value(kv_in)
        qq = at.query(q + at.q_pos_embed.unsqueeze(0).to(q.dtype))
        sp = lambda t: t.view(b, -1, self.h, d // self.h).transpose(1, 2)
        o = F.scaled_dot_product_attention(sp(qq), sp(k), sp(v))
        o = o.transpose(1, 2).reshape(b, nq, d)
        q = q + ca.output.out_proj(o)
        m = ca.output.mlp
        y = ca.output.norm2(q)
        y = m.w2(m.ffn_ln(F.silu(m.w1(y)) * m.w3(y)))
        return q + y


class _Abstractor(nn.Module):
    def __init__(self, c, lang_dim):
        super().__init__()
        self.encoder = nn.Module()
        self.encoder.layers = nn.ModuleList([_AbstractorLayer(c) for _ in range(c["num_hidden_layers"])])
        self.visual_fc = nn.Linear(c["hidden_size"], lang_dim)
        self.query_embeds = nn.Parameter(torch.zeros(1, c["num_learnable_queries"], c["hidden_size"]))
        self.vit_eos = nn.Parameter(torch.zeros(1, 1, lang_dim))

    def forward(self, enc):
        q = self.query_embeds.expand(enc.shape[0], -1, -1).to(enc.dtype)
        for layer in self.encoder.layers:
            q = layer(q, enc)
        q = self.visual_fc(q)
        return torch.cat([q, self.vit_eos.expand(q.shape[0], -1, -1).to(q.dtype)], dim=1)  # [B, 64+1, 4096]


class _MPLUGOwl2(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg
        d = cfg["hidden_size"]
        vm = cfg["visual_config"]["visual_model"]
        va = cfg["visual_config"]["visual_abstractor"]
        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(cfg["vocab_size"], d)
        self.model.layers = nn.ModuleList([_LlamaLayer(cfg) for _ in range(cfg["num_hidden_layers"])])
        self.model.norm = _RMSNorm(d, cfg["rms_norm_eps"])
        self.model.vision_model = _VisionModel(vm)
        self.model.visual_abstractor = _Abstractor(va, d)
        self.lm_head = nn.Linear(d, cfg["vocab_size"], bias=False)

    def encode_images(self, pix):
        return self.model.visual_abstractor(self.model.vision_model(pix))

    def _rope(self, length, device, dtype):
        hd = self.cfg["hidden_size"] // self.cfg["num_attention_heads"]
        inv = 1.0 / (self.cfg.get("rope_theta", 10000.0) ** (torch.arange(0, hd, 2, device=device).float() / hd))
        fr = torch.outer(torch.arange(length, device=device).float(), inv)
        emb = torch.cat((fr, fr), dim=-1)
        return emb.cos().to(dtype)[None, None], emb.sin().to(dtype)[None, None]  # [1,1,L,hd]

    @torch.inference_mode()
    def last_logits(self, prefix_ids, suffix_ids, pix):
        """Logits of the token following [prefix, <image>, suffix] for each image in `pix` ([B,3,448,448])."""
        b = pix.shape[0]
        img = self.encode_images(pix)
        emb = self.model.embed_tokens
        x = torch.cat([emb(prefix_ids)[None].expand(b, -1, -1), img, emb(suffix_ids)[None].expand(b, -1, -1)], dim=1)
        is_img = torch.zeros(x.shape[:2] + (1,), dtype=torch.bool, device=x.device)
        is_img[:, len(prefix_ids): len(prefix_ids) + img.shape[1]] = True
        cos, sin = self._rope(x.shape[1], x.device, x.dtype)
        for layer in self.model.layers:
            x = layer(x, is_img, cos, sin)
        return self.lm_head(self.model.norm(x[:, -1]))


# ---------------------------------------------------------------------------------------------------------------
# Q-Align preprocessing (== official: expand2square with CLIP-mean colour, CLIPImageProcessor(size=448, bicubic))
# ---------------------------------------------------------------------------------------------------------------
def _expand2square(img: Image.Image, bg: tuple[int, int, int]) -> Image.Image:
    w, h = img.size
    if w == h:
        return img
    s = max(w, h)
    out = Image.new(img.mode, (s, s), bg)
    out.paste(img, (0, (s - h) // 2) if w > h else ((s - w) // 2, 0))
    return out


def qalign_preprocess(img: Image.Image, size: int = 448, mode: str = "pad") -> np.ndarray:
    """PIL RGB -> float32 [3,size,size], CLIP-normalised.  mode: 'pad' (official), 'resize' (squash), 'crop' (centre)."""
    if mode == "pad":
        bg = tuple(int(m * 255) for m in CLIP_MEAN)  # (122, 116, 104)
        img = _expand2square(img, bg).resize((size, size), Image.BICUBIC)
    elif mode == "resize":
        img = img.resize((size, size), Image.BICUBIC)
    elif mode == "crop":  # CLIPImageProcessor default: shortest edge -> size, centre crop
        w, h = img.size
        sc = size / min(w, h)
        nw, nh = max(size, round(w * sc)), max(size, round(h * sc))
        img = img.resize((nw, nh), Image.BICUBIC)
        l, t = (nw - size) // 2, (nh - size) // 2
        img = img.crop((l, t, l + size, t + size))
    else:
        raise ValueError(mode)
    a = np.asarray(img, dtype=np.uint8).astype(np.float32) * np.float32(1.0 / 255.0)
    a = (a - np.asarray(CLIP_MEAN, np.float32)) / np.asarray(CLIP_STD, np.float32)
    return np.ascontiguousarray(a.transpose(2, 0, 1))


# ---------------------------------------------------------------------------------------------------------------
# public scorer
# ---------------------------------------------------------------------------------------------------------------
class QAlignScorer:
    """Q-Align (one-align) NR quality score in [1, 5] (higher = better).  See module docstring for the protocol."""

    repo_id = "q-future/one-align"

    def __init__(self, device: str | torch.device = "cuda", dtype: torch.dtype = torch.float16, batch_size: int = 8,
                 task: str = "quality", snapshot: str | os.PathLike | None = None, preprocess: str = "pad"):
        assert task in ("quality", "aesthetics")
        self.device, self.dtype, self.batch_size, self.task, self.pre_mode = torch.device(device), dtype, batch_size, task, preprocess
        snap = _hf_snapshot(self.repo_id, snapshot)
        self.snapshot = snap
        cfg = json.load(open(snap / "config.json"))
        t0 = time.time()
        with torch.device("meta"):
            net = _MPLUGOwl2(cfg)
        sd = self._read_state_dict(snap, dtype)
        missing, unexpected = net.load_state_dict(sd, strict=False, assign=True)
        bad_unexp = [k for k in unexpected if not k.endswith("rotary_emb.inv_freq")]
        if missing or bad_unexp:
            raise RuntimeError(f"state-dict mismatch: missing={missing[:5]} unexpected={bad_unexp[:5]}")
        self.net = net.to(self.device).eval()
        for p in self.net.parameters():
            p.requires_grad_(False)
        self.load_seconds = time.time() - t0
        self._build_prompt(snap)

    @staticmethod
    def _read_state_dict(snap: Path, dtype):
        idx = json.load(open(snap / "pytorch_model.bin.index.json"))
        sd = {}
        for shard in sorted(set(idx["weight_map"].values())):
            # untrusted pickle: weights_only=True restricts unpickling to tensors / plain containers
            part = torch.load(snap / shard, map_location="cpu", weights_only=True, mmap=True)
            for k, v in part.items():
                sd[k] = v.to(dtype) if v.is_floating_point() else v
            del part
        return sd

    def _build_prompt(self, snap: Path):
        import sentencepiece as spm
        sp = spm.SentencePieceProcessor(model_file=str(snap / "tokenizer.model"))
        bos = sp.bos_id()
        t = self.task
        text = f"USER: How would you rate the {t} of this image?\n<|image|>\nASSISTANT: The {t} of the image is"
        pre, post = text.split("<|image|>")
        # official tokenizer_image_token(): BOS + chunk-0 ids (sp adds the dummy '▁' prefix, like LlamaTokenizer(legacy=False))
        # + <image> + chunk-1 ids (BOS stripped)
        self.prefix_ids_list = [bos] + sp.encode(pre)
        self.suffix_ids_list = sp.encode(post)
        self.level_ids_list = [sp.encode(w)[0] for w in QALIGN_LEVELS]
        dev = self.device
        self.prefix_ids = torch.tensor(self.prefix_ids_list, dtype=torch.long, device=dev)
        self.suffix_ids = torch.tensor(self.suffix_ids_list, dtype=torch.long, device=dev)
        self.level_ids = torch.tensor(self.level_ids_list, dtype=torch.long, device=dev)
        self.prompt = text
        self.weights = torch.tensor(QALIGN_WEIGHTS_15, dtype=torch.float32, device=dev)

    # -- core ---------------------------------------------------------------------------------------------------
    def prepare(self, x: ImageLike) -> np.ndarray:
        """Image (path / PIL / tensor) -> float32 [3,448,448] model input.  Thread-safe (pure PIL / numpy), so drivers can
        prefetch it in worker threads and hand the stacked batch to `score_pix`."""
        return qalign_preprocess(_to_pil(x), mode=self.pre_mode)

    @torch.inference_mode()
    def level_logits_pix(self, pix: np.ndarray) -> torch.Tensor:
        """Raw next-token logits of the 5 level words for a prepared batch [B,3,448,448], [B,5] (model dtype)."""
        pix = torch.from_numpy(np.ascontiguousarray(pix)).to(self.device, self.dtype)
        return self.net.last_logits(self.prefix_ids, self.suffix_ids, pix)[:, self.level_ids]

    @torch.inference_mode()
    def score_pix(self, pix: np.ndarray):
        """Prepared batch -> (scores float64 [B] in [1,5], probs float64 [B,5])."""
        p = torch.softmax(self.level_logits_pix(pix).float(), dim=-1)
        return (p @ self.weights).double().cpu().numpy(), p.double().cpu().numpy()

    @torch.inference_mode()
    def level_logits(self, imgs: Sequence[ImageLike]) -> torch.Tensor:
        """Raw next-token logits of the 5 level words, [B,5] (model dtype)."""
        return self.level_logits_pix(np.stack([self.prepare(i) for i in imgs]))

    @torch.inference_mode()
    def score_probs(self, x, batch_size: int | None = None):
        """-> (scores float64 ndarray [B] in [1,5], probs float64 ndarray [B,5] over [excellent..bad])."""
        items, _ = _as_list(x)
        bs = batch_size or self.batch_size
        sc, pr = [], []
        for i in range(0, len(items), bs):
            a, b = self.score_pix(np.stack([self.prepare(x) for x in items[i:i + bs]]))
            sc.append(a)
            pr.append(b)
        return np.concatenate(sc), np.concatenate(pr)

    def score(self, x, batch_size: int | None = None):
        """float for a single image (path / PIL / [3,H,W] or [1,3,H,W] tensor in [0,1]); list[float] for a list/batch."""
        items, single = _as_list(x)
        s, _ = self.score_probs(items, batch_size)
        return float(s[0]) if single else [float(v) for v in s]

    __call__ = score

    def close(self) -> None:
        """Release the GPU memory held by the model."""
        self.net = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def info(self) -> dict:
        return {"model": self.repo_id, "snapshot": str(self.snapshot), "dtype": str(self.dtype), "prompt": self.prompt,
                "prefix_ids": self.prefix_ids_list, "suffix_ids": self.suffix_ids_list, "level_ids": self.level_ids_list,
                "weights": QALIGN_WEIGHTS_15, "preprocess": self.pre_mode, "load_seconds": round(self.load_seconds, 1)}


# ==============================================================================================================
# Qwen3.5-VL based models (need transformers >= 5.2 -> run with revision/.venv_vlm)
# ==============================================================================================================
def _require_transformers(min_major_minor=(5, 2)):
    import transformers
    v = tuple(int(t) for t in transformers.__version__.split(".")[:2])
    if v < min_major_minor:
        raise RuntimeError(f"transformers {transformers.__version__} found; Qwen3.5 models need >= {'.'.join(map(str, min_major_minor))}. "
                           "Run with the vision-language environment (requirements_vlm.txt): python -I ...")


class _QwenVLBase:
    """Shared loading / same-length batching for Qwen3.5-VL checkpoints (bf16, native-resolution images)."""

    repo_id = ""

    def __init__(self, device="cuda", dtype=torch.bfloat16, batch_size=4, snapshot=None):
        _require_transformers()
        if os.environ.get("VLM_IQA_DISABLE_FLA"):  # force the pure-torch Gated-DeltaNet path (as used for the validation runs)
            import transformers.utils.import_utils as _iu
            _iu.is_flash_linear_attention_available = lambda: False
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.device, self.dtype, self.batch_size = torch.device(device), dtype, batch_size
        self.snapshot = _hf_snapshot(self.repo_id, snapshot)
        t0 = time.time()
        self.processor = AutoProcessor.from_pretrained(self.snapshot)
        self.model = AutoModelForImageTextToText.from_pretrained(self.snapshot, dtype=dtype).to(self.device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.load_seconds = time.time() - t0
        self.tok = self.processor.tokenizer
        fns = {getattr(m.chunk_gated_delta_rule, "__module__", "?") for m in self.model.modules() if hasattr(m, "chunk_gated_delta_rule")}
        self.linear_attention_kernels = "fla-triton" if any(f.startswith("fla.") for f in fns) else "torch-fallback"

    def close(self) -> None:
        """Release the GPU memory held by the model."""
        self.model = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    min_side: int | None = None   # upscale images whose short side is smaller (bicubic), e.g. 512 for 256-px probes
    max_side: int | None = None   # downscale images whose long side is larger (bicubic), bounds the token count

    def _prep(self, x: ImageLike) -> Image.Image:
        im = _to_pil(x)
        sc = 1.0
        if self.min_side and min(im.size) < self.min_side:
            sc = self.min_side / min(im.size)
        elif self.max_side and max(im.size) > self.max_side:
            sc = self.max_side / max(im.size)
        return im if sc == 1.0 else im.resize((round(im.width * sc), round(im.height * sc)), Image.BICUBIC)

    def _encode(self, text: str, pils: list[Image.Image]) -> dict:
        return self.processor(text=[text], images=pils, return_tensors="pt")

    @torch.inference_mode()
    def _last_logits(self, encoded: list[dict], ids: Sequence[int], batch_size: int | None = None):
        """For single-sample encodings: next-token logits restricted to token `ids` ([N,K] float32) and the full-vocabulary
        logsumexp ([N], so that log-probabilities / probability mass can be recovered).  Samples with identical token length
        are batched (no padding -> numerics equal to batch size 1 up to GEMM-shape noise); others run separately."""
        bs = batch_size or self.batch_size
        idt = torch.tensor(list(ids), dtype=torch.long, device=self.device)
        sel = [None] * len(encoded)
        lse = [None] * len(encoded)
        groups: dict[int, list[int]] = {}
        for i, e in enumerate(encoded):
            groups.setdefault(e["input_ids"].shape[1], []).append(i)
        for idxs in groups.values():
            for j in range(0, len(idxs), bs):
                ch = idxs[j:j + bs]
                # same token length -> plain concatenation along dim 0 is exactly what the processor does for a batch
                batch = {k: torch.cat([encoded[i][k] for i in ch], 0).to(self.device) for k in encoded[ch[0]]}
                try:
                    lg = self.model(**batch, logits_to_keep=1).logits[:, -1].float()
                except TypeError:  # older signature without logits_to_keep
                    lg = self.model(**batch).logits[:, -1].float()
                sl, ll = lg[:, idt], torch.logsumexp(lg, dim=-1)
                for r, i in enumerate(ch):
                    sel[i], lse[i] = sl[r], ll[r]
        return torch.stack(sel), torch.stack(lse)


class QReAlignScorer(_QwenVLBase):
    """Q-ReAlign-Pro-9B (Qwen3.5-VL, Q-Align-style discrete-level scorer).

    Protocol = model card quick-start: chat prompt "How would you rate the quality of this image?" (+ generation prompt)
    followed by the stem "The quality of the image is"; next-token distribution restricted to the 5 level words
    (' excellent',' good',' fair',' poor',' bad' with a leading space), expectation with weights [1,.75,.5,.25,0].
    `scale="1-5"` (default, comparable with QAlignScorer) returns 1+4*s; `scale="0-1"` returns the model card's value.
    """

    repo_id = "q-future/Q-ReAlign-Pro-9B"
    WEIGHTS01 = (1.0, 0.75, 0.5, 0.25, 0.0)

    def __init__(self, device="cuda", dtype=torch.bfloat16, batch_size=4, task="quality", snapshot=None,
                 scale="1-5", thinking_prefix=True):
        super().__init__(device, dtype, batch_size, snapshot)
        assert task in ("quality", "aesthetics") and scale in ("1-5", "0-1")
        self.task, self.scale = task, scale
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"How would you rate the {task} of this image?"}]}]
        kw = {} if thinking_prefix else {"enable_thinking": False}  # README default = template default ('<think>\n' open)
        self.text = self.processor.apply_chat_template(msgs, add_generation_prompt=True, **kw) + f"The {task} of the image is"
        self.level_ids = [self.tok(" " + w, add_special_tokens=False).input_ids[0] for w in QALIGN_LEVELS]
        self.weights = torch.tensor(self.WEIGHTS01, dtype=torch.float32, device=self.device)

    def score_probs(self, x, batch_size: int | None = None):
        """-> (scores float64 [B] ('1-5' or '0-1' scale), probs float64 [B,5] over [excellent..bad])."""
        items, _ = _as_list(x)
        enc = [self._encode(self.text, [self._prep(i)]) for i in items]
        lg, _ = self._last_logits(enc, self.level_ids, batch_size)
        p = torch.softmax(lg, dim=-1)
        s01 = (p @ self.weights).double().cpu().numpy()
        return (1.0 + 4.0 * s01 if self.scale == "1-5" else s01), p.double().cpu().numpy()

    def score(self, x, batch_size: int | None = None):
        items, single = _as_list(x)
        s, _ = self.score_probs(items, batch_size)
        return float(s[0]) if single else [float(v) for v in s]

    __call__ = score

    def info(self) -> dict:
        return {"model": self.repo_id, "snapshot": str(self.snapshot), "dtype": str(self.dtype), "prompt_text": self.text,
                "level_ids": self.level_ids, "weights01": self.WEIGHTS01, "scale": self.scale, "load_seconds": round(self.load_seconds, 1),
                "linear_attention_kernels": self.linear_attention_kernels}


class PairJudge(_QwenVLBase):
    """Zero-shot pairwise *semantic consistency* judge: shown a reference (HR, or the LR upsampled) and a candidate (SR)
    image, asked whether both contain exactly the same text / objects; returns p(yes) = P("Yes") / (P("Yes") + P("No"))
    at the first answer token (thinking disabled).  Default backbone: Qwen3.5-9B (post-trained, instruction following).
    """

    repo_id = "Qwen/Qwen3.5-9B"
    PROMPTS = {
        "v1": ("Image 1 is a reference image. Image 2 is a candidate reconstruction of the same scene. Ignore differences in "
               "sharpness, noise, colour or compression artifacts and compare only the CONTENT. Do both images contain exactly "
               "the same text (every character identical) and the same objects and structures? Answer with one word: Yes or No."),
        "v2": ("Here are two images of what should be the same scene. Image 1 is the ground truth, Image 2 is a super-resolved "
               "version. Is the content of Image 2 identical to Image 1 -- the same text with the same characters, the same "
               "objects, shapes, and layout -- apart from possible blur, noise or compression? Answer Yes or No."),
        "v3": "Do these two images contain exactly the same text and objects? Answer Yes or No.",
        "v4": ("Image 1 is a reference. Image 2 is a candidate that may be blurry or noisy. Compare them carefully: read every character of "
               "any text and look at every object. Are ALL characters and objects exactly the same in both images? "
               "Answer with one word: Yes or No."),
        "v5": ("Read the text in Image 1 and the text in Image 2 character by character. Is every single character identical "
               "(ignore blur, noise and compression)? Answer Yes or No."),
    }

    def __init__(self, device="cuda", dtype=torch.bfloat16, batch_size=4, prompt: str = "v3", snapshot=None,
                 min_side: int | None = 512, max_side: int | None = None):
        super().__init__(device, dtype, batch_size, snapshot)
        # images whose short side is < min_side are bicubically upscaled (both images alike): 256-px probes are read far more
        # reliably at 512 px (see docs/vlm_iqa_report.md); no-op for the >=512-px images of the SR benchmarks
        self.min_side, self.max_side = min_side, max_side
        self.set_prompt(prompt)
        ids = lambda ws: sorted({self.tok(w, add_special_tokens=False).input_ids[0] for w in ws})
        self.yes_ids, self.no_ids = ids(["Yes", "yes", " Yes", "YES"]), ids(["No", "no", " No", "NO"])

    def set_prompt(self, prompt: str) -> "PairJudge":
        """Select one of PROMPTS (by id) or pass a custom question string; only rebuilds the chat text."""
        self.prompt_id = prompt if prompt in self.PROMPTS else "custom"
        self.question = self.PROMPTS.get(prompt, prompt)
        msgs = [{"role": "user", "content": [{"type": "text", "text": "Image 1:"}, {"type": "image"}, {"type": "text", "text": "Image 2:"},
                                              {"type": "image"}, {"type": "text", "text": self.question}]}]
        self.text = self.processor.apply_chat_template(msgs, add_generation_prompt=True, enable_thinking=False)
        return self

    def p_same_batch(self, refs: Sequence[ImageLike], cands: Sequence[ImageLike], symmetric: bool = False, return_mass: bool = False):
        assert len(refs) == len(cands)
        pr, pc = [self._prep(r) for r in refs], [self._prep(c) for c in cands]
        pairs = [[a, b] for a, b in zip(pr, pc)]
        if symmetric:
            pairs += [[b, a] for a, b in zip(pr, pc)]
        enc = [self._encode(self.text, p) for p in pairs]
        sel, lse = self._last_logits(enc, self.yes_ids + self.no_ids)
        ny = len(self.yes_ids)
        ly = torch.logsumexp(sel[:, :ny], dim=-1)   # log of the (unnormalised) probability mass on "Yes"-like tokens
        ln = torch.logsumexp(sel[:, ny:], dim=-1)
        p = torch.sigmoid(ly - ln).double().cpu().numpy()
        mass = (torch.exp(ly - lse) + torch.exp(ln - lse)).double().cpu().numpy()  # prob. mass on yes/no tokens (diagnostic)
        n = len(refs)
        if symmetric:
            p, mass = 0.5 * (p[:n] + p[n:]), 0.5 * (mass[:n] + mass[n:])
        return (p, mass) if return_mass else p

    def p_same(self, ref: ImageLike, cand: ImageLike, symmetric: bool = False) -> float:
        return float(self.p_same_batch([ref], [cand], symmetric)[0])

    __call__ = p_same

    def info(self) -> dict:
        return {"model": self.repo_id, "snapshot": str(self.snapshot), "dtype": str(self.dtype), "prompt_id": self.prompt_id,
                "question": self.question, "text": self.text, "yes_ids": self.yes_ids, "no_ids": self.no_ids, "min_side": self.min_side, "max_side": self.max_side,
                "load_seconds": round(self.load_seconds, 1), "linear_attention_kernels": self.linear_attention_kernels}


# ==============================================================================================================
# CLI
# ==============================================================================================================
def _cli() -> None:
    ap = argparse.ArgumentParser(description="LMM-based per-image quality scores (qalign, qrealign) or pairwise semantic-consistency "
                                             "p(yes) (judge) -> CSV")
    ap.add_argument("--model", default="qalign", choices=["qalign", "qrealign", "judge"])
    ap.add_argument("--img-dir", help="qalign/qrealign: directory of images to score")
    ap.add_argument("--ref-dir", help="judge: directory of reference images (HR, or LR/bicubic-up)")
    ap.add_argument("--cand-dir", help="judge: directory of candidate images (SR); pairs are matched by file stem")
    ap.add_argument("--out", required=True, help="output CSV path")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="process only the first N images/pairs (0 = all)")
    ap.add_argument("--prompt", default="v3", help="judge prompt id (see PairJudge.PROMPTS)")
    ap.add_argument("--min-side", type=int, default=512, help="judge: upscale images whose short side is smaller (0 = off)")
    ap.add_argument("--symmetric", action="store_true", help="judge: average p(yes) over both image orders")
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if a.model == "judge":
        assert a.ref_dir and a.cand_dir, "--ref-dir and --cand-dir are required for --model judge"
        refs = {p.stem: p for p in _list_images(a.ref_dir)}
        cands = [p for p in _list_images(a.cand_dir) if p.stem in refs]
        if a.limit:
            cands = cands[: a.limit]
        judge = PairJudge(a.device, batch_size=a.batch_size, prompt=a.prompt, min_side=a.min_side or None)
        with open(a.out, "w") as f:
            f.write("image,p_same,mass_yes_no\n")
            for i in range(0, len(cands), a.batch_size):
                ch = cands[i:i + a.batch_size]
                p, m = judge.p_same_batch([refs[c.stem] for c in ch], ch, symmetric=a.symmetric, return_mass=True)
                for c, pv, mv in zip(ch, p, m):
                    f.write(f"{c.name},{pv:.6f},{mv:.5f}\n")
        n = len(cands)
    else:
        assert a.img_dir, "--img-dir is required"
        paths = _list_images(a.img_dir)
        if a.limit:
            paths = paths[: a.limit]
        scorer = QAlignScorer(a.device, batch_size=a.batch_size) if a.model == "qalign" else QReAlignScorer(a.device, batch_size=a.batch_size)
        t0 = time.time()
        with open(a.out, "w") as f:
            f.write(f"image,{a.model},p_excellent,p_good,p_fair,p_poor,p_bad\n")
            for i in range(0, len(paths), a.batch_size):
                chunk = paths[i:i + a.batch_size]
                s, p = scorer.score_probs(chunk)
                for pth, sv, pv in zip(chunk, s, p):
                    f.write(f"{pth.name},{sv:.6f}," + ",".join(f"{q:.6f}" for q in pv) + "\n")
        n = len(paths)
    dt = time.time() - t0
    print(f"{a.model}: processed {n} items in {dt:.1f}s ({n / max(dt, 1e-9):.2f}/s) -> {a.out}")


if __name__ == "__main__":
    _cli()
