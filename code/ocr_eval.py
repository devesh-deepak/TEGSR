#!/usr/bin/env python
"""ocr_eval.py -- OCR evaluation of image directories against textprobe labels.csv (hypothesis H3 probe).

Two independent recognisers:
  trocr    microsoft/trocr-base-printed (transformers VisionEncoderDecoder, ViT encoder + RoBERTa decoder), beam 4.
  easyocr  EasyOCR 1.7.2 (CRAFT detector + English g2 CRNN), either `detect` (CRAFT + CRNN) or `recog` (CRNN only).

Pre-processing (identical geometry for EVERY image and EVERY model output; nothing derived from the ground truth):
  * every evaluated image is 256x256 (HR, bicubic-up(LR) and SR outputs all share this size);
  * a fixed horizontal band of rows [BAND0, BAND1) x all columns is cropped (default rows 88..168).  The band is
    wide enough to contain the text for any layout jitter of the generator, so it does not leak the text position;
  * TrOCR: per-image photometric normalisation (grayscale, 1-99 pct stretch, dark-on-light polarity) then the TrOCR
    processor resizes the band to 384x384 (its native preprocessing); EasyOCR receives the band as RGB and runs its own
    CRAFT text detector followed by the CRNN recogniser ('detect' mode; the whole-band 'recog' mode is far worse).
Post-processing: all whitespace removed from predictions (ground truth has no spaces); otherwise raw.
Scores per (image, engine): exact match (case-sensitive / insensitive) and CER = Levenshtein(pred, gt)/len(gt)
(not clipped; also cer_*_clip = min(cer, 1)).  `twin_hit` = pred equals the visually confusable twin string.

Modes
  single dir :  python -I ocr_eval.py --images DIR --tag NAME --out per_image.csv
  bicubic    :  python -I ocr_eval.py --bicubic-lr LRDIR --tag bicubic ...      (bicubic_up(LR) built in memory)
  all models :  python -I ocr_eval.py --sr-root $SCR/sr --dataset textprobe --models auto --out ...   (skips models
                already present in --out and models whose output dir is incomplete)
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

from srq_common import DATA, SCR, SRDIR, WORK, bicubic_up, list_images, load_rgb, to_uint8

TROCR_DIR = SCR / "work" / "halluc" / "trocr_base_printed"
EASY_DIR = SCR / "work" / "halluc" / "easyocr_models"
RAPID_CFG = SCR / "work" / "halluc" / "rapidocr_config.yaml"
BAND0, BAND1 = 88, 168


# ---------------------------------------------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------------------------------------------
def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def score(pred: str, gt: str) -> dict:
    pred = "".join(pred.split())
    d_cs, d_ci = levenshtein(pred, gt), levenshtein(pred.lower(), gt.lower())
    n = max(len(gt), 1)
    return dict(pred=pred, exact_cs=int(pred == gt), exact_ci=int(pred.lower() == gt.lower()),
                ed_cs=d_cs, ed_ci=d_ci, cer_cs=d_cs / n, cer_ci=d_ci / n,
                cer_cs_clip=min(d_cs / n, 1.0), cer_ci_clip=min(d_ci / n, 1.0))


# ---------------------------------------------------------------------------------------------------------------
# views
# ---------------------------------------------------------------------------------------------------------------
def ocr_view(im: Image.Image, band=(BAND0, BAND1)) -> Image.Image:
    """Fixed crop (identical for every image); coordinates defined on the 256-px canvas, scaled for other sizes."""
    w, h = im.size
    s = h / 256.0
    r0, r1 = int(round(band[0] * s)), int(round(band[1] * s))
    return im.crop((0, r0, w, r1))


# ---------------------------------------------------------------------------------------------------------------
# engines
# ---------------------------------------------------------------------------------------------------------------
def trocr_normalise(im: Image.Image) -> Image.Image:
    """Photometric normalisation for TrOCR (trained on dark-on-light receipts): grayscale, 1-99 percentile contrast
    stretch, and polarity fix (invert when the median of the 6 top + 6 bottom rows of the band is dark).  Per-image,
    ground-truth agnostic, applied identically to every image / model output."""
    g = np.asarray(im.convert("L"), np.float32)
    lo, hi = np.percentile(g, [1, 99])
    g = np.clip((g - lo) / max(hi - lo, 1.0), 0, 1)
    border = np.concatenate([g[:6].ravel(), g[-6:].ravel()])
    if np.median(border) < 0.5:
        g = 1 - g
    a = (g * 255).astype(np.uint8)
    return Image.fromarray(np.stack([a] * 3, -1))


class TrOCR:
    name = "trocr"

    def __init__(self, device="cuda", num_beams=4, batch=16, normalise=True):
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel
        self.proc = TrOCRProcessor.from_pretrained(str(TROCR_DIR))
        self.model = VisionEncoderDecoderModel.from_pretrained(str(TROCR_DIR), use_safetensors=True).to(device).eval()
        self.device, self.nb, self.batch, self.normalise = device, num_beams, batch, normalise

    @torch.no_grad()
    def predict(self, ims: list[Image.Image]) -> list[str]:
        out = []
        if self.normalise:
            ims = [trocr_normalise(im) for im in ims]
        for i in range(0, len(ims), self.batch):
            pv = self.proc(images=ims[i:i + self.batch], return_tensors="pt").pixel_values.to(self.device)
            ids = self.model.generate(pv, num_beams=self.nb, max_new_tokens=20, do_sample=False)
            out += self.proc.batch_decode(ids, skip_special_tokens=True)
        return out


class EasyOCR:
    def __init__(self, device="cuda", mode="detect"):
        import easyocr
        self.mode = mode
        self.name = "easyocr"
        orig = torch.load

        def safe_load(*a, **k):          # EasyOCR hard-codes weights_only=False; force the safe unpickler
            k["weights_only"] = True
            return orig(*a, **k)
        torch.load = safe_load
        try:
            self.reader = easyocr.Reader(["en"], gpu=(device == "cuda"), model_storage_directory=str(EASY_DIR),
                                         user_network_directory=str(EASY_DIR / "user_network"),
                                         download_enabled=False, verbose=False)
        finally:
            torch.load = orig

    def predict(self, ims: list[Image.Image]) -> list[str]:
        out = []
        for im in ims:
            a = np.asarray(im.convert("RGB"))
            if self.mode == "recog":
                h, w = a.shape[:2]
                res = self.reader.recognize(a, horizontal_list=[[0, w, 0, h]], free_list=[], detail=1, decoder="greedy")
            else:
                res = self.reader.readtext(a, detail=1, paragraph=False, decoder="greedy", mag_ratio=2.0)
            res = sorted(res, key=lambda r: min(p[0] for p in r[0]))
            out.append("".join(r[1] for r in res))
        return out


class RapidOCREngine:
    """PaddleOCR PP-OCRv4 (DBNet detector + SVTR-LCNet CTC recogniser, English+Chinese) through the RapidOCR ONNX port
    (rapidocr-onnxruntime 1.4.4; models bundled in the wheel).  CTC decoding without a language model; CPU (onnxruntime),
    score threshold disabled (every read-out is kept), angle classifier off, detector side length 320 (pilot on 100 HR
    images: 736 -> 86 % exact, 480 -> 96 %, 320 -> 98 %), detections joined left to right."""
    name = "rapidocr"

    def __init__(self, device="cpu", threads=4):
        import rapidocr_onnxruntime as R
        cfg = Path(R.__file__).with_name("config.yaml").read_text()
        cfg = (cfg.replace("intra_op_num_threads: &intra_nums -1", f"intra_op_num_threads: &intra_nums {threads}")
                  .replace("inter_op_num_threads: &inter_nums -1", "inter_op_num_threads: &inter_nums 1")
                  .replace("text_score: 0.5", "text_score: 0.0").replace("use_cls: true", "use_cls: false")
                  .replace("limit_side_len: 736", "limit_side_len: 320"))
        RAPID_CFG.parent.mkdir(parents=True, exist_ok=True)
        RAPID_CFG.write_text(cfg)
        self.engine = R.RapidOCR(config_path=str(RAPID_CFG))

    def predict(self, ims: list[Image.Image]) -> list[str]:
        out = []
        for im in ims:
            a = np.asarray(im.convert("RGB"))[:, :, ::-1].copy()          # BGR like cv2
            res, _ = self.engine(a)
            res = sorted(res or [], key=lambda r: min(p[0] for p in r[0]))
            out.append("".join(r[1] for r in res))
        return out


def make_engines(names, device, easy_mode):
    eng = []
    for n in names:
        if n == "trocr":
            eng.append(TrOCR(device, batch=getattr(TrOCR, "default_batch", 16)))
        elif n == "easyocr":
            eng.append(EasyOCR(device, easy_mode))
        elif n == "rapidocr":
            eng.append(RapidOCREngine())
        else:
            raise ValueError(n)
    return eng


# ---------------------------------------------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------------------------------------------
def load_images(ids, directory=None, lr_dir=None):
    ims = []
    for i in ids:
        if lr_dir is not None:
            x = bicubic_up(load_rgb(Path(lr_dir) / f"{i}.png"))
            ims.append(Image.fromarray(to_uint8(x)))
        else:
            ims.append(Image.open(Path(directory) / f"{i}.png").convert("RGB"))
    return ims


def evaluate(engines, labels: pd.DataFrame, tag: str, directory=None, lr_dir=None, band=(BAND0, BAND1)) -> pd.DataFrame:
    ids = labels["id"].tolist()
    ims = [ocr_view(im, band) for im in load_images(ids, directory, lr_dir)]
    rows = []
    for e in engines:
        preds = e.predict(ims)
        for (_, r), p in zip(labels.iterrows(), preds):
            s = score(p, str(r["text"]))
            twin = str(r["twin"]) if isinstance(r.get("twin", ""), str) and r.get("twin", "") else ""
            rows.append(dict(model=tag, id=r["id"], engine=e.name, text=r["text"], **s,
                             twin_hit=int(bool(twin) and s["pred"] == twin),
                             twin_hit_ci=int(bool(twin) and s["pred"].lower() == twin.lower())))
    return pd.DataFrame(rows)


def agreement(df: pd.DataFrame, ea: str = "trocr", eb: str = "easyocr") -> dict:
    """Inter-engine agreement for one model (long df with an engine column)."""
    a = df[df.engine == ea].set_index("id")
    b = df[df.engine == eb].set_index("id")
    ids = a.index.intersection(b.index)
    a, b = a.loc[ids], b.loc[ids]
    out = dict(engines=f"{ea}|{eb}", n=len(ids), pred_identical=float((a.pred == b.pred).mean()),
               pred_identical_ci=float((a.pred.astype(str).str.lower() == b.pred.astype(str).str.lower()).mean()),
               exact_agree=float((a.exact_ci == b.exact_ci).mean()),
               both_right=float(((a.exact_ci == 1) & (b.exact_ci == 1)).mean()),
               both_wrong=float(((a.exact_ci == 0) & (b.exact_ci == 0)).mean()),
               cer_pearson=float(np.corrcoef(a.cer_ci_clip, b.cer_ci_clip)[0, 1]) if a.cer_ci_clip.std() > 0 and b.cer_ci_clip.std() > 0 else float("nan"))
    p0 = out["exact_agree"]
    pa, pb = a.exact_ci.mean(), b.exact_ci.mean()
    pe = pa * pb + (1 - pa) * (1 - pb)
    out["kappa_exact"] = float((p0 - pe) / (1 - pe)) if pe < 1 else float("nan")
    return out


def all_agreements(df: pd.DataFrame) -> list[dict]:
    es = sorted(df.engine.unique())
    return [agreement(df, a, b) for i, a in enumerate(es) for b in es[i + 1:]]


def summarise(df: pd.DataFrame, labels: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per (model, engine) summary (console)."""
    g = df.groupby(["model", "engine"])
    s = g.agg(n=("id", "count"), cer_cs=("cer_cs", "mean"), cer_ci=("cer_ci", "mean"), cer_cs_clip=("cer_cs_clip", "mean"),
              exact_cs=("exact_cs", "mean"), exact_ci=("exact_ci", "mean"), twin_hit=("twin_hit", "mean")).reset_index()
    return s


WORDLIST = "/usr/share/dict/american-english"      # Debian wamerican (SCOWL); alphabetic ASCII words >= 3 letters, lower-cased


def load_wordlist(path: str = WORDLIST) -> set[str]:
    words = set()
    try:
        for w in open(path, encoding="utf-8", errors="ignore"):
            w = w.strip()
            if w.isalpha() and w.isascii() and len(w) >= 3:
                words.add(w.lower())
    except OSError:
        pass
    return words


def add_plausible_flags(d: pd.DataFrame) -> pd.DataFrame:
    """plaus_wrong = misread but the read-out is a different real English word or the designated confusable twin
    ("plausible-looking wrong text"); garbage = misread and neither.  Needs columns pred, exact_ci, twin_hit_ci."""
    words = load_wordlist()
    d = d.copy()
    isw = d.pred.astype(str).str.lower().isin(words)
    wrong = d.exact_ci == 0
    d["plaus_wrong"] = (wrong & (isw | (d.twin_hit_ci == 1))).astype(int)
    d["garbage"] = (wrong & ~(isw | (d.twin_hit_ci == 1))).astype(int)
    d["one_edit_wrong"] = (d.ed_ci == 1).astype(int)          # exactly one character inserted / deleted / substituted
    return d


# model families used for grouping in the summary (reading of docs/PROJECT_BRIEF.md section 4; the lead may override)
FAMILY = {"bicubic": "interp", "hr": "reference",
          "edsr": "psnr", "rrdb_psnr": "psnr", "swinir_cls": "psnr", "hat_l": "psnr", "swin2sr_cls": "psnr",
          "realesrnet": "psnr", "bsrnet": "psnr",
          "esrgan": "gan", "realesrgan": "gan", "swinir_gan": "gan", "bsrgan": "gan",
          "ldm_sr": "diffusion", "sd_x4": "diffusion", "sd_x4_s2": "diffusion", "seesr": "diffusion",
          "osediff": "diffusion", "resshift": "diffusion"}


def _boot_ci(x: np.ndarray, B: int, rng) -> tuple[float, float]:
    if len(x) == 0:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(x), size=(B, len(x)))
    m = x[idx].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


LITERAL = ("easyocr", "rapidocr")        # language-model-free recognisers; trocr (RoBERTa decoder) auto-corrects towards words


def _combine(parts: dict, names: list[str]) -> pd.DataFrame | None:
    """Per-image aggregate over the engines `names`: mean of the CERs / flags, exact = all engines exact."""
    names = [n for n in names if n in parts]
    if len(names) < 2:
        return None
    ids = parts[names[0]].index
    for n in names[1:]:
        ids = ids.intersection(parts[n].index)
    agg = pd.DataFrame(index=ids)
    agg["category"] = parts[names[0]].loc[ids, "category"]
    for c in ("cer_ci", "cer_cs", "cer_ci_clip", "cer_cs_clip", "plaus_wrong", "garbage", "one_edit_wrong"):
        agg[c] = sum(parts[n].loc[ids, c] for n in names) / len(names)
    for c in ("exact_ci", "exact_cs"):
        agg[c] = np.logical_and.reduce([parts[n].loc[ids, c] == 1 for n in names]).astype(int)
    agg["twin_hit"] = np.logical_or.reduce([parts[n].loc[ids, "twin_hit_ci"] == 1 for n in names]).astype(int)
    return agg


def build_summary(df: pd.DataFrame, labels: pd.DataFrame, B: int = 5000, seed: int = 20261210) -> pd.DataFrame:
    """Rows: (model, engine, category in {ALL, sign, twin, ...}).  engine in {easyocr, rapidocr, trocr} plus the aggregates
    `literal` (easyocr+rapidocr: CER = mean, exact = both exact) and `mean` (all engines).  CIs: percentile bootstrap over images
    (B resamples).  harm_rate = P(exact == 0 | bicubic exact == 1), help_rate = P(exact == 1 | bicubic exact == 0)."""
    rng = np.random.default_rng(seed)
    lab = labels.set_index("id")
    d = add_plausible_flags(df.merge(lab[["category"]], left_on="id", right_index=True))
    engines = sorted(d.engine.unique())
    all_blocks = {}
    for model, dm in d.groupby("model"):
        parts = {e: dm[dm.engine == e].set_index("id") for e in engines if (dm.engine == e).any()}
        blocks = dict(parts)
        lit = _combine(parts, list(LITERAL))
        if lit is not None:
            blocks["literal"] = lit
        allm = _combine(parts, engines)
        if allm is not None and len(engines) > 2:
            blocks["mean"] = allm
        elif allm is not None:
            blocks["mean"] = allm
        all_blocks[model] = blocks
    rows = []
    for model, blocks in all_blocks.items():
        for e, blk in blocks.items():
            bic = None
            if model != "bicubic" and "bicubic" in all_blocks and e in all_blocks["bicubic"]:
                bic = all_blocks["bicubic"][e]
            for cat in ["ALL"] + sorted(blk.category.unique()):
                x = blk if cat == "ALL" else blk[blk.category == cat]
                r = dict(model=model, family=FAMILY.get(model, "other"), engine=e, category=cat, n=len(x))
                for c in ("cer_ci", "cer_cs", "cer_ci_clip", "exact_ci", "exact_cs", "twin_hit", "plaus_wrong", "garbage", "one_edit_wrong"):
                    col = c if c != "twin_hit" else ("twin_hit" if e in ("mean", "literal") else "twin_hit_ci")
                    v = x[col].to_numpy(float)
                    lo, hi = _boot_ci(v, B, rng)
                    r[c], r[c + "_lo"], r[c + "_hi"] = float(v.mean()) if len(v) else float("nan"), lo, hi
                if bic is not None:
                    ids = x.index.intersection(bic.index)
                    ex_m, ex_b = x.loc[ids, "exact_ci"].to_numpy(int), bic.loc[ids, "exact_ci"].to_numpy(int)
                    r["harm_rate"] = float(((ex_m == 0) & (ex_b == 1)).sum() / max((ex_b == 1).sum(), 1))
                    r["help_rate"] = float(((ex_m == 1) & (ex_b == 0)).sum() / max((ex_b == 0).sum(), 1))
                rows.append(r)
    return pd.DataFrame(rows)


def build_wide(df: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """One row per (model, id) with all engines side by side + aggregates (`cer_ci_literal`, `cer_ci_mean`,
    `exact_ci_literal` = both literal engines exact, `exact_ci_all`) and HR legibility flags `hr_ok_<engine>`."""
    keep = ["id", "text", "category", "split", "twin", "font", "letter_h_lr", "bg_type", "case"]
    lab = labels[[c for c in keep if c in labels.columns]]
    out = None
    df = add_plausible_flags(df)
    cols = ("pred", "cer_ci", "cer_cs", "exact_ci", "exact_cs", "twin_hit_ci", "plaus_wrong", "garbage", "one_edit_wrong")
    engines = sorted(df.engine.unique())
    for e, de in df.groupby("engine"):
        t = de[["model", "id", *cols]].rename(columns={c: f"{c}_{e}" for c in cols})
        out = t if out is None else out.merge(t, on=["model", "id"], how="outer")
    out = out.merge(lab, on="id", how="left")
    lit = [e for e in LITERAL if e in engines]
    if len(lit) == 2:
        out["cer_ci_literal"] = (out[f"cer_ci_{lit[0]}"] + out[f"cer_ci_{lit[1]}"]) / 2
        out["exact_ci_literal"] = ((out[f"exact_ci_{lit[0]}"] == 1) & (out[f"exact_ci_{lit[1]}"] == 1)).astype(int)
    if len(engines) >= 2:
        out["cer_ci_mean"] = sum(out[f"cer_ci_{e}"] for e in engines) / len(engines)
        out["exact_ci_all"] = np.logical_and.reduce([out[f"exact_ci_{e}"] == 1 for e in engines]).astype(int)
    out.insert(0, "family", out.model.map(lambda m: FAMILY.get(m, "other")))
    hr = out[out.model == "hr"].set_index("id")
    for e in engines:
        if len(hr):
            out[f"hr_ok_{e}"] = out.id.map(hr[f"exact_ci_{e}"]).fillna(0).astype(int)
    if len(lit) == 2:
        out["hr_ok_literal"] = ((out[f"hr_ok_{lit[0]}"] == 1) & (out[f"hr_ok_{lit[1]}"] == 1)).astype(int)
    if len(engines) >= 2:
        out["hr_ok_all"] = np.logical_and.reduce([out[f"hr_ok_{e}"] == 1 for e in engines]).astype(int)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default=str(DATA / "textprobe" / "labels.csv"))
    ap.add_argument("--images", help="directory of <id>.png images (256x256)")
    ap.add_argument("--bicubic-lr", help="LR directory: evaluate bicubic_up(LR)")
    ap.add_argument("--tag", default=None, help="model tag for --images")
    ap.add_argument("--bicubic-tag", default="bicubic")
    ap.add_argument("--sr-root", default=None)
    ap.add_argument("--dataset", default="textprobe")
    ap.add_argument("--models", default=None, help="comma list or 'auto' (all dirs under sr-root with a complete textprobe folder)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--engines", default="easyocr,rapidocr,trocr")
    ap.add_argument("--easy-mode", default="detect", choices=["detect", "recog"])
    ap.add_argument("--band", default=f"{BAND0},{BAND1}")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--mem-gib", type=float, default=6.0, help="per-process CUDA memory cap (GiB)")
    ap.add_argument("--trocr-batch", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--summary-out", default=None, help="per (model, engine, category) summary CSV with bootstrap CIs")
    ap.add_argument("--wide-out", default=None, help="one row per (model, id) with both engines side by side")
    ap.add_argument("--summary-only", action="store_true", help="only (re)build summary/wide files from --out")
    ap.add_argument("--merge-from", default=None, help="comma list of long per-image CSVs (e.g. produced by parallel runs over disjoint "
                                                        "model sets) to append to --out (duplicates on model,id,engine dropped)")
    ap.add_argument("--ids-from", default=None, help="optional CSV with an id column restricting the images")
    args = ap.parse_args()

    band = tuple(int(x) for x in args.band.split(","))
    labels = pd.read_csv(args.labels, dtype={"twin": str}, keep_default_na=False)
    if args.ids_from:
        labels = labels[labels.id.isin(pd.read_csv(args.ids_from).id)]
    if args.limit:
        labels = labels.iloc[: args.limit]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if args.merge_from:
        parts = ([pd.read_csv(out, keep_default_na=False)] if out.exists() else []) + [pd.read_csv(f, keep_default_na=False) for f in args.merge_from.split(",")]
        pd.concat(parts, ignore_index=True).drop_duplicates(["model", "id", "engine"], keep="first").to_csv(out, index=False)
        print("merged", len(parts), "tables into", out)
    done = pd.read_csv(out, keep_default_na=False) if out.exists() else pd.DataFrame()
    done_pairs = set(zip(done.model, done.engine)) if len(done) else set()
    want = args.engines.split(",")

    jobs = []   # (tag, directory, lr_dir)
    if args.images:
        jobs.append((args.tag or Path(args.images).name, args.images, None))
    if args.bicubic_lr:
        jobs.append((args.bicubic_tag, None, args.bicubic_lr))
    if args.sr_root:
        root = Path(args.sr_root)
        names = sorted(p.name for p in root.iterdir() if p.is_dir()) if args.models in (None, "auto") else args.models.split(",")
        for m in names:
            d = root / m / args.dataset
            if not d.exists():
                continue
            have = {p.stem for p in list_images(d)}
            if not set(labels.id) <= have:
                print(f"[skip] {m}: incomplete ({len(have & set(labels.id))}/{len(labels)})")
                continue
            jobs.append((m, d, None))
    jobs = [(t, d, lr, [e for e in want if (t, e) not in done_pairs]) for (t, d, lr) in jobs]
    jobs = [j for j in jobs if j[3]]
    if args.summary_only or not jobs:
        if not jobs:
            print("nothing to evaluate")
        write_summaries(args, out)
        return
    if args.device == "cuda" and torch.cuda.is_available():
        total = torch.cuda.mem_get_info()[1]
        torch.cuda.set_per_process_memory_fraction(min(0.95, args.mem_gib * 2 ** 30 / total))
    TrOCR.default_batch = args.trocr_batch
    engines = {e.name: e for e in make_engines(sorted({n for j in jobs for n in j[3]}, key=want.index), "cuda" if args.device == "cuda" else "cpu", args.easy_mode)}
    frames = [done] if len(done) else []
    for tag, d, lr, need in jobs:
        t0 = time.time()
        df = evaluate([engines[n] for n in need], labels, tag, d, lr, band)
        frames.append(df)
        pd.concat(frames, ignore_index=True).to_csv(out, index=False)
        s = summarise(df)
        print(f"[{tag}] {need} {time.time() - t0:.0f}s\n{s.to_string(index=False)}")
        full = pd.concat(frames, ignore_index=True)
        full = full[full.model == tag]
        for a in all_agreements(full):
            print("   agreement:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in a.items()})
    write_summaries(args, out)


def write_summaries(args, out: Path):
    if not out.exists():
        return
    df = pd.read_csv(out, keep_default_na=False)
    df = add_plausible_flags(df)             # plaus_wrong / garbage columns in the long per-image file as well
    df.to_csv(out, index=False)
    if not (args.summary_out or args.wide_out):
        return
    labels = pd.read_csv(args.labels, dtype={"twin": str}, keep_default_na=False)
    if args.summary_out:
        build_summary(df, labels).to_csv(args.summary_out, index=False)
        print("wrote", args.summary_out)
    if args.wide_out:
        build_wide(df, labels).to_csv(args.wide_out, index=False)
        print("wrote", args.wide_out)


if __name__ == "__main__":
    main()
