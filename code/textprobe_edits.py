#!/usr/bin/env python
"""textprobe_edits.py -- controlled edit pairs for the "local plausibility trap" probe (hypothesis H3, part B).

For every textprobe image we build, from the SAME layout (spec in specs.jsonl):
  GT     the original HR image (re-rendered; asserted identical to HR/<id>.png)
  sem    SEMANTIC edit: the string with ONE visually confusable glyph (or glyph pair: rn<->m, cl<->d, vv<->w)
         replaced, re-rendered at the same pen positions with the same font / size / colours / background /
         blur / noise field (so only the edited glyph changes), e.g. OPEN -> OFEN
  blur   benign: Gaussian blur, sigma bisected so that MSE(blur, GT) = MSE(sem, GT)
  noise  benign: additive Gaussian noise (fixed standard-normal field), sigma bisected to the same MSE
  shift  benign: sub-pixel shift + smooth warp (bicubic remap), amplitude bisected to the same MSE
  jpeg   benign: JPEG, quality chosen (nearest MSE over q = 1..100, 4:2:0); flagged when |rel. MSE error| > 10 %
MSE is computed on the 8-bit RGB images (0..255 scale), exactly as saved.

Stage 1 (default):  build images + pairs.csv           python -I textprobe_edits.py --out $SCR/data/textprobe_edits
Stage 2 (--ocr):    OCR every variant with the engines (--engines), add rates + keep flags to pairs.csv
Filter (pre-specified, see docs/halluc_probe_report.md):  keep_easy = EasyOCR reads GT as `text`, sem as
`edited_text`, and every benign variant as `text` (case-insensitive exact match); keep_literal additionally requires the same
for RapidOCR (PaddleOCR models), keep_both for TrOCR, keep_all for all three.
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import difflib
import io
import json
import math
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

from srq_common import DATA, SCR, REV
import textprobe_gen as G

VARIANTS = ["GT", "sem", "blur", "noise", "shift", "jpeg"]
BENIGN = ["blur", "noise", "shift", "jpeg"]

# visually confusable single-glyph substitutions (OCR-style confusions) -----------------------------------------
SUB_UP = {"P": "F", "F": "PE", "E": "F", "O": "QD0", "D": "O", "Q": "O", "C": "GO", "G": "C", "B": "8R", "8": "B",
          "S": "5", "5": "S", "Z": "2", "2": "Z", "I": "1L", "L": "I", "T": "I", "H": "N", "N": "H", "U": "V",
          "V": "U", "M": "N", "W": "V", "K": "X", "X": "K", "R": "PB", "A": "R", "0": "O", "1": "I"}
SUB_LOW = {"a": "o", "o": "ae", "e": "c", "c": "e", "n": "h", "h": "n", "u": "v", "v": "u", "b": "h", "g": "q",
           "q": "g", "t": "f", "f": "t", "r": "n", "k": "h", "m": "n", "i": "j", "d": "a"}
SPAN_RULES = [("rn", "m"), ("m", "rn"), ("cl", "d"), ("d", "cl"), ("vv", "w"), ("w", "vv")]


MAX_WIDTH_CHANGE = 0.25      # |advance(new block) - advance(old block)| / advance(old block); keeps the layout natural


def width_change(spec: dict, blk, edited: str) -> float:
    i1, i2, j1, j2 = blk
    f = G.get_font(spec["font"], spec["font_px"])
    old = float(sum(spec["adv"][i1:i2]))
    new = float(sum(f.getlength(c) for c in edited[j1:j2]))
    return abs(new - old) / max(old, 1e-6)


def diff_block(a: str, b: str):
    """Single replaced block between strings: (i1,i2,j1,j2) or None if not a single contiguous replacement."""
    ops = [o for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes() if o[0] != "equal"]
    if len(ops) != 1 or ops[0][0] != "replace":
        return None
    _, i1, i2, j1, j2 = ops[0]
    return i1, i2, j1, j2


def choose_edit(spec: dict, rng: np.random.Generator):
    """Return (edited_text, (i1,i2,j1,j2), rule) for a spec."""
    t = spec["text"]
    # 1) designated confusable twin (same length one-glyph or rn/m, cl/d style span) -------------------------------
    tw = spec.get("twin", "")
    if tw and tw != t and tw.lower() != t.lower():
        blk = diff_block(t, tw)
        if (blk is not None and (blk[1] - blk[0]) <= 2 and (blk[3] - blk[2]) <= 2 and len(tw) >= 3
                and width_change(spec, blk, tw) <= MAX_WIDTH_CHANGE):
            return tw, blk, "twin"
    # 2) generic candidates -------------------------------------------------------------------------------------
    cands = []
    for i, ch in enumerate(t):
        tab = SUB_LOW if ch.islower() else SUB_UP
        for r in tab.get(ch, ""):
            cands.append((t[:i] + r + t[i + 1:], (i, i + 1, i, i + 1), "glyph"))
    for a, b in SPAN_RULES:
        k = t.find(a)
        while k != -1:
            cands.append((t[:k] + b + t[k + len(a):], (k, k + len(a), k, k + len(b)), "span"))
            k = t.find(a, k + 1)
    cands = [c for c in cands if len(c[0]) >= 3 and c[0] != t and width_change(spec, c[1], c[0]) <= MAX_WIDTH_CHANGE]
    if not cands:
        return None
    # prefer span rules (rn/m, cl/d) when available, then uniform
    spans = [c for c in cands if c[2] == "span"]
    pool = spans if spans and rng.random() < 0.7 else cands
    return pool[int(rng.integers(len(pool)))]


def edited_glyphs(spec: dict, blk, edited: str):
    """Glyph list for the edited string: unchanged glyphs keep their exact pen positions; the replaced block is centred
    in the advance box of the original block."""
    i1, i2, j1, j2 = blk
    glyphs = [list(g) for g in spec["glyphs"]]
    adv = spec["adv"]
    f = G.get_font(spec["font"], spec["font_px"])
    x_box0 = glyphs[i1][1]
    x_box1 = glyphs[i2 - 1][1] + adv[i2 - 1]
    new = edited[j1:j2]
    adv_new = [float(f.getlength(c)) for c in new]
    w_new = sum(adv_new)
    x = (x_box0 + x_box1) / 2.0 - w_new / 2.0
    newg = []
    for c, a in zip(new, adv_new):
        newg.append([c, round(x, 3)])
        x += a
    return glyphs[:i1] + newg + glyphs[i2:]


# corruption operators on uint8 HxWx3 ---------------------------------------------------------------------------
def q8(a):
    return np.clip(np.rint(a), 0, 255).astype(np.uint8)


def mse(a, b) -> float:
    return float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))


def op_blur(gt, s):
    return q8(ndimage.gaussian_filter(gt.astype(np.float32), sigma=(s, s, 0), mode="reflect", truncate=4.0))


def op_noise(gt, s, z):
    return q8(gt.astype(np.float32) + s * z)


def warp_field(seed):
    rng = np.random.default_rng(seed)
    w = np.stack([G.value_noise(rng, scales=(96, 48), amps=(1.0, 0.5)) for _ in range(2)], 0)     # unit-std smooth fields
    phi = float(rng.uniform(0, 2 * math.pi))
    return w, np.array([math.cos(phi), math.sin(phi)], np.float32)


def op_shift(gt, s, wf):
    w, e = wf
    yy, xx = np.mgrid[0:gt.shape[0], 0:gt.shape[1]].astype(np.float32)
    dx = s * (0.8 * e[0] + 0.4 * w[0])
    dy = s * (0.8 * e[1] + 0.4 * w[1])
    out = cv2.remap(gt, xx + dx, yy + dy, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT)
    return out


def op_jpeg(gt, q):
    buf = io.BytesIO()
    Image.fromarray(gt).save(buf, format="JPEG", quality=int(q), subsampling=2)   # 4:2:0
    return np.asarray(Image.open(io.BytesIO(buf.getvalue())).convert("RGB"))


def bisect(fn, target, lo, hi, iters=40, tol=0.003):
    """fn(strength) -> mse is (approximately) increasing; return (strength, achieved_mse)."""
    f_hi = fn(hi)
    if f_hi < target:
        return hi, f_hi
    best = (lo, fn(lo))
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        m = fn(mid)
        if abs(m - target) < abs(best[1] - target):
            best = (mid, m)
        if abs(m - target) <= tol * target:
            return mid, m
        if m < target:
            lo = mid
        else:
            hi = mid
    return best


def process(args):
    spec, out_dir, master_seed = args
    idx = spec["idx"]
    gt_png = np.asarray(Image.open(DATA / "textprobe" / "HR" / f"{spec['id']}.png").convert("RGB"))
    gt = G.render_spec(spec)
    rec = dict(id=spec["id"], text=spec["text"], category=spec["category"], font=spec["font"],
               gt_rerender_identical=int(np.array_equal(gt, gt_png)))
    rng = np.random.default_rng([master_seed, idx, 0xED17])
    ed = choose_edit(spec, rng)
    if ed is None:
        rec["status"] = "no_edit"
        return rec
    edited, blk, rule = ed
    glyphs = edited_glyphs(spec, blk, edited)
    sem = G.render_spec(spec, glyphs=glyphs)
    m_sem = mse(sem, gt_png)
    rec.update(edited_text=edited, edit_rule=rule, edit_pos=blk[0], edit_orig=spec["text"][blk[0]:blk[1]],
               edit_new=edited[blk[2]:blk[3]], mse_sem=m_sem, psnr_sem=(10 * math.log10(255.0 ** 2 / m_sem) if m_sem > 0 else float("inf")))
    if m_sem <= 0.05:
        rec["status"] = "invisible_edit"
        return rec
    imgs = {"GT": gt_png, "sem": sem}
    # blur
    s, m = bisect(lambda s: mse(op_blur(gt_png, s), gt_png), m_sem, 0.0, 6.0)
    imgs["blur"] = op_blur(gt_png, s)
    rec.update(blur_sigma=s, mse_blur=mse(imgs["blur"], gt_png))
    # noise
    z = np.random.default_rng([master_seed, idx, 0x0153]).standard_normal(gt_png.shape).astype(np.float32)
    s, m = bisect(lambda s: mse(op_noise(gt_png, s, z), gt_png), m_sem, 0.0, 80.0)
    imgs["noise"] = op_noise(gt_png, s, z)
    rec.update(noise_sigma=s, mse_noise=mse(imgs["noise"], gt_png))
    # shift / warp
    wf = warp_field(int(rng.integers(1 << 31)))
    s, m = bisect(lambda s: mse(op_shift(gt_png, s, wf), gt_png), m_sem, 0.0, 4.0)
    imgs["shift"] = op_shift(gt_png, s, wf)
    rec.update(shift_amp=s, mse_shift=mse(imgs["shift"], gt_png))
    # jpeg: nearest MSE over quality
    best = None
    for q in range(1, 101):
        j = op_jpeg(gt_png, q)
        mj = mse(j, gt_png)
        if best is None or abs(mj - m_sem) < abs(best[1] - m_sem):
            best = (q, mj, j)
    imgs["jpeg"] = best[2]
    rec.update(jpeg_q=best[0], mse_jpeg=best[1])
    for v in BENIGN:
        rec[f"relerr_{v}"] = (rec[f"mse_{v}"] - m_sem) / m_sem
        rec[f"psnr_{v}"] = 10 * math.log10(255.0 ** 2 / rec[f"mse_{v}"]) if rec[f"mse_{v}"] > 0 else float("inf")
    for v, im in imgs.items():
        Image.fromarray(im).save(Path(out_dir) / v / f"{spec['id']}.png", compress_level=3)
    rec["status"] = "ok"
    return rec


def stage1(args):
    out = Path(args.out)
    for v in VARIANTS:
        (out / v).mkdir(parents=True, exist_ok=True)
    specs = [json.loads(l) for l in open(DATA / "textprobe" / "specs.jsonl")]
    if args.limit:
        specs = specs[: args.limit]
    jobs = [(s, str(out), args.seed) for s in specs]
    with Pool(args.workers) as p:
        recs = p.map(process, jobs, chunksize=8)
    df = pd.DataFrame(recs)
    df.to_csv(out / "pairs.csv", index=False)
    ok = df[df.status == "ok"]
    print(df.status.value_counts().to_dict(), "| GT re-render identical:", int(df.gt_rerender_identical.sum()), "/", len(df))
    print("matched-MSE rel. error (abs) median / max:",
          {v: (float(ok[f"relerr_{v}"].abs().median()), float(ok[f"relerr_{v}"].abs().max())) for v in BENIGN})
    print("edit rules:", ok.edit_rule.value_counts().to_dict())


def stage2(args):
    """OCR all variants with the requested engines; add ocr_<engine>_<variant> columns and keep flags to pairs.csv."""
    import ocr_eval as O
    out = Path(args.out)
    pairs = pd.read_csv(out / "pairs.csv", keep_default_na=False)
    ok = pairs[pairs.status == "ok"].copy()
    engines = O.make_engines(args.engines.split(","), args.device, args.easy_mode)
    for e in engines:
        for v in VARIANTS:
            ims = [O.ocr_view(Image.open(out / v / f"{i}.png").convert("RGB")) for i in ok.id]
            preds = ["".join(p.split()) for p in e.predict(ims)]
            pairs.loc[ok.index, f"ocr_{e.name}_{v}"] = preds
            print(f"[{e.name}] {v} done", flush=True)
        pairs.to_csv(out / "pairs.csv", index=False)       # save after every engine
    summarise_ocr(pairs, out)


def engines_in(pairs: pd.DataFrame):
    return sorted({c.split("_")[1] for c in pairs.columns if c.startswith("ocr_") and c.endswith("_GT")})


def summarise_ocr(pairs: pd.DataFrame, out: Path, engines=None):
    """Check rates and keep flags.  keep_<engine>: that engine reads GT as `text`, sem as `edited_text`, every benign variant as
    `text` (case-insensitive exact match).  keep_both = easyocr & trocr, keep_literal = easyocr & rapidocr, keep_all = all three."""
    engines = engines or engines_in(pairs)
    ok = pairs[pairs.status == "ok"].copy()
    lo = lambda s: s.astype(str).str.lower()
    for name in engines:
        gt_ok = lo(ok[f"ocr_{name}_GT"]) == lo(ok.text)
        sem_ok = lo(ok[f"ocr_{name}_sem"]) == lo(ok.edited_text)
        sem_orig = lo(ok[f"ocr_{name}_sem"]) == lo(ok.text)
        ok[f"{name}_gt_reads_text"] = gt_ok
        ok[f"{name}_sem_reads_edited"] = sem_ok
        ok[f"{name}_sem_reads_orig"] = sem_orig
        for v in BENIGN:
            ok[f"{name}_{v}_reads_text"] = lo(ok[f"ocr_{name}_{v}"]) == lo(ok.text)
        ok[f"keep_{name}"] = gt_ok & sem_ok & np.logical_and.reduce([ok[f"{name}_{v}_reads_text"] for v in BENIGN])
        print(f"\n== {name}: n={len(ok)}  GT reads text {gt_ok.mean():.3f} | sem reads edited {sem_ok.mean():.3f} "
              f"(reads original {sem_orig.mean():.3f}) | " + " | ".join(f"{v} reads text {ok[f'{name}_{v}_reads_text'].mean():.3f}" for v in BENIGN)
              + f" | keep_{name} {ok[f'keep_{name}'].mean():.3f}")
    if {"easyocr", "trocr"} <= set(engines):
        ok["keep_both"] = ok["keep_easyocr"] & ok["keep_trocr"]
        print(f"keep_both {ok['keep_both'].mean():.3f}  (n={int(ok['keep_both'].sum())})")
    if {"easyocr", "rapidocr"} <= set(engines):
        ok["keep_literal"] = ok["keep_easyocr"] & ok["keep_rapidocr"]
        print(f"keep_literal {ok['keep_literal'].mean():.3f}  (n={int(ok['keep_literal'].sum())})")
    if {"easyocr", "rapidocr", "trocr"} <= set(engines):
        ok["keep_all"] = ok["keep_easyocr"] & ok["keep_rapidocr"] & ok["keep_trocr"]
        print(f"keep_all {ok['keep_all'].mean():.3f}  (n={int(ok['keep_all'].sum())})")
    keep_cols = [c for c in ok.columns if c.startswith(("keep_", "easyocr_", "trocr_", "rapidocr_"))]
    merged = pairs.drop(columns=[c for c in keep_cols if c in pairs.columns]).merge(ok[["id"] + keep_cols], on="id", how="left")
    merged.to_csv(out / "pairs.csv", index=False)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DATA / "textprobe_edits"))
    ap.add_argument("--seed", type=int, default=G.MASTER_SEED)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ocr", action="store_true", help="stage 2: OCR check of all variants")
    ap.add_argument("--summarise-only", action="store_true")
    ap.add_argument("--engines", default="easyocr,rapidocr,trocr")
    ap.add_argument("--easy-mode", default="detect")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.summarise_only:
        out = Path(args.out)
        summarise_ocr(pd.read_csv(out / "pairs.csv", keep_default_na=False), out)
    elif args.ocr:
        stage2(args)
    else:
        stage1(args)


if __name__ == "__main__":
    main()
