"""vlm_iqa_judge_validate.py -- smoke validation of vlm_iqa.PairJudge on a *synthetic* semantic-consistency probe.

Needs transformers >= 5.2 (run with revision/.venv_vlm):
  CUDA_VISIBLE_DEVICES=3 $REV/.venv_vlm/bin/python -I vlm_iqa_judge_validate.py --out-prefix vlm_iqa_judge

Probe (deterministic, CPU-generated):
  text bases     N_T 256x256 images with one short string (real sign words and confusable-glyph strings) drawn with DejaVu Sans
                 Bold on flat/gradient backgrounds (the same style of probe as the text hallucination probe);
  natural bases  N_N 256x256 centre crops of BSD100 / Urban100 / DIV2K-val HR images.
  candidate = degradation d(content) with d in {bicubic x4 down->up ("PSNR-SR-like blur"), JPEG q50, AWGN sigma 10/255}
  positives      d(same content)                                   -> label 1 (faithful: same text / objects)
  negatives      d(edited content): text with 1 confusable glyph changed, or natural image with a 96x96 patch replaced
                 by the same patch of another image; d(different content): other string / other natural image  -> label 0
The reference is always the clean base image.  Both classes pass through the same degradations, so sharpness is not a cue.
Prompt choice (v1/v2/v3) is made on the *dev* third of the bases only; the chosen prompt is then reported on the held-out test
two thirds.  This is a SMOKE TEST of the judge (synthetic content, one backbone), not a benchmark.
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import io
import json
import time

import matplotlib
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from sklearn.metrics import roc_auc_score

from srq_common import DATA, RESULTS, bicubic_down, bicubic_up, list_images

FONT = str(pathlib.Path(matplotlib.get_data_path()) / "fonts" / "ttf" / "DejaVuSans-Bold.ttf")
CANVAS = 256
WORDS = ["OPEN", "EXIT", "STOP", "SALE", "PUSH", "PULL", "TAXI", "HOTEL", "METRO", "CAFE", "FOOD", "BAKERY", "CLOSED", "PARK", "BUS",
         "GATE", "SHOP", "MENU", "EXPO", "ROOM"]
CONF = {"O": "0", "0": "O", "I": "1", "1": "I", "L": "I", "S": "5", "5": "S", "B": "8", "8": "B", "E": "F", "F": "E", "U": "V", "V": "U",
        "D": "O", "C": "G", "G": "C", "P": "R", "R": "P", "M": "N", "N": "M", "H": "N", "A": "4", "4": "A", "Z": "2", "2": "Z", "T": "7", "Q": "O"}
CONF_ALPHA = "OQDCGBE8FPRS5Z2UVHNMIT1"


def make_strings(n: int, rng: np.random.Generator) -> list[str]:
    out = []
    for i in range(n):
        if i % 2 == 0:
            out.append(WORDS[(i // 2) % len(WORDS)])
        else:
            out.append("".join(rng.choice(list(CONF_ALPHA), size=int(rng.integers(4, 8)))))
    return out


def edit_string(s: str, rng: np.random.Generator) -> str:
    pos = [i for i, c in enumerate(s) if c in CONF]
    i = int(rng.choice(pos)) if pos else int(rng.integers(len(s)))
    return s[:i] + CONF.get(s[i], "X" if s[i] != "X" else "Y") + s[i + 1:]


def layout(s: str, rng: np.random.Generator) -> dict:
    bg1 = rng.integers(25, 230, 3)
    bg2 = np.clip(bg1 + rng.integers(-45, 46, 3), 0, 255)
    lum = float(bg1.mean())
    fg = np.array([20, 20, 20]) + rng.integers(0, 40, 3) if lum > 128 else np.array([215, 215, 215]) + rng.integers(0, 40, 3)
    px = 20
    for px in range(20, 200):  # largest font so that the string is <= 80 % of the canvas width
        w = ImageFont.truetype(FONT, px).getbbox(s)[2]
        if w > 0.8 * CANVAS:
            break
    return {"bg1": bg1.tolist(), "bg2": bg2.tolist(), "fg": fg.tolist(), "px": max(px - 2, 20),
            "dx": int(rng.integers(-10, 11)), "dy": int(rng.integers(-30, 31))}


def render(s: str, lay: dict) -> np.ndarray:
    t = np.linspace(0, 1, CANVAS, dtype=np.float32)
    grad = (t[:, None] + t[None, :]) / 2
    bg = np.asarray(lay["bg1"], np.float32) * (1 - grad[..., None]) + np.asarray(lay["bg2"], np.float32) * grad[..., None]
    im = Image.fromarray(np.clip(bg, 0, 255).astype(np.uint8))
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, lay["px"])
    d.text((CANVAS / 2 + lay["dx"], CANVAS / 2 + lay["dy"]), s, font=f, fill=tuple(lay["fg"]), anchor="mm")
    return np.asarray(im)


def degrade(a: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "blur":  # x4 bicubic down -> up : what a PSNR-oriented SR output looks like
        x = torch.from_numpy(a).permute(2, 0, 1).float().div(255)[None]
        y = bicubic_up(bicubic_down(x))
        return y[0].clamp(0, 1).mul(255).round().byte().permute(1, 2, 0).numpy()
    if kind == "jpeg":
        buf = io.BytesIO(); Image.fromarray(a).save(buf, "JPEG", quality=50); buf.seek(0)
        return np.asarray(Image.open(buf).convert("RGB"))
    if kind == "noise":
        return np.clip(np.rint(a.astype(np.float32) + rng.normal(0, 10, a.shape)), 0, 255).astype(np.uint8)
    raise ValueError(kind)


def build_probe(n_text=30, n_nat=20, seed=20261211):
    rng = np.random.default_rng(seed)
    strings = make_strings(n_text, rng)
    nat_files = []
    for ds in ("bsd100", "urban100", "div2k_val"):
        fs = list_images(DATA / ds / "HR")
        nat_files += [fs[i] for i in range(5, len(fs) - 5, max(1, (len(fs) - 10) // 8))][: (n_nat + 2) // 3 + 1]
    nat_files = nat_files[:n_nat + 3]
    def crop(p):
        a = np.asarray(Image.open(p).convert("RGB")); h, w = a.shape[:2]
        t, l = (h - CANVAS) // 2, (w - CANVAS) // 2
        return a[t:t + CANVAS, l:l + CANVAS]
    nat = [crop(p) for p in nat_files]
    nat = [a for a in nat if a.shape[:2] == (CANVAS, CANVAS)][:n_nat + 1]
    items = []  # dict(base_type, base_id, split, kind(label name), deg, ref, cand, label)
    for i, s in enumerate(strings):
        lay = layout(s, rng)
        ref = render(s, lay)
        s_edit = edit_string(s, rng)
        other = strings[(i + 7) % n_text]
        if other == s:
            other = strings[(i + 3) % n_text]
        e_img, o_img = render(s_edit, lay), render(other, layout(other, rng))
        split = "dev" if i < n_text // 3 else "test"
        for deg in ("blur", "jpeg", "noise"):
            r2 = np.random.default_rng(seed + 100 * i + {"blur": 0, "jpeg": 1, "noise": 2}[deg])
            for kind, img, lab in (("pos", ref, 1), ("neg_edit", e_img, 0), ("neg_other", o_img, 0)):
                items.append(dict(base="text", id=i, split=split, kind=kind, deg=deg, ref=ref, cand=degrade(img, deg, r2), label=lab, meta=f"{s}->{s_edit if kind == 'neg_edit' else (other if kind == 'neg_other' else s)}"))
    for i in range(n_nat):
        ref, oth = nat[i], nat[i + 1]
        patch = ref.copy(); y, x = 80, 100
        patch[y:y + 96, x:x + 96] = oth[y:y + 96, x:x + 96]
        split = "dev" if i < n_nat // 3 else "test"
        for deg in ("blur", "jpeg", "noise"):
            r2 = np.random.default_rng(seed + 5000 + 100 * i + {"blur": 0, "jpeg": 1, "noise": 2}[deg])
            for kind, img, lab in (("pos", ref, 1), ("neg_patch", patch, 0), ("neg_other", oth, 0)):
                items.append(dict(base="nat", id=i, split=split, kind=kind, deg=deg, ref=ref, cand=degrade(img, deg, r2), label=lab, meta=""))
    return items


def evaluate(judge, items, symmetric=False, bs=16):
    p = np.zeros(len(items)); mass = np.zeros(len(items))
    for i in range(0, len(items), bs):
        ch = items[i:i + bs]
        pp, mm = judge.p_same_batch([c["ref"] for c in ch], [c["cand"] for c in ch], symmetric=symmetric, return_mass=True)
        p[i:i + len(ch)], mass[i:i + len(ch)] = pp, mm
    return p, mass


def summarise(items, p, mass) -> dict:
    out = {"n": len(items), "mean_mass_on_yes_no": float(mass.mean())}
    lab = np.array([c["label"] for c in items])
    def auc(mask_pos, mask_neg):
        m = mask_pos | mask_neg
        return float(roc_auc_score(lab[m], p[m])) if m.sum() and lab[m].min() != lab[m].max() else None
    kinds = np.array([c["kind"] for c in items]); base = np.array([c["base"] for c in items]); deg = np.array([c["deg"] for c in items])
    out["mean_p_by_kind"] = {f"{b}/{k}": float(p[(base == b) & (kinds == k)].mean()) for b in ("text", "nat") for k in np.unique(kinds[base == b])}
    out["auroc_overall"] = auc(lab == 1, lab == 0)
    for b in ("text", "nat"):
        for k in np.unique(kinds[base == b]):
            if k != "pos":
                out[f"auroc_{b}_pos_vs_{k}"] = auc((base == b) & (kinds == "pos"), (base == b) & (kinds == k))
    for d in ("blur", "jpeg", "noise"):
        out[f"auroc_text_pos_vs_edit_{d}"] = auc((base == "text") & (kinds == "pos") & (deg == d), (base == "text") & (kinds == "neg_edit") & (deg == d))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-prefix", default="vlm_iqa_judge")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--prompts", default="v1,v2,v3,v4,v5")
    ap.add_argument("--min-sides", default="0,512", help="comma list; 0 = no upscaling, 512 = upscale 256x256 probes 2x before the LMM")
    ap.add_argument("--baseline", default="v3:0", help="prompt:min_side also reported on test for comparison")
    a = ap.parse_args()
    import transformers, vlm_iqa
    items = build_probe()
    dev = [c for c in items if c["split"] == "dev"]; test = [c for c in items if c["split"] == "test"]
    print(f"probe: {len(items)} pairs (dev {len(dev)}, test {len(test)})", flush=True)
    res = {"meta": {"transformers": transformers.__version__, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "date": time.strftime("%F %T")},
           "n_pairs": {"all": len(items), "dev": len(dev), "test": len(test)}, "dev": {}, "test": {}}
    judge = vlm_iqa.PairJudge(a.device, prompt=a.prompts.split(",")[0])
    judge.batch_size = 8
    res["meta"]["judge_info"] = {k: v for k, v in judge.info().items() if k not in ("text", "question", "prompt_id", "min_side")}
    res["meta"]["prompts"] = {k: v for k, v in judge.PROMPTS.items()}
    best, best_crit = None, -1
    for pid in a.prompts.split(","):
        for ms in [int(x) for x in a.min_sides.split(",")]:
            judge.set_prompt(pid); judge.min_side = ms or None
            t0 = time.time(); p, m = evaluate(judge, dev); dt = time.time() - t0
            s = summarise(dev, p, m); s["sec_per_pair"] = dt / len(dev); res["dev"][f"{pid}:{ms}"] = s
            crit = float(np.mean([s["auroc_text_pos_vs_neg_edit"], s["auroc_nat_pos_vs_neg_patch"]]))
            s["selection_criterion_mean_of(text_edit,nat_patch)"] = crit
            print(f"[dev {pid} min_side={ms:3d}] AUROC overall {s['auroc_overall']:.3f}  text:edit {s['auroc_text_pos_vs_neg_edit']:.3f}  text:other {s['auroc_text_pos_vs_neg_other']:.3f}  "
                  f"nat:patch {s['auroc_nat_pos_vs_neg_patch']:.3f}  nat:other {s['auroc_nat_pos_vs_neg_other']:.3f}  mass {s['mean_mass_on_yes_no']:.3f}  crit {crit:.3f}  ({dt:.0f}s)", flush=True)
            if crit > best_crit:
                best, best_crit = (pid, ms), crit
    res["chosen_config_by_dev"] = {"prompt": best[0], "min_side": best[1]}
    configs = [("chosen", best)]
    bp, bms = a.baseline.split(":")
    if (bp, int(bms)) != best:
        configs.append(("baseline", (bp, int(bms))))
    for tag, (pid, ms) in configs:
        judge.set_prompt(pid); judge.min_side = ms or None
        for sym in (False, True):
            t0 = time.time(); p, m = evaluate(judge, test, symmetric=sym); dt = time.time() - t0
            s = summarise(test, p, m); s["sec_per_pair"] = dt / len(test); key = f"{tag}={pid}:{ms}{'_symmetric' if sym else ''}"; res["test"][key] = s
            print(f"[test {key}] AUROC overall {s['auroc_overall']:.3f}  text:edit {s['auroc_text_pos_vs_neg_edit']:.3f}  text:other {s['auroc_text_pos_vs_neg_other']:.3f}  "
                  f"nat:patch {s['auroc_nat_pos_vs_neg_patch']:.3f}  nat:other {s['auroc_nat_pos_vs_neg_other']:.3f}  mean_p {s['mean_p_by_kind']}", flush=True)
            if tag == "chosen" and not sym:
                rows = ["base,id,kind,deg,label,p_same,mass,meta"] + [f"{c['base']},{c['id']},{c['kind']},{c['deg']},{c['label']},{pp:.5f},{mm:.4f},{c['meta']}" for c, pp, mm in zip(test, p, m)]
                (RESULTS / f"{a.out_prefix}_test_pairs.csv").write_text("\n".join(rows) + "\n")
    judge.set_prompt(best[0]); judge.min_side = best[1] or None
    ids = [c for c in test if c["kind"] == "pos" and c["deg"] == "blur"][:16]
    pid_, _ = judge.p_same_batch([c["ref"] for c in ids], [c["ref"] for c in ids], return_mass=True)
    res["identity_pairs_mean_p"] = float(np.mean(pid_))
    print("identity pairs mean p_same", res["identity_pairs_mean_p"])
    (RESULTS / f"{a.out_prefix}_validation.json").write_text(json.dumps(res, indent=1, default=float))
    print("wrote", RESULTS / f"{a.out_prefix}_validation.json")


if __name__ == "__main__":
    main()
