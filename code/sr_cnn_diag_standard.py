"""sr_cnn_diag_standard.py -- explain residual PSNR gaps between Protocol v1 and the usual published protocol (SR-CNN agent).

Uses the Set5/Set14/BSD100/Urban100 x4 files of jbhuang0604/SelfExSR (data/<ds>/image_SRF_4/img_XXX_SRF_4_{HR,LR}.png;
HR = mod-4 cropped original, LR = MATLAB imresize-bicubic of it), downloaded into a scratch dir by the caller, and reports
Y-PSNR/SSIM (4-px shave) for each model under

    A  "MATLAB protocol": official MATLAB LR  -> SR,  full-size HR (mod-4 crop, no 512 cap)
    B  "our LR":          srq_common.make_lr(HR_mod4) -> SR,  full-size HR              (isolates LR generation: A vs B)
    (Protocol v1 = B + 512-px centre-crop; it comes from sr_cnn_eval_sanity.py       (isolates the crop:  B vs v1))

and the pixel-level mismatch between our LR and the MATLAB LR.  It also evaluates two bicubic baselines
(torch a=-0.75 and a MATLAB-like a=-0.5 cubic kernel) to show where the bicubic offset comes from.

    python -I sr_cnn_diag_standard.py --selfexsr-dir DIR [--models ...] [--datasets Set5 Set14 ...] [--out-csv F]
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from PIL import Image

import srq_common as C
import sr_cnn_models as M
from sr_cnn_eval_sanity import ssim_y
from sr_cnn_models import matlab_resize


def q8(x: torch.Tensor) -> torch.Tensor:
    return C.quantize(x.clamp(0, 1))


def load_pairs(root: Path, ds: str):
    hr = sorted((root / ds).glob("img_*_SRF_4_HR.png"))
    return [(h, h.with_name(h.name.replace("_HR.png", "_LR.png"))) for h in hr if h.with_name(h.name.replace("_HR.png", "_LR.png")).exists()]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--selfexsr-dir", required=True)
    ap.add_argument("--models", nargs="+", default=["bicubic", "rrdb_psnr", "edsr", "swinir_cls", "hat_l", "swin2sr_cls",
                                                    "esrgan", "realesrgan", "swinir_gan", "bsrgan"])
    ap.add_argument("--datasets", nargs="+", default=["Set5", "Set14", "BSD100", "Urban100"])
    ap.add_argument("--out-csv", default=str(C.RESULTS / "sr_cnn_diag_standard.csv"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--variants", nargs="+", default=["A", "B"], choices=["A", "B"], help="A = MATLAB LR, B = our make_lr")
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device(a.device)
    root = Path(a.selfexsr_dir)

    rows = []
    # --- LR-generation mismatch (independent of any model) ---
    lr_stats = {}
    for ds in a.datasets:
        pairs = load_pairs(root, ds)
        diffs, frac, psn, ref_psn, ref_frac = [], [], [], [], []
        for hp, lp in pairs:
            hr = C.load_rgb(hp)
            lr_m = C.load_rgb(lp)                                   # official MATLAB LR
            lr_t = C.make_lr(hr)                                    # ours (torch antialiased bicubic)
            lr_r = q8(matlab_resize(hr, 1, 4).float())              # our MATLAB re-implementation (a=-0.5)
            d = (lr_t - lr_m).abs() * 255
            diffs.append(d.max().item()); frac.append((d > 0.5).float().mean().item())
            mse = ((lr_t.double() - lr_m.double()) ** 2).mean().item()
            psn.append(10 * np.log10(1 / mse) if mse > 0 else 99.0)
            d2 = (lr_r - lr_m).abs() * 255
            ref_frac.append((d2 > 0.5).float().mean().item())
            mse2 = ((lr_r.double() - lr_m.double()) ** 2).mean().item()
            ref_psn.append(10 * np.log10(1 / mse2) if mse2 > 0 else 99.0)
        lr_stats[ds] = dict(n=len(pairs), max_abs_diff_8bit=float(np.max(diffs)) if diffs else np.nan,
                            frac_px_differing=float(np.mean(frac)) if frac else np.nan,
                            psnr_ours_vs_matlab_lr=float(np.mean(psn)) if psn else np.nan,
                            frac_px_differing_reimpl=float(np.mean(ref_frac)) if ref_frac else np.nan,
                            psnr_reimpl_vs_matlab_lr=float(np.mean(ref_psn)) if ref_psn else np.nan)
        print("LR mismatch", ds, lr_stats[ds], flush=True)

    for mid in a.models:
        model = M.load_model(mid, dev)
        for ds in a.datasets:
            pairs = load_pairs(root, ds)
            acc = {t: [] for t in a.variants}
            for hp, lp in pairs:
                hr = C.load_rgb(hp)
                for tag in a.variants:
                    lr = C.load_rgb(lp) if tag == "A" else C.make_lr(hr)
                    sr = q8(model(lr.to(dev)).cpu())
                    acc[tag].append((C.psnr_db(sr, hr), ssim_y(sr, hr)))
            msg = f"{mid:12s} {ds:9s}"
            for tag in a.variants:
                v = np.array(acc[tag]) if acc[tag] else np.full((1, 2), np.nan)
                rows.append(dict(model=mid, dataset=ds, lr_source={"A": "matlab_official", "B": "torch_make_lr"}[tag],
                                 n=len(acc[tag]), psnr_y=float(v[:, 0].mean()), ssim_y=float(v[:, 1].mean())))
                msg += f"  {tag}: {rows[-1]['psnr_y']:.3f}/{rows[-1]['ssim_y']:.4f}"
            print(msg + f"  n={rows[-1]['n']}", flush=True)
        del model
        torch.cuda.empty_cache()

    # --- bicubic baselines (kernel a=-0.75 [torch] vs a=-0.5 [MATLAB]) ---
    for ds in a.datasets:
        pairs = load_pairs(root, ds)
        for name, fn in (("bicubic_torch_a-0.75", lambda lr: C.bicubic_up(lr)),
                         ("bicubic_matlab_a-0.5", lambda lr: matlab_resize(lr, 4, 1).float().clamp(0, 1))):
            for tag in a.variants:
                vals = []
                for hp, lp in pairs:
                    hr = C.load_rgb(hp)
                    lr = C.load_rgb(lp) if tag == "A" else C.make_lr(hr)
                    sr = q8(fn(lr))
                    vals.append((C.psnr_db(sr, hr), ssim_y(sr, hr)))
                v = np.array(vals)
                rows.append(dict(model=name, dataset=ds, lr_source={"A": "matlab_official", "B": "torch_make_lr"}[tag],
                                 n=len(vals), psnr_y=float(v[:, 0].mean()), ssim_y=float(v[:, 1].mean())))
                print(f"{name:22s} {ds:9s} {tag} {rows[-1]['psnr_y']:.3f}/{rows[-1]['ssim_y']:.4f}", flush=True)

    out = Path(a.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "dataset", "lr_source", "n", "psnr_y", "ssim_y"])
        w.writeheader()
        w.writerows(rows)
    lr_out = out.with_name(out.stem + "_lr_mismatch.csv")
    with open(lr_out, "w", newline="") as f:
        w = csv.writer(f)
        keys = ["dataset", "n", "max_abs_diff_8bit", "frac_px_differing", "psnr_ours_vs_matlab_lr",
                "frac_px_differing_reimpl", "psnr_reimpl_vs_matlab_lr"]
        w.writerow(keys)
        for ds, s in lr_stats.items():
            w.writerow([ds] + [s[k] for k in keys[1:]])
    print("wrote", out, lr_out)


if __name__ == "__main__":
    main()
