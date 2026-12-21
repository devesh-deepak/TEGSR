"""human_rqi_align.py -- estimate the translation between the GT and the SR outputs of the RQI study data.

Finding that motivates this script (see docs/human_data_report.md): the DIV2K part of the RQI data is NOT pixel
aligned with the DIV2K ground truth (content dependent shifts of up to tens of pixels, identical for all 7 SR
models of a content), RealSR / DRealSR (after centre-cropping the DRealSR x4 HR to the SR output size) are aligned.

Convention:  dist[y + dy, x + dx] ~= ref[y, x]   (the SR image content is displaced by (dx, dy) w.r.t. the GT).
Aligned crops:  see `human_data.aligned_pair`.

Usage:  python -I human_rqi_align.py            -> results/human_rqi_gt_shift.csv
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
from multiprocessing import Pool
from PIL import Image

from human_data import RQI_METHODS, load_rqi

OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "human_rqi_gt_shift.csv"            # per content
OUT_M = pathlib.Path(__file__).resolve().parent.parent / "results" / "human_rqi_gt_shift_by_method.csv"  # per (content, method)


def _y(img: Image.Image) -> np.ndarray:
    a = np.asarray(img.convert("RGB"), dtype=np.float64) / 255.0
    return 16 / 255 + (65.481 * a[..., 0] + 128.553 * a[..., 1] + 24.966 * a[..., 2]) / 255


def estimate_shift(ref_y: np.ndarray, dist_y: np.ndarray, crop: int = 768, max_shift: int = 64):
    """Phase correlation of gradient magnitudes on a centre window.  Returns (dx, dy, peak) with
    dist[y+dy, x+dx] ~= ref[y, x]."""
    h, w = ref_y.shape
    ch, cw = min(h, crop), min(w, crop)
    t, l = (h - ch) // 2, (w - cw) // 2

    def hp(a):
        a = a[t:t + ch, l:l + cw]
        gx = np.diff(a, axis=1)[:-1, :]
        gy = np.diff(a, axis=0)[:, :-1]
        g = np.hypot(gx, gy)
        g = g - g.mean()
        win = np.outer(np.hanning(g.shape[0]), np.hanning(g.shape[1]))
        return g * win

    g, s = hp(ref_y), hp(dist_y)
    F = np.conj(np.fft.fft2(g)) * np.fft.fft2(s)
    cc = np.fft.ifft2(F / (np.abs(F) + 1e-9)).real
    cc = np.fft.fftshift(cc)
    cy, cx = np.array(cc.shape) // 2
    win = cc[cy - max_shift:cy + max_shift + 1, cx - max_shift:cx + max_shift + 1]
    iy, ix = np.unravel_index(np.argmax(win), win.shape)
    return int(ix - max_shift), int(iy - max_shift), float(win[iy, ix])


def _job(args):
    cid, ref, dists = args
    G = _y(Image.open(ref))
    out = []
    for m, p in dists:
        S = _y(Image.open(p))
        dx, dy, pk = estimate_shift(G, S)
        out.append((cid, m, dx, dy, pk))
    return out


def main():
    df = load_rqi(require_ref=True)
    jobs = []
    for cid, g in df.groupby("content_id"):
        jobs.append((cid, g.ref_path.iloc[0], list(zip(g.method, g.dist_path))))
    with Pool(8) as pool:
        res = pool.map(_job, jobs, chunksize=2)
    r = pd.DataFrame([x for rs in res for x in rs], columns=["content_id", "method", "dx", "dy", "peak"])
    OUT_M.parent.mkdir(exist_ok=True)
    r.to_csv(OUT_M, index=False)
    agg = r.groupby("content_id").agg(dx=("dx", "median"), dy=("dy", "median"), dx_spread=("dx", lambda s: s.max() - s.min()),
                                      dy_spread=("dy", lambda s: s.max() - s.min()), peak_med=("peak", "median")).reset_index()
    agg["dx"] = agg["dx"].round().astype(int)
    agg["dy"] = agg["dy"].round().astype(int)
    agg["source"] = agg.content_id.str.split("/").str[0]
    agg["aligned_zero"] = (agg.dx == 0) & (agg.dy == 0)
    agg["consistent"] = (agg.dx_spread <= 2) & (agg.dy_spread <= 2)
    OUT.parent.mkdir(exist_ok=True)
    agg.to_csv(OUT, index=False)
    print(agg.groupby("source").agg(n=("dx", "size"), zero_shift=("aligned_zero", "sum"), consistent=("consistent", "sum"),
                                    max_abs_dx=("dx", lambda s: int(s.abs().max())), max_abs_dy=("dy", lambda s: int(s.abs().max())),
                                    med_abs_dx=("dx", lambda s: float(s.abs().median())), med_abs_dy=("dy", lambda s: float(s.abs().median()))))
    print("wrote", OUT)


if __name__ == "__main__":
    main()
