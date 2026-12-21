"""human_data_verify.py -- integrity checks + summary tables + MOS-distribution figure for the human-rated SR data.

Writes
  results/human_data_integrity.csv   per dataset/component: expected vs found vs decodable files, size consistency
  results/human_data_summary.csv     per (dataset, group, split): n, contents, MOS stats  (+ dataset level rows)
  figures/human_mos_dist.{png,pdf}   MOS distribution per SR family per dataset (own x-scale per panel)
  results/human_data_smoke_psnr.csv  loader smoke test: SRCC(PSNR_y, MOS) per dataset / group (NOT a result of the study)

Usage:  python -I human_data_verify.py [integrity] [summary] [figure] [smoke]      (no argument = all)
"""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import os
import numpy as np
import pandas as pd
from multiprocessing import Pool
from PIL import Image

import human_data as hd

REV = pathlib.Path(__file__).resolve().parent.parent
RES, FIG = REV / "results", REV / "figures"


# ------------------------------------------------------------------------------------------------------------------
def _decode(p):
    try:
        with Image.open(p) as im:
            im.load()
            return p, im.size[0], im.size[1], im.mode, ""
    except Exception as e:  # noqa: BLE001
        return p, -1, -1, "", repr(e)


def decode_all(paths, workers=12):
    paths = sorted(set(map(str, paths)))
    with Pool(workers) as pool:
        res = pool.map(_decode, paths, chunksize=16)
    return pd.DataFrame(res, columns=["path", "w", "h", "mode", "err"])


def integrity():
    rows = []

    def add(dataset, comp, expected, paths, extra=""):
        paths = [p for p in paths if p is not None]
        found = sum(os.path.exists(p) for p in paths)
        d = decode_all([p for p in paths if os.path.exists(p)])
        rows.append(dict(dataset=dataset, component=comp, expected=expected, listed=len(set(paths)), found=found,
                         decoded_ok=int((d.err == "").sum()), failed=int((d.err != "").sum()),
                         size_min=f"{d.w.min()}x{d.h.min()}" if len(d) else "", size_max=f"{d.w.max()}x{d.h.max()}" if len(d) else "",
                         notes=extra))
        return d

    # SRIQA-Bench
    s = hd.load_sriqa_bench(include_gt=True)
    add("sriqa_bench", "SR+GT images", 1100, s.dist_path.tolist())
    add("sriqa_bench", "LR images", 100, s.lr_path.unique().tolist())
    pr = hd.load_sriqa_pairs()
    rows.append(dict(dataset="sriqa_bench", component="pair labels (rows)", expected=55000, listed=len(pr), found=len(pr), decoded_ok=len(pr),
                     failed=55000 - len(pr), size_min="", size_max="", notes="4 label files are empty in the release; 3,126 rows are 'Similar'"))
    # PIPAL
    p = hd.load_pipal()
    d = add("pipal", "SR-related distorted (types 0-3)", 12400, p.dist_path.tolist(), "288x288 BMP expected")
    add("pipal", "reference crops", 200, p.ref_path.unique().tolist(), "288x288 BMP expected")
    # RQI
    r = hd.load_rqi(include_gt=True)
    add("rqi", "SR outputs", 2051, r[~r.is_gt].dist_path.tolist())
    add("rqi", "GT images", 293, r[r.is_gt].dist_path.tolist(), "DRealSR GT = x4 test HR centre-cropped (W/2 x H/2)")
    # same size GT vs outputs
    sz = decode_all(r.dist_path.dropna().tolist()).set_index("path")
    bad = 0
    for cid, g in r[~r.is_gt].groupby("content_id"):
        gs = sz.loc[g.ref_path.iloc[0], ["w", "h"]].tolist()
        for pth in g.dist_path:
            if sz.loc[pth, ["w", "h"]].tolist() != gs:
                bad += 1
    rows.append(dict(dataset="rqi", component="GT size == SR size", expected=2051, listed=2051, found=2051 - bad, decoded_ok=2051 - bad,
                     failed=bad, size_min="", size_max="", notes="pixel alignment is a separate issue (see results/human_rqi_gt_shift*.csv)"))
    # DISRQAD
    try:
        q = hd.load_disrqad()
        dq = add("disrqad", "SR images (subset)", len(q), q.dist_path.tolist())
        add("disrqad", "LR images (subset)", q.lr_path.nunique(), q.lr_path.unique().tolist())
        # SR size must equal LR size * sr_scale/lr_scale-factor consistency
        lrsz = decode_all(q.lr_path.unique().tolist()).set_index("path")
        srsz = dq.set_index("path")
        mism = 0
        for rr in q.itertuples():
            lw, lh = lrsz.loc[rr.lr_path, ["w", "h"]]
            sw, sh = srsz.loc[rr.dist_path, ["w", "h"]]
            if (sw, sh) != (lw * rr.sr_scale, lh * rr.sr_scale):
                mism += 1
        rows.append(dict(dataset="disrqad", component="SR size == LR size x SR scale", expected=len(q), listed=len(q), found=len(q) - mism,
                         decoded_ok=len(q) - mism, failed=mism, size_min="", size_max="", notes=""))
    except Exception as e:  # noqa: BLE001
        rows.append(dict(dataset="disrqad", component="load", expected=0, listed=0, found=0, decoded_ok=0, failed=-1, notes=repr(e)))
    # Ma 2017
    m = hd.load_ma2017()
    add("ma2017", "SR images", 1620, m.dist_path.tolist(), "BSD200 crops, ~480x320 (portrait or landscape)")
    out = pd.DataFrame(rows)
    out.to_csv(RES / "human_data_integrity.csv", index=False)
    print(out.to_string())
    return out


# ------------------------------------------------------------------------------------------------------------------
def all_frames():
    fr = {
        "sriqa_bench": hd.load_sriqa_bench(include_gt=True),
        "rqi": hd.load_rqi(include_gt=True),
        "pipal": hd.load_pipal(),
        "disrqad": hd.load_disrqad(),
        "ma2017": hd.load_ma2017(),
    }
    return fr


def summary():
    fr = all_frames()
    rows = []
    for name, df in fr.items():
        for split in ("all", "dev", "test"):
            d = df if split == "all" else df[df.split == split]
            for grp, g in list(d.groupby("group")) + [("ALL_SR", d[d.group != "reference"])]:
                rows.append(dict(dataset=name, split=split, group=grp, n_images=len(g), n_contents=g.content_id.nunique(),
                                 n_methods=g.method.nunique(), mos_mean=g.mos.mean(), mos_sd=g.mos.std(), mos_min=g.mos.min(),
                                 mos_p25=g.mos.quantile(.25), mos_median=g.mos.median(), mos_p75=g.mos.quantile(.75), mos_max=g.mos.max(),
                                 mos_scale=g.mos_scale.iloc[0], n_with_ref=int(g.ref_path.notna().sum()),
                                 methods=";".join(sorted(g.method.unique()))[:200] if g.method.nunique() <= 30 else f"{g.method.nunique()} methods"))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "human_data_summary.csv", index=False, float_format="%.4f")
    print(out[out.split == "all"][["dataset", "group", "n_images", "n_contents", "n_methods", "mos_mean", "mos_sd", "n_with_ref"]].to_string())
    # split balance table
    bal = []
    for name, df in fr.items():
        d = df[df.group != "reference"]
        t = d.groupby(["group", "split"]).agg(n=("mos", "size"), mos_mean=("mos", "mean")).unstack("split")
        sh = (t["n"].div(t["n"].sum(axis=1), axis=0))
        for grp in t.index:
            bal.append(dict(dataset=name, group=grp, n_dev=int(t.loc[grp, ("n", "dev")]), n_test=int(t.loc[grp, ("n", "test")]),
                            dev_share=float(sh.loc[grp, "dev"]), mos_mean_dev=float(t.loc[grp, ("mos_mean", "dev")]),
                            mos_mean_test=float(t.loc[grp, ("mos_mean", "test")])))
    bal = pd.DataFrame(bal)
    bal.to_csv(RES / "human_data_split_balance.csv", index=False, float_format="%.4f")
    print(bal.to_string())
    return out


# ------------------------------------------------------------------------------------------------------------------
def figure():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fr = all_frames()
    INK, INK2, GRID, SURF = "#191919", "#666666", "#e7e7e7", "#ffffff"
    COL = {"psnr_oriented": "#257de0", "gan": "#f47230", "diffusion": "#00b894", "other": "#8a8a8a", "reference": "#191919"}
    NAME = {"psnr_oriented": "PSNR-oriented", "gan": "GAN", "diffusion": "diffusion", "other": "other / classical", "reference": "GT (rated)"}
    ORDER = ["psnr_oriented", "gan", "diffusion", "other", "reference"]
    titles = {
        "sriqa_bench": "SRIQA-Bench (full-ref; per-content 0-100)",
        "rqi": "RQI user study (full-ref; Thurstone z)",
        "pipal": "PIPAL train, SR types (full-ref; Elo)",
        "disrqad": "DISRQAD subset (no-ref; MOS 1-5)",
        "ma2017": "Ma et al. 2017 (no-ref; MOS 0-10)",
    }
    xlabels = {
        "sriqa_bench": "MOS, 0-100 per content (higher = better)",
        "rqi": "Thurstone z, zero-mean per content (higher = better)",
        "pipal": "Elo score (higher = better)",
        "disrqad": "MOS, 1-5 (higher = better)",
        "ma2017": "MOS, 0-10 (higher = better)",
    }
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": "#c2c2c2", "axes.linewidth": 1.0,
                         "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK})
    fig, axes = plt.subplots(2, 3, figsize=(13.0, 6.6), facecolor=SURF)
    axes = axes.ravel()
    rng = np.random.RandomState(0)
    for ax, (name, df) in zip(axes, fr.items()):
        ax.set_facecolor(SURF)
        groups = [g for g in ORDER if g in set(df.group)]
        for i, g in enumerate(groups):
            v = df.loc[df.group == g, "mos"].to_numpy()
            y = len(groups) - 1 - i
            # raw points: faint jittered strip (at most 600 per row)
            vs = v if len(v) <= 600 else rng.choice(v, 600, replace=False)
            ax.scatter(vs, y + rng.uniform(-0.28, 0.28, len(vs)), s=5, color=COL[g], alpha=0.18, linewidths=0, zorder=1)
            q05, q25, q50, q75, q95 = np.percentile(v, [5, 25, 50, 75, 95])
            ax.plot([q05, q95], [y, y], color=COL[g], lw=2, solid_capstyle="round", zorder=2)
            ax.plot([q25, q75], [y, y], color=COL[g], lw=7, solid_capstyle="butt", zorder=3)
            ax.scatter([q50], [y], s=46, color=COL[g], edgecolor=SURF, linewidth=2, zorder=4)
            ax.text(1.005, y, f"n={len(v):,}", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=7.5, color=INK2)
        ax.set_yticks(range(len(groups)))
        ax.set_yticklabels([NAME[g] for g in groups[::-1]])
        ax.set_ylim(-0.7, len(groups) - 0.3)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.set_title(titles[name], loc="left", fontsize=9.5, color=INK)
        ax.set_xlabel(xlabels[name])
    ax = axes[5]
    ax.axis("off")
    handles = [Line2D([0], [0], marker="o", color="none", markerfacecolor=COL[g], markeredgecolor=SURF, markersize=9, label=NAME[g]) for g in ORDER]
    ax.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 1.0), frameon=False, fontsize=9, title="SR family", title_fontsize=9,
              alignment="left")
    import textwrap
    note = ("Mark: bar = interquartile range, thin line = 5-95 %, dot = median; faint dots = raw scores "
            "(random subset, at most 600 per row).\n"
            "Every panel has its own score scale, so panels are NOT comparable. SRIQA-Bench and RQI scores are normalised within "
            "each content: only differences inside a content carry meaning.\n"
            "'other / classical' = pre-GAN methods or methods whose family is not stated by the source. "
            "GT = ground-truth images rated as candidates.")
    ax.text(0.0, 0.40, "\n".join(textwrap.fill(t, 47) for t in note.split("\n")), transform=ax.transAxes, fontsize=7.8, color=INK2, va="top")
    fig.suptitle("Human quality scores of super-resolution outputs, by SR family and dataset", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / "human_mos_dist.png", dpi=200, facecolor=SURF)
    fig.savefig(FIG / "human_mos_dist.pdf", facecolor=SURF)
    print("saved", FIG / "human_mos_dist.png")


# ------------------------------------------------------------------------------------------------------------------
def _y(a):
    a = a.astype(np.float64) / 255.0
    return 16 / 255 + (65.481 * a[..., 0] + 128.553 * a[..., 1] + 24.966 * a[..., 2]) / 255


def _psnr_pair(args):
    ref, dist = args
    try:
        R = np.asarray(Image.open(ref).convert("RGB"))
        D = np.asarray(Image.open(dist).convert("RGB"))
        if R.shape != D.shape:
            return np.nan
        mse = np.mean((_y(R) - _y(D)) ** 2)
        return 10 * np.log10(1 / mse) if mse > 0 else np.nan
    except Exception:  # noqa: BLE001
        return np.nan


def smoke():
    """SRCC(PSNR_y, MOS) -- loader smoke test on the two datasets with small images (no metric of the study)."""
    from scipy.stats import spearmanr
    rows = []
    for name, df in (("sriqa_bench", hd.load_sriqa_bench()), ("pipal", hd.load_pipal())):
        with Pool(12) as pool:
            df["psnr_y"] = pool.map(_psnr_pair, list(zip(df.ref_path, df.dist_path)), chunksize=32)
        for grp, g in list(df.groupby("group")) + [("ALL_SR", df)]:
            g = g.dropna(subset=["psnr_y"])
            # pooled and mean-per-content SRCC
            pooled = spearmanr(g.psnr_y, g.mos)[0]
            per = [spearmanr(c.psnr_y, c.mos)[0] for _, c in g.groupby("content_id") if len(c) > 2 and c.psnr_y.nunique() > 1 and c.mos.nunique() > 1]
            rows.append(dict(dataset=name, group=grp, n=len(g), srcc_pooled=pooled, srcc_mean_per_content=float(np.mean(per)) if per else np.nan,
                             n_contents=len(per)))
    out = pd.DataFrame(rows)
    out.to_csv(RES / "human_data_smoke_psnr.csv", index=False, float_format="%.4f")
    print(out.to_string())
    return out


if __name__ == "__main__":
    todo = sys.argv[1:] or ["integrity", "summary", "figure", "smoke"]
    for t in todo:
        print("=" * 30, t)
        globals()[t]()
