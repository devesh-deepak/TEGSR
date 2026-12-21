"""sr_cnn_report_tables.py -- render the markdown tables used in docs/sr_cnn_report.md from the result CSVs (SR-CNN agent).

    python -I sr_cnn_report_tables.py --out-dir $SCR/work/sr_cnn/tables      # one <name>.md per table, also printed
Reads results/sr_cnn_sanity_summary.csv, sr_cnn_model_table.csv, sr_cnn_diag_standard_*.csv, sr_cnn_hr_crosscheck.csv, ...

PUBLISHED = x4 Y-channel PSNR/SSIM quoted from documents read during this session:
  bicubic, EDSR, RRDB(DF2K)  : ESRGAN paper (arXiv 1809.00219) Table 2
  SwinIR (DF2K)              : SwinIR paper (arXiv 2108.10257) classical-SR table
  HAT-L (ImageNet pre-train) : HAT paper (arXiv 2205.04437) Table, row "HAT-L (dagger)"
  Swin2SR (DF2K)             : Swin2SR paper (arXiv 2209.11345) classical-SR table
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
from pathlib import Path

import pandas as pd

import srq_common as C

R = C.RESULTS
ORDER = ["bicubic", "rrdb_psnr", "edsr", "swinir_cls", "hat_l", "swin2sr_cls", "esrgan", "realesrgan", "swinir_gan", "bsrgan",
         "realesrnet", "bsrnet"]
DS = ["set5", "set14", "bsd100", "urban100", "div2k_val"]
DS_LABEL = {"set5": "Set5", "set14": "Set14", "bsd100": "BSD100", "urban100": "Urban100", "div2k_val": "DIV2K-val"}
STD = ["Set5", "Set14", "BSD100", "Urban100"]
EXP_N = {"set5": 5, "set14": 14, "bsd100": 100, "urban100": 100, "div2k_val": 100}

PUBLISHED = {
    "bicubic":     [(28.42, .8104), (26.00, .7027), (25.96, .6675), (23.14, .6577)],
    "edsr":        [(32.46, .8968), (28.80, .7876), (27.71, .7420), (26.64, .8033)],
    "rrdb_psnr":   [(32.73, .9011), (28.99, .7917), (27.85, .7455), (27.03, .8153)],
    "swinir_cls":  [(32.92, .9044), (29.09, .7950), (27.92, .7489), (27.45, .8254)],
    "hat_l":       [(33.30, .9083), (29.47, .8015), (28.09, .7551), (28.60, .8498)],
    "swin2sr_cls": [(32.92, .9039), (29.06, .7946), (27.92, .7505), (27.51, .8271)],
}


def md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out) + "\n"


def t_struct(s, models):
    t = s[s.subset == "all"].pivot(index="model", columns="dataset", values="n").reindex(models)[DS]
    rows = [[m] + [f"{int(t.loc[m, d])}/{EXP_N[d]}" for d in DS] for m in models]
    return md_table(pd.DataFrame(rows, columns=["model"] + [DS_LABEL[d] for d in DS]))


def t_psnr(s, models, subset):
    rows = []
    for m in models:
        row = [m]
        for d in DS:
            r = s[(s.model == m) & (s.dataset == d) & (s.subset == subset)].iloc[0]
            row.append(f"{r.psnr_y:.2f} / {r.ssim_y:.4f}")
        rows.append(row)
    return md_table(pd.DataFrame(rows, columns=["model"] + [DS_LABEL[d] for d in DS]))


def t_lrcons(s, models):
    rows = []
    for m in models:
        row = [m]
        for d in DS:
            r = s[(s.model == m) & (s.dataset == d) & (s.subset == "all")].iloc[0]
            row.append(f"{r.lr_cons_psnr:.2f}")
        rows.append(row)
    return md_table(pd.DataFrame(rows, columns=["model"] + [DS_LABEL[d] for d in DS]))


def load_diag():
    dg = [pd.read_csv(R / f) for f in ("sr_cnn_diag_standard_set5_set14.csv", "sr_cnn_diag_standard_bsd100_urban100.csv") if (R / f).exists()]
    return pd.concat(dg) if dg else None


def t_vs_published(s, models, d, ds):
    i = STD.index(ds)
    lds = ds.lower()
    rows = []
    for m in models:
        a = d[(d.model == m) & (d.dataset == ds) & (d.lr_source == "matlab_official")]
        b = d[(d.model == m) & (d.dataset == ds) & (d.lr_source == "torch_make_lr")]
        v1 = s[(s.model == m) & (s.dataset == lds) & (s.subset == "all")]
        pub = PUBLISHED.get(m)
        if not len(a) and pub is None:
            continue
        rows.append([m,
                     f"{pub[i][0]:.2f} / {pub[i][1]:.4f}" if pub else "-",
                     f"{a.psnr_y.iloc[0]:.3f} / {a.ssim_y.iloc[0]:.4f}" if len(a) else "n/a",
                     f"{b.psnr_y.iloc[0]:.3f} / {b.ssim_y.iloc[0]:.4f}" if len(b) else "n/a",
                     f"{v1.psnr_y.iloc[0]:.3f} / {v1.ssim_y.iloc[0]:.4f}" if len(v1) else "-",
                     (f"{a.psnr_y.iloc[0] - pub[i][0]:+.3f}" if (pub and len(a)) else "-")])
    for bb in ("bicubic_torch_a-0.75", "bicubic_matlab_a-0.5"):
        a = d[(d.model == bb) & (d.dataset == ds) & (d.lr_source == "matlab_official")]
        b = d[(d.model == bb) & (d.dataset == ds) & (d.lr_source == "torch_make_lr")]
        pub = PUBLISHED["bicubic"][i]
        if len(a):
            rows.append([bb, f"{pub[0]:.2f} / {pub[1]:.4f}", f"{a.psnr_y.iloc[0]:.3f} / {a.ssim_y.iloc[0]:.4f}",
                         f"{b.psnr_y.iloc[0]:.3f} / {b.ssim_y.iloc[0]:.4f}" if len(b) else "n/a", "-", f"{a.psnr_y.iloc[0] - pub[0]:+.3f}"])
    return md_table(pd.DataFrame(rows, columns=["model", "published", "ours-A (MATLAB LR)", "ours-B (our LR)", "ours v1 (Protocol v1)", "A - published (dB)"]))


def t_lr_mismatch():
    fs = [R / f for f in ("sr_cnn_diag_standard_set5_set14_lr_mismatch.csv", "sr_cnn_diag_standard_bsd100_urban100_lr_mismatch.csv") if (R / f).exists()]
    x = pd.concat([pd.read_csv(f) for f in fs]).round(4)
    x.columns = ["dataset", "n", "max |dLR| (8-bit levels)", "frac. pixels differing >0.5 level", "PSNR(our LR, MATLAB LR) dB",
                 "frac. differing (our MATLAB re-impl.)", "PSNR(re-impl., MATLAB LR) dB"]
    return md_table(x)


def t_pairs(s):
    """loss-only pairs: same architecture / data / degradation, different loss"""
    pairs = [("rrdb_psnr", "esrgan", "RRDBNet, bicubic LR (DF2K | DF2K+OST)"),
             ("realesrnet", "realesrgan", "RRDBNet, Real-ESRGAN degradations"),
             ("bsrnet", "bsrgan", "RRDBNet, BSRGAN degradations")]
    rows = []
    for a, b, desc in pairs:
        for d in DS:
            ra = s[(s.model == a) & (s.dataset == d) & (s.subset == "all")]
            rb = s[(s.model == b) & (s.dataset == d) & (s.subset == "all")]
            if len(ra) and len(rb):
                rows.append([f"{a} -> {b}", d, f"{ra.psnr_y.iloc[0]:.2f}", f"{rb.psnr_y.iloc[0]:.2f}", f"{rb.psnr_y.iloc[0] - ra.psnr_y.iloc[0]:+.2f}",
                             f"{ra.ssim_y.iloc[0]:.4f}", f"{rb.ssim_y.iloc[0]:.4f}"])
    return md_table(pd.DataFrame(rows, columns=["pair (PSNR-oriented -> GAN)", "set", "PSNR_Y regression", "PSNR_Y GAN", "delta dB", "SSIM_Y regression", "SSIM_Y GAN"]))


def t_models():
    m = pd.read_csv(R / "sr_cnn_model_table.csv")
    rows = []
    for _, r in m.iterrows():
        rows.append([f"`{r['id']}`" + (" (extra)" if r["extra"] == 1 else ""), r["family"], r["architecture"], f"{r['params_M']:.2f}",
                     r["training_data"], r["training_loss"], r["weights_url"], f"`{r['sha256']}`", r["licence"],
                     f"{r['median_fwd_s_128x128_LR']:.3f}"])
    return md_table(pd.DataFrame(rows, columns=["id", "family", "architecture", "params (M)", "training data", "training loss",
                                                "weights URL", "SHA-256", "licence (of distributing repo)", "median fwd s / 128x128 LR img"]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=None)
    a = ap.parse_args()
    s = pd.read_csv(R / "sr_cnn_sanity_summary.csv")
    models = [m for m in ORDER if m in set(s.model)]
    sections = {
        "struct": t_struct(s, models),
        "psnr_all": t_psnr(s, models, "all"),
        "psnr_core": t_psnr(s, models, "core"),
        "lrcons": t_lrcons(s, models),
        "pairs": t_pairs(s),
        "models": t_models(),
    }
    d = load_diag()
    if d is not None:
        for ds in STD:
            sections[f"vs_pub_{ds.lower()}"] = t_vs_published(s, models, d, ds)
        sections["lr_mismatch"] = t_lr_mismatch()
    out = Path(a.out_dir) if a.out_dir else None
    if out:
        out.mkdir(parents=True, exist_ok=True)
    for k, v in sections.items():
        print(f"<!-- {k} -->\n{v}")
        if out:
            (out / f"{k}.md").write_text(v)


if __name__ == "__main__":
    main()
