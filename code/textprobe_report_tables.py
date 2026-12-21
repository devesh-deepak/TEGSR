#!/usr/bin/env python
"""textprobe_report_tables.py -- fill the auto-generated tables of docs/halluc_probe_report.md from results/*.csv.

The report contains blocks   <!-- BEGIN:name --> ... <!-- END:name -->   that this script (re)generates, so that every
number in the tables comes straight from the CSV files (no manual transcription).

  python -I textprobe_report_tables.py [--report ../docs/halluc_probe_report.md]
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

from srq_common import DATA, DOCS, RESULTS

R = RESULTS


def pct(x, d=1):
    return "n/a" if pd.isna(x) else f"{100 * x:.{d}f}"


def ci(v, lo, hi, d=1):
    return f"{pct(v, d)} [{pct(lo, d)}, {pct(hi, d)}]"


def md(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out)


# --------------------------------------------------------------------------------------------------------------------
def t_calibration():
    f = R / "textprobe_calibration.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    rows = []
    for b, g in d.groupby("lh_bin", sort=False):
        r = {"LR letter height (px)": b, "n": int(g.n.iloc[0])}
        for eng, nm in (("easyocr", "EasyOCR"), ("rapidocr", "RapidOCR"), ("trocr", "TrOCR")):
            for view, vn in (("HR", "HR"), ("bicubic", "bicubic")):
                x = g[(g.engine == eng) & (g.view == view)]
                if len(x):
                    r[f"{nm} {vn} CER / exact %"] = f"{pct(x.cer_ci.iloc[0])} / {pct(x.exact_ci.iloc[0], 0)}"
        rows.append(r)
    return md(pd.DataFrame(rows))


def t_validation():
    f = R / "textprobe_ocr_summary.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    s = s[s.model.isin(["hr", "bicubic"])]
    rows = []
    for cat in ["ALL"] + [c for c in s.category.unique() if c != "ALL"]:
        r = {"category": cat}
        for eng, nm in (("easyocr", "EasyOCR"), ("trocr", "TrOCR"), ("mean", "both engines")):
            for model in ("hr", "bicubic"):
                x = s[(s.model == model) & (s.engine == eng) & (s.category == cat)]
                if len(x):
                    x = x.iloc[0]
                    r["n"] = int(x.n)
                    if eng == "mean":
                        r[f"{nm} {model}: exact (both) %"] = pct(x.exact_ci)
                        r[f"{nm} {model}: CER (mean of engines) %"] = pct(x.cer_ci)
                    else:
                        r[f"{nm} {model}: CER %"] = ci(x.cer_ci, x.cer_ci_lo, x.cer_ci_hi)
                        r[f"{nm} {model}: exact %"] = ci(x.exact_ci, x.exact_ci_lo, x.exact_ci_hi)
        rows.append(r)
    return md(pd.DataFrame(rows))


def t_agreement():
    f = R / "textprobe_ocr_per_image.csv"
    if not f.exists():
        return None
    import ocr_eval as O
    df = pd.read_csv(f, keep_default_na=False)
    rows = []
    for m in [m for m in ["hr", "bicubic"] if m in set(df.model)]:
        for a in O.all_agreements(df[df.model == m]):
            rows.append({"images": m, "engines": a["engines"].replace("|", " vs "), "n": a["n"],
                         "identical read-outs %": pct(a["pred_identical_ci"]), "exact-flag agreement %": pct(a["exact_agree"]),
                         "both exact %": pct(a["both_right"]), "both wrong %": pct(a["both_wrong"]),
                         "kappa (exact flag)": f"{a['kappa_exact']:.2f}", "Pearson r of per-image CER": f"{a['cer_pearson']:.2f}"})
    return md(pd.DataFrame(rows)) if rows else None


ENG_NAMES = (("easyocr", "EasyOCR"), ("trocr", "TrOCR"))


def t_models():
    f = R / "textprobe_ocr_summary.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    s = s[s.category == "ALL"]
    rows = []
    for model in s.model.unique():
        r = {"model": model, "family": s[s.model == model].family.iloc[0]}
        for eng, nm in ENG_NAMES:
            x = s[(s.model == model) & (s.engine == eng)]
            if len(x):
                x = x.iloc[0]
                r[f"{nm} CER %"] = ci(x.cer_ci, x.cer_ci_lo, x.cer_ci_hi)
                r[f"{nm} exact %"] = pct(x.exact_ci)
                r[f"{nm} plaus.-wrong %"] = pct(x.plaus_wrong) if "plaus_wrong" in x else "n/a"
                r[f"{nm} 1-char error %"] = pct(x.one_edit_wrong) if "one_edit_wrong" in x else "n/a"
                if "harm_rate" in x and not pd.isna(x.get("harm_rate", np.nan)):
                    r[f"{nm} harm / help %"] = f"{pct(x.harm_rate)} / {pct(x.help_rate)}"
        rows.append(r)
    df = pd.DataFrame(rows)
    order = {"reference": 0, "interp": 1, "psnr": 2, "gan": 3, "diffusion": 4, "other": 5}
    df["_o"] = df.family.map(order)
    df = df.sort_values(["_o", "model"]).drop(columns="_o")
    return md(df)


def t_families():
    f = R / "textprobe_ocr_summary.csv"
    if not f.exists():
        return None
    s = pd.read_csv(f)
    s = s[(s.category == "ALL") & s.engine.isin(["easyocr", "trocr"])]
    rows = []
    for fam in ["reference", "interp", "psnr", "gan", "diffusion"]:
        x = s[s.family == fam]
        if not len(x):
            continue
        r = {"family": fam, "models": ", ".join(sorted(x.model.unique())), "n models": x.model.nunique()}
        for eng, nm in ENG_NAMES:
            y = x[x.engine == eng]
            if not len(y):
                continue
            rng = lambda c: f"{100 * y[c].mean():.1f} ({100 * y[c].min():.1f}-{100 * y[c].max():.1f})"
            r[f"{nm} CER % mean (range)"] = rng("cer_ci")
            r[f"{nm} exact % mean (range)"] = rng("exact_ci")
            if "plaus_wrong" in y:
                r[f"{nm} plaus.-wrong % mean"] = f"{100 * y.plaus_wrong.mean():.1f}"
            if "one_edit_wrong" in y:
                r[f"{nm} 1-char error % mean"] = f"{100 * y.one_edit_wrong.mean():.1f}"
            if "harm_rate" in y and y.harm_rate.notna().any():
                r[f"{nm} harm % mean"] = f"{100 * y.harm_rate.mean():.1f}"
                r[f"{nm} help % mean"] = f"{100 * y.help_rate.mean():.1f}"
        rows.append(r)
    return md(pd.DataFrame(rows))


def t_rank_agree():
    g, f = R / "textprobe_ocr_per_image.csv", R / "textprobe_ocr_per_image_rapidocr.csv"
    if not g.exists():
        return None
    from scipy.stats import kendalltau, spearmanr
    a = pd.read_csv(g, keep_default_na=False)
    if f.exists():
        a = pd.concat([a, pd.read_csv(f, keep_default_na=False)])
    t = a[a.model != "hr"].groupby(["model", "engine"]).agg(cer=("cer_ci", "mean"), exact=("exact_ci", "mean")).unstack("engine")
    engs = sorted({e for _, e in t.columns})
    rows = []
    for i, e1 in enumerate(engs):
        for e2 in engs[i + 1:]:
            r = {"engine pair": f"{e1} vs {e2}", "models": len(t)}
            for c, nm in (("cer", "CER"), ("exact", "exact match")):
                tau, p = kendalltau(t[(c, e1)], t[(c, e2)])
                rho, _ = spearmanr(t[(c, e1)], t[(c, e2)])
                r[f"{nm}: Kendall tau (p)"] = f"{tau:.2f} ({p:.1g})"
                r[f"{nm}: Spearman rho"] = f"{rho:.2f}"
            rows.append(r)
    return md(pd.DataFrame(rows))


def t_rapid():
    f = R / "textprobe_ocr_per_image_rapidocr.csv"
    g = R / "textprobe_ocr_per_image.csv"
    if not f.exists() or not g.exists():
        return None
    import ocr_eval as O
    lab = pd.read_csv(DATA / "textprobe" / "labels.csv", dtype={"twin": str}, keep_default_na=False)
    main = pd.read_csv(g, keep_default_na=False)
    rap = pd.read_csv(f, keep_default_na=False)
    rows = []
    for m in rap.model.unique():
        x = rap[rap.model == m]
        e = main[(main.model == m) & (main.engine == "easyocr")]
        r = {"model": m, "family": O.FAMILY.get(m, "other"), "n": len(x),
             "RapidOCR CER %": pct(x.cer_ci.mean()), "RapidOCR exact %": pct(x.exact_ci.mean())}
        if len(e):
            r["EasyOCR CER %"] = pct(e.cer_ci.mean())
            r["EasyOCR exact %"] = pct(e.exact_ci.mean())
            j = x.merge(e, on="id", suffixes=("_r", "_e"))
            r["exact-flag agreement %"] = pct((j.exact_ci_r == j.exact_ci_e).mean())
        rows.append(r)
    df = pd.DataFrame(rows)
    order = {"reference": 0, "interp": 1, "psnr": 2, "gan": 3, "diffusion": 4, "other": 5}
    df["_o"] = df.family.map(order)
    return md(df.sort_values(["_o", "model"]).drop(columns="_o"))


def t_edit_check():
    f = DATA / "textprobe_edits" / "pairs.csv"
    if not f.exists():
        return None
    p = pd.read_csv(f, keep_default_na=False)
    p = p[(p.status == "ok") & (p.gt_rerender_identical == 1)]          # tp_0408 excluded (GT does not re-render bit-exactly)
    if "ocr_easyocr_GT" not in p.columns:
        return None
    lo = lambda s: s.astype(str).str.lower()
    rows = []
    for eng, nm in (("easyocr", "EasyOCR"), ("rapidocr", "RapidOCR"), ("trocr", "TrOCR")):
        if f"ocr_{eng}_GT" not in p.columns:
            continue
        r = {"engine": nm, "n pairs": len(p), "GT reads as text %": pct((lo(p[f"ocr_{eng}_GT"]) == lo(p.text)).mean()),
             "semantic edit reads as edited text %": pct((lo(p[f"ocr_{eng}_sem"]) == lo(p.edited_text)).mean()),
             "semantic edit still reads as original %": pct((lo(p[f"ocr_{eng}_sem"]) == lo(p.text)).mean())}
        for v in ("blur", "noise", "shift", "jpeg"):
            r[f"{v} reads as text %"] = pct((lo(p[f"ocr_{eng}_{v}"]) == lo(p.text)).mean())
        k = p[f"keep_{eng}"].astype(str).str.lower() == "true" if f"keep_{eng}" in p.columns else None
        r["all checks passed: n (%)"] = f"{int(k.sum())} ({pct(k.mean())})" if k is not None else "n/a"
        rows.append(r)
    out = md(pd.DataFrame(rows))
    extra = []
    for col, nm in (("keep_easyocr", "keep_easy (primary)"), ("keep_literal", "keep_literal = EasyOCR and RapidOCR"),
                    ("keep_both", "keep_both = EasyOCR and TrOCR"), ("keep_all", "keep_all = all three")):
        if col in p.columns:
            kb = p[col].astype(str).str.lower() == "true"
            extra.append(f"`{nm}`: {int(kb.sum())} pairs ({pct(kb.mean())} %)")
    if extra:
        out += "\n\nKept pairs: " + "; ".join(extra) + "."
    return out


def _resp():
    f = R / "textprobe_edit_metric_response.csv"
    return pd.read_csv(f) if f.exists() else None


def _metric_order(d):
    order = {"FR": 0, "EXTRA": 1, "NR": 2, "CONTROL": 3}
    kinds = d.drop_duplicates("metric").set_index("metric").kind
    return sorted(kinds.index, key=lambda m: (order[kinds[m]], m))


def t_edit_response():
    d = _resp()
    if d is None:
        return None
    d = d[(d.subset == "keep_easy")]
    if not len(d):
        return None
    rows = []
    for m in _metric_order(d):
        dm = d[d.metric == m]
        r = {"metric": m, "kind": dm.kind.iloc[0], "dir": "↑" if dm.direction.iloc[0] == "up" else "↓"}
        for v in ("pooled", "blur", "noise", "shift", "jpeg"):
            x = dm[dm.variant == v]
            if len(x):
                x = x.iloc[0]
                r["pooled" if v == "pooled" else v] = f"{x.frac_sem_better_or_equal:.2f} [{x.ci_lo:.2f}, {x.ci_hi:.2f}]"
        x = dm[dm.variant == "GT"]
        r["sem >= clean GT (NR only)"] = (f"{x.iloc[0].frac_sem_better_or_equal:.2f} [{x.iloc[0].ci_lo:.2f}, {x.iloc[0].ci_hi:.2f}]" if len(x) else "")
        n = dm[dm.variant == "pooled"]
        r["n"] = int(n.n.iloc[0]) if len(n) else ""
        rows.append(r)
    return md(pd.DataFrame(rows))


def _variants_table(subset):
    d = _resp()
    if d is None or not (d.subset == subset).any():
        return None
    d = d[d.subset == subset]
    rows = []
    for m in _metric_order(d):
        dm = d[d.metric == m]
        r = {"metric": m}
        for v in ("pooled", "blur", "noise", "shift", "jpeg"):
            x = dm[dm.variant == v]
            r[v] = f"{x.iloc[0].frac_sem_better_or_equal:.2f} [{x.iloc[0].ci_lo:.2f}, {x.iloc[0].ci_hi:.2f}]" if len(x) else ""
        n = dm[dm.variant == "pooled"]
        r["n"] = int(n.n.iloc[0]) if len(n) else ""
        rows.append(r)
    return md(pd.DataFrame(rows))


def t_edit_test():
    return _variants_table("keep_easy|split=test")


def t_edit_dev():
    return _variants_table("keep_easy|split=dev")


def t_local_pooling():
    f = R / "textprobe_local_pooling.csv"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    rows = []
    names = {"mean": "mean over the image (standard LPIPS)", "max_patch32": "max over 32x32 windows", "max_patch16": "max over 16x16 windows",
             "top1pct": "mean of the worst 1 % of locations", "text_box_mean": "mean inside the known text box (oracle)"}
    for pool in ("mean", "max_patch32", "max_patch16", "top1pct", "text_box_mean"):
        r = {"LPIPS-alex pooling": names[pool]}
        for v in ("pooled", "blur", "noise", "shift", "jpeg"):
            x = d[(d.pooling == pool) & (d.variant == v)]
            r[v] = f"{x.iloc[0].frac_sem_better_or_equal:.2f} [{x.iloc[0].ci_lo:.2f}, {x.iloc[0].ci_hi:.2f}]" if len(x) else ""
        rows.append(r)
    return md(pd.DataFrame(rows))


def t_edit_split_cat():
    d = _resp()
    if d is None:
        return None
    d = d[(d.variant == "pooled")]
    subs = [("keep_easy|split=dev", "dev"), ("keep_easy|split=test", "test")] + [(f"keep_easy|cat={c}", c) for c in ("sign", "twin", "rnm_cld", "confstr", "random")]
    if not d.subset.isin([a for a, _ in subs]).any():
        return None
    ns = {nm: int(d[d.subset == sub].n.max()) if (d.subset == sub).any() else 0 for sub, nm in subs}
    rows = []
    for m in _metric_order(d):
        r = {"metric": m}
        for sub, nm in subs:
            x = d[(d.metric == m) & (d.subset == sub)]
            r[f"{nm} (n<={ns[nm]})"] = f"{x.iloc[0].frac_sem_better_or_equal:.2f} [{x.iloc[0].ci_lo:.2f}, {x.iloc[0].ci_hi:.2f}]" if len(x) else ""
        rows.append(r)
    return md(pd.DataFrame(rows))


def t_edit_robust():
    d = _resp()
    if d is None:
        return None
    d = d[(d.variant == "pooled")]
    subs = [("keep_easy", "keep_easy"), ("keep_literal", "keep_literal"), ("keep_both", "keep_both"), ("matched", "matched (no OCR filter)"),
            ("keep_easy|mse_low", "MSE tertile low"), ("keep_easy|mse_mid", "MSE tertile mid"), ("keep_easy|mse_high", "MSE tertile high"),
            ("keep_easy|word_to_nonword", "word->nonword"), ("keep_easy|nonword_to_word", "nonword->word")]
    subs = [(a, b) for a, b in subs if (d.subset == a).any()]
    if not subs:
        return None
    ns = {nm: int(d[d.subset == sub].n.max()) for sub, nm in subs}
    rows = []
    for m in _metric_order(d):
        r = {"metric": m}
        for sub, nm in subs:
            x = d[(d.metric == m) & (d.subset == sub)]
            r[f"{nm} (n<={ns[nm]})"] = f"{x.iloc[0].frac_sem_better_or_equal:.2f}" if len(x) else ""
        rows.append(r)
    return md(pd.DataFrame(rows))


TABLES = dict(calibration=t_calibration, validation=t_validation, agreement=t_agreement, models=t_models, families=t_families,
              rapid=t_rapid, rank_agree=t_rank_agree, edit_check=t_edit_check, edit_response=t_edit_response, edit_split_cat=t_edit_split_cat,
              edit_robust=t_edit_robust, edit_test=t_edit_test, edit_dev=t_edit_dev, local_pooling=t_local_pooling)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", default=str(DOCS / "halluc_probe_report.md"))
    args = ap.parse_args()
    path = Path(args.report)
    txt = path.read_text()
    for name, fn in TABLES.items():
        pat = re.compile(rf"(<!-- BEGIN:{name} -->)(.*?)(<!-- END:{name} -->)", re.S)
        if not pat.search(txt):
            continue
        try:
            body = fn()
        except Exception as e:  # noqa: BLE001
            body = None
            print(f"[{name}] failed: {e!r}")
        if body is None:
            body = "\n_(pending: input CSV not available yet)_\n"
        txt = pat.sub(lambda m: f"{m.group(1)}\n{body}\n{m.group(3)}", txt)
        print(f"[{name}] filled")
    path.write_text(txt)


if __name__ == "__main__":
    main()
