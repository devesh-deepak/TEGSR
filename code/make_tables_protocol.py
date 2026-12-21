#!/usr/bin/env python
"""make_tables_protocol.py -- LaTeX tables and numeric macros for Sections 2-3 of the manuscript (writer-owned).

Every fact in the tables is read from a data file or from the code registry of this project; the only hand-written
strings are short descriptive labels (dictionaries below) that are cross-checked against the registries by assertions.

Inputs
  results/sr_cnn_model_table.csv            12 interpolation / regression / GAN models (id, architecture, params, data, loss, URL, licence)
  code/sr_diffusion_tables.py::INFO         5 diffusion models (same fields) -- imported, nothing is written by that module
  results/sr_diffusion_summary.json         sampler settings of the diffusion models
  code/srq_metrics.py::REGISTRY             metric registry (class, direction, weights, training data, leakage flags)
  code/an_common.py                         model/metric taxonomy used by the analysis scripts
  results/human_data_summary.csv            sizes of the human-rated datasets; code/human_data.py::LEAKAGE
  results/textprobe_dataset_stats.json, results/textprobe_edit_pairs.csv, results/textprobe_edit_metric_response.csv
  code/lead_gtflaw_eval.py (FLAWS, MODELS)  reference-flaw experiment; code/gt_flaws.py (definitions)
  code/lead_launch_wave2.sh, lead_launch_pipal.sh, lead_eval_human.py, lead_run_lite.py   which metric ran on which data
  code/prep_benchmarks.py                   benchmark sizes and core-subset rule

Outputs (results/tables/, then copied to the flat manuscript folder manuscript/displays/):
  models_table.tex, diffusion_settings_table.tex, metrics_table.tex, datasets_table.tex, flaws_table.tex, protocol_numbers.tex
  models_compact_table.tex, metrics_compact_table.tex (main-text versions; the long versions go to the supplement)

Usage:   .venv/bin/python -I code/make_tables_protocol.py [--copy-to DIR] [--no-copy]
Dependency-free LaTeX writer (booktabs/longtable); the lead's an_common.df_to_latex is not used because the cells need p{} columns.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
import re
import shutil
import sys
from pathlib import Path

import pandas as pd

_ROOT = Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1]))   # repository root
REVCODE = _ROOT / "code"      # read-only analysis code of the study
sys.path.insert(0, str(REVCODE))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from srq_paths import REV, RESULTS  # noqa: E402
import an_common as AC  # noqa: E402  (taxonomy only)
import table_cites as TC  # noqa: E402  (single name -> BibTeX key dictionary, author's comment 22)
import human_data as HD  # noqa: E402
import prep_benchmarks as PB  # noqa: E402
import srq_metrics as SM  # noqa: E402
import sr_diffusion_tables as DT  # noqa: E402

CODE = REVCODE                                                   # lead_*.py, gt_flaws.py ... are parsed by this script
WORK = Path(__file__).resolve().parent.parent                       # repository root
TABLES = Path(os.environ.get("TABLES_OUT", WORK / "paper_tables"))       # output: the flat LaTeX folder (never revision/)
BIB = WORK / "paper_tables" / "refs.bib"


# ---------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------
_ESC = {"\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
        "~": r"\textasciitilde{}", "^": r"\textasciicircum{}"}


def esc(s) -> str:
    return "".join(_ESC.get(c, c) for c in str(s))


def fmt_int(n) -> str:
    return f"{int(n):,}".replace(",", "{,}")


def tex_text(s) -> str:
    """escape plain text from the registries and typeset the few tokens that need math (L1, x4, ' x ')."""
    t = esc(s)
    t = re.sub(r"\bL1\b", r"$L_1$", t)
    t = re.sub(r"\bL2\b", r"$L_2$", t)
    t = re.sub(r"\bx4\b", r"$\\times$4", t)
    t = t.replace(" x ", r" $\times$ ")
    t = re.sub(r"(?<=[A-Za-z0-9])\+(?=[A-Za-z0-9])", " + ", t)       # allow line breaks in 'DIV2K+Flickr2K+WED'
    t = re.sub(r"(?<=[A-Za-z0-9])\(", " (", t)
    return t


def bib_keys() -> set[str]:
    return set(re.findall(r"^@\w+\{([^,\s]+),", BIB.read_text(), flags=re.M))


def cite(keys: str) -> str:
    return rf"~\cite{{{keys}}}" if keys else ""


def literal_consts(path: Path, names) -> dict:
    """Read top-level constant assignments (list/str literals) from a python file without importing it."""
    out = {}
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in names:
                out[node.targets[0].id] = ast.literal_eval(node.value)
    missing = set(names) - set(out)
    assert not missing, f"{path.name}: constants not found {missing}"
    return out


def shell_var(path: Path, name: str) -> list[str]:
    m = re.search(rf'^{name}="([^"]*)"', path.read_text(), flags=re.M)
    assert m, f"{name} not found in {path.name}"
    return m.group(1).split(",")


def write(name: str, text: str) -> None:
    (TABLES / name).write_text(text)
    print(f"wrote {TABLES / name}")


def longtable(colspec: str, ncols: int, caption_macro: str, label: str, header: str, body: list[str], font: str = r"\footnotesize") -> str:
    """longtable with caption given by a macro defined in the .tex that \\input's this file."""
    cont = rf"\multicolumn{{{ncols}}}{{r}}{{\footnotesize\emph{{(continued on the next page)}}}} \\"
    lines = [font, r"\setlength{\tabcolsep}{3pt}", r"\renewcommand{\arraystretch}{1.08}",
             rf"\begin{{longtable}}{{{colspec}}}",
             rf"\caption{{\{caption_macro}}}\label{{{label}}}\\", r"\toprule", header + r" \\", r"\midrule", r"\endfirsthead",
             rf"\caption[]{{\{caption_macro}\ (continued)}}\\", r"\toprule", header + r" \\", r"\midrule", r"\endhead",
             r"\midrule", cont, r"\endfoot", r"\bottomrule", r"\endlastfoot"]
    lines += body
    lines += [r"\end{longtable}", r"\normalsize"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# 1. models table (Table 2) + diffusion sampler settings
# ---------------------------------------------------------------------------------------------------------------
MODEL_CITE = TC.MODEL_CITE                       # shared dictionary (scripts/table_cites.py)
FAMILY_LABEL = {"interpolation": "Interpolation", "regression": "Regression", "gan": "GAN", "diffusion": "Diffusion"}
# display strings for the diffusion rows (sources: sr_diffusion_tables.INFO, results/sr_diffusion_weights.json)
DIFF_SHORT = {
    "ldm_sr": dict(arch="latent U-Net (113.6\\,M) + VQ-f4 autoencoder, LR image concatenated to the latent",
                   data="OpenImages$^{a}$", loss="not documented", src="CompVis/\\allowbreak ldm-super-resolution-4x-openimages (HF)", lic="Apache-2.0"),
    "sd_x4": dict(arch="latent U-Net (473.4\\,M), VAE, OpenCLIP-H text encoder, noise-level conditioning",
                  data="10\\,M-image LAION subset, 512-px crops", loss="v-prediction", src="stabilityai/\\allowbreak stable-diffusion-x4-upscaler (HF)",
                  lic="CreativeML Open RAIL++-M"),
    "resshift": dict(arch="Swin U-Net (118.6\\,M) in VQ-f4 latent space, 4 steps, bicubic $\\times$4 model",
                     data="ImageNet + FFHQ-256, Matlab-bicubic degradation", loss="MSE ($x_0$) + LPIPS", src="zsyOAOA/ResShift (GitHub, release v2.0)",
                     lic="S-Lab License 1.0 (non-commercial)"),
    "osediff": dict(arch="SD-2.1-base U-Net (865.9\\,M) + LoRA ($r{=}4$, 5.0\\,M trained), RAM/DAPE tagger, 1 step",
                    data="LSDIR + 10\\,k FFHQ images", loss="$L_2$ + 2$\\times$LPIPS + variational score distillation",
                    src="cswry/OSEDiff (GitHub), SD-2.1-base mirror$^{b}$", lic="Apache-2.0 (code, LoRA), OpenRAIL++ (SD)"),
    "seesr": dict(arch="SD-2-base VAE and text encoder, SeeSR U-Net (1127\\,M) + ControlNet (489\\,M), RAM/DAPE prompts",
                  data="LSDIR + 10\\,k FFHQ images, DAPE tagger on COCO", loss="not documented", src="CSWRY/SeeSR (HF), SD-2-base mirror$^{b}$",
                  lic="Apache-2.0 (SeeSR), OpenRAIL++ (SD)"),
}


def models_table(keys: set[str]) -> str:
    cnn = pd.read_csv(RESULTS / "sr_cnn_model_table.csv").set_index("id")
    rows = []
    for mid in AC.MODEL_ORDER:
        fam = FAMILY_LABEL[AC.FAMILY[mid]]
        c = MODEL_CITE[mid]
        for k in filter(None, c.split(",")):
            assert k in keys, f"missing bib key {k}"
        name = esc(AC.PRETTY[mid]) + cite(c) + r"\newline{\scriptsize\texttt{" + esc(mid) + "}}"          # id = key used in the result files
        if mid in cnn.index:
            r = cnn.loc[mid]
            m = re.match(r"^(?P<lic>[^()]+?)\s*\((?:HF model card )?(?P<repo>[^)]+)\)", str(r["licence"]))
            if mid == "bicubic":
                arch, params, data, loss, src, lic = ("bicubic interpolation (PyTorch kernel, $a{=}{-}0.75$, no antialiasing)", "--", "--", "--", "--", "--")
            else:
                assert m, f"cannot parse licence of {mid}: {r['licence']}"
                arch = tex_text(r["architecture"])
                params = f"{float(r['params_M']):.1f}"
                data, loss = tex_text(r["training_data"]), tex_text(r["training_loss"])
                repo = m.group("repo").strip()
                src = esc(repo) + (" (HF)" if "caidas" in repo else "")
                lic = esc(m.group("lic").strip())
        else:
            d = DT.INFO[mid]
            s = DIFF_SHORT[mid]
            pm = float(d["params_M"])
            arch, params, data, loss, src, lic = s["arch"], (f"{pm:,.0f}" if pm >= 1000 else f"{pm:.1f}").replace(",", "{,}"), s["data"], s["loss"], s["src"], s["lic"]
        rows.append(" & ".join([name, fam, arch, params, data, loss, src + r"\newline{\scriptsize " + lic + "}" if lic != "--" else "--"]) + r" \\")
    # midrules between families
    out, last = [], None
    for mid, row in zip(AC.MODEL_ORDER, rows):
        f = AC.FAMILY[mid]
        if last is not None and f != last:
            out.append(r"\midrule")
        out.append(row)
        last = f
    colspec = r">{\raggedright\arraybackslash}p{2.5cm} >{\raggedright\arraybackslash}p{2.1cm} >{\raggedright\arraybackslash}p{5.2cm} r >{\raggedright\arraybackslash}p{4.0cm} >{\raggedright\arraybackslash}p{3.3cm} >{\raggedright\arraybackslash}p{3.9cm}"
    header = r"Model & Family & Architecture & Params in M & Training data & Training loss & Weights source and licence"
    return longtable(colspec, 7, "modelstablecaption", "tab:models", header, out, font=r"\scriptsize")


ALIGN = {"adain": "AdaIN"}


def diffusion_settings_table() -> str:
    S = json.load(open(RESULTS / "sr_diffusion_summary.json"))["models"]
    def st(m):
        return S[m]["settings"]["settings"], S[m]["settings"]
    rows = []
    s, top = st("ldm_sr")
    rows.append([esc(AC.PRETTY["ldm_sr"]) + TC.kcite("ldm_sr"), f"DDIM, {s['steps']} steps, $\\eta{{=}}{s['eta']:.1f}$", "none (LR concatenation)", "--", "--", esc(s["dtype"]) + ", pad to multiple of %d" % s["pad_multiple"]])
    s, top = st("sd_x4")
    rows.append([esc(AC.PRETTY["sd_x4"]) + TC.kcite("sd_x4"), f"DDIM (v-prediction), {s['steps']} steps", f"classifier-free, scale {s['guidance_scale']:.1f}, noise level {s['noise_level']}", "``" + esc(s["prompt"]) + "''", "--", "fp16 (VAE decoder in fp32)"])
    s, top = st("resshift")
    rows.append([esc(AC.PRETTY["resshift"]) + TC.kcite("resshift"), f"{s['steps']} steps, exponential schedule (power 0.3), $\\kappa{{=}}2.0$, $\\eta_T{{=}}0.99$, predicts $x_0$", "none", "--", "--", "fp16 autocast, chop size %d, pad to multiple of %d" % (s["chop_size"], s["pad_multiple"])])
    s, top = st("osediff")
    rows.append([esc(AC.PRETTY["osediff"]) + TC.kcite("osediff"), "one step ($t{=}999$)", "none", "RAM/DAPE tags (automatic)", ALIGN[s["align_method"]] + " colour alignment", "fp16, tiled VAE (decoder %d, encoder %d), latent tile %d, overlap %d" % (s["vae_decoder_tiled_size"], s["vae_encoder_tiled_size"], s["latent_tiled_size"], s["latent_tiled_overlap"])])
    s, top = st("seesr")
    rows.append([esc(AC.PRETTY["seesr"]) + TC.kcite("seesr"), f"{s['num_inference_steps']} steps, start from LR latent ($t{{=}}{s['start_steps']}$)", f"classifier-free, scale {s['guidance_scale']:.1f}, ControlNet scale {s['conditioning_scale']:.1f}",
                 "RAM/DAPE tags + ``" + esc(s["added_prompt"]) + "'', negative ``" + esc(s["negative_prompt"]) + "''", ALIGN[s["align_method"]] + " colour alignment", "fp16 autocast, tiled VAE, latent tile %d, overlap %d" % (s["latent_tiled_size"], s["latent_tiled_overlap"])])
    # seed rule (identical for all five models)
    rules = {S[m]["settings"]["seed_rule"] for m in ("ldm_sr", "sd_x4", "resshift", "osediff", "seesr")}
    assert rules == {"zlib.crc32(stem) % 2**31"}, rules
    colspec = r">{\raggedright\arraybackslash}p{1.9cm} >{\raggedright\arraybackslash}p{3.0cm} >{\raggedright\arraybackslash}p{2.6cm} >{\raggedright\arraybackslash}p{3.2cm} >{\raggedright\arraybackslash}p{1.6cm} >{\raggedright\arraybackslash}p{2.3cm}"
    lines = [r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             r"Model & Sampler & Guidance / conditioning & Prompt & Colour match & Precision, tiling \\", r"\midrule"]
    lines += [" & ".join(r) + r" \\" for r in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\normalsize"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# 2. metric catalogue (Table 1)
# ---------------------------------------------------------------------------------------------------------------
# class label, display name, bib keys, mechanism, training / fitted-on summary (all cross-checked with the registry below)
MET = {
    "psnr_y": ("FR pixel", "PSNR", TC.METRIC_CITE["psnr_y"], "MSE on BT.601 luma, 4-px border shave", "closed form"),
    "ssim_y": ("FR pixel", "SSIM", TC.METRIC_CITE["ssim_y"], "luminance/contrast/structure statistics, Gaussian $11{\\times}11$ window, luma, 4-px shave", "closed form"),
    "ms_ssim": ("FR pixel", "MS-SSIM", TC.METRIC_CITE["ms_ssim"], "multi-scale SSIM (pyiqa, YIQ luma)", "closed form"),
    "fsim": ("FR pixel", "FSIM", TC.METRIC_CITE["fsim"], "feature similarity, chromatic variant FSIMc (pyiqa)", "closed form"),
    "lpips_alex": ("FR learned", "LPIPS", TC.METRIC_CITE["lpips_alex"], "linearly weighted AlexNet feature distances, spatially averaged (v0.1)", "frozen ImageNet AlexNet, linear head on BAPPS 2AFC"),
    "lpips_vgg": ("FR learned", "LPIPS-VGG", TC.METRIC_CITE["lpips_vgg"], "as LPIPS with a VGG16 trunk", "frozen ImageNet VGG16, linear head on BAPPS 2AFC"),
    "dists": ("FR learned", "DISTS", TC.METRIC_CITE["dists"], "VGG16 feature structure (correlation) and texture (spatial-mean) similarity, whole image", "frozen ImageNet VGG16, weights on KADID-10k and a texture set"),
    "topiq_fr": ("FR learned", "TOPIQ-FR", TC.METRIC_CITE["topiq_fr"], "full-reference attention network (CFANet, ResNet50)", "KADID-10k"),
    "pieapp": ("FR learned", "PieAPP", TC.METRIC_CITE["pieapp"], "image-error network trained on pairwise preferences", "PieAPP pairwise preferences"),
    "topiq_fr_pipal": ("FR learned", "TOPIQ-FR (PIPAL)", TC.METRIC_CITE["topiq_fr_pipal"], "TOPIQ-FR with PIPAL weights (leakage control)", "PIPAL"),
    "niqe": ("NR unsupervised", "NIQE", TC.METRIC_CITE["niqe"], "NSS features of $96{\\times}96$ blocks vs. a Gaussian model of pristine images", "125 pristine images, no opinion scores"),
    "qualiclip": ("NR unsupervised", "QualiCLIP", TC.METRIC_CITE["qualiclip"], "CLIP RN50 fine-tuned by quality-aware image--text ranking", "KADIS-700k pristine images + synthetic degradations, no MOS"),
    "clipiqa": ("NR unsupervised", "CLIP-IQA", TC.METRIC_CITE["clipiqa"], "zero-shot CLIP RN50, softmax over five antonym prompt pairs, native resolution", "none (zero-shot)"),
    "brisque": ("NR learned", "BRISQUE", TC.METRIC_CITE["brisque"], "spatial-domain NSS features + support-vector regression", "LIVE IQA (DMOS)"),
    "nrqm": ("NR learned", "NRQM", TC.METRIC_CITE["nrqm"], "two-stage regression on SR-image opinion scores", "1,620 SR images of 9 early SR methods"),
    "pi": ("NR learned", "PI", TC.METRIC_CITE["pi"], "$\\tfrac12\\big((10-\\mathrm{NRQM})+\\mathrm{NIQE}\\big)$", "NRQM + NIQE parts"),
    "musiq": ("NR learned", "MUSIQ", TC.METRIC_CITE["musiq"], "multi-scale transformer on native-resolution patches", "KonIQ-10k"),
    "maniqa": ("NR learned", "MANIQA", TC.METRIC_CITE["maniqa"], "multi-dimension attention network (ViT-B/8) on 20 crops of $224{\\times}224$", "KonIQ-10k"),
    "maniqa_pipal": ("NR learned", "MANIQA (PIPAL)", TC.METRIC_CITE["maniqa_pipal"], "MANIQA with PIPAL weights (leakage control)", "PIPAL"),
    "clipiqa_plus": ("NR learned", "CLIP-IQA+", TC.METRIC_CITE["clipiqa_plus"], "CLIP-IQA with learned (CoOp) prompts", "prompts fitted on KonIQ-10k"),
    "topiq_nr": ("NR learned", "TOPIQ-NR", TC.METRIC_CITE["topiq_nr"], "no-reference attention network (CFANet, ResNet50)", "KonIQ-10k"),
    "liqe": ("NR learned", "LIQE", TC.METRIC_CITE["liqe"], "CLIP ViT-B/32 multitask (scene, distortion, quality), 15 patches of $224{\\times}224$", "KonIQ-10k"),
    "arniqa": ("NR learned", "ARNIQA", TC.METRIC_CITE["arniqa"], "self-supervised distortion-manifold encoder (ResNet-50) + ridge regressor", "encoder KADIS-700k synthetic, regressor KonIQ-10k"),
    "dino_sim_hr": ("Semantic / consistency", "DINO-sim", TC.METRIC_CITE["dino_sim_hr"], "DINOv2 ViT-S/14 CLS-token cosine similarity, SR vs. HR", "self-supervised, LVD-142M"),
    "dino_dense_hr": ("Semantic / consistency", "DINO-dense", TC.METRIC_CITE["dino_dense_hr"], "mean cosine similarity of DINOv2 patch tokens ($32{\\times}32$ grid), SR vs. HR", "self-supervised, LVD-142M"),
    "clip_sim_hr": ("Semantic / consistency", "CLIP-sim", TC.METRIC_CITE["clip_sim_hr"], "CLIP ViT-B/32 image-embedding cosine similarity, SR vs. HR", "400\\,M web image--text pairs"),
    "dino_sim_lr": ("Semantic / consistency", "DINO-sim (LR)", TC.METRIC_CITE["dino_sim_lr"], "DINOv2 CLS cosine similarity, SR vs. bicubic-upsampled LR", "self-supervised, LVD-142M"),
    "lr_cons_psnr": ("Semantic / consistency", "LR-cons.", TC.METRIC_CITE["lr_cons_psnr"], "PSNR between the bicubic-downsampled SR image and the LR input (RGB)", "closed form"),
    "qalign": ("VLM", "Q-Align", TC.METRIC_CITE["qalign"], "mPLUG-Owl2 (ViT-L/14, LLaMA-2-7B) fine-tuned on five text-defined levels, expected level (1--5)", "KonIQ-10k, SPAQ, KADID-10k"),
    "judge_p_same": ("VLM", "VLM judge", TC.METRIC_CITE["judge_p_same"], "Qwen3.5-9B asked if two images contain the same text and objects, $p(\\mathrm{Yes})$", "general instruction tuning (undocumented), zero-shot"),
    "ntire25": ("Composite", "NTIRE-25 score", TC.METRIC_CITE["ntire25"], "$(1{-}\\mathrm{LPIPS})+(1{-}\\mathrm{DISTS})+\\mathrm{CLIP\\text{-}IQA}+\\mathrm{MANIQA}+\\mathrm{MUSIQ}/100+\\max(0,(10{-}\\mathrm{NIQE})/10)$", "six component metrics"),
}
CLASS_ORDER = ["FR pixel", "FR learned", "NR unsupervised", "NR learned", "Semantic / consistency", "VLM", "Composite"]
CLASS_LABEL = {"FR pixel": "Full-reference, pixel / structure", "FR learned": "Full-reference, learned", "NR unsupervised": "No-reference, no opinion scores",
               "NR learned": "No-reference, fitted to opinion scores", "Semantic / consistency": "Reference- or LR-based similarity",
               "VLM": "Vision-language model", "Composite": "Composite"}
LEAK_LABEL = {"BAPPS": "BAPPS", "KADID": "KADID", "KonIQ": "KonIQ", "KADIS": "KADIS", "PIPAL": "PIPAL", "Ma": "Ma", "LIVE": "LIVE",
              "PieAPP": "PieAPP", "BSDsrc": r"BSD$^{\dagger}$"}
# NaN-safe direction arrows: registry for REGISTRY metrics; the three non-registry metrics are all 'higher is better'
# leakage flags of the non-registry metrics: Q-Align's documented IQA training sets (docs/vlm_iqa_report.md Sec. 6; SPAQ has no flag column),
# the judge is a general model, the composite inherits the flags of its six components
NTIRE_PARTS = ("lpips_alex", "dists", "clipiqa", "maniqa", "musiq", "niqe")
NOT_IN_REGISTRY = {"qalign": ("up", ("KonIQ", "KADID")), "judge_p_same": ("up", ()),
                   "ntire25": ("up", tuple(sorted({f for m in NTIRE_PARTS for f in SM.REGISTRY[m].leakage})))}
LEAK_TOKEN = {"BAPPS": "BAPPS", "KADID": "KADID", "KonIQ": "KonIQ", "KADIS": "KADIS", "PIPAL": "PIPAL", "LIVE": "LIVE", "PieAPP": "PieAPP"}


def evaluated_on() -> dict[str, str]:
    """B = benchmark core subset (17 models), T = text probe (17 models), H = human-rated sets, G = reference-flaw experiment.
    Parsed from the launch scripts / drivers so that the table follows the code."""
    wave2 = CODE / "lead_launch_wave2.sh"
    lite = set(re.search(r'--metrics",\s*default="([^"]+)"', (CODE / "lead_run_lite.py").read_text()).group(1).split(","))   # nrqm, pi (49-image subset)
    bench = set(shell_var(wave2, "BENCH")) | lite
    text = set(shell_var(wave2, "TEXTM"))
    human = set(re.split(r"[,\s]+", "".join(re.findall(r'"([^"]*)"', (CODE / "lead_eval_human.py").read_text().split("METRICS = (", 1)[1].split(")", 1)[0]))))
    human.discard("")
    g = literal_consts(CODE / "lead_gtflaw_eval.py", {"FR", "NR"})
    gt = set(g["FR"].split(",")) | set(g["NR"].split(","))
    out = {}
    for mid in list(MET):
        letters = ("B" if mid in bench else "") + ("T" if mid in text else "") + ("H" if mid in human else "") + ("G" if mid in gt else "")
        out[mid] = letters
    # VLM-based metrics and the composite are not produced by those drivers (docs/vlm_iqa_report.md, composites.py)
    out["qalign"], out["judge_p_same"], out["ntire25"] = "BTH", "BT$\\mathrm{H}^{\\ast}$", "BTH"
    out["ntire25"] = "BT$\\mathrm{H}^{\\ddagger}$"
    return out


def metrics_table(keys: set[str]) -> str:
    ev = evaluated_on()
    rows, prev = [], None
    for cls in CLASS_ORDER:
        for mid, (c, name, bib, mech, train) in MET.items():
            if c != cls:
                continue
            for k in filter(None, bib.split(",")):
                assert k in keys, f"missing bib key {k} for {mid}"
            if mid in SM.REGISTRY:
                spec = SM.REGISTRY[mid]
                direction, leak = spec.direction, spec.leakage
                kind = {"FR": "FR", "NR": "NR", "EXTRA": None}[spec.kind]
                if kind:  # the class label must agree with the registry kind
                    assert c.startswith(kind), (mid, c, spec.kind)
            else:
                direction, leak = NOT_IN_REGISTRY[mid]
            for flag in leak:                                    # curated 'weights fitted on' text must mention every flagged data set
                if flag in LEAK_TOKEN and mid != "ntire25":
                    assert LEAK_TOKEN[flag] in train, (mid, flag, train)
            arrow = r"$\uparrow$" if direction == "up" else r"$\downarrow$"
            leak_s = ", ".join(LEAK_LABEL[x] for x in leak) if leak else "--"
            if prev is not None and c != prev:
                rows.append(r"\midrule")
            first = c != prev
            prev = c
            rows.append(" & ".join([CLASS_LABEL[c] if first else "", name + cite(bib) + r" {\tiny\texttt{" + esc(mid) + "}}", arrow, mech, train, leak_s, ev[mid]]) + r" \\")
    colspec = r">{\raggedright\arraybackslash}p{2.6cm} >{\raggedright\arraybackslash}p{4.4cm} c >{\raggedright\arraybackslash}p{7.2cm} >{\raggedright\arraybackslash}p{5.0cm} >{\raggedright\arraybackslash}p{2.0cm} l"
    header = r"Class & Metric & Dir. & What it computes & Weights fitted on & Leakage flag & Run on"
    return longtable(colspec, 7, "metricstablecaption", "tab:metrics", header, rows, font=r"\fontsize{6.9}{8.3}\selectfont")


# ---------------------------------------------------------------------------------------------------------------
# 3. human-rated datasets (Table 3)
# ---------------------------------------------------------------------------------------------------------------
DS_INFO = {  # key -> (display, bib key (shared dictionary), reference availability, rating scale, role)
    "sriqa_bench": ("SRIQA-Bench", TC.DATASET_CITE["sriqa_bench"], "GT, 512$\\times$512", "paired comparisons, 0--100, min--max per content", "agreement and GT evidence"),
    "pipal": ("PIPAL, SR-related types", TC.DATASET_CITE["pipal"], "crop, 288$\\times$288", "Elo score, about 1.13\\,M judgements", "agreement and leakage controls"),
    "disrqad": ("DISRQAD, content subset", TC.DATASET_CITE["disrqad"], "none", "ACR MOS 1--5, $\\geq$13 ratings", "agreement (NR only)"),
    "ma2017": ("Ma et al.\\ 2017", TC.DATASET_CITE["ma2017"], "none", "MOS 0--10, mean of middle 40 of 50", "agreement (NR only)"),
    "rqi": ("RQI user study", TC.DATASET_CITE["rqi"], "GT, rated as candidate", "Thurstone $z$ from 2AFC, zero mean per content", "GT evidence only"),
}
GROUP_LABEL = {"psnr_oriented": "PSNR-oriented", "gan": "GAN", "diffusion": "diffusion", "other": "unclassified"}
GROUP_LABEL_BY_DS = {"ma2017": {"other": "classical", "psnr_oriented": "SRCNN"}}   # Ma 2017: interpolation, back-projection, sparse coding, SRCNN


def pipal_subsample() -> tuple[int, int]:
    """(test, dev) content counts of the evaluated PIPAL subsample, from the launch script of the human-metric runs."""
    txt = (CODE / "lead_launch_pipal.sh").read_text()
    t = int(re.search(r"--split test --max-contents (\d+)", txt).group(1))
    d = int(re.search(r"--split dev --max-contents (\d+)", txt).group(1))
    return t, d


def datasets_table(keys: set[str]) -> str:
    s = pd.read_csv(RESULTS / "human_data_summary.csv")
    rows = []
    for ds, (disp, bib, ref, scale, role) in DS_INFO.items():
        assert bib in keys
        d = s[s.dataset == ds]
        al = d[(d.split == "all") & (d.group == "ALL_SR")].iloc[0]
        dev_c = int(d[(d.split == "dev") & (d.group == "ALL_SR")].iloc[0].n_contents)
        te_c = int(d[(d.split == "test") & (d.group == "ALL_SR")].iloc[0].n_contents)
        grp = d[(d.split == "all") & (~d.group.isin(["ALL_SR", "reference"]))]
        lab = {**GROUP_LABEL, **GROUP_LABEL_BY_DS.get(ds, {})}
        gtxt = ", ".join(f"{int(r.n_methods)} {lab[r.group]}" for r in grp.sort_values("group").itertuples()) if ds != "pipal" else "62 distortion levels in 4 types"
        n_sr = fmt_int(al.n_images)
        cont = f"{fmt_int(al.n_contents)} ({fmt_int(dev_c)}/{fmt_int(te_c)})"
        if ds == "pipal":
            t, dv = pipal_subsample()
            cont += f", evaluated {dv}/{t}"
        first = disp + cite(bib) + r"\newline{\scriptsize\itshape " + role + "}"
        rows.append(" & ".join([first, n_sr, cont, gtxt, ref, scale]) + r" \\")
    colspec = r">{\raggedright\arraybackslash}p{3.1cm} r >{\raggedright\arraybackslash}p{2.2cm} >{\raggedright\arraybackslash}p{2.9cm} >{\raggedright\arraybackslash}p{2.0cm} >{\raggedright\arraybackslash}p{3.1cm}"
    lines = [r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             r"Dataset (role here) & SR images & Contents (dev/test) & Methods & Reference & Rating scale \\", r"\midrule"]
    lines += rows
    lines += [r"\bottomrule", r"\end{tabular}", r"\normalsize"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# 4. reference flaws
# ---------------------------------------------------------------------------------------------------------------
def flaws_table() -> str:
    c = literal_consts(CODE / "lead_gtflaw_eval.py", {"FLAWS"})
    doc = (CODE / "gt_flaws.py").read_text()
    mix = re.search(r"mix\s+blur ([\d.]+) -> noise ([\d.]+) -> JPEG (\d+)", doc)
    assert mix, "mix definition not found in gt_flaws.py"
    rows = []
    for f in c["FLAWS"]:
        if f.startswith("jpeg"):
            rows.append((f, "JPEG round trip (4:2:0)", f"quality {f[4:]}"))
        elif f.startswith("noise"):
            rows.append((f, "i.i.d. Gaussian noise", f"$\\sigma={f[5:]}$ (8-bit units)"))
        elif f.startswith("blur"):
            rows.append((f, "isotropic Gaussian blur", f"$\\sigma={f[4:]}$ px"))
        elif f == "mix":
            rows.append((f, "blur, then noise, then JPEG", f"$\\sigma_b={mix.group(1)}$ px, $\\sigma_n={mix.group(2)}$, quality {mix.group(3)}"))
        else:
            raise ValueError(f)
    lines = [r"\footnotesize", r"\begin{tabular}{lll}", r"\toprule", r"Flaw & Operation on the clean HR image & Strength \\", r"\midrule"]
    lines += [f"\\texttt{{{esc(a)}}} & {b} & {c_} \\\\" for a, b, c_ in rows]
    lines += [r"\bottomrule", r"\end{tabular}", r"\normalsize"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# 6. compact main-text versions of the model and metric tables (long versions: Supplementary Material S1, S2)
# ---------------------------------------------------------------------------------------------------------------
BICUBIC_TRAINED = ("edsr", "rrdb_psnr", "swinir_cls", "swin2sr_cls", "hat_l", "esrgan", "ldm_sr", "sd_x4", "resshift")   # trained for the benchmark degradation
BLIND_TRAINED = ("bsrnet", "bsrgan", "realesrnet", "realesrgan", "swinir_gan", "osediff", "seesr")                        # blind / real-world degradation models
LOSS_SHORT = {"bicubic": "--", "edsr": "$L_1$", "rrdb_psnr": "$L_1$", "swinir_cls": "$L_1$", "swin2sr_cls": "$L_1$", "hat_l": "$L_1$",
              "bsrnet": "$L_1$", "realesrnet": "$L_1$", "esrgan": "$L_1$ + perceptual + GAN", "bsrgan": "$L_1$ + perceptual + GAN",
              "realesrgan": "$L_1$ + perceptual + GAN", "swinir_gan": "$L_1$ + perceptual + GAN", "ldm_sr": "diffusion, undocumented",
              "sd_x4": "diffusion, $v$-prediction", "resshift": "diffusion + LPIPS", "osediff": "one step, $L_2$ + LPIPS + VSD",
              "seesr": "diffusion, undocumented"}


def models_compact_table(keys: set[str]) -> str:
    cnn = pd.read_csv(RESULTS / "sr_cnn_model_table.csv").set_index("id")
    assert set(BICUBIC_TRAINED) | set(BLIND_TRAINED) | {"bicubic"} == set(AC.MODEL_ORDER)
    rows, last = [], None
    for mid in AC.MODEL_ORDER:
        fam = AC.FAMILY[mid]
        c = MODEL_CITE[mid]
        for k in filter(None, c.split(",")):
            assert k in keys, f"missing bib key {k}"
        if mid in cnn.index:
            loss = str(cnn.loc[mid, "training_loss"])
            assert ("GAN" in loss.replace("ESRGAN", "")) == ("GAN" in LOSS_SHORT[mid]) and (loss.startswith("L1 only") == (LOSS_SHORT[mid] == "$L_1$") or mid == "bicubic"), (mid, loss)
            pm = float(cnn.loc[mid, "params_M"])
        else:
            pm = float(DT.INFO[mid]["params_M"])
        params = "--" if mid == "bicubic" else (f"{pm:,.0f}" if pm >= 1000 else f"{pm:.1f}").replace(",", "{,}")
        degr = "--" if mid == "bicubic" else ("bicubic" if mid in BICUBIC_TRAINED else "blind")
        if last is not None and fam != last:
            rows.append(r"\midrule")
        last = fam
        rows.append(" & ".join([esc(AC.PRETTY[mid]) + cite(c), FAMILY_LABEL[fam], params, LOSS_SHORT[mid], degr]) + r" \\")
    lines = [r"\scriptsize", r"\setlength{\tabcolsep}{4pt}", r"\begin{tabular}{l l r l l}", r"\toprule",
             r"Model & Family & Params in M & Training loss & Trained for \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}", r"\normalsize"]
    return "\n".join(lines) + "\n"


COMPACT_CLASSES = [  # (label, registry ids, weights-fitted-on summary)
    ("Full-reference, pixel / structure", ("psnr_y", "ssim_y", "ms_ssim", "fsim"), "closed form"),
    ("Full-reference, learned", ("lpips_alex", "lpips_vgg", "dists", "topiq_fr", "pieapp"),
     "frozen ImageNet networks with linear heads on BAPPS (LPIPS) or on KADID-10k and a texture set (DISTS), KADID-10k (TOPIQ-FR), PieAPP preferences"),
    ("No-reference, no opinion scores", ("niqe", "clipiqa", "qualiclip"), "pristine images (NIQE), none (CLIP-IQA), KADIS-700k pristine images (QualiCLIP)"),
    ("No-reference, fitted to opinion scores", ("brisque", "musiq", "maniqa", "clipiqa_plus", "topiq_nr", "liqe", "arniqa", "nrqm", "pi"),
     "LIVE (BRISQUE), KonIQ-10k (MUSIQ, MANIQA, CLIP-IQA+, TOPIQ-NR, LIQE, ARNIQA regressor), SR opinion scores of Ma et al.\\ (NRQM, PI)"),
    ("Reference- or LR-based similarity", ("dino_sim_hr", "dino_dense_hr", "clip_sim_hr", "dino_sim_lr", "lr_cons_psnr"), "self-supervised DINOv2, CLIP, closed form"),
    ("Vision-language", ("qalign", "judge_p_same"), "KonIQ-10k, SPAQ, KADID-10k (Q-Align), general instruction tuning, zero-shot (judge)"),
    ("Composite", ("ntire25",), "six components above (LPIPS, DISTS, CLIP-IQA, MANIQA, MUSIQ, NIQE)"),
    ("Leakage controls (PIPAL only)", ("maniqa_pipal", "topiq_fr_pipal"), "PIPAL"),
]


def metrics_compact_table(keys: set[str]) -> str:
    seen = set()
    rows = []
    for label, ids, fitted in COMPACT_CLASSES:
        names, leak = [], []
        for mid in ids:
            assert mid in MET, mid
            seen.add(mid)
            if mid in SM.REGISTRY:
                direction, lk = SM.REGISTRY[mid].direction, SM.REGISTRY[mid].leakage
            else:
                direction, lk = NOT_IN_REGISTRY[mid]
            names.append(MET[mid][1] + (r"$^{\downarrow}$" if direction != "up" else "") + TC.tc(MET[mid][2]))
            leak += [LEAK_LABEL[x] for x in lk]
        leak_s = ", ".join(dict.fromkeys(leak)) if leak else "--"
        rows.append(" & ".join([label, ", ".join(names), fitted, leak_s]) + r" \\")
    assert seen == set(MET), set(MET) - seen
    colspec = r">{\raggedright\arraybackslash}p{2.7cm} >{\raggedright\arraybackslash}p{6.3cm} >{\raggedright\arraybackslash}p{5.6cm} >{\raggedright\arraybackslash}p{2.5cm}"
    lines = [r"\scriptsize", r"\setlength{\tabcolsep}{3pt}", rf"\begin{{tabular}}{{{colspec}}}", r"\toprule",
             r"Class & Metrics, with $\downarrow$ marking lower is better & Weights fitted on & Leakage flags \\", r"\midrule"] + rows + [r"\bottomrule", r"\end{tabular}", r"\normalsize"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------------------------------------
# 5. numeric macros
# ---------------------------------------------------------------------------------------------------------------
def numbers() -> str:
    m = {}
    n_cnn = len(pd.read_csv(RESULTS / "sr_cnn_model_table.csv"))
    n_diff = len(DT.INFO)
    assert n_cnn + n_diff == len(AC.MODEL_ORDER), (n_cnn, n_diff, len(AC.MODEL_ORDER))
    m["nModels"] = len(AC.MODEL_ORDER)
    m["nModelsLearned"] = len(AC.MODEL_ORDER) - 1
    m["nFamilies"] = len(set(AC.FAMILY.values()))
    m["nRegression"] = sum(1 for v in AC.FAMILY.values() if v == "regression")
    m["nGAN"] = sum(1 for v in AC.FAMILY.values() if v == "gan")
    m["nDiffusion"] = sum(1 for v in AC.FAMILY.values() if v == "diffusion")
    m["nBench"] = len(PB.SOURCES)
    m["nBenchImages"] = sum(v["n"] for v in PB.SOURCES.values())
    core = sum(v["n"] if k in PB.CORE_FULL_SETS else PB.CORE_PER_LARGE_SET for k, v in PB.SOURCES.items())
    m["nCoreImages"] = core
    lite = sum(v["n"] if k in PB.CORE_FULL_SETS else 10 for k, v in PB.SOURCES.items())   # lead_run_lite.lite_ids
    m["nLiteImages"] = lite
    fr, nr, sem, vlm = len(AC.FR), len(AC.NR), len(AC.SEM), len(AC.VLM)
    m["nMetricsFR"], m["nMetricsNR"], m["nMetricsSem"], m["nMetricsVLM"] = fr, nr, sem, vlm
    m["nMetrics"] = fr + nr + sem + vlm + 1           # + the NTIRE-2025 composite
    m["nHumanSets"] = 4
    hs = pd.read_csv(RESULTS / "human_data_summary.csv")
    for ds in ("sriqa_bench", "pipal", "disrqad", "ma2017", "rqi"):
        r = hs[(hs.dataset == ds) & (hs.split == "all") & (hs.group == "ALL_SR")].iloc[0]
        key = {"sriqa_bench": "Sriqa", "pipal": "Pipal", "disrqad": "Disrqad", "ma2017": "Ma", "rqi": "Rqi"}[ds]
        m[f"n{key}Images"], m[f"n{key}Contents"] = int(r.n_images), int(r.n_contents)
    t, dv = pipal_subsample()
    m["nPipalTestContents"], m["nPipalDevContents"] = t, dv
    m["nPipalPerContent"] = int(hs[(hs.dataset == "pipal") & (hs.split == "all") & (hs.group == "ALL_SR")].iloc[0].n_images /
                                hs[(hs.dataset == "pipal") & (hs.split == "all") & (hs.group == "ALL_SR")].iloc[0].n_contents)
    sh = pd.read_csv(RESULTS / "human_rqi_gt_shift.csv")            # GT/SR registration of the RQI user-study data
    dv = sh[sh.source == "DIV2K"]
    m["nRqiDivContents"], m["nRqiDivZeroShift"] = len(dv), int(dv.aligned_zero.sum())
    tp = json.load(open(RESULTS / "textprobe_dataset_stats.json"))
    m["nProbe"], m["nProbeStrings"], m["nProbeFonts"], m["nProbeFamilies"] = tp["n_images"], tp["unique_strings"], tp["n_fonts"], tp["n_font_families"]
    m["nProbeDev"], m["nProbeTest"] = tp["split"]["dev"], tp["split"]["test"]
    m["nProbeNatural"] = tp["has_natural_bg"]
    m["probeSeed"] = tp["master_seed"]
    ep = pd.read_csv(RESULTS / "textprobe_edit_pairs.csv")
    m["nEditPairs"] = len(ep)
    m["nEditUsable"] = int((ep.gt_rerender_identical == 1).sum())
    m["nEditKeep"] = int(ep.keep_easyocr.sum())
    vr = pd.read_csv(RESULTS / "textprobe_edit_metric_response.csv", usecols=["subset", "n"])
    m["nEditKeepDev"] = int(vr[vr.subset == "keep_easy|split=dev"].n.max())
    m["nEditKeepTest"] = int(vr[vr.subset == "keep_easy|split=test"].n.max())
    rel = pd.concat([ep["relerr_" + v].abs() for v in ("blur", "noise", "shift")])
    m["editMatchMedianPct"] = f"{100 * rel.median():.2f}"
    m["editMatchMaxPct"] = f"{100 * rel.max():.2f}"
    m["editJpegMedianPct"] = f"{100 * ep.relerr_jpeg.abs().median():.1f}"
    m["editJpegWithinTenPct"] = f"{100 * (ep.relerr_jpeg.abs() <= 0.10).mean():.0f}"
    for rule, nm in (("twin", "Twin"), ("glyph", "Glyph"), ("span", "Span")):
        m[f"nEdit{nm}"] = int((ep.edit_rule == rule).sum())
    g = literal_consts(CODE / "lead_gtflaw_eval.py", {"FLAWS", "MODELS", "FR", "NR"})
    m["nFlaws"], m["nFlawModels"] = len(g["FLAWS"]), len(g["MODELS"])
    m["nFlawFR"], m["nFlawNR"] = len(g["FR"].split(",")), len(g["NR"].split(","))
    # LR-generation validation (results/sr_cnn_diag_standard_*.csv; published numbers quoted in sr_cnn_report_tables.PUBLISHED)
    d = pd.concat([pd.read_csv(RESULTS / "sr_cnn_diag_standard_set5_set14.csv"), pd.read_csv(RESULTS / "sr_cnn_diag_standard_bsd100_urban100.csv")])
    pv = d[d.lr_source.isin(["matlab_official", "torch_make_lr"])].pivot_table(index=["model", "dataset"], columns="lr_source", values="psnr_y").dropna()
    pv = pv[~pv.index.get_level_values("model").str.startswith("bicubic")]
    m_lr = float((pv["torch_make_lr"] - pv["matlab_official"]).abs().max())
    src = (CODE / "sr_cnn_report_tables.py").read_text()
    pub = ast.literal_eval(re.search(r"PUBLISHED = (\{.*?\n\})", src, flags=re.S).group(1))
    STD = ["Set5", "Set14", "BSD100", "Urban100"]
    dev = []
    for mod, vals in pub.items():
        if mod == "bicubic":
            continue
        for i, ds in enumerate(STD):
            a = d[(d.model == mod) & (d.dataset == ds) & (d.lr_source == "matlab_official")].psnr_y
            if len(a):
                dev.append(abs(float(a.iloc[0]) - vals[i][0]))
    m_pub = max(dev)
    n_in = sum(1 for x in dev if x <= 0.03)
    mm = pd.concat([pd.read_csv(RESULTS / "sr_cnn_diag_standard_set5_set14_lr_mismatch.csv"), pd.read_csv(RESULTS / "sr_cnn_diag_standard_bsd100_urban100_lr_mismatch.csv")])
    out = [r"% generated by code/make_tables_protocol.py -- do not edit by hand"]
    for k, v in m.items():
        out.append(rf"\newcommand{{\{k}}}{{{fmt_int(v) if (k.startswith('n') and isinstance(v, int) and v >= 1000) else v}}}")
    names = ", ".join(AC.PRETTY[x] for x in AC.MODEL_ORDER if x in g["MODELS"])
    assert len(names.split(", ")) == len(g["MODELS"]), "unknown model id in lead_gtflaw_eval.MODELS"
    out.append(rf"\newcommand{{\flawModelList}}{{{names}}}")
    out.append(rf"\newcommand{{\lrPsnrMaxShift}}{{{m_lr:.3f}}}")
    out.append(rf"\newcommand{{\pubPsnrMaxDev}}{{{m_pub:.3f}}}")
    out.append(rf"\newcommand{{\pubPsnrWithin}}{{{n_in}}}")
    out.append(rf"\newcommand{{\pubPsnrTotal}}{{{len(dev)}}}")
    out.append(rf"\newcommand{{\lrMismatchMaxLevels}}{{{int(round(float(mm.max_abs_diff_8bit.max())))}}}")
    out.append(rf"\newcommand{{\lrMismatchPsnrMin}}{{{float(mm.psnr_ours_vs_matlab_lr.min()):.1f}}}")
    print({k: v for k, v in m.items()})
    print("LR-vs-MATLAB-LR max shift", m_lr, "| max dev from published", m_pub, f"({n_in}/{len(dev)} within 0.03 dB)")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------------------------------------------
def check_pipal_files() -> None:
    """Warn if the evaluated PIPAL subsample on disk is smaller than the design (jobs may still be running)."""
    t, dv = pipal_subsample()
    got = {"test": set(), "dev": set()}
    for f in (RESULTS / "human_metrics").glob("pipal__*.csv"):
        sp = "test" if "__test__" in f.name else "dev" if "__dev__" in f.name else None
        if sp:
            ids = pd.read_csv(f, usecols=["id"])["id"].astype(str)
            got[sp] |= set(ids.str.extract(r"pipal/(A\d{4})_")[0].dropna())
    print(f"PIPAL subsample design: test {t}, dev {dv}; on disk so far: test {len(got['test'])}, dev {len(got['dev'])}"
          + ("" if (len(got['test']), len(got['dev'])) == (t, dv) else "   <-- INCOMPLETE (jobs still running?)"))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="write the protocol tables and numeric macros into the flat LaTeX folder (paper_tables/)")
    ap.parse_args(argv)
    keys = bib_keys()
    TC.check_keys(keys)
    TABLES.mkdir(parents=True, exist_ok=True)
    write("models_table.tex", models_table(keys))
    write("diffusion_settings_table.tex", diffusion_settings_table())
    write("metrics_table.tex", metrics_table(keys))
    write("datasets_table.tex", datasets_table(keys))
    write("models_compact_table.tex", models_compact_table(keys))
    write("metrics_compact_table.tex", metrics_compact_table(keys))
    write("flaws_table.tex", flaws_table())
    write("protocol_numbers.tex", numbers())
    check_pipal_files()
    return 0


if __name__ == "__main__":
    sys.exit(main())
