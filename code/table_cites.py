"""table_cites.py -- the single dictionary that maps every method, metric, model and dataset named in a table to its BibTeX key.

Author's comment 22: "cite the methods or metrics used in the tables".  Both generator scripts (make_tables_protocol.py,
make_tables_results.py) import this module, so each name is cited in exactly one way in every table.
Every key is checked against paper_tables/refs.bib when a script runs (check_keys); no reference is invented here, all keys
were already cited in the text of the article before this module existed.
"""
from __future__ import annotations

import re
from pathlib import Path

WORK = Path(__file__).resolve().parent.parent
BIB = WORK / "paper_tables" / "refs.bib"

# metric id (srq_metrics.REGISTRY / an_common) -> BibTeX key(s)
METRIC_CITE = {
    "psnr_y": "wang2009mean,huynh2008scope", "ssim_y": "wang2004image", "ms_ssim": "wang2003multiscale", "fsim": "zhang2011fsim",
    "lpips_alex": "zhang2018unreasonable", "lpips_vgg": "zhang2018unreasonable", "dists": "ding2020image",
    "topiq_fr": "chen2024topiq", "topiq_fr_pipal": "chen2024topiq", "topiq_nr": "chen2024topiq", "pieapp": "prashnani2018pieapp",
    "niqe": "mittal2012making", "brisque": "mittal2012no", "nrqm": "ma2017learning", "pi": "blau2018pirm", "musiq": "ke2021musiq",
    "maniqa": "yang2022maniqa", "maniqa_pipal": "yang2022maniqa", "clipiqa": "wang2023exploring", "clipiqa_plus": "wang2023exploring",
    "liqe": "zhang2023blind", "arniqa": "agnolucci2024arniqa", "qualiclip": "agnolucci2024qualiclip",
    "dino_sim_hr": "oquab2024dinov2", "dino_dense_hr": "oquab2024dinov2", "dino_sim_lr": "oquab2024dinov2",
    "clip_sim_hr": "radford2021learning", "lr_cons_psnr": "",            # LR-consistency is defined in this study
    "qalign": "wu2024qalign", "judge_p_same": "qwen2026qwen35",
    "ntire25": "chen2025ntire", "ntire25_img": "chen2025ntire", "ntire25_nr": "chen2025ntire",
    "mse_rgb": "",                                                        # positive control of the edit-pair matching
}

# model id (an_common.MODEL_ORDER) -> BibTeX key(s)
MODEL_CITE = {
    "bicubic": "", "edsr": "lim2017enhanced", "rrdb_psnr": "wang2018esrgan", "swinir_cls": "liang2021swinir",
    "swin2sr_cls": "conde2022swin2sr", "hat_l": "chen2023activating", "bsrnet": "zhang2021designing",
    "realesrnet": "wang2021realesrgan", "esrgan": "wang2018esrgan", "bsrgan": "zhang2021designing",
    "realesrgan": "wang2021realesrgan", "swinir_gan": "liang2021swinir", "ldm_sr": "rombach2022high",
    "sd_x4": "stability2022sdx4", "resshift": "yue2023resshift", "osediff": "wu2024one", "seesr": "wu2024seesr",
}

# human-rated datasets and benchmarks
DATASET_CITE = {
    "sriqa_bench": "chen2025toward", "pipal": "gu2020pipal", "disrqad": "kukuzei2026disrqad", "ma2017": "ma2017learning", "rqi": "su2026bridging",
    "set5": "bevilacqua2012low", "set14": "zeyde2012single", "bsd100": "martin2001database", "urban100": "huang2015single", "div2k_val": "agustsson2017ntire",
}

# display names that occur in table cells -> registry id (for the few tables that carry only display names)
NAME_TO_ID = {
    "PSNR": "psnr_y", "SSIM": "ssim_y", "MS-SSIM": "ms_ssim", "FSIM": "fsim", "LPIPS": "lpips_alex", "LPIPS-VGG": "lpips_vgg", "DISTS": "dists",
    "TOPIQ-FR": "topiq_fr", "PieAPP": "pieapp", "NIQE": "niqe", "BRISQUE": "brisque", "NRQM": "nrqm", "PI": "pi", "MUSIQ": "musiq", "MANIQA": "maniqa",
    "CLIP-IQA": "clipiqa", "CLIP-IQA+": "clipiqa_plus", "TOPIQ-NR": "topiq_nr", "LIQE": "liqe", "ARNIQA": "arniqa", "QualiCLIP": "qualiclip",
    "DINO-sim": "dino_sim_hr", "DINO-dense": "dino_dense_hr", "CLIP-sim": "clip_sim_hr", "LR-cons.": "lr_cons_psnr", "Q-Align": "qalign",
    "VLM judge": "judge_p_same", "NTIRE-25 score": "ntire25", "NTIRE-25": "ntire25",
}


def check_keys(keys: set[str] | None = None) -> None:
    """Every key used in the three dictionaries must exist in paper_tables/refs.bib."""
    have = keys if keys is not None else set(re.findall(r"^@\w+\{([^,\s]+),", BIB.read_text(), flags=re.M))
    for d in (METRIC_CITE, MODEL_CITE, DATASET_CITE):
        for name, ks in d.items():
            for k in filter(None, ks.split(",")):
                assert k in have, f"BibTeX key {k!r} (for {name}) is not in refs.bib"


def tc(keys: str) -> str:
    """'~\\cite{keys}' or nothing."""
    return rf"~\cite{{{keys}}}" if keys else ""


def mcite(mid: str) -> str:
    return tc(METRIC_CITE.get(mid, ""))


def kcite(model_id: str) -> str:
    return tc(MODEL_CITE.get(model_id, ""))


def dcite(ds: str) -> str:
    return tc(DATASET_CITE.get(ds, ""))


def cited_metric(mid: str, label: str) -> str:
    """Typeset label followed by the citation of metric `mid`."""
    return label + mcite(mid)


def cited_name(label: str) -> str:
    """Cite a metric by its display name (labels that are not in NAME_TO_ID are returned unchanged)."""
    return label + mcite(NAME_TO_ID.get(label, "")) if label in NAME_TO_ID else label
