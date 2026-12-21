"""run_afine.py -- A-FINE (Chen, Wu, Ma, Zhang, CVPR 2025) through the inputs of the four diagnostics of the audit.

    SRQ_SCR=<images> SRQ_HUMAN_DIR=<images>/human CUDA_VISIBLE_DEVICES=5 python -I run_afine.py --phase all
    phases: human (SRIQA-Bench, PIPAL evaluated subset) | bench (17 models x 139 core images) | gtflaw (10 models x 7 flaws x 139 images)
            | textprobe (17 SR outputs x 600 probe images) | edits (one-glyph edit and benign corruptions of the 600 probe images)
            | seed2 (second sampling seed of the five diffusion models, noise floor of D2)

Metric: pyiqa 0.1.17 'afine_all' (the final A-FINE score, full-reference, lower = better), 'afine_fr' (fidelity term) and 'afine_nr' (naturalness term of the
distorted image).  One CLIP ViT-B/32 forward pass of the two images gives all three; the function below repeats AFINE.forward of pyiqa 0.1.17 line by line and
returns the three outputs plus the naturalness of the reference (afine_nr_ref).  --verify compares it with the three pyiqa metrics on a sample.
Everything else of the study stayed on pyiqa 0.1.14.1 (see docs/revision_round4_results.md); A-FINE did not exist there.

Conventions
* orientation: pyiqa marks all A-FINE outputs 'lower_better'; the analysis multiplies by -1 (higher = better), as for LPIPS, DISTS and NIQE;
* A-FINE needs H and W divisible by 32 (ViT-B/32): images are centre-cropped to the largest multiple of 32 (at most 512 px per side, the Protocol-v1 crop),
  the same crop for the distorted and the reference image; 512, 288 and 256 px images are not changed;
* fp32, TF32 off, batch size 1, deterministic cuDNN, no augmentation.
Output (resumable, atomic writes): results/afine/<phase>[_<dataset>].csv with the identifying columns of the phase and
afine_all, afine_fr, afine_nr, afine_nr_ref (raw pyiqa values, lower = better).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srq_paths import DATA, RESULTS, SRDIR  # noqa: E402

OUT = RESULTS / "afine"
COLS = ["afine_all", "afine_fr", "afine_nr", "afine_nr_ref"]
MAXSIDE = 512


def load(path) -> torch.Tensor:
    x = torch.from_numpy(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8).copy()).permute(2, 0, 1).float().div_(255.0)[None]
    return x


def crop32(x: torch.Tensor) -> torch.Tensor:
    _, _, h, w = x.shape
    h2, w2 = min(h, MAXSIDE) - min(h, MAXSIDE) % 32, min(w, MAXSIDE) - min(w, MAXSIDE) % 32
    top, left = (h - h2) // 2, (w - w2) // 2
    return x[:, :, top:top + h2, left:left + w2]


class Afine:
    def __init__(self, device="cuda"):
        import pyiqa
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        self.device = torch.device(device)
        self.metric = pyiqa.create_metric("afine_all", device=self.device)
        self.net = self.metric.net
        self.version = pyiqa.__version__

    @torch.no_grad()
    def __call__(self, dis: torch.Tensor, ref: torch.Tensor) -> dict:
        from torchvision.transforms.functional import normalize
        n = self.net
        d = normalize(crop32(dis).to(self.device).clone().squeeze(0), n.mean, n.std).unsqueeze(0)
        r = normalize(crop32(ref).to(self.device).clone().squeeze(0), n.mean, n.std).unsqueeze(0)
        assert d.shape == r.shape and d.shape[2] % 32 == 0 and d.shape[3] % 32 == 0, (d.shape, r.shape)
        _, feat_d = n.clip_model.encode_image(d)
        _, feat_r = n.clip_model.encode_image(r)
        nat_d = n.net_scale_nr(n.net_qhead(d, feat_d))
        nat_r = n.net_scale_nr(n.net_qhead(r, feat_r))
        fid = n.net_scale_fr(n.net_dhead(d, r, feat_d, feat_r))
        allv = n.adapter(nat_d, nat_r, fid)
        return dict(afine_all=float(allv.reshape(-1)[0]), afine_fr=float(fid.reshape(-1)[0]), afine_nr=float(nat_d.reshape(-1)[0]),
                    afine_nr_ref=float(nat_r.reshape(-1)[0]))


def verify(af: Afine, pairs, n=6):
    """Compare the one-pass function with the three registered pyiqa metrics on a few pairs."""
    import pyiqa
    ms = {k: pyiqa.create_metric(k, device=af.device) for k in ("afine_all", "afine_fr", "afine_nr")}
    worst = 0.0
    for dp, rp in pairs[:n]:
        d, r = crop32(load(dp)), crop32(load(rp))
        mine = af(d, r)
        ref = dict(afine_all=float(ms["afine_all"](d.to(af.device), r.to(af.device))), afine_fr=float(ms["afine_fr"](d.to(af.device), r.to(af.device))),
                   afine_nr=float(ms["afine_nr"](d.to(af.device))))
        for k, v in ref.items():
            worst = max(worst, abs(v - mine[k]))
    print(f"[verify] max |one-pass - pyiqa| over {min(n, len(pairs))} pairs and 3 outputs: {worst:.2e}", flush=True)
    return worst


def run_jobs(af: Afine, name: str, keys: pd.DataFrame, dpaths, rpaths, key_cols, verify_first=False):
    """keys: DataFrame of identifying columns; dpaths / rpaths: lists of paths (reference path may be None -> skipped)."""
    out = OUT / f"{name}.csv"
    OUT.mkdir(parents=True, exist_ok=True)
    done = {}
    if out.exists():
        old = pd.read_csv(out, dtype={c: str for c in key_cols})
        done = {tuple(r[c] for c in key_cols): r for r in old.to_dict("records")}
        print(f"[{name}] resuming: {len(done)} rows", flush=True)
    if verify_first:
        verify(af, list(zip(dpaths, rpaths)))
    rows = list(done.values())
    t0, n_new = time.time(), 0
    for i, (kv, dp, rp) in enumerate(zip(keys.to_dict("records"), dpaths, rpaths)):
        key = tuple(str(kv[c]) for c in key_cols)
        if key in done or rp is None:
            continue
        res = af(load(dp), load(rp))
        rows.append({**{c: str(kv[c]) for c in key_cols}, **{k: kv[k] for k in kv if k not in key_cols}, **res})
        n_new += 1
        if n_new % 250 == 0:
            tmp = out.with_suffix(".tmp")
            pd.DataFrame(rows).to_csv(tmp, index=False)
            os.replace(tmp, out)
            print(f"[{name}] {i + 1}/{len(keys)} ({n_new} new, {time.time() - t0:.0f}s)", flush=True)
    tmp = out.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(tmp, index=False)
    os.replace(tmp, out)
    print(f"[{name}] DONE {len(rows)} rows ({n_new} new) in {time.time() - t0:.0f}s -> {out}", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
def phase_human(af):
    import human_data as H
    for ds in ("sriqa_bench", "pipal"):
        df = H.load_sriqa_bench(include_gt=False) if ds == "sriqa_bench" else H.load_pipal()
        if ds == "pipal":                                       # the evaluated subset = the rows of the published metric files
            ids = set()
            for f in sorted((RESULTS / "human_metrics").glob("pipal__*.csv")):
                ids |= set(pd.read_csv(f, dtype={"id": str})["id"])
            df = df[df["id"].isin(ids)]
        df = df.sort_values("id").reset_index(drop=True)
        print(f"[human] {ds}: {len(df)} rows, {df.content_id.nunique()} contents", flush=True)
        run_jobs(af, f"human_{ds}", df[["id"]], df["dist_path"].tolist(), df["ref_path"].tolist(), ["id"], verify_first=(ds == "sriqa_bench"))


def phase_bench(af):
    bm = pd.read_csv(RESULTS / "bench_master.csv", usecols=["model", "dataset", "image_id"], dtype={"image_id": str})
    bm = bm.sort_values(["model", "dataset", "image_id"]).reset_index(drop=True)
    d = [str(SRDIR / m / ds / f"{i}.png") for m, ds, i in zip(bm.model, bm.dataset, bm.image_id)]
    r = [str(DATA / ds / "HR" / f"{i}.png") for ds, i in zip(bm.dataset, bm.image_id)]
    run_jobs(af, "bench", bm, d, r, ["model", "dataset", "image_id"])


def phase_gtflaw(af):
    parts = []
    for f in sorted((RESULTS / "gtflaw").glob("fr__*.csv")):
        _, model, flaw, ds = f.stem.split("__")
        x = pd.read_csv(f, usecols=["image_id"], dtype={"image_id": str})
        x["model"], x["flaw"], x["dataset"] = model, flaw, ds
        parts.append(x)
    g = pd.concat(parts, ignore_index=True).sort_values(["model", "flaw", "dataset", "image_id"]).reset_index(drop=True)
    d = [str(SRDIR / m / ds / f"{i}.png") for m, ds, i in zip(g.model, g.dataset, g.image_id)]
    froot = Path(os.environ.get("SRQ_SCR", str(DATA.parent))) / "data_flaw"
    r = [str(froot / ds / fl / f"{i}.png") for ds, fl, i in zip(g.dataset, g.flaw, g.image_id)]
    run_jobs(af, "gtflaw", g, d, r, ["model", "flaw", "dataset", "image_id"])


def phase_textprobe(af):
    parts = []
    for f in sorted((RESULTS / "metrics_textprobe").glob("*__textprobe.csv")):
        m = f.name.split("__")[0]
        x = pd.read_csv(f, usecols=["image_id"], dtype={"image_id": str})
        x["model"] = m
        parts.append(x)
    t = pd.concat(parts, ignore_index=True)
    t = t[t.model != "hr"].sort_values(["model", "image_id"]).reset_index(drop=True)          # 'hr' = the ground truth itself (no SR output folder)
    d = [str(SRDIR / m / "textprobe" / f"{i}.png") for m, i in zip(t.model, t.image_id)]
    r = [str(DATA / "textprobe" / "HR" / f"{i}.png") for i in t.image_id]
    run_jobs(af, "textprobe", t, d, r, ["model", "image_id"])


def phase_edits(af):
    per = pd.read_csv(RESULTS / "textprobe_edit_metrics_per_image.csv", usecols=["id", "variant"])
    per = per[per.variant != "GT"].sort_values(["id", "variant"]).reset_index(drop=True)
    edits = DATA / "textprobe_edits"
    d = [str(edits / v / f"{i}.png") for i, v in zip(per.id, per.variant)]
    r = [str(edits / "GT" / f"{i}.png") for i in per.id]
    run_jobs(af, "edits", per, d, r, ["id", "variant"])


def phase_seed2(af):
    """Second sampling seed of the five diffusion models (noise floor of D2): sr/<model>_s2/<dataset>/<id>.png against the clean HR."""
    parts = []
    for f in sorted((RESULTS / "metrics_seed2").glob("*__*.csv")):
        m, ds = f.stem.split("__")
        x = pd.read_csv(f, usecols=["image_id"], dtype={"image_id": str})
        x["model"], x["dataset"] = m.replace("_s2", ""), ds
        parts.append(x)
    g = pd.concat(parts, ignore_index=True).sort_values(["model", "dataset", "image_id"]).reset_index(drop=True)
    d = [str(SRDIR / f"{m}_s2" / ds / f"{i}.png") for m, ds, i in zip(g.model, g.dataset, g.image_id)]
    r = [str(DATA / ds / "HR" / f"{i}.png") for ds, i in zip(g.dataset, g.image_id)]
    run_jobs(af, "seed2", g, d, r, ["model", "dataset", "image_id"])


PHASES = {"human": phase_human, "bench": phase_bench, "gtflaw": phase_gtflaw, "textprobe": phase_textprobe, "edits": phase_edits, "seed2": phase_seed2}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="all")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args(argv)
    af = Afine(a.device)
    print(f"[afine] pyiqa {af.version}, torch {torch.__version__}, device {af.device}", flush=True)
    for ph in (list(PHASES) if a.phase == "all" else a.phase.split(",")):
        PHASES[ph](af)
    return 0


if __name__ == "__main__":
    sys.exit(main())
