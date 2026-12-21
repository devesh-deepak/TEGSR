"""prep_benchmarks.py -- build the Evaluation-Protocol-v1 benchmark folders (owner: SR-CNN agent).

Obtains the ORIGINAL public HR images of Set5, Set14, BSD100, Urban100 (HF `eugenesiow/*` dataset repos,
raw tarballs) and DIV2K validation 0801-0900 (HF `deepinv/DIV2K`, file DIV2K_valid_HR.zip), then, following
Protocol v1,

    HR_eval = srq_common.crop_to_multiple(HR, 4, max_size=512)      (centre crop)
    LR      = srq_common.make_lr(HR_eval)                           (antialiased bicubic /4, uint8-quantised)

and writes
    $SCR/data/<ds>/HR/<id>.png      (the cropped HR that every metric uses)
    $SCR/data/<ds>/LR/<id>.png
    $SCR/data/MANIFEST.csv          one row per image (original size, crop box, source file, sha256, core flag, ...)
    $SCR/data/PROVENANCE.json       repo ids, commit hashes, archive URLs + SHA-256, licence notes
    $SCR/data/READY                 (empty flag; only when every count check passed)

`id` = original file stem (baby, 101085, img_001, 0801, ...); "sorted by file id" = plain string sort of the stem
(identical to `srq_common.list_images`).  core = set5 + set14 + first 40 (sorted) of bsd100/urban100/div2k_val.

Usage (python -I; everything is passed as arguments, nothing is executed from the download directories):
    python -I prep_benchmarks.py [--scr DIR] [--work DIR] [--datasets set5 set14 ...] [--no-ready]
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import csv
import json
import tarfile
import zipfile
from pathlib import Path

import numpy as np
from PIL import Image


class _Lazy:
    """Heavy modules (torch, srq_common) are imported on first use, so that the constants of this file can be read without torch."""
    def __init__(self, name):
        self._name, self._mod = name, None

    def __getattr__(self, attr):
        if self._mod is None:
            import importlib
            self._mod = importlib.import_module(self._name)
        return getattr(self._mod, attr)


torch = _Lazy("torch")
C = _Lazy("srq_common")

# dataset id -> (HF repo, file in repo, archive kind, folder inside archive, expected count, licence note)
SOURCES = {
    "set5": dict(repo="eugenesiow/Set5", file="data/Set5_HR.tar.gz", kind="tar", inner="Set5_HR", n=5,
                 homepage="http://people.rennes.inria.fr/Aline.Roumy/results/SR_BMVC12.html",
                 licence="HF dataset card: license=other (original: Bevilacqua et al., BMVC 2012); research use"),
    "set14": dict(repo="eugenesiow/Set14", file="data/Set14_HR.tar.gz", kind="tar", inner="Set14_HR", n=14,
                  homepage="https://sites.google.com/site/romanzeyde/research-interests",
                  licence="HF dataset card: license=other (original: Zeyde et al., 2010); research use"),
    "bsd100": dict(repo="eugenesiow/BSD100", file="data/BSD100_HR.tar.gz", kind="tar", inner="BSD100_HR", n=100,
                   homepage="https://www2.eecs.berkeley.edu/Research/Projects/CS/vision/bsds/",
                   licence="HF dataset card: license=other (BSDS300 test set, Martin et al., ICCV 2001); research use"),
    "urban100": dict(repo="eugenesiow/Urban100", file="data/Urban100_HR.tar.gz", kind="tar", inner="Urban100_HR", n=100,
                     homepage="https://github.com/jbhuang0604/SelfExSR",
                     licence="HF dataset card: cc-by-4.0 (Flickr CC images, Huang et al., CVPR 2015)"),
    "div2k_val": dict(repo="deepinv/DIV2K", file="DIV2K_valid_HR.zip", kind="zip", inner="DIV2K_valid_HR", n=100,
                      homepage="https://data.vision.ee.ethz.ch/cvl/DIV2K/",
                      licence="DIV2K: academic research use only; copyright belongs to the original image owners "
                              "(licence text of the eugenesiow/Div2k loader script); deepinv/DIV2K card has no licence field"),
}
CORE_PER_LARGE_SET = 40
CORE_FULL_SETS = {"set5", "set14"}


def safe_extract(archive: Path, kind: str, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    if kind == "tar":
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")          # py>=3.12 safe extraction filter
    else:
        with zipfile.ZipFile(archive) as z:
            for n in z.namelist():
                assert not n.startswith("/") and ".." not in Path(n).parts, f"unsafe member {n}"
            z.extractall(dest)


def fetch(ds: str, work: Path) -> tuple[Path, dict]:
    """Download (if needed) and extract the source archive of dataset `ds`; return (image dir, provenance)."""
    from huggingface_hub import HfApi, hf_hub_download
    s = SOURCES[ds]
    dl = work / f"dl_{ds}"
    ex = work / f"ex_{ds}"
    arch = dl / s["file"]
    if not arch.exists():
        hf_hub_download(repo_id=s["repo"], filename=s["file"], repo_type="dataset", local_dir=str(dl))
    try:
        sha = HfApi().dataset_info(s["repo"]).sha
    except Exception as e:                                   # network hiccup must not kill the prep
        sha = f"UNKNOWN({type(e).__name__})"
    if not (ex / s["inner"]).is_dir():
        safe_extract(arch, s["kind"], ex)
    prov = dict(dataset=ds, hf_repo=s["repo"], hf_commit=sha, archive=s["file"],
                url=f"https://huggingface.co/datasets/{s['repo']}/resolve/main/{s['file']}",
                archive_bytes=arch.stat().st_size, archive_sha256=C.sha256_file(arch),
                homepage=s["homepage"], licence=s["licence"], expected_count=s["n"])
    return ex / s["inner"], prov


def crop_box(h: int, w: int, multiple: int = 4, max_size: int = 512) -> tuple[int, int, int, int]:
    """(top, left, ch, cw) -- identical arithmetic to srq_common.crop_to_multiple."""
    ch, cw = min(h, max_size), min(w, max_size)
    ch, cw = ch - ch % multiple, cw - cw % multiple
    return (h - ch) // 2, (w - cw) // 2, ch, cw


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scr", default=str(C.SCR))
    ap.add_argument("--work", default=None, help="download/extract dir (default $SCR/work/sr_cnn)")
    ap.add_argument("--datasets", nargs="+", default=C.BENCHMARKS)
    ap.add_argument("--no-ready", action="store_true")
    a = ap.parse_args()
    scr = Path(a.scr)
    data = scr / "data"
    work = Path(a.work) if a.work else scr / "work" / "sr_cnn"
    work.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)

    rows, provs, ok = [], {}, True
    for ds in a.datasets:
        src_dir, prov = fetch(ds, work)
        files = sorted(p for p in src_dir.iterdir() if p.suffix.lower() in C.IMG_EXT)
        n_exp = SOURCES[ds]["n"]
        print(f"[{ds}] {len(files)} source files (expected {n_exp}) in {src_dir}", flush=True)
        if len(files) != n_exp:
            ok = False
        prov["found_count"] = len(files)
        provs[ds] = prov
        # "sorted by file id": plain string sort of the stem (== srq_common.list_images order)
        stems = sorted(p.stem for p in files)
        by_stem = {p.stem: p for p in files}
        for i, stem in enumerate(stems):
            p = by_stem[stem]
            im = Image.open(p)
            mode = im.mode
            assert mode in ("RGB", "L", "P", "RGBA"), (p, mode)
            rgb = np.asarray(im.convert("RGB"), dtype=np.uint8)
            H, W = rgb.shape[:2]
            hr_full = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float().div_(255.0)[None]
            top, left, ch, cw = crop_box(H, W)
            hr = C.crop_to_multiple(hr_full, C.SCALE, max_size=512)
            assert hr.shape[-2:] == (ch, cw), (hr.shape, (ch, cw))
            assert torch.equal(hr, hr_full[:, :, top:top + ch, left:left + cw])
            lr = C.make_lr(hr)
            assert lr.shape[-2:] == (ch // C.SCALE, cw // C.SCALE)
            hr_path = data / ds / "HR" / f"{stem}.png"
            lr_path = data / ds / "LR" / f"{stem}.png"
            C.save_rgb(hr, hr_path)
            C.save_rgb(lr, lr_path)
            # round-trip checks: the stored HR equals the source pixels inside the crop box, LR round-trips exactly
            back = np.asarray(Image.open(hr_path).convert("RGB"))
            assert np.array_equal(back, rgb[top:top + ch, left:left + cw]), f"HR mismatch {ds}/{stem}"
            assert torch.equal(C.load_rgb(lr_path), lr), f"LR mismatch {ds}/{stem}"
            core = int(ds in CORE_FULL_SETS or i < CORE_PER_LARGE_SET)
            rows.append(dict(dataset=ds, id=stem, H=H, W=W, crop_top=top, crop_left=left, crop_h=ch, crop_w=cw,
                             lr_h=ch // C.SCALE, lr_w=cw // C.SCALE, source_file=f"{prov['hf_repo']}:{SOURCES[ds]['inner']}/{p.name}",
                             source_sha256=C.sha256_file(p), core=core, src_mode=mode,
                             hr_sha256=C.sha256_file(hr_path), lr_sha256=C.sha256_file(lr_path)))
        print(f"[{ds}] wrote {len(stems)} HR/LR pairs; core={sum(r['core'] for r in rows if r['dataset'] == ds)}", flush=True)

    # for a partial (--datasets subset) run, merge with the rows already on disk so MANIFEST stays complete
    man = data / "MANIFEST.csv"
    keep = []
    if man.exists() and set(a.datasets) != set(C.BENCHMARKS):
        with open(man, newline="") as f:
            keep = [r for r in csv.DictReader(f) if r["dataset"] not in a.datasets]
    order = {d: i for i, d in enumerate(C.BENCHMARKS)}
    allrows = sorted(keep + rows, key=lambda r: (order.get(r["dataset"], 99), r["id"]))
    cols = list(rows[0].keys())
    with open(man, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(allrows)
    pj = data / "PROVENANCE.json"
    old = json.loads(pj.read_text()) if pj.exists() else {}
    old.update(provs)
    pj.write_text(json.dumps(old, indent=2))

    n_core = sum(int(r["core"]) for r in allrows)
    print(f"MANIFEST rows={len(allrows)} core={n_core}")
    if ok and not a.no_ready and set(C.BENCHMARKS) <= {r["dataset"] for r in allrows}:
        counts = {d: sum(1 for r in allrows if r["dataset"] == d) for d in C.BENCHMARKS}
        assert counts == dict(set5=5, set14=14, bsd100=100, urban100=100, div2k_val=100), counts
        assert n_core == 139, n_core
        (data / "READY").touch()
        print("READY written", counts)
    elif not ok:
        print("COUNT CHECK FAILED -- READY not written")


if __name__ == "__main__":
    main()
