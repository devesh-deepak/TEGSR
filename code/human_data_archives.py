"""human_data_archives.py -- record URL / size / SHA-256 of every archive the human-data agent downloaded
(brief rule 5: "Record URL + SHA-256 + license for every dataset you use").  Writes results/human_data_archives.csv.

Hashes are read from the files saved during the download (sha256_*.txt next to the archives) or computed when the
archive is still on disk; 'verified_against' says what the hash was compared with.  Run BEFORE deleting archives.
"""
import os
import sys, pathlib, hashlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import pandas as pd

HUMAN = pathlib.Path(str(Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1])) / "workdir") + "/human")
OUT = pathlib.Path(__file__).resolve().parent.parent / "results" / "human_data_archives.csv"


def sha256(p, chunk=1 << 22):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def read_sha_file(p):
    out = {}
    for line in open(p):
        parts = line.split()
        if len(parts) >= 2:
            out[pathlib.Path(parts[-1]).name] = parts[0]
    return out


rows = []


def add(dataset, rel, url, verified, sha=None, note=""):
    p = HUMAN / dataset.split(":")[0] / rel
    size = p.stat().st_size if p.exists() else None
    if sha is None and p.exists():
        sha = sha256(p)
    rows.append(dict(dataset=dataset, file=rel, url=url, bytes=size, sha256=sha, verified_against=verified, note=note))


pip_sha = read_sha_file(HUMAN / "pipal/sha256_downloads.txt")
for f in ["Train_Ref.zip", "Train_Label.zip", "Distortion_1.zip", "Distortion_2.zip", "Distortion_3.zip", "Distortion_4.zip"]:
    add("pipal", f"dl_hf_Yarimasune/{f}", f"https://huggingface.co/datasets/Yarimasune/PIPAL/resolve/main/{f}",
        "HF LFS sha256 (commit 254e0150); " + ("also identical to the official Google-Drive copy (Train_Label.zip)" if f == "Train_Label.zip" else
                                              "official Drive folder 1G4fLeDcq6uQQmYdkjYUHhzyel4Pz81p- lists the same file names"),
        sha=pip_sha[f], note="third-party mirror of the official NTIRE-2021 PIPAL train release (licence on the mirror card: apache-2.0, set by the uploader; authors state none)")
add("sriqa_bench", "dl_hf_Anbinh93/SRIQA-Bench.zip", "https://huggingface.co/datasets/Anbinh93/diffIQA/resolve/main/SRIQA-Bench/SRIQA-Bench.zip",
    "HF LFS sha256 (commit c11d1eaf); byte size equals the official Drive file (508 MiB)",
    sha="ac641f9706284375fcba66f2529c545cb213165182ded7413ab052d6086a79ea",
    note="third-party mirror; official source https://drive.google.com/file/d/1LhtLNDl6Jxw... was over quota for gdown at download time")
rq = read_sha_file(HUMAN / "rqi_data/sha256_download.txt")
add("rqi_data", "dl_gdrive/Datasets_SR_Evaluation.zip", "https://drive.google.com/file/d/1PI1VctuKJNS4EmRZeieoAsrzCmR4CVEs/view",
    "no published hash; link taken from the official repo README (CVC-Color/rqi)", sha=rq["Datasets_SR_Evaluation.zip"],
    note="RQI authors' study data: SR outputs of 7 models + user_scores.csv; GT images NOT included")
gt = read_sha_file(HUMAN / "rqi_data/sha256_gt_archives.txt")
add("rqi_data", "gt_dl_div2k_deepinv/DIV2K_valid_HR.zip", "https://huggingface.co/datasets/deepinv/DIV2K/resolve/main/DIV2K_valid_HR.zip",
    "equals the lead's data/PROVENANCE.json sha256 and the Anbinh93 mirror LFS oid", sha=gt["DIV2K_valid_HR.zip"], note="GT for the RQI DIV2K contents (0801-0900)")
add("rqi_data", "gt_dl_realsr_Xeno73/RealSR(V3).zip", "https://huggingface.co/datasets/Xeno73/RealSR/resolve/main/RealSR(V3).zip",
    "HF LFS sha256 (commit 31d8a853)", sha=gt["RealSR(V3).zip"], note="GT = Test/4/*_HR.png (100 images); card licence: mit (uploader)")
add("rqi_data", "gt_dl_drealsr_asksns/Test_x4.zip", "https://huggingface.co/datasets/asksnskksnfapjgwanga/DrealSR/resolve/main/Test_x4.zip",
    "HF LFS sha256 (commit 7b805ca5)", sha=gt["Test_x4.zip"], note="GT = Test_x4/test_HR/*_x4.png (93 images), centre-cropped to the SR size")
add("ma2017", "dl_gdrive/SRimages.zip", "https://drive.google.com/open?id=0B8-i_hZvGyZNNDc3NW1NaHZkTm8", "no published hash; link from the authors' project page",
    sha="fc151a9c1e01450ae06c1f335be208349073dce592dce3f0aaef82bcec3aa320")
add("ma2017", "dl_gdrive/sr_metric_data.zip", "https://drive.google.com/open?id=0B8-i_hZvGyZNTmpmeDdvc25zWW8", "no published hash; link from the authors' project page",
    sha="630dbac59bd34836aa3255a1b41917efd7ef15507793ab2996e89c812d3cc54d")
for f in ["mos_diffusion_SR.csv", "mos_classic_SR.csv", "votes_diffusion_SR.csv", "votes_classic_SR.csv", "hr_source_links.csv"]:
    add("disrqad", f"data/metadata/{f}", f"https://huggingface.co/datasets/visualprior/DISRQAD/resolve/c1785fbf7c01b426c4d7ade6d71a19d65fc5851c/metadata/{f}",
        "downloaded at a pinned commit; images: per-file size check vs the repo listing", note="images (2,722 SR + 2,455 LR) are individual files, see subset_manifest.csv")
pd.DataFrame(rows).to_csv(OUT, index=False)
print(pd.DataFrame(rows)[["dataset", "file", "bytes", "sha256"]].to_string())
