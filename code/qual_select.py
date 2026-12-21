"""qual_select.py -- deterministic selection of the qualitative examples (no choice by eye).

Pool: core images of Set5, Set14, BSD100 and Urban100 (DIV2K excluded for licence reasons) in which OpenCV's frontal/profile face cascades
(haarcascade_frontalface_default / _alt2, profile) detect no face (people are not shown in the article).
Per-image metric values come from results/bench_master.csv (17 models x 139 core images).

Rule A  "regression wins on PSNR but loses on perceptual metrics" (reference models HAT-L against the generative columns ESRGAN, SeeSR, OSEDiff):
        keep images where HAT-L has the highest PSNR-Y of {HAT-L, ESRGAN, SeeSR, OSEDiff} and at least two of the three generative outputs beat HAT-L on
        LPIPS, DISTS and MUSIQ and CLIP-IQA+ (all four); score = minimum over the four metrics of the within-dataset percentile rank of the mean generative gap;
        order by score (descending), then image id.
Rule B  "a generative output scores best on NR metrics yet is wrong": among the 17 outputs of an image take the NR winner (highest mean percentile rank of
        MUSIQ, CLIP-IQA+, MANIQA, TOPIQ-NR, -NIQE within the image); keep images where it is a GAN or diffusion output whose PSNR-Y is below that of HAT-L by
        at least 3 dB and whose DISTS is worse than that of HAT-L; order by the PSNR-Y deficit (descending), then image id.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_common import *  # noqa: F401,F403
from fig_common import SCR, RES, OUTCSV, FAMILY, PRETTY, rd, np, pd
import cv2

CASCADES = ["haarcascade_frontalface_default.xml", "haarcascade_frontalface_alt2.xml", "haarcascade_profileface.xml"]


def has_face(path: Path) -> int:
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    n = 0
    for c in CASCADES:
        det = cv2.CascadeClassifier(cv2.data.haarcascades + c)
        r = det.detectMultiScale(img, scaleFactor=1.1, minNeighbors=4, minSize=(20, 20))
        n += len(r)
        if c.startswith("haarcascade_profileface"):
            r2 = det.detectMultiScale(cv2.flip(img, 1), scaleFactor=1.1, minNeighbors=4, minSize=(20, 20))
            n += len(r2)
    return n


def build():
    bm = rd("bench_master.csv", dtype={"image_id": str})
    bm = bm[bm.dataset.isin(["set5", "set14", "bsd100", "urban100"])].copy()
    ids = bm[["dataset", "image_id"]].drop_duplicates().sort_values(["dataset", "image_id"]).reset_index(drop=True)
    faces = []
    for _, r in ids.iterrows():
        faces.append(has_face(SCR / "data" / r.dataset / "HR" / f"{r.image_id}.png"))
    ids["faces"] = faces
    ids.to_csv(OUTCSV / "qual_face_filter.csv", index=False)
    ok = set(map(tuple, ids[ids.faces == 0][["dataset", "image_id"]].values))
    bm = bm[[(d, i) in ok for d, i in zip(bm.dataset, bm.image_id)]]
    P = bm.pivot_table(index=["dataset", "image_id"], columns="model", values=["psnr_y", "lpips_alex", "dists", "musiq", "clipiqa_plus", "maniqa", "topiq_nr", "niqe"])
    gens = ["esrgan", "seesr", "osediff"]
    rows = []
    for (ds, iid) in P.index:
        g = lambda m, mod: float(P.loc[(ds, iid), (m, mod)])
        psnr_h = g("psnr_y", "hat_l")
        if not all(psnr_h > g("psnr_y", x) for x in gens):
            continue
        gap = {}
        for m, sign in (("lpips_alex", -1), ("dists", -1), ("musiq", +1), ("clipiqa_plus", +1)):
            gap[m] = sign * (np.mean([g(m, x) for x in gens]) - g(m, "hat_l"))
        beat = sum(1 for m in gap if gap[m] > 0)
        if min(gap.values()) <= 0:
            continue
        rows.append(dict(dataset=ds, image_id=iid, **{f"gap_{m}": v for m, v in gap.items()}))
    A = pd.DataFrame(rows)
    if len(A):
        for ds, d in A.groupby("dataset"):
            pass
        for m in ("lpips_alex", "dists", "musiq", "clipiqa_plus"):
            A[f"pct_{m}"] = A.groupby("dataset")[f"gap_{m}"].rank(pct=True)
        A["score"] = A[[c for c in A.columns if c.startswith("pct_")]].min(axis=1)
        A = A.sort_values(["score", "dataset", "image_id"], ascending=[False, True, True]).reset_index(drop=True)
    A.to_csv(OUTCSV / "qual_candidates_ruleA.csv", index=False)
    # rule B
    rowsB = []
    nr_metrics = [("musiq", 1), ("clipiqa_plus", 1), ("maniqa", 1), ("topiq_nr", 1), ("niqe", -1)]
    for (ds, iid) in P.index:
        sub = bm[(bm.dataset == ds) & (bm.image_id == iid)].set_index("model")
        if len(sub) < 17:
            continue
        rk = pd.concat([(sub[m] * s).rank(pct=True) for m, s in nr_metrics], axis=1).mean(axis=1)
        w = rk.idxmax()
        if FAMILY[w] not in ("gan", "diffusion"):
            continue
        deficit = sub.loc["hat_l", "psnr_y"] - sub.loc[w, "psnr_y"]
        if deficit < 3.0 or sub.loc[w, "dists"] <= sub.loc["hat_l", "dists"]:
            continue
        rowsB.append(dict(dataset=ds, image_id=iid, nr_winner=w, psnr_deficit=deficit, dists_w=sub.loc[w, "dists"], dists_hat=sub.loc["hat_l", "dists"],
                          lpips_w=sub.loc[w, "lpips_alex"], lpips_hat=sub.loc["hat_l", "lpips_alex"], nr_score=rk.max()))
    B = pd.DataFrame(rowsB).sort_values(["psnr_deficit", "dataset", "image_id"], ascending=[False, True, True]).reset_index(drop=True) if rowsB else pd.DataFrame()
    B.to_csv(OUTCSV / "qual_candidates_ruleB.csv", index=False)
    return ids, A, B


if __name__ == "__main__":
    ids, A, B = build()
    print("pool:", len(ids), "images,", int((ids.faces == 0).sum()), "without a detected face")
    print(ids.groupby("dataset").faces.apply(lambda s: f"{(s == 0).sum()}/{len(s)}").to_dict())
    print("Rule A candidates:", len(A)); print(A.head(12).round(3).to_string())
    print("Rule B candidates:", len(B)); print(B.head(12).round(3).to_string())
