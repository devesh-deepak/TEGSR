"""qual_common.py -- image helpers and the deterministic picks of the qualitative examples (see qual_select.py for the rules)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig_common import *  # noqa: F401,F403
from fig_common import SCR, RES, OUTCSV, FAMILY, PRETTY, rd, np, pd
from PIL import Image

# images that contain recognisable people or portraits are never shown (checked on every candidate in the order of the rules);
# the skipped ids are listed in figure_image_sources.md
PRIVACY_SKIP = {("urban100", "img_028"), ("urban100", "img_007"), ("urban100", "img_037"), ("set5", "head"), ("set5", "baby"), ("set5", "woman"),
                ("set14", "face"), ("set14", "foreman"), ("set14", "lenna"), ("set14", "man"), ("set14", "ppt3"), ("bsd100", "101087")}
MAIN_COLS = ["bicubic", "hat_l", "esrgan", "seesr", "osediff"]            # columns of fig_qual_benchmark (after the reference)
GENERATIVE_SHOWN = ("esrgan", "seesr", "osediff")


def load(p) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"))


def hr_path(ds, iid):
    return SCR / "data" / ds / "HR" / f"{iid}.png"


def lr_path(ds, iid):
    return SCR / "data" / ds / "LR" / f"{iid}.png"


def sr_path(model, ds, iid):
    return SCR / "sr" / model / ds / f"{iid}.png"


def flaw_path(flaw, ds, iid):
    return SCR / "data_flaw" / ds / flaw / f"{iid}.png"


def best_window(a: np.ndarray, b: np.ndarray, size: int, stride: int = 8) -> tuple[int, int]:
    """Top-left (y, x) of the size x size window on a stride grid with the largest mean squared difference between a and b."""
    d = ((a.astype(np.float64) - b.astype(np.float64)) ** 2).mean(2)
    ii = np.pad(d.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    H, W = d.shape
    best, pos = -1.0, (0, 0)
    for y in range(0, H - size + 1, stride):
        for x in range(0, W - size + 1, stride):
            s = ii[y + size, x + size] - ii[y, x + size] - ii[y + size, x] + ii[y, x]
            if s > best + 1e-9:
                best, pos = s, (y, x)
    return pos


def picks() -> dict:
    """Deterministic picks. Rule A / B as documented in qual_select.py, privacy skips applied in rule order."""
    A = pd.read_csv(OUTCSV / "qual_candidates_ruleA.csv", dtype={"image_id": str})
    B = pd.read_csv(OUTCSV / "qual_candidates_ruleB.csv", dtype={"image_id": str})
    B = B[B.nr_winner.isin(GENERATIVE_SHOWN)]
    ok = lambda r: (r.dataset, r.image_id) not in PRIVACY_SKIP
    skipped = []
    out = {"A": [], "B": [], "skipped": []}
    for r in A.itertuples():
        if not ok(r):
            out["skipped"].append(f"{r.dataset}/{r.image_id} (rule A)")
        else:
            out["A"].append((r.dataset, r.image_id))
    for r in B.itertuples():
        if not ok(r):
            out["skipped"].append(f"{r.dataset}/{r.image_id} (rule B)")
        else:
            out["B"].append((r.dataset, r.image_id, r.nr_winner))
    return out


def main_rows() -> list[dict]:
    """The three rows of fig_qual_benchmark (Urban100 only since the licence check of round 4: CC BY 4.0): rule A (first), rule B (first and second with a displayed NR winner)."""
    p = picks()
    a_urban = next((d, i) for d, i in p["A"] if d == "urban100")
    b_list = [(d, i, w) for d, i, w in p["B"] if d == "urban100"]
    b_urban, b_other = b_list[0], b_list[1]
    return [dict(rule="A", dataset=a_urban[0], image_id=a_urban[1], winner=None),
            dict(rule="B", dataset=b_urban[0], image_id=b_urban[1], winner=b_urban[2]),
            dict(rule="B", dataset=b_other[0], image_id=b_other[1], winner=b_other[2])]


if __name__ == "__main__":
    p = picks()
    print("rule A first 6:", p["A"][:6]); print("rule B first 6:", p["B"][:6]); print("skipped:", p["skipped"][:10])
    for r in main_rows():
        print(r)
