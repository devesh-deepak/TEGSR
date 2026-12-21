"""robust_common.py -- shared helpers of the robustness analyses C1 to C8 (round 4 of the revision).

All analyses read ONLY existing per-image result files (results/) plus the metadata of the image folders (SRQ_SCR, SRQ_HUMAN_DIR) and write
results/robustness/<name>.csv.  Every script validates its recomputation against the stored published numbers before it writes anything
(`check_equal`): a recomputation that does not reproduce a stored value stops the script with an error instead of being used silently.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("SRQ_SCR", str(Path(__file__).resolve().parents[1] / "workdir"))
os.environ.setdefault("SRQ_HUMAN_DIR", os.environ["SRQ_SCR"] + "/human")
from srq_paths import DATA, RESULTS  # noqa: E402

OUT = RESULTS / "robustness"
OUT.mkdir(parents=True, exist_ok=True)
B_ALL = 5000                      # one bootstrap count for the revision checks
DATASETS = ["sriqa_bench", "disrqad", "pipal", "ma2017"]
# the audited metrics whose weights are the library defaults (the PIPAL-trained variants are leakage controls and are not "default-weight")
NOT_DEFAULT = {"maniqa_pipal", "topiq_fr_pipal"}


def check_equal(name: str, new, old, tol: float = 1e-9) -> float:
    """Stop if a recomputed value differs from the stored published one.  Every check is appended to results/robustness/validation_checks.csv."""
    d = float(np.nanmax(np.abs(np.asarray(new, float) - np.asarray(old, float))))
    print(f"[check] {name}: max |recomputed - stored| = {d:.2e}", flush=True)
    log = OUT / "validation_checks.csv"
    row = pd.DataFrame([dict(script=Path(sys.argv[0]).name, check=name, max_abs_difference=d, tolerance=tol, passed=bool(d <= tol))])
    row.to_csv(log, mode="a", header=not log.exists(), index=False)
    if not d <= tol:
        raise SystemExit(f"STOP: {name} does not reproduce the stored values (max abs difference {d:.3e}); not writing results")
    return d


def published_human(ds: str, split: str = "all") -> pd.DataFrame:
    p = pd.read_csv(RESULTS / "human_alignment.csv")
    return p[(p.dataset == ds) & (p.split == split)].set_index("metric")
