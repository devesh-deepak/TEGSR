"""srq_paths.py -- path constants and small constants shared by all scripts (no heavy imports: no torch, no numpy)."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1]))   # repository root
REV = ROOT
CODE = REV / "code"
RESULTS = REV / "results"
FIGS = REV / "figures"
DOCS = REV / "docs"
SCR = Path(os.environ.get("SRQ_SCR", ROOT / "workdir"))  # large, regenerable intermediates (images)
DATA = SCR / "data"      # DATA/<dataset>/{HR,LR}/<id>.png
SRDIR = SCR / "sr"       # SRDIR/<model>/<dataset>/<id>.png
HUMAN = SCR / "human"    # HUMAN/<dataset>/...
WORK = SCR / "work"      # per-agent scratch: WORK/<agent>/...

SCALE = 4
IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
BENCHMARKS = ["set5", "set14", "bsd100", "urban100", "div2k_val"]
