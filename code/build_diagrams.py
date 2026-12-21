"""build_diagrams.py -- builds the two diagrams of the article, fig_overview (Fig. 1) and fig_methodology (Fig. 2), from their TikZ sources.

Steps: make_diagram_assets.py crops the thumbnails into figures/diagrams/assets/ (skipped, with the committed crops kept, when the
images of SRQ_SCR are missing or with --no-assets), pdflatex compiles figures/diagrams/<name>.tex to a vector PDF at the printed size
(full text width, 183.5 mm, fonts of the article), and pdftoppm rasterises it at 600 dpi to figures/<name>.png, the file the article
includes.  The build stops if pdflatex fails or reports an overfull or underfull box.

Run:  python -I build_diagrams.py [--no-assets]      (needs pdflatex with tikz, charter and newtx, and pdftoppm of poppler)
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srq_paths import DATA, FIGS  # noqa: E402

DIAG = FIGS / "diagrams"
NAMES = ("fig_overview", "fig_methodology")
DPI = 600


def run(cmd: list[str]) -> None:
    r = subprocess.run(cmd, cwd=DIAG, capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit(f"failed: {' '.join(cmd)}\n{r.stdout[-3000:]}{r.stderr[-2000:]}")


def main() -> None:
    for tool in ("pdflatex", "pdftoppm"):
        if shutil.which(tool) is None:
            sys.exit(f"{tool} not found on the PATH")
    if "--no-assets" not in sys.argv:
        if (DATA / "urban100" / "HR" / "img_022.png").exists():
            import make_diagram_assets
            make_diagram_assets.main()
        else:
            print(f"note: {DATA / 'urban100'} not found, the committed crops in {DIAG / 'assets'} are used")
    for name in NAMES:
        run(["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{name}.tex"])
        log = (DIAG / f"{name}.log").read_text(errors="ignore")
        boxes = re.findall(r"^(?:Overfull|Underfull) .*$", log, flags=re.M)
        if boxes:
            sys.exit(f"{name}: " + "; ".join(boxes))
        run(["pdftoppm", "-r", str(DPI), "-png", "-singlefile", f"{name}.pdf", str(FIGS / name)])
        for ext in (".aux", ".log"):
            (DIAG / f"{name}{ext}").unlink(missing_ok=True)
        print(f"{name}: {DIAG / (name + '.pdf')} and {FIGS / (name + '.png')}")


if __name__ == "__main__":
    main()
