"""check_png_figures.py -- final checks of every figure PNG in article/: pixel size, dpi, placed width (must equal the text width 520.1 bp = 183.48 mm), mode (RGB, no alpha),
file size (< 6 MB), no PDF figure in article/."""
import os
from pathlib import Path
from PIL import Image

_ROOT = Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1]))   # repository root
ART = _ROOT / "figures"
rows = []
bad = []
for p in sorted(list(ART.glob("fig_*.png")) + list(ART.glob("sfig_*.png"))):
    with Image.open(p) as im:
        dpi = im.info.get("dpi", (0, 0))[0]
        wmm = im.size[0] / dpi * 25.4
        hmm = im.size[1] / dpi * 25.4
        mb = p.stat().st_size / 1e6
        ok = abs(wmm - 183.48) < 0.1 and im.mode == "RGB" and mb < 6.0 and dpi >= 399.9
        if not ok:
            bad.append(p.name)
        rows.append((p.name, im.size, round(dpi), round(wmm, 2), round(hmm, 1), im.mode, round(mb, 2), "ok" if ok else "CHECK"))
print(f"{'file':28s} {'pixels':>12s} {'dpi':>4s} {'w mm':>7s} {'h mm':>6s} {'mode':>5s} {'MB':>5s}")
for r in rows:
    print(f"{r[0]:28s} {str(r[1]):>12s} {r[2]:>4d} {r[3]:>7.2f} {r[4]:>6.1f} {r[5]:>5s} {r[6]:>5.2f} {r[7]}")
pdfs = [p.name for p in ART.glob("*.pdf") if p.name.startswith(("fig_", "sfig_"))]
print("figure PDFs left in article/:", pdfs or "none")
print("problems:", bad or "none")
