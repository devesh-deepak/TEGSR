"""make_diagram_assets.py -- image crops of the two TikZ diagrams of the article (figures/diagrams/assets/).

Only cropping and integer nearest-neighbour zoom are applied, so every crop shows the real pixels of an input, a flawed reference,
an edit pair or an unedited model output.  Sources (licence note of the article): Urban100 img_022 (CC BY 4.0), the running example
of fig_qual_benchmark, and the rendered text probe tp_0007 (synthetic background, open-licence font), string WEST, edit WESI.
The images are read from SRQ_SCR (default workdir/): data/<ds>/{HR,LR}, data_flaw/<ds>/<flaw>, data/textprobe/{HR,LR},
data/textprobe_edits/<variant>, sr/<model>/<ds>.

Run:  python -I make_diagram_assets.py          (build_diagrams.py calls it)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from srq_paths import DATA, FIGS, SCR, SRDIR  # noqa: E402

OUT = FIGS / "diagrams" / "assets"

DS, IID = "urban100", "img_022"     # running example of the article (first row of the qualitative benchmark figure)
Y0, X0, WIN = 208, 104, 192          # 192 x 192 thumbnail window at SR resolution
DY, DX, DWIN = 284, 180, 32          # 32 x 32 detail window of the clock dial, shown x6
FLAWS = {"blur1.5": "fl_blur15", "noise8": "fl_noise8", "jpeg30": "fl_jpeg30", "mix": "fl_mix"}
TID = "tp_0007"                       # text-probe image, string WEST, one-glyph edit WESI
PY0, PX0, PH, PW = 106, 69, 57, 114  # window of the sign in the 256 x 256 probe image
EDITS = ("GT", "sem", "blur", "noise", "jpeg")
SHOWN = ("hat_l", "esrgan", "osediff")   # one regression, one GAN and one diffusion model


def load(p: Path) -> np.ndarray:
    return np.asarray(Image.open(p).convert("RGB"))


def save(a: np.ndarray, name: str) -> None:
    Image.fromarray(np.ascontiguousarray(a)).save(OUT / name, optimize=True)


def nn(a: np.ndarray, k: int) -> np.ndarray:
    return np.kron(a, np.ones((k, k, 1), dtype=np.uint8))


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    # benchmark example: HR reference, LR input (nearest-neighbour x4) and unedited SR outputs
    sl = (slice(Y0, Y0 + WIN), slice(X0, X0 + WIN))
    hr = load(DATA / DS / "HR" / f"{IID}.png")
    save(hr[sl], "bm_hr.png")
    save(nn(load(DATA / DS / "LR" / f"{IID}.png")[Y0 // 4:(Y0 + WIN) // 4, X0 // 4:(X0 + WIN) // 4], 4), "bm_lr.png")
    for m in SHOWN:
        save(load(SRDIR / m / DS / f"{IID}.png")[sl], f"bm_{m}.png")
    # reference flaws: the 32 x 32 detail window of the clean and of four flawed references
    dsl = (slice(DY, DY + DWIN), slice(DX, DX + DWIN))
    save(nn(hr[dsl], 6), "fl_clean.png")
    for flaw, name in FLAWS.items():
        save(nn(load(SCR / "data_flaw" / DS / flaw / f"{IID}.png")[dsl], 6), f"{name}.png")
    # text probe: HR sign, LR sign (x4), edit pair with three matched corruptions, unedited SR outputs
    psl = (slice(PY0, PY0 + PH), slice(PX0, PX0 + PW))
    save(load(DATA / "textprobe" / "HR" / f"{TID}.png")[psl], "tp_hr.png")
    plr = load(DATA / "textprobe" / "LR" / f"{TID}.png")
    save(nn(plr[PY0 // 4:(PY0 + PH) // 4 + 1, PX0 // 4:(PX0 + PW) // 4 + 1], 4)[:PH, :PW], "tp_lr.png")
    for sub in EDITS:
        save(load(DATA / "textprobe_edits" / sub / f"{TID}.png")[psl], f"tp_{sub.lower()}.png")
    for m in SHOWN:
        save(load(SRDIR / m / "textprobe" / f"{TID}.png")[psl], f"tp_out_{m}.png")
    meta = {"benchmark": f"{DS}/{IID}", "window_yx": [Y0, X0], "window_px": WIN, "detail_yx": [DY, DX], "detail_px": DWIN,
            "flaws": list(FLAWS), "probe": TID, "probe_window_y_x_h_w": [PY0, PX0, PH, PW], "models": list(SHOWN)}
    (OUT / "assets_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(f"{len(list(OUT.glob('*.png')))} crops written to {OUT}")


if __name__ == "__main__":
    main()
