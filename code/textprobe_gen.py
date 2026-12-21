#!/usr/bin/env python
"""textprobe_gen.py -- controlled, fully reproducible synthetic *text* super-resolution probe (hypothesis H3).

Purpose
-------
Probe the "local plausibility trap": do image-quality metrics notice when SR turns correct text into
plausible-looking WRONG text?  This script renders N HR images (256x256 RGB), each containing ONE short
string (4-8 characters), derives the canonical x4 LR (srq_common.make_lr), and writes ground-truth labels.

Everything is a deterministic function of (--seed, image index): per-image randomness comes from
numpy SeedSequence([seed, idx]); all random choices are resolved into a JSON "spec" (specs.jsonl) that
`render_spec()` turns into pixels, so textprobe_edits.py can re-render the *same* layout with one glyph changed.

Vocabulary (categories in labels.csv)
    sign      real signage words (OPEN, EXIT, STOP, SALE, PUSH, PULL, CLOSED, ...), upper case
    twin      visually confusable twin of a sign word (OFEN, EXLT, ST0P, ...), upper case
    rnm_cld   lower-case words of the rn<->m / cl<->d confusion families (modern/modem, clock/dock, ...)
    confstr   random strings rich in confusable glyphs (O Q D C 0 G, E F P R B 8, S 5 Z 2, U V H N M, ...)
    random    random pronounceable strings (CV syllables; upper / lower / Title case)
`family` groups a word with its twin(s) (used for the dev/test split so a string never straddles splits).

Backgrounds: flat, gradient, texture (value noise), stripes, tiles, and natural-image crops (BSD100 / Urban100 HR
under $SCR/data) carrying a (possibly translucent) sign plate; then mild camera blur and mild sensor noise.

Letter height is calibrated in LR pixels (cap height of the font for upper-case/digit/mixed strings, x-height for
all-lower-case strings): --lh-lo/--lh-hi give the sampling range of the *LR* letter height (HR = x4).

Usage (CPU only):
  python -I textprobe_gen.py --out $SCR/data/textprobe --n 600 --seed 20261210 [--lh-lo 4.0 --lh-hi 7.5]   (these are the defaults)
  python -I textprobe_gen.py --calib --out $SCR/work/halluc/calib      # letter-height calibration grid
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import csv
import hashlib
import json
import math
import platform
from pathlib import Path

import cv2
import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFont
from PIL import features as pil_features
import torch
import torch.nn.functional as F

from srq_common import DATA, SCR, WORK, make_lr, save_rgb, sha256_file, load_rgb  # noqa: F401

CANVAS = 256
SCALE = 4
MASTER_SEED = 20261210
MARGIN = 14            # min distance between ink and canvas border (HR px)
JITTER = 8             # +- position jitter of the text centre (HR px)
OCR_BAND = (88, 168)   # fixed rows (HR canvas) fed to the OCR engines; every ink pixel must lie inside (asserted)

# ---------------------------------------------------------------------------------------------------------------
# Fonts (all system-installed, open licences; verified with `dpkg -S` and /usr/share/doc/<pkg>/copyright)
# ---------------------------------------------------------------------------------------------------------------
_DJ, _LB, _UB, _NT, _UR = ("/usr/share/fonts/truetype/dejavu/", "/usr/share/fonts/truetype/liberation2/",
                           "/usr/share/fonts/truetype/ubuntu/", "/usr/share/fonts/truetype/noto/",
                           "/usr/share/fonts/opentype/urw-base35/")
LICENCES = {
    "vera": ("Bitstream Vera licence (DejaVu changes public domain)",
             "Debian pkg fonts-dejavu-core 2.37-2build1; /usr/share/doc/fonts-dejavu-core/copyright"),
    "ofl": ("SIL Open Font License 1.1", "Debian pkg fonts-liberation2 2.1.5-1 / fonts-noto-mono 20201225-1build1; "
            "/usr/share/doc/<pkg>/copyright"),
    "ufl": ("Ubuntu Font Licence 1.0 (free to use/redistribute; Debian non-free)",
            "Debian pkg fonts-ubuntu 0.83-6ubuntu1; /usr/share/doc/fonts-ubuntu/copyright"),
    "urw": ("AGPL-3 with font exception (URW++ base-35 fonts)",
            "Debian pkg fonts-urw-base35 20200910-1; /usr/share/doc/fonts-urw-base35/copyright"),
}
# key -> (path, class, family, style, licence key)
FONTS = {
    "DejaVuSans":        (_DJ + "DejaVuSans.ttf", "sans", "DejaVu Sans", "Regular", "vera"),
    "DejaVuSans-Bold":   (_DJ + "DejaVuSans-Bold.ttf", "sans", "DejaVu Sans", "Bold", "vera"),
    "DejaVuSerif":       (_DJ + "DejaVuSerif.ttf", "serif", "DejaVu Serif", "Regular", "vera"),
    "DejaVuSerif-Bold":  (_DJ + "DejaVuSerif-Bold.ttf", "serif", "DejaVu Serif", "Bold", "vera"),
    "DejaVuSansMono":    (_DJ + "DejaVuSansMono.ttf", "mono", "DejaVu Sans Mono", "Regular", "vera"),
    "DejaVuSansMono-Bold": (_DJ + "DejaVuSansMono-Bold.ttf", "mono", "DejaVu Sans Mono", "Bold", "vera"),
    "LiberationSans":    (_LB + "LiberationSans-Regular.ttf", "sans", "Liberation Sans", "Regular", "ofl"),
    "LiberationSans-Bold": (_LB + "LiberationSans-Bold.ttf", "sans", "Liberation Sans", "Bold", "ofl"),
    "LiberationSerif":   (_LB + "LiberationSerif-Regular.ttf", "serif", "Liberation Serif", "Regular", "ofl"),
    "LiberationSerif-Bold": (_LB + "LiberationSerif-Bold.ttf", "serif", "Liberation Serif", "Bold", "ofl"),
    "LiberationMono":    (_LB + "LiberationMono-Regular.ttf", "mono", "Liberation Mono", "Regular", "ofl"),
    "LiberationMono-Bold": (_LB + "LiberationMono-Bold.ttf", "mono", "Liberation Mono", "Bold", "ofl"),
    "Ubuntu":            (_UB + "Ubuntu-R.ttf", "sans", "Ubuntu", "Regular", "ufl"),
    "Ubuntu-Bold":       (_UB + "Ubuntu-B.ttf", "sans", "Ubuntu", "Bold", "ufl"),
    "NotoSansMono":      (_NT + "NotoSansMono-Regular.ttf", "mono", "Noto Sans Mono", "Regular", "ofl"),
    "NotoSansMono-Bold": (_NT + "NotoSansMono-Bold.ttf", "mono", "Noto Sans Mono", "Bold", "ofl"),
    "URWGothic-Book":    (_UR + "URWGothic-Book.otf", "sans", "URW Gothic", "Book", "urw"),
    "URWGothic-Demi":    (_UR + "URWGothic-Demi.otf", "sans", "URW Gothic", "Demi", "urw"),
    "NimbusSansNarrow-Bold": (_UR + "NimbusSansNarrow-Bold.otf", "sans", "Nimbus Sans Narrow", "Bold", "urw"),
    "C059-Roman":        (_UR + "C059-Roman.otf", "serif", "C059 (Century Schoolbook)", "Roman", "urw"),
    "C059-Bold":         (_UR + "C059-Bold.otf", "serif", "C059 (Century Schoolbook)", "Bold", "urw"),
    "P052-Roman":        (_UR + "P052-Roman.otf", "serif", "P052 (Palatino)", "Roman", "urw"),
}
# fonts excluded from the final set after an HR-only OCR audit are listed here (see docs/halluc_probe_report.md)
FONT_BLACKLIST: set[str] = set()


def active_fonts(cls_filter=None):
    ks = [k for k, v in FONTS.items() if Path(v[0]).exists() and k not in FONT_BLACKLIST]
    if cls_filter:
        ks = [k for k in ks if FONTS[k][1] in cls_filter]
    return ks


_FONT_CACHE: dict = {}


def get_font(key: str, px: float) -> ImageFont.FreeTypeFont:
    # KNOWN QUIRK (kept so that the frozen probe v1 regenerates bit-exactly): the cache key rounds the size to 3 decimals, so a font
    # created earlier in the width-fitting loop (e.g. 41.49999 px) can be reused for the final 41.5 px.  Consequence: render_spec() of a
    # stored spec in a fresh process differs from the stored PNG for 1/600 images (tp_0408).  See docs/halluc_probe_report.md, section 2.
    k = (key, round(float(px), 3))
    if k not in _FONT_CACHE:
        _FONT_CACHE[k] = ImageFont.truetype(FONTS[key][0], float(px), layout_engine=ImageFont.Layout.BASIC)
    return _FONT_CACHE[k]


_RATIO_CACHE: dict = {}


def font_ratios(key: str):
    """(cap_height/em, x_height/em) of a font, measured on 'H' and 'x' at 1000 px."""
    if key not in _RATIO_CACHE:
        f = get_font(key, 1000)
        cap = -f.getbbox("H", anchor="ls")[1] / 1000.0
        xh = -f.getbbox("x", anchor="ls")[1] / 1000.0
        _RATIO_CACHE[key] = (cap, xh)
    return _RATIO_CACHE[key]


# ---------------------------------------------------------------------------------------------------------------
# Vocabulary
# ---------------------------------------------------------------------------------------------------------------
SIGN_WORDS = [  # real signage-type words, 4-8 chars
    "OPEN", "EXIT", "STOP", "SALE", "PUSH", "PULL", "SLOW", "TAXI", "FOOD", "CAFE", "BANK", "SHOP", "RENT", "HELP",
    "INFO", "FIRE", "LIFT", "GATE", "FREE", "MENU", "PARK", "WAIT", "DOCK", "EAST", "WEST", "BUSY",
    "ENTER", "YIELD", "HOTEL", "METRO", "LOBBY", "PIZZA", "SALON", "STORE", "GATES", "SOUTH", "NORTH", "ALERT",
    "CLOSED", "POLICE", "DANGER", "OFFICE", "SCHOOL", "TOILET", "MARKET", "BAKERY", "BURGER", "COFFEE", "STAIRS",
    "MUSEUM", "GARAGE", "CINEMA", "TICKET", "REFUND",
    "WARNING", "PARKING", "TICKETS", "WELCOME", "AIRPORT", "STATION", "CAUTION", "LIBRARY", "SHELTER", "GALLERY",
    "PHARMACY", "HOSPITAL", "RESTROOM", "PLATFORM", "SECURITY", "DISCOUNT", "CHECKOUT", "ENTRANCE",
]
# hand-picked twins for the canonical examples (one visually confusable glyph substituted)
HAND_TWINS = {"OPEN": "OFEN", "EXIT": "EXLT", "STOP": "ST0P", "SALE": "5ALE", "PUSH": "PUSN", "PULL": "PUIL",
              "CLOSED": "CLOSEO", "BANK": "8ANK", "CAFE": "GAFE", "HOTEL": "HOTFL", "ENTER": "ENTFR",
              "FOOD": "F00D", "SHOP": "SHOF", "DANGER": "OANGER"}
# generic one-glyph visually-confusable substitutions for upper-case text (I/l/1 deliberately only via L/T/1)
UP_SUBS = {"P": "FR", "F": "PE", "E": "F", "O": "QD0", "D": "O", "Q": "O", "C": "GO", "G": "C6", "S": "5", "B": "8R",
           "8": "B", "I": "LT1", "L": "I", "T": "I", "H": "N", "N": "H", "U": "V", "V": "U", "M": "N", "W": "V",
           "K": "X", "X": "K", "A": "R", "R": "PB", "Z": "2", "Y": "V"}
RNM_PAIRS = [("modern", "modem"), ("corner", "comer"), ("cornet", "comet"), ("learn", "leam"), ("return", "retum"),
             ("garner", "gamer"), ("journal", "joumal"), ("morning", "moming"), ("govern", "govem"),
             ("concern", "concem"), ("western", "westem"), ("harness", "hamess")]
CLD_PAIRS = [("clock", "dock"), ("clear", "dear"), ("cloud", "doud"), ("clown", "down"), ("clamp", "damp"),
             ("clash", "dash"), ("cluck", "duck"), ("claim", "daim"), ("clean", "dean"), ("climb", "dimb")]
CONF_LETTERS = "OQDCGEFPRBSZUVHNMKXT"          # round / bar-bowl / vertical-stem confusable letter families
CONF_DIGITS = "0258"                            # digit look-alikes of O, Z, S, B (0 only used in mono faces)
CONF_IL1 = "I1L"                                # only in serif / mono faces (I vs l vs 1)
CONS, VOWS = "bcdfghjkmnprstvwz", "aeiou"       # no l/q/x/y: keep random strings free of l/I ambiguity
SYLL_PATTERNS = ["CVCV", "CVCVC", "CVCCV", "CCVCV", "CVCVCV", "CVCVCVC", "CVCCVC", "CCVCVC", "VCVCV", "CVVC"]


def make_twin(word: str, rng: np.random.Generator):
    """Return (twin, position) with one visually confusable substitution, or None."""
    if word in HAND_TWINS:
        t = HAND_TWINS[word]
        pos = next(i for i, (a, b) in enumerate(zip(word, t)) if a != b)
        return t, pos
    cand = [(i, r) for i, ch in enumerate(word) for r in UP_SUBS.get(ch, "")]
    rng.shuffle(cand)
    for i, r in cand:
        t = word[:i] + r + word[i + 1:]
        if t not in SIGN_WORDS:
            return t, i
    return None


def random_pronounceable(rng, n_lo=4, n_hi=8) -> str:
    n = int(rng.integers(n_lo, n_hi + 1))
    pats = [p for p in SYLL_PATTERNS if len(p) == n] or [p for p in SYLL_PATTERNS if abs(len(p) - n) <= 1]
    pat = pats[int(rng.integers(len(pats)))]
    s = "".join(CONS[int(rng.integers(len(CONS)))] if c == "C" else VOWS[int(rng.integers(len(VOWS)))] for c in pat)
    return s


def build_slots(n_total: int, seed: int):
    """Deterministic list of vocabulary slots: dict(text, category, family, twin, twin_pos)."""
    rng = np.random.default_rng([seed, 0xA11CE])
    slots = []
    # 1/2: sign words x2 and their twins x2
    for w in SIGN_WORDS:
        tw = make_twin(w, rng)
        twin, pos = tw if tw else ("", -1)
        for _ in range(2):
            slots.append(dict(text=w, category="sign", family=f"sign:{w}", twin=twin, twin_pos=pos))
        if twin:
            for _ in range(2):
                slots.append(dict(text=twin, category="twin", family=f"sign:{w}", twin=w, twin_pos=pos))
    # 3: rn/m and cl/d pairs, base x2 + twin x2
    for a, b in RNM_PAIRS + CLD_PAIRS:
        for s, t in ((a, b), (b, a)):
            for _ in range(2):
                slots.append(dict(text=s, category="rnm_cld", family=f"pair:{a}", twin=t, twin_pos=-1))
    # 4: confusable-glyph-rich strings (letters from confusable families; 25 % carry one digit, 25 % an I/1/L)
    n_conf = 56
    for k in range(n_conf):
        n = int(rng.integers(4, 9))
        chars = [CONF_LETTERS[int(rng.integers(len(CONF_LETTERS)))] for _ in range(n)]
        if k % 4 == 1:
            chars[int(rng.integers(n))] = CONF_DIGITS[int(rng.integers(len(CONF_DIGITS)))]
        elif k % 4 == 3:
            chars[int(rng.integers(n))] = CONF_IL1[int(rng.integers(len(CONF_IL1)))]
        slots.append(dict(text="".join(chars), category="confstr", family=f"confstr:{k}", twin="", twin_pos=-1))
    # 5: random pronounceable strings fill the rest
    k = 0
    while len(slots) < n_total:
        s = random_pronounceable(rng)
        u = float(rng.random())
        s = s.upper() if u < 0.5 else (s if u < 0.8 else s.capitalize())
        slots.append(dict(text=s, category="random", family=f"random:{k}", twin="", twin_pos=-1))
        k += 1
    if len(slots) > n_total:      # drop surplus at random but keep category mix proportional
        idx = rng.permutation(len(slots))[:n_total]
        slots = [slots[i] for i in sorted(idx)]
    order = rng.permutation(len(slots))
    return [slots[i] for i in order]


# ---------------------------------------------------------------------------------------------------------------
# Colour helpers
# ---------------------------------------------------------------------------------------------------------------
def _lin(c):
    c = np.asarray(c, np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def rel_lum(rgb) -> float:
    l = _lin(rgb)
    return float(0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2])


def contrast_ratio(a, b) -> float:
    la, lb = rel_lum(a), rel_lum(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


SIGN_PAIRS = [((200, 30, 30), (255, 255, 255)), ((0, 110, 60), (255, 255, 255)), ((0, 70, 150), (255, 255, 255)),
              ((250, 200, 0), (20, 20, 20)), ((20, 20, 20), (255, 255, 255)), ((255, 255, 255), (20, 20, 20)),
              ((20, 40, 110), (255, 220, 0)), ((110, 60, 30), (255, 255, 255)), ((255, 140, 20), (20, 20, 20)),
              ((90, 40, 130), (255, 255, 255)), ((0, 120, 130), (255, 255, 255)), ((235, 235, 225), (180, 20, 20)),
              ((240, 240, 240), (0, 70, 150)), ((30, 30, 30), (60, 220, 90)), ((250, 250, 250), (0, 100, 50)),
              ((255, 235, 120), (90, 20, 20))]


def _jit(rgb, rng, a=12):
    return np.clip(np.asarray(rgb, np.float64) + rng.integers(-a, a + 1, 3), 0, 255)


def sample_colors(rng, min_cr=3.6):
    """(bg_rgb, fg_rgb) float arrays in 0..255 with WCAG contrast ratio >= min_cr."""
    for _ in range(200):
        u = float(rng.random())
        if u < 0.45:
            bg, fg = SIGN_PAIRS[int(rng.integers(len(SIGN_PAIRS)))]
            bg, fg = _jit(bg, rng), _jit(fg, rng)
        elif u < 0.95:
            dark_text = rng.random() < 0.5
            hue = rng.random()
            sat_bg = rng.random() * (0.55 if dark_text else 0.8)
            val_bg = (0.72 + 0.26 * rng.random()) if dark_text else (0.08 + 0.30 * rng.random())
            bg = np.array(_hsv(hue, sat_bg, val_bg))
            hue2 = hue if rng.random() < 0.5 else rng.random()
            fg = np.array(_hsv(hue2, rng.random() * 0.8, (0.05 + 0.25 * rng.random()) if dark_text
                               else (0.80 + 0.2 * rng.random())))
        else:
            bg = rng.uniform(0, 255, 3)
            fg = rng.uniform(0, 255, 3)
        if contrast_ratio(bg, fg) >= min_cr:
            return bg, fg
    return np.array([245.0, 245.0, 245.0]), np.array([20.0, 20.0, 20.0])


def _hsv(h, s, v):
    import colorsys
    r, g, b = colorsys.hsv_to_rgb(h, s, v)
    return (255 * r, 255 * g, 255 * b)


def hexcol(rgb) -> str:
    r, g, b = [int(round(float(x))) for x in rgb]
    return f"#{r:02x}{g:02x}{b:02x}"


# ---------------------------------------------------------------------------------------------------------------
# Background rendering (deterministic from spec["bgs"]; spec["bg"] is only the primary colour)
# ---------------------------------------------------------------------------------------------------------------
def value_noise(rng, size=CANVAS, scales=(64, 32, 16, 8), amps=(1.0, 0.6, 0.35, 0.2)) -> np.ndarray:
    out = np.zeros((size, size), np.float32)
    for s, a in zip(scales, amps):
        n = size // s + 3
        g = torch.from_numpy(rng.standard_normal((n, n)).astype(np.float32))[None, None]
        up = F.interpolate(g, size=((n - 1) * s, (n - 1) * s), mode="bicubic", align_corners=False)[0, 0].numpy()
        o = int(rng.integers(0, s))
        out += a * up[o:o + size, o:o + size]
    out /= max(float(out.std()), 1e-6)
    return out


def render_background(bg: dict) -> np.ndarray:
    """float32 HxWx3 in 0..255 for a bg spec."""
    t = bg["type"]
    base = np.asarray(bg["color"], np.float32)
    yy, xx = np.mgrid[0:CANVAS, 0:CANVAS].astype(np.float32)
    if t == "flat":
        img = np.broadcast_to(base, (CANVAS, CANVAS, 3)).copy()
    elif t == "gradient":
        th = math.radians(bg["angle"])
        tt = ((xx - 128) * math.cos(th) + (yy - 128) * math.sin(th)) / (CANVAS * (abs(math.cos(th)) + abs(math.sin(th))))
        tt = np.clip(tt + 0.5, 0, 1)[..., None]
        img = base * (1 - tt) + np.asarray(bg["color2"], np.float32) * tt
    elif t == "texture":
        rng = np.random.default_rng(bg["seed"])
        n = value_noise(rng)
        tint = np.asarray(bg["tint"], np.float32)
        img = base + bg["amp"] * n[..., None] * tint[None, None, :] + 0.0
        grain = rng.standard_normal((CANVAS, CANVAS)).astype(np.float32)
        img = img + bg["grain"] * grain[..., None]
    elif t == "stripes":
        th = math.radians(bg["angle"])
        ph = (xx * math.cos(th) + yy * math.sin(th)) * (2 * math.pi / bg["period"]) + bg["phase"]
        img = base + bg["amp"] * np.sin(ph)[..., None]
    elif t == "tiles":
        sx, sy = bg["step"], bg["step_y"]
        ox, oy = bg["off"]
        gx = ((xx + ox) % sx) < bg["line"]
        gy = ((yy + oy) % sy) < bg["line"]
        line = (gx | gy).astype(np.float32)[..., None]
        img = base + bg["delta"] * line
    elif t == "natural":
        img = _natural_crop(bg["nat"])
    else:
        raise ValueError(t)
    return img.astype(np.float32)


def _natural_crop(nat: dict) -> np.ndarray:
    im = Image.open(Path(DATA) / nat["src"]).convert("RGB")
    y0, x0, s = nat["crop"]
    im = im.crop((x0, y0, x0 + s, y0 + s))
    if s != CANVAS:
        im = im.resize((CANVAS, CANVAS), Image.LANCZOS)
    a = np.asarray(im, np.float32)
    if nat["flip"]:
        a = a[:, ::-1]
    mean = a.mean(axis=(0, 1), keepdims=True)
    a = (a - mean) * nat["contrast"] + mean * nat["gain"]
    return np.clip(a, 0, 255)


def rounded_plate(box, radius, ss=4) -> np.ndarray:
    """Anti-aliased rounded-rectangle mask (float32 0..1) on the canvas."""
    big = Image.new("L", (CANVAS * ss, CANVAS * ss), 0)
    d = ImageDraw.Draw(big)
    x0, y0, x1, y1 = [v * ss for v in box]
    d.rounded_rectangle((x0, y0, x1, y1), radius=radius * ss, fill=255)
    return np.asarray(big.resize((CANVAS, CANVAS), Image.BOX), np.float32) / 255.0


# ---------------------------------------------------------------------------------------------------------------
# Text rendering
# ---------------------------------------------------------------------------------------------------------------
def text_mask(font_key: str, font_px: float, baseline: float, glyphs) -> np.ndarray:
    """float32 coverage mask 0..1; glyphs = [[char, x_pen], ...]; every glyph drawn individually at (x, baseline)."""
    f = get_font(font_key, font_px)
    im = Image.new("L", (CANVAS, CANVAS), 0)
    d = ImageDraw.Draw(im)
    for ch, x in glyphs:
        d.text((float(x), float(baseline)), ch, font=f, fill=255, anchor="ls")
    return np.asarray(im, np.float32) / 255.0


def render_spec(spec: dict, glyphs=None) -> np.ndarray:
    """Render a spec to a uint8 HxWx3 HR image.  `glyphs` overrides spec['glyphs'] (used by textprobe_edits)."""
    glyphs = spec["glyphs"] if glyphs is None else glyphs
    img = render_background(spec["bgs"])
    pl = spec.get("plate")
    if pl:
        m = rounded_plate(pl["box"], pl["radius"])[..., None] * pl["alpha"]
        img = img * (1 - m) + np.asarray(pl["color"], np.float32) * m
    mask = text_mask(spec["font"], spec["font_px"], spec["baseline"], glyphs)[..., None]
    img = img * (1 - mask) + np.asarray(spec["fg"], np.float32) * mask
    if spec["blur_sigma"] > 0:
        img = cv2.GaussianBlur(img, (0, 0), float(spec["blur_sigma"]), borderType=cv2.BORDER_REFLECT)
    nz = spec["noise"]
    if nz["sigma"] > 0:
        z = np.random.default_rng(nz["seed"]).standard_normal((CANVAS, CANVAS, 3)).astype(np.float32)
        lum = img.mean(axis=2, keepdims=True) / 255.0
        img = img + nz["sigma"] * (0.6 + 0.4 * np.sqrt(np.clip(lum, 0, 1))) * z
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def layout_glyphs(text: str, font_key: str, font_px: float, tracking: float):
    """Pen positions (relative, float) and advances; no kerning (each glyph placed independently)."""
    f = get_font(font_key, font_px)
    adv = [float(f.getlength(ch)) for ch in text]
    pen, x = [], 0.0
    for a in adv:
        pen.append(x)
        x += a + tracking
    return pen, adv, x - tracking


# ---------------------------------------------------------------------------------------------------------------
# Spec construction
# ---------------------------------------------------------------------------------------------------------------
BG_TYPES = ["flat", "gradient", "texture", "stripes", "tiles", "natural"]
BG_P_SYNTH = [0.12, 0.22, 0.28, 0.08, 0.07]          # relative weights of the five synthetic types
NAT_FRAC = 0.35


def natural_pool():
    pool = []
    for ds in ("bsd100", "urban100"):
        d = Path(DATA) / ds / "HR"
        if d.exists():
            pool += sorted(p for p in d.iterdir() if p.suffix.lower() == ".png")
    return pool


MONO_ZERO = ("DejaVuSansMono", "DejaVuSansMono-Bold", "LiberationMono", "LiberationMono-Bold", "NotoSansMono",
             "NotoSansMono-Bold")      # faces whose digit zero is slashed/dotted (distinguishable from O)


def pick_font(rng, text: str, category: str):
    keys = active_fonts()
    if category in ("confstr", "twin") and "0" in text:
        keys = [k for k in keys if k in MONO_ZERO]
    elif category == "confstr" and any(c in "I1" for c in text):
        # I / 1 / l are (nearly) indistinguishable in many sans faces: restrict ambiguous strings to serif / mono faces
        keys = active_fonts({"serif", "mono"})
    return keys[int(rng.integers(len(keys)))]


def make_spec(idx: int, slot: dict, seed: int, lh_lr: tuple, nat_files: list, force_lh_lr=None, id_fmt="tp_{:04d}"):
    ss = np.random.SeedSequence([seed, idx])
    rng = np.random.default_rng(ss)
    seed_int = int(ss.generate_state(1)[0])
    text = slot["text"]
    font = pick_font(rng, text, slot["category"])
    cap_r, x_r = font_ratios(font)
    kind = "x" if (text.isalpha() and text.islower()) else "cap"
    ratio = x_r if kind == "x" else cap_r
    lh_lr_t = float(force_lh_lr) if force_lh_lr is not None else float(rng.uniform(*lh_lr))
    lh_hr = lh_lr_t * SCALE
    font_px = lh_hr / ratio
    tracking_frac = float(rng.uniform(0.0, 0.06))
    max_w = CANVAS - 2 * (MARGIN + 4)
    for _ in range(60):
        pen, adv, width = layout_glyphs(text, font, font_px, tracking_frac * font_px)
        if width <= max_w:
            break
        font_px *= 0.97
    font_px = round(font_px, 2)
    pen, adv, width = layout_glyphs(text, font, font_px, tracking_frac * font_px)
    lh_hr = font_px * ratio
    jx_max = max(0.0, min(JITTER, (CANVAS - width) / 2 - MARGIN))
    cx = CANVAS / 2 + float(rng.uniform(-jx_max, jx_max))
    cy = CANVAS / 2 + float(rng.uniform(-JITTER, JITTER))
    x_left = cx - width / 2
    baseline = cy + lh_hr / 2
    glyphs = [[ch, round(x_left + p, 3)] for ch, p in zip(text, pen)]

    # --- ink bounding box (HR px) from a dry-run mask
    m = text_mask(font, font_px, baseline, glyphs)
    ys, xs = np.where(m > 0.02)
    ink = [int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1]
    if force_lh_lr is None:
        assert OCR_BAND[0] <= ink[1] and ink[3] <= OCR_BAND[1], f"ink {ink} outside OCR band {OCR_BAND} for {text} {font}"

    # --- background / colours
    u = float(rng.random())
    nat_ok = len(nat_files) > 0
    is_nat = nat_ok and (u < NAT_FRAC)
    bg_color, fg = sample_colors(rng)
    spec_bg: dict
    plate = None
    if is_nat:
        pf = nat_files[int(rng.integers(len(nat_files)))]
        im = Image.open(pf)
        w_, h_ = im.size
        smax = min(w_, h_)
        s = int(rng.integers(min(CANVAS, smax), smax + 1))
        y0 = int(rng.integers(0, h_ - s + 1))
        x0 = int(rng.integers(0, w_ - s + 1))
        nat = dict(src=str(pf.relative_to(DATA)), crop=[y0, x0, s], flip=bool(rng.random() < 0.5),
                   contrast=round(float(rng.uniform(0.6, 1.0)), 3), gain=round(float(rng.uniform(0.9, 1.1)), 3))
        spec_bg = dict(type="natural", nat=nat, color=[float(c) for c in bg_color])
        alpha = float(rng.uniform(0.55, 1.0)) if rng.random() < 0.5 else float(rng.uniform(0.92, 1.0))
        padx = float(rng.uniform(0.45, 1.1)) * lh_hr
        pady = float(rng.uniform(0.35, 0.9)) * lh_hr
        box = [max(2.0, ink[0] - padx), max(2.0, ink[1] - pady), min(CANVAS - 2.0, ink[2] + padx),
               min(CANVAS - 2.0, ink[3] + pady)]
        plate = dict(box=[round(v, 2) for v in box], radius=round(float(rng.uniform(0, 0.55)) * lh_hr, 2),
                     alpha=round(alpha, 3), color=[round(float(c), 1) for c in bg_color])
        # effective background colour under the text -> ensure contrast
        crop = _natural_crop(nat)
        x0b, y0b, x1b, y1b = [int(v) for v in box]
        loc = crop[y0b:y1b, x0b:x1b].reshape(-1, 3).mean(axis=0)
        eff = alpha * np.asarray(bg_color) + (1 - alpha) * loc
        if contrast_ratio(eff, fg) < 3.2:
            fg = np.array([245.0, 245.0, 245.0]) if rel_lum(eff) < 0.18 else np.array([15.0, 15.0, 15.0])
        bg_type = "natural_plate" if alpha >= 0.9 else "natural_translucent"
        bg_primary = eff
    else:
        v = rng.random() * sum(BG_P_SYNTH)
        t = BG_TYPES[int(np.searchsorted(np.cumsum(BG_P_SYNTH), v))]
        bg_type = t
        spec_bg = dict(type=t, color=[round(float(c), 1) for c in bg_color])
        if t == "gradient":
            d = rng.uniform(12, 38, 3) * rng.choice([-1, 1], 3)
            spec_bg.update(angle=round(float(rng.uniform(0, 360)), 1),
                           color2=[round(float(c), 1) for c in np.clip(bg_color + d, 0, 255)])
        elif t == "texture":
            spec_bg.update(seed=int(rng.integers(1 << 31)), amp=round(float(rng.uniform(3, 9)), 2),
                           grain=round(float(rng.uniform(0.0, 2.0)), 2),
                           tint=[round(float(x), 3) for x in rng.uniform(0.7, 1.0, 3)])
        elif t == "stripes":
            spec_bg.update(angle=round(float(rng.uniform(0, 180)), 1), period=round(float(rng.uniform(6, 26)), 2),
                           phase=round(float(rng.uniform(0, 6.28)), 3), amp=round(float(rng.uniform(3, 9)), 2))
        elif t == "tiles":
            spec_bg.update(step=int(rng.integers(20, 56)), step_y=int(rng.integers(20, 56)),
                           off=[int(rng.integers(0, 56)), int(rng.integers(0, 56))], line=int(rng.integers(1, 4)),
                           delta=round(float(rng.choice([-1, 1]) * rng.uniform(8, 22)), 2))
        bg_primary = bg_color
        if t == "gradient":
            bg_primary = (np.asarray(bg_color) + np.asarray(spec_bg["color2"])) / 2

    sig_u = float(rng.random())
    sigma = float(rng.uniform(0, 0.8) if sig_u < 0.35 else (rng.uniform(0.8, 2.5) if sig_u < 0.8 else rng.uniform(2.5, 4.5)))
    blur = 0.0 if rng.random() < 0.4 else float(rng.uniform(0.3, 0.9))

    spec = dict(
        id=id_fmt.format(idx), idx=idx, seed=seed_int, master_seed=seed, text=text, category=slot["category"],
        family=slot["family"], twin=slot["twin"], twin_pos=slot["twin_pos"],
        font=font, font_px=font_px, letter_kind=kind, letter_h_hr=round(lh_hr, 2), letter_h_lr=round(lh_hr / SCALE, 2),
        letter_h_lr_target=round(lh_lr_t, 2), tracking=round(tracking_frac * font_px, 3), baseline=round(baseline, 3),
        glyphs=glyphs, adv=[round(a, 3) for a in adv], ink_bbox=ink, text_width=round(width, 2),
        fg=[round(float(c), 1) for c in fg], bg=[round(float(c), 1) for c in bg_primary], bg_type=bg_type,
        has_natural_bg=int(is_nat), plate=plate, blur_sigma=round(blur, 3),
        noise=dict(sigma=round(sigma, 3), seed=int(rng.integers(1 << 31))),
    )
    spec["bgs"] = spec_bg
    return spec


def assign_splits(slots, seed):
    fams = sorted({s["family"] for s in slots})
    rng = np.random.default_rng([seed, 0x5917])
    perm = rng.permutation(len(fams))
    split = {fams[i]: ("dev" if k < len(fams) // 2 else "test") for k, i in enumerate(perm)}
    return split


# ---------------------------------------------------------------------------------------------------------------
# Driver
# ---------------------------------------------------------------------------------------------------------------
LABEL_COLS = ["id", "text", "font", "font_px", "fg", "bg", "bg_type", "has_natural_bg", "seed", "category", "family",
              "twin", "twin_pos", "split", "n_chars", "case", "letter_h_hr", "letter_h_lr", "noise_sigma",
              "blur_sigma", "plate_alpha", "natural_src"]


def label_row(sp: dict, split: str) -> dict:
    t = sp["text"]
    case = "lower" if t.islower() else ("upper" if t.isupper() else ("title" if t.istitle() else "mixed"))
    if not any(c.isalpha() for c in t):
        case = "digits"
    return dict(id=sp["id"], text=t, font=sp["font"], font_px=sp["font_px"], fg=hexcol(sp["fg"]), bg=hexcol(sp["bg"]),
                bg_type=sp["bg_type"], has_natural_bg=sp["has_natural_bg"], seed=sp["seed"], category=sp["category"],
                family=sp["family"], twin=sp["twin"], twin_pos=sp["twin_pos"], split=split, n_chars=len(t), case=case,
                letter_h_hr=sp["letter_h_hr"], letter_h_lr=sp["letter_h_lr"], noise_sigma=sp["noise"]["sigma"],
                blur_sigma=sp["blur_sigma"], plate_alpha=(sp["plate"]["alpha"] if sp["plate"] else ""),
                natural_src=(sp["bgs"]["nat"]["src"] if sp["has_natural_bg"] else ""))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default=str(DATA / "textprobe"))
    ap.add_argument("--n", type=int, default=600)
    ap.add_argument("--seed", type=int, default=MASTER_SEED)
    ap.add_argument("--lh-lo", type=float, default=4.0, help="min LR letter height (px)")
    ap.add_argument("--lh-hi", type=float, default=7.5, help="max LR letter height (px)")
    ap.add_argument("--calib", action="store_true", help="calibration grid: letter heights 5..16 px, n per height")
    ap.add_argument("--calib-per", type=int, default=36)
    ap.add_argument("--no-natural", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    (out / "HR").mkdir(parents=True, exist_ok=True)
    (out / "LR").mkdir(parents=True, exist_ok=True)
    nat_files = [] if args.no_natural else natural_pool()
    print(f"natural pool: {len(nat_files)} files; fonts: {len(active_fonts())}")

    if args.calib:
        heights = [3.5, 4, 4.5, 5, 5.5, 6, 6.5, 7, 8, 9, 10]
        n = len(heights) * args.calib_per
        slots = build_slots(n, args.seed)
        forced = [heights[i // args.calib_per] for i in range(n)]
    else:
        n = args.n
        slots = build_slots(n, args.seed)
        forced = [None] * n

    split_of = assign_splits(slots, args.seed)
    specs, rows = [], []
    for i, slot in enumerate(slots):
        sp = make_spec(i, slot, args.seed, (args.lh_lo, args.lh_hi), nat_files, force_lh_lr=forced[i])
        hr = render_spec(sp)
        Image.fromarray(hr).save(out / "HR" / f"{sp['id']}.png", compress_level=3)
        lr = make_lr(torch.from_numpy(hr).permute(2, 0, 1).float().div(255.0)[None])
        save_rgb(lr, out / "LR" / f"{sp['id']}.png")
        sp["hr_sha256"] = hashlib.sha256((out / "HR" / f"{sp['id']}.png").read_bytes()).hexdigest()
        specs.append(sp)
        rows.append(label_row(sp, split_of[slot["family"]]))
        if (i + 1) % 100 == 0:
            print(f"  {i + 1}/{n}")

    with open(out / "labels.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=LABEL_COLS)
        w.writeheader()
        w.writerows(rows)
    with open(out / "specs.jsonl", "w") as f:
        for sp in specs:
            f.write(json.dumps(sp) + "\n")
    # MANIFEST.csv in the same schema family as the benchmark manifest
    with open(out / "MANIFEST.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "id", "H", "W", "crop_top", "crop_left", "crop_h", "crop_w", "lr_h", "lr_w", "core",
                    "hr_sha256", "lr_sha256", "split"])
        for sp, r in zip(specs, rows):
            w.writerow(["textprobe", sp["id"], CANVAS, CANVAS, 0, 0, CANVAS, CANVAS, CANVAS // SCALE, CANVAS // SCALE, 1,
                        sp["hr_sha256"], sha256_file(out / "LR" / f"{sp['id']}.png"), r["split"]])
    used_fonts = sorted({sp["font"] for sp in specs})
    meta = dict(
        n=n, master_seed=args.seed, lh_lr_range=[args.lh_lo, args.lh_hi], canvas=CANVAS, scale=SCALE,
        versions=dict(python=platform.python_version(), numpy=np.__version__, pillow=PIL.__version__, torch=torch.__version__,
                      opencv=cv2.__version__, freetype=pil_features.version("freetype2")),
        fonts={k: dict(path=FONTS[k][0], cls=FONTS[k][1], family=FONTS[k][2], style=FONTS[k][3],
                       licence=LICENCES[FONTS[k][4]][0], licence_source=LICENCES[FONTS[k][4]][1],
                       sha256=sha256_file(FONTS[k][0]), n_images=sum(1 for s in specs if s["font"] == k))
               for k in used_fonts},
        natural_sources={s: sha256_file(Path(DATA) / s) for s in sorted({sp["bgs"]["nat"]["src"] for sp in specs if sp["has_natural_bg"]})},
        dataset_sha256=hashlib.sha256("".join(sp["hr_sha256"] for sp in specs).encode()).hexdigest(),
    )
    (out / "textprobe_meta.json").write_text(json.dumps(meta, indent=1))
    print("done:", out, "images:", n, "dataset_sha256:", meta["dataset_sha256"][:16])


if __name__ == "__main__":
    main()
