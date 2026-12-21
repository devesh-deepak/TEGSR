"""sr_cnn_fetch_weights.py -- download + SHA-256-verify the official x4 checkpoints listed in sr_cnn_models.MODELS.

    python -I sr_cnn_fetch_weights.py [--models M ...] [--dest DIR] [--extras]

Files land in DIR/<model_id>/<file> (default $SCR/work/sr_cnn/weights).  Existing files are only verified.  A model whose
registry sha256 is None (extras) gets its hash computed and printed.  Writes DIR/weights_manifest.json.
Notes: Google-Drive files are fetched from drive.usercontent.google.com (the `id` is in the URL).  cv.snu.ac.kr (EDSR) is slow
per connection, so it is fetched in 8 parallel byte ranges; that host has been observed to reset connections from non-browser
clients -- if the download fails, fetch the file manually from the URL printed in the error and place it at the printed path
(its SHA-256 is verified at load time anyway).  This script only identifies itself honestly ("sr-research-client").
"""
from __future__ import annotations

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import time
import urllib.request
from pathlib import Path

import srq_common as C
import sr_cnn_models as M

UA = "sr-research-client"


def _open(url: str, headers: dict | None = None, timeout: int = 120):
    req = urllib.request.Request(url, headers={"User-Agent": "sr-research-client", **(headers or {})})
    return urllib.request.urlopen(req, timeout=timeout)


def _download_simple(url: str, dst: Path) -> None:
    tmp = dst.with_name(dst.name + ".part")
    with _open(url, timeout=300) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f, 1 << 20)
    os.replace(tmp, dst)


def _download_ranges(url: str, dst: Path, n: int = 8) -> None:
    hdr = {"User-Agent": UA}
    with _open(url, {**hdr, "Range": "bytes=0-0"}) as r:
        size = int(r.headers["Content-Range"].split("/")[1])
    chunk = (size + n - 1) // n
    parts = []

    def get(i: int) -> bytes:
        s, e = i * chunk, min(size - 1, (i + 1) * chunk - 1)
        for t in range(5):
            try:
                with _open(url, {**hdr, "Range": f"bytes={s}-{e}"}, timeout=900) as r:
                    b = r.read()
                if len(b) == e - s + 1:
                    return b
            except Exception:
                time.sleep(2)
        raise RuntimeError(f"range {s}-{e} failed")

    with cf.ThreadPoolExecutor(n) as ex:
        parts = list(ex.map(get, range(n)))
    tmp = dst.with_name(dst.name + ".part")
    with open(tmp, "wb") as f:
        for b in parts:
            f.write(b)
    os.replace(tmp, dst)


def fetch(model_id: str, dest: Path) -> dict:
    spec = M.ALL_MODELS[model_id]
    path = dest / model_id / spec["file"]
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        url = spec["url"]
        print(f"[{model_id}] downloading {url}", flush=True)
        if spec["loader"] == "hf_swin2sr":
            from huggingface_hub import hf_hub_download
            for fn in ("model.safetensors", "config.json"):
                shutil.copy(hf_hub_download(spec["hf_repo"], fn, revision=spec["hf_revision"]), path.parent / fn)
        elif "cv.snu.ac.kr" in url:
            try:
                _download_ranges(url, path)
            except Exception as e:
                raise SystemExit(f"[{model_id}] automatic download failed ({type(e).__name__}: {e}). Fetch {url} manually, save it as "
                                 f"{path} and re-run (expected sha256 {spec['sha256']}).")
        else:
            _download_simple(url, path)
    got = C.sha256_file(path)
    exp = spec.get("sha256")
    status = "unverified (no reference hash)" if exp is None else ("OK" if got == exp else "MISMATCH")
    print(f"[{model_id}] {path.stat().st_size} bytes  sha256={got}  {status}", flush=True)
    if status == "MISMATCH":
        raise RuntimeError(f"{model_id}: SHA-256 mismatch")
    return dict(model=model_id, file=str(path), bytes=path.stat().st_size, sha256=got, url=spec["url"], licence=spec["licence"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=None)
    ap.add_argument("--dest", default=str(M.WEIGHTS_DIR))
    ap.add_argument("--extras", action="store_true", help="also fetch the optional extras (realesrnet, bsrnet)")
    a = ap.parse_args()
    ids = a.models or [m for m in (M.ALL_MODELS if a.extras else M.MODELS) if m != "bicubic"]
    dest = Path(a.dest)
    out = [fetch(m, dest) for m in ids]
    (dest / "weights_manifest.json").write_text(json.dumps(out, indent=2))
    print("wrote", dest / "weights_manifest.json")


if __name__ == "__main__":
    main()
