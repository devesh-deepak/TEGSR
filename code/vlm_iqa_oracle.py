"""vlm_iqa_oracle.py -- run the *unmodified official* Q-Align (q-future/one-align) remote code as a numerical oracle.

Purpose: validate the transformers-4.56-compatible re-implementation in vlm_iqa.py against the code path that the model
card documents (transformers==4.36.1, attn_implementation="eager", fp16, `model.score(...)`).

Must be run with a python whose `transformers` is 4.36.x (we use a scratch venv, see docs/vlm_iqa_report.md):

    CUDA_VISIBLE_DEVICES=3 $SCR/work/vlm_iqa/venv_ref/bin/python -I vlm_iqa_oracle.py --out ORACLE.json IMG [IMG ...]

Nothing is written into ~/.cache (HF_MODULES_CACHE is redirected to scratch; HF_HUB_OFFLINE=1 so only the already
cached snapshot is used).  `icecream` (a debugging helper imported by the remote code) is replaced by a stub.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import types

SCR = os.environ.get("SRQ_SCR", str(Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1])) / "workdir"))
WORK = f"{SCR}/work/vlm_iqa"
os.environ.setdefault("HF_MODULES_CACHE", f"{WORK}/modules")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "8")

# stub for the (irrelevant) `icecream` debugging import used by the remote code
_stub = types.ModuleType("icecream")
_stub.ic = lambda *a, **k: None
sys.modules["icecream"] = _stub


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("images", nargs="+")
    ap.add_argument("--out", required=True)
    ap.add_argument("--attn", default="eager")
    args = ap.parse_args()

    import torch
    import transformers
    from PIL import Image
    from transformers import AutoModelForCausalLM

    assert transformers.__version__.startswith("4.36"), f"oracle needs transformers 4.36.x, got {transformers.__version__}"
    model = AutoModelForCausalLM.from_pretrained(
        "q-future/one-align", trust_remote_code=True, attn_implementation=args.attn,
        torch_dtype=torch.float16, device_map={"": 0},
    )
    model.eval()
    mod = sys.modules[type(model).__module__]  # the (unmodified) remote-code module
    prompt = "USER: How would you rate the quality of this image?\n<|image|>\nASSISTANT: The quality of the image is"
    ids = mod.tokenizer_image_token(prompt, model.tokenizer, mod.IMAGE_TOKEN_INDEX)
    res = {"transformers": transformers.__version__, "torch": torch.__version__, "attn": args.attn,
           "preferential_ids": list(model.preferential_ids_), "input_ids": ids, "items": {}}
    for p in args.images:
        img = Image.open(p).convert("RGB")
        out = model.score([img], task_="quality", input_="image", return_dict=True)
        res["items"][p] = {"score": float(out["scores"][0]), "logits": [float(v) for v in out["logits"][0]]}
        print(p, res["items"][p], flush=True)
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
