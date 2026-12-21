#!/usr/bin/env python
"""sr_diffusion_weights.py -- record URL / revision / size / SHA-256 / licence of every weight file used by
run_sr_diffusion.py (brief rule: 'Record URL + SHA-256 + license for every weight').  CPU only; hashes the files that
are really loaded (symlinks resolved).  Output: results/sr_diffusion_weights.json
"""
import glob, hashlib, json, os, sys, pathlib
sys.dont_write_bytecode = True
H = os.path.expanduser("~/.cache/huggingface/hub")
W = str(Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1])) / "workdir") + "/work/sr_diffusion"
OUT = pathlib.Path(__file__).resolve().parents[1] / "results" / "sr_diffusion_weights.json"


def snap(repo):
    return sorted(glob.glob("%s/%s/snapshots/*" % (H, repo)))[-1]


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 24), b""):
            h.update(c)
    return h.hexdigest()


ldm, see, sd2, sd21, ram = (snap("models--CompVis--ldm-super-resolution-4x-openimages"), snap("models--CSWRY--SeeSR"),
                            snap("models--Manojb--stable-diffusion-2-base"), snap("models--Manojb--stable-diffusion-2-1-base"),
                            snap("models--xinyu1205--recognize_anything_model"))
E = []  # (model ids, component, path, url, revision, licence, note)
def add(models, comp, path, url, rev, lic, note=""):
    E.append(dict(models=models, component=comp, path=path, url=url, revision=rev, licence=lic, note=note))

HF = "https://huggingface.co/"
add("ldm_sr", "unet (UNet2DModel, 113.6M)", ldm + "/unet/diffusion_pytorch_model.bin", HF + "CompVis/ldm-super-resolution-4x-openimages/blob/main/unet/diffusion_pytorch_model.bin", os.path.basename(ldm), "apache-2.0 (HF model-card tag)")
add("ldm_sr", "vqvae (VQModel f=4, 55.3M)", ldm + "/vqvae/diffusion_pytorch_model.bin", HF + "CompVis/ldm-super-resolution-4x-openimages/blob/main/vqvae/diffusion_pytorch_model.bin", os.path.basename(ldm), "apache-2.0 (HF model-card tag)")
sd = W + "/weights/sd_x4"
rv = "572c99286543a273bfd17fac263db5a77be12c4c"
for sub, nm in [("unet/diffusion_pytorch_model.fp16.safetensors", "unet (473.4M)"), ("vae/diffusion_pytorch_model.fp16.safetensors", "vae (55.3M)"), ("text_encoder/model.fp16.safetensors", "text encoder OpenCLIP-ViT-H (340.4M)")]:
    add("sd_x4", nm, "%s/%s" % (sd, sub), HF + "stabilityai/stable-diffusion-x4-upscaler/blob/main/" + sub, rv, "CreativeML Open RAIL++-M (HF tag openrail++)", "fp16 variant files")
for sub, nm in [("unet/diffusion_pytorch_model.safetensors", "SeeSR UNet (1126.8M)"), ("controlnet/diffusion_pytorch_model.safetensors", "SeeSR ControlNet (489.0M)")]:
    add("seesr", nm, "%s/seesr/%s" % (see, sub), HF + "CSWRY/SeeSR/blob/main/seesr/" + sub, os.path.basename(see), "apache-2.0 (HF tag)")
add("seesr", "DAPE LoRA (1.8M)", see + "/DAPE.pth", HF + "CSWRY/SeeSR/blob/main/DAPE.pth", os.path.basename(see), "apache-2.0 (HF tag)")
for sub, nm in [("text_encoder/model.safetensors", "text encoder (340.4M)"), ("vae/diffusion_pytorch_model.safetensors", "VAE (83.7M)")]:
    add("seesr", "SD-2-base " + nm, "%s/%s" % (sd2, sub), HF + "Manojb/stable-diffusion-2-base/blob/main/" + sub, os.path.basename(sd2), "openrail++ (HF tag of the mirror)", "third-party mirror of stabilityai/stable-diffusion-2-base (original repo not reachable: 401); identity with the original UNVERIFIED")
add("seesr,osediff", "RAM swin-L (508.9M)", ram + "/ram_swin_large_14m.pth", HF + "xinyu1205/recognize_anything_model/blob/main/ram_swin_large_14m.pth", os.path.basename(ram), "mit (HF tag)")
add("osediff", "osediff.pkl (LoRA r=4 UNet+VAE enc., 5.0M)", W + "/ext/OSEDiff/preset/models/osediff.pkl", "https://github.com/cswry/OSEDiff/blob/cdd3b7b04850fa9bb7faf8f2187edd279cc96507/preset/models/osediff.pkl", "cdd3b7b", "Apache-2.0 (repo LICENCE)", "shipped inside the GitHub repo")
add("osediff", "DAPE.pth (LoRA, 1.8M)", W + "/ext/OSEDiff/preset/models/DAPE.pth", "https://github.com/cswry/OSEDiff/blob/cdd3b7b04850fa9bb7faf8f2187edd279cc96507/preset/models/DAPE.pth", "cdd3b7b", "Apache-2.0 (repo LICENCE)")
for sub, nm in [("unet/diffusion_pytorch_model.safetensors", "UNet (865.9M)"), ("vae/diffusion_pytorch_model.safetensors", "VAE (83.7M)"), ("text_encoder/model.safetensors", "text encoder (340.4M)")]:
    add("osediff", "SD-2.1-base " + nm, "%s/%s" % (sd21, sub), HF + "Manojb/stable-diffusion-2-1-base/blob/main/" + sub, os.path.basename(sd21), "openrail++ (HF tag of the mirror)", "third-party mirror of stabilityai/stable-diffusion-2-1-base (original repo not reachable: 401); identity with the original UNVERIFIED here")
rs = W + "/weights/resshift"
GH = "https://github.com/zsyOAOA/ResShift/releases/download/v2.0/"
add("resshift", "resshift_bicsrx4_s4.pth (UNetModelSwin 118.6M)", rs + "/resshift_bicsrx4_s4.pth", GH + "resshift_bicsrx4_s4.pth", "release v2.0", "S-Lab License 1.0 (non-commercial; repo LICENSE)")
add("resshift", "autoencoder_vq_f4.pth (VQ-f4, 55.3M)", rs + "/autoencoder_vq_f4.pth", GH + "autoencoder_vq_f4.pth", "release v2.0", "S-Lab License 1.0 (non-commercial; repo LICENSE)")
for e in E:
    p = os.path.realpath(e["path"])
    e["bytes"] = os.path.getsize(p)
    e["sha256"] = sha(p)
    print(e["models"], e["component"], e["bytes"], e["sha256"][:16], flush=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
json.dump(E, open(OUT, "w"), indent=1)
print("wrote", OUT)
