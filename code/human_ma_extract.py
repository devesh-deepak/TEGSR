"""human_ma_extract.py -- extract the 1,620 scored SR images + the score .mat of Ma et al. (CVIU 2017) from the two Drive archives.

usage: python -I human_ma_extract.py <dir containing SRimages.zip and sr_metric_data.zip> [<out dir = HUMAN/ma2017/extract>]
(the zip holds 3,042 png = the 1,620 images named in sr_metric_data.mat + 1,422 unscored variants, which are not kept)
"""
import os, pathlib, re, shutil, sys, tempfile, zipfile
import scipy.io as sio

src = pathlib.Path(sys.argv[1])
HUMAN = pathlib.Path(os.environ.get("SRQ_HUMAN_DIR", str(Path(os.environ.get("SRQ_ROOT", Path(__file__).resolve().parents[1])) / "workdir") + "/human"))
out = pathlib.Path(sys.argv[2]) if len(sys.argv) > 2 else HUMAN / "ma2017" / "extract"
(out / "scores").mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(src / "sr_metric_data.zip") as zs:
    with zs.open("sr_metric_data.mat") as f, open(out / "scores" / "sr_metric_data.mat", "wb") as g:
        shutil.copyfileobj(f, g)
mat = sio.loadmat(out / "scores" / "sr_metric_data.mat", squeeze_me=True)
pat = re.compile(r"\\([^\\]+)\\sf(\d)\\sigma([0-9.]+)\\(\d+)\.png$")
z = zipfile.ZipFile(src / "SRimages.zip")
names = set(z.namelist())
n = 0
for nm in map(str, mat["SR_image_names"]):
    g = pat.search(nm)
    rel = f"{g.group(1)}/sf{g.group(2)}/sigma{g.group(3)}/{g.group(4)}.png"
    assert rel in names, rel
    tgt = out / "SRimages" / rel
    tgt.parent.mkdir(parents=True, exist_ok=True)
    with z.open(rel) as s_, open(tgt, "wb") as d_:
        shutil.copyfileobj(s_, d_)
    n += 1
print("extracted", n)
