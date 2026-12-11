"""Tiles for the qualitative transfer figure (paper Figure 3), from --save-maps output of the one-to-one transfer.

usage: qual_tiles.py MAPS OUT SOURCE TARGET ROUND [ID]
  MAPS  directory with <tag>__<target>_from_<source>_r<k>_<id>.npz (train_hybrid.py / train_unet.py --save-maps)
  OUT   directory for the PNG tiles q_<source>_<target>_{input,label,<tag>}.png and q_<source>_<target>.json (Dice per tile)
  ID    test image; default: the first id (sorted) present for every method -- a fixed rule, no selection by result.
Public datasets only: never run this for DRIVE, STARE, DCA1, RAVIR, ROSE or the in-house cornea data.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

TAGS = ["hybrid", "hybrid_v5", "v6nores_32x4_ls0_nnr_focal", "unet"]
RESTRICTED = {"drive", "stare", "dca1", "ravir", "rose1", "rose2", "cornea_fau"}
SIDE = 512


def tile(a, path):
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    s = SIDE / max(im.size)
    im.resize((round(im.size[0] * s), round(im.size[1] * s)), Image.BILINEAR).save(path)


def main(maps, out, src, tgt, rnd, iid=None):
    assert tgt not in RESTRICTED and src not in RESTRICTED, "restricted dataset: no figure tiles"
    pat = lambda tag, i: f"{maps}/{tag}__{tgt}_from_{src}_r{rnd}_{i}.npz"
    if iid is None:
        ids = [set(os.path.basename(p).split(f"_r{rnd}_", 1)[1][:-4] for p in glob.glob(pat(t, "*"))) for t in TAGS]
        iid = sorted(set.intersection(*ids))[0]
    os.makedirs(out, exist_ok=True)
    stem = f"{out}/q_{src}_{tgt}"
    u = np.load(pat("unet", iid))
    x, lab, fov = u["x"], u["label"] > 0, u["fov"] > 0
    lo, hi = np.percentile(x[fov], [1, 99])
    tile(np.where(fov, (x - lo) / max(hi - lo, 1e-6), 0), stem + "_input.png")
    tile(lab.astype(float), stem + "_label.png")
    dice = {}
    for t in TAGS:
        m = np.load(pat(t, iid))
        b = (m["score"] >= m["thr"]) & fov
        dice[t] = float(2 * (b & lab).sum() / max(b.sum() + (lab & fov).sum(), 1))
        tile(b.astype(float), f"{stem}_{t}.png")
    json.dump({"source": src, "target": tgt, "round": rnd, "id": iid, "dice": dice}, open(stem + ".json", "w"), indent=1)
    print(src, tgt, iid, dice)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], a[3], int(a[4]), a[5] if len(a) > 5 else None)
