"""Local tiles from the raw float16 maps of scripts/qual_all_tiles.py (paper/figures/data/raw/raw_<src>_<tgt>.npz):
centre crop of 384 px of the model grid (384 / f native pixels for downsampled targets), input and every preprocessed
image u windowed to their own 1-99 % inside the FOV of the crop, binary predictions at the source validation threshold.
Writes paper/figures/data/q3_<src>_<tgt>_<col>.png. No cluster needed; public data only."""
import glob, os
import numpy as np
from PIL import Image
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "paper", "figures", "data")
S = 384
for f in sorted(glob.glob(os.path.join(D, "raw", "raw_*.npz"))):
    r = dict(np.load(f, allow_pickle=True))
    src, tgt = os.path.basename(f)[4:-4].split("_", 1) if not os.path.basename(f).startswith("raw_recovery_fa_") else \
        ("recovery_fa", os.path.basename(f)[len("raw_recovery_fa_"):-4])
    side = int(round(S / min(float(r["f"]), 1.0)))
    H, W = r["label"].shape; s = min(side, H, W); y, x = (H - s) // 2, (W - s) // 2
    c = {k: v[y:y + s, x:x + s].astype(np.float32) for k, v in r.items() if isinstance(v, np.ndarray) and v.ndim == 2}
    fov = c["fov"] > 0.5
    def save(a, name):
        im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
        if im.size[0] > 512:
            im = im.resize((512, 512), Image.LANCZOS)
        im.save(os.path.join(D, f"q3_{src}_{tgt}_{name}.png"))
    def window(a):
        lo, hi = np.percentile(a[fov], [1, 99]) if fov.any() else (a.min(), a.max())
        return np.where(fov, (a - lo) / max(hi - lo, 1e-6), 0)
    save(window(c["x"]), "input"); save(c["label"] > 0.5, "label")
    for k in [k for k in c if k.startswith("score_")]:
        t = k[len("score_"):]
        save((c[k] >= float(r["thr_" + t])) & fov, t)
    for k in [k for k in c if k.startswith("u_")]:
        save(window(c[k]), k[2:] + "_u")
    print(src, tgt, s)
