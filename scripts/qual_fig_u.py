"""u = x + N(x) of nnU-Net + Frangi-Net (round 0), resized to the native target grid, same centre crop as qual_fig_tiles,
1-99 % window of u inside the FOV. Public data only."""
import json
import numpy as np
from PIL import Image
from skimage.transform import resize
D = "/cluster/maier/nnunet/qual_fr"; OUT = "/cluster/maier/figures/qual_labels"; MAPS = "/cluster/maier/maps_transfer"
S = 384
import sys
for src, tgt in [tuple(a.split(":")) for a in sys.argv[1:]]:
    meta = json.load(open(f"{OUT}/q2_{src}_{tgt}.json")); H, W = meta["shape"]; i = meta["id"]
    u = resize(np.load(f"{D}/{src}_{tgt}_out.npz")["u"], (H, W), order=1, preserve_range=True)
    fov = np.load(f"{MAPS}/unet__{tgt}_from_{src}_r0_{i}.npz")["fov"] > 0
    lo, hi = np.percentile(u[fov], [1, 99]); a = np.where(fov, (u - lo) / max(hi - lo, 1e-6), 0)
    s = min(S, H, W); y, x = (H - s) // 2, (W - s) // 2
    Image.fromarray((np.clip(a[y:y + s, x:x + s], 0, 1) * 255).astype(np.uint8)).save(f"{OUT}/q2_{src}_{tgt}_u_fr.png")
    print(src, tgt)
