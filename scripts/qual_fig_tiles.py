"""Tiles for the label-protocol figure (paper): native target grid, centre crop 384 px, round 0, first sorted test id.
Our methods/U-Net: --save-maps of the transfer evaluation (binary at the source validation threshold).
nnU-Net and nnU-Net + Frangi-Net: official nnU-Net inference (predict_single_npy_array, sliding window, mirroring) of
the round-0 checkpoint on the same input as scripts/nnunet/nnunet_io.py tpredin, probability resized to the target grid,
binary at the source validation threshold. Public data only."""
import json, os
import numpy as np, torch
from PIL import Image
from skimage.transform import resize
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
MAPS = "/cluster/maier/maps_transfer"; D = "/cluster/maier/nnunet/qual_fr"; RES = "/cluster/maier/vessel_improve/results"
OUT = "/cluster/maier/figures/qual_labels"; os.makedirs(OUT, exist_ok=True)
DSID = {"chase": "Dataset803_indomain_chase", "recovery_fa": "Dataset814_indomain_recovery_fa"}
ROOT = "/cluster/maier/nnunet/results"
import sys
PAIRS = [tuple(a.split(":")) for a in sys.argv[1:]]
T = ["hybrid_v5", "v6nores_32x4_ls0_nnr_focal", "unet"]
S = 384
def crop(a):
    H, W = a.shape; s = min(S, H, W); y, x = (H - s) // 2, (W - s) // 2
    return a[y:y + s, x:x + s]
def save(a, path):
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(path)
pred = {}
for src in ("recovery_fa", "chase"):
    for tr, tag in (("nnUNetTrainer_250epochs", "nnunet"), ("nnUNetTrainer_250epochs_FrangiRes", "nnunet_frangires")):
        p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, device=torch.device("cuda"), verbose=False)
        p.initialize_from_trained_model_folder(f"{ROOT}/{DSID[src]}/{tr}__nnUNetResEncUNetMPlans__2d", use_folds=(0,),
                                               checkpoint_name="checkpoint_final.pth")
        pred[(src, tag)] = p
for src, tgt in PAIRS:
    a = np.load(f"{D}/{src}_{tgt}.npz"); i = str(a["id"]); x = a["x"].astype(np.float32)
    m = {k: np.load(f"{MAPS}/{k}__{tgt}_from_{src}_r0_{i}.npz") for k in T}
    u = m["unet"]; img, lab, fov = u["x"], u["label"] > 0, u["fov"] > 0
    H, W = lab.shape; lo, hi = np.percentile(img[fov], [1, 99])
    stem = f"{OUT}/q2_{src}_{tgt}"
    save(crop(np.where(fov, (img - lo) / max(hi - lo, 1e-6), 0)), stem + "_input.png")
    save(crop(lab.astype(float)), stem + "_label.png")
    for k in T:
        save(crop(((m[k]["score"] >= m[k]["thr"]) & fov).astype(float)), f"{stem}_{k}.png")
    for tag in ("nnunet", "nnunet_frangires"):
        thr = json.load(open(f"{RES}/{tag}_indomain/{src}_r0.json"))["threshold"]
        _, prob = pred[(src, tag)].predict_single_npy_array(x[None, None], {"spacing": [999, 1, 1]}, None, None, True)
        pr = resize(np.squeeze(prob[1]).astype(np.float32), (H, W), order=1, preserve_range=True)
        save(crop(((pr >= thr) & fov).astype(float)), f"{stem}_{tag}.png")
    json.dump({"source": src, "target": tgt, "round": 0, "id": i, "crop": S, "shape": [H, W]}, open(stem + ".json", "w"))
    print(src, tgt, i, H, W, flush=True)
