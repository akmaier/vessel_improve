"""Tiles for the qualitative figures (main text and appendix): label vs prediction and the preprocessed image of every
method with a preprocessing net, one-to-one transfer, round 0, first sorted test image of each public target, centre
crop of 384 px on the native target grid. Binary predictions at the source model's validation threshold.
Sources of the maps:
  our models (Fu's original, Revised Fu without identity / residual / similarity; hybrid_v5 = the dropped v5 'Revised', kept only as an exported map): /cluster/maier/maps_pre
    (train_hybrid.py --transfer=<public> --save-maps --maps-only=1: score, label, fov, thr, pre = u on the target grid)
  U-Net: /cluster/maier/maps_transfer (--save-maps of the transfer evaluation)
  nnU-Net, nnU-Net + Frangi-Net: official nnU-Net inference (sliding window, mirroring) of the round-0 checkpoints on
    the input of scripts/nnunet/nnunet_io.py tpredin; u of nnU-Net + Frangi-Net from /cluster/maier/nnunet/qual_fr.
usage: qual_all_tiles.py OUT  (writes q3_<src>_<tgt>_<col>.png). Public data only."""
import json, os, sys
import numpy as np, torch
from PIL import Image
from skimage.transform import resize
from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
RAWOUT = os.path.join(OUT, "raw"); os.makedirs(RAWOUT, exist_ok=True)  # raw maps for local tiling (float16)
RAW = {}
PRE, MT, D = "/cluster/maier/maps_pre", "/cluster/maier/maps_transfer", "/cluster/maier/nnunet/qual_fr"
RES, ROOT = "/cluster/maier/vessel_improve/results", "/cluster/maier/nnunet/results"
DSID = {"chase": "Dataset803_indomain_chase", "recovery_fa": "Dataset814_indomain_recovery_fa"}
OURS = ["hybrid", "hybrid_v5", "v6nores_32x4_ls0_nnr_focal", "v6res_32x4_ls0_nnr_focal", "v6nores_32x4_ls0_nnr_focal_sim"]
TARGETS = ["chase", "recovery_fa", "hrf", "octa500_6m", "rossa", "giarratano", "ccm", "prime_fp", "arcade",
           "imagecas"]
RESTRICTED = {"drive", "stare", "dca1", "ravir", "rose1", "rose2", "cornea_fau"}
S = 384
SIDE = {"s": S}
def crop(a):
    """Centre crop showing S pixels of the model's input grid: side S / f on the native target grid (f = scale factor)."""
    H, W = a.shape; s = min(SIDE["s"], H, W); y, x = (H - s) // 2, (W - s) // 2
    return a[y:y + s, x:x + s]
def save(a, path):
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    if im.size[0] > 512:
        im = im.resize((512, 512), Image.LANCZOS)
    im.save(path)
def window(a, fov):
    lo, hi = np.percentile(a[fov], [1, 99]); return np.where(fov, (a - lo) / max(hi - lo, 1e-6), 0)
pred = {}
for src in DSID:
    for tr, tag in (("nnUNetTrainer_250epochs", "nnunet"), ("nnUNetTrainer_250epochs_FrangiRes", "nnunet_frangires")):
        p = nnUNetPredictor(tile_step_size=0.5, use_gaussian=True, use_mirroring=True, device=torch.device("cuda"), verbose=False)
        p.initialize_from_trained_model_folder(f"{ROOT}/{DSID[src]}/{tr}__nnUNetResEncUNetMPlans__2d", use_folds=(0,),
                                               checkpoint_name="checkpoint_final.pth")
        pred[(src, tag)] = p
for src in DSID:
    for tgt in TARGETS:
        if tgt == src:
            continue
        assert tgt not in RESTRICTED
        a = np.load(f"{D}/{src}_{tgt}.npz"); i = str(a["id"])
        SIDE["s"] = int(round(S / min(float(a["f"]), 1.0)))  # downsampled targets: a larger native region
        u = np.load(f"{MT}/unet__{tgt}_from_{src}_r0_{i}.npz")
        img, lab, fov = u["x"], u["label"] > 0, u["fov"] > 0
        H, W = lab.shape; stem = f"{OUT}/q3_{src}_{tgt}"
        save(crop(window(img, fov)), stem + "_input.png"); save(crop(lab.astype(float)), stem + "_label.png")
        save(crop(((u["score"] >= u["thr"]) & fov).astype(float)), stem + "_unet.png")
        for t in OURS:
            m = np.load(f"{PRE}/{t}__{tgt}_from_{src}_r0_{i}.npz")
            save(crop(((m["score"] >= m["thr"]) & fov).astype(float)), f"{stem}_{t}.png")
            save(crop(window(m["pre"], fov)), f"{stem}_{t}_u.png")
        x = a["x"].astype(np.float32)
        for tag in ("nnunet", "nnunet_frangires"):
            thr = json.load(open(f"{RES}/{tag}_indomain/{src}_r0.json"))["threshold"]
            _, prob = pred[(src, tag)].predict_single_npy_array(x[None, None], {"spacing": [999, 1, 1]}, None, None, True)
            pr = resize(np.squeeze(prob[1]).astype(np.float32), (H, W), order=1, preserve_range=True)
            save(crop(((pr >= thr) & fov).astype(float)), f"{stem}_{tag}.png")
            RAW[tag] = (pr, thr)
        uf = resize(np.load(f"{D}/{src}_{tgt}_out.npz")["u"], (H, W), order=1, preserve_range=True)
        save(crop(window(uf, fov)), f"{stem}_nnunet_frangires_u.png")
        R = {"x": img, "label": lab, "fov": fov, "score_unet": u["score"], "thr_unet": u["thr"], "f": float(a["f"])}
        for t in OURS:
            m = np.load(f"{PRE}/{t}__{tgt}_from_{src}_r0_{i}.npz")
            R[f"score_{t}"], R[f"thr_{t}"], R[f"u_{t}"] = m["score"], m["thr"], m["pre"]
        R["score_nnunet"], R["thr_nnunet"] = RAW["nnunet"]
        R["score_nnunet_frangires"], R["thr_nnunet_frangires"] = RAW["nnunet_frangires"]
        R["u_nnunet_frangires"] = uf
        s2 = min(2 * SIDE["s"], H, W); y0, x0 = (H - s2) // 2, (W - s2) // 2
        np.savez_compressed(f"{RAWOUT}/raw_{src}_{tgt}.npz", id=i, **{k: (v[y0:y0 + s2, x0:x0 + s2].astype(np.float16)
                            if isinstance(v, np.ndarray) and v.ndim == 2 else v) for k, v in R.items()})
        json.dump({"source": src, "target": tgt, "round": 0, "id": i, "crop": SIDE["s"], "shape": [H, W]}, open(stem + ".json", "w"))
        print(src, tgt, i, H, W, flush=True)
