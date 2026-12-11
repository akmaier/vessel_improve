#!/usr/bin/env python3
"""Per-dataset statistics (plan 3.1) -> results/stats/<name>.json.

polarity check : mean raw intensity on vessels minus a 3-px ring around them (within the FOV); > 0 = bright
width (labels)  : 2 * EDT - 1 on the label skeleton (quantised near 1 px), and area / skeleton length (mean width),
                  both over the TRAINING split (oracle scale input)
ridge sigma     : label-free scale estimate per image (vessel/frangi.ridge_scale), on the canonical image
Images are processed in parallel (vessel/parallel.pmap; same results as the serial loop).
Usage: stats.py [DATASET ...]  (default: all)
"""
import json, os, sys
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vessel.data import DATASETS, load, split
from vessel.frangi import ridge_scale
from vessel.parallel import pmap

OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "stats")
os.makedirs(OUT, exist_ok=True)

def per_image(job):
    name, i, train = job
    d = load(name, i)
    lab, fov = d["label"] > 0, d["fov"] > 0
    ring = ndi.binary_dilation(lab, iterations=3) & ~lab & fov
    out = {"contrast": float(d["img"][lab & fov].mean() - d["img"][ring].mean()),
           "frac": float((lab & fov).sum() / max(fov.sum(), 1)), "shape": lab.shape,
           "sigma": ridge_scale(d["canon"], d["fov"])}
    if train:
        sk = skeletonize(lab)
        out.update(widths=2 * ndi.distance_transform_edt(lab)[sk] - 1, area=int(lab.sum()), length=int(sk.sum()))
    return out


for name in sys.argv[1:] or list(DATASETS):
    sp = split(name)
    contrast, widths, sigmas, frac, shapes, area, length = [], [], {}, [], [], 0, 0
    jobs = [(name, i, s == "train") for s in ("train", "val", "test") for i in sp[s]]
    for (_, i, train), r in zip(jobs, pmap(per_image, jobs)):
        contrast.append(r["contrast"])
        frac.append(r["frac"])
        shapes.append(r["shape"])
        if train:
            widths.append(r["widths"])
            area, length = area + r["area"], length + r["length"]
        sigmas[i] = r["sigma"]
    w = np.concatenate(widths)
    spec = DATASETS[name]
    res = {
        "dataset": name, "modality": spec["modality"], "bright_by_physics": spec["bright"],
        "contrast_median": float(np.median(contrast)), "contrast_positive_fraction": float(np.mean(np.array(contrast) > 0)),
        "polarity_check": "agrees" if (np.median(contrast) > 0) == spec["bright"] else "DISAGREES",
        "width_train_px": {"median": float(np.median(w)), "q25": float(np.percentile(w, 25)),
                           "q75": float(np.percentile(w, 75)), "mean": float(w.mean()),
                           "area_over_length": area / max(length, 1)},
        "ridge_sigma_median": float(np.median(list(sigmas.values()))), "ridge_sigma_per_image": sigmas,
        "vessel_fraction_median": float(np.median(frac)),
        "image_shapes": sorted({f"{h}x{w_}" for h, w_ in shapes}),
    }
    json.dump(res, open(os.path.join(OUT, f"{name}.json"), "w"), indent=1)
    print(f"{name:12s} polarity {res['polarity_check']:9s} contrast {res['contrast_median']:+.3f}  "
          f"width {res['width_train_px']['median']:.1f}px a/l {res['width_train_px']['area_over_length']:.2f}px  ridge-sigma {res['ridge_sigma_median']:.2f}  "
          f"vessels {100 * res['vessel_fraction_median']:.1f}%  {res['image_shapes'][:3]}", flush=True)
