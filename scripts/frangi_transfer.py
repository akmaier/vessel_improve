#!/usr/bin/env python3
"""Classic Frangi across modalities with ONE parameter set and a scale factor s per dataset (plan 3.2, transfer).

Each image (polarity-canonical) is resampled by s so its vessels have W_REF pixels of width, the vesselness is
computed there and resized back to the original grid, where it is evaluated against the original label.
s per dataset, three variants:
  none       s = 1
  oracle     s = W_REF / w,  w = mean vessel width of the training labels (area / skeleton length)
  labelfree  s = W_REF / (k * sigma*),  sigma* = median label-free ridge scale of the dataset's images
             (vessel/frangi.ridge_scale); k = median of w / sigma* over the OTHER datasets (leave-one-out)
Leave one dataset out: the Frangi configuration (sigma range, beta) and the threshold for dataset D are chosen on
the 13 other datasets only — configuration by the mean over datasets of the mean per-image training AUC,
threshold as the median of their pooled-validation optimal thresholds.

  frangi_transfer.py table DATASET VARIANT   per-config training AUC and validation histograms (one task each)
  frangi_transfer.py eval                    choose per held-out dataset, evaluate every test image, summarise
Protocol (plan section 2): sources contribute their round-0 training (AUC) and validation (threshold) images; the
held-out target is never used for selection, so every one of its test images is evaluated (all images of a
cross-validated dataset, the released test set otherwise). cornea_fau has tracings, not vessel masks: it is a target
only, never a source, and its oracle width is CCM-Seg's (same device class and field of view).
Images are processed in parallel (vessel/parallel.pmap; same results as the serial loops).
Writes results/frangi_transfer/.
"""
import csv, glob, json, os, sys
import numpy as np
from skimage.transform import rescale, resize

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from vessel.data import DATASETS, load, split, test_ids
from vessel.frangi import SIGMA_GRID, eigen_stack, vesselness
from vessel.metrics import KEYS, best_threshold, hist, hist_auc, image_metrics, norm_score
from vessel.parallel import pmap

W_REF = 3.0
VARIANTS = ("none", "oracle", "labelfree")
SOURCES = [n for n in DATASETS if not DATASETS[n].get("centreline")]
WIDTH_FROM = {"cornea_fau": "ccm"}
OUT = os.path.join(REPO, "results", "frangi_transfer")
os.makedirs(OUT, exist_ok=True)
CONFIGS = [(a, b, beta) for a in range(len(SIGMA_GRID)) for b in range(a + 2, len(SIGMA_GRID))
           for beta in (0.5, 1.0)]


def stats():
    return {n: json.load(open(os.path.join(REPO, "results", "stats", f"{n}.json"))) for n in DATASETS}


def scale(name, variant, st):
    if variant == "none":
        return 1.0
    w = st[WIDTH_FROM.get(name, name)]["width_train_px"]["area_over_length"]
    if variant == "oracle":
        return W_REF / w
    k = np.median([st[o]["width_train_px"]["area_over_length"] / st[o]["ridge_sigma_median"]
                   for o in SOURCES if o != name])
    return W_REF / (k * st[name]["ridge_sigma_median"])


def responses(d, s):
    """Vesselness for every config, computed at scale s and resized back to the original grid."""
    x, fov = d["canon"], d["fov"]
    xs = x if s == 1 else rescale(x, s, order=1, anti_aliasing=s < 1, preserve_range=True).astype(np.float32)
    eig = eigen_stack(xs)
    for cfg in CONFIGS:
        v = vesselness(eig, slice(cfg[0], cfg[1] + 1), beta=cfg[2])
        if s != 1:
            v = resize(v, x.shape, order=1, preserve_range=True)
        yield cfg, norm_score(v, fov)


def table_image(job):
    """Per-config AUC and (pos, neg) histograms of one image at scale s."""
    name, i, s = job
    d = load(name, i)
    h = [hist(sc, d["label"], d["fov"]) for _, sc in responses(d, s)]
    return np.array([hist_auc(p, n) for p, n in h]), np.stack([p for p, _ in h]), np.stack([n for _, n in h])


def test_image(job):
    name, i, s, cfg, thr = job
    d = load(name, i)
    x = d["canon"]
    xs = x if s == 1 else rescale(x, s, order=1, anti_aliasing=s < 1, preserve_range=True).astype(np.float32)
    v = vesselness(eigen_stack(xs), slice(cfg[0], cfg[1] + 1), beta=cfg[2])
    if s != 1:
        v = resize(v, x.shape, order=1, preserve_range=True)
    return dict(id=i, **image_metrics(norm_score(v, d["fov"]), d["label"], d["fov"], thr))


def table(name, variant):
    st = stats()
    s = scale(name, variant, st)
    sp = split(name)
    auc = np.zeros(len(CONFIGS))
    for a, _, _ in pmap(table_image, [(name, i, s) for i in sp["train"]]):
        auc += a
    auc /= len(sp["train"])
    pos = np.zeros((len(CONFIGS), 1000), np.int64)
    neg = np.zeros_like(pos)
    for _, p, n in pmap(table_image, [(name, i, s) for i in sp["val"]]):
        pos += p
        neg += n
    np.savez(os.path.join(OUT, f"table_{name}_{variant}.npz"), auc=auc, pos=pos, neg=neg, s=s)
    print(f"{name} {variant}: s = {s:.3f}, best train AUC {auc.max():.4f}", flush=True)


def evaluate():
    st = stats()
    keys = KEYS
    summary = {"w_ref": W_REF, "results": {}}
    for variant in VARIANTS:
        T = {n: np.load(os.path.join(OUT, f"table_{n}_{variant}.npz")) for n in DATASETS}
        for name in DATASETS:
            others = [o for o in SOURCES if o != name]
            k = int(np.argmax(np.mean([T[o]["auc"] for o in others], 0)))
            thr = float(np.median([best_threshold(T[o]["pos"][k], T[o]["neg"][k])[0] for o in others]))
            s = float(T[name]["s"])
            cfg = CONFIGS[k]
            rows = list(pmap(test_image, [(name, i, s, cfg, thr) for i in test_ids(name)]))
            with open(os.path.join(OUT, f"{name}_{variant}_test.csv"), "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["id"] + keys)
                w.writeheader()
                w.writerows(rows)
            summary["results"][f"{name}/{variant}"] = {
                "s": s, "sigma_range": [SIGMA_GRID[cfg[0]], SIGMA_GRID[cfg[1]]], "beta": cfg[2], "threshold": thr,
                "n_test": len(rows), "test_mean": {q: float(np.nanmean([r[q] for r in rows])) for q in keys}}
            m = summary["results"][f"{name}/{variant}"]["test_mean"]
            print(f"{name:12s} {variant:9s} s={s:6.3f} AUC {m['auc']:.4f} Dice {m['dice']:.4f}", flush=True)
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)


def wait_for(paths):
    """Queue order is not a dependency: wait until the inputs of this task exist."""
    import time
    while not all(os.path.exists(p) for p in paths):
        time.sleep(60)


if __name__ == "__main__":
    wait_for([os.path.join(REPO, "results", "stats", f"{n}.json") for n in DATASETS])
    if sys.argv[1] == "table":
        table(sys.argv[2], sys.argv[3])
    else:
        wait_for([os.path.join(OUT, f"table_{n}_{v}.npz") for n in DATASETS for v in VARIANTS])
        evaluate()
