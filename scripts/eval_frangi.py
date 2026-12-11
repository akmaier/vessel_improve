#!/usr/bin/env python3
"""Classic Frangi filter, in-domain (plan 3.2): tune on the training split, threshold on validation, test.

Tuning: every contiguous sigma range of at least three scales from SIGMA_GRID (0.5 ... 16), beta in {0.5, 1.0},
c = half the maximum Hessian norm (Frangi's rule); criterion = mean per-image ROC-AUC over ALL training images.
Threshold: maximal pooled Dice over all validation pixels. Test: exact metrics on every test image.

Per image and configuration the score histograms (label / background) do not depend on the split, so they are
computed once for every image and every round (plan section 2: five folds, or the fixed split) is evaluated from them;
only the test images are filtered again, with the chosen configuration. The filter is deterministic, so a dataset with
a fixed test set has one round. Images are processed in parallel (vessel/parallel.pmap; same results as serial).
Writes results/frangi_indomain/<dataset>_r<k>.json and _r<k>_test.csv.
Usage: eval_frangi.py DATASET
"""
import csv, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vessel.data import FIXED, load, runs, split
from vessel.frangi import SIGMA_GRID, eigen_stack, vesselness
from vessel.metrics import KEYS, best_threshold, hist, hist_auc, image_metrics, norm_score
from vessel.parallel import pmap
from vessel.provenance import CODE_VERSION

name = sys.argv[1]
OUT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "frangi_indomain")
os.makedirs(OUT, exist_ok=True)
CONFIGS = [(a, b, beta) for a in range(len(SIGMA_GRID)) for b in range(a + 2, len(SIGMA_GRID))
           for beta in (0.5, 1.0)]


def score(eig, cfg, fov):
    a, b, beta = cfg
    return norm_score(vesselness(eig, slice(a, b + 1), beta=beta), fov)


def tune_image(job):
    """AUC of every configuration; the histograms too if the image is a validation image of some round."""
    i, is_val = job
    d = load(name, i)
    eig = eigen_stack(d["canon"])
    h = [hist(score(eig, cfg, d["fov"]), d["label"], d["fov"]) for cfg in CONFIGS]
    auc = np.array([hist_auc(p, n) for p, n in h])
    return auc, (np.stack([p for p, _ in h]), np.stack([n for _, n in h])) if is_val else None


def test_image(job):
    i, best, thr = job
    d = load(name, i)
    s = score(eigen_stack(d["canon"]), best, d["fov"])
    return dict(id=i, **image_metrics(s, d["label"], d["fov"], thr)), hist(s, d["label"], d["fov"])


t0 = time.time()
rounds = [0] if name in FIXED else runs(name)
sps = {r: split(name, r) for r in rounds}
ids = sorted({i for r in rounds for s in ("train", "val") for i in sps[r][s]})
# kept per image: the AUC of every configuration (for the training mean); the histograms only summed per round over
# that round's validation images (all that the threshold needs), so memory does not grow with the dataset
AUC = {}
VAL = {r: [0, 0] for r in rounds}
VAL_IDS = {r: set(sps[r]["val"]) for r in rounds}
jobs = [(i, any(i in VAL_IDS[r] for r in rounds)) for i in ids]
for (i, _), (auc, h) in zip(jobs, pmap(tune_image, jobs)):
    AUC[i] = auc
    for r in rounds:
        if i in VAL_IDS[r]:
            VAL[r][0] = VAL[r][0] + h[0]
            VAL[r][1] = VAL[r][1] + h[1]
print(f"{name}: histograms of {len(ids)} images x {len(CONFIGS)} configurations in {time.time() - t0:.0f}s", flush=True)

for r in rounds:
    sp = sps[r]
    auc = np.mean([AUC[i] for i in sp["train"]], 0)
    kbest = int(np.argmax(auc))
    best = CONFIGS[kbest]
    thr, val_dice = best_threshold(VAL[r][0][kbest], VAL[r][1][kbest])
    rows, pos, neg = [], 0, 0
    for row, (p, n) in pmap(test_image, [(i, best, thr) for i in sp["test"]]):
        rows.append(row)
        pos, neg = pos + p, neg + n
    _, test_dice_oracle = best_threshold(pos, neg)
    with open(os.path.join(OUT, f"{name}_r{r}_test.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id"] + KEYS)
        w.writeheader()
        w.writerows(rows)
    summary = {"code_version": CODE_VERSION, "dataset": name, "round": r, "split": sp["source"], "n_train": len(sp["train"]),
               "sigma_range": [SIGMA_GRID[best[0]], SIGMA_GRID[best[1]]], "beta": best[2],
               "c": "half max Hessian norm", "train_auc_binned": float(auc.max()), "threshold": thr,
               "val_dice_pooled": val_dice, "test_dice_pooled_oracle_threshold": test_dice_oracle,
               "n_test": len(rows), "test_mean": {k: float(np.nanmean([x[k] for x in rows])) for k in KEYS},
               "seconds": round(time.time() - t0)}
    json.dump(summary, open(os.path.join(OUT, f"{name}_r{r}.json"), "w"), indent=1)
    print(f"round {r}:", json.dumps(summary["test_mean"]), f"thr {thr:.3f}", flush=True)
