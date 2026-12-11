"""Segmentation metrics within the FOV (plan section 5).

Scores are in [0, 1]. Thresholds are chosen on pooled validation pixels via histograms, so every pixel of every
image counts and nothing is sampled.
"""
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from sklearn.metrics import average_precision_score, roc_auc_score

BINS = 1000


def hist(score, label, fov):
    m = fov > 0
    s, y = np.clip(score[m], 0, 1), label[m] > 0
    b = np.minimum((s * BINS).astype(np.int64), BINS - 1)
    return np.bincount(b[y], minlength=BINS), np.bincount(b[~y], minlength=BINS)


def best_threshold(pos, neg):
    """Threshold maximising pooled Dice, from summed histograms (prediction = score >= t)."""
    tp = np.cumsum(pos[::-1])[::-1]
    fp = np.cumsum(neg[::-1])[::-1]
    dice = 2 * tp / np.maximum(2 * tp + fp + (pos.sum() - tp), 1)
    k = int(np.argmax(dice))
    return k / BINS, float(dice[k])


def cldice(pred, label):
    if pred.sum() == 0 or label.sum() == 0:
        return 0.0
    sp, sl = skeletonize(pred), skeletonize(label)
    tprec = (sp & label).sum() / max(sp.sum(), 1)
    tsens = (sl & pred).sum() / max(sl.sum(), 1)
    return float(2 * tprec * tsens / max(tprec + tsens, 1e-10))


def centreline(pred, label, tol=2.0):
    """Centreline precision / recall / F1 with a distance tolerance (px): a predicted skeleton pixel is correct if a
    label skeleton pixel lies within tol, and vice versa. The primary metric where labels are tracings only
    (cornea_fau)."""
    sp, sl = skeletonize(pred), skeletonize(label)
    if not sp.any() or not sl.any():
        return 0.0, 0.0, 0.0
    prec = float((ndi.distance_transform_edt(~sl)[sp] <= tol).mean())
    rec = float((ndi.distance_transform_edt(~sp)[sl] <= tol).mean())
    return prec, rec, 2 * prec * rec / max(prec + rec, 1e-10)


KEYS = ["auc", "ap", "dice", "cldice", "fpr_bg", "cl_prec", "cl_rec", "cl_f1"]

# vessel diameter bins (px of the original image) for width_recall: <= 2, 3-4, 5-6, >= 7
WIDTH_EDGES = (0, 2.5, 4.5, 6.5, np.inf)
WIDTH_NAMES = ["<=2", "3-4", "5-6", ">=7"]


def width_recall(pred, label, fov):
    """Recall of the label centreline by vessel diameter: whether thin vessels survive. Diameter at a skeleton pixel
    = 2 x (distance to the background) - 1 (a 1-px vessel has diameter 1). A skeleton pixel counts as found if the
    prediction covers it within 1 px. Returns per bin [label skeleton pixels, found]; sum over images before dividing."""
    lab = (label > 0) & (fov > 0)
    sl = skeletonize(lab)
    d = 2 * ndi.distance_transform_edt(lab)[sl] - 1
    hit = ndi.binary_dilation(pred & (fov > 0))[sl]
    return [[int(((d >= a) & (d < b)).sum()), int((hit & (d >= a) & (d < b)).sum())]
            for a, b in zip(WIDTH_EDGES[:-1], WIDTH_EDGES[1:])]


def image_metrics(score, label, fov, t):
    m = fov > 0
    s, y = score[m], label[m] > 0
    out = {"auc": float(roc_auc_score(y, s)) if 0 < y.sum() < y.size else float("nan"),
           "ap": float(average_precision_score(y, s)) if y.any() else float("nan")}
    pred = (score >= t) & m
    lab = (label > 0) & m
    tp = (pred & lab).sum()
    out["dice"] = float(2 * tp / max(pred.sum() + lab.sum(), 1))
    out["cldice"] = cldice(pred, lab)
    bg = m & ~ndi.binary_dilation(lab, iterations=3)  # background away from vessel borders
    out["fpr_bg"] = float((pred & bg).sum() / max(bg.sum(), 1))
    out["cl_prec"], out["cl_rec"], out["cl_f1"] = centreline(pred, lab)
    return out


def norm_score(v, fov):
    """Frangi responses have no fixed range: scale per image by the 99.9th percentile within the FOV."""
    m = fov > 0
    hi = np.percentile(v[m], 99.9) if m.any() else v.max()
    return np.clip(v / max(hi, 1e-12), 0, 1).astype(np.float32)


def hist_auc(pos, neg):
    """ROC-AUC from binned scores (ties within a bin count one half). Used for parameter tuning only; reported
    AUCs are exact (image_metrics)."""
    neg_below = np.concatenate([[0], np.cumsum(neg)[:-1]])
    return float(((neg_below + 0.5 * neg) * pos).sum() / max(pos.sum() * neg.sum(), 1))
