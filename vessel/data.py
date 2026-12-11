"""Common data layer: every labelled 2-D vessel dataset in one format.

Each dataset adapter yields (id, image, label, fov, raw_split). `build_cache` writes, per image,
<cache>/<dataset>/<id>.npz with
    img     float32 [0, 1], single channel, percentile 1-99 within the FOV
    canon   float32 [0, 1], polarity-canonical: vessels bright on dark (plan section 1)
    label   uint8 {0, 1}
    fov     uint8 {0, 1}
and <cache>/<dataset>/meta.json (polarity, channel, FOV source).

Splits (plan section 2, protocol of 2026-11-23): a dataset with a released test set keeps it (`FIXED`) and is run with
five seeds; every other dataset gets five folds, by subject where the release identifies subjects (`group`). In round
k of a cross-validated dataset fold k is the test set, fold k+1 (mod 5) the validation set, the rest the training set.
Datasets live read-only under /cluster/shared_dataset/vessels; the cache is never committed.
"""
import csv, glob, gzip, io, json, os, random
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

ROOT = "/cluster/shared_dataset/vessels"
CACHE = "/cluster/maier/vessel_cache"
SPLITS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "splits")

Image.MAX_IMAGE_PIXELS = None  # PRIME-FP20 is 4000 x 4000


def _load(path):
    if path.endswith(".gz"):
        with gzip.open(path, "rb") as f:
            return np.array(Image.open(io.BytesIO(f.read())))
    return np.array(Image.open(path))


def _gray(a, channel):
    """channel: 'green' for colour fundus, 'gray' otherwise (luminance if the file is colour)."""
    if a.ndim == 2:
        return a.astype(np.float32)
    a = a[..., :3].astype(np.float32)
    if channel == "green":
        return a[..., 1]
    return a @ np.array([0.299, 0.587, 0.114], np.float32)


def _binary(a):
    if a.ndim == 3:
        a = a[..., :3].max(-1)
    return (a > 0).astype(np.uint8)


def _fov_threshold(raw):
    """FOV where none is released: smoothed max channel above 10 % of its 99th percentile, holes filled,
    largest component kept."""
    m = raw[..., :3].max(-1) if raw.ndim == 3 else raw
    m = ndi.gaussian_filter(m.astype(np.float32), 2)
    f = m > 0.1 * np.percentile(m, 99)
    f = ndi.binary_fill_holes(ndi.binary_opening(f, iterations=2))
    lab, n = ndi.label(f)
    if n > 1:
        f = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
    return f.astype(np.uint8)


def fov_fill(x, fov, erode=3, mode=1, blend_out=0.0, near="nearest", noise=False, flat=0.0):
    """Replace the image outside the (eroded) FOV, so that the FOV border is not a step edge. A bright-inside /
    black-outside rim is the strongest ridge in a fundus image: Frangi-type filters put a false-positive ring along it,
    and a per-image contrast statistic (c = q99 of the Hessian norm) is dominated by it.
    mode 1: value of the nearest FOV pixel (radial streaks outside the FOV).
    mode 2: smooth extrapolation by push-pull normalised convolution (image x mask and mask averaged over a 2x pyramid
    down to a few pixels, then filled coarse-to-fine and smoothed), blended into the image over a few pixels at the
    rim, so the outside is continuous with the local mean at the rim and free of streaks.
    Mode 2 options (pixels of x's grid; defaults = plain mode 2):
    blend_out > 0: within blend_out px outside the FOV, a near-rim continuation (`near`: "nearest" FOV value or
      "mirror" image of the inside across the rim, which continues the texture) fades linearly into the smooth fill;
    noise: add noise with the local high-pass std of the inside background (high-pass clipped at 2 MAD, extrapolated)
      to the smooth fill (no texture edge);
    flat > 0: the smooth fill fades to a constant (median of the inside rim band) over flat px, so that the image
      border is flat (reflect padding of a slope is a ridge). Both fades are smoothsteps (no kink).
    erode: CHASE and HRF have a saturated bright ring 2-5 px wide inside the FOV mask; erode past it."""
    from scipy import ndimage as ndi
    if (fov > 0).all():  # whole-image FOV (OCTA, XCA, cornea): nothing to fill; erosion would eat the image border
        return x
    f = ndi.binary_erosion(fov > 0, iterations=erode) if erode else fov > 0
    if f.all() or not f.any():
        return x
    if mode == 1:
        _, (iy, ix) = ndi.distance_transform_edt(~f, return_indices=True)
        return x[iy, ix].astype(x.dtype)
    xd = np.asarray(x, np.float64)
    if not (blend_out or noise or flat):
        return _push_pull_fill(xd, f).astype(x.dtype)
    smooth = _push_pull_fill(xd, f, blend=0.0)  # inside f: x; outside: smooth fill
    dist, (iy, ix) = ndi.distance_transform_edt(~f, return_indices=True)
    out = ~f
    if flat:
        band = f & (ndi.distance_transform_edt(f) <= flat)
        w = 1 - _smoothstep(dist / flat)
        smooth = np.where(out, w * smooth + (1 - w) * np.median(xd[band]), smooth)
    if noise:
        hp = xd - ndi.gaussian_filter(xd, 2.0, mode="nearest")
        mad = 1.4826 * np.median(np.abs(hp[f]))
        hp = np.clip(hp, -2 * mad, 2 * mad)  # background texture, not vessel edges
        sd = np.sqrt(np.maximum(ndi.gaussian_filter(_push_pull_fill(hp ** 2, f, blend=0.0), 4.0, mode="nearest"), 0))
        n = np.random.default_rng(0).standard_normal(xd.shape)
        n -= ndi.gaussian_filter(n, 2.0, mode="nearest")
        smooth = np.where(out, smooth + sd * n / n.std(), smooth)
    if blend_out:
        if near == "mirror":
            my, mx = np.clip(2 * iy - np.arange(xd.shape[0])[:, None], 0, xd.shape[0] - 1), \
                     np.clip(2 * ix - np.arange(xd.shape[1])[None], 0, xd.shape[1] - 1)
            ok = f[my, mx]
            cont = np.where(ok, xd[my, mx], xd[iy, ix])
        else:
            cont = xd[iy, ix]
        w = 1 - _smoothstep(dist / blend_out)
        smooth = np.where(out, w * cont + (1 - w) * smooth, smooth)
    return smooth.astype(x.dtype)


def _smoothstep(t):
    t = np.clip(t, 0, 1)
    return t * t * (3 - 2 * t)


def _push_pull_fill(x, f, eps=1e-3, blend=3.0):
    """Push-pull (pyramid normalised convolution) extrapolation of x from the pixels where f is True."""
    from scipy import ndimage as ndi
    num, den = [x * f], [f.astype(np.float64)]
    while min(num[-1].shape) > 4:
        a, b = num[-1], den[-1]
        H, W = (a.shape[0] + 1) // 2 * 2, (a.shape[1] + 1) // 2 * 2
        a = np.pad(a, ((0, H - a.shape[0]), (0, W - a.shape[1])))
        b = np.pad(b, ((0, H - b.shape[0]), (0, W - b.shape[1])))
        num.append(a.reshape(H // 2, 2, W // 2, 2).sum((1, 3)))
        den.append(b.reshape(H // 2, 2, W // 2, 2).sum((1, 3)))
    val = num[-1] / np.maximum(den[-1], eps)
    val[den[-1] < eps] = (num[-1].sum() / max(den[-1].sum(), eps))
    for lvl in range(len(num) - 2, -1, -1):
        up = np.kron(val, np.ones((2, 2)))[:num[lvl].shape[0], :num[lvl].shape[1]]
        up = ndi.gaussian_filter(up, 1.0, mode="nearest")
        w = np.clip(den[lvl] / 4.0 ** lvl, 0, 1)  # fraction of valid pixels in the block
        own = num[lvl] / np.maximum(den[lvl], eps)
        val = w * own + (1 - w) * up
    fill = ndi.gaussian_filter(val, 2.0, mode="nearest")
    if blend <= 0:
        return np.where(f, x, fill)
    # blend: inside the eroded FOV the image, outside the fill, with a soft transition of ~blend px at the rim
    alpha = np.clip(ndi.distance_transform_edt(f) / blend, 0, 1)
    return alpha * x + (1 - alpha) * fill


def _normalise(g, fov):
    v = g[fov > 0] if fov.any() else g.ravel()
    lo, hi = np.percentile(v, [1, 99])
    return np.clip((g - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


# ---------------------------------------------------------------- adapters
# Each: yields (id, raw_image_array, label_array, fov_array_or_None, raw_split_or_None)

def _octa500(fov_mm):
    base = f"{ROOT}/OCTA-500"
    sub = {"6": "OCTA_6mm", "3": "OCTA_3mm"}[fov_mm]
    frnet = f"{ROOT}/ROSSA/OCTA-FRNet/dataset/OCTA500_{fov_mm}M"
    split = {os.path.splitext(f)[0]: s for s in ("train", "val", "test")
             for f in os.listdir(f"{frnet}/{s}/image")}
    for sid in sorted(split):
        yield (sid, _load(f"{base}/{sub}/Projection Maps/OCTA(ILM_OPL)/{sid}.bmp"),
               _load(f"{base}/Label/GT_LargeVessel/{sid}.bmp"), None, split[sid])


def _rossa():
    base = f"{ROOT}/ROSSA/OCTA-FRNet/dataset/ROSSA"
    for folder, s in (("train_manual", "train"), ("val", "val"), ("test", "test")):
        for f in sorted(os.listdir(f"{base}/{folder}/image")):
            yield (os.path.splitext(f)[0], _load(f"{base}/{folder}/image/{f}"),
                   _load(f"{base}/{folder}/label/{f}"), None, s)


def _giarratano():
    base = f"{ROOT}/Giarratano_OCTA/data"
    for f in sorted(os.listdir(f"{base}/original_images"), key=lambda x: int(x.split(".")[0])):
        i = f.split(".")[0]
        yield i, _load(f"{base}/original_images/{f}"), _load(f"{base}/segmented_images/{i}.png"), None, None


def _arcade():
    from pycocotools import mask as cmask
    base = f"{ROOT}/ARCADE/data/arcade/syntax"
    for s in ("train", "val", "test"):
        d = json.load(open(f"{base}/{s}/annotations/{s}.json"))
        anns = {}
        for a in d["annotations"]:
            anns.setdefault(a["image_id"], []).append(a)
        for im in sorted(d["images"], key=lambda x: x["id"]):
            h, w = im["height"], im["width"]
            lab = np.zeros((h, w), np.uint8)
            for a in anns.get(im["id"], []):
                rles = cmask.frPyObjects(a["segmentation"], h, w)
                lab |= cmask.decode(cmask.merge(rles)).astype(np.uint8)
            yield (f"{s}_{os.path.splitext(im['file_name'])[0]}", _load(f"{base}/{s}/images/{im['file_name']}"),
                   lab, None, s)


def _dca1():
    base = f"{ROOT}/DCA1/data/Database_134_Angiograms"
    for i in sorted((f[:-4] for f in os.listdir(base) if f.endswith(".pgm") and "_gt" not in f), key=int):
        yield i, _load(f"{base}/{i}.pgm"), _load(f"{base}/{i}_gt.pgm"), None, None


def _ccm():
    base = f"{ROOT}/CCM-Seg/data/Dataset"
    for f in sorted(os.listdir(f"{base}/images")):
        yield os.path.splitext(f)[0], _load(f"{base}/images/{f}"), _load(f"{base}/annotations/{f}"), None, None


def _drive():
    base = f"{ROOT}/DRIVE/training"
    for f in sorted(os.listdir(f"{base}/images")):
        i = f.split("_")[0]
        yield (i, _load(f"{base}/images/{f}"), _load(f"{base}/1st_manual/{i}_manual1.gif"),
               _load(f"{base}/mask/{i}_training_mask.gif"), None)


def _hrf():
    base = f"{ROOT}/HRF/data"
    for f in sorted(os.listdir(f"{base}/images")):
        i = os.path.splitext(f)[0]
        yield i, _load(f"{base}/images/{f}"), _load(f"{base}/manual1/{i}.tif"), _load(f"{base}/mask/{i}_mask.tif"), None


def _chase():
    base = f"{ROOT}/CHASE_DB1"
    for f in sorted(glob.glob(f"{base}/Image_*.jpg")):
        i = os.path.basename(f)[6:-4]
        yield i, _load(f), _load(f"{base}/Image_{i}_1stHO.png"), None, None


def _stare():
    base = f"{ROOT}/STARE/data"
    for f in sorted(glob.glob(f"{base}/im[0-9][0-9][0-9][0-9].ppm.gz")):
        i = os.path.basename(f)[:6]
        yield i, _load(f), _load(f"{base}/{i}.ah.ppm.gz"), None, None


def _prime():
    base = f"{ROOT}/PRIME-FP20/PRIME-FP20"
    for k in range(1, 16):
        n = f"{k:02d}"
        yield (n, _load(f"{base}/Images_FP_PRIME-FP20/ImgFP{n}_PRIME-FP20.tif"),
               _load(f"{base}/Labels_FP_PRIME-FP20/LabelFP{n}_PRIME-FP20.png"),
               _load(f"{base}/Masks_FP_PRIME-FP20/MaskFP{n}_PRIME-FP20.png"), None)


def _recovery():
    base = f"{ROOT}/RECOVERY-FA19/RECOVERY-FA19"
    for k in range(1, 9):
        n = f"{k:02d}"
        yield (n, _load(f"{base}/Images_RECOVERY-FA19/Img{n}_RECOVERY-FA19.tif"),
               _load(f"{base}/Labels_RECOVERY-FA19/Label{n}_RECOVERY-FA19.png"), None, None)


def _rose1():
    """ROSE-1: 39 subjects x 3 plexus (SVC, DVC, SVC+DVC). Train and test number their subjects separately, so a
    subject is (split, number) and all its plexus images stay in one split."""
    base = f"{ROOT}/ROSE/ROSE/ROSE-1"
    for plexus in ("SVC", "DVC", "SVC_DVC"):
        for s in ("train", "test"):
            for f in sorted(os.listdir(f"{base}/{plexus}/{s}/img")):
                n = os.path.splitext(f)[0]
                yield (f"{s}_{n}_{plexus}", _load(f"{base}/{plexus}/{s}/img/{f}"),
                       _load(f"{base}/{plexus}/{s}/gt/{n}.tif"), None, s)


def _rose2():
    base = f"{ROOT}/ROSE/ROSE/ROSE-2"
    for s in ("train", "test"):
        for f in sorted(os.listdir(f"{base}/{s}/original")):
            yield (f"{s}_{os.path.splitext(f)[0].replace(' ', '_')}", _load(f"{base}/{s}/original/{f}"),
                   _load(f"{base}/{s}/gt/{f}"), None, s)


def _cornea_fau():
    """In-house corneal confocal images of patients (Institute of Functional and Clinical Anatomy, FAU). Patient data:
    not public, so the loader is not part of the public repository. Labels are sub-basal nerve tracings; the primary
    metric is centreline F1."""
    raise NotImplementedError("cornea_fau: in-house patient data, not publicly available")


def _imagecas():
    """Simulated coronary angiograms (Daniel Mosig, FAU): DRRs of the ImageCAS CT volumes, generated with a modified
    DeepDRR, 16 views per CT case (10 of the left, 6 of the right coronary tree), 512 x 512, display-inverted (vessels
    dark). The mask is the projected CT artery segmentation of the tree shown. Kept in Daniel's folder, outside ROOT.
    metadata.csv lists 14 images twice; each image is used once. Subject = CT case."""
    base = "/cluster/shared_dataset/ImageCAS/CA_Segmentation_dataset_v1"
    seen = set()
    with open(f"{base}/metadata.csv") as f:
        rows = list(csv.DictReader(f))
    for r in sorted(rows, key=lambda r: (int(r["case_id"]), r["drr_path"])):
        if r["drr_path"] in seen:
            continue
        seen.add(r["drr_path"])
        i = os.path.basename(r["drr_path"])[:-4].replace("_drr_", "_")
        yield i, _load(r["drr_path"]), _load(r["mask_path"]), None, None


def _ravir():
    base = f"{ROOT}/RAVIR/data/RAVIR Dataset/train"
    for f in sorted(os.listdir(f"{base}/training_images")):
        yield os.path.splitext(f)[0], _load(f"{base}/training_images/{f}"), _load(f"{base}/training_masks/{f}"), None, None


# polarity: True = vessels bright on dark in the raw image (set from the modality's physics, checked in stats).
# fov: "released" = mask shipped with the data, "threshold" = _fov_threshold, "full" = whole image.
DATASETS = {
    "octa500_6m":  dict(fn=lambda: _octa500("6"), modality="octa", bright=True,  channel="gray",  fov="full"),
    "octa500_3m":  dict(fn=lambda: _octa500("3"), modality="octa", bright=True,  channel="gray",  fov="full"),
    "rossa":       dict(fn=_rossa,       modality="octa",   bright=True,  channel="gray",  fov="full"),
    "giarratano":  dict(fn=_giarratano,  modality="octa",   bright=True,  channel="gray",  fov="full"),
    "arcade":      dict(fn=_arcade,      modality="xca",    bright=False, channel="gray",  fov="full"),
    "dca1":        dict(fn=_dca1,        modality="xca",    bright=False, channel="gray",  fov="full"),
    "ccm":         dict(fn=_ccm,         modality="ccm",    bright=True,  channel="gray",  fov="full"),
    "drive":       dict(fn=_drive,       modality="fundus", bright=False, channel="green", fov="released"),
    "hrf":         dict(fn=_hrf,         modality="fundus", bright=False, channel="green", fov="released"),
    "chase":       dict(fn=_chase,       modality="fundus", bright=False, channel="green", fov="threshold"),
    "stare":       dict(fn=_stare,       modality="fundus", bright=False, channel="green", fov="threshold"),
    "prime_fp":    dict(fn=_prime,       modality="uwf_fundus", bright=False, channel="green", fov="released"),
    "recovery_fa": dict(fn=_recovery,    modality="uwf_fa", bright=True,  channel="gray",  fov="threshold"),
    "ravir":       dict(fn=_ravir,       modality="ir_slo", bright=False, channel="gray",  fov="full"),
    "rose1":       dict(fn=_rose1,       modality="octa",   bright=True,  channel="gray",  fov="full",
                        group=lambda i: i.rsplit("_", 1)[0] if not i.endswith("SVC_DVC") else i[:-8], val_groups=6),
    "rose2":       dict(fn=_rose2,       modality="octa",   bright=True,  channel="gray",  fov="full", val_groups=18),
    "cornea_fau":  dict(fn=_cornea_fau,  modality="ccm",    bright=True,  channel="gray",  fov="full",
                        group=lambda i: i.split("_")[1], centreline=True),
    "imagecas":    dict(fn=_imagecas,    modality="xca_sim", bright=False, channel="gray", fov="full",
                        group=lambda i: i.split("_")[0]),
}
# subject of an image, where the release identifies it (images of one subject never straddle train and test)
DATASETS["chase"]["group"] = lambda i: i[:2]          # 01L / 01R: one child
DATASETS["ccm"]["group"] = lambda i: i[:3]            # CCM-Seg file SSSII: set + subject, then image (data.xlsx)
# released test set -> five seeds; all others -> five-fold cross-validation
FIXED = ("octa500_6m", "octa500_3m", "rossa", "arcade", "rose1", "rose2")
RUNS = 5


def _group(name, i):
    return DATASETS[name].get("group", lambda x: x)(i)


def folds(name, ids, k=RUNS, seed=0):
    """k folds of near-equal image count; whole subjects per fold (largest subjects placed first)."""
    groups = {}
    for i in sorted(ids):
        groups.setdefault(_group(name, i), []).append(i)
    keys = sorted(groups)
    random.Random(seed).shuffle(keys)
    keys.sort(key=lambda g: -len(groups[g]))  # stable: shuffled order within equal sizes
    out = [[] for _ in range(k)]
    for g in keys:
        min(out, key=len).extend(groups[g])
    return [sorted(f) for f in out]


def make_split(name, ids, raw_split, seed=0):
    """Split file content: released train/val/test (validation carved from train by subject if none is released),
    or five folds."""
    if name in FIXED:
        sp = {s: sorted(i for i in ids if raw_split.get(i) == s) for s in ("train", "val", "test")}
        if not sp["val"]:
            groups = sorted({_group(name, i) for i in sp["train"]})
            random.Random(seed).shuffle(groups)
            val = set(groups[:DATASETS[name]["val_groups"]])
            sp["val"] = sorted(i for i in sp["train"] if _group(name, i) in val)
            sp["train"] = sorted(i for i in sp["train"] if _group(name, i) not in val)
            return dict(sp, source=f"released train/test; validation = {len(val)} training subjects, seed {seed}")
        return dict(sp, source="released")
    return {"folds": folds(name, ids, seed=seed), "source": f"five folds, seed {seed}, by subject where known"}


def seeded_split(ids, seed=0, frac=(0.6, 0.2, 0.2)):
    """The single split of the first step-1 run (superseded 2026-11-23, kept for reading old results)."""
    ids = sorted(ids)
    random.Random(seed).shuffle(ids)
    n = len(ids)
    n_te = max(1, round(frac[2] * n))
    n_va = max(1, round(frac[1] * n))
    return {"train": sorted(ids[: n - n_te - n_va]), "val": sorted(ids[n - n_te - n_va: n - n_te]),
            "test": sorted(ids[n - n_te:])}


def build_cache(name, cache=CACHE):
    spec = DATASETS[name]
    out = os.path.join(cache, name)
    os.makedirs(out, exist_ok=True)
    raw_split, ids = {}, []
    for i, raw, lab, fov, s in spec["fn"]():
        g = _gray(raw, spec["channel"])
        label = _binary(lab)
        if spec["fov"] == "released":
            f = _binary(fov)
        elif spec["fov"] == "threshold":
            f = _fov_threshold(raw)
        else:
            f = np.ones_like(label)
        if label.shape != g.shape or f.shape != g.shape:
            raise ValueError(f"{name}/{i}: shapes image {g.shape} label {label.shape} fov {f.shape}")
        img = _normalise(g, f)
        canon = img if spec["bright"] else (1 - img) * f
        np.savez_compressed(os.path.join(out, f"{i}.npz"), img=img, canon=canon.astype(np.float32),
                            label=label, fov=f)
        ids.append(i)
        if s:
            raw_split[i] = s
    json.dump(raw_split, open(os.path.join(out, "raw_split.json"), "w"), indent=1)
    sp = write_split(name, ids, raw_split)
    meta = {k: v for k, v in spec.items() if k not in ("fn", "group")}
    meta.update(n=len(ids), split_source=sp["source"])
    json.dump(meta, open(os.path.join(out, "meta.json"), "w"), indent=1)
    return meta


def write_split(name, ids=None, raw_split=None, cache=CACHE):
    """(Re)write splits/<name>.json from the cached ids (no image is re-read)."""
    if ids is None:
        ids = sorted(f[:-4] for f in os.listdir(os.path.join(cache, name)) if f.endswith(".npz"))
    if raw_split is None:
        p = os.path.join(cache, name, "raw_split.json")
        raw_split = json.load(open(p)) if os.path.exists(p) else {}
        if not raw_split and name in FIXED:  # caches built before raw_split.json: the old split file is the release
            old = json.load(open(os.path.join(SPLITS, f"{name}.json")))
            raw_split = {i: s for s in ("train", "val", "test") for i in old[s]}
    sp = make_split(name, ids, raw_split)
    os.makedirs(SPLITS, exist_ok=True)
    json.dump(sp, open(os.path.join(SPLITS, f"{name}.json"), "w"), indent=1)
    return sp


def split(name, run=0):
    """train/val/test of round `run`: the released split for FIXED datasets (run = seed only), else fold run."""
    sp = json.load(open(os.path.join(SPLITS, f"{name}.json")))
    if "folds" not in sp:
        return sp
    f = sp["folds"]
    k = run % len(f)
    return {"train": sorted(i for j, x in enumerate(f) if j not in (k, (k + 1) % len(f)) for i in x),
            "val": f[(k + 1) % len(f)], "test": f[k], "source": sp["source"]}


def runs(name):
    """Round indices of a dataset: five seeds on its fixed split, or its five folds."""
    return list(range(RUNS))


def test_ids(name):
    """Every image that is a test image in some round (all images for a cross-validated dataset)."""
    return sorted({i for r in runs(name) for i in split(name, r)["test"]})


def load(name, i, cache=CACHE):
    d = np.load(os.path.join(cache, name, f"{i}.npz"))
    return {k: d[k] for k in d.files}
