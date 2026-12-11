#!/usr/bin/env python3
"""nnU-Net v2 baseline: data export, splits and evaluation (runs in the vessel env; nnU-Net itself runs in
/cluster/maier/envs/nnunet, driven by scripts/nnunet/run.sh).

Input: the polarity-canonical image d["canon"] (vessel.data.load, single channel, [0, 1], float32 TIFF), label > 0.
In-domain (MODE indomain, TARGET a dataset): one nnU-Net dataset per dataset, cases = every image that is a training
or validation image in some round, at the original resolution (as train_unet.py). Leave one modality out (MODE lomo,
TARGET a modality): one nnU-Net dataset per held-out modality, cases = the training and validation images (over all
rounds) of every dataset that train_step2.py lomo trains on (other modalities, no tracing-only dataset), each
resampled by its oracle scale factor with exactly the code of train_step2.py (vessel.fu_recipe.prepared, Fu's default
configuration = the U-Net recipe). splits_final.json holds one fold per round: train = our train ids, val = our val
ids. Test images are never in an nnU-Net dataset.

Evaluation mirrors train_unet.py / train_step2.py: probabilities (nnU-Net --save_probabilities, foreground channel)
on the original image grid (lomo: resized back with order 1 as train_step2.py back()), metrics inside the FOV
(vessel.metrics), threshold = optimal pooled-Dice threshold on the round's validation images (in-domain) or the
median over training datasets of their optimal thresholds (lomo); held-out datasets evaluated at the label-free scale
(tag lomo_nnunet) and the oracle scale (lomo_nnunet_oracle_s).

Subcommands (paths from run.sh):
  info MODE TARGET                      shell variables ID, DS, CORNEA / CORNEA_TEST (patient data in training / test)
  raw MODE TARGET RAW                   write RAW/<DS>/{imagesTr,labelsTr,dataset.json,cases.json}
  splits MODE TARGET RAW PRE            write PRE/<DS>/splits_final.json (5 folds = rounds 0-4)
  predin MODE TARGET ROUND RAW DIR      images to predict (validation of the round, test of the round) + DIR/index.json
  evaluate MODE TARGET ROUND DIR OUT FOLD_DIR    metrics, results JSON / _test.csv (DIR: probabilities + index.json)
  done MODE TARGET OUT                  exit 0 if every round has its results
  maps indomain TARGET ROUND DIR MAPS   test score maps as train_hybrid.py --save-maps (score, label, fov, thr = the
                                        results JSON's threshold) for scripts/junction_analysis.py; public data only
"""
import csv, glob, json, os, re, sys, time
import numpy as np
import tifffile
from skimage.transform import resize

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from vessel import fu_recipe as fu
from vessel.data import DATASETS, load, split
from vessel.metrics import KEYS, best_threshold, hist, image_metrics

ROUNDS = range(5)
W_REF = 3.0
WIDTH_FROM = {"cornea_fau": "ccm"}  # as train_step2.py
MODALITIES = sorted({v["modality"] for v in DATASETS.values()})
SMOKE = os.environ.get("NNUNET_SMOKE") == "1"
TAG = os.environ.get("NNUNET_TAG", "nnunet")  # nnunet_frangires: our model inside nnU-Net (ext/nnUNetTrainer_FrangiRes.py)


def dataset_id(mode, target):
    if SMOKE:
        return 899
    if mode == "indomain":
        return 801 + sorted(DATASETS).index(target)
    return 851 + MODALITIES.index(target)


def ds_name(mode, target):
    return f"Dataset{dataset_id(mode, target):03d}_{'smoke_' if SMOKE else ''}{mode}_{target}"


def stats(n):
    return json.load(open(os.path.join(REPO, "results", "stats", f"{n}.json")))


def oracle_s(n):
    return W_REF / stats(WIDTH_FROM.get(n, n))["width_train_px"]["area_over_length"]


def labelfree_s(n, sources):
    k = np.median([stats(o)["width_train_px"]["area_over_length"] / stats(o)["ridge_sigma_median"] for o in sources])
    return W_REF / (k * stats(n)["ridge_sigma_median"])


def sources_of(modality):
    return sorted(n for n in DATASETS if DATASETS[n]["modality"] != modality and not DATASETS[n].get("centreline"))


def heldout_of(modality):
    return sorted(n for n in DATASETS if DATASETS[n]["modality"] == modality)


def train_sets(mode, target):
    """(dataset, scale factor) pairs whose train/val images form the nnU-Net dataset."""
    if mode == "indomain":
        return [(target, 1.0)]
    return [(n, oracle_s(n)) for n in sources_of(target)]


def cornea_train(mode, target):
    """Patient data among the training cases (never in lomo: tracing-only datasets are no training sets)."""
    return (mode == "indomain" and target == "cornea_fau") or (mode == "lomo" and "cornea_fau" in sources_of(target))


def cornea_test(mode, target):
    return cornea_train(mode, target) or (mode == "lomo" and "cornea_fau" in heldout_of(target))


def on_grid(n, i, s):
    """Image, label and original label / FOV of image i of dataset n at scale s (train_step2.py prepared(), U-Net
    recipe, no padding); s = 1: the cached image itself (train_unet.py)."""
    d = load(n, i)
    if s == 1.0:
        return d["canon"].astype(np.float32), (d["label"] > 0).astype(np.uint8), d
    out = fu.prepared(fu.DEFAULT, d, s, 0, keep_orig=False, weights=False)
    return out["x"].astype(np.float32), out["y"].astype(np.uint8), d


def case_ids(n):
    """Stable anonymous case names: index in the sorted list of every id of dataset n over all rounds."""
    ids = sorted({i for r in ROUNDS for k in ("train", "val", "test") for i in split(n, r)[k]})
    return {i: f"{n}_{k:05d}" for k, i in enumerate(ids)}


def write_case(dirs, case, x, y=None):
    tifffile.imwrite(os.path.join(dirs[0], f"{case}_0000.tif"), x)
    if y is not None:
        tifffile.imwrite(os.path.join(dirs[1], f"{case}.tif"), y)


def cmd_info(mode, target):
    print(f"ID={dataset_id(mode, target)} DS={ds_name(mode, target)} CORNEA={int(cornea_train(mode, target))} "
          f"CORNEA_TEST={int(cornea_test(mode, target))}")


def cmd_raw(mode, target, raw):
    root = os.path.join(raw, ds_name(mode, target))
    dirs = [os.path.join(root, "imagesTr"), os.path.join(root, "labelsTr")]
    for d in dirs:
        os.makedirs(d, exist_ok=True)
    cases = {}
    for n, s in train_sets(mode, target):
        cid = case_ids(n)
        ids = sorted({i for r in ROUNDS for k in ("train", "val") for i in split(n, r)[k]})
        for i in ids:
            x, y, _ = on_grid(n, i, s)
            write_case(dirs, cid[i], x, y)
            cases[cid[i]] = [n, i]
        print(n, "scale", round(s, 4), len(ids), "cases", flush=True)
    json.dump({"channel_names": {"0": "canon"}, "labels": {"background": 0, "vessel": 1},
               "numTraining": len(cases), "file_ending": ".tif",
               "description": "vessel_improve: polarity-canonical single-channel image, our splits"},
              open(os.path.join(root, "dataset.json"), "w"), indent=1)
    json.dump(cases, open(os.path.join(root, "cases.json"), "w"))


def cmd_splits(mode, target, raw, pre):
    folds = []
    for r in ROUNDS:
        f = {"train": [], "val": []}
        for n, _ in train_sets(mode, target):
            cid, sp = case_ids(n), split(n, r)
            for k in f:
                f[k] += [cid[i] for i in sp[k]]
        folds.append(f)
    json.dump(folds, open(os.path.join(pre, ds_name(mode, target), "splits_final.json"), "w"), indent=1)
    print("splits", [(len(f["train"]), len(f["val"])) for f in folds])


def cmd_predin(mode, target, rnd, raw, out):
    """Validation images of the round (on the training grid) and test images (lomo: at both scales)."""
    os.makedirs(out, exist_ok=True)
    index = {"val": {}, "test": {}}
    for n, s in train_sets(mode, target):
        cid = case_ids(n)
        for i in split(n, rnd)["val"]:
            x, _, _ = on_grid(n, i, s)
            c = f"v_{cid[i]}"
            write_case([out], c, x)
            index["val"].setdefault(n, []).append([i, c, s])
    tests = [(target, "indomain", 1.0)] if mode == "indomain" else \
        [(n, sc, f(n)) for n in heldout_of(target)
         for sc, f in (("labelfree", lambda n: labelfree_s(n, sources_of(target))), ("oracle", oracle_s))]
    for n, sc, s in tests:
        cid = case_ids(n)
        for i in split(n, rnd)["test"]:
            x, _, _ = on_grid(n, i, s)
            c = f"t{sc[0]}_{cid[i]}"
            write_case([out], c, x)
            index["test"].setdefault(f"{n}|{sc}", []).append([i, c, s])
    json.dump(index, open(os.path.join(out, "index.json"), "w"))
    print("predict", sum(len(v) for v in index["val"].values()), "validation and",
          sum(len(v) for v in index["test"].values()), "test images", flush=True)


def prob(pdir, case, shape):
    """Foreground probability of a case on the original image grid."""
    p = np.load(os.path.join(pdir, f"{case}.npz"))["probabilities"]
    p = np.squeeze(p[1]).astype(np.float32)
    if p.shape != shape:
        p = resize(p, shape, order=1, preserve_range=True).astype(np.float32)
    return p


def train_log_summary(fold_dir):
    """Epochs and epoch times from nnU-Net's training logs (one per (re)start)."""
    times, epochs = [], []
    for f in sorted(glob.glob(os.path.join(fold_dir, "training_log_*.txt"))):
        t = open(f).read()
        times += [float(v) for v in re.findall(r"Epoch time: ([\d.]+) s", t)]
        epochs += [int(v) for v in re.findall(r"Epoch (\d+)\s*$", t, re.M)]
    return {"epochs_logged": len(times), "last_epoch": max(epochs) if epochs else None,
            "epoch_seconds_median": float(np.median(times)) if times else None,
            "train_seconds_logged": round(float(np.sum(times))) if times else None}


def cmd_evaluate(mode, target, rnd, pdir, out_root, fold_dir):
    from vessel.provenance import CODE_VERSION
    import torch
    index = json.load(open(os.path.join(pdir, "index.json")))
    t0 = time.time()
    th, vd = {}, {}
    for n, items in index["val"].items():
        pos = neg = 0
        for i, c, _ in items:
            d = load(n, i)
            a, b = hist(prob(pdir, c, d["label"].shape), d["label"], d["fov"])
            pos, neg = pos + a, neg + b
        th[n], vd[n] = best_threshold(pos, neg)
    thr = th[target] if mode == "indomain" else float(np.median(list(th.values())))
    common = {"code_version": CODE_VERSION, "model": TAG, "nnunet_version": os.environ.get("NNUNET_VERSION"),
              "plans": os.environ.get("NNUNET_PLANS"), "trainer": os.environ.get("NNUNET_TRAINER"),
              "configuration": "2d", "nnunet_dataset": ds_name(mode, target), "nnunet_fold": rnd,
              "input": "canon (single channel, polarity-canonical, [0, 1])", "round": rnd,
              "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
              "gpu_mem_used_peak_mib_whole_gpu": int(os.environ["GPU_MEM_PEAK"]) if os.environ.get("GPU_MEM_PEAK") else None,
              "seconds": int(os.environ.get("RUN_SECONDS", 0)) or None, **train_log_summary(fold_dir)}
    if mode == "lomo":
        common.update(mode="lomo", sources=sources_of(target), val_threshold_per_dataset=th,
                      val_dice_per_dataset=vd, val_dice_pooled=float(np.mean(list(vd.values()))))
    for key, items in index["test"].items():
        n, sc = key.split("|")
        rows, pos, neg = [], 0, 0
        for i, c, s in items:
            d = load(n, i)
            p = prob(pdir, c, d["label"].shape)
            rows.append(dict(id=i, **image_metrics(p, d["label"], d["fov"], thr)))
            a, b = hist(p, d["label"], d["fov"])
            pos, neg = pos + a, neg + b
        if mode == "indomain":
            od = os.path.join(out_root, TAG + "_indomain" + ("_smoke" if SMOKE else ""))
            summary = dict(common, dataset=n, split=split(n, rnd)["source"], threshold=thr, val_dice_pooled=vd[n],
                           test_dice_pooled_oracle_threshold=best_threshold(pos, neg)[1], n_test=len(rows))
        else:
            tag = "lomo_nnunet" + ("_oracle_s" if sc == "oracle" else "")
            od = os.path.join(out_root, "step2", tag)
            summary = dict(common, scale="label-free" if sc == "labelfree" else "oracle", dataset=n, tag=tag,
                           scale_factor=items[0][2], threshold=thr, n_test=len(rows))
        summary["test_mean"] = {k: float(np.nanmean([r[k] for r in rows])) for k in KEYS}
        os.makedirs(od, exist_ok=True)
        with open(f"{od}/{n}_r{rnd}_test.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id"] + KEYS)
            w.writeheader()
            w.writerows(rows)
        json.dump(summary, open(f"{od}/{n}_r{rnd}.json", "w"), indent=1)
        print(n, sc, json.dumps(summary["test_mean"]), f"thr {thr:.3f}", flush=True)
    if mode == "lomo":
        json.dump(dict(common, heldout=heldout_of(target), threshold=thr),
                  open(os.path.join(out_root, "step2", "lomo_nnunet", f"_fold_{target}_r{rnd}.json"), "w"), indent=1)
    print(f"evaluation {time.time() - t0:.0f}s", flush=True)


def cmd_tpredin(src, rnd, out):
    """One-to-one transfer: the round's test images of every other dataset, resampled by the label-free factor
    ridge_sigma(source) / ridge_sigma(target) to the source's native grid (the in-domain nnU-Net's input grid)."""
    os.makedirs(out, exist_ok=True)
    index = {"test": {}}
    for n in sorted(DATASETS):
        if n == src:
            continue
        f = stats(src)["ridge_sigma_median"] / stats(n)["ridge_sigma_median"]
        cid = case_ids(n)
        for i in split(n, rnd)["test"]:
            x, _, _ = on_grid(n, i, f)
            c = f"t_{cid[i]}"
            write_case([out], c, x)
            index["test"].setdefault(n, []).append([i, c, f])
    json.dump(index, open(os.path.join(out, "index.json"), "w"))
    print("predict", sum(len(v) for v in index["test"].values()), "test images", flush=True)


def cmd_tevaluate(src, rnd, pdir, out_root):
    """Metrics of the transfer: the source's in-domain validation threshold, original target grid."""
    from vessel.provenance import CODE_VERSION
    index = json.load(open(os.path.join(pdir, "index.json")))
    thr = json.load(open(os.path.join(out_root, TAG + "_indomain", f"{src}_r{rnd}.json")))["threshold"]
    od = os.path.join(out_root, "transfer", TAG)
    os.makedirs(od, exist_ok=True)
    for n, items in index["test"].items():
        rows = []
        for i, c, f in items:
            d = load(n, i)
            rows.append(dict(id=i, **image_metrics(prob(pdir, c, d["label"].shape), d["label"], d["fov"], thr)))
        with open(f"{od}/{n}_from_{src}_r{rnd}_test.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["id"] + KEYS)
            w.writeheader()
            w.writerows(rows)
        res = {"code_version": CODE_VERSION, "source": src, "dataset": n, "round": rnd, "tag": TAG,
               "nnunet_dataset": ds_name("indomain", src), "threshold": thr, "scale_factor": items[0][2],
               "scale": "label-free (ridge scale of source / target)", "n_test": len(rows),
               "test_mean": {k: float(np.nanmean([r[k] for r in rows])) for k in KEYS}}
        json.dump(res, open(f"{od}/{n}_from_{src}_r{rnd}.json", "w"), indent=1)
        print(src, "->", n, json.dumps(res["test_mean"]), flush=True)


RESTRICTED = {"cornea_fau", "drive", "stare", "dca1", "ravir", "rose1", "rose2"}  # as scripts/figure_preproc.py


def cmd_maps(mode, target, rnd, pdir, mapdir):
    """Test score maps of a round (never for restricted or patient data): in-domain, or the held-out public datasets
    of a leave-one-modality-out fold at the label-free scale (resized back as in cmd_evaluate)."""
    index = json.load(open(os.path.join(pdir, "index.json")))
    os.makedirs(mapdir, exist_ok=True)
    if mode == "indomain":
        assert target not in RESTRICTED, "maps only for public datasets"
        thr = json.load(open(os.path.join(REPO, "results", "nnunet_indomain", f"{target}_r{rnd}.json")))["threshold"]
        todo = [(target, e) for e in index["test"][f"{target}|indomain"]]
    else:
        thr = json.load(open(os.path.join(REPO, "results", "step2", "lomo_nnunet", f"_fold_{target}_r{rnd}.json")))["threshold"]
        todo = [(n, e) for n in heldout_of(target) if n not in RESTRICTED and not DATASETS[n].get("centreline")
                and n != "cornea_fau" for e in index["test"].get(f"{n}|labelfree", [])]
    for n, (i, c, _) in todo:
        d = load(n, i)
        np.savez_compressed(os.path.join(mapdir, f"{n}_r{rnd}_{i}.npz"), score=prob(pdir, c, d["label"].shape),
                            label=d["label"], fov=d["fov"], thr=thr)


def cmd_done(mode, target, out_root):
    """Exit 0 if every round of this nnU-Net dataset has its results (used to delete patient data)."""
    if mode == "indomain":
        f = [os.path.join(out_root, TAG + "_indomain" + ("_smoke" if SMOKE else ""), f"{target}_r{r}.json")
             for r in ROUNDS]
    else:
        f = [os.path.join(out_root, "step2", "lomo_nnunet", f"_fold_{target}_r{r}.json") for r in ROUNDS]
    sys.exit(0 if all(os.path.exists(x) for x in f) else 1)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "tpredin":
        cmd_tpredin(a[0], int(a[1]), a[2])
        sys.exit(0)
    if cmd == "tevaluate":
        cmd_tevaluate(a[0], int(a[1]), a[2], a[3])
        sys.exit(0)
    if a[0] not in ("indomain", "lomo") or (a[0] == "indomain" and a[1] not in DATASETS) or \
            (a[0] == "lomo" and a[1] not in MODALITIES):
        sys.exit(f"unknown mode / target {a[:2]}")
    if cmd == "info":
        cmd_info(*a[:2])
    elif cmd == "raw":
        cmd_raw(*a[:3])
    elif cmd == "splits":
        cmd_splits(*a[:4])
    elif cmd == "predin":
        cmd_predin(a[0], a[1], int(a[2]), a[3], a[4])
    elif cmd == "evaluate":
        cmd_evaluate(a[0], a[1], int(a[2]), a[3], a[4], a[5])
    elif cmd == "maps":
        cmd_maps(a[0], a[1], int(a[2]), a[3], a[4])
    elif cmd == "done":
        cmd_done(a[0], a[1], a[2])
    else:
        sys.exit(f"unknown command {cmd}")
