#!/usr/bin/env python3
"""In-domain U-Net (plan 3.3): train on the training split, early stopping on validation loss, threshold on
validation, test on every test image. Input: the polarity-canonical image (vessels bright).

Training: random 256^2 crops (smaller images padded by reflection), flips and 90-degree rotations, batch 8,
Adam lr 1e-3 halved when the validation loss has not improved for 5 evaluations; an evaluation every 250 steps
over ALL validation images; training stops after 15 evaluations without improvement (early stopping, the
method's own stopping rule; no step or time cap). Loss: BCE + soft Dice inside the FOV.
Round k (plan section 2): seed k on the fixed split of a dataset with a released test set, otherwise fold k of the
five-fold cross-validation (seed k as well).
Writes results/unet_indomain/<dataset>_r<k>.json, _test.csv and the best checkpoint under
/cluster/maier/vessel_runs (never in git).
Usage: train_unet.py DATASET ROUND
"""
import csv, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from vessel.data import load, split
from vessel.metrics import KEYS, WIDTH_NAMES, best_threshold, hist, image_metrics, width_recall
from vessel.models import UNet, predict

name, seed = sys.argv[1], int(sys.argv[2])
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "results", "unet_indomain")
RUNS = f"/cluster/maier/vessel_runs/unet_indomain/{name}_r{seed}"
os.makedirs(OUT, exist_ok=True)
os.makedirs(RUNS, exist_ok=True)
CROP, BATCH, EVAL_EVERY, LR_PATIENCE, STOP_PATIENCE = 256, 8, 250, 5, 15

torch.manual_seed(seed)
rng = np.random.default_rng(seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sp = split(name, seed)
KEEP = ("canon", "label", "fov")  # only what training and validation read (memory: ImageCAS has ~9,000 training images)
train = [{k: v for k, v in load(name, i).items() if k in KEEP} for i in sp["train"]]
val = [{k: v for k, v in load(name, i).items() if k in KEEP} for i in sp["val"]]


def padded(d):
    H, W = d["canon"].shape
    ph, pw = max(0, CROP - H), max(0, CROP - W)
    if ph or pw:
        return {k: np.pad(d[k], ((0, ph), (0, pw)), mode="reflect" if k == "canon" else "constant")
                for k in ("canon", "label", "fov")}
    return d


train = [padded(d) for d in train]


def batch():
    xs, ys, ms = [], [], []
    for _ in range(BATCH):
        d = train[rng.integers(len(train))]
        H, W = d["canon"].shape
        y0, x0 = rng.integers(H - CROP + 1), rng.integers(W - CROP + 1)
        a = [d[k][y0:y0 + CROP, x0:x0 + CROP] for k in ("canon", "label", "fov")]
        k = rng.integers(4)
        a = [np.rot90(v, k) for v in a]
        if rng.random() < 0.5:
            a = [v[:, ::-1] for v in a]
        xs.append(a[0]), ys.append(a[1]), ms.append(a[2])
    t = lambda v, dt: torch.from_numpy(np.ascontiguousarray(np.stack(v))[:, None].astype(dt)).to(dev)
    return t(xs, np.float32), t(ys, np.float32), t(ms, np.float32)


def loss_fn(logit, y, m):
    bce = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * m).sum() / m.sum().clamp(min=1)
    p = torch.sigmoid(logit) * m
    dice = 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * m).sum() + 1)
    return bce + dice


def val_loss(model):
    model.eval()
    tot = 0.0
    for d in val:
        p = torch.from_numpy(predict(model, d["canon"], dev)).clamp(1e-6, 1 - 1e-6)
        logit = torch.log(p / (1 - p))[None, None]
        tot += float(loss_fn(logit, torch.from_numpy(d["label"].astype(np.float32))[None, None],
                             torch.from_numpy(d["fov"].astype(np.float32))[None, None]))
    model.train()
    return tot / len(val)


model = UNet().to(dev)
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=LR_PATIENCE)
best, since, step, t0, history = float("inf"), 0, 0, time.time(), []
EVAL_ONLY = "--eval-only=1" in sys.argv  # evaluate the saved best.pt only (no training, results JSON/CSV untouched)
while not EVAL_ONLY and since < STOP_PATIENCE:
    for _ in range(EVAL_EVERY):
        x, y, m = batch()
        loss = loss_fn(model(x), y, m)
        opt.zero_grad()
        loss.backward()
        opt.step()
        step += 1
    vl = val_loss(model)
    sched.step(vl)
    history.append((step, vl))
    if vl < best:
        best, since = vl, 0
        torch.save(model.state_dict(), f"{RUNS}/best.pt")
    else:
        since += 1
    print(f"step {step} val_loss {vl:.4f} best {best:.4f} lr {opt.param_groups[0]['lr']:.1e}", flush=True)

model.load_state_dict(torch.load(f"{RUNS}/best.pt", map_location=dev))
model.eval()
pos = neg = 0
for d in val:
    p, n = hist(predict(model, d["canon"], dev), d["label"], d["fov"])
    pos, neg = pos + p, neg + n
thr, val_dice = best_threshold(pos, neg)
TRANSFER = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--transfer=")), None)
SAVE_MAPS = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--save-maps=")), None)
if TRANSFER:  # one-to-one transfer (with --eval-only=1): this source model, unchanged, on other datasets
    from skimage.transform import rescale, resize
    from vessel.data import DATASETS
    from vessel.provenance import CODE_VERSION

    def _sig(n):
        return json.load(open(os.path.join(REPO, "results", "stats", f"{n}.json")))["ridge_sigma_median"]
    targets = [n for n in DATASETS if n != name] if TRANSFER == "all" else TRANSFER.split(",")
    TOUT = os.path.join(REPO, "results", "transfer", "unet")
    os.makedirs(TOUT, exist_ok=True)
    for tgt in targets:  # label-free scale: the target's ridge scale mapped to the source's (the U-Net's native grid)
        f_t = _sig(name) / _sig(tgt)
        rows = []
        for i in split(tgt, seed)["test"]:
            d = load(tgt, i)
            x = rescale(d["canon"], f_t, order=1, anti_aliasing=f_t < 1, preserve_range=True).astype(np.float32)
            s = predict(model, x, dev)
            if s.shape != d["label"].shape:
                s = resize(s, d["label"].shape, order=1, preserve_range=True).astype(np.float32)
            rows.append(dict(id=i, **image_metrics(s, d["label"], d["fov"], thr)))
            if SAVE_MAPS:  # transfer score maps for the qualitative figure (public targets only)
                np.savez_compressed(f"{SAVE_MAPS}/unet__{tgt}_from_{name}_r{seed}_{i}.npz", score=s, label=d["label"],
                                    fov=d["fov"], thr=thr, x=d["canon"])
        with open(f"{TOUT}/{tgt}_from_{name}_r{seed}_test.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id"] + KEYS)
            w.writeheader()
            w.writerows(rows)
        res = {"code_version": CODE_VERSION, "source": name, "dataset": tgt, "round": seed, "tag": "unet",
               "threshold": thr, "scale_factor": f_t, "scale": "label-free (ridge scale of source / target)",
               "n_test": len(rows), "test_mean": {k: float(np.nanmean([r[k] for r in rows])) for k in KEYS}}
        json.dump(res, open(f"{TOUT}/{tgt}_from_{name}_r{seed}.json", "w"), indent=1)
        print(name, "->", tgt, json.dumps(res["test_mean"]), flush=True)
    sys.exit(0)
rows, pos, neg = [], 0, 0
for i in sp["test"]:
    d = load(name, i)
    s = predict(model, d["canon"], dev)
    rows.append(dict(id=i, **image_metrics(s, d["label"], d["fov"], thr)))
    wr = np.array(width_recall(s >= thr, d["label"], d["fov"])) + (wr if rows[1:] else 0)
    p, n = hist(s, d["label"], d["fov"])
    pos, neg = pos + p, neg + n
_, oracle = best_threshold(pos, neg)
json.dump({"threshold": thr, "test_dice_mean": float(np.mean([r["dice"] for r in rows])),
           "bins": WIDTH_NAMES, "skeleton_px": wr[:, 0].tolist(), "found": wr[:, 1].tolist(),
           "recall": (wr[:, 1] / np.maximum(wr[:, 0], 1)).tolist()}, open(f"{OUT}/{name}_r{seed}_width.json", "w"), indent=1)
if EVAL_ONLY:
    print("eval-only: width recall", (wr[:, 1] / np.maximum(wr[:, 0], 1)).round(3).tolist(), flush=True)
    sys.exit(0)
keys = KEYS
with open(f"{OUT}/{name}_r{seed}_test.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id"] + keys)
    w.writeheader()
    w.writerows(rows)
summary = {"dataset": name, "round": seed, "seed": seed, "split": sp["source"], "steps": step, "best_val_loss": best, "threshold": thr,
           "val_dice_pooled": val_dice, "test_dice_pooled_oracle_threshold": oracle, "n_test": len(rows),
           "test_mean": {k: float(np.nanmean([r[k] for r in rows])) for k in keys},
           "seconds": round(time.time() - t0), "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
           "history": history}
json.dump(summary, open(f"{OUT}/{name}_r{seed}.json", "w"), indent=1)
print(json.dumps(summary["test_mean"]), f"thr {thr:.3f} steps {step} {summary['seconds']}s", flush=True)
