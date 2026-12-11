#!/usr/bin/env python3
"""Step 2 (plan section 4): modular reuse across modalities.

A. Leave one modality out (zero-shot):
  train_step2.py lomo MODALITY ROUND --model=hybrid|hybrid_nosim|frangi|p_only|unet [--seed=N]
  One model is trained on the round-ROUND training splits of every dataset whose modality is not MODALITY
  (cornea_fau, tracings only, is never a training set) and evaluated on the round-ROUND test split of every dataset
  of MODALITY. Patches are drawn from the training datasets in equal shares (dataset first, then image), so that
  ImageCAS (9,000 training images) does not dominate. Training datasets are resampled by their oracle scale factor
  (plan section 1); a held-out dataset may only use the label-free one, s = W_REF / (k sigma*), k = median of
  w / sigma* over the training datasets. Its test images are evaluated at the label-free s (tag lomo_<model>) and,
  as a reference, at the oracle s (tag lomo_<model>_oracle_s). The threshold is the median of the training
  datasets' optimal thresholds on their pooled validation images (as in frangi_transfer.py); early stopping on the
  mean over training datasets of their validation loss. hybrid also writes P -> classic Frangi (tag lomo_p_frangi):
  the trained preprocessing net's output fed to classic Frangi with the configuration that transfers across
  modalities (scripts/frangi_transfer.py, oracle: sigma 0.5-2, beta 1), threshold chosen the same way.
B. Few-shot module swap:
  train_step2.py fewshot DATASET ROUND --k=K --model=swap|ponly_ft|unet_ft [--seed=N]
  K training images of DATASET (drawn with seed = round from the round's training split, the same draw as
  train_hybrid.py --n-train), at the label-free scale of its leave-one-modality-out fold. swap: Frangi-Net from
  lomo_hybrid of that fold, frozen, and a new preprocessing net (Fu's module swap); ponly_ft: lomo_p_only fine-tuned;
  unet_ft: lomo_unet fine-tuned. Validation and test are the round's own splits (threshold on validation), as in
  the step-1b few-shot runs. Starts once the fold's run has finished.
Recipes: hybrid, hybrid_nosim, frangi, p_only, swap, ponly_ft use Fu's (train_hybrid.py: patches 168, batch 50,
rotation/shear/noise, weighted focal loss, Adam 5e-5 x 0.9 per 10k steps, early stopping after 20 evaluations every
500 steps); unet, unet_ft use the U-Net's (train_unet.py: crops 256, flips and 90-degree rotations, batch 8, BCE + soft
Dice, Adam 1e-3 halved after 5 evaluations without improvement, stop after 15 evaluations every 250 steps). No step or
time cap. Round k: seed k (default; --seed for restarts), fold k of every cross-validated dataset.
--eval-only: skip training and evaluate the run's saved best checkpoint (after a fix to the evaluation).
--save-maps=DIR (with --eval-only, lomo only): write score map, preprocessing net output, label, FOV and threshold
  per held-out test image of a public dataset to DIR (label-free scale) and write no results.
Frangi-Net fix options (Fu's recipe only; the same names and defaults as train_hybrid.py, shared code in
vessel/fu_recipe.py; every default is Fu's configuration, so runs without options reproduce the old results), e.g. v5:
  --fixed-kernels=1 --zero-mean=1.0 --s-pad=reflect --s-head=monotone --c0=auto --s-c-floor=3 --fov-fill=1 --noise=0
  and with a preprocessing net --p-residual=1 --p-lr=20.
  Any non-default option needs --tag-suffix=NAME (e.g. v5): every tag gets the suffix _NAME (lomo_hybrid_v5,
  lomo_hybrid_oracle_s_v5, lomo_p_frangi_v5, k1_swap_v5; checkpoints likewise), so the runs of Fu's configuration
  are never overwritten. A few-shot run starts from the fold's checkpoint of the same suffix and stops if the
  architecture recorded in that fold's summary (vessel.fu_recipe.ARCH: head, kernels, residual net, ...) differs from
  its own options. --c0=auto calibrates c per scale on the training images in equal shares per training dataset
  (20 images in all, at least one per dataset); a frozen Frangi-Net (swap) keeps its fold's c. --p-res=auto (branch
  frangi-fix-9): one grid ratio per model, from the median oracle scale factor of the fold's training datasets.
  The options and the code version are recorded in every result JSON (fields as in train_hybrid.py).
  Also as in train_hybrid.py: --p-base=B --p-levels=L (size of the preprocessing net, default 16 x 2), --sim-outside=W,
  and nnU-Net's recipe (v6, 2026-12-09): --schedule=poly --steps=N (fixed N steps, poly learning rate, the final
  weights are evaluated; the validation loss is then only logged, every 2000 steps), --aug=nnunet, --tta=mirror
  (validation, threshold and test; not the preprocessing net -> classic Frangi maps). --loss stays Fu's focal loss.
  v6 with nnU-Net's recipe (tag suffix v6nnr): --model=hybrid --fixed-kernels=1 --zero-mean=1.0 --s-pad=reflect
  --s-head=monotone --c0=auto --s-c-floor=3 --p-residual=0 --sim-outside=1 --p-lr=20 --noise=0 --fov-fill=2
  --fov-erode=3 --loss-margin=8 --pred-margin=32 --p-res=auto --p-base=32 --p-levels=4 --lambda-s=0 --schedule=poly
  --steps=21500 --aug=nnunet --tta=mirror --tag-suffix=v6nnr (21500 = median length of the early-stopped
  lomo_hybrid_v5 runs of the fundus and uwf_fa folds, best step + patience, as 12000 for train_hybrid.py).
Writes results/step2/<tag>/<dataset>_r<k>.json and _test.csv per evaluated dataset, the training summary
results/step2/<tag>/_fold_<modality>_r<k>.json (lomo); checkpoints under /cluster/maier/vessel_runs/step2.
"""
import csv, json, math, os, sys, time
from collections import defaultdict
import numpy as np
import torch
import torch.nn.functional as F
from skimage.transform import resize

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from vessel import fu_recipe as fu
from vessel.data import DATASETS, load, split
from vessel.provenance import CODE_VERSION
from vessel.frangi import SIGMA_GRID, eigen_stack, vesselness
from vessel.metrics import KEYS, best_threshold, hist, image_metrics, norm_score
from vessel.models import UNet, predict

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opt = dict((a[2:].split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("--"))
mode, target, rnd, model_kind = args[0], args[1], int(args[2]), opt["model"]
K = int(opt["k"]) if mode == "fewshot" else None
cfg = fu.parse(opt)
fu.check(cfg)
SUFFIX = "_" + opt["tag-suffix"].lstrip("_") if opt.get("tag-suffix") else ""
if not fu.is_default(cfg) and not SUFFIX:
    sys.exit("options other than Fu's configuration need --tag-suffix (the results of Fu's configuration stay)")
seed = int(opt.get("seed", rnd))
torch.manual_seed(seed)
rng = np.random.default_rng(seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

W_REF = 3.0
WIDTH_FROM = {"cornea_fau": "ccm"}
P_FRANGI = (slice(0, 5), 1.0)  # SIGMA_GRID[0:5] = 0.5 ... 2, beta 1: the configuration chosen in 17 of 18 transfer folds
UNET_RECIPE = model_kind in ("unet", "unet_ft")
if UNET_RECIPE and not fu.is_default(cfg):
    sys.exit("the Frangi-Net fix options do not apply to the U-Net recipe")
kind = {"swap": "hybrid", "ponly_ft": "p_only", "unet_ft": "unet"}.get(model_kind, model_kind)
if UNET_RECIPE:
    PATCH, BATCH, EVAL_EVERY, PATIENCE = 256, 8, 250, 15
else:
    PATCH, BATCH, EVAL_EVERY, PATIENCE = 168, 50, 500, 20
ROOT_OUT = os.path.join(REPO, "results", "step2")
ROOT_RUNS = "/cluster/maier/vessel_runs/step2"


def stats(n):
    return json.load(open(os.path.join(REPO, "results", "stats", f"{n}.json")))


def oracle_s(n):
    return W_REF / stats(WIDTH_FROM.get(n, n))["width_train_px"]["area_over_length"]


def labelfree_s(n, sources):
    k = np.median([stats(o)["width_train_px"]["area_over_length"] / stats(o)["ridge_sigma_median"] for o in sources])
    return W_REF / (k * stats(n)["ridge_sigma_median"])


def wait_for(path):
    while not os.path.exists(path):
        time.sleep(60)


def prepared(n, i, s, keep_orig=True):
    """Image i of dataset n on the model grid (scale factor s; fix options as in train_hybrid.py), padded to the
    patch size (vessel.fu_recipe.prepared; the U-Net recipe takes no options and no weight map)."""
    return fu.prepared(cfg, load(n, i), s, PATCH, keep_orig=keep_orig, weights=not UNET_RECIPE)


# --- data -------------------------------------------------------------------------------------------------------
if mode == "lomo":
    heldout = sorted(n for n in DATASETS if DATASETS[n]["modality"] == target)
    sources = sorted(n for n in DATASETS if DATASETS[n]["modality"] != target and not DATASETS[n].get("centreline"))
    tag = f"lomo_{model_kind}{SUFFIX}"
    RUNS = f"{ROOT_RUNS}/{tag}/{target}_r{rnd}"
    scale = {n: oracle_s(n) for n in sources}
    fu.resolve_p_res(cfg, kind, scale.values())
    train = {n: [prepared(n, i, scale[n], keep_orig=False) for i in split(n, rnd)["train"]] for n in sources}
    val = {n: [prepared(n, i, scale[n]) for i in split(n, rnd)["val"]] for n in sources}
else:
    fold = DATASETS[target]["modality"]
    sources = sorted(n for n in DATASETS if DATASETS[n]["modality"] != fold and not DATASETS[n].get("centreline"))
    init_tag = {"swap": "lomo_hybrid", "ponly_ft": "lomo_p_only", "unet_ft": "lomo_unet"}[model_kind] + SUFFIX
    fold_json = os.path.join(ROOT_OUT, init_tag, f"_fold_{fold}_r{rnd}.json")
    wait_for(fold_json)
    init_ckpt = f"{ROOT_RUNS}/{init_tag}/{fold}_r{rnd}/best.pt"
    fu.resolve_p_res(cfg, kind, [oracle_s(n) for n in sources])  # as in the fold's run
    if not UNET_RECIPE:  # the fold's architecture (old summaries carry no options: Fu's configuration)
        rec, dflt, src = fu.record(cfg), fu.record(fu.DEFAULT), json.load(open(fold_json))
        same = lambda a, b: json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
        diff = [k for k in fu.ARCH if not same(rec[k], src.get(k, dflt[k]))]
        if diff:
            show = lambda k, a, b: ", ".join(f"{k}.{q} {a[q]} vs {b.get(q)}" for q in a if a[q] != b.get(q)) \
                if isinstance(a, dict) and isinstance(b, dict) else f"{k} {a} vs {b}"
            sys.exit(f"architecture differs from {fold_json} (this run vs the fold): " +
                     "; ".join(show(k, rec[k], src.get(k, dflt[k])) for k in diff))
    tag = f"k{K}_{model_kind}{SUFFIX}"
    RUNS = f"{ROOT_RUNS}/{tag}/{target}_r{rnd}"
    sp = split(target, rnd)
    ids = sorted(np.random.default_rng(rnd).choice(sp["train"], K, replace=False))
    scale = {target: labelfree_s(target, sources)}
    train = {target: [prepared(target, i, scale[target], keep_orig=False) for i in ids]}
    val = {target: [prepared(target, i, scale[target]) for i in sp["val"]]}
OUT = os.path.join(ROOT_OUT, tag)
os.makedirs(OUT, exist_ok=True)
os.makedirs(RUNS, exist_ok=True)
names = sorted(train)


def batch():
    """Equal shares per training dataset. Fu's recipe: 168^2 patches, rotation <= 30 deg, shear <= 30 %, noise 8 %
    (train_hybrid.py; shear, noise and interpolation per the options); U-Net recipe: 256^2 crops, flips and 90-degree rotations (train_unet.py)."""
    xs = []
    for _ in range(BATCH):
        tr = train[names[rng.integers(len(names))]]
        d = tr[rng.integers(len(tr))]
        H, W = d["y"].shape  # model grid (x is finer with --p-res)
        y0, x0 = rng.integers(H - PATCH + 1), rng.integers(W - PATCH + 1)
        if not UNET_RECIPE:
            xs.append(fu.crop(cfg, d, y0, x0, PATCH))
            continue
        a = [d[k][y0:y0 + PATCH, x0:x0 + PATCH].astype(np.float32) for k in ("x", "y", "m")]
        r = rng.integers(4)
        a = [np.rot90(v, r) for v in a]
        if rng.random() < 0.5:
            a = [v[:, ::-1] for v in a]
        xs.append(np.ascontiguousarray(np.stack(a)))
    if not UNET_RECIPE:
        aug = fu.augment_nnunet if cfg.aug == "nnunet" else fu.augment
        return aug(cfg, [a for a, _ in xs], [b for _, b in xs], rng, dev)
    t = torch.from_numpy(np.stack(xs)).to(dev)
    return t[:, 0:1], t[:, 1:2], t[:, 2:3]


focal = fu.focal


def bce_dice(logit, y, m):
    bce = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * m).sum() / m.sum().clamp(min=1)
    p = torch.sigmoid(logit) * m
    return bce + 1 - (2 * (p * y).sum() + 1) / (p.sum() + (y * m).sum() + 1)


# --- model ------------------------------------------------------------------------------------------------------
frozen_s = model_kind == "swap"
if kind == "unet":
    model, init = UNet().to(dev), None
else:
    model, init = fu.build(cfg, kind, dev)
if mode == "fewshot":
    state = torch.load(init_ckpt, map_location=dev)
    if frozen_s:
        model.S.load_state_dict({k[2:]: v for k, v in state.items() if k.startswith("S.")})
        for p in model.S.parameters():
            p.requires_grad_(False)
    else:
        model.load_state_dict(state)
if cfg.s_options["c0"] == "auto" and mode == "lomo" and kind in ("frangi", "hybrid", "hybrid_nosim"):
    per = max(1, math.ceil(20 / len(names)))  # equal shares per training dataset, as the patches
    S_ = model if kind == "frangi" else model.S
    print("calibrated c per scale", [round(c, 4) for c in fu.calibrate(cfg, S_, [d["x"] for n in names
                                                                               for d in train[n][:per]])], flush=True)
if UNET_RECIPE:
    optim = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=1e-3)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(optim, factor=0.5, patience=5)
else:
    optim, sched = fu.optimizer(cfg, model)
LOSS_KIND = "hybrid_nosim" if model_kind == "hybrid_nosim" else kind  # swap keeps the similarity term (Fu)


def objective(x, y, m, w=None):
    if UNET_RECIPE:
        return bce_dice(model(x), y, m)
    return fu.objective(cfg, model, LOSS_KIND, x, y, m, w, init, frozen=frozen_s)


def set_train():
    model.train()
    if frozen_s:
        model.S.eval()


def pred(x):
    """Prediction on the model grid; with --tta=mirror averaged over the 4 mirrorings (Fu's recipe only)."""
    return predict(model, x, dev) if UNET_RECIPE else fu.predict_tta(cfg, model, x, dev)


@torch.no_grad()
def val_loss():
    """Mean over the training datasets of their validation loss (per pixel for Fu's recipe, per image for the
    U-Net's, as in train_hybrid.py and train_unet.py)."""
    model.eval()
    per = []
    for n in names:
        tot, cnt = 0.0, 0.0
        for d in val[n]:
            p = torch.from_numpy(pred(d["x"]).copy()).clamp(1e-6, 1 - 1e-6)
            logit = torch.log(p / (1 - p))
            y, m = (torch.from_numpy(d[k].astype(np.float32)) for k in ("y", "m"))
            if UNET_RECIPE:
                tot, cnt = tot + float(bce_dice(logit[None, None], y[None, None], m[None, None])), cnt + 1
            else:
                w = torch.from_numpy(d["w"])
                tot, cnt = tot + float((focal(logit, y) * w * m).sum()), cnt + float(m.sum())
        per.append(tot / max(cnt, 1))
    set_train()
    return float(np.mean(per))


set_train()
best, since, step, t0, history = float("inf"), 0, 0, time.time(), []
POLY = cfg.schedule == "poly" and not UNET_RECIPE
if POLY:  # fixed length: the validation loss is only logged
    EVAL_EVERY = 2000
if "eval-only" in opt:
    best, since = float("nan"), PATIENCE
while (step < cfg.steps if POLY else since < PATIENCE) and "eval-only" not in opt:
    for _ in range(min(EVAL_EVERY, cfg.steps - step) if POLY else EVAL_EVERY):
        loss = objective(*batch())
        optim.zero_grad()
        loss.backward()
        if step < cfg.s_warmup and kind in ("hybrid", "hybrid_nosim") and not frozen_s:
            for p in model.S.parameters():
                p.grad = None
        optim.step()
        if not UNET_RECIPE:
            sched.step()
        step += 1
    vl = val_loss()
    if UNET_RECIPE:
        sched.step(vl)
    history.append((step, vl))
    if vl < best:
        best, since = vl, 0
        torch.save(model.state_dict(), f"{RUNS}/best.pt")
    else:
        since += 1
    print(f"step {step} val_loss {vl:.5f} best {best:.5f} lr {optim.param_groups[0]['lr']:.1e}", flush=True)

if POLY and "eval-only" not in opt:  # fixed schedule: the final weights are the model
    torch.save(model.state_dict(), f"{RUNS}/best.pt")
model.load_state_dict(torch.load(f"{RUNS}/best.pt"))
model.eval()


# --- evaluation -------------------------------------------------------------------------------------------------
def back(p, d):
    """Crop the patch padding and undo the scale factor: a map on the image's original grid."""
    h, w = d["shape"]
    p = p[:h, :w]
    if p.shape != d["orig"]["label"].shape:
        p = resize(p, d["orig"]["label"].shape, order=1, preserve_range=True)
    return p.astype(np.float32)


def score(d):
    return back(pred(d["x"]), d)


@torch.no_grad()
def p_frangi(d):
    """P -> classic Frangi: the preprocessing net's output (an image, Fu's range -1..1; with its residual / output
    options, as Frangi-Net sees it) mapped to [0, 1]; with --p-res area-averaged to the model grid."""
    m, R = model.mult, cfg.p_res
    H, W = d["x"].shape
    x = torch.from_numpy(np.pad(d["x"], ((0, -H % m), (0, -W % m)), mode="reflect"))[None, None].to(dev)
    pre = ((model(x, return_pre=True)[1] + 1) / 2).clamp(0, 1)
    if R > 1:
        pre = F.avg_pool2d(pre, R)
    pre = pre[0, 0, :H // R, :W // R].cpu().numpy()
    v = vesselness(eigen_stack(pre, SIGMA_GRID[P_FRANGI[0]]), slice(None), beta=P_FRANGI[1])
    return norm_score(back(v, d), d["orig"]["fov"])


def threshold(fn):
    """Per training (or target) dataset, the optimal threshold on its pooled validation images; their median."""
    th, dice = {}, {}
    for n in names:
        pos = neg = 0
        for d in val[n]:
            a, b = hist(fn(d), d["orig"]["label"], d["orig"]["fov"])
            pos, neg = pos + a, neg + b
        th[n], dice[n] = best_threshold(pos, neg)
    return float(np.median(list(th.values()))), th, dice


def evaluate(out_tag, n, ids, s, fn, thr, extra):
    rows = []
    for i in ids:
        d = prepared(n, i, s)
        rows.append(dict(id=i, **image_metrics(fn(d), d["orig"]["label"], d["orig"]["fov"], thr)))
    od = os.path.join(ROOT_OUT, out_tag)
    os.makedirs(od, exist_ok=True)
    with open(f"{od}/{n}_r{rnd}_test.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id"] + KEYS)
        w.writeheader()
        w.writerows(rows)
    summary = dict(extra, dataset=n, round=rnd, tag=out_tag, scale_factor=s, threshold=thr, n_test=len(rows),
                   test_mean={k: float(np.nanmean([r[k] for r in rows])) for k in KEYS})
    json.dump(summary, open(f"{od}/{n}_r{rnd}.json", "w"), indent=1)
    print(n, out_tag, json.dumps(summary["test_mean"]), flush=True)


common = {"code_version": CODE_VERSION, "mode": mode, "model": model_kind, "tag_suffix": SUFFIX, **fu.record(cfg),
          "seed": seed, "steps": step, "best_val_loss": best,
          "n_params": sum(p.numel() for p in model.parameters()), "sources": sources,
          "seconds": round(time.time() - t0), "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu"}
thr, th, vd = threshold(score)
MAPS_PUBLIC = {"chase", "hrf", "recovery_fa", "octa500_6m", "ccm", "arcade", "prime_fp"}  # never restricted data


@torch.no_grad()
def pre_image(d):
    """The preprocessing net's output as Frangi-Net sees it (Fu's range -1..1 mapped to 0..1), on the model grid."""
    m, R = model.mult, cfg.p_res
    H, W = d["x"].shape
    x = torch.from_numpy(np.pad(d["x"], ((0, -H % m), (0, -W % m)), mode="reflect"))[None, None].to(dev)
    pre = ((model(x, return_pre=True)[1] + 1) / 2).clamp(0, 1)
    if R > 1:
        pre = F.avg_pool2d(pre, R)
    h, w = d["shape"]
    return pre[0, 0, :H // R, :W // R].cpu().numpy()[:h, :w]


if opt.get("save-maps"):  # maps only (with --eval-only): held-out test images of public datasets, label-free scale
    assert mode == "lomo", "--save-maps is for the leave-one-modality-out runs"
    os.makedirs(opt["save-maps"], exist_ok=True)
    for n in heldout:
        if n not in MAPS_PUBLIC:
            continue
        for i in split(n, rnd)["test"]:
            d = prepared(n, i, labelfree_s(n, sources))
            o, (h, w) = d["orig"], d["shape"]
            extra = {"pre": pre_image(d)} if not UNET_RECIPE and model_kind in ("hybrid", "hybrid_nosim") else {}
            np.savez_compressed(f"{opt['save-maps']}/{n}_r{rnd}_{i}.npz", score=score(d), label=o["label"],
                                fov=o["fov"], thr=thr, x=d["x"][:h, :w], **extra)
    print("maps written to", opt["save-maps"], flush=True)
    sys.exit(0)
common.update(val_threshold_per_dataset=th, val_dice_per_dataset=vd, val_dice_pooled=float(np.mean(list(vd.values()))))
if mode == "lomo":
    for n in heldout:
        ids = split(n, rnd)["test"]
        evaluate(tag, n, ids, labelfree_s(n, sources), score, thr, dict(common, scale="label-free"))
        evaluate(f"lomo_{model_kind}_oracle_s{SUFFIX}", n, ids, oracle_s(n), score, thr, dict(common, scale="oracle"))
    if model_kind == "hybrid":
        pthr, pth, pvd = threshold(p_frangi)
        for n in heldout:
            evaluate(f"lomo_p_frangi{SUFFIX}", n, split(n, rnd)["test"], labelfree_s(n, sources), p_frangi, pthr,
                     dict(common, scale="label-free", val_threshold_per_dataset=pth, val_dice_per_dataset=pvd,
                          val_dice_pooled=float(np.mean(list(pvd.values())))))
    json.dump(dict(common, heldout=heldout, threshold=thr, history=history),
              open(f"{OUT}/_fold_{target}_r{rnd}.json", "w"), indent=1)
else:
    evaluate(tag, target, sp["test"], scale[target], score, thr,
             dict(common, k=K, train_ids=ids, init=init_ckpt, history=history))
