#!/usr/bin/env python3
"""Qualitative figure: what the preprocessing net of Fu's full method makes of an image, next to the Frangi-Net output
and the U-Net output, one row per modality (in-domain models of round 0, first test image of round 0).

Only datasets whose licence allows showing them outside the group (README of the cluster index): CCM-Seg, ARCADE,
OCTA-500, HRF, RECOVERY-FA19, PRIME-FP20. Never cornea_fau, DRIVE, STARE, DCA1, RAVIR, ROSE.
The crop is the window with the most labelled vessel pixels inside the FOV (chosen from the label, not from any
model output), 192 px on the model's grid (vessel width 3 px) and shown on the image's original grid.
All panels are polarity-canonical (vessels bright). Input and preprocessing net output: 1-99 % percentile stretch
over the crop; probabilities: 0-1.
Two stages, because the cluster environment has no matplotlib:
  figure_preproc.py panels OUT.npz [--round=0] [--datasets=a,b,...]   (cluster: models, data cache)
  figure_preproc.py plot IN.npz OUT.png                               (anywhere with matplotlib)
Variants of Fu's full method (exact kernels, thin-vessel scale; docs/deviations.md) against the U-Net, one dataset:
  figure_preproc.py variants-panels DATASET OUT.npz [--round=0]       (cluster)
  figure_preproc.py variants-plot IN.npz OUT.png
  Each run at its own scale factor and kernels (from its result file), thresholded at its own validation threshold.
  Crop: the 256 px window (original grid) with the most thin-vessel centreline (width 2 EDT - 1 <= 2 px), from the
  label only. Error map: white = hit, magenta = false positive, green = missed vessel.
"""
import json, os, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

PUBLIC = ["ccm", "arcade", "octa500_6m", "hrf", "recovery_fa", "prime_fp"]
RESTRICTED = {"cornea_fau", "drive", "stare", "dca1", "ravir", "rose1", "rose2"}
LABEL = {"ccm": "CCM-Seg (corneal confocal)", "arcade": "ARCADE (X-ray angiography)",
         "octa500_6m": "OCTA-500 6 mm (OCT-A)", "hrf": "HRF (fundus)", "chase": "CHASE_DB1 (fundus)", "recovery_fa": "RECOVERY-FA19 (UWF FA)",
         "prime_fp": "PRIME-FP20 (UWF fundus)"}
RUNS = "/cluster/maier/vessel_runs"
W_REF, CROP = 3.0, 192
TILE, OVERLAP = 1024, 64
THUMB = 600

COLS = ["Input (full)", "Input (crop)", "Preprocessing net output", "Fu's full method\nprobability",
        "Fu's full method\nthresholded", "U-Net\nprobability", "U-Net\nthresholded", "Ground truth"]
# probability maps are binarised at the run's own threshold (chosen on the validation split; results/<tag>/<n>_r<k>.json)
TAGS = ("step1b/hybrid", "unet_indomain")


def tiled(fn, img, mult, dev):
    """fn: [1,1,h,w] tensor -> [1,1,h,w] tensor; applied in overlapping tiles, centres kept."""
    import torch
    H, W = img.shape
    if max(H, W) <= TILE:
        ph, pw = -H % mult, -W % mult
        x = torch.from_numpy(np.pad(img, ((0, ph), (0, pw)), mode="reflect"))[None, None].to(dev)
        return fn(x)[0, 0, :H, :W].cpu().numpy()
    out, step = np.zeros((H, W), np.float32), TILE - 2 * OVERLAP
    pad = np.pad(img, ((OVERLAP, OVERLAP + TILE), (OVERLAP, OVERLAP + TILE)), mode="reflect")
    for y in range(0, H, step):
        for x0 in range(0, W, step):
            t = torch.from_numpy(np.ascontiguousarray(pad[y:y + TILE, x0:x0 + TILE]))[None, None].to(dev)
            p = fn(t)[0, 0].cpu().numpy()
            hh, ww = min(step, H - y), min(step, W - x0)
            out[y:y + hh, x0:x0 + ww] = p[OVERLAP:OVERLAP + hh, OVERLAP:OVERLAP + ww]
    return out


def stretch(a):
    lo, hi = np.percentile(a, (1, 99))
    return np.clip((a - lo) / max(hi - lo, 1e-6), 0, 1)


def panels(out_npz, rnd, names):
    import torch
    from scipy import ndimage as ndi
    from skimage.transform import rescale, resize
    sys.path.insert(0, REPO)
    from vessel.data import load, split
    from vessel.franginet import Pipeline
    from vessel.models import UNet
    assert not RESTRICTED & set(names), "restricted or patient data must not go into this figure"
    torch.set_grad_enabled(False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = {}
    for n in names:
        i = split(n, rnd)["test"][0]
        d = load(n, i)
        x, lab, fov = d["canon"].astype(np.float32), d["label"] > 0, d["fov"] > 0
        width = json.load(open(os.path.join(REPO, "results", "stats", f"{n}.json")))["width_train_px"]["area_over_length"]
        s = W_REF / width
        xs = rescale(x, s, order=1, anti_aliasing=s < 1, preserve_range=True).astype(np.float32) if s != 1 else x

        hyb = Pipeline().to(dev).eval()
        hyb.load_state_dict(torch.load(f"{RUNS}/step1b/hybrid/{n}_r{rnd}/best.pt", map_location=dev))
        pre = tiled(lambda t: hyb.P(2 * t - 1), xs, hyb.mult, dev)
        fu = tiled(lambda t: torch.sigmoid(hyb.S((hyb.P(2 * t - 1) + 1) / 2)), xs, hyb.mult, dev)
        pre, fu = (resize(a, x.shape, order=1, preserve_range=True) for a in (pre, fu))
        un = UNet().to(dev).eval()
        un.load_state_dict(torch.load(f"{RUNS}/unet_indomain/{n}_r{rnd}/best.pt", map_location=dev))
        unet = tiled(lambda t: torch.sigmoid(un(t)), x, 2 ** un.levels, dev)

        c = min(int(round(CROP / s)), *x.shape)
        dens = ndi.uniform_filter((lab & fov).astype(np.float32), c, mode="constant")
        h2 = c // 2
        dens[:h2], dens[x.shape[0] - (c - h2) + 1:], dens[:, :h2], dens[:, x.shape[1] - (c - h2) + 1:] = -1, -1, -1, -1
        cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
        y0, x0 = cy - h2, cx - h2
        sl = (slice(y0, y0 + c), slice(x0, x0 + c))
        f = min(1.0, THUMB / max(x.shape))  # thumbnail of the full image, crop box scaled with it
        out[f"{n}/full"] = resize(stretch(x), (round(x.shape[0] * f), round(x.shape[1] * f)), order=1,
                                  anti_aliasing=f < 1).astype(np.float16)
        out[f"{n}/box"] = np.array([x0 * f, y0 * f, c * f])
        out[f"{n}/panels"] = np.stack([stretch(x[sl]), stretch(pre[sl]), fu[sl], unet[sl], lab[sl]]).astype(np.float16)
        print(n, i, f"s={s:.3f}", x.shape, "crop", (y0, x0, c), flush=True)
    np.savez_compressed(out_npz, names=np.array(names), round=rnd, **out)
    print("wrote", out_npz)


VARIANTS = [("Fu's full method", "step1b/hybrid"), ("+ exact kernels", "step1b/hybrid_exactk"),
            ("+ thin-vessel scale", "step1b/hybrid_thin"), ("+ both", "step1b/hybrid_exactk_thin"),
            ("U-Net", "unet_indomain")]
VCROP = 256


def variants_panels(n, out_npz, rnd):
    import torch
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    from skimage.transform import rescale, resize
    sys.path.insert(0, REPO)
    from vessel.data import load, split
    from vessel.franginet import Pipeline
    from vessel.models import UNet
    assert n not in RESTRICTED, "restricted or patient data must not go into this figure"
    torch.set_grad_enabled(False)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    i = split(n, rnd)["test"][0]
    d = load(n, i)
    x, lab, fov = d["canon"].astype(np.float32), d["label"] > 0, d["fov"] > 0
    c = min(VCROP, *x.shape)
    sk = skeletonize(lab)
    thin = sk & (2 * ndi.distance_transform_edt(lab) - 1 <= 2) & fov
    dens = ndi.uniform_filter(thin.astype(np.float32), c, mode="constant")
    h2 = c // 2
    dens[:h2], dens[x.shape[0] - (c - h2) + 1:], dens[:, :h2], dens[:, x.shape[1] - (c - h2) + 1:] = -1, -1, -1, -1
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    y0, x0 = cy - h2, cx - h2
    sl = (slice(y0, y0 + c), slice(x0, x0 + c))
    f = min(1.0, THUMB / max(x.shape))
    out = dict(name=n, image=i, input=stretch(x[sl]), gt=lab[sl].astype(np.float32), box=np.array([x0 * f, y0 * f, c * f]),
               full=resize(stretch(x), (round(x.shape[0] * f), round(x.shape[1] * f)), order=1, anti_aliasing=f < 1))
    for k, (title, tag) in enumerate(VARIANTS):
        rf = os.path.join(REPO, "results", tag, f"{n}_r{rnd}.json")
        if not os.path.exists(rf):  # run not finished yet: the row says so
            out[f"v{k}/missing"] = np.array(1)
            continue
        res = json.load(open(rf))
        out[f"v{k}/thr"], out[f"v{k}/s"] = res["threshold"], res.get("scale_factor", 1.0)
        if tag == "unet_indomain":
            un = UNet().to(dev).eval()
            un.load_state_dict(torch.load(f"{RUNS}/unet_indomain/{n}_r{rnd}/best.pt", map_location=dev))
            out[f"v{k}/prob"] = tiled(lambda t: torch.sigmoid(un(t)), x, 2 ** un.levels, dev)[sl]
            continue
        s = res["scale_factor"]
        xs = rescale(x, s, order=1, anti_aliasing=s < 1, preserve_range=True).astype(np.float32) if s != 1 else x
        hyb = Pipeline(kernels=res.get("kernels", "fu"), p_out=res.get("p_out", "linear"),
                       p_residual=res.get("p_residual", False),
                       **res.get("s_options", {})).to(dev).eval()
        hyb.load_state_dict(torch.load(f"{RUNS}/{tag}/{n}_r{rnd}/best.pt", map_location=dev))
        pre = tiled(lambda t: hyb(t, return_pre=True)[1], xs, hyb.mult, dev)
        prob = tiled(lambda t: torch.sigmoid(hyb(t)), xs, hyb.mult, dev)
        pre, prob = (resize(a, x.shape, order=1, preserve_range=True) for a in (pre, prob))
        out[f"v{k}/pre"], out[f"v{k}/prob"] = stretch(pre[sl]), prob[sl]
        print(n, tag, f"s={s:.3f}", res.get("kernels", "fu"), f"thr={res['threshold']:.3f}", flush=True)
    np.savez_compressed(out_npz, **{k: (v.astype(np.float16) if isinstance(v, np.ndarray) and v.dtype.kind == "f"
                                        else v) for k, v in out.items()})
    print("wrote", out_npz, "image", i, "crop", (y0, x0, c))


def variants_plot(in_npz, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    z = np.load(in_npz)
    n, gt = str(z["name"]), z["gt"].astype(np.float32) > 0.5
    cols = ["Preprocessing net output", "Probability", "Thresholded", "Errors"]
    fig, ax = plt.subplots(len(VARIANTS) + 1, len(cols), figsize=(2.6 * len(cols), 2.6 * (len(VARIANTS) + 1)))
    ax[0, 0].imshow(z["full"].astype(np.float32), cmap="gray", vmin=0, vmax=1)
    x0, y0, c = z["box"]
    ax[0, 0].add_patch(Rectangle((x0, y0), c, c, fill=False, ec="#e8a33d", lw=1.2))
    ax[0, 0].set_title("Input (full)", fontsize=9)
    ax[0, 1].imshow(z["input"].astype(np.float32), cmap="gray", vmin=0, vmax=1)
    ax[0, 1].set_title("Input (crop)", fontsize=9)
    ax[0, 2].imshow(gt, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
    ax[0, 2].set_title("Ground truth", fontsize=9)
    ax[0, 3].axis("off")
    ax[0, 3].text(0, 0.5, f"{LABEL.get(n, n)}\ntest image {z['image']}\n\nErrors: white = hit,\nmagenta = false positive,"
                  "\ngreen = missed vessel", fontsize=8, va="center")
    for r, (title, tag) in enumerate(VARIANTS, start=1):
        if f"v{r-1}/missing" in z.files:
            ax[r, 0].set_ylabel(title, fontsize=8)
            ax[r, 1].text(0.5, 0.5, "(still training)", ha="center", va="center", fontsize=8)
            continue
        prob, thr = z[f"v{r-1}/prob"].astype(np.float32), float(z[f"v{r-1}/thr"])
        b = prob >= thr
        err = np.zeros(b.shape + (3,), np.float32)
        err[b & gt] = 1
        err[b & ~gt] = (0.85, 0.2, 0.75)
        err[~b & gt] = (0.2, 0.75, 0.3)
        if f"v{r-1}/pre" in z.files:
            ax[r, 0].imshow(z[f"v{r-1}/pre"].astype(np.float32), cmap="gray", vmin=0, vmax=1)
        else:
            ax[r, 0].text(0.5, 0.5, "(no preprocessing net)", ha="center", va="center", fontsize=8)
        ax[r, 1].imshow(prob, cmap="gray", vmin=0, vmax=1)
        ax[r, 2].imshow(b, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax[r, 3].imshow(err, interpolation="nearest")
        dice = 2 * (b & gt).sum() / max(b.sum() + gt.sum(), 1)
        ax[r, 0].set_ylabel(f"{title}\ns = {float(z[f'v{r-1}/s']):.2f}, thr = {thr:.2f}", fontsize=8)
        ax[r, 3].set_title(f"Dice in crop {dice:.2f}", fontsize=8)
    for k, t in enumerate(cols):
        ax[1, k].set_title(t + ("\n" + ax[1, k].get_title() if ax[1, k].get_title() else ""), fontsize=9)
    for a in ax.flat:
        a.set_xticks([]), a.set_yticks([])
        for sp_ in a.spines.values():
            sp_.set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(out_png, dpi=200)
    print("wrote", out_png)


def plot(in_npz, out_png):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    z = np.load(in_npz)
    names = list(z["names"])
    fig, ax = plt.subplots(len(names), len(COLS), figsize=(2.3 * len(COLS), 2.4 * len(names)), squeeze=False)
    for r, n in enumerate(names):
        ax[r, 0].imshow(z[f"{n}/full"].astype(np.float32), cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
        x0, y0, c = z[f"{n}/box"]
        ax[r, 0].add_patch(Rectangle((x0, y0), c, c, fill=False, ec="#e8a33d", lw=1.2))
        inp, pre, fu, unet, gt = z[f"{n}/panels"].astype(np.float32)
        rnd = int(z["round"]) if "round" in z.files else 0
        thr = [json.load(open(os.path.join(REPO, "results", t, f"{n}_r{rnd}.json")))["threshold"] for t in TAGS]
        pan = [inp, pre, fu, (fu >= thr[0]).astype(np.float32), unet, (unet >= thr[1]).astype(np.float32), gt]
        for k, p in enumerate(pan):
            ax[r, k + 1].imshow(p, cmap="gray", vmin=0, vmax=1, interpolation="nearest" if k in (3, 5, 6) else "lanczos")
        ax[r, 0].set_ylabel(LABEL.get(n, n), fontsize=8)
        for a in ax[r]:
            a.set_xticks([]), a.set_yticks([])
            for sp_ in a.spines.values():
                sp_.set_visible(False)
    for k, t in enumerate(COLS):
        ax[0, k].set_title(t, fontsize=9)
    fig.tight_layout(pad=0.3)
    fig.savefig(out_png, dpi=200)
    print("wrote", out_png)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = dict((a[2:].split("=", 1) + [""])[:2] for a in sys.argv[1:] if a.startswith("--"))
    if args[0] == "variants-panels":
        variants_panels(args[1], args[2], int(opt.get("round", 0)))
    elif args[0] == "variants-plot":
        variants_plot(args[1], args[2])
    elif args[0] == "panels":
        panels(args[1], int(opt.get("round", 0)), opt["datasets"].split(",") if opt.get("datasets") else PUBLIC)
    else:
        plot(args[1], args[2])
