#!/usr/bin/env python3
"""Fu et al.'s method (BVM 2020 / dissertation chapter 5), plan 3b: preprocessing U-Net P + Frangi-Net S, trained
end-to-end; Frangi-Net alone; and Fu's module reuse (S taken from a source dataset and frozen, a new P trained).

Models (--model):
  frangi        S alone (8 scales 0.5-4.0), loss = weighted focal + 1 * sum ||w - w_init||^2 over the Hessian kernels
                (dissertation 4.3.2, configuration FN05: focal, weight map, lambda_reg 1, beta and c trainable)
  hybrid        P + S, loss = weighted focal + 0.1 * sum (x_p - x)^2 + 0.2 * sum ||w_P||^2 (dissertation 5.4)
  hybrid_nosim  as hybrid without the similarity term (lambda_s = 0)
  p_only        control without S: P alone, its output taken as the vessel logit; loss = weighted focal + 0.2 * sum
                ||w_P||^2 (no similarity term: the output is not an image)
  --p-base B --p-levels L: size of P (default 16, 2 = Fu's 110 k parameters; 32, 4 = 7.2 M, about our U-Net).
  --frozen-s CKPT: take S (incl. its rescaling head) from a trained hybrid checkpoint, freeze it, train a new P (reuse).
  --n-train K: train on K training images only (drawn with seed = round from the round's training split; validation
               and test unchanged) -- the few-shot conditions of the simulation-to-real test (plan 3b).
  --kernels=exact: Frangi-Net with the sampled analytic Gaussian derivatives instead of Fu's double np.gradient
                   (vessel/franginet.py; a deviation, docs/deviations.md).
  --scale=thin: scale factor s = max(W_REF / w, W_THIN / w10), w10 = 10th percentile of the vessel width along the
                centreline of the round's training labels (2 EDT - 1 at skeleton pixels), W_THIN = 2 px: the thin
                vessels are not shrunk below what the finest Frangi-Net scale resolves (a deviation).
  --scale=max1: s = max(W_REF / w, 1): never downsample (a deviation; downsampling by the mean-width rule, e.g.
                x 0.48 on CHASE, x 0.58 on RECOVERY-FA, takes the 1-2 px vessels below what any Hessian scale resolves).
  Frangi-Net fixes (vessel/franginet.py docstring, docs/deviations.md; each default is Fu's):
  --zero-mean=1      zero-DC Hessian kernels (--zero-mean=Z: only scales sigma <= Z)
  --sigmas=a,b,...   scales of Frangi-Net (default 0.5 ... 4.0)
  --s-pool=lse --s-pool-tau=T   soft maximum over scales (default hard max)
  --s-soft-mask=M    sigmoid polarity mask in units of c (default hard mask)
  --log-c=1          train log c per scale instead of b
  --s-scale-norm=1   divide each scale's vk by its running 99th percentile before the maximum
  --s-scale-weight=1 learned positive weight per scale before the maximum (fast learning-rate group)
  --s-c-mode=image --s-c-q=Q --s-c-mult=M   c per image and scale = M * quantile_Q(S) (Q=1: max; Frangi: M=0.5)
  --s-c-floor=F      with --s-c-mode=image: c >= F * median(S) per scale (noise floor)
  --s-c-mode=first   scikit-image rule: c from the smallest sigma for all scales (use with --s-gamma=0)
  --log-beta=1       train log beta per scale instead of a
  --s-v-transform=log|sqrt  monotone transform of v before the head
  --s-lcn=S          local contrast normalisation of S's input at scale S (e.g. 8)
  --ab-lr=K          learning rate x K for S's a, b and monotone head (they are O(1) and barely move at 5e-5)
  --s-gamma=G        scale normalisation sigma^(2 G) (Fu: G = 1)
  --fixed-kernels=1  Hessian kernels not trained (only a, b and the head of S)
  --c0=C --beta0=B   initial Frangi c and beta of every scale (Fu: c = 1, beta = 0.5); --c0=auto: per-scale c from
                     the training images (FrangiNet.calibrate_c, label-free)
  --s-range=pm1      S works on 2 x - 1 (Fu's capsule range) instead of x in [0, 1]
  --s-pad=reflect    reflect padding for the Hessian convolutions (Fu: zero padding)
  --p-out=tanh       P + S: bound P's output to (-1, 1) (Fu: linear)
  --fov-fill=1       replace the image outside the eroded FOV by the nearest FOV value (no step edge at the rim)
  --p-res=R|auto     P + S: P and S's fine scales (sigma <= --fine-max, default 1.0) on a grid R times finer than S's
                     (auto: R = 2 if the scale factor is <= 0.75, else 1); patches keep their field of view
  --fov-fill=2       ... by a smooth push-pull extrapolation instead (no radial streaks outside the FOV); options:
  --fov-blend=W      within W model-grid px outside the FOV fade from a near-rim continuation into the smooth fill
  --fov-near=mirror  that continuation is the inside mirrored across the rim (default: nearest FOV value)
  --fov-noise=1      add noise with the local high-pass std of the inside to the smooth fill
  --fov-erode=E      erode the FOV by max(3 original px, E model-grid px) before filling (past the bright rim ring)
  --loss-margin=W    the segmentation loss also covers W model-grid px of background outside the FOV
  --pred-margin=M    pad whole images by M px of reflected context before prediction (P's zero padding at the
                     image border otherwise draws a frame; training patches never contain an image border)
  --fov-flat=F       fade the smooth fill to a constant over F model-grid px (flat image border)
  --p-hf=conv|gain   P + S: full-resolution high-frequency path added to P's output (default none)
  --aa=0             no anti-aliasing filter when downsampling by the scale factor (default on)
  --warp=bicubic|nearest --shear=S   interpolation of the rotation/shear augmentation (Fu: bilinear) and shear range
  --scale=F          fixed scale factor F (besides mean / thin / max1)
  --lambda-sim-vessel=L   P + S: similarity term restricted to labelled vessel pixels (default 0)
  --weight-orig=1    pixel weights from the vessel width at original resolution, then resampled (on the model grid
                     the width at a centreline is >= 2 px, so the weight cap never acts)
  --noise=S          std of the Gaussian noise augmentation (Fu: 0.08 = 8 % of the maximum intensity). Thin CHASE
                     vessels have a contrast of about 0.04 on the model grid, i.e. half the noise std.
  --p-residual=1     P + S: P's output is x + P(x), P starts as the identity
  --lambda-s=L       weight of the similarity term (Fu: 0.1)
  --p-lr=K           P + S: learning rate x K for the preprocessing net (Fu: 1, i.e. 5e-5). At 5e-5 P needs
                     far more than 400 steps to reach the image level on dark images (RECOVERY-FA19: mean |P(x) - x|
                     0.67 after 400 steps on the similarity term alone; 0.02 at 1e-3), and the focal term then
                     drives it to blobs; with x20 P learns a contrast-boosting output.
  --sim-warmup=N     P + S: first N steps on the similarity term alone (S not updated): P reaches the identity
  --lambda-s-sched=const|lin|cos|exp, --lambda-s-start=A, --lambda-s-end=B, --lambda-s-steps=T: after the warm-up,
                     lambda_s goes from A to B over T steps (then stays at B); default constant --lambda-s
  --sim-target=R     adaptive lambda_s: each step lambda_s *= exp(--sim-eta (r / R - 1)), r = mean squared
                     similarity residual per FOV pixel (constraint r ~ R, Lagrange-multiplier style); start A
  --sim-space=bands  similarity on a difference-of-Gaussians pyramid at Frangi-Net's sigmas (x p_res on the fine
                     grid), each band normalised by the input's energy in that band (vessel/simloss.py);
                     --sim-band-weights=w0,...,wK optional per-band factors (finest first, low pass last)
  --sim-space=frangi Fu's pixel sum + --sim-frangi-weight (1) x Frangi-feature identity: per-scale vesselness of a
                     frozen copy of the calibrated Frangi-Net on P's output vs on the input, each scale normalised by
                     the input's response energy (no gradient into Frangi-Net through this term)
  --sim-space=frangi1  the same, one-sided: only loss of vesselness is penalised (P may enhance, not erase)
  --sim-space=vweight  pixel sum weighted by 1 + --sim-beta (10) x V(x), V = the frozen Frangi-Net's normalised
                     multiscale vesselness of the input
  --sim-outside=W    add W x the pixel identity outside the FOV (default 0: the similarity acts inside the FOV only;
                     without --p-residual P's output there is otherwise unconstrained)
  --s-warmup=N       P + S: S's trainable parameters frozen for the first N steps (P learns to feed S first)
  --s-head=monotone  head with a positive gain from vesselness to the vessel logit (Fu: two-class 1x1 head)
  --reg-s=L          P + S: add L * sum ||w - w_init||^2 over S's Hessian kernels (Fu's frangi-alone regulariser)
  nnU-Net's training recipe (Isensee et al. 2021; nnU-Net v2 defaults), each switch on its own:
  --schedule=poly --steps=N   fixed N steps, learning rate x (1 - step / N)^0.9, the final weights are evaluated (no
                     early stopping; validation loss still logged). Default N = 12000, the length of the early-stopped
                     v6 runs (best step + 20 evaluations of patience).
  --aug=nnunet       nnU-Net's 2-D augmentation instead of Fu's: rotation (p 0.2, any angle), scaling (p 0.2, 0.7-1.4),
                     mirroring (p 0.5 per axis); Gaussian noise (p 0.1, variance U(0, 0.1) x the patch variance), blur
                     (p 0.2, sigma 0.5-1 px of S's grid), brightness x U(0.75, 1.25) (p 0.15), contrast (p 0.15),
                     low resolution (p 0.25, zoom 0.5-1), inverted gamma (p 0.1) and gamma (p 0.3, 0.7-1.5). No shear,
                     no Fu noise.
  --loss=dicece      cross-entropy + soft Dice (batch Dice over the FOV) instead of Fu's weighted focal loss; scaled by
                     the number of FOV pixels so that its weight against the sums of the other terms stays per pixel.
  --tta=mirror       predictions averaged over the 4 mirrorings (validation and test).
  --seed N: training seed (initialisation, patches, augmentation; default = round). Split and --n-train draw stay
            those of the round. Used to restart runs that never left the starting plateau (scripts/plateau_restarts.py).
Fu's settings: patches 168 x 168, batch 50; augmentation rotation up to 30 degrees, shear up to 30 %, Gaussian noise
8 % of the maximum intensity; Adam (0.9, 0.999), learning rate 5e-5, decayed (x 0.9) every 10k steps; focal loss
alpha 0.9, gamma 2; pixel weight 1 on background and min(5, max(1, 1 / (0.18 d))) on vessels, d = local vessel
diameter (dissertation eq. 3.1; the cap 5 is the maximum of the weight maps shipped in Fu's capsule). The sums run over
all FOV pixels of the batch, as written in Fu's objective.
Input: polarity-canonical image (plan section 1) resampled by the oracle scale factor s = W_REF / w (plan section 1;
Fu resampled HRF x 0.25 to DRIVE's vessel scale for the same reason); predictions are resized back and evaluated on
the original grid. Early stopping on the validation loss (every 500 steps, stop after 20 evaluations without
improvement), the method's own rule; no step or time cap. Round k (plan section 2): seed k, fold k where
cross-validated.
Writes results/step1b/<tag>/<dataset>_r<k>.json and _test.csv; checkpoints under /cluster/maier/vessel_runs/step1b.
Usage: train_hybrid.py DATASET ROUND --model=frangi|hybrid|hybrid_nosim|p_only [--frozen-s=CKPT --tag=NAME --after=FILE
       --n-train=K --seed=N --p-base=B --p-levels=L --kernels=exact --scale=thin]
"""
import csv, json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.transform import rescale, resize

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from vessel.data import DATASETS, fov_fill, load, split
from vessel.franginet import FrangiNet, Pipeline, POnly
from vessel.metrics import KEYS, WIDTH_NAMES, best_threshold, hist, image_metrics, width_recall
from vessel.models import predict
from vessel.provenance import CODE_VERSION

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opt = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
name, rnd, model_kind = args[0], int(args[1]), opt["model"]
frozen = opt.get("frozen-s")
tag = opt.get("tag", model_kind)
P_BASE, P_LEVELS = int(opt.get("p-base", 16)), int(opt.get("p-levels", 2))
KERNELS, SCALE_RULE = opt.get("kernels", "fu"), opt.get("scale", "mean")
ZM = opt.get("zero-mean", "0")
S_OPTIONS = dict(zero_mean=True if ZM == "1" else (False if ZM == "0" else float(ZM)),
                 gamma=float(opt.get("s-gamma", 1)), train_kernels=opt.get("fixed-kernels", "0") != "1",
                 c0=(opt["c0"] if opt.get("c0") == "auto" else float(opt["c0"])) if "c0" in opt else None,
                 beta0=float(opt["beta0"]) if "beta0" in opt else None,
                 in_range=opt.get("s-range", "01"), padding=opt.get("s-pad", "zeros"),
                 head=opt.get("s-head", "fu"), lcn=float(opt.get("s-lcn", 0)),
                 pool=opt.get("s-pool", "max"), pool_tau=float(opt.get("s-pool-tau", 0.05)),
                 soft_mask=float(opt.get("s-soft-mask", 0)), log_c=opt.get("log-c", "0") == "1",
                 scale_norm=opt.get("s-scale-norm", "0") == "1", scale_weight=opt.get("s-scale-weight", "0") == "1",
                 v_transform=opt.get("s-v-transform", "none"), c_mode=opt.get("s-c-mode", "param"),
                 c_q=float(opt.get("s-c-q", 1.0)), c_mult=float(opt.get("s-c-mult", 0.5)),
                 log_beta=opt.get("log-beta", "0") == "1", c_floor=float(opt.get("s-c-floor", 0)))
AB_LR = float(opt.get("ab-lr", 1))
LAMBDA_REG_S = float(opt.get("reg-s", 0))
P_OUT = opt.get("p-out", "linear")
P_RES_OPT, FINE_MAX = opt.get("p-res", "1"), float(opt.get("fine-max", 1.0))
P_RES = 1  # set after the scale factor is known
FOV_FILL = int(opt.get("fov-fill", "0"))  # 0 off, 1 nearest value, 2 smooth push-pull extrapolation
FOV_BLEND, FOV_NEAR = float(opt.get("fov-blend", 0)), opt.get("fov-near", "nearest")  # mode-2 options, model-grid px
FOV_NOISE, FOV_FLAT = opt.get("fov-noise", "0") == "1", float(opt.get("fov-flat", 0))
FOV_ERODE = float(opt.get("fov-erode", 0))  # model-grid px; 0: 3 original px
LOSS_MARGIN = int(opt.get("loss-margin", 0))  # model-grid px of background outside the FOV included in the loss
PRED_MARGIN = int(opt.get("pred-margin", 0))  # input px of reflect context around whole images at prediction
NOISE = float(opt.get("noise", 0.08))
AA = opt.get("aa", "1") == "1"
WEIGHT_ORIG = opt.get("weight-orig", "0") == "1"
LAMBDA_SV = float(opt.get("lambda-sim-vessel", 0))
WARP, SHEAR = opt.get("warp", "bilinear"), float(opt.get("shear", 0.3))
SIGMAS = tuple(float(v) for v in opt["sigmas"].split(",")) if "sigmas" in opt else None
P_RESIDUAL = opt.get("p-residual", "0") == "1"
S_WARMUP = int(opt.get("s-warmup", 0))
# similarity schedule (hybrid): identity phase, then lambda_s(t) annealed to a floor or adapted to a target
SIM_WARMUP = int(opt.get("sim-warmup", 0))  # first N steps: similarity term only, S not updated
LS_SCHED = opt.get("lambda-s-sched", "const")  # const | lin | cos | exp
LS_START, LS_END = float(opt.get("lambda-s-start", opt.get("lambda-s", 0.1))), float(opt.get("lambda-s-end", opt.get("lambda-s", 0.1)))
LS_STEPS = int(opt.get("lambda-s-steps", 1000))  # anneal length after the warm-up
SIM_SPACE = opt.get("sim-space", "pixel")  # pixel (Fu) | bands | frangi | frangi1 | vweight (vessel/simloss.py)
SIM_MU, SIM_BETA = float(opt.get("sim-frangi-weight", 1.0)), float(opt.get("sim-beta", 10.0))
SIM_OUT = float(opt.get("sim-outside", 0.0))  # weight of the pixel identity outside the FOV (no loss acts there otherwise)
SIM_BW = [float(v) for v in opt["sim-band-weights"].split(",")] if "sim-band-weights" in opt else None
SIM_TARGET, SIM_ETA = float(opt.get("sim-target", 0)), float(opt.get("sim-eta", 0.02))  # adaptive lambda_s
OUT = os.path.join(REPO, "results", "step1b", tag)
RUNS = f"/cluster/maier/vessel_runs/step1b/{tag}/{name}_r{rnd}"
os.makedirs(OUT, exist_ok=True)
os.makedirs(RUNS, exist_ok=True)
PATCH, BATCH, EVAL_EVERY, PATIENCE = 168, 50, 500, 20
EVAL_EVERY, MAX_STEPS = int(opt.get("eval-every", EVAL_EVERY)), int(opt.get("max-steps", 10 ** 9))  # smoke tests only
LR, DECAY, DECAY_STEPS = 5e-5, 0.9, 10000
SCHEDULE, AUG, LOSS, TTA = opt.get("schedule", "es"), opt.get("aug", "fu"), opt.get("loss", "focal"), opt.get("tta", "none")
N_STEPS = int(opt.get("steps", 12000))
assert SCHEDULE in ("es", "poly") and AUG in ("fu", "nnunet") and LOSS in ("focal", "dicece") and TTA in ("none", "mirror")
ALPHA, GAMMA, LAMBDA_S, LAMBDA_U, LAMBDA_REG = 0.9, 2.0, float(opt.get("lambda-s", 0.1)), 0.2, 1.0
W_REF, W_THIN = 3.0, 2.0
WIDTH_FROM = {"cornea_fau": "ccm"}  # tracings carry no width (as in frangi_transfer.py)

seed = int(opt.get("seed", rnd))
torch.manual_seed(seed)
rng = np.random.default_rng(seed)
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def wait_for(path):
    while not os.path.exists(path):
        time.sleep(60)


if "after" in opt:  # reuse: start once the source run has finished (queue order is not a dependency)
    wait_for(opt["after"])
src = WIDTH_FROM.get(name, name)
wait_for(os.path.join(REPO, "results", "stats", f"{src}.json"))
width = json.load(open(os.path.join(REPO, "results", "stats", f"{src}.json")))["width_train_px"]["area_over_length"]
S_FACTOR = W_REF / width


def weight_map(lab):
    """Fu's eq. 3.1: 1 on background, min(5, max(1, 1/(0.18 d))) on vessels, d = diameter at the nearest centreline."""
    lab = lab > 0
    w = np.ones(lab.shape, np.float32)
    if not lab.any():
        return w
    sk = skeletonize(lab)
    dist = ndi.distance_transform_edt(lab)
    _, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
    d = 2 * dist[iy, ix]
    w[lab] = np.clip(1 / (0.18 * np.maximum(d[lab], 1e-3)), 1, 5)
    return w


def prepared(i, keep_orig=True):
    """keep_orig: also keep the original-grid label and FOV (needed to evaluate; not for training images)."""
    d = load(name, i)
    x = fov_fill(d["canon"], d["fov"], erode=max(3, round(FOV_ERODE / S_FACTOR)), mode=FOV_FILL, blend_out=FOV_BLEND / S_FACTOR, near=FOV_NEAR, noise=FOV_NOISE,
                 flat=FOV_FLAT / S_FACTOR) if FOV_FILL else d["canon"]
    if P_RES > 1:  # x on the fine grid (scale S_FACTOR * P_RES), labels / weights on S's grid
        x = rescale(x, S_FACTOR * P_RES, order=1, anti_aliasing=S_FACTOR * P_RES < 1 and AA,
                    preserve_range=True).astype(np.float32)
        x = x[:x.shape[0] // P_RES * P_RES, :x.shape[1] // P_RES * P_RES]
        gs = (x.shape[0] // P_RES, x.shape[1] // P_RES)
        lab = resize(d["label"].astype(np.float32), gs, order=1) > 0.5
        fov = resize(d["fov"].astype(np.float32), gs, order=0) > 0.5
    elif S_FACTOR != 1:
        x = rescale(x, S_FACTOR, order=1, anti_aliasing=S_FACTOR < 1 and AA, preserve_range=True).astype(np.float32)
        lab = resize(d["label"].astype(np.float32), x.shape, order=1) > 0.5
        fov = resize(d["fov"].astype(np.float32), x.shape, order=0) > 0.5
    else:
        lab, fov = d["label"] > 0, d["fov"] > 0
    # y and m are 0/1 and stored as uint8 (lossless; converted in batch()) to keep large datasets in memory
    wm = weight_map(lab)
    if WEIGHT_ORIG and S_FACTOR != 1:  # weights from the vessel width at original resolution, then resampled
        wm = resize(weight_map(d["label"] > 0), lab.shape, order=1, preserve_range=True).astype(np.float32)
    if LOSS_MARGIN:  # outside the FOV there are no vessels: a band of background pixels enters the loss
        from scipy import ndimage as ndi
        fov = ndi.binary_dilation(fov, iterations=LOSS_MARGIN)
    out = dict(x=x, y=lab.astype(np.uint8), m=fov.astype(np.uint8), w=wm, shape=lab.shape)
    if keep_orig:
        out["orig"] = {k: d[k] for k in ("label", "fov")}
    H, W = lab.shape
    ph, pw = max(0, PATCH - H), max(0, PATCH - W)
    if ph or pw:
        for k in ("x", "y", "m", "w"):
            f = P_RES if k == "x" else 1
            out[k] = np.pad(out[k], ((0, ph * f), (0, pw * f)), mode="reflect" if k == "x" else "constant")
    return out


sp = split(name, rnd)
if "n-train" in opt:
    sp = dict(sp, train=sorted(np.random.default_rng(rnd).choice(sp["train"], int(opt["n-train"]), replace=False)))
W10 = None
if SCALE_RULE == "thin":
    ws = []
    for i in sp["train"]:
        lab = load(name, i)["label"] > 0
        ws.append(2 * ndi.distance_transform_edt(lab)[skeletonize(lab)] - 1)
    W10 = float(np.percentile(np.concatenate(ws), 10))
    S_FACTOR = max(S_FACTOR, W_THIN / W10)
elif SCALE_RULE == "max1":
    S_FACTOR = max(S_FACTOR, 1.0)
elif SCALE_RULE not in ("mean", "thin", "max1"):
    S_FACTOR = float(SCALE_RULE)  # --scale=F: fixed scale factor
print(f"scale factor {S_FACTOR:.3f} ({SCALE_RULE}; mean width {width:.2f}, w10 {W10}) kernels {KERNELS} "
      f"S options {S_OPTIONS} reg-s {LAMBDA_REG_S}", flush=True)
if model_kind not in ("frangi", "p_only"):
    P_RES = (2 if S_FACTOR <= 0.75 else 1) if P_RES_OPT == "auto" else int(P_RES_OPT)
print(f"p-res {P_RES} (fine scales sigma <= {FINE_MAX})" if P_RES > 1 else "p-res 1", flush=True)
train = [prepared(i, keep_orig=False) for i in sp["train"]]
val = [prepared(i) for i in sp["val"]]


def batch():
    """Random 168^2 patches, then Fu's augmentation on the GPU: rotation <= 30 deg, shear <= 30 %, noise 8 %.
    With --p-res the image patch is P_RES x 168 on the fine grid (same field of view); the same affine map warps both."""
    xs, rs = [], []
    for _ in range(BATCH):
        d = train[rng.integers(len(train))]
        H, W = d["y"].shape
        y0, x0 = rng.integers(H - PATCH + 1), rng.integers(W - PATCH + 1)
        R = P_RES
        xs.append(d["x"][y0 * R:(y0 + PATCH) * R, x0 * R:(x0 + PATCH) * R].astype(np.float32))
        rs.append(np.stack([d[k][y0:y0 + PATCH, x0:x0 + PATCH].astype(np.float32) for k in ("y", "m", "w")]))
    t = torch.from_numpy(np.stack(xs))[:, None].to(dev)
    tr = torch.from_numpy(np.stack(rs)).to(dev)
    if AUG == "nnunet":
        return nnunet_aug(t, tr)
    ang = torch.from_numpy(rng.uniform(-math.pi / 6, math.pi / 6, BATCH)).float().to(dev)
    sh = torch.from_numpy(rng.uniform(-SHEAR, SHEAR, BATCH)).float().to(dev)
    A = torch.zeros(BATCH, 2, 3, device=dev)
    A[:, 0, 0], A[:, 0, 1] = torch.cos(ang), -torch.sin(ang) + sh * torch.cos(ang)
    A[:, 1, 0], A[:, 1, 1] = torch.sin(ang), torch.cos(ang) + sh * torch.sin(ang)
    img = F.grid_sample(t, F.affine_grid(A, t.shape, align_corners=False), mode=WARP, padding_mode="reflection",
                        align_corners=False)
    rest = F.grid_sample(tr, F.affine_grid(A, tr.shape, align_corners=False), mode="nearest", padding_mode="zeros",
                         align_corners=False)
    img = (img + NOISE * torch.randn_like(img)).clamp(0, 1)
    return img, rest[:, 0:1], rest[:, 1:2], rest[:, 2:3]


def _u(lo, hi, n=BATCH):
    return torch.from_numpy(rng.uniform(lo, hi, n)).float().to(dev)


def _p(prob, n=BATCH):
    return torch.from_numpy(rng.random(n) < prob).to(dev)


def _blur(x, sig):
    """Separable Gaussian blur of one sample [1, 1, h, w] (reflect padding)."""
    r = max(1, int(math.ceil(3 * sig)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device).float() / sig) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def nnunet_aug(t, tr):
    """nnU-Net v2's default 2-D training augmentation (nnUNetTrainer.get_training_transforms), on the GPU."""
    n = t.shape[0]
    ang = torch.where(_p(0.2), _u(-math.pi, math.pi), torch.zeros(n, device=dev))
    sc = torch.where(_p(0.2), _u(0.7, 1.4), torch.ones(n, device=dev))
    fx, fy = 1 - 2 * _p(0.5).float(), 1 - 2 * _p(0.5).float()
    A = torch.zeros(n, 2, 3, device=dev)
    A[:, 0, 0], A[:, 0, 1] = torch.cos(ang) * sc * fx, -torch.sin(ang) * sc * fy
    A[:, 1, 0], A[:, 1, 1] = torch.sin(ang) * sc * fx, torch.cos(ang) * sc * fy
    img = F.grid_sample(t, F.affine_grid(A, t.shape, align_corners=False), mode=WARP, padding_mode="reflection",
                        align_corners=False)
    rest = F.grid_sample(tr, F.affine_grid(A, tr.shape, align_corners=False), mode="nearest", padding_mode="zeros",
                         align_corners=False)
    img = img.clone()
    std = img.flatten(1).std(1).view(n, 1, 1, 1)
    sel = _p(0.1).view(n, 1, 1, 1)  # Gaussian noise
    img = torch.where(sel, img + torch.randn_like(img) * std * _u(0, 0.1).sqrt().view(n, 1, 1, 1), img)
    for i in torch.nonzero(_p(0.2)).flatten().tolist():  # blur (sigma in px of S's grid)
        img[i:i + 1] = _blur(img[i:i + 1], float(rng.uniform(0.5, 1.0)) * P_RES)
    img = torch.where(_p(0.15).view(n, 1, 1, 1), img * _u(0.75, 1.25).view(n, 1, 1, 1), img)  # brightness
    sel, f = _p(0.15).view(n, 1, 1, 1), _u(0.75, 1.25).view(n, 1, 1, 1)  # contrast (range kept)
    mu, lo, hi = img.mean((2, 3), keepdim=True), img.amin((2, 3), keepdim=True), img.amax((2, 3), keepdim=True)
    img = torch.where(sel, torch.maximum(torch.minimum((img - mu) * f + mu, hi), lo), img)
    h, w = img.shape[-2:]
    for i in torch.nonzero(_p(0.25)).flatten().tolist():  # simulated low resolution
        z = float(rng.uniform(0.5, 1.0))
        lo_ = F.interpolate(img[i:i + 1], size=(max(1, round(h * z)), max(1, round(w * z))), mode="nearest")
        img[i:i + 1] = F.interpolate(lo_, size=(h, w), mode="bicubic", align_corners=False)
    for prob, inv in ((0.1, True), (0.3, False)):  # gamma (inverted, then plain), mean and std retained
        for i in torch.nonzero(_p(prob)).flatten().tolist():
            g = float(rng.uniform(0.7, 1.0) if rng.random() < 0.5 else rng.uniform(1.0, 1.5))
            x = 1 - img[i:i + 1] if inv else img[i:i + 1]
            m0, s0 = x.mean(), x.std()
            a, b = x.min(), x.max()
            x = ((x - a) / (b - a).clamp_min(1e-7)) ** g * (b - a) + a
            x = (x - x.mean()) / x.std().clamp_min(1e-7) * s0 + m0
            img[i:i + 1] = 1 - x if inv else x
    return img.clamp(0, 1), rest[:, 0:1], rest[:, 1:2], rest[:, 2:3]


def focal(logit, y):
    """Fu's focal_loss (capsule FrangiNet_loss.py) on the vessel logit."""
    p = torch.sigmoid(logit)
    return (-ALPHA * ((y - p) * y) ** GAMMA * torch.log(p.clamp(1e-8, 1)) * y
            - (1 - ALPHA) * (p * (1 - y)) ** GAMMA * torch.log((1 - p).clamp(1e-8, 1)) * (1 - y))


def seg_loss(logit, y, w, m):
    """Segmentation term: Fu's weighted focal sum, or (--loss=dicece) nnU-Net's CE + batch soft Dice over the FOV,
    times the number of FOV pixels (same scale as a per-pixel sum)."""
    if LOSS == "focal":
        return (focal(logit, y) * w * m).sum()
    n = m.sum().clamp_min(1)
    ce = (F.binary_cross_entropy_with_logits(logit, y, reduction="none") * m).sum() / n
    p = torch.sigmoid(logit) * m
    dice = (2 * (p * y).sum() + 1e-5) / (p.sum() + (y * m).sum() + 1e-5)
    return (ce + 1 - dice) * n


if model_kind == "frangi":
    model = FrangiNet(kernels=KERNELS, **(dict(sigmas=SIGMAS) if SIGMAS else {}), **S_OPTIONS).to(dev)
    init = [k.detach().clone() for k in model.kernels]
elif model_kind == "p_only":
    model = POnly(P_BASE, P_LEVELS).to(dev)
else:
    model = Pipeline(p_base=P_BASE, p_levels=P_LEVELS, kernels=KERNELS, p_out=P_OUT, p_res=P_RES, fine_max=FINE_MAX, **(dict(sigmas=SIGMAS) if SIGMAS else {}),
                     p_residual=P_RESIDUAL, p_hf=opt.get("p-hf", "none"), **S_OPTIONS).to(dev)
    init = [k.detach().clone() for k in model.S.kernels]
    if frozen:
        state = torch.load(frozen, map_location=dev)
        model.S.load_state_dict({k[2:]: v for k, v in state.items() if k.startswith("S.")})
        for p in model.S.parameters():
            p.requires_grad_(False)
if S_OPTIONS["c0"] == "auto" and not frozen and model_kind != "p_only":
    S_ = model if model_kind == "frangi" else model.S
    print("calibrated c per scale", [round(c, 4) for c in (S_.calibrate_c([d["x"] for d in train[:20]]) if P_RES == 1 else S_.calibrate_c(
        [d["x"].reshape(d["x"].shape[0] // P_RES, P_RES, d["x"].shape[1] // P_RES, P_RES).mean((1, 3)) for d in train[:20]],
        images_hi=[d["x"] for d in train[:20]]))], flush=True)
S_REF = None
if model_kind == "hybrid" and SIM_SPACE in ("frangi", "frangi1", "vweight"):
    import copy
    S_REF = copy.deepcopy(model.S).eval()  # frozen calibrated Frangi-Net: reference for the similarity term
    for p_ in S_REF.parameters():
        p_.requires_grad_(False)
params = [p for p in model.parameters() if p.requires_grad]
fast = [p for n, p in model.named_parameters() if p.requires_grad and n.split(".")[-1] in ("a", "b", "logc", "logbeta", "omega", "gain", "offset")]
slow = [p for p in params if all(p is not q for q in fast)]
P_LR = float(opt.get("p-lr", 1))
pnet = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("P.")]
slow = [p for p in slow if all(p is not q for q in pnet)]
model.pred_margin = PRED_MARGIN  # read by vessel.models.predict
optim = torch.optim.Adam([dict(params=slow)] + ([dict(params=fast, lr=LR * AB_LR)] if fast else []) +
                         ([dict(params=pnet, lr=LR * P_LR)] if pnet else []), lr=LR, betas=(0.9, 0.999))
sched = torch.optim.lr_scheduler.StepLR(optim, DECAY_STEPS, DECAY) if SCHEDULE == "es" else \
    torch.optim.lr_scheduler.LambdaLR(optim, lambda s_: (1 - min(s_, N_STEPS) / N_STEPS) ** 0.9)


def pred(m_, x):
    """predict(), averaged over the 4 mirrorings with --tta=mirror (x is cropped to a multiple of p_res)."""
    if TTA == "none":
        return predict(m_, x, dev)
    out = 0
    for ax in ((), (0,), (1,), (0, 1)):
        out = out + np.flip(predict(m_, np.ascontiguousarray(np.flip(x, ax)), dev), ax)
    return out / 4


def _on(mask, like):
    """A model-grid mask on the grid of `like` (the fine grid with --p-res)."""
    if mask.shape[-1] == like.shape[-1]:
        return mask
    return F.interpolate(mask, size=like.shape[-2:], mode="nearest")


lam_s = LS_START if (LS_SCHED != "const" or SIM_TARGET) else LAMBDA_S
sim_r = float("nan")  # last mean squared similarity residual per FOV pixel


def lambda_s_at(step):
    """Scheduled lambda_s after the warm-up (the adaptive rule updates lam_s in the loop instead)."""
    if LS_SCHED == "const":
        return LAMBDA_S
    t = min(max(step - SIM_WARMUP, 0) / max(LS_STEPS, 1), 1.0)
    if LS_SCHED == "lin":
        return LS_START + (LS_END - LS_START) * t
    if LS_SCHED == "cos":
        return LS_END + (LS_START - LS_END) * 0.5 * (1 + math.cos(math.pi * t))
    return LS_START * (LS_END / LS_START) ** t  # exp


sim_bands = []  # last per-band relative residuals (--sim-space=bands)


def sim_term(pre, xin, mask):
    """Similarity sum over the FOV pixels (divided by p_res^2: weight per model-grid pixel). pixel: Fu's
    sum (P(x) - x)^2; bands: band-normalised difference-of-Gaussians pyramid at Frangi-Net's scales."""
    global sim_bands
    if SIM_SPACE in ("frangi", "frangi1", "vweight"):
        from vessel.simloss import frangi_similarity, frangi_weight
        mS = F.avg_pool2d(mask, P_RES) if P_RES > 1 else mask  # mask on S's grid
        if SIM_SPACE == "vweight":
            V = _on(frangi_weight(S_REF, (xin + 1) / 2, P_RES), pre)
            return (((pre - xin) ** 2) / P_RES ** 2 * mask * (1 + SIM_BETA * V)).sum()
        fl, sim_bands = frangi_similarity(S_REF, (pre + 1) / 2, (xin + 1) / 2, (mS > 0.5).float(), P_RES,
                                          one_sided=SIM_SPACE == "frangi1")
        return (((pre - xin) ** 2) / P_RES ** 2 * mask).sum() + SIM_MU * fl
    if SIM_SPACE == "bands":
        from vessel.simloss import band_similarity
        loss, sim_bands = band_similarity(pre, xin, mask, [s_ * P_RES for s_ in model.S.sigmas], SIM_BW)
        return loss / P_RES ** 2
    return (((pre - xin) ** 2) / P_RES ** 2 * mask).sum()


def objective(x, y, m, w, warm=False):
    if model_kind == "frangi":
        logit = model(x)
        reg = LAMBDA_REG * sum(((k - k0) ** 2).sum() for k, k0 in zip(model.kernels, init))
        return seg_loss(logit, y, w, m) + reg
    if model_kind == "p_only":
        logit, pre = model(x), None
    else:
        logit, pre = model(x, return_pre=True)
    loss = seg_loss(logit, y, w, m) + LAMBDA_U * sum((p ** 2).sum() for n, p in model.P.named_parameters()
                                                            if p.dim() > 1)
    if model_kind == "hybrid":
        global sim_r
        # pre and x are on the input grid (the fine grid with --p-res: the sum is divided by p_res^2, so that the
        # term keeps its weight per model-grid pixel relative to the focal loss)
        sq = (pre - (2 * x - 1)) ** 2 / P_RES ** 2
        mm = _on(m, pre)
        sim = sim_term(pre, 2 * x - 1, mm)
        if SIM_OUT:  # without the residual nothing ties P's output to the fill outside the FOV: identity there too
            sim = sim + SIM_OUT * (sq * (1 - mm)).sum()
        sim_r = float(((pre.detach() - (2 * x - 1)) ** 2 * mm).sum() / mm.sum().clamp_min(1))
        if warm:  # identity phase: similarity (and P's weight decay) only
            return sim + LAMBDA_U * sum((p ** 2).sum() for n, p in model.P.named_parameters() if p.dim() > 1)
        loss = loss + lam_s * sim
        if LAMBDA_SV:  # identity loss on labelled vessel pixels only: keep vessel contrast, background may change
            loss = loss + LAMBDA_SV * (sq * _on(m * y, pre)).sum()
    if LAMBDA_REG_S and model_kind not in ("p_only", "frangi") and not frozen:
        loss = loss + LAMBDA_REG_S * sum(((k - k0) ** 2).sum() for k, k0 in zip(model.S.kernels, init))
    return loss


def set_train():
    model.train()
    if frozen:
        model.S.eval()  # frozen module: BatchNorm statistics stay those of the source


@torch.no_grad()
def val_loss():
    """Mean per-pixel segmentation loss over all validation FOV pixels (the early-stopping criterion; with
    --loss=dicece the Dice part per image)."""
    model.eval()
    tot, n = 0.0, 0.0
    for d in val:
        p = torch.from_numpy(pred(model, d["x"]).copy()).clamp(1e-6, 1 - 1e-6)
        logit = torch.log(p / (1 - p))
        y, m, w = (torch.from_numpy(d[k].astype(np.float32)) for k in ("y", "m", "w"))
        tot += float(seg_loss(logit, y, w, m))
        n += float(m.sum())
    set_train()
    return tot / max(n, 1)


set_train()
best, since, step, t0, history = float("inf"), 0, 0, time.time(), []
EVAL_ONLY = opt.get("eval-only") == "1"  # evaluate the saved best.pt only (no training, results JSON/CSV untouched)
while not EVAL_ONLY and (since < PATIENCE if SCHEDULE == "es" else step < N_STEPS) and step < MAX_STEPS:
    for _ in range(EVAL_EVERY if SCHEDULE == "es" else min(EVAL_EVERY, N_STEPS - step)):
        warm = step < SIM_WARMUP and model_kind == "hybrid"
        if not warm and not SIM_TARGET:
            lam_s = lambda_s_at(step)
        loss = objective(*batch(), warm=warm)
        optim.zero_grad()
        loss.backward()
        if warm:
            for p in model.S.parameters():
                p.grad = None
        elif SIM_TARGET and model_kind == "hybrid":  # constraint r ~ SIM_TARGET
            lam_s = float(np.clip(lam_s * math.exp(SIM_ETA * (sim_r / SIM_TARGET - 1)), 1e-4, 1e3))
        if step < S_WARMUP and model_kind != "frangi" and not frozen:
            for p in model.S.parameters():
                p.grad = None
        optim.step()
        sched.step()
        step += 1
    vl = val_loss()
    history.append((step, vl, lam_s, sim_r) + ((tuple(round(v, 5) for v in sim_bands),) if sim_bands else ()))
    if vl < best:
        best, since = vl, 0
        torch.save(model.state_dict(), f"{RUNS}/best.pt")
    else:
        since += 1
    print(f"step {step} val_loss {vl:.5f} best {best:.5f} lr {optim.param_groups[0]['lr']:.1e} lambda_s {lam_s:.4g} "
          f"sim residual {sim_r:.4g}", flush=True)

if SCHEDULE == "poly" and not EVAL_ONLY:  # fixed schedule: the final weights are the model
    torch.save(model.state_dict(), f"{RUNS}/best.pt")
model.load_state_dict(torch.load(f"{RUNS}/best.pt", map_location=dev))
model.eval()


def full(d):
    """Probability on the original grid of the image (crop the patch padding, undo the scale factor)."""
    h, w = d["shape"]
    p = pred(model, d["x"])[:h, :w]
    if p.shape != d["orig"]["label"].shape:
        p = resize(p, d["orig"]["label"].shape, order=1, preserve_range=True)
    return p.astype(np.float32)


class _PreView:
    """The preprocessing net's output (on the input grid) through predict's tiling and margin: predict applies a
    sigmoid, so the view returns the output itself and pre_map inverts the sigmoid."""

    def __init__(self, m):
        self.m, self.mult, self.out_div, self.pred_margin = m, m.mult, 1, getattr(m, "pred_margin", 0)

    def __call__(self, x):
        pre = self.m(x, return_pre=True)[1]
        if pre.shape[-1] != x.shape[-1]:  # p-res > 1: the preprocessing net runs at p-res times the model grid
            pre = torch.nn.functional.avg_pool2d(pre, pre.shape[-1] // x.shape[-1])
        return pre / PRE_SCALE  # predict applies a sigmoid: scaled so that large values do not saturate in float32


PRE_SCALE = 16.0


def pre_map(x):
    p = np.clip(pred(_PreView(model), x).astype(np.float64), 1e-7, 1 - 1e-7)
    return (PRE_SCALE * np.log(p / (1 - p))).astype(np.float32)


pos = neg = 0
for d in val:
    o = d["orig"]
    a, b = hist(full(d), o["label"], o["fov"])
    pos, neg = pos + a, neg + b
thr, val_dice = best_threshold(pos, neg)
MAPS_ONLY = opt.get("maps-only") == "1"  # with --transfer and --save-maps: figure maps (incl. u) only
if opt.get("transfer"):  # one-to-one transfer (with --eval-only=1): this source model, unchanged, on other datasets
    def _st(n):
        return json.load(open(os.path.join(REPO, "results", "stats", f"{n}.json")))
    k_src = _st(src)["width_train_px"]["area_over_length"] / _st(src)["ridge_sigma_median"]
    targets = [n for n in DATASETS if n != name] if opt["transfer"] == "all" else opt["transfer"].split(",")
    TOUT, source = os.path.join(REPO, "results", "transfer", tag), name
    os.makedirs(TOUT, exist_ok=True)
    for tgt in targets:  # label-free scale of the target (k from the source); threshold: the source's validation one
        name, S_FACTOR = tgt, W_REF / (k_src * _st(tgt)["ridge_sigma_median"])  # prepared() reads both
        rows = []
        ids = split(tgt, rnd)["test"]
        if MAPS_ONLY:  # qualitative figures: the first sorted test image only, no results written
            ids = sorted(ids)[:1]
        for i in ids:
            d = prepared(i)
            sc = full(d)
            rows.append(dict(id=i, **image_metrics(sc, d["orig"]["label"], d["orig"]["fov"], thr)))
            if opt.get("save-maps"):  # transfer score maps for the qualitative figure (public targets only)
                extra = {}
                if MAPS_ONLY and model_kind == "hybrid":  # preprocessed image u on the original grid
                    h, w = d["shape"]  # on the output grid; with p-res the preprocessing net runs at out_div x that
                    k = int(getattr(model, "out_div", 1))
                    pre = pre_map(d["x"])[:h * k, :w * k]
                    extra["pre"] = resize(pre, d["orig"]["label"].shape, order=1, preserve_range=True).astype(np.float32)
                np.savez_compressed(f"{opt['save-maps']}/{tag}__{tgt}_from_{source}_r{rnd}_{i}.npz", score=sc,
                                    label=d["orig"]["label"], fov=d["orig"]["fov"], thr=thr, **extra)
        if MAPS_ONLY:
            print(source, "->", tgt, "maps only", flush=True)
            continue
        with open(f"{TOUT}/{tgt}_from_{source}_r{rnd}_test.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["id"] + KEYS)
            w.writeheader()
            w.writerows(rows)
        res = {"code_version": CODE_VERSION, "source": source, "dataset": tgt, "round": rnd, "tag": tag,
               "threshold": thr, "scale_factor": S_FACTOR, "scale": "label-free (k from the source)", "n_test": len(rows),
               "test_mean": {k: float(np.nanmean([r[k] for r in rows])) for k in KEYS}}
        json.dump(res, open(f"{TOUT}/{tgt}_from_{source}_r{rnd}.json", "w"), indent=1)
        print(source, "->", tgt, json.dumps(res["test_mean"]), flush=True)
    sys.exit(0)
rows, pos, neg = [], 0, 0
for i in sp["test"]:
    d = prepared(i)
    o = d["orig"]
    s = full(d)
    rows.append(dict(id=i, **image_metrics(s, o["label"], o["fov"], thr)))
    wr = np.array(width_recall(s >= thr, o["label"], o["fov"])) + (wr if rows[1:] else 0)
    if opt.get("save-maps"):  # score map per test image for viewing (public datasets only: never for restricted data)
        np.savez_compressed(f"{opt['save-maps']}/{name}_r{rnd}_{i}.npz", score=s, label=o["label"], fov=o["fov"], thr=thr,
                            x=d["x"], pre=pre_map(d["x"]) if model_kind == "hybrid" else 0)
    a, b = hist(s, o["label"], o["fov"])
    pos, neg = pos + a, neg + b
_, oracle = best_threshold(pos, neg)
json.dump({"code_version": CODE_VERSION, "threshold": thr, "test_dice_mean": float(np.mean([r["dice"] for r in rows])),
           "bins": WIDTH_NAMES, "skeleton_px": wr[:, 0].tolist(), "found": wr[:, 1].tolist(),
           "recall": (wr[:, 1] / np.maximum(wr[:, 0], 1)).tolist()}, open(f"{OUT}/{name}_r{rnd}_width.json", "w"), indent=1)
if EVAL_ONLY:
    print("eval-only: width recall", (wr[:, 1] / np.maximum(wr[:, 0], 1)).round(3).tolist(), flush=True)
    sys.exit(0)
with open(f"{OUT}/{name}_r{rnd}_test.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["id"] + KEYS)
    w.writeheader()
    w.writerows(rows)
summary = {"code_version": CODE_VERSION, "dataset": name, "round": rnd, "seed": seed, "model": model_kind, "tag": tag, "frozen_s": frozen,
           "split": sp["source"], "p_base": P_BASE, "p_levels": P_LEVELS,
           "n_params": sum(p.numel() for p in model.parameters()),
           "n_train": len(sp["train"]), "train_ids": sp["train"] if "n-train" in opt else None,
           "scale_factor": S_FACTOR, "scale_rule": SCALE_RULE, "width_p10": W10, "kernels": KERNELS,
           "s_options": S_OPTIONS, "reg_s": LAMBDA_REG_S, "p_out": P_OUT, "ab_lr": AB_LR,
           "sigmas": SIGMAS, "fov_fill": FOV_FILL, "fov_blend": FOV_BLEND, "fov_near": FOV_NEAR, "fov_noise": FOV_NOISE, "fov_flat": FOV_FLAT, "fov_erode": FOV_ERODE, "loss_margin": LOSS_MARGIN, "pred_margin": PRED_MARGIN, "p_res": P_RES, "p_res_opt": P_RES_OPT, "fine_max": FINE_MAX, "noise": NOISE, "weight_orig": WEIGHT_ORIG, "lambda_sim_vessel": LAMBDA_SV, "aa": AA, "warp": WARP, "shear": SHEAR, "p_hf": opt.get("p-hf", "none"), "p_residual": P_RESIDUAL, "lambda_s": LAMBDA_S, "s_warmup": S_WARMUP, "sim_warmup": SIM_WARMUP, "lambda_s_sched": LS_SCHED,
           "lambda_s_start": LS_START, "lambda_s_end": LS_END, "lambda_s_steps": LS_STEPS, "sim_target": SIM_TARGET,
           "sim_eta": SIM_ETA, "sim_space": SIM_SPACE, "sim_band_weights": SIM_BW, "sim_frangi_weight": SIM_MU, "sim_beta": SIM_BETA, "sim_outside": SIM_OUT, "p_lr": float(opt.get("p-lr", 1)),
           "schedule": SCHEDULE, "schedule_steps": N_STEPS if SCHEDULE == "poly" else None, "aug": AUG, "loss": LOSS, "tta": TTA,
           "steps": step, "best_val_loss": best, "threshold": thr,
           "val_dice_pooled": val_dice, "test_dice_pooled_oracle_threshold": oracle, "n_test": len(rows),
           "test_mean": {k: float(np.nanmean([r[k] for r in rows])) for k in KEYS},
           "seconds": round(time.time() - t0), "gpu": torch.cuda.get_device_name() if dev.type == "cuda" else "cpu",
           "history": history}
json.dump(summary, open(f"{OUT}/{name}_r{rnd}.json", "w"), indent=1)
print(json.dumps(summary["test_mean"]), f"thr {thr:.3f} steps {step} {summary['seconds']}s", flush=True)
