"""Fu's training recipe and the Frangi-Net fix options, shared by scripts/train_step2.py (and meant for
scripts/train_hybrid.py, whose option names, defaults and result-JSON fields it mirrors one to one).

Every default is Fu's configuration, so runs without options reproduce the old results. The options and what they do
are documented in scripts/train_hybrid.py; the code versions of the fixes are in README.md ("Code versions").
v5 (tag frangi-fix-v5): --fixed-kernels=1 --zero-mean=1.0 --s-pad=reflect --s-head=monotone --c0=auto --s-c-floor=3
--fov-fill=1 --noise=0, models with a preprocessing net also --p-residual=1 --p-lr=20.
Options of branch frangi-fix-9 (--fov-fill=2 and its --fov-* options, --p-res, --fine-max, --loss-margin,
--pred-margin) are parsed and recorded here; they need that branch's vessel/ code (fov_fill mode 2, Pipeline p_res,
predict with pred_margin) and fail loudly without it.

  cfg = parse(opt)            opt: {name: value} of the --name=value command-line options
  record(cfg)                 the result-JSON fields of these options (same names as train_hybrid.py)
  ARCH                        the fields that define a checkpoint's architecture
"""
import inspect, math
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.transform import rescale, resize

from vessel.data import fov_fill
from vessel.franginet import FrangiNet, Pipeline, POnly

LR, DECAY, DECAY_STEPS = 5e-5, 0.9, 10000
ALPHA, GAMMA, LAMBDA_U, LAMBDA_REG = 0.9, 2.0, 0.2, 1.0
FAST = ("a", "b", "logc", "logbeta", "omega", "gain", "offset")  # O(1) parameters of S (--ab-lr)
# fields of record() that define the architecture of a checkpoint (a few-shot run must build the same model)
ARCH = ("kernels", "s_options", "sigmas", "p_out", "p_hf", "p_residual", "p_res", "fine_max", "p_base", "p_levels")


class Cfg(dict):
    __getattr__ = dict.__getitem__


def parse(opt):
    """Options of train_hybrid.py (except the scale rule, --frozen-s and --n-train, which are per script)."""
    zm = opt.get("zero-mean", "0")
    s_options = dict(zero_mean=True if zm == "1" else (False if zm == "0" else float(zm)),
                     gamma=float(opt.get("s-gamma", 1)), train_kernels=opt.get("fixed-kernels", "0") != "1",
                     c0=(opt["c0"] if opt.get("c0") == "auto" else float(opt["c0"])) if "c0" in opt else None,
                     beta0=float(opt["beta0"]) if "beta0" in opt else None,
                     in_range=opt.get("s-range", "01"), padding=opt.get("s-pad", "zeros"),
                     head=opt.get("s-head", "fu"), lcn=float(opt.get("s-lcn", 0)),
                     pool=opt.get("s-pool", "max"), pool_tau=float(opt.get("s-pool-tau", 0.05)),
                     soft_mask=float(opt.get("s-soft-mask", 0)), log_c=opt.get("log-c", "0") == "1",
                     scale_norm=opt.get("s-scale-norm", "0") == "1",
                     scale_weight=opt.get("s-scale-weight", "0") == "1",
                     v_transform=opt.get("s-v-transform", "none"), c_mode=opt.get("s-c-mode", "param"),
                     c_q=float(opt.get("s-c-q", 1.0)), c_mult=float(opt.get("s-c-mult", 0.5)),
                     log_beta=opt.get("log-beta", "0") == "1", c_floor=float(opt.get("s-c-floor", 0)))
    return Cfg(
        kernels=opt.get("kernels", "fu"), s_options=s_options, ab_lr=float(opt.get("ab-lr", 1)),
        reg_s=float(opt.get("reg-s", 0)), p_out=opt.get("p-out", "linear"),
        sigmas=tuple(float(v) for v in opt["sigmas"].split(",")) if "sigmas" in opt else None,
        fov_fill=int(opt.get("fov-fill", "0")),  # 0 off, 1 nearest FOV value, 2 smooth fill (frangi-fix-9)
        fov_blend=float(opt.get("fov-blend", 0)), fov_near=opt.get("fov-near", "nearest"),
        fov_noise=opt.get("fov-noise", "0") == "1", fov_flat=float(opt.get("fov-flat", 0)),
        fov_erode=float(opt.get("fov-erode", 0)),
        loss_margin=int(opt.get("loss-margin", 0)), pred_margin=int(opt.get("pred-margin", 0)),
        p_res_opt=opt.get("p-res", "1"), p_res=1, fine_max=float(opt.get("fine-max", 1.0)),
        noise=float(opt.get("noise", 0.08)), aa=opt.get("aa", "1") == "1",
        weight_orig=opt.get("weight-orig", "0") == "1", lambda_sim_vessel=float(opt.get("lambda-sim-vessel", 0)),
        warp=opt.get("warp", "bilinear"), shear=float(opt.get("shear", 0.3)), p_hf=opt.get("p-hf", "none"),
        p_residual=opt.get("p-residual", "0") == "1", lambda_s=float(opt.get("lambda-s", 0.1)),
        s_warmup=int(opt.get("s-warmup", 0)), p_lr=float(opt.get("p-lr", 1)),
        p_base=int(opt.get("p-base", 16)), p_levels=int(opt.get("p-levels", 2)),
        sim_outside=float(opt.get("sim-outside", 0.0)),
        # nnU-Net's training recipe (train_hybrid.py --schedule/--steps/--aug/--loss/--tta)
        schedule=opt.get("schedule", "es"), steps=int(opt.get("steps", 12000)), aug=opt.get("aug", "fu"),
        loss=opt.get("loss", "focal"), tta=opt.get("tta", "none"))


DEFAULT = parse({})
NNR = ("schedule", "steps", "aug", "loss", "tta")


def record(cfg):
    """Result-JSON fields (names as in train_hybrid.py; plateau_restarts.s_flags turns them back into options)."""
    return {k: cfg[k] for k in ("kernels", "s_options", "reg_s", "p_out", "ab_lr", "sigmas", "fov_fill", "fov_blend",
                                "fov_near", "fov_noise", "fov_flat", "fov_erode", "loss_margin", "pred_margin",
                                "p_res", "p_res_opt", "fine_max", "noise", "weight_orig", "lambda_sim_vessel", "aa",
                                "warp", "shear", "p_hf", "p_residual", "lambda_s", "s_warmup", "p_lr", "p_base",
                                "p_levels", "sim_outside", "schedule", "loss", "aug", "tta")} | \
        {"schedule_steps": cfg.steps if cfg.schedule == "poly" else None}


def is_default(cfg):
    return record(cfg) == record(DEFAULT)


def check(cfg):
    """The values train_hybrid.py accepts; --loss=dicece is not ported (v6 keeps Fu's thin-weighted focal loss)."""
    assert cfg.schedule in ("es", "poly") and cfg.aug in ("fu", "nnunet") and cfg.loss == "focal" and \
        cfg.tta in ("none", "mirror"), "unknown --schedule / --aug / --tta, or --loss other than focal"


def resolve_p_res(cfg, kind, scale_factors):
    """--p-res=R|auto for models with a preprocessing net and Frangi-Net (Pipeline). auto: 2 if the scale factor is
    <= 0.75 (train_hybrid.py); with several training datasets (step 2) their median scale factor decides, since one
    model has one grid ratio."""
    if kind not in ("hybrid", "hybrid_nosim"):
        cfg["p_res"] = 1
    elif cfg.p_res_opt == "auto":
        cfg["p_res"] = 2 if float(np.median(list(scale_factors))) <= 0.75 else 1
    else:
        cfg["p_res"] = int(cfg.p_res_opt)
    return cfg.p_res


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


def fill(cfg, x, fov, s):
    """--fov-fill: the image outside the eroded FOV replaced (s: the scale factor; mode-2 sizes are model-grid px)."""
    if not cfg.fov_fill:
        return x
    if cfg.fov_fill == 1 and not (cfg.fov_erode or cfg.fov_blend or cfg.fov_noise or cfg.fov_flat):
        return fov_fill(x, fov)  # v4 / v5: exactly as train_hybrid.py on master
    return fov_fill(x, fov, erode=max(3, round(cfg.fov_erode / s)), mode=cfg.fov_fill, blend_out=cfg.fov_blend / s,
                    near=cfg.fov_near, noise=cfg.fov_noise, flat=cfg.fov_flat / s)


def prepared(cfg, d, s, patch, keep_orig=True, weights=True):
    """Image d (vessel.data.load) on the model grid (scale factor s), as in train_hybrid.py: x (on the p_res times
    finer grid with --p-res), y, m (FOV, dilated by --loss-margin), w (Fu's weights), shape (model grid), padded to
    the patch size. keep_orig: also keep the original-grid label and FOV (needed to evaluate)."""
    R = cfg.p_res
    x = fill(cfg, d["canon"], d["fov"], s)
    if R > 1:  # x on the fine grid (scale s R), labels / weights on the model grid
        x = rescale(x, s * R, order=1, anti_aliasing=s * R < 1 and cfg.aa, preserve_range=True).astype(np.float32)
        x = x[:x.shape[0] // R * R, :x.shape[1] // R * R]
        gs = (x.shape[0] // R, x.shape[1] // R)
        lab = resize(d["label"].astype(np.float32), gs, order=1) > 0.5
        fov = resize(d["fov"].astype(np.float32), gs, order=0) > 0.5
    elif s != 1:
        x = rescale(x, s, order=1, anti_aliasing=s < 1 and cfg.aa, preserve_range=True).astype(np.float32)
        lab = resize(d["label"].astype(np.float32), x.shape, order=1) > 0.5
        fov = resize(d["fov"].astype(np.float32), x.shape, order=0) > 0.5
    else:
        lab, fov = d["label"] > 0, d["fov"] > 0
    # y and m are 0/1 and stored as uint8 (lossless) to keep large datasets in memory
    out = dict(x=x, y=lab.astype(np.uint8), shape=lab.shape)
    if weights:
        out["w"] = weight_map(lab)
        if cfg.weight_orig and s != 1:  # weights from the vessel width at original resolution, then resampled
            out["w"] = resize(weight_map(d["label"] > 0), lab.shape, order=1, preserve_range=True).astype(np.float32)
    if cfg.loss_margin:  # outside the FOV there are no vessels: a band of background pixels enters the loss
        fov = ndi.binary_dilation(fov, iterations=cfg.loss_margin)
    out["m"] = fov.astype(np.uint8)
    if keep_orig:
        out["orig"] = {k: d[k] for k in ("label", "fov")}
    H, W = lab.shape
    ph, pw = max(0, patch - H), max(0, patch - W)
    if ph or pw:
        for k in ("x", "y", "m", "w"):
            if k in out:
                f = R if k == "x" else 1
                out[k] = np.pad(out[k], ((0, ph * f), (0, pw * f)), mode="reflect" if k == "x" else "constant")
    return out


def crop(cfg, d, y0, x0, patch):
    """Patch at (y0, x0) of the model grid: x (P_RES x patch on the fine grid, same field of view), (y, m, w)."""
    R = cfg.p_res
    return (d["x"][y0 * R:(y0 + patch) * R, x0 * R:(x0 + patch) * R].astype(np.float32),
            np.stack([d[k][y0:y0 + patch, x0:x0 + patch].astype(np.float32) for k in ("y", "m", "w")]))


def augment(cfg, xs, rs, rng, dev):
    """Fu's augmentation on the GPU: rotation <= 30 deg, shear <= --shear, Gaussian noise --noise (std). xs: list of
    image patches, rs: list of (y, m, w) stacks; the same affine map warps both (grids may differ with --p-res)."""
    n = len(xs)
    t = torch.from_numpy(np.stack(xs))[:, None].to(dev)
    tr = torch.from_numpy(np.stack(rs)).to(dev)
    ang = torch.from_numpy(rng.uniform(-math.pi / 6, math.pi / 6, n)).float().to(dev)
    sh = torch.from_numpy(rng.uniform(-cfg.shear, cfg.shear, n)).float().to(dev)
    A = torch.zeros(n, 2, 3, device=dev)
    A[:, 0, 0], A[:, 0, 1] = torch.cos(ang), -torch.sin(ang) + sh * torch.cos(ang)
    A[:, 1, 0], A[:, 1, 1] = torch.sin(ang), torch.cos(ang) + sh * torch.sin(ang)
    img = F.grid_sample(t, F.affine_grid(A, t.shape, align_corners=False), mode=cfg.warp, padding_mode="reflection",
                        align_corners=False)
    rest = F.grid_sample(tr, F.affine_grid(A, tr.shape, align_corners=False), mode="nearest", padding_mode="zeros",
                         align_corners=False)
    img = (img + cfg.noise * torch.randn_like(img)).clamp(0, 1)
    return img, rest[:, 0:1], rest[:, 1:2], rest[:, 2:3]


def _blur(x, sig):
    """Separable Gaussian blur of one sample [1, 1, h, w] (reflect padding)."""
    r = max(1, int(math.ceil(3 * sig)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=x.device).float() / sig) ** 2)
    k = k / k.sum()
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), k.view(1, 1, 1, -1))
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), k.view(1, 1, -1, 1))


def augment_nnunet(cfg, xs, rs, rng, dev):
    """--aug=nnunet: nnU-Net v2's default 2-D training augmentation (nnUNetTrainer.get_training_transforms), on the
    GPU; the same code as train_hybrid.py's nnunet_aug (arguments as augment())."""
    t = torch.from_numpy(np.stack(xs))[:, None].to(dev)
    tr = torch.from_numpy(np.stack(rs)).to(dev)
    n = t.shape[0]
    _u = lambda lo, hi, n=n: torch.from_numpy(rng.uniform(lo, hi, n)).float().to(dev)
    _p = lambda prob, n=n: torch.from_numpy(rng.random(n) < prob).to(dev)
    P_RES, WARP = cfg.p_res, cfg.warp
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


def build(cfg, kind, dev):
    """kind: frangi, p_only, hybrid (also hybrid_nosim). Returns the model on dev and Frangi-Net's initial kernels.
    Preprocessing net of --p-base x --p-levels (default 16 x 2, Fu's)."""
    p_base, p_levels = cfg.p_base, cfg.p_levels
    sig = dict(sigmas=cfg.sigmas) if cfg.sigmas else {}
    if kind == "frangi":
        model = FrangiNet(kernels=cfg.kernels, **sig, **cfg.s_options).to(dev)
        init = [k.detach().clone() for k in model.kernels]
    elif kind == "p_only":
        model, init = POnly(p_base, p_levels).to(dev), None
    else:
        extra = dict(p_res=cfg.p_res, fine_max=cfg.fine_max) if cfg.p_res > 1 else {}
        if extra and "p_res" not in inspect.signature(Pipeline.__init__).parameters:
            raise SystemExit("--p-res needs the Pipeline of branch frangi-fix-9")
        model = Pipeline(p_base=p_base, p_levels=p_levels, kernels=cfg.kernels, p_out=cfg.p_out, **sig,
                         p_residual=cfg.p_residual, p_hf=cfg.p_hf, **extra, **cfg.s_options).to(dev)
        init = [k.detach().clone() for k in model.S.kernels]
    if cfg.pred_margin:
        model.pred_margin = cfg.pred_margin  # read by vessel.models.predict (frangi-fix-9)
    return model, init


def predict_tta(cfg, model, x, dev):
    """vessel.models.predict, averaged over the 4 mirrorings with --tta=mirror (train_hybrid.py pred())."""
    from vessel.models import predict
    if cfg.tta == "none":
        return predict(model, x, dev)
    out = 0
    for ax in ((), (0,), (1,), (0, 1)):
        out = out + np.flip(predict(model, np.ascontiguousarray(np.flip(x, ax)), dev), ax)
    return out / 4


def calibrate(cfg, S, xs):
    """--c0=auto: Frangi-Net's c per scale from the images xs (model input grid, fine grid with --p-res)."""
    R = cfg.p_res
    if R == 1:
        return S.calibrate_c(xs)
    lo = [x.reshape(x.shape[0] // R, R, x.shape[1] // R, R).mean((1, 3)) for x in xs]
    return S.calibrate_c(lo, images_hi=xs)


def optimizer(cfg, model):
    """Adam (0.9, 0.999) at 5e-5; S's O(1) parameters x --ab-lr, the preprocessing net x --p-lr; x 0.9 per 10k steps."""
    params = [p for p in model.parameters() if p.requires_grad]
    fast = [p for n, p in model.named_parameters() if p.requires_grad and n.split(".")[-1] in FAST]
    pnet = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("P.")]
    slow = [p for p in params if all(p is not q for q in fast) and all(p is not q for q in pnet)]
    optim = torch.optim.Adam([dict(params=slow)] + ([dict(params=fast, lr=LR * cfg.ab_lr)] if fast else []) +
                             ([dict(params=pnet, lr=LR * cfg.p_lr)] if pnet else []), lr=LR, betas=(0.9, 0.999))
    if cfg.schedule == "poly":  # nnU-Net: fixed --steps, learning rate x (1 - step / N)^0.9
        n = cfg.steps
        return optim, torch.optim.lr_scheduler.LambdaLR(optim, lambda s_: (1 - min(s_, n) / n) ** 0.9)
    return optim, torch.optim.lr_scheduler.StepLR(optim, DECAY_STEPS, DECAY)


def objective(cfg, model, kind, x, y, m, w, init, frozen=False):
    """Fu's losses (train_hybrid.py): weighted focal over the FOV pixels of the batch; frangi + 1 * kernel drift;
    preprocessing net + 0.2 * its weight decay; hybrid + --lambda-s * similarity (hybrid_nosim: none)."""
    if kind == "frangi":
        reg = LAMBDA_REG * sum(((k - k0) ** 2).sum() for k, k0 in zip(model.kernels, init))
        return (focal(model(x), y) * w * m).sum() + reg
    if kind == "p_only":
        logit, pre = model(x), None
    else:
        logit, pre = model(x, return_pre=True)
    loss = (focal(logit, y) * w * m).sum() + LAMBDA_U * sum((p ** 2).sum() for n, p in model.P.named_parameters()
                                                            if p.dim() > 1)
    if kind == "hybrid":
        # pre and x are on the input grid (the fine grid with --p-res: the sum is divided by p_res^2, so that the
        # term keeps its weight per model-grid pixel relative to the focal loss)
        sq = (pre - (2 * x - 1)) ** 2 / cfg.p_res ** 2
        mm = _on(m, pre)
        sim = (sq * mm).sum()
        if cfg.sim_outside:  # --sim-outside: identity outside the FOV too (train_hybrid.py), weighted by --lambda-s
            sim = sim + cfg.sim_outside * (sq * (1 - mm)).sum()
        loss = loss + cfg.lambda_s * sim
        if cfg.lambda_sim_vessel:  # identity loss on labelled vessel pixels only
            loss = loss + cfg.lambda_sim_vessel * (sq * _on(m * y, pre)).sum()
    if cfg.reg_s and kind != "p_only" and not frozen:
        loss = loss + cfg.reg_s * sum(((k - k0) ** 2).sum() for k, k0 in zip(model.S.kernels, init))
    return loss


def _on(mask, like):
    """A model-grid mask on the grid of `like` (the fine grid with --p-res)."""
    if mask.shape[-1] == like.shape[-1]:
        return mask
    return F.interpolate(mask, size=like.shape[-2:], mode="nearest")
