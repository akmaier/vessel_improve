"""Fu et al.'s modules in PyTorch (plan 3b): Frangi-Net (segmentation module S) and the preprocessing U-Net (P).

Frangi-Net follows Fu's TensorFlow code (Code Ocean capsule 5012578, FrangiNet_model.py / gaussian.py) operation by
operation, so that its checkpoint loads 1:1 (`load_tf_checkpoint`) and the forward pass can be checked against TF
(scripts/check_franginet_tf.py):
- per scale three trainable kernels initialised as second derivatives of a Gaussian (np.gradient of a Gaussian-
  filtered delta, size 6 sigma + 1 made odd), responses times sigma^2;
- closed-form eigenvalues, lambda1 = the one of larger magnitude;
- vesselness exp(a Rb^2) (1 - exp(b S^2)) with Rb^2 = lambda2^2 / lambda1^2, S^2 = lambda1^2 + lambda2^2 and trainable
  a, b per scale (initialised -2 and -0.5, i.e. beta = 0.5, c = 1), set to 0 where the polarity is wrong;
- maximum over scales, then Fu's rescaling head: 1x1 conv (1 -> 2) + BatchNorm + 1x1 conv (2 -> 2), two-class logits.
Polarity: Fu's DRIVE/HRF input has dark vessels, so his mask is lambda1 > 0. Our inputs are polarity-canonical
(vessels bright, plan section 1), so `bright=True` uses lambda1 < 0 — the same operator on the inverted image.
The single output logit returned here is logit_vessel - logit_background, whose sigmoid is exactly Fu's softmax
probability of the vessel class.

Kernels (kernels="exact", a deviation, docs/deviations.md): Fu's kernels take np.gradient twice, i.e. central
differences at +-2 px, so the nominal sigma 0.5 kernel is a 5-px stencil and the finest effective scale is about 1.5
(a 1-px line gets a quarter of the exact response). "exact" samples the analytic Gaussian derivatives instead.

Scales: Fu's capsule (HRF) uses 7 scales 0.5 ... 3.5; the BVM 2020 pipeline uses 8 scales 0.5 ... 4.0 ("config A",
dissertation section 5.2), which is the default here.

Options that change Fu's method (deviations, docs/deviations.md "Frangi-Net fixes"; every default is Fu's, so old
checkpoints load and behave unchanged):
- zero_mean=True (all scales) or a number z (scales sigma <= z only): subtract each xx / yy kernel's mean at
  initialisation. Neither kernel family sums to zero: Fu's
  sigma 0.5 xx kernel sums to +0.075, the sampled exact one to -0.56 (sigma 1: -0.03 / -0.004). With polarity-canonical
  input in [0, 1] and a bright background (CHASE: about 0.8) this DC leak, not the vessel, decides the sign of lambda1
  at sigma 0.5, so the bright-polarity mask switches the scale off (Fu) or on everywhere (exact).
- train_kernels=False: the Hessian kernels stay fixed (only a, b and the head train). Trained runs (2026-11-27,
  round 0) moved the kernels by 1-150 x their own norm; many scales ended with lambda1 > 0 everywhere (vesselness 0
  at every pixel) or with vesselness on the background and a negative head gain, i.e. S no longer computes vesselness.
- c0="auto": per-scale c from the training images (calibrate_c, label-free); see below for c0 as a number.
- c0, beta0: initial Frangi c and beta per scale (b0 = -1 / (2 c0^2), a0 = -1 / (2 beta0^2)); Fu: c = 1, beta = 0.5.
  With inputs in [0, 1] the scale-normalised Hessian is about 0.01-0.1 on vessels, so c = 1 puts 1 - exp(b S^2) at
  about 1e-3 (vesselness crushed to a quadratic in contrast); training then inflated the kernels instead of moving b.
- in_range="pm1": S works on 2 x - 1 (Fu's capsule input is in [-1, 1]); "01" (default here) on x in [0, 1].
- head="monotone": logit = softplus(k) * BN(v) + c (BatchNorm without affine, one channel) instead of Fu's two-class
  head (1x1 conv 1->2, BN, 1x1 conv 2->2). Fu's head is affine in v at inference, so its only job is a gain and an
  offset, but the sign of the gain is free: trained runs ended with negative gain (S used as a background detector:
  raw-vesselness AUC 0.06 on CHASE, 0.26 on RECOVERY-FA19) and short runs with fixed kernels flipped to negative gain
  although the raw vesselness ranked vessels at AUC 0.84-0.96. The monotone head keeps vesselness -> vessel.
- gamma=g: scale normalisation sigma^(2 g) of the Hessian instead of sigma^2 (g = 1, Fu / Frangi). Fu's sigma 0.5
  kernel is effectively a sigma ~1 operator but is normalised by 0.25, so the finest scales come out weak and the
  maximum over scales is taken by sigma >= 3; g = 3/4 is Lindeberg's ridge normalisation.
- lcn=s: local contrast normalisation of S's input, (x - G_s x) / sqrt(G_s (x - G_s x)^2 + eps): faint thin
  vessels get the contrast of strong ones, so the contrast-weighted vesselness does not rank them below thick vessels.
- pool="lse", pool_tau=t: soft maximum over scales t * log(mean_k exp(v_k / t)) instead of the hard maximum, which
  sends the whole gradient of a pixel to one scale.
- soft_mask=m: polarity mask sigmoid(-lambda1 / (m c_k)) instead of the hard lambda1 < 0 (zero gradient on the wrong
  side of the mask).
- log_c=True: train log c_k instead of b_k = -1 / (2 c_k^2); with Adam's step of about lr per update, b (|b| up to
  ~4000 with c0="auto") never moves, log c moves by lr in relative terms.
- c_mode="image", c_q, c_mult: c per image and scale from the scale's own Hessian norm, c = c_mult * quantile_q(S)
  (c_q = 1: maximum; c_mult = 0.5 is Frangi's "half the maximum Hessian norm"), computed in the forward pass without
  gradient. Note: scikit-image 0.25 computes c once, from the first (smallest) sigma, and uses it for all scales, on
  a Hessian that is not sigma^2-normalised. A per-scale gamma (sigma^(2 gamma_k)) is equivalent to a per-scale c:
  vk depends on the Hessian scale only through S^2 / c^2 (Rb and the mask are scale-invariant).
- c_floor=f: with c_mode="image", c_k >= f * median(S_k) (background noise level of the scale). With c0="auto"
  (c_mode="param"), the same rule is applied per training image and the median over images is fixed as c_k: unlike
  the per-image rule, v then still depends on the contrast of S's input, so P + S keeps a gradient through it.
- c_mode="first": scikit-image's rule, c from the smallest sigma used for every scale (with gamma=0: no sigma^2).
- log_beta=True: train log beta_k instead of a_k = -1 / (2 beta_k^2).
- scale_norm=True: divide each scale's vk by its running 99th percentile (label-free; batch value in training, running
  value at inference) so every scale has the same dynamic range before the maximum.
- scale_weight=True: learned positive weight softplus(omega_k) per scale before the maximum.
- v_transform="log"|"sqrt": monotone transform of v before the (monotone) head.
- padding="reflect": reflect-pad before the Hessian convolutions instead of zero padding (TF 'SAME', Fu). With zero
  padding the patch border is a step to 0: on a 168 px training patch the sigma 4 kernel (25 px) sees the border on
  27 % of the pixels, and on a bright background (CHASE ~0.8) the frame itself is a strong ridge / edge response.
"""
from itertools import combinations_with_replacement

import numpy as np
import scipy.ndimage as ndi
import torch
import torch.nn as nn
import torch.nn.functional as F

SIGMAS_BVM = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0)
SIGMAS_CAPSULE = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5)


def gaussian_2nd_partial(sigma):
    """Fu's gaussian.py, unchanged: returns (xx, xy, yy) where x is the first (row) axis."""
    size = int(sigma * 6 + 1)
    if size % 2 == 0:
        size += 1
    img = np.zeros((size, size), np.float32)
    img[(size - 1) // 2, (size - 1) // 2] = 1
    gf = ndi.gaussian_filter(img, sigma, mode="constant")
    g = np.gradient(gf)
    return [np.gradient(g[a0], axis=a1) for a0, a1 in combinations_with_replacement(range(2), 2)]


def gaussian_2nd_exact(sigma):
    """Same size and order (xx, xy, yy; x = first axis) as gaussian_2nd_partial, from the sampled analytic
    derivatives of a Gaussian normalised to sum 1 over the kernel: G'' = (r^2 - s^2) / s^4 G, G' = -r / s^2 G."""
    size = int(sigma * 6 + 1)
    if size % 2 == 0:
        size += 1
    r = np.arange(size) - (size - 1) // 2
    g = np.exp(-r ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    g1, g2 = -r / sigma ** 2 * g, (r ** 2 - sigma ** 2) / sigma ** 4 * g
    return [np.outer(g2, g).astype(np.float32), np.outer(g1, g1).astype(np.float32),
            np.outer(g, g2).astype(np.float32)]


KERNELS = {"fu": gaussian_2nd_partial, "exact": gaussian_2nd_exact}


class FrangiNet(nn.Module):
    def __init__(self, sigmas=SIGMAS_BVM, bright=True, a0=-2.0, b0=-0.5, kernels="fu", zero_mean=False,
                 train_kernels=True, c0=None, beta0=None, in_range="01", padding="zeros", head="fu", gamma=1.0,
                 lcn=0.0, lcn_eps=1e-4, pool="max", pool_tau=0.05, soft_mask=0.0, log_c=False, scale_norm=False,
                 scale_weight=False, v_transform="none", c_mode="param", c_q=1.0, c_mult=0.5, log_beta=False, c_floor=0.0,
                 fine_res=1, fine_max=1.0):
        super().__init__()
        self.sigmas, self.bright, self.in_range, self.padding = tuple(sigmas), bright, in_range, padding
        assert in_range in ("01", "pm1") and padding in ("zeros", "reflect") and head in ("fu", "monotone")
        self.head, self.gamma, self.lcn, self.lcn_eps = head, gamma, lcn, lcn_eps
        assert pool in ("max", "lse")
        self.pool, self.pool_tau, self.soft_mask, self.log_c = pool, pool_tau, soft_mask, log_c
        self.scale_norm, self.scale_weight, self.v_transform = scale_norm, scale_weight, v_transform
        assert c_mode in ("param", "image", "first")
        self.c_mode, self.c_q, self.c_mult, self.log_beta, self.c_floor = c_mode, c_q, c_mult, log_beta, c_floor
        self.record = None
        assert v_transform in ("none", "log", "sqrt")
        if scale_norm:  # running 99th percentile of each scale's vk (label-free), used like BatchNorm without centring
            self.register_buffer("vk_q99", torch.ones(len(self.sigmas)))
            self.register_buffer("vk_q99_init", torch.zeros(()))
        if scale_weight:  # positive per-scale weight softplus(omega), initialised to 1
            self.omega = nn.Parameter(torch.full((len(self.sigmas),), 0.5413))
        if c0 is not None and c0 != "auto":
            b0 = -1.0 / (2 * c0 ** 2)
        if beta0 is not None:
            a0 = -1.0 / (2 * beta0 ** 2)
        self.kernels = nn.ParameterList()
        for s in self.sigmas:
            xx, xy, yy = KERNELS[kernels](s)
            if zero_mean is True or (zero_mean not in (False, None) and s <= zero_mean):  # remove the DC response of the second-derivative kernels (xy is odd, sums to 0 already)
                xx, yy = xx - xx.mean(), yy - yy.mean()
            self.kernels.append(nn.Parameter(torch.from_numpy(np.stack([xx, yy, xy])[:, None].astype(np.float32)),
                                             requires_grad=train_kernels))
        # fine scales on a finer grid (fine_res = r > 1): sigma_k <= fine_max is evaluated on an input r times finer with
        # fixed kernels of width sigma_k * r, and the scale-normalised response is area-averaged back to this grid
        self.fine_res, self.fine_max = int(fine_res), fine_max
        self.fine_idx = [k for k, s in enumerate(self.sigmas) if fine_res > 1 and s <= fine_max]
        for k in self.fine_idx:
            s = self.sigmas[k]
            xx, xy, yy = KERNELS[kernels](s * self.fine_res)
            if zero_mean is True or (zero_mean not in (False, None) and s <= zero_mean):
                xx, yy = xx - xx.mean(), yy - yy.mean()
            self.register_buffer(f"kernel_hi{k}", torch.from_numpy(np.stack([xx, yy, xy])[:, None].astype(np.float32)))
        self.a = nn.Parameter(torch.full((len(self.sigmas),), a0))
        self.b = nn.Parameter(torch.full((len(self.sigmas),), b0))
        if log_c:  # c_k = exp(logc_k), b_k = -1 / (2 c_k^2); b stays as an unused buffer-like parameter (no grad)
            self.logc = nn.Parameter(torch.full((len(self.sigmas),), 0.5 * float(np.log(-1.0 / (2 * b0)))))
            self.b.requires_grad_(False)
        if log_beta:  # a_k = -1 / (2 beta_k^2), beta_k = exp(logbeta_k)
            self.logbeta = nn.Parameter(torch.full((len(self.sigmas),), float(np.log((-1.0 / (2 * a0)) ** 0.5))))
            self.a.requires_grad_(False)
        self.w1 = nn.Conv2d(1, 2, 1)
        self.bn = nn.BatchNorm2d(2, eps=1e-3, momentum=0.05)  # TF: moving average decay 0.95
        self.w2 = nn.Conv2d(2, 2, 1)
        nn.init.constant_(self.w1.bias, 0.1)
        nn.init.constant_(self.w2.bias, 0.1)
        if head == "monotone":
            self.bn1 = nn.BatchNorm2d(1, eps=1e-8, momentum=0.05, affine=False)  # v can have variance ~1e-7
            self.gain = nn.Parameter(torch.tensor(0.5413))  # softplus(0.5413) = 1
            self.offset = nn.Parameter(torch.tensor(0.0))
        self.mult = 1

    def prepare(self, x):
        """Input mapping before the Hessian: optional range change and local contrast normalisation."""
        if self.in_range == "pm1":
            x = 2 * x - 1
        if self.lcn:
            s = self.lcn
            r = int(3 * s)
            t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
            g = torch.exp(-t ** 2 / (2 * s * s))
            g = g / g.sum()
            blur = lambda u: F.conv2d(F.conv2d(F.pad(u, (r, r, r, r), mode="reflect"), g.view(1, 1, 1, -1)),
                                      g.view(1, 1, -1, 1))
            d = x - blur(x)
            x = d / torch.sqrt(blur(d * d) + self.lcn_eps)
        return x

    @torch.no_grad()
    def calibrate_c(self, images, q=0.99, images_hi=None):
        """Label-free per-scale c (option c0="auto"): c_k = 0.5 * the q-quantile of the Hessian norm S at scale k over
        `images` (list of [H, W] arrays in [0, 1]); b_k = -1 / (2 c_k^2). Classic Frangi takes c = half the maximum norm
        over all scales; per scale, the fine scales (weak responses) are not crushed against sigma >= 3."""
        s2 = [[] for _ in self.sigmas]
        for j, img in enumerate(images):
            x = self.prepare(torch.as_tensor(np.asarray(img, np.float32), device=self.a.device)[None, None])
            xh = None
            if images_hi is not None and self.fine_idx:
                xh = self.prepare(torch.as_tensor(np.asarray(images_hi[j], np.float32), device=self.a.device)[None, None])
            for k in range(len(self.sigmas)):
                h = self.hessian(xh, k, hi=True) if (xh is not None and k in self.fine_idx) else self.hessian(x, k)
                v = (h[:, 0] ** 2 + h[:, 1] ** 2 + 2 * h[:, 2] ** 2).flatten()  # Frobenius^2 = l1^2 + l2^2
                s2[k].append(v[torch.randperm(len(v), device=v.device)[:200_000]])
        for k, v in enumerate(s2):
            if self.c_floor:  # dataset-fixed version of the per-image rule: median over images of
                # max(0.5 q(S), c_floor median(S)); keeps a gradient path through the contrast of S's input
                per = [max(0.5 * float(torch.quantile(u, q)) ** 0.5, self.c_floor * float(u.median()) ** 0.5) for u in v]
                c = float(np.median(per))
                self.b[k] = -1.0 / (2 * max(c, 1e-6) ** 2)
                if self.log_c:
                    self.logc[k] = float(np.log(max(c, 1e-6)))
                continue
            v = torch.cat(v)
            c = 0.5 * float(torch.quantile(v, q)) ** 0.5
            self.b[k] = -1.0 / (2 * max(c, 1e-6) ** 2)
            if self.log_c:
                self.logc[k] = float(np.log(max(c, 1e-6)))
        return [(-1 / (2 * float(b))) ** 0.5 for b in self.b]

    def hessian(self, x, k, hi=False):
        """sigma^(2 gamma)-normalised Hessian (xx, yy, xy) of the prepared input x at scale k; hi: on the fine grid."""
        s = self.sigmas[k] * (self.fine_res if hi else 1)
        W = getattr(self, f"kernel_hi{k}") if hi else self.kernels[k]
        r = W.shape[-1] // 2
        if self.padding == "reflect":
            return F.conv2d(F.pad(x, (r, r, r, r), mode="reflect"), W) * s ** (2 * self.gamma)
        return F.conv2d(x, W, padding=r) * s ** (2 * self.gamma)

    def a_k(self, k):
        return -0.5 * torch.exp(-2 * self.logbeta[k]) if self.log_beta else self.a[k]

    def b_k(self, k):
        return -0.5 * torch.exp(-2 * self.logc[k]) if self.log_c else self.b[k]

    def vesselness(self, x, x_hi=None):
        """Raw multi-scale vesselness in [0, 1] (before the rescaling head). x: [B, 1, H, W] in [0, 1].
        x_hi: the same image on the fine grid (fine_res times finer); the fine scales are evaluated on it and their
        vesselness is area-averaged to x's grid before the maximum over scales."""
        x = self.prepare(x)
        xh = self.prepare(x_hi) if (x_hi is not None and self.fine_idx) else None
        vs = []
        for k, s in enumerate(self.sigmas):
            hi = xh is not None and k in self.fine_idx
            h = self.hessian(xh if hi else x, k, hi=hi)
            hxx, hyy, hxy = h[:, 0:1], h[:, 1:2], h[:, 2:3]
            root = torch.sqrt(((hxx - hyy) ** 2 + 4 * hxy ** 2).clamp_min(1e-12))
            r1, r2 = 0.5 * (hxx + hyy + root), 0.5 * (hxx + hyy - root)
            # Fu's 'max_abs' / 'min_abs' (ties give r2 for both, as in TF)
            l1 = torch.where(r1.abs() > r2.abs(), r1, r2)
            l2 = torch.where(r1.abs() < r2.abs(), r1, r2)
            rb2 = l2 ** 2 / (l1 ** 2).clamp_min(1e-12)
            s2 = l1 ** 2 + l2 ** 2
            e = torch.exp(self.a_k(k) * rb2)
            if self.c_mode in ("image", "first"):  # classic rule per image: c = c_mult * quantile_q(S), no gradient
                if self.c_mode == "image" or k == 0:  # "first": scikit-image, c from the smallest sigma for all scales
                    with torch.no_grad():
                        sflat = torch.sqrt(s2.detach()).flatten(1)
                        if sflat.shape[1] > 200_000:
                            sflat = sflat[:, torch.randperm(sflat.shape[1], device=sflat.device)[:200_000]]
                        c = self.c_mult * (sflat.max(1)[0] if self.c_q >= 1 else torch.quantile(sflat, self.c_q, dim=1))
                        if self.c_floor:  # noise floor: c >= c_floor * median(S) (median ~ background level)
                            c = torch.maximum(c, self.c_floor * sflat.median(1)[0])
                    c_img = c
                bk = (-0.5 / c_img.clamp_min(1e-6) ** 2).view(-1, 1, 1, 1)
            else:
                bk = self.b_k(k)
            vk = e - e * torch.exp(bk * s2)
            if self.soft_mask:  # sigmoid of lambda1 in units of c: gradient also reaches wrong-sign pixels
                c = torch.sqrt(-0.5 / bk)
                vk = vk * torch.sigmoid((-l1 if self.bright else l1) / (self.soft_mask * c))
            else:
                vk = torch.where(l1 < 0 if self.bright else l1 > 0, vk, torch.zeros_like(vk))
            if hi:  # fine grid -> this grid (area average); the mask etc. were applied on the fine grid
                vk = F.avg_pool2d(vk, self.fine_res)
                if self.record is not None:
                    l1, l2, rb2, s2, e = (F.avg_pool2d(t_, self.fine_res) for t_ in (l1, l2, rb2, s2, e))
            if self.scale_norm:
                if self.training:
                    flat = vk.detach().flatten()
                    q = torch.quantile(flat[torch.randperm(len(flat), device=flat.device)[:200_000]], 0.99).clamp_min(1e-6)
                    with torch.no_grad():
                        m_ = 1.0 if float(self.vk_q99_init) == 0 else 0.05
                        self.vk_q99[k] = (1 - m_) * self.vk_q99[k] + m_ * q
                else:
                    q = self.vk_q99[k]
                vk = vk / q
            if self.scale_weight:
                vk = vk * F.softplus(self.omega[k])
            if self.record is not None:  # intermediates for analysis (scripts/layer_analysis.py)
                self.record[s] = dict(h=h, l1=l1, l2=l2, rb2=rb2, s2=s2, erb=e, st=1 - torch.exp(bk * s2),
                                      c=torch.sqrt(-0.5 / bk.detach()), vk=vk,
                                      mask=((l1 < 0) if self.bright else (l1 > 0)).float())
            vs.append(vk)
        if self.scale_norm and self.training:
            self.vk_q99_init.fill_(1.0)
        V = torch.stack(vs, 0)
        if self.record is not None:
            self.record["arg"] = V.argmax(0)
        if self.pool == "lse":  # soft maximum over scales: every scale gets gradient, weight softmax(vk / tau)
            t = self.pool_tau
            return t * (torch.logsumexp(V / t, 0) - float(np.log(len(vs))))
        return V.max(0)[0]

    def transform(self, v):
        """Monotone transform of v before the head (v_transform). With a single threshold on a monotone head this
        changes training dynamics only: the binarisation at any threshold is a level set of v either way."""
        if self.v_transform == "log":
            return torch.log(v.clamp_min(0) + 1e-3)
        if self.v_transform == "sqrt":
            return torch.sqrt(v.clamp_min(0) + 1e-8)
        return v

    def logits2(self, x, x_hi=None):
        return self.w2(self.bn(self.w1(self.transform(self.vesselness(x, x_hi)))))

    def forward(self, x, x_hi=None):
        if self.head == "monotone":
            return F.softplus(self.gain) * self.bn1(self.transform(self.vesselness(x, x_hi))) + self.offset
        z = self.logits2(x, x_hi)
        return z[:, 1:2] - z[:, 0:1]


def load_tf_checkpoint(model, path):
    """Load Fu's TF checkpoint (e.g. .../ckpt/Frangi-Net-vanilla/69000/model.ckpt) into a FrangiNet with the same
    scales. Variable order in the capsule: Variable_{2k} = a, Variable_{2k+1} = b of scale k."""
    import tensorflow as tf
    r = tf.train.load_checkpoint(path)
    get = lambda n: torch.from_numpy(np.asarray(r.get_tensor(n), np.float32))
    with torch.no_grad():
        for k in range(len(model.sigmas)):
            w = [get(f"W_{c}_{k}")[:, :, 0, 0] for c in ("xx", "yy", "xy")]
            model.kernels[k].copy_(torch.stack(w)[:, None])
            model.a[k] = get("Variable" if k == 0 else f"Variable_{2 * k}")
            model.b[k] = get(f"Variable_{2 * k + 1}")
        model.w1.weight.copy_(get("final/w1").permute(3, 2, 0, 1))
        model.w1.bias.copy_(get("final/b1"))
        model.w2.weight.copy_(get("final/w2").permute(3, 2, 0, 1))
        model.w2.bias.copy_(get("final/b2"))
        model.bn.weight.copy_(get("final/bn1/gamma"))
        model.bn.bias.copy_(get("final/bn1/beta"))
        model.bn.running_mean.copy_(get("final/bn1/final/bn1/moments/Squeeze/ExponentialMovingAverage"))
        model.bn.running_var.copy_(get("final/bn1/final/bn1/moments/Squeeze_1/ExponentialMovingAverage"))
    return model


def _block(cin, cout):
    """Fu's U-Net block: conv-ReLU-BN twice, same padding (dissertation section 3.2.1: BN after each ReLU)."""
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), nn.ReLU(inplace=True), nn.BatchNorm2d(cout),
                         nn.Conv2d(cout, cout, 3, padding=1), nn.ReLU(inplace=True), nn.BatchNorm2d(cout))


class PreprocUNet(nn.Module):
    """Fu's preprocessing net: three-level U-Net (two poolings), 16 filters in the first layer, bilinear upsampling
    followed by a 1x1 conv instead of transposed convolutions, one output channel (an image, not logits).
    109,393 parameters (dissertation: "approximately 109 k")."""

    def __init__(self, base=16, levels=2):
        super().__init__()
        ch = [base * 2 ** k for k in range(levels + 1)]
        self.down = nn.ModuleList([_block(1, ch[0])] + [_block(ch[k], ch[k + 1]) for k in range(levels)])
        self.up = nn.ModuleList([nn.Conv2d(ch[k + 1], ch[k], 1) for k in reversed(range(levels))])
        self.dec = nn.ModuleList([_block(2 * ch[k], ch[k]) for k in reversed(range(levels))])
        self.head = nn.Conv2d(ch[0], 1, 1)
        self.levels = levels
        self.mult = 2 ** levels

    def forward(self, x):
        skips = []
        for k, blk in enumerate(self.down):
            x = blk(x if k == 0 else F.max_pool2d(x, 2))
            skips.append(x)
        x = skips.pop()
        for up, dec in zip(self.up, self.dec):
            s = skips.pop()
            x = dec(torch.cat([up(F.interpolate(x, size=s.shape[-2:], mode="bilinear", align_corners=False)), s], 1))
        return self.head(x)


class Pipeline(nn.Module):
    """P -> S. P is fed and returns images in Fu's input range (-1, 1); S sees P's output mapped back to [0, 1]."""

    def __init__(self, sigmas=SIGMAS_BVM, bright=True, p_base=16, p_levels=2, kernels="fu", p_out="linear",
                 p_residual=False, p_hf="none", p_res=1, fine_max=1.0, **s_options):
        """s_options: FrangiNet's zero_mean, train_kernels, c0, beta0, in_range, padding, head, gamma, lcn.
        p_out="tanh" bounds P's output to (-1, 1), the range of its input (a deviation; Fu: linear output). Trained runs
        had S inputs up to 26-47 on RECOVERY-FA19 (P's output turned into blobs far outside the image range).
        p_residual=True: P's output is x + P(x) with P's last layer zero-initialised, so P starts as the identity
        (a deviation; with Fu's plain P and similarity weight 0.1 the output became saturated blobs).
        p_hf: high-frequency path added to P's output at full resolution (deviation; P's two poolings plus bilinear
        upsampling smooth the image on CHASE). "conv": two 3x3 convolutions (8 channels, last zero-initialised) on
        the input; "gain": a learned scalar gain (init 0) times the input minus its Gaussian blur (sigma 1).
        p_res = r > 1 (deviation): P runs on an input r times finer than S's grid (the forward input x01 is on that fine
        grid); S's scales sigma <= fine_max are evaluated on P's output at the fine grid (kernel width sigma r) and their
        vesselness is area-averaged to S's grid; the coarser scales see P's output area-averaged to S's grid. The
        logit is on S's grid (r times coarser than the input)."""
        super().__init__()
        assert p_out in ("linear", "tanh")
        self.P = PreprocUNet(p_base, p_levels)
        self.S = FrangiNet(sigmas, bright, kernels=kernels, fine_res=p_res, fine_max=fine_max, **s_options)
        self.p_res = int(p_res)
        self.p_out, self.p_residual, self.p_hf = p_out, p_residual, p_hf
        assert p_hf in ("none", "conv", "gain")
        if p_hf == "conv":
            self.hf = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(8, 1, 3, padding=1))
            nn.init.zeros_(self.hf[2].weight)
            nn.init.zeros_(self.hf[2].bias)
        elif p_hf == "gain":
            self.hf_gain = nn.Parameter(torch.zeros(()))
            g = torch.exp(-torch.arange(-3, 4, dtype=torch.float32) ** 2 / 2)
            self.register_buffer("hf_kernel", (g / g.sum()).view(1, 1, 1, -1))
        if p_residual:
            nn.init.zeros_(self.P.head.weight)
            nn.init.zeros_(self.P.head.bias)
        self.mult = self.P.mult * self.p_res
        self.out_div = self.p_res  # output grid is p_res times coarser than the input

    def forward(self, x01, return_pre=False):
        xin = 2 * x01 - 1
        pre = self.P(xin)
        if self.p_residual:
            pre = pre + xin
        if self.p_hf == "conv":
            pre = pre + self.hf(xin)
        elif self.p_hf == "gain":
            k = self.hf_kernel
            blur = F.conv2d(F.pad(F.conv2d(F.pad(xin, (3, 3, 0, 0), mode="reflect"), k), (0, 0, 3, 3), mode="reflect"),
                            k.transpose(2, 3))
            pre = pre + self.hf_gain * (xin - blur)
        if self.p_out == "tanh":
            pre = torch.tanh(pre)
        if self.p_res > 1:
            s_hi = (pre + 1) / 2
            out = self.S(F.avg_pool2d(s_hi, self.p_res), s_hi)
        else:
            out = self.S((pre + 1) / 2)
        return (out, pre) if return_pre else out


class POnly(nn.Module):
    """Control without S: the preprocessing net alone, its output taken as the vessel logit (same input range)."""

    def __init__(self, p_base=16, p_levels=2):
        super().__init__()
        self.P = PreprocUNet(p_base, p_levels)
        self.mult = self.P.mult

    def forward(self, x01):
        return self.P(2 * x01 - 1)
