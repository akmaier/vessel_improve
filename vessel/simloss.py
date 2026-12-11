"""Scale-aware similarity for the preprocessing net (P + S, --sim-space=bands).

Fu's similarity sum (P(x) - x)^2 is dominated by low frequencies: smoothing away a thin vessel (contrast ~0.04 on
[0, 1]) costs almost nothing. Here the difference d = P(x) - x is split into a Gaussian (difference-of-Gaussians)
pyramid at Frangi-Net's scales sigma_1 < ... < sigma_K (times p_res on the fine grid):
    B_0 = d - G_1 d,  B_k = G_k d - G_{k+1} d,  B_K = G_K d (low pass),
and each band's squared error is divided by the energy of the same band of the input, so that every band costs as
much (relative to what the input has there) as every other. Scaled so that a difference proportional to the input
costs the same as Fu's pixel sum."""
import math
import torch
import torch.nn.functional as F


def _gauss(x, s):
    r = max(1, int(math.ceil(3 * s)))
    t = torch.arange(-r, r + 1, dtype=x.dtype, device=x.device)
    g = torch.exp(-t ** 2 / (2 * s * s))
    g = (g / g.sum()).view(1, 1, 1, -1)
    x = F.conv2d(F.pad(x, (r, r, 0, 0), mode="reflect"), g)
    return F.conv2d(F.pad(x, (0, 0, r, r), mode="reflect"), g.transpose(2, 3))


def bands(x, sigmas):
    levels = [x] + [_gauss(x, s) for s in sigmas]
    return [levels[k] - levels[k + 1] for k in range(len(sigmas))] + [levels[-1]]


def band_similarity(pre, xin, mask, sigmas, weights=None, eps=1e-8):
    """Sum over the FOV pixels of the band-normalised squared difference. pre, xin, mask: [B, 1, H, W] on one grid.
    weights: optional per-band factors (len(sigmas) + 1). Returns (loss, per-band relative residuals)."""
    bd, bx = bands(pre - xin, sigmas), bands(xin, sigmas)
    n = mask.sum().clamp_min(1)
    e = [((b ** 2) * mask).sum().detach() / n for b in bx]  # input energy per band (per FOV pixel)
    ebar = sum(e) / len(e)
    loss, rel = 0.0, []
    for k, (b, ek) in enumerate(zip(bd, e)):
        err = ((b ** 2) * mask).sum()
        rel.append(float(err.detach() / n / (ek + eps)))
        loss = loss + (1.0 if weights is None else weights[k]) * err * ebar / (ek + eps)
    return loss, rel


def frangi_scales(S, img01, img01_hi=None):
    """Per-scale vesselness vk_sigma of Frangi-Net S (a frozen copy: no gradient into S) on S's grid.
    img01: [B, 1, H, W] in [0, 1] on S's grid; img01_hi: the same on the fine grid (--p-res)."""
    S.record = {}
    S.vesselness(img01, img01_hi)
    rec, S.record = S.record, None
    return [rec[s]["vk"] for s in S.sigmas]


def frangi_similarity(S, pre01, x01, mask, R=1, one_sided=False, eps=1e-10):
    """Frangi-feature identity: sum over scales and FOV pixels of (vk(pre) - vk(x))^2 (one_sided: only loss of
    vesselness, relu(vk(x) - vk(pre))^2), each scale divided by the input's response energy at that scale and the
    sum scaled to the input's pixel variance (in Fu's [-1, 1] range), so that a relative error costs about as much as
    in Fu's pixel sum. pre01, x01 on the input grid (fine grid with R > 1); mask on S's grid.
    Returns (loss, per-scale relative residuals)."""
    lo = lambda a: F.avg_pool2d(a, R) if R > 1 else a
    hi = lambda a: a if R > 1 else None
    vp = frangi_scales(S, lo(pre01), hi(pre01))
    with torch.no_grad():
        vx = frangi_scales(S, lo(x01), hi(x01))
        n = mask.sum().clamp_min(1)
        xm = lo(x01)
        var = (((2 * xm - 1) - ((2 * xm - 1) * mask).sum() / n) ** 2 * mask).sum() / n
        e = [((v ** 2) * mask).sum() / n for v in vx]
    loss, rel = 0.0, []
    for a, b, ek in zip(vp, vx, e):
        d = torch.relu(b - a) if one_sided else a - b
        err = (d ** 2 * mask).sum()
        rel.append(float(err.detach() / n / (ek + eps)))
        loss = loss + err / (ek + eps)
    return loss * var / len(vp), rel


def frangi_weight(S, x01, R=1, q=0.99):
    """V(x) in [0, 1]: Frangi-Net's multiscale vesselness of the input (max over scales), divided by its q-quantile
    over the batch and clipped; on S's grid."""
    lo = lambda a: F.avg_pool2d(a, R) if R > 1 else a
    with torch.no_grad():
        S.record = None
        v = S.vesselness(lo(x01), x01 if R > 1 else None)
        f = v.flatten()
        f = f[torch.randperm(len(f), device=f.device)[:200_000]]
        return (v / torch.quantile(f, q).clamp_min(1e-8)).clamp(0, 1)
