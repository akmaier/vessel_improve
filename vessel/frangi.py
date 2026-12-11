"""Classic Frangi vesselness (Frangi et al., MICCAI 1998) for bright tubes on a dark background.

Images are polarity-canonical (vessels bright, plan section 1), so only lambda2 < 0 responds; this is
scikit-image's `frangi(..., black_ridges=False)`. The scale-normalised Hessian (sigma^2 * second derivatives)
is computed once per sigma on a fixed grid and reused for every parameter combination.
"""
import numpy as np
from skimage.feature import hessian_matrix, hessian_matrix_eigvals

SIGMA_GRID = tuple(0.5 * 2 ** (k / 2) for k in range(11))  # 0.5 ... 16


def eigen_stack(img, sigmas=SIGMA_GRID):
    """Per sigma: (l1, l2) with |l1| <= |l2|, from the sigma^2-normalised Hessian. Returns float32 [S, 2, H, W]."""
    out = np.empty((len(sigmas), 2) + img.shape, np.float32)
    for k, s in enumerate(sigmas):
        H = hessian_matrix(img.astype(np.float32), sigma=s, order="rc", use_gaussian_derivatives=True)
        e = hessian_matrix_eigvals([h * s * s for h in H])  # e[0] >= e[1]
        swap = np.abs(e[0]) > np.abs(e[1])
        l1 = np.where(swap, e[1], e[0])
        l2 = np.where(swap, e[0], e[1])
        out[k, 0], out[k, 1] = l1, l2
    return out


def vesselness(eig, idx, beta=0.5, c=None):
    """Max over the sigma indices `idx` of Frangi's measure for bright tubes.
    c=None: half the maximum Hessian Frobenius norm over the selected scales (Frangi's suggestion,
    scikit-image's default)."""
    l1, l2 = eig[idx, 0], eig[idx, 1]
    S = np.sqrt(l1 ** 2 + l2 ** 2)
    if c is None:
        c = 0.5 * float(S.max()) if S.max() > 0 else 1.0
    Rb2 = (l1 / np.where(l2 == 0, 1e-10, l2)) ** 2
    v = np.exp(-Rb2 / (2 * beta ** 2)) * (1 - np.exp(-S ** 2 / (2 * c ** 2)))
    v[l2 > 0] = 0
    return v.max(0)


SCALE_GRID = tuple(0.5 * 2 ** (k / 4) for k in range(21))  # 0.5 ... 16, quarter octaves


def ridge_scale(img, fov=None, sigmas=SCALE_GRID, top=0.05, gamma=0.75):
    """Label-free scale estimate (Lindeberg scale selection for ridges): per pixel the sigma that maximises the
    gamma-normalised ridge strength sigma^(2*gamma) * max(-lambda2, 0); returns the median of that sigma over the
    pixels whose maximal response is in the top `top` fraction (within the FOV).
    gamma = 3/4 is Lindeberg's choice for ridges. Measured 2026-11-23 on six datasets (20 training images each):
    the ratio estimate / label width is 0.55-1.09 with gamma = 3/4 and 0.92-2.60 with plain sigma^2 normalisation,
    which picks up large background structures (X-ray, fundus)."""
    m = fov > 0 if fov is not None else np.ones(img.shape, bool)
    best = np.full(img.shape, -np.inf, np.float32)
    arg = np.zeros(img.shape, np.int16)
    for k, s in enumerate(sigmas):
        H = hessian_matrix(img.astype(np.float32), sigma=s, order="rc", use_gaussian_derivatives=True)
        e = hessian_matrix_eigvals([h * s ** (2 * gamma) for h in H])
        swap = np.abs(e[0]) > np.abs(e[1])
        r = np.maximum(-np.where(swap, e[0], e[1]), 0)
        upd = r > best
        best[upd], arg[upd] = r[upd], k
    thr = np.quantile(best[m], 1 - top)
    sel = m & (best >= thr)
    return float(np.median(np.asarray(sigmas)[arg[sel]]))
