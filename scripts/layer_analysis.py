#!/usr/bin/env python3
"""Layer-by-layer forward/backward analysis of Frangi-Net (and P of P + S) on a VALIDATION crop.
Usage: layers.py DATASET OUT_PREFIX MODEL_SPEC ...   MODEL_SPEC = name=kind:path[:s]; public datasets only; diagnosis tool  (kind frangi|hybrid; path a
shorttrain .pt (dict with opts) or a step1b best.pt (Fu config; then s must be given))
Writes OUT_PREFIX.json (stats) and OUT_PREFIX.npz (maps on the original-grid crop for plotting)."""
import json, sys
import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.transform import rescale, resize
from sklearn.metrics import roc_auc_score

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
from vessel.data import load, split
from vessel.franginet import FrangiNet, Pipeline

torch.set_num_threads(4)
n, out = sys.argv[1], sys.argv[2]
specs = sys.argv[3:]
i = split(n, 0)["val"][0]
d = load(n, i)
x, lab, fov = d["canon"].astype(np.float32), d["label"] > 0, d["fov"] > 0
sk = skeletonize(lab)
wsk = 2 * ndi.distance_transform_edt(lab) - 1
_, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
lw = np.where(lab, wsk[iy, ix], 0)
C, M = 320, 64
dens = ndi.uniform_filter((sk & (wsk <= 2) & fov).astype(np.float32), C, mode="constant")
h2 = C // 2 + M
dens[:h2], dens[-h2:], dens[:, :h2], dens[:, -h2:] = -1, -1, -1, -1
cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
big = (slice(cy - h2, cy + h2), slice(cx - h2, cx + h2))
inner = (slice(M, M + C), slice(M, M + C))
xb = x[big]
L = lab[big][inner]
cls = {"thin": (sk & (wsk <= 2))[big][inner], "thick": (lab & (lw >= 4))[big][inner],
       "bg": (fov & ~ndi.binary_dilation(lab, iterations=2))[big][inner]}
print(n, i, {k: int(v.sum()) for k, v in cls.items()}, flush=True)


def sep(a, pos, neg):
    if pos.sum() < 5 or neg.sum() < 5:
        return float("nan")
    s = np.r_[a[pos], a[neg]]
    if np.ptp(s) == 0:
        return 0.5
    u = roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], s)
    return float(u)


def focal(logit, y, A=0.9, G=2.0):
    p = torch.sigmoid(logit)
    return (-A * ((y - p) * y) ** G * torch.log(p.clamp(1e-8, 1)) * y
            - (1 - A) * (p * (1 - y)) ** G * torch.log((1 - p).clamp(1e-8, 1)) * (1 - y))


def weight_map(lb):
    w = np.ones(lb.shape, np.float32)
    s_ = skeletonize(lb)
    dist = ndi.distance_transform_edt(lb)
    _, (jy, jx) = ndi.distance_transform_edt(~s_, return_indices=True)
    dd = 2 * dist[jy, jx]
    w[lb] = np.clip(1 / (0.18 * np.maximum(dd[lb], 1e-3)), 1, 5)
    return w


res, maps = {"dataset": n, "image": i, "classes": {k: int(v.sum()) for k, v in cls.items()}, "models": {}}, {}
maps["input"], maps["label"] = xb[inner], L.astype(np.float32)
for k, v in cls.items():
    maps["cls_" + k] = v.astype(np.float32)
for spec in specs:
    name, rest = spec.split("=", 1)
    kind, path, *sarg = rest.split(":")
    z = None if path == "init" else torch.load(path, map_location="cpu")
    if z is None:
        torch.manual_seed(5)
        opts, state, s = {}, None, float(sarg[0])
    elif isinstance(z, dict) and "opts" in z:
        opts, state, s = dict(z["opts"]), z["state"], z["s"]
    else:
        opts, state, s = {}, z, float(sarg[0])
    model = (FrangiNet if kind == "frangi" else Pipeline)(**opts)
    if state is not None:
        model.load_state_dict(state)
    model.eval()
    xs = rescale(xb, s, order=1, anti_aliasing=s < 1, preserve_range=True).astype(np.float32) if s != 1 else xb
    H, W = xs.shape
    ph, pw = -H % 4, -W % 4
    xt = torch.from_numpy(np.pad(xs, ((0, ph), (0, pw)), mode="reflect"))[None, None].requires_grad_(True)
    labs = resize(lab[big].astype(np.float32), xs.shape, order=1) > 0.5
    fovs = resize(fov[big].astype(np.float32), xs.shape, order=0) > 0.5
    y = torch.from_numpy(np.pad(labs, ((0, ph), (0, pw))).astype(np.float32))[None, None]
    m = torch.from_numpy(np.pad(fovs, ((0, ph), (0, pw))).astype(np.float32))[None, None]
    wm = torch.from_numpy(np.pad(weight_map(labs), ((0, ph), (0, pw)), constant_values=1))[None, None]
    if kind == "frangi":
        S, sin, pre = model, xt, None
    else:
        S = model.S
        pre = model.P(2 * xt - 1)
        if getattr(model, "p_residual", False):
            pre = pre + (2 * xt - 1)
        if getattr(model, "p_out", "linear") == "tanh":
            pre = torch.tanh(pre)
        pre.retain_grad()
        sin = (pre + 1) / 2
    u = S.prepare(sin) if hasattr(S, "prepare") else sin
    gamma = getattr(S, "gamma", 1.0)
    layers = {}
    vks = []
    for k_, (sg, Wk) in enumerate(zip(S.sigmas, S.kernels)):
        r = Wk.shape[-1] // 2
        h = (F.conv2d(F.pad(u, (r,) * 4, mode="reflect"), Wk) if getattr(S, "padding", "zeros") == "reflect"
             else F.conv2d(u, Wk, padding=r)) * sg ** (2 * gamma)
        hxx, hyy, hxy = h[:, 0:1], h[:, 1:2], h[:, 2:3]
        root = torch.sqrt(((hxx - hyy) ** 2 + 4 * hxy ** 2).clamp_min(1e-12))
        r1, r2 = 0.5 * (hxx + hyy + root), 0.5 * (hxx + hyy - root)
        l1 = torch.where(r1.abs() > r2.abs(), r1, r2)
        l2 = torch.where(r1.abs() < r2.abs(), r1, r2)
        rb2 = l2 ** 2 / (l1 ** 2).clamp_min(1e-12)
        s2 = l1 ** 2 + l2 ** 2
        erb = torch.exp(S.a[k_] * rb2)
        st = 1 - torch.exp(S.b[k_] * s2)
        vraw = erb * st
        mask = (l1 < 0).float()
        vk = vraw * mask
        for t_ in (h, l1, s2, erb, st, vraw, vk):
            t_.retain_grad()
        layers[sg] = dict(hxx=hxx, l1=l1, l2=l2, rb2=rb2, s2=s2, erb=erb, st=st, vraw=vraw, mask=mask, vk=vk, h=h)
        vks.append(vk)
    V = torch.stack(vks, 0)
    v, arg = V.max(0)
    v.retain_grad()
    if getattr(S, "head", "fu") == "monotone":
        logit = F.softplus(S.gain) * S.bn1(v) + S.offset
    else:
        zz = S.w2(S.bn(S.w1(v)))
        logit = zz[:, 1:2] - zz[:, 0:1]
    logit.retain_grad()
    Lf = (focal(logit, y) * wm * m).sum()
    Lf.backward(retain_graph=pre is not None)
    crop = lambda t: t.detach()[0, 0, :H, :W].numpy()
    back = lambda a: (resize(a, xb.shape, order=1, preserve_range=True) if s != 1 else a)[inner]
    st_ = {"s": s, "opts": {k: (v_ if isinstance(v_, (int, float, str, bool, type(None))) else str(v_)) for k, v_ in opts.items()},
           "a": S.a.tolist(), "b": S.b.tolist(), "loss_focal": float(Lf), "layers": {}, "grad": {}}
    ga = lambda t: crop(t.grad) if t.grad is not None else np.zeros((H, W), np.float32)

    def stats(name_, arr, garr=None):
        a_ = back(arr)
        e = {"auc_thin_bg": sep(a_, cls["thin"], cls["bg"]), "auc_thick_bg": sep(a_, cls["thick"], cls["bg"]),
             "auc_thin_thick": sep(a_, cls["thin"], cls["thick"]),
             "pct": {c: np.percentile(a_[msk], [5, 50, 95]).tolist() for c, msk in cls.items() if msk.sum()}}
        if garr is not None:
            g_ = np.abs(back(garr))
            e["grad_med"] = {c: float(np.median(g_[msk])) for c, msk in cls.items() if msk.sum()}
            e["grad_mean"] = {c: float(np.mean(g_[msk])) for c, msk in cls.items() if msk.sum()}
        st_["layers"][name_] = e
        return a_

    stats("input(S)", crop(sin) if pre is None else crop(sin), ga(xt) if pre is None else crop(pre.grad))
    for sg, ly in layers.items():
        for nm in ("hxx", "l1", "rb2", "s2", "erb", "st", "vraw", "mask", "vk"):
            arr = crop(ly[nm])
            g = ga(ly[nm]) if nm in ("l1", "s2", "erb", "st", "vraw", "vk") else None
            a_ = stats(f"{nm}@{sg}", arr, g)
            if sg in (0.5, 1.0, 2.0, 4.0) and nm in ("l1", "s2", "erb", "st", "vk", "mask"):
                maps[f"{name}/{nm}@{sg}"] = a_.astype(np.float32)
        st_["grad"][f"kernel@{sg}"] = float(S.kernels[list(layers).index(sg)].grad.norm()) if S.kernels[list(layers).index(sg)].grad is not None else 0.0
    va = stats("v(max)", crop(v), ga(v))
    stats("logit", crop(logit), ga(logit))
    maps[f"{name}/v"], maps[f"{name}/logit"] = va.astype(np.float32), back(crop(logit)).astype(np.float32)
    maps[f"{name}/arg"] = back(crop(arg.float())).astype(np.float32)
    maps[f"{name}/sin"] = back(crop(sin)).astype(np.float32)
    # hard max / mask bookkeeping
    A = back(crop(arg.float())).round()
    vb = back(crop(v))
    st_["argmax_share"] = {c: np.bincount(A[msk & (vb > 0)].astype(int), minlength=len(S.sigmas)).tolist() for c, msk in cls.items()}
    st_["dead_v0"] = {c: float((vb[msk] <= 0).mean()) for c, msk in cls.items()}
    st_["grad"].update({"a": S.a.grad.tolist() if S.a.grad is not None else None,
                        "b": S.b.grad.tolist() if S.b.grad is not None else None})
    for pn, p_ in S.named_parameters():
        if pn in ("gain", "offset") or pn.startswith(("w1", "w2", "bn")):
            st_["grad"][pn] = float(p_.grad.norm()) if p_.grad is not None else None
    # Adam: step ~ lr per step regardless of grad size -> relative step = lr / |param|
    st_["adam_rel_step_b"] = [5e-5 / abs(float(b_)) for b_ in S.b]
    st_["adam_rel_step_a"] = [5e-5 / abs(float(a_)) for a_ in S.a]
    if pre is not None:
        gf = crop(pre.grad)
        pre_np = crop(pre)
        gsim = 2 * 0.1 * (pre_np - crop(2 * xt - 1)) * crop(m)
        st_["P"] = {"dfocal_dpre_med_abs": {c: float(np.median(np.abs(back(gf))[msk])) for c, msk in cls.items()},
                    "dsim_dpre_med_abs": {c: float(np.median(np.abs(back(gsim))[msk])) for c, msk in cls.items()},
                    "dfocal_dpre_sum_abs": float(np.abs(gf).sum()), "dsim_dpre_sum_abs": float(np.abs(gsim).sum())}
        # gradient norms on P's head and first layer: focal vs similarity vs weight decay
        P = model.P
        params = [P.head.weight, P.down[0][0].weight]
        gfoc = torch.autograd.grad(Lf, params, retain_graph=True, allow_unused=True)
        Ls = 0.1 * (((pre - (2 * xt - 1)) ** 2) * m).sum()
        gsm = torch.autograd.grad(Ls, params, retain_graph=True)
        nrm = lambda g: float(g.norm()) if g is not None else 0.0
        st_["P"]["grad_norm_head"] = {"focal": nrm(gfoc[0]), "similarity": nrm(gsm[0]), "weight_decay": float((0.4 * P.head.weight).norm())}
        st_["P"]["grad_norm_first"] = {"focal": nrm(gfoc[1]), "similarity": nrm(gsm[1]), "weight_decay": float((0.4 * P.down[0][0].weight).norm())}
        st_["P"]["corr_pre_input"] = float(np.corrcoef(pre_np.ravel(), crop(2 * xt - 1).ravel())[0, 1])
        maps[f"{name}/dLdpre"] = back(gf).astype(np.float32)
    res["models"][name] = st_
    print(name, "loss", float(Lf), "v auc thin/bg", st_["layers"]["v(max)"]["auc_thin_bg"], flush=True)
json.dump(res, open(out + ".json", "w"), indent=1)
np.savez_compressed(out + ".npz", **maps)
print("wrote", out)
