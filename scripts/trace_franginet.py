#!/usr/bin/env python3
"""Stage-by-stage trace of trained Frangi-Net / Fu's full method (P + S), round 0, first test image (diagnosis only).

For every run of TAGS found: the rescaled input, S's input, per scale sigma the Hessian responses (x sigma^2), lambda1,
lambda2, Rb^2, S^2, 1 - exp(b S^2), the per-scale vesselness with the trained a, b, the polarity mask; the maximum over
scales, the arg-max scale, the head (affine in v in eval mode: logit = alpha v + beta) and the probability; AUC (all
vessels / thin vessels <= 2.5 px vs background) per stage in a 640 px window with the most thin centreline (chosen from
the label), and classic Frangi on the same grid. Public datasets only.
  trace_franginet.py trace DATASET OUTDIR      (cluster) writes OUTDIR/trace_<ds>.npz and .json
  trace_franginet.py plot NPZ JSON TAG OUT.png [SCALE_INDICES]   (needs matplotlib)
"""
import json, os, sys
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _imports():
    """Cluster-side dependencies (torch, data layer); plot() needs only numpy and matplotlib."""
    global torch, F, ndi, skeletonize, rescale, resize, roc_auc_score, load, split, FrangiNet, Pipeline, eigen_stack, classic_v
    import torch
    import torch.nn.functional as F
    from scipy import ndimage as ndi
    from skimage.morphology import skeletonize
    from skimage.transform import rescale, resize
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, REPO)
    from vessel.data import load, split
    from vessel.franginet import FrangiNet, Pipeline
    from vessel.frangi import eigen_stack, vesselness as classic_v
    torch.set_grad_enabled(False)
    torch.set_num_threads(4)


RUNS = "/cluster/maier/vessel_runs/step1b"
RESTRICTED = {"cornea_fau", "drive", "stare", "dca1", "ravir", "rose1", "rose2"}
WIN, CROP, MARGIN = 640, 200, 48  # analysis window / display crop (original px), margin (model px)


def main(n, OUT):
    assert n not in RESTRICTED, "restricted data must not be traced into figures"
    _imports()
    i = split(n, 0)["test"][0]
    d = load(n, i)
    x, lab, fov = d["canon"].astype(np.float32), d["label"] > 0, d["fov"] > 0
    sk = skeletonize(lab)
    wsk = 2 * ndi.distance_transform_edt(lab) - 1
    _, (iy, ix) = ndi.distance_transform_edt(~sk, return_indices=True)
    local_w = np.where(lab, wsk[iy, ix], 0)  # width of nearest centreline, per vessel pixel
    thin = lab & (local_w <= 2.5)
    c = min(CROP, *x.shape)
    dens = ndi.uniform_filter((sk & (wsk <= 2) & fov).astype(np.float32), c, mode="constant")
    h2 = c // 2
    dens[:h2], dens[x.shape[0] - (c - h2) + 1:], dens[:, :h2], dens[:, x.shape[1] - (c - h2) + 1:] = -1, -1, -1, -1
    cy, cx = np.unravel_index(np.argmax(dens), dens.shape)
    W = min(WIN, *x.shape)
    wy0 = int(np.clip(cy - W // 2, 0, x.shape[0] - W)); wx0 = int(np.clip(cx - W // 2, 0, x.shape[1] - W))
    print(n, i, x.shape, "crop centre", (cy, cx), "window", (wy0, wx0, W), flush=True)

    width = json.load(open(f"{REPO}/results/stats/{n}.json"))["width_train_px"]["area_over_length"]
    S_MEAN = 3.0 / width

    TAGS = [("frangi", "fu", "mean"), ("hybrid", "fu", "mean"), ("frangi_exactk", "exact", "mean"),
            ("hybrid_exactk", "exact", "mean"), ("hybrid_thin", "fu", "thin"), ("hybrid_exactk_thin", "exact", "thin")]


    def auc(score, pos, neg):
        if pos.sum() < 10 or neg.sum() < 10:
            return float("nan")
        return float(roc_auc_score(np.r_[np.ones(pos.sum()), np.zeros(neg.sum())], np.r_[score[pos], score[neg]]))


    def trace_S(S, xin):
        """All intermediates of FrangiNet S on xin [1,1,H,W]."""
        out = {"scales": []}
        v, arg = None, None
        for k, (s, Wk) in enumerate(zip(S.sigmas, S.kernels)):
            h = F.conv2d(xin, Wk, padding=Wk.shape[-1] // 2) * s ** 2
            hxx, hyy, hxy = h[:, 0:1], h[:, 1:2], h[:, 2:3]
            root = torch.sqrt(((hxx - hyy) ** 2 + 4 * hxy ** 2).clamp_min(1e-12))
            r1, r2 = 0.5 * (hxx + hyy + root), 0.5 * (hxx + hyy - root)
            l1 = torch.where(r1.abs() > r2.abs(), r1, r2)
            l2 = torch.where(r1.abs() < r2.abs(), r1, r2)
            rb2 = l2 ** 2 / (l1 ** 2).clamp_min(1e-12)
            s2 = l1 ** 2 + l2 ** 2
            e = torch.exp(S.a[k] * rb2)
            st = 1 - torch.exp(S.b[k] * s2)
            vk = e * st
            mask = (l1 < 0) if S.bright else (l1 > 0)
            vk = torch.where(mask, vk, torch.zeros_like(vk))
            out["scales"].append({kk: t[0, 0].numpy() for kk, t in dict(hxx=hxx, hyy=hyy, hxy=hxy, l1=l1, l2=l2, rb2=rb2, s2=s2,
                                                                         erb=e, st=st, vk=vk, mask=mask.float()).items()})
            if v is None:
                v, arg = vk, torch.zeros_like(vk)
            else:
                arg = torch.where(vk > v, torch.full_like(arg, k), arg)
                v = torch.maximum(v, vk)
        out["v"], out["arg"] = v[0, 0].numpy(), arg[0, 0].numpy()
        if getattr(S, "head", "fu") == "monotone":
            head = lambda u: F.softplus(S.gain) * S.bn1(u) + S.offset
        else:
            head = lambda u: (lambda z: z[:, 1:2] - z[:, 0:1])(S.w2(S.bn(S.w1(u))))
        lgt = head(v)
        out["logit"], out["prob"] = lgt[0, 0].numpy(), torch.sigmoid(lgt)[0, 0].numpy()
        # head is affine in v (eval mode): logit = alpha v + beta
        lg = head(torch.tensor([0.0, 1.0]).view(1, 1, 1, 2)).view(-1).numpy()
        out["head_alpha"], out["head_beta"] = float(lg[1] - lg[0]), float(lg[0])
        return out


    stats = {"dataset": n, "image": i, "shape": list(x.shape), "window": [wy0, wx0, W], "crop_centre": [int(cy), int(cx)],
             "s_mean": S_MEAN, "models": {}}
    saved = {"orig_x": x[cy - h2:cy - h2 + c, cx - h2:cx - h2 + c], "orig_lab": lab[cy - h2:cy - h2 + c, cx - h2:cx - h2 + c].astype(np.float32)}
    cache_scale = {}
    for tag, kern, rule in TAGS:
        ck = f"{RUNS}/{tag}/{n}_r0/best.pt"
        if not os.path.exists(ck):
            continue
        rf = f"{REPO}/results/step1b/{tag}/{n}_r0.json"
        finished = os.path.exists(rf)
        s = json.load(open(rf))["scale_factor"] if finished else (S_MEAN if rule == "mean" else max(S_MEAN, 2.0))
        thr = json.load(open(rf))["threshold"] if finished else float("nan")
        so = json.load(open(rf)).get("s_options") or {} if finished else {}
        po = json.load(open(rf)).get("p_out", "linear") if finished else "linear"
        pr = json.load(open(rf)).get("p_residual", False) if finished else False
        if s not in cache_scale:
            xs = rescale(x, s, order=1, anti_aliasing=s < 1, preserve_range=True).astype(np.float32)
            H, Wd = xs.shape
            rs = lambda a, o=1: resize(a.astype(np.float32), xs.shape, order=o) > 0.5
            cache_scale[s] = (xs, rs(lab), rs(thin), rs(fov, 0))
        xs, labs, thins, fovs = cache_scale[s]
        # window on model grid with margin
        y0, x0, Ws = int(wy0 * s), int(wx0 * s), int(W * s)
        Y0, X0 = max(0, y0 - MARGIN), max(0, x0 - MARGIN)
        Y1, X1 = min(xs.shape[0], y0 + Ws + MARGIN), min(xs.shape[1], x0 + Ws + MARGIN)
        Y1 -= (Y1 - Y0) % 4; X1 -= (X1 - X0) % 4
        xw = xs[Y0:Y1, X0:X1]
        inner = (slice(y0 - Y0, y0 - Y0 + Ws), slice(x0 - X0, x0 - X0 + Ws))
        win = lambda a: a[Y0:Y1, X0:X1][inner]
        L, T, M = win(labs), win(thins), win(fovs)
        BG = M & ~L
        if tag.startswith("hybrid"):
            net = Pipeline(kernels=kern, p_out=po, p_residual=pr, **so).eval()
            net.load_state_dict(torch.load(ck, map_location="cpu"))
            S = net.S
            pre = net(torch.from_numpy(xw)[None, None], return_pre=True)[1]
            sin = (pre + 1) / 2
        else:
            S = FrangiNet(kernels=kern, **so).eval()
            S.load_state_dict(torch.load(ck, map_location="cpu"))
            pre, sin = None, torch.from_numpy(xw)[None, None]
        S0 = FrangiNet(kernels=kern, **so)
        tr = trace_S(S, sin)
        sinw = sin[0, 0].numpy()[inner]
        m = {"finished": finished, "s": s, "kernels": kern, "thr": thr,
             "a": S.a.tolist(), "b": S.b.tolist(),
             "kernel_rel_change": [float((Wk - W0).norm() / W0.norm()) for Wk, W0 in zip(S.kernels, S0.kernels)],
             "head_alpha": tr["head_alpha"], "head_beta": tr["head_beta"],
             "w1": S.w1.weight.view(-1).tolist(), "b1": S.w1.bias.tolist(), "bn_mean": S.bn.running_mean.tolist(),
             "bn_var": S.bn.running_var.tolist(), "bn_gamma": S.bn.weight.tolist(), "bn_beta": S.bn.bias.tolist(),
             "n_vessel": int(L.sum()), "n_thin": int(T.sum()), "n_bg": int(BG.sum()),
             "auc_input": [auc(win(xs), L & M, BG), auc(win(xs), T & M, BG)],
             "sin_pct_fov": np.percentile(sinw[M], [0, 1, 50, 99, 100]).tolist(),
             "sin_frac_outside01": float(((sinw[M] < 0) | (sinw[M] > 1)).mean()),
             "sin_median_vessel_bg_thin": [float(np.median(sinw[L & M])), float(np.median(sinw[BG])), float(np.median(sinw[T & M]))]}
        if pre is not None:
            m["auc_sin"] = [auc(sinw, L & M, BG), auc(sinw, T & M, BG)]
        m["scales"] = []
        for k, sc in enumerate(tr["scales"]):
            g = {kk: v[inner] for kk, v in sc.items()}
            m["scales"].append({"sigma": S.sigmas[k],
                                "auc_vk": [auc(g["vk"], L & M, BG), auc(g["vk"], T & M, BG)],
                                "mask_frac_vessel_thin_bg": [float(g["mask"][L & M].mean()), float(g["mask"][T & M].mean()), float(g["mask"][BG].mean())],
                                "s2_median_vessel_thin_bg": [float(np.median(g["s2"][L & M])), float(np.median(g["s2"][T & M])), float(np.median(g["s2"][BG]))],
                                "s2_p99_bg": float(np.percentile(g["s2"][BG], 99)),
                                "st_median_vessel_thin_bg": [float(np.median(g["st"][L & M])), float(np.median(g["st"][T & M])), float(np.median(g["st"][BG]))],
                                "erb_median_vessel_thin_bg": [float(np.median(g["erb"][L & M])), float(np.median(g["erb"][T & M])), float(np.median(g["erb"][BG]))],
                                "vk_median_vessel_thin_bg": [float(np.median(g["vk"][L & M])), float(np.median(g["vk"][T & M])), float(np.median(g["vk"][BG]))],
                                "l1_median_thin": float(np.median(g["l1"][T & M]))})
        v, arg, prob = tr["v"][inner], tr["arg"][inner], tr["prob"][inner]
        m["auc_v"] = [auc(v, L & M, BG), auc(v, T & M, BG)]
        m["auc_prob"] = [auc(prob, L & M, BG), auc(prob, T & M, BG)]
        m["v_pct_vessel_thin_bg"] = [np.percentile(v[L & M], [50, 90]).tolist(), np.percentile(v[T & M], [50, 90]).tolist(), np.percentile(v[BG], [50, 99]).tolist()]
        m["argmax_hist_vessel"] = np.bincount(arg[L & M & (v > 0)].astype(int), minlength=8).tolist()
        m["argmax_hist_thin"] = np.bincount(arg[T & M & (v > 0)].astype(int), minlength=8).tolist()
        m["frac_v0_vessel_thin"] = [float((v[L & M] == 0).mean()), float((v[T & M] == 0).mean())]
        if finished:
            m["recall_at_thr_vessel_thin"] = [float((prob[L & M] >= thr).mean()), float((prob[T & M] >= thr).mean())]
            m["fpr_at_thr"] = float((prob[BG] >= thr).mean())
        # classic Frangi on the same model-grid window (input to S, and raw input)
        for nm, img in (("classic_on_sin", sin[0, 0].numpy()), ("classic_on_xs", xw)):
            eig = eigen_stack(img, (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0))
            cv = classic_v(eig, list(range(8)))[inner]
            m[nm] = [auc(cv, L & M, BG), auc(cv, T & M, BG)]
            if nm == "classic_on_xs":
                classic = cv
        stats["models"][tag] = m
        print(tag, json.dumps({k: m[k] for k in ("s", "auc_input", "auc_v", "auc_prob", "classic_on_xs", "head_alpha")}), flush=True)
        # display crop (CROP original px around centre), in window coords on model grid
        cy_s, cx_s = int((cy - wy0) * s), int((cx - wx0) * s)
        hc = int(h2 * s)
        dc = (slice(max(0, cy_s - hc), cy_s + hc), slice(max(0, cx_s - hc), cx_s + hc))
        pfx = tag + "/"
        saved[pfx + "xs"] = win(xs)[dc]
        saved[pfx + "lab"] = L[dc].astype(np.float32)
        saved[pfx + "thin"] = T[dc].astype(np.float32)
        saved[pfx + "sin"] = sinw[dc]
        for k, sc in enumerate(tr["scales"]):
            for kk in ("hxx", "hyy", "hxy", "l1", "l2", "s2", "rb2", "st", "vk", "mask"):
                saved[f"{pfx}k{k}/{kk}"] = sc[kk][inner][dc]
        saved[pfx + "v"], saved[pfx + "arg"], saved[pfx + "prob"] = v[dc], arg[dc], prob[dc]
        saved[pfx + "classic"] = classic[dc]

    json.dump(stats, open(f"{OUT}/trace_{n}.json", "w"), indent=1)
    np.savez_compressed(f"{OUT}/trace_{n}.npz", **{k: np.asarray(v, np.float32) for k, v in saved.items()})
    print("wrote", n)


def plot(npz, js, tag, out, scales="0,1,2,4,7"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    z = np.load(npz)
    st = json.load(open(js))
    m = st["models"][tag]
    p = tag + "/"
    SC = [int(a) for a in scales.split(",")]
    cols = ["hxx·σ²", "hyy·σ²", "hxy·σ²", "λ1", "S² (log10)", "Rb²", "1-exp(bS²)", "vk", "mask λ1<0"]
    nrow = 2 + len(SC)
    fig, ax = plt.subplots(nrow, len(cols), figsize=(2.1 * len(cols), 2.15 * nrow))
    for a in ax.flat:
        a.set_xticks([]); a.set_yticks([])


    def show(a, img, title, cmap="gray", vmin=None, vmax=None, sym=False):
        img = img.astype(np.float32)
        if sym:
            r = np.percentile(np.abs(img), 99.5) or 1e-6
            vmin, vmax, cmap = -r, r, "RdBu_r"
        im = a.imshow(img, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest")
        a.set_title(title, fontsize=7)
        cb = plt.colorbar(im, ax=a, fraction=0.046, pad=0.02); cb.ax.tick_params(labelsize=5)


    lab = z[p + "lab"]; thin = z[p + "thin"]
    show(ax[0, 0], z["orig_x"], "input crop (orig grid)", vmin=0, vmax=1)
    show(ax[0, 1], z["orig_lab"], "label (orig grid)", vmin=0, vmax=1)
    show(ax[0, 2], z[p + "xs"], f"rescaled input s={m['s']:.2f}", vmin=0, vmax=1)
    show(ax[0, 3], lab + thin, "label model grid\n(2=thin ≤2.5px orig)", vmin=0, vmax=2)
    show(ax[0, 4], z[p + "sin"], f"S input  [{m['sin_pct_fov'][0]:.2f},{m['sin_pct_fov'][-1]:.2f}]")
    show(ax[0, 5], z[p + "v"], f"max_k vk  AUC {m['auc_v'][0]:.3f}/{m['auc_v'][1]:.3f}")
    show(ax[0, 6], z[p + "arg"], "argmax σ index", cmap="viridis", vmin=0, vmax=7)
    show(ax[0, 7], z[p + "prob"], f"prob AUC {m['auc_prob'][0]:.3f}/{m['auc_prob'][1]:.3f}", vmin=0, vmax=1)
    thr = m["thr"]
    if thr == thr:
        show(ax[0, 8], (z[p + "prob"] >= thr).astype(np.float32) + 0 * lab, f"prob ≥ thr {thr:.2f}", vmin=0, vmax=1)
    for r, k in enumerate(SC, start=1):
        s = m["scales"][k]
        g = lambda kk: z[f"{p}k{k}/{kk}"]
        show(ax[r, 0], g("hxx"), f"σ={s['sigma']}  hxx", sym=True)
        show(ax[r, 1], g("hyy"), "hyy", sym=True)
        show(ax[r, 2], g("hxy"), "hxy", sym=True)
        show(ax[r, 3], g("l1"), f"λ1 (thin med {s['l1_median_thin']:.3f})", sym=True)
        show(ax[r, 4], np.log10(g("s2") + 1e-8), f"log S² v/thin/bg\n{s['s2_median_vessel_thin_bg'][0]:.1e}/{s['s2_median_vessel_thin_bg'][1]:.1e}/{s['s2_median_vessel_thin_bg'][2]:.1e}", cmap="magma")
        show(ax[r, 5], g("rb2"), "Rb²", vmin=0, vmax=1)
        show(ax[r, 6], g("st"), f"1-exp(bS²), b={m['b'][k]:.2f}")
        show(ax[r, 7], g("vk"), f"vk a={m['a'][k]:.2f} AUC {s['auc_vk'][0]:.2f}/{s['auc_vk'][1]:.2f}")
        show(ax[r, 8], g("mask"), "mask", vmin=0, vmax=1)
    r = nrow - 1
    show(ax[r, 0], z[p + "classic"], f"classic Frangi on xs\nAUC {m['classic_on_xs'][0]:.3f}/{m['classic_on_xs'][1]:.3f}")
    for c in range(1, len(cols)):
        ax[r, c].axis("off")
    ax[r, 1].text(0, 0.5, f"{st['dataset']} img {st['image']}  {tag}  kernels={m['kernels']}  finished={m['finished']}\n"
                  f"AUC (all/thin): input {m['auc_input'][0]:.3f}/{m['auc_input'][1]:.3f}  "
                  + (f"S-input {m['auc_sin'][0]:.3f}/{m['auc_sin'][1]:.3f}  " if 'auc_sin' in m else "")
                  + f"v {m['auc_v'][0]:.3f}/{m['auc_v'][1]:.3f}  classic(on S-in) {m['classic_on_sin'][0]:.3f}/{m['classic_on_sin'][1]:.3f}\n"
                  f"head: logit = {m['head_alpha']:.2f} v + {m['head_beta']:.2f};  frac thin with v=0: {m['frac_v0_vessel_thin'][1]:.2f}\n"
                  f"argmax hist thin: {m['argmax_hist_thin']}\nkernel rel change: {[round(a, 2) for a in m['kernel_rel_change']]}",
                  fontsize=8, va="center", transform=ax[r, 1].transAxes)
    fig.tight_layout(pad=0.3)
    fig.savefig(out, dpi=110)
    print("wrote", out)


if __name__ == "__main__":
    if sys.argv[1] == "trace":
        main(sys.argv[2], sys.argv[3])
    else:
        plot(*sys.argv[2:])
