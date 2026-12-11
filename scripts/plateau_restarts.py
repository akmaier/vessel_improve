#!/usr/bin/env python3
"""Restart Frangi-Net / P + S runs that never left the starting plateau, with another training seed.

Cause (2026-11-25): Frangi-Net's rescaling head (w1: 1 -> 2, BatchNorm, w2: 2 -> 2, logit = z1 - z0) is the only
randomly initialised part of S. Its initial gain from vesselness to logit, sum_c (w2[1,c] - w2[0,c]) sign(w1[c]),
is negative for some seeds: vessels then start with a lower logit than background and training ends in the trivial
all-background solution (validation Dice ~0.15, test AUC ~0.5). Seed 3 (Frangi-Net, gain -1.39) and seed 4
(P + S, gain -0.99) failed this way on most datasets.
Selection uses validation data only: a run is restarted when its pooled validation Dice is below 0.6 x the median
of the other rounds of the same dataset and method. New seed: the smallest seed >= 5 (rounds use 0-4) whose initial
head gain is positive and that no other round of the dataset uses. Split and round stay the same; the old result is
moved to results/step1b/<tag>/first_start/ (kept, not overwritten). Runs that already carry a restart seed are
selected again only with --again (Andreas, 2026-11-26: try other seeds for runs that failed twice); their result is
moved to <tag>/seed<N>_start/. Covers Frangi-Net, P + S (also without the similarity term), step 2's
leave-one-modality-out runs (results/step2/lomo_*) and the P-size sweep (psize_*, ponly_*; ponly has no S, so its new
seed is only required to be unused). Runs with a Frangi-Net configuration (tags *_fix, *_v3 ... *_v6; step 2 with a
--tag-suffix) are restarted with the options recorded in their result (s_flags), reuse and few-shot runs with their
frozen Frangi-Net (--frozen-s) and --n-train. A monotone head (--s-head=monotone) and a frozen Frangi-Net cannot start
inverted, so for them every unused seed qualifies.
  plateau_restarts.py [--move] [--again]   prints the queue lines; --move also moves the old results aside;
                                           --again also selects runs that already carry a restart seed
"""
import glob, json, os, shutil, sys
from collections import defaultdict
import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from vessel.franginet import FrangiNet, Pipeline

TAGS = ("frangi", "hybrid", "hybrid_nosim", "psize_*", "ponly_*", "*_exactk", "*_thin", "*_exactk_thin", "*_fix", "*_v3", "*_v4", "*_v5", "*_v6")
LOMO = ("hybrid", "hybrid_nosim", "frangi", "p_only", "unet")
PY = "/cluster/maier/envs/vessel/bin/python"


def s_flags(d):
    """train_hybrid.py flags of the Frangi-Net fixes recorded in a result (none for runs before them)."""
    o, f = d.get("s_options") or {}, ""
    zm = o.get("zero_mean")
    f += " --zero-mean=1" if zm is True else (f" --zero-mean={zm}" if zm else "")
    f += f" --s-gamma={o['gamma']}" if o.get("gamma", 1.0) != 1.0 else ""
    f += " --fixed-kernels=1" if o.get("train_kernels") is False else ""
    f += f" --c0={o['c0']}" if o.get("c0") is not None else ""
    f += f" --beta0={o['beta0']}" if o.get("beta0") is not None else ""
    f += " --s-range=pm1" if o.get("in_range") == "pm1" else ""
    f += " --s-pad=reflect" if o.get("padding") == "reflect" else ""
    f += " --s-head=monotone" if o.get("head") == "monotone" else ""
    f += f" --s-lcn={o['lcn']}" if o.get("lcn") else ""
    f += f" --s-pool=lse --s-pool-tau={o['pool_tau']}" if o.get("pool") == "lse" else ""
    f += f" --s-soft-mask={o['soft_mask']}" if o.get("soft_mask") else ""
    f += " --log-c=1" if o.get("log_c") else ""
    f += " --s-scale-norm=1" if o.get("scale_norm") else ""
    f += f" --s-c-mode={o['c_mode']} --s-c-q={o['c_q']} --s-c-mult={o['c_mult']}" if o.get("c_mode") in ("image", "first") else ""
    f += f" --s-c-floor={o['c_floor']}" if o.get("c_floor") else ""
    f += f" --sigmas={','.join(str(x) for x in d['sigmas'])}" if d.get("sigmas") else ""
    f += " --log-beta=1" if o.get("log_beta") else ""
    f += " --s-scale-weight=1" if o.get("scale_weight") else ""
    f += f" --s-v-transform={o['v_transform']}" if o.get("v_transform", "none") != "none" else ""
    f += f" --ab-lr={d['ab_lr']}" if d.get("ab_lr", 1) != 1 else ""
    f += f" --reg-s={d['reg_s']}" if d.get("reg_s") else ""
    f += " --p-out=tanh" if d.get("p_out") == "tanh" else ""
    f += " --p-residual=1" if d.get("p_residual") else ""
    f += f" --lambda-s={d['lambda_s']}" if d.get("lambda_s", 0.1) != 0.1 else ""
    f += f" --s-warmup={d['s_warmup']}" if d.get("s_warmup") else ""
    f += f" --p-lr={d['p_lr']}" if d.get("p_lr", 1) != 1 else ""
    f += f" --fov-fill={int(d['fov_fill'])}" if d.get("fov_fill") else ""
    f += f" --fov-blend={d['fov_blend']}" if d.get("fov_blend") else ""
    f += f" --fov-near={d['fov_near']}" if d.get("fov_near", "nearest") != "nearest" else ""
    f += " --fov-noise=1" if d.get("fov_noise") else ""
    f += f" --fov-flat={d['fov_flat']}" if d.get("fov_flat") else ""
    f += f" --fov-erode={d['fov_erode']}" if d.get("fov_erode") else ""
    f += f" --loss-margin={d['loss_margin']}" if d.get("loss_margin") else ""
    f += f" --pred-margin={d['pred_margin']}" if d.get("pred_margin") else ""
    f += f" --noise={d['noise']}" if d.get("noise", 0.08) != 0.08 else ""
    f += f" --p-hf={d['p_hf']}" if d.get("p_hf", "none") != "none" else ""
    f += " --aa=0" if d.get("aa") is False else ""
    f += f" --warp={d['warp']}" if d.get("warp", "bilinear") != "bilinear" else ""
    f += f" --shear={d['shear']}" if d.get("shear", 0.3) != 0.3 else ""
    f += f" --lambda-sim-vessel={d['lambda_sim_vessel']}" if d.get("lambda_sim_vessel") else ""
    f += " --weight-orig=1" if d.get("weight_orig") else ""
    f += f" --p-res={d['p_res_opt']}" if d.get("p_res_opt", "1") != "1" else ""
    f += f" --fine-max={d['fine_max']}" if d.get("fine_max", 1.0) != 1.0 else ""
    f += f" --sim-warmup={d['sim_warmup']}" if d.get("sim_warmup") else ""
    f += f" --sim-space={d['sim_space']}" if d.get("sim_space", "pixel") != "pixel" else ""
    f += f" --sim-frangi-weight={d['sim_frangi_weight']}" if d.get("sim_frangi_weight", 1.0) != 1.0 else ""
    f += f" --sim-beta={d['sim_beta']}" if d.get("sim_beta", 10.0) != 10.0 else ""
    f += f" --sim-outside={d['sim_outside']}" if d.get("sim_outside") else ""
    f += f" --sim-band-weights={','.join(str(v) for v in d['sim_band_weights'])}" if d.get("sim_band_weights") else ""
    if d.get("lambda_s_sched", "const") != "const":
        f += (f" --lambda-s-sched={d['lambda_s_sched']} --lambda-s-start={d['lambda_s_start']}"
              f" --lambda-s-end={d['lambda_s_end']} --lambda-s-steps={d['lambda_s_steps']}")
    if d.get("sim_target"):
        f += f" --sim-target={d['sim_target']} --sim-eta={d['sim_eta']} --lambda-s-start={d['lambda_s_start']}"
    f += f" --kernels={d['kernels']}" if d.get("kernels", "fu") != "fu" and d.get("mode") else ""  # step 2
    if d.get("mode"):  # step 2 (train_hybrid.py restarts add the preprocessing net's size themselves)
        f += f" --p-base={d['p_base']} --p-levels={d['p_levels']}" if (d.get("p_base", 16), d.get("p_levels", 2)) != (16, 2) else ""
    f += f" --schedule=poly --steps={d['schedule_steps']}" if d.get("schedule") == "poly" else ""
    f += f" --aug={d['aug']}" if d.get("aug", "fu") != "fu" else ""
    f += f" --loss={d['loss']}" if d.get("loss", "focal") != "focal" else ""
    f += f" --tta={d['tta']}" if d.get("tta", "none") != "none" else ""
    return f


def head_gain(kind, seed, base=16, levels=2, d=None):
    """Initial gain from vesselness to the vessel logit of Fu's head for a training seed (d: the run's result)."""
    d = d or {}
    if kind in ("p_only", "unet", "ponly_ft", "unet_ft") or d.get("frozen_s") or kind == "swap" \
            or (d.get("s_options") or {}).get("head") == "monotone":
        return 1.0  # no S, a frozen S, or a monotone head (positive gain by construction)
    torch.manual_seed(seed)
    S = FrangiNet() if kind == "frangi" else Pipeline(p_base=base, p_levels=levels).S
    w = S.w2.weight.detach()[:, :, 0, 0]
    return float(((w[1] - w[0]) * torch.sign(S.w1.weight.detach().flatten())).sum())


def main(move, again):
    lines = []
    tags = sorted({os.path.basename(t) for p in TAGS for t in glob.glob(os.path.join(REPO, "results", "step1b", p))})
    for tag in tags:
        runs = defaultdict(dict)
        for f in glob.glob(os.path.join(REPO, "results", "step1b", tag, "*_r[0-9].json")):
            d = json.load(open(f))
            runs[d["dataset"]][d["round"]] = (d, f)
        for name, rr in sorted(runs.items()):
            used = {d.get("seed", r) for r, (d, _) in rr.items()}
            for r, (d, f) in sorted(rr.items()):
                others = [o["val_dice_pooled"] for q, (o, _) in rr.items() if q != r]
                if (d.get("seed", r) != r and not again) or len(others) < 2 or d["val_dice_pooled"] >= 0.6 * np.median(others):
                    continue
                pb, pl = d.get("p_base", 16), d.get("p_levels", 2)
                gain = lambda s: head_gain(d["model"], s, pb, pl, d)
                seed = next(s for s in range(5, 100) if s not in used and gain(s) > 0)
                used.add(seed)
                print(f"{tag} {name} r{r}: val Dice {d['val_dice_pooled']:.2f} vs median {np.median(others):.2f}, "
                      f"seed {d.get('seed', r)} (gain {gain(d.get('seed', r)):+.2f}) -> {seed} (gain {gain(seed):+.2f})", file=sys.stderr)
                extra = (f" --tag={tag}" if tag != d["model"] else "") + \
                        (f" --p-base={pb} --p-levels={pl}" if (pb, pl) != (16, 2) else "") + \
                        (f" --kernels={d['kernels']}" if d.get("kernels", "fu") != "fu" else "") + \
                        (f" --scale={d['scale_rule']}" if d.get("scale_rule", "mean") != "mean" else "") + \
                        s_flags(d) + \
                        (f" --frozen-s={d['frozen_s']}" if d.get("frozen_s") else "") + \
                        (f" --n-train={d['n_train']}" if d.get("train_ids") else "")
                lines.append(f"{PY} scripts/train_hybrid.py {name} {r} --model={d['model']}{extra} --seed={seed}")
                if move:
                    old = d.get("seed", r)
                    dst = os.path.join(os.path.dirname(f), "first_start" if old == r else f"seed{old}_start")
                    os.makedirs(dst, exist_ok=True)
                    for g in (f, f[:-5] + "_test.csv"):
                        if os.path.exists(g):
                            shutil.move(g, os.path.join(dst, os.path.basename(g)))
    lines += lomo(move, again)
    print("\n".join(lines))


def lomo(move, again):
    """Step 2, leave one modality out: one run per (model, held-out modality, round), its training summary in
    results/step2/lomo_<model>[_<suffix>]/_fold_<modality>_r<k>.json (val_dice_pooled = mean over the training
    datasets). A restart moves the summary and every held-out result of the run (label-free, oracle scale,
    P -> Frangi) and keeps the run's options and --tag-suffix."""
    lines = []
    tags = sorted(os.path.basename(os.path.dirname(f)) for f in
                  glob.glob(os.path.join(REPO, "results", "step2", "lomo_*", "_fold_*_r[0-9].json")))
    for t in sorted(set(tags)):
        m = next((m for m in sorted(LOMO, key=len, reverse=True)
                  if t == f"lomo_{m}" or t.startswith(f"lomo_{m}_")), None)
        suf = t[len(f"lomo_{m}"):] if m else ""
        if m is None or suf.startswith("_oracle_s"):
            continue
        base = os.path.join(REPO, "results", "step2", t)
        runs = defaultdict(dict)
        for f in glob.glob(os.path.join(base, "_fold_*_r[0-9].json")):
            d = json.load(open(f))
            mo, r = os.path.basename(f)[len("_fold_"):-len("_r0.json")], int(f[-6])
            runs[mo][r] = (d, f)
        for mo, rr in sorted(runs.items()):
            used = {d["seed"] for d, _ in rr.values()}
            for r, (d, f) in sorted(rr.items()):
                others = [o["val_dice_pooled"] for q, (o, _) in rr.items() if q != r]
                if (d["seed"] != r and not again) or len(others) < 2 or d["val_dice_pooled"] >= 0.6 * np.median(others):
                    continue
                gain = lambda s: head_gain(m, s, d=d)
                seed = next(s for s in range(5, 100) if s not in used and gain(s) > 0)
                used.add(seed)
                print(f"{t} {mo} r{r}: val Dice {d['val_dice_pooled']:.2f} vs median {np.median(others):.2f}, "
                      f"seed {d['seed']} (gain {gain(d['seed']):+.2f}) -> {seed} (gain {gain(seed):+.2f})", file=sys.stderr)
                extra = s_flags(d) + (f" --tag-suffix={suf[1:]}" if suf else "")
                lines.append(f"{PY} scripts/train_step2.py lomo {mo} {r} --model={m}{extra} --seed={seed}")
                if move:
                    sub = "first_start" if d["seed"] == r else f"seed{d['seed']}_start"
                    tags = [t, f"lomo_{m}_oracle_s{suf}"] + ([f"lomo_p_frangi{suf}"] if m == "hybrid" else [])
                    files = [f] + [os.path.join(REPO, "results", "step2", t, f"{n}_r{r}{e}")
                                   for t in tags for n in d["heldout"] for e in (".json", "_test.csv")]
                    for g in files:
                        if os.path.exists(g):
                            dst = os.path.join(os.path.dirname(g), sub)
                            os.makedirs(dst, exist_ok=True)
                            shutil.move(g, os.path.join(dst, os.path.basename(g)))
    return lines


if __name__ == "__main__":
    main("--move" in sys.argv, "--again" in sys.argv)
