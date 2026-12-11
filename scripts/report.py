#!/usr/bin/env python3
"""Tables for docs/results.md, from the result files (plan section 5).

Per dataset and condition: mean ± SD over the rounds (five seeds on fixed test sets, five folds elsewhere), each
round's value being the mean over its test images. Paired comparisons are per image: an image's value is its mean
over the rounds in which it is a test image (all five on a fixed test set, one under cross-validation); Δ = A − B on
the images both conditions evaluated, with a bootstrap 95 % CI of the mean Δ over images (10,000 resamples) and the
two-sided Wilcoxon signed-rank p (uncorrected). Primary metric: centreline F1 (2 px) on cornea_fau (tracings, no
vessel masks), Dice elsewhere.
Runs moved to <tag>/first_start/ or <tag>/seed<N>_start/ (failed starts, scripts/plateau_restarts.py) are not
counted; they are listed in the restart table.
Run on the cluster clone: the cornea per-image files stay there (.gitignore).
  report.py [--suffix=v5] > /tmp/tables.md
--suffix=NAME: the tables of the runs with a Frangi-Net configuration tagged NAME (step 1b <tag>_NAME, step 2
<tag>_NAME, e.g. hybrid_v5, reuse_S_from_hrf_v5, k1_scratch_v5, lomo_hybrid_v5, k1_swap_v5); the U-Net and classic
Frangi do not depend on it and keep their tags. Without it: Fu's configuration (tags without suffix).
"""
import csv, glob, json, os, re, sys
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(REPO, "results")
CENTRELINE = {"cornea_fau"}
SWEEP = ["cornea_fau", "drive", "dca1", "arcade", "recovery_fa", "octa500_6m"]
SUF = next(("_" + a.split("=", 1)[1].lstrip("_") for a in sys.argv[1:] if a.startswith("--suffix=")), "")


def V(tag):
    """Tag of a Frangi-Net-based run in the configuration chosen by --suffix."""
    return tag + SUF


NAMES = {"frangi_indomain": "Frangi", "unet_indomain": "U-Net", V("step1b/frangi"): "Frangi-Net",
         V("step1b/hybrid"): "Fu's full method"}


def primary(name):
    return "cl_f1" if name in CENTRELINE else "dice"


def runs(path):
    """{dataset: [(round, json, per-image rows)]} of the counted runs in results/<path>/."""
    out = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(R, path, "*_r[0-9].json"))):
        if os.path.basename(f).startswith("_fold_"):  # step 2 training summaries
            continue
        d = json.load(open(f))
        c = f[:-5] + "_test.csv"
        rows = list(csv.DictReader(open(c))) if os.path.exists(c) else []
        out[d["dataset"]].append((d["round"], d, rows))
    return out


def per_image(rr, key):
    acc = defaultdict(list)
    for _, _, rows in rr:
        for r in rows:
            acc[r["id"]].append(float(r[key]))
    return {i: np.mean(v) for i, v in acc.items()}


def cell(rr, key, n=False):
    if not rr:
        return "–"
    v = [d["test_mean"][key] for _, d, _ in rr]
    s = f"{np.mean(v):.3f} ± {np.std(v, ddof=1):.3f}" if len(v) > 1 else f"{v[0]:.3f}"
    return s + (f" ({len(v)})" if n or len(v) != 5 else "")


def compare(a, b, key):
    pa, pb = per_image(a, key), per_image(b, key)
    ids = sorted(set(pa) & set(pb))
    if len(ids) < 2:
        return None
    d = np.array([pa[i] - pb[i] for i in ids])
    boot = d[np.random.default_rng(0).integers(0, len(d), (10000, len(d)))].mean(1)  # same resamples for every table
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), p, len(d)


def fmt_cmp(c):
    if c is None:
        return "–"
    m, lo, hi, p, n = c
    return f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}] p={p:.2g} n={n}"


def table(header, rows):
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print()


def main():
    st = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(R, "stats", "*.json"))}
    names = ["cornea_fau"] + sorted((n for n in st if n != "cornea_fau"), key=lambda n: (st[n]["modality"], n))
    mod = lambda n: st.get(n, {}).get("modality", "?")
    C = {k: runs(k) for k in NAMES}

    print(f"Frangi-Net configuration: the runs tagged {SUF} (U-Net and classic Frangi unchanged)\n" if SUF else
          "Frangi-Net configuration: Fu's\n")
    print("### Dataset statistics (cornea_fau left out: its statistics stay on the cluster)\n")
    rows = []
    for n in names:
        if n == "cornea_fau" or n not in st:
            continue
        d = st[n]
        w, sg = d["width_train_px"]["area_over_length"], d["ridge_sigma_median"]
        rows.append([n, mod(n), str(d["polarity_check"]), f"{w:.2f}", f"{sg:.2f}", f"{w / sg:.2f}",
                     f"{100 * d['vessel_fraction_median']:.1f} %"])
    table(["Dataset", "Modality", "Polarity check", "w (px)", "σ*", "w / σ*", "Vessel fraction"], rows)

    print("### In-domain\n")
    for key, title in (("primary", "Primary metric (cornea_fau: centreline F1; others: Dice)"),
                       ("cl_f1", "Centreline F1 (2 px)"), ("auc", "ROC-AUC")):
        print(f"{title}, mean ± SD over rounds:\n")
        table(["Dataset", "Modality"] + list(NAMES.values()),
              [[n, mod(n)] + [cell(C[k].get(n), primary(n) if key == "primary" else key) for k in NAMES]
               for n in names])

    print("Paired per image, primary metric, Δ [95 % CI] Wilcoxon p:\n")
    pairs = [(V("step1b/hybrid"), "unet_indomain"), (V("step1b/hybrid"), V("step1b/frangi")),
             (V("step1b/frangi"), "frangi_indomain")]
    table(["Dataset"] + [f"{NAMES[a]} − {NAMES[b]}" for a, b in pairs],
          [[n] + [fmt_cmp(compare(C[a].get(n, []), C[b].get(n, []), primary(n))) for a, b in pairs] for n in names])

    print("### Classic Frangi across modalities (leave one dataset out), primary metric and AUC\n")
    tr = json.load(open(os.path.join(R, "frangi_transfer", "summary.json")))["results"]
    rows = []
    for n in names:
        r = [n, cell(C["frangi_indomain"].get(n), primary(n)), cell(C["frangi_indomain"].get(n), "auc")]
        for v in ("none", "oracle", "labelfree"):
            t = tr.get(f"{n}/{v}")
            r.append(f"{t['test_mean'][primary(n)]:.3f} / {t['test_mean']['auc']:.3f}" if t else "–")
        rows.append(r)
    table(["Dataset", "in-domain", "in-domain AUC", "none", "oracle", "label-free"], rows)
    for v in ("none", "oracle", "labelfree"):
        cf = defaultdict(list)
        for n in names:
            t = tr.get(f"{n}/{v}")
            if t:
                cf[(round(t["sigma_range"][0], 2), round(t["sigma_range"][1], 2), t["beta"])].append(t["threshold"])
        print(f"- {v}: " + "; ".join(f"σ {a[0]:g}–{a[1]:g}, β {a[2]:g}: {len(b)} folds (threshold {min(b):.3f}–{max(b):.3f})"
                                     for a, b in sorted(cf.items(), key=lambda x: -len(x[1]))))
    print()

    print("### Reuse: Frangi-Net frozen from a source, new preprocessing net trained on the target (primary metric)\n")
    srcs = sorted(n for n in names if os.path.isdir(os.path.join(R, "step1b", V(f"reuse_S_from_{n}"))))
    RE = {s: runs(V(f"step1b/reuse_S_from_{s}")) for s in srcs}
    rows = []
    for n in names:
        own = C[V("step1b/hybrid")].get(n, [])
        r = [n, cell(own, primary(n))]
        for s in srcs:
            if n == s:
                r.append("(source)")
                continue
            c = compare(RE[s].get(n, []), own, primary(n))
            mark = "" if c is None else (" ↑" if c[3] < 0.05 and c[0] > 0 else " ↓" if c[3] < 0.05 else "")
            r.append(cell(RE[s].get(n), primary(n)) + mark)
        rows.append(r)
    table(["Target", "own (Fu's full method)"] + [f"from {s}" for s in srcs], rows)
    print("↑ / ↓: per-image Wilcoxon p < 0.05 against the target's own Fu's full method (uncorrected).\n")

    print("### Few-shot: k labelled target images (primary metric)\n")
    for tgt in ("arcade", "dca1"):
        rows = []
        for k in (1, 2, 5, 10):
            r = [str(k)]
            for s in ("scratch", "S_from_arcade", "S_from_dca1", "S_from_imagecas"):
                r.append("(target)" if s == f"S_from_{tgt}" else cell(runs(V(f"step1b/k{k}_{s}")).get(tgt), primary(tgt)))
            rows.append(r)
        rows.append(["all", cell(C[V("step1b/hybrid")].get(tgt), primary(tgt)), "", "", ""])
        print(f"Target {tgt}:\n")
        table(["k", "from scratch", "Frangi-Net from arcade", "Frangi-Net from dca1", "Frangi-Net from imagecas"], rows)

    print("### Size of the preprocessing net\n")
    S = {"Fu's full method, 16×2": V("step1b/hybrid"), "Fu's full method, 32×2": V("step1b/psize_32x2"),
         "Fu's full method, 32×3": V("step1b/psize_32x3"), "Fu's full method, 32×4": V("step1b/psize_32x4"),
         "preprocessing net alone, 16×2": V("step1b/ponly_16x2"), "preprocessing net alone, 32×4": V("step1b/ponly_32x4"),
         "U-Net": "unet_indomain"}
    SR = {k: runs(v) for k, v in S.items()}
    npar = {}
    for k, v in SR.items():
        d = next((rr[0][1] for rr in v.values() if rr), {})
        npar[k] = f"{d['n_params']:,}" if "n_params" in d else ""
    npar["Fu's full method, 16×2"], npar["U-Net"] = "116,247", "7,762,465"
    for key, title in (("cl_f1", "Centreline F1"), ("dice", "Dice")):
        print(f"{title}, mean ± SD over rounds:\n")
        table(["Setting", "Parameters"] + SWEEP,
              [[k, npar[k]] + [cell(SR[k].get(n), key) for n in SWEEP] for k in S])
    print("Paired per image against Fu's full method 16×2, primary metric:\n")
    table(["Setting"] + SWEEP, [[k] + [fmt_cmp(compare(SR[k].get(n, []), SR["Fu's full method, 16×2"].get(n, []),
                                                       primary(n))) for n in SWEEP]
                                for k in S if k != "Fu's full method, 16×2"])
    print("Frangi-Net's contribution at equal size (Fu's full method − preprocessing net alone):\n")
    table(["Size"] + SWEEP, [[sz] + [fmt_cmp(compare(SR[f"Fu's full method, {sz}"].get(n, []),
                                                     SR[f"preprocessing net alone, {sz}"].get(n, []), primary(n)))
                                     for n in SWEEP] for sz in ("16×2", "32×4")])

    print("### Step 2A: leave one modality out (label-free scale), primary metric\n")
    LM = {"U-Net": ("step2/lomo_unet", "unet_indomain"),
          "Fu's full method": (V("step2/lomo_hybrid"), V("step1b/hybrid")),
          "Fu's full method without similarity loss": (V("step2/lomo_hybrid_nosim"), V("step1b/hybrid_nosim")),
          "preprocessing net alone": (V("step2/lomo_p_only"), V("step1b/ponly_16x2")),
          "Frangi-Net": (V("step2/lomo_frangi"), V("step1b/frangi"))}
    LR = {k: (runs(a), runs(b)) for k, (a, b) in LM.items()}
    PF = runs(V("step2/lomo_p_frangi"))
    table(["Dataset", "Modality"] + list(LM) + ["preprocessing net → classic Frangi"],
          [[n, mod(n)] + [cell(LR[k][0].get(n), primary(n)) for k in LM] + [cell(PF.get(n), primary(n))]
           for n in names])
    print("Held out minus in-domain (same method), paired per image, primary metric:\n")
    table(["Dataset"] + list(LM), [[n] + [fmt_cmp(compare(LR[k][0].get(n, []), LR[k][1].get(n, []), primary(n)))
                                          for k in LM] for n in names])
    print("Held out, paired per image against the held-out U-Net and between Fu's full method and the "
          "preprocessing net alone:\n")
    pairs = [("Fu's full method", "U-Net"), ("preprocessing net alone", "U-Net"),
             ("Fu's full method", "preprocessing net alone"), ("Fu's full method", "Frangi-Net")]
    table(["Dataset"] + [f"{a} − {b}" for a, b in pairs],
          [[n] + [fmt_cmp(compare(LR[a][0].get(n, []), LR[b][0].get(n, []), primary(n))) for a, b in pairs]
           for n in names])
    print("Oracle scale instead of the label-free one (reference), primary metric:\n")
    OR = {k: runs(f"step2/lomo_{m}_oracle_s" if m == "unet" else V(f"step2/lomo_{m}_oracle_s"))
          for k, m in zip(LM, ("unet", "hybrid", "hybrid_nosim", "p_only", "frangi"))}
    table(["Dataset"] + list(OR), [[n] + [cell(OR[k].get(n), primary(n)) for k in OR] for n in names])

    print("### Step 2B: few-shot from the held-out model, k labelled target images (primary metric)\n")
    FS = {"swap": ("Fu's full method: Frangi-Net frozen from the held-out run, new preprocessing net",
                   V("step2/lomo_hybrid"), V("step1b/hybrid")),
          "ponly_ft": ("preprocessing net alone, fine-tuned", V("step2/lomo_p_only"), V("step1b/ponly_16x2")),
          "unet_ft": ("U-Net, fine-tuned", "step2/lomo_unet", "unet_indomain")}
    FT = lambda k, m: f"step2/k{k}_{m}" if m == "unet_ft" else V(f"step2/k{k}_{m}")
    for m, (title, k0, full) in FS.items():
        K = {k: runs(FT(k, m)) for k in (1, 2, 5, 10)}
        K0, KF = runs(k0), runs(full)
        print(f"{title}:\n")
        table(["Dataset", "k = 0 (held out)", "1", "2", "5", "10", "in-domain (all)"],
              [[n, cell(K0.get(n), primary(n))] + [cell(K[k].get(n), primary(n)) for k in K]
               + [cell(KF.get(n), primary(n))] for n in names])
    print("k = 1 paired per image, primary metric:\n")
    K1 = {m: runs(FT(1, m)) for m in FS}
    table(["Dataset", "swap − U-Net", "swap − preprocessing net alone"],
          [[n] + [fmt_cmp(compare(K1["swap"].get(n, []), K1[b].get(n, []), primary(n))) for b in ("unet_ft", "ponly_ft")]
           for n in names])

    print("### Restarts after a failed start (validation Dice < 0.6 × median of the other rounds)\n")
    rows = []
    for f in sorted(glob.glob(os.path.join(R, "step1b", "*", "*_start", "*_r[0-9].json"))
                    + glob.glob(os.path.join(R, "step2", "*", "*_start", "*_r[0-9].json"))):
        if os.path.basename(f).startswith("_fold_"):
            continue
        d = json.load(open(f))
        tagdir = os.path.dirname(os.path.dirname(f))
        later = [g for g in glob.glob(os.path.join(tagdir, "seed*_start", os.path.basename(f))) if g != f]
        new = later[0] if "first_start" in f and later else os.path.join(tagdir, os.path.basename(f))
        n = json.load(open(new)) if os.path.exists(new) else None
        key = primary(d["dataset"])
        rows.append([os.path.basename(tagdir), d["dataset"], str(d["round"]), str(d.get("seed", d["round"])),
                     f"{d['val_dice_pooled']:.2f}", f"{d['test_mean'][key]:.3f}",
                     str(n.get("seed")) if n else "–", f"{n['val_dice_pooled']:.2f}" if n else "–",
                     f"{n['test_mean'][key]:.3f}" if n else "running"])
    table(["Tag", "Dataset", "Round", "Seed", "Val Dice", "Test primary", "New seed", "Val Dice", "Test primary"], rows)


if __name__ == "__main__":
    main()
