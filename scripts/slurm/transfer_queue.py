#!/usr/bin/env python3
"""Queue files for re-running the transfer study with a fixed Frangi-Net configuration (v5 or v6). Writes, but does
NOT append to gpu.txt:
  $Q/gpu_transfer_<v>_now.txt      everything that can start now, in this order:
      1. cornea_fau in-domain (hybrid, hybrid_nosim, frangi, p_only x 5 rounds)
      2. Fu's full method round 0 on the reuse sources (octa500_6m, arcade, ccm, hrf, imagecas): reuse waits for them
      3. step 2 leave one modality out (hybrid, hybrid_nosim, frangi, p_only; ccm first, it holds out cornea_fau):
         the few-shot runs start from its checkpoints
      4. the other in-domain runs (17 datasets x 5 rounds x 4 models)
      5. step 1b reuse (Frangi-Net frozen from a source, new preprocessing net; every target x 5 rounds) and the
         few-shot simulation-to-real runs on arcade / dca1 (k = 1, 2, 5, 10); they wait (--after) for their source
  $Q/gpu_transfer_<v>_fewshot.txt  step 2 B (swap, ponly_ft): queue only when every lomo run (and its restarts) has
                                   finished; a few-shot run waits for its fold's summary, but not for a restart.
  The parts 1-5 are also written separately (gpu_transfer_<v>_{1_cornea,2_sources,3_lomo,4_indomain,5_reuse}.txt).
The U-Net (in-domain, lomo_unet, unet_ft) does not depend on these options and is reused.
Runs whose result already exists (e.g. the v5 full runs on chase, recovery_fa, hrf, octa500_6m) are left out.
Prints line counts and GPU hours estimated from the `seconds` of existing results (training time only; data
loading and test evaluation come on top): same configuration where available, else Fu's configuration.
  transfer_queue.py v5|v6 [--queue=DIR] [--clone=DIR] [--v6-s="..."] [--v6-p="..."]
--clone: the clone the workers run in (default /cluster/maier/vessel_improve): existing results are looked up there
and --after points there, wherever this script is run from.
v6 = v5 + the options of branch frangi-fix-9 chosen on 2026-12-01; pass them with --v6-s (every Frangi-Net-based
model and the preprocessing net alone: FOV fill, loss and prediction margins) and --v6-p (models with a preprocessing
net and Frangi-Net: --p-res). Run from the repository root on the cluster.
"""
import glob, json, os, sys
from collections import defaultdict
import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
from vessel.data import DATASETS, split

PY = "/cluster/maier/envs/vessel/bin/python"
CK = "/cluster/maier/vessel_runs/step1b"
SOURCES = ("octa500_6m", "arcade", "ccm", "hrf", "imagecas")  # step1b.sh + imagecas.sh
MODALITIES = ("ccm", "xca", "octa", "fundus", "xca_sim", "ir_slo", "uwf_fa", "uwf_fundus")  # step2.sh
V5_S = "--fixed-kernels=1 --zero-mean=1.0 --s-pad=reflect --s-head=monotone --c0=auto --s-c-floor=3 --fov-fill=1 --noise=0"
V5_P = "--p-residual=1 --p-lr=20"
# p_only has no Frangi-Net and no residual (its output is the logit): only the data / training options apply
V5_O = "--fov-fill=1 --noise=0 --p-lr=20"
IN_TAG = {"hybrid": "hybrid", "hybrid_nosim": "hybrid_nosim", "frangi": "frangi", "p_only": "ponly_16x2"}


def flags(v, extra_s="", extra_p=""):
    """Options per model kind for version v (extra_*: the v6 additions; --fov-fill=2 replaces --fov-fill=1)."""
    def merge(base, extra):
        out = dict(a.split("=", 1) for a in base.split())
        out.update(dict(a.split("=", 1) for a in extra.split()))
        return " ".join(f"{k}={x}" for k, x in out.items())
    s = merge(V5_S, extra_s)
    o = merge(V5_O, " ".join(a for a in extra_s.split() if a.split("=")[0] in
                             ("--fov-fill", "--fov-blend", "--fov-near", "--fov-noise", "--fov-flat", "--fov-erode",
                              "--loss-margin", "--pred-margin", "--noise")))
    return {"frangi": s, "hybrid": merge(s + " " + V5_P, extra_p), "hybrid_nosim": merge(s + " " + V5_P, extra_p),
            "p_only": o}


def main():
    v = sys.argv[1]
    opt = dict(a[2:].split("=", 1) for a in sys.argv[2:] if a.startswith("--"))
    Q = opt.get("queue", "/cluster/maier/vessel_queue")
    global R1, R2
    clone = opt.get("clone", "/cluster/maier/vessel_improve")
    R1, R2 = os.path.join(clone, "results", "step1b"), os.path.join(clone, "results", "step2")
    if v == "v6" and not (opt.get("v6-s") or opt.get("v6-p")):
        sys.exit("v6: pass the chosen frangi-fix-9 options with --v6-s / --v6-p")
    if v not in ("v5", "v6"):
        sys.exit("version: v5 or v6")
    F = flags(v, opt.get("v6-s", ""), opt.get("v6-p", ""))
    names = sorted(DATASETS, key=lambda n: n != "cornea_fau")  # cornea_fau first
    exists = lambda root, tag, n, r: os.path.exists(os.path.join(root, tag, f"{n}_r{r}.json"))

    def indomain(n, r, m):
        tag = f"{IN_TAG[m]}_{v}"
        if exists(R1, tag, n, r):
            return None
        pb = " --p-base=16 --p-levels=2" if m == "p_only" else ""
        return f"{PY} scripts/train_hybrid.py {n} {r} --model={m}{pb} {F[m]} --tag={tag}"

    def reuse(n, r, s, k=None, scratch=False):
        if scratch:
            tag = f"k{k}_scratch_{v}"
            src = ""
        else:
            tag = f"reuse_S_from_{s}_{v}" if k is None else f"k{k}_S_from_{s}_{v}"
            src = f" --frozen-s={CK}/hybrid_{v}/{s}_r0/best.pt --after={R1}/hybrid_{v}/{s}_r0.json"
        if exists(R1, tag, n, r):
            return None
        kk = f" --n-train={k}" if k else ""
        return f"{PY} scripts/train_hybrid.py {n} {r} --model=hybrid{kk} {F['hybrid']}{src} --tag={tag}"

    def lomo(mo, r, m):
        if os.path.exists(os.path.join(R2, f"lomo_{m}_{v}", f"_fold_{mo}_r{r}.json")):
            return None
        return f"{PY} scripts/train_step2.py lomo {mo} {r} --model={m} {F[m]} --tag-suffix={v}"

    models = ("hybrid", "hybrid_nosim", "frangi", "p_only")
    parts = {}
    parts["1_cornea"] = [indomain("cornea_fau", r, m) for r in range(5) for m in models]
    parts["2_sources"] = [indomain(s, 0, "hybrid") for s in SOURCES]
    parts["3_lomo"] = [lomo(mo, r, m) for mo in MODALITIES for r in range(5) for m in models]
    parts["4_indomain"] = [indomain(n, r, m) for r in range(5) for n in names if n != "cornea_fau" for m in models
                           if not (m == "hybrid" and r == 0 and n in SOURCES)]
    rs = [reuse(n, r, s) for r in range(5) for s in SOURCES for n in names if n != s]
    for k in (1, 2, 5, 10):
        for r in range(5):
            for t in ("arcade", "dca1"):
                o = "dca1" if t == "arcade" else "arcade"
                rs += [reuse(t, r, "imagecas", k), reuse(t, r, o, k), reuse(t, r, None, k, scratch=True)]
    parts["5_reuse"] = rs
    fs = []
    for n in names:
        for k in (1, 2, 5, 10):
            for r in range(5):
                if len(split(n, r)["train"]) <= k:
                    continue
                for m in ("swap", "ponly_ft"):
                    if exists(R2, f"k{k}_{m}_{v}", n, r):
                        continue
                    f = F["hybrid"] if m == "swap" else F["p_only"]
                    fs.append(f"{PY} scripts/train_step2.py fewshot {n} {r} --k={k} --model={m} {f} --tag-suffix={v}")
    parts = {k: [l for l in x if l] for k, x in parts.items()}
    files = {f"gpu_transfer_{v}_{k}.txt": x for k, x in parts.items()}
    files[f"gpu_transfer_{v}_now.txt"] = sum(parts.values(), [])
    files[f"gpu_transfer_{v}_fewshot.txt"] = fs
    for f, lines in files.items():
        with open(os.path.join(Q, f), "w") as h:
            h.write("".join(l + "\n" for l in lines))
    est = Estimate(v)
    print(f"{'file':40s} {'lines':>6s} {'GPU h':>8s}  (estimate from existing results' seconds)")
    for f, lines in files.items():
        print(f"{os.path.join(Q, f):40s} {len(lines):6d} {sum(est(l) for l in lines) / 3600:8.0f}")
    if est.missing:
        print("no timing for:", ", ".join(sorted(est.missing)), file=sys.stderr)


class Estimate:
    """Seconds of a queue line: mean `seconds` of the existing results of the same kind (same configuration if
    present, else Fu's) on the same dataset / fold, else over all datasets of that kind."""

    def __init__(self, v):
        self.v, self.missing, self.cache = v, set(), {}

    def secs(self, pattern, key):
        if pattern not in self.cache:
            d = defaultdict(list)
            for f in glob.glob(pattern):
                if "_start/" in f:
                    continue
                j = json.load(open(f))
                if "seconds" in j:
                    d[key(f, j)].append(j["seconds"])
            self.cache[pattern] = d
        return self.cache[pattern]

    def lookup(self, patterns, key, k):
        for p in patterns:
            d = self.secs(p, key)
            if k in d:
                return float(np.mean(d[k]))
        for p in patterns:
            d = self.secs(p, key)
            if d:
                return float(np.mean(sum(d.values(), [])))
        self.missing.add(patterns[0])
        return 0.0

    def __call__(self, line):
        a = line.split()
        o = dict(x[2:].split("=", 1) for x in a if x.startswith("--"))
        pos = [x for x in a[2:] if not x.startswith("--")]
        ds = lambda f, j: j["dataset"]
        if "train_hybrid.py" in line:
            tag, base = o["tag"], o["tag"][:-len(self.v) - 1]
            if base.startswith("reuse_S_from_"):
                base = "reuse_S_from_*"
            return self.lookup([f"{R1}/{tag}/*_r?.json", f"{R1}/{base}/*_r?.json"], ds, pos[0])
        if pos[0] == "lomo":
            m = o["model"]
            fold = lambda f, j: os.path.basename(f)[len("_fold_"):-len("_r0.json")]
            return self.lookup([f"{R2}/lomo_{m}_{self.v}/_fold_*_r?.json", f"{R2}/lomo_{m}/_fold_*_r?.json"], fold, pos[1])
        k, m = o["k"], o["model"]
        return self.lookup([f"{R2}/k{k}_{m}_{self.v}/*_r?.json", f"{R2}/k{k}_{m}/*_r?.json"], ds, pos[1])


if __name__ == "__main__":
    main()
