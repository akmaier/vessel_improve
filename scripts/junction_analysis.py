#!/usr/bin/env python3
"""Where does a segmentation fail: at bifurcations, crossings, vessel ends or along plain segments?

Input: directories of score maps written by train_hybrid.py --save-maps (one .npz per test image with score, label,
fov, thr; public datasets only). Everything is measured on the label's centreline (skeleton inside the FOV):

  zones     junction: within r = local diameter + 2 px of a junction centre (skeleton pixel with >= 3 skeleton
            neighbours, clusters merged); end: within 3 px of a skeleton end point; segment: the rest.
  type      per junction the number of branches leaving a circle of radius diameter + 4 px: 3 = bifurcation,
            >= 4 = crossing (or two junctions close together).
  recall    per zone and diameter bin (as vessel.metrics.width_recall): a centreline pixel is found if the
            thresholded prediction covers it within 1 px. Diameter bins keep thick-vessel junctions from hiding a
            thin-vessel effect.
  score     median of score / threshold on the centreline per zone (Frangi-Net with the monotone head: the ranking
            of its vesselness); < 1 = below the decision threshold.
  connected per junction: every branch exit on the circle is covered by the prediction and all exits lie in one
            connected component of the prediction inside the circle (no gap at the junction).

Usage: junction_analysis.py NAME=DIR [NAME=DIR ...] [--glob=chase_r0_*] [--out=FILE.json]
"""
import glob, json, os, sys
import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

EDGES = (0, 2.5, 4.5, 6.5, np.inf)
BINS = ["<=2", "3-4", "5-6", ">=7"]
K8 = np.ones((3, 3), int)


def analyse(score, label, fov, thr):
    lab = (label > 0) & (fov > 0)
    sk = skeletonize(lab)
    dist = ndi.distance_transform_edt(lab)
    diam = 2 * dist - 1
    nb = ndi.convolve(sk.astype(int), K8, mode="constant") - 1
    jpx, epx = sk & (nb >= 3), sk & (nb == 1)
    pred = (score >= thr) & (fov > 0)
    hit = ndi.binary_dilation(pred)
    jl, nj = ndi.label(ndi.binary_dilation(jpx, K8))  # junction clusters
    H, W = lab.shape
    jzone = np.zeros_like(lab)
    junctions = []
    for k, sl in enumerate(ndi.find_objects(jl), 1):
        cy, cx = [float(v.mean()) for v in np.nonzero((jl[sl] == k) & jpx[sl])]
        cy, cx = cy + sl[0].start, cx + sl[1].start
        own = (jl[sl] == k) & sk[sl]  # within the cluster's bounding box only (whole-image masks are too slow)
        d = float(diam[sl][own].max()) if own.any() else 1.0
        r_in, r_out = d + 2, d + 4
        y0, y1 = int(max(0, cy - r_out - 2)), int(min(H, cy + r_out + 3))
        x0, x1 = int(max(0, cx - r_out - 2)), int(min(W, cx + r_out + 3))
        rr = np.hypot(np.arange(y0, y1)[:, None] - cy, np.arange(x0, x1)[None] - cx)
        jzone[y0:y1, x0:x1] |= rr <= r_in
        ring = sk[y0:y1, x0:x1] & (rr > r_out - 1.5) & (rr <= r_out)
        el, ne = ndi.label(ring, K8)
        if ne < 3:
            continue  # a spur shorter than the circle: not a junction at this scale
        disk = pred[y0:y1, x0:x1] & (rr <= r_out + 1)
        cl, _ = ndi.label(disk, K8)
        hitd = ndi.binary_dilation(disk)
        comps, covered = set(), 0
        for e in range(1, ne + 1):
            m = el == e
            if hitd[m].any():
                covered += 1
                c = cl[ndi.binary_dilation(m) & disk]
                comps.add(int(np.bincount(c[c > 0]).argmax()) if (c > 0).any() else -1)
        junctions.append(dict(y=round(cy), x=round(cx), branches=int(ne), diameter=d, covered=covered,
                              connected=bool(covered == ne and len(comps) == 1)))
    ezone = ndi.binary_dilation(epx, iterations=3) & ~jzone
    zones = {"junction": sk & jzone, "end": sk & ezone, "segment": sk & ~jzone & ~ezone}
    rel = score / max(thr, 1e-6)
    out = {}
    del dist, nb, jl
    for z, m in zones.items():
        out[z] = {"px": [int((m & (diam >= a) & (diam < b)).sum()) for a, b in zip(EDGES[:-1], EDGES[1:])],
                  "found": [int((m & hit & (diam >= a) & (diam < b)).sum()) for a, b in zip(EDGES[:-1], EDGES[1:])],
                  "rel_score": rel[m].astype(np.float32)}
    return out, junctions


def main():
    pairs = [a.split("=", 1) for a in sys.argv[1:] if not a.startswith("--")]
    opt = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    pat = opt.get("glob", "*")
    report = {}
    for name, d in pairs:
        files = sorted(glob.glob(os.path.join(d, pat + ".npz")))
        agg = {z: {"px": np.zeros(4, int), "found": np.zeros(4, int), "rel": []} for z in ("junction", "end", "segment")}
        js = []
        for f in files:
            z = np.load(f)
            o, j = analyse(z["score"], z["label"], z["fov"], float(z["thr"]))
            for k, v in o.items():
                agg[k]["px"] += v["px"]
                agg[k]["found"] += v["found"]
                agg[k]["rel"].append(v["rel_score"])
            js += j
        r = {"images": len(files)}
        for k, v in agg.items():
            r[k] = {"recall_by_diameter": dict(zip(BINS, (v["found"] / np.maximum(v["px"], 1)).round(3).tolist())),
                    "centreline_px": dict(zip(BINS, v["px"].tolist())),
                    "recall": round(float(v["found"].sum() / max(v["px"].sum(), 1)), 3),
                    "median_score_over_thr": round(float(np.median(np.concatenate(v["rel"]))), 3) if v["rel"] else None}
        for t, sel in (("bifurcation", lambda j: j["branches"] == 3), ("crossing", lambda j: j["branches"] >= 4)):
            jj = [j for j in js if sel(j)]
            r[t] = {"n": len(jj), "connected": round(float(np.mean([j["connected"] for j in jj])), 3) if jj else None,
                    "all_branches_covered": round(float(np.mean([j["covered"] == j["branches"] for j in jj])), 3) if jj else None}
        report[name] = r
        print(f"{name} ({len(files)} images)")
        for k in ("segment", "junction", "end"):
            print(f"  {k:9s} recall {r[k]['recall']:.3f}  by diameter {r[k]['recall_by_diameter']}  "
                  f"median score/thr {r[k]['median_score_over_thr']}  px {r[k]['centreline_px']}")
        for t in ("bifurcation", "crossing"):
            print(f"  {t:11s} n {r[t]['n']}  connected {r[t]['connected']}  all branches covered {r[t]['all_branches_covered']}")
    if "out" in opt:
        json.dump(report, open(opt["out"], "w"), indent=1)


if __name__ == "__main__":
    main()
