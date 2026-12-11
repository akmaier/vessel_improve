#!/bin/bash
# ImageCAS DRR (Daniel Mosig's simulated angiograms, plan section 2 and 3b), added on 2026-11-23 while step 1 and
# step 1b were running: insert its tasks into the live queues of step1.sh / step1b.sh (under the queues' flock), so
# the 18th dataset gets every condition the other 17 get, plus the simulation-to-real test. Run from the repository
# root on the cluster after   build_cache.py imagecas.
# CPU (front of cpu.txt): statistics, in-domain Frangi, the three cross-modality Frangi tables; the transfer evaluation
#   already in the queue waits for every table, so ImageCAS enters the leave-one-dataset-out selection.
# GPU (gpu.txt): U-Net x 5 rounds spread over the first queue positions (each holds ~9,000 training images in memory,
#   so they should not share one worker job); Frangi-Net and P + S x 5 rounds further back (they wait for the
#   statistics); at the end: reuse with S from ImageCAS on every other dataset, reuse onto ImageCAS with S from the
#   four step-1b sources, and the few-shot simulation-to-real test on ARCADE and DCA1.
set -e
PY=/cluster/maier/envs/vessel/bin/python
Q=/cluster/maier/vessel_queue
R=$PWD/results/step1b
CK=/cluster/maier/vessel_runs/step1b
D=imagecas
DS="arcade prime_fp recovery_fa hrf ccm octa500_6m rossa octa500_3m rose1 rose2 dca1 chase drive stare ravir giarratano cornea_fau"
SOURCES="octa500_6m arcade ccm hrf"

{ echo "$PY scripts/stats.py $D"
  echo "$PY scripts/eval_frangi.py $D"
  for v in none oracle labelfree; do echo "$PY scripts/frangi_transfer.py table $D $v"; done; } > $Q/cpu_imagecas.txt

for r in 0 1 2 3 4; do echo "$PY scripts/train_unet.py $D $r"; done > $Q/gpu_imagecas_unet.txt
{ echo "$PY scripts/train_hybrid.py $D 0 --model=hybrid"
  for r in 0 1 2 3 4; do echo "$PY scripts/train_hybrid.py $D $r --model=frangi"; done
  for r in 1 2 3 4; do echo "$PY scripts/train_hybrid.py $D $r --model=hybrid"; done; } > $Q/gpu_imagecas_indomain.txt
{ SRC="--frozen-s=$CK/hybrid/${D}_r0/best.pt --tag=reuse_S_from_$D --after=$R/hybrid/${D}_r0.json"
  for r in 0 1 2 3 4; do for d in $DS; do echo "$PY scripts/train_hybrid.py $d $r --model=hybrid $SRC"; done; done
  for r in 0 1 2 3 4; do for s in $SOURCES; do
    echo "$PY scripts/train_hybrid.py $D $r --model=hybrid --frozen-s=$CK/hybrid/${s}_r0/best.pt --tag=reuse_S_from_$s --after=$R/hybrid/${s}_r0.json"
  done; done
  # few-shot simulation to real: S from ImageCAS, S from the other real X-ray set, or P + S from scratch, on k images
  for k in 1 2 5 10; do for r in 0 1 2 3 4; do for t in arcade dca1; do
    o=$([ $t = arcade ] && echo dca1 || echo arcade)
    echo "$PY scripts/train_hybrid.py $t $r --model=hybrid --n-train=$k --frozen-s=$CK/hybrid/${D}_r0/best.pt --tag=k${k}_S_from_$D --after=$R/hybrid/${D}_r0.json"
    echo "$PY scripts/train_hybrid.py $t $r --model=hybrid --n-train=$k --frozen-s=$CK/hybrid/${o}_r0/best.pt --tag=k${k}_S_from_$o --after=$R/hybrid/${o}_r0.json"
    echo "$PY scripts/train_hybrid.py $t $r --model=hybrid --n-train=$k --tag=k${k}_scratch"
  done; done; done; } > $Q/gpu_imagecas_end.txt

$PY - "$Q" <<'EOF'
import fcntl, sys
q = sys.argv[1]

def insert(queue, parts):
    """parts: list of (position, lines); position None = append. Positions refer to the queue as it is now."""
    with open(f"{queue}.lock", "a") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        lines = open(queue).read().splitlines()
        out, extra = [], {}
        for pos, new in parts:
            extra.setdefault(len(lines) if pos is None else min(pos, len(lines)), []).extend(new)
        for k in range(len(lines) + 1):
            out += extra.get(k, [])
            if k < len(lines):
                out.append(lines[k])
        open(queue, "w").write("\n".join(out) + "\n")
        print(queue, len(lines), "->", len(out))

rd = lambda f: open(f"{q}/{f}").read().splitlines()
insert(f"{q}/cpu.txt", [(0, rd("cpu_imagecas.txt"))])
unet = rd("gpu_imagecas_unet.txt")
insert(f"{q}/gpu.txt", [(15 * k, [l]) for k, l in enumerate(unet)] + [(150, rd("gpu_imagecas_indomain.txt")),
                                                                    (None, rd("gpu_imagecas_end.txt"))])
EOF
