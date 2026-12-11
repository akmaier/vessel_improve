#!/bin/bash
# Step 2 (plan section 4): append to the GPU queue. Run from the repository root on the cluster.
#   step2.sh lomo     A. leave one modality out: 8 modalities x 5 rounds x 5 models (ccm first: it holds out cornea_fau),
#                     then the in-domain interface ablation (Fu's method without the similarity term, 18 datasets x 5).
#   step2.sh fewshot  B. few-shot module swap: 18 targets x k = 1, 2, 5, 10 x 5 rounds x 3 conditions (cornea_fau
#                     first); k is skipped where the round's training split has no more than k images. Queue it only
#                     when A and its restarts have finished: a few-shot run starts from the fold's checkpoint.
set -e
PY=/cluster/maier/envs/vessel/bin/python
Q=/cluster/maier/vessel_queue
MODALITIES="ccm xca octa fundus xca_sim ir_slo uwf_fa uwf_fundus"
case $1 in
lomo)
  { for mo in $MODALITIES; do for r in 0 1 2 3 4; do for m in hybrid hybrid_nosim frangi p_only unet; do
      echo "$PY scripts/train_step2.py lomo $mo $r --model=$m"; done; done; done
    for r in 0 1 2 3 4; do for d in $($PY -c "from vessel.data import DATASETS; print(' '.join(sorted(DATASETS, key=lambda n: n != 'cornea_fau')))"); do
      echo "$PY scripts/train_hybrid.py $d $r --model=hybrid_nosim"; done; done; } > $Q/gpu_step2_lomo.txt
  F=$Q/gpu_step2_lomo.txt ;;
fewshot)
  $PY - > $Q/gpu_step2_fewshot.txt <<EOF
from vessel.data import DATASETS, split
for n in sorted(DATASETS, key=lambda n: n != "cornea_fau"):
    for k in (1, 2, 5, 10):
        for r in range(5):
            if len(split(n, r)["train"]) <= k:
                continue
            for m in ("swap", "ponly_ft", "unet_ft"):
                print(f"$PY scripts/train_step2.py fewshot {n} {r} --k={k} --model={m}")
EOF
  F=$Q/gpu_step2_fewshot.txt ;;
*) echo "usage: step2.sh lomo|fewshot"; exit 1 ;;
esac
flock $Q/gpu.txt.lock bash -c "cat $F >> $Q/gpu.txt"
wc -l $F $Q/gpu.txt
