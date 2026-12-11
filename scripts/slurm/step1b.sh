#!/bin/bash
# Step 1b (plan 3b): append Fu's method to the GPU queue. In-domain: Frangi-Net alone and P + S, 17 datasets x 5
# rounds. Reuse: S from a source dataset (round 0, one per modality), frozen; a new P on every other dataset, 5 rounds.
# Reuse tasks wait for their source's result file. Run from the repository root on the cluster.
# ImageCAS DRR (18th dataset) was added to the running queues afterwards by scripts/slurm/imagecas.sh.
set -e
PY=/cluster/maier/envs/vessel/bin/python
Q=/cluster/maier/vessel_queue
R=$PWD/results/step1b
DS="arcade prime_fp recovery_fa hrf ccm octa500_6m rossa octa500_3m rose1 rose2 dca1 chase drive stare ravir giarratano cornea_fau"
SOURCES="octa500_6m arcade ccm hrf"
{ for s in $SOURCES; do echo "$PY scripts/train_hybrid.py $s 0 --model=hybrid"; done
  for r in 0 1 2 3 4; do for d in $DS; do
    for m in frangi hybrid; do [ "$m" = hybrid ] && [ $r = 0 ] && [[ " $SOURCES " == *" $d "* ]] && continue
      echo "$PY scripts/train_hybrid.py $d $r --model=$m"; done; done; done
  for r in 0 1 2 3 4; do for s in $SOURCES; do for d in $DS; do [ $d = $s ] && continue
    echo "$PY scripts/train_hybrid.py $d $r --model=hybrid --frozen-s=/cluster/maier/vessel_runs/step1b/hybrid/${s}_r0/best.pt --tag=reuse_S_from_$s --after=$R/hybrid/${s}_r0.json"
  done; done; done; } > $Q/gpu_step1b.txt
flock $Q/gpu.txt.lock bash -c "cat $Q/gpu_step1b.txt >> $Q/gpu.txt"
wc -l $Q/gpu_step1b.txt $Q/gpu.txt
