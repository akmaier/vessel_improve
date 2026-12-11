#!/bin/bash
# Step 1 on the protocol of plan section 2 (five seeds on fixed test sets, five folds elsewhere): fill the queues and
# start the workers (scripts/slurm/worker.sh). Run from the repository root on the cluster, after
#   build_cache.py rose1 rose2 cornea_fau   and   python -c "from vessel.data import *; [write_split(n) for n in DATASETS]"
# CPU: statistics, in-domain Frangi (17), cross-modality Frangi tables (17 x 3) + evaluation.
# GPU: in-domain U-Net, 17 datasets x 5 rounds. Queues and per-task logs: /cluster/maier/vessel_queue.
# ImageCAS DRR (18th dataset) was added to the running queues afterwards by scripts/slurm/imagecas.sh.
set -e
PY=/cluster/maier/envs/vessel/bin/python
Q=/cluster/maier/vessel_queue; mkdir -p $Q
# largest datasets first so the long tasks start early
DS="arcade prime_fp recovery_fa hrf ccm octa500_6m rossa octa500_3m rose1 rose2 dca1 chase drive stare ravir giarratano cornea_fau"
{ echo "$PY scripts/stats.py"
  for d in $DS; do echo "$PY scripts/eval_frangi.py $d"; done
  for v in none oracle labelfree; do for d in $DS; do echo "$PY scripts/frangi_transfer.py table $d $v"; done; done
  echo "$PY scripts/frangi_transfer.py eval"; } > $Q/cpu.txt
{ for r in 0 1 2 3 4; do for d in $DS; do echo "$PY scripts/train_unet.py $d $r"; done; done; } > $Q/gpu.txt
for k in 1 2; do
  sbatch -p main -c 32 --mem=120G -J vcpu$k -o $Q/worker_cpu_%j.log --wrap "scripts/slurm/worker.sh $Q/cpu.txt 4"
  sbatch -p main --gres=gpu:3 -c 12 --mem=80G -J vgpu$k -o $Q/worker_gpu_%j.log --wrap "scripts/slurm/worker.sh $Q/gpu.txt 3 gpu"
done
