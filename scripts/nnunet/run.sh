#!/bin/bash
# nnU-Net v2 baseline, one queue task = one (dataset or held-out modality, round): export + plan/preprocess (once per
# nnU-Net dataset, under a lock), training of fold ROUND (resumed from checkpoint_latest after a wall-time kill),
# prediction of the round's validation and test images, evaluation with our metrics (scripts/nnunet/nnunet_io.py).
# Usage: run.sh indomain DATASET ROUND | run.sh lomo MODALITY ROUND
# Preset: residual-encoder U-Net M (nnU-Net Revisited, MICCAI 2024), 2d, nnU-Net's own 250-epoch trainer (paper deadline,
# Andreas 2026-12-06: "something that finishes around Dec 10th"; the default 1000 epochs later for the journal version).
# NNUNET_SMOKE=1: test only (nnUNetTrainer_5epochs, dataset 899, results/nnunet_indomain_smoke; delete afterwards).
# Data: everything under /cluster/maier/nnunet (mode 700, never in git); datasets with cornea_fau (patient data)
# under /cluster/maier/nnunet/cornea, deleted when every round of that nnU-Net dataset is evaluated.
set -euo pipefail
MODE=$1; T=$2; R=$3
REPO=/cluster/maier/vessel_improve; NN=/cluster/maier/nnunet
VPY=/cluster/maier/envs/vessel/bin/python; NB=/cluster/maier/envs/nnunet/bin
IO="$VPY $REPO/scripts/nnunet/nnunet_io.py"
umask 077   # nnU-Net data owner-only
eval "$($IO info "$MODE" "$T")"   # ID DS CORNEA (patient data in training) CORNEA_TEST (in the test images)
ROOT=$NN; [ "$CORNEA" = 1 ] && ROOT=$NN/cornea
PR=$ROOT/pred; [ "$CORNEA_TEST" = 1 ] && PR=$NN/cornea/pred
mkdir -p "$NN" "$ROOT"/{raw,preprocessed,results,locks} "$PR"; chmod 700 "$NN" "$ROOT" "$PR"
[ -d "$NN/cornea" ] && chmod 700 "$NN/cornea"
export nnUNet_raw=$ROOT/raw nnUNet_preprocessed=$ROOT/preprocessed nnUNet_results=$ROOT/results
export nnUNet_extTrainer=$REPO/scripts/nnunet/ext   # our trainers (nnUNetTrainer_FrangiRes.py)
export nnUNet_compile=f   # no torch.compile: Pascal GPUs (1080 Ti, Titan Xp) are not supported by Triton
NGPU=$(echo "${SLURM_JOB_GPUS:-${SLURM_STEP_GPUS:-1}}" | tr , '\n' | wc -l)
NP=$(( ${SLURM_CPUS_ON_NODE:-$(nproc)} / NGPU )); [ $NP -lt 3 ] && NP=3; [ $NP -gt 12 ] && NP=12
export nnUNet_n_proc_DA=$NP
export NNUNET_PLANS=nnUNetResEncUNetMPlans
export NNUNET_TRAINER=${NNUNET_TRAINER_OVERRIDE:-nnUNetTrainer_250epochs}; [ "${NNUNET_SMOKE:-0}" = 1 ] && NNUNET_TRAINER=nnUNetTrainer_5epochs
export NNUNET_VERSION=$($NB/python -c "import importlib.metadata as m; print(m.version('nnunetv2'))")
start=$(date +%s)
echo "$(date +%F_%T) $MODE $T r$R $DS on $(hostname) GPU ${CUDA_VISIBLE_DEVICES:-?} DA procs $NP nnunetv2 $NNUNET_VERSION"

# 1. export, plan and preprocess (once per nnU-Net dataset; other rounds wait for the lock)
(
  flock 9
  if [ ! -f "$nnUNet_preprocessed/$DS/.ready" ]; then
    rm -rf "$nnUNet_raw/$DS" "$nnUNet_preprocessed/$DS"
    $IO raw "$MODE" "$T" "$nnUNet_raw"
    $NB/nnUNetv2_plan_and_preprocess -d "$ID" -pl nnUNetPlannerResEncM -c 2d -np "$NP" -npfp "$NP"
    $IO splits "$MODE" "$T" "$nnUNet_raw" "$nnUNet_preprocessed"
    touch "$nnUNet_preprocessed/$DS/.ready"
  fi
) 9>"$ROOT/locks/$ID.lock"

# 2. training of fold R (= our round R); resumed after a kill (checkpoint_latest every 50 epochs)
FD=$nnUNet_results/$DS/${NNUNET_TRAINER}__${NNUNET_PLANS}__2d/fold_$R
UUID=$($NB/python -c "import torch; print('GPU-' + str(torch.cuda.get_device_properties(0).uuid))" 2>/dev/null || true)
MEMLOG=$PR/gpumem_${DS}_r$R.txt; MEMPID=""
if [ -n "$UUID" ]; then
  nvidia-smi -i "$UUID" --query-gpu=memory.used --format=csv,noheader,nounits -l 15 >> "$MEMLOG" 2>/dev/null &
  MEMPID=$!
fi
if [ ! -f "$FD/checkpoint_final.pth" ]; then
  C=""; [ -f "$FD/checkpoint_latest.pth" ] && C=--c
  $NB/nnUNetv2_train "$ID" 2d "$R" -p "$NNUNET_PLANS" -tr "$NNUNET_TRAINER" $C
fi
[ -n "$MEMPID" ] && kill "$MEMPID" 2>/dev/null || true
export GPU_MEM_PEAK=$(sort -n "$MEMLOG" 2>/dev/null | tail -1)

# 3. prediction (softmax probabilities) of the round's validation and test images
P=$PR/${DS}_r$R; rm -rf "$P"; mkdir -p "$P"
$IO predin "$MODE" "$T" "$R" "$nnUNet_raw" "$P/in"
$NB/nnUNetv2_predict -i "$P/in" -o "$P/out" -d "$ID" -c 2d -f "$R" -p "$NNUNET_PLANS" -tr "$NNUNET_TRAINER" \
  --save_probabilities -npp 2 -nps 2

# 4. evaluation with our metrics; results/nnunet_indomain/ or results/step2/lomo_nnunet{,_oracle_s}/
export RUN_SECONDS=$(( $(date +%s) - start ))
cp "$P/in/index.json" "$P/out/"
(umask 022; $IO evaluate "$MODE" "$T" "$R" "$P/out" "$REPO/results" "$FD")   # results: the repo's permissions
rm -rf "$P" "$MEMLOG"

# 5. patient data: delete raw, preprocessed and trained models once every round is evaluated. Postponed while the
# 1000-epoch checkpoints (nnUNetTrainer__*, stopped 2026-12-06) are kept to continue after the deadline (Andreas
# 2026-12-06); everything stays owner-only under $NN/cornea. Set NNUNET_DELETE_CORNEA=1 once those runs are done.
if [ "$CORNEA" = 1 ] && [ "${NNUNET_DELETE_CORNEA:-0}" = 1 ] && $IO done "$MODE" "$T" "$REPO/results"; then
  rm -rf "$nnUNet_raw/$DS" "$nnUNet_preprocessed/$DS" "$nnUNet_results/$DS"
  echo "patient data of $DS deleted"
fi
echo "$(date +%F_%T) done in $(( $(date +%s) - start ))s"
