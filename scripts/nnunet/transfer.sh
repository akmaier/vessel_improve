#!/bin/bash
# One-to-one transfer of an in-domain nnU-Net (source dataset, fold ROUND) to the round's test images of every other
# dataset (label-free scale, source validation threshold): results/transfer/nnunet/<target>_from_<source>_r<k>.json.
# Usage: transfer.sh SOURCE ROUND [TRAINER]. Prediction inputs contain patient data (cornea): under $NN/cornea/pred
# (owner-only), deleted afterwards.
set -euo pipefail
S=$1; R=$2
REPO=/cluster/maier/vessel_improve; NN=/cluster/maier/nnunet
VPY=/cluster/maier/envs/vessel/bin/python; NB=/cluster/maier/envs/nnunet/bin
IO="$VPY $REPO/scripts/nnunet/nnunet_io.py"
umask 077
eval "$($IO info indomain "$S")"
ROOT=$NN; [ "$CORNEA" = 1 ] && ROOT=$NN/cornea
export nnUNet_raw=$ROOT/raw nnUNet_preprocessed=$ROOT/preprocessed nnUNet_results=$ROOT/results nnUNet_compile=f
export nnUNet_extTrainer=$REPO/scripts/nnunet/ext
P=$NN/cornea/pred/transfer_${S}_r$R; rm -rf "$P"; mkdir -p "$P"
$IO tpredin "$S" "$R" "$P/in"
$NB/nnUNetv2_predict -i "$P/in" -o "$P/out" -d "$ID" -c 2d -f "$R" -p nnUNetResEncUNetMPlans \
  -tr "${3:-nnUNetTrainer_250epochs}" --save_probabilities -npp 2 -nps 2
cp "$P/in/index.json" "$P/out/"
$IO tevaluate "$S" "$R" "$P/out" "$REPO/results"
rm -rf "$P"
