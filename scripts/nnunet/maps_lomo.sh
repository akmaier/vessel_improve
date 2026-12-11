#!/bin/bash
# Held-out score maps of a trained leave-one-modality-out nnU-Net fold (public datasets only, label-free scale), for
# the paper's qualitative figure: predict only the round's label-free test images and write MAPS/<dataset>_r<round>_<id>.npz.
# Usage: maps_lomo.sh MODALITY ROUND MAPS [TRAINER]   (TRAINER default nnUNetTrainer_250epochs)
set -euo pipefail
T=$1; R=$2; MAPS=$3
REPO=/cluster/maier/vessel_improve; NN=/cluster/maier/nnunet
VPY=/cluster/maier/envs/vessel/bin/python; NB=/cluster/maier/envs/nnunet/bin
IO="$VPY $REPO/scripts/nnunet/nnunet_io.py"
eval "$($IO info lomo "$T")"
export nnUNet_raw=$NN/raw nnUNet_preprocessed=$NN/preprocessed nnUNet_results=$NN/results nnUNet_compile=f
P=$NN/pred/maps_lomo_${T}_r$R; rm -rf "$P"; mkdir -p "$P"
$IO predin lomo "$T" "$R" "$nnUNet_raw" "$P/in"
rm -f "$P"/in/v_* "$P"/in/to_*  # only the label-free test images are needed
$NB/nnUNetv2_predict -i "$P/in" -o "$P/out" -d "$ID" -c 2d -f "$R" -p nnUNetResEncUNetMPlans \
  -tr "${4:-nnUNetTrainer_250epochs}" --save_probabilities -npp 2 -nps 2
cp "$P/in/index.json" "$P/out/"
$IO maps lomo "$T" "$R" "$P/out" "$MAPS"
rm -rf "$P"
