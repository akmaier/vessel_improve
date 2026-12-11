#!/bin/bash
# Score maps of a trained nnU-Net fold for scripts/junction_analysis.py (public in-domain datasets only): predict the
# round's test images again with the kept model and write MAPS/<dataset>_r<round>_<id>.npz.
# Usage: maps.sh DATASET ROUND MAPS [TRAINER]   (TRAINER default nnUNetTrainer_250epochs)
set -euo pipefail
T=$1; R=$2; MAPS=$3
REPO=/cluster/maier/vessel_improve; NN=/cluster/maier/nnunet
VPY=/cluster/maier/envs/vessel/bin/python; NB=/cluster/maier/envs/nnunet/bin
IO="$VPY $REPO/scripts/nnunet/nnunet_io.py"
eval "$($IO info indomain "$T")"
[ "$CORNEA" = 1 ] || [ "$CORNEA_TEST" = 1 ] && { echo "no maps for patient data"; exit 1; }
export nnUNet_raw=$NN/raw nnUNet_preprocessed=$NN/preprocessed nnUNet_results=$NN/results nnUNet_compile=f
P=$NN/pred/maps_${DS}_r$R; rm -rf "$P"; mkdir -p "$P"
$IO predin indomain "$T" "$R" "$nnUNet_raw" "$P/in"
$NB/nnUNetv2_predict -i "$P/in" -o "$P/out" -d "$ID" -c 2d -f "$R" -p nnUNetResEncUNetMPlans \
  -tr "${4:-nnUNetTrainer_250epochs}" --save_probabilities -npp 2 -nps 2
cp "$P/in/index.json" "$P/out/"
$IO maps indomain "$T" "$R" "$P/out" "$MAPS"
rm -rf "$P"
