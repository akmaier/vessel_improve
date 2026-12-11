# Deviations from Fu et al. and from the datasets' protocols

Every decision that differs from Fu et al. (MICCAI 2019, BVM 2020) or from a dataset's own protocol, with its reason,
for the methods reported in the paper. Design: [`plan.md`](plan.md). The detailed investigation that led to the
Frangi-Net fixes (traces, short runs, intermediate versions v1–v6) is in git history.

## Common pipeline (Fu's original, Revised Fu, U-Net)

- **PyTorch instead of TensorFlow 1.x.** TF 2.15 is installed only to read Fu's checkpoint. Equivalence check
  (`scripts/check_franginet_tf.py`, `results/step1b/franginet_tf_check.json`): Fu's graph and the port, both loaded
  from his Frangi-Net checkpoint (step 69000), give AUC 0.94668 on HRF test image 1_d (identical to 8 digits).
- **Polarity-canonical input** (vessels bright on dark), so Frangi-Net's mask is λ1 < 0 instead of Fu's λ1 > 0: the
  same operator on the inverted image.
- **Resampling to a common vessel width** (W_REF = 3 px, mean width from the training labels) for every source, also
  in-domain, so a model can be reused on another dataset; Fu resampled HRF × 0.25 to DRIVE's scale. Predictions are
  resized back and evaluated on the original grid. Transfer targets use the label-free scale (`plan.md`).
- **Single-channel [0, 1] input** (green channel for colour fundus, 1–99 percentile stretch in the FOV) instead of
  Fu's CLAHE and (−1, 1) standardisation.
- **One output logit** (vessel minus background logit of Fu's two-class head; its sigmoid equals his softmax). The
  focal loss is applied to that logit (Fu's capsule applies it to both logits).
- **Losses are sums over the batch's FOV pixels**, as in Fu's objective, so the similarity (λ_s = 0.1) and weight
  (λ_u = 0.2) terms keep their relative size.
- **Settings Fu does not state:** learning-rate decay 0.9 per 10k steps (the capsule's factor); weight-map cap 5;
  early stopping every 500 steps, patience 20 evaluations (Fu's original only; Revised Fu uses a fixed schedule).
- **Restart after a failed start** (`scripts/plateau_restarts.py`, Andreas 2026-11-25): a run whose pooled validation
  Dice is below 0.6 × the median of the other rounds (all-background solution of Frangi-Net's randomly initialised
  head) is trained again on the same split with the smallest unused seed ≥ 5 whose initial head gain is positive;
  validation data only. First attempts are kept in `results/step1b/<tag>/first_start/`, `seed<N>_start/`.
- **U-Net:** 7.8 M parameters, BCE + soft Dice inside the FOV, 256 px crops, batch 8, ReduceLROnPlateau, early stopping
  after 15 evaluations of 250 steps without improvement.
- **Threshold:** the pooled-Dice optimum on the round's validation images (Fu: F1 optimum on validation); transfer
  keeps the source's threshold.

## Revised Fu: what changes and why

Fu's original (`step1b/hybrid`) uses Fu's configuration. Revised Fu changes Frangi-Net, the preprocessing net and the
training; each change was found by inspecting intermediate images layer by layer and scale by scale (Andreas: judge a
configuration by images, not only by scores).

Frangi-Net (`s_options` in the JSON):
- **Fixed kernels** (`--fixed-kernels=1`): trained Hessian kernels drift (1–150 × their norm under Adam) until whole
  scales are dead and Frangi-Net no longer computes vesselness.
- **Monotone head** (`--s-head=monotone`, logit = softplus(k)·BN(v) + c): Fu's head can invert its sign.
- **Reflect padding** (`--s-pad=reflect`): zero padding makes the patch border a strong ridge.
- **Zero-mean fine kernels** (`--zero-mean=1.0`, σ ≤ 1): the DC term of Fu's σ = 0.5 kernel flips the sign of λ1 on a
  bright background and switches the finest scale off.
- **Label-free contrast calibration** (`--c0=auto --s-c-floor=3`): per scale, c = median over the source training
  images of max(0.5·q99(S), 3·median(S)), fixed per dataset; Fu's c = 1 suppresses the contrast term on [0, 1] input,
  per-image c gives tile artefacts and no gradient to the preprocessing net.
- Fu's eight scales σ = 0.5–4 on the mean-width grid are kept.

Field of view and borders:
- **FOV fill** (`--fov-fill=2`, push-pull extrapolation of the image outside the FOV eroded by 3 px, `--fov-erode=3`):
  the FOV rim is the strongest ridge in a fundus image and gave a false-positive ring.
- **Loss margin** (`--loss-margin=8`: 8 px of background outside the FOV enter the loss) and **prediction margin**
  (`--pred-margin=32`: 32 px of reflected context at prediction): remove the frame the preprocessing net's zero padding
  draws at image borders.

Preprocessing net:
- **Size 32 base channels × 4 levels** (7.2 M parameters, about our U-Net; Fu's original: 16 × 2 = Fu's "three-level"
  U-Net, 110 k parameters) and **p-res auto** (`--p-res=auto`: the preprocessing net and
  σ ≤ 1 run on a grid up to 2 × finer than Frangi-Net's where the source is downsampled, e.g. CHASE_DB1, RECOVERY-FA19).
- **Learning rate 20 × Fu's** for the preprocessing net (`--p-lr=20`): at Fu's rate it never reaches the image level.
- **Identity:** residual u = x + N(x) (`--p-residual=1`, λ_s = 0) or similarity loss with u = N(x) (λ_s = 0.1, pixel
  MSE, also outside the FOV with `--sim-outside=1`); `simloss.md`.

Training (nnU-Net recipe; Andreas 2026-12-06: nnU-Net's ideas improve Revised Fu, never Fu's original):
- **nnU-Net's 2-D augmentation** (`--aug=nnunet`: rotation, scaling, mirroring, Gaussian noise, blur, brightness,
  contrast, low resolution, gamma; no elastic deformation, no shear) instead of Fu's; Fu's Gaussian noise (std 0.08, twice the thin-vessel contrast) made the preprocessing
  net smooth thin vessels away.
- **Poly schedule, 12,000 fixed steps** (`--schedule=poly --steps=12000`, exponent 0.9, final weights) instead of
  early stopping; removes the unstable rounds of the early-stopped runs.
- **Mirror TTA** (`--tta=mirror`, 4 mirrorings, validation and test).
- **Loss kept:** Fu's thin-weighted focal loss (`--loss=focal`); Dice + CE lost thin vessels.

## nnU-Net baseline (`scripts/nnunet/`)

- nnU-Net v2.8.1, residual-encoder preset M (*nnU-Net Revisited*): `nnUNetv2_plan_and_preprocess -pl
  nnUNetPlannerResEncM -c 2d`, plans `nnUNetResEncUNetMPlans`, trainer `nnUNetTrainer_250epochs` (paper deadline; the
  stopped 1000-epoch runs are kept, README "Cluster"), mirroring at test time, `nnUNet_compile=f` (Pascal GPUs).
  Everything else is nnU-Net's own configuration (z-score, native grid, patch and batch size from the planner).
- **Input:** our single-channel polarity-canonical image (float32 [0, 1], TIFF, spacing 1); label > 0. nnU-Net has no
  FOV mask, so background outside the FOV enters its loss.
- **Splits:** ours via `splits_final.json` (one nnU-Net fold per round). Test images are never nnU-Net cases; the
  planner's fingerprint sees all training/validation images of all rounds. On datasets with a released test set the
  five folds differ only by nnU-Net's unseeded randomness.
- **Evaluation:** ours (softmax vessel probability on the original grid, metrics inside the FOV, threshold as for the
  U-Net). Cornea data under `/cluster/maier/nnunet/cornea` (owner-only); prediction inputs deleted after evaluation.

## Fu's nnU-Net (`scripts/nnunet/ext/nnUNetTrainer_FrangiRes.py`)

Fu's design inside nnU-Net's pipeline: u = x + N(x), N = the baseline's ResEnc M network with one output channel and
a zero-initialised last layer (starts as Frangi-Net on the input), followed by Frangi-Net with the Revised settings.
Same plans, preprocessing, patch sampling, augmentation, SGD/poly schedule, Dice + CE loss, 250 epochs, sliding
window with mirroring. Deviations forced by the model:
- **no deep supervision** (the decoder's low-resolution outputs would be images, not segmentations);
- **Frangi-Net in fp32** outside autocast (exp() of the Frangi terms overflows in fp16);
- **scales adapted to nnU-Net's native grid** (σ and the zero-DC limit divided by the source's scale factor);
- **separable fixed kernels** (numerically equivalent);
- **no similarity loss**.
Two-class output (−z/2, z/2) for nnU-Net's softmax. Found through `nnUNet_extTrainer` (installed package unchanged).

## Data

- **OCTA-500:** FRNet's subject split, but images and labels from the released archive (FRNet's copies are rotated);
  image OCTA(ILM_OPL) projection, label `GT_LargeVessel`.
- **DRIVE:** only the 20 training images are labelled (test labels withheld), so they are cross-validated; not
  comparable with published DRIVE numbers.
- **FOV by thresholding** for CHASE_DB1, STARE, RECOVERY-FA19 (no mask shipped): smoothed maximum channel above 10 % of
  its 99th percentile, holes filled, largest component. Full image for OCT-A, X-ray, CCM, RAVIR.
- **Labels where several exist:** CHASE_DB1 1st observer, STARE `.ah`, DRIVE `1st_manual`.
- **Splits:** released test sets with five seeds; otherwise five-fold cross-validation by subject where known (Fu's
  dissertation uses four-fold cross-validation for STARE, HRF, CHASE).
- **ROSE-1:** all three plexus images of a subject in one split.
- **Cornea (`cornea_fau`):** labels extracted from the edited overlays (tracings), so centreline F1 is primary; all
  images of one subject form one split unit.
- **ImageCAS DRR:** five folds by CT case (not ImageCAS's four-fold split); the 14 images listed twice in
  `metadata.csv` are used once; full image as FOV; modality `xca_sim`, kept apart from real X-ray angiography; vessels
  dark (display-inverted).
