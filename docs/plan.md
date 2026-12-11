# Study design and protocol

The design the paper's results were produced with. Paper plan and storyline: [`../paper/PLAN.md`](../paper/PLAN.md).
Deviations from Fu et al.: [`deviations.md`](deviations.md). Dataset sources and licences: [`review.md`](review.md)
and each dataset's README on the cluster.

## Idea

Fu et al. (MICCAI 2019, BVM 2020) split vessel segmentation into a preprocessing net N_θ and Frangi-Net, a trainable
Hessian vesselness filter (known operator). The claim: a model trained on one modality can be reused on another. We
test it one-to-one (one source dataset → one target dataset, the source model applied unchanged), as in Fu's
transfer, but on 18 labelled datasets. Two properties of a Hessian operator differ between modalities:

1. **Polarity.** Every image is mapped to vessels bright on dark (1 − image for dark-vessel modalities). The flag
   `bright` in `vessel/data.py` is set per modality from the physics and agrees with the labels on every dataset.
2. **Scale.** Vessel width in pixels differs by an order of magnitude. Each source is resampled to a vessel width of
   W_REF = 3 px (mean width from its training labels); targets are resampled label-free (below).

## Data (labelled, 2-D, on the cluster)

Eight modality groups: fundus, UWF fundus, UWF fluorescein angiography, IR-SLO, OCT-A, corneal confocal microscopy,
X-ray coronary angiography, simulated X-ray angiography. *Restricted* = no numbers or images to external services,
no figures (README, "Data and privacy rules").

| Group | Dataset (`vessel/data.py` name) | Images | Split |
|---|---|---|---|
| Corneal confocal | Cornea in-house (`cornea_fau`), *restricted, patient data* | 46 eyes (one excluded file) | five-fold by patient; centreline labels → centreline F1 |
| Corneal confocal | CCM-Seg (`ccm`) | 410 (88 participants) | five-fold by participant |
| Fundus | CHASE_DB1 (`chase`, 1st observer) | 28 (14 children) | five-fold by child |
| Fundus | DRIVE (`drive`, training labels only), *restricted* | 20 | five-fold |
| Fundus | HRF (`hrf`) | 45 | five-fold |
| Fundus | STARE (`stare`, Hoover "ah"), *restricted* | 20 | five-fold |
| OCT-A | OCTA-500 6 mm (`octa500_6m`; OCTA(ILM_OPL) projection, `GT_LargeVessel`) | 300 | 180/20/100 by subject (FRNet split), five seeds |
| OCT-A | OCTA-500 3 mm (`octa500_3m`) | 200 | 140/10/50, five seeds |
| OCT-A | ROSSA (`rossa`, manual subset) | 300 | 100/100/100 as released, five seeds |
| OCT-A | Giarratano (`giarratano`; 91 × 91 crops) | 55 | five-fold |
| OCT-A | ROSE-1 (`rose1`; SVC, DVC, SVC+DVC), *restricted* | 117 (39 subjects) | 30/9 subjects as released, validation 6 training subjects; five seeds |
| OCT-A | ROSE-2 (`rose2`, 512 × 512 as shipped), *restricted* | 112 | 90/22 as released, validation 18 of 90; five seeds |
| UWF FA | RECOVERY-FA19 (`recovery_fa`) | 8 | five-fold |
| UWF fundus | PRIME-FP20 (`prime_fp`) | 15 | five-fold |
| IR-SLO | RAVIR (`ravir`, artery ∪ vein), *restricted* | 23 | five-fold |
| X-ray angiography | ARCADE (`arcade`, syntax task, union of segment polygons) | 1,500 | 1000/200/300 as released, five seeds |
| X-ray angiography | DCA1 (`dca1`), *restricted* | 134 | five-fold |
| X-ray, simulated | ImageCAS DRR (`imagecas`, Daniel Mosig) | 15,410 (964 CT cases × 16 views) | five-fold by CT case |

**Rounds.** Datasets with a released test set (`FIXED` in `vessel/data.py`: OCTA-500 6 mm and 3 mm, ROSSA, ARCADE,
ROSE-1, ROSE-2) keep it and run five seeds. All others use five-fold cross-validation (seed 0; by subject where the
release identifies subjects): in round k fold k is the test set, fold k+1 (mod 5) validation, the rest training, so
every image is tested once. A *round* is a seed or a fold. Folds are committed in `splits/` (cornea gitignored).

**Images.** Cached once (`scripts/build_cache.py` → `/cluster/maier/vessel_cache/`) as single-channel float in
[0, 1] (colour fundus: green channel; 1–99 percentile stretch inside the FOV), binary label, FOV mask (as released,
else thresholded and hole-filled; full image where there is no FOV border), and the polarity-canonical image.

## Protocols

- **In-domain:** each method trained per source dataset (CHASE_DB1, RECOVERY-FA19; all six methods have complete
  five-round results there), threshold = pooled-Dice optimum on the round's validation images.
- **One-to-one transfer:** the round-k source model is applied unchanged to the round-k test split of each of the 17
  other datasets (2 × 17 = 34 transfers per method). Parameters (including Frangi-Net's calibration) and the source
  validation threshold stay fixed; target labels are used only for evaluation. Commands:
  `train_hybrid.py` / `train_unet.py SOURCE ROUND ... --eval-only=1 --transfer=all`,
  `scripts/nnunet/transfer.sh SOURCE ROUND [TRAINER]`; results
  `results/transfer/<tag>/<target>_from_<source>_r<k>.json` (+ per-image `_test.csv`).
- **Label-free target scale:** source median vessel width w_s (2D − 1 on the label skeleton, D = distance transform)
  and ridge scales σ*_s, σ*_t that maximise the γ-normalised Hessian ridge response (Lindeberg, γ = 3/4;
  `vessel/frangi.ridge_scale`) on unlabelled images. ρ_s = w_s / σ*_s, estimated target width ŵ_t = ρ_s σ*_t, target
  resize factor a = w_model / ŵ_t with w_model = 3 px in our pipeline. nnU-Net and Fu's nnU-Net resample transfer
  inputs to the source's native grid by nnU-Net's rule (`scripts/nnunet/nnunet_io.py tpredin`).
- **Identity ablation:** Revised Fu with the same recipe and only the identity changed: without identity
  (`v6nores_32x4_ls0_nnr_focal`), residual (`v6res_32x4_ls0_nnr_focal`), similarity
  (`v6nores_32x4_ls0_nnr_focal_sim`); in-domain and on the 34 transfers.

## Metrics

Inside the FOV, on every test image (no sampling). Primary metric: **Dice** at the fixed threshold; for the cornea
data (centreline tracings) **centreline F1 with 2 px tolerance**. Per round the mean over the test images; tables
give mean ± SD over the five rounds; transfer summaries average the primary metric over the 17 targets within each
round, then mean ± SD over rounds. **No significance tests in the paper** (README, rules). `make_tables.py` still
writes paired per-image comparisons to `paper/midl/tables/stats.md` for internal use only.
