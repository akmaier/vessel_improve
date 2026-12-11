# Lessons Learnt and Quantified: Residual Connections, Similarity Losses and Cross-Modality Reuse

Code, results and paper sources of the MIDL 2027 submission (OpenReview submission 387) by Andreas Maier, Sheethal
Bhat, Daniel Mosig, Timo Tischer, Benedikt Kleinsasser, Martin Schicht, Elke Lütjen-Drecoll and Siming Bayer
(Friedrich-Alexander-Universität Erlangen-Nürnberg).

The study revisits Fu's modular vessel segmentation (a U-Net-type preprocessing net followed by Frangi-Net, a
differentiable multiscale Frangi vesselness operator) and treats the identity between input and intermediate image as a
known operator: a residual connection and a similarity loss correspond to explicit and implicit Euler steps of the same
gradient flow. One-to-one transfer is evaluated from CHASE_DB1 and RECOVERY-FA19 to 17 other datasets (18 labelled
2-D datasets, eight modality groups), five rounds each.

## Methods and result tags

| Paper name | In-domain results | Transfer results |
|---|---|---|
| Fu's original | `results/step1b/hybrid` | `results/transfer/hybrid` |
| Revised Fu (residual) | `results/step1b/v6res_32x4_ls0_nnr_focal` | `results/transfer/v6res_32x4_ls0_nnr_focal` |
| Revised Fu (similarity) | `results/step1b/v6nores_32x4_ls0_nnr_focal_sim` | `results/transfer/v6nores_32x4_ls0_nnr_focal_sim` |
| Ablation: without identity | `results/step1b/v6nores_32x4_ls0_nnr_focal` | `results/transfer/v6nores_32x4_ls0_nnr_focal` |
| U-Net | `results/unet_indomain` | `results/transfer/unet` |
| nnU-Net (v2, ResEnc M, 250 epochs) | `results/nnunet_indomain` | `results/transfer/nnunet` |
| Fu's nnU-Net | `results/nnunet_frangires_indomain` | `results/transfer/nnunet_frangires` |

Each result file holds the per-round test metrics (mean over test images); results are reported as mean ± SD over the
five rounds. Per-image results of the in-house cornea data are not published.

## Layout

- `vessel/` — data loaders, Frangi-Net, preprocessing nets, metrics.
- `scripts/train_hybrid.py` — Fu's method and its revisions (training, in-domain evaluation, one-to-one transfer:
  `--eval-only=1 --transfer=all`); `scripts/train_unet.py` — U-Net; `scripts/nnunet/` — nnU-Net baseline and Fu's
  nnU-Net (`scripts/nnunet/ext/nnUNetTrainer_FrangiRes.py`, found by nnU-Net via `nnUNet_extTrainer`).
- `splits/` — the five rounds per dataset.
- `paper/midl/` — LaTeX sources; `make_tables.py` writes `paper/midl/tables/` from `results/`.
- `paper/figures/` — TikZ figures; qualitative tiles: `scripts/qual_all_tiles.py` (exports raw maps),
  `scripts/qual_local_tiles.py` and `scripts/qual_fig_tex.py`.
- `docs/` — study design (`plan.md`), results summary, deviations from the original publications, similarity loss.
- `original/` — Weilin Fu's original Frangi-Net code (Code Ocean capsule 5012578), under its own GPL-3.0 licence.

## Data

The datasets are not redistributed; obtain them from their original sources (see `docs/review.md` for sources and
licences). Restricted datasets (DRIVE, STARE, DCA1, RAVIR, ROSE) require registration with their providers. The
in-house corneal confocal data are patient data and not publicly available.

## Licence

MIT for our code (`LICENSE`); `original/` keeps its GPL-3.0 licence.
