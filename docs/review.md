# Sources: Fu's setup, original code, datasets, literature

Facts checked against the named sources (first review 2026-11-21; condensed 2026-12-11 to what the project uses).

## 1. Fu's setup as published

**BVM 2020** — Fu, Husvogt, Ploner, Fujimoto, Maier, *Modularization of Deep Networks Allows Cross-Modality Reuse:
Lesson Learnt*, pp. 274–279, doi:[10.1007/978-3-658-29267-6_61](https://doi.org/10.1007/978-3-658-29267-6_61),
[arXiv:1911.02080](https://arxiv.org/abs/1911.02080):
- Pipeline: three-level U-Net (16 filters in the first layer) as preprocessing net, then an eight-scale Frangi-Net,
  trained end to end on DRIVE (green channel, CLAHE, standardised to (−1, 1); 20/20 split, 4 validation images).
- Loss: weighted focal loss + ℓ2 on the U-Net weights + MSE similarity between input and preprocessed output; weight
  map inversely proportional to the vessel diameter.
- Training: batch 50 of 168 × 168 patches; noise, rotation, scaling; Adam, lr 5e-5 decaying every 10k steps; early
  stopping on validation loss.
- Transfer: 20 en-face OCT-A images (MIT swept-source prototype, one volunteer; not public), evaluated only by a
  reader study (five experts). No quantitative transfer result exists.

**MICCAI 2019** — Fu et al., pp. 183–191, doi:[10.1007/978-3-030-32239-7_21](https://doi.org/10.1007/978-3-030-32239-7_21),
[arXiv:1907.06194](https://arxiv.org/abs/1907.06194): Frangi-Net with 8 scales σ = 0.5–4, kernels initialised as
second-order Gaussian derivatives, β, c initialised 0.5 / 1.0; U-Net 3 levels, 16 features, batch norm, upsampling +
1 × 1 conv (111,536 weights; as preprocessor one output channel); weight map w = 1/(0.18 d); FOV eroded by 4 px; loss
w·L_focal + 0.2 R_w + 0.1 R_s, focusing factor 2; lr 5e-5, batch 50; augmentation rotation, shear, Gaussian noise,
intensity shift; threshold = F1 optimum on validation. DRIVE test (their Table 1, UP + R_w + R_s + FN): F1 .7949,
AUC .9703.

**IJCARS 2021** (Fu et al., *Keep it simple, scholar*, doi:[10.1007/s11548-021-02340-1](https://doi.org/10.1007/s11548-021-02340-1)):
focal α = 0.9, lr decay 10 % per 10k iterations, rotation ≤ 20°, shear ≤ 30 %, zoom 50–150 %, intensity shift ≤ 8 %;
used where BVM and MICCAI are silent. Known inconsistencies between the papers: augmentation lists and U-Net
parameter counts differ (MICCAI vs IJCARS).

**Dissertation** — W. Fu, *Known-Operator-Learning Networks For Retinal Vessel Segmentation*, FAU 2026,
doi:[10.25593/open-fau-2997](https://doi.org/10.25593/open-fau-2997), CC BY 4.0 (PDF kept locally, README). Chapter 5
"Interpretable Pipeline Design for Zero-Shot Transfer" is the cross-modality chapter.

**Follow-up:** Fu et al., *Form Follows Function*, BVM 2022, doi:[10.1007/978-3-658-36932-3_26](https://doi.org/10.1007/978-3-658-36932-3_26)
(content not verified). Maier et al., *Known operator learning and hybrid machine learning in medical imaging — a
review*, Prog. Biomed. Eng. 2022, doi:[10.1088/2516-1091/ac5b13](https://doi.org/10.1088/2516-1091/ac5b13): describes
the BVM 2020 design as an interface pattern enabling re-use.

## 2. Original code

No public code for the BVM 2020 pipeline exists. Fu's **Frangi-Net Code Ocean capsule**
(doi:[10.24433/CO.5016803.v2](https://doi.org/10.24433/CO.5016803.v2); GPL / CC0; Frangi-Net on HRF, TF 1.x, with
trained checkpoints) was exported on 2026-11-22: code in [`../original/`](../original/README.md), full archive on the
cluster (`FrangiNet_CodeOcean_5012578/`). Its checkpoint is the reference for the PyTorch equivalence check
(`deviations.md`).

## 3. Datasets used (source and licence as stated by the provider)

| Dataset | Source | Licence / terms | Restricted here |
|---|---|---|---|
| CHASE_DB1 | [Kingston record](https://researchinnovation.kingston.ac.uk/en/datasets/chasedb1-retinal-vessel-reference-dataset-4/) | CC BY 4.0 | no |
| DRIVE | [drive.grand-challenge.org](https://drive.grand-challenge.org/) (test labels withheld) | research/education, no redistribution | yes |
| HRF | [www5.cs.fau.de](https://www5.cs.fau.de/research/data/fundus-images/) | CC BY 4.0 | no |
| STARE | [Hoover, Clemson](https://cecas.clemson.edu/~ahoover/stare/probing/index.html) | no licence stated | yes |
| OCTA-500 | [IEEE DataPort](https://ieee-dataport.org/open-access/octa-500), MedIA 2024 | Creative Commons Attribution (password from the authors) | no |
| ROSSA | [OCTA-FRNet repo](https://github.com/nhjydywd/OCTA-FRNet), ICASSP 2024 | repo MIT, no separate data licence | no |
| Giarratano | [DataShare 10.7488/ds/2729](https://doi.org/10.7488/ds/2729), TVST 2020 | CC BY 4.0 | no |
| ROSE-1 / ROSE-2 | [Zenodo 10.5281/zenodo.12775880](https://doi.org/10.5281/zenodo.12775880) (request) | conflicting (CC BY 4.0 / academic only / Apache-2.0) | yes |
| RECOVERY-FA19 | [IEEE DataPort](https://ieee-dataport.org/open-access/recovery-fa19-ultra-widefield-fluorescein-angiography-vessel-detection-dataset) | Creative Commons Attribution | no |
| PRIME-FP20 | [IEEE DataPort](https://ieee-dataport.org/open-access/prime-fp20-ultra-widefield-fundus-photography-vessel-segmentation-dataset) | Creative Commons Attribution | no |
| RAVIR | [ravir.grand-challenge.org](https://ravir.grand-challenge.org/data/) | CC BY-NC-SA 4.0 | yes |
| CCM-Seg | [Zenodo 10.5281/zenodo.18779434](https://doi.org/10.5281/zenodo.18779434), Sci Data 2026 | CC BY 4.0 (record) | no |
| ARCADE | [Zenodo 10.5281/zenodo.10390295](https://doi.org/10.5281/zenodo.10390295), Sci Data 2024 | CC0 | no |
| DCA1 | [Cruz-Aceves page](http://personal.cimat.mx:8181/~ivan.cruz/DB_Angiograms.html), Appl Sci 2019 | none stated, "research and comparison" | yes |
| ImageCAS DRR | Daniel Mosig (FAU), from ImageCAS CT volumes, `/cluster/shared_dataset/ImageCAS/` | group access, do not copy | no |
| Cornea in-house | Schicht, Anatomy, FAU (patient data) | ethics approval; owner-only | yes |

"Restricted here" = project rule (README): no numbers or images to external services, no figures.

## 4. Related work (yardsticks and context)

- **Fundus → other retinal modalities without target labels** (Dice %, OCTA-500 6 mm / ROSE): VesselMorph (Hu et al.
  2023, arXiv 2307.00240) 77.1 / 73.1; MAP (Hu et al. 2023, arXiv 2309.01286) 78.7 / 74.3, RECOVERY-FA19 61.9,
  PRIME-FP20 68.2; AdaptDiff (Hu et al. 2024, arXiv 2410.04648; uses unlabelled target images) 81.9 / 76.2;
  URVSM (Wen et al., IEEE TIP 2025) OCTA-500 6 mm 71.7 zero-shot. All are larger black-box networks; several use a
  Hessian prior.
- **OCT-A without human labels:** Kreitner et al., TMI 2024 (doi:10.1109/tmi.2024.3354408): synthetic vessel trees +
  nnU-Net; tuned classical Frangi reaches DSC 0.807 on OCTA-500 3 mm; they filter labels by vessel radius because
  label policy dominates the metrics.
- **nnU-Net:** Isensee et al., Nat Methods 2021; *nnU-Net Revisited*, MICCAI 2024 (ResEnc presets).
- **Universal / foundation vessel models:** vesselFM (CVPR 2025), UniVG (MedIA 2026), VessShape (arXiv 2510.27646),
  AADG (TMI 2022); Galdran et al., Sci Rep 2022 (cross-dataset tests, "far from solved").

## 5. Not verified

- Content of BVM 2022 (*Form Follows Function*).
- Licences of STARE and DCA1 (none found); ROSE's three conflicting statements.
- The MIT OCT-A data of BVM 2020: no public copy.
