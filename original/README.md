# Original code

## `codeocean_5012578/` — Weilin Fu, Frangi-Net on High-Resolution Fundus (HRF)

Code Ocean capsule 5012578, published version v2.0 (21 May 2019), doi:10.24433/CO.5016803.v2.
Exported from Code Ocean on 2026-11-22 (Capsule → Export, with data), archive `capsule-5012578.zip`,
3 415 039 347 bytes. Code licence: GNU GPL (`code/LICENSE`); data licence: CC0 (`data/LICENSE`).
Associated publication: Fu et al., *Frangi-Net*, BVM 2018, doi:10.1007/978-3-662-56537-7_87.

Only `code/`, `environment/`, `metadata/` and `REPRODUCING.md` are in git. The full archive, including `data/`
(HRF images and labels as `.h5`/`.tif`, and the trained TensorFlow checkpoints `data/ckpt/Frangi-Net-vanilla/69000`
and `data/ckpt/Frangi-Net+guided-filter-layer/48000`), is on the cluster under
`/cluster/shared_dataset/vessels/FrangiNet_CodeOcean_5012578/`.

Contents: two variants, `Frangi-Net-vanilla/` and `Frangi-Net+guided-filter-layer/` (train.py / test.py each); the
`run` script tests the guided-filter variant with the pretrained checkpoint. Environment: TensorFlow 1.4.0, Python 3.5,
CUDA 8 (`environment/Dockerfile`; archived image `registry.codeocean.com/published/3266c510-9558-4997-9201-332c6506be74:v2`).

This is the **segmentation module** (eight-scale Frangi-Net) of the BVM 2020 pipeline; the U-Net preprocessing module
and the fundus → OCT-A transfer of the BVM 2020 paper are not in this capsule.
