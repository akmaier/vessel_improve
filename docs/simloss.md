# Identity of the preprocessing net: residual connection vs similarity loss

## The two forms

Fu's pipeline: input x → preprocessing net N_θ → image u → Frangi-Net → vessel logit. The identity (u stays close to
x) is treated as a known operator and realised in one of two ways:

- **Residual connection:** u = x + N_θ(x) (`--p-residual=1`), no similarity loss (λ_s = 0).
- **Similarity loss:** u = N_θ(x), loss + λ_s Σ (u − x)² over the FOV pixels (x in Fu's [−1, 1] range) (Fu's MSE similarity regulariser,
  λ_s = 0.1, pixel form `--sim-space=pixel`); with `--sim-outside=1` the same pixel identity also acts outside the FOV,
  where otherwise no loss ties u to the filled image. With p-res the term is summed on the fine grid and divided by
  p_res², so its weight per model-grid pixel is unchanged.

Theory (paper, method section): a residual step is an explicit Euler (gradient) step and the similarity-regularised
minimiser an implicit Euler (proximal) step of the same gradient flow of the downstream loss; the two agree to first
order. Prediction: residual and similarity behave alike, and both differ from no identity.

## Result (Table 4; Revised Fu, nnU-Net recipe, only the identity changed)

Tags: without identity `v6nores_32x4_ls0_nnr_focal`, residual `v6res_32x4_ls0_nnr_focal`, similarity
`v6nores_32x4_ls0_nnr_focal_sim`. Numbers in [`results.md`](results.md): in-domain Dice is the same for all three
(CHASE_DB1 0.820–0.821, RECOVERY-FA19 0.829–0.831); mean transfer over 17 targets is higher with either identity than
without, similarity slightly above residual (CHASE_DB1 0.590 / 0.593 / 0.598, RECOVERY-FA19 0.474 / 0.481 / 0.488).
With either identity u keeps the image characteristics and reinforces the vessels (appendix figure A3).

## Not pursued

A band-normalised similarity (`--sim-space=bands`, `vessel/simloss.py`: difference-of-Gaussians bands at Frangi-Net's
scales, each normalised by the input's band energy) holds the fine bands closer to the input but cost validation Dice
on every dataset tested (short runs, 2026-12-03); it is not used in the paper. The run without identity (λ_s = 0) was a
wrong hyper-parameter choice and appears only in the ablation.
