"""The 16-channel latent space of SD3.5 and Flux, through the vendored VAE.

The claim is parity: the same weights and the same pixels through diffusers'
AutoencoderKL and through dew produce the same latent and the same
reconstruction. tools/vae_reference.py writes the fixture under torch and
diffusers, a random-weight 16-channel VAE in the diffusers layout with the
two flags the SD3 config sets (`use_quant_conv` and `use_post_quant_conv`
false), so the comparison runs in CI without a download.

Tolerances and the differences actually observed, fp32 on CPU:

- sd3-tiny: max |latent difference| 9.5e-07 on values reaching 1.2, max
  |reconstruction difference| 1.8e-06 on values reaching 1.5, tolerance 1e-5.
  The normalized round trip through `encode`/`decode` reproduces the
  reference's own reconstruction to 1e-4, at the reference's 9.8 dB (random
  weights reconstruct nothing; the number pins the pair, not the quality).
- stable-diffusion-3-medium-vae, downloaded: 16 channels at an eighth of the
  resolution, and a smooth 64px image round trips at 29.1 dB.
"""




TOLERANCE = 1e-5


