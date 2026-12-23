"""A Python experiment whose model returns more than one output: a Gaussian
autoencoder's reconstruction and latent, trained by `Supervised` on the
reconstruction's squared error plus the latent's KL divergence from a unit
Gaussian. `dew train` imports it as `autoencoder_experiment`."""


from dew.objectives.supervised import Supervised
