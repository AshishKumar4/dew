"""Native Wan 2.1 video VAE against the actual `AutoencoderKLWan`.

`tools/diffusers_wan_vae_reference.py` builds a tiny instance with the
published architecture's controls (four levels, time halved at the second
and third downsampling, the mid-block attention), saves it with
`save_pretrained`, and runs it as `WanPipeline` does: the encoder over a
nine-frame video in the source's causal chunks, the decoder one latent frame
at a time. It records in float32 the posterior of a rectangular batch, the
decode of a fixed three-frame latent, the vector-Jacobian products of both
against fixed probes for the input and every parameter, and the posterior
of the first frame alone.

Arrays are recorded `[B, C, T, H, W]`; the tests move channels last.
Parameter gradients are written back into the source layout through the
same `WeightLayout`s an export uses. The tests hold the native model by check 1 to the source itself,
loaded from those files, over drawn videos, codes and probes, its float64 twin the truth.
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from interop_support import extract_fixture

from dew.interop.autoencoders.wan import load_wan_vae
from dew.nn.autoencoders.wan import chunked_decode

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return extract_fixture(ROOT / "tests/fixtures/wan_vae.tar.xz", tmp_path_factory.mktemp("wan-vae"))


@pytest.fixture(scope="module")
def loaded(source):
    return load_wan_vae(source)


def test_the_autoencoder_walks_in_chunks_and_holds_one_chunk(loaded):
    """`WanAutoencoder` decodes in chunks, and what a chunked decode holds
    beyond the pixels it returns does not grow with the clip: from 3 latent
    frames to 17, XLA's temporaries grow by less than twice the added
    pixels (the scan's stacked frames and their join), where the one-pass
    decode's grow by its activations: at least the full-resolution
    activation its last convolution reads over the added frames, which the
    one pass holds whole and a chunk never does. That much and no more is
    certain on every backend; how many more activations XLA keeps live
    depends on the convolution algorithms autotuning picks (an A100 under
    load kept 8 such, CPU over 10)."""
    autoencoder, params, _, _ = loaded
    model = autoencoder.model

    def temporaries(decode, frames: int) -> int:
        latents = jax.ShapeDtypeStruct((1, frames, 16, 24, model.latent), jnp.float32)
        compiled = jax.jit(decode).lower(params, latents).compile()
        return compiled.memory_analysis().temp_size_in_bytes

    def whole(params, latents):
        return model.apply({"params": params}, latents, method=model.decode)

    chunked = {frames: temporaries(autoencoder._decode, frames) for frames in (3, 17)}
    one_pass = {frames: temporaries(whole, frames) for frames in (3, 17)}
    added_frames = 4 * (17 - 3) * 128 * 192
    added_pixels = added_frames * 3 * 4
    activation = added_frames * model.base * model.multipliers[0] * 4
    assert 2 * added_pixels < activation, "the full-resolution width must exceed the bound it is set against"
    assert chunked[17] - chunked[3] < 2 * added_pixels, (chunked, one_pass)
    assert one_pass[17] - one_pass[3] > activation, (chunked, one_pass)
    latents = np.random.default_rng(0).standard_normal((1, 3, 4, 6, model.latent)).astype(np.float32)
    np.testing.assert_array_equal(np.asarray(autoencoder.decode_video(params, latents)),
                                  np.asarray(jax.jit(lambda p, z: chunked_decode(model, {"params": p}, z))(
                                      params, latents)))


