"""Native Qwen-Image 2.1 VAE against the actual `AutoencoderKLQwenImage21`.

`tools/diffusers_qwen_image_vae_reference.py` builds a tiny instance with the
published architecture's controls (residual stack, RGBA, four spatial
halvings, the published temporal flags), saves it with `save_pretrained`, and
walks it the way `QwenImage21Pipeline` walks one frame, recording in float32
the posterior mean and standard deviation for a rectangular RGBA batch, the
decode of a fixed latent, and the vector-Jacobian products of both against
fixed probes for the input and every parameter.

Arrays are recorded channel-first with the frame axis dropped; the tests move
channels last. Parameter gradients are written back into the source layout
through the same `WeightLayout`s an export uses, so each is compared against
the source tensor it names. Each walk is held to the source's by check 1 over
drawn operands and probes, recorded with its float64 truth
(`qwen_image_vae_seeds.npz`, the tool's `seeds`).
"""

from pathlib import Path

import jax.numpy as jnp
import pytest
from autoencoder_walks import QWEN_IMAGE_VAE, qwen_image_vae_call
from interop_support import assert_walk_as_recorded, extract_fixture, fixture_arrays
from model_support import attending

from dew.interop.autoencoders.qwen_image import load_qwen_image_vae

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return extract_fixture(ROOT / "tests/fixtures/qwen_image_vae.tar.xz",
                           tmp_path_factory.mktemp("qwen-image-vae"))


@pytest.fixture(scope="module")
def reference(source):
    return fixture_arrays(source / "qwen_image_vae.npz")


@pytest.fixture(scope="module")
def loaded(source):
    return load_qwen_image_vae(source, jnp.float32)


@attending("reference")
@pytest.mark.parametrize("walk", [
    "encode",
    # Its recording's 512 seeds, which check 1's stages draw five times over, past one group's 120 s
    # (143 s in train 1342): drawn in armada's map tasks.
    pytest.param("decode", id="decode", marks=pytest.mark.check1_shards(seeds=512, per_task=128))])
def test_the_posterior_and_the_decode_and_every_gradient_match_the_source(loaded, walk):
    """The posterior's mean and standard deviation of an RGBA image, and the decode of a latent, and
    against drawn probes the gradients of their probed sum in the operand and in every parameter (zero
    where a walk never reads one: the other half of the autoencoder, the `time_conv` weights only a second
    frame reaches), each written back into its source tensor's layout, on par with
    `AutoencoderKLQwenImage21`'s from float64 over drawn operands and probes (check 1)."""
    autoencoder, params, layouts, _ = loaded
    model = autoencoder.model
    assert_walk_as_recorded(ROOT / "tests/fixtures/qwen_image_vae_seeds.npz", walk, QWEN_IMAGE_VAE[walk],
                            qwen_image_vae_call(model, walk), params, layouts,
                            wide=qwen_image_vae_call(model.clone(dtype=jnp.float64), walk))
