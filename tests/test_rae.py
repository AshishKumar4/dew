"""Native RAE against the actual `AutoencoderRAE`.

`tools/diffusers_rae_reference.py` builds three tiny instances, one per
frozen encoder (DINOv2 with registers, SigLIP, ViT-MAE), saves each with
`save_pretrained`, and records in float32 the latent of a batch with the
gradient of a probe against the pixels, and the decode of a fixed latent
with the gradients of a probe against the latent and every decoder
parameter, and over drawn seeds each walk's recording for check 1. Each
resizes its image and its position table, as the published checkpoints do;
DINOv2's shrinks both, SigLIP's and MAE's enlarge the image.

It also records what the published checkpoints compute in float64 on
inputs numpy builds (`tests/fixtures/rae_published.npz`), which the
`network` test holds the port to after downloading the weights.

Arrays are recorded `[B, C, H, W]` with pixels in [0, 1]; the tests move
channels last and hand the autoencoder pixels in [-1, 1]. The tiny walks are
held to the source's by check 1 over drawn operands and probes, recorded with
their float64 truth (`rae_seeds.npz`, the tool's `seeds`); the published
checkpoints' one draw, to twice the source's own float32 distance from its
float64 result (`scaled_gap`).
"""

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from interop_support import dtype_arms, extract_fixture, fixture_arrays
from reference_error import as_given, assert_as_exact, torch_with_gradients, with_gradients

from dew.interop.autoencoders.rae import load_dinov2, load_rae
from dew.interop.diffusion import component_tensors

ROOT = Path(__file__).resolve().parents[1]
VARIANTS = ("dinov2", "siglip2", "mae")


@pytest.fixture(scope="module")
def source(tmp_path_factory):
    return extract_fixture(ROOT / "tests/fixtures/rae.tar.xz", tmp_path_factory.mktemp("rae"))


@pytest.fixture(scope="module", params=VARIANTS)
def variant(request, source):
    directory = source / request.param
    return directory, load_rae(directory), fixture_arrays(directory / "reference.npz")


PLAIN_SEEDS = 8
"""The plain DINOv2's declared check-1 seeds, sized paired by `seeds_for` on armada (11-14)."""


def test_the_plain_dinov2_matches_transformers(source, tmp_path):
    """transformers' `Dinov2Model` (no registers, the final norm kept), loaded from the fixture's files:
    patch tokens of drawn 112-pixel batches, the 37x37 table resized to the grid without antialiasing,
    and the gradient of a drawn probe against the pixels, on par (check 1) with Dew's, its float64 twin
    the truth (ledger 705)."""
    import torch
    from transformers import Dinov2Model

    from _dew_torch.precision import float64_twin

    module, params, layouts = load_dinov2(source / "dinov2_plain")
    assert {layout.name for layout in layouts} == {
        f"dinov2/{name}"
        for name in component_tensors(source / "dinov2_plain", "")
        if name != "embeddings.mask_token"
    }
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "config.json").write_bytes((source / "dinov2_plain" / "config.json").read_bytes())
    rebound, supplied, supplied_layouts = load_dinov2(metadata, params=params)
    assert supplied is params and supplied_layouts == ()
    module = module.clone(input_size=112)
    narrow = Dinov2Model.from_pretrained(source / "dinov2_plain", local_files_only=True).eval()
    models = {torch.float32: narrow, torch.float64: float64_twin(narrow)}

    def draw(seed):
        generator = np.random.default_rng([710, seed])
        return (generator.standard_normal((1, 3, 112, 112)).astype(np.float32),
                generator.standard_normal((1, 64, 64)).astype(np.float32))

    def tokens(params, pixels):
        return module.apply({"params": params}, pixels).reshape(1, 64, 64)

    compiled = jax.jit(with_gradients(lambda pixels: tokens(params, pixels)))

    @as_given
    def native(pixels, probe):
        out, grad = compiled(jnp.moveaxis(jnp.asarray(pixels), 1, -1), probe)
        return np.asarray(out), np.moveaxis(np.asarray(grad), -1, 1)

    def walk(dtype, pixels, probe):
        # Its own graph: the arms run under `torch.no_grad` (`torch_arms`).
        with torch.enable_grad():
            return torch_with_gradients(lambda pixels: models[dtype](pixels).last_hidden_state[:, 1:])(
                np.asarray(pixels, dtype=np.float64 if dtype == torch.float64 else np.float32), probe)

    reference, truth = dtype_arms(walk)
    assert_as_exact(native, reference, draw, "plain DINOv2", seeds=PLAIN_SEEDS, truth_fn=truth)
    first = jnp.moveaxis(jnp.asarray(draw(0)[0]), 1, -1)
    np.testing.assert_array_equal(rebound.clone(input_size=112).apply({"params": supplied}, first),
                                  module.apply({"params": params}, first))


