"""safetensors round-trips for Flax parameter trees, and the hub round trip.

The tree is nested and the file is flat, so what these tests hold onto is the
'/'-joined naming: nesting, values and dtypes have to survive a save and a
load, the names on disk have to be readable by a safetensors reader that knows
nothing about dew, and a missing optional dependency has to say so. The hub
pair is tested against a recording stand-in for the hub client: what matters
is the call it makes and the directory it hands over, and no test reaches the
network.
"""

from importlib import import_module
from pathlib import Path

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from flax import linen as nn
from model_support import attending

from dew.nn.backbones.dit import SimpleDiT
from dew.nn.dit import TextContext

safetensors_numpy = import_module("safetensors.numpy")
safetensors = import_module("safetensors")


@pytest.fixture
def params(rng):
    model = SimpleDiT(
        patch_size=4, emb_features=32, num_layers=1, num_heads=2, mlp_ratio=1
    )
    x = jax.random.normal(rng, (1, 8, 8, 3))
    return nn.unbox(model.init(
        rng,
        x,
        jnp.ones((1,)),
        TextContext(jnp.ones((1, 77, 768)), jnp.ones((1, 77), bool)),
    ))


# ---------------------------------------------------------------------------------
# The memory-mapped reader
# ---------------------------------------------------------------------------------


def _table(*entries: str) -> str:
    return "{" + ",".join(entries) + "}"


"""Each one change to a valid two-tensor file: a hole between tensors, two
tensors on the same bytes, a missing byte, bytes after the tensors, a shape
its bytes do not hold, an unknown dtype tag, a tensor named twice with another
dtype first, null metadata, a field TensorInfo does not know, a TensorInfo
field named twice, metadata named twice, a metadata key named twice, the
header in UTF-16, a tensor that is no object, a shape that is an object, a
tensor stated as a sequence, and metadata holding an unpaired surrogate."""


def assert_parameter_storage(reference, actual, is_parameter):
    """The public storage contract on full variable paths, not implementation calls."""
    assert jax.tree.structure(reference) == jax.tree.structure(actual)
    for (path, before), after in zip(jax.tree_util.tree_leaves_with_path(reference),
                                    jax.tree.leaves(actual), strict=True):
        names = tuple(entry.key for entry in path)
        before, after = np.asarray(before), np.asarray(after)
        floating = jnp.issubdtype(before.dtype, jnp.floating)
        if floating:
            assert before.dtype == np.float32, names
        dtype = np.dtype(ml_dtypes.bfloat16) if floating and is_parameter(names) else before.dtype
        assert after.dtype == dtype, names
        np.testing.assert_array_equal(after, before.astype(dtype), err_msg=str(names))


@attending("xla")
@pytest.mark.parametrize("family", [
    "llama-tiny", "gemma4-tiny-mm", "gemma-4-audio-tiny", "diffusion-gemma-workflow",
])
def test_public_parameter_storage_is_independent_of_compute_and_roundtrips(tmp_path, family):
    from dew.interop import Pretrained
    from dew.nn.diffusion_gemma import DiffusionGemma

    directory = Path(__file__).resolve().parent / "fixtures" / "hf" / family
    masters = Pretrained.load(directory, dtype="bfloat16")
    native = Pretrained.load(directory, dtype="float32", param_dtype="bfloat16")
    master_model = masters.model.text if isinstance(masters.model, DiffusionGemma) else masters.model
    native_model = native.model.text if isinstance(native.model, DiffusionGemma) else native.model
    assert jnp.dtype(master_model.dtype) == jnp.dtype(jnp.bfloat16)
    assert jnp.dtype(native_model.dtype) == jnp.dtype(jnp.float32)
    assert_parameter_storage(masters.variables, native.variables, lambda path: path[0] == "params")
    destination = tmp_path / "export"
    native.save(destination)
    restored = Pretrained.load(destination, dtype="float32", param_dtype="bfloat16")
    assert jax.tree.structure(native.variables) == jax.tree.structure(restored.variables)
    for before, after in zip(
        jax.tree.leaves(native.variables), jax.tree.leaves(restored.variables), strict=True
    ):
        assert np.asarray(before).dtype == np.asarray(after).dtype
        np.testing.assert_array_equal(before, after)

    if family == "llama-tiny":
        widened = Pretrained.load(destination, dtype="float32")
        for before, after in zip(jax.tree.leaves(native.variables),
                                 jax.tree.leaves(widened.variables), strict=True):
            assert np.asarray(after).dtype == np.float32
            np.testing.assert_array_equal(np.asarray(after), np.asarray(before, np.float32))


# ---------------------------------------------------------------------------------
# Hub pull
# ---------------------------------------------------------------------------------


# ---------------------------------------------------------------------------------
# A trained run out to the published layout
# ---------------------------------------------------------------------------------


"""A run's export's declared draws of ids against transformers' fp32 read of it (check 1), sized by
`seeds_for` paired with the run's logits on the CPU."""


"""The trained run's export's declared draws of ids against transformers' read of it (check 1), sized by
`seeds_for` paired with the run's packed logits on the CPU: one draw's ratio could flake, which the
pooled seeds resolve."""


