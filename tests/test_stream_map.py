"""The reverse of a hyper-connection's map of its streams in one pass over them (dew.nn.kernels.stream_map):
interpreted on Mosaic GPU's warpgroups against its float64 truth, on one device and a mesh splitting its
tokens, and compiled for the Blackwell GPUs a hyper-connected model's step runs on."""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from kernel_compile import lowered_for
from reference_error import assert_rows_near

from dew.nn.kernels import generation, stream_map
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.templates import assembled, compiling, refusals

pytestmark = [pytest.mark.kernel, COMPILES_ON_CPU]


def _operands(lead, parts: int, width: int, mixes: int, dtype=np.float32):
    """A map's reverse's operands: streams over `lead` tokens, a token's scaled cotangents and coefficient,
    and the map `[mixes, parts * width]`."""
    rng = np.random.default_rng(parts * mixes)
    return (rng.normal(size=(*lead, parts, width)).astype(dtype),
            rng.normal(size=(*lead, mixes)).astype(dtype), rng.normal(size=lead).astype(dtype) * 0.1,
            rng.normal(size=(mixes, parts * width)).astype(dtype))


def _held_to_truth(lead, parts: int, width: int, mixes: int, *, mesh=None):
    """The reverse interpreted on Mosaic GPU's warpgroups (on `mesh` where given, its tokens split over its
    data axis, the map whole), its streams' cotangent (in fp32) and the map's gradient held to their float64
    truth within a float32 sum's rounding, a row at a time."""
    from jax.sharding import NamedSharding, PartitionSpec

    operands = _operands(lead, parts, width, mixes)

    def placed(x, split: bool):
        if mesh is None:
            return jnp.asarray(x)
        return jax.device_put(x, NamedSharding(mesh, PartitionSpec("data" if split else None)))

    with generation.assumed("sm90", interpreted=True), (
            contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh)):
        got = stream_map.mixes_reverse(*(placed(x, split) for x, split in zip(operands, (1, 1, 1, 0),
                                                                              strict=True)),
                                       dtype=jnp.float32, interpret=True)
    with jax.enable_x64(new_val=True):
        truth = stream_map.mixes_reverse(*(np.asarray(x, np.float64) for x in operands), dtype=jnp.float64)
    for g, t in zip(got, truth, strict=True):
        g, t = np.asarray(g, np.float64), np.asarray(t)
        assert_rows_near(g.reshape(-1, g.shape[-1]), t.reshape(-1, t.shape[-1]), "mixes_reverse", scaled=2e-5)


@pytest.mark.parametrize(("lead", "parts", "width", "mixes"), [
    ((2, 8), 4, 256, 24),  # four streams, the map's 2 * 4 + 4 * 4 mixes: one share of the parts
    ((1031,), 4, 128, 24),  # a prime count of tokens past the programs: each program's own bound
    ((3, 5), 8, 128, 40),  # eight streams' table and gradient rows past the registers: parts in shares
], ids=["four streams", "a prime count of tokens", "eight streams, parts in shares"])
def test_a_maps_reverse_holds_to_its_float64_truth(lead, parts, width, mixes):
    """A hyper-connection's map's reverse interpreted on Mosaic GPU's warpgroups: the streams' cotangent and
    the map's gradient within a float32 sum's rounding of their float64 truth (XLA's arithmetic on float64
    operands), its parts in shares where their table and gradient rows fill a thread's registers."""
    _held_to_truth(lead, parts, width, mixes)


@pytest.mark.mesh(devices=2)
def test_a_maps_reverse_on_a_mesh_splitting_its_tokens_holds_to_its_float64_truth():
    """A map's reverse on two devices whose Explicit data axis splits its tokens: each shard walks its own
    rows, the map's gradient summed over the shards, both within a float32 sum's rounding of the float64
    truth."""
    from jax.sharding import AxisType, Mesh

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    _held_to_truth((4, 8), 4, 256, 24, mesh=mesh)


@pytest.mark.parametrize("chip", ["sm100", "sm103"])
def test_a_hyper_connected_models_map_reverse_compiles_unspilled_in_one_launch(chip):
    """A four-stream model's map's reverse at its width (32768 tokens, four streams of 2048, 24 mixes), bf16
    streams, compiled for a compile-only B200 and B300: one launch reading each stream once, none of its
    binaries spilling, no product over `[tokens, parts * width]` in XLA's program (the census's fp32
    `[32768, 8192]` dot a site)."""
    from test_lowering import _operations

    specs = (jax.ShapeDtypeStruct((32768, 4, 2048), jnp.bfloat16),
             jax.ShapeDtypeStruct((32768, 24), jnp.float32), jax.ShapeDtypeStruct((32768,), jnp.float32),
             jax.ShapeDtypeStruct((24, 8192), jnp.float32))
    reverse = functools.partial(stream_map.mixes_reverse, dtype=jnp.bfloat16)
    with generation.assumed(chip), refusals.scope():
        def lower():
            return lowered_for(reverse, specs, chip)

        lowered = lower()
        calls = [call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True)]
        executable = compiling.compiled(lowered, relower=lower)
        assert not refusals.misses()
        binaries = assembled.binaries(executable)
    assert calls == ["stream_map_reverse"], calls
    assert not [(b.kernel, b.frame) for b in binaries if b.frame], binaries
    products = [op for op in _operations(lowered) if op[0] == "stablehlo.dot_general"]
    assert not products, products
