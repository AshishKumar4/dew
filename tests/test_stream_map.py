"""The reverse of a hyper-connection's map of its streams in one pass over them (dew.nn.kernels.stream_map):
interpreted on Mosaic GPU's warpgroups against its float64 truth, on one device and a mesh splitting its
tokens, and compiled for the Blackwell GPUs a hyper-connected model's step runs on."""

import contextlib
import functools
import math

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


def _truth(streams, scaled, coeff, table):
    """The reverse's cotangents in NumPy float64, apart from the code under test: `scaled @ table + coeff *
    streams` and `scaled.T @ streams` over the flattened streams."""
    lead, (parts, width) = streams.shape[:-2], streams.shape[-2:]
    flat = np.asarray(streams, np.float64).reshape(-1, parts * width)
    weights = np.asarray(scaled, np.float64).reshape(flat.shape[0], -1)
    dstreams = weights @ np.asarray(table, np.float64) + np.asarray(coeff, np.float64).reshape(-1, 1) * flat
    return dstreams.reshape(*lead, parts, width), weights.T @ flat


def _held_to_truth(lead, parts: int, width: int, mixes: int, *, mesh=None, gradient: bool = True,
                   walked: bool = True, split: tuple = (("data",), ("data",), ("data",), ())):
    """The reverse interpreted on Mosaic GPU's warpgroups (`walked`; else XLA's arithmetic of it, a CPU's)
    (on `mesh` where given, each operand placed by its `split` entries: the tokens over its data axis), its
    streams' cotangent (in fp32) and, where `gradient`, the map's gradient held to their float64 truth
    (`_truth`) within a float32 sum's rounding, a row at a time; without it, no gradient made."""
    from jax.sharding import NamedSharding, PartitionSpec

    operands = _operands(lead, parts, width, mixes)

    def placed(x, entries: tuple):
        if mesh is None:
            return jnp.asarray(x)
        return jax.device_put(x, NamedSharding(mesh, PartitionSpec(*entries)))

    with generation.assumed("sm90", interpreted=True), (
            contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh)):
        dstreams, dtable = stream_map.mixes_reverse(
            *(placed(x, each) for x, each in zip(operands, split, strict=True)), dtype=jnp.float32,
            gradient=gradient, interpret=True if walked else None)
    truth = _truth(*operands)
    assert (dtable is None) == (not gradient), dtable
    for g, t in zip((dstreams, *((dtable,) if gradient else ())), truth, strict=False):
        g = np.asarray(g, np.float64)
        assert_rows_near(g.reshape(-1, g.shape[-1]), t.reshape(-1, t.shape[-1]), "mixes_reverse", scaled=2e-5)


@pytest.mark.parametrize(("lead", "parts", "width", "mixes"), [
    ((2, 8), 4, 256, 24),  # four streams, the map's 2 * 4 + 4 * 4 mixes: one share of the parts
    ((1031,), 4, 128, 24),  # a prime count of tokens past the programs: each program's own bound
    ((3, 5), 8, 128, 40),  # eight streams' table and gradient rows past the registers: parts in shares
    ((3, 5), 8, 128, 80),  # `HyperConnections(hc_mult=8)`'s 80 mixes: the cotangent and gradient walks apart
    ((3, 5), 10, 128, 120),  # `hc_mult=10`'s 120 mixes: each walk two passes of 60, the cotangent's chained
], ids=["four streams", "a prime count of tokens", "eight streams, parts in shares",
        "eight streams' 80 mixes", "ten streams' 120 mixes"])
def test_a_maps_reverse_holds_to_its_float64_truth(lead, parts, width, mixes):
    """A hyper-connection's map's reverse interpreted on Mosaic GPU's warpgroups: the streams' cotangent and
    the map's gradient within a float32 sum's rounding of their NumPy float64 truth, its parts in shares
    where their table and gradient rows fill a thread's registers, its cotangent and gradient walks apart
    where even a part's do, and each walk's mixes in passes where a pass of one part cannot hold them all
    (the cotangent's later passes adding to the fp32 sum before them, the last rounding it)."""
    _held_to_truth(lead, parts, width, mixes)


@pytest.mark.parametrize(("lead", "parts", "width", "mixes"), [
    ((2, 8), 4, 256, 24),  # one pass, which would make both
    ((3, 5), 8, 128, 80),  # the cotangent's and the gradient's walks apart
], ids=["four streams", "eight streams' 80 mixes"])
def test_a_maps_reverse_along_its_streams_alone_makes_their_cotangent_and_no_gradient(lead, parts, width,
                                                                                      mixes):
    """A map's reverse taken along its streams alone (`gradient=False`: a frozen map's): its streams'
    cotangent within a float32 sum's rounding of its float64 truth, and no gradient of the map."""
    _held_to_truth(lead, parts, width, mixes, gradient=False)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("walked", "split"), [
    (True, (("data",), ("data",), ("data",), ())), (False, (("data",), ("data",), ("data",), ())),
    (False, ((), ("data",), ("data",), ())), (False, ((None, None, None, "data"), (), (), ()))],
    ids=["walked", "XLA's arithmetic", "XLA's arithmetic, its cotangents alone split",
         "XLA's arithmetic, the streams' features split"])
def test_a_maps_reverse_on_a_mesh_splitting_its_tokens_holds_to_its_float64_truth(walked, split):
    """A map's reverse on two devices whose Explicit data axis splits its batch of tokens: each shard walks
    its own rows; or XLA's arithmetic over the batch as the mesh places it, the streams with their
    cotangents' scalars or whole beside them (no merge of a split batch with its sequence, which JAX
    refuses), or over the streams' split features (the map's gradient whole, no merge of its parts with its
    split features); the map's gradient summed over the shards, both within a float32 sum's rounding of the
    float64 truth."""
    from jax.sharding import AxisType, Mesh

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    _held_to_truth((4, 8), 4, 256, 24, mesh=mesh, walked=walked, split=split)


@pytest.mark.mesh(devices=4)
def test_a_maps_reverse_beside_an_auto_axis_walks_each_shards_rows_by_their_placement():
    """A map's reverse walked on four devices, an Explicit data axis of two splitting its batch of tokens
    beside an Auto tensor axis of two, no logical axes named: each shard walks its own rows as their
    placement places them (`norm_swiglu.whole_rows`, the Auto axis holding them whole), where the Auto axis
    refused them (row 17873); the map's gradient summed over the shards, both within a float32 sum's
    rounding of their float64 truth."""
    from jax.sharding import AxisType, Mesh

    mesh = Mesh(np.asarray(jax.devices()[:4]).reshape(2, 2), ("data", "tensor"),
                axis_types=(AxisType.Explicit, AxisType.Auto))
    _held_to_truth((4, 8), 4, 256, 24, mesh=mesh)


@pytest.mark.parametrize("chip", ["sm100", "sm103"])
@pytest.mark.parametrize(("streams", "mixes"), [(4, 24), (8, 80), (10, 120)],
                         ids=["four streams", "eight streams", "ten streams"])
def test_a_hyper_connected_models_map_reverse_compiles_unspilled(chip, streams, mixes):
    """A hyper-connected model's map's reverse at its width (32768 tokens, streams of 2048: four of them and
    their 24 mixes, `HyperConnections`' default, eight and their 80, or ten and their 120), bf16 streams,
    compiled for a compile-only B200 and B300: native walks lower without spills and with no wide XLA
    product over `[tokens, parts * width]`."""
    from test_lowering import _operations

    specs = (jax.ShapeDtypeStruct((32768, streams, 2048), jnp.bfloat16),
             jax.ShapeDtypeStruct((32768, mixes), jnp.float32), jax.ShapeDtypeStruct((32768,), jnp.float32),
             jax.ShapeDtypeStruct((mixes, streams * 2048), jnp.float32))
    reverse = functools.partial(stream_map.mixes_reverse, dtype=jnp.bfloat16)
    relower = functools.partial(lowered_for, reverse, specs, chip)
    with generation.assumed(chip), refusals.scope():
        lowered = relower()
        executable = compiling.compiled(lowered, relower=relower)
        assert not refusals.misses()
        binaries = assembled.binaries(executable)
    assert [call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True)]
    assert not [(b.kernel, b.frame) for b in binaries if b.frame], binaries
    products = [op for op in _operations(lowered) if op[0] == "stablehlo.dot_general"]
    assert not products, products


def test_fp16_map_reverse_keeps_portable_route_on_turing_and_matches_reference():
    """FP16 mHC map reverse (`stream_map.mixes_reverse` and `hyper_connections.stream_mixes`, row 17845): on
    Turing (`sm75`, no Mosaic warpgroup or Triton row backend), admission keeps the portable XLA arithmetic
    with zero native or Triton launches and matches portable and float64 references (while supported GPUs
    stay native above)."""
    import dew
    from dew.nn import hyper_connections
    from dew.nn.precision import FP32_SUMS

    operands = _operands((2, 8), 4, 256, 24, dtype=np.float32)
    fp16_ops = (jnp.asarray(operands[0], jnp.float16), jnp.asarray(operands[1], jnp.float32),
                jnp.asarray(operands[2], jnp.float32), jnp.asarray(operands[3], jnp.float32))
    specs = tuple(jax.ShapeDtypeStruct(each.shape, each.dtype) for each in fp16_ops)
    reverse = functools.partial(stream_map.mixes_reverse, dtype=jnp.float16)

    def mhc_bwd(streams, table, dy):
        _, pull = jax.vjp(lambda s, t: hyper_connections.stream_mixes(s, t, 1e-6), streams, table)
        return pull(dy)

    with generation.assumed("sm75"), jax.default_matmul_precision(FP32_SUMS):
        lowered = lowered_for(reverse, specs, "sm75")
        calls = kernel_calls(lowered, unrun=True)
        dstreams, dtable = jax.jit(reverse)(*fp16_ops)
        ref_streams, ref_table = jax.jit(
            functools.partial(stream_map._arithmetic, out=jnp.float16, gradient=True))(*fp16_ops)
        mhc_low = lowered_for(dew.jit(mhc_bwd), (specs[0], specs[3], specs[1]), "sm75")
        mhc_calls = kernel_calls(mhc_low, unrun=True)
    assert not calls and not mhc_calls, (calls, mhc_calls)
    assert dtable is not None and ref_table is not None
    np.testing.assert_array_equal(np.asarray(dstreams), np.asarray(ref_streams))
    np.testing.assert_array_equal(np.asarray(dtable), np.asarray(ref_table))
    truth_streams, truth_table = _truth(*(np.asarray(x) for x in fp16_ops))
    assert_rows_near(np.asarray(dstreams, np.float64).reshape(-1, 256),
                     truth_streams.reshape(-1, 256), "sm75 fp16 dstreams", scaled=5e-3)
    assert_rows_near(np.asarray(dtable, np.float64), truth_table, "sm75 fp16 dtable", scaled=2e-4)


@pytest.mark.parametrize(("streams", "mixes"), [(4, 24), (8, 80)], ids=["four streams", "eight streams"])
def test_a_hyper_connected_models_streams_only_map_reverse_writes_their_cotangent_alone(streams, mixes):
    """A hyper-connected model's map's reverse along its streams alone (`gradient=False`) at its width
    (32768 tokens, streams of 2048), compiled for a compile-only B300: native walk writes only the streams'
    bf16 cotangent (no partial rows of the map's gradient, nor any sum of them), its binary unspilled, and
    no gradient returned."""
    from jax._src import core as jax_core

    from dew.nn import programs

    specs = (jax.ShapeDtypeStruct((32768, streams, 2048), jnp.bfloat16),
             jax.ShapeDtypeStruct((32768, mixes), jnp.float32), jax.ShapeDtypeStruct((32768,), jnp.float32),
             jax.ShapeDtypeStruct((mixes, streams * 2048), jnp.float32))
    reverse = functools.partial(stream_map.mixes_reverse, dtype=jnp.bfloat16, gradient=False)
    with generation.assumed("sm103"), refusals.scope():
        dstreams, dtable = jax.eval_shape(reverse, *specs)
        traced = jax.make_jaxpr(reverse)(*specs)

        def lower():
            return lowered_for(reverse, specs, "sm103")

        lowered = lower()
        calls = [call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True)]
        binaries = assembled.binaries(compiling.compiled(lowered, relower=lower))
    assert (dstreams.shape, dstreams.dtype, dtable) == (specs[0].shape, jnp.bfloat16, None)
    written = [(math.prod(out.aval.shape), out.aval.dtype) for eqn in programs.equations(traced.jaxpr)
               if eqn.primitive in programs.NATIVE_KERNELS for out in eqn.outvars
               if isinstance(out.aval, jax_core.ShapedArray)]
    assert calls and written == [(32768 * streams * 2048, jnp.bfloat16)], (calls, written)
    assert not [(b.kernel, b.frame) for b in binaries if b.frame], binaries
