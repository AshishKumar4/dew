"""The reverse of a hyper-connection's gated read in one pass (dew.nn.kernels.gated_read): interpreted and in
XLA's arithmetic against its float64 truth, at least as near it as XLA's own reverse of the read, and
compiled for the Blackwell GPUs a hyper-connected model's step runs on."""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from kernel_compile import lowered_for
from reference_error import assert_as_exact, assert_rows_near

from dew.nn import hyper_connections
from dew.nn.kernels import gated_read, generation
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.templates import assembled, compiling, refusals
from dew.nn.kernels.templates.gemm import wide

pytestmark = [pytest.mark.kernel, COMPILES_ON_CPU]


def _operands(lead, ways: int, width: int, dtype, *, other: bool):
    """A gated read's reverse's operands over `lead` tokens: its up product (`[..., ways * width]`, its wide
    matrix's runs), its streams, the read's cotangent and, where `other`, the streams' other cotangent."""
    rng = np.random.default_rng(ways * width)
    drawn = [rng.normal(size=(*lead, ways * width)) * 3, rng.normal(size=(*lead, ways, width)),
             rng.normal(size=(*lead, width)), *((rng.normal(size=(*lead, ways, width)),) if other else ())]
    return tuple(jnp.asarray(each, dtype) for each in drawn)


def _truth(up, streams, d_read, other=None):
    """The reverse's cotangents in NumPy float64, apart from the code under test: the up product's runs
    apart, each stream's `d / ways` times its streams and the logistic's slope, and times the logistic."""
    ways = streams.shape[-2]
    run = wide.run_columns(ways)
    *lead, width = d_read.shape
    held = np.asarray(up, np.float64).reshape(*lead, width // run, ways, run)
    gates = np.moveaxis(held, -2, -3).reshape(*lead, ways, width)
    logistic = 1 / (1 + np.exp(-gates))
    scaled = np.asarray(d_read, np.float64)[..., None, :] / ways
    d_gates = scaled * np.asarray(streams, np.float64) * logistic * (1 - logistic)
    d_up = np.moveaxis(d_gates.reshape(*lead, ways, width // run, run), -3, -2).reshape(up.shape)
    d_streams = scaled * logistic + (0 if other is None else np.asarray(other, np.float64))
    return d_up, d_streams


def _xla_reverse(up, streams, d_read, other=None):
    """XLA's reverse of the read itself (`hyper_connections._gated_read` of the up product's runs apart),
    the streams' other cotangent added after it."""
    ways = streams.shape[-2]

    def read(up, streams):
        gates = jnp.concatenate(wide.deinterleaved(up, ways), axis=-1)
        return hyper_connections._gated_read(ways, gates, streams.reshape(*streams.shape[:-2], -1))

    d_up, d_streams = jax.vjp(read, up, streams)[1](d_read)
    d_streams = d_streams.reshape(streams.shape)
    return d_up, d_streams if other is None else d_streams + other


@pytest.mark.parametrize("walked", [True, False], ids=["interpreted", "XLA's arithmetic"])
@pytest.mark.parametrize(("lead", "ways", "width", "other"), [
    ((2, 8), 4, 256, True),  # four streams, the other cotangent added
    ((1031,), 4, 128, False),  # a prime count of tokens past the programs' rows: each its own mask
    ((3, 5), 2, 192, True),  # two streams, their runs 32 columns: a program's runs past the units
], ids=["four streams", "a prime count of tokens", "two streams"])
def test_a_gated_reads_reverse_holds_to_its_float64_truth(walked, lead, ways, width, other):
    """A gated read's reverse in fp32 (interpreted as a GPU's launch, or XLA's arithmetic of it, a CPU's):
    the up product's cotangent in its runs and the streams' within a float32 rounding of their float64
    truth, row by row, masked past the tokens and the runs a program reads."""
    operands = _operands(lead, ways, width, jnp.float32, other=other)
    with generation.assumed("sm90", interpreted=True):
        got = gated_read.read_reverse(*operands, interpret=True if walked else None)
    for found, truth in zip(got, _truth(*operands), strict=True):
        found = np.asarray(found, np.float64)
        assert_rows_near(found.reshape(-1, found.shape[-1]), truth.reshape(-1, truth.shape[-1]),
                         "read_reverse", scaled=2e-6)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize(("walked", "context"), [(True, True), (False, True), (False, False)],
                         ids=["interpreted", "XLA's arithmetic", "XLA's arithmetic outside its mesh"])
@pytest.mark.parametrize("split", [(("data",),) * 4, ((), ("data",), ("data",), ())],
                         ids=["every operand's tokens split",
                              "the up product and other cotangent replicated"])
def test_a_gated_reads_reverse_on_a_mesh_splitting_its_tokens_holds_to_its_float64_truth(walked, context,
                                                                                         split):
    """A gated read's reverse on two devices whose Explicit data axis splits its batch of tokens (each
    operand placed by its `split` entry: every one, or the streams and the read's cotangent alone, the up
    product and the other cotangent replicated): each device's launch reads its own rows
    (`gated_read._per_shard`), or XLA's arithmetic over the batch as the mesh places it, in the mesh's
    context or outside it (one token axis: no reshape moves a placement); both cotangents within a float32
    rounding of their float64 truth, each placed as its operand is, a replicated one's replicated."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    def held(spec) -> tuple:
        # A placement's entries, its trailing unsplit dimensions dropped.
        entries = tuple(spec)
        while entries and entries[-1] is None:
            entries = entries[:-1]
        return entries

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    operands = _operands((4, 8) if context else (32,), 4, 256, jnp.float32, other=True)
    placed = tuple(jax.device_put(each, NamedSharding(mesh, PartitionSpec(*entry)))
                   for each, entry in zip(operands, split, strict=True))
    with generation.assumed("sm90", interpreted=True), (
            jax.set_mesh(mesh) if context else contextlib.nullcontext()):
        got = gated_read.read_reverse(*placed, interpret=True if walked else None)
    for found, given in zip(got, placed[:2], strict=True):
        assert isinstance(found.sharding, NamedSharding) and isinstance(given.sharding, NamedSharding)
        assert held(found.sharding.spec) == held(given.sharding.spec), (found.sharding, given.sharding)
    for found, truth in zip(got, _truth(*operands), strict=True):
        found = np.asarray(found, np.float64)
        assert_rows_near(found.reshape(-1, found.shape[-1]), truth.reshape(-1, truth.shape[-1]),
                         "read_reverse", scaled=2e-6)


def _launch_rows(reverse, operands) -> set:
    """The rows each launch of `reverse` reads: its pallas call's first operand's leading extent, in any body
    of its program."""
    from jax.extend import core as jcore

    def found(jaxpr):
        for eqn in jaxpr.eqns:
            if eqn.primitive.name == "pallas_call":
                yield eqn.invars[0].aval.shape[0]
            for inner in jcore.jaxprs_in_params(eqn.params):
                yield from found(inner)

    return set(found(jax.make_jaxpr(reverse)(*operands).jaxpr))


@pytest.mark.parametrize("devices", [pytest.param(4, marks=pytest.mark.mesh(devices=4)),
                                     pytest.param(2, marks=pytest.mark.mesh(devices=2))],
                         ids=["beside an Auto axis in its mesh's context", "outside its mesh's context"])
def test_a_gated_reads_reverse_on_a_mesh_reads_each_devices_own_rows_by_their_placement(devices):
    """A gated read's reverse interpreted as a GPU's launch, its operands' 32 tokens split by an Explicit data
    axis of two and no logical axes named: beside an Auto tensor axis of two in its mesh's context, or on the
    data axis alone outside any mesh's context, each device's launch reads its own 16 rows, its map derived
    from the operands' placement (`norm_swiglu.whole_rows`, the Auto axis holding them whole; the mesh their
    type names, `sharding.typed_mesh`), where the Auto axis refused them and no context launched every
    row on each device (row 17873); both cotangents within a float32 rounding of their float64 truth, each
    placed as its operand is."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    auto = devices == 4
    mesh = Mesh(np.asarray(jax.devices()[:devices]).reshape((2, 2) if auto else (2,)),
                ("data", "tensor") if auto else ("data",),
                axis_types=(AxisType.Explicit, AxisType.Auto) if auto else (AxisType.Explicit,))
    operands = _operands((32,), 4, 256, jnp.float32, other=True)
    placed = tuple(jax.device_put(each, NamedSharding(mesh, PartitionSpec("data"))) for each in operands)
    reverse = functools.partial(gated_read.read_reverse, interpret=True)
    context = jax.set_mesh(mesh) if auto else contextlib.nullcontext()
    with generation.assumed("sm90", interpreted=True), context:
        rows = _launch_rows(reverse, placed)
        got = reverse(*placed)
    assert rows == {16}, rows
    for found in got:
        assert isinstance(found.sharding, NamedSharding) and tuple(found.sharding.spec)[:1] == ("data",), (
            found.sharding)
    for found, truth in zip(got, _truth(*operands), strict=True):
        found = np.asarray(found, np.float64)
        assert_rows_near(found.reshape(-1, found.shape[-1]), truth.reshape(-1, truth.shape[-1]),
                         "read_reverse", scaled=2e-6)


def test_a_bf16_gated_reads_reverse_is_as_exact_as_xlas_reverse_of_the_read():
    """A bf16 gated read's reverse (four streams of 256 over 128 tokens, the other cotangent added),
    interpreted: each cotangent rounded once from fp32, as near its float64 truth as XLA's reverse of the
    read itself (`_xla_reverse`, which rounds the gate, its product with the streams and each cotangent to
    bf16 apart), each draw's operands bf16."""
    def draw(seed: int) -> tuple:
        rng = np.random.default_rng(seed)
        return tuple(jnp.asarray(each, jnp.bfloat16) for each in (
            rng.normal(size=(128, 1024)) * 3, rng.normal(size=(128, 4, 256)), rng.normal(size=(128, 256)),
            rng.normal(size=(128, 4, 256))))

    with generation.assumed("sm90", interpreted=True):
        assert_as_exact(jax.jit(functools.partial(gated_read.read_reverse, interpret=True)),
                        jax.jit(_xla_reverse), draw, "gated read reverse", seeds=8)


@pytest.mark.parametrize("chip", ["sm100", "sm103"])
def test_a_hyper_connected_sites_read_reverse_compiles_unspilled_as_one_launch(chip):
    """A gated site's read reverse at a hyper-connected model's width (32768 tokens, four bf16 streams of
    2048, the up product's runs and the streams' other cotangent), compiled for a compile-only B200 and
    B300: one launch, its binary spilling nothing, no XLA fusion over the gate's `[32768, 8192]` beside it
    (the slope XLA's reverse saved in fp32 and read twice, row 17769)."""
    from test_lowering import _operations

    specs = (jax.ShapeDtypeStruct((32768, 8192), jnp.bfloat16),
             jax.ShapeDtypeStruct((32768, 4, 2048), jnp.bfloat16),
             jax.ShapeDtypeStruct((32768, 2048), jnp.bfloat16),
             jax.ShapeDtypeStruct((32768, 4, 2048), jnp.bfloat16))
    reverse = functools.partial(gated_read.read_reverse, interpret=False)
    with generation.assumed(chip), refusals.scope():
        def lower():
            return lowered_for(reverse, specs, chip)

        lowered = lower()
        calls = [call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True)]
        executable = compiling.compiled(lowered, relower=lower)
        assert not refusals.misses()
        binaries = assembled.binaries(executable)
    assert calls == ["gated_read_reverse"], calls
    assert not [(b.kernel, b.frame) for b in binaries if b.frame], binaries
    exponentials = [op for op in _operations(lowered)
                    if op[0] in ("stablehlo.exponential", "stablehlo.logistic")]
    assert not exponentials, exponentials
