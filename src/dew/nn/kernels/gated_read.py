"""The reverse of a hyper-connection's gated read (`hyper_connections._gated_read`: each of its `ways`
streams' normed rows gated by the logistic of its columns of the up projection, their mean over them), whose
forward the up projection's launch forms in its epilogue (`wide.Narrowed`), the up product its reverse's
residual laid as its wide matrix's columns are, each stream's runs taking turns (`wide.interleaved`).

XLA's reverse of the read saves the gate's slope in fp32 in the streams' layout, transposed out of the
interleaved runs, and reads it twice: once for the up product's cotangent, once for the streams' (summed with
the cotangent they take otherwise). A B300 site of 32768 tokens and four 2048-wide streams moved 6.17 GB so
(row 17769: the slope's 1.07 GB written and read twice). One launch here reads the up product, the streams,
the read's cotangent and the streams' other cotangent once each and writes the two cotangents once (2.82 GB):
each program a block of rows by a block of every stream's runs, each stream's gate and slope formed in fp32 in
registers (`precision.logistic_and_slope`), each cotangent rounded once."""

import contextlib
import dataclasses
import math
from typing import ClassVar

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import eval_jaxpr
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton

from dew.mesh import explicit_placement
from dew.nn.derivatives import Statement, bind
from dew.nn.kernels import formed_rows, generation, launches, norm_swiglu as norms, row_maps, selection
from dew.nn.kernels.generation import INHERENT, Choice
from dew.nn.kernels.selection import Kernel, Op, Requirement, select
from dew.nn.kernels.templates import outputs, rows as row_engine
from dew.nn.kernels.templates.gemm import wide
from dew.nn.precision import at_least_fp32, logistic_and_slope
from dew.nn.sharding import automatic_axes, manual_map, shard_shapes, spec_partitions, sums_first, typed_mesh

ROWS = 8
"""The rows a program reads."""
RUNS = 16
"""The runs of each stream a program reads: with `ROWS`, 2048 values a stream (`wide.run_columns` of four
streams 16 columns a run), sixteen a thread of its four warps."""


def native_supported() -> bool:
    """Whether the active target supports `read_reverse`'s native GPU Triton launch."""
    return generation.backend() == "gpu" and generation.triton_runs()


def portable_requested() -> bool:
    """An explicit choice of XLA for the stream read or its projection epilogue."""
    return (selection.forced(Choice.GATED_READ) == "xla"
            or selection.forced(Choice.GEMM_EPILOGUE) == "xla")


@dataclasses.dataclass(frozen=True)
class GatedReadCase:
    """The stream read's operands and the grid of an independent pointwise walk."""
    dtypes: tuple[np.dtype, ...]
    placed: bool
    grid: int


def _read_preferred(case: GatedReadCase) -> str:
    # An underfilled grid is cheaper beside the projection in the narrowed
    # epilogue. The separate walk avoids interleaving the wide residual.
    target = generation.gpu_target()
    return ("pallas" if target.tmem_columns and case.grid >= (target.multiprocessors or 1)
            and selection.forced(Choice.GEMM_EPILOGUE) is None else "xla")


GATED_READ = Op(Choice.GATED_READ, (
    Kernel[GatedReadCase]("pallas", (
        Requirement("capability", lambda case: row_engine.has_gpu_backend(),
                    "the stream read needs the GPU row backend", row=INHERENT),
        *norms._dtype_requirements("gated read", GatedReadCase),
        Requirement("placement", lambda case: case.placed,
                    "the read needs complete rows on each device", row=INHERENT),
        Requirement("rows", lambda case: case.grid > 0, "the read has no rows", row=INHERENT))),
    Kernel("xla", (), generic=True, portable=True)), _read_preferred)


def implementation(streams, ways: int, dtype, *, axes=None) -> str:
    """Choose between a row walk and the gate expression the GEMM epilogue can consume."""
    block = norms._blend_config(ways).block
    spec = row_maps.shard_spec(axes, streams)
    local = streams
    if spec is not None:
        # The launch owns whole rows on each device of this map.
        rows = spec_partitions(spec, streams.ndim)[:-1]
        with typed_mesh(streams):
            local, = shard_shapes((streams,), (jax.sharding.PartitionSpec(*rows, None),))
    grid = pl.cdiv(local.size // ways, block)
    dtypes = jnp.dtype(streams.dtype), jnp.dtype(streams.dtype if dtype is None else dtype)
    case = GatedReadCase(dtypes, norms.rows_placed((streams,), spec), grid)
    return select(GATED_READ, case).kernel


@dataclasses.dataclass(frozen=True)
class GatedReadRows(norms._Blends):
    """Both directions of a row read share the same stream layout."""
    ROWS: ClassVar[tuple[str, ...]] = ("up", "streams", "gradient", "sides")
    HOOKS: ClassVar[tuple[str, ...]] = ("hook",)

    def traced(self, name, value):
        return formed_rows.traced_cotangent(value) if name == "hook" else super().traced(name, value)

    def _fwd(self, up, streams, gradient=None, sides=(), *, size: int, forms: str, interpret: bool,
             config: norms.BlockConfig, hook=None, stored_as=(), return_residuals: bool = False):
        return _contiguous(up, streams, gradient, sides, ways=size, hook=hook, stored_as=stored_as,
                           forms=forms, interpret=interpret, config=config), None


_GATED_ROWS = GatedReadRows()


@sums_first
def read(up, streams, ways: int, portable, *, axes=None):
    """Read contiguous streams and differentiate their gates at the forward precision."""
    options = {"size": ways, "forms": generation.numerics().forms, "interpret": generation.backend() != "gpu"}

    def forward(streams, up):
        mean, = _GATED_ROWS(norms._by_rows(up), norms._by_rows(streams), **options)
        return mean.reshape(*up.shape[:-1], up.shape[-1] // ways), ()

    def backward(saved, operands, gradient, *, hook=None, stored_as=()):
        streams, up = operands
        if (gradient := norms._cotangent(gradient)) is None:
            gradient = jnp.zeros((*up.shape[:-1], up.shape[-1] // ways), jnp.result_type(streams, up))
        sides, form = (), None
        if hook is not None:
            if any(side.value.shape != streams.shape or tuple(side.axes) != tuple(range(streams.ndim))
                   for side in hook.sides):
                raise selection.KernelRefused(Choice.GATED_READ.value, "pallas", selection.Refusal(
                    "cotangent_side", "the consumers must read the same stream ranges"), iter(()))
            sides = tuple(norms._by_rows(side.value) for side in hook.sides)
            form = formed_rows.Cotangent(hook.fn, streams.dtype.name,
                                         tuple(side.value.dtype.name for side in hook.sides))
        dup, *made = _GATED_ROWS(norms._by_rows(up), norms._by_rows(streams), norms._by_rows(gradient), sides,
                                 hook=form, stored_as=tuple(stored_as), **options)
        restored = tuple(value.reshape(streams.shape) for value in made)
        dup = dup.reshape(up.shape)
        return (restored[0], dup) if hook is None else ((None, dup), restored)

    def meaning(streams, up):
        return portable(up, streams)

    reverse = norms._typed(backward, choice=Choice.GATED_READ)
    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=meaning),
                 norms._realized(forward, reverse, hooking=True))
    return norms._per_shard(local, axes, (streams, up), (False, False), whole=1)


def _tile(ways, *values):
    """One column range per stream, with the same rounding as the layer."""
    from dew.nn.activations import logistic

    pairs = zip(values[:ways], values[ways:], strict=True)
    products = [logistic(up) * stream for up, stream in pairs]
    dtype = products[0].dtype
    total = products[0].astype(at_least_fp32(dtype))
    for term in products[1:]:
        total = total + term.astype(total.dtype)
    return (total * (1 / ways)).astype(dtype)


def _contiguous(up, streams, gradient, sides, *, ways: int, hook, stored_as, forms, interpret, config):
    """Column-parallel gated read of adjacent stream ranges. Its pullback differentiates
    the same tile and writes consumers of the stream cotangent directly."""
    from dew.nn import programs

    reverse = gradient is not None
    given = (up, streams, gradient, *sides) if reverse else (up, streams)
    parts = (ways, ways, 1, *(ways for _ in sides)) if reverse else (ways, ways)
    written = stored_as if hook is not None else (streams.dtype,)
    output = (up.dtype, *written) if reverse else (jnp.result_type(up, streams),)
    ranges = (ways,) * len(output) if reverse else (1,)

    def evaluate(*values):
        def read(*inputs):
            return _tile(ways, *inputs)

        if not reverse:
            return (read(*values),)
        _, pull = jax.vjp(read, *values[:2 * ways])
        cotangents = pull(values[2 * ways])
        if hook is None:
            return cotangents
        extra = values[2 * ways + 1:]
        columns = tuple(extra[i:i + ways] for i in range(0, len(extra), ways))
        fused = formed_rows.streams_consumed(hook, parted=False, dstreams=cotangents[ways:],
                                             held=columns, dtype=streams.dtype)
        return (*cotangents[:ways], *(tile for group in fused for tile in group))

    def run(*values):
        # The portable logistic carries its declared derivative. Inline its
        # program so each backend lowers just the tile's arithmetic.
        with generation.run_precision(dataclasses.replace(generation.numerics(), forms=forms)):
            traced = jax.make_jaxpr(evaluate)(*(jax.ShapeDtypeStruct(v.shape, v.dtype) for v in values))
        flat, _, _ = programs.flattened(traced.jaxpr)
        return tuple(eval_jaxpr(flat, traced.consts, *values))

    return row_engine.pointwise(given, run, parts=parts, output_parts=ranges, dtypes=output,
                                name="gated_read_backward" if reverse else "gated_read_forward",
                                interpret=interpret, block=config.block, warps=config.warps)


@sums_first
def read_reverse(up: jax.Array, streams: jax.Array, d_read: jax.Array, other: jax.Array | None = None, *,
                 axes=None, interpret: bool | None = None) -> tuple[jax.Array, jax.Array]:
    """`(d_up, d_streams)`, the cotangents of `_gated_read(ways, up, streams)`'s operands given its read's
    cotangent `d_read`: `up` `[..., ways * width]` its wide matrix's runs (`wide.interleaved`: each stream's
    `wide.run_columns(ways)` columns a turn), `streams` `[..., ways, width]`, `d_read` `[..., width]`; the up
    product's cotangent in `up`'s dtype and runs, the streams' in theirs, `other` (`[..., ways, width]`, the
    cotangent the streams take otherwise) added where given:

        d_up_s = d_read streams_s s'(up_s) / ways,   d_streams_s = d_read s(up_s) / ways + other_s,

    `s` the one logistic and `s'` its slope as the run's numerics form it (`precision.logistic_and_slope`),
    each formed in fp32 and rounded once. A launch's on a GPU or interpreted (`interpret`), XLA's arithmetic
    of the same elsewhere (`_arithmetic`). On a mesh, the context's or, outside any, the one the streams'
    type places them on (`sharding.typed_mesh`), a launch reads each device's own rows (`_per_shard`:
    the rows the streams' logical `axes`, `[..., ways, width]`'s, and their own placement place, each Auto
    axis no axes name holding them whole); XLA's arithmetic runs over the mesh as it is; either way each
    cotangent placed as its operand's type places it (`mesh.explicit_placement`, its mesh with it: a
    replicated one's replicated)."""
    *lead, ways, width = streams.shape
    if up.shape != (*lead, ways * width) or d_read.shape != (*lead, width) or (
            other is not None and other.shape != streams.shape):
        raise ValueError(f"a gated read's reverse takes the up product [..., ways * width], its streams "
                         f"[..., ways, width] and the read's cotangent [..., width] of one rows, not "
                         f"{up.shape}, {streams.shape}, {d_read.shape}")
    walked = interpret is not None or native_supported()
    with typed_mesh(streams) if walked else contextlib.nullcontext():
        if walked and automatic_axes():
            found = _per_shard(up, streams, d_read, other, axes=axes, interpret=bool(interpret))
        else:
            found = _flat(up, streams, d_read, other, walked=walked, interpret=bool(interpret))
    placed = (explicit_placement(jax.typeof(up)), explicit_placement(jax.typeof(streams)))
    d_up, d_streams = (each if sharding is None else jax.sharding.reshard(each, sharding)
                       for each, sharding in zip(found, placed, strict=True))
    return d_up, d_streams


def _flat(up, streams, d_read, other, *, walked: bool, interpret: bool) -> tuple[jax.Array, jax.Array]:
    """`read_reverse` over its operands' rows flattened: a launch's (`walked`) or XLA's arithmetic, each
    cotangent laid back as its operand is."""
    *lead, ways, width = streams.shape
    rows = math.prod(lead)
    flat = (up.reshape(rows, ways * width), streams.reshape(rows, ways, width), d_read.reshape(rows, width),
            None if other is None else other.reshape(rows, ways, width))
    d_up, d_streams = _launched(*flat, interpret=interpret) if walked else _arithmetic(*flat)
    return d_up.reshape(up.shape), d_streams.reshape(streams.shape)


def _per_shard(up, streams, d_read, other, *, axes, interpret: bool) -> tuple[jax.Array, jax.Array]:
    """`read_reverse`'s launch on each shard's whole rows (`row_maps.whole_rows` of the streams: a split
    of a stream or its features moved onto their rows), the up product, the read's cotangent and the other
    cotangent placed as the streams' rows are."""
    from dew.nn.kernels.row_maps import whole_rows

    streams, entries, _ = whole_rows(streams, axes, 2)
    place = jax.sharding.PartitionSpec
    rowed, streamed = place(*entries, None), place(*entries, None, None)

    def local(up, streams, d_read, *rest):
        return _flat(up, streams, d_read, rest[0] if rest else None, walked=True, interpret=interpret)

    operands = (up, streams, d_read, *(() if other is None else (other,)))
    specs = (rowed, streamed, rowed, *(() if other is None else (streamed,)))
    d_up, d_streams = manual_map(local, specs, (rowed, streamed))(*operands)
    return d_up, d_streams


def _arithmetic(up, streams, d_read, other) -> tuple[jax.Array, jax.Array]:
    """`read_reverse` in XLA's arithmetic: the up product's runs apart (`wide.deinterleaved`), each stream's
    cotangents formed in fp32 and rounded once, the up product's interleaved back."""
    ways = streams.shape[-2]
    gates = jnp.stack(wide.deinterleaved(up, ways), axis=-2).astype(jnp.float32)
    gate, slope = logistic_and_slope(gates)
    scaled = d_read.astype(jnp.float32)[..., None, :] / ways
    d_gates = (scaled * streams.astype(jnp.float32) * slope).astype(up.dtype)
    d_streams = scaled * gate + (0.0 if other is None else other.astype(jnp.float32))
    return wide.interleaved(*(d_gates[..., way, :] for way in range(ways))), d_streams.astype(streams.dtype)


def _launched(up, streams, d_read, other, *, interpret: bool) -> tuple[jax.Array, jax.Array]:
    """`read_reverse` as one launch over `[rows, ...]` operands: a program `ROWS` rows by `RUNS` of every
    stream's runs, the up product read and its cotangent written as runs of its wide matrix (`[rows, units,
    ways, run]`, a free view), the streams', the read's and the other cotangent's at the same runs of their
    own layout (`[rows, ways, units, run]`, `[rows, units, run]`), masked past the rows and runs."""
    rows, ways, width = streams.shape
    run = wide.run_columns(ways)
    units = width // run
    viewed = (up.reshape(rows, units, ways, run), streams.reshape(rows, ways, units, run),
              d_read.reshape(rows, units, run),
              *(() if other is None else (other.reshape(rows, ways, units, run),)))

    def kernel(*refs):
        up_ref, streams_ref, read_ref, *rest = refs
        other_ref = rest[0] if other is not None else None
        d_up_ref, d_streams_ref = rest[-2:]
        row = pl.program_id(0) * ROWS + jnp.arange(ROWS)
        unit = pl.program_id(1) * RUNS + jnp.arange(RUNS)
        lane = jnp.arange(run)
        at, among, within = row[:, None, None], unit[None, :, None], lane[None, None, :]
        held = (row < rows)[:, None, None] & (unit < units)[None, :, None]
        scaled = triton.load(read_ref.at[at, among, within], mask=held, other=0).astype(jnp.float32) / ways
        for way in range(ways):
            # Its stream a traced index, as its rows are: an interpreted load reads no Python int's shape.
            stream = jnp.int32(way)
            gate, slope = logistic_and_slope(
                triton.load(up_ref.at[at, among, stream, within], mask=held, other=0).astype(jnp.float32))
            normed = triton.load(streams_ref.at[at, stream, among, within], mask=held, other=0)
            summed = scaled * gate
            if other_ref is not None:
                summed += triton.load(other_ref.at[at, stream, among, within], mask=held,
                                      other=0).astype(jnp.float32)
            triton.store(d_up_ref.at[at, among, stream, within],
                         (scaled * normed.astype(jnp.float32) * slope).astype(d_up_ref.dtype), mask=held)
            triton.store(d_streams_ref.at[at, stream, among, within], summed.astype(d_streams_ref.dtype),
                         mask=held)

    out_shape = (outputs.output(up.dtype, *(outputs.axis(viewed[0], axis) for axis in range(4))),
                 outputs.output(streams.dtype, *(outputs.axis(viewed[1], axis) for axis in range(4))))
    moved = sum(each.size * each.dtype.itemsize for each in (*viewed, up, streams))
    d_up, d_streams = launches.pallas_call(
        kernel, name="gated_read_reverse", grid=(pl.cdiv(rows, ROWS), pl.cdiv(units, RUNS)),
        out_shape=out_shape, interpret=interpret,
        compiler_params=triton.CompilerParams(num_warps=4, num_stages=1),
        cost_estimate=pl.CostEstimate(flops=0, transcendentals=2 * up.size, bytes_accessed=moved))(*viewed)
    return d_up.reshape(rows, ways * width), d_streams.reshape(rows, ways, width)
