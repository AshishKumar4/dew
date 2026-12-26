"""A hyper-connection's gated read (`hyper_connections._gated_read`: each of its `ways` streams' normed
rows gated by the logistic of its columns of the up projection, their mean over them) as Rime's launch each
way (`rime.gated_read`), beside the up projection; or XLA's arithmetic, which the up projection's launch
forms in its narrowed epilogue (`wide.Narrowed`).

XLA's reverse of the read saves the gate's slope in fp32 in the streams' layout and reads it twice: once
for the up product's cotangent, once for the streams'. A B300 site of 32768 tokens and four 2048-wide
streams moved 6.17 GB so (row 17769: the slope's 1.07 GB written and read twice). The launch reads the up
product, the streams and the read's cotangent once each and writes the two cotangents once, each stream's
gate and slope formed in fp32 in registers, each cotangent rounded once."""

import dataclasses
import math

import jax
import jax.numpy as jnp
import numpy as np

from dew._rime import composites, rows_dispatch as _rime_rows
from dew.nn.derivatives import Statement, bind
from dew.nn.kernels import generation, norm_swiglu as norms, row_maps, selection
from dew.nn.kernels.generation import INHERENT, Choice
from dew.nn.kernels.selection import Kernel, Op, Requirement, select
from dew.nn.sharding import shard_shapes, spec_partitions, sums_first, typed_mesh


def portable_requested() -> bool:
    """An explicit choice of XLA for the stream read or its projection epilogue."""
    return (selection.forced(Choice.GATED_READ) == "xla"
            or selection.forced(Choice.GEMM_EPILOGUE) == "xla")


@dataclasses.dataclass(frozen=True)
class GatedReadCase:
    """The stream read's dtypes (its streams', its up product's and its read's), whether each device holds
    whole rows, and the rows a device's launch reads (a program each)."""
    dtypes: tuple[np.dtype, ...]
    placed: bool
    rows: int
    ways: int


def _read_preferred(case: GatedReadCase) -> str:
    # An underfilled launch is cheaper beside the projection in the narrowed epilogue; a launch filling
    # a Blackwell device's multiprocessors avoids interleaving the wide residual.
    target = generation.gpu_target()
    return ("rime" if _rime_rows.target_sm() is not None and target.tmem_columns
            and case.rows >= (target.multiprocessors or 1)
            and selection.forced(Choice.GEMM_EPILOGUE) is None else "xla")


def _planned(case: GatedReadCase, sm: str) -> bool:
    tags = tuple(_rime_rows.io_dtype_tag(dtype) for dtype in case.dtypes)
    return None not in tags and _rime_rows.gated_read_planned(sm, *tags, case.ways)


RIME_GATED_READ = _rime_rows.rime_kernel((
    *norms._dtype_requirements("gated read", GatedReadCase),
    Requirement("placement", lambda case: case.placed, "the read needs complete rows on each device",
                row=INHERENT),
    Requirement("rows", lambda case: case.rows > 0, "the read has no rows", row=INHERENT)),
    _planned, lambda case: f"rime.gated_read's planner declines {case.ways} streams of {case.dtypes}")

GATED_READ = Op(Choice.GATED_READ, (RIME_GATED_READ, Kernel("xla", (), generic=True, portable=True)),
                _read_preferred)


def implementation(streams, ways: int, dtype, *, axes=None) -> str:
    """Choose between Rime's read and the gate expression the GEMM epilogue can consume: `streams`
    `[..., ways * width]`, the up product in `dtype` (the streams' where None)."""
    spec = row_maps.shard_spec(axes, streams)
    local = streams
    if spec is not None:
        # The launch owns whole rows on each device of this map.
        rows = spec_partitions(spec, streams.ndim)[:-1]
        with typed_mesh(streams):
            local, = shard_shapes((streams,), (jax.sharding.PartitionSpec(*rows, None),))
    up = jnp.dtype(streams.dtype if dtype is None else dtype)
    dtypes = jnp.dtype(streams.dtype), up, jnp.result_type(streams.dtype, up)
    case = GatedReadCase(dtypes, norms.rows_placed((streams,), spec), math.prod(local.shape[:-1]), ways)
    return select(GATED_READ, case).kernel


@sums_first
def read(up, streams, ways: int, portable, *, axes=None):
    """`portable(up, streams)`, the read of `streams` `[..., ways * width]` gated by `up` (each stream's
    columns apart), as Rime's launch each way on each device's whole rows (`norm_swiglu._per_shard`), its
    reverse forming the up product's and the streams' cotangents at the forward's numerics."""
    accurate = generation.numerics().forms == "accurate"

    def rows(value):  # each shard's `[..., C]` as the launch's `[rows, C]`
        return value.reshape(-1, value.shape[-1])

    def forward(streams, up):
        out = composites.gated_read(rows(up), rows(streams), ways=ways,
                                    out_dtype=jnp.result_type(up, streams), accurate=accurate)
        assert isinstance(out, jax.Array)
        return out.reshape(*up.shape[:-1], up.shape[-1] // ways), ()

    def backward(saved, operands, gradient):
        del saved
        streams, up = operands
        if (gradient := norms._cotangent(gradient)) is None:
            gradient = jnp.zeros((*up.shape[:-1], up.shape[-1] // ways), jnp.result_type(streams, up))
        d_up, d_streams = composites.gated_read(rows(up), rows(streams), rows(gradient), ways=ways,
                                                accurate=accurate)
        return d_streams.reshape(streams.shape), d_up.reshape(up.shape)

    def meaning(streams, up):
        return portable(up, streams)

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=meaning),
                 norms._realized(forward, norms._typed(backward)))
    return norms._per_shard(local, axes, (streams, up), (False, False), whole=1)
