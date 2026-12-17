"""A depth read's sources scored and mixed in one pass over them (dew.nn.kernels.mixed_sources): interpreted
on Mosaic GPU's warpgroups against the read's float64 truth, forward and reverse, and compiled for the
Blackwell GPUs a looped model's reads run on."""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from kernel_compile import lowered_for
from reference_error import assert_rows_near

from dew.nn.kernels import generation, mixed_sources
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.templates import assembled, compiling, refusals

pytestmark = [pytest.mark.kernel, COMPILES_ON_CPU]

SOURCES, ROWS_R, WIDTH = 3, 2, 256
"""A read's sources, its table rows and its width: two column tiles of a warpgroup's 128 threads."""


def _operands(kind: str, lead=(2, 4, 2), width: int = WIDTH, *, stacked: bool = False, known: bool = True,
              valid: bool = False, shared: bool = False, dtype=np.float32):
    """A read's operands of `kind`, drawn so every share is far from its neighbours' rounding: sources over
    `lead` rows, row weights a batch row's (`[B, 1, 1, r]`, or every row's `[r]` where `shared`), its
    queries, starts, bias, identity table and valid sources."""
    rng = np.random.default_rng(len(kind))
    values = rng.normal(size=(*lead, SOURCES, width)).astype(dtype)
    sources = values if stacked else tuple(values[..., s, :] for s in range(SOURCES))
    at = rng.uniform(size=(ROWS_R,) if shared else (lead[0], 1, 1, ROWS_R)).astype(dtype)
    operands = {"queries": rng.normal(size=(ROWS_R, width)).astype(dtype) * 0.1,
                "known": rng.normal(size=(ROWS_R, SOURCES)).astype(dtype) if known else None,
                "valid": np.array([1.0, 0.0, 1.0], dtype) if valid else None}
    if kind in ("anchored", "mixture"):
        operands["starts"] = np.array([0.25, 0.5, 0.25], dtype)
    if kind == "anchored":
        operands["bias"] = rng.normal(size=(ROWS_R, SOURCES, width)).astype(dtype) * 0.1
    if kind == "rectified":
        operands["bias"] = rng.normal(size=(SOURCES, width)).astype(dtype) * 0.1
    return sources, at, operands


def _read(kind, sources, at, operands, *, stream: bool, normalize: bool, interpret):
    def read(sources, queries, starts, bias, known):
        given = dict(operands, queries=queries, starts=starts, bias=bias, known=known)
        return mixed_sources.mixed_sources(sources, at, kind=kind, norm_eps=1e-6, scaled=True,
                                           normalize_values=normalize, stream=stream, interpret=interpret,
                                           **given)
    return read


def _pulled(kind, sources, at, operands, *, stream, normalize, interpret, weighed: bool = False):
    """The read's outputs and every differentiable operand's cotangent at fixed output cotangents (its row
    weights' too where `weighed`)."""
    def read(at, *args):
        return _read(kind, args[0], at, operands, stream=stream, normalize=normalize,
                     interpret=interpret)(*args)

    args = (sources, operands["queries"], operands.get("starts"), operands.get("bias"), operands["known"])
    if weighed:
        out, pullback = jax.vjp(read, at, *args)
    else:
        out, pullback = jax.vjp(lambda *args: read(at, *args), *args)
    rng = np.random.default_rng(7)
    # Each cotangent placed as its output is (a shard's rows on a mesh).
    bars = tuple(jax.device_put(jnp.asarray(rng.normal(size=np.shape(o)), jnp.result_type(o)), o.sharding)
                 for o in out)
    return out, pullback(bars)


def _held_to_truth(kind, *, stream=False, normalize=False, valid=False, stacked=False, weighed=False,
                   lead=(2, 4, 2), width=WIDTH, shared=False, mesh=None):
    """The read interpreted on Mosaic GPU's warpgroups (on `mesh` where given, its sources' and row weights'
    batch rows split over its data axis, every table whole), its outputs and cotangents held to its float64
    truth (XLA's arithmetic on float64 operands) within a float32 sum's rounding, a row at a time."""
    from jax.sharding import NamedSharding, PartitionSpec

    sources, at, operands = _operands(kind, lead, width, stacked=stacked, valid=valid, shared=shared)
    settings = {"stream": stream, "normalize": normalize, "weighed": weighed}

    def placed(x, *, split: bool):
        if mesh is None:
            return jnp.asarray(x)
        return jax.device_put(x, NamedSharding(mesh, PartitionSpec("data" if split else None)))

    with generation.assumed("sm90", interpreted=True), (
            contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh)):
        got = _pulled(kind, jax.tree.map(lambda x: placed(x, split=True), sources),
                      placed(at, split=not shared),
                      jax.tree.map(lambda x: None if x is None else placed(x, split=False), operands),
                      interpret=True, **settings)
    with jax.enable_x64(new_val=True):
        wide = functools.partial(np.asarray, dtype=np.float64)
        truth = _pulled(kind, jax.tree.map(wide, sources), wide(at),
                        jax.tree.map(lambda x: None if x is None else wide(x), operands), interpret=None,
                        **settings)
    for g, t in zip(jax.tree.leaves(got), jax.tree.leaves(truth), strict=True):
        g, t = np.asarray(g, np.float64), np.asarray(t)
        rows_of = (lambda x: x.reshape(-1, x.shape[-1])) if t.ndim > 1 else (lambda x: x.reshape(-1, 1))
        assert_rows_near(rows_of(g), rows_of(t), kind, scaled=2e-5)


READS = {
    "anchored, its stream": {"kind": "anchored", "stream": True},
    "anchored, a source unread": {"kind": "anchored", "valid": True},
    "mixture, its stream": {"kind": "mixture", "stream": True},
    "softmax, normalized stacked sources": {"kind": "softmax", "normalize": True, "stacked": True},
    "softmax, stacked sources": {"kind": "softmax", "stacked": True},
    "rectified, normalized stacked sources": {"kind": "rectified", "normalize": True, "stacked": True},
    "rectified, a source unread": {"kind": "rectified", "valid": True},
    # A width no column tile divides takes the masked launch, its block of rows past the seven padded.
    "softmax, seven rows of a width of no whole tile": {"kind": "softmax", "lead": (7,), "width": 96,
                                                         "shared": True},
    # More rows than the warpgroups' programs, a prime count: the first programs walk one row more.
    "mixture, a prime count of rows past its programs": {"kind": "mixture", "lead": (1031,), "shared": True},
}


@pytest.mark.parametrize("case", list(READS))
def test_a_mixed_reads_forward_and_reverse_hold_to_its_float64_truth(case):
    """A read of three sources over a width of two column tiles (or a width of no whole one), its row
    weights a batch row's or every row's, interpreted on Mosaic GPU's warpgroups (or the masked launch): its
    mixture (and the stream its starts weigh), each source's cotangent and the queries', starts', bias's and
    identity table's within a float32 sum's rounding of the read's float64 truth (XLA's arithmetic on
    float64 operands); a source it does not read no term of any (`valid`)."""
    _held_to_truth(**READS[case])


@pytest.mark.mesh(devices=2)
def test_a_mixed_read_whose_rows_a_mesh_splits_holds_to_its_float64_truth_on_each_shard():
    """An anchored read with its stream and a source unread on two devices whose Explicit data axis splits
    its batch rows, the sources' and the row weights': each shard's walks read its own rows (`manual_map`),
    the tables whole on each, and its outputs and every cotangent, the tables' summed over the shards, within
    a float32 sum's rounding of the read's float64 truth."""
    from jax.sharding import AxisType, Mesh

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    _held_to_truth("anchored", stream=True, valid=True, mesh=mesh)


def test_a_mixed_reads_row_weights_take_their_cotangent_from_its_meaning():
    """A read differentiated in its row weights (which its walks form no cotangent of) takes every
    cotangent from its meaning's reverse, the row weights' among them, within a float32 sum's rounding of
    the read's float64 truth: bound to it, not refused, nor zero."""
    _held_to_truth("anchored", stream=True, weighed=True)


@pytest.mark.parametrize("chip", ["sm100", "sm103"])
def test_a_looped_models_anchored_read_compiles_unspilled_reading_each_source_once_a_pass(chip):
    """A looped model's anchored read at its widths (six sources of 2048, eight table rows, a batch row's
    weights, four streams a token), its forward and reverse compiled for a compile-only B200 and B300: four
    launches, the forward's sums and mixture and the reverse's, each source an operand of each once, none
    spilling a register."""
    lead, n, r, width = (2, 64, 4), 6, 8, 2048
    sources = tuple(jax.ShapeDtypeStruct((*lead, width), jnp.bfloat16) for _ in range(n))
    at = jax.ShapeDtypeStruct((lead[0], 1, 1, r), jnp.float32)
    tables = (jax.ShapeDtypeStruct((r, width), jnp.float32), jax.ShapeDtypeStruct((n,), jnp.float32),
              jax.ShapeDtypeStruct((r, n, width), jnp.float32), jax.ShapeDtypeStruct((r, n), jnp.float32))

    with generation.assumed(chip), refusals.scope():
        def lower():
            return lowered_for(_anchored_step, (sources, at, *tables), chip)

        lowered = lower()
        calls = sorted(call.name for call in kernel_calls(lowered, unrun=True)
                       if call.name.startswith("mixed_"))
        assert calls == sorted(LAUNCHES), calls
        executable = compiling.compiled(lowered, relower=lower)
        assert not refusals.misses()
        binaries = assembled.binaries(executable)
    spilled = {binary.kernel: (binary.registers, binary.frame)
               for binary in binaries if binary.kernel.startswith("mixed_")}
    assert len(spilled) == 4 and not any(bytes_ for _, bytes_ in spilled.values()), spilled


LAUNCHES = ("mixed_anchored_sums", "mixed_anchored", "mixed_anchored_reverse_sums", "mixed_anchored_reverse")
"""An anchored read's launches, its forward's and its reverse's: each a column walk of its sources."""


def _anchored_step(sources, at, queries, starts, bias, known, axes=None):
    """A looped model's anchored read with its stream and every cotangent of its operands, its rows placed by
    their logical `axes` where given."""
    def read(sources, queries, starts, bias, known):
        out, flowing = mixed_sources.mixed_sources(sources, at, queries, kind="anchored", starts=starts,
                                                   bias=bias, known=known, norm_eps=1e-6, scaled=True,
                                                   stream=True, axes=axes)
        return jnp.sum(out) + jnp.sum(flowing)
    return jax.value_and_grad(read, argnums=(0, 1, 2, 3, 4))(sources, queries, starts, bias, known)


def test_a_looped_models_anchored_read_on_a_data_and_fsdp_mesh_runs_each_shards_rows():
    """A looped model's anchored read compiled for a 2 x 2 data and fsdp mesh of compile-only B300s, its
    sources placed as a run places its residual stream (`sharding.residual_axes`: the batch over both axes,
    each row whole): its four launches each read a shard's rows, the tables whole on each, and no collective
    moves an operand's entries between devices (`sharded.MOVES`): the tables' gradients alone are summed
    across the shards."""
    from jax.sharding import PartitionSpec
    from kernel_compile import Expected
    from sharded import MOVES, collectives

    from dew.nn.sharding import residual_axes

    lead, n, r, width = (4, 64, 4), 6, 8, 2048
    sources = tuple(jax.ShapeDtypeStruct((*lead, width), jnp.bfloat16) for _ in range(n))
    at = jax.ShapeDtypeStruct((lead[0], 1, 1, r), jnp.float32)
    tables = (jax.ShapeDtypeStruct((r, width), jnp.float32), jax.ShapeDtypeStruct((n,), jnp.float32),
              jax.ShapeDtypeStruct((r, n, width), jnp.float32), jax.ShapeDtypeStruct((r, n), jnp.float32))
    rows = PartitionSpec(("data", "fsdp"))
    placed = Expected((("data", 2), ("fsdp", 2)), (rows, rows, None, None, None, None), frozenset())
    step = functools.partial(_anchored_step, axes=residual_axes(sources[0]))
    with generation.assumed("sm103"), refusals.scope():
        lowered = lowered_for(step, (sources, at, *tables), "sm103", placed)
        calls = [call for call in kernel_calls(lowered, unrun=True) if call.name.startswith("mixed_")]
        compiled = lowered.compile()
    assert sorted(call.name for call in calls) == sorted(LAUNCHES), [call.name for call in calls]
    # Each launch reads a shard's rows of each source, a quarter of the batch's.
    shard = (lead[0] // 4 * lead[1] * lead[2], width)
    assert all(call.operands[0] == shard for call in calls), [call.operands for call in calls]
    moved = [(op, shapes) for op, shapes in collectives(compiled) if op in MOVES]
    assert not moved, moved
