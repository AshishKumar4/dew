"""A depth read's sources scored and weighed in one pass over them (dew.nn.kernels.mixed_sources): interpreted
on Mosaic GPU's warpgroups against the read's float64 truth, forward and reverse, on one device and on a mesh,
and compiled for the Blackwell GPUs a looped model's reads run on."""

import contextlib
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from jax.core import ShapedArray
from jax.extend import core as jcore
from kernel_compile import lowered_for
from reference_error import assert_rows_near

from dew.nn.kernels import generation, mixed_sources
from dew.nn.kernels.lowered import kernel_calls, read_operations, typed
from dew.nn.kernels.templates import assembled, compiling, refusals

pytestmark = [pytest.mark.kernel, COMPILES_ON_CPU]

WIDTH = 256
"""A read's width: two column tiles of a warpgroup's 128 threads."""


def _operands(kind: str, lead=(2, 4, 2), width: int = WIDTH, *, sources: int = 3, rows: int = 2,
              known: bool = True, valid: bool = False, shared: bool = False, per_token: bool = False,
              partial: bool = False, dtype=np.float32):
    """A read's operands of `kind`, drawn so every share is far from its neighbours' rounding: `sources`
    sources over `lead` rows, row weights a batch row's (`[B, 1, ..., rows]`, every row's `[rows]` where
    `shared`, or each token's `[*lead, rows]` / `[*lead[:-1], 1, rows]` where `per_token`), its queries,
    starts, bias, identity table and valid sources (the second unread); its last source a stream's partial
    offset where `partial` (`mixed_sources.Partial`, its state and anchor)."""
    rng = np.random.default_rng(len(kind) + sources)
    values = tuple(rng.normal(size=(*lead, width)).astype(dtype) for _ in range(sources))
    if partial:
        anchor = rng.normal(size=(*lead, width)).astype(dtype)
        values = (*values[:-1], mixed_sources.Partial(values[-1] + anchor, anchor))
    at_shape = ((rows,) if shared else ((*lead[:-1], 1, rows) if len(lead) == 3 else (*lead, rows))
                if per_token else (lead[0], *(1,) * (len(lead) - 1), rows))
    at = rng.uniform(size=at_shape).astype(dtype)
    operands = {"queries": rng.normal(size=(rows, width)).astype(dtype) * 0.1,
                "starts": rng.uniform(size=(sources,)).astype(dtype),
                "known": rng.normal(size=(rows, sources)).astype(dtype) if known else None,
                "valid": (np.arange(sources) != 1).astype(dtype) if valid else None,
                "bias": (rng.normal(size=(rows, sources, width)).astype(dtype) * 0.1 if kind == "anchored"
                         else None)}
    return values, at, operands


def _read(kind, at, operands, *, stream: bool, interpret, axes=None, shifted: bool = False,
          copies: bool = False):
    def read(sources, queries, starts, bias, known):
        if copies:
            # Each table one copy a device, as a loop's passes hold its reads' (`sharding.as_replicas`).
            from dew.nn.sharding import as_replicas

            queries, bias, known = (None if table is None else as_replicas(table)
                                    for table in (queries, bias, known))
        given = dict(operands, queries=queries, starts=starts, bias=bias, known=known)
        return mixed_sources.mixed_sources(sources, at, kind=kind, norm_eps=1e-6, scaled=True, stream=stream,
                                           shifted=shifted, interpret=interpret, axes=axes, **given)
    return read


def _pulled(kind, sources, at, operands, *, stream, interpret, weighed: bool = False, shifted: bool = False,
            copies: bool = False, axes=None):
    """The read's outputs and every differentiable operand's cotangent at fixed output cotangents (its row
    weights' too where `weighed`), its tables one copy a device where `copies`, its sources' rows placed by
    their logical `axes` where given."""
    def read(at, *args):
        return _read(kind, at, operands, stream=stream, interpret=interpret, shifted=shifted,
                     copies=copies, axes=axes)(*args)

    args = (sources, operands["queries"], operands["starts"], operands["bias"], operands["known"])
    if weighed:
        out, pullback = jax.vjp(read, at, *args)
    else:
        out, pullback = jax.vjp(lambda *args: read(at, *args), *args)
    rng = np.random.default_rng(7)
    # Each cotangent placed as its output is (a shard's rows on a mesh).
    bars = tuple(jax.device_put(jnp.asarray(rng.normal(size=np.shape(o)), jnp.result_type(o)), o.sharding)
                 for o in out)
    return out, pullback(bars)


def _held_to_truth(kind, *, stream=False, valid=False, weighed=False, lead=(2, 4, 2), width=WIDTH, sources=3,
                   rows=2, shared=False, per_token=False, mesh=None, split=None, partial=False,
                   shifted=False, copies=False, axes=None):
    """The read interpreted on Mosaic GPU's warpgroups (on `mesh` where given, its sources split along their
    dimension `split` and its row weights along their batch rows, every table whole), its outputs and
    cotangents held to its float64 truth (XLA's arithmetic on float64 operands) within a float32 sum's
    rounding, a row at a time."""
    from jax.sharding import NamedSharding, PartitionSpec

    values, at, operands = _operands(kind, lead, width, sources=sources, rows=rows, valid=valid,
                                     shared=shared, per_token=per_token, partial=partial)
    settings = {"stream": stream, "weighed": weighed, "shifted": shifted}

    def placed(x, dimension: int | None):
        if mesh is None:
            return jnp.asarray(x)
        return jax.device_put(x, NamedSharding(mesh, PartitionSpec(*(
            "data" if axis == dimension else None for axis in range(np.ndim(x))))))

    with generation.assumed("sm90", interpreted=True), (
            contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh)):
        got = _pulled(kind, jax.tree.map(lambda value: placed(value, split), values),
                      placed(at, None if shared else 0),
                      {name: None if x is None else placed(x, None) for name, x in operands.items()},
                      interpret=True, copies=copies, axes=axes, **settings)
    with jax.enable_x64(new_val=True):
        wide = functools.partial(np.asarray, dtype=np.float64)
        truth = _pulled(kind, jax.tree.map(wide, values), wide(at),
                        {name: None if x is None else wide(x) for name, x in operands.items()},
                        interpret=None, **settings)
    for g, t in zip(jax.tree.leaves(got), jax.tree.leaves(truth), strict=True):
        g, t = np.asarray(g, np.float64), np.asarray(t)
        rows_of = (lambda x: x.reshape(-1, x.shape[-1])) if t.ndim > 1 else (lambda x: x.reshape(-1, 1))
        assert_rows_near(rows_of(g), rows_of(t), kind, scaled=2e-5)


READS = {
    "anchored, its stream": {"kind": "anchored", "stream": True},
    "anchored, a source unread": {"kind": "anchored", "valid": True},
    "mixture, its stream": {"kind": "mixture", "stream": True},
    # A width no column tile divides takes the masked launch, its block of rows past the seven padded.
    "anchored, seven rows of a width of no whole tile": {"kind": "anchored", "lead": (7,), "width": 96,
                                                          "shared": True},
    # More rows than the warpgroups' programs, a prime count: the first programs walk one row more.
    "mixture, a prime count of rows past its programs": {"kind": "mixture", "lead": (1031,), "shared": True},
    # A core read's seventeen sources of sixteen table rows: its walks take its sources a group at a time.
    "anchored, seventeen sources of sixteen table rows": {"kind": "anchored", "stream": True, "sources": 17,
                                                           "rows": 16, "lead": (2, 4)},
    # Wide tables: even one source's reverse holds them a share at a time, a mixture's at more rows.
    "anchored, sixty-four table rows": {"kind": "anchored", "stream": True, "rows": 64, "lead": (2, 4)},
    "mixture, ninety-six table rows": {"kind": "mixture", "rows": 96, "lead": (2, 4)},
    # A sub-block's read: its last source the stream's partial offset, formed in the walks; the stream handed
    # on shifted by the departure (its state's cotangent the shifted stream's and its offset's), or the
    # departure and the stream the adapters read, each in the state's dtype.
    "anchored, a partial offset shifting its stream": {"kind": "anchored", "partial": True, "shifted": True,
                                                        "valid": True},
    "anchored, a partial offset beside its stream": {"kind": "anchored", "partial": True, "stream": True},
    "mixture, a partial offset shifting its stream": {"kind": "mixture", "partial": True, "shifted": True},
    "anchored, a partial offset of sixty-four table rows shifting its stream": {
        "kind": "anchored", "partial": True, "shifted": True, "rows": 64, "lead": (2, 4)},
    "anchored, seventeen sources, the last a partial offset, shifting its stream": {
        "kind": "anchored", "partial": True, "shifted": True, "sources": 17, "rows": 16, "lead": (2, 4)},
    # Every row's weights (a pass's): forward and reverse each one row walk (`rows.row_walk`), a row's sums
    # together, the reverse's table gradients a program's sums in shared memory.
    "anchored, every row's weights, one walk each way": {"kind": "anchored", "shared": True, "lead": (9,)},
    "anchored, every row's weights, a partial offset shifting its stream": {
        "kind": "anchored", "partial": True, "shifted": True, "valid": True, "shared": True, "lead": (9,)},
    # Packed-document per-token weights (`R_a > r`): `_row_forward` mixes compact tables inside each tile
    # without materializing `[tokens, n, width]` (row 17767), both `wper == 1` and 4-stream `wper == 4`.
    "anchored, per-token weights, a partial offset shifting its stream": {
        "kind": "anchored", "partial": True, "shifted": True, "valid": True, "per_token": True,
        "lead": (9,), "rows": 3},
    "anchored, four-stream per-token weights, partial offset": {
        "kind": "anchored", "partial": True, "shifted": True, "per_token": True,
        "lead": (2, 5, 4), "rows": 3},
    "mixture, per-token weights, one row walk forward": {
        "kind": "mixture", "per_token": True, "lead": (9,), "rows": 3},
}


@pytest.mark.parametrize("case", list(READS))
def test_a_mixed_reads_forward_and_reverse_hold_to_its_float64_truth(case):
    """A read of its sources over a width of two column tiles (or a width of no whole one), its row weights a
    batch row's or every row's, interpreted on Mosaic GPU's warpgroups (or the masked launch): its departure
    (and the stream its starts weigh), each source's cotangent and the queries', starts', bias's and identity
    table's within a float32 sum's rounding of the read's float64 truth (XLA's arithmetic on float64
    operands); a source it does not read no term of any (`valid`); its sources and table rows a share at a
    time where a walk's tiles exceed a thread's registers (`_tiles`)."""
    _held_to_truth(**READS[case])


SPLITS = {"its batch rows split on an Explicit axis": (True, 0),
          "its features split on an Explicit axis": (True, 2),
          "its batch rows split on an automatic axis": (False, 0)}
"""A split read's meshes: its data axis Explicit or automatic, and the dimension of its sources it splits (on
an automatic axis by the rows' logical axes, which place a row kernel's operand there)."""




@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("axis", ["data", "sequence", "explicit data"])
def test_a_scalar_times_read_on_a_split_axis_mixes_its_knots_by_each_devices_tokens(axis):
    """A read whose time weighs every token alike (`at` `[knots]`) over 16 tokens an axis splits, 8 a
    device: two rows of 8 over an Auto data axis, one sequence of 16 over an Auto sequence axis, two rows of
    8 an Explicit data axis places, its knots' weights and tables whole on each. Its knots' and its bias's
    mixes are a decode step's few rows' own arithmetic (`mixed_sources._source_rows`: the rows a device
    holds of the sources as they are placed), whether flattened (its packed weights' one row of every token)
    or rank-preserved under the Explicit placement, where counting its packed weights' one row of every
    token, 16, or its flattened sources' one axis of rows, which places them as a batch's alone, or none
    under the Explicit one formed their product (row 19859); 32 tokens form it."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn import programs

    knots, width = 3, 64
    explicit = axis == "explicit data"
    mesh = Mesh(np.array(jax.devices()[:2]), (axis.split()[-1],),
                axis_types=(AxisType.Explicit if explicit else AxisType.Auto,))

    def mixed(tokens: int) -> int:
        """The products of the read's knots' weights (`[knots]`, packed `[1, knots]`) over `tokens` tokens."""
        lead = (1, tokens) if axis == "sequence" else (2, tokens // 2)
        placed = NamedSharding(mesh, PartitionSpec("data")) if explicit else None
        values = tuple(jax.ShapeDtypeStruct((*lead, width), jnp.float32, sharding=placed) for _ in range(3))
        traced = jax.make_jaxpr(lambda values, at, queries, bias: mixed_sources.portable_departure(
            values, (1.0, 0.5, 0.5), at, queries, bias=bias, norm_eps=1e-6, scaled=True)[0])(
            values, jax.ShapeDtypeStruct((knots,), jnp.float32),
            jax.ShapeDtypeStruct((knots, width), jnp.float32),
            jax.ShapeDtypeStruct((knots, 3, width), jnp.float32))
        return sum(eq.primitive.name == "dot_general" and isinstance(left := eq.invars[0].aval, ShapedArray)
                   and left.shape in ((knots,), (1, knots)) for eq in programs.equations(traced.jaxpr))

    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES), generation.assumed("sm80"):
        assert not mixed(16) and mixed(32)


@pytest.mark.mesh(devices=4)
def test_a_reads_shard_rows_are_read_from_its_sources_type_moving_none():
    """The rows each shard of a read's map holds (`mixed_sources.shard_rows`, what an adapted shift is sized
    by before its launch is chosen), over an Auto data axis beside an Explicit tensor axis splitting the
    features: two rows of 8 are 4 a shard, the batch split over data and the tensor split moved onto the
    tokens, as the map places them (`whole_rows`), read from the source's type, no reshard staged; the map's
    own placement moves the features."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn.kernels.row_maps import whole_rows
    from dew.nn.sharding import residual_axes

    mesh = Mesh(np.array(jax.devices()[:4]).reshape(2, 2), ("data", "tensor"),
                axis_types=(AxisType.Auto, AxisType.Explicit))
    source = jax.ShapeDtypeStruct((2, 8, 128), jnp.bfloat16,
                                  sharding=NamedSharding(mesh, PartitionSpec(None, None, "tensor")))
    axes, counted = residual_axes(source), []

    def reshards(program) -> int:
        return sum(eq.primitive.name == "reshard" for eq in program.eqns)

    with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
        sized = jax.make_jaxpr(lambda x: (counted.append(mixed_sources.shard_rows((x,), axes)), x)[1])(source)
        mapped = jax.make_jaxpr(lambda x: whole_rows(x, axes, 1)[0])(source)
    assert counted == [4] and not reshards(sized.jaxpr) and reshards(mapped.jaxpr), (counted, mapped)

@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("copies", [False, True], ids=["its tables whole", "its tables a copy a device"])
@pytest.mark.parametrize("split", list(SPLITS))
def test_a_mixed_read_on_a_split_mesh_holds_to_its_float64_truth_on_each_shards_whole_rows(split, copies):
    """An anchored read with its stream and a source unread on two devices whose data axis, Explicit or
    automatic, splits its sources' batch rows, or their features (moved onto the rows,
    `row_maps.whole_rows`), its row weights' batch rows: each shard's walks read whole rows of its own
    (`manual_map`), the tables whole on each or each device's own copy of them (`sharding.as_replicas`, a
    loop's passes' copies, row 19614), and its outputs (placed back as the sources were) and every cotangent,
    the tables' summed over the shards or the copies, within a float32 sum's rounding of the read's float64
    truth."""
    from jax.sharding import AxisType, Mesh

    from dew.nn.sharding import RESIDUAL

    explicit, dimension = SPLITS[split]
    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",),
                axis_types=(AxisType.Explicit if explicit else AxisType.Auto,))
    _held_to_truth("anchored", stream=True, valid=True, lead=(2, 4), mesh=mesh, split=dimension,
                   copies=copies, axes=None if explicit else RESIDUAL)


@pytest.mark.mesh(devices=2)
def test_per_token_fixed_scores_sum_their_queries_copies_gradients_once_a_program():
    """A read's fixed sources scored ahead under per-token weights (`batched_fixed_scores`), three of them,
    their rows split over an Explicit data axis and its queries held as one copy a device
    (`sharding.as_replicas`, as a loop's passes hold a read's tables): each source's row map reads its
    device's own copy, so its gradient, the copies' sum, holds to the whole queries' within a float32 sum's
    rounding and the program sums it over the devices once, where each source's map had summed the queries
    whole (row 19779)."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec
    from sharded import between_devices

    from dew.nn import attention_residuals
    from dew.nn.sharding import as_replicas
    from dew.telemetry.trace import collective

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    rng = np.random.default_rng(19779)
    sites, rows, width, rank = 4, 3, 64, 2
    queries = rng.normal(size=(sites, rows, width)).astype(np.float32) * 0.2
    adapters = (rng.normal(size=(sites, rows, width, rank)).astype(np.float32) * 0.1,
                rng.normal(size=(sites, rows, rank, width)).astype(np.float32) * 0.1)
    sources = tuple(rng.normal(size=(2, 6, width)).astype(np.float32) for _ in range(3))
    weights = rng.uniform(size=(2, 6, rows)).astype(np.float32)

    def loss(held, sources, weights, *, copies: bool):
        tables = attention_residuals.ReadTables(as_replicas(held) if copies else held, None, *map(
            jnp.asarray, adapters))
        scores = attention_residuals.batched_fixed_scores(tables, sources, weights, eps=1e-6, scaled=True)
        return jnp.sum(jnp.sin(scores))

    def rowed(x):
        return jax.device_put(x, NamedSharding(mesh, PartitionSpec("data")))

    with jax.set_mesh(mesh):
        arguments = (jnp.asarray(queries), tuple(map(rowed, sources)), rowed(weights))
        pulled = jax.jit(jax.grad(functools.partial(loss, copies=True)))
        compiled = pulled.lower(*arguments).compile()
        got = compiled(*arguments)
        whole = jax.jit(jax.grad(functools.partial(loss, copies=False)))(*arguments)
    assert_rows_near(np.asarray(got).reshape(-1, width), np.asarray(whole).reshape(-1, width),
                     "the queries' copies' gradient", scaled=2e-5)
    # Each moved operand of the queries' shape, an all-reduce combining several counted at each.
    summed = [op.op for op in between_devices(compiled) if not op.op.endswith("-done")
              and {collective(op.op), *map(collective, op.fused)} & {"all-reduce", "reduce-scatter"}
              for shape in op.shapes if tuple(shape) == queries.shape]
    assert len(summed) == 1, summed


WEIGHED = {
    "every row's weights, one row walk": {"kind": "anchored", "shared": True, "lead": (9,), "valid": True},
    "every row's weights, a partial offset shifting its stream": {
        "kind": "anchored", "partial": True, "shifted": True, "shared": True, "lead": (9,)},
    "a batch row's weights, its stream": {"kind": "anchored", "stream": True},
}


@pytest.mark.parametrize("case", list(WEIGHED))
def test_a_mixed_reads_row_weights_take_their_cotangent_beside_every_other(case):
    """A read differentiated in its row weights (a looped model's time reads' hat weights) beside every other
    operand: under every row's weights its row walk's reverse forms them, each table row's sums of the
    query's and bias's cotangents and the scores' against the known terms (row 17742: the whole reverse had
    been its meaning's); under a batch row's, its meaning's reverse (`mixed_sources._bound`); within a float32
    sum's rounding of the read's float64 truth."""
    _held_to_truth(**WEIGHED[case], weighed=True)


def _token_rowed_products(jaxpr, rows: int) -> list:
    """Every product (`dot_general`) of `jaxpr`, at any depth, whose result holds `rows` rows or more before
    its last axis: a product over the tokens' rows."""
    from dew.nn import programs as dew_programs

    return [aval.shape for eqn in dew_programs.equations(jaxpr) if eqn.primitive.name == "dot_general"
            for var in eqn.outvars
            if isinstance(aval := var.aval, ShapedArray) and int(np.prod(aval.shape[:-1])) >= rows]


def _mixed_meaning(values, at, queries, starts, bias, known):
    out, = mixed_sources.mixed_sources(values, at, queries, kind="anchored", starts=starts, bias=bias,
                                       known=known, norm_eps=1e-6, scaled=True)
    return jnp.sum(out)


def _adapted_inputs(values, at, queries, starts, bias, known):
    shares, normed = mixed_sources.adapter_inputs(values, at, queries, starts=starts, bias=bias, known=known,
                                                  norm_eps=1e-6, scaled=True, dtype=jnp.float32)
    return jnp.sum(jnp.sin(shares)) + jnp.sum(jnp.sin(normed))


MEANINGS = {"a mixed read's on a CPU": (_mixed_meaning, None),
            "an adapted read's inputs' reverse on a B300": (_adapted_inputs, "sm103")}
"""The reads whose meaning a step takes over a batch row's weights: a mixed read where its walks do not run
(`mixed_sources._reference`), its value and reverse both; an adapted read's inputs, their row walk's reverse
(`mixed_sources._adapted_reference`)."""


@pytest.mark.parametrize("path", list(MEANINGS))
def test_a_reads_meaning_forms_each_weight_rows_terms_once(path):
    """A read's meaning (`MEANINGS`) and its reverse over a batch row's weights, every operand the program's
    own: each weight row's query, known terms and bias formed once, by products over the weight rows alone,
    its rows reading them broadcast; no product over the tokens' rows (row 17674 review: the weights spread
    to every row contracted the tables at the tokens' count)."""
    loss, chip = MEANINGS[path]
    # More tokens than a table's features, so a table's own products ([D, r]) are no token's.
    lead = (8, 128)
    values, at, operands = _operands("anchored", lead=lead, width=256, sources=3)
    with contextlib.nullcontext() if chip is None else generation.assumed(chip):
        jaxpr = jax.make_jaxpr(jax.grad(loss, argnums=(0, 1, 2, 3, 4, 5)))(
            values, at, operands["queries"], operands["starts"], operands["bias"], operands["known"])
    rowed = _token_rowed_products(jaxpr.jaxpr, int(np.prod(lead)))
    assert not rowed, rowed


@pytest.mark.parametrize("path", ["its launch interpreted", "a B300's model read"])
def test_a_float64_reads_arithmetic_is_float64s_where_its_walks_run(path):
    """A float64 read of a stream's partial offset (a float64 model's under x64), shifting its stream, where
    its walks run: interpreted on Mosaic GPU's warpgroups, or a model's read as a B300 chooses it
    (`attention_residuals.anchored_departure`). Its walks load in float32, so it is XLA's arithmetic at its
    own width (`mixed_sources.walks`, row 17743): its shifted stream and every cotangent within float64's
    rounding of the formed read's."""
    from dew.nn import attention_residuals

    with jax.enable_x64(new_val=True):
        values, at, operands = _operands("anchored", known=False, valid=True, partial=True, dtype=np.float64)

        def read(values, queries, *, truth: bool):
            if path == "its launch interpreted" and not truth:
                given = dict(operands, queries=queries)
                out, = mixed_sources.mixed_sources(values, at, kind="anchored", norm_eps=1e-6, scaled=True,
                                                   shifted=True, interpret=True, **given)
            else:
                tables = attention_residuals.ReadTables(queries, jnp.asarray(operands["bias"]))
                with contextlib.nullcontext() if truth else generation.assumed("sm103"):
                    out = attention_residuals.anchored_departure(values, operands["starts"], at, tables,
                                                                 norm_eps=1e-6, valid=operands["valid"],
                                                                 state=values[-1].state)
            return jnp.sum(jnp.sin(out)), out

        found = {truth: jax.value_and_grad(functools.partial(read, truth=truth), argnums=(0, 1),
                                           has_aux=True)(values, jnp.asarray(operands["queries"]))
                 for truth in (False, True)}
    for got, want in zip(jax.tree.leaves(found[False]), jax.tree.leaves(found[True]), strict=True):
        assert got.dtype == want.dtype == jnp.float64, (got.dtype, want.dtype)
        assert_rows_near(np.reshape(got, (-1, np.shape(got)[-1] if np.ndim(got) else 1)),
                         np.reshape(want, (-1, np.shape(want)[-1] if np.ndim(want) else 1)), path,
                         scaled=1e-12)


def test_a_reads_shares_each_hold_every_walk_they_emit_within_a_threads_registers():
    """A read's shares of its sources and table rows (`mixed_sources._tiles`) sized for a B300 by every walk
    they emit (`walk_of`, here a register a table row and a source, its last source, a partial offset, two
    more): each share's walk within a thread's registers at its narrowest tile (`rows.column_tiles`), every
    source's every table row in one share (row 17745: sized by the first share alone, a B300's partial
    offset's took 240 registers of 239)."""
    from dew.nn.kernels.templates import rows

    with generation.assumed("sm103"):
        budget = rows.column_tiles()
    read = mixed_sources._Read("anchored", 4, 2 * budget, 2048, 1, 1e-6, scaled=True, stream=False,
                               device_rows=2048)

    def walk_of(tile) -> rows.ColumnWalk:
        partial = 2 if read.n - 1 in tile.sources else 0
        return rows.ColumnWalk(rowed=(1,) * (len(tile.sources) + partial), scalars=(len(tile.rows),),
                               tables=(), outputs=(), sums=0, accumulated=())

    with generation.assumed("sm103"):
        tiles = mixed_sources._tiles(read.n, read.r, walk_of)
    assert max(walk_of(tile).live for tile in tiles) <= budget, [walk_of(tile).live for tile in tiles]
    covered = sorted((s, row) for tile in tiles for s in tile.sources for row in tile.rows)
    assert covered == [(s, row) for s in range(read.n) for row in range(read.r)]


@pytest.mark.parametrize("path", ["meaning", "interpreted walks", "formed", "formed and adapted", "partial"])
def test_an_anchored_reads_valid_sources_take_no_cotangent(path):
    """An anchored read differentiated in the sources it reads (`valid`, a mask its scores read as `valid > 0`
    and its shares count so): no cotangent of it, exactly, on its meaning's path (a CPU's) and its walks'
    (interpreted), as a mask the walks form none of takes none; and through the public read
    (`attention_residuals.anchored_departure`) of formed sources, plain and adapted (XLA's arithmetic,
    `_formed_departure`), and of a stream's partial offset (row 17601: the shares' count summed the mask
    itself, so its meaning gave the mask the shares' cotangent)."""
    from dew.nn import attention_residuals

    values, at, operands = _operands("anchored", valid=True, partial=path == "partial")
    rng = np.random.default_rng(17601)
    rows, width = operands["queries"].shape
    adapters = ({"adapter_a": jnp.asarray(rng.normal(size=(rows, width, 4)) * 0.1, jnp.float32),
                 "adapter_b": jnp.asarray(rng.normal(size=(rows, 4, width)) * 0.1, jnp.float32)}
                if path == "formed and adapted" else {})
    tables = attention_residuals.ReadTables(jnp.asarray(operands["queries"]), jnp.asarray(operands["bias"]),
                                            **adapters)

    def read(valid):
        if path in ("meaning", "interpreted walks"):
            out, = mixed_sources.mixed_sources(values, at, kind="anchored", norm_eps=1e-6, scaled=True,
                                               interpret=None if path == "meaning" else True,
                                               **dict(operands, valid=valid))
        else:
            out = attention_residuals.anchored_departure(values, operands["starts"], at, tables,
                                                         norm_eps=1e-6, valid=valid)
        return jnp.sum(jnp.sin(out))

    cotangent = jax.grad(read)(jnp.asarray(operands["valid"]))
    np.testing.assert_array_equal(np.asarray(cotangent), np.zeros_like(operands["valid"]))


@pytest.mark.parametrize(("kind", "valid", "lead"), [("anchored", True, (9,)), ("mixture", False, (2, 4)),
                                               ("anchored", False, (1031,))],
                         ids=["anchored, a source unread", "mixture, a batch row's weights",
                              "anchored, a prime count of rows past its programs"])
def test_an_adapted_reads_inputs_hold_to_their_float64_truth(kind, valid, lead):
    """An adapted read's operands of its adapters' products (`mixed_sources.adapter_inputs`: each row's
    shares of its sources and its starts' stream RMS-normalized), one row walk interpreted on Mosaic GPU's
    warpgroups, its shares noted at each row: within a float32 sum's rounding of their float64 truth (XLA's
    arithmetic on float64 operands) and its own XLA arithmetic, its normalized stream in float32."""
    values, at, operands = _operands(kind, lead, valid=valid, shared=lead == (9,))
    given = {name: operands[name] for name in ("bias", "known", "valid") if operands[name] is not None}

    def inputs(values, at, operands, *, interpret):
        return mixed_sources.adapter_inputs(values, at, operands["queries"], starts=operands["starts"],
                                            norm_eps=1e-6, scaled=True, dtype=jnp.float32,
                                            interpret=interpret, **{name: operands[name] for name in given})

    with generation.assumed("sm90", interpreted=True):
        got = inputs(values, at, operands, interpret=True)
    meaning = inputs(values, at, operands, interpret=None)
    with jax.enable_x64(new_val=True):
        wide = functools.partial(np.asarray, dtype=np.float64)
        truth = inputs(tuple(map(wide, values)), wide(at),
                       {name: None if x is None else wide(x) for name, x in operands.items()}, interpret=None)
    for found in (got, meaning):
        for g, t in zip(found, truth, strict=True):
            g, t = np.asarray(g, np.float64), np.asarray(t)
            assert_rows_near(g.reshape(-1, g.shape[-1]), t.reshape(-1, t.shape[-1]), kind, scaled=2e-5)


@pytest.mark.parametrize("sources", [6, 17], ids=["six sources", "a core read's seventeen"])
def test_an_adapted_reads_inputs_compile_to_one_unspilled_launch(sources):
    """An adapted read's operands (`mixed_sources.adapter_inputs`) over a looped model's bf16 rows of 2048,
    compiled for a compile-only B300 (row 18759): runs factored tensor-core/XLA scoring without emitting slow
    scalar `mixed_anchored_adapted` row walks, spills zero registers, and avoids singleton-group scatters."""
    from dew.telemetry.instrumentation import hlo_instructions

    lead = (4, 1024)
    values, at, operands = _operands("anchored", lead=lead, width=2048, sources=sources)
    tables = (at, operands["queries"], operands["starts"], operands["bias"], operands["known"])
    specs = (tuple(jax.ShapeDtypeStruct(np.shape(v), jnp.bfloat16) for v in values),
             *(jax.ShapeDtypeStruct(np.shape(table), jnp.float32) for table in tables))

    def inputs(values, at, queries, starts, bias, known):
        return mixed_sources.adapter_inputs(values, at, queries, starts=starts, bias=bias, known=known,
                                            norm_eps=1e-6, scaled=True, dtype=jnp.bfloat16)

    with generation.assumed("sm103"), refusals.scope():
        lowered = lowered_for(inputs, specs, "sm103")
        raw_calls = {call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True)}
        executable = lowered.compile()
        binaries = assembled.binaries(executable)
    assert not any(name.startswith("mixed_anchored_adapted") for name in raw_calls), raw_calls
    assert not any(b.spills or b.frame for b in binaries), binaries
    wide_scatters = [inst for inst in hlo_instructions(executable).values()
                     if "scatter" in inst.op and len(inst.dims) >= 2 and inst.dims[-1] == 2048]
    assert not wide_scatters, wide_scatters


@pytest.mark.mesh(devices=2)
def test_an_adapted_reads_inputs_on_a_feature_split_mesh_keep_each_rows_sources_whole():
    """An adapted read's operands (`mixed_sources.adapter_inputs`) of 32 sources 32 wide on two devices whose
    Explicit data axis splits their features: its normalized stream placed back as the sources were, its
    features split, and its shares as their rows are, each row's sources whole, each by its role at the
    shard boundary, never its extent (row 17674 review: 32 sources of 32 features took the shares for
    features and split their sources); both within a float32 sum's rounding of their float64 truth."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    values, at, operands = _operands("anchored", lead=(2, 4), width=32, sources=32)

    def inputs(values, at, operands, *, interpret):
        return mixed_sources.adapter_inputs(values, at, operands["queries"], starts=operands["starts"],
                                            bias=operands["bias"], known=operands["known"], norm_eps=1e-6,
                                            scaled=True, dtype=jnp.float32, interpret=interpret)

    with generation.assumed("sm90", interpreted=True), jax.set_mesh(mesh):
        split = NamedSharding(mesh, PartitionSpec(None, None, "data"))
        shares, normed = inputs(tuple(jax.device_put(v, split) for v in values), jnp.asarray(at),
                                {name: None if x is None else jnp.asarray(x) for name, x in operands.items()},
                                interpret=True)
    assert isinstance(shares.sharding, NamedSharding) and isinstance(normed.sharding, NamedSharding)
    assert shares.sharding.spec[-1] is None and normed.sharding.spec[-1] == "data", (shares.sharding,
                                                                                     normed.sharding)
    with jax.enable_x64(new_val=True):
        wide = functools.partial(np.asarray, dtype=np.float64)
        truth = inputs(tuple(map(wide, values)), wide(at),
                       {name: None if x is None else wide(x) for name, x in operands.items()}, interpret=None)
    for got, want in zip((shares, normed), truth, strict=True):
        got, want = np.asarray(got, np.float64), np.asarray(want)
        assert_rows_near(got.reshape(-1, got.shape[-1]), want.reshape(-1, want.shape[-1]), "adapted",
                         scaled=2e-5)


def _anchored_step(sources, at, queries, starts, bias, known, axes=None):
    """A looped model's anchored read with its stream and every cotangent of its operands, its rows placed by
    their logical `axes` where given."""
    def read(sources, queries, starts, bias, known):
        out, flowing = mixed_sources.mixed_sources(sources, at, queries, kind="anchored", starts=starts,
                                                   bias=bias, known=known, norm_eps=1e-6, scaled=True,
                                                   stream=True, axes=axes)
        return jnp.sum(out) + jnp.sum(flowing)
    return jax.value_and_grad(read, argnums=(0, 1, 2, 3, 4))(sources, queries, starts, bias, known)


def _looped(lead: tuple, n: int, r: int, width: int = 2048) -> tuple:
    """A looped model's anchored read's operands: `n` bf16 sources at `lead`, a batch row's weights of `r`
    table rows, its queries, starts, bias and identity table."""
    return (tuple(jax.ShapeDtypeStruct((*lead, width), jnp.bfloat16) for _ in range(n)),
            jax.ShapeDtypeStruct((lead[0], 1, 1, r), jnp.float32),
            jax.ShapeDtypeStruct((r, width), jnp.float32),
            jax.ShapeDtypeStruct((n,), jnp.float32), jax.ShapeDtypeStruct((r, n, width), jnp.float32),
            jax.ShapeDtypeStruct((r, n), jnp.float32))


LAUNCHES = {"mixed_anchored_sums", "mixed_anchored", "mixed_anchored_reverse_sums", "mixed_anchored_reverse"}
"""An anchored read's launches, its forward's and its reverse's: each a column walk of its sources."""

ROW_LAUNCHES = {"mixed_anchored", "mixed_anchored_reverse_sums", "mixed_anchored_reverse"}
"""An anchored read's launches where a warpgroup walks its rows whole and it returns no stream: its forward
one row walk (`rows.row_walk`), its reverse's two column walks."""

SHARED_LAUNCHES = {"mixed_anchored", "mixed_anchored_reverse"}
"""An anchored read's launches under every row's weights (a pass's, a time's) where it returns no stream: its
forward and its reverse one row walk each."""


@pytest.mark.parametrize(("chip", "sources", "rows"), [("sm100", 6, 8), ("sm103", 6, 8), ("sm103", 17, 16),
                                                      ("sm103", 3, 64)],
                         ids=["a B200's six sources of eight rows", "a B300's six sources of eight rows",
                              "a B300's core read, seventeen sources of sixteen rows",
                              "a B300's three sources of sixty-four rows"])
def test_a_looped_models_anchored_read_compiles_unspilled_reading_each_source_once_a_pass(chip, sources,
                                                                                          rows):
    """A looped model's anchored read at its widths (sources of 2048, a batch row's weights, four streams a
    token): six sources of eight table rows, a core read's seventeen of sixteen (`ResidualReads(2,
    TimeReads(8, shortcut=True), core_read=True)` over sixteen layers) and a read of sixty-four
    (`TimeReads(32, shortcut=True)`), its forward and reverse compiled for a compile-only B200 and B300: its
    four walks, the wider ones' each a share of the sources and table rows at a time (`_tiles`), none
    spilling a register."""
    with generation.assumed(chip), refusals.scope():
        def lower():
            return lowered_for(_anchored_step, _looped((2, 64, 4), sources, rows), chip)

        lowered = lower()
        calls = [call for call in kernel_calls(lowered, unrun=True) if call.name.startswith("mixed_")]
        executable = compiling.compiled(lowered, relower=lower)
        assert not refusals.misses()
        binaries = assembled.binaries(executable)
    assert {call.name for call in calls} == LAUNCHES, [call.name for call in calls]
    # Every launch's binary, each tile's walk its own though they share a name.
    spilled = [(binary.kernel, binary.registers, binary.frame)
               for binary in binaries if binary.kernel.startswith("mixed_")]
    assert len(spilled) >= len(LAUNCHES) and not any(frame for _, _, frame in spilled), spilled


def _partial_reverse(lead: tuple, n: int, r: int, chip: str, *, shared: bool, weighed: bool):
    """A sub-block's read of `n` sources, its last the stream's partial offset, shifting its stream, at a
    looped model's widths (2048, four streams a token) under `r` table rows of every row's weights (`shared`)
    or a batch row's, differentiated in every operand (its row weights too where `weighed`), every operand
    the program's own, compiled for a compile-only `chip`: its executable and its mixed launches' (name,
    registers, frame, shared memory)."""
    leaves = tuple(jax.ShapeDtypeStruct((*lead, 2048), jnp.bfloat16) for _ in range(n + 1))
    specs = (leaves, jax.ShapeDtypeStruct((r,) if shared else (lead[0], 1, 1, r), jnp.float32),
             jax.ShapeDtypeStruct((r, 2048), jnp.float32), jax.ShapeDtypeStruct((n,), jnp.float32),
             jax.ShapeDtypeStruct((r, n, 2048), jnp.float32), jax.ShapeDtypeStruct((r, n), jnp.float32))

    def read(leaves, at, queries, starts, bias, known):
        values = (*leaves[:-2], mixed_sources.Partial(leaves[-2], leaves[-1]))
        out, = mixed_sources.mixed_sources(values, at, queries, kind="anchored", starts=starts, bias=bias,
                                           known=known, norm_eps=1e-6, scaled=True, shifted=True)
        return jnp.sum(out.astype(jnp.float32))

    with generation.assumed(chip), refusals.scope():
        executable = lowered_for(jax.grad(read, argnums=(0, 1, 2, 3, 4, 5) if weighed else (0, 2, 3, 4, 5)),
                                 specs, chip).compile()
        assert not refusals.misses()
        binaries = assembled.binaries(executable)
    return executable, sorted((b.kernel.split("__")[0], b.registers, b.frame, b.shared) for b in binaries
                              if b.kernel.startswith("mixed_"))


@pytest.mark.parametrize("chip", ["sm100", "sm103"], ids=["a B200's", "a B300's"])
def test_a_time_reads_reverse_in_its_row_weights_is_its_unweighed_row_walk(chip):
    """A time read's partial offset under every row's weights (`TimeReads(3)`: five sources and the offset)
    differentiated in its row weights (row 17742): its reverse the one row walk it takes unweighed, its
    registers, frame and shared memory unchanged (the weights' cotangent its sums against each table row),
    none spilling."""
    _, weighed = _partial_reverse((2, 64, 4), 6, 3, chip, shared=True, weighed=True)
    _, unweighed = _partial_reverse((2, 64, 4), 6, 3, chip, shared=True, weighed=False)
    assert "mixed_anchored_reverse" in {name for name, *_ in weighed}, weighed
    assert weighed == unweighed and not any(frame for _, _, frame, _ in weighed), (weighed, unweighed)


@pytest.mark.parametrize("chip", ["sm100", "sm103"], ids=["a B200's", "a B300's"])
def test_a_batch_rows_reverse_in_its_row_weights_holds_no_more_than_its_unweighed(chip):
    """Three sources and a partial offset of sixty-four table rows under a batch row's weights, differentiated
    in its row weights: no more temporaries than its reverse unweighed (row 17742's review: its column walks'
    table shares each formed the sources' fp32 cotangents whole, 54 MB against XLA's reverse of its meaning's
    7 MB, which it takes; row 17746: unified portable meaning keeps B300 temporaries below 10 MB rather than
    materializing 23.8 MB of 3D broadcast fusions), no launch spilling."""
    weighed, launched = _partial_reverse((2, 64, 4), 4, 64, chip, shared=False, weighed=True)
    unweighed, _ = _partial_reverse((2, 64, 4), 4, 64, chip, shared=False, weighed=False)
    held, given = (each.memory_analysis().temp_size_in_bytes for each in (weighed, unweighed))
    assert held <= given and held < 10 * 1024 * 1024, (held, given)
    assert not any(frame for _, _, frame, _ in launched), launched


@pytest.mark.parametrize(("chip", "rows", "adapted"),
                         [("sm100", 8, False), ("sm103", 8, False), ("sm103", 64, False),
                          ("sm103", 8, True), ("sm103", 64, True)],
                         ids=["a B200's eight rows", "a B300's eight rows", "a B300's sixty-four rows",
                              "a B300's adapted eight rows", "a B300's adapted sixty-four rows"])
def test_a_packed_per_token_row_forward_mixes_compact_tables_without_materializing_them(chip, rows, adapted):
    """Packed-document per-token weights (`12,288` local tokens, width `2,560`, 4 sources, `r` table rows)
    compiled for a compile-only B200/B300 (row 17767): unadapted `_row_forward` runs one unspilled row walk
    with `< 2 MiB` temp, and real adapted `anchored_departure` (`adapter_rank=4`, `[1, 12288, r]`) runs
    `mixed_anchored_adapted` + tensor-core `dew_gmm` (with packed `('whole', 'columns')` / `('whole', 'rows')`
    bias/shift epilogue, never `mixed_anchored_adapted_shift`) unspilled with `< 75 MiB` forward temp and
    bounded backward temp."""
    from dew.nn import attention_residuals
    from dew.nn.pass_rules import TimeReads

    tokens, n, width, rank = 12288, 4, 2560, 4
    active_rows = TimeReads(rows).active_rows
    leaves = tuple(jax.ShapeDtypeStruct((1, tokens, width), jnp.bfloat16) for _ in range(n + 1))
    specs = (leaves, jax.ShapeDtypeStruct((1, tokens, rows), jnp.float32),
             jax.ShapeDtypeStruct((rows, width), jnp.float32), jax.ShapeDtypeStruct((n,), jnp.float32),
             jax.ShapeDtypeStruct((rows, n, width), jnp.float32),
             jax.ShapeDtypeStruct((rows, width), jnp.float32),
             jax.ShapeDtypeStruct((n, width), jnp.float32),
             jax.ShapeDtypeStruct((rows, width, rank), jnp.bfloat16),
             jax.ShapeDtypeStruct((rows, rank, width), jnp.bfloat16))

    def forward(leaves, at, queries, starts, bias, identities, keys, adapter_a, adapter_b, *,
                active=active_rows):
        values = (*leaves[:-2], mixed_sources.Partial(leaves[-2], leaves[-1]))
        tables = attention_residuals.ReadTables(
            queries=queries, bias=bias, identities=identities, keys=keys,
            adapter_a=adapter_a if adapted else None, adapter_b=adapter_b if adapted else None)
        return attention_residuals.anchored_departure(
            values, starts, at, tables, norm_eps=1e-6, scaled=True, state=leaves[-2],
            active_rows=active)

    with generation.assumed(chip), refusals.scope():
        lowered = lowered_for(forward, specs, chip)
        raw_calls = kernel_calls(lowered, unrun=True)
        all_calls = [call.name.split("__")[0] for call in raw_calls]
        calls = [name for name in all_calls if name.startswith("mixed_")]
        executable = lowered.compile()
        assert not refusals.misses()
        binaries = [(b.kernel.split("__")[0], b.registers, b.spills, b.frame)
                    for b in assembled.binaries(executable)]
    sparse = adapted and rows == 64
    expected = (["mixed_anchored_shift"] if sparse
                else [] if adapted else ["mixed_anchored"])
    assert calls == expected, (calls, all_calls)
    if adapted:
        padded_k = ((rows * rank + 63) // 64) * 64
        if sparse:
            assert any(call.name.split("__")[0] == "dew_gmm"
                       and any(op[0][-1] == padded_k for op in call.signature[0])
                       and call.signature[1][0][1] == "f32"
                       for call in raw_calls), raw_calls
        else:
            assert any(call.name.split("__")[0] == "dew_gmm" and any(
                op[0] == (rows, tokens) for op in call.signature[0]) for call in raw_calls), raw_calls
        assert not any(name.startswith("mixed_anchored_adapted") for name in all_calls), all_calls
    assert binaries and not any(spills or frame for _, _, spills, frame in binaries), binaries
    temp = executable.memory_analysis().temp_size_in_bytes
    limit = (175 if sparse else 75 if adapted else 2) * 1024 * 1024
    assert temp < limit, (temp, limit)
    if adapted:
        def training_step(leaves, at, queries, starts, bias, identities, keys, adapter_a, adapter_b):
            def loss(leaves, at, queries, starts, bias, identities, keys, adapter_a, adapter_b):
                out = forward(leaves, at, queries, starts, bias, identities, keys, adapter_a, adapter_b)
                return jnp.sum(out.astype(jnp.float32)), out

            return jax.value_and_grad(loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8), has_aux=True)(
                leaves, at, queries, starts, bias, identities, keys, adapter_a, adapter_b)

        with (jax.default_matmul_precision("default"), generation.assumed(chip), refusals.scope(),
              generation.routes() as vag_routes):
            vag_lowered = lowered_for(training_step, specs, chip)
            vag_raw = kernel_calls(vag_lowered, unrun=True)
            vag_calls = {call.name.split("__")[0] for call in vag_raw}
            vag_exe = vag_lowered.compile()
            assert not refusals.misses()
            vag_bins = [(b.kernel.split("__")[0], b.registers, b.spills, b.frame)
                        for b in assembled.binaries(vag_exe)]
        want_vag = {"dew_gmm", "dew_tgmm"}
        if sparse:
            want_vag |= {"mixed_anchored_shift", "mixed_anchored_tile_betas",
                         "mixed_anchored_bgrad", "mixed_anchored_swgrad"}
        assert want_vag <= vag_calls, (vag_calls, list(vag_routes))
        assert "mixed_anchored_shift_reverse" not in vag_calls, vag_calls
        assert not any(name.startswith("mixed_anchored_adapted") for name in vag_calls), vag_calls
        # Qualify adapter dB launch at default precision: both matrix operands (`signature[0][1:3]`, after
        # stacked group tables) stay BF16 on tensor cores rather than promoting to FP32 / XLA (row 18028).
        assert any(call.name.split("__")[0] == "dew_tgmm"
                   and any(op[0][-1] == width for op in call.signature[1])
                   and call.signature[0][1][1] == "bf16" and call.signature[0][2][1] == "bf16"
                   for call in vag_raw), vag_raw
        assert vag_bins and not any(spills or frame for _, _, spills, frame in vag_bins), vag_bins
        vag_temp = vag_exe.memory_analysis().temp_size_in_bytes
        vag_limit = (860 if sparse else 760) * 1024 * 1024
        assert vag_temp < vag_limit, (vag_temp, vag_limit)
        if chip == "sm103" and sparse:
            _check_width576_sparse_fallback_avoided(training_step, forward, specs, n, rows, rank)
        elif chip == "sm103" and not sparse:
            _check_wave_tiled_pullback(forward, n, rows, width, rank)


def _row_trips(jaxpr, tile: int) -> list[int]:
    """The trip counts of the loops over `tile` rows a trip (`scan`s whose scanned operands lead with
    `tile` rows) in `jaxpr` and in every program in it but a kernel's (`pallas_call`, whose body walks its
    own tiles), at any depth."""
    found = []
    for eqn in jaxpr.eqns:
        if eqn.primitive.name == "scan":
            trips = eqn.params["length"]
            if any(isinstance(aval := var.aval, ShapedArray) and aval.shape[:2] == (trips, tile)
                   for var in eqn.invars):
                found.append(trips)
        if eqn.primitive.name != "pallas_call":
            for inner in jcore.jaxprs_in_params(eqn.params):
                found.extend(_row_trips(inner, tile))
    return found


def _check_wave_tiled_pullback(forward, n: int, rows: int, width: int, rank: int) -> None:
    """A read's rows are looped over a wave's tile a trip (`mixed_sources.row_tile`, rows 18794 and 19914):
    an H100's 8,192-token adapted read runs its reverse in two trips under per-token weights
    (`adapter_inputs`' pullback) and under a batch row's (the shift's), one of 4,096 tokens in none, and a
    B300's as an H100's; a tile of half an L2 partition, 64 to 128 rows on an H100, ran 64 trips a read,
    every kernel of a trip launched behind a host gap. A count of rows past whole tiles processes its tail
    through the shared pullback body without padding full inputs or cotangents, matching the reference."""
    from dew.nn import programs as dew_programs

    def adapted_loss(leaves, at, queries, starts, share_w, norm_w):
        values = (*leaves[:-2], mixed_sources.Partial(leaves[-2], leaves[-1]))
        shares, normed = mixed_sources.adapter_inputs(
            values, at, queries, starts=starts, norm_eps=1e-6, scaled=True, dtype=jnp.bfloat16)
        return jnp.sum(shares * share_w) + jnp.sum(normed.astype(jnp.float32) * norm_w)

    def shift_loss(*operands):
        return jnp.sum(forward(*operands, active=None).astype(jnp.float32))

    def trips(chip: str, tokens: int) -> tuple[list[int], list[int]]:
        leaves = tuple(jax.ShapeDtypeStruct((1, tokens, width), jnp.bfloat16) for _ in range(n + 1))
        table, starts = (jax.ShapeDtypeStruct((rows, width), jnp.float32),
                         jax.ShapeDtypeStruct((n,), jnp.float32))
        with generation.assumed(chip), refusals.scope():
            tile = mixed_sources.row_tile(1 << 20)
            read = jax.make_jaxpr(jax.value_and_grad(adapted_loss, argnums=(0, 1, 2, 3)))(
                leaves, jax.ShapeDtypeStruct((1, tokens, rows), jnp.float32), table, starts,
                jax.ShapeDtypeStruct((1, tokens, n), jnp.float32),
                jax.ShapeDtypeStruct((1, tokens, width), jnp.float32))
            shift = jax.make_jaxpr(jax.grad(shift_loss, argnums=tuple(range(9))))(
                leaves, jax.ShapeDtypeStruct((1, 1, rows), jnp.float32), table, starts,
                jax.ShapeDtypeStruct((rows, n, width), jnp.float32), table,
                jax.ShapeDtypeStruct((n, width), jnp.float32),
                jax.ShapeDtypeStruct((rows, width, rank), jnp.bfloat16),
                jax.ShapeDtypeStruct((rows, rank, width), jnp.bfloat16))
        return _row_trips(read.jaxpr, tile), _row_trips(shift.jaxpr, tile)

    long_read = trips("sm90", 8192)
    assert long_read[0] and long_read[1] and set(long_read[0]) | set(long_read[1]) == {2}, long_read
    assert trips("sm90", 4096) == ([], []) and trips("sm103", 8192) == long_read

    # Rows past a whole tile (a tail of 44 on sm103): no full operand padded, and parity with a nonuniform
    # share cotangent across sources so tail query and row-weight gradients are strictly nonzero.
    with generation.assumed("sm103"):
        tile_b300 = mixed_sources.row_tile(1 << 20)
        tail_rows = tile_b300 + 44
        jaxpr = jax.make_jaxpr(jax.value_and_grad(adapted_loss, argnums=(0, 1, 2, 3)))(
            tuple(jax.ShapeDtypeStruct((1, tail_rows, width), jnp.bfloat16) for _ in range(n + 1)),
            jax.ShapeDtypeStruct((1, tail_rows, rows), jnp.float32),
            jax.ShapeDtypeStruct((rows, width), jnp.float32), jax.ShapeDtypeStruct((n,), jnp.float32),
            jax.ShapeDtypeStruct((1, tail_rows, n), jnp.float32),
            jax.ShapeDtypeStruct((1, tail_rows, width), jnp.float32))
    full_pads = [
        var.aval.shape for eqn in dew_programs.equations(jaxpr)
        if eqn.primitive.name == "pad" for var in eqn.outvars
        if isinstance(var.aval, ShapedArray) and var.aval.ndim >= 2
        and var.aval.shape[-1] == width and var.aval.shape[0] >= tail_rows
    ]
    assert not full_pads, f"packed pullback padded full operands: {full_pads}"
    rng = np.random.default_rng(18794)
    leaves_np = tuple(jnp.asarray(rng.normal(size=(1, tail_rows, width)) * 0.2, jnp.bfloat16)
                      for _ in range(n + 1))
    at_np = jnp.asarray(rng.normal(size=(1, tail_rows, rows)) * 0.2, jnp.float32)
    q_np = jnp.asarray(rng.normal(size=(rows, width)) * 0.2, jnp.float32)
    starts_np = jnp.asarray(rng.uniform(0.5, 1.5, size=(n,)), jnp.float32)
    share_w_np = jnp.asarray(rng.normal(size=(1, tail_rows, n)), jnp.float32)
    norm_w_np = jnp.asarray(rng.normal(size=(1, tail_rows, width)) * 0.1, jnp.float32)

    def ref_loss(leaves, at, queries, starts, share_w, norm_w):
        values = (*leaves[:-2], mixed_sources.Partial(leaves[-2], leaves[-1]))
        flat_vals = tuple(
            mixed_sources.Partial(v.state.reshape(-1, width), v.anchor.reshape(-1, width))
            if isinstance(v, mixed_sources.Partial) else v.reshape(-1, width) for v in values)
        shares, normed, *_ = mixed_sources._factored_read(
            flat_vals, at.reshape(-1, rows), 1, queries, starts=starts, known=None, valid=None,
            norm_eps=1e-6, scaled=True, anchored=False, dtype=jnp.bfloat16,
            device_rows=mixed_sources._source_rows(values))
        assert normed is not None
        return (jnp.sum(shares * share_w.reshape(-1, n))
                + jnp.sum(normed.astype(jnp.float32) * norm_w.reshape(-1, width)))

    with generation.assumed("sm103"):
        got_val, got_grads = jax.jit(jax.value_and_grad(adapted_loss, argnums=(0, 1, 2, 3)))(
            leaves_np, at_np, q_np, starts_np, share_w_np, norm_w_np)
    ref_val, ref_grads = jax.jit(jax.value_and_grad(ref_loss, argnums=(0, 1, 2, 3)))(
        leaves_np, at_np, q_np, starts_np, share_w_np, norm_w_np)
    assert_rows_near(np.asarray([[got_val]], np.float64), np.asarray([[ref_val]], np.float64),
                     "non-aligned tiled adapted_inputs value", scaled=2e-3)
    got_at_grad, got_q_grad = got_grads[1], got_grads[2]
    tail_at = np.asarray(got_at_grad[:, tile_b300:], np.float64).reshape(-1, rows)
    q_arr = np.asarray(got_q_grad, np.float64)
    with pytest.raises(AssertionError):
        assert_rows_near(np.zeros_like(tail_at), tail_at, "nonzero tail at gradient", scaled=1e-3)
    with pytest.raises(AssertionError):
        assert_rows_near(np.zeros_like(q_arr), q_arr, "nonzero query gradient", scaled=1e-3)
    for got, ref in zip(jax.tree.leaves(got_grads), jax.tree.leaves(ref_grads), strict=True):
        g, r = np.asarray(got, np.float64), np.asarray(ref, np.float64)
        assert_rows_near(g.reshape(-1, g.shape[-1]), r.reshape(-1, r.shape[-1]),
                         "non-aligned tiled adapted_inputs pullback",
                         scaled=1e-2 if got.dtype == jnp.bfloat16 else 1e-4)


def _check_width576_sparse_fallback_avoided(training_step, forward, specs, n: int, rows: int,
                                            rank: int) -> None:
    """Width 576 is not divisible by warpgroup row-walk tile widths, so 64-knot packed adapted reads stay
    on one fused whole-axis `dew_gmm` epilogue with BF16 `dew_tgmm` dB and zero spills instead of writing a
    wide FP32 intermediate and falling back to dense portable bias contractions (row 18031); unconstrained
    `active_rows=None` also stays fused on one `dew_gmm` epilogue (row 18029)."""
    with jax.default_matmul_precision("default"), generation.assumed("sm103"), refusals.scope():
        dense_low = lowered_for(functools.partial(forward, active=None), specs, "sm103")
        dense_calls = {call.name.split("__")[0] for call in kernel_calls(dense_low, unrun=True)}
    assert "mixed_anchored_shift" not in dense_calls and "dew_gmm" in dense_calls, dense_calls
    w576 = 576
    specs_576 = (
        tuple(jax.ShapeDtypeStruct((1, 2048, w576), jnp.bfloat16) for _ in range(n + 1)),
        jax.ShapeDtypeStruct((1, 2048, rows), jnp.float32),
        jax.ShapeDtypeStruct((rows, w576), jnp.float32),
        jax.ShapeDtypeStruct((n,), jnp.float32),
        jax.ShapeDtypeStruct((rows, n, w576), jnp.float32),
        jax.ShapeDtypeStruct((rows, w576), jnp.float32),
        jax.ShapeDtypeStruct((n, w576), jnp.float32),
        jax.ShapeDtypeStruct((rows, w576, rank), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, rank, w576), jnp.bfloat16),
    )
    with jax.default_matmul_precision("default"), generation.assumed("sm103"), refusals.scope():
        low576 = lowered_for(training_step, specs_576, "sm103")
        raw576 = kernel_calls(low576, unrun=True)
        calls576 = {call.name.split("__")[0] for call in raw576}
        exe576 = low576.compile()
        assert not refusals.misses()
        bins576 = [(b.kernel.split("__")[0], b.registers, b.spills, b.frame)
                   for b in assembled.binaries(exe576)]
    assert "mixed_anchored_shift" not in calls576, calls576
    assert any(call.name.split("__")[0] == "dew_gmm"
               and any(op[0] == (rows, 2048) for op in call.signature[0])
               for call in raw576), raw576
    assert any(call.name.split("__")[0] == "dew_tgmm"
               and any(op[0][-1] == w576 for op in call.signature[1])
               and call.signature[0][1][1] == "bf16" and call.signature[0][2][1] == "bf16"
               for call in raw576), raw576
    assert bins576 and not any(spills or frame for _, _, spills, frame in bins576), bins576
    _check_sparse_reverse_single_pass(rows)


def _check_sparse_reverse_single_pass(rows: int) -> None:
    """Rows 18799, 19479: 6-source, width-2560, 64-knot sparse packed `ResidualReads` reverse folds its knots
    once, in the shared source pullback's tile betas (`mixed_anchored_tile_betas`: one `TableMix.fold` in
    forward and one in reverse, never two in reverse, no `mixed_anchored_shift_reverse` walk), compiles
    unspilled on `sm103` with BF16 `dew_tgmm` dB, and matches float64 gradients."""
    from dew.nn import attention_residuals
    from dew.nn.kernels.templates import rows as row_templates

    tokens, n, width, rank = 4096, 6, 2560, 8
    specs_6 = (
        tuple(jax.ShapeDtypeStruct((1, tokens, width), jnp.bfloat16) for _ in range(n + 1)),
        jax.ShapeDtypeStruct((1, tokens, rows), jnp.float32),
        jax.ShapeDtypeStruct((rows, width), jnp.float32),
        jax.ShapeDtypeStruct((n,), jnp.float32),
        jax.ShapeDtypeStruct((rows, n, width), jnp.float32),
        jax.ShapeDtypeStruct((rows, width), jnp.float32),
        jax.ShapeDtypeStruct((n, width), jnp.float32),
        jax.ShapeDtypeStruct((rows, width, rank), jnp.bfloat16),
        jax.ShapeDtypeStruct((rows, rank, width), jnp.bfloat16),
    )

    def sparse_step(leaves, at, queries, starts, bias, identities, keys, adapter_a, adapter_b):
        def loss(leaves, at, queries, starts, bias, identities, keys, adapter_a, adapter_b):
            values = (*leaves[:-2], mixed_sources.Partial(leaves[-2], leaves[-1]))
            tables = attention_residuals.ReadTables(
                queries=queries, bias=bias, identities=identities, keys=keys,
                adapter_a=adapter_a, adapter_b=adapter_b)
            out = attention_residuals.anchored_departure(
                values, starts, at, tables, norm_eps=1e-6, scaled=True, state=leaves[-2], active_rows=2)
            return jnp.sum(out.astype(jnp.float32)), out

        return jax.value_and_grad(loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8), has_aux=True)(
            leaves, at, queries, starts, bias, identities, keys, adapter_a, adapter_b)

    # Each reverse knot walk's folds, counted as its tile betas trace (one walk a traced tile body).
    reverse_folds: list[int] = []
    in_reverse = False
    real_fold = row_templates.TableMix.fold
    real_row_walk = row_templates.row_walk

    def counting_row_walk(*args, **kwargs):
        nonlocal in_reverse
        if kwargs.get("name") != "mixed_anchored_tile_betas":
            return real_row_walk(*args, **kwargs)
        reverse_folds.append(0)
        prev, in_reverse = in_reverse, True
        try:
            return real_row_walk(*args, **kwargs)
        finally:
            in_reverse = prev

    def counting_fold(self, initial, body):
        if in_reverse:
            reverse_folds[-1] += 1
        return real_fold(self, initial, body)

    with (jax.default_matmul_precision("default"), generation.assumed("sm103"), refusals.scope(),
          pytest.MonkeyPatch.context() as mp):
        mp.setattr(row_templates, "row_walk", counting_row_walk)
        mp.setattr(row_templates.TableMix, "fold", counting_fold)
        jax.make_jaxpr(sparse_step)(*specs_6)
    assert reverse_folds and all(folds == 1 for folds in reverse_folds), reverse_folds
    with jax.default_matmul_precision("default"), generation.assumed("sm103"), refusals.scope():
        low = lowered_for(sparse_step, specs_6, "sm103")
        raw = kernel_calls(low, unrun=True)
        exe = low.compile()
        assert not refusals.misses()
        bins = [(b.kernel.split("__")[0], b.registers, b.spills, b.frame) for b in assembled.binaries(exe)]
    names = {call.name.split("__")[0] for call in raw}
    assert {"mixed_anchored_shift", "mixed_anchored_tile_betas", "dew_gmm", "dew_tgmm"} <= names, names
    assert "mixed_anchored_shift_reverse" not in names, names
    assert any(call.name.split("__")[0] == "dew_tgmm"
               and any(op[0][-1] == width for op in call.signature[1])
               and call.signature[0][1][1] == "bf16" and call.signature[0][2][1] == "bf16"
               for call in raw), raw
    assert bins and not any(spills or frame for _, _, spills, frame in bins), bins
    _check_sparse_reverse_parity(n)


def _check_sparse_reverse_parity(n: int) -> None:
    """Composed multi-tile gradient parity (`width=256`, `n` sources with `Partial`, `interpret=True`)."""
    from dew.nn import attention_residuals
    from dew.nn.kernels import generation
    from dew.nn.pass_rules import knot_weights

    rng = np.random.default_rng(18799)
    small_w, small_r, small_t = 256, 8, 12
    leaves_np = tuple(rng.normal(size=(1, small_t, small_w)).astype(np.float32) * 0.2 for _ in range(n + 1))
    at_np = np.asarray(knot_weights(rng.uniform(0.0, 1.0, size=(1, small_t)).astype(np.float32), small_r),
                       dtype=np.float32)
    starts_np = rng.uniform(0.5, 1.5, size=(n,)).astype(np.float32)
    q_np = rng.normal(size=(small_r, small_w)).astype(np.float32) * 0.2
    bias_np = rng.normal(size=(small_r, n, small_w)).astype(np.float32) * 0.2
    a_np = rng.normal(size=(small_r, small_w, 4)).astype(np.float32) * 0.1
    b_np = rng.normal(size=(small_r, 4, small_w)).astype(np.float32) * 0.1

    def composed(leaves, at, queries, starts, bias, a_mat, b_mat):
        values = (*leaves[:-2], mixed_sources.Partial(leaves[-2], leaves[-1]))
        tables = attention_residuals.ReadTables(queries=queries, bias=bias, adapter_a=a_mat, adapter_b=b_mat)
        out = attention_residuals.anchored_departure(
            values, starts, at, tables, norm_eps=1e-6, scaled=True, state=leaves[-2], active_rows=2)
        return jnp.sum(jnp.sin(out.astype(jnp.float32)))

    with generation.assumed("sm103", interpreted=True):
        got_v, got_g = jax.value_and_grad(composed, argnums=(0, 1, 2, 3, 4, 5, 6))(
            tuple(map(jnp.asarray, leaves_np)), jnp.asarray(at_np), jnp.asarray(q_np),
            jnp.asarray(starts_np), jnp.asarray(bias_np), jnp.asarray(a_np), jnp.asarray(b_np))
    with jax.enable_x64(new_val=True):
        f64 = functools.partial(np.asarray, dtype=np.float64)
        ref_v, ref_g = jax.value_and_grad(composed, argnums=(0, 1, 2, 3, 4, 5, 6))(
            tuple(map(f64, leaves_np)), f64(at_np), f64(q_np), f64(starts_np), f64(bias_np), f64(a_np),
            f64(b_np))
    assert_rows_near(np.asarray([[got_v]], np.float64), np.asarray([[ref_v]], np.float64),
                     "single-pass 6-source sparse adapted value", scaled=1e-4)
    for got, ref in zip(jax.tree.leaves(got_g), jax.tree.leaves(ref_g), strict=True):
        g, r = np.asarray(got, np.float64), np.asarray(ref)
        assert_rows_near(g.reshape(-1, g.shape[-1]), r.reshape(-1, r.shape[-1]),
                         "single-pass 6-source sparse adapted reverse", scaled=1e-4)


def test_a_packed_anchored_departure_on_an_explicit_sequence_mesh_and_adapted_walk_hold_truth():
    """Whole-source anchored `anchored_departure` on an Explicit `('sequence', 2)` mesh (`P(None,
    'sequence', None)`) stays rank-preserving across unadapted and adapted reads (no unplaced flatten), and
    `_adapted_shift` with sparse `TimeReads` `knot_weights` (both `Partial` shifted state and
    `state=None`, anchored and mixture) matches its float64 meaning forward and backward."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.nn import attention_residuals
    from dew.nn.pass_rules import knot_weights

    rng = np.random.default_rng(17767)
    b, s, n, r, width, rank = 2, 8, 3, 8, 64, 4
    vals_np = tuple(rng.normal(size=(b, s, width)).astype(np.float32) * 0.3 for _ in range(n))
    anchor_np = rng.normal(size=(b, s, width)).astype(np.float32) * 0.2
    taus = rng.uniform(0.0, 1.0, size=(b, s)).astype(np.float32)
    at_np = np.asarray(knot_weights(taus, r), dtype=np.float32)
    starts_np = np.array([1.0, 0.7, 1.0], dtype=np.float32)
    queries_np = rng.normal(size=(r, width)).astype(np.float32) * 0.2
    bias_np = rng.normal(size=(r, n, width)).astype(np.float32) * 0.2
    adapter_a_np = rng.normal(size=(r, width, rank)).astype(np.float32) * 0.1
    adapter_b_np = rng.normal(size=(r, rank, width)).astype(np.float32) * 0.1

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("sequence",), axis_types=(AxisType.Explicit,))
    seq_spec = NamedSharding(mesh, PartitionSpec(None, "sequence", None))
    rep_spec = NamedSharding(mesh, PartitionSpec())

    def whole_loss(values, at, queries, bias, a, b_mat, *, adapted: bool):
        tables = attention_residuals.ReadTables(
            queries=queries, bias=bias, adapter_a=a if adapted else None,
            adapter_b=b_mat if adapted else None)
        out = attention_residuals.anchored_departure(
            values, jnp.asarray(starts_np), at, tables, norm_eps=1e-6, scaled=True, state=values[-1])
        return jnp.sum(jnp.sin(out.astype(jnp.float32))), out

    for adapted, vals_spec in ((False, seq_spec), (True, seq_spec), (False, rep_spec)):
        with jax.set_mesh(mesh):
            sharded_vals = tuple(jax.device_put(v, vals_spec) for v in vals_np)
            sharded_at = jax.device_put(at_np, seq_spec)
            (_, out), grads = jax.value_and_grad(
                functools.partial(whole_loss, adapted=adapted), argnums=(0, 1, 2, 3, 4, 5), has_aux=True)(
                sharded_vals, sharded_at, jax.device_put(queries_np, rep_spec),
                jax.device_put(bias_np, rep_spec), jax.device_put(adapter_a_np, rep_spec),
                jax.device_put(adapter_b_np, rep_spec))
        assert isinstance(out.sharding, NamedSharding) and out.sharding.spec == PartitionSpec(
            None, "sequence", None), out.sharding
        with jax.enable_x64(new_val=True):
            f64 = functools.partial(np.asarray, dtype=np.float64)
            (_, truth_out), truth_grads = jax.value_and_grad(
                functools.partial(whole_loss, adapted=adapted), argnums=(0, 1, 2, 3, 4, 5), has_aux=True)(
                tuple(map(f64, vals_np)), f64(at_np), f64(queries_np), f64(bias_np), f64(adapter_a_np),
                f64(adapter_b_np))
        for got, want in zip(jax.tree.leaves((out, grads)), jax.tree.leaves((truth_out, truth_grads)),
                             strict=True):
            g, t = np.asarray(got, np.float64), np.asarray(want)
            assert_rows_near(g.reshape(-1, g.shape[-1]), t.reshape(-1, t.shape[-1]),
                             f"explicit seq adapted={adapted} vals={vals_spec.spec}", scaled=5e-5)

    for anchored, shifted in ((True, True), (False, False)):
        def packed_loss(given, state, anchor, at, queries, bias, a, b_mat, *, interpret,
                        anchored=anchored, shifted=shifted):
            values = (*given, mixed_sources.Partial(state, anchor))
            tables = attention_residuals.ReadTables(
                queries=queries, bias=bias if anchored else None, adapter_a=a, adapter_b=b_mat)
            if interpret:
                out = attention_residuals._adapted_shift(
                    values, at, None, jnp.asarray(starts_np), tables, None,
                    norm_eps=1e-6, scaled=True, shifted_partial=shifted, interpret=True)
            else:
                formed = tuple(v.state - v.anchor if isinstance(v, mixed_sources.Partial) else v
                               for v in values)
                out = attention_residuals._formed_departure(
                    formed, jnp.asarray(starts_np), at, tables, norm_eps=1e-6, scaled=True)
                if shifted:
                    out = (state.astype(out.dtype) + out).astype(state.dtype)
            return jnp.sum(jnp.sin(out.astype(jnp.float32))), out

        from dew.nn.kernels import grouped_matmul, tuning

        with generation.assumed("sm90", interpreted=True), tuning.seen() as launches:
            (_, got_out), got_grads = jax.value_and_grad(
                functools.partial(packed_loss, interpret=True), argnums=(0, 1, 2, 3, 4, 5, 6, 7),
                has_aux=True)(tuple(jnp.asarray(v) for v in vals_np[:-1]), jnp.asarray(vals_np[-1]),
                              jnp.asarray(anchor_np), jnp.asarray(at_np), jnp.asarray(queries_np),
                              jnp.asarray(bias_np), jnp.asarray(adapter_a_np), jnp.asarray(adapter_b_np))
        assert any(isinstance(each.op, grouped_matmul.MosaicGmm) for each in launches), launches
        with jax.enable_x64(new_val=True):
            f64 = functools.partial(np.asarray, dtype=np.float64)
            (_, ref_out), ref_grads = jax.value_and_grad(
                functools.partial(packed_loss, interpret=False), argnums=(0, 1, 2, 3, 4, 5, 6, 7),
                has_aux=True)(tuple(map(f64, vals_np[:-1])), f64(vals_np[-1]), f64(anchor_np),
                              f64(at_np), f64(queries_np), f64(bias_np), f64(adapter_a_np),
                              f64(adapter_b_np))
        for got, want in zip(jax.tree.leaves((got_out, got_grads)), jax.tree.leaves((ref_out, ref_grads)),
                             strict=True):
            g, t = np.asarray(got, np.float64), np.asarray(want)
            assert_rows_near(g.reshape(-1, g.shape[-1]), t.reshape(-1, t.shape[-1]),
                             f"adapted packed anchored={anchored} shifted={shifted}", scaled=5e-5)
    _check_bf16_partial_and_sparse_wide_parity()
    _check_packed_adapted_documents_under_matmul_policies()


def _check_bf16_partial_and_sparse_wide_parity() -> None:
    """Verify BF16 `Partial(state, anchor)` offset parity in `_packed_shift` (rounded to BF16 before widening,
    matching `mixed_sources._taken`/`_whole`) and wide FP32 adapter intermediate parity in
    `_sparse_anchored_forward` for both `state=None` (FP32 output) and `state=bf16` (row 17943)."""
    from dew.nn import attention_residuals
    from dew.nn.kernels import adapted_read
    from dew.nn.pass_rules import PassReads, TimeReads, knot_weights

    assert PassReads(5).active_rows == 1
    assert TimeReads(64).active_rows == 2
    assert TimeReads(64, shortcut=True).active_rows == 4

    rng = np.random.default_rng(1794302)
    b, s, n, width, rank = 1, 16, 3, 64, 4
    bf16, f32 = jnp.bfloat16, jnp.float32
    vals_bf16 = tuple(jnp.asarray(rng.normal(size=(b, s, width)) * 0.25, bf16) for _ in range(n - 1))
    # Choose state and anchor whose exact FP32 difference differs materially from BF16 rounding
    # (bf16(128) - bf16(0.25) == 128.0 vs f32 127.75), so omitting `partial_offset` fails parity clearly.
    state_bf16 = jnp.asarray(128.0 + rng.normal(size=(b, s, width)) * 2.0, bf16)
    anchor_bf16 = jnp.asarray(0.25 + rng.normal(size=(b, s, width)) * 0.02, bf16)
    assert not np.array_equal(
        np.asarray(state_bf16, np.float32) - np.asarray(anchor_bf16, np.float32),
        np.asarray(state_bf16 - anchor_bf16, np.float32),
    )
    taus = rng.uniform(0.0, 1.0, size=(b, s)).astype(np.float32)
    at3 = jnp.asarray(knot_weights(taus, 3), f32)
    starts = jnp.asarray([1.0, 0.7, 1.0], f32)
    queries3 = jnp.asarray(rng.normal(size=(3, width)) * 0.2, f32)
    bias3 = jnp.asarray(rng.normal(size=(3, n, width)) * 0.2, f32)
    a3 = jnp.asarray(rng.normal(size=(3, width, rank)) * 0.1, bf16)
    b3 = jnp.asarray(rng.normal(size=(3, rank, width)) * 0.1, bf16)

    for shifted in (True, False):
        def partial_loss(given, st, anc, at, q, bi, a_m, b_m, *, fused: bool, shifted=shifted):
            values = (*given, mixed_sources.Partial(st, anc))
            tables = attention_residuals.ReadTables(queries=q, bias=bi, adapter_a=a_m, adapter_b=b_m)
            if fused:
                out = attention_residuals._adapted_shift(
                    values, at, None, starts, tables, None, norm_eps=1e-6, scaled=True,
                    shifted_partial=shifted, interpret=True)
            else:
                formed = tuple(v.state - v.anchor if isinstance(v, mixed_sources.Partial) else v
                               for v in values)
                out = attention_residuals._formed_departure(
                    formed, starts, at, tables, norm_eps=1e-6, scaled=True)
                if shifted:
                    out = (st.astype(out.dtype) + out).astype(st.dtype)
            return jnp.sum(jnp.sin(out.astype(f32))), out

        with jax.default_matmul_precision("default"), generation.assumed("sm100", interpreted=True):
            (_, got_out), got_grads = jax.value_and_grad(
                functools.partial(partial_loss, fused=True), argnums=(0, 1, 2, 3, 4, 5, 6, 7),
                has_aux=True)(vals_bf16, state_bf16, anchor_bf16, at3, queries3, bias3, a3, b3)
            (_, ref_out), ref_grads = jax.value_and_grad(
                functools.partial(partial_loss, fused=False), argnums=(0, 1, 2, 3, 4, 5, 6, 7),
                has_aux=True)(vals_bf16, state_bf16, anchor_bf16, at3, queries3, bias3, a3, b3)
        assert got_out.dtype == (bf16 if shifted else f32)
        for got, want in zip(jax.tree.leaves((got_out, got_grads)), jax.tree.leaves((ref_out, ref_grads)),
                             strict=True):
            g, t = np.asarray(got, np.float64), np.asarray(want, np.float64)
            assert_rows_near(g.reshape(-1, g.shape[-1]), t.reshape(-1, t.shape[-1]),
                             f"bf16 partial shifted={shifted}", scaled=2e-2)

    # Sparse 64-knot wide FP32 adapter intermediate at legal warpgroup walk width (256) through unified
    # `adapted_shift_bound` (row 19479): `shifted_partial=False` (`state=None`) returns exact FP32 without
    # BF16 rounding and exercises sparse `TableMix.fold` forward + unified reverse.
    r64, w_sparse = 64, 256
    at64 = jnp.asarray(knot_weights(taus, r64), f32)
    q64 = jnp.asarray(rng.normal(size=(r64, w_sparse)) * 0.15, f32)
    bias64 = jnp.asarray(rng.normal(size=(r64, n, w_sparse)) * 0.15, f32)
    a64 = jnp.asarray(rng.normal(size=(r64, w_sparse, rank)) * 0.2, bf16)
    b64 = jnp.asarray(rng.normal(size=(r64, rank, w_sparse)) * 0.2, bf16)
    sp_vals = tuple(jnp.asarray(rng.normal(size=(b, s, w_sparse)) * 0.25, bf16) for _ in range(n - 1))
    sp_state = jnp.asarray(rng.normal(size=(b, s, w_sparse)) * 0.25, bf16)
    sp_anchor = jnp.asarray(rng.normal(size=(b, s, w_sparse)) * 0.25, bf16)
    for state_is_partial in (False, True):
        out_dt = jnp.dtype(bf16 if state_is_partial else f32)

        def sparse_loss(given, st, anc, at_in, st_arr, q_in, bi_in, a_in, b_in, *, walked: bool,
                        state_is_partial=state_is_partial):
            sources = (*given, mixed_sources.Partial(st, anc))
            tables = attention_residuals.ReadTables(queries=q_in, bias=bi_in, adapter_a=a_in, adapter_b=b_in)
            if walked:
                out = adapted_read.adapted_shift_bound(
                    sources, at_in, None, st_arr, q_in, bi_in, None, None, a_in, b_in, None,
                    norm_eps=1e-6, scaled=True, shifted_partial=state_is_partial, use_shifted=False,
                    active_rows=2, interpret=True)
            else:
                formed = tuple(v.state - v.anchor if isinstance(v, mixed_sources.Partial) else v
                               for v in sources)
                out = attention_residuals._formed_departure(
                    formed, st_arr, at_in, tables, norm_eps=1e-6, scaled=True)
                if state_is_partial:
                    out = (st.astype(out.dtype) + out).astype(st.dtype)
            return jnp.sum(jnp.sin(out.astype(f32))), out

        with jax.default_matmul_precision("default"), generation.assumed("sm100", interpreted=True):
            (_, got_out), got_grads = jax.value_and_grad(
                functools.partial(sparse_loss, walked=True), argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8),
                has_aux=True)(sp_vals, sp_state, sp_anchor, at64, starts, q64, bias64, a64, b64)
            (_, ref_out), ref_grads = jax.value_and_grad(
                functools.partial(sparse_loss, walked=False), argnums=(0, 1, 2, 3, 4, 5, 6, 7, 8),
                has_aux=True)(sp_vals, sp_state, sp_anchor, at64, starts, q64, bias64, a64, b64)
        assert got_out.dtype == out_dt
        if not state_is_partial:
            # Tight 1e-4 bound on FP32 state=None output proves acc stayed wide FP32 (BF16 rounds by ~5e-3).
            assert_rows_near(np.asarray(got_out, np.float64).reshape(-1, w_sparse),
                             np.asarray(ref_out, np.float64).reshape(-1, w_sparse),
                             "sparse wide fp32 output", scaled=1e-4)
        for got, want in zip(jax.tree.leaves((got_out, got_grads)), jax.tree.leaves((ref_out, ref_grads)),
                             strict=True):
            g, t = np.asarray(got, np.float64), np.asarray(want, np.float64)
            assert_rows_near(g.reshape(-1, g.shape[-1]), t.reshape(-1, t.shape[-1]),
                             f"sparse wide state_is_partial={state_is_partial}", scaled=2e-2)


def _check_packed_adapted_documents_under_matmul_policies() -> None:
    """Packed two-document per-token knot weights match separate documents forward and backward under both
    BF16 (tensor-core `MosaicGmm`) and FP32 (`highest` matmul policy), and a numbered pack through a
    language-model refinement objective compiles on `sm103` with `dew_gmm`/`dew_tgmm` and zero spills."""
    from flax import linen as nn
    from test_loop import tiny

    from dew.batch import COORDINATES_FIELD, DOCUMENTS_FIELD, TEXT_KEY
    from dew.layout import Coordinates
    from dew.nn import attention_residuals
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.pass_rules import ResidualReads, TimeReads, knot_weights
    from dew.objectives.base import Step
    from dew.objectives.lm.objective import LMObjective
    from dew.objectives.refinement import RefinementLoss

    rng = np.random.default_rng(17943)
    doc_len, n, r, width, rank = 8, 3, 3, 64, 8
    d0 = tuple(rng.normal(size=(1, doc_len, width)).astype(np.float32) * 0.25 for _ in range(n))
    d1 = tuple(rng.normal(size=(1, doc_len, width)).astype(np.float32) * 0.25 for _ in range(n))
    packed_vals = tuple(np.concatenate([a, b], axis=1) for a, b in zip(d0, d1, strict=True))
    w0 = np.asarray(knot_weights(jnp.full((1, doc_len), 0.2, jnp.float32), r), dtype=np.float32)
    w1 = np.asarray(knot_weights(jnp.full((1, doc_len), 0.8, jnp.float32), r), dtype=np.float32)
    packed_at = np.concatenate([w0, w1], axis=1)
    starts = (1.0, 0.7, 1.0)
    queries_np = rng.normal(size=(r, width)).astype(np.float32) * 0.2
    bias_np = rng.normal(size=(r, n, width)).astype(np.float32) * 0.2
    adapter_a_np = rng.normal(size=(r, width, rank)).astype(np.float32) * 0.1
    adapter_b_np = rng.normal(size=(r, rank, width)).astype(np.float32) * 0.1

    for dtype, policy, tol in ((jnp.bfloat16, "default", 2e-2), (jnp.float32, "highest", 1e-5)):
        cast = functools.partial(jnp.asarray, dtype=dtype)

        def packed_fn(vals, at, q, b_tbl, a_mat, b_mat):
            tables = attention_residuals.ReadTables(queries=q, bias=b_tbl, adapter_a=a_mat, adapter_b=b_mat)
            out = attention_residuals._adapted_shift(
                vals, at, vals[-1], starts, tables, None, norm_eps=1e-6, scaled=True, interpret=True)
            return jnp.sum(jnp.sin(out.astype(jnp.float32))), out

        def separate_fn(v0, v1, at0, at1, q, b_tbl, a_mat, b_mat):
            tables = attention_residuals.ReadTables(queries=q, bias=b_tbl, adapter_a=a_mat, adapter_b=b_mat)
            o0 = attention_residuals._formed_departure(v0, starts, at0, tables, norm_eps=1e-6, scaled=True)
            o1 = attention_residuals._formed_departure(v1, starts, at1, tables, norm_eps=1e-6, scaled=True)
            out0 = (v0[-1].astype(o0.dtype) + o0).astype(v0[-1].dtype)
            out1 = (v1[-1].astype(o1.dtype) + o1).astype(v1[-1].dtype)
            out = jnp.concatenate([out0, out1], axis=1)
            return jnp.sum(jnp.sin(out.astype(jnp.float32))), out

        with jax.default_matmul_precision(policy), generation.assumed("sm100", interpreted=True), (
                tuning.seen()) as launches:
            (_, got_out), got_grads = jax.value_and_grad(
                packed_fn, argnums=(0, 1, 2, 3, 4, 5), has_aux=True)(
                tuple(map(cast, packed_vals)), jnp.asarray(packed_at), jnp.asarray(queries_np),
                jnp.asarray(bias_np), cast(adapter_a_np), cast(adapter_b_np))
            (_, ref_out), ref_grads = jax.value_and_grad(
                separate_fn, argnums=(0, 1, 2, 3, 4, 5, 6, 7), has_aux=True)(
                tuple(map(cast, d0)), tuple(map(cast, d1)), jnp.asarray(w0), jnp.asarray(w1),
                jnp.asarray(queries_np), jnp.asarray(bias_np), cast(adapter_a_np), cast(adapter_b_np))
        if dtype == jnp.bfloat16:
            assert any(isinstance(each.op, grouped_matmul.MosaicGmm) for each in launches), launches
        ref_vals_grad = tuple(jnp.concatenate([g0, g1], axis=1)
                              for g0, g1 in zip(ref_grads[0], ref_grads[1], strict=True))
        ref_at_grad = jnp.concatenate([ref_grads[2], ref_grads[3]], axis=1)
        ref_packed = (ref_vals_grad, ref_at_grad, *ref_grads[4:])
        for got, want in zip(jax.tree.leaves((got_out, got_grads)),
                             jax.tree.leaves((ref_out, ref_packed)), strict=True):
            g, t = np.asarray(got, np.float64), np.asarray(want, np.float64)
            assert_rows_near(g.reshape(-1, g.shape[-1]), t.reshape(-1, t.shape[-1]),
                             f"packed vs separate dtype={dtype} policy={policy}", scaled=tol)

    # Numbered pack through a language-model refinement objective on compile-only sm103.
    rule = ResidualReads(1, TimeReads(3), adapter_rank=8)
    model = tiny(num_layers=2, emb_features=128, num_heads=2, mlp_features=256, max_seq_len=32,
                 dtype="bfloat16", loop=Loop(3, layers=(0, 2), step_norm=False, rule=rule))
    objective = LMObjective(model, 32, refinement=RefinementLoss(0.5))
    segs = jax.ShapeDtypeStruct((2, 33), jnp.int32)
    batch = {
        TEXT_KEY: jax.ShapeDtypeStruct((2, 33), jnp.int32),
        f"{TEXT_KEY}_{COORDINATES_FIELD}": Coordinates(segments=segs, max_segments=2),
        DOCUMENTS_FIELD: jax.ShapeDtypeStruct((2, 2, 2), jnp.uint32),
    }
    params = jax.eval_shape(lambda: nn.unbox(objective.init(jax.random.key(0))))["params"]
    step_spec = Step(step=jax.ShapeDtypeStruct((), jnp.int32),
                     key=jax.ShapeDtypeStruct((), jax.random.key(1).dtype), ema=None)

    def obj_step(p, b, s):
        def loss_fn(inner_p):
            stats, _ = objective.loss({"params": inner_p}, b, s)
            return objective.reduce_loss(stats)[0]

        return jax.value_and_grad(loss_fn)(p)

    with generation.assumed("sm103"), refusals.scope():
        lowered = lowered_for(obj_step, (params, batch, step_spec), "sm103")
        raw_calls = kernel_calls(lowered, unrun=True)
        calls = {call.name.split("__")[0] for call in raw_calls}
        exe = lowered.compile()
        assert not refusals.misses()
        bins = assembled.binaries(exe)
    assert {"dew_gmm", "dew_tgmm"} <= calls, calls
    assert any(call.name.split("__")[0] == "dew_gmm" and any(
        op[0] == (3, 64) for op in call.signature[0]) for call in raw_calls), raw_calls
    # The compact adapter's weight gradient is a direct dot at the actual
    # number of columns. Neither operand may be widened or padded.
    tokens = segs.shape[0] * (segs.shape[1] - 1)
    columns = 3 * rule.adapter_rank

    def adapter_gradient(op):
        if op.name == "stablehlo.dot_general" and typed(op.results) == (((columns, 128), "bf16"),):
            return typed(op.operands)
        return None

    assert set(read_operations(lowered, adapter_gradient)) == {
        (((tokens, columns), "bf16"), ((tokens, 128), "bf16"))}
    assert not any(name.startswith("mixed_anchored_adapted") for name in calls), calls
    assert bins and not any(b.spills or b.frame for b in bins), bins


@pytest.mark.parametrize("adapters", [0, 4], ids=["its reads", "its adapted reads"])
def test_a_looped_models_later_reads_walk_only_their_unadapted_partial_offsets(adapters):
    """A looped model's training step, its later evaluations' reads each over its sources and the stream's
    partial offset (`looping._evaluation`, `attention_residuals.partial_offset`), lowered for a compile-only
    B300 at 256-wide streams: its unadapted reads walk the offset where they read it, a time's weights every
    row's (the anchored read's forward and reverse one row walk each, its reverse its walks' though the step
    takes the row weights' cotangent, row 17742); adapted, its inputs one walk (`adapter_inputs`: its
    shares and normalized stream) and its departure its adapters' second product's epilogue
    (`attention_residuals._adapted_shift`, row 17674), no walk forming the departure."""
    from flax import linen as nn
    from test_loop import tiny

    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads

    rule = ResidualReads(3, TimeReads(3), adapter_rank=adapters)
    model = tiny(num_layers=6, emb_features=256, num_heads=2, mlp_features=512, dtype="bfloat16",
                 loop=Loop(3, layers=(0, 6), step_norm=False, rule=rule))
    ids = jnp.zeros((2, 8), jnp.int32)
    params = jax.eval_shape(lambda: nn.unbox(model.init(jax.random.key(0), ids)))["params"]

    def step(params):
        logits = model.apply({"params": params}, ids, train=True)
        assert isinstance(logits, jax.Array)  # no collection is mutable: the logits alone
        return jnp.sum(logits.astype(jnp.float32))

    with generation.assumed("sm103"), refusals.scope():
        lowered = lowered_for(jax.grad(step), (params,), "sm103")
    walked = {call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True)
              if call.name.startswith("mixed_")}
    assert walked == (set() if adapters else SHARED_LAUNCHES), walked
    if not adapters:
        # Row 17799: T4 (sm75) has neither Mosaic warpgroups nor sm80+ Triton, so FP16 looped reads stay XLA.
        from dew.nn import programs as dew_programs

        fp16_model = tiny(num_layers=6, emb_features=256, num_heads=2, mlp_features=512, dtype="float16",
                          loop=Loop(3, layers=(0, 6), step_norm=False, rule=rule))
        fp16_params = jax.eval_shape(lambda: nn.unbox(fp16_model.init(jax.random.key(0), ids)))["params"]
        with generation.assumed("sm75"):
            fp16_traced = jax.make_jaxpr(
                lambda p: fp16_model.apply({"params": p}, ids, train=True))(fp16_params)
        t4_calls = [eq.params.get("name") for eq in dew_programs.equations(fp16_traced.jaxpr)
                    if eq.primitive in dew_programs.NATIVE_KERNELS
                    and str(eq.params.get("name", "")).startswith("mixed_")]
        assert not t4_calls, t4_calls


def an_anchored_residual_read_preserves_exact_unit_shares_on_gpu():
    """Row 17800 native GPU check (`tests/test_gpu_numerics.py`): anchored equal-score shares at `count=33`
    (where hardware `MUFU.RCP(33) * 33 == 0.99999994 != 1.0`) run on Mosaic GPU row walks (never portable
    fallback) and preserve exact `1.0` under the default hardware reciprocal (`interpret=None`)."""
    from dew.nn import programs as dew_programs
    from dew.nn.kernels.templates import rows

    if not rows.warpgroups(generation.gpu_target(), mosaic=True):
        pytest.skip("Mosaic GPU row walks require an sm90+ GPU")
    count = 33
    same = jnp.ones((4, 128), jnp.bfloat16)
    at = jnp.ones((1,), jnp.float32)
    queries = jnp.zeros((1, 128), jnp.float32)
    starts = jnp.full((count,), 1.0 / count, jnp.float32)
    bias = jnp.zeros((1, count, 128), jnp.float32)

    def read(s):
        return mixed_sources.adapter_inputs(
            (s,) * count, at, queries, starts=starts, bias=bias, norm_eps=1e-6, scaled=True,
            dtype=jnp.bfloat16)

    traced = jax.make_jaxpr(read)(same)
    assert any(eq.primitive in dew_programs.NATIVE_KERNELS
               and str(eq.params.get("name", "")).startswith("mixed_")
               for eq in dew_programs.equations(traced.jaxpr)), "expected Mosaic row walk launch"
    shares, _ = read(same)
    np.testing.assert_array_equal(np.asarray(shares), np.ones((4, count), np.float32))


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

    lead, width = (4, 64, 4), 2048
    operands = _looped(lead, 6, 8, width)
    split = PartitionSpec(("data", "fsdp"))
    placed = Expected((("data", 2), ("fsdp", 2)), (split, split, None, None, None, None), frozenset())
    step = functools.partial(_anchored_step, axes=residual_axes(operands[0][0]))
    with generation.assumed("sm103"), refusals.scope():
        lowered = lowered_for(step, operands, "sm103", placed)
        calls = [call for call in kernel_calls(lowered, unrun=True) if call.name.startswith("mixed_")]
        compiled = lowered.compile()
    assert {call.name for call in calls} == LAUNCHES, [call.name for call in calls]
    # Each launch reads a shard's rows of each source, a quarter of the batch's.
    shard = (lead[0] // 4 * lead[1] * lead[2], width)
    assert all(call.operands[0] == shard for call in calls), [call.operands for call in calls]
    moved = [(op, shapes) for op, shapes in collectives(compiled) if op in MOVES]
    assert not moved, moved


@pytest.mark.parametrize("interpret", [None, True], ids=["meaning", "interpreted walks"])
@pytest.mark.parametrize("shifted", [False, True], ids=["its departure", "its stream shifted"])
def test_a_partial_offset_reads_as_the_bf16_offset_a_watched_read_forms(interpret, shifted):
    """A bf16 stream's partial offset read in place (`Partial(state, anchor)`, a banked sub-block's) reads as
    the offset a watched or ungrouped read forms whole (`state - anchor` in bf16): its departure and stream
    (and, `shifted`, the stream handed on, `(state + departure)` rounded once) and every cotangent, its
    state's and anchor's those of the offset's, to a float32 sum's rounding, on its meaning and its walks
    alike: one precision whichever path reads it (row 17566 review)."""
    values, at, operands = _operands("anchored", partial=True)
    *given, partial = (jax.tree.map(lambda x: jnp.asarray(x, jnp.bfloat16), value) for value in values)

    def read(given, state, anchor, *, whole: bool):
        last = (state - anchor) if whole else mixed_sources.Partial(state, anchor)
        out = mixed_sources.mixed_sources((*given, last), at, kind="anchored", norm_eps=1e-6, scaled=True,
                                          stream=not shifted, shifted=shifted and not whole,
                                          interpret=interpret, **operands)
        if shifted and whole:
            out = ((state.astype(jnp.float32) + out[0]).astype(state.dtype),)
        return sum(jnp.sum(jnp.sin(o.astype(jnp.float32))) for o in out), out

    with generation.assumed("sm90", interpreted=True) if interpret else contextlib.nullcontext():
        (_, banked), grads = jax.value_and_grad(read, argnums=(0, 1, 2), has_aux=True)(
            tuple(given), *partial, whole=False)
        (_, watched), truth = jax.value_and_grad(read, argnums=(0, 1, 2), has_aux=True)(
            tuple(given), *partial, whole=True)
    for got, want in zip(jax.tree.leaves((banked, grads)), jax.tree.leaves((watched, truth)), strict=True):
        assert got.dtype == want.dtype
        assert_rows_near(np.reshape(got, (-1, got.shape[-1])), np.reshape(want, (-1, want.shape[-1])),
                         "partial offset", scaled=8e-3)


def _anchored_value_and_grad(read, operands, *, cast_f32: bool = False):
    def step(sources, queries):
        def loss(src, q):
            (out,) = read(src, q, operands["starts"], operands["bias"], operands["known"])
            return jnp.sum(out.astype(jnp.float32) if cast_f32 else out)
        return jax.value_and_grad(loss, argnums=(0, 1))(sources, queries)
    return step


def _anchored_launches(sources: int, shared: bool, width: int = WIDTH
                       ) -> list[tuple[str, assembled.Binary, str]]:
    """An anchored read's forward and its reverse over `sources` 64 bf16 rows of `width` compiled for a
    compile-only B300 (its every row's weights where `shared`): each launch's name, binary and SASS."""
    from dew.nn.kernels.templates import sass

    values, at, operands = _operands("anchored", lead=(64,), width=width, sources=sources, shared=shared)
    specs = tuple(jax.ShapeDtypeStruct(np.shape(v), jnp.bfloat16) for v in values)
    read = _read("anchored", at, operands, stream=False, interpret=None)
    vjp = _anchored_value_and_grad(read, operands)

    with generation.assumed("sm103"), refusals.scope():
        executable = lowered_for(lambda *src: vjp(src, operands["queries"]), specs, "sm103").compile()
    found = []
    for binary, elf in assembled.carried_entries(assembled.executable_thunks(executable)):
        listing = sass.sass_listing(elf)
        assert listing is not None
        found.append((binary.kernel.split("__")[0], binary, listing))
    return found


@pytest.mark.parametrize("shared", [False, True], ids=["a batch row's weights", "every row's weights"])
def test_an_anchored_reads_row_sums_take_one_barrier_pair_whatever_their_count(shared):
    """An anchored read's forward and reverse compiled for a compile-only B300: its forward one row walk
    (`rows.row_walk`), no sums launch of its own; its reverse a batch row's weights' sums column walk and
    map, or every row's weights' one row walk. Each summing walk's row sums (each source's square and query
    dot, and their cotangents' sums) exchanged together (`scan.summed_together`): its warpgroup barriers
    (`BAR.SYNC`) as many over four sources as over two, where a barrier pair a sum grew with them (row
    17647)."""
    def barriers(sources: int) -> dict[str, int]:
        counted: dict[str, int] = {}
        for name, _, listing in _anchored_launches(sources, shared):
            counted[name] = counted.get(name, 0) + listing.count("BAR.SYNC")
        return counted

    two, four = barriers(2), barriers(4)
    summing = {"mixed_anchored", "mixed_anchored_reverse" if shared else "mixed_anchored_reverse_sums"}
    launched = SHARED_LAUNCHES if shared else ROW_LAUNCHES
    assert set(two) == set(four) == launched, (two, four)
    assert {name: two[name] for name in summing} == {name: four[name] for name in summing}, (two, four)


@pytest.mark.parametrize("width", [4096, 2048, 2304],
                         ids=["past its shared memory", "past a thread's registers",
                              "smaller dividing direct tile"])
def test_an_anchored_reads_reverse_past_a_row_walks_resources_takes_its_column_walks(width):
    """A 16-layer looped model's later read (`ResidualReads(2, TimeReads(8), core_read=True)`: 17 sources)
    under every row's weights, compiled for a compile-only B300: its reverse's row walk would sum each
    source's bias gradient and the query's over its rows in 18 x 4096 fp32 of shared memory, past a
    multiprocessor's, or at 2048/2304 wide hold too many registers a thread, so the walk is not admitted
    (`rows.row_walked`) and the reverse takes its sums and map column walks (at 2304 = 9 x 256, taking the
    largest dividing direct tile 256 rather than falling back to masked Triton when 512 does not divide
    2304); every launch within shared memory and unspilled."""
    from dew.nn.kernels import targets

    found = _anchored_launches(17, shared=True, width=width)
    budget = targets.shared_budget(generation.gpu_target("sm103"))
    sums_launches = [(b, s) for name, b, s in found if name == "mixed_anchored_reverse_sums"]
    assert sums_launches, [name for name, _, _ in found]
    assert all(s.count("BAR.SYNC") == 4 for _, s in sums_launches), [
        (b.shared, s.count("BAR.SYNC")) for b, s in sums_launches]
    assert all(binary.shared <= budget for _, binary, _ in found), [(n, b.shared) for n, b, _ in found]
    assert all(binary.spills == 0 and binary.frame == 0 for _, binary, _ in found), [
        (n, b.registers, b.spills, b.frame) for n, b, _ in found]


def test_a_mixed_reads_walk_counts_every_row_it_walks():
    """An anchored read's column walks on an H100, its programs walking many rows each: emission counts each
    walk's work over every row it walks (its row steps marked, its launch stating them), so each 4096 rows
    more add the same work, never a row a program (row 17623's undercount, the column walk's too)."""
    from dew.nn import programs as dew_programs
    from dew.nn.kernels import launches
    from dew.nn.kernels.templates import emission

    def counted(rows: int) -> float:
        values, at, operands = _operands("anchored", lead=(rows,), width=2048, shared=True)
        specs = tuple(jax.ShapeDtypeStruct(np.shape(v), jnp.bfloat16) for v in values)
        read = _read("anchored", at, operands, stream=False, interpret=None)

        def step(*sources):
            return read(sources, operands["queries"], operands["starts"], operands["bias"], operands["known"])

        with generation.assumed("sm90"):
            traced = launches.priced_trace(step, *specs)
            found = emission.launched_kernels(traced.jaxpr) or ()
        assert found and all(eqn.primitive in dew_programs.NATIVE_KERNELS for eqn, _ in found)
        return sum(launched.work.operations + launched.work.flops for _, launched in found)

    fewest, more, most = (counted(rows) for rows in (4096, 8192, 12288))
    assert most - more == more - fewest > 0, (fewest, more, most)


def an_anchored_reads_multi_round_column_walk_sums_hold_on_gpu():
    """Native Mosaic GPU parity (`test_gpu_numerics`) for multi-round `_quad_totals` / `StagedStored` in
    `mixed_anchored_reverse_sums`: 17 sources (`> scan.QUADS = 32` sums) exercise both full and partial quad
    rounds and verify every source's gradient (including the final partial-round slot) against float64."""
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import rows as row_engine

    if not row_engine.warpgroups(generation.gpu_target(), mosaic=True):
        pytest.skip("requires a Mosaic GPU target for warpgroup quad sums")
    values, at, operands = _operands("anchored", lead=(16,), width=2048, sources=17, shared=True)
    read = _read("anchored", at, operands, stream=False, interpret=None)

    step = _anchored_value_and_grad(read, operands, cast_f32=True)
    bf16_sources = tuple(jnp.asarray(v, jnp.bfloat16) for v in values)
    queries = jnp.asarray(operands["queries"], jnp.float32)
    lowered = jax.jit(step).lower(bf16_sources, queries)
    names = {call.name.split("__")[0] for call in kernel_calls(lowered, unrun=True)}
    assert "mixed_anchored_reverse_sums" in names, names
    got_loss, (got_sources, got_queries) = lowered.compile()(bf16_sources, queries)
    with jax.enable_x64(new_val=True):
        wide = functools.partial(np.asarray, dtype=np.float64)
        ref_ops = {k: None if v is None else wide(v) for k, v in operands.items()}
        ref_read = _read("anchored", wide(at), ref_ops, stream=False, interpret=None)
        ref_step = _anchored_value_and_grad(ref_read, ref_ops)
        ref_loss, (ref_sources, ref_queries) = jax.jit(ref_step)(
            tuple(jnp.asarray(np.asarray(s, np.float64)) for s in bf16_sources), wide(operands["queries"]))
    assert_rows_near(np.asarray(got_queries, np.float64), np.asarray(ref_queries), "quad queries",
                     scaled=2e-2)
    assert_rows_near(np.asarray([[got_loss]], np.float64), np.asarray([[ref_loss]], np.float64), "quad loss",
                     scaled=2e-2)
    for idx, (g, r) in enumerate(zip(got_sources, ref_sources, strict=True)):
        assert_rows_near(np.asarray(g, np.float64), np.asarray(r), f"quad source {idx}", scaled=2e-2)


def _check_batched_fixed_scores_and_inputs(rng, vals_np, at_forms, queries_np, starts_np, bias_np,
                                           identities_np, keys_np, valid_np) -> None:
    from dew.nn import attention_residuals

    b, s, width = vals_np[0].shape
    n, r, rank, layers = len(vals_np), queries_np.shape[0], 4, 4
    q_stack = jnp.asarray(rng.normal(size=(layers, r, width)).astype(np.float32) * 0.2)
    a_stack = jnp.asarray(rng.normal(size=(layers, r, width, rank)).astype(np.float32) * 0.1)
    b_stack = jnp.asarray(rng.normal(size=(layers, r, rank, width)).astype(np.float32) * 0.1)
    stacked_tables = attention_residuals.ReadTables(q_stack, None, a_stack, b_stack)
    fixed_srcs = tuple(jnp.asarray(v) for v in vals_np[:2])
    for mode, at_np in at_forms.items():
        got_fx = attention_residuals.batched_fixed_scores(
            stacked_tables, fixed_srcs, jnp.asarray(at_np), eps=1e-6, scaled=True)
        assert got_fx is not None and got_fx.shape == (layers, b, s, 2), (mode, got_fx)
        for layer_idx in range(layers):
            w_flat, per = mixed_sources.row_weights(jnp.asarray(at_np), (b, s), r)
            _, _, dots, rms_inv, _ = mixed_sources._factored_read(
                tuple(v.reshape(-1, width) for v in fixed_srcs), w_flat, per, q_stack[layer_idx],
                known=None, valid=None, norm_eps=1e-6, scaled=True, anchored=False,
                device_rows=mixed_sources._source_rows(fixed_srcs))
            ref_layer = (dots * rms_inv * (width ** -0.5)).reshape(b, s, 2)
            assert_rows_near(np.asarray(got_fx[layer_idx], np.float64).reshape(-1, 2),
                             np.asarray(ref_layer, np.float64).reshape(-1, 2),
                             f"batched_fixed_scores {mode} layer={layer_idx}", scaled=1e-5)

    # Large per-token schedule (`24 sites x 3 knots = 72 > 64`) stays on batched precompute (no static cap),
    # matches float64 value+gradient truth, and honors ordinary matmul precision (no forced `HIGHEST`).
    many_sites = 24
    q_many = rng.normal(size=(many_sites, r, width)).astype(np.float32) * 0.2
    a_many = rng.normal(size=(many_sites, r, width, rank)).astype(np.float32) * 0.1
    b_many = rng.normal(size=(many_sites, r, rank, width)).astype(np.float32) * 0.1

    def many_loss(srcs, wt, qs, *, tiled: bool):
        tbl = attention_residuals.ReadTables(qs, None, jnp.asarray(a_many, qs.dtype),
                                             jnp.asarray(b_many, qs.dtype))
        if tiled:
            fx = attention_residuals.batched_fixed_scores(tbl, srcs, wt, eps=1e-6, scaled=True)
            assert fx is not None and fx.shape == (many_sites, b, s, 2)
        else:
            factor = qs.shape[-1] ** -0.5
            per_s = []
            for src in srcs:
                inv = jax.lax.rsqrt(jnp.mean(src * src, axis=-1, keepdims=True) + 1e-6)[..., 0]
                dots_r = jnp.einsum("...d,lrd->l...r", src, qs)
                per_s.append(jnp.einsum("l...r,...r->l...", dots_r, wt) * inv[None, ...] * factor)
            fx = jnp.stack(per_s, axis=-1)
        return jnp.sum(jnp.sin(fx))

    with jax.default_matmul_precision("highest"):
        got_many = jax.value_and_grad(functools.partial(many_loss, tiled=True), argnums=(0, 1, 2))(
            fixed_srcs, jnp.asarray(at_forms["token"]), jnp.asarray(q_many))
    with jax.enable_x64(new_val=True):
        f64 = functools.partial(np.asarray, dtype=np.float64)
        ref_many = jax.value_and_grad(functools.partial(many_loss, tiled=False), argnums=(0, 1, 2))(
            tuple(map(f64, vals_np[:2])), f64(at_forms["token"]), f64(q_many))
    for g, t in zip(jax.tree.leaves(got_many), jax.tree.leaves(ref_many), strict=True):
        ga, ta = np.asarray(g, np.float64), np.asarray(t)
        assert_rows_near(ga.reshape(-1, ga.shape[-1] if ga.ndim else 1),
                         ta.reshape(-1, ta.shape[-1] if ta.ndim else 1),
                         "batched_fixed_scores 24x3 per-token", scaled=2e-5)

    with jax.default_matmul_precision("tensorfloat32"):
        for mode, at_np in at_forms.items():
            traced_fx = jax.make_jaxpr(
                lambda s0, s1, wt: attention_residuals.batched_fixed_scores(
                    attention_residuals.ReadTables(jnp.asarray(q_many), None, jnp.asarray(a_many),
                                                   jnp.asarray(b_many)),
                    (s0, s1), wt, eps=1e-6, scaled=True)
            )(*fixed_srcs, jnp.asarray(at_np)).jaxpr
            from dew.nn import programs as dew_programs

            forced = [e.params.get("precision") for e in dew_programs.equations(traced_fx)
                      if e.primitive is jax.lax.dot_general_p
                      and e.params.get("precision") in (jax.lax.Precision.HIGHEST,
                                                        (jax.lax.Precision.HIGHEST,
                                                         jax.lax.Precision.HIGHEST))]
            assert not forced, (mode, forced)

    kn_np = np.einsum("rd,nd->rn", identities_np, keys_np)
    for pre in (2, n):
        fx_np = rng.normal(size=(b, s, pre)).astype(np.float32) * 0.3

        def inputs_loss(vals, at, q, st, bi, kn, fx):
            sh, nm = mixed_sources.whole_adapter_inputs(
                vals, at, q, starts=st, bias=bi, known=kn, valid=valid_np, norm_eps=1e-6, scaled=True,
                dtype=vals[0].dtype, fixed_scores=fx)
            return jnp.sum(jnp.sin(sh)) + jnp.sum(jnp.cos(nm.astype(jnp.float32)))

        with generation.assumed("sm103", interpreted=True):
            got = jax.value_and_grad(inputs_loss, argnums=(0, 1, 2, 3, 5, 6))(
                tuple(jnp.asarray(v) for v in vals_np), jnp.asarray(at_forms["token"]),
                jnp.asarray(queries_np), jnp.asarray(starts_np), jnp.asarray(bias_np),
                jnp.asarray(kn_np), jnp.asarray(fx_np))
        with jax.enable_x64(new_val=True):
            f64 = functools.partial(np.asarray, dtype=np.float64)
            truth = jax.value_and_grad(inputs_loss, argnums=(0, 1, 2, 3, 5, 6))(
                tuple(map(f64, vals_np)), f64(at_forms["token"]), f64(queries_np), f64(starts_np),
                f64(bias_np), f64(kn_np), f64(fx_np))
        for g, t in zip(jax.tree.leaves(got), jax.tree.leaves(truth), strict=True):
            ga, ta = np.asarray(g, np.float64), np.asarray(t)
            assert_rows_near(ga.reshape(-1, ga.shape[-1] if ga.ndim else 1),
                             ta.reshape(-1, ta.shape[-1] if ta.ndim else 1),
                             f"adapter_inputs fixed_scores pre={pre}", scaled=5e-5)


def _check_unified_adapted_shift_parity(rng, vals_np, anchor_np, at_forms, starts_np, queries_np,
                                        bias_np, identities_np, keys_np, a_np, b_np, valid_np) -> None:
    from dew.nn import attention_residuals

    b, s, _ = vals_np[0].shape
    fx_2 = rng.normal(size=(b, s, 2)).astype(np.float32) * 0.3
    cases = (
        ("scalar_anchored_partial_fx", at_forms["scalar"], True, True, True),
        ("batch_anchored_partial_fx", at_forms["batch"], True, True, True),
        ("token_anchored_partial_fx", at_forms["token"], True, True, True),
        ("batch_mixture_state_none", at_forms["batch"], False, False, False),
    )
    for cname, at_np, anchored, shifted_partial, with_fx in cases:
        def shift_loss(given, st, anc, at, starts, q, bi, ids, ks, a_m, b_m, fx, *,
                       interpret, anchored=anchored, shifted_partial=shifted_partial, with_fx=with_fx):
            values = (*given, mixed_sources.Partial(st, anc))
            tables = attention_residuals.ReadTables(
                queries=q, bias=bi if anchored else None, adapter_a=a_m, adapter_b=b_m,
                identities=ids, keys=ks)
            if interpret:
                out = attention_residuals._adapted_shift(
                    values, at, None, starts, tables, valid_np, norm_eps=1e-6, scaled=True,
                    shifted_partial=shifted_partial, fixed_scores=fx if with_fx else None, interpret=True)
            else:
                formed = tuple(v.state - v.anchor if isinstance(v, mixed_sources.Partial) else v
                               for v in values)
                out = attention_residuals._formed_departure(
                    formed, starts, at, tables, norm_eps=1e-6, scaled=True, valid=valid_np,
                    fixed_scores=fx if with_fx else None)
                if shifted_partial:
                    out = (st.astype(out.dtype) + out).astype(st.dtype)
            return jnp.sum(jnp.sin(out.astype(jnp.float32))), out

        args_f32 = (tuple(jnp.asarray(v) for v in vals_np[:-1]), jnp.asarray(vals_np[-1]),
                    jnp.asarray(anchor_np), jnp.asarray(at_np), jnp.asarray(starts_np),
                    jnp.asarray(queries_np), jnp.asarray(bias_np), jnp.asarray(identities_np),
                    jnp.asarray(keys_np), jnp.asarray(a_np), jnp.asarray(b_np), jnp.asarray(fx_2))
        with jax.default_matmul_precision("highest"), generation.assumed("sm100", interpreted=True):
            got = jax.value_and_grad(
                functools.partial(shift_loss, interpret=True), argnums=tuple(range(len(args_f32))),
                has_aux=True)(*args_f32)
        with jax.enable_x64(new_val=True):
            f64 = functools.partial(np.asarray, dtype=np.float64)
            args_f64 = jax.tree.map(f64, args_f32)
            truth = jax.value_and_grad(
                functools.partial(shift_loss, interpret=False), argnums=tuple(range(len(args_f64))),
                has_aux=True)(*args_f64)
        for g, t in zip(jax.tree.leaves(got), jax.tree.leaves(truth), strict=True):
            ga, ta = np.asarray(g, np.float64), np.asarray(t)
            assert_rows_near(ga.reshape(-1, ga.shape[-1] if ga.ndim else 1),
                             ta.reshape(-1, ta.shape[-1] if ta.ndim else 1),
                             f"unified _adapted_shift {cname}", scaled=5e-5)

    def scalar_obj(st, anc, a_m, b_m, *, interpret):
        values = (*(jnp.asarray(v) for v in vals_np[:-1]), mixed_sources.Partial(st, anc))
        tables = attention_residuals.ReadTables(jnp.asarray(queries_np), jnp.asarray(bias_np), a_m, b_m)
        if interpret:
            out = attention_residuals._adapted_shift(
                values, jnp.asarray(at_forms["scalar"]), None, jnp.asarray(starts_np), tables, None,
                norm_eps=1e-6, scaled=True, shifted_partial=True, interpret=True)
        else:
            formed = tuple(v.state - v.anchor if isinstance(v, mixed_sources.Partial) else v for v in values)
            dep = attention_residuals._formed_departure(
                formed, jnp.asarray(starts_np), jnp.asarray(at_forms["scalar"]), tables,
                norm_eps=1e-6, scaled=True)
            out = (st.astype(dep.dtype) + dep).astype(st.dtype)
        return jnp.sum(jnp.sin(out.astype(jnp.float32)))

    primals = (jnp.asarray(vals_np[-1]), jnp.asarray(anchor_np), jnp.asarray(a_np), jnp.asarray(b_np))
    tangents = tuple(jnp.asarray(rng.normal(size=p.shape).astype(np.float32) * 0.1) for p in primals)
    with jax.default_matmul_precision("highest"), generation.assumed("sm100", interpreted=True):
        _, got_hvp = jax.jvp(jax.grad(functools.partial(scalar_obj, interpret=True), argnums=(0, 1, 2, 3)),
                             primals, tangents)
        _, ref_hvp = jax.jvp(jax.grad(functools.partial(scalar_obj, interpret=False), argnums=(0, 1, 2, 3)),
                             primals, tangents)
    for g, t in zip(got_hvp, ref_hvp, strict=True):
        ga, ta = np.asarray(g, np.float64), np.asarray(t, np.float64)
        assert_rows_near(ga.reshape(-1, ga.shape[-1]), ta.reshape(-1, ta.shape[-1]),
                         "unified _adapted_shift HVP", scaled=5e-5)


def _check_unified_adapted_shift_sm103_compile() -> None:
    from dew.nn import attention_residuals, programs as dew_programs

    lead_t, w_t, n_t, r_t, rk_t = (1, 1024, 4), 2048, 6, 2, 32
    s_specs = tuple(jax.ShapeDtypeStruct((*lead_t, w_t), jnp.bfloat16) for _ in range(n_t + 1))
    specs = (s_specs, jax.ShapeDtypeStruct((r_t,), jnp.float32),
             jax.ShapeDtypeStruct((r_t, w_t), jnp.float32),
             jax.ShapeDtypeStruct((n_t,), jnp.float32), jax.ShapeDtypeStruct((r_t, n_t, w_t), jnp.float32),
             jax.ShapeDtypeStruct((r_t, w_t, rk_t), jnp.bfloat16),
             jax.ShapeDtypeStruct((r_t, rk_t, w_t), jnp.bfloat16),
             jax.ShapeDtypeStruct((*lead_t, 3), jnp.float32))

    def compiled_step(leaves, at, q, st, bi, a_m, b_m, fx):
        def loss(*xs):
            lv, at_, q_, st_, bi_, a_, b_, fx_ = xs
            vals = (*lv[:-2], mixed_sources.Partial(lv[-2], lv[-1]))
            tbl = attention_residuals.ReadTables(q_, bi_, a_, b_)
            out = attention_residuals._adapted_shift(
                vals, at_, None, st_, tbl, None, norm_eps=1e-6, scaled=True,
                shifted_partial=True, fixed_scores=fx_)
            return jnp.sum(out.astype(jnp.float32))

        return jax.value_and_grad(loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(
            leaves, at, q, st, bi, a_m, b_m, fx)

    with (generation.assumed("sm103"), generation.chosen(grouped_matmul="mosaic"), refusals.scope()):
        lowered = lowered_for(compiled_step, specs, "sm103")
        names = {c.name.split("__")[0] for c in kernel_calls(lowered, unrun=True)}
        exe = lowered.compile()
        assert not refusals.misses()
        bins = assembled.binaries(exe)
    assert {"dew_gmm", "dew_tgmm"} <= names, names
    assert not any(name.startswith("mixed_anchored_adapted") for name in names), names
    assert bins and not any(b.spills or b.frame for b in bins), [
        (b.kernel, b.registers, b.spills, b.frame) for b in bins if b.spills or b.frame]
    # Its reverse joins no full-width cotangent of tiles, and a trip of one wave's rows (`row_tile`) holds no
    # more than a widened copy and a cotangent of each leaf.
    tokens = math.prod(lead_t)
    with generation.assumed("sm103"), generation.chosen(grouped_matmul="mosaic"), refusals.scope():
        tile = mixed_sources.row_tile(tokens)
        program = jax.make_jaxpr(compiled_step)(*specs)
    joins = [var.aval for eqn in dew_programs.equations(program) if eqn.primitive.name == "concatenate"
             for var in eqn.outvars
             if isinstance(var.aval, ShapedArray) and math.prod(var.aval.shape) == tokens * w_t]
    assert not joins, joins
    held = exe.memory_analysis().temp_size_in_bytes
    assert held <= 2 * (n_t + 1) * tile * w_t * 4, (held, tile)

    # Row 19479: sparse 64-knot packed ResidualReads on `sm103` keeps sparse `TableMix.fold` forward and
    # reverse tile-beta interpolation inside the shared single-source-cotangent pullback (no standalone
    # `mixed_anchored_shift_reverse` or duplicate `mixed_anchored_adapted` source-cotangent launch).
    r_sp = 64
    sp_specs = (s_specs, jax.ShapeDtypeStruct((*lead_t, r_sp), jnp.float32),
                jax.ShapeDtypeStruct((r_sp, w_t), jnp.float32),
                jax.ShapeDtypeStruct((n_t,), jnp.float32),
                jax.ShapeDtypeStruct((r_sp, n_t, w_t), jnp.float32),
                jax.ShapeDtypeStruct((r_sp, w_t, 8), jnp.bfloat16),
                jax.ShapeDtypeStruct((r_sp, 8, w_t), jnp.bfloat16))

    def sparse_step(leaves, at, q, st, bi, a_m, b_m):
        def loss(*xs):
            lv, at_, q_, st_, bi_, a_, b_ = xs
            vals = (*lv[:-2], mixed_sources.Partial(lv[-2], lv[-1]))
            tbl = attention_residuals.ReadTables(q_, bi_, a_, b_)
            out = attention_residuals._adapted_shift(
                vals, at_, None, st_, tbl, None, norm_eps=1e-6, scaled=True,
                shifted_partial=True, active_rows=2)
            return jnp.sum(out.astype(jnp.float32))

        return jax.value_and_grad(loss, argnums=(0, 1, 2, 3, 4, 5, 6))(
            leaves, at, q, st, bi, a_m, b_m)

    with (generation.assumed("sm103"), generation.chosen(grouped_matmul="mosaic"), refusals.scope()):
        sp_lowered = lowered_for(sparse_step, sp_specs, "sm103")
        sp_names = {c.name.split("__")[0] for c in kernel_calls(sp_lowered, unrun=True)}
        sp_exe = sp_lowered.compile()
        assert not refusals.misses()
        sp_bins = assembled.binaries(sp_exe)
    assert "mixed_anchored_shift" in sp_names and "mixed_anchored_tile_betas" in sp_names, sp_names
    assert "mixed_anchored_shift_reverse" not in sp_names, sp_names
    assert not any(name.startswith("mixed_anchored_adapted") for name in sp_names), sp_names
    assert sp_bins and not any(b.spills or b.frame for b in sp_bins), [
        (b.kernel, b.registers, b.spills, b.frame) for b in sp_bins if b.spills or b.frame]


def _check_bf16_and_sparse_adapted_shift_parity(rng) -> None:
    """Rows 19476, 19479: bf16 dense and sparse (`TableMix.fold`) `adapted_shift_bound` match float64 truth
    on forward values and every gradient (reusing forward normalized-stream summation order and canonical
    bf16 cotangent rounding)."""
    from dew.nn import attention_residuals
    from dew.nn.pass_rules import knot_weights

    b, s, n, width, rank = 2, 8, 4, 128, 4
    for mode, knots, active_rows, at_raw in (
        ("bf16_dense_batch", 3, None, rng.uniform(0.0, 1.0, size=(b, 1)).astype(np.float32)),
        ("bf16_sparse_token", 16, 2, rng.uniform(0.0, 1.0, size=(b, s)).astype(np.float32)),
    ):
        at_np = np.asarray(knot_weights(jnp.asarray(at_raw), knots), dtype=np.float32)
        vals_np = tuple(rng.normal(size=(b, s, width)).astype(np.float32) * 0.25 for _ in range(n))
        anchor_np = rng.normal(size=(b, s, width)).astype(np.float32) * 0.2
        q_np = rng.normal(size=(knots, width)).astype(np.float32) * 0.2
        st_np = np.array([1.0, 0.7, 0.5, 1.0], dtype=np.float32)
        bi_np = rng.normal(size=(knots, n, width)).astype(np.float32) * 0.2
        a_np = rng.normal(size=(knots, width, rank)).astype(np.float32) * 0.1
        b_np = rng.normal(size=(knots, rank, width)).astype(np.float32) * 0.1

        def loss(given, st, anc, at, starts, q, bi, a_m, b_m, *,
                 interpret, active_rows=active_rows):
            values = (*given, mixed_sources.Partial(st, anc))
            tables = attention_residuals.ReadTables(queries=q, bias=bi, adapter_a=a_m, adapter_b=b_m)
            if interpret:
                out = attention_residuals._adapted_shift(
                    values, at, None, starts, tables, None, norm_eps=1e-6, scaled=True,
                    shifted_partial=True, active_rows=active_rows, interpret=True)
            else:
                formed = tuple(v.state - v.anchor if isinstance(v, mixed_sources.Partial) else v
                               for v in values)
                dep = attention_residuals._formed_departure(
                    formed, starts, at, tables, norm_eps=1e-6, scaled=True)
                out = (st.astype(dep.dtype) + dep).astype(st.dtype)
            return jnp.sum(jnp.sin(out.astype(jnp.float32))), out

        args_bf16 = (
            tuple(jnp.asarray(v, jnp.bfloat16) for v in vals_np[:-1]),
            jnp.asarray(vals_np[-1], jnp.bfloat16), jnp.asarray(anchor_np, jnp.bfloat16),
            jnp.asarray(at_np, jnp.float32), jnp.asarray(st_np, jnp.float32),
            jnp.asarray(q_np, jnp.float32), jnp.asarray(bi_np, jnp.float32),
            jnp.asarray(a_np, jnp.float32), jnp.asarray(b_np, jnp.float32),
        )
        with generation.assumed("sm103", interpreted=True):
            got = jax.value_and_grad(
                functools.partial(loss, interpret=True), argnums=tuple(range(len(args_bf16))),
                has_aux=True)(*args_bf16)
            ref_bf16 = jax.value_and_grad(
                functools.partial(loss, interpret=False), argnums=tuple(range(len(args_bf16))),
                has_aux=True)(*args_bf16)
        got_da, ref_da = np.asarray(got[1][-2], np.float32), np.asarray(ref_bf16[1][-2], np.float32)
        assert np.array_equal(got_da, np.asarray(jnp.asarray(got_da, jnp.bfloat16), np.float32))
        assert np.array_equal(ref_da, np.asarray(jnp.asarray(ref_da, jnp.bfloat16), np.float32))
        for g, r in zip(jax.tree.leaves(got), jax.tree.leaves(ref_bf16), strict=True):
            ga, ra = np.asarray(g, np.float64), np.asarray(r, np.float64)
            assert_rows_near(ga.reshape(-1, ga.shape[-1] if ga.ndim else 1),
                             ra.reshape(-1, ra.shape[-1] if ra.ndim else 1),
                             f"adapted_shift {mode} vs bf16 reference", scaled=2e-2)


def test_unified_adapted_shift_and_batched_fixed_scores_hold_truth_and_orders():
    """Rows 18901, 19476, 19479: `batched_fixed_scores` (1D, batch-row, and per-token weights),
    `whole_adapter_inputs` with `fixed_scores` (partial and all-fixed), and unified single-pass L2-tiled
    `_adapted_shift` (`adapted_read.adapted_shift_bound`) — dense and sparse `TableMix.fold`, fp32 and bf16 —
    match float64 truth at 1st and 2nd order (HVP), across anchored, mixture, `Partial` shifted state, and
    separate `state`, and compile unspilled on `sm103` without retaining full-width `normed` or emitting
    duplicate full-width source cotangent joins."""
    from dew.nn.pass_rules import knot_weights

    rng = np.random.default_rng(18901)
    b, s, n, r, width, rank = 2, 8, 4, 3, 64, 4
    vals_np = tuple(rng.normal(size=(b, s, width)).astype(np.float32) * 0.25 for _ in range(n))
    anchor_np = rng.normal(size=(b, s, width)).astype(np.float32) * 0.2
    queries_np = rng.normal(size=(r, width)).astype(np.float32) * 0.2
    starts_np = np.array([1.0, 0.7, 0.5, 1.0], dtype=np.float32)
    bias_np = rng.normal(size=(r, n, width)).astype(np.float32) * 0.2
    identities_np = rng.normal(size=(r, width)).astype(np.float32) * 0.15
    keys_np = rng.normal(size=(n, width)).astype(np.float32) * 0.15
    a_np = rng.normal(size=(r, width, rank)).astype(np.float32) * 0.1
    b_np = rng.normal(size=(r, rank, width)).astype(np.float32) * 0.1
    valid_np = np.array([1.0, 0.0, 1.0, 1.0], dtype=np.float32)
    at_forms = {
        "scalar": np.asarray(knot_weights(jnp.float32(0.35), r), dtype=np.float32),
        "batch": np.asarray(knot_weights(rng.uniform(0.0, 1.0, size=(b, 1)).astype(np.float32), r),
                            dtype=np.float32),
        "token": np.asarray(knot_weights(rng.uniform(0.0, 1.0, size=(b, s)).astype(np.float32), r),
                            dtype=np.float32),
    }
    _check_batched_fixed_scores_and_inputs(rng, vals_np, at_forms, queries_np, starts_np, bias_np,
                                           identities_np, keys_np, valid_np)
    _check_unified_adapted_shift_parity(rng, vals_np, anchor_np, at_forms, starts_np, queries_np,
                                        bias_np, identities_np, keys_np, a_np, b_np, valid_np)
    _check_bf16_and_sparse_adapted_shift_parity(rng)
    _check_unified_adapted_shift_sm103_compile()
