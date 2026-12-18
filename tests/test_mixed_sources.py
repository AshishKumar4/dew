"""A depth read's sources scored and weighed in one pass over them (dew.nn.kernels.mixed_sources): interpreted
on Mosaic GPU's warpgroups against the read's float64 truth, forward and reverse, on one device and on a mesh,
and compiled for the Blackwell GPUs a looped model's reads run on."""

import contextlib
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from jax.core import ShapedArray
from kernel_compile import lowered_for
from reference_error import assert_rows_near

from dew.nn.kernels import generation, mixed_sources
from dew.nn.kernels.lowered import kernel_calls
from dew.nn.kernels.templates import assembled, compiling, refusals

pytestmark = [pytest.mark.kernel, COMPILES_ON_CPU]

WIDTH = 256
"""A read's width: two column tiles of a warpgroup's 128 threads."""


def _operands(kind: str, lead=(2, 4, 2), width: int = WIDTH, *, sources: int = 3, rows: int = 2,
              known: bool = True, valid: bool = False, shared: bool = False, partial: bool = False,
              dtype=np.float32):
    """A read's operands of `kind`, drawn so every share is far from its neighbours' rounding: `sources`
    sources over `lead` rows, row weights a batch row's (`[B, 1, ..., rows]`, or every row's `[rows]` where
    `shared`), its queries, starts, bias, identity table and valid sources (the second unread); its last
    source a stream's partial offset where `partial` (`mixed_sources.Partial`, its state and anchor)."""
    rng = np.random.default_rng(len(kind) + sources)
    values = tuple(rng.normal(size=(*lead, width)).astype(dtype) for _ in range(sources))
    if partial:
        anchor = rng.normal(size=(*lead, width)).astype(dtype)
        values = (*values[:-1], mixed_sources.Partial(values[-1] + anchor, anchor))
    at = rng.uniform(size=(rows,) if shared else (lead[0], *(1,) * (len(lead) - 1), rows)).astype(dtype)
    operands = {"queries": rng.normal(size=(rows, width)).astype(dtype) * 0.1,
                "starts": rng.uniform(size=(sources,)).astype(dtype),
                "known": rng.normal(size=(rows, sources)).astype(dtype) if known else None,
                "valid": (np.arange(sources) != 1).astype(dtype) if valid else None,
                "bias": (rng.normal(size=(rows, sources, width)).astype(dtype) * 0.1 if kind == "anchored"
                         else None)}
    return values, at, operands


def _read(kind, at, operands, *, stream: bool, interpret, axes=None, shifted: bool = False):
    def read(sources, queries, starts, bias, known):
        given = dict(operands, queries=queries, starts=starts, bias=bias, known=known)
        return mixed_sources.mixed_sources(sources, at, kind=kind, norm_eps=1e-6, scaled=True, stream=stream,
                                           shifted=shifted, interpret=interpret, axes=axes, **given)
    return read


def _pulled(kind, sources, at, operands, *, stream, interpret, weighed: bool = False, shifted: bool = False):
    """The read's outputs and every differentiable operand's cotangent at fixed output cotangents (its row
    weights' too where `weighed`)."""
    def read(at, *args):
        return _read(kind, at, operands, stream=stream, interpret=interpret, shifted=shifted)(*args)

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
                   rows=2, shared=False, mesh=None, split=None, partial=False, shifted=False):
    """The read interpreted on Mosaic GPU's warpgroups (on `mesh` where given, its sources split along their
    dimension `split` and its row weights along their batch rows, every table whole), its outputs and
    cotangents held to its float64 truth (XLA's arithmetic on float64 operands) within a float32 sum's
    rounding, a row at a time."""
    from jax.sharding import NamedSharding, PartitionSpec

    values, at, operands = _operands(kind, lead, width, sources=sources, rows=rows, valid=valid,
                                     shared=shared, partial=partial)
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
                      interpret=True, **settings)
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


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("split", [0, 2], ids=["its batch rows split", "its features split"])
def test_a_mixed_read_on_a_split_mesh_holds_to_its_float64_truth_on_each_shards_whole_rows(split):
    """An anchored read with its stream and a source unread on two devices whose Explicit data axis splits
    its sources' batch rows, or their features (moved onto the rows, `norm_swiglu.whole_rows`), its row
    weights' batch rows: each shard's walks read whole rows of its own (`manual_map`), the tables whole on
    each, and its outputs (placed back as the sources were) and every cotangent, the tables' summed over the
    shards, within a float32 sum's rounding of the read's float64 truth."""
    from jax.sharding import AxisType, Mesh

    mesh = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    _held_to_truth("anchored", stream=True, valid=True, lead=(2, 4), mesh=mesh, split=split)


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
                                                                 shifted=True)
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
    read = mixed_sources._Read("anchored", 4, 2 * budget, 2048, 1, 1e-6, scaled=True, stream=False)

    def walk_of(tile) -> rows.ColumnWalk:
        partial = 2 if read.n - 1 in tile.sources else 0
        return rows.ColumnWalk(rowed=(1,) * (len(tile.sources) + partial), scalars=(len(tile.rows),),
                               tables=(), outputs=(), sums=0, accumulated=())

    with generation.assumed("sm103"):
        tiles = mixed_sources._tiles(read, walk_of)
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
    """An adapted read's operands of its adapters' products (`mixed_sources.adapter_inputs`) over a looped
    model's bf16 rows of 2048, every operand the program's own (a batch row's weights, trainable tables),
    compiled for a compile-only B300: one row walk (`mixed_anchored_adapted`), its shares noted at each row
    beside its normalized stream, no thread's registers spilled; past it XLA's work the weight rows' query
    and known terms alone, no instruction over the tokens' rows (row 17674 review: constant tables folded
    those products out of the program its witness compiled)."""
    from dew.telemetry.instrumentation import PALLAS, custom_call_kind, hlo_instructions

    # More tokens than a row's features, so the weight rows' products ([D, R_a] as XLA lays them) are no
    # token's.
    lead = (4, 1024)
    values, at, operands = _operands("anchored", lead=lead, width=2048, sources=sources)
    tables = (at, operands["queries"], operands["starts"], operands["bias"], operands["known"])
    specs = (tuple(jax.ShapeDtypeStruct(np.shape(v), jnp.bfloat16) for v in values),
             *(jax.ShapeDtypeStruct(np.shape(table), jnp.float32) for table in tables))

    def inputs(values, at, queries, starts, bias, known):
        return mixed_sources.adapter_inputs(values, at, queries, starts=starts, bias=bias, known=known,
                                            norm_eps=1e-6, scaled=True, dtype=jnp.bfloat16)

    with generation.assumed("sm103"), refusals.scope():
        executable = lowered_for(inputs, specs, "sm103").compile()
        binaries = assembled.binaries(executable)
    launched = [(b.kernel.split("__")[0], b.registers, b.frame) for b in binaries]
    assert [name for name, *_ in launched] == ["mixed_anchored_adapted"], launched
    assert all(not frame for *_, frame in launched), launched
    placed = {"parameter", "get-tuple-element", "bitcast", "tuple"}
    rowed = sorted({(each.op, each.dims) for each in hlo_instructions(executable).values()
                    if not (each.op in placed or custom_call_kind(each.target) in PALLAS)
                    and int(np.prod(each.dims[:-1])) >= int(np.prod(lead))})
    assert not rowed, rowed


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
    7 MB, which it takes), no launch spilling."""
    weighed, launched = _partial_reverse((2, 64, 4), 4, 64, chip, shared=False, weighed=True)
    unweighed, _ = _partial_reverse((2, 64, 4), 4, 64, chip, shared=False, weighed=False)
    held, given = (each.memory_analysis().temp_size_in_bytes for each in (weighed, unweighed))
    assert held <= given, (held, given)
    assert not any(frame for _, _, frame, _ in launched), launched


@pytest.mark.parametrize("adapters", [0, 4], ids=["its reads", "its adapted reads"])
def test_a_looped_models_later_reads_walk_only_their_unadapted_partial_offsets(adapters):
    """A looped model's training step, its later evaluations' reads each over its sources and the stream's
    partial offset (`looping._evaluation`, `attention_residuals.partial_offset`), lowered for a compile-only
    B300 at 256-wide streams: its unadapted reads walk the offset where they read it, a time's weights every
    row's (the anchored read's forward and reverse one row walk each, its reverse its walks' though the step
    takes the row weights' cotangent, row 17742); adapted, no read is a walk, each XLA's arithmetic, which
    fuses the offset and the adapters' products into the read where a walk's operands and fp32 departure
    would be formed around it (row 17566: a looped 40-layer B300 step's XLA traffic 368.6 to 730.8 GB)."""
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


def _anchored_launches(sources: int, shared: bool, width: int = WIDTH
                       ) -> list[tuple[str, assembled.Binary, str]]:
    """An anchored read's forward and its reverse over `sources` 64 bf16 rows of `width` compiled for a
    compile-only B300 (its every row's weights where `shared`): each launch's name, binary and SASS."""
    from dew.nn.kernels.templates import sass

    values, at, operands = _operands("anchored", lead=(64,), width=width, sources=sources, shared=shared)
    specs = tuple(jax.ShapeDtypeStruct(np.shape(v), jnp.bfloat16) for v in values)
    read = _read("anchored", at, operands, stream=False, interpret=None)

    def step(*sources):
        def loss(sources, queries):
            out, = read(sources, queries, operands["starts"], operands["bias"], operands["known"])
            return jnp.sum(out)
        return jax.value_and_grad(loss, argnums=(0, 1))(sources, operands["queries"])

    with generation.assumed("sm103"), refusals.scope():
        executable = lowered_for(step, specs, "sm103").compile()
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
    map, or every row's weights' one row walk. Each row walk's row sums (each source's square and query
    dot, and their cotangents' sums) exchanged together (`scan.summed_together`): its warpgroup barriers
    (`BAR.SYNC`) as many over four sources as over two, where a barrier pair a sum grew with them (row
    17647)."""
    def barriers(sources: int) -> dict[str, int]:
        counted: dict[str, int] = {}
        for name, _, listing in _anchored_launches(sources, shared):
            counted[name] = counted.get(name, 0) + listing.count("BAR.SYNC")
        return counted

    two, four = barriers(2), barriers(4)
    summing = {"mixed_anchored", *(("mixed_anchored_reverse",) if shared else ())}
    launched = SHARED_LAUNCHES if shared else ROW_LAUNCHES
    assert set(two) == set(four) == launched, (two, four)
    assert {name: two[name] for name in summing} == {name: four[name] for name in summing}, (two, four)


@pytest.mark.parametrize("width", [4096, 2048], ids=["past its shared memory", "past a thread's registers"])
def test_an_anchored_reads_reverse_past_a_row_walks_resources_takes_its_column_walks(width):
    """A 16-layer looped model's later read (`ResidualReads(2, TimeReads(8), core_read=True)`: 17 sources)
    under every row's weights, compiled for a compile-only B300: its reverse's row walk would sum each
    source's bias gradient and the query's over its rows in 18 x 4096 fp32 of shared memory, past a
    multiprocessor's, or at 2048 wide hold 279 registers a thread, past the 255 one addresses, so the walk is
    not admitted (`rows.row_walked`) and the reverse takes its sums and map column walks; every launch
    within the shared memory a CTA holds."""
    from dew.nn.kernels import targets

    found = _anchored_launches(17, shared=True, width=width)
    budget = targets.shared_budget(generation.gpu_target("sm103"))
    assert "mixed_anchored_reverse_sums" in {name for name, _, _ in found}, [name for name, _, _ in found]
    assert all(binary.shared <= budget for _, binary, _ in found), [(n, b.shared) for n, b, _ in found]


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
