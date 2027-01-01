"""A depth read's sources scored and weighed in one pass over them (dew.nn.kernels.mixed_sources): Rime's
launch for an H100 (its meaning where a CPU runs it) against the read's float64 truth, forward and reverse,
on one device and on a mesh, and compiled for the Blackwell GPUs a looped model's reads run on."""

import contextlib
import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, rime_routes
from kernel_compile import lowered_for
from reference_error import assert_rows_near

from dew.nn.kernels import assembled, generation, mixed_sources, refusals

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


def _read(kind, at, operands, *, stream: bool, axes=None, shifted: bool = False, copies: bool = False):
    def read(sources, queries, starts, bias, known):
        if copies:
            # Each table one copy a device, as a loop's passes hold its reads' (`sharding.as_replicas`).
            from dew.nn.sharding import as_replicas

            queries, bias, known = (None if table is None else as_replicas(table)
                                    for table in (queries, bias, known))
        given = dict(operands, queries=queries, starts=starts, bias=bias, known=known)
        return mixed_sources.mixed_sources(sources, at, kind=kind, norm_eps=1e-6, scaled=True, stream=stream,
                                           shifted=shifted, axes=axes, **given)
    return read


def _pulled(kind, sources, at, operands, *, stream, weighed: bool = False, shifted: bool = False,
            copies: bool = False, axes=None):
    """The read's outputs and every differentiable operand's cotangent at fixed output cotangents (its row
    weights' too where `weighed`), its tables one copy a device where `copies`, its sources' rows placed by
    their logical `axes` where given."""
    def read(at, *args):
        return _read(kind, at, operands, stream=stream, shifted=shifted, copies=copies, axes=axes)(*args)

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
    """The read on Rime's launch for an H100 (its meaning where the CPU runs it; on `mesh` where given, its
    sources split along their dimension `split` and its row weights along their batch rows, every table
    whole), its outputs and cotangents held to its float64 truth (XLA's arithmetic on float64 operands) within
    a float32 sum's rounding, a row at a time."""
    from jax.sharding import NamedSharding, PartitionSpec

    values, at, operands = _operands(kind, lead, width, sources=sources, rows=rows, valid=valid,
                                     shared=shared, per_token=per_token, partial=partial)
    settings = {"stream": stream, "weighed": weighed, "shifted": shifted}

    def placed(x, dimension: int | None):
        if mesh is None:
            return jnp.asarray(x)
        return jax.device_put(x, NamedSharding(mesh, PartitionSpec(*(
            "data" if axis == dimension else None for axis in range(np.ndim(x))))))

    with rime_routes("sm90"), (
            contextlib.nullcontext() if mesh is None else jax.set_mesh(mesh)):
        got = _pulled(kind, jax.tree.map(lambda value: placed(value, split), values),
                      placed(at, None if shared else 0),
                      {name: None if x is None else placed(x, None) for name, x in operands.items()},
                      copies=copies, axes=axes, **settings)
    with jax.enable_x64(new_val=True):
        wide = functools.partial(np.asarray, dtype=np.float64)
        truth = _pulled(kind, jax.tree.map(wide, values), wide(at),
                        {name: None if x is None else wide(x) for name, x in operands.items()},
                        **settings)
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


def _query_all_reduces(compiled, target_shape: tuple[int, ...]) -> list[str]:
    """Collective ops reducing an array of `target_shape` in `compiled`."""
    from sharded import between_devices

    from dew.telemetry.trace import collective

    return [op.op for op in between_devices(compiled) if not op.op.endswith("-done")
            and ({collective(op.op), *map(collective, op.fused)} & {"all-reduce", "reduce-scatter"})
            for shape in op.shapes if tuple(shape) == target_shape]


WEIGHED = {
    "every row's weights, one row walk": {"kind": "anchored", "shared": True, "lead": (9,), "valid": True},
    "every row's weights, a partial offset shifting its stream": {
        "kind": "anchored", "partial": True, "shifted": True, "shared": True, "lead": (9,)},
    "a batch row's weights, its stream": {"kind": "anchored", "stream": True},
}


@pytest.mark.parametrize("case", list(WEIGHED))
def test_a_mixed_reads_row_weights_take_their_cotangent_beside_every_other(case):
    """A read differentiated in its row weights (a looped model's time reads' hat weights) beside every other
    operand: Rime's reverse launch forms them (`want_dweights`), each row's sums of the query's and bias's
    cotangents and the scores' against the known terms (row 17742: the whole reverse had been its
    meaning's), summed over the rows each weight row serves; within a float32 sum's rounding of the read's
    float64 truth."""
    _held_to_truth(**WEIGHED[case], weighed=True)


"""The reads whose meaning a step takes over a batch row's weights: a mixed read where its walks do not run
(`mixed_sources._reference`), its value and reverse both; an adapted read's inputs, their row walk's reverse
(`mixed_sources._adapted_reference`)."""


@pytest.mark.parametrize("path", ["its launch interpreted", "a B300's model read"])
def test_a_float64_reads_arithmetic_is_float64s_where_its_walks_run(path):
    """A float64 read of a stream's partial offset (a float64 model's under x64), shifting its stream, where
    Rime's launch runs: an H100's (its meaning on a CPU), or a model's read as a B300 chooses it
    (`attention_residuals.anchored_departure`). The launch loads in float32, so it is XLA's arithmetic at its
    own width (`mixed_sources.launches`, row 17743): its shifted stream and every cotangent within float64's
    rounding of the formed read's."""
    from dew.nn import attention_residuals

    with jax.enable_x64(new_val=True):
        values, at, operands = _operands("anchored", known=False, valid=True, partial=True, dtype=np.float64)

        def read(values, queries, *, truth: bool):
            if path == "its launch interpreted" and not truth:
                given = dict(operands, queries=queries)
                with rime_routes("sm90"):
                    out, = mixed_sources.mixed_sources(values, at, kind="anchored", norm_eps=1e-6,
                                                       scaled=True, shifted=True, **given)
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

    def inputs(values, at, operands):
        return mixed_sources.adapter_inputs(values, at, operands["queries"], starts=operands["starts"],
                                            norm_eps=1e-6, scaled=True, dtype=jnp.float32,
                                            **{name: operands[name] for name in given})

    with rime_routes("sm90"):
        got = inputs(values, at, operands)
    meaning = inputs(values, at, operands)
    with jax.enable_x64(new_val=True):
        wide = functools.partial(np.asarray, dtype=np.float64)
        truth = inputs(tuple(map(wide, values)), wide(at),
                       {name: None if x is None else wide(x) for name, x in operands.items()})
    for found in (got, meaning):
        for g, t in zip(found, truth, strict=True):
            g, t = np.asarray(g, np.float64), np.asarray(t)
            assert_rows_near(g.reshape(-1, g.shape[-1]), t.reshape(-1, t.shape[-1]), kind, scaled=2e-5)


"""An anchored read's launches, its forward's and its reverse's: each Rime's one pass over its sources
(`rime.mixed_sources`)."""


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

        with rime_routes("sm90"):
            (_, got_out), got_grads = jax.value_and_grad(
                functools.partial(packed_loss, interpret=True), argnums=(0, 1, 2, 3, 4, 5, 6, 7),
                has_aux=True)(tuple(jnp.asarray(v) for v in vals_np[:-1]), jnp.asarray(vals_np[-1]),
                              jnp.asarray(anchor_np), jnp.asarray(at_np), jnp.asarray(queries_np),
                              jnp.asarray(bias_np), jnp.asarray(adapter_a_np), jnp.asarray(adapter_b_np))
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
    _check_packed_adapted_documents_under_matmul_policies()


def _check_packed_adapted_documents_under_matmul_policies() -> None:
    """Packed two-document per-token knot weights match separate documents forward and backward under both
    BF16 and FP32 (`highest` matmul policy), and a numbered pack through a language-model refinement
    objective compiles on `sm103` with zero spills."""
    from flax import linen as nn
    from test_loop import tiny

    from dew.batch import COORDINATES_FIELD, DOCUMENTS_FIELD, TEXT_KEY
    from dew.layout import Coordinates
    from dew.nn import attention_residuals
    from dew.nn.backbones.decoder_stack import Loop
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

        with jax.default_matmul_precision(policy), rime_routes("sm100"):
            (_, got_out), got_grads = jax.value_and_grad(
                packed_fn, argnums=(0, 1, 2, 3, 4, 5), has_aux=True)(
                tuple(map(cast, packed_vals)), jnp.asarray(packed_at), jnp.asarray(queries_np),
                jnp.asarray(bias_np), cast(adapter_a_np), cast(adapter_b_np))
            (_, ref_out), ref_grads = jax.value_and_grad(
                separate_fn, argnums=(0, 1, 2, 3, 4, 5, 6, 7), has_aux=True)(
                tuple(map(cast, d0)), tuple(map(cast, d1)), jnp.asarray(w0), jnp.asarray(w1),
                jnp.asarray(queries_np), jnp.asarray(bias_np), cast(adapter_a_np), cast(adapter_b_np))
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

    # Rime's attention named, as a host whose cuDNN plans with no device alone lowers a B300's default.
    with generation.assumed("sm103"), refusals.scope(), generation.chosen(attention="rime"):
        lowered = lowered_for(obj_step, (params, batch, step_spec), "sm103")
        exe = lowered.compile()
        assert not refusals.misses()
        bins = assembled.binaries(exe)
    assert bins and not any(b.frame for b in bins), bins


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
    for mode in ("scalar", "batch", "token"):
        for pre in (2, n):
            fx_np = rng.normal(size=(b, s, pre)).astype(np.float32) * 0.3

            def inputs_loss(vals, at, q, st, bi, kn, fx):
                sh, nm = mixed_sources.whole_adapter_inputs(
                    vals, at, q, starts=st, bias=bi, known=kn, valid=valid_np, norm_eps=1e-6, scaled=True,
                    dtype=vals[0].dtype, fixed_scores=fx)
                return jnp.sum(jnp.sin(sh)) + jnp.sum(jnp.cos(nm.astype(jnp.float32)))

            def inputs_ref_loss(vals, at, q, st, _bi, kn, fx):
                # Differentiate portable forward ops directly (no `_adapted_pulled` custom VJP) so dropped
                # query/weight/start cotangents cannot cancel between head and reference.
                wide = vals[0].dtype
                at_w = jnp.asarray(at, wide)
                sh = mixed_sources._portable_shares(
                    list(vals), q, lambda table: jnp.tensordot(at_w, table.astype(wide), axes=1),
                    anchored=True, known=kn, valid=jnp.asarray(valid_np, wide), norm_eps=1e-6, scaled=True,
                    fixed_scores=fx)
                nm, _ = mixed_sources._normalized_stream(vals, st, 1e-6, wide, dtype=wide)
                return jnp.sum(jnp.sin(sh)) + jnp.sum(jnp.cos(nm))

            with rime_routes("sm103"):
                got = jax.value_and_grad(inputs_loss, argnums=(0, 1, 2, 3, 5, 6))(
                    tuple(jnp.asarray(v) for v in vals_np), jnp.asarray(at_forms[mode]),
                    jnp.asarray(queries_np), jnp.asarray(starts_np), jnp.asarray(bias_np),
                    jnp.asarray(kn_np), jnp.asarray(fx_np))
            with jax.enable_x64(new_val=True):
                f64 = functools.partial(np.asarray, dtype=np.float64)
                truth = jax.value_and_grad(inputs_ref_loss, argnums=(0, 1, 2, 3, 5, 6))(
                    tuple(map(f64, vals_np)), f64(at_forms[mode]), f64(queries_np), f64(starts_np),
                    f64(bias_np), f64(kn_np), f64(fx_np))
            for g, t in zip(jax.tree.leaves(got), jax.tree.leaves(truth), strict=True):
                ga, ta = np.asarray(g, np.float64), np.asarray(t)
                assert_rows_near(ga.reshape(-1, ga.shape[-1] if ga.ndim else 1),
                                 ta.reshape(-1, ta.shape[-1] if ta.ndim else 1),
                                 f"adapter_inputs {mode} fixed_scores pre={pre}", scaled=5e-5)


def _check_unified_adapted_shift_parity(rng, vals_np, anchor_np, at_forms, starts_np, queries_np,
                                        bias_np, identities_np, keys_np, a_np, b_np, valid_np) -> None:
    from dew.nn import attention_residuals

    b, s, _ = vals_np[0].shape
    fx_2 = rng.normal(size=(b, s, 2)).astype(np.float32) * 0.3
    # A scalar time's read whose target prefers XLA's departure forms it in XLA under the same pullback
    # (`xla_epilogue`).
    cases = (
        ("scalar_anchored_partial_fx", at_forms["scalar"], True, True, True, False),
        ("scalar_anchored_partial_fx_xla_departure", at_forms["scalar"], True, True, True, True),
        ("batch_anchored_partial_fx", at_forms["batch"], True, True, True, False),
        ("token_anchored_partial_fx", at_forms["token"], True, True, True, False),
        ("batch_mixture_state_none", at_forms["batch"], False, False, False, False),
    )
    for cname, at_np, anchored, shifted_partial, with_fx, epilogue in cases:
        def shift_loss(given, st, anc, at, starts, q, bi, ids, ks, a_m, b_m, fx, *, interpret,
                       anchored=anchored, shifted_partial=shifted_partial, with_fx=with_fx,
                       epilogue=epilogue):
            values = (*given, mixed_sources.Partial(st, anc))
            tables = attention_residuals.ReadTables(
                queries=q, bias=bi if anchored else None, adapter_a=a_m, adapter_b=b_m,
                identities=ids, keys=ks)
            if interpret:
                out = attention_residuals._adapted_shift(
                    values, at, None, starts, tables, valid_np, norm_eps=1e-6, scaled=True,
                    shifted_partial=shifted_partial, fixed_scores=fx if with_fx else None,
                    xla_epilogue=epilogue, interpret=True)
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
        with jax.default_matmul_precision("highest"), rime_routes("sm100"):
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

    # In a bf16 run the departure formed in XLA weighs the sources by their float32 starts, as the shifted
    # path does: the two departures (no held state beside them) agree to their own rounding, where a start
    # rounded to bf16 moves a departure by far more than its ulp.
    def bf16_read(epilogue):
        given = tuple(jnp.asarray(v, jnp.bfloat16) for v in vals_np[:-1])
        values = (*given, mixed_sources.Partial(jnp.asarray(vals_np[-1], jnp.bfloat16),
                                                jnp.asarray(anchor_np, jnp.bfloat16)))
        tables = attention_residuals.ReadTables(
            queries=jnp.asarray(queries_np), bias=jnp.asarray(bias_np), adapter_a=jnp.asarray(a_np),
            adapter_b=jnp.asarray(b_np), identities=jnp.asarray(identities_np), keys=jnp.asarray(keys_np))
        with jax.default_matmul_precision("highest"), rime_routes("sm100"):
            return attention_residuals._adapted_shift(
                values, jnp.asarray(at_forms["scalar"]), None, jnp.asarray(starts_np), tables, valid_np,
                norm_eps=1e-6, scaled=True, shifted_partial=False, xla_epilogue=epilogue, interpret=True)

    formed, shifted = (np.asarray(bf16_read(epilogue), np.float64) for epilogue in (True, False))
    assert_rows_near(formed.reshape(-1, formed.shape[-1]), shifted.reshape(-1, shifted.shape[-1]),
                     "bf16 scalar read formed in XLA", scaled=2.0 ** -12)
    _check_bf16_adapted_shift_grads(vals_np, anchor_np, at_forms, starts_np, queries_np, bias_np,
                                    identities_np, keys_np, a_np, b_np, valid_np)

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
    with jax.default_matmul_precision("highest"), rime_routes("sm100"):
        _, got_hvp = jax.jvp(jax.grad(functools.partial(scalar_obj, interpret=True), argnums=(0, 1, 2, 3)),
                             primals, tangents)
        _, ref_hvp = jax.jvp(jax.grad(functools.partial(scalar_obj, interpret=False), argnums=(0, 1, 2, 3)),
                             primals, tangents)
    for g, t in zip(got_hvp, ref_hvp, strict=True):
        ga, ta = np.asarray(g, np.float64), np.asarray(t, np.float64)
        assert_rows_near(ga.reshape(-1, ga.shape[-1]), ta.reshape(-1, ta.shape[-1]),
                         "unified _adapted_shift HVP", scaled=5e-5)


def _check_bf16_adapted_shift_grads(vals_np, anchor_np, at_forms, starts_np, queries_np, bias_np,
                                    identities_np, keys_np, a_np, b_np, valid_np) -> None:
    """Verify BF16 `d_at`, `d_queries`, and `dA` parity across grouped (`batch`) and per-token (`token`)
    weight forms against the portable forward `_formed_departure` (canonical `_normalized_stream`)."""
    from dew.nn import attention_residuals

    for form_name in ("batch", "token"):
        def bf16_loss(at_in, q_in, a_in, *, interpret):
            given = tuple(jnp.asarray(v, jnp.bfloat16) for v in vals_np[:-1])
            st = jnp.asarray(vals_np[-1], jnp.bfloat16)
            anc = jnp.asarray(anchor_np, jnp.bfloat16)
            values = (*given, mixed_sources.Partial(st, anc))
            tables = attention_residuals.ReadTables(
                queries=q_in, bias=jnp.asarray(bias_np), adapter_a=a_in, adapter_b=jnp.asarray(b_np),
                identities=jnp.asarray(identities_np), keys=jnp.asarray(keys_np))
            if interpret:
                out = attention_residuals._adapted_shift(
                    values, at_in, None, jnp.asarray(starts_np), tables, valid_np, norm_eps=1e-6,
                    scaled=True, shifted_partial=True, interpret=True)
            else:
                formed_v = tuple(v.state - v.anchor if isinstance(v, mixed_sources.Partial) else v
                                 for v in values)
                dep = attention_residuals._formed_departure(
                    formed_v, jnp.asarray(starts_np), at_in, tables, norm_eps=1e-6, scaled=True,
                    valid=valid_np)
                out = (st.astype(dep.dtype) + dep).astype(st.dtype)
            return jnp.sum(jnp.sin(out.astype(jnp.float32)))

        bf16_args = (jnp.asarray(at_forms[form_name]), jnp.asarray(queries_np), jnp.asarray(a_np))
        with jax.default_matmul_precision("highest"), rime_routes("sm100"):
            got_grads = jax.grad(functools.partial(bf16_loss, interpret=True), argnums=(0, 1, 2))(*bf16_args)
            ref_grads = jax.grad(functools.partial(bf16_loss, interpret=False), argnums=(0, 1, 2))(*bf16_args)
        for label, g_got, g_ref in zip(("d_at", "d_queries", "dA"), got_grads, ref_grads, strict=True):
            ga, ta = np.asarray(g_got, np.float64), np.asarray(g_ref, np.float64)
            assert_rows_near(ga.reshape(-1, ga.shape[-1]), ta.reshape(-1, ta.shape[-1]),
                             f"bf16 _adapted_shift {form_name} {label}", scaled=2.0 ** -5)

    # Cancelling opposite-sign BF16 sources: custom VJP recomputation (`_shift_adapter_tile`) must use the
    # same `(Σ w*v) * inv` association as forward (`normalized_stream_tile`), keeping `dA` and `d_at`
    # consistent with forward even where `Σ (w*inv)*v` accumulates start-rounding error under cancellation.
    # Exact dyadic `c_b` (`d_low = 8.0`) and `c_at` keep `d_low` and `d_low * at` exact in BF16 so `dA`
    # isolates `normed_c` rounding directly.
    rng_c = np.random.default_rng(20922)
    b_c, s_c, w_c = vals_np[0].shape
    r_c, rk_c = queries_np.shape[0], a_np.shape[2]
    big = jnp.full((b_c, s_c, w_c), 2048.0, jnp.bfloat16)
    small = jnp.asarray(rng_c.normal(size=(b_c, s_c, w_c)).astype(np.float32) * 0.002, jnp.bfloat16)
    c_vals = (big, (-big).astype(jnp.bfloat16), (-big).astype(jnp.bfloat16), small)
    c_starts = jnp.array([1.0, 0.3, 0.7, 1.0], jnp.float32)
    c_bias = jnp.asarray(bias_np[:, :4, :])
    c_a = jnp.asarray(rng_c.normal(size=(r_c, w_c, rk_c)).astype(np.float32) * 0.2)
    c_b = jnp.full((r_c, rk_c, w_c), 0.125, jnp.float32)
    c_q = jnp.asarray(queries_np)
    dyadic = np.array([[0.5, 0.25, 0.25], [0.25, 0.5, 0.25], [0.25, 0.25, 0.5]], dtype=np.float32)
    c_at = jnp.asarray(dyadic[np.arange(b_c * s_c) % 3].reshape(b_c, s_c, r_c))

    def cancel_loss(at_in, a_in, *, custom):
        tables = attention_residuals.ReadTables(queries=c_q, bias=c_bias, adapter_a=a_in, adapter_b=c_b)
        if custom:
            out = attention_residuals._adapted_shift(
                c_vals, at_in, None, c_starts, tables, None, norm_eps=1e-6, scaled=True,
                shifted_partial=False, interpret=True)
        else:
            out = attention_residuals._formed_departure(
                c_vals, c_starts, at_in, tables, norm_eps=1e-6, scaled=True, valid=None)
        return jnp.sum(out.astype(jnp.float32))

    with jax.default_matmul_precision("highest"), rime_routes("sm100"):
        got_c = jax.grad(functools.partial(cancel_loss, custom=True), argnums=(0, 1))(c_at, c_a)
        ref_c = jax.grad(functools.partial(cancel_loss, custom=False), argnums=(0, 1))(c_at, c_a)
    for label, g_got, g_ref in zip(("d_at", "dA"), got_c, ref_c, strict=True):
        ga, ta = np.asarray(g_got, np.float64), np.asarray(g_ref, np.float64)
        assert_rows_near(ga.reshape(-1, ga.shape[-1]), ta.reshape(-1, ta.shape[-1]),
                         f"bf16 cancelling _adapted_shift {label}", scaled=2.0 ** -7)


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


def _check_adapted_shift_pullback_ir(loss_fn, specs, *, width: int, knots: int, grouped: bool) -> None:
    """Row 21302: grade `_shift_tile_pullback`'s query and knot-weight cotangent contractions by producer
    and operand roles in the typed Jaxpr IR rather than heuristic HLO counts."""
    from dew.nn import programs

    closed = jax.make_jaxpr(
        jax.value_and_grad(loss_fn, argnums=(0, 1, 2, 3, 5, 6, 7, 8)))(*specs)
    tile_bodies = []
    shape = programs.shape_of
    for eqn in programs.equations(closed.jaxpr):
        if eqn.primitive.name != "scan":
            continue
        body = eqn.params["jaxpr"].jaxpr
        carry_n = len(eqn.params["ft_in"].update(eqn.invars).unpack()[1])
        carry_shapes = [shape(var) for var in body.outvars[:carry_n]]
        if (grouped and (width,) in carry_shapes) or (not grouped and (knots, width) in carry_shapes):
            tile_bodies.append(body)
    assert tile_bodies, ("missing reverse tile scan body in typed IR", grouped)
    body = tile_bodies[-1]
    producers = {var: eqn for eqn in body.eqns for var in eqn.outvars}

    def upstream_matching(roots, predicate):
        from jax._src import core as jax_core

        matched, seen, stack = set(), set(), list(roots)
        while stack:
            var = stack.pop()
            if not isinstance(var, jax_core.Var) or var in seen or var not in producers:
                continue
            seen.add(var)
            eqn = producers[var]
            if predicate(eqn):
                matched.add(id(eqn))
            else:
                stack.extend(eqn.invars)
        return matched

    if grouped:
        q_roots = [var for var in body.outvars if shape(var) == (width,)]
        assert q_roots, "missing grouped query carry in reverse tile scan body"
        q_reduces = upstream_matching(
            q_roots,
            lambda eqn: (eqn.primitive.name == "reduce_sum" and tuple(eqn.params.get("axes", ())) == (0,)
                         and len(shape(eqn.invars[0])) == 2 and shape(eqn.invars[0])[1] == width))
        assert len(q_reduces) == 1, ("expected 1 collapsed q_acc column reduction in grouped pullback",
                                     len(q_reduces))
        knot_dots = [eqn for eqn in body.eqns if eqn.primitive.name == "dot_general"
                     and (knots, width) in {shape(v) for v in (*eqn.invars, *eqn.outvars)}]
        assert not knot_dots, knot_dots
    else:
        q_roots = [var for var in body.outvars if shape(var) == (knots, width)]
        assert q_roots, "missing per-token query carry in reverse tile scan body"
        q_grad_dots = upstream_matching(
            q_roots,
            lambda eqn: (eqn.primitive.name == "dot_general"
                         and shape(eqn.outvars[0]) == (knots, width)
                         and len(eqn.invars) == 2
                         and any(len(shape(v)) == 2 and knots in shape(v) for v in eqn.invars)
                         and any(len(shape(v)) == 2 and width in shape(v) for v in eqn.invars)))
        assert len(q_grad_dots) == 1, ("expected 1 collapsed query-gradient dot feeding queries carry",
                                       len(q_grad_dots))
        w_roots = [var for var in body.outvars if len(shape(var)) == 2 and shape(var)[1] == knots]
        assert w_roots, "missing per-token w_part output in reverse tile scan body"
        # Distinguish `q_acc @ queries_w.T` from per-source `bias_w` dots by operand role: `queries_w`
        # enters `body` directly as `[knots, width]`, whereas `bias_w` slices `[knots, sources, width]`.
        q_operand_vars = {var for var in (*body.constvars, *body.invars) if shape(var) == (knots, width)}
        for eqn in body.eqns:
            if (eqn.primitive.name in ("transpose", "convert_element_type", "copy")
                    and any(v in q_operand_vars for v in eqn.invars)):
                q_operand_vars.update(eqn.outvars)
        w_grad_dots = upstream_matching(
            w_roots,
            lambda eqn: (eqn.primitive.name == "dot_general"
                         and len(shape(eqn.outvars[0])) == 2 and shape(eqn.outvars[0])[1] == knots
                         and len(eqn.invars) == 2
                         and any(v in q_operand_vars for v in eqn.invars)
                         and any(shape(v) == (shape(eqn.outvars[0])[0], width) for v in eqn.invars)))
        assert len(w_grad_dots) == 1, ("expected 1 collapsed knot-weight dot against queries_w",
                                       len(w_grad_dots))


def test_adapted_shift_sm103_contracts_2d_without_trk_reductions():
    """Compile `attention_residuals._adapted_shift` forward and value+grad on a compile-only B300 (`sm103`)
    at production widths (`T=8192, D=2048, N=6, knots=3, rank=16, bf16`, across `B=1` grouped, `B=2`
    batch-row grouped, and `B=2` per-token weights): forward takes the native `rime_gemm_` shift-epilogue
    binary (checked directly on the forward executable and `generation.routes()`, not an unrelated reverse
    binary), every adapter contraction lowers as a 2D GEMM (checking both dot outputs and operands), no
    non-contiguous `(0, 2)` `[T, knots, rank]` reduction is emitted, typed reverse tile IR verifies exactly
    one collapsed `q_acc` column reduction (grouped) and exactly one `[knots, tile] @ [tile, width]` query
    dot plus one `[tile, width] @ [width, knots]` knot-weight dot (per-token), zero registers spill, and
    every loop has a concrete trip count `<= 4`."""
    from dew.nn import attention_residuals
    from dew.telemetry import hlo
    from dew.telemetry.instrumentation import declined_launches, hlo_module

    width, sources, knots, rank = 2048, 6, 3, 16
    for b, s, at_shape in ((1, 8192, (1, 1, knots)), (2, 4096, (2, 1, knots)), (2, 4096, (2, 4096, knots))):
        specs = (
            tuple(jax.ShapeDtypeStruct((b, s, width), jnp.bfloat16) for _ in range(sources - 1)),
            jax.ShapeDtypeStruct((b, s, width), jnp.bfloat16),
            jax.ShapeDtypeStruct((b, s, width), jnp.bfloat16),
            jax.ShapeDtypeStruct(at_shape, jnp.float32),
            jax.ShapeDtypeStruct((sources,), jnp.float32),
            jax.ShapeDtypeStruct((knots, width), jnp.float32),
            jax.ShapeDtypeStruct((knots, sources, width), jnp.float32),
            jax.ShapeDtypeStruct((knots, width, rank), jnp.bfloat16),
            jax.ShapeDtypeStruct((knots, rank, width), jnp.bfloat16),
        )

        def forward_out(given, state, anchor, at, starts, queries, bias, adapter_a, adapter_b):
            values = (*given, mixed_sources.Partial(state, anchor))
            tables = attention_residuals.ReadTables(
                queries=queries, bias=bias, adapter_a=adapter_a, adapter_b=adapter_b)
            return attention_residuals._adapted_shift(
                values, at, None, starts, tables, None, norm_eps=1e-6, scaled=True, shifted_partial=True)

        def loss(*args):
            return jnp.sum(forward_out(*args).astype(jnp.float32))

        with generation.assumed("sm103"), generation.routes() as fwd_routes, refusals.scope():
            fwd_exe = lowered_for(forward_out, specs, "sm103").compile()
            fwd_bins = assembled.binaries(fwd_exe)
        assert not declined_launches(fwd_exe), declined_launches(fwd_exe)
        assert any(r.choice is generation.Choice.GROUPED_MATMUL and r.kernel == "rime"
                   for r in fwd_routes), fwd_routes
        fwd_rime = [bin_info for bin_info in fwd_bins if bin_info.kind == "rime"]
        want_prefix = "rime_gmm_" if (b > 1 and at_shape[1] == 1) else "rime_gemm_"
        assert any(bin_info.kernel.startswith(want_prefix) for bin_info in fwd_rime), (
            b, at_shape, want_prefix, fwd_rime)
        assert all(bin_info.frame == 0 and bin_info.registers > 0 for bin_info in fwd_rime), fwd_rime

        with generation.assumed("sm103"), refusals.scope():
            vg_exe = lowered_for(
                jax.value_and_grad(loss, argnums=(0, 1, 2, 3, 5, 6, 7, 8)), specs, "sm103").compile()
            vg_bins = assembled.binaries(vg_exe)
        assert not declined_launches(vg_exe), declined_launches(vg_exe)
        vg_rime = [bin_info for bin_info in vg_bins if bin_info.kind == "rime"]
        assert any(bin_info.kernel.startswith(want_prefix) for bin_info in vg_rime), (
            b, at_shape, want_prefix, vg_rime)
        assert all(bin_info.frame == 0 and bin_info.registers > 0 for bin_info in vg_rime), vg_rime
        walked = hlo.walk(hlo_module(vg_exe))
        by_id = {inst.id: inst for comp in walked.computations for inst in comp.instructions}
        ops = list(hlo.instructions(walked))
        non_minor_reduces = [
            (op.name, tuple(op.proto.dimensions), tuple(op.proto.shape.dimensions))
            for op in ops if op.opcode == "reduce" and tuple(op.proto.dimensions) == (0, 2)
        ]
        assert not non_minor_reduces, non_minor_reduces
        rank3_adapter_dots = []
        for op in ops:
            if not (op.opcode == "dot" or (op.custom_call_target or "").startswith("__cublas")):
                continue
            shapes = [tuple(op.proto.shape.dimensions),
                      *(tuple(by_id[oid].shape.dimensions) for oid in op.proto.operand_ids if oid in by_id)]
            if any(len(dims) >= 3 and (set(dims) & {knots, rank}) and width in dims for dims in shapes):
                rank3_adapter_dots.append((op.name, op.opcode, op.custom_call_target, shapes))
        assert not rank3_adapter_dots, rank3_adapter_dots
        assert any(bin_info.kernel.startswith("rime_rows_mixed_sources_") for bin_info in vg_rime), vg_rime
        loops = [(op.proto.metadata.op_name, hlo.while_trips(op.proto.backend_config))
                 for op in ops if op.opcode == "while"]
        assert not loops, loops
        with generation.chosen(mixed_sources="xla"):
            _check_adapted_shift_pullback_ir(
                loss, specs, width=width, knots=knots, grouped=(at_shape[1] == 1))


def _assert_leaves_near(got, ref, label: str, *, scaled: float) -> None:
    for pos, (got_leaf, ref_leaf) in enumerate(
            zip(jax.tree.leaves(got), jax.tree.leaves(ref), strict=True)):
        got_arr, ref_arr = np.asarray(got_leaf, np.float64), np.asarray(ref_leaf, np.float64)
        assert_rows_near(got_arr.reshape(-1, got_arr.shape[-1] if got_arr.ndim else 1),
                         ref_arr.reshape(-1, ref_arr.shape[-1] if ref_arr.ndim else 1),
                         f"{label} leaf[{pos}] {got_arr.shape}", scaled=scaled)


def _fixed_scores_ref(srcs, at, qs):
    at_over = at if at.ndim == 1 else at[:, :, None, :] if at.ndim == 3 else at
    factor = qs.shape[-1] ** -0.5
    out = []
    for src in srcs:
        inv = jax.lax.rsqrt(jnp.mean(src * src, axis=-1, keepdims=True) + 1e-6)[..., 0]
        if at.ndim == 1:
            q_ld = jnp.einsum("r,lrd->ld", at, qs)
            sc = jnp.einsum("...d,ld->l...", src, q_ld) * inv[None, ...] * factor
        else:
            dots = jnp.einsum("...d,lrd->l...r", src, qs)
            sc = jnp.sum(dots * at_over[None, ...], axis=-1) * inv[None, ...] * factor
        out.append(sc)
    return jnp.sum(jnp.sin(jnp.stack(out, axis=-1)))


def _check_batched_fixed_scores_parity_and_sharding(rng) -> None:
    """Verify `batched_fixed_scores` `value_and_grad`, `jvp`, Auto FSDP and Explicit single-all-reduce
    `Replicas`, and Explicit feature-split (both row-migratable and split-local) backward parity across
    `1D`, `batch`, and `token` weight modes against exact float64 truth."""
    from flax import linen as nn
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn import attention_residuals
    from dew.nn.sharding import as_replicas

    batch, seq, streams, width, sites, knots, n_src = 2, 6, 4, 32, 5, 3, 3
    srcs_np = tuple(rng.normal(size=(batch, seq, streams, width)).astype(np.float32) for _ in range(n_src))
    q_np = rng.normal(size=(sites, knots, width)).astype(np.float32) * 0.2
    a_np = rng.normal(size=(sites, knots, width, 4)).astype(np.float32) * 0.1
    b_np = rng.normal(size=(sites, knots, 4, width)).astype(np.float32) * 0.1
    at_modes = {
        "1d": rng.uniform(size=(knots,)).astype(np.float32),
        "batch": rng.uniform(size=(batch, 1, knots)).astype(np.float32),
        "token": rng.uniform(size=(batch, seq, knots)).astype(np.float32),
    }

    def test_fn(srcs, at, qs, *, copies: bool = False):
        tbl = attention_residuals.ReadTables(as_replicas(qs) if copies else qs, None,
                                             jnp.asarray(a_np, qs.dtype), jnp.asarray(b_np, qs.dtype))
        fx = attention_residuals.batched_fixed_scores(tbl, srcs, at, eps=1e-6, scaled=True)
        assert fx is not None
        return jnp.sum(jnp.sin(fx))

    explicit_data = Mesh(np.asarray(jax.devices()[:2]), ("data",), axis_types=(AxisType.Explicit,))
    auto_fsdp = Mesh(np.asarray(jax.devices()[:2]), ("fsdp",))
    explicit_tp = Mesh(np.asarray(jax.devices()[:2]), ("tensor",), axis_types=(AxisType.Explicit,))
    for mode, at_np in at_modes.items():
        with jax.default_matmul_precision("highest"):
            got_vg = jax.value_and_grad(test_fn, argnums=(0, 1, 2))(
                tuple(map(jnp.asarray, srcs_np)), jnp.asarray(at_np), jnp.asarray(q_np))
            t_srcs = tuple(jnp.asarray(rng.normal(size=s.shape).astype(np.float32)) for s in srcs_np)
            t_at = jnp.asarray(rng.normal(size=at_np.shape).astype(np.float32))
            t_q = jnp.asarray(rng.normal(size=q_np.shape).astype(np.float32))
            got_jvp = jax.jvp(test_fn, (tuple(map(jnp.asarray, srcs_np)), jnp.asarray(at_np),
                                        jnp.asarray(q_np)), (t_srcs, t_at, t_q))
        with jax.enable_x64(new_val=True):
            f64 = functools.partial(np.asarray, dtype=np.float64)
            ref_vg = jax.value_and_grad(_fixed_scores_ref, argnums=(0, 1, 2))(
                tuple(map(f64, srcs_np)), f64(at_np), f64(q_np))
            ref_jvp = jax.jvp(_fixed_scores_ref, (tuple(map(f64, srcs_np)), f64(at_np), f64(q_np)),
                              (tuple(map(f64, t_srcs)), f64(t_at), f64(t_q)))
        _assert_leaves_near(got_vg, ref_vg, f"batched_fixed_scores vg {mode}", scaled=2e-5)
        assert_rows_near(np.asarray([[got_jvp[1]]], np.float64), np.asarray([[ref_jvp[1]]], np.float64),
                         f"batched_fixed_scores jvp {mode}", scaled=2e-5)

        for mesh_name, mesh, row_ax in (("explicit", explicit_data, "data"), ("auto", auto_fsdp, "fsdp")):
            with jax.set_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
                s_sh = tuple(jax.device_put(jnp.asarray(s), NamedSharding(mesh, PartitionSpec(row_ax)))
                             for s in srcs_np)
                a_spec = PartitionSpec() if mode == "1d" else PartitionSpec(row_ax)
                a_sh = jax.device_put(jnp.asarray(at_np), NamedSharding(mesh, a_spec))
                q_sh = jnp.asarray(q_np)
                compiled = jax.jit(jax.grad(functools.partial(test_fn, copies=True), argnums=2)).lower(
                    s_sh, a_sh, q_sh).compile()
                got_rep = compiled(s_sh, a_sh, q_sh)
                whole_q = jax.jit(jax.grad(test_fn, argnums=2))(s_sh, a_sh, q_sh)
            assert_rows_near(np.asarray(got_rep).reshape(-1, width), np.asarray(whole_q).reshape(-1, width),
                             f"batched_fixed_scores {mesh_name} replicas {mode}", scaled=2e-5)
            summed = _query_all_reduces(compiled, q_np.shape)
            assert len(summed) == 1, (mesh_name, mode, summed)

        # Feature-split Explicit TP: rows divisible by tensor migrate to tiled `rows_per_shard` + `Replicas`.
        with jax.set_mesh(explicit_tp), nn.logical_axis_rules(DEFAULT_RULES):
            feat_sh = NamedSharding(explicit_tp, PartitionSpec(None, None, None, "tensor"))
            s_tp = tuple(jax.device_put(jnp.asarray(s), feat_sh) for s in srcs_np)
            a_tp = jax.device_put(jnp.asarray(at_np), NamedSharding(explicit_tp, PartitionSpec()))
            q_tp = jax.device_put(jnp.asarray(q_np), NamedSharding(explicit_tp, PartitionSpec()))
            tp_fn = jax.jit(jax.value_and_grad(functools.partial(test_fn, copies=True), argnums=(0, 1, 2)))
            tp_compiled = tp_fn.lower(s_tp, a_tp, q_tp).compile()
            got_tp = tp_compiled(s_tp, a_tp, q_tp)
        _assert_leaves_near(got_tp, ref_vg, f"batched_fixed_scores explicit_tp {mode}", scaled=2e-4)
        assert len(_query_all_reduces(tp_compiled, q_np.shape)) == 1, mode

    # Unmovable Explicit feature split (`1 x 17 x 32` odd-token prompt on `tensor=2`, row 21299):
    # tiles in place across all 3 modes (f32 + bf16) with feature-sharded queries and exact parity.
    s_odd_f32 = tuple(rng.normal(size=(1, 17, width)).astype(np.float32) for _ in range(3))
    odd_modes = {
        "1d": rng.uniform(size=(knots,)).astype(np.float32),
        "batch": rng.uniform(size=(1, 1, knots)).astype(np.float32),
        "token": rng.uniform(size=(1, 17, knots)).astype(np.float32),
    }
    for src_dtype, tol in ((jnp.float32, 2e-4), (jnp.bfloat16, 2e-2)):
        s_odd = tuple(jnp.asarray(s, src_dtype) for s in s_odd_f32)
        for mode, at_odd in odd_modes.items():
            with jax.default_matmul_precision("highest"):
                ref_odd = jax.value_and_grad(test_fn, argnums=(0, 1, 2))(
                    s_odd, jnp.asarray(at_odd), jnp.asarray(q_np))
                t_s_odd = tuple(jnp.asarray(rng.normal(size=s.shape), src_dtype) for s in s_odd)
                t_a_odd = jnp.asarray(rng.normal(size=at_odd.shape).astype(np.float32))
                t_q_odd = jnp.asarray(rng.normal(size=q_np.shape).astype(np.float32))
                ref_jvp_odd = jax.jvp(test_fn, (s_odd, jnp.asarray(at_odd), jnp.asarray(q_np)),
                                      (t_s_odd, t_a_odd, t_q_odd))
            with jax.set_mesh(explicit_tp), nn.logical_axis_rules(DEFAULT_RULES):
                feat_odd = NamedSharding(explicit_tp, PartitionSpec(None, None, "tensor"))
                rep_tp = NamedSharding(explicit_tp, PartitionSpec())
                s_odd_tp = tuple(jax.device_put(s, feat_odd) for s in s_odd)
                a_odd_tp = jax.device_put(jnp.asarray(at_odd), rep_tp)
                q_odd_tp = jax.device_put(jnp.asarray(q_np), rep_tp)
                odd_fn = jax.jit(jax.value_and_grad(functools.partial(test_fn, copies=True),
                                                    argnums=(0, 1, 2)))
                odd_compiled = odd_fn.lower(s_odd_tp, a_odd_tp, q_odd_tp).compile()
                got_odd = odd_compiled(s_odd_tp, a_odd_tp, q_odd_tp)
                got_jvp_odd = jax.jit(lambda srcs, at, qs, ts, ta, tq: jax.jvp(
                    functools.partial(test_fn, copies=True), (srcs, at, qs), (ts, ta, tq)))(
                    s_odd_tp, a_odd_tp, q_odd_tp,
                    tuple(jax.device_put(ts, feat_odd) for ts in t_s_odd),
                    jax.device_put(t_a_odd, rep_tp), jax.device_put(t_q_odd, rep_tp))
            _assert_leaves_near(got_odd, ref_odd, f"batched_fixed_scores odd {src_dtype} {mode}",
                                scaled=tol)
            assert_rows_near(np.asarray([[got_jvp_odd[1]]], np.float64),
                             np.asarray([[ref_jvp_odd[1]]], np.float64),
                             f"batched_fixed_scores odd {src_dtype} jvp {mode}", scaled=tol)
            assert not _query_all_reduces(odd_compiled, q_np.shape), (src_dtype, mode)


def _check_batched_fixed_scores_mixed_mesh(rng) -> None:
    """Verify `batched_fixed_scores` on a 4-device mixed Explicit+Auto mesh
    (`MeshSpec(fsdp=2, explicit=("data",))` with 4 batch rows): `manual_map -> placed_for_map`
    strips Auto `fsdp` before Explicit resharding and runs single-all-reduce `Replicas` across all 3 modes."""
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec

    from dew.mesh import DEFAULT_RULES
    from dew.nn import attention_residuals
    from dew.nn.sharding import as_replicas
    from dew.training import MeshSpec

    batch, seq, streams, width, sites, knots, n_src = 4, 4, 2, 32, 4, 3, 2
    srcs_np = tuple(rng.normal(size=(batch, seq, streams, width)).astype(np.float32) for _ in range(n_src))
    q_np = rng.normal(size=(sites, knots, width)).astype(np.float32) * 0.2
    a_np = rng.normal(size=(sites, knots, width, 4)).astype(np.float32) * 0.1
    b_np = rng.normal(size=(sites, knots, 4, width)).astype(np.float32) * 0.1
    mixed = MeshSpec(fsdp=2, explicit=("data",)).build(jax.devices()[:4])

    def loss(srcs, at, qs):
        tbl = attention_residuals.ReadTables(as_replicas(qs), None, jnp.asarray(a_np), jnp.asarray(b_np))
        fx = attention_residuals.batched_fixed_scores(tbl, srcs, at, eps=1e-6, scaled=True)
        assert fx is not None
        return jnp.sum(jnp.sin(fx))

    for mode, at_shape in (("1d", (knots,)), ("batch", (batch, 1, knots)), ("token", (batch, seq, knots))):
        at_np = rng.uniform(size=at_shape).astype(np.float32)
        ref = jax.value_and_grad(_fixed_scores_ref, argnums=(0, 1, 2))(
            tuple(map(jnp.asarray, srcs_np)), jnp.asarray(at_np), jnp.asarray(q_np))
        with jax.set_mesh(mixed), nn.logical_axis_rules(DEFAULT_RULES):
            s_sh = tuple(jax.device_put(jnp.asarray(s), NamedSharding(mixed, PartitionSpec("data")))
                         for s in srcs_np)
            a_spec = PartitionSpec() if mode == "1d" else PartitionSpec("data")
            a_sh = jax.device_put(jnp.asarray(at_np), NamedSharding(mixed, a_spec))
            q_sh = jax.device_put(jnp.asarray(q_np), NamedSharding(mixed, PartitionSpec()))
            step = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))
            compiled = step.lower(s_sh, a_sh, q_sh).compile()
            got = compiled(s_sh, a_sh, q_sh)
        _assert_leaves_near(got, ref, f"batched_fixed_scores mixed_mesh {mode}", scaled=2e-4)
        assert len(_query_all_reduces(compiled, q_np.shape)) == 1, mode


def _check_batched_fixed_scores_tp_and_wide_sm103(loss, *, width: int, sites: int, knots: int,
                                                  n_src: int) -> None:
    """Row 21299 + wide 1D/batch & JVP Blackwell memory controls: genuinely unmovable Explicit TP (`1 x 8193`
    and odd-batch/odd-seq `3 x 2745` split on `tensor=2`) tiles in place across BF16 `token` (VJP & JVP) and
    wide FP32 `1d` / `batch` (`batched=True, axis=1`, forward, VJP, & JVP) with zero untiled `[sites, ...,
    knots]` or stacked `[n_src, tokens, D/2]` FP32 bank (~128 MiB per device)."""
    from cold_compiles import uncached
    from flax import linen as nn
    from jax.sharding import NamedSharding, PartitionSpec
    from kernel_compile import compiling_for

    from dew.mesh import DEFAULT_RULES
    from dew.nn import attention_residuals
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.training import MeshSpec
    from dew.training.live_buffers import assignment_of

    odd_seq = 8193
    tp2_gpu = MeshSpec(tensor=2, explicit=("tensor",)).build(compile_only_gpus("sm103", 2))
    odd_feat = NamedSharding(tp2_gpu, PartitionSpec(None, None, "tensor"))
    odd_rep = NamedSharding(tp2_gpu, PartitionSpec())
    odd_srcs = tuple(jax.ShapeDtypeStruct((1, odd_seq, width), jnp.bfloat16, sharding=odd_feat)
                     for _ in range(n_src))
    odd_at = jax.ShapeDtypeStruct((1, odd_seq, knots), jnp.float32, sharding=odd_rep)
    odd_q = jax.ShapeDtypeStruct((sites, knots, width), jnp.float32, sharding=odd_rep)
    odd_a = jax.ShapeDtypeStruct((sites, knots, width, 4), jnp.bfloat16, sharding=odd_rep)
    odd_b = jax.ShapeDtypeStruct((sites, knots, 4, width), jnp.bfloat16, sharding=odd_rep)

    def fwd_scores(srcs, at, qs, a_m, b_m):
        tbl = attention_residuals.ReadTables(qs, None, a_m, b_m)
        fx = attention_residuals.batched_fixed_scores(tbl, srcs, at, eps=1e-6, scaled=True)
        assert fx is not None
        return fx

    def jvp_scores(srcs, at, qs, a_m, b_m, t_srcs, t_at, t_qs):
        return jax.jvp(lambda s, a, q: fwd_scores(s, a, q, a_m, b_m), (srcs, at, qs), (t_srcs, t_at, t_qs))

    with (uncached(), compiling_for("sm103", tp2_gpu), jax.set_mesh(tp2_gpu),
          nn.logical_axis_rules(DEFAULT_RULES)):
        odd_compiled = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2))).trace(
            odd_srcs, odd_at, odd_q, odd_a, odd_b).lower().compile()
        odd_jvp_compiled = jax.jit(jvp_scores).trace(
            odd_srcs, odd_at, odd_q, odd_a, odd_b, odd_srcs, odd_at, odd_q).lower().compile()
    for label, comp in (("odd bf16 token vg", odd_compiled), ("odd bf16 token jvp", odd_jvp_compiled)):
        ivs = assignment_of(comp).intervals()
        assert ivs is not None
        untiled_dots = [(iv.instruction, iv.shape) for iv in ivs
                        if iv.dtype == "f32" and odd_seq in iv.shape and knots in iv.shape
                        and sites in iv.shape]
        assert not untiled_dots, (label, untiled_dots)
        odd_full_wide = [(iv.instruction, iv.shape) for iv in ivs
                         if iv.dtype == "f32" and odd_seq in iv.shape and (width // 2) in iv.shape]
        assert not odd_full_wide, (label, odd_full_wide[:6])

    wide_cases = (
        # Both batch=3 and seq=2745 (= 5 * 549) are odd so tensor=2 cannot migrate onto either leading axis;
        # `549` divides `2745` evenly so tiled `batched=True, axis=1` emits zero tail concatenate copy too.
        ("wide f32 batch", (3, 2745, width), (3, 1, knots)),
        ("wide f32 1d", (1, odd_seq, width), (knots,)),
    )
    for label, src_shape, at_shape in wide_cases:
        w_srcs = tuple(jax.ShapeDtypeStruct(src_shape, jnp.float32, sharding=odd_feat) for _ in range(n_src))
        w_at = jax.ShapeDtypeStruct(at_shape, jnp.float32, sharding=odd_rep)
        stacked_elems = n_src * src_shape[0] * src_shape[1] * (width // 2)
        with (uncached(), compiling_for("sm103", tp2_gpu), jax.set_mesh(tp2_gpu),
              nn.logical_axis_rules(DEFAULT_RULES)):
            w_fwd = jax.jit(fwd_scores).trace(w_srcs, w_at, odd_q, odd_a, odd_b).lower().compile()
            w_vg = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2))).trace(
                w_srcs, w_at, odd_q, odd_a, odd_b).lower().compile()
            w_jvp = jax.jit(jvp_scores).trace(
                w_srcs, w_at, odd_q, odd_a, odd_b, w_srcs, w_at, odd_q).lower().compile()
        assert w_fwd.memory_analysis().temp_size_in_bytes < 64 * 1024 * 1024, (
            label, "fwd", w_fwd.memory_analysis().temp_size_in_bytes)
        assert w_vg.memory_analysis().temp_size_in_bytes < 96 * 1024 * 1024, (
            label, "vg", w_vg.memory_analysis().temp_size_in_bytes)
        assert w_jvp.memory_analysis().temp_size_in_bytes < 96 * 1024 * 1024, (
            label, "jvp", w_jvp.memory_analysis().temp_size_in_bytes)
        for kind, comp in (("fwd", w_fwd), ("vg", w_vg), ("jvp", w_jvp)):
            ivs = assignment_of(comp).intervals()
            assert ivs is not None
            stacked = [(iv.instruction, iv.shape) for iv in ivs
                       if iv.dtype == "f32" and math.prod(iv.shape) >= stacked_elems]
            assert not stacked, (label, kind, stacked[:6])


def _check_span_reads_coalesces_sublayer_fixed_scores(rng) -> None:
    """`spanned.span_reads` with `sublayers=True` and `adapter_rank > 0` coalesces `loop_reads` and
    `loop_mid_reads` into one `2 * L`-site `batched_fixed_scores` pass (halving fixed-source HBM reads and
    RMS normalizations while holding float64 value/grad parity)."""
    import dataclasses

    from model_support import TINY_DECODER

    from dew.nn import programs as dew_programs
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_stack import Loop
    from dew.nn.pass_rules import ResidualReads, TimeReads

    layers, width = 5, TINY_DECODER["emb_features"]
    rule = ResidualReads.loop_res(1, TimeReads(3), adapter_rank=4)
    model = CausalTransformer(**{
        "vocab_size": 37, **TINY_DECODER, "num_layers": layers, "dtype": jnp.float32,
        "tie_embeddings": False, "loop": Loop(2, step_norm=False, rule=rule),
    })
    tokens = jnp.asarray(rng.integers(0, 37, size=(2, 12), dtype=np.int32))
    variables = jax.jit(model.init)(jax.random.key(20922), tokens)

    # Perturb zero-initialized loop queries and adapter_b so both `loop_reads` and `loop_mid_reads` fixed
    # scores and their gradients are active and distinct.
    activated: set[str] = set()

    def activate(path, leaf):
        names = tuple(getattr(key, "key", "") for key in path)
        if any(name.startswith("loop_read_") for name in names) and any(
                name.startswith(("query_", "adapter_b")) for name in names):
            activated.update(name for name in names if name.startswith("loop_read_"))
            return jnp.asarray(rng.normal(size=leaf.shape).astype(np.float32) * 0.25, leaf.dtype)
        return leaf

    params = jax.tree_util.tree_map_with_path(activate, variables["params"])
    assert any(n.startswith("loop_read_mlp_") for n in activated), activated
    assert any(n.startswith("loop_read_") and not n.startswith("loop_read_mlp_")
               for n in activated), activated
    rest = {k: v for k, v in variables.items() if k != "params"}

    def step_loss(p):
        logits = model.apply({"params": p, **rest}, tokens, train=True)
        assert isinstance(logits, jax.Array)
        return jnp.sum(jnp.sin(logits.astype(jnp.float32)))

    traced = jax.make_jaxpr(step_loss)(params)
    flat_tokens = int(math.prod(tokens.shape))
    # Coalesced `batched_fixed_scores` emits tiled `[tile, width] @ [width, 2*layers] -> [tile, 2*layers]`
    # fixed-source dots instead of two separate `[tile, layers]` dots.
    fixed_dots: list[tuple[int, int]] = []
    for eqn in dew_programs.equations(traced.jaxpr):
        if eqn.primitive is not jax.lax.dot_general_p:
            continue
        out_sh = dew_programs.shape_of(eqn.outvars[0])
        if (len(out_sh) == 2 and 0 < out_sh[0] <= flat_tokens and out_sh[1] in (layers, 2 * layers)
                and any(dew_programs.shape_of(v) == (out_sh[0], width) for v in eqn.invars)):
            fixed_dots.append((int(out_sh[0]), int(out_sh[1])))
    assert any(cols == 2 * layers for _, cols in fixed_dots), fixed_dots
    assert not any(cols == layers for _, cols in fixed_dots), fixed_dots

    with jax.default_matmul_precision("highest"):
        got_v, got_g = jax.value_and_grad(step_loss)(params)
    with jax.enable_x64(new_val=True):
        model_f64 = dataclasses.replace(model, dtype=jnp.float64)
        p64 = jax.tree.map(lambda x: jnp.asarray(np.asarray(x, np.float64)), params)
        r64 = jax.tree.map(lambda x: jnp.asarray(np.asarray(x, np.float64))
                           if jnp.issubdtype(x.dtype, jnp.floating) else x, rest)

        def step_loss_f64(p):
            # Compare against the unspanned (`layer_scan="plain"`) route so `span_reads` coalescing/slicing
            # is verified against an independent per-layer forward/reverse rather than itself.
            with generation.chosen(layer_scan="plain"):
                logits = model_f64.apply({"params": p, **r64}, tokens, train=True)
            assert isinstance(logits, jax.Array)
            return jnp.sum(jnp.sin(logits))

        ref_v, ref_g = jax.value_and_grad(step_loss_f64)(p64)
    assert_rows_near(np.asarray([[got_v]], np.float64), np.asarray([[ref_v]], np.float64),
                     "span_reads coalesced sublayers value", scaled=2e-4)
    _assert_leaves_near(got_g, ref_g, "span_reads coalesced sublayers grad", scaled=5e-4)


@pytest.mark.mesh(devices=4)
def test_batched_fixed_scores_streams_tiles_without_saved_fp32_sources():
    """`batched_fixed_scores` uses a bound tiled pullback across `1D`, `batch`, and `token` modes
    keeping float64 parity (value, grad, jvp), single-all-reduce `Replicas` on Auto FSDP, Explicit data,
    mixed Explicit+Auto, row-migratable Explicit TP, and unmovable odd-token Explicit TP (row 21299),
    coalesces `sublayers=True` attention and feed-forward queries in `spanned.span_reads`, and emits zero
    full-width FP32 source buffers, untiled `[L, B, S, r]` intermediates, or stacked wide source banks in
    compiled `sm103` forward, `value_and_grad`, and `jvp` HLO."""
    from cold_compiles import uncached

    from dew.nn import attention_residuals
    from dew.training.live_buffers import assignment_of

    rng = np.random.default_rng(21247)
    _check_batched_fixed_scores_parity_and_sharding(rng)
    _check_batched_fixed_scores_mixed_mesh(rng)
    _check_span_reads_coalesces_sublayer_fixed_scores(rng)

    batch, seq, streams, width, sites, knots, n_src = 2, 2048, 4, 2048, 16, 3, 4
    full_elems = batch * seq * streams * width
    src_specs = tuple(jax.ShapeDtypeStruct((batch, seq, streams, width), jnp.bfloat16) for _ in range(n_src))
    q_spec = jax.ShapeDtypeStruct((sites, knots, width), jnp.float32)
    a_spec = jax.ShapeDtypeStruct((sites, knots, width, 4), jnp.bfloat16)
    b_spec = jax.ShapeDtypeStruct((sites, knots, 4, width), jnp.bfloat16)

    def loss(srcs, at, qs, a_m, b_m):
        tbl = attention_residuals.ReadTables(qs, None, a_m, b_m)
        fx = attention_residuals.batched_fixed_scores(tbl, srcs, at, eps=1e-6, scaled=True)
        assert fx is not None
        return jnp.sum(jnp.sin(fx))

    for mode, at_shape in (("1d", (knots,)), ("batch", (batch, 1, knots)), ("token", (batch, seq, knots))):
        at_spec = jax.ShapeDtypeStruct(at_shape, jnp.float32)
        with uncached():
            compiled = lowered_for(
                jax.value_and_grad(loss, argnums=(0, 1, 2)),
                (src_specs, at_spec, q_spec, a_spec, b_spec), "sm103",
            ).compile()
        intervals = assignment_of(compiled).intervals()
        assert intervals is not None
        full_wide = [(iv.instruction, iv.shape) for iv in intervals
                     if iv.dtype == "f32" and math.prod(iv.shape) >= full_elems]
        assert not full_wide, (mode, full_wide[:6])
        temp_bytes = compiled.memory_analysis().temp_size_in_bytes
        # 4 bf16 sources = 268.4 MiB; parent materializes/saves >= 4 full f32 copies (> 650 MiB).
        assert temp_bytes < 450 * 1024 * 1024, (mode, temp_bytes)

    _check_batched_fixed_scores_tp_and_wide_sm103(loss, width=width, sites=sites, knots=knots, n_src=n_src)
