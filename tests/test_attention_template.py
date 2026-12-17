"""Attention template shared core (`templates.attention`): fixture geometries/cases, `Hooks` pytree
contract, prologue side-width keying, `attention_products` SUM/Banded oracles, `windowed`, and GPU `_runs`."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.layout import coordinates
from dew.nn.attention_masks import alibi_slopes
from dew.nn.documents import CrossDocuments
from dew.nn.inputs import counted_places
from dew.nn.kernels.templates import attention as template
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.visibility import windowed

QUERIES, KEYS, ROWS = 100, 96, 2
LENGTHS, STARTS = (96, 61), (0, 17)
SEEDS, SINKS, SOFTCAP = 8, (0.5, -1.0, 2.0, -3.0), 0.5
DTYPES = [jnp.float32, jnp.bfloat16]
OPTIONS = ((20, 4, 10), (10, 3, 12))
ONE_RUN = {"band": 12}

CASES = {
    "full": {},
    "causal": {"causal": True},
    "causal-window": {"causal": True, "sliding_window": 24},
    "two-sided-window": {"sliding_window": 24},
    "chunk": {"chunk": 32},
    "causal-chunk": {"causal": True, "chunk": 32},
    "documents": {"segment_ids": "own"},
    "causal-documents-window": {"causal": True, "sliding_window": 24, "segment_ids": "own"},
    "cross-documents": {"segment_ids": "cross"},
    "cross-causal": {"causal": True, "segment_ids": "cross"},
    "cross-window": {"sliding_window": 24, "segment_ids": "cross"},
    "cross-causal-window": {"causal": True, "sliding_window": 24, "segment_ids": "cross"},
    "lengths": {"lengths": True},
    "lengths-starts": {"lengths": True, "starts": True},
    "documents-lengths": {"segment_ids": "own", "lengths": True},
    "cross-causal-lengths-starts": {"causal": True, "segment_ids": "cross", "lengths": True, "starts": True},
    "documents-causal-chunk-places": {"causal": True, "chunk": 16, "segment_ids": "own", "positions": True},
    "cross-causal-chunk": {"causal": True, "chunk": 32, "segment_ids": "cross"},
    "widest-window": {"sliding_window": 2 ** 31 - 1},
    "causal-widest-window": {"causal": True, "sliding_window": 2 ** 31 - 1},
    "block-causal": {"causal": True, "block_groups": True},
    "documents-block-causal-window": {"causal": True, "sliding_window": 24, "segment_ids": "own",
                                      "block_groups": True},
    "cross-block-causal-window": {"causal": True, "sliding_window": 24, "segment_ids": "cross",
                                  "block_groups": True},
    "valid": {"valid": True},
    "causal-window-valid": {"causal": True, "sliding_window": 24, "valid": True},
    "documents-causal-valid": {"causal": True, "segment_ids": "own", "valid": True},
    "cross-causal-window-valid": {"causal": True, "sliding_window": 24,
                                  "segment_ids": "cross", "valid": True},
    "documents-window-valid-places": {"causal": True, "sliding_window": 24, "segment_ids": "own",
                                      "valid": True, "positions": True},
}
RUN_CASES = {
    "runs": {"runs": True},
    "runs-window-places": {"runs": True, "sliding_window": 6, "positions": True},
    "runs-causal": {"runs": True, "causal": True},
    "runs-documents-valid": {"runs": True, "segment_ids": "own", "valid": True},
    "runs-chunk-places": {"runs": True, "chunk": 8, "positions": True},
}


def own_documents():
    return jnp.asarray([[1] * 30 + [2] * 40 + [3] * 20 + [0] * 10, [4] * 55 + [5] * 45], jnp.int32)


def cross_documents():
    queries = jnp.asarray([[2] * 20 + [1] * 50 + [0] * 30, [7] * 100], jnp.int32)
    keys = jnp.asarray([[1] * 60 + [2] * 30 + [0] * 6, [7] * 70 + [8] * 26], jnp.int32)
    return CrossDocuments(queries, keys)


def key_validity(keys: int) -> jax.Array:
    index = np.arange(QUERIES)
    first = ~((index == 5) | ((index >= 28) & (index < 33)) | ((index >= 40) & (index < 45)))
    second = (index % 7 != 3) & ~((index >= 60) & (index < 90))
    return jnp.asarray(np.stack([first, second])[:, :keys])


def decision_runs() -> tuple[np.ndarray, np.ndarray]:
    runs = np.zeros((ROWS, QUERIES, 6, 2), np.int32)
    places = np.zeros((ROWS, QUERIES), np.int32)
    for row, (prefix, count, width) in enumerate(OPTIONS):
        after = prefix + count * width
        fragments = [(0, prefix), *((prefix + k * width, prefix + (k + 1) * width) for k in range(count)),
                     (after, QUERIES)]
        places[row] = np.concatenate([np.arange(prefix), *(np.arange(prefix, prefix + width),) * count,
                                      np.arange(prefix + width, prefix + width + QUERIES - after)])
        for query in range(QUERIES):
            option = (query - prefix) // width if prefix <= query < after else None
            kept = fragments if option is None else [fragments[0], fragments[1 + option], fragments[-1]]
            runs[row, query, :len(kept)] = kept
    return runs, places


def band_runs(width: int) -> np.ndarray:
    index = np.arange(QUERIES, dtype=np.int32)
    run = np.stack([np.maximum(index + 1 - width, 0), index + 1], axis=-1)
    return np.broadcast_to(run[None, :, None], (ROWS, QUERIES, 1, 2))


def geometry(case: dict) -> tuple[int, int]:
    own = (case.get("segment_ids") == "own" or case.get("runs") or case.get("band")
           or (case.get("block_groups") and case.get("segment_ids") is None))
    return (QUERIES, QUERIES) if own else (QUERIES, KEYS)


def block_groups(keys: int = QUERIES) -> tuple[np.ndarray, np.ndarray]:
    first = np.full((ROWS, QUERIES), -1, np.int32)
    for row, runs in enumerate((((3, 4), (10, 22), (25, 35), (50, 60), (58, 64), (68, 72), (90, 100)),
                                ((0, 1), (40, 50), (52, 58), (60, 61), (66, 99)))):
        for group, (lo, hi) in enumerate(runs):
            first[row, lo:hi] = group
    second = np.full((ROWS, QUERIES), -1, np.int32)
    second[:, 15:40] = 7
    second[:, 41:43] = 8
    return first[:, :keys], second[:, :keys]


def arguments(case: dict) -> dict:
    # "shared": one row of documents every row of the call reads.
    ids = {"own": own_documents, "cross": cross_documents, "shared": lambda: own_documents()[:1]}
    kw = {name: value for name, value in case.items() if name in ("causal", "sliding_window", "chunk")}
    if "segment_ids" in case:
        kw["segment_ids"] = ids[case["segment_ids"]]()
    if case.get("lengths"):
        kw["lengths"] = jnp.asarray(LENGTHS, jnp.int32)
    if case.get("starts"):
        kw["starts"] = jnp.asarray(STARTS, jnp.int32)
    if case.get("block_groups"):
        kw["block_groups"], kw["image_groups"] = map(jnp.asarray, block_groups(geometry(case)[1]))
    if case.get("valid"):
        kw["valid"] = key_validity(geometry(case)[1])
    if case.get("band"):
        kw["runs"] = jnp.asarray(band_runs(case["band"]))
    if case.get("runs"):
        runs, places = decision_runs()
        kw["runs"] = jnp.asarray(runs)
        if case.get("positions"):
            kw["positions"] = (jnp.asarray(places), jnp.asarray(places))
            return kw
    if case.get("positions"):
        places = (coordinates(segments=kw["segment_ids"]).positions if "valid" not in kw
                  else counted_places(kw["segment_ids"], kw["valid"]))
        kw["positions"] = (places, places)
    return kw


def case_keep(case: dict) -> np.ndarray:
    queries, keys = geometry(case)
    return np.asarray(template.dense(template.spans(queries, keys, ROWS, **arguments(case))))


def drawing(queries: int, keys: int, dtype=jnp.float32, width: int = 32, value_width: int = 32):
    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        shapes = ((queries, 4, width), (keys, 2, width), (keys, 2, value_width))
        return tuple(jax.random.normal(s, (ROWS, *shape), jnp.float32).astype(dtype)
                     for s, shape in zip(streams, shapes, strict=True))

    return draw


def hooks_for(names, queries, value_width, gate=None):
    def score_mod(s, _q, k_pos, *params):
        if "softcap" in names:
            s = SOFTCAP * jnp.tanh(s / SOFTCAP)
        if "alibi" in names:
            s = s + params[0].astype(s.dtype) * k_pos.astype(s.dtype)
        return s

    def output_mod(o, gate_in):
        return o * jax.nn.sigmoid(gate_in.astype(o.dtype))

    params = ((Side(jnp.asarray(alibi_slopes(4), jnp.float32), template.Kind.HEAD),)
              if "alibi" in names else ())
    initial = (template.sinks(jnp.asarray(SINKS, jnp.float32), ROWS, queries, value_width)
               if "sinks" in names else None)
    output = Hook(output_mod, (Side(jnp.asarray(gate), template.Kind.OUTPUT),)) if "gate" in names else Hook()
    return template.Hooks(score=Hook(score_mod if params or "softcap" in names else None, params),
                          initial=initial, output=output)


def test_hooks_pytree_prologue_keying_window_and_document_runs():
    """`Hooks` pytree tracing (row 6133), prologue side-width keying, `windowed` wrap-freedom, and
    row 15740 GPU unrolled binary search vs CPU sort `_runs`."""
    from reference_error import equations

    from dew.nn import programs
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import attention_mosaic

    # Hooks pytree compiles once and differentiates into matching structure.
    q_w, k_w = geometry(CASES["causal-window"])
    sp_w = template.spans(q_w, k_w, ROWS, **arguments(CASES["causal-window"]))
    query, key, value = drawing(q_w, k_w)(0)
    traces = []

    def attend(hooks):
        traces.append(hooks)
        return template.reference(query, key, value, sp_w, hooks)

    compiled = jax.jit(attend)
    alibi = hooks_for(("softcap", "sinks", "alibi"), q_w, 32)
    out0, out1 = compiled(alibi), compiled(jax.tree.map(lambda leaf: 2 * leaf, alibi))
    assert len(traces) == 1 and not np.array_equal(np.asarray(out0), np.asarray(out1))
    grads = jax.grad(lambda h: jnp.sum(attend(h)))(alibi)
    assert jax.tree.structure(grads) == jax.tree.structure(alibi)
    assert all(np.isfinite(np.asarray(leaf)).all() for leaf in jax.tree.leaves(grads))
    assert np.abs(np.asarray(grads.score.sides[0].value)).sum() > 0

    # Prologue side-width keying inside `tuning.one_call`.
    def scale_leading(q, _pos, table):
        return q.at[:, :table.shape[-1]].multiply(table)

    narrow = attention_mosaic.MosaicForward(
        query_mod=scale_leading, query_kinds=(template.Kind.OUTPUT,), query_dtypes=("bfloat16",),
        query_widths=(16,), query_width=64, query_dtype="bfloat16")
    wide, full, implicit = (dataclasses.replace(narrow, query_widths=w) for w in ((32,), (64,), ()))
    exp_n, exp_w, exp_f = (op.traced("query_mod", scale_leading) for op in (narrow, wide, full))
    assert len({exp_n, exp_w, exp_f}) == 3

    @tuning.one_call
    def inside():
        return tuple(op.traced("query_mod", scale_leading) for op in (narrow, wide, full, implicit))

    assert inside() == (exp_n, exp_w, exp_f, exp_f)

    # Two-sided `windowed` never wraps across unsigned/signed extremes.
    for dt, qv, kv, want in (
            (jnp.uint32, 2, 1, True), (jnp.uint32, 1, 2, True), (jnp.uint32, 4, 1, False),
            (jnp.int8, 127, -2, False), (jnp.int8, -2, 127, False),
            (jnp.int32, 2**31 - 1, -2, False), (jnp.int32, -1, 0, True)):
        assert bool(windowed(jnp.asarray(qv, dt), jnp.asarray(kv, dt), 2, causal=False)) == want

    # Row 15740: GPU unrolled binary search (1 sort) vs CPU sort, matching exact document mask.
    def lowered_sorts(jaxpr, platform: str) -> int:
        return sum(1 if e.primitive is jax.lax.sort_p else lowered_sorts(exp, platform)
                   for e in equations(jaxpr, platform=platform)
                   if e.primitive is jax.lax.sort_p or (exp := programs.high_expansion(e)) is not None)

    interleaved = np.asarray([[2, 1, 2, 0, 1, 3, 0, 3], [1, 1, 2, 2, 3, 3, 0, 0]], np.int32)
    traced = jax.make_jaxpr(lambda s: template.spans(8, 8, 2, causal=True, segment_ids=s))(
        jnp.asarray(interleaved))
    cuda_sorts, cpu_sorts = lowered_sorts(traced.jaxpr, "cuda"), lowered_sorts(traced.jaxpr, "cpu")
    assert cuda_sorts == 1 and cpu_sorts > cuda_sorts

    cross_k = np.asarray([[1, 1, 2, 2, 3, 3, 0, 0], [1, 2, 2, 4, 4, 4, 0, 0]], np.int32)
    cross_q = np.asarray([[2, 9, 1, 0, 3, 2, 5, 1], [4, 0, 3, 1, 2, 9, 4, 0]], np.int32)
    tri = np.arange(8)[None, None, :] <= np.arange(8)[None, :, None]
    for segs, qa, ka, causal in (
            (jnp.asarray(interleaved), interleaved, interleaved, True),
            (jnp.asarray(interleaved), interleaved, interleaved, False),
            (CrossDocuments(jnp.asarray(cross_q), jnp.asarray(cross_k)), cross_q, cross_k, False)):
        got = template.spans(8, 8, 2, causal=causal, segment_ids=segs)
        same = (qa[:, :, None] == ka[:, None, :]) & (qa[:, :, None] != 0)
        any_k = same.any(axis=-1)
        first_k, last_k = np.where(any_k, same.argmax(axis=-1), 0), np.where(
            any_k, 8 - same[:, :, ::-1].argmax(axis=-1), 0)
        exp_end = np.where(any_k, np.minimum(np.arange(8)[None, :] + 1, last_k), 0) if causal else last_k
        np.testing.assert_array_equal(np.asarray(got.start), first_k)
        np.testing.assert_array_equal(np.asarray(got.end), exp_end)
        np.testing.assert_array_equal(np.asarray(template.dense(got)), same & tri if causal else same)


def test_attention_products_sum_and_banded_match_exact_dyadic_oracle():
    """`attention_products.attend` `SUM` and `Banded` match exact dyadic outputs and gradients (f32/f64)."""
    from dew.nn.kernels.templates import attention_products as products, attention_route

    spans = template.spans(4, 4, 1)
    q0 = jnp.broadcast_to(jnp.asarray([1.0, 0.0], jnp.float32), (1, 4, 1, 2))
    q1 = jnp.broadcast_to(jnp.asarray([0.0, 1.0], jnp.float32), (1, 4, 1, 2))
    k0, k1 = q1, q0
    value = jnp.asarray([[[[1.0, 0.0]], [[2.0, 0.0]], [[4.0, 0.0]], [[8.0, 0.0]]]], jnp.float32)
    cotangent = jnp.ones_like(value)

    def vjp_of(fn, qs, ks, v, do):
        out, pull = jax.vjp(fn, qs, ks, v)
        return out, *pull(do)

    got_sum = vjp_of(lambda qp, kp, v: products.attend(
        qp, kp, v, spans, products.SUM, scale=1.0, natural=True, accurate=True), (q0, q1), (k0, k1),
        value, cotangent)
    ref_sum = vjp_of(lambda qp, kp, v: attention_route.attend(
        jnp.concatenate(qp, axis=-1), jnp.concatenate(kp, axis=-1), v, spans,
        scale=1.0, natural=True, accurate=True), (q0, q1), (k0, k1), value, cotangent)
    for mine, theirs in zip(jax.tree.leaves(got_sum), jax.tree.leaves(ref_sum), strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))

    vals = np.asarray([1.0, 2.0, 4.0, 8.0], np.float64)
    mean, ds = vals.mean(), (vals - vals.mean()) / 4.0
    near = np.isin(np.arange(4)[:, None] - np.arange(4)[None, :], (-1, 0, 1))
    for dtype, x64 in ((jnp.float32, False), (jnp.float64, True)):
        with jax.enable_x64(new_val=x64):
            out, (dq0, dq1), (dk0, dk1), dv = vjp_of(
                lambda qp, kp, v: products.attend(
                    qp, kp, v, spans, products.Banded((1,)), scale=1.0, natural=True, accurate=True),
                (q0.astype(dtype), q1.astype(dtype)), (k0.astype(dtype), k1.astype(dtype)),
                value.astype(dtype), cotangent.astype(dtype))
        od = np.asarray(out).dtype
        assert od == np.dtype(dtype)
        np.testing.assert_array_equal(np.asarray(out)[0, :, 0, 0], np.full((4,), mean, od))
        np.testing.assert_array_equal(np.asarray(dq0)[0, :, 0, 1], (near * ds[None, :]).sum(1).astype(od))
        np.testing.assert_array_equal(np.asarray(dq1)[0, :, 0, 0], ((~near) * ds[None, :]).sum(1).astype(od))
        np.testing.assert_array_equal(np.asarray(dk0)[0, :, 0, 0], (near * ds[None, :]).sum(0).astype(od))
        np.testing.assert_array_equal(np.asarray(dk1)[0, :, 0, 1], ((~near) * ds[None, :]).sum(0).astype(od))
        np.testing.assert_array_equal(np.asarray(dv)[0, :, 0, 0], np.ones((4,), od))


@pytest.mark.mesh(devices=2)
def test_a_calls_maps_of_its_keys_are_its_own_where_an_explicit_axis_splits_its_intervals_rows():
    """Row 16548: a call's spans whose intervals an Explicit axis of two splits by rows while its documents'
    ids lie whole (a sparse selection's runs beside a call's documents), over packed documents with key
    validity, over runs of them, and over runs beside one row of ids the call's rows share, read their keys
    (`reads`), walk their tiles (`block_map`: runs merged, readers, whole-document tiles) and mask them
    (`dense`) as the unsplit call's with its ids a row apiece, bit for bit; the launches' operands hold the
    shared row's ids a row apiece (`padded_call`)."""
    rows = jax.sharding.PartitionSpec("data")
    mesh = jax.make_mesh((2,), ("data",), axis_types=(jax.sharding.AxisType.Explicit,),
                         devices=jax.devices()[:2])

    def held_as_one(case: dict) -> None:
        queries, keys = geometry(case)
        called = arguments(case)
        held = {name: value for name, value in called.items() if isinstance(value, (bool, int))}

        def maps(placed, *, split: bool):
            if split and "runs" in placed:
                # A sparse selection's runs by rows, beside documents and validity that lie whole.
                placed = {**placed, "runs": jax.sharding.reshard(placed["runs"], rows)}
            spans = template.spans(queries, keys, ROWS, **held, **placed)
            if split:
                spans = dataclasses.replace(spans, start=jax.sharding.reshard(spans.start, rows),
                                            end=jax.sharding.reshard(spans.end, rows))
            else:
                spans = dataclasses.replace(spans, **{name: jnp.broadcast_to(ids, (ROWS, *ids.shape[1:]))
                                                      for name in ("query_ids", "key_ids")
                                                      if (ids := getattr(spans, name)) is not None})
            return template.reads(spans), template.block_map(spans, 32, 32), template.dense(spans)

        placed = {name: value for name, value in called.items() if name not in held}
        with jax.set_mesh(mesh):
            found = jax.jit(functools.partial(maps, split=True))(placed)
        expected = jax.jit(functools.partial(maps, split=False))(placed)
        jax.tree.map(lambda got, want: np.testing.assert_array_equal(np.asarray(got), np.asarray(want)),
                     found, expected)

    shared = {"runs": True, "segment_ids": "shared"}
    for case in (CASES["documents-causal-valid"], RUN_CASES["runs-documents-valid"], shared):
        held_as_one(case)
    # The launches' operands a row of ids apiece, whose rows a launch reads by its row.
    queries, keys = geometry(shared)
    spans = template.spans(queries, keys, ROWS, **arguments(shared))
    query = jnp.zeros((ROWS, queries, 2, 32), jnp.float32)
    key = jnp.zeros((ROWS, keys, 1, 32), jnp.float32)
    called = template.padded_call(query, key, key, spans, template.Hooks(), 32)
    assert called.query_ids.shape[0] == called.key_ids.shape[0] == ROWS
