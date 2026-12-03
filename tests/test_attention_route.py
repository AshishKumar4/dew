"""dew.nn.attention's `implementation='template'` (`attention_route.attend`) on the CPU's plain-JAX mainloop.

Its output and its gradients of the query, key, value and sinks are on par with Dew's reference path from
float64 (check 1), for each call form the route takes, block groups among them, a cache call's included.
Every case has grouped key heads: four query heads over two. The selector refuses the route a mask and a
bias by their inherent limits; on a family whose Mosaic template has a routed mainloop (wgmma's) it runs
every other call its declared cell's old route does not take (`attention_kernels.DECLARED`), and otherwise a
call that names it runs it. On meshes, a named call runs per
shard under `sharded.assert_runs_per_shard`: with fewer key heads than the tensor shards, with key heads split
partly, with key heads split in the other order from the query heads, or with heads that take an axis the
rows' arguments name.
"""

import functools
import math
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import attention_terms, kept, traced_attention_terms
from flax import linen as nn
from generation_support import here
from jax.sharding import Mesh, PartitionSpec
from reference_error import assert_as_exact, with_gradients
from sharded import MOVES, assert_runs_per_shard
from test_attention_template import (
    DTYPES,
    KEYS,
    LENGTHS,
    QUERIES,
    ROWS,
    SEEDS,
    SOFTCAP,
    STARTS,
    arguments,
    block_groups,
    cross_documents,
    geometry,
    key_validity,
    own_documents,
)

from dew.mesh import DEFAULT_RULES
from dew.nn import attention
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.inputs import counted_places
from dew.nn.kernels import generation
from dew.nn.kernels.templates import attention as template, attention_route
from dew.nn.kernels.templates.hooks import Hook
from dew.nn.precision import Numerics

HEADS, KV_HEADS, WIDTH = 4, 2, 32
MESH_TENSOR, MESH_HEADS = 4, 8
"""The tensor shards of the per-shard test's mesh, beside its `ROWS` data shards, and its query heads: two on
each tensor shard, over one or two key heads, which is fewer than the shards."""
MESH_SEEDS = 512
"""A per-shard site's draws where none is sized for it (`seeds_for` with one device compared with itself:
the fewest, doubling from `FEWEST_SEEDS`, that resolve the factor)."""
DATA_AND_HEAD_SEEDS = {
    ("own-documents", 1): 16, ("own-documents", 2): 16,
    ("cross-documents", 1): 8, ("cross-documents", 2): 32,
    ("lengths-and-starts", 1): 8, ("lengths-and-starts", 2): 64,
    ("own-documents-blocks", 1): 8, ("own-documents-blocks", 2): 8,
    ("own-documents-valid-places", 1): 16, ("own-documents-valid-places", 2): 16}
"""The data-and-head mesh sites' draws by case and key heads, as `seeds_for` sizes them (et-qualify-mesh at
main 106b45f48), where 512 each held the ten sites to 24-40 s a site on an idle vessel and 21 minutes on a
starved one, past its stall window (row 7388)."""
WIDE_SEEDS = {6: 64, 8: 8}
"""The partly split and gathered key heads' sites' draws by their key heads, sized by `seeds_for` paired,
the split run against each arm it is compared with (the shares on one device and the reference path): 16
and 64 over six key heads, 8 and 8 over eight either way (ET-WIDESEEDS, row 2195: at 512 each site took
117 to 120 s of a CPU task)."""

CASES = {
    "full-grouped": {},
    "causal": {"causal": True},
    "causal-window": {"causal": True, "sliding_window": 24},
    "packed-documents": {"segment_ids": "own"},
    "cross-documents-causal": {"causal": True, "segment_ids": "cross"},
    "key-lengths": {"lengths": True},
    "sinks-softcap": {"causal": True, "sinks": True, "softcap": SOFTCAP},
    "block-causal-documents-window": {"causal": True, "sliding_window": 24, "segment_ids": "own",
                                      "block_groups": True},
    "cache-call-blocks-starts": {"causal": True, "segment_ids": "cross", "block_groups": True, "starts": True,
                                 "sinks": True},
    "valid-documents-window-places": {"causal": True, "sliding_window": 24, "segment_ids": "own",
                                      "valid": True, "positions": True},
    "cache-call-valid": {"causal": True, "segment_ids": "cross", "valid": True, "sinks": True},
}


def keywords(case: dict) -> dict:
    """`case`'s keywords of `scaled_dot_product_attention`, its ids, lengths and starts materialized. The
    sinks are an argument of their own."""
    keywords = {name: case[name] for name in ("causal", "sliding_window", "softcap") if name in case}
    if case.get("segment_ids") == "own":
        keywords["segment_ids"] = own_documents()
    if case.get("segment_ids") == "cross":
        keywords["segment_ids"], keywords["key_segment_ids"] = cross_documents()
    if case.get("lengths"):
        keywords["key_value_seq_lengths"] = jnp.asarray(LENGTHS, jnp.int32)
    if case.get("starts"):
        keywords["key_value_seq_starts"] = jnp.asarray(STARTS, jnp.int32)
    if case.get("block_groups"):
        keywords["block_groups"], keywords["image_groups"] = (jnp.asarray(groups)
                                                              for groups in block_groups(geometry(case)[1]))
    if case.get("valid"):
        keywords["key_valid"] = key_validity(geometry(case)[1])
    if case.get("positions"):
        keywords["places"] = counted_places(keywords["segment_ids"], keywords["key_valid"])
    return keywords


def drawing(queries: int, keys: int, dtype, *, sinks: bool, heads: int = HEADS, kv_heads: int = KV_HEADS,
            rows: int = ROWS):
    """A draw `(query, key, value, sinks, dout)` in `dtype`: queries and the output's cotangent `[rows,
    queries, heads, 32]`, keys and values `[rows, keys, kv_heads, 32]`, and sinks `[heads]` where `sinks`."""

    def draw(seed: int):
        q_key, k_key, v_key, d_key, s_key = jax.random.split(jax.random.key(seed), 5)
        query = jax.random.normal(q_key, (rows, queries, heads, WIDTH), dtype)
        key = jax.random.normal(k_key, (rows, keys, kv_heads, WIDTH), dtype)
        value = jax.random.normal(v_key, (rows, keys, kv_heads, WIDTH), dtype)
        dout = jax.random.normal(d_key, (rows, queries, heads, WIDTH), dtype)
        logits = jax.random.normal(s_key, (heads,), dtype) if sinks else None
        return query, key, value, logits, dout

    return draw


def template_call(case: dict, implementation: str = "template"):
    """`case`'s call of `scaled_dot_product_attention` on `implementation`, as a function of
    `(query, key, value, sinks)`."""

    def call(query, key, value, sinks):
        return scaled_dot_product_attention(query, key, value, implementation=implementation, sinks=sinks,
                                            **keywords(case))

    return call


def pulled(implementation: str, case: dict):
    """`case`'s call on `implementation`: its output, then its gradients of the query, key, value and sinks
    under the cotangent `dout`, the sinks' gradient None where the case has none."""

    def run(query, key, value, sinks, dout):
        out, pull = jax.vjp(template_call(case, implementation), query, key, value, sinks)
        return (out, *pull(dout))

    return run


SINK_SITES = {"sinks-softcap": {"float32": 16, "bfloat16": 32},
              "cache-call-blocks-starts": {"float32": 64, "bfloat16": 128},
              "cache-call-valid": {"float32": 16, "bfloat16": 32}}
"""The seeds of each case with sinks at `SINK_HEADS`, sized by `seeds_for` there (the reference against
itself): a head's sink gradient is one value a draw, so at the site's `HEADS` the cache calls' did not
resolve within 512 seeds (bf16) and needed 256 to 512 elsewhere; the other cases resolve at `SEEDS`."""
SINK_HEADS = (32, 8)
"""The query and key heads of a case with sinks: enough sink gradients a draw to resolve in few seeds."""


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: jnp.dtype(dtype).name)
@pytest.mark.parametrize("name", CASES)
def test_a_named_template_route_is_on_par_with_the_reference_path_forward_and_backward(name, dtype):
    """The route's output and its gradients of the query, key, value and sinks, on par with the reference
    path (`implementation='reference'`) measured from float64 over the site's draws (check 1), each entry
    sized by its float64 terms over the keys the case keeps (`_terms`): a query that keeps one key has a dQ
    of zero in float64, which the fast form's D, formed from the rounded output, leaves a rounding off (the
    default form claims exact zeros only of a row of no keys, docs/design/testing.md); a case with sinks at
    `SINK_HEADS` over its own seeds (`SINK_SITES`)."""
    case = CASES[name]
    queries, keys = geometry(case)
    heads, kv_heads = SINK_HEADS if name in SINK_SITES else (HEADS, KV_HEADS)
    seeds = SINK_SITES[name][jnp.dtype(dtype).name] if name in SINK_SITES else SEEDS
    draw = drawing(queries, keys, dtype, sinks=bool(case.get("sinks")), heads=heads, kv_heads=kv_heads)
    assert_as_exact(jax.jit(pulled("template", case)), jax.jit(pulled("reference", case)), draw,
                    f"template route {case} {jnp.dtype(dtype).name}", seeds=seeds, terms=_terms(case))


MESH_CASES = {
    "own-documents": {"causal": True, "segment_ids": "own", "softcap": SOFTCAP},
    "cross-documents": {"causal": True, "segment_ids": "cross"},
    "lengths-and-starts": {"lengths": True, "starts": True},
    "own-documents-blocks": {"causal": True, "segment_ids": "own", "block_groups": True},
    "own-documents-valid-places": {"causal": True, "sliding_window": 24, "segment_ids": "own", "valid": True,
                                   "positions": True},
}
"""The calls the per-shard test takes, each with sinks: its ids, lengths, starts, block groups, key validity
and places split with their rows."""
WIDE_HEADS = 24
"""The query heads of the partly split mesh tests: eight ways over the tensor and expert axes, three on each
shard."""
WIDE_SHARDS = 8
"""The shards those query heads split over: a tensor axis of two and an expert axis of four."""
QUERY_HEADS_EIGHT_WAYS = (("activation_heads", ("tensor", "expert")),)
"""The query heads' rule when they split over the tensor and expert axes together, as a trainer's layout may
split them."""
PARTLY_SPLIT_KEY_HEADS = {
    6: (*QUERY_HEADS_EIGHT_WAYS, ("activation_kv", ("tensor", "expert")), ("activation_kv", "tensor"),
        *DEFAULT_RULES),
    8: (*QUERY_HEADS_EIGHT_WAYS, ("activation_kv", "tensor"), *DEFAULT_RULES),
}
"""Rules that split the key heads over the tensor axis alone: six, which the full split does not divide, and
eight, which the tensor axis splits only in part of the query heads' eight ways."""
KEY_HEADS_LEADING_THE_OTHER_WAY = (*QUERY_HEADS_EIGHT_WAYS, ("activation_kv", ("expert", "tensor")),
                                   *DEFAULT_RULES)
HEADS_BEFORE_ROWS = (*QUERY_HEADS_EIGHT_WAYS, ("activation_kv", ("tensor", "expert")),
                     ("activation_batch", "expert"), *DEFAULT_RULES)
"""Rules under which the heads take the expert axis before the rows can: a query, its keys and its values
keep every row on each shard, where a `[B, S]` argument alone would split its rows over the expert axis."""
"""Rules that split eight key heads over the expert and tensor axes, in the other order from the query
heads."""


def shares_on_one_device(routed, heads: int, kv_heads: int, shards: int):
    """`routed`, the route itself (`template_call`), on one device with its query heads in `shards` shares,
    each run as its own call over the key heads it reads: query head `h` reads key head `h // group`,
    gathered per share. A share has the shape its shard runs at, and a call's rounding depends on its
    shape (the packed documents' sinks gradient differs by about 1.5 between three query heads and
    twenty-four, with no mesh). A head split's shards compare with these shares, and the key and value
    gradients add across the shares that read a key head."""
    share, group = heads // shards, heads // kv_heads

    def run(query, key, value, sinks, dout):
        parts = []
        for shard in range(shards):
            first = shard * share
            read = np.arange(first, first + share) // group
            out, dq, dk, dv, dsinks = with_gradients(routed)(
                query[:, :, first:first + share], key[:, :, read], value[:, :, read],
                sinks[first:first + share], dout[:, :, first:first + share])
            parts.append((read, out, dq, dk, dv, dsinks))
        dk, dv = jnp.zeros(key.shape, key.dtype), jnp.zeros(value.shape, value.dtype)
        for read, _, _, part_dk, part_dv, _ in parts:
            dk, dv = dk.at[:, :, read].add(part_dk), dv.at[:, :, read].add(part_dv)
        return (jnp.concatenate([part[1] for part in parts], axis=2),
                jnp.concatenate([part[2] for part in parts], axis=2), dk, dv,
                jnp.concatenate([part[5] for part in parts], axis=0))

    return run


def per_shard_contract(case: dict, mesh: Mesh, specs: list, *, heads: int, kv_heads: int, rules, label: str,
                       moves=(), reductions=(), shards: int | None = None, seeds: int = MESH_SEEDS) -> None:
    """`case`'s named template call on `mesh`, its arguments placed by `specs` and the logical axis `rules` in
    context, runs per shard (`sharded.assert_runs_per_shard`), and its compiled step moves no operand between
    devices beyond `moves` and sums across them only an operand's gradient over the axes it is whole along and
    the `reductions` it names (`sharded.split_checked`). Its output and gradients are on par with one device's
    whole call over the site's
    `seeds` draws (check 1), measured from float64 on the reference path. With `shards`, they are on par
    with the shares of the same route run on one device (`shares_on_one_device`) instead, and the split is
    also asserted against the fp32 reference path: its own error within 1.5 times that path's on every
    leaf."""
    queries, keys = geometry(case)
    draw = drawing(queries, keys, jnp.float32, sinks=True, heads=heads, kv_heads=kv_heads)

    routed, truth = template_call(case), with_gradients(template_call(case, "reference"))
    arm = None if shards is None else shares_on_one_device(routed, heads, kv_heads, shards)

    with nn.logical_axis_rules(rules):
        # With `shards`, the one split run of each draw compared with both arms (row 2156).
        assert_runs_per_shard(with_gradients(routed), draw, specs, mesh, label, seeds=seeds,
                              truth_fn=truth, moves=moves, reductions=reductions, arm=arm,
                              also=None if shards is None else ("the reference path", truth))


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize(("name", "key_heads"),
                         [*((name, 2) for name in MESH_CASES), ("own-documents-valid-places", 1)],
                         ids=[*(f"{name}-two-key-heads" for name in MESH_CASES),
                              "own-documents-valid-places-one-key-head"])
def test_a_named_template_call_keeps_the_kernel_contract_on_a_data_and_head_mesh(name, key_heads):
    """A named template call on a mesh of two rows by four heads, with one or two key heads, fewer than the
    four tensor shards. It runs per shard (`sharded.assert_runs_per_shard`): its output and its gradients of
    the query, key, value and sinks are on par with one device's over the site's draws (check 1), measured
    from float64 on the reference path, and the compiled step moves no operand between devices."""
    mesh = Mesh(np.asarray(jax.devices()[:ROWS * MESH_TENSOR]).reshape(ROWS, MESH_TENSOR), ("data", "tensor"))
    rows_and_heads = PartitionSpec("data", None, "tensor")
    # Fewer key heads than tensor shards: no shard splits them, so each holds them whole, split by rows alone.
    rows = PartitionSpec("data")
    specs = [rows_and_heads, rows, rows, PartitionSpec("tensor"), rows_and_heads]
    per_shard_contract(MESH_CASES[name], mesh, specs, heads=MESH_HEADS, kv_heads=key_heads,
                       rules=DEFAULT_RULES, seeds=DATA_AND_HEAD_SEEDS[name, key_heads],
                       label=f"template split over rows and heads, {key_heads} key heads")


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("kv_heads", [6, 8], ids=["six-key-heads", "eight-key-heads"])
def test_partly_split_key_heads_keep_the_kernel_contract_on_a_tensor_and_expert_mesh(kv_heads):
    """A named template call with 24 query heads split eight ways over a tensor axis of two and an expert axis
    of four, and key heads split over the tensor axis alone. Each shard holds part of the key heads its query
    heads read, and reads them at their offset in that part. It runs per shard, on par with its shares run on
    one device (`shares_on_one_device`), its own error within 1.5 times the fp32 reference path's on every
    leaf (check 1, from float64), and no operand moves between devices."""
    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("tensor", "expert"))
    heads = PartitionSpec(None, None, ("tensor", "expert"))
    keys = PartitionSpec(None, None, "tensor")
    specs = [heads, keys, keys, PartitionSpec(("tensor", "expert")), heads]
    case = MESH_CASES["own-documents"]
    per_shard_contract(case, mesh, specs, heads=WIDE_HEADS, kv_heads=kv_heads,
                       rules=PARTLY_SPLIT_KEY_HEADS[kv_heads],
                       label=f"template split eight ways, {kv_heads} key heads on the tensor axis",
                       shards=WIDE_SHARDS, seeds=WIDE_SEEDS[kv_heads])


@pytest.mark.mesh(devices=8)
def test_key_heads_the_query_heads_do_not_lead_are_gathered_on_a_tensor_and_expert_mesh():
    """Eight key heads split over the expert and tensor axes, in the other order from the query heads' split.
    No shard holds the key heads its query heads read, so every shard holds them whole, and the key and value
    heads are gathered once before the map. It runs per shard, on par with its shares run on one device, and
    its own error is within 1.5 times the fp32 reference path's on every leaf (check 1, from float64)."""
    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("tensor", "expert"))
    heads = PartitionSpec(None, None, ("tensor", "expert"))
    keys = PartitionSpec(None, None, ("expert", "tensor"))
    specs = [heads, keys, keys, PartitionSpec(("tensor", "expert")), heads]
    case = MESH_CASES["own-documents"]
    # The key heads gathered, their gradient summed back over both axes (the gather's transpose).
    per_shard_contract(case, mesh, specs, heads=WIDE_HEADS, kv_heads=8,
                       rules=KEY_HEADS_LEADING_THE_OTHER_WAY, moves=("all-gather",),
                       reductions=(("all-reduce", ("expert", "tensor")),),
                       label="template split eight ways, key heads the other way", shards=WIDE_SHARDS,
                       seeds=WIDE_SEEDS[8])


@pytest.mark.mesh(devices=8)
def test_a_calls_row_arguments_split_as_its_query_rows_do_where_the_heads_contend_for_the_axis():
    """Eight query and key heads split eight ways over a tensor axis of two and an expert axis of four,
    which the heads take before the rows can (`HEADS_BEFORE_ROWS`), so every shard holds all four rows.
    A causal call with block groups and no sinks or documents: its groups, `[B, S]`, split as the query's
    rows do, not as their own name alone would (over the expert axis), so each shard reads every row's
    groups. Its output is on par with one device's (check 1, from float64 on the reference path), and no
    operand moves between devices."""
    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("tensor", "expert"))
    heads = PartitionSpec(None, None, ("tensor", "expert"))
    case = {"causal": True, "block_groups": True}
    queries, keys = geometry(case)
    blocks, images = (jnp.asarray(np.tile(groups, (2, 1))) for groups in block_groups(keys))

    def call(implementation: str):
        def run(query, key, value):
            return scaled_dot_product_attention(query, key, value, implementation=implementation, causal=True,
                                                block_groups=blocks, image_groups=images)
        return run

    draw = drawing(queries, keys, jnp.float32, sinks=False, heads=8, kv_heads=8, rows=4)
    with nn.logical_axis_rules(HEADS_BEFORE_ROWS):
        assert_runs_per_shard(call("template"), lambda seed: draw(seed)[:3], [heads] * 3, mesh,
                              "template rows under contending heads", seeds=MESH_SEEDS,
                              truth_fn=call("reference"))


@pytest.mark.parametrize("name", ["causal-window", "block-causal-documents-window",
                                  "valid-documents-window-places"])
def test_a_route_call_under_forward_mode_keeps_the_template_value_and_the_reference_derivative(name):
    """Under `forward_mode_attention` a fused call keeps its kernel's value and takes its tangent from the
    reference path's JVP over the same keys, block groups among them, so the route's primal and tangent are
    on par with the reference path's (check 1)."""
    case = CASES[name]

    def pushed(implementation: str):
        def run(query, key, value, _sinks, dout):
            def call(query, key, value):
                return scaled_dot_product_attention(query, key, value, implementation=implementation,
                                                    **keywords(case))

            with attention.forward_mode_attention():
                return jax.jvp(call, (query, key, value), (dout, value, key))

        return run

    assert_as_exact(jax.jit(pushed("template")), jax.jit(pushed("reference")),
                    drawing(*geometry(case), jnp.float32, sinks=False), f"template route forward mode {name}",
                    seeds=SEEDS)


LOWERED = {
    "fp32-64-full": ("sm90", jnp.float32, 64, False, False),
    "fp32-128-causal": ("sm90", jnp.float32, 128, True, False),
    "bias-sm90-causal": ("sm90", jnp.bfloat16, 128, True, True),
    "bias-sm80-full": ("sm80", jnp.bfloat16, 128, False, True),
}
"""Calls lowered for a GPU on the named template: by the GPU, the operands' dtype, the head width, causal or
full, and a bias that varies by query (`[1, H, Q, K]` fp32) or none."""


@pytest.mark.parametrize("form", ["fast", "accurate"])
@pytest.mark.parametrize("differentiated", [False, True], ids=["inference", "training"])
@pytest.mark.parametrize("name", LOWERED)
def test_a_call_named_onto_the_template_lowers_for_a_gpu(name, differentiated, form):
    """A call named onto the template (`implementation="template"`) lowered for an H100 or an A100, in either
    form, inferred or differentiated: fp32 operands at widths 64 and 128, and bf16 under a bias that varies by
    query, each pass a kernel of a GPU mainloop that takes it (`lowered.kernel_calls`: Pallas's). Its values
    are check 1's on the template's mainloops
    (test_a_named_template_route_is_on_par_with_the_reference_path_forward_and_backward,
    test_a_dense_bias_named_onto_the_template_is_on_par_with_the_reference_path)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.generation import run_precision
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.precision import Numerics
    from dew.telemetry.instrumentation import PALLAS
    generation_name, dtype, width, causal, biased = LOWERED[name]
    shape = jax.ShapeDtypeStruct((1, 512, 2, width), dtype)
    bias = (jax.ShapeDtypeStruct((1, 2, 512, 512), jnp.float32),) if biased else ()

    def attend(query, key, value, *bias):
        return scaled_dot_product_attention(query, key, value, bias=bias[0] if bias else None, causal=causal,
                                            implementation="template")

    def trained(query, key, value, *rest):
        *bias, dout = rest
        out, pull = jax.vjp(attend, query, key, value, *bias)
        return out, pull(dout)

    with run_precision(Numerics(forms=form)):
        operands = (shape, shape, shape, *bias, *((shape,) if differentiated else ()))
        lowered = lowered_for(trained if differentiated else attend, operands, generation_name)
    assert any(call.kind in PALLAS for call in kernel_calls(lowered))


JAX_NN_FILL = -0.7 * float(jnp.finfo(jnp.float32).max)
"""jax.nn's masked logit (`jax._src.nn.functions._get_large_negative`), its fp32 logits'."""


def _documents(rows: int, queries: int) -> jax.Array:
    """`[rows, queries]` documents: two a row, of 40 and the rest, ids 2^24 and 2^24 + 1, which float32 does
    not tell apart, beside padding (id 0) at queries 3 and 7, which under causality see no key, every other
    query a key of its own document's before it."""
    ids = np.where(np.arange(queries) < 40, 2 ** 24, 2 ** 24 + 1)
    ids[[3, 7]] = 0
    return jnp.asarray(np.broadcast_to(ids, (rows, queries)))


def _filled_terms(documents: jax.Array, fill: float | None, *, sinks: bool):
    """The float64 terms of a causal call over `documents` (`_documents`) whose masked logits are `fill`
    (`mask_fill`), its sinks' gradient's last where `sinks` (`attention_terms`): every key kept, a masked
    logit the fill (`attention_terms`' `score`, whose slope there is zero), exact for a finite fill; with
    None (-inf) the keys it sees alone. A function of a draw `(query, key, value, sinks, dout)`, its
    output's and gradients' terms, so a query that keeps one key (each document's first) is sized by what
    it sums: the fast form's dQ there is its products' rounding (`attention_mosaic_scores._scores`), where
    float64's is zero."""
    ids = np.asarray(documents)
    order = np.arange(ids.shape[1])
    visible = ((ids[:, :, None] == ids[:, None, :]) & (ids[:, :, None] != 0)
               & (order[:, None] >= order[None, :]))[:, None]

    def terms(query, key, value, sink_logits, dout):
        if fill is None:
            return tuple(attention_terms(query, key, value, dout, visible))
        found = attention_terms(query, key, value, dout, np.ones_like(visible),
                                sinks=sink_logits if sinks else None,
                                score=lambda raw: jnp.where(visible, raw, fill))
        return tuple(found)

    return terms


@pytest.mark.parametrize("sinks", [False, True], ids=["plain", "sinks"])
@pytest.mark.parametrize("fill", [JAX_NN_FILL, -2.0], ids=["jax-nn", "within-reach"])
def test_a_template_call_filling_its_masked_logits_is_on_par_with_the_portable_path(fill, sinks):
    """A causal call on the template over packed documents with padding rows, which see no key, under a
    finite masked logit (`mask_fill`): jax.nn's, which outweighs no key a row sees, so the template weighs
    its masked keys nothing and a padding row reads every value alike (beside its sink, the sink's share);
    and one within the logits' reach, which weighs a masked key beside them, the call the portable path's.
    Its output and gradients on par with the portable path's (check 1)."""
    documents = _documents(ROWS, QUERIES)

    def call(implementation: str):
        def run(query, key, value, sink_logits, dout):
            def attend(query, key, value, sink_logits):
                return scaled_dot_product_attention(query, key, value, causal=True, segment_ids=documents,
                                                    mask_fill=fill, sinks=sink_logits if sinks else None,
                                                    implementation=implementation)

            out, pull = jax.vjp(attend, query, key, value, sink_logits)
            return (out, *pull(dout)[:4 if sinks else 3])

        return run

    assert_as_exact(jax.jit(call("template")), jax.jit(call("reference")),
                    drawing(QUERIES, QUERIES, jnp.bfloat16, sinks=True), f"template filled {fill:g}",
                    seeds=SEEDS, terms=_filled_terms(documents, fill, sinks=sinks))


SIDE_OF_ONE_SEEDS = 16
"""Check 1's declared seeds for a bf16 attention with a side of one."""


@pytest.mark.parametrize("sides", [(1, 12), (5, 1)], ids=["one query", "one key"])
def test_a_bf16_attention_with_a_side_of_one_is_on_par_with_float64(sides):
    """A bf16 attention whose queries or keys are one, a grouped decode step's or a one-key read's, is
    on par (check 1, float64 truth) on the device it runs on, its gradients too: an A100 computes jax.nn's
    BF16_BF16_F32 query-key product with a side of one off round-to-nearest-even at its ties (row 1550),
    which a call carried into its output."""
    from dew.nn.attention import reference_attention

    queries, keys = sides

    def drawn(seed):
        rng = np.random.default_rng(seed)
        return tuple(jnp.asarray(rng.standard_normal(shape), jnp.bfloat16) for shape in (
            (2, queries, HEADS, WIDTH), (2, keys, KV_HEADS, WIDTH), (2, keys, KV_HEADS, WIDTH)))

    def attended(attend):
        return lambda query, key, value: with_gradients(attend)(query, key, value, jnp.ones_like(query))

    def named(query, key, value):
        return scaled_dot_product_attention(query, key, value, implementation="xla")

    assert_as_exact(jax.jit(attended(named)), jax.jit(attended(reference_attention)), drawn,
                    f"bf16 attention of {queries} queries over {keys} keys", seeds=SIDE_OF_ONE_SEEDS)


def test_a_bias_of_the_key_heads_is_refused_by_the_template_not_read_past():
    """A bias of the key heads `[B, Hk, Q, K]` (Hk neither 1 nor the query heads) broadcasts to no call's
    heads: the template refuses it by name, as the reference path's broadcast does, and reads no head past
    the bias (row 2578)."""
    from dew.nn.kernels import selection

    queries = 40
    rng = np.random.default_rng(0)
    query = jnp.asarray(rng.standard_normal((2, queries, HEADS, WIDTH)), jnp.bfloat16)
    key = jnp.asarray(rng.standard_normal((2, queries, KV_HEADS, WIDTH)), jnp.bfloat16)
    bias = jnp.zeros((2, KV_HEADS, queries, queries), jnp.float32)
    with pytest.raises(selection.KernelRefused):
        scaled_dot_product_attention(query, key, key, bias=bias, causal=True, implementation="template")


DENSE_BIAS_SEEDS = 8
"""Check 1's declared seeds for a dense bias named onto the template."""


@pytest.mark.parametrize("rows, heads", [(2, HEADS), (1, HEADS), (1, 1)],
                         ids=["a bias a row", "one bias every row", "one bias every row and head"])
def test_a_dense_bias_named_onto_the_template_is_on_par_with_the_reference_path(rows, heads):
    """A causal bf16 call whose bias varies by query, `[B or 1, H or 1, Q, K]` (a learned relative
    position's, T5's one table for every row), named onto the template: its score hook reads the bias a
    tile at a time where it is shared, never broadcast (`template.Biased`, a `Kind.TILE` parameter at
    `template.shared_place`), on par (check 1) with the reference path's dense bias from float64, its
    output and the query's, key's, value's and bias's gradients, the bias's in its own shape, each row's
    written apiece and summed across the rows it shares after (`template.hook_gradient`; rows 2081, 2523).
    """
    queries = 40

    def drawn(seed):
        rng = np.random.default_rng(seed)
        query, key, value, cotangent = (
            jnp.asarray(rng.standard_normal(shape), jnp.bfloat16) for shape in (
                (2, queries, HEADS, WIDTH), (2, queries, KV_HEADS, WIDTH), (2, queries, KV_HEADS, WIDTH),
                (2, queries, HEADS, WIDTH)))
        bias = jnp.asarray(0.5 * rng.standard_normal((rows, heads, queries, queries)), jnp.float32)
        return query, key, value, bias, cotangent

    def attended(implementation):
        return with_gradients(lambda query, key, value, bias: scaled_dot_product_attention(
            query, key, value, bias=bias, causal=True, implementation=implementation))

    keep = kept(queries, queries, causal=True)

    def terms(query, key, value, bias, dout):
        # A query of one key has a dQ of zero in float64, which a D from the rounded output rounds to
        # its own size (`attention_terms`, its bias's terms the fifth).
        return tuple(attention_terms(query, key, value, dout, keep, bias=bias))

    assert_as_exact(jax.jit(attended("template")), jax.jit(attended("reference")), drawn,
                    f"a dense bias of {rows} rows and {heads} heads on the template", seeds=DENSE_BIAS_SEEDS,
                    terms=terms)


@pytest.mark.skipif(here() != "sm90", reason="composes the route's mainloops, on an H100")
@pytest.mark.parametrize("case", ["causal", "packed-documents", "sinks-softcap"])
def an_fp16_call_on_an_h100_is_on_par(case):
    """fp16 on an H100, its Mosaic backward in two launches (row 3497: its parts scaled, each product
    restored into its sums, `operands.Issuer.summed`): on par with the reference path (check 1). A call
    without sinks is judged a term at a time (`attention_terms`): a query that keeps one key has a dQ of
    zero in float64, which a D formed from the rounded output rounds to its own size (G14's H100 flow,
    gate-g14f-h100)."""
    queries, keys = geometry(CASES[case])
    draw = drawing(queries, keys, jnp.float16, sinks=bool(CASES[case].get("sinks")))
    template_pass = jax.jit(pulled("template", CASES[case]))
    assert_as_exact(template_pass, jax.jit(pulled("reference", CASES[case])), draw,
                    f"fp16 Mosaic forward and backward, {case}", seeds=SEEDS,
                    terms=False if CASES[case].get("sinks") else _terms(CASES[case]))


def _terms(case: dict):
    """The float64 terms of `case`'s output and gradients, its sinks' among them (`traced_attention_terms`),
    over the keys it keeps (its spans as a JAX mask), under its sinks and softcap, a traceable function of a
    draw `(query, key, value, sinks, dout)` for GPU prepare."""
    queries, keys = geometry(case)

    def terms(query, key, value, sinks, dout):
        spans = template.spans(queries, keys, ROWS, **arguments(case))
        keep = template.dense(spans)[:, None]
        found = traced_attention_terms(query, key, value, dout, keep, sinks=sinks,
                                       softcap=case.get("softcap"))
        # The sinks' gradient, which a call without sinks holds as None.
        return (*found, None) if sinks is None else tuple(found)

    return terms


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: jnp.dtype(dtype).name)
@pytest.mark.parametrize("length", [4096, 8192])
def a_long_sequence_is_on_par_with_the_reference_path(length, dtype):
    """A causal call of `length` tokens, two query heads over one key head (`WIDTH` wide), through the
    template on whichever mainloop the GPU runs it, on par with the reference path (check 1): D, the
    refinement and the denominator are sums the mainloops run in sequence over its key tiles where the
    reference sums by tree, so a ratio that grew with the sequence would show here (math review P2.5).
    Every entry is sized by the terms attention's float64 gradients carry through their cancellation
    (`_causal_terms`): the first query keeps one key, so its gradient is float64 zero, which a mainloop
    forming D from its rounded output (an A100's) holds to that rounding."""
    case = {"causal": True}
    draw = drawing(length, length, dtype, sinks=False, heads=2, kv_heads=1, rows=1)
    assert_as_exact(jax.jit(pulled("template", case)), jax.jit(pulled("reference", case)), draw,
                    f"template route causal {length} {jnp.dtype(dtype).name}", seeds=SEEDS,
                    truth_fn=_causal_truth(length), terms=_causal_terms(length))


TRUTH_ROWS = 1024
"""The queries a long call's float64 truth attends a block at a time (`_causal_truth`)."""


def _causal_truth(length: int):
    """The float64 truth of a causal call of `length` tokens (check 1's `truth_fn`): the reference path's
    attention of `TRUTH_ROWS` queries at a time over every key, masked as causal, each block's output and
    query gradient its own and the keys' and values' gradients the blocks' sum. The whole call's truth held
    `length` squared logits a head in float64, 3 GiB at 8192, more than a GPU tier job's pool of an A100
    (2.69 GiB, MAINGPU-a9e29b08f); a block's are an eighth of them."""
    def truth(query, key, value, sinks, dout):
        del sinks
        keys = jnp.arange(length)

        def block(first):
            seen = (first + jnp.arange(TRUTH_ROWS))[:, None] >= keys[None, :]

            def call(query, key, value):
                return scaled_dot_product_attention(query, key, value, implementation="reference",
                                                    mask=seen[None, None])

            row_query, row_dout = (jax.lax.dynamic_slice_in_dim(array, first, TRUTH_ROWS, axis=1)
                                   for array in (query, dout))
            out, pull = jax.vjp(call, row_query, key, value)
            return (out, *pull(row_dout))

        out, d_query, d_key, d_value = jax.lax.map(block, jnp.arange(0, length, TRUTH_ROWS))

        def whole(blocks):
            return jnp.moveaxis(blocks, 0, 1).reshape(query.shape)

        return whole(out), whole(d_query), d_key.sum(0), d_value.sum(0), None

    return truth


def _causal_terms(length: int):
    """The float64 terms of a causal call of `length` tokens (`attention_terms` over the keys each query
    keeps), `TRUTH_ROWS` queries at a time as its truth is (`_causal_truth`): each block's output's and query
    gradient's terms its own, the keys' and values' the root of the blocks' summed squares; a function of a
    draw `(query, key, value, sinks, dout)`, the sinks' gradient none."""
    def terms(query, key, value, sinks, dout):
        # A program a GPU part's prepare traces (`traced_attention_terms`), its operands traced: no host
        # array of them (a prepare-sm90 run's TracerArrayConversionError where host terms read them).
        del sinks
        blocks = []
        with jax.enable_x64(new_val=True):
            for first in range(0, length, TRUTH_ROWS):
                rows = slice(first, first + TRUTH_ROWS)
                queries = np.arange(first, first + TRUTH_ROWS)[:, None]
                keep = (queries >= np.arange(length)[None, :])[None, None]
                blocks.append(traced_attention_terms(query[:, rows], key, value, dout[:, rows], keep))
            out, d_query = (jnp.concatenate([block[leaf] for block in blocks], axis=1) for leaf in (0, 1))
            d_key, d_value = (jnp.sqrt(sum(jnp.square(block[leaf]) for block in blocks)) for leaf in (2, 3))
        return out, d_query, d_key, d_value, None

    return terms


def test_the_accurate_form_is_one_option_away():
    """A run's numerics in the accurate forms (`generation.run_precision`, `Numerics.forms`) run every
    template call in the accurate form (natural logits and the accurate products, `attention_route.FORMS`),
    its forward and gradients bitwise a call's that names that form, and the fast forms run the default, a
    call's that names none; a form the template does not have is refused. Bit for bit
    by construction: the forms resolve to the named form's arguments before the call traces, so the two
    calls trace one program."""
    spans = template.spans(QUERIES, KEYS, ROWS, causal=True)
    query, key, value, _, dout = drawing(QUERIES, KEYS, jnp.float32, sinks=False)(0)

    def routed(q, k, v, **form):
        out, pull = jax.vjp(lambda q, k, v: attention_route.attend(q, k, v, spans, **form), q, k, v)
        return out, pull(dout)

    found = {}
    for form, named in (("accurate", {"natural": True, "accurate": True}), ("fast", {})):
        with generation.run_precision(Numerics(forms=form)):
            found[form] = jax.tree.leaves(jax.jit(routed)(query, key, value))
        want = jax.tree.leaves(jax.jit(functools.partial(routed, **named))(query, key, value))
        for mine, theirs in zip(found[form], want, strict=True):
            np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs), err_msg=form)
    with pytest.raises(ValueError):
        Numerics(forms="exact")


def test_mosaic_applies_the_key_prologue_once_per_selected_pinned_pass():
    """Mosaic takes the key prologue outside its launch. Its two user-visible hook calls prepare the
    operands of the forward and backward, not separately for feasibility, certification and execution."""
    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import attention_mosaic

    q = jax.ShapeDtypeStruct((1, 128, 2, 64), jnp.bfloat16)
    k = jax.ShapeDtypeStruct((1, 128, 1, 64), jnp.bfloat16)
    spans = template.spans(128, 128, 1, causal=True)
    pin = attention_mosaic.Tiles(64, 64, 2, 2, family="wgmma")
    prepared = []

    def key_prologue(tile, places):
        # A prologue first taken during emission would observe its own already-published route.
        prepared.append(tuple(r.kernel for r in routes if r.choice == "attention_mainloop"))
        return -tile

    hooks = template.Hooks(key=Hook(key_prologue))
    config = attention_route._Config(scale=None, natural=False, accurate=False, operand_dtypes=None)

    def both(q, k, v):
        out, *saved = attention_route._forward(q, k, v, spans, hooks, config, residuals=True)
        return attention_route.backward(q, k, v, spans, hooks, jnp.ones_like(out), residuals=tuple(saved)).key

    with (generation.assumed("sm90"), generation.chosen(attention_mainloop="mosaic"),
          tuning.pinned({attention_mosaic.MosaicForward: pin}), tuning.seen() as observed,
          generation.routes() as routes):
        jax.make_jaxpr(both)(q, k, k)
        forward, backward = observed
        # The pin's completed tiles: the mode `completed` binds at the call (`Tiles.mode`) is no tile
        # (`tuning_config`), as the launch's observed config holds none.
        assert forward.config == forward.op.tuning_config(forward.op.completed(forward.arguments, pin))
    assert isinstance(backward.op, attention_mosaic.MosaicBackward)
    assert prepared == [(), ("mosaic",)]


@pytest.mark.parametrize("named", ["portable", "mosaic", "triton"])
def test_a_named_mainloop_runs_or_is_refused(named):
    """`generation.chosen(attention_mainloop=...)` is honoured on every template pass (bible §6): on a CPU
    the plain-JAX mainloop, which runs there, traces, and Mosaic's and Triton's, which run on a GPU alone, are
    refused by name (`selection.KernelRefused`), none silently replaced (train 217's K3)."""
    from dew.nn.kernels import selection

    with jax.default_device(jax.devices("cpu")[0]):
        query, key, value, sinks, dout = drawing(QUERIES, KEYS, jnp.float32, sinks=True)(0)
        traced = jax.jit(pulled("template", CASES["causal"]))
        with generation.chosen(attention_mainloop=named):
            if named != "portable":
                with pytest.raises(selection.KernelRefused) as refused:
                    traced.trace(query, key, value, sinks, dout)
                assert refused.value.kernel == named
                return
            traced.trace(query, key, value, sinks, dout)


def test_a_dropping_call_traces_for_an_assumed_gpu():
    """A call that drops attention weights traces for an H100 (`generation.assumed`): Mosaic declines it and
    the Pallas-Triton mainloop refuses its dropout (`attention_triton.refused`), which the route had read of
    its spans alone, running Triton, which raised (review)."""
    spans = template.spans(QUERIES, KEYS, ROWS, causal=True)
    query, key, value, _, _ = drawing(QUERIES, KEYS, jnp.bfloat16, sinks=False)(0)
    drop = template.Dropout(jnp.asarray([1, 2], jnp.uint32), jnp.arange(ROWS, dtype=jnp.int32),
                            jnp.arange(HEADS, dtype=jnp.int32), 0.25)
    with generation.assumed("sm90"):
        jax.jit(lambda q, k, v: attention_route.attend(q, k, v, spans, template.Hooks(drop=drop))).trace(
            query, key, value)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("axes, whole, local", [({"data": 2}, 6, 3), ({"tensor": 2}, 14, 7)],
                         ids=["rows", "heads"])
def test_the_mosaic_mainloop_lowers_on_each_shards_own_rows_and_heads(axes, whole, local):
    """A causal bf16 call over six rows of fourteen heads that names the template and its Mosaic mainloop
    (`generation.chosen`), its forward and backward lowered for an H100 on a mesh splitting its rows or its
    heads in two (`generation.gpu_mesh`): no array of any Mosaic launch holds the call's whole count of rows
    or heads, and each launch's operands hold a shard's own, half the call's
    (`attention_parallel.on_attention_shards`; the counts no other axis takes), so no device runs the
    global batch; and the lowered program's own operations move no operand between devices
    (`sharded.MOVES`, as a `shard_map` body would issue them; what the partitioner inserts after lowering
    is the compiled program's, which this CPU does not build)
    (bible §7: a new accelerator route qualifies through its real target lowering on a multi-device
    mesh)."""
    from jax.sharding import AxisType, NamedSharding

    from dew.nn.kernels.lowered import custom_calls, operations

    devices = jax.make_mesh(tuple(axes.values()), tuple(axes), axis_types=(AxisType.Auto,) * len(axes),
                            devices=jax.devices()[:math.prod(axes.values())])
    mesh = generation.gpu_mesh(devices, "sm90")
    # Counts no other axis of a launch's arrays takes, so each array's rows or heads read apart.
    shape = jax.ShapeDtypeStruct((6, 128, 14, 64), jnp.bfloat16)
    spec = PartitionSpec("data") if "data" in axes else PartitionSpec(None, None, "tensor")
    placed = jax.ShapeDtypeStruct(shape.shape, shape.dtype, sharding=NamedSharding(mesh, spec))

    def loss(query, key, value):
        out = scaled_dot_product_attention(query, key, value, causal=True, implementation="template")
        return out.astype(jnp.float32).sum()

    with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
          generation.chosen(attention_mainloop="mosaic")):
        lowered = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2))).trace(placed, placed, placed).lower(
            lowering_platforms=("cuda",))
    launches = [call for call in custom_calls(lowered) if call.target == "mosaic_gpu_v2"]
    assert launches, "the template lowers no Mosaic launch"
    for call in launches:
        arrays = (*call.operands, *call.results)
        assert all(whole not in array for array in arrays), call
        assert any(local in array for array in arrays if len(array) >= 3), call
    moved = [name for name in operations(lowered)
             if name.removeprefix("stablehlo.").replace("_", "-") in MOVES]
    assert not moved, moved


def test_the_route_takes_score_hooks_and_the_initial_state_and_refuses_an_output_hook():
    """`attend` runs a score hook and the initial state, and refuses an output hook of its own: its backward
    takes the output before one, so the caller applies it."""
    query, key, value, sinks, _ = drawing(QUERIES, KEYS, jnp.float32, sinks=True)(0)
    assert sinks is not None
    spans = template.spans(QUERIES, KEYS, ROWS, causal=True)
    hooks = template.Hooks(score=Hook(template.Capped(SOFTCAP)),
                           initial=template.sinks(sinks, ROWS, QUERIES, WIDTH))
    assert attention_route.attend(query, key, value, spans, hooks).shape == (ROWS, QUERIES, HEADS, WIDTH)
    with pytest.raises(ValueError):
        attention_route.attend(query, key, value, spans, template.Hooks(output=Hook(jnp.tanh)))


@pytest.mark.parametrize("generation_name", ["sm86", "sm120"])
def test_a_call_no_triton_config_fits_lowers_on_another_mainloop(generation_name):
    """An fp32 call of 256-wide heads on a GPU whose block holds 99 KB of shared memory, past the least any
    Pallas-Triton config stages (100 KB), forward and backward: the route takes another mainloop and the
    call lowers for that GPU, no launch that cannot run chosen (`attention_triton.unfitted`)."""
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import attention as template, attention_route

    query = jax.ShapeDtypeStruct((1, 128, 1, 256), jnp.float32)
    spans = template.spans(128, 128, 1, causal=True)

    def loss(query, key, value):
        return attention_route.attend(query, key, value, spans).sum()

    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), generation_name)
    with generation.assumed(generation_name), jax.sharding.use_abstract_mesh(mesh):
        traced = jax.jit(jax.grad(loss, argnums=(0, 1, 2))).trace(query, query, query)
        traced.lower(lowering_platforms=("cuda",))


def test_a_pass_the_mosaic_mainloop_declines_reports_its_reason_under_its_row():
    """A pass the Mosaic mainloop declines on a GPU is taken by a later mainloop, and its route reports
    Mosaic's own reason (the analysis's code and detail) under the row its requirement declares, so the
    kernel-route audit reads a gap and not an undeclared refusal (row 2545), whichever mainloop takes it; a
    Triton refusal is its inherent limit."""
    from dew.nn.kernels import selection

    declined = selection.Refusal("registers", "no tile holds the walk's registers")
    spans = selection.Refusal("dropout", "the Triton mainloop drops no probabilities")
    [requirement] = [requirement for requirement in attention_route.MAINLOOP.kernel("mosaic").supports
                     if requirement.code == "declined"]
    for triton in (None, spans):
        route = selection.select(attention_route.MAINLOOP, attention_route._Pass(
            on_gpu=True, on_mosaic=True, mosaic=lambda: declined, triton=lambda triton=triton: triton))
        assert route.kernel != "mosaic"
        assert (route.refusal.code, route.refusal.detail, route.refusal.row) == (
            "registers", declined.detail, requirement.row)
    refused = attention_route.MAINLOOP.kernel("triton").refused(
        attention_route._Pass(on_gpu=True, on_mosaic=True, mosaic=lambda: None, triton=lambda: spans))
    assert (refused.code, refused.row) == ("dropout", generation.INHERENT)


def _receipt_calls() -> list:
    """Each 16-bit receipt's calls (`attention_kernels.RECEIPTS`): one its receipts timed, built from the
    record's own geometry (its first (rows, tokens) pair or its shortest length, its first width, head
    layout and mask), declared; and that call moved one axis past the record (a width none of its kind's
    receipts timed, a length, a head layout, a mask, a window, a row count or a dtype it did not time), none
    declaring it."""
    from dew.nn import attention_kernels

    calls = []
    for (where, kind), receipt in attention_kernels.RECEIPTS.items():
        timed = receipt.timed
        if kind.dtype != jnp.bfloat16:
            continue
        rows, tokens = timed.pairs[0] if timed.pairs else ((timed.rows or (1,))[0], timed.shortest)
        heads, kv_heads = timed.heads[0] if timed.heads else (8 * timed.groups[0], 8)
        call = {"rows": rows, "tokens": tokens, "width": timed.widths[0], "heads": heads,
                "kv_heads": kv_heads, "causal": True if timed.causal is None else timed.causal,
                "window": None, "dtype": jnp.bfloat16}
        calls.append(pytest.param(where, call, True, id=f"{where}-timed"))
        # A width none of its kind's receipts timed, where they part it by width (`CallKind.widths`).
        widths = {width for _, each in attention_kernels.MEASURED[where, kind._replace(widths=None)]
                  for width in each.widths}
        past = {"width": {**call, "width": 2 * max(widths) if max(widths) < 256 else 32},
                "longer": {**call, "rows": 1, "tokens": 2 * timed.longest},
                # A head layout it did not time: at its group where it timed layouts exactly (8/2 for its
                # 32/8), else one query head a key head.
                "heads": ({**call, "heads": heads // 4, "kv_heads": kv_heads // 4} if timed.heads
                          else {**call, "heads": kv_heads})}
        if timed.causal is not None:
            past["mask"] = {**call, "causal": not timed.causal}
        if not timed.windows:
            past["window"] = {**call, "window": tokens // 4}
        if timed.rows or timed.pairs:
            past["rows"] = {**call, "rows": rows + 1}
        if timed.dtypes:
            past["dtype"] = {**call, "dtype": jnp.float16}
        calls += [pytest.param(where, moved, False, id=f"{where}-{name}") for name, moved in past.items()]
    calls.append(pytest.param("sm86", calls[0].values[1], False, id="sm86-untimed"))
    return calls


@pytest.mark.parametrize(("generation_name", "call", "declared"), _receipt_calls())
def test_a_16_bit_calls_declared_cell_holds_only_within_its_receipts_shapes(generation_name, call, declared):
    """A 16-bit call a receipt timed is in its cell (`attention_kernels.RECEIPTS`), and that call moved one
    axis past the receipt's shapes, or on a generation no receipt timed (an A10's), is a cell none declares,
    which takes the template (rows 5283, 5285; an A100's receipt declared its FlashAttention-2 for every
    mma.sync GPU, 2026-11-26 audit)."""
    from dew.nn import attention_kernels
    from dew.nn.attention import attention_case

    query = jax.ShapeDtypeStruct((call["rows"], call["tokens"], call["heads"], call["width"]), call["dtype"])
    key = jax.ShapeDtypeStruct((call["rows"], call["tokens"], call["kv_heads"], call["width"]), call["dtype"])
    with generation.assumed(generation_name):
        cell = attention_case(query, key, causal=call["causal"], sliding_window=call["window"]).cell
    assert (cell in attention_kernels.DECLARED) == declared


def test_a_call_split_over_a_mesh_takes_the_cell_of_each_devices_launch():
    """An A100 bf16 causal call of two rows at 8192 tokens, width 128, 32/8, split over two devices' batch
    axis: each device launches one row at 8192, a pair M-NA-44 timed, so it is the declared cell; the same
    call on one device, two rows at 8192, a pair no receipt timed, is not (train 1345's F5: the call's whole
    geometry was matched)."""
    from flax import linen as nn
    from jax.sharding import AbstractMesh, AxisType

    from dew.mesh import DEFAULT_RULES
    from dew.nn import attention_kernels
    from dew.nn.attention import attention_case

    query = jax.ShapeDtypeStruct((2, 8192, 32, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, 8192, 8, 128), jnp.bfloat16)
    mesh = AbstractMesh((2,), ("data",), axis_types=(AxisType.Explicit,))
    with generation.assumed("sm80"):
        whole = attention_case(query, key, causal=True).cell
        with jax.sharding.use_abstract_mesh(mesh), nn.logical_axis_rules(DEFAULT_RULES):
            split = attention_case(query, key, causal=True).cell
    assert whole not in attention_kernels.DECLARED
    assert split in attention_kernels.DECLARED


def _launches(fn, *operands) -> set[str]:
    """The kernels `fn`'s program launches, by the launches themselves: FlashAttention's FFI targets
    ('flash'), cuDNN's fused attention by its forward's primitives (`fused_attention_stablehlo`'s, 'cudnn'),
    the template's Pallas launches ('template', `report.named`'s `attention_` kernels), and any other native
    launch by its name."""
    from jax._src.cudnn import fused_attention_stablehlo as cudnn_attention
    from reference_error import equations

    from dew.nn import programs

    cudnn_forward = (cudnn_attention._dot_product_attention_fwd_p,
                     cudnn_attention._dot_product_attention_fwd_p_wrapper)
    found = set()
    for equation in equations(jax.make_jaxpr(fn)(*operands).jaxpr, prune=programs.opaque):
        if equation.primitive.name == "ffi_call" and "flash" in str(equation.params.get("target_name")):
            found.add("flash")
        elif equation.primitive in cudnn_forward:
            found.add("cudnn")
        elif programs.opaque(equation):
            name = str(equation.params.get("name") or equation.params.get("name_and_src_info"))
            found.add("template" if name.startswith("attention_") else name)
    return found


def test_flash_inference_infers_on_flashattention_and_trains_on_the_template():
    """A bf16 causal call named onto 'flash_inference' on an A100: undifferentiated, it launches
    FlashAttention's forward alone where this host lowers it for the target
    (`attention_kernels.flash_lowered`); differentiated, the template's kernels alone, forward and
    derivatives, which lower for the target on any host (row 13288)."""
    from dew.nn import attention_kernels

    query = jax.ShapeDtypeStruct((2, 4096, 32, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, 4096, 8, 128), jnp.bfloat16)

    def call(query, key, value):
        return scaled_dot_product_attention(query, key, value, causal=True, implementation="flash_inference")

    with generation.assumed("sm80"):
        inferred = _launches(call, query, key, key) if attention_kernels.flash_lowered() else {"flash"}
        trained = _launches(jax.grad(lambda *x: jnp.sum(call(*x).astype(jnp.float32)), argnums=(0, 1, 2)),
                            query, key, key)
    assert inferred == {"flash"} and trained == {"template"}, (inferred, trained)


@pytest.mark.usefixtures("without_deterministic_ops")
@pytest.mark.parametrize(("rows", "tokens", "width", "causal"), [
    (1, 4096, 64, True), (2, 8192, 256, False), (1, 4096, 128, False), (2, 8192, 128, True)])
def test_an_rtx_pro_6000_call_emits_its_qualified_forward_and_pullback(rows, tokens, width, causal):
    """Default dispatch on a measured G4 cell must emit the receipt's qualified program, not merely
    report its name. An inference-only vendor's receipt never qualifies that vendor's backward. Where
    the target's program cannot lower on this host, report that vendor rather than substituting one."""
    from dew.nn import attention_kernels
    from dew.nn.kernels import selection

    query = jax.ShapeDtypeStruct((rows, tokens, 32, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((rows, tokens, 8, width), jnp.bfloat16)

    def call(query, key, value):
        return scaled_dot_product_attention(query, key, value, causal=causal)

    with generation.assumed("sm120"):
        receipt = attention_kernels.RECEIPTS[attention.attention_case(query, key, causal=causal).cell]
        # The receipt qualifies either a whole implementation or a vendor forward alone. In the latter
        # case the template must compute all gradients; a reported split is not proof that it did.
        implementation = receipt.kernel.name
        primal = implementation.removesuffix("_inference")
        backward = "template" if primal != implementation else implementation
        grad = jax.grad(lambda *args: call(*args).astype(jnp.float32).sum(), argnums=(0, 1, 2))
        for fn, qualified in ((call, primal), (grad, backward)):
            if attention_kernels.unlowered(qualified) is None:
                assert _launches(fn, query, key, key) == (set() if qualified == "xla" else {qualified})
            else:
                with pytest.raises(selection.Unlowerable) as refused:
                    jax.jit(fn).trace(query, key, key).lower(lowering_platforms=("cuda",))
                assert refused.value.kernel == qualified


def test_flash_inference_takes_a_call_under_deterministic_ops_that_flash_refuses(monkeypatch):
    """Under --xla_gpu_deterministic_ops, which FlashAttention's backward's atomic dQ sum does not keep
    (`attention_kernels.FLASH_BACKWARD`), a bf16 causal call named onto 'flash' on an A100 is refused, and
    one named onto 'flash_inference', whose derivatives are the template's, is taken: differentiated, its
    template's kernels alone (row 13535)."""
    from dew._devices import deterministic_ops_requested
    from dew.nn.kernels.selection import KernelRefused

    monkeypatch.setenv("XLA_FLAGS", " ".join(filter(None, (os.environ.get("XLA_FLAGS"),
                                                             "--xla_gpu_deterministic_ops=true"))))
    assert deterministic_ops_requested()
    query = jax.ShapeDtypeStruct((2, 4096, 32, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((2, 4096, 8, 128), jnp.bfloat16)

    def named(implementation):
        def call(query, key, value):
            return scaled_dot_product_attention(query, key, value, causal=True, implementation=implementation)
        return jax.grad(lambda *x: jnp.sum(call(*x).astype(jnp.float32)), argnums=(0, 1, 2))

    with generation.assumed("sm80"):
        assert _launches(named("flash_inference"), query, key, key) == {"template"}
        with pytest.raises(KernelRefused):
            _launches(named("flash"), query, key, key)


def test_flash_inference_where_flash_lowers_not_trains_a_rematerialized_block_and_refuses_its_inference():
    """Lowering for a B200, a GPU FlashAttention's wheel holds no code for
    (`attention_kernels.flash_built_for`, whether or not it is installed): a 'flash_inference' call inside
    a rematerialized block under a named-residual policy (`decoder_block`'s) lowers its training step, the
    template's alone, though the block stages its primal before it is differentiated (row 13318: the primal
    arm raised as it staged); the call undifferentiated refuses its program as it lowers, named
    (`selection.Unlowerable`, its kernel 'flash')."""
    from jax.ad_checkpoint import checkpoint_policies

    from dew.nn import attention_kernels
    from dew.nn.kernels import selection

    query = jax.ShapeDtypeStruct((1, 512, 8, 128), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, 512, 2, 128), jnp.bfloat16)

    def call(query, key, value):
        return scaled_dot_product_attention(query, key, value, causal=True, implementation="flash_inference")

    block = jax.checkpoint(call, policy=checkpoint_policies.save_only_these_names("attention_output"))

    def loss(query, key, value):
        return jnp.sum(block(query, key, value).astype(jnp.float32))

    with generation.assumed("sm100"):
        assert not attention_kernels.flash_lowered()
        jax.jit(jax.grad(loss, argnums=(0, 1, 2))).trace(query, key, key).lower(lowering_platforms=("cuda",))
        with pytest.raises(selection.Unlowerable) as refused:
            jax.jit(call).trace(query, key, key).lower(lowering_platforms=("cuda",))
    assert refused.value.kernel == "flash"


@pytest.mark.parametrize(("tokens", "width", "declared"),
                         [(12288, 256, True), (4096, 256, False), (12288, 128, False)],
                         ids=["timed", "shorter", "d128"])
def test_a_b200s_packed_documents_take_cudnn_only_where_its_receipt_timed_them(tokens, width, declared):
    """A bf16 causal call of 16 query heads over 4 packing its own documents (segment ids of at most 16 a
    row), on a B200: in the cell that names cuDNN, whose packed sequences take it, where their receipt timed
    such calls (`attention_kernels.MEASURED`: 12288 tokens at width 256, Qwen3.5-4B's decision call); a cell
    none declares at another length or width, which takes the template."""
    from dew.nn import attention_kernels
    from dew.nn.attention import attention_case

    query = jax.ShapeDtypeStruct((1, tokens, 16, width), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, tokens, 4, width), jnp.bfloat16)
    ids = jax.ShapeDtypeStruct((1, tokens), jnp.int32)
    with generation.assumed("sm100"):
        case = attention_case(query, key, causal=True, segment_ids=ids, max_segments=16)
        routed = case.cell in attention_kernels.DECLARED and attention_kernels.CUDNN.refused(case) is None
    assert routed == declared


def test_a_value_given_as_its_keys_leading_columns_reaches_the_mosaic_forward_on_an_h100():
    """`KeyColumns(512)` of 576-wide keys through `scaled_dot_product_attention`, lowered for an H100 on its
    Mosaic mainloop: the forward reads the values from the key's slot (`MosaicForward.in_key`), so every
    Mosaic launch takes the key in its value operand's place, where the same call handed the slice streams a
    value of its own (in blocks of its columns): the public call's path to the template's key-slot read (row
    6644; a CPU's call takes the plain-JAX mainloop, which takes the slice either way)."""
    from dew.nn.kernels.lowered import custom_calls

    query = jax.ShapeDtypeStruct((1, 256, 4, 576), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, 256, 1, 576), jnp.bfloat16)

    def keyed(given: bool) -> list[bool]:
        def attend(query, key):
            value = attention.KeyColumns(512) if given else key[..., :512]
            return attention.scaled_dot_product_attention(query, key, value, causal=True,
                                                          implementation="template")

        with generation.assumed("sm90"), generation.chosen(attention_mainloop="mosaic"):
            lowered = jax.jit(attend).trace(query, key).lower(lowering_platforms=("cuda",))
        # Each launch's operands its queries, its keys and its values, the keys' in their place where it
        # reads the key's slot.
        return [call.operands[2] == call.operands[1] for call in custom_calls(lowered)
                if call.target == "mosaic_gpu_v2"]

    given, sliced = keyed(given=True), keyed(given=False)
    assert given and all(given), given
    assert sliced and not any(sliced), sliced


def test_backward_route_declines_and_runs_with_its_rounded_flag():
    """Row 6729: `attention_mosaic.backward_declined` and `attention_route.backward` accept `rounded=False`
    consistently, matching `operand_dtypes`' unrounded key/value gradient execution."""
    from dew.nn.kernels.templates import attention_mosaic, attention_route

    q = jnp.zeros((1, 64, 1, 64), jnp.bfloat16)
    spans = template.spans(64, 64, 1)
    row = jnp.zeros((1, 1, 64), jnp.float32)
    acc = jnp.zeros((1, 1, 64, 64), jnp.float32)
    residuals = (row, jnp.ones_like(row), jnp.zeros((1, 1, 64), jnp.int32),
                 template.Split(acc, row, jnp.ones_like(row), row))
    with generation.assumed("sm90"):
        assert attention_mosaic.backward_declined(q, q, q, spans, template.Hooks(), q, residuals=residuals,
                                                  rounded=False) is None
        grads = attention_route.backward(q, q, q, spans, template.Hooks(), q, residuals=residuals,
                                         rounded=False, interpret=True)
    assert grads.key.dtype == jnp.float32 and grads.value.dtype == jnp.float32


