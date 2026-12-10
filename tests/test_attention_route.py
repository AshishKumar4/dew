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

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import attention_terms, kept, traced_attention_terms
from flax import linen as nn
from generation_support import COMPILES_ON_CPU, here
from jax.sharding import Mesh, PartitionSpec
from reference_error import FEWEST_SEEDS, assert_as_exact, equations, with_gradients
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
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.numerics import Numerics

HEADS, KV_HEADS, WIDTH = 4, 2, 32


MESH_TENSOR, MESH_HEADS = 4, 8
"""The tensor shards of the per-shard test's mesh, beside its `ROWS` data shards, and its query heads: two on
each tensor shard, over one or two key heads, which is fewer than the shards."""


MESH_SEEDS = 512
"""A per-shard site's draws where none is sized for it (`seeds_for` with one device compared with itself:
the fewest, doubling from `FEWEST_SEEDS`, that resolve the factor)."""


WIDE_SEEDS = {6: 64, 8: 8}
"""The partly split and gathered key heads' sites' draws by their key heads, sized by `seeds_for` paired,
the split run against each arm it is compared with (the shares on one device and the reference path): 16
and 64 over six key heads, 8 and 8 over eight either way (at 512 each site took minutes of a CPU task)."""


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


_PLAIN_ROUTE_CASES = tuple(name for name in CASES if name not in SINK_SITES)
ROUTE_CASE_BATCHES = [
    ("plain-a", _PLAIN_ROUTE_CASES[:len(_PLAIN_ROUTE_CASES) // 2]),
    ("plain-b", _PLAIN_ROUTE_CASES[len(_PLAIN_ROUTE_CASES) // 2:]),
    *((name, (name,)) for name in SINK_SITES),
]


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: jnp.dtype(dtype).name)
@pytest.mark.parametrize("names", [names for _, names in ROUTE_CASE_BATCHES],
                         ids=[label for label, _ in ROUTE_CASE_BATCHES])
def test_a_named_template_route_is_on_par_with_the_reference_path_forward_and_backward(names, dtype):
    """The route's output and its gradients of the query, key, value and sinks, on par with the reference
    path (`implementation='reference'`) measured from float64 over the site's draws (check 1), each entry
    sized by its float64 terms over the keys the case keeps (`_terms`): a query that keeps one key has a dQ
    of zero in float64, which the fast form's D, formed from the rounded output, leaves a rounding off (the
    default form claims exact zeros only of a row of no keys, docs/design/testing.md); a case with sinks at
    `SINK_HEADS` over its own seeds (`SINK_SITES`)."""
    for name in names:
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


LOWERED = {
    "fp32-64-full": ("sm90", jnp.float32, 64, False, False),
    "fp32-128-causal": ("sm90", jnp.float32, 128, True, False),
    "bias-sm90-causal": ("sm90", jnp.bfloat16, 128, True, True),
    "bias-sm80-full": ("sm80", jnp.bfloat16, 128, False, True),
}
"""Calls lowered for a GPU on the named template: by the GPU, the operands' dtype, the head width, causal or
full, and a bias that varies by query (`[1, H, Q, K]` fp32) or none."""


_LOWERED_BY_GEN = [
    ("sm90-fp32", "sm90", ("fp32-64-full", "fp32-128-causal")),
    ("sm90-bias", "sm90", ("bias-sm90-causal",)),
    ("sm80", "sm80", ("bias-sm80-full",)),
]


@pytest.mark.parametrize(("generation_name", "names"), [(gen, names) for _, gen, names in _LOWERED_BY_GEN],
                         ids=[label for label, _, _ in _LOWERED_BY_GEN])
def test_a_call_named_onto_the_template_lowers_for_a_gpu(generation_name, names):
    """A call named onto the template (`implementation="template"`) lowered for an H100 or an A100, in both
    forms (`fast`, `accurate`), inferred and differentiated: fp32 operands at widths 64 and 128, and bf16
    under a bias that varies by query, each pass a kernel of a GPU mainloop that takes it
    (`lowered.kernel_calls`: Pallas's). Its values are check 1's on the template's mainloops
    (test_a_named_template_route_is_on_par_with_the_reference_path_forward_and_backward,
    test_a_dense_bias_named_onto_the_template_is_on_par_with_the_reference_path)."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.generation import run_precision
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.numerics import Numerics
    from dew.telemetry.instrumentation import PALLAS

    for name in names:
        _, dtype, width, causal, biased = LOWERED[name]
        shape = jax.ShapeDtypeStruct((1, 512, 2, width), dtype)
        bias = (jax.ShapeDtypeStruct((1, 2, 512, 512), jnp.float32),) if biased else ()

        def attend(query, key, value, *bias, causal=causal):
            return scaled_dot_product_attention(query, key, value, bias=bias[0] if bias else None,
                                                causal=causal, implementation="template")

        def trained(query, key, value, *rest, attend=attend):
            *bias, dout = rest
            out, pull = jax.vjp(attend, query, key, value, *bias)
            return out, pull(dout)

        for form in ("fast", "accurate"):
            with run_precision(Numerics(forms=form)):
                for differentiated in (False, True):
                    operands = (shape, shape, shape, *bias, *((shape,) if differentiated else ()))
                    lowered = lowered_for(trained if differentiated else attend, operands, generation_name)
                    assert any(call.kind in PALLAS for call in kernel_calls(lowered)), (
                        name, form, differentiated)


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

    @jax.jit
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
    is the compiled program's, which this CPU does not build): a new accelerator route qualifies through its
    real target lowering on a multi-device mesh."""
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


def test_the_route_takes_score_hooks_the_initial_state_and_an_output_hook():
    """`attend` runs a score hook and the initial state, and an output hook on its output, its backward
    differentiating through it: the hooked call on par with the hook of the unhooked one, its output and
    every operand's gradient (check 1); and returns its softmax's rows (`stats`), differentiated with its
    maximum held, on par with the reference's."""
    query, key, value, sinks, _ = drawing(QUERIES, KEYS, jnp.float32, sinks=True)(0)
    assert sinks is not None
    spans = template.spans(QUERIES, KEYS, ROWS, causal=True)
    hooks = template.Hooks(score=Hook(template.Capped(SOFTCAP)),
                           initial=template.sinks(sinks, ROWS, QUERIES, WIDTH))
    assert attention_route.attend(query, key, value, spans, hooks).shape == (ROWS, QUERIES, HEADS, WIDTH)

    def hooked(query, key, value):
        return attention_route.attend(query, key, value, spans, template.Hooks(output=Hook(jnp.tanh)))

    def after(query, key, value):
        return jnp.tanh(attention_route.attend(query, key, value, spans, template.Hooks()))

    def draw(seed):
        query, key, value, _, cotangent = drawing(QUERIES, KEYS, jnp.float32, sinks=False)(seed)
        return query, key, value, cotangent

    def truth(query, key, value):
        return template.reference(query, key, value, spans, template.Hooks(output=Hook(jnp.tanh)))

    assert_as_exact(jax.jit(with_gradients(hooked)), jax.jit(with_gradients(after)), draw,
                    "the route's output hook", seeds=FEWEST_SEEDS, truth_fn=with_gradients(truth))

    # Its softmax's rows (`stats`): the output fp32, the maximum held and the denominator's derivative
    # `exp(s - peak)` a key's, so a loss through `log(total) + peak` and the output is on par with the
    # reference's rows under the held maximum, each gradient fed through the backward's D (`offset`).
    def logged(out, peak, total):
        return out + (jnp.log(total) + peak).swapaxes(1, 2)[..., None]

    def stated(query, key, value):
        return logged(*attention_route.attend(query, key, value, spans, template.Hooks(), stats=True))

    def rows_of(query, key, value):
        out, peak, total = template.reference(query, key, value, spans, template.Hooks(), residuals=True,
                                              out_dtype=jnp.float32)
        held = jax.lax.stop_gradient(peak)
        return logged(out, held, total * jnp.exp(peak - held))

    out, peak, total = attention_route.attend(query, key, value, spans, template.Hooks(), stats=True)
    rows_shape = (ROWS, HEADS, QUERIES)
    assert (out.dtype, peak.shape, total.shape) == (jnp.float32, rows_shape, rows_shape)
    assert_as_exact(jax.jit(with_gradients(stated)), jax.jit(with_gradients(rows_of)), draw,
                    "the route's softmax rows", seeds=FEWEST_SEEDS)


def test_an_output_hook_reads_the_normalized_output_before_it_narrows():
    """A bfloat16 call's output hook reads the normalized output in fp32 and the output narrows once after
    it, as the template's contract takes it (`reference`): four keys of zero logits over values 1, 1, 1 and
    1 + 2^-7 in one column, whose mean 1 + 2^-9 a bfloat16 reads as 1, under a hook taking that column to
    its gate over `o - 1`: 512 times the gate where the mean is held, inf where the output narrowed first
    (row 15224). Its output and its gradients of the query, key, value and gate on par with the reference
    (check 1), in each form (the fast one keeps its output for the backward's D, the accurate one its
    split sums). The gates are powers of two, so the hook's cotangent `-gate dO / (o - 1)^2` is a bfloat16's,
    as the backward's launches take it."""
    shape = (1, 4, 1, 16)
    spans = template.spans(shape[1], shape[1], shape[0], causal=False)
    forms = tuple(attention_route.FORMS)

    def hook(out, gate):
        return out.at[:, 0].set(gate[:, 0] / (out[:, 0] - 1))

    def hooked(gate):
        return template.Hooks(output=Hook(hook, (Side(gate, template.Kind.OUTPUT),)))

    arms = {form: with_gradients(lambda query, key, value, gate, acc=form == "accurate":
                                 attention_route.attend(query, key, value, spans, hooked(gate),
                                                        accurate=acc))
            for form in forms}
    ref = with_gradients(lambda query, key, value, gate:
                         template.reference(query, key, value, spans, hooked(gate)))

    def draw(seed):
        values, signs, powers, cotangent = jax.random.split(jax.random.key(seed), 4)
        zeros = jnp.zeros(shape, jnp.bfloat16)
        value = jax.random.normal(values, shape, jnp.bfloat16).at[0, :, 0, 0].set(1)
        signed = jnp.where(jax.random.bernoulli(signs, 0.5, shape), 1.0, -1.0)
        gate = (signed * 2.0 ** jax.random.randint(powers, shape, -2, 3)).astype(jnp.bfloat16)
        return (zeros, zeros, value.at[0, 3, 0, 0].add(2 ** -7), gate,
                jax.random.normal(cotangent, shape, jnp.bfloat16))

    assert_as_exact(jax.jit(lambda *xs: {form: fn(*xs) for form, fn in arms.items()}),
                    jax.jit(lambda *xs: dict.fromkeys(forms, ref(*xs))), draw,
                    "an output hook past fast and accurate bfloat16 calls", seeds=FEWEST_SEEDS)


def test_an_output_hooks_cotangent_past_float16_holds():
    """A float16 call's output hook whose cotangent passes float16's largest, which the backward's launches
    take it at: 32 keys of zero logits over values of 1 + 2^-10 in one column under a hook of 1 / (o - 1)
    there, a unit cotangent `-2^20` past it, each key's value gradient `-2^15`, finite as the reference's
    instead of overflowing to inf. Its output and gradients are on par with the reference (check 1)."""
    shape, keys = (1, 1, 1, 16), 32
    spans = template.spans(shape[1], keys, shape[0], causal=False)
    hooks = template.Hooks(output=Hook(lambda out: out.at[:, 0].set(1 / (out[:, 0] - 1))))
    forms = tuple(attention_route.FORMS)

    arms = {form: with_gradients(lambda query, key, value, acc=form == "accurate":
                                 attention_route.attend(query, key, value, spans, hooks, accurate=acc))
            for form in forms}
    ref = with_gradients(lambda query, key, value: template.reference(query, key, value, spans, hooks))

    def draw(seed):
        width = (shape[0], keys, 1, shape[3])
        value = jax.random.normal(jax.random.key(seed), width, jnp.float16).at[0, :, 0, 0].set(1 + 2 ** -10)
        return (jnp.zeros(shape, jnp.float16), jnp.zeros(width, jnp.float16), value,
                jnp.ones(shape, jnp.float16))

    assert_as_exact(jax.jit(lambda *xs: {form: fn(*xs) for form, fn in arms.items()}),
                    jax.jit(lambda *xs: dict.fromkeys(forms, ref(*xs))), draw,
                    "an output hook's cotangent past fast and accurate float16 calls", seeds=FEWEST_SEEDS)


def test_an_output_hooks_small_cotangents_hold_beside_large_ones():
    """A float16 call's output hook raising one column by 2^32, its cotangent there past float16's largest,
    beside another column's cotangent of 2^-13: the value's gradient in that column `2^-15`, a float16
    subnormal, as the reference's (the whole cotangent taken beneath the large column's power read it 0, row
    15326). Its value gradient past the raised column on par with the reference (check 1)."""
    shape, keys = (1, 1, 1, 16), 4
    spans = template.spans(shape[1], keys, shape[0], causal=False)
    hooks = template.Hooks(output=Hook(lambda out: out.at[:, 0].multiply(2.0 ** 32)))
    forms = tuple(attention_route.FORMS)

    def value_gradient(call):
        def gradient(query, key, value, cotangent):
            _, pull = jax.vjp(lambda value: call(query, key, value, spans, hooks), value)
            return pull(cotangent)[0][..., 1:]
        return gradient

    arms = {form: value_gradient(lambda q, k, v, sp, hk, acc=form == "accurate":
                                 attention_route.attend(q, k, v, sp, hk, accurate=acc))
            for form in forms}
    ref = value_gradient(template.reference)

    def draw(seed):
        width = (shape[0], keys, 1, shape[3])
        value = jax.random.normal(jax.random.key(seed), width, jnp.float16).at[0, :, 0, 0].set(2 ** -24)
        cotangent = jnp.zeros(shape, jnp.float16).at[0, 0, 0, 0].set(1).at[0, 0, 0, 1].set(2 ** -13)
        return jnp.zeros(shape, jnp.float16), jnp.zeros(width, jnp.float16), value, cotangent

    assert_as_exact(jax.jit(lambda *xs: {form: fn(*xs) for form, fn in arms.items()}),
                    jax.jit(lambda *xs: dict.fromkeys(forms, ref(*xs))), draw,
                    "an output hook's small cotangents beside large ones in fast and accurate float16 calls",
                    seeds=FEWEST_SEEDS)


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


def _launches(fn, *operands) -> set[str]:
    """The kernels `fn`'s program launches, by the launches themselves: FlashAttention's FFI targets
    ('flash'), cuDNN's fused attention by its forward's primitives (`fused_attention_stablehlo`'s, 'cudnn'),
    the template's Pallas launches ('template', `report.named`'s `attention_` kernels), and any other native
    launch by its name."""
    from jax._src.cudnn import fused_attention_stablehlo as cudnn_attention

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


@pytest.mark.usefixtures("without_deterministic_ops")
def test_an_rtx_pro_6000_call_emits_its_qualified_forward_and_pullback():
    """Default dispatch on measured G4 cells must emit each receipt's qualified program, not merely
    report its name. An inference-only vendor's receipt never qualifies that vendor's backward. Where
    the target's program cannot lower on this host, report that vendor rather than substituting one."""
    from dew.nn import attention_kernels
    from dew.nn.kernels import selection

    with generation.assumed("sm120"):
        for rows, tokens, width, causal in ((1, 4096, 64, True), (2, 8192, 256, False),
                                            (1, 4096, 128, False), (2, 8192, 128, True)):
            query = jax.ShapeDtypeStruct((rows, tokens, 32, width), jnp.bfloat16)
            key = jax.ShapeDtypeStruct((rows, tokens, 8, width), jnp.bfloat16)

            def call(query, key, value, *, causal=causal):
                return scaled_dot_product_attention(query, key, value, causal=causal)

            receipt = attention_kernels.RECEIPTS[attention.attention_case(query, key, causal=causal).cell]
            # The receipt qualifies either a whole implementation or a vendor forward alone. In the latter
            # case the template must compute all gradients; a reported split is not proof that it did.
            implementation = receipt.kernel.name
            primal = implementation.removesuffix("_inference")
            backward = "template" if primal != implementation else implementation
            grad = jax.grad(lambda *args, c=call: c(*args).astype(jnp.float32).sum(), argnums=(0, 1, 2))
            for fn, qualified in ((call, primal), (grad, backward)):
                if attention_kernels.unlowered(qualified) is None:
                    assert _launches(fn, query, key, key) == (set() if qualified == "xla" else {qualified})
                else:
                    with pytest.raises(selection.Unlowerable) as refused:
                        jax.jit(fn).trace(query, key, key).lower(lowering_platforms=("cuda",))
                    assert refused.value.kernel == qualified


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


def test_a_value_of_its_keys_columns_under_a_key_prologue_taken_first_streams_the_keys_as_given():
    """`KeyColumns(512)` of 576-wide keys under a key prologue whose side is each key head's own
    (`Kind.HEAD`, which the template's kernels cannot place over the shards' query heads, so the call applies
    it first, `_prologues_in`), lowered for an H100 on its Mosaic mainloop: no launch reads the key's slot as
    its values, which are the keys as given, not as the prologue turned them (row 15208: the launch read
    the prologued keys as its values, all-one values attending to twos)."""
    from dew.nn.kernels.lowered import custom_calls
    from dew.nn.kernels.templates.hooks import Hook, Side

    query = jax.ShapeDtypeStruct((1, 256, 4, 576), jnp.bfloat16)
    key = jax.ShapeDtypeStruct((1, 256, 2, 576), jnp.bfloat16)
    scale = jax.ShapeDtypeStruct((2,), jnp.float32)

    def scaled(tile, positions, factor):
        del positions
        return (tile.astype(jnp.float32) * factor).astype(tile.dtype)

    def attend(query, key, scale):
        return attention.scaled_dot_product_attention(
            query, key, attention.KeyColumns(512), causal=True, implementation="template",
            key_prologue=Hook(scaled, (Side(scale, template.Kind.HEAD),)))

    with generation.assumed("sm90"), generation.chosen(attention_mainloop="mosaic"):
        lowered = jax.jit(attend).trace(query, key, scale).lower(lowering_platforms=("cuda",))
    keyed = [call.operands[2] == call.operands[1] for call in custom_calls(lowered)
             if call.target == "mosaic_gpu_v2"]
    assert keyed and not any(keyed), keyed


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


@pytest.mark.parametrize("generation_name", ["sm80", "sm90", "sm120"])
def test_a_step_over_a_key_cache_takes_cudnn_where_it_measured_more_than_15_percent_faster(generation_name):
    """A bf16 step over a full key cache (a query a row over key lengths, 32 query heads over 8), as an A100,
    an H100 and an RTX PRO 6000 serve it by default: cuDNN's whole call infers at each cell where it measured
    more than 15% faster than the default route (`attention_kernels._CACHE_CELLS`: one and eight rows over
    4096 keys, one row over 32768, widths 64 and 128), the template within 15% of it
    (eight rows over 32768, an H100's at width 64 apart) and at a cell none timed (2048 keys, fp16),
    row 15442. A cross-attention of the grouped step's own shape, four queries of 8 heads over 8
    without key lengths, is no step over a cache: the template (row 15679)."""
    declared = {(1, 4096, 64), (1, 4096, 128), (1, 32768, 64), (1, 32768, 128), (8, 4096, 64), (8, 4096, 128)}
    if generation_name == "sm90":
        declared.add((8, 32768, 64))
    cells = [(rows, keys, width, jnp.bfloat16)
             for rows in (1, 8) for keys in (4096, 32768) for width in (64, 128)]
    cells += [(1, 2048, 128, jnp.bfloat16), (1, 4096, 128, jnp.float16)]
    with generation.assumed(generation_name):
        for rows, keys, width, dtype in cells:
            query = jax.ShapeDtypeStruct((rows, 1, 32, width), dtype)
            key = jax.ShapeDtypeStruct((rows, keys, 8, width), dtype)
            lengths = jax.ShapeDtypeStruct((rows,), jnp.int32)
            step = _decided(lambda q, k, n, **decided: scaled_dot_product_attention(
                q, k, k, key_value_seq_lengths=n, **decided), query, key, lengths)
            expected = ("cudnn_inference" if dtype == jnp.bfloat16 and (rows, keys, width) in declared
                        else "template")
            assert step == expected, (rows, keys, width, dtype, step)
            crossed = _decided(lambda q, k, **decided: scaled_dot_product_attention(q, k, k, **decided),
                               jax.ShapeDtypeStruct((rows, 4, 8, width), dtype), key)
            assert crossed == "template", (rows, keys, width, dtype, crossed)


def _decided(attend, *operands) -> str:
    """The kernel `attend`'s call of `operands` resolves to, the call staging none (`deciding`): its route
    alone, no kernel traced; on a host loading no cuDNN, the kernel the selection names it cannot lower
    (`selection.Unlowerable`)."""
    from dew.nn.kernels.selection import Unlowerable

    deciding: list = []
    try:
        jax.eval_shape(lambda *args: attend(*args, deciding=deciding), *operands)
    except Unlowerable as unlowered:
        return unlowered.kernel
    return next(route.kernel for route in deciding if route.choice is generation.Choice.ATTENTION)


def test_a_b200_takes_cudnn_at_the_calls_it_timed_and_the_template_beside_them():
    """A bf16 causal call on a B200 takes cuDNN at a shape its receipts timed (`attention_kernels._B200`):
    its grid's 8 x 2048 at 16/4 d128, its model call Qwen3.5-4B's 2 x 4096 at 16/4 d256, and its packed
    documents over 12288 tokens a row at one row and four. Beside them, each axis
    within the timed ranges but at a shape none timed, the template: 2 x 2048 at 8/2 d64, three rows of 257
    queries over 513 keys, the packed call at two rows, and the timed packed shape over another sequence's
    documents aligned to their last keys (`CrossDocuments`), which cuDNN takes as their mask, not its packed
    sequences (rows 15441, 15689)."""
    from dew.nn.documents import CrossDocuments

    def taken(rows, queries, keys, heads, kv_heads, width, documents=None):
        query = jax.ShapeDtypeStruct((rows, queries, heads, width), jnp.bfloat16)
        key = jax.ShapeDtypeStruct((rows, keys, kv_heads, width), jnp.bfloat16)
        ids = jax.ShapeDtypeStruct((rows, keys), jnp.int32)
        segments = {None: None, "own": ids, "cross": CrossDocuments(ids, ids)}[documents]

        def attend(q, k, segments, **decided):
            return scaled_dot_product_attention(q, k, k, causal=True, segment_ids=segments,
                                                max_segments=None if documents is None else 12, **decided)

        return _decided(attend, query, key, segments)

    with generation.assumed("sm100"):
        timed = [taken(8, 2048, 2048, 16, 4, 128), taken(2, 4096, 4096, 16, 4, 256),
                 taken(1, 12288, 12288, 16, 4, 256, "own"), taken(4, 12288, 12288, 16, 4, 256, "own")]
        beside = [taken(2, 2048, 2048, 8, 2, 64), taken(3, 257, 513, 8, 2, 64),
                  taken(2, 12288, 12288, 16, 4, 256, "own"), taken(1, 12288, 12288, 16, 4, 256, "cross")]
    assert timed == ["cudnn"] * 4 and beside == ["template"] * 4, (timed, beside)


def test_a_differentiated_calls_residuals_are_what_a_policy_saving_their_name_keeps():
    """A differentiated call's residuals, those its backward reads (its rows' maxima, denominators and anchor
    keys and its split sums) and its output, which its output hook's own backward reads past the call (a
    gated layer's gate), carry `Residual.ATTENTION_KEPT` at the rule's own forward, so a remat policy saving
    that name keeps them, its output and split sums among them (`[B, Q, H, Dv]`, `[B, H, Q, Dv]` fp32), its
    backward replays no forward (its products the plain call's, where saving none replays the forward's), and
    the gradients under it are the plain call's bit for bit."""
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    from dew.nn.residuals import Residual

    rows, tokens, heads, width = 1, 64, 2, 32
    spans = template.spans(tokens, tokens, rows, causal=True)
    draws = [jax.random.normal(jax.random.key(seed), (rows, tokens, heads, width), jnp.float32)
             for seed in range(4)]
    query, key, value, dout = (draw.astype(jnp.bfloat16) for draw in draws)

    def attended(q, k, v):
        return attention_route.attend(q, k, v, spans, template.Hooks(output=Hook(jnp.tanh)))

    name = Residual.ATTENTION_KEPT
    saving = jax.checkpoint(attended, policy=jax.checkpoint_policies.save_only_these_names(name))
    replaying = jax.checkpoint(attended, policy=jax.checkpoint_policies.nothing_saveable)
    # Besides its operands and constants, what it saves: each named where the call's rule returns it, so
    # reported as that call's output.
    given = ("from the argument", "from a constant")
    held = [aval.shape for aval, source in saved_residuals(saving, query, key, value)
            if isinstance(aval, ShapedArray) and not source.startswith(given)]
    shapes = {(rows, tokens, heads, width), (rows, heads, tokens, width), (rows, heads, tokens)}
    assert set(held) == shapes, held

    def products_of_backward(form):
        pull = jax.vjp(form, query, key, value)[1]
        return sum(eqn.primitive.name == "dot_general" for eqn in equations(jax.make_jaxpr(pull)(dout).jaxpr))

    plain, kept, replayed = map(products_of_backward, (attended, saving, replaying))
    assert kept == plain < replayed, (plain, kept, replayed)
    grads = [jax.vjp(form, query, key, value)[1](dout) for form in (attended, saving)]
    for kept_grad, plain_grad in zip(*grads, strict=True):
        np.testing.assert_array_equal(np.asarray(kept_grad), np.asarray(plain_grad))


def _decoder_rungs_keep_compact_residuals(rows, tokens, heads, width, expected):
    """A decoder's public recompute-only rungs run `DecoderBlock._forward` without nn.remat and keep compact
    `OutputResiduals` even when naming GATED_PRODUCT or ATTENTION_KEPT."""
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.residuals import Residual

    given = ("from the argument", "from a constant")
    token_spec = jax.ShapeDtypeStruct((rows, tokens), jnp.int32)

    def built(remat):
        model = CausalTransformer(
            vocab_size=64, emb_features=heads * width, num_layers=1, num_heads=heads,
            num_kv_heads=heads, head_dim=width, mlp_features=heads * width * 2,
            max_seq_len=tokens, dtype="bfloat16", remat=remat)
        return model, jax.eval_shape(model.init, jax.random.key(0), token_spec)

    for recompute_names in ((Residual.GATED_PRODUCT,), (Residual.ATTENTION_KEPT,)):
        model, variables = built(RematPolicy(recompute=recompute_names))
        checked = jax.checkpoint(
            lambda params, ids, m=model: m.apply(params, ids, train=True),
            policy=jax.checkpoint_policies.save_only_these_names(Residual.ATTENTION_KEPT))
        held = sorted(
            (aval.shape, aval.dtype)
            for aval, source in saved_residuals(checked, variables, token_spec)
            if isinstance(aval, ShapedArray) and not source.startswith(given))
        assert held == expected, (recompute_names, held)


def test_an_output_residual_mosaic_call_keeps_only_batch_led_output_and_row_stats():
    """An ungated bf16 Mosaic call (`Kept.OUTPUT`) names only its `(out, peak, total)` under
    `Residual.ATTENTION_KEPT` (no wide fp32 split copy or constant sentinel broadcasts), an output-hooked one
    its fp32 output and rows alike, replays no forward
    launch in its backward, forms its backward's D from the output without expanding it, and declares query
    axis 0 as axis 0 of every Mosaic forward output (`OUTPUT_DIMS`, both `Kept.OUTPUT` and `Kept.SPLIT`)."""
    import json

    from jax._src.ad_checkpoint import saved_residuals
    from jax._src.pallas.mpmd import mpmd_map_p
    from jax.core import ShapedArray

    from dew.nn.kernels import generation
    from dew.nn.kernels.templates.outputs import OUTPUT_DIMS
    from dew.nn.residuals import Residual, recomputing

    rows, tokens, heads, width = 2, 128, 2, 64
    spans = template.spans(tokens, tokens, rows, causal=True)
    spec = jax.ShapeDtypeStruct((rows, tokens, heads, width), jnp.bfloat16)

    def attended(q, k, v):
        return attention_route.attend(q, k, v, spans)

    def gated(q, k, v):
        return attention_route.attend(q, k, v, spans, template.Hooks(output=Hook(jnp.tanh)))

    with generation.assumed("sm90"):
        saving = jax.checkpoint(
            attended, policy=jax.checkpoint_policies.save_only_these_names(Residual.ATTENTION_KEPT))
        replaying = jax.checkpoint(attended, policy=jax.checkpoint_policies.nothing_saveable)
        given = ("from the argument", "from a constant")
        expected = sorted([((rows, tokens, heads, width), jnp.dtype(jnp.bfloat16)),
                           ((rows, heads, tokens), jnp.dtype(jnp.float32)),
                           ((rows, heads, tokens), jnp.dtype(jnp.float32))])
        # Reuse ONE cached jax.checkpoint callable across every replay and retention scope to prove
        # `dew._cache.REMATTED` and `RETAINED` key JAX's trace cache on replay entry and retention.
        shared_checked = jax.checkpoint(
            attended, policy=jax.checkpoint_policies.save_only_these_names(Residual.ATTENTION_KEPT))

        def saved_under(recomputed, retained, *, rematted: bool = False):
            with recomputing(recomputed, retained=retained, rematted=rematted):
                return sorted(
                    (aval.shape, aval.dtype)
                    for aval, source in saved_residuals(shared_checked, spec, spec, spec)
                    if isinstance(aval, ShapedArray) and not source.startswith(given))

        for recomputed, retained, rematted in (
                (None, (), False),
                ((), (), False),
                ((Residual.DELTA_MEMORY, Residual.LOG_LINEAR_LEVELS), (), False),
                ((Residual.GATED_PRODUCT,), (), False),
                ((Residual.ATTENTION_KEPT,), (), False),
                ((Residual.GATED_PRODUCT,), (Residual.Q_PROJ, Residual.ATTENTION_KEPT), True)):
            held = saved_under(recomputed, retained, rematted=rematted)
            assert held == expected, (recomputed, retained, rematted, held)
        for recomputed, retained in (
                ((Residual.GATED_PRODUCT,), (Residual.Q_PROJ, Residual.GATE_PROJ)),
                ((), ())):
            held = saved_under(recomputed, retained, rematted=True)
            assert ((rows, heads, tokens, width), jnp.dtype(jnp.float32)) in held, (
                recomputed, retained, held)
        # Re-enter ATTENTION_KEPT-retained replay after non-retained replay on the same cached callable:
        assert saved_under((Residual.GATED_PRODUCT,), (Residual.Q_PROJ, Residual.ATTENTION_KEPT),
                           rematted=True) == expected
        hooked = saved_residuals(jax.checkpoint(gated, policy=jax.checkpoint_policies.save_only_these_names(
            Residual.ATTENTION_KEPT)), spec, spec, spec)
        wide = [(shape, jnp.dtype(jnp.float32)) for shape, _ in expected]
        assert sorted((aval.shape, aval.dtype) for aval, source in hooked
                      if isinstance(aval, ShapedArray) and not source.startswith(given)) == wide, hooked

        _decoder_rungs_keep_compact_residuals(rows, tokens, heads, width, expected)

        def backward_of(form):
            return list(equations(jax.make_jaxpr(
                lambda q, k, v, d: jax.vjp(form, q, k, v)[1](d))(spec, spec, spec, spec).jaxpr))

        plain, kept, replayed = (sum(eqn.primitive is mpmd_map_p for eqn in backward_of(form))
                                 for form in (attended, saving, replaying))
        assert kept == plain < replayed, (plain, kept, replayed)
        # Its backward forms D from the kept output in its launch (`attention_gradient.output_delta`): no
        # gather of the anchor's values and no fp32 transposed copy of the output (`output_split`).
        glue = [eqn for eqn in backward_of(attended) if eqn.primitive.name == "gather"
                or (eqn.primitive.name == "transpose" and eqn.outvars[0].aval.dtype == jnp.float32
                    and tuple(eqn.outvars[0].aval.shape) == (rows, heads, tokens, width))]
        assert not glue, glue

        for form in (attended, gated):
            traced = jax.make_jaxpr(
                lambda q, k, v, fn=form: jax.vjp(fn, q, k, v)[0])(spec, spec, spec).jaxpr
            maps = [eqn for eqn in equations(traced) if eqn.primitive is mpmd_map_p and eqn.outvars]
            assert maps
            for eqn in maps:
                declared = json.loads((eqn.ctx.xla_metadata or {})[OUTPUT_DIMS])
                assert len(declared) == len(eqn.outvars) and all(
                    dims and dims[0] == [[0, 0]] for dims in declared), declared


def test_recomputed_attention_does_not_hold_output_live_at_mlp_backward_peak():
    """Under a save-based remat rung that recomputes attention without retaining `Residual.ATTENTION_KEPT`,
    a compiled multi-layer gated transformer step keeps recomputed attention outputs off the peak live buffer
    set instead of hoisting them ahead of MLP backward (row 15878)."""
    from token_support import token_rows

    from dew.distributed.placement import Layout
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import REMAT_POLICIES
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.residuals import Residual
    from dew.objectives.lm import LMObjective
    from dew.optim import AdamW, OptimConfig
    from dew.training import MeshSpec, Trainer, TrainerAdvanced, ahead as ahead_mod
    from dew.training.live_buffers import peak_live

    model = CausalTransformer(
        vocab_size=256,
        emb_features=2560,
        num_layers=2,
        num_heads=16,
        num_kv_heads=4,
        head_dim=256,
        mlp_features=9216,
        max_seq_len=12288,
        dtype="bfloat16",
        qk_norm=True,
        output_gate=True,
        remat=REMAT_POLICIES["minimal_with_delta_proj_scan_and_conv"],
    )
    trainer = Trainer(
        LMObjective(model, 12288),
        OptimConfig(optimizer=AdamW(), lr=1e-3).build(None),
        key=jax.random.key(0),
        mesh=MeshSpec().build(compile_only_gpus("sm90", 1, 96 * 2**30)),
        advanced=TrainerAdvanced(layout=Layout(min_shard=2560)),
        split=2,
    )
    batch = token_rows(256, 2, 12289)
    with ahead_mod._targeted(trainer, batch, what="compile_ahead",
                             platforms=(frozenset({"gpu"}),)) as targeted:
        planned = trainer._compiled_plan(
            targeted.start.abstract, ahead_mod.step_batch(trainer, batch),
            None, placed=targeted.start.placed_variables)
    live = peak_live(planned.executable) or ()

    assert any(Residual.GATE_PROJ in b.names for b in live), live
    offending = [b for b in live
                 if b.kind != "parameter" and (Residual.ATTENTION_OUTPUT in b.names
                                               or Residual.CONTEXT in b.names)]
    assert not offending, offending


def test_meanflow_step_differentiates_through_template_attention_jvp():
    """A MeanFlow training step differentiates the model in forward mode (`jax.jvp`) inside `value_and_grad`:
    under `implementation='template'` (`attention_route._route` via `derivatives.bind`), its loss and
    parameter gradients are on par with `implementation='xla'` from float64."""
    from float64_replay import float64_replay
    from model_support import attending, under_kernels
    from reference_error import FEWEST_SEEDS, assert_as_exact

    from dew.diffusion import presets
    from dew.inputs import CharTable, Condition, Field, InputSpec
    from dew.nn.backbones import SimpleDiT
    from dew.objectives.base import Step
    from dew.objectives.diffusion.few_step import SMOOTH_TIME_SCALE, MeanFlowObjective

    model = SimpleDiT(patch_size=2, emb_features=16, num_layers=1, num_heads=2, mlp_ratio=1, interval=True,
                      dtype="bfloat16", time_scale=SMOOTH_TIME_SCALE)
    inputs = InputSpec(Field("image", (4, 4, 3)),
                       {"textcontext": Condition(CharTable.from_pretrained("char_table"))})
    task = MeanFlowObjective(model, presets.MeanFlow()(), inputs, instantaneous=0.5, ema_decay=None)
    tokens = task.inputs.tokenize(["a", "b", "c", "d"])

    @attending("xla")
    @jax.jit
    def draw(seed):
        k_img, k_step, k_init, k_fill = jax.random.split(jax.random.PRNGKey(seed), 4)
        variables = task.init(k_init)
        tree = jax.tree.structure(variables["params"])
        fill_keys = jax.tree.unflatten(tree, list(jax.random.split(k_fill, tree.num_leaves)))

        def init_nonzero(leaf, k):
            if leaf.ndim < 2:
                return leaf
            fan_in = max(1, leaf.size // leaf.shape[-1])
            drawn = (jax.random.normal(k, leaf.shape, leaf.dtype) * (fan_in ** -0.5)).astype(leaf.dtype)
            return jnp.where(jnp.any(leaf != 0), leaf, drawn)

        params = jax.tree.map(init_nonzero, variables["params"], fill_keys)
        pixels = jax.random.randint(k_img, (4, 4, 4, 3), 0, 256).astype(jnp.uint8)
        return {**variables, "params": params}, pixels, k_step

    def stepped(variables, pixels, key):
        batch = {"image": pixels, **tokens}
        step = Step(step=jnp.asarray(0), key=jnp.asarray(key), ema=None)
        return jax.value_and_grad(
            lambda p: task.scalar_loss({**variables, "params": p}, batch, step)[0]
        )(variables["params"])

    assert_as_exact(
        attending("template")(jax.jit(stepped)), attending("xla")(jax.jit(stepped)), draw,
        "MeanFlow step on template", seeds=FEWEST_SEEDS,
        truth_fn=under_kernels(attention="xla", grouped_matmul="xla")(float64_replay(stepped, compiled=True)))


@COMPILES_ON_CPU
def test_dense_peak_measures_xla_step_without_algebra_passes():
    """`attention_kernels._dense_peak` measures XLA dense attention's training memory with algebra passes
    disabled so it compiles XLA's step directly without triggering recognition or rewrites."""
    from dew.algebra import records
    from dew.nn import attention_kernels

    attention_kernels._dense_peak_of.cache_clear()
    query = jax.ShapeDtypeStruct((2, 16, 4, 8), jnp.float32)
    key = jax.ShapeDtypeStruct((2, 16, 2, 8), jnp.float32)
    with generation.assumed("sm90"):
        case = attention.attention_case(query, key, causal=True)
        with records.recording(records.Recorded()) as recorded:
            peak = attention_kernels._dense_peak(case)
    assert peak is not None and peak > 0
    assert not recorded.passes and not recorded.rewritten, recorded
