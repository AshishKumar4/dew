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
from reference_error import FEWEST_SEEDS, assert_as_exact, with_gradients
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
    case_keep,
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
from dew.nn.precision import Numerics


@pytest.mark.parametrize(("device", "dense_route", "decode_route"), [
    (("gfx942", "rocm", "gfx942"), 'template', 'xla'),
    (("gfx942", "gpu", "gfx942"), 'template', 'xla'),
    (("Intel GPU Max", "oneapi", None), 'xla', 'xla'),
    (("unidentified GPU", "gpu", None), 'template', 'xla'),
    (("NVIDIA T4", "gpu", "7.5"), 'template', 'template'),
    (("NVIDIA H100", "gpu", "9.0"), 'template', 'decode'),
])
def test_cuda_attention_pins_require_the_placed_cuda_architecture(device, dense_route, decode_route):
    from dew.nn.attention_kernels import DECODE
    from dew.nn.kernels.selection import KernelRefused, select

    kind, platform, cc = device
    mesh = jax.sharding.AbstractMesh((1,), ('x',), abstract_device=jax.sharding.AbstractDevice(
        kind, None, platform, cc))
    dense = jax.ShapeDtypeStruct((1, 128, 4, 64), jnp.bfloat16)
    query = jax.ShapeDtypeStruct((1, 1, 4, 64), jnp.bfloat16)
    lengths = jax.ShapeDtypeStruct((1,), jnp.int32)
    with jax.sharding.use_abstract_mesh(mesh):
        assert attention.resolve_implementation('auto', dense, dense).kernel == dense_route
        assert attention.resolve_implementation('auto', query, dense, key_value_seq_lengths=lengths
                                                ).kernel == decode_route
        case = attention.attention_case(query, dense, key_value_seq_lengths=lengths)
        for name in ('cudnn', 'triton'):
            if decode_route == 'decode':
                assert attention.resolve_implementation(name, dense, dense).kernel == name
            else:
                with pytest.raises(KernelRefused) as exc:
                    attention.resolve_implementation(name, dense, dense)
                assert exc.value.first.code in ('backend', 'capability')
        # The context's decode pin only applies to the DECODE op. Check that op itself,
        # even on oneAPI where the public attention call already chose ordinary XLA.
        with generation.chosen(decode='decode'):
            if decode_route == 'decode':
                assert select(DECODE, case).kernel == 'decode'
            else:
                with pytest.raises(KernelRefused) as exc:
                    select(DECODE, case)
                assert exc.value.first.code == 'capability'


def test_an_explicit_abstract_gfx_target_does_not_inherit_its_outer_cuda_mesh():
    from jax.experimental.pallas import triton

    from dew.nn.kernels.lowered import custom_calls
    from dew.nn.kernels.selection import KernelRefused

    gpu, = generation.compile_only_gpus('sm90', multiprocessors=114)
    cuda_mesh = Mesh(np.array([gpu]), ('x',))
    gfx_mesh = jax.sharding.AbstractMesh((1,), ('x',), abstract_device=jax.sharding.AbstractDevice(
        'gfx942', None, 'gpu', 'gfx942'))
    q = jax.ShapeDtypeStruct((1, 1, 4, 64), jnp.bfloat16)
    kv = jax.ShapeDtypeStruct((1, 128, 4, 64), jnp.bfloat16)
    lengths = jax.ShapeDtypeStruct((1,), jnp.int32)

    @jax.jit
    def decode(q, k, v, lengths):
        return scaled_dot_product_attention(q, k, v, key_value_seq_lengths=lengths)

    def has_decode_kernel(platform):
        lowered = decode.trace(q, kv, kv, lengths).lower(lowering_platforms=(platform,))
        return any(call.target == triton.CUSTOM_CALL_TARGET_NAME for call in custom_calls(lowered))

    with jax.set_mesh(cuda_mesh):
        assert has_decode_kernel('cuda')
        with jax.sharding.use_abstract_mesh(gfx_mesh):
            with pytest.raises(KernelRefused) as exc:
                attention.resolve_implementation('cudnn', kv, kv)
            assert exc.value.first.code == 'capability'
            assert not has_decode_kernel('rocm')
            assert generation.device_memory() is None  # No local allocator for the target.
        # With no target metadata JAX uses the default device. The outer topology still
        # enumerates its physical devices, but cannot supply a CUDA decision for this scope.
        with (jax.default_device(jax.local_devices(backend='cpu')[0]),
              jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((1,), ('x',)))):
            assert generation.placed_devices() == [gpu]
            assert generation.device_generation() == 'cpu' and not generation.cuda_at_least(8, 0)
        assert generation.gpu_target().multiprocessors == 114
        assert has_decode_kernel('cuda')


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
@pytest.mark.parametrize("key_heads", [1, 2], ids=["one-key-head", "two-key-heads"])
@pytest.mark.parametrize("name", list(MESH_CASES))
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
    "fp32-128-full": ("sm90", jnp.float32, 128, False, False),
    **{f"bias-{generation_name}-{'causal' if causal else 'full'}":
       (generation_name, jnp.bfloat16, 128, causal, True)
       for generation_name in ("sm90", "sm80") for causal in (True, False)},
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


def test_the_jax_nn_form_takes_values_of_the_querys_heads_beside_keys_of_fewer():
    """The reference path's jax.nn form (`scale_logits`) over keys of one head and values of the query's two
    (Z-Image's joint attention's) is, bit for bit, the same call over the keys repeated to the query's heads:
    its query heads group over the keys' head only where the values share it (`_grouped_as_jax_nn`)."""
    streams = jax.random.split(jax.random.key(4), 3)
    query = jax.random.normal(streams[0], (2, 16, 2, 8), jnp.bfloat16)
    key = jax.random.normal(streams[1], (2, 16, 1, 8), jnp.bfloat16)
    value = jax.random.normal(streams[2], (2, 16, 2, 8), jnp.bfloat16)

    def attend(key):
        return scaled_dot_product_attention(query, key, value, implementation="reference", causal=True,
                                            scale_logits=True)

    repeated = jnp.repeat(key, 2, axis=2)
    assert np.asarray(attend(key)).tobytes() == np.asarray(attend(repeated)).tobytes()


@pytest.mark.parametrize("causal", [True, False], ids=["causal", "full"])
@pytest.mark.parametrize(("heads", "kv_heads"), [(4, 4), (4, 2), (8, 1)], ids=["mha", "gqa", "mqa"])
def test_the_reference_scaling_its_logits_after_the_product_is_jax_nns_xla_attention(heads, kv_heads, causal):
    """The reference path with the scale after the product (`scale_logits`) is jax.nn's xla attention
    (`jax.nn.dot_product_attention`) bit for bit over bf16 operands: fp32 logits of their product at the
    dot algorithm jax.nn names for them, its query heads grouped over their key head as jax.nn groups them,
    scaled in fp32, masked and normalized in fp32, which the compile point's recognizer matches
    written-out attention against (row 4783). fp32 operands' products this process sums in float64
    (`precision.accumulated`, the test lane's wide CPU arithmetic), where jax.nn keeps XLA's sums; outside
    it they agree too (et-scalebits3). A CPU's dot refuses fp16's algorithm, jax.nn's attention with it."""
    dtype = jnp.bfloat16
    streams = jax.random.split(jax.random.key(0), 3)
    query = jax.random.normal(streams[0], (1, 16, heads, 32), dtype)
    key, value = (jax.random.normal(stream, (1, 16, kv_heads, 32), dtype) for stream in streams[1:])
    ours = jax.jit(lambda q, k, v: scaled_dot_product_attention(q, k, v, causal=causal, scale_logits=True,
                                                             implementation="reference"))(query, key, value)
    xla = jax.jit(lambda q, k, v: jax.nn.dot_product_attention(q, k, v, is_causal=causal,
                                                             implementation="xla"))(query, key, value)
    assert np.asarray(ours).tobytes() == np.asarray(xla).tobytes()


JAX_NN_FILL = -0.7 * float(jnp.finfo(jnp.float32).max)
"""jax.nn's masked logit (`jax._src.nn.functions._get_large_negative`), its fp32 logits'."""


def _rows_mask(queries: int, keys: int) -> jax.Array:
    """A `[1, 1, queries, keys]` mask whose rows 3 and 7 see no key and every other row a key in three,
    beside its own (rows 1 and 5 their own alone)."""
    rows, columns = np.arange(queries)[:, None], np.arange(keys)[None]
    seen = (columns % 3 == rows % 3) | (columns == rows)
    seen[[1, 5]] = columns[0] == np.asarray([[1], [5]])
    seen[[3, 7]] = False
    return jnp.asarray(seen)[None, None]


def _written_out(query, key, value, mask):
    """Attention as a program writes it out: fp32 logits of the product scaled after it, every masked one
    -inf, a softmax in fp32 rounded to the operands' dtype, its product with the values."""
    heads = query.shape[-2]
    key, value = (jnp.repeat(x, heads // x.shape[-2], axis=-2) for x in (key, value))
    logits = jnp.einsum("bqhd,bkhd->bhqk", query, key, preferred_element_type=jnp.float32)
    logits = jnp.where(mask, logits * query.shape[-1] ** -0.5, -jnp.inf)
    weights = jax.nn.softmax(logits, axis=-1).astype(query.dtype)
    return jnp.einsum("bhqk,bkhd->bqhd", weights, value)


@pytest.mark.parametrize("masked", [False, True], ids=["causal", "masked"])
@pytest.mark.parametrize(("heads", "kv_heads"), [(4, 4), (4, 2)], ids=["mha", "gqa"])
def test_the_reference_filling_as_jax_nn_is_jax_nns_xla_attention(heads, kv_heads, masked):
    """The reference path with jax.nn's masked logit (`mask_fill`) and its scale after the product is
    jax.nn's xla attention bit for bit over bf16 operands, a causal call and one whose mask leaves rows no
    key, which read every value alike in both (row 4783)."""
    streams = jax.random.split(jax.random.key(0), 3)
    query = jax.random.normal(streams[0], (1, 16, heads, 32), jnp.bfloat16)
    key, value = (jax.random.normal(stream, (1, 16, kv_heads, 32), jnp.bfloat16) for stream in streams[1:])
    mask = _rows_mask(16, 16) if masked else None
    ours = jax.jit(lambda q, k, v: scaled_dot_product_attention(
        q, k, v, causal=not masked, mask=mask, scale_logits=True, mask_fill=JAX_NN_FILL,
        implementation="reference"))(query, key, value)
    xla = jax.jit(lambda q, k, v: jax.nn.dot_product_attention(q, k, v, is_causal=not masked, mask=mask,
                                                             implementation="xla"))(query, key, value)
    assert np.asarray(ours).tobytes() == np.asarray(xla).tobytes()


@pytest.mark.parametrize(("heads", "kv_heads"), [(4, 4), (4, 2)], ids=["mha", "gqa"])
def test_the_reference_filling_with_minus_infinity_is_the_written_out_program(heads, kv_heads):
    """The reference path with -inf for a masked logit and its scale after the product is attention written
    out with `where(mask, logits, -inf)` bit for bit over bf16 operands, a row that sees no key NaN in both
    (row 4783)."""
    streams = jax.random.split(jax.random.key(0), 3)
    query = jax.random.normal(streams[0], (1, 16, heads, 32), jnp.bfloat16)
    key, value = (jax.random.normal(stream, (1, 16, kv_heads, 32), jnp.bfloat16) for stream in streams[1:])
    mask = _rows_mask(16, 16)
    ours = jax.jit(lambda q, k, v: scaled_dot_product_attention(
        q, k, v, mask=mask, scale_logits=True, mask_fill=-jnp.inf,
        implementation="reference"))(query, key, value)
    written = jax.jit(_written_out)(query, key, value, mask)
    # Widened, which is exact, so NumPy's comparison takes a NaN for a NaN (bfloat16's it does not).
    np.testing.assert_array_equal(np.asarray(ours, np.float32), np.asarray(written, np.float32))
    assert np.isnan(np.asarray(ours, np.float32))[0, [3, 7]].all()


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


def test_a_row_that_sees_no_key_weighs_each_value_before_summing_them():
    """A causal call on the template over packed documents under jax.nn's finite masked logit, every value
    2^122: its padding rows, 3 and 7, which see no key, weigh each of the call's 100 values before summing
    them, as the portable path's value product weighs them, so they read the portable path's finite mean
    where the values' sum (2^128.6) overflows; no row is infinite (a document's 60 values sum within fp32)."""
    documents = _documents(ROWS, QUERIES)
    query = jnp.zeros((ROWS, QUERIES, HEADS, WIDTH), jnp.bfloat16)
    key = jnp.zeros((ROWS, QUERIES, KV_HEADS, WIDTH), jnp.bfloat16)
    value = jnp.full((ROWS, QUERIES, KV_HEADS, WIDTH), 2.0 ** 122, jnp.bfloat16)

    def attend(implementation: str) -> np.ndarray:
        return np.asarray(jax.jit(lambda query, key, value: scaled_dot_product_attention(
            query, key, value, causal=True, segment_ids=documents, mask_fill=JAX_NN_FILL,
            implementation=implementation))(query, key, value), np.float32)

    ours, theirs = attend("template"), attend("reference")
    assert np.isfinite(ours).all()
    np.testing.assert_array_equal(ours[:, [3, 7]], theirs[:, [3, 7]])


def test_a_template_call_filling_with_minus_infinity_reads_nan_where_a_row_sees_no_key():
    """A causal call on the template over packed documents with -inf for a masked logit: its padding rows,
    3 and 7, which see no key, NaN, as the portable path's, and every value's gradient NaN with them (the
    portable path's NaN weights reach every key); every other row and the query's and key's gradients on
    par with it (check 1)."""
    documents = _documents(ROWS, QUERIES)
    seen = (documents != 0)[:, :, None, None]

    def call(implementation: str):
        def run(query, key, value, _sinks, dout):
            def attend(query, key, value):
                return scaled_dot_product_attention(query, key, value, causal=True, segment_ids=documents,
                                                    mask_fill=-jnp.inf, implementation=implementation)

            out, pull = jax.vjp(attend, query, key, value)
            return (out, *pull(dout))

        return run

    draw = drawing(QUERIES, QUERIES, jnp.bfloat16, sinks=False)
    ours, theirs = (jax.jit(call(implementation))(*draw(0)) for implementation in ("template", "reference"))
    for mine, reference in ((ours[0], theirs[0]), (ours[3], theirs[3])):
        np.testing.assert_array_equal(np.isnan(np.asarray(mine, np.float32)),
                                      np.isnan(np.asarray(reference, np.float32)))
    assert np.isnan(np.asarray(ours[0], np.float32))[:, [3, 7]].all()
    assert np.isnan(np.asarray(ours[3], np.float32)).all()

    def finite(implementation: str):
        def run(*draw):
            out, dq, dk, _ = call(implementation)(*draw)
            return jnp.where(seen, out, 0), dq, dk

        return run

    seen_terms = _filled_terms(documents, None, sinks=False)
    assert_as_exact(jax.jit(finite("template")), jax.jit(finite("reference")), draw, "template filled -inf",
                    seeds=SEEDS, terms=lambda *draw: seen_terms(*draw)[:3])


@pytest.mark.parametrize("implementation", ["reference", "template"])
@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: jnp.dtype(dtype).name)
def test_a_call_scaling_its_logits_after_the_product_is_on_par_with_flaxs_form(dtype, implementation):
    """A causal call whose scale takes the fp32 logits after the product (`scale_logits`, jax.nn's form,
    the reference path's `float32_einsum(query, key) * D ** -0.5`), on the reference path and on the
    template, which scales its fp32 products so natively: its output and its gradients on par with the
    reference path in flax's form, the query scaled before the product (check 1)."""
    def call(implementation: str, *, scale_logits: bool):
        def run(query, key, value, _sinks, dout):
            def attend(query, key, value):
                return scaled_dot_product_attention(query, key, value, causal=True, scale_logits=scale_logits,
                                                    implementation=implementation)

            out, pull = jax.vjp(attend, query, key, value)
            return (out, *pull(dout))

        return run

    causal = _terms({"causal": True})
    assert_as_exact(jax.jit(call(implementation, scale_logits=True)),
                    jax.jit(call("reference", scale_logits=False)),
                    drawing(QUERIES, KEYS, dtype, sinks=False), f"logits scaled after {implementation}",
                    seeds=SEEDS, terms=lambda *draw: causal(*draw)[:4])


@pytest.mark.parametrize("name", ["block-causal-documents-window", "valid-documents-window-places"])
def test_a_dropped_out_call_draws_over_the_keys_its_block_groups_mean(name):
    """Under active dropout a call runs the reference path's one draw (`_dropout_attention`): with block
    groups, or key validity and counted places, documents and a window it draws over the mask its spans
    mean, so it is on par (check 1) with one given that mask (`case_keep`) under the same key, whose float64
    run is the truth: a call that drew over other keys, or dropped others, would sit far from it."""
    case = CASES[name]
    dropped = functools.partial(scaled_dot_product_attention, dropout_rate=0.25,
                                dropout_rng=jax.random.key(3), deterministic=False)
    spanned, mask = keywords(case), jnp.asarray(case_keep(case))[:, None]

    def blocked(query, key, value):
        return dropped(query, key, value, **spanned)

    def masked(query, key, value):
        return dropped(query, key, value, mask=mask)

    draw = drawing(*geometry(case), jnp.float32, sinks=False)
    assert_as_exact(jax.jit(blocked), jax.jit(masked), lambda seed: draw(seed)[:3],
                    f"dropped {name} over its spans' mask", seeds=SEEDS)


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


def test_a_biased_query_of_one_key_has_nonzero_gradient_terms_where_its_gradient_is_zero():
    """attention_terms with a bias every row shares: the first query of a causal call keeps one key, so its
    query gradient is zero in float64, and its terms are not (a D from the rounded output rounds it to their
    size); the bias's own gradient's terms have the bias's shape, summed over the rows it shares."""
    rng = np.random.default_rng(0)
    query, key, value, dout = (rng.standard_normal((3, 16, 2, 8)) for _ in range(4))
    bias = 0.5 * rng.standard_normal((1, 2, 16, 16))
    keep = kept(16, 16, causal=True)
    _, dq_terms, _, _, bias_terms = attention_terms(query, key, value, dout, keep, bias=bias)
    with jax.enable_x64(new_val=True):
        _, pull = jax.vjp(lambda q, k, v, b: scaled_dot_product_attention(
            q, k, v, bias=b, causal=True, implementation="reference"), query, key, value, bias)
        dq = np.asarray(pull(dout)[0])
    assert np.all(dq[:, 0] == 0) and np.all(dq_terms[:, 0] > 0)
    assert bias_terms.shape == bias.shape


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


def test_narrowed_operands_hand_back_their_gradients_unrounded():
    """A call whose key and value arrive wider than the mainloops compute them (`operand_dtypes`, a sharding
    wrapper's, so its partial gradients sum wide and round once) is on par with the reference path (check
    1), its forward and its key's and value's gradients, which it hands back in their own fp32."""
    spans = template.spans(QUERIES, KEYS, ROWS, causal=True)
    draw = drawing(QUERIES, KEYS, jnp.bfloat16, sinks=False)

    def pulled_over(attend, query, key, value, dout):
        out, pull = jax.vjp(lambda k, v: attend(query, k, v), key, value)
        return (out, *pull(dout))

    def wide(query, key, value, dout):
        def attend(query, key, value):
            return attention_route.attend(query, key, value, spans,
                                          operand_dtypes=(jnp.bfloat16, jnp.bfloat16))
        return pulled_over(attend, query, key.astype(jnp.float32), value.astype(jnp.float32), dout)

    def routed(query, key, value, dout):
        def attend(query, key, value):
            return scaled_dot_product_attention(query, key, value, causal=True, implementation="reference")
        return pulled_over(attend, query, key, value, dout)

    def drawn(seed):
        query, key, value, _, dout = draw(seed)
        return query, key, value, dout

    assert all(leaf.dtype == jnp.float32 for leaf in jax.eval_shape(wide, *drawn(0))[1:])
    assert_as_exact(jax.jit(wide), jax.jit(routed), drawn, "wide operands narrowed in the route", seeds=SEEDS)


@pytest.mark.parametrize("narrowed", ["keys", "values"])
def test_a_narrowed_calls_forward_mode_reads_its_operands_as_its_forward_does(narrowed):
    """A call whose keys or values arrive wider than it computes them (`operand_dtypes` bf16), a zero query
    at scale 1 along one column: fp32 keys `1` and `1 + 2^-10` there, which bf16 reads as one key, over
    values `0` and `1`; or keys `0` and `1` over fp32 values `1` and `1 + 2^-10`, which bf16 reads as one
    value. Its forward-mode derivative along that column is 0 (the narrowed values its portable arithmetic
    holds, `_Config.held_narrowed`), where taken unnarrowed it read 2^-12 (batch 25's head reviews)."""
    width = 8
    spans = template.spans(1, 2, 1)
    column = jnp.zeros((width,), jnp.float32).at[0].set(1.0)
    query = jnp.zeros((1, 1, 1, width), jnp.bfloat16)
    near = jnp.stack([column, column * (1.0 + 2.0 ** -10)])[None, :, None, :]
    apart = jnp.stack([column * 0.0, column])[None, :, None, :]
    key, value = (near, jnp.broadcast_to(apart[..., :1], near.shape)) if narrowed == "keys" else (
        apart, jnp.broadcast_to(near[..., :1], near.shape))

    def attend(query):
        return attention_route.attend(query, key, value, spans, scale=1.0,
                                      operand_dtypes=(jnp.bfloat16, jnp.bfloat16))

    _, tangent = jax.jvp(attend, (query,), (column.astype(jnp.bfloat16)[None, None, None, :],))
    np.testing.assert_array_equal(np.asarray(tangent, np.float32), np.zeros((1, 1, 1, width), np.float32))


def test_a_portable_h100_call_never_prepares_native_attention(monkeypatch):
    """A forced portable FP32 primal and pullback must work without forming Mosaic operand parts,
    probing decode, or fitting Triton. A portable oracle on this host needs no native compiler."""
    from dew.nn.kernels.templates import attention_decode, attention_mosaic, attention_triton

    def unselected(*args, **kwargs):
        pytest.fail("prepared an unselected attention mainloop")

    candidates = ((attention_mosaic, ("_forward_call", "_backward_call")), (attention_decode, ("serves",)),
                  (attention_triton, ("unfitted", "backward_unfitted")))
    for module, names in candidates:
        for name in names:
            monkeypatch.setattr(module, name, unselected)
    q = jax.ShapeDtypeStruct((1, 1, 4, 64), jnp.float32)
    k = jax.ShapeDtypeStruct((1, 64, 1, 64), jnp.float32)
    spans = template.spans(1, 64, 1)

    def call(q, k, v):
        return attention_route.attend(q, k, v, spans).sum()

    with (generation.assumed("sm90"), generation.chosen(attention_mainloop="portable"),
          generation.routes() as seen):
        jax.jit(call).trace(q, k, k)
        jax.jit(jax.grad(call, argnums=(0, 1, 2))).trace(q, k, k)
    assert [r.kernel for r in seen if r.choice == "attention_mainloop"] == ["portable"] * 3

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


def test_the_template_reports_the_mainloop_each_pass_runs():
    """A template call reports the mainloop its forward and its backward run (`generation.route`,
    'attention_mainloop'), one route a pass, which the kernel report reads (bible §6); which mainloop runs
    is the accuracy gate's and the measurements' to judge, not this test's."""
    with jax.default_device(jax.devices("cpu")[0]):
        query, key, value, sinks, dout = drawing(QUERIES, KEYS, jnp.float32, sinks=True)(0)
        with generation.routes() as found:
            jax.jit(pulled("template", CASES["causal"])).trace(query, key, value, sinks, dout)
    assert len([route for route in found if route.choice == "attention_mainloop"]) == 2



def test_an_amd_gpu_lowers_dense_attention_without_cuda_mainloops():
    """The gfx target gets actual portable forward and backward products, not a CUDA custom call."""
    from dew.nn.kernels.lowered import custom_calls, operations
    from dew.nn.kernels.selection import KernelRefused
    from dew.telemetry.instrumentation import custom_call_kind

    device = jax.sharding.AbstractDevice("gfx942", None, "gpu", "gfx942")
    mesh = jax.sharding.AbstractMesh((1,), ("x",), abstract_device=device)
    rows = jax.ShapeDtypeStruct((1, 128, 4, 64), jnp.bfloat16)

    def loss(q, k, v):
        return scaled_dot_product_attention(q, k, v, causal=True).astype(jnp.float32).sum()

    step = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2)))
    with jax.sharding.use_abstract_mesh(mesh):
        with generation.routes() as routes:
            lowered = step.trace(rows, rows, rows).lower(lowering_platforms=("rocm",))
        assert [r.kernel for r in routes if r.choice == "attention_mainloop"] == ["portable", "portable"]
        assert "stablehlo.dot_general" in operations(lowered)
        assert not any(custom_call_kind(c.target) in ("mosaic_gpu", "triton") for c in custom_calls(lowered))
        for name in ("mosaic", "triton"):
            with generation.chosen(attention_mainloop=name), pytest.raises(KernelRefused) as refused:
                step.trace(rows, rows, rows)
            assert refused.value.kernel == name



@pytest.mark.parametrize("choice, fallback", [("paged_decode", "gathered"), ("sparse_attention", "xla")])
def test_an_amd_gpu_reads_indexed_keys_without_a_cuda_work_list(choice, fallback):
    """A cache or selection that fits CUDA tiles still needs a gather on a non-CUDA target."""
    from dew.nn.inputs import MixerCall
    from dew.nn.kernels.lowered import operations
    from dew.nn.kernels.selection import KernelRefused
    from dew.nn.kv_cache import KVCache
    from dew.nn.mixer_base import MixerContext
    from dew.nn.mixers.attention import CausalSelfAttention

    if choice == "paged_decode":
        context = MixerContext(emb_features=16, num_heads=2, num_kv_heads=1, head_dim=64, max_seq_len=64,
                               dtype=jnp.bfloat16, kv_cache=KVCache(page_size=16), qk_norm=False)
        layer = CausalSelfAttention(context, nope=True)
        token = jax.ShapeDtypeStruct((1, 1, 16), jnp.bfloat16)
        call = MixerCall(decode=True)
        variables = jax.eval_shape(lambda x: layer.init(jax.random.key(0), x, call), token)
        step = jax.jit(lambda p, x: layer.apply(p, x, call, mutable=["cache"]))
        args = variables, token
    else:
        from test_sparse_attention import selection_arms, selection_draw

        sparse, _ = selection_arms(2, rope=32)
        step = jax.jit(sparse)
        args = selection_draw(2, 2, dtype=jnp.bfloat16, rank=32, rope=32)(0)

    device = jax.sharding.AbstractDevice("gfx942", None, "gpu", "gfx942")
    with jax.sharding.use_abstract_mesh(jax.sharding.AbstractMesh((1,), ("x",), abstract_device=device)):
        with generation.routes() as routes:
            lowered = step.trace(*args).lower(lowering_platforms=("rocm",))
        assert [r.kernel for r in routes if r.choice == choice] == [fallback]
        assert "stablehlo.gather" in operations(lowered)
        with generation.chosen(**{choice: "template"}), pytest.raises(KernelRefused) as refused:
            step.trace(*args)
    # Read the rest on a CUDA target. Reporting the gfx call must not trace a CUDA tile plan.
    with generation.assumed("sm90"), jax.no_tracing():
        assert [reason.code for reason in refused.value.refusals] == ["capability"]
    if choice == "sparse_attention":
        # Conversely, an otherwise CUDA-capable call refused for its dtype does not plan on the CPU that
        # reads its remaining reasons, or acquire the CPU's capability refusal.
        mixed = (args[0].astype(jnp.float32), *args[1:])
        with (generation.assumed("sm80"), generation.chosen(sparse_attention="template"),
              pytest.raises(KernelRefused) as refused):
            step.trace(*mixed)
        with jax.default_device(jax.devices("cpu")[0]), jax.no_tracing():
            reasons = {reason.code for reason in refused.value.refusals}
        assert "dtype" in reasons and not reasons.intersection({"capability", "tiles"})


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


def test_the_route_takes_score_hooks_the_initial_state_and_an_output_hook():
    """`attend` runs a score hook and the initial state, and an output hook on its output, its backward
    differentiating through it: the hooked call on par with the hook of the unhooked one, its output and
    every operand's gradient (check 1)."""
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


@pytest.mark.parametrize("form", attention_route.FORMS)
def test_an_output_hook_reads_the_normalized_output_before_it_narrows(form):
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

    def hook(out, gate):
        return out.at[:, 0].set(gate[:, 0] / (out[:, 0] - 1))

    def hooked(gate):
        return template.Hooks(output=Hook(hook, (Side(gate, template.Kind.OUTPUT),)))

    def ours(query, key, value, gate):
        return attention_route.attend(query, key, value, spans, hooked(gate), accurate=form == "accurate")

    def contract(query, key, value, gate):
        return template.reference(query, key, value, spans, hooked(gate))

    def draw(seed):
        values, signs, powers, cotangent = jax.random.split(jax.random.key(seed), 4)
        zeros = jnp.zeros(shape, jnp.bfloat16)
        value = jax.random.normal(values, shape, jnp.bfloat16).at[0, :, 0, 0].set(1)
        signed = jnp.where(jax.random.bernoulli(signs, 0.5, shape), 1.0, -1.0)
        gate = (signed * 2.0 ** jax.random.randint(powers, shape, -2, 3)).astype(jnp.bfloat16)
        return (zeros, zeros, value.at[0, 3, 0, 0].add(2 ** -7), gate,
                jax.random.normal(cotangent, shape, jnp.bfloat16))

    assert_as_exact(jax.jit(with_gradients(ours)), jax.jit(with_gradients(contract)), draw,
                    f"an output hook past a {form} bfloat16 call", seeds=FEWEST_SEEDS)


@pytest.mark.parametrize("form", attention_route.FORMS)
def test_an_output_hooks_cotangent_past_float16_holds(form):
    """A float16 call's output hook whose cotangent passes float16's largest, which the backward's launches
    take it at: 32 keys of zero logits over values of 1 + 2^-10 in one column under a hook of 1 / (o - 1)
    there, a unit cotangent `-2^20` past it, each key's value gradient `-2^15`, finite as the reference's
    (it read inf, row 15224's second review). Its output and gradients on par with the reference (check 1)."""
    shape, keys = (1, 1, 1, 16), 32
    spans = template.spans(shape[1], keys, shape[0], causal=False)
    hooks = template.Hooks(output=Hook(lambda out: out.at[:, 0].set(1 / (out[:, 0] - 1))))

    def ours(query, key, value):
        return attention_route.attend(query, key, value, spans, hooks, accurate=form == "accurate")

    def contract(query, key, value):
        return template.reference(query, key, value, spans, hooks)

    def draw(seed):
        width = (shape[0], keys, 1, shape[3])
        value = jax.random.normal(jax.random.key(seed), width, jnp.float16).at[0, :, 0, 0].set(1 + 2 ** -10)
        return (jnp.zeros(shape, jnp.float16), jnp.zeros(width, jnp.float16), value,
                jnp.ones(shape, jnp.float16))

    assert_as_exact(jax.jit(with_gradients(ours)), jax.jit(with_gradients(contract)), draw,
                    f"an output hook's cotangent past a {form} float16 call", seeds=FEWEST_SEEDS)


@pytest.mark.parametrize("form", attention_route.FORMS)
def test_an_output_hooks_small_cotangents_hold_beside_large_ones(form):
    """A float16 call's output hook raising one column by 2^32, its cotangent there past float16's largest,
    beside another column's cotangent of 2^-13: the value's gradient in that column `2^-15`, a float16
    subnormal, as the reference's (the whole cotangent taken beneath the large column's power read it 0, row
    15326). Its value gradient past the raised column on par with the reference (check 1)."""
    shape, keys = (1, 1, 1, 16), 4
    spans = template.spans(shape[1], keys, shape[0], causal=False)
    hooks = template.Hooks(output=Hook(lambda out: out.at[:, 0].multiply(2.0 ** 32)))

    def value_gradient(call):
        def gradient(query, key, value, cotangent):
            _, pull = jax.vjp(lambda value: call(query, key, value, spans, hooks), value)
            return pull(cotangent)[0][..., 1:]
        return gradient

    def ours(query, key, value, spans, hooks):
        return attention_route.attend(query, key, value, spans, hooks, accurate=form == "accurate")

    def draw(seed):
        width = (shape[0], keys, 1, shape[3])
        value = jax.random.normal(jax.random.key(seed), width, jnp.float16).at[0, :, 0, 0].set(2 ** -24)
        cotangent = jnp.zeros(shape, jnp.float16).at[0, 0, 0, 0].set(1).at[0, 0, 0, 1].set(2 ** -13)
        return jnp.zeros(shape, jnp.float16), jnp.zeros(width, jnp.float16), value, cotangent

    assert_as_exact(jax.jit(value_gradient(ours)), jax.jit(value_gradient(template.reference)), draw,
                    f"an output hook's small cotangents beside large ones in a {form} float16 call",
                    seeds=FEWEST_SEEDS)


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


def test_a_cpu_call_whose_xla_scores_pass_its_devices_memory_holds_temporaries_linear_in_its_tokens():
    """On a CPU 'auto' routes a call by time, jax.nn's xla attention where its training step's peak, as
    XLA's memory analysis of it states it, fits the device's share of the process's memory
    (`attention_kernels._dense_fits`, `generation.host_memory_share`): a causal fp32 training step of 8 heads
    64 wide, the first of 1024 tokens doubled whose xla attention does not fit, takes the template, its
    compiled temporaries below a byte a score, the template's plain-JAX mainloop's, which grow with the
    tokens, and within the process's memory (rows 4826, 5283)."""
    from dew.nn import attention_kernels
    from dew.nn.attention import attention_case

    heads, width, tokens = 8, 64, 1024
    while attention_kernels._dense_fits(attention_case(
            jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.float32),
            jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.float32), causal=True)):
        tokens *= 2
    shape = jax.ShapeDtypeStruct((1, tokens, heads, width), jnp.float32)

    def loss(query, key, value):
        return jnp.sum(scaled_dot_product_attention(query, key, value, causal=True))

    step = jax.jit(jax.grad(loss, argnums=(0, 1, 2)))
    analysis = step.lower(shape, shape, shape).compile().memory_analysis()
    assert analysis is not None
    assert analysis.temp_size_in_bytes < min(heads * tokens * tokens, generation.host_memory_share())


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


@pytest.mark.parametrize("shape", [(16, 2, 8), (2, 3, 16, 2, 8)], ids=["unbatched", "two-batch-axes"])
def test_a_reference_call_of_any_leading_axes_runs(shape):
    """A reference call over an unbatched `[Q, H, D]` query or one of two leading batch axes: it runs (its
    selector reads a device's launch of `[B, T, N, D]` calls alone, `AttentionCase.launch`), its output its
    query's positions, heads and width."""
    query = jnp.ones(shape, jnp.float32)
    out = scaled_dot_product_attention(query, query, query, causal=True, implementation="reference")
    assert out.shape[-3:] == shape[-3:]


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


@pytest.mark.parametrize(("groups", "limits", "least"), [
    ("0::/outer/inner\n", {"sys/fs/cgroup/memory.max": "max", "sys/fs/cgroup/outer/memory.max": "2147483648",
                           "sys/fs/cgroup/outer/inner/memory.max": "4294967296"}, 2147483648),
    ("4:cpu,cpuacct:/job\n5:memory:/outer/inner\n",
     {"sys/fs/cgroup/memory/memory.limit_in_bytes": "9223372036854771712",
      "sys/fs/cgroup/memory/outer/inner/memory.limit_in_bytes": "1073741824"}, 1073741824),
    ("0::/system.slice/run.service\n", {"sys/fs/cgroup/memory.max": "3221225472"}, 3221225472),
    ("0::/workers/batch \n", {"sys/fs/cgroup/memory.max": "max",
                               "sys/fs/cgroup/workers/batch /memory.max": "1073741824",
                               "sys/fs/cgroup/workers/batch/memory.max": "4294967296"}, 1073741824),
], ids=["v2-limiting-parent", "v1-nested", "v2-container", "v2-name-ending-in-a-space"])
def test_a_process_is_held_to_its_control_groups_least_memory_limit(tmp_path, groups, limits, least):
    """A CPU call's memory share reads the limits on this process's control groups (`/proc/self/cgroup`),
    its own group's and every ancestor's (`_cgroups.memory_limits`): a parent's tighter limit
    under cgroup v2, a nested group's under v1's memory controller, a container's own group, its mount's
    root, where the group its process names is not mounted, and a group whose name ends in a space, read as
    named (the review of toolkit/audit-1800 1ecba10d3)."""
    (tmp_path / "proc/self").mkdir(parents=True)
    (tmp_path / "proc/self/cgroup").write_text(groups)
    for path, limit in limits.items():
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / path).write_text(limit + "\n")
    from dew import _cgroups

    stated = _cgroups.memory_limits(tmp_path / "sys/fs/cgroup", tmp_path / "proc/self/cgroup")
    assert min(limit for _, limit in stated) == least


def test_a_cgroup_limit_unreadable_as_it_is_read_leaves_the_others(tmp_path):
    """A process's group's limit that cannot be read (a group removed or made unreadable as the process
    moves out of it; a file no one may read here) leaves its ancestors' limits read, as the membership file
    unreadable leaves none, where a CPU call's memory share failed outright (the review of
    toolkit/audit-1800 1ecba10d3)."""
    import os

    from dew import _cgroups

    if os.geteuid() == 0:
        pytest.skip("root reads a file no one may read")
    membership = tmp_path / "proc/self/cgroup"
    membership.parent.mkdir(parents=True)
    membership.write_text("0::/outer/inner\n")
    (tmp_path / "sys/fs/cgroup/outer/inner").mkdir(parents=True)
    (tmp_path / "sys/fs/cgroup/outer/memory.max").write_text("2147483648\n")
    hidden = tmp_path / "sys/fs/cgroup/outer/inner/memory.max"
    hidden.write_text("1073741824\n")
    hidden.chmod(0)
    root = tmp_path / "sys/fs/cgroup"
    assert list(_cgroups.memory_limits(root, membership)) == [(root / "outer", 2147483648)]
    membership.chmod(0)
    assert list(_cgroups.memory_limits(root, membership)) == []


@pytest.mark.parametrize("filled", [False, True], ids=["blocks", "filled"])
@pytest.mark.parametrize("differentiated", [False, True], ids=["inference", "training"])
def test_a_call_whose_visibility_spans_express_holds_no_dense_mask(differentiated, filled):
    """A causal call of block groups (Gemma 4's images, a decision row's blocks), which only spans express
    (`AttentionCase.spans_only`), or one whose hidden keys take a logit within its logits' reach
    (`mask_fill`), which the template weighs by a score hook over its spans (`template.Filled`), runs on the
    template where its visibility stays spans, its forward and its training alike: its compiled program's
    temporaries grow with its tokens, not their square, twice the tokens taking under three times the bytes,
    where a dense `[S, S]` mask or the reference path's `B H S S` logits take four times (rows 1495, 1953)."""
    heads, width = 4, 64

    def temporaries(tokens: int) -> int:
        query, key, value = (jnp.ones((1, tokens, h, width), jnp.bfloat16) for h in (heads, 2, 2))
        groups = jnp.repeat(jnp.arange(tokens // 128, dtype=jnp.int32), 128)[None]
        visibility = {"mask_fill": -2.0} if filled else {"block_groups": groups}

        def attended(query, key, value):
            return scaled_dot_product_attention(query, key, value, causal=True, implementation="template",
                                                **visibility)

        step = jax.grad(lambda *operands: attended(*operands).astype(jnp.float32).sum(),
                        argnums=(0, 1, 2)) if differentiated else attended
        analysis = jax.jit(step).lower(query, key, value).compile().memory_analysis()
        assert analysis is not None
        return analysis.temp_size_in_bytes

    assert temporaries(4096) <= 3 * temporaries(2048)


@pytest.mark.parametrize("implementation", ["template", "reference"])
def test_a_call_whose_queries_hold_no_key_runs_attends_to_no_key(implementation):
    """`key_runs` of no run a query (`[B, Q, 0, 2]`, a selection of nothing) is one empty run, no key, on
    every path (`template.spans`): its output and its query's, key's and value's gradients exactly zero."""
    streams = jax.random.split(jax.random.key(0), 4)
    query, key, value, dout = (jax.random.normal(stream, (2, 8, 2, 16), jnp.float32) for stream in streams)
    runs = jnp.zeros((2, 8, 0, 2), jnp.int32)

    def attended(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, causal=True, key_runs=runs,
                                                      implementation=implementation)

    out, pullback = jax.vjp(attended, query, key, value)
    for found in (out, *pullback(dout)):
        np.testing.assert_array_equal(np.asarray(found), np.zeros(found.shape, np.float32))


KEY_COLUMNS_SEEDS = 8
"""Check 1's declared seeds for a value given as its keys' leading columns."""


def test_a_value_given_as_its_keys_leading_columns_is_the_slice_on_every_route():
    """`scaled_dot_product_attention` with its value `KeyColumns(512)` of 576-wide keys (an absorbed latent
    attention's, kernel-templates.md §A row 25) through the template is on par with the reference path over
    the keys' leading 512 columns sliced (check 1), its output and its query's and key's gradients."""
    def drawn(seed):
        streams = jax.random.split(jax.random.key(seed), 3)
        query = jax.random.normal(streams[0], (2, 48, 4, 576), jnp.bfloat16)
        key = jax.random.normal(streams[1], (2, 48, 1, 576), jnp.bfloat16)
        dout = jax.random.normal(streams[2], (2, 48, 4, 512), jnp.bfloat16)
        return query, key, dout

    def given(query, key):
        return attention.scaled_dot_product_attention(query, key, attention.KeyColumns(512), causal=True,
                                                      implementation="template")

    def sliced(query, key):
        return attention.scaled_dot_product_attention(query, key, key[..., :512], causal=True,
                                                      implementation="reference")

    assert_as_exact(jax.jit(with_gradients(given)), jax.jit(with_gradients(sliced)), drawn,
                    "a value of the keys' leading columns", seeds=KEY_COLUMNS_SEEDS)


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


def test_a_value_given_as_its_keys_leading_columns_is_a_static_argument_of_a_jitted_call():
    """`KeyColumns` passed through `jax.jit` stays its width, never a tracer (a static pytree node): the
    jitted call is the eager one, bitwise."""
    streams = jax.random.split(jax.random.key(0), 2)
    query, key = (jax.random.normal(stream, (1, 64, 1, 64), jnp.bfloat16) for stream in streams)

    def attended(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, causal=True)

    found = jax.jit(attended)(query, key, attention.KeyColumns(48))
    np.testing.assert_array_equal(np.asarray(found, np.float32),
                                  np.asarray(attended(query, key, key[..., :48]), np.float32))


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


def test_bare_attention_route_supports_jvp_and_higher_order_with_hooks():
    """Row 2654: bare `attention_route.attend` supports `jax.jvp`, `jax.jvp(jax.grad(...))`, and
    `jax.grad(jax.grad(...))` without `forward_mode_attention()`, including `score_mod` (with both floating
    and integer `score_params`), `sinks`, `dropout`, and `query_mod` prologues."""
    from dew.nn.kernels.templates import attention_route

    b, q_len, k_len, h, d = 2, 16, 16, 4, 16
    pos_i = jnp.arange(q_len, dtype=jnp.int32)[None, None, :]
    spans = template.spans(q_len, k_len, b, causal=True)
    drop = template.Dropout(jnp.array([11, 22], jnp.uint32), jnp.arange(b, dtype=jnp.int32),
                            jnp.arange(h, dtype=jnp.int32), 0.1)

    def score_mod(s, _qp, _kp, b_p, p_i):
        return s + b_p + (p_i > 0).astype(s.dtype) * 0.05

    def q_mod(x, _qp, s_h):
        return x * s_h

    def make_hooks(b_p, s_v, qs):
        return template.Hooks(
            score=Hook(score_mod, (Side(b_p, template.Kind.TILE), Side(pos_i, template.Kind.QUERY))),
            initial=template.sinks(s_v, b, q_len, d),
            drop=drop,
            query=Hook(q_mod, (Side(qs, template.Kind.HEAD),)),
        )

    def route_fn(qi, ki, vi, b_p, s_v, qs):
        return attention_route.attend(qi, ki, vi, spans, make_hooks(b_p, s_v, qs))

    def ref_fn(qi, ki, vi, b_p, s_v, qs):
        return template.reference(qi, ki, vi, spans, make_hooks(b_p, s_v, qs))

    def draw(seed: int):
        rng = np.random.default_rng([26540, seed])
        q = jnp.asarray(rng.standard_normal((b, q_len, h, d)), jnp.float32)
        k = jnp.asarray(rng.standard_normal((b, k_len, h, d)), jnp.float32)
        v = jnp.asarray(rng.standard_normal((b, k_len, h, d)), jnp.float32)
        bias = jnp.asarray(rng.standard_normal((1, h, q_len, k_len)) * 0.25, jnp.float32)
        sinks = jnp.asarray(rng.standard_normal((h,)) * 0.25, jnp.float32)
        q_scale = jnp.asarray(1.0 + rng.standard_normal((h,)) * 0.1, jnp.float32)
        primals = (q, k, v, bias, sinks, q_scale)
        tangents = tuple(jnp.asarray(rng.standard_normal(p.shape) * 0.25, jnp.float32) for p in primals)
        cot = jnp.asarray(rng.standard_normal((b, q_len, h, d)), jnp.float32)
        return (*primals, *tangents, cot)

    def orders_of(fn):
        def eval_all(qi, ki, vi, b_p, s_v, qs, dqi, dki, dvi, db, ds, dqs, cot):
            pr = (qi, ki, vi, b_p, s_v, qs)
            tg = (dqi, dki, dvi, db, ds, dqs)
            out, dout = jax.jvp(fn, pr, tg)
            g, hvp = jax.jvp(
                jax.grad(lambda *args: jnp.sum(fn(*args) * cot), argnums=(0, 1, 2, 3, 4, 5)), pr, tg)
            return out, dout, g, hvp

        return eval_all

    assert_as_exact(jax.jit(orders_of(route_fn)), jax.jit(orders_of(ref_fn)), draw,
                    "bare attention_route jvp and hvp with hooks", seeds=FEWEST_SEEDS)
    q, k, v, bias, sink_v, q_scale, *_, cot = draw(0)
    d2q = jax.grad(lambda qi: jnp.sum(
        jax.grad(lambda qx: jnp.sum(route_fn(qx, k, v, bias, sink_v, q_scale) * cot))(qi) ** 2))(q)
    assert jnp.all(jnp.isfinite(d2q))
    # BF16-stored score parameters reach `score_mod` widened to fp32 in forward, backward, and JVP alike.
    bf_bias = bias.astype(jnp.bfloat16)
    db_bf = draw(1)[3].astype(jnp.bfloat16)
    def dtype_checked_score(s, _qp, _kp, b_p):
        return s + b_p if b_p.dtype == jnp.float32 else s

    def bf_route(b_in):
        hk = template.Hooks(score=Hook(dtype_checked_score, (Side(b_in, template.Kind.TILE),)))
        return attention_route.attend(q, k, v, spans, hk)

    def bf_ref(b_in):
        hk = template.Hooks(score=Hook(dtype_checked_score,
                                       (Side(b_in.astype(jnp.float32), template.Kind.TILE),)))
        return template.reference(q, k, v, spans, hk)

    _, jvp_bf = jax.jvp(bf_route, (bf_bias,), (db_bf,))
    _, ref_jvp_bf = jax.jvp(bf_ref, (bf_bias,), (db_bf,))
    assert jnp.any(jvp_bf != 0) and jnp.all(jnp.isfinite(jvp_bf))
    np.testing.assert_array_equal(np.asarray(jvp_bf), np.asarray(ref_jvp_bf))
    # Explicit non-default precision stays forward-mode differentiable on the template route.
    out_hi, dout_hi = jax.jvp(
        lambda qi, ki, vi: attention.scaled_dot_product_attention(
            qi, ki, vi, implementation="template", precision="highest"),
        (q, k, v), (jnp.ones_like(q), jnp.zeros_like(k), jnp.zeros_like(v)))
    assert jnp.all(jnp.isfinite(out_hi)) and jnp.all(jnp.isfinite(dout_hi))


def test_a_routes_tangent_of_a_mean_past_the_format_is_its_values_mean():
    """A query of zero logits over two fp32 values of 2^127 (their sum past fp32's largest, their mean
    2^127): the routed output is 2^127 and its tangent along the values, ones, is 1, the mean's, where the
    portable rule differentiated the unnormalized sum, inf, to 0 (the head review of 0320fa0a3f9, F1)."""
    spans = template.spans(1, 2, 1)
    query = jnp.zeros((1, 1, 1, 8), jnp.float32)
    key = jnp.zeros((1, 2, 1, 8), jnp.float32)
    value = jnp.full((1, 2, 1, 8), 2.0 ** 127, jnp.float32)
    out, tangent = jax.jvp(lambda v: attention_route.attend(query, key, v, spans, template.Hooks()),
                           (value,), (jnp.ones_like(value),))
    np.testing.assert_array_equal(np.asarray(out), 2.0 ** 127)
    np.testing.assert_array_equal(np.asarray(tangent), 1.0)


def test_a_routes_score_gradient_past_the_format_has_a_finite_tangent():
    """A query of logits `[0, -0.25 k]` over fp32 values `2^127` and `1.5 * 2^127` (a finite mean and a finite
    score gradient, its unnormalized sum past fp32's largest): the query gradient's tangent along the query
    and a moving output cotangent (forward over reverse, the portable rule's) is on par with its float64
    truth, where the overflowing sum left in the differentiated graph gave NaN (the head review's delta
    confirm of d64daf1a049)."""
    spans = template.spans(1, 2, 1)
    query = np.zeros((1, 1, 1, 8), np.float32)
    query[..., 0] = 1.0
    # A cotangent on one column, so no product of it with the values passes the format itself.
    cotangent = np.zeros((1, 1, 1, 8), np.float32)
    cotangent[..., 0] = 1.0

    def tangent_of(attend):
        def tangent(q, k, v, ct):
            def query_gradient(x, c):
                _, pull = jax.vjp(lambda y: attend(y, k, v, spans, template.Hooks()), x)
                return pull(c)[0]

            return jax.jvp(query_gradient, (q, ct), (jnp.full_like(q, 0.5), ct * 0.5))[1]

        return tangent

    def draw(seed: int):
        key = np.zeros((1, 2, 1, 8), np.float32)
        key[0, 1, 0, 0] = -0.25 * (seed + 1)
        value = np.stack([np.ones(8), np.full(8, 1.5)])[None, :, None, :] * 2.0 ** 127
        return query, key, value.astype(np.float32), cotangent

    assert_as_exact(jax.jit(tangent_of(attention_route.attend)), jax.jit(tangent_of(template.reference)),
                    draw, "a route's score gradient's tangent past the format", seeds=FEWEST_SEEDS)
