"""`attention_route.attend` (`implementation='template'`): forward/backward Check 1 across call forms,
sharded mesh contracts, GPU lowering & dispatch receipts, output hooks, `stats=True`, remat residuals,
and MeanFlow forward-mode JVP."""

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from attention_oracle import attention_terms, kept, traced_attention_terms
from flax import linen as nn
from generation_support import here
from jax.sharding import Mesh, PartitionSpec
from reference_error import FEWEST_SEEDS, assert_as_exact, assert_within_roundings, equations, with_gradients
from sharded import MOVES, assert_runs_per_shard
from test_attention_template import DTYPES, KEYS, QUERIES, ROWS, SEEDS, SOFTCAP, arguments, geometry

from dew.mesh import DEFAULT_RULES
from dew.nn import attention
from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels import generation
from dew.nn.kernels.templates import attention as template, attention_route
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.numerics import Numerics

HEADS, KV_HEADS, WIDTH = 4, 2, 32
MESH_TENSOR, MESH_HEADS, MESH_SEEDS = 4, 8, 512
WIDE_SEEDS = {6: 64, 8: 8}
WIDE_HEADS, WIDE_SHARDS = 24, 8
SINK_HEADS = (32, 8)
TRUTH_ROWS = 1024
SINK_SITES = {
    "sinks-softcap": {"float32": 16, "bfloat16": 32},
    "cache-call-blocks-starts": {"float32": 64, "bfloat16": 128},
    "cache-call-valid": {"float32": 16, "bfloat16": 32},
}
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
    "cache-call-blocks-starts": {"causal": True, "segment_ids": "cross", "block_groups": True,
                                 "starts": True, "sinks": True},
    "valid-documents-window-places": {"causal": True, "sliding_window": 24, "segment_ids": "own",
                                      "valid": True, "positions": True},
    "cache-call-valid": {"causal": True, "segment_ids": "cross", "valid": True, "sinks": True},
}
MESH_CASES = {
    "own-documents": {"causal": True, "segment_ids": "own", "softcap": SOFTCAP},
    "cross-documents": {"causal": True, "segment_ids": "cross"},
    "lengths-and-starts": {"lengths": True, "starts": True},
    "own-documents-blocks": {"causal": True, "segment_ids": "own", "block_groups": True},
    "own-documents-valid-places": {"causal": True, "sliding_window": 24, "segment_ids": "own",
                                   "valid": True, "positions": True},
}
QUERY_HEADS_EIGHT_WAYS = (("activation_heads", ("tensor", "expert")),)
PARTLY_SPLIT_KEY_HEADS = {
    6: (*QUERY_HEADS_EIGHT_WAYS, ("activation_kv", ("tensor", "expert")),
        ("activation_kv", "tensor"), *DEFAULT_RULES),
    8: (*QUERY_HEADS_EIGHT_WAYS, ("activation_kv", "tensor"), *DEFAULT_RULES),
}
KEY_HEADS_LEADING_THE_OTHER_WAY = (
    *QUERY_HEADS_EIGHT_WAYS, ("activation_kv", ("expert", "tensor")), *DEFAULT_RULES)


def keywords(case: dict) -> dict:
    kw = arguments(case)
    for source, target in (("lengths", "key_value_seq_lengths"), ("starts", "key_value_seq_starts"),
                           ("valid", "key_valid")):
        if source in kw:
            kw[target] = kw.pop(source)
    if case.get("segment_ids") == "cross":
        kw["segment_ids"], kw["key_segment_ids"] = kw["segment_ids"]
    if "positions" in kw:
        kw["places"] = kw.pop("positions")[0]
    if "softcap" in case:
        kw["softcap"] = case["softcap"]
    return kw


def drawing(queries: int, keys: int, dtype, *, sinks: bool, heads: int = HEADS, kv_heads: int = KV_HEADS,
            rows: int = ROWS):
    def draw(seed: int):
        q_k, k_k, v_k, d_k, s_k = jax.random.split(jax.random.key(seed), 5)
        q = jax.random.normal(q_k, (rows, queries, heads, WIDTH), dtype)
        k = jax.random.normal(k_k, (rows, keys, kv_heads, WIDTH), dtype)
        v = jax.random.normal(v_k, (rows, keys, kv_heads, WIDTH), dtype)
        do = jax.random.normal(d_k, (rows, queries, heads, WIDTH), dtype)
        return q, k, v, (jax.random.normal(s_k, (heads,), dtype) if sinks else None), do

    return draw


def template_call(case: dict, implementation: str = "template"):
    def call(q, k, v, sinks):
        return scaled_dot_product_attention(q, k, v, implementation=implementation, sinks=sinks,
                                            **keywords(case))

    return call


def pulled(implementation: str, case: dict):
    return with_gradients(template_call(case, implementation))


def _terms(case: dict):
    queries, keys = geometry(case)

    @jax.jit
    def terms(q, k, v, sinks, dout):
        spans = template.spans(queries, keys, ROWS, **arguments(case))
        found = traced_attention_terms(q, k, v, dout, template.dense(spans)[:, None], sinks=sinks,
                                       softcap=case.get("softcap"))
        return (*found, None) if sinks is None else tuple(found)

    return terms


def shares_on_one_device(routed, heads: int, kv_heads: int, shards: int):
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
        return (jnp.concatenate([p[1] for p in parts], axis=2),
                jnp.concatenate([p[2] for p in parts], axis=2), dk, dv,
                jnp.concatenate([p[5] for p in parts], axis=0))

    return run


def per_shard_contract(case: dict, mesh: Mesh, specs: list, *, heads: int, kv_heads: int, rules, label: str,
                       moves=(), reductions=(), shards: int | None = None, seeds: int = MESH_SEEDS) -> None:
    queries, keys = geometry(case)
    draw = drawing(queries, keys, jnp.float32, sinks=True, heads=heads, kv_heads=kv_heads)
    routed, truth = template_call(case), with_gradients(template_call(case, "reference"))
    arm = None if shards is None else shares_on_one_device(routed, heads, kv_heads, shards)
    with nn.logical_axis_rules(rules):
        assert_runs_per_shard(with_gradients(routed), draw, specs, mesh, label, seeds=seeds,
                              truth_fn=truth, moves=moves, reductions=reductions, arm=arm,
                              also=None if shards is None else ("the reference path", truth))


def _decided(attend, *operands) -> str:
    from dew.nn.kernels.selection import Unlowerable

    deciding: list = []
    try:
        jax.eval_shape(lambda *args: attend(*args, deciding=deciding), *operands)
    except Unlowerable as unlowered:
        return unlowered.kernel
    return next(r.kernel for r in deciding if r.choice is generation.Choice.ATTENTION)


def _launches(fn, *operands) -> set[str]:
    from jax._src.cudnn import fused_attention_stablehlo as cudnn_attention

    from dew.nn import programs

    cudnn_fwd = (cudnn_attention._dot_product_attention_fwd_p,
                 cudnn_attention._dot_product_attention_fwd_p_wrapper)
    found = set()
    for eqn in equations(jax.make_jaxpr(fn)(*operands).jaxpr, prune=programs.opaque):
        if eqn.primitive.name == "ffi_call" and "flash" in str(eqn.params.get("target_name")):
            found.add("flash")
        elif eqn.primitive in cudnn_fwd:
            found.add("cudnn")
        elif programs.opaque(eqn):
            name = str(eqn.params.get("name") or eqn.params.get("name_and_src_info"))
            found.add("template" if name.startswith("attention_") else name)
    return found


def test_qsa_only_ranks_keys_when_a_complete_block_can_be_omitted():
    """A short packed batch takes ordinary attention. A longer call can discard a key block, and a rematted
    layer's backward reads the selection its forward kept (`residuals.SELECTION`): its gradient ranks as
    often as its forward, replaying no indexer. A call whose selection outgrows its layer's input (its keys'
    bits grow as its length squared, `qsa_bits`' `kept`) keeps none, its backward ranking again."""
    from test_mixers import KIND_FIELDS, packed_row, tiny

    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.registry import mixers

    fields, _ = KIND_FIELDS["qsa_attention"]
    model = tiny(mixer=mixers.build("qsa_attention", **fields))
    budget, ratio = fields["indexer_budget"], fields["indexer_compress_ratio"]
    ids = jnp.arange(budget + ratio, dtype=jnp.int32)[None]
    params = jax.eval_shape(model.init, jax.random.key(0), ids[:, :budget])

    def ranked(traced) -> int:
        return sum(eq.primitive is jax.lax.top_k_p for eq in equations(traced.jaxpr))

    def ranks(row, **kwargs):
        return ranked(jax.make_jaxpr(lambda p, x: model.apply(p, x, train=True, **kwargs))(params, row)) > 0

    row, at = packed_row(ids[:, :2], (1, 1))
    assert not ranks(row, coordinates=at)
    assert not ranks(ids[:, :-1])
    with generation.chosen(attention="template"):
        assert ranks(ids)
        rematted = model.with_remat(RematPolicy())

        def loss(p, x):
            return jnp.sum(jnp.asarray(rematted.apply(p, x, train=True), jnp.float32))

        forward = ranked(jax.make_jaxpr(lambda p, x: rematted.apply(p, x, train=True))(params, ids))
        assert forward and ranked(jax.make_jaxpr(jax.grad(loss))(params, ids)) == forward

        # 1056 keys: 33 words a query, 132 bytes, past its 32-wide fp32 input's 128.
        longer = tiny(mixer=mixers.build("qsa_attention", **fields), max_seq_len=1056)
        longer = longer.with_remat(RematPolicy())
        long_ids = (jnp.arange(1056, dtype=jnp.int32) % budget)[None]
        long_params = jax.eval_shape(longer.init, jax.random.key(0), long_ids)

        def long_loss(p, x):
            return jnp.sum(jnp.asarray(longer.apply(p, x, train=True), jnp.float32))

        long_forward = ranked(jax.make_jaxpr(lambda p, x: longer.apply(p, x, train=True))(
            long_params, long_ids))
        long_backward = ranked(jax.make_jaxpr(jax.grad(long_loss))(long_params, long_ids))
        assert long_forward and long_backward > long_forward, (long_forward, long_backward)


def test_qsa_keeps_a_selection_its_layer_input_holds_to_the_byte():
    """A rematted QSA layer whose keys' bits fill its layer input to the byte (1024 keys: 32 words a query,
    128 bytes, its 32-wide fp32 input's 128) keeps its selection (`qsa_bits`' `kept`), its backward ranking
    as often as its forward: the word past its keys `bits_words` appends counts against none of it (with it,
    132 bytes, the layer kept none and ranked again)."""
    from test_mixers import KIND_FIELDS, tiny

    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.registry import mixers

    fields, _ = KIND_FIELDS["qsa_attention"]

    def ranked(traced) -> int:
        return sum(eq.primitive is jax.lax.top_k_p for eq in equations(traced.jaxpr))

    with generation.chosen(attention="template"):
        model = tiny(mixer=mixers.build("qsa_attention", **fields), max_seq_len=1024)
        model = model.with_remat(RematPolicy())
        ids = (jnp.arange(1024, dtype=jnp.int32) % fields["indexer_budget"])[None]
        params = jax.eval_shape(model.init, jax.random.key(0), ids)

        def loss(p, x):
            return jnp.sum(jnp.asarray(model.apply(p, x, train=True), jnp.float32))

        forward = ranked(jax.make_jaxpr(lambda p, x: model.apply(p, x, train=True))(params, ids))
        assert forward and ranked(jax.make_jaxpr(jax.grad(loss))(params, ids)) == forward


def normal_draws(shape: tuple[int, ...], count: int):
    """A draw of `count` fp32 standard-normal arrays of `shape`, each seed its own."""
    def draw(seed):
        normal = np.random.default_rng(seed).standard_normal
        return tuple(jnp.asarray(normal(shape), jnp.float32) for _ in range(count))
    return draw


def _pulled_by(implementation, given, documents, valid):
    """A causal call over `documents` and `valid` keys whose keys `given` (runs or `KeyBits`) bound, on
    `implementation`, and its pullback of a cotangent: its output and its three operands' gradients."""
    def pulled(q, k, v, dout):
        out, pull = jax.vjp(lambda q, k, v: scaled_dot_product_attention(
            q, k, v, causal=True, segment_ids=documents, key_valid=valid, key_runs=given,
            implementation=implementation), q, k, v)
        return out, *pull(dout)
    return jax.jit(pulled)


def test_a_calls_keys_given_as_bits_attend_as_the_runs_they_pack_on_every_route():
    """`key_runs` given packed (`KeyBits`, a selection's) attend as the runs they pack, forward and backward,
    under causality, documents and valid keys: on the template's route (off a GPU its plain-JAX mainloop,
    reading a tile's words of them) as the reference path's runs do (Check 1), and on the reference path's
    mask bit for bit."""
    from dew.nn.attention_masks import KeyBits

    rng = np.random.default_rng(16707)
    rows, tokens = 2, 160
    start = rng.integers(0, tokens, (rows, tokens, 40))
    runs = jnp.asarray(np.stack([start, np.minimum(start + rng.integers(0, 6, start.shape), tokens)],
                                axis=-1).astype(np.int32))
    words = template.key_bits(template.spans(tokens, tokens, rows, runs=runs), words=tokens // 32)
    documents = jnp.asarray(np.repeat(np.arange(1, 5), tokens // 4)[None].repeat(rows, 0), jnp.int32)
    valid = jnp.asarray(rng.random((rows, tokens)) < 0.9)
    draw = normal_draws((rows, tokens, 2, 32), 4)

    assert_as_exact(_pulled_by("template", KeyBits(words), documents, valid),
                    _pulled_by("reference", runs, documents, valid), draw,
                    "packed keys on the template's route", seeds=FEWEST_SEEDS)
    # The reference path's mask of the bits is the runs', so its every result theirs bit for bit.
    packed, unpacked = (_pulled_by("reference", given, documents, valid)(*draw(0))
                        for given in (KeyBits(words), runs))
    for got, want in zip(packed, unpacked, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))


def test_packed_keys_holding_their_documents_still_hide_the_keys_a_call_marks_invalid():
    """Packed keys holding their documents (`KeyBits.documented`, whose walks read no ids) beside a call's
    own `key_valid`: the keys it marks invalid stay hidden, the bits narrowed by them (`clipped_bits`),
    every key of one document selected and the middle one invalid alike; on par with the reference path's
    call of the runs they pack, forward and backward."""
    from dew.nn.attention_masks import KeyBits

    every = KeyBits(jnp.full((1, 1, 3), 0b111, jnp.int32), documented=True)
    middle = template.spans(3, 3, 1, segment_ids=jnp.ones((1, 3), jnp.int32),
                            valid=jnp.asarray([[True, False, True]]), runs=every)
    np.testing.assert_array_equal(np.asarray(template.dense(middle))[0], [[True, False, True]] * 3)

    rng = np.random.default_rng(16871)
    rows, tokens = 2, 96
    start = rng.integers(0, tokens, (rows, tokens, 8))
    runs = jnp.asarray(np.stack([start, np.minimum(start + rng.integers(0, 9, start.shape), tokens)],
                                axis=-1).astype(np.int32))
    words = template.key_bits(template.spans(tokens, tokens, rows, runs=runs), words=tokens // 32)
    documents = jnp.ones((rows, tokens), jnp.int32)
    valid = jnp.asarray(rng.random((rows, tokens)) < 0.8)

    assert_as_exact(_pulled_by("template", KeyBits(words, documented=True), documents, valid),
                    _pulled_by("reference", runs, documents, valid), normal_draws((rows, tokens, 2, 32), 4),
                    "documented packed keys beside key validity", seeds=FEWEST_SEEDS)


def test_a_filled_call_of_packed_keys_on_the_kernel_dispatch_fills_the_keys_its_bits_hide():
    """`attention_kernel` called directly with packed keys (`KeyBits`) and a `mask_fill` fills each key the
    bits hide, as its whole entry's call does (`_filled_bits` at the dispatch every entry takes, the keys the
    mask they mean): on par with the reference path's call of the runs they pack (Check 1); the template,
    whose fill reads intervals and ids alone (`template.Filled`), refuses such a call named onto it rather
    than fill past its bits."""
    from dew.nn.attention_masks import KeyBits
    from dew.nn.kernels.selection import KernelRefused

    rng = np.random.default_rng(16765)
    rows, tokens = 2, 64
    start = rng.integers(0, tokens, (rows, tokens, 4))
    runs = jnp.asarray(np.stack([start, np.minimum(start + rng.integers(0, 9, start.shape), tokens)],
                                axis=-1).astype(np.int32))
    bits = KeyBits(template.key_bits(template.spans(tokens, tokens, rows, runs=runs), words=tokens // 32))

    def filled(implementation, given):
        return jax.jit(lambda q, k, v: attention.attention_kernel(
            q, k, v, causal=True, key_runs=given, mask_fill=1.0, implementation=implementation))

    draw = normal_draws((rows, tokens, 2, 16), 3)

    assert_as_exact(filled("auto", bits), filled("reference", runs), draw,
                    "a filled call of packed keys on the kernel dispatch", seeds=FEWEST_SEEDS)
    with pytest.raises(KernelRefused):
        filled("template", bits)(*draw(0))


@pytest.mark.mesh(devices=4)
def test_packed_keys_bits_split_with_their_rows_over_a_sequence_exchange():
    """`key_runs` given packed (`KeyBits`) to a causal call on a mesh splitting its rows (`data`) and its
    sequence (`sequence`), which takes the all-to-all exchange: each shard reads its own rows' words beside
    its whole sequences (`attention_parallel.check_rows`, the exchange's specs), on par with the call on one
    device (Check 1, measured from the reference path's call of the runs they pack), moving its operands by
    the exchange's all-to-all alone."""
    from dew.nn.attention_masks import KeyBits
    from dew.training import MeshSpec

    rng = np.random.default_rng(16707)
    rows, tokens, heads = 4, 64, 8
    start = rng.integers(0, tokens, (rows, tokens, 6))
    runs = jnp.asarray(np.stack([start, np.minimum(start + rng.integers(0, 9, start.shape), tokens)],
                                axis=-1).astype(np.int32))
    bits = KeyBits(template.key_bits(template.spans(tokens, tokens, rows, runs=runs), words=tokens // 32))

    def attend(q, k, v):
        return scaled_dot_product_attention(q, k, v, causal=True, key_runs=bits, implementation="template")

    def truth(q, k, v):
        return scaled_dot_product_attention(q, k, v, causal=True, key_runs=runs, implementation="reference")

    draw = normal_draws((rows, tokens, heads, 16), 3)

    mesh = MeshSpec(sequence=2).build(jax.devices()[:4])
    assert_runs_per_shard(attend, draw, [PartitionSpec("data", "sequence")] * 3, mesh,
                          "packed keys over a sequence exchange", seeds=FEWEST_SEEDS, truth_fn=truth,
                          moves=("all-to-all",))


@pytest.mark.mesh(devices=4)
def test_packed_keys_bits_stripe_with_their_queries_over_a_sequence_gather():
    """`key_runs` given packed (`KeyBits`) to a causal call whose three heads two sequence shards do not
    divide, which takes the gather: each shard reads its striped queries' words beside every key
    (`attention_parallel._striped_visibility`), on par with the call on one device (Check 1, measured from
    the reference path's call of the runs they pack), and no dense `[B, 1, S, S]` mask stands in for the
    bits, which would drop the call off the template's packed walk (row 16825)."""
    from dew.nn import programs
    from dew.nn.attention_masks import KeyBits
    from dew.training import MeshSpec

    rng = np.random.default_rng(16825)
    rows, tokens, heads = 4, 64, 3
    start = rng.integers(0, tokens, (rows, tokens, 6))
    runs = jnp.asarray(np.stack([start, np.minimum(start + rng.integers(0, 9, start.shape), tokens)],
                                axis=-1).astype(np.int32))
    bits = KeyBits(template.key_bits(template.spans(tokens, tokens, rows, runs=runs), words=tokens // 32))

    def attend(q, k, v):
        return scaled_dot_product_attention(q, k, v, causal=True, key_runs=bits, implementation="template")

    def truth(q, k, v):
        return scaled_dot_product_attention(q, k, v, causal=True, key_runs=runs, implementation="reference")

    draw = normal_draws((rows, tokens, heads, 16), 3)
    mesh = MeshSpec(sequence=2).build(jax.devices()[:4])
    with jax.set_mesh(mesh):
        traced = jax.make_jaxpr(attend)(*draw(0))
    dense = [var.aval for eq in programs.equations(traced.jaxpr) for var in eq.outvars
             if getattr(var.aval, "shape", None) == (rows, 1, tokens, tokens)]
    assert not dense, dense
    assert_runs_per_shard(attend, draw, [PartitionSpec("data", "sequence")] * 3, mesh,
                          "packed keys over a sequence gather", seeds=FEWEST_SEEDS, truth_fn=truth,
                          moves=("all-gather", "all-to-all", "collective-permute"))


@pytest.mark.parametrize("batch", [
    (("causal", jnp.bfloat16), ("key-lengths", jnp.bfloat16),
     ("block-causal-documents-window", jnp.bfloat16), ("valid-documents-window-places", jnp.bfloat16)),
    (("causal", jnp.float32), ("valid-documents-window-places", jnp.float32),
     ("sinks-softcap", jnp.float32)),
    (("sinks-softcap", jnp.bfloat16), ("cache-call-blocks-starts", jnp.bfloat16)),
], ids=["bf16-core", "fp32-core", "bf16-sinks"])
def test_a_named_template_route_is_on_par_with_the_reference_path_forward_and_backward(batch):
    """Public `implementation='template'` forward+backward Check 1 across covering span/sink/cache modes."""
    for name, dtype in batch:
        case = CASES[name]
        queries, keys = geometry(case)
        heads, kv_heads = SINK_HEADS if name in SINK_SITES else (HEADS, KV_HEADS)
        seeds = SINK_SITES[name][jnp.dtype(dtype).name] if name in SINK_SITES else SEEDS
        draw = drawing(queries, keys, dtype, sinks=bool(case.get("sinks")), heads=heads, kv_heads=kv_heads)
        assert_as_exact(jax.jit(pulled("template", case)), jax.jit(pulled("reference", case)), draw,
                        f"template route {name} {jnp.dtype(dtype).name}", seeds=seeds, terms=_terms(case))


def test_side_of_one_dense_bias_and_route_hooks_stats():
    """Row 1550 bf16 side-of-one parity, per-row/shared dense bias, output hooks, and `stats=True` rows."""
    from dew.nn.attention import reference_attention

    # bf16 side-of-one (1 query and 1 key).
    for queries, keys in ((1, 12), (5, 1)):
        def draw_side(seed, qlen=queries, klen=keys):
            rng = np.random.default_rng(seed)
            return tuple(jnp.asarray(rng.standard_normal(s), jnp.bfloat16) for s in (
                (2, qlen, HEADS, WIDTH), (2, klen, KV_HEADS, WIDTH), (2, klen, KV_HEADS, WIDTH)))

        assert_as_exact(
            jax.jit(lambda q, k, v: with_gradients(lambda q_, k_, v_: scaled_dot_product_attention(
                q_, k_, v_, implementation="xla"))(q, k, v, jnp.ones_like(q))),
            jax.jit(lambda q, k, v: with_gradients(reference_attention)(q, k, v, jnp.ones_like(q))),
            draw_side, f"bf16 attention {queries}x{keys}", seeds=16)

    # Dense bias `[B, H, Q, K]` and shared `[1, 1, Q, K]` (rows 2081/2523).
    q_b = 40
    keep_b = kept(q_b, q_b, causal=True)
    for b_rows, b_heads in ((2, HEADS), (1, 1)):
        def draw_bias(seed, r=b_rows, h=b_heads):
            rng = np.random.default_rng(seed)
            q, k, v, do = (jnp.asarray(rng.standard_normal(s), jnp.bfloat16) for s in (
                (2, q_b, HEADS, WIDTH), (2, q_b, KV_HEADS, WIDTH), (2, q_b, KV_HEADS, WIDTH),
                (2, q_b, HEADS, WIDTH)))
            return q, k, v, jnp.asarray(0.5 * rng.standard_normal((r, h, q_b, q_b)), jnp.float32), do

        assert_as_exact(
            jax.jit(with_gradients(lambda q, k, v, b: scaled_dot_product_attention(
                q, k, v, bias=b, causal=True, implementation="template"))),
            jax.jit(with_gradients(lambda q, k, v, b: scaled_dot_product_attention(
                q, k, v, bias=b, causal=True, implementation="reference"))),
            draw_bias, f"dense bias {b_rows}x{b_heads}", seeds=8,
            terms=lambda q, k, v, b, do: tuple(attention_terms(q, k, v, do, keep_b, bias=b)))

    # Score hooks, output hooks, and `stats=True` differentiated with held peak.
    q0, k0, v0, s0, _ = drawing(QUERIES, KEYS, jnp.float32, sinks=True)(0)
    assert s0 is not None
    spans = template.spans(QUERIES, KEYS, ROWS, causal=True)
    hooks = template.Hooks(score=Hook(template.Capped(SOFTCAP)),
                           initial=template.sinks(s0, ROWS, QUERIES, WIDTH))
    assert attention_route.attend(q0, k0, v0, spans, hooks).shape == (ROWS, QUERIES, HEADS, WIDTH)
    def draw4(seed):
        return tuple(x for i, x in enumerate(drawing(QUERIES, KEYS, jnp.float32, sinks=False)(seed))
                     if i != 3)
    assert_as_exact(
        jax.jit(with_gradients(lambda q, k, v: attention_route.attend(
            q, k, v, spans, template.Hooks(output=Hook(jnp.tanh))))),
        jax.jit(with_gradients(lambda q, k, v: jnp.tanh(
            attention_route.attend(q, k, v, spans, template.Hooks())))),
        draw4, "the route's output hook", seeds=FEWEST_SEEDS,
        truth_fn=with_gradients(lambda q, k, v: template.reference(
            q, k, v, spans, template.Hooks(output=Hook(jnp.tanh)))))

    def logged(out, peak, total):
        return out + (jnp.log(total) + peak).swapaxes(1, 2)[..., None]

    def rows_of(q, k, v):
        out, peak, total = template.reference(q, k, v, spans, template.Hooks(), residuals=True,
                                              out_dtype=jnp.float32)
        held = jax.lax.stop_gradient(peak)
        return logged(out, held, total * jnp.exp(peak - held))

    out, peak, total = attention_route.attend(q0, k0, v0, spans, template.Hooks(), stats=True)
    assert (out.dtype, peak.shape, total.shape) == (jnp.float32, (ROWS, HEADS, QUERIES),
                                                    (ROWS, HEADS, QUERIES))
    assert_as_exact(
        jax.jit(with_gradients(lambda q, k, v: logged(*attention_route.attend(
            q, k, v, spans, template.Hooks(), stats=True)))),
        jax.jit(with_gradients(rows_of)), draw4, "the route's softmax rows", seeds=FEWEST_SEEDS)


def test_the_epilogue_takes_a_declared_entrywise_lowered_whole_sided_output_hook_alone():
    """An inference call's epilogue applies a declared sigmoid gate in place of XLA (`epilogue_hook`); the
    same gate undeclared, a declared gate shared over heads, a declared side's exponential Mosaic GPU does not
    lower and a declared hook that is not entrywise stay in XLA past the fp32 output
    (`attention_route._epilogue_takes`)."""
    rows, width = (1, 8, 4), 96
    gate = Side(jnp.zeros((*rows, width), jnp.bfloat16), template.Kind.OUTPUT)
    shared = Side(jnp.zeros((1, 8, 1, width), jnp.bfloat16), template.Kind.OUTPUT)

    def takes(fn, *sides, declared=True):
        fn = attention_route.epilogue_hook(fn) if declared else fn
        return attention_route._epilogue_takes(Hook(fn, sides), rows, width)

    with generation.assumed("sm90"):
        assert takes(lambda o, g: o * jax.nn.sigmoid(g), gate)
        assert takes(lambda o: 1 / (o - 1))
        assert not takes(lambda o, g: o * jax.nn.sigmoid(g), gate, declared=False)
        assert not takes(lambda o, g: o * jax.nn.sigmoid(g), shared)
        assert not takes(lambda o, g: o * jnp.expm1(g), gate)
        # A hook its probe cannot trace declines rather than raises.
        assert not takes(lambda o: (o.reshape(3, -1) * 2).reshape(o.shape))


def test_output_hook_precision_and_cotangent_scaling_contracts():
    """Rows 15224/15326: output hook reads un-narrowed fp32 output and handles fp16 cotangents past max
    or small cotangents beside large ones in both fast and accurate forms."""
    def check(queries, keys, hook, draw, label, *, value_tail=False):
        spans = template.spans(queries, keys, 1)

        def step(attend, *args, **form):
            q, k, v, *side, do = args
            if value_tail:
                _, pull = jax.vjp(lambda x: attend(q, k, x, spans, hook(), **form), v)
                return pull(do)[0][..., 1:]
            return with_gradients(lambda a, b, c, *s: attend(a, b, c, spans, hook(*s), **form))(
                q, k, v, *side, do)

        def ours(*args):
            return {form: step(attention_route.attend, *args, accurate=form == "accurate")
                    for form in attention_route.FORMS}

        def reference(*args):
            return dict.fromkeys(attention_route.FORMS, step(template.reference, *args))

        assert_as_exact(jax.jit(ours), jax.jit(reference), draw, label, seeds=FEWEST_SEEDS)

    def hooked(gate):
        return template.Hooks(output=Hook(
            lambda o, g: o.at[:, 0].set(g[:, 0] / (o[:, 0] - 1)), (Side(gate, template.Kind.OUTPUT),)))

    def bf16(seed):
        values, sign, power, cotangent = jax.random.split(jax.random.key(seed), 4)
        shape = (1, 4, 1, 16)
        zero = jnp.zeros(shape, jnp.bfloat16)
        v = jax.random.normal(values, shape, jnp.bfloat16).at[0, :, 0, 0].set(1).at[0, 3, 0, 0].add(2 ** -7)
        gate = (jnp.where(jax.random.bernoulli(sign, 0.5, shape), 1.0, -1.0)
                * 2.0 ** jax.random.randint(power, shape, -2, 3)).astype(jnp.bfloat16)
        return zero, zero, v, gate, jax.random.normal(cotangent, shape, jnp.bfloat16)

    check(4, 4, hooked, bf16, "output hook reads fp32 mean")
    # A bf16 call's fp32 cotangent past bf16's largest (2^127 through the hook's 1.998): its values' gradient
    # a finite quarter of it.
    top = jnp.zeros((1, 1, 1, 16), jnp.bfloat16)
    check(1, 4, lambda: template.Hooks(output=Hook(lambda o: o * 1.998046875)),
          lambda seed: (top, jnp.zeros((1, 4, 1, 16), jnp.bfloat16), jnp.zeros((1, 4, 1, 16), jnp.bfloat16),
                        top.at[0, 0, 0, seed % 16].set(2.0 ** 127)),
          "output hook bf16 cotangent past max")
    q = jnp.zeros((1, 1, 1, 16), jnp.float16)

    def fp16(seed, keys, first, do):
        k = jnp.zeros((1, keys, 1, 16), jnp.float16)
        v = jax.random.normal(jax.random.key(seed), k.shape, k.dtype).at[0, :, 0, 0].set(first)
        return q, k, v, do

    check(1, 32, lambda: template.Hooks(output=Hook(lambda o: o.at[:, 0].set(1 / (o[:, 0] - 1)))),
          lambda seed: fp16(seed, 32, 1 + 2 ** -10, jnp.ones_like(q)), "output hook fp16 cotangent past max")
    small = q.at[0, 0, 0, 0].set(1).at[0, 0, 0, 1].set(2 ** -13)
    check(1, 4, lambda: template.Hooks(output=Hook(lambda o: o.at[:, 0].multiply(2.0 ** 32))),
          lambda seed: fp16(seed, 4, 2 ** -24, small), "output hook small fp16 cotangent beside large",
          value_tail=True)

@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("kv_heads", [6, 8], ids=["six-key-heads", "eight-key-heads"])
def test_partly_split_key_heads_keep_the_kernel_contract_on_a_tensor_and_expert_mesh(kv_heads):
    """24 query heads split over `(tensor, expert)` with 6 or 8 key heads split over `tensor` alone."""
    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("tensor", "expert"))
    heads, keys = PartitionSpec(None, None, ("tensor", "expert")), PartitionSpec(None, None, "tensor")
    per_shard_contract(
        MESH_CASES["own-documents"], mesh, [heads, keys, keys, PartitionSpec(("tensor", "expert")), heads],
        heads=WIDE_HEADS, kv_heads=kv_heads, rules=PARTLY_SPLIT_KEY_HEADS[kv_heads],
        label=f"template split eight ways, {kv_heads} key heads", shards=WIDE_SHARDS,
        seeds=WIDE_SEEDS[kv_heads])


@pytest.mark.mesh(devices=8)
def test_key_heads_the_query_heads_do_not_lead_are_gathered_on_a_tensor_and_expert_mesh():
    """Key heads split over `(expert, tensor)` gather once before shard_map and all-reduce back."""
    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("tensor", "expert"))
    heads = PartitionSpec(None, None, ("tensor", "expert"))
    keys = PartitionSpec(None, None, ("expert", "tensor"))
    per_shard_contract(
        MESH_CASES["own-documents"], mesh, [heads, keys, keys, PartitionSpec(("tensor", "expert")), heads],
        heads=WIDE_HEADS, kv_heads=8, rules=KEY_HEADS_LEADING_THE_OTHER_WAY, moves=("all-gather",),
        reductions=(("all-reduce", ("expert", "tensor")),), label="template split key heads other way",
        shards=WIDE_SHARDS, seeds=WIDE_SEEDS[8])


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("axes, whole, local", [({"data": 2}, 6, 3), ({"tensor": 2}, 14, 7)],
                         ids=["rows", "heads"])
def test_the_mosaic_mainloop_lowers_on_each_shards_own_rows_and_heads(axes, whole, local):
    """Mosaic mainloop lowers per shard along rows or heads with zero cross-device moves."""
    from jax.sharding import AxisType, NamedSharding

    from dew.nn.kernels.lowered import custom_calls, operations

    devices = jax.make_mesh(tuple(axes.values()), tuple(axes), axis_types=(AxisType.Auto,) * len(axes),
                            devices=jax.devices()[:math.prod(axes.values())])
    mesh = generation.gpu_mesh(devices, "sm90")
    spec = PartitionSpec("data") if "data" in axes else PartitionSpec(None, None, "tensor")
    placed = jax.ShapeDtypeStruct((6, 128, 14, 64), jnp.bfloat16, sharding=NamedSharding(mesh, spec))
    with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
          generation.chosen(attention_mainloop="mosaic")):
        lowered = jax.jit(jax.value_and_grad(
            lambda q, k, v: scaled_dot_product_attention(
                q, k, v, causal=True, implementation="template").astype(jnp.float32).sum(),
            argnums=(0, 1, 2))).trace(placed, placed, placed).lower(lowering_platforms=("cuda",))
    launches = [c for c in custom_calls(lowered) if c.target == "mosaic_gpu_v2"]
    assert launches
    for call in launches:
        arrays = (*call.operands, *call.results)
        assert all(whole not in a for a in arrays) and any(local in a for a in arrays if len(a) >= 3)
    assert not [n for n in operations(lowered) if n.removeprefix("stablehlo.").replace("_", "-") in MOVES]


@pytest.mark.parametrize("generation_name, cases", [
    ("sm90", ((jnp.float32, 64, False, False, False), (jnp.float32, 128, True, False, True),
              (jnp.bfloat16, 128, True, True, True))),
    ("sm80", ((jnp.bfloat16, 128, False, True, True),)),
], ids=["sm90", "sm80"])
def test_a_call_named_onto_the_template_lowers_for_a_gpu(generation_name, cases):
    """Named template calls (fp32 and dense-biased bf16) lower to Pallas GPU kernels in fast & accurate."""
    from kernel_compile import lowered_for

    from dew.nn.kernels.generation import run_precision
    from dew.nn.kernels.lowered import kernel_calls
    from dew.telemetry.instrumentation import PALLAS

    for dtype, width, causal, biased, train in cases:
        shp = jax.ShapeDtypeStruct((1, 512, 2, width), dtype)
        bias = (jax.ShapeDtypeStruct((1, 2, 512, 512), jnp.float32),) if biased else ()

        def attend(q, k, v, *b, c=causal):
            return scaled_dot_product_attention(q, k, v, bias=b[0] if b else None, causal=c,
                                                implementation="template")

        def trained(q, k, v, *rest, fn=attend):
            *b, dout = rest
            out, pull = jax.vjp(fn, q, k, v, *b)
            return out, pull(dout)

        for form in ("fast", "accurate"):
            with run_precision(Numerics(forms=form)):
                ops = (shp, shp, shp, *bias, *((shp,) if train else ()))
                lowered = lowered_for(trained if train else attend, ops, generation_name)
                assert any(c.kind in PALLAS for c in kernel_calls(lowered))


@pytest.mark.usefixtures("without_deterministic_ops")
def test_route_selection_receipts_prologues_key_columns_and_forms():
    """`Numerics.forms`, Mosaic decline attribution, rounded=False backward, key prologue once-per-pass,
    KeyColumns slot reuse (and prologue isolation), cache/B200/RTX PRO 6000 dispatch receipts."""
    from dew.nn.kernels import selection, tuning
    from dew.nn.kernels.lowered import custom_calls
    from dew.nn.kernels.templates import attention_mosaic

    # `Numerics.forms` matches explicit arguments bitwise; invalid form refused.
    spans = template.spans(QUERIES, KEYS, ROWS, causal=True)
    q0, k0, v0, _, do0 = drawing(QUERIES, KEYS, jnp.float32, sinks=False)(0)
    def run(**options):
        step = with_gradients(lambda q, k, v: attention_route.attend(q, k, v, spans, **options))
        return jax.tree.leaves(jax.jit(step)(q0, k0, v0, do0))

    for form, named in (("accurate", {"natural": True, "accurate": True}), ("fast", {})):
        with generation.run_precision(Numerics(forms=form)):
            got = run()
        for mine, theirs in zip(got, run(**named), strict=True):
            np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))
    with pytest.raises(ValueError):
        Numerics(forms="exact")

    # Mosaic decline attributes reason under declared row; Triton refusal is inherent.
    declined = selection.Refusal("registers", "no tile holds the walk's registers")
    drop_ref = selection.Refusal("dropout", "the Triton mainloop drops no probabilities")
    [req] = [r for r in attention_route.MAINLOOP.kernel("mosaic").supports if r.code == "declined"]
    for triton in (None, drop_ref):
        picked = selection.select(attention_route.MAINLOOP, attention_route._Pass(
            on_gpu=True, on_mosaic=True, mosaic=lambda: declined, triton=lambda t=triton: t))
        assert picked.kernel != "mosaic"
        assert (picked.refusal.code, picked.refusal.row) == ("registers", req.row)
    triton_refused = attention_route.MAINLOOP.kernel("triton").refused(attention_route._Pass(
        on_gpu=True, on_mosaic=True, mosaic=lambda: None, triton=lambda: drop_ref))
    assert triton_refused.row == generation.INHERENT

    # Key prologue applies once per selected pinned pass; rounded=False runs unrounded key/value grads.
    q_p = jax.ShapeDtypeStruct((1, 128, 2, 64), jnp.bfloat16)
    k_p = jax.ShapeDtypeStruct((1, 128, 1, 64), jnp.bfloat16)
    sp128 = template.spans(128, 128, 1, causal=True)
    pin = attention_mosaic.Tiles(64, 64, 2, 2, family="wgmma")
    prepared = []

    def key_prologue(tile, _places):
        prepared.append(tuple(r.kernel for r in routes if r.choice == "attention_mainloop"))
        return -tile

    cfg_r = attention_route._Config(scale=None, natural=False, accurate=False, operand_dtypes=None)
    kh = template.Hooks(key=Hook(key_prologue))
    with (generation.assumed("sm90"), generation.chosen(attention_mainloop="mosaic"),
          tuning.pinned({attention_mosaic.MosaicForward: pin}), tuning.seen() as observed,
          generation.routes() as routes):
        jax.make_jaxpr(lambda q, k, v: (lambda o, *s: attention_route.backward(
            q, k, v, sp128, kh, jnp.ones_like(o), residuals=tuple(s)).key)(
                *attention_route._forward(q, k, v, sp128, kh, cfg_r, residuals=True)))(q_p, k_p, k_p)
        fwd_obs, bwd_obs = observed
        assert fwd_obs.config == fwd_obs.op.tuning_config(fwd_obs.op.completed(fwd_obs.arguments, pin))
    assert isinstance(bwd_obs.op, attention_mosaic.MosaicBackward) and prepared == [(), ("mosaic",)]
    prepared.clear()
    with (generation.assumed("sm90"), generation.chosen(attention_mainloop="triton"),
          generation.routes() as routes):
        jax.eval_shape(lambda q, k, v: attention_route.attend(q, k, v, sp128, kh), q_p, k_p, k_p)
    assert len(prepared) == 1

    q64 = jnp.zeros((1, 64, 1, 64), jnp.bfloat16)
    sp64 = template.spans(64, 64, 1)
    r64, a64 = jnp.zeros((1, 1, 64), jnp.float32), jnp.zeros((1, 1, 64, 64), jnp.float32)
    kept64 = (r64, jnp.ones_like(r64), jnp.zeros((1, 1, 64), jnp.int32),
              template.Split(a64, r64, jnp.ones_like(r64), r64))
    with generation.assumed("sm90"):
        assert attention_mosaic.backward_declined(q64, q64, q64, sp64, template.Hooks(), q64,
                                                  residuals=kept64, rounded=False) is None
        grads64 = attention_route.backward(q64, q64, q64, sp64, template.Hooks(), q64,
                                           residuals=kept64, rounded=False, interpret=True)
    assert grads64.key.dtype == jnp.float32 and grads64.value.dtype == jnp.float32

    # KeyColumns(512) shares key operand slot; HEAD-sided key prologue streams original keys (row 15208).
    q576 = jax.ShapeDtypeStruct((1, 256, 4, 576), jnp.bfloat16)
    k576 = jax.ShapeDtypeStruct((1, 256, 2, 576), jnp.bfloat16)
    sc2 = jax.ShapeDtypeStruct((2,), jnp.float32)
    with generation.assumed("sm90"), generation.chosen(attention_mainloop="mosaic"):
        for given, has_pro, expect in ((True, False, True), (False, False, False), (True, True, False)):
            lowered = jax.jit(lambda q, k, sc, g=given, hp=has_pro: scaled_dot_product_attention(
                q, k, attention.KeyColumns(512) if g else k[..., :512], causal=True,
                implementation="template", key_prologue=Hook(
                    lambda t, _p, f: (t.astype(jnp.float32) * f).astype(t.dtype),
                    (Side(sc, template.Kind.HEAD),)) if hp else None)).trace(
                q576, k576, sc2).lower(lowering_platforms=("cuda",))
            keyed = [c.operands[2] == c.operands[1] for c in custom_calls(lowered)
                     if c.target == "mosaic_gpu_v2"]
            assert keyed and all(keyed) is expect and any(keyed) is expect


@pytest.mark.usefixtures("without_deterministic_ops")
def test_dispatch_receipts_for_cache_b200_and_rtx_pro_6000():
    """Cache cells (sm80/sm90/sm120), B200 cuDNN receipts, and RTX PRO 6000 qualified launches."""
    from dew.nn import attention_kernels
    from dew.nn.documents import CrossDocuments
    from dew.nn.kernels import selection

    for gen in ("sm80", "sm90", "sm120"):
        declared = {(1, 4096, 64), (1, 4096, 128), (1, 32768, 64), (1, 32768, 128),
                    (8, 4096, 64), (8, 4096, 128), *([(8, 32768, 64)] if gen == "sm90" else [])}
        with generation.assumed(gen):
            for rows, keys, width, dtype in ((1, 4096, 128, jnp.bfloat16), (8, 32768, 64, jnp.bfloat16),
                                             (1, 2048, 128, jnp.bfloat16), (1, 4096, 128, jnp.float16)):
                q_c = jax.ShapeDtypeStruct((rows, 1, 32, width), dtype)
                k_c = jax.ShapeDtypeStruct((rows, keys, 8, width), dtype)
                n_c = jax.ShapeDtypeStruct((rows,), jnp.int32)
                want = ("cudnn_inference" if dtype == jnp.bfloat16 and (rows, keys, width) in declared
                        else "template")
                assert _decided(lambda q, k, n, **d: scaled_dot_product_attention(
                    q, k, k, key_value_seq_lengths=n, **d), q_c, k_c, n_c) == want
                assert _decided(lambda q, k, **d: scaled_dot_product_attention(q, k, k, **d),
                                jax.ShapeDtypeStruct((rows, 4, 8, width), dtype), k_c) == "template"

    with generation.assumed("sm100"):
        for rows, tokens, h, kv, w, doc, want in (
                (8, 2048, 16, 4, 128, None, "cudnn"), (2, 4096, 16, 4, 256, None, "cudnn"),
                (1, 12288, 16, 4, 256, "own", "cudnn"), (2, 12288, 16, 4, 256, "own", "template"),
                (1, 12288, 16, 4, 256, "cross", "template"), (3, 257, 8, 2, 64, None, "template")):
            q_b = jax.ShapeDtypeStruct((rows, tokens, h, w), jnp.bfloat16)
            k_b = jax.ShapeDtypeStruct((rows, tokens, kv, w), jnp.bfloat16)
            ids = jax.ShapeDtypeStruct((rows, tokens), jnp.int32)
            segs = {None: None, "own": ids, "cross": CrossDocuments(ids, ids)}[doc]
            assert _decided(lambda q, k, s, dc=doc, **d: scaled_dot_product_attention(
                q, k, k, causal=True, segment_ids=s, max_segments=None if dc is None else 12, **d),
                q_b, k_b, segs) == want

    with generation.assumed("sm120"):
        for rows, tokens, width, causal in ((1, 4096, 64, True), (2, 8192, 256, False)):
            q_g = jax.ShapeDtypeStruct((rows, tokens, 32, width), jnp.bfloat16)
            k_g = jax.ShapeDtypeStruct((rows, tokens, 8, width), jnp.bfloat16)
            cell = attention.attention_case(q_g, k_g, causal=causal).cell
            impl = attention_kernels.RECEIPTS[cell].kernel.name
            primal = impl.removesuffix("_inference")
            bwd = "template" if primal != impl else impl

            def fn_p(q, k, v, c=causal):
                return scaled_dot_product_attention(q, k, v, causal=c)

            fn_g = jax.grad(lambda *a, f=fn_p: f(*a).astype(jnp.float32).sum(), argnums=(0, 1, 2))
            for fn, qual in ((fn_p, primal), (fn_g, bwd)):
                if attention_kernels.unlowered(qual) is None:
                    assert _launches(fn, q_g, k_g, k_g) == (set() if qual == "xla" else {qual})
                else:
                    with pytest.raises(selection.Unlowerable) as refused:
                        jax.jit(fn).trace(q_g, k_g, k_g).lower(lowering_platforms=("cuda",))
                    assert refused.value.kernel == qual


def _saved(fn, *args):
    from jax._src.ad_checkpoint import saved_residuals
    from jax.core import ShapedArray

    given = ("from the argument", "from a constant")
    return sorted((a.shape, a.dtype) for a, src in saved_residuals(fn, *args)
                  if isinstance(a, ShapedArray) and not src.startswith(given))


def _check_mosaic_remat_and_output_dims(save_kept):
    import json

    from jax._src.pallas.mpmd import mpmd_map_p

    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.backbones.decoder_block import RematPolicy
    from dew.nn.kernels.templates.outputs import OUTPUT_DIMS
    from dew.nn.residuals import Residual, recomputing

    rows, tokens, heads, width = 2, 128, 2, 64
    sp128 = template.spans(tokens, tokens, rows, causal=True)
    spec = jax.ShapeDtypeStruct((rows, tokens, heads, width), jnp.bfloat16)

    def att(q, k, v):
        return attention_route.attend(q, k, v, sp128)

    def gated(q, k, v):
        return attention_route.attend(q, k, v, sp128, template.Hooks(output=Hook(jnp.tanh)))

    expected = sorted([((rows, tokens, heads, width), jnp.dtype(jnp.bfloat16)),
                       ((rows, heads, tokens), jnp.dtype(jnp.float32)),
                       ((rows, heads, tokens), jnp.dtype(jnp.float32))])
    with generation.assumed("sm90"):
        saving = jax.checkpoint(att, policy=save_kept)
        replaying = jax.checkpoint(att, policy=jax.checkpoint_policies.nothing_saveable)

        def saved_under(recomputed, retained):
            with recomputing(recomputed, retained=retained):
                return _saved(saving, spec, spec, spec)

        # A rung that retains no `ATTENTION_KEPT` saves the compact output too, never its split form's fp32
        # transposed copy (row 16844).
        for rec, retained in ((None, ()), ((Residual.GATED_PRODUCT,), ()),
                              ((Residual.GATED_PRODUCT,), (Residual.Q_PROJ, Residual.ATTENTION_KEPT)),
                              ((Residual.GATED_PRODUCT,), (Residual.Q_PROJ, Residual.GATE_PROJ))):
            assert saved_under(rec, retained) == expected
        hooked_s = _saved(jax.checkpoint(gated, policy=save_kept), spec, spec, spec)
        assert hooked_s == [(s, jnp.dtype(jnp.float32)) for s, _ in expected]

        t_spec = jax.ShapeDtypeStruct((rows, tokens), jnp.int32)
        for rec_names in ((Residual.GATED_PRODUCT,), (Residual.ATTENTION_KEPT,)):
            model = CausalTransformer(
                vocab_size=64, emb_features=heads * width, num_layers=1, num_heads=heads,
                num_kv_heads=heads, head_dim=width, mlp_features=heads * width * 2,
                max_seq_len=tokens, dtype="bfloat16", remat=RematPolicy(recompute=rec_names))
            variables = jax.eval_shape(model.init, jax.random.key(0), t_spec)
            chk = jax.checkpoint(lambda p, ids, m=model: m.apply(p, ids, train=True), policy=save_kept)
            assert _saved(chk, variables, t_spec) == expected

        def bwd_eqns(fn):
            return list(equations(jax.make_jaxpr(
                lambda q, k, v, d: jax.vjp(fn, q, k, v)[1](d))(spec, spec, spec, spec).jaxpr))

        plain = bwd_eqns(att)
        direct, kept_n, rep_n = (sum(e.primitive is mpmd_map_p for e in eqns)
                                 for eqns in (plain, bwd_eqns(saving), bwd_eqns(replaying)))
        assert kept_n == direct < rep_n
        assert not [e for e in plain if e.primitive.name == "gather" or (
            e.primitive.name == "transpose" and e.outvars[0].aval.dtype == jnp.float32
            and tuple(e.outvars[0].aval.shape) == (rows, heads, tokens, width))]
        for fn in (att, gated):
            maps = [e for e in equations(jax.make_jaxpr(
                lambda q, k, v, f=fn: jax.vjp(f, q, k, v)[0])(spec, spec, spec).jaxpr)
                if e.primitive is mpmd_map_p and e.outvars]
            assert maps
            for eqn in maps:
                decl = json.loads((eqn.ctx.xla_metadata or {})[OUTPUT_DIMS])
                assert len(decl) == len(eqn.outvars) and all(x and x[0] == [[0, 0]] for x in decl)


def test_remat_residuals_output_dims_and_dense_peak():
    """`Residual.ATTENTION_KEPT` saving (portable + Mosaic `Kept.OUTPUT` & decoder rungs), `OUTPUT_DIMS`,
    and `_dense_peak` with algebra disabled."""
    from dew.algebra import records
    from dew.nn import attention_kernels
    from dew.nn.residuals import Residual

    sp64 = template.spans(64, 64, 1, causal=True)
    q64, k64, v64, do64 = (jax.random.normal(jax.random.key(s), (1, 64, 2, 32), jnp.float32).astype(
        jnp.bfloat16) for s in range(4))
    save_kept = jax.checkpoint_policies.save_only_these_names(Residual.ATTENTION_KEPT)

    def att64(q, k, v):
        return attention_route.attend(q, k, v, sp64, template.Hooks(output=Hook(jnp.tanh)))

    sav64 = jax.checkpoint(att64, policy=save_kept)
    rep64 = jax.checkpoint(att64, policy=jax.checkpoint_policies.nothing_saveable)
    held64 = {shape for shape, _ in _saved(sav64, q64, k64, v64)}
    assert held64 == {(1, 64, 2, 32), (1, 2, 64, 32), (1, 2, 64)}

    def dots(fn):
        return sum(e.primitive.name == "dot_general"
                   for e in equations(jax.make_jaxpr(jax.vjp(fn, q64, k64, v64)[1])(do64).jaxpr))

    assert dots(sav64) == dots(att64) < dots(rep64)
    for g_s, g_p in zip(jax.vjp(sav64, q64, k64, v64)[1](do64), jax.vjp(att64, q64, k64, v64)[1](do64),
                        strict=True):
        np.testing.assert_array_equal(np.asarray(g_s), np.asarray(g_p))

    _check_mosaic_remat_and_output_dims(save_kept)

    attention_kernels._dense_peak_of.cache_clear()
    q_d = jax.ShapeDtypeStruct((2, 16, 4, 8), jnp.float32)
    k_d = jax.ShapeDtypeStruct((2, 16, 2, 8), jnp.float32)
    with generation.assumed("sm90"), records.recording(records.Recorded()) as recorded:
        peak_val = attention_kernels._dense_peak(attention.attention_case(q_d, k_d, causal=True))
    assert peak_val is not None and peak_val > 0 and not recorded.passes and not recorded.rewritten


def test_recomputed_attention_does_not_hold_output_live_at_mlp_backward_peak():
    """Row 15878: recomputed attention keeps outputs off peak live buffers during MLP backward."""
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
        vocab_size=256, emb_features=2560, num_layers=2, num_heads=16, num_kv_heads=4, head_dim=256,
        mlp_features=9216, max_seq_len=12288, dtype="bfloat16", qk_norm=True, output_gate=True,
        remat=REMAT_POLICIES["minimal_with_delta_proj_scan_and_conv"])
    trainer = Trainer(
        LMObjective(model, 12288), OptimConfig(optimizer=AdamW(), lr=1e-3).build(None),
        key=jax.random.key(0), mesh=MeshSpec().build(compile_only_gpus("sm90", 1, 96 * 2**30)),
        advanced=TrainerAdvanced(layout=Layout(min_shard=2560)), split=2)
    batch = token_rows(256, 2, 12289)
    with ahead_mod._targeted(trainer, batch, what="compile_ahead",
                             platforms=(frozenset({"gpu"}),)) as targeted:
        planned = trainer._compiled_plan(
            targeted.start.abstract, ahead_mod.step_batch(trainer, batch), None,
            placed=targeted.start.placed_variables)
    live = peak_live(planned.executable) or ()
    assert any(Residual.GATE_PROJ in b.names for b in live)
    assert not [b for b in live if b.kind != "parameter"
                and (Residual.ATTENTION_OUTPUT in b.names or Residual.CONTEXT in b.names)]


def test_meanflow_step_differentiates_through_template_attention_jvp():
    """MeanFlow `jax.jvp` inside `value_and_grad` through `implementation='template'` matches XLA."""
    from float64_replay import float64_replay
    from model_support import attending, under_kernels

    from dew.diffusion import presets
    from dew.inputs import CharTable, Condition, Field, InputSpec
    from dew.nn.backbones import SimpleDiT
    from dew.objectives.base import Step
    from dew.objectives.diffusion.few_step import SMOOTH_TIME_SCALE, MeanFlowObjective

    model = SimpleDiT(patch_size=2, emb_features=16, num_layers=1, num_heads=2, mlp_ratio=1,
                      interval=True, dtype="bfloat16", time_scale=SMOOTH_TIME_SCALE)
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
        params = jax.tree.map(
            lambda leaf, k: leaf if leaf.ndim < 2 else jnp.where(
                jnp.any(leaf != 0), leaf,
                (jax.random.normal(k, leaf.shape, leaf.dtype)
                 * (max(1, leaf.size // leaf.shape[-1]) ** -0.5)).astype(leaf.dtype)),
            variables["params"], fill_keys)
        return {**variables, "params": params}, jax.random.randint(
            k_img, (4, 4, 4, 3), 0, 256).astype(jnp.uint8), k_step

    def stepped(variables, pixels, key):
        batch = {"image": pixels, **tokens}
        step = Step(step=jnp.asarray(0), key=jnp.asarray(key), ema=None)
        return jax.value_and_grad(lambda p: task.scalar_loss({**variables, "params": p}, batch, step)[0])(
            variables["params"])

    assert_as_exact(
        attending("template")(jax.jit(stepped)), attending("xla")(jax.jit(stepped)), draw,
        "MeanFlow step on template", seeds=FEWEST_SEEDS,
        truth_fn=under_kernels(attention="xla", grouped_matmul="xla")(float64_replay(stepped, compiled=True)))


@pytest.mark.skipif(here() != "sm90", reason="composes the route's mainloops, on an H100")
@pytest.mark.parametrize("case", ["causal", "packed-documents", "sinks-softcap"])
def an_fp16_call_on_an_h100_is_on_par(case):
    queries, keys = geometry(CASES[case])
    draw = drawing(queries, keys, jnp.float16, sinks=bool(CASES[case].get("sinks")))
    assert_as_exact(jax.jit(pulled("template", CASES[case])), jax.jit(pulled("reference", CASES[case])),
                    draw, f"fp16 Mosaic forward and backward, {case}", seeds=SEEDS,
                    terms=False if CASES[case].get("sinks") else _terms(CASES[case]))


def _causal_truth(length: int):
    def truth(query, key, value, sinks, dout):
        del sinks
        keys = jnp.arange(length)

        def block(first):
            seen = (first + jnp.arange(TRUTH_ROWS))[:, None] >= keys[None, :]
            rq, rdo = (jax.lax.dynamic_slice_in_dim(a, first, TRUTH_ROWS, axis=1) for a in (query, dout))
            out, pull = jax.vjp(lambda q, k, v: scaled_dot_product_attention(
                q, k, v, implementation="reference", mask=seen[None, None]), rq, key, value)
            return (out, *pull(rdo))

        out, dq, dk, dv = jax.lax.map(block, jnp.arange(0, length, TRUTH_ROWS))
        return (jnp.moveaxis(out, 0, 1).reshape(query.shape),
                jnp.moveaxis(dq, 0, 1).reshape(query.shape), dk.sum(0), dv.sum(0), None)

    return truth


def _causal_terms(length: int):
    def terms(query, key, value, sinks, dout):
        del sinks
        blocks = []
        with jax.enable_x64(new_val=True):
            for first in range(0, length, TRUTH_ROWS):
                rows = slice(first, first + TRUTH_ROWS)
                keep = ((np.arange(first, first + TRUTH_ROWS)[:, None]
                         >= np.arange(length)[None, :])[None, None])
                blocks.append(traced_attention_terms(query[:, rows], key, value, dout[:, rows], keep))
            out, dq = (jnp.concatenate([b[i] for b in blocks], axis=1) for i in (0, 1))
            dk, dv = (jnp.sqrt(sum(jnp.square(b[i]) for b in blocks)) for i in (2, 3))
        return out, dq, dk, dv, None

    return terms


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: jnp.dtype(dtype).name)
@pytest.mark.parametrize("length", [4096, 8192])
def a_long_sequence_is_on_par_with_the_reference_path(length, dtype):
    case = {"causal": True}
    draw = drawing(length, length, dtype, sinks=False, heads=2, kv_heads=1, rows=1)
    assert_as_exact(jax.jit(pulled("template", case)), jax.jit(pulled("reference", case)), draw,
                    f"template route causal {length} {jnp.dtype(dtype).name}", seeds=SEEDS,
                    truth_fn=_causal_truth(length), terms=_causal_terms(length))


def test_an_unnamed_cached_calls_documents_read_each_query_its_own_documents_keys_in_order():
    """A multi-token cached call naming no documents continues its row's last (row 17325): over a row whose
    cache holds three documents (slots 0-2, 3-5, 6-9, the call's own keys at 8 and 9, two slots unfilled),
    its documents (`cached_documents`) are ascending ids with its padding last, as a packed sequences'
    kernel reads them (the call's from 2, the earlier ones' all 1), so each of its queries sees its own
    document's keys up to its own slot and none of the earlier documents' (`cross_document_mask`), where its
    earlier documents' keys read as padding ahead of its own."""
    from dew.nn.documents import cross_document_mask
    from dew.nn.mixers.attention import cached_documents

    kept = jnp.asarray([[1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 0, 0]])
    held, slots = jnp.arange(12)[None] < 10, jnp.asarray([[8, 9]])
    seen = cross_document_mask(cached_documents(slots, kept, held), causal=True, sliding_window=None)[:, 0]
    expected = (kept[:, None, :] == 3) & (jnp.arange(12)[None, None, :] <= slots[:, :, None])
    np.testing.assert_array_equal(seen, expected)


@pytest.mark.mesh(devices=2)
@pytest.mark.parametrize("axes", [{}, {"sequence": 2}])
@pytest.mark.parametrize("clipped", [False, True])
def test_a_decoder_trains_one_step_alike_on_a_mesh_of_auto_or_explicit_axes(axes, clipped):
    """A causal decoder's first training step (`Trainer.fit`) on two devices under a mesh whose every axis is
    Explicit (`MeshSpec(explicit=MESH_AXES)`), its rows on the data axis or its tokens split over a sequence
    axis of two, under SGD or SGD clipped by QK-Clip (`scale_by_qk_clip`, which asks the step for its
    attention logits' maxima, `max_attention_logits`): its maxima's probe reads every query's keys whole along
    the sequence, so the step trains the variables the same devices' mesh of Auto axes trains (bit for bit on
    the data axis; within a few fp32 roundings over the sequence axis, whose exchange sums in its own order),
    where the probe's product of queries and keys each typed on the sequence axis placed its scores there
    twice and the step refused to trace."""
    import optax
    from test_causal_transformer import VOCAB, tiny

    from dew.data.dataset import Loader
    from dew.mesh import MESH_AXES
    from dew.objectives.lm import LMObjective
    from dew.optim import scale_by_qk_clip
    from dew.training import MeshSpec, Trainer

    rows = 2 * jax.device_count()
    text = jnp.asarray(np.random.default_rng(0).integers(0, VOCAB, (rows, 9)), jnp.int32)
    optimizer = optax.chain(optax.sgd(0.1), scale_by_qk_clip(1.0)) if clipped else optax.sgd(0.1)

    def trained(mesh: MeshSpec) -> list[np.ndarray]:
        # A clip bounds the logits of queries and keys no norm divides its scale back out of.
        model = tiny(qk_norm=False) if clipped else tiny()
        trainer = Trainer(LMObjective(model, 8), optimizer, key=jax.random.key(0), mesh=mesh)
        state = trainer.fit(Loader(train=lambda partition: iter([{"text": text}] * 2), val=None, records=rows,
                                   batch=rows), steps=1)
        return [np.asarray(leaf) for leaf in jax.tree.leaves(state.variables["params"])]

    explicit, auto = trained(MeshSpec(**axes, explicit=MESH_AXES)), trained(MeshSpec(**axes))
    for each, other in zip(explicit, auto, strict=True):
        if axes:
            assert_within_roundings(each, other, roundings=16, dtype=jnp.float32)
        else:
            np.testing.assert_array_equal(each, other)


@pytest.mark.mesh(devices=2)
def test_a_block_diffusion_step_clipped_by_qk_clip_trains_alike_on_an_explicit_sequence_mesh():
    """A block-diffusion objective's first training step (`BlockDiffusionObjective`: its encoder reading its
    prompt and canvases under a pairwise mask, `DiffusionGemma.encode`'s `attention_pairwise_mask`), clipped
    by QK-Clip (`scale_by_qk_clip`, its maxima probed under that mask, `max_attention_logits`), on two
    devices whose sequence axis of two is Explicit: the variables it trains those the same devices' Auto mesh
    trains within fp32 roundings, the mask hiding the canvases ahead from the probe as from the attention,
    where the probe's logits on the queries' shards met the mask on the keys' and the step refused to
    trace."""
    import optax

    from dew.data.dataset import Loader
    from dew.mesh import MESH_AXES
    from dew.nn.backbones.causal_transformer import CausalTransformer
    from dew.nn.diffusion_gemma import DiffusionGemma
    from dew.objectives.diffusion.block import BlockDiffusionObjective
    from dew.optim import scale_by_qk_clip
    from dew.training import MeshSpec, Trainer

    canvas, prompt, canvases = 4, 8, 2
    rows = 2 * jax.device_count()
    # A row's prompt and its canvases, as the objective reads a text field.
    text = jnp.asarray(np.random.default_rng(17460).integers(0, 256, (rows, prompt + canvases * canvas)),
                       jnp.int32)
    optimizer = optax.chain(optax.sgd(0.1), scale_by_qk_clip(1.0))

    def trained(mesh: MeshSpec) -> list[np.ndarray]:
        # A clip bounds the logits of queries and keys no norm divides its scale back out of.
        text_model = CausalTransformer(vocab_size=260, emb_features=16, num_layers=1, num_heads=2,
                                       mlp_features=32, max_seq_len=32, layer_scalar="frozen", qk_norm=False)
        objective = BlockDiffusionObjective(DiffusionGemma(text=text_model, canvas_length=canvas),
                                            prompt_length=prompt, num_canvases=canvases, canvas_size=canvas)
        trainer = Trainer(objective, optimizer, key=jax.random.key(0), mesh=mesh)
        state = trainer.fit(Loader(train=lambda partition: iter([{"text": text}] * 2), val=None, records=rows,
                                   batch=rows), steps=1)
        return [np.asarray(leaf) for leaf in jax.tree.leaves(state.variables["params"])]

    explicit, auto = trained(MeshSpec(sequence=2, explicit=MESH_AXES)), trained(MeshSpec(sequence=2))
    for each, other in zip(explicit, auto, strict=True):
        assert_within_roundings(each, other, roundings=16, dtype=jnp.float32)
