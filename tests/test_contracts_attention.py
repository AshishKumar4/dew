"""Float-range and nested-derivative contracts of attention seams (harness: `tests/contract_support.py`)."""


import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import ahead_on_the_host
from contract_support import (
    INTERPRETED_REMAT,
    ORDER_SETS,
    REVERSE_ONLY,
    SCALES,
    assert_drawn_contract,
    normal_draw,
)
from flax import linen as nn
from reference_error import (
    FEWEST_SEEDS,
    as_given,
    assert_as_exact,
    assert_rows_near,
    assert_within_roundings,
    dew_path,
    with_gradients,
)

from dew.mesh import DEFAULT_RULES
from dew.nn import attention, attention_masks, attention_quantized, kv_cache
from dew.nn.inspection import QK
from dew.nn.kernels import generation
from dew.nn.mixer_base import MixerContext
from dew.nn.mixers.attention import CausalSelfAttention
from dew.nn.mla import MultiHeadLatentAttention
from dew.nn.paged_entries import shard_specs
from dew.nn.qsa import QSA
from dew.nn.rope import YarnScaling
from dew.nn.sharding import manual_map


def plain_attention(query, key, value):
    logits = jnp.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5
    return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(logits, axis=-1), value)


def attention_inputs(salt: int, shape: tuple):
    def inputs(seed: int, scale: float) -> tuple:
        return (normal_draw([salt, seed], shape, shape, shape, scale=scale),
                normal_draw([salt + 1, seed], shape, shape, shape, scale=scale),
                normal_draw([salt + 2, seed], shape)[0])

    return inputs


_ORDER_LIST = tuple(ORDER_SETS)
_ORDER_QUADS = [_ORDER_LIST[i:i + 4] for i in range(0, len(_ORDER_LIST), 4)]
_SPARSE_ORDERS = tuple(
    order for orders in ORDER_SETS.values() if set(orders) - set(INTERPRETED_REMAT) for order in orders)


@pytest.mark.parametrize(("implementation", "taken_group"),
                         [("tpu", None), *(("rime", group) for group in _ORDER_QUADS)],
                         ids=["tpu", *(f"rime-{'+'.join(group)}" for group in _ORDER_QUADS)])
def test_a_fused_attention_kernel_holds_every_order(implementation, taken_group):
    """Rime's attention and splash attention hold every derivative order."""
    def fused(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, implementation=implementation)

    shape = (1, 128, 2, 64) if implementation == "tpu" else (1, 16, 2, 16)
    taking = None if taken_group is None else tuple(o for name in taken_group for o in ORDER_SETS[name])
    seeds = None if implementation == "tpu" else FEWEST_SEEDS
    assert_drawn_contract(fused, attention_inputs(2657, shape), 1.0,
                          f"{implementation} attention", truth_fn=plain_attention,
                          plain_fn=plain_attention, seeds=seeds, taking=taking)


def _pulled_back(attended):
    """`attended(query, key, value, *ids)`'s output beside its pullback of that output to the query, key and
    value, over the same arguments."""
    def pulled(*arguments):
        out, pull = jax.vjp(lambda q, k, v: attended(q, k, v, *arguments[3:]), *arguments[:3])
        return out, *pull(out)

    return pulled


_EXPLICIT_READS = {"documents every row shares beside each row's bits along data": ("data",),
                   "causal cross documents along data and sequence beside their runs": ("data", "sequence"),
                   "windowed places beside documents along sequence": ("sequence",),
                   "windowed places every row's beside rows along data by their lengths": ("data",)}


@pytest.mark.mesh(devices=4)
@pytest.mark.parametrize("read", list(_EXPLICIT_READS))
def test_an_explicit_calls_documents_are_read_on_each_devices_own_rows_as_off_any_mesh(read):
    """An xla attention call on an Explicit mesh, its ids split as its tokens are or given whole: 64 queries
    of four rows along data, over documents `[1, K]` every row shares beside each row's own packed bits
    `[B, W, Q]` (a window of 8 (r + 1) keys behind each query of row r), which each device reads at its own
    rows, the shared documents laid out to them there (`sharding.row_shards`); 32 queries of one head over 64
    keys of two rows along data and sequence, causal, of cross documents (`segment_ids` beside
    `key_segment_ids`, each query's place among its document's keys read off the ids it lays,
    `attention_masks.spans`) and runs of keys `[B, Q, R, 2]`; a causal window over places `[B, S]` beside
    documents along sequence; and one over places given whole beside rows along data by their key lengths.
    A call's key side, its documents, its places and its keys' order without documents, is read whole over
    the keys at the queries' rows, where its sorts, searches and gathers in document order read along it
    (`attention_masks._sides_laid`, `_runs`). It computes what the call off any mesh does, forward and
    back."""
    from jax.sharding import AxisType, Mesh, NamedSharding, PartitionSpec

    rng = np.random.default_rng(21466)
    axes = _EXPLICIT_READS[read]
    rows, queries, keys, heads = ((2, 32, 64, 1) if read.startswith("causal") else
                                  (4 if axes == ("data",) else 2, 64, 64, 2))
    query = jnp.asarray(rng.normal(size=(rows, queries, heads, 16)), jnp.float32)
    key, value = (jnp.asarray(rng.normal(size=(rows, keys, heads, 16)), jnp.float32) for _ in range(2))
    places = np.arange(keys)
    key_documents = np.where(places < 40, 1, 2)
    laid = PartitionSpec("data" if "data" in axes else None, *(("sequence",) if "sequence" in axes else ()))
    whole = PartitionSpec()
    named = {"causal": True}
    if read.startswith("documents"):
        # Bit b of word w of row r whether query q sees key 32 w + b: its own and the 8 (r + 1) - 1 before.
        behind = places[:, None] - places[None, :]
        seen = np.stack([(behind >= 0) & (behind < 8 * (r + 1)) for r in range(rows)])
        bits = np.sum(seen.reshape(rows, queries, 2, 32).astype(np.uint64) << np.arange(32, dtype=np.uint64),
                      axis=-1)
        ids = {"segment_ids": (key_documents[None], whole),
               "key_runs": (np.swapaxes(bits, 1, 2).astype(np.uint32).view(np.int32), laid)}
        named = {}
    elif read.startswith("causal"):
        query_documents = np.where(np.arange(queries) < 20, 1, 2)
        first = query_documents == 1
        bounds = np.stack([np.where(first, 0, 40), np.where(first, 40, keys)], -1)
        ids = {"segment_ids": (np.broadcast_to(query_documents, (rows, queries)), laid),
               "key_segment_ids": (np.broadcast_to(key_documents, (rows, keys)), laid),
               "key_runs": (np.broadcast_to(bounds[None, :, None], (rows, queries, 1, 2)), laid)}
    elif read.startswith("windowed places beside"):
        # Places two apart, so a window of eight places holds a query's own key and the three before it.
        ids = {"segment_ids": (np.broadcast_to(key_documents, (rows, keys)), laid),
               "query_places": (np.broadcast_to(2 * places, (rows, keys)), laid),
               "key_places": (np.broadcast_to(2 * places, (rows, keys)), laid)}
        named["sliding_window"] = 8
    else:
        # A window of 16 places past each row's last key still holds a key of it.
        ids = {"key_value_seq_lengths": (np.asarray([64, 62, 60, 58]), laid),
               "query_places": (np.broadcast_to(100 + places, (rows, keys)), whole),
               "key_places": (np.broadcast_to(100 + places, (rows, keys)), whole)}
        named["sliding_window"] = 16
    names = tuple(ids)

    def attended(query, key, value, *given):
        given = dict(zip(names, given, strict=True))
        if read.startswith("documents"):
            given["key_runs"] = attention_masks.KeyBits(given["key_runs"])
        if "query_places" in given:
            given["places"] = given.pop("query_places"), given.pop("key_places")
        return attention.scaled_dot_product_attention(query, key, value, **given, **named,
                                                      implementation="xla")

    pulled = _pulled_back(attended)
    arrays = tuple(jnp.asarray(each, jnp.int32) for each, _ in ids.values())
    alone = jax.jit(pulled)(query, key, value, *arrays)
    mesh = Mesh(np.asarray(jax.devices()[:2 ** len(axes)]).reshape((2,) * len(axes)), axes,
                axis_types=(AxisType.Explicit,) * len(axes))
    with jax.set_mesh(mesh):
        held = (*(jax.device_put(each, NamedSharding(mesh, laid)) for each in (query, key, value)),
                *(jax.device_put(each, NamedSharding(mesh, spec))
                  for each, (_, spec) in zip(arrays, ids.values(), strict=True)))
        found = jax.jit(pulled)(*held)
    for got, expected in zip(found, alone, strict=True):
        assert_rows_near(got, expected, read, scaled=2e-6)


def test_the_paged_decode_kernel_holds_every_order(edge: str | None = None, bf16: bool = False):
    """`kv_cache.rime_paged` holds every derivative order, over 16-key pages in fp32 (CPU) and 64-key pages
    in bf16 (a GPU's cell)."""
    page = 64 if bf16 else 16
    with ahead_on_the_host(wherever=True):
        table = jnp.asarray([[2, 0], [0, 3]], jnp.int32)
        lengths = jnp.asarray([page + 5, 2 * page], jnp.int32)
    shapes = ((2, 4, 64), (2, 4, page, 64), (2, 4, page, 64), (4,))

    def inputs(seed: int, scale: float) -> tuple:
        primals = normal_draw([2660, seed], *shapes, scale=scale)
        direction = normal_draw([2661, seed], *shapes, scale=scale)
        (cotangent,) = normal_draw([2662, seed], shapes[0])
        if bf16:
            with ahead_on_the_host(wherever=True):
                primals, direction = ((*(x.astype(jnp.bfloat16) for x in drawn[:3]), drawn[3])
                                      for drawn in (primals, direction))
                cotangent = cotangent.astype(jnp.bfloat16)
        return primals, direction, cotangent

    def paged(query, key, value, sinks):
        def local(q_in, k_in, v_in, lens_in, tab_in, sinks_in):
            return kv_cache.rime_paged(None)(q_in, k_in, v_in, tab_in, lens_in, None, sinks_in)

        laid = shard_specs(query.shape, paged=True, groups=1)
        return manual_map(local, (laid.queries, laid.pools, laid.pools, laid.rows, laid.rows, laid.heads),
                          laid.queries)(query, key, value, lengths, table, sinks)

    def plain(query, key, value, sinks):
        keys, values = (jnp.repeat(jnp.moveaxis(pool[:, table], 0, 3).reshape(2, 2 * page, 2, 64), 2, axis=2)
                        for pool in (key, value))
        logits = jnp.einsum("rhd,rkhd->rhk", query, keys) * 64 ** -0.5
        logits = jnp.where(jnp.arange(keys.shape[1]) < lengths[:, None, None], logits, -jnp.inf)
        sunk = jnp.broadcast_to(sinks[None, :, None], (2, 4, 1))
        weights = jax.nn.softmax(jnp.concatenate([logits, sunk], axis=-1), axis=-1)[..., :-1]
        return jnp.einsum("rhk,rkhd->rhd", weights, values)

    for edge_name in (("normal",) if edge is None else (edge,)):
        assert_drawn_contract(paged, inputs, SCALES[edge_name],
                              f"the paged decode kernel {edge_name} {'bf16' if bf16 else 'fp32'}",
                              truth_fn=plain, plain_fn=plain, seeds=8)


def test_the_sparse_latent_kernel_holds_every_order():
    """`sparse_selection.rime_context` holds every non-interpreted-remat derivative order."""
    from dew.nn import sparse_selection

    shapes = ((1, 3, 2, 32), (1, 3, 2, 32), (1, 3, 32), (1, 3, 32))
    selected = jnp.asarray([[[0, -1], [1, 0], [2, 0]]], jnp.int32)
    scale = 64 ** -0.5

    def inputs(seed, size: float) -> tuple:
        primals, direction = (tuple(x.astype(jnp.bfloat16)
                                    for x in normal_draw([tag, seed], *shapes, scale=size))
                              for tag in (9023, 9024))
        (cotangent,) = normal_draw([9025, seed], (1, 3, 2, 32))
        return primals, direction, cotangent.astype(jnp.bfloat16)

    def sparse(absorbed, query_rot, latent, rot):
        return sparse_selection.rime_context(scale, None, 4)(absorbed, query_rot, latent, rot, selected)

    def plain(absorbed, query_rot, latent, rot):
        at = jnp.maximum(selected, 0)
        keys, rots = (jax.vmap(lambda rows, where: rows[where])(table, at) for table in (latent, rot))
        logits = (jnp.einsum("bqhr,bqkr->bqhk", absorbed, keys)
                  + jnp.einsum("bqhp,bqkp->bqhk", query_rot, rots)) * scale
        logits = jnp.where(selected[:, :, None, :] >= 0, logits, -jnp.inf)
        return jnp.einsum("bqhk,bqkr->bqhr", jax.nn.softmax(logits, axis=-1), keys)

    with generation.assumed("sm80"):
        assert_drawn_contract(sparse, inputs, 1.0, "the sparse latent kernel",
                              truth_fn=plain, plain_fn=plain, seeds=8, taking=_SPARSE_ORDERS)


def test_a_fused_attention_call_in_forward_mode_holds_every_order():
    """`attention.forward_differentiable` holds every derivative order."""
    shape = (1, 16, 2, 16)

    def fwd_diff(query, key, value):
        return attention.forward_differentiable(
            lambda q, k, v: attention.scaled_dot_product_attention(q, k, v, implementation="rime"),
            lambda q, k, v: attention.scaled_dot_product_attention(q, k, v, implementation="reference"),
            query, key, value)

    assert_drawn_contract(fwd_diff, attention_inputs(2654, shape), 1.0,
                          "a fused call in forward mode",
                          truth_fn=plain_attention, plain_fn=plain_attention, seeds=FEWEST_SEEDS)


def test_the_tpu_flash_fallback_holds_its_reverse_orders():
    """Reverse-only `attention_tpu.pallas_flash_attention` (upstream's flash kernel and its backward, which a
    bias sends a TPU call to, here a zero one), interpreted off a TPU forward and backward, holds contract
    reverse orders."""
    shape = (1, 128, 2, 64)
    bias = jnp.zeros((1, 2, 128, 128), jnp.float32)

    def flashed(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, implementation="tpu", bias=bias)

    assert_drawn_contract(flashed, attention_inputs(20942, shape), 1.0, "the tpu flash fallback",
                          truth_fn=plain_attention, plain_fn=plain_attention, seeds=FEWEST_SEEDS,
                          without=REVERSE_ONLY)


def test_a_quantized_attention_holds_every_order():
    """`attention_quantized.attend` (Rime's quantized forward, Qwix's straight-through rule's derivatives, its
    first-order reverse that rule's pullback) holds every order, forward mode among them."""
    shape = (1, 16, 2, 16)
    causal_spans = attention_masks.spans(16, 16, 1, causal=True)

    def plain_causal(query, key, value):
        causal = jnp.tril(jnp.ones((16, 16), bool))
        logits = jnp.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5
        return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(jnp.where(causal, logits, -jnp.inf), axis=-1),
                          value)

    def quantized(query, key, value):
        return attention_quantized.attend(query, key, value, causal_spans)

    assert_drawn_contract(quantized, attention_inputs(4858, shape), 1.0, "quantized attention",
                          truth_fn=plain_causal, plain_fn=plain_causal)


"""Each key validity a call states, by its query heads, key heads, the heads its validity holds (none: the
rows' shared `[B, K]`) and what it is read beside: run bits, runs or neither."""


@pytest.mark.parametrize("exchange", [pytest.param("all-to-all", marks=pytest.mark.mesh(devices=2)),
                                      pytest.param("gather", marks=pytest.mark.mesh(devices=8))])
def test_each_query_heads_key_validity_splits_with_its_queries_through_a_sequence_exchange(exchange):
    """A key validity of each query head's own (`[B, H, K]`) splits with its queries' rows and heads through
    either sequence exchange (`attention_parallel._id_entries`): the call on a sequence mesh is on par with
    it on one device, forward and back. The all-to-all exchanges four query heads over two sequence shards;
    the gather takes six, which tensor times sequence does not divide, its rows and heads split."""
    from dew.nn.attention_parallel import exchanges_heads
    from dew.training import MeshSpec

    axes, heads = ({"sequence": 2}, 4) if exchange == "all-to-all" else (
        {"fsdp": 2, "tensor": 2, "sequence": 2}, 6)
    rows = axes.get("fsdp", 1)
    mesh = MeshSpec(**axes).build(jax.devices()[:int(np.prod(list(axes.values())))])

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 5)
        query = jax.random.normal(keys[0], (rows, 64, heads, 64), jnp.bfloat16)
        key, value = (jax.random.normal(each, (rows, 64, 2, 64), jnp.bfloat16) for each in keys[1:3])
        valid = jax.random.bernoulli(keys[3], 0.5, (rows, heads, 64)).at[..., 0].set(True)
        return query, key, value, valid, jax.random.normal(keys[4], query.shape, jnp.bfloat16)

    def pulled(implementation):
        def run(query, key, value, valid, cotangent):
            return with_gradients(lambda q, k, v: attention.scaled_dot_product_attention(
                q, k, v, causal=True, key_valid=valid, implementation=implementation))(query, key, value,
                                                                                     cotangent)
        return run

    traced = jax.jit(pulled("rime"))

    def on_the_mesh(*arguments):
        # The mesh set around the jitted call, never inside a trace (JAX's `set_mesh` refuses one).
        with jax.set_mesh(mesh):
            return traced(*arguments)

    with jax.set_mesh(mesh):
        query, key, *_ = draw(0)
        assert exchanges_heads(query, key, 2, masked=True) is (exchange == "all-to-all")
    assert_as_exact(as_given(on_the_mesh), jax.jit(pulled("rime")), draw,
                    f"each query head's key validity through the {exchange}", seeds=FEWEST_SEEDS,
                    truth_fn=pulled("reference"))


def _gated_attention(implementation, cos, sin, **options):
    from dew.nn.kernels.hooks import Hook, Kind, Side
    from dew.nn.mixers.attention import _gate_of
    from dew.nn.norms import RowNorm
    from dew.nn.rope import rotation_prologue

    def call(query, key, value, gate, query_weight, key_weight):
        rotate = functools.partial(rotation_prologue, cos, sin, query.shape[1],
                                   norm=RowNorm(1e-6, None, scale_offset=False, scale_after_cast=False))
        return attention.scaled_dot_product_attention(
            query, key, value, implementation=implementation, causal=True,
            query_prologue=rotate(weight=query_weight), key_prologue=rotate(weight=key_weight),
            output_hook=Hook(_gate_of("sigmoid"), (Side(gate, Kind.OUTPUT),)), **options)

    return with_gradients(call)


@pytest.mark.parametrize("dropping", [False, True], ids=["plain", "dropping"])
def test_a_gated_call_normed_and_rotated_takes_its_prologue_and_gate_in_rimes_launch(dropping):
    assert_gated_attention(64, dropping=dropping)


def assert_gated_attention(width: int, *, dropping: bool = False):
    """Check all six gradients, including a separate delta under dropout."""
    from dew.nn.rope import rotary_freqs

    tokens, heads = 64, 4
    cos, sin = rotary_freqs(jnp.arange(tokens), width, 10000.0, dtype=jnp.float32)
    dropped = ({"dropout_rate": 0.25, "dropout_rng": jax.random.key(3), "deterministic": False} if dropping
               else {})
    gated = functools.partial(_gated_attention, cos=cos, sin=sin, **dropped)

    def draw(seed):
        shape = (1, tokens, heads, width)
        keys = jax.random.split(jax.random.key(seed), 7)
        operands = [jax.random.normal(each, shape).astype(jnp.bfloat16) for each in keys[:4]]
        weights = [1.0 + 0.1 * jax.random.normal(each, (width,)) for each in keys[4:6]]
        return (*operands, *weights, jax.random.normal(keys[6], shape).astype(jnp.bfloat16))

    stated = _composites(jax.make_jaxpr(gated("rime"))(*draw(0)))
    by_direction = {each["direction"]: each for each in stated}
    assert {"forward", "delta", "backward"} <= set(by_direction), stated
    forward, backward = by_direction["forward"], by_direction["backward"]
    deltas = sorted((each.get("gate") or "", each.get("dropout") is not None) for each in stated
                    if each["direction"] == "delta")
    assert (forward["gate"], forward["query_norm"], forward["query_rope"]) == ("sigmoid", True, True), forward
    assert deltas == ([("", True), ("sigmoid", False)] if dropping else [("sigmoid", False)]), deltas
    assert (backward["query_rope"], backward["key_rope"]) == (True, True), backward
    assert_as_exact(jax.jit(gated("rime")), jax.jit(gated("reference" if dropping else "xla")), draw,
                    f"gated, normed and rotated rime {width}, {'dropping' if dropping else 'plain'}",
                    seeds=FEWEST_SEEDS)


@pytest.mark.parametrize("widths", [(64, 128), (128, 64)], ids=["wider values", "narrower values"])
def test_one_head_width_at_the_querys_scale_is_the_unpadded_attention(widths):
    """A causal bf16 call of queries and keys of one width and values of another, padded out to one head
    width at the query's own scale (`attention.one_head_width`, cuDNN's adapter) and run by jax.nn's
    attention at that scale, the padded value columns cropped: its output and gradients on par with the
    unpadded call's reference (Check 1), forward and back."""
    query_width, value_width = widths

    def padded(query, key, value):
        q, k, v, scale = attention.one_head_width(query, key, value)
        out = jax.nn.dot_product_attention(q, k, v, scale=scale, is_causal=True, implementation="xla")
        return out[..., :value.shape[-1]]

    def reference(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, causal=True,
                                                      implementation="reference")

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 4)
        q, k = (jax.random.normal(at, (2, 64, 4, query_width), jnp.bfloat16) for at in keys[:2])
        v, cotangent = (jax.random.normal(at, (2, 64, 4, value_width), jnp.bfloat16) for at in keys[2:])
        return q, k, v, cotangent

    assert_as_exact(jax.jit(with_gradients(padded)), jax.jit(with_gradients(reference)), draw,
                    f"one head width of {query_width}-wide queries and {value_width}-wide values",
                    seeds=FEWEST_SEEDS)


def _composites(program, *, include_decode=False) -> list[dict]:
    from dew.nn.programs import equations

    launches = [{"name": each.params["name"], "inputs": [var.aval for var in each.invars],
                 **{key: leaves[0] for key, leaves, _ in each.params["attributes"]}}
                for each in equations(program.jaxpr) if each.primitive.name == "composite"
                and each.params["name"].startswith("rime.attention")]
    if not include_decode:
        assert all(call["name"] == "rime.attention" for call in launches), launches
    return launches


def test_only_visible_keys_contribute_to_each_grouped_query_head():
    """Four query heads share two key heads and two selected columns. They see 1, 2, 1 and 0 keys."""
    from kernel_compile import lowered_for

    from dew.telemetry.instrumentation import declined_launches

    def step(q, k, v, valid, dy):
        bits = jnp.broadcast_to(jnp.array([1 << 5, 1 << 3], jnp.int32)[None, :, None], (1, 2, 64))
        call = functools.partial(attention.scaled_dot_product_attention, implementation="rime",
                                 key_valid=valid, key_runs=attention_masks.KeyBits(bits, reads=2))
        return with_gradients(call)(q, k, v, dy)

    q = jnp.zeros((1, 64, 4, 64), jnp.bfloat16)
    k = jnp.zeros((1, 64, 2, 64), q.dtype).at[:, 35].set(1)
    v = (3 * k).at[:, 5].set(1)
    valid = jnp.zeros((1, 4, 64), bool).at[:, :2, 35].set(True).at[:, 1:3, 5].set(True)
    inputs = q, k, v, valid, jnp.zeros_like(q).at[..., 0].set(1)
    compiled = lowered_for(step, jax.tree.map(jax.ShapeDtypeStruct.like, inputs), "sm103").compile()
    assert not declined_launches(compiled)
    out, dq, dk, dv = jax.jit(step)(*inputs)
    expected_dv = np.zeros(k.shape, np.float32)
    expected_dv[0, 5, :, 0], expected_dv[0, 35, :, 0] = (32, 64), (96, 0)
    np.testing.assert_array_equal(out, np.broadcast_to(np.array([3, 2, 1, 0])[:, None], q.shape))
    np.testing.assert_array_equal(dq, np.broadcast_to(np.array([0, 0.0625, 0, 0])[:, None], q.shape))
    np.testing.assert_array_equal(dk, 0)
    np.testing.assert_array_equal(dv, expected_dv)


@pytest.mark.parametrize(("heads", "kv_heads"), [(2, 2), (32, 8), (48, 1)],
                         ids=["heads", "grouped heads", "one key head"])
def test_a_decode_step_the_decode_selector_gives_rime_runs_rimes_decode_over_its_keys(heads, kv_heads):
    """A one-query step over a dense cache uses only the selected decode launches.
    Compare its output with XLA for equal heads, grouped queries and a single key head."""
    with ahead_on_the_host(wherever=True):
        lengths = jnp.asarray([9, 32], jnp.int32)

    def stepped(implementation):
        def call(query, key, value):
            with generation.assumed("sm90"), generation.chosen(decode=implementation):
                return attention.scaled_dot_product_attention(query, key, value,
                                                              key_value_seq_lengths=lengths)
        return call

    def draw(seed):
        keys = jax.random.split(jax.random.key(seed), 3)
        return tuple(jax.random.normal(each, (2, tokens, width, 64)).astype(jnp.bfloat16)
                     for each, tokens, width in zip(keys, (1, 32, 32), (heads, kv_heads, kv_heads),
                                                    strict=True))

    with generation.routes() as taken:
        direct = jax.make_jaxpr(stepped("rime"))(*draw(0))
        names = {each["name"] for each in _composites(direct, include_decode=True)}
    assert {route.choice for route in taken if route.kernel == "rime"} == {generation.Choice.DECODE}, taken
    assert names and all(name.startswith("rime.attention_decode") for name in names), names
    assert_as_exact(jax.jit(stepped("rime")), jax.jit(stepped("xla")), draw, "rime's decode of a dense step",
                    seeds=FEWEST_SEEDS)

    # A fill weighs each hidden key, which no decode kernel weighs: the step is the attention selector's, and
    # the route it reports is the launch it runs, Rime's attention weighing the fill.
    def filled(query, key, value):
        with generation.assumed("sm90"), generation.chosen(decode="rime", attention="rime"):
            return attention.scaled_dot_product_attention(query, key, value, key_value_seq_lengths=lengths,
                                                          mask_fill=-1e4)

    with generation.routes() as routes:
        program = jax.make_jaxpr(filled)(*draw(0))
    choices = {route.choice for route in routes if route.kernel == "rime"}
    assert choices == {generation.Choice.ATTENTION}, routes
    assert {each["name"] for each in _composites(program, include_decode=True)} == {"rime.attention"}


def test_a_decode_step_naming_rime_runs_rimes_decode_launches():
    """A step's geometry makes it a decode step, whatever kernel its call names: a one-query step over a
    dense cache naming Rime runs Rime's decode launches, as the decode selector gives them, not Rime's
    attention (the Pass-1 audit's decode classification)."""
    with ahead_on_the_host(wherever=True):
        lengths = jnp.asarray([9, 32], jnp.int32)
        keys = jax.random.split(jax.random.key(0), 3)
        query, key, value = (jax.random.normal(each, (2, tokens, width, 64)).astype(jnp.bfloat16)
                             for each, tokens, width in zip(keys, (1, 32, 32), (32, 8, 8), strict=True))

    def call(query, key, value):
        with generation.assumed("sm90"):
            return attention.scaled_dot_product_attention(query, key, value, key_value_seq_lengths=lengths,
                                                          implementation="rime")

    with generation.routes() as routes:
        program = jax.make_jaxpr(call)(query, key, value)
    names = {each["name"] for each in _composites(program, include_decode=True)}
    assert {route.choice for route in routes if route.kernel == "rime"} == {generation.Choice.DECODE}, routes
    assert names and all(name.startswith("rime.attention_decode") for name in names), names


MIXER_TOKENS = 64


def _mixer_ctx(**fields) -> MixerContext:
    return MixerContext(emb_features=128, num_heads=4, num_kv_heads=2, head_dim=32, max_seq_len=MIXER_TOKENS,
                        dtype=jnp.bfloat16, **fields)


MIXER_LAYERS = {
    "qwen3": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, scale_after_cast=True)),
    "gemma": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, scale_offset=True,
                                                    attention_scale=24.0 ** -0.5, rope_theta=1e6)),
    "weightless": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, scale_offset=True),
                                              qk_norm_weight=False),
    "qwen3.5": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, scale_offset=True, output_gate=True,
                                                      partial_rotary_factor=0.25,
                                                      partial_rotary_type="default")),
    # Two of 64 tokens' eight 8-key windows a query, its indexer's heads narrower than the layer's.
    "qsa": lambda: CausalSelfAttention(_mixer_ctx(norm_eps=1e-6, partial_rotary_factor=0.25,
                                                  partial_rotary_type="default"), qsa=QSA(2, 16, 16, 8)),
    "latent": lambda: MultiHeadLatentAttention(
        emb_features=128, num_heads=4, max_seq_len=MIXER_TOKENS, q_lora_rank=48, kv_lora_rank=32,
        qk_nope_head_dim=32, qk_rope_head_dim=16, v_head_dim=32, rope_theta=10000.0, rope_interleave=False,
        rope_scaling=YarnScaling(factor=40.0, original_max_position_embeddings=16, mscale=1.0,
                                 mscale_all_dim=1.0),
        norm_eps=1e-6, attention_bias=False, dtype=jnp.bfloat16),
}
"""Mixers handing their heads' norm and rotation, and Qwen3.5's gate, to their attention's prologues and
output hook: Qwen3's, Gemma's, Qwen3.5's (a quarter of each head rotated), QSA's and MLA's."""


@pytest.mark.parametrize("family", MIXER_LAYERS)
def test_a_prologued_mixer_on_rimes_route_is_on_par_with_its_heads_taken_before_it(family):
    """Compare each mixer and its gradients with the same layer applying its QK hooks before attention."""
    from model_support import attending

    layer = MIXER_LAYERS[family]()
    x = jnp.zeros((2, MIXER_TOKENS, 128), jnp.bfloat16)
    params = nn.unbox(layer.init(jax.random.key(0), x))
    leaves, tree = jax.tree.flatten(params)
    params = tree.unflatten([leaf + 0.1 * jax.random.normal(k, leaf.shape, leaf.dtype)
                             for leaf, k in zip(leaves, jax.random.split(jax.random.key(1), len(leaves)),
                                                strict=True)])
    routes = ("rime", "xla")

    def probed(params, x):
        return layer.apply(params, x, mutable=[QK])[0]

    def on_routes(fn):
        calls = {route: attending(route)(with_gradients(fn)) for route in routes}
        return lambda *args: {route: run(*args) for route, run in calls.items()}

    wide = layer.clone(dtype=jnp.float64) if family == "latent" else layer.clone(
        ctx=dataclasses.replace(layer.ctx, dtype=jnp.float64))
    truth = with_gradients(lambda params, x: wide.apply(params, x, mutable=[QK])[0])
    assert_as_exact(
        on_routes(layer.apply), dew_path(on_routes(probed)),
        lambda seed: (params, *(jax.random.normal(k, (2, MIXER_TOKENS, 128)).astype(jnp.bfloat16)
                                for k in jax.random.split(jax.random.key(seed)))),
        f"a prologued {family} mixer, rime and xla", seeds=8,
        truth_fn=lambda *args: dict.fromkeys(routes, truth(*args)))


def test_a_prologued_mixer_whose_run_names_its_norm_kernel_runs_that_norm_before_rimes_launch():
    """Gemma's prologued mixer on Rime's attention under a run naming XLA's norm
    (`dew.kernels.use(rms_norm="xla")`): Rime's launch rotates the queries alone, its prologue normalizing
    none, the norms each their own call on XLA, where the launch normed the queries whatever the run named;
    naming none, the launch norms them."""
    from model_support import under_kernels

    layer = MIXER_LAYERS["gemma"]()
    x = jnp.zeros((2, MIXER_TOKENS, 128), jnp.bfloat16)
    params = nn.unbox(layer.init(jax.random.key(0), x))

    def launched(**kernels):
        traced = under_kernels(attention="rime", **kernels)(jax.make_jaxpr(layer.apply))(params, x)
        (forward,) = [each for each in _composites(traced) if each["direction"] == "forward"]
        return bool(forward.get("query_norm")), bool(forward.get("query_rope"))

    assert launched(rms_norm="xla") == (False, True)
    assert launched() == (True, True)


def test_a_meanflow_step_differentiates_through_rimes_attention_as_through_the_references():
    """A MeanFlow step (`jax.jvp` inside `value_and_grad`) through Rime's attention, whose tangent its
    composite's decomposition declares, on par with the same step through the reference's attention (check 1,
    against the step replayed in float64 on XLA's)."""
    from float64_replay import float64_replay
    from model_support import attending, under_kernels

    from dew.diffusion import presets
    from dew.inputs import CharTable, Condition, Field, InputSpec
    from dew.nn.backbones import SimpleDiT
    from dew.objectives.base import Step
    from dew.objectives.diffusion.few_step import SMOOTH_TIME_SCALE, MeanFlowObjective

    # Heads 64 wide, as Rime's attention takes them.
    model = SimpleDiT(patch_size=2, emb_features=128, num_layers=1, num_heads=2, mlp_ratio=1,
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

    with generation.routes() as found:
        attending("rime")(jax.eval_shape)(stepped, *draw(0))
    assert ("attention", "rime") in {(route.choice, route.kernel) for route in found}, found
    assert_as_exact(
        attending("rime")(jax.jit(stepped)), attending("reference")(jax.jit(stepped)), draw,
        "a MeanFlow step through rime's attention", seeds=64,
        truth_fn=under_kernels(attention="xla", grouped_matmul="xla")(float64_replay(stepped, compiled=True)))


@pytest.mark.mesh(devices=2)
# Each mesh and each clip once.
@pytest.mark.parametrize("clipped, axes", [(False, {"sequence": 2}), (True, {})],
                         ids=["False-axes1", "True-axes0"])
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


DOCUMENTS = ((1,) * 30 + (2,) * 40 + (3,) * 20 + (0,) * 10, (4,) * 55 + (5,) * 45)
"""Two rows of 100 tokens packing their documents, the first's last ten padding."""

HEADS_EIGHT_WAYS = (("activation_heads", ("tensor", "expert")),)
KEY_HEAD_SPLITS = {
    "six key heads, split over tensor": (6, "tensor", (
        *HEADS_EIGHT_WAYS, ("activation_kv", ("tensor", "expert")), ("activation_kv", "tensor"),
        *DEFAULT_RULES), (), (), 64),
    "eight key heads, split over tensor": (8, "tensor", (
        *HEADS_EIGHT_WAYS, ("activation_kv", "tensor"), *DEFAULT_RULES), (), (), 8),
    "eight key heads, split the other way": (8, ("expert", "tensor"), (
        *HEADS_EIGHT_WAYS, ("activation_kv", ("expert", "tensor")), *DEFAULT_RULES),
        ("all-gather",), (("all-reduce", ("expert", "tensor")),), 8),
}
"""24 query heads split over `(tensor, expert)` beside key heads: six or eight split over `tensor` alone, or
eight split over `(expert, tensor)`, which the query heads do not lead, gathered once before the call's map
and their gradients all-reduced back; each with its logical rules, the moves and reductions it takes, and
check 1's declared seeds."""


def _shares_on_one_device(attend, heads: int, kv_heads: int, shards: int):
    """`attend`'s output and gradients as `shards` devices splitting its query heads compute them, on one
    device: each share of the query heads beside the key heads it reads, the keys' gradients summed."""
    share, group = heads // shards, heads // kv_heads

    def run(query, key, value, sinks, cotangent):
        parts = []
        for shard in range(shards):
            first = shard * share
            read = np.arange(first, first + share) // group
            out, d_query, d_key, d_value, d_sinks = with_gradients(attend)(
                query[:, :, first:first + share], key[:, :, read], value[:, :, read],
                sinks[first:first + share], cotangent[:, :, first:first + share])
            parts.append((read, out, d_query, d_key, d_value, d_sinks))
        d_key, d_value = jnp.zeros(key.shape, key.dtype), jnp.zeros(value.shape, value.dtype)
        for read, _, _, part_key, part_value, _ in parts:
            d_key, d_value = d_key.at[:, :, read].add(part_key), d_value.at[:, :, read].add(part_value)
        return (jnp.concatenate([part[1] for part in parts], axis=2),
                jnp.concatenate([part[2] for part in parts], axis=2), d_key, d_value,
                jnp.concatenate([part[5] for part in parts], axis=0))

    return run


@pytest.mark.mesh(devices=8)
@pytest.mark.parametrize("split", KEY_HEAD_SPLITS)
def test_rimes_attention_runs_per_shard_where_tensor_and_expert_split_its_heads(split):
    """A causal call over packed documents, softcapped and with sinks, on Rime's route over a mesh of
    `(tensor, expert)` splitting its heads (`KEY_HEAD_SPLITS`): each device's share its query heads' own, as
    one device computes it, and the call's output and every gradient on par with the reference path's
    (check 1), its moves and reductions those it states."""
    from jax.sharding import Mesh, PartitionSpec
    from sharded import assert_runs_per_shard

    kv_heads, keys_split, rules, moves, reductions, seeds = KEY_HEAD_SPLITS[split]
    mesh = Mesh(np.asarray(jax.devices()[:8]).reshape(2, 4), ("tensor", "expert"))
    heads, keys = PartitionSpec(None, None, ("tensor", "expert")), PartitionSpec(None, None, keys_split)
    documents = jnp.asarray(DOCUMENTS, jnp.int32)

    def called(implementation):
        def attend(query, key, value, sinks):
            return attention.scaled_dot_product_attention(
                query, key, value, implementation=implementation, sinks=sinks, causal=True,
                segment_ids=documents, softcap=0.5)
        return attend

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 5)
        # bf16 operands: Rime's attention multiplies fp32 ones in TF32, which a run of IEEE fp32 refuses.
        query, cotangent = (jax.random.normal(each, (2, 100, 24, 32)).astype(jnp.bfloat16)
                            for each in streams[::4])
        key, value = (jax.random.normal(each, (2, 100, kv_heads, 32)).astype(jnp.bfloat16)
                      for each in streams[1:3])
        return query, key, value, jax.random.normal(streams[3], (24,)), cotangent

    attend, truth = called("rime"), with_gradients(called("reference"))
    with nn.logical_axis_rules(rules):
        specs = [heads, keys, keys, PartitionSpec(("tensor", "expert")), heads]
        assert_runs_per_shard(with_gradients(attend), draw, specs, mesh, f"rime's attention, {split}",
                              seeds=seeds, truth_fn=truth, moves=moves, reductions=reductions,
                              arm=_shares_on_one_device(attend, 24, kv_heads, 8),
                              also=("the reference path", truth))
