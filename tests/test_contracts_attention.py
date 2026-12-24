"""Float-range and nested-derivative contracts of attention seams (harness: `tests/contract_support.py`)."""


import jax
import jax.numpy as jnp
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
from reference_error import FEWEST_SEEDS

from dew.nn import attention, attention_masks, attention_quantized, kv_cache
from dew.nn.kernels import generation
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

        specs, out = kv_cache.decode_specs(query.shape, paged=True, sinks=True)
        return manual_map(local, specs, out)(query, key, value, lengths, table, sinks)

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


def test_a_quantized_attention_holds_its_reverse_orders():
    """Reverse-only `attention_quantized.attend` (Rime's quantized forward, Qwix's straight-through
    backward) holds contract reverse orders."""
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
                          truth_fn=plain_causal, plain_fn=plain_causal, without=REVERSE_ONLY)




@pytest.mark.parametrize("dropping", [False, True], ids=["plain", "dropping"])
def test_a_gated_call_normed_and_rotated_takes_its_prologue_and_gate_in_rimes_launch(dropping):
    """A model's gated attention, its queries and keys RMS-normed then rotated (`rotation_prologue`, the
    mixer's `_gated_hook`), on Rime's launch: one `rime.attention` forward stating its gate and its queries'
    norm and rotation, a delta stating the gate (a dropping call's taken apart from its dropping `D`'s, which
    states no gate), and a backward rotating the queries' and keys' gradients back; its output and the
    gradients of the queries, keys, values, gate and both norms' weights on par with XLA's path (check 1), a
    dropping call's with the reference path's, which draws its keys as Rime's launch does."""
    from reference_error import assert_as_exact, with_gradients

    from dew.nn.kernels.templates.hooks import Hook, Kind, Side
    from dew.nn.mixers.attention import _gate_of
    from dew.nn.norms import RowNorm
    from dew.nn.programs import equations
    from dew.nn.rope import rotary_freqs, rotation_prologue

    tokens, heads, width = 64, 4, 64
    cos, sin = rotary_freqs(jnp.arange(tokens), width, 10000.0, dtype=jnp.float32)
    dropped = ({"dropout_rate": 0.25, "dropout_rng": jax.random.key(3), "deterministic": False} if dropping
               else {})
    norm = RowNorm(1e-6, None, scale_offset=False, scale_after_cast=False)

    def gated(implementation):
        def call(query, key, value, gate, query_weight, key_weight):
            prologues = (rotation_prologue(cos, sin, width, tokens, norm=norm, weight=query_weight),
                         rotation_prologue(cos, sin, width, tokens, norm=norm, weight=key_weight))
            return attention.scaled_dot_product_attention(
                query, key, value, implementation=implementation, causal=True, query_prologue=prologues[0],
                key_prologue=prologues[1], output_hook=Hook(_gate_of("sigmoid"), (Side(gate, Kind.OUTPUT),)),
                **dropped)
        return with_gradients(call)

    def draw(seed):
        shape = (1, tokens, heads, width)
        keys = jax.random.split(jax.random.key(seed), 7)
        operands = [jax.random.normal(each, shape).astype(jnp.bfloat16) for each in keys[:4]]
        weights = [1.0 + 0.1 * jax.random.normal(each, (width,)) for each in keys[4:6]]
        return (*operands, *weights, jax.random.normal(keys[6], shape).astype(jnp.bfloat16))

    program = jax.make_jaxpr(gated("rime"))(*draw(0))
    stated = [{key: leaves[0] for key, leaves, _ in each.params["attributes"]}
              for each in equations(program.jaxpr) if each.primitive.name == "composite"
              and each.params["name"] == "rime.attention"]
    by_direction = {each["direction"]: each for each in stated}
    assert {"forward", "delta", "backward"} <= set(by_direction), stated
    forward, backward = by_direction["forward"], by_direction["backward"]
    deltas = sorted((each.get("gate") or "", each.get("dropout") is not None) for each in stated
                    if each["direction"] == "delta")
    assert (forward["gate"], forward["query_norm"], forward["query_rope"]) == ("sigmoid", True, True), forward
    assert deltas == ([("", True), ("sigmoid", False)] if dropping else [("sigmoid", False)]), deltas
    assert (backward["query_rope"], backward["key_rope"]) == (True, True), backward
    assert_as_exact(jax.jit(gated("rime")), jax.jit(gated("reference" if dropping else "xla")), draw,
                    f"gated, normed and rotated rime, {'dropping' if dropping else 'plain'}",
                    seeds=FEWEST_SEEDS)
