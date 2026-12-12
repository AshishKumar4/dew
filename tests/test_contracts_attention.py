"""Float-range and nested-derivative contracts of attention seams (harness: `tests/contract_support.py`)."""

import functools

import jax
import jax.numpy as jnp
import pytest
from arm_arithmetic import ahead_on_the_host
from attention_oracle import plain_merged
from contract_support import (
    EDGES,
    INTERPRETED_REMAT,
    ORDER_SETS,
    REVERSE_ONLY,
    SCALES,
    assert_contract,
    assert_drawn_contract,
    normal_draw,
)
from reference_error import FEWEST_SEEDS

from dew.nn import attention, kv_cache
from dew.nn.kernels import generation
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra as algebra,
    attention_parallax,
    attention_quantized,
    merged,
)
from dew.nn.kernels.templates.narrowing import narrowing_settled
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
                         [("tpu", None), *(("template", group) for group in _ORDER_QUADS)],
                         ids=["tpu", *(f"template-{'+'.join(group)}" for group in _ORDER_QUADS)])
def test_a_fused_attention_kernel_holds_every_order(implementation, taken_group):
    """Template route and splash attention hold every derivative order across `EDGES`."""
    def fused(query, key, value):
        return attention.scaled_dot_product_attention(query, key, value, implementation=implementation)

    shape = (1, 128, 2, 64) if implementation == "tpu" else (1, 16, 2, 16)
    taking = None if taken_group is None else tuple(o for name in taken_group for o in ORDER_SETS[name])
    seeds = None if implementation == "tpu" else FEWEST_SEEDS
    for edge, scale in EDGES.items():
        assert_drawn_contract(fused, attention_inputs(2657, shape), scale,
                              f"{implementation} attention {edge}", truth_fn=plain_attention,
                              plain_fn=plain_attention, seeds=seeds, taking=taking)


def test_the_paged_decode_kernel_holds_every_order(edge: str | None = None, kernel: str = "gpu_paged"):
    """`kv_cache.gpu_paged` (CPU) and `kv_cache.template_paged` (GPU cell) hold every derivative order."""
    page = 16 if kernel == "gpu_paged" else 64
    with ahead_on_the_host(wherever=True):
        table = jnp.asarray([[2, 0], [0, 3]], jnp.int32)
        lengths = jnp.asarray([page + 5, 2 * page], jnp.int32)
    shapes = ((2, 4, 64), (2, 4, page, 64), (2, 4, page, 64), (4,))

    def inputs(seed: int, scale: float) -> tuple:
        primals = normal_draw([2660, seed], *shapes, scale=scale)
        direction = normal_draw([2661, seed], *shapes, scale=scale)
        (cotangent,) = normal_draw([2662, seed], shapes[0])
        if kernel == "template_paged":
            with ahead_on_the_host(wherever=True):
                primals, direction = ((*(x.astype(jnp.bfloat16) for x in drawn[:3]), drawn[3])
                                      for drawn in (primals, direction))
                cotangent = cotangent.astype(jnp.bfloat16)
        return primals, direction, cotangent

    def paged(query, key, value, sinks):
        def local(q_in, k_in, v_in, lens_in, tab_in, sinks_in):
            return getattr(kv_cache, kernel)(None)(q_in, k_in, v_in, tab_in, lens_in, None, sinks_in)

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

    for edge_name in (EDGES if edge is None else (edge,)):
        assert_drawn_contract(paged, inputs, SCALES[edge_name],
                              f"the paged decode kernel {edge_name} {kernel}",
                              truth_fn=plain, plain_fn=plain, seeds=8)


@pytest.mark.parametrize("taken_group", _ORDER_QUADS, ids=["+".join(group) for group in _ORDER_QUADS])
def test_a_padded_merges_derivatives_are_the_laws(taken_group):
    """`merged.merged_padded` custom JVP holds every derivative order against `plain_merged`."""
    spec = algebra.finished_form(algebra.Forward("full", 3, ids=False, scale=1.0, natural=True))

    def inputs(seed: int, scale: float) -> tuple:
        padded, maxima, totals = normal_draw([7124, seed], (1, 2, 3, 1, 12), (1, 1, 2, 3), (1, 1, 2, 3),
                                             scale=scale)
        direction = normal_draw([7125, seed], (1, 2, 3, 1, 12), (1, 2, 1, 2, 3), scale=scale)
        (cotangent,) = normal_draw([7126, seed], (1, 2, 1, 8))
        return (padded, jnp.stack([maxima, jnp.abs(totals)], axis=1)), direction, cotangent

    def merge(padded, stacked):
        return merged.merged_padded(spec, padded, stacked, queries=2, width=8).acc

    plain = functools.partial(plain_merged, rate=1.0, queries=2, width=8)
    taking = tuple(order for taken in taken_group for order in ORDER_SETS[taken])
    for edge, scale in EDGES.items():
        assert_drawn_contract(merge, inputs, scale, f"a padded merge {edge} ({'+'.join(taken_group)})",
                              truth_fn=plain, plain_fn=plain, seeds=FEWEST_SEEDS, taking=taking)


def test_the_sparse_latent_kernel_holds_every_order():
    """`sparse_selection.templated_context` holds every non-interpreted-remat derivative order."""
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
        return sparse_selection.templated_context(scale, None, 4)(absorbed, query_rot, latent, rot, selected)

    def plain(absorbed, query_rot, latent, rot):
        at = jnp.maximum(selected, 0)
        keys, rots = (jax.vmap(lambda rows, where: rows[where])(table, at) for table in (latent, rot))
        logits = (jnp.einsum("bqhr,bqkr->bqhk", absorbed, keys)
                  + jnp.einsum("bqhp,bqkp->bqhk", query_rot, rots)) * scale
        logits = jnp.where(selected[:, :, None, :] >= 0, logits, -jnp.inf)
        return jnp.einsum("bqhk,bqkr->bqhr", jax.nn.softmax(logits, axis=-1), keys)

    with generation.assumed("sm80"):
        for edge, size in EDGES.items():
            assert_drawn_contract(sparse, inputs, size, f"the sparse latent kernel {edge}",
                                  truth_fn=plain, plain_fn=plain, seeds=8, taking=_SPARSE_ORDERS)


def test_parallax_holds_every_order():
    """Parallax attention holds every derivative order across `EDGES`, its keys over two walked tiles
    (`attention_parallax.KEY_TILE`), the second partial."""
    queries, keys = 16, attention_parallax.KEY_TILE + 32
    shape, keyed = (1, queries, 2, 16), (1, keys, 2, 16)
    shapes = (shape, shape, keyed, keyed, keyed)
    spans = template.spans(queries, keys, 1)

    def plain_parallax(query, second, key, second_key, value):
        logits = jnp.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5
        weights = jax.nn.softmax(logits, axis=-1)
        seconds = jnp.einsum("bqhd,bkhd->bhqk", second, second_key)
        mean = jnp.sum(weights * seconds, axis=-1, keepdims=True)
        return jnp.einsum("bhqk,bkhd->bqhd", weights * (1 + mean - seconds), value)

    def p_inputs(seed: int, scale: float) -> tuple:
        return (normal_draw([13690, seed], *shapes, scale=scale),
                normal_draw([13691, seed], *shapes, scale=scale),
                normal_draw([13692, seed], shape)[0])

    def parallax(query, second, key, second_key, value):
        return attention_parallax.attend(query, second, key, second_key, value, spans)

    for edge, scale in EDGES.items():
        assert_drawn_contract(parallax, p_inputs, scale, f"parallax {edge}",
                              truth_fn=plain_parallax, plain_fn=plain_parallax, seeds=FEWEST_SEEDS)


def test_a_fused_attention_call_in_forward_mode_holds_every_order():
    """`attention.forward_differentiable` holds every derivative order across `EDGES`."""
    shape = (1, 16, 2, 16)

    def fwd_diff(query, key, value):
        return attention.forward_differentiable(
            lambda q, k, v: attention.scaled_dot_product_attention(q, k, v, implementation="template"),
            lambda q, k, v: attention.scaled_dot_product_attention(q, k, v, implementation="reference"),
            query, key, value)

    for edge, scale in EDGES.items():
        assert_drawn_contract(fwd_diff, attention_inputs(2654, shape), scale,
                              f"a fused call in forward mode {edge}",
                              truth_fn=plain_attention, plain_fn=plain_attention, seeds=FEWEST_SEEDS)


def test_a_quantized_attention_holds_its_reverse_orders():
    """Reverse-only `attention_quantized.attend` holds contract reverse orders across `EDGES`."""
    shape = (1, 16, 2, 16)
    causal_spans = template.spans(16, 16, 1, causal=True)

    def plain_causal(query, key, value):
        causal = jnp.tril(jnp.ones((16, 16), bool))
        logits = jnp.einsum("bqhd,bkhd->bhqk", query, key) * query.shape[-1] ** -0.5
        return jnp.einsum("bhqk,bkhd->bqhd", jax.nn.softmax(jnp.where(causal, logits, -jnp.inf), axis=-1),
                          value)

    def quantized(query, key, value):
        return attention_quantized.attend(query, key, value, causal_spans, template.Hooks())

    for edge, scale in EDGES.items():
        assert_drawn_contract(quantized, attention_inputs(4858, shape), scale, f"quantized attention {edge}",
                              truth_fn=plain_causal, plain_fn=plain_causal, without=REVERSE_ONLY)


def test_the_narrowing_settle_holds_every_order():
    """`narrowing_settled`, `template.sinks`, and `attention_terms.clipped` hold every derivative order."""
    from dew.nn.attention_terms import clipped

    def sink_inputs(seed: int, scale: float) -> tuple:
        return (normal_draw([4524, seed], (3,), scale=scale),
                normal_draw([4525, seed], (3,), scale=scale),
                normal_draw([4526, seed], (2, 3, 5))[0])

    def sinks(values):
        return template.sinks(values, 2, 5, 4).m

    def plain_sinks(values):
        return jnp.broadcast_to(values[None, :, None], (2, 3, 5))

    divisor = jnp.full((9,), 1.5, jnp.float32)

    def settled(out):
        return narrowing_settled(out, out * divisor, divisor, jnp.float16)

    def settle_inputs(seed, scale):
        out, along, cotangent = normal_draw(seed, (9,), (9,), (9,), scale=scale)
        return (out,), (along,), cotangent

    def clip(x):
        return clipped(x, 8.0, 1e-6)

    def plain_clip(x):
        return x * jnp.minimum(8.0 / (jnp.sqrt(jnp.sum(jnp.square(x), axis=-1, keepdims=True)) + 1e-6), 1)

    cx, cdir, ccot = normal_draw(13137, (4, 8), (4, 8), (4, 8))
    for edge, scale in EDGES.items():
        assert_drawn_contract(sinks, sink_inputs, scale, f"sinks {edge}", plain_fn=plain_sinks)
        assert_drawn_contract(settled, settle_inputs, scale, f"narrowing settle {edge}",
                              truth_fn=lambda out: out, plain_fn=lambda out: out)
        assert_contract(clip, (cx * scale,), (cdir * scale,), ccot, f"head clip {edge}", plain_fn=plain_clip)


def test_jax_nns_range_safe_form_holds_every_order():
    """`reference_scores` holds every derivative order and matches unguarded `scored` bit-for-bit."""
    from dew.nn.attention import reference_scores, scored

    def plain_scores(query, key):
        return jnp.einsum("bqd,bkd->bqk", query, key) * query.shape[-1] ** -0.5

    def scores(query, key):
        return reference_scores(query, key, "bqd,bkd->bqk", scale_logits=True)

    def score_inputs(seed: int, scale: float) -> tuple:
        return (normal_draw([13731, seed], (1, 8, 16), (1, 8, 16), scale=scale),
                normal_draw([13732, seed], (1, 8, 16), (1, 8, 16), scale=scale),
                normal_draw([13733, seed], (1, 8, 8))[0])

    for edge, scale in EDGES.items():
        assert_drawn_contract(scores, score_inputs, scale, f"range-safe scores {edge}",
                              truth_fn=plain_scores, plain_fn=plain_scores)

    def unguarded(query, key):
        return scored("bqd,bkd->bqk", query, key, precision=None, dtype=query.dtype, scale_logits=True,
                      safe=False)

    q, k = normal_draw([14102, 0], (1, 8, 32), (1, 8, 32))
    dq, dk = normal_draw([14102, 1], (1, 8, 32), (1, 8, 32))
    tq, tk = normal_draw([14102, 2], (1, 8, 32), (1, 8, 32))
    (ct,) = normal_draw([14102, 3], (1, 8, 8))
    assert bool(jnp.array_equal(
        jax.jit(lambda a, b, da, db: jax.jvp(scores, (a, b), (da, db))[1])(q, k, dq, dk),
        jax.jit(lambda a, b, da, db: jax.jvp(unguarded, (a, b), (da, db))[1])(q, k, dq, dk)))
    assert bool(jnp.array_equal(
        jax.jit(lambda a, b, da, db, ta, tb: jax.jvp(
            lambda x, y: jax.jvp(scores, (x, y), (da, db))[1], (a, b), (ta, tb))[1])(q, k, dq, dk, tq, tk),
        jax.jit(lambda a, b, da, db, ta, tb: jax.jvp(
            lambda x, y: jax.jvp(unguarded, (x, y), (da, db))[1],
            (a, b), (ta, tb))[1])(q, k, dq, dk, tq, tk)))
    grad_safe = jax.jit(jax.grad(
        lambda a, b: jnp.sum(jax.jvp(scores, (a, b), (dq, dk))[1] * ct), argnums=(0, 1)))(q, k)
    grad_plain = jax.jit(jax.grad(
        lambda a, b: jnp.sum(jax.jvp(unguarded, (a, b), (dq, dk))[1] * ct), argnums=(0, 1)))(q, k)
    assert all(bool(jnp.array_equal(a, b)) for a, b in zip(grad_safe, grad_plain, strict=True))
    zeros = jnp.zeros((1, 1, 16), jnp.float32)
    eq, ek = jnp.full((1, 1, 16), 2.0 ** 125, jnp.float32), jnp.ones((1, 1, 16), jnp.float32)
    edk = jnp.concatenate([jnp.full((1, 1, 1), -4.0, jnp.float32), jnp.zeros((1, 1, 15), jnp.float32)],
                          axis=-1)
    etq = jnp.concatenate([jnp.full((1, 1, 1), 2.0 ** 127, jnp.float32), jnp.zeros((1, 1, 15), jnp.float32)],
                          axis=-1)
    second = jax.jvp(lambda a, b: jax.jvp(scores, (a, b), (zeros, edk))[1], (eq, ek), (etq, zeros))[1]
    assert bool(jnp.array_equal(second, jnp.full((1, 1, 1), -(2.0 ** 127), jnp.float32)))
