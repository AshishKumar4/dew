"""Attention probability dropout: template parity against reference (Check 1), structured visibility,
fp16 legality refusals, and overflow/subnormal anchor witnesses."""

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import interprets
from reference_error import FEWEST_SEEDS, assert_as_exact
from test_attention_route import CASES, HEADS, KV_HEADS, WIDTH, drawing, keywords
from test_attention_template import (
    CASES as SPAN_CASES,
    KEYS,
    QUERIES,
    ROWS,
    SEEDS,
    arguments,
    case_keep,
    drawing as value_drawing,
    geometry,
)

from dew.nn.attention import reference_attention, scaled_dot_product_attention
from dew.nn.kernels import generation
from dew.nn.kernels.templates import (
    attention as template,
    attention_mosaic,
    attention_portable,
    attention_route,
    attention_triton,
    mosaic_sm90,
)
from dew.nn.kernels.templates.attention import dropout_keep, dropout_seed

RATE = 0.25
DROPPED_CASES = (
    ("full-grouped", jnp.bfloat16),
    ("causal-window", jnp.float32),
    ("packed-documents", jnp.float16),
    ("sinks-softcap", jnp.bfloat16),
)
WALKS = ("portable", *(("mosaic",) if interprets() else ()))


def _pulled(case: dict, implementation: str):
    opts = keywords(case)

    def run(query, key, value, sinks, dout, rng):
        def call(q, k, v, s):
            return scaled_dot_product_attention(
                q, k, v, implementation=implementation, sinks=s,
                dropout_rate=RATE, dropout_rng=rng, deterministic=False, **opts)

        out, pull = jax.vjp(call, query, key, value, sinks)
        return (out, *pull(dout))

    return run


def _dropout_of(words: jax.Array, batch: int, heads: int, rate: float = RATE) -> template.Dropout:
    return template.Dropout(
        words, jnp.arange(batch, dtype=jnp.int32), jnp.arange(heads, dtype=jnp.int32), rate)


def _hooked(words: jax.Array, batch: int, heads: int, rate: float = RATE) -> template.Hooks:
    return template.Hooks(drop=_dropout_of(words, batch, heads, rate))


def _seed_words(seed: int) -> jax.Array:
    return jax.random.bits(jax.random.PRNGKey(1000 + seed), (2,), jnp.uint32)


def _first_seed(rate: float, keys: int, wanted) -> jax.Array:
    seeds = jnp.arange(1 << 16, dtype=jnp.uint32)[:, None, None]
    draw = template.Draw((seeds, jnp.zeros_like(seeds)), jnp.int32(0), jnp.int32(0), rate)
    kept = np.asarray(draw.keep(jnp.zeros((1, 1), jnp.int32), jnp.arange(keys, dtype=jnp.int32)[None, :]))
    seed = next(pos for pos in range(kept.shape[0]) if wanted(kept[pos, 0]))
    return jnp.asarray([seed, 0], jnp.uint32)


def _walked(spans, hooks, training: bool, mainloop: str = "portable", **options) -> Callable:
    def walked(query, key, value):
        if mainloop == "portable":
            out = attention_portable.xla_mainloop(attention_portable.Tiles(8, 8, 8), query, key, value, spans,
                                                  hooks, residuals=training, **options)
        else:
            kept = template.Kept.SPLIT if training else template.Kept.NONE
            with generation.assumed("sm90"):
                out = attention_mosaic.forward(query, key, value, spans, hooks, residuals=kept,
                                               interpret=True, **options)
        return out[0] if training else out

    return walked


def a_dropping_route_call_on_a_gpu_runs_finite():
    """GPU cell (`test_gpu_attention_kernels.py`): direct dropping route call runs finite on GPU."""
    query, key, value = (jnp.ones((ROWS, 8, HEADS, WIDTH), jnp.bfloat16) for _ in range(3))
    call = functools.partial(attention_route.attend, query, key, value, template.spans(8, 8, ROWS),
                             template.Hooks(drop=_dropout_of(_seed_words(0), ROWS, HEADS)))
    assert bool(jnp.all(jnp.isfinite(call())))


@pytest.mark.parametrize(("name", "dtype"), DROPPED_CASES,
                         ids=[f"{n}-{jnp.dtype(d).name}" for n, d in DROPPED_CASES])
def test_a_dropping_template_call_is_on_par_with_the_reference_path_forward_and_backward(name, dtype):
    """Dropping template forward and gradients hold Check 1 against reference across forms and dtypes."""
    case = CASES[name]
    queries, keys = geometry(case)
    base = drawing(queries, keys, dtype, sinks=bool(case.get("sinks")))
    assert_as_exact(jax.jit(_pulled(case, "template")), jax.jit(_pulled(case, "reference")),
                    lambda seed: (*base(seed), jax.random.PRNGKey(seed)),
                    f"dropping template {name} {jnp.dtype(dtype).name}", seeds=SEEDS)


def test_a_dropping_named_template_call_reads_its_structured_visibility():
    """Dropping block-causal public call preserves structured spans and matches dense reference (Check 1)."""
    case = SPAN_CASES["block-causal"]
    queries, keys = geometry(case)
    spans = arguments(case)
    opts = {"causal": spans.get("causal", False), "sliding_window": spans.get("sliding_window"),
            "segment_ids": spans.get("segment_ids"), "key_value_seq_lengths": spans.get("lengths"),
            "key_value_seq_starts": spans.get("starts"), "block_groups": spans.get("block_groups"),
            "image_groups": spans.get("image_groups")}
    mask = np.asarray(case_keep(case))

    def public_call(query, key, value, rng):
        return scaled_dot_product_attention(query, key, value, implementation="template",
                                            dropout_rate=RATE, dropout_rng=rng, deterministic=False, **opts)

    def ref_call(query, key, value, rng):
        live = jnp.asarray(mask.any(axis=-1))[:, :, None, None]
        out = reference_attention(query, key, value, mask=jnp.asarray(mask)[:, None],
                                  dropout_rate=RATE, dropout_seed=dropout_seed(rng))
        return jnp.where(live, out, 0)

    def grads_of(call):
        def run(query, key, value, rng, dout):
            out, pull = jax.vjp(lambda q, k, v: call(q, k, v, rng), query, key, value)
            return (out, *pull(dout))

        return run

    base = value_drawing(queries, keys, jnp.float32)

    def draw(seed: int):
        query, key, value = base(seed)
        dout = jax.random.normal(jax.random.PRNGKey(2000 + seed), query.shape, jnp.float32)
        return query, key, value, jax.random.PRNGKey(1000 + seed), dout

    assert_as_exact(jax.jit(grads_of(public_call)), jax.jit(grads_of(ref_call)), draw,
                    "dropping structured template block-causal", seeds=SEEDS)


def test_dropout_routing_legality_rounding_and_identical_keys():
    """Verify template choice routing, fp16 dropout-rate refusals, bf16 single rounding, and zero dQ."""
    query = jnp.zeros((ROWS, QUERIES, HEADS, WIDTH), jnp.bfloat16)
    key = jnp.zeros((ROWS, KEYS, KV_HEADS, WIDTH), jnp.bfloat16)
    rng = jax.random.PRNGKey(0)
    assert scaled_dot_product_attention(query, key, key, dropout_rate=RATE, dropout_rng=rng,
                                        deterministic=False).shape == query.shape
    with generation.chosen(attention="template"), generation.routes() as chosen:
        out = scaled_dot_product_attention(query, key, key, dropout_rate=RATE, dropout_rng=rng,
                                           deterministic=False)
    (named,) = [route for route in chosen if route.choice == "attention"]
    assert named.kernel == "template" and out.shape == query.shape

    near_total = _hooked(_seed_words(0), ROWS, HEADS, 1.0 - 2.0 ** -16)
    state = template.Initial(jnp.zeros((ROWS, HEADS, 1)), jnp.ones((ROWS, HEADS, 1)),
                             jnp.zeros((ROWS, HEADS, 1, WIDTH)))
    resumed = dataclasses.replace(_hooked(_seed_words(0), ROWS, HEADS), initial=state)
    halved = dataclasses.replace(_hooked(_seed_words(0), ROWS, HEADS, 0.5), initial=state)

    def refusal(dtype, hooks, *, backward: bool):
        return attention_mosaic.refused(dtype, WIDTH, WIDTH, hooks, backward=backward,
                                        family=mosaic_sm90.WGMMA)

    assert refusal(jnp.float16, near_total, backward=False) is None
    assert refusal(jnp.float16, resumed, backward=False) is None
    assert refusal(jnp.float16, near_total, backward=True).code == "dropout_rate"
    assert refusal(jnp.float16, resumed, backward=True).code == "dropout_rate"
    for bwd in (False, True):
        for dt, hk in ((jnp.bfloat16, near_total), (jnp.float16, _hooked(_seed_words(0), ROWS, HEADS)),
                       (jnp.bfloat16, resumed), (jnp.float16, halved)):
            assert refusal(dt, hk, backward=bwd) is None

    # Identical keys -> exactly zero dQ on portable mainloop.
    words = _first_seed(RATE, 2, lambda kept: bool(kept.all()))
    streams = jax.random.split(jax.random.PRNGKey(0), 3)
    row = jax.random.normal(streams[1], (ROWS, 1, KV_HEADS, WIDTH), jnp.float32).astype(jnp.bfloat16)
    q_id = jax.random.normal(streams[0], (ROWS, 3, HEADS, WIDTH), jnp.float32).astype(jnp.bfloat16)
    do_id = jax.random.normal(streams[2], (ROWS, 3, HEADS, WIDTH), jnp.float32).astype(jnp.bfloat16)
    k_id = jnp.broadcast_to(row, (ROWS, 2, KV_HEADS, WIDTH))
    grads = attention_portable.backward(attention_portable.Tiles(8, 8, attention_triton.BLOCK), q_id, k_id,
                                        k_id, template.spans(3, 2, ROWS), _hooked(words, ROWS, HEADS), do_id)
    np.testing.assert_array_equal(np.asarray(grads.query, np.float32), np.zeros(q_id.shape, np.float32))

    # Single bf16 rounding of scaled kept weights (1/3 * 1/0.9 -> 0.37109375).
    words_r = _first_seed(0.1, 3, lambda kept: bool(kept.any()))
    eye_v = jnp.broadcast_to(jnp.eye(3, dtype=jnp.bfloat16)[None, :, None, :], (1, 3, 1, 3))
    out_r = reference_attention(jnp.zeros((1, 1, 1, 4), jnp.bfloat16), jnp.zeros((1, 3, 1, 4), jnp.bfloat16),
                                eye_v, dropout_rate=0.1, dropout_seed=words_r)
    kept_r = np.asarray(dropout_keep(words_r, 0.1, (1, 1, 1, 3)))[0, 0, 0]
    row_r = np.asarray(out_r, np.float32)[0, 0, 0]
    np.testing.assert_array_equal(row_r[kept_r], np.full(int(kept_r.sum()), 0.37109375, np.float32))
    np.testing.assert_array_equal(row_r[~kept_r], np.zeros(int((~kept_r).sum()), np.float32))


def test_a_mosaic_dropping_backwards_kept_anchor_keeps_its_tiny_product():
    """Kept anchor with tiny `2^-166` product under rate `1 - 2^-53` holds Check 1 on Mosaic backward."""
    words = jnp.asarray([3181759654, 0], jnp.uint32)
    hooks, spans = _hooked(words, 1, 1, 1.0 - 2.0 ** -53), template.spans(1, 2, 1)
    query = jnp.zeros((1, 1, 1, WIDTH), jnp.bfloat16).at[..., 1].set(1)
    key = jnp.zeros((1, 2, 1, WIDTH), jnp.bfloat16).at[0, 0, 0, 1].set(-0.5)
    value = jnp.zeros((1, 2, 1, WIDTH), jnp.bfloat16).at[0, 1, 0, 0].set(2.0 ** -126)
    dout = jnp.zeros((1, 1, 1, WIDTH), jnp.bfloat16).at[..., 0].set(2.0 ** -40)

    def ours(q, k, v, do):
        with generation.assumed("sm90", interpreted=True):
            _, *residuals = attention_mosaic.forward(q, k, v, spans, hooks, scale=1.0,
                                                     residuals=template.Kept.SPLIT, interpret=True)
            grads = attention_mosaic.backward(q, k, v, spans, hooks, do, residuals=residuals,
                                              scale=1.0, interpret=True)
        return grads.query, grads.key, grads.value

    def ref(q, k, v, do):
        _, pull = jax.vjp(lambda *qkv: template.reference(*qkv, spans, hooks, scale=1.0), q, k, v)
        return pull(do)

    assert_as_exact(ours, ref, lambda seed: (query, key, value, dout),
                    "a dropping kept anchor's tiny product", seeds=FEWEST_SEEDS)


def test_fp16_dropping_overflow_and_subnormal_anchors_hold():
    """fp16 kept weights near fp16 max and below fp16 least subnormal stay finite and on par across walks."""
    spans = template.spans(1, 2, 1)
    for weight, multiplier in ((0.4999, 3.00085), (0.5002, 2.9998)):
        rate = 1.0 - 1.0 / multiplier
        words = _first_seed(rate, 2, lambda kept: not bool(kept[0]) and bool(kept[1]))
        logit = np.float32(np.log(weight))
        high = np.float16(logit)
        query = jnp.zeros((1, 1, 1, 8), jnp.float16).at[..., :2].set(1)
        key = (jnp.zeros((1, 2, 1, 8), jnp.float16).at[0, 1, 0, 0].set(high)
               .at[0, 1, 0, 1].set(np.float16(logit - np.float32(high))))
        value = jnp.zeros((1, 2, 1, 8), jnp.float16).at[0, 1].set(jnp.finfo(jnp.float16).max)
        hooks = _hooked(words, 1, 1, rate)
        arms = {f"{ml}-{'train' if tr else 'infer'}": _walked(spans, hooks, tr, ml, scale=1.0)
                for ml in WALKS for tr in (False, True)}
        assert_as_exact(lambda *qkv, arms=arms: {n: fn(*qkv) for n, fn in arms.items()},
                        lambda q, k, v, names=tuple(arms), hooks=hooks: dict.fromkeys(
                            names, template.reference(q, k, v, spans, hooks, scale=1.0)),
                        lambda seed, ops=(query, key, value): ops,
                        f"fp16 kept weight {weight}", seeds=FEWEST_SEEDS)

    rate_s = 1.0 - 2.0 ** -14
    words_s = _first_seed(rate_s, 2, lambda kept: not bool(kept[0]) and bool(kept[1]))
    q_s = jnp.zeros((1, 1, 1, 8), jnp.float16).at[..., 0].set(1)
    k_s = jnp.zeros((1, 2, 1, 8), jnp.float16).at[0, 0, 0, 0].set(-1)
    v_s = jnp.zeros((1, 2, 1, 8), jnp.float16).at[0, 1].set(2.0 ** 15)
    hooks_s = template.Hooks(initial=template.sinks(jnp.asarray([18.0], jnp.float16), 1, 1, 8),
                             drop=_dropout_of(words_s, 1, 1, rate_s))
    arms_s = {f"{ml}-{'train' if tr else 'infer'}": _walked(spans, hooks_s, tr, ml, scale=1.0)
              for ml in WALKS for tr in (False, True)}
    assert_as_exact(lambda *qkv: {n: fn(*qkv) for n, fn in arms_s.items()},
                    lambda q, k, v: dict.fromkeys(
                        tuple(arms_s), template.reference(q, k, v, spans, hooks_s, scale=1.0)),
                    lambda seed: (q_s, k_s, v_s), "kept anchor below fp16 subnormal", seeds=FEWEST_SEEDS)
