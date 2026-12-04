"""Attention's probability dropout: the template's weights hook, on every route, and the selector's Route
for a dropping call. A dropping call on the template is on par with the reference path on the same draw,
forward and backward, both measured from float64 (check 1). The draw is one hash of the call's key and each
entry's global batch row, query head, query and key, so every mainloop and the reference keep the same
entries; the overflow witnesses stay finite where the reference does, and the reference's draw is unbiased
in bf16.
"""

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
    DTYPES,
    KEYS,
    QUERIES,
    ROWS,
    SEEDS,
    SINKS,
    SOFTCAP,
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
"""The dropout rate the check-1 tests drop at: a quarter of the weights."""

DROPPED = ("full-grouped", "causal-window", "packed-documents", "sinks-softcap")
"""The public calls the check-1 tests drop over: grouped heads, a window, packed documents, and sinks with a
softcap."""


def dropping(case: dict, implementation: str):
    """`case`'s call of `scaled_dot_product_attention` on `implementation`, dropping at `RATE` from
    `rng`, as a function of `(query, key, value, sinks, rng)`."""
    def call(query, key, value, sinks, rng):
        return scaled_dot_product_attention(query, key, value, implementation=implementation, sinks=sinks,
                                            dropout_rate=RATE, dropout_rng=rng, deterministic=False,
                                            **keywords(case))

    return call


def pulled(case: dict, implementation: str):
    """`case`'s dropping call on `implementation`: its output, then its gradients of the query, key,
    value and sinks under the cotangent `dout`, the sinks' gradient None where the case has none."""
    call = dropping(case, implementation)

    def run(query, key, value, sinks, dout, rng):
        out, pull = jax.vjp(lambda q, k, v, s: call(q, k, v, s, rng), query, key, value, sinks)
        return (out, *pull(dout))

    return run


def dropping_draw(queries: int, keys: int, dtype, *, sinks: bool):
    """A draw `(query, key, value, sinks, dout, rng)`: the route tests' draw, with the dropout key from
    its seed."""
    base = drawing(queries, keys, dtype, sinks=sinks)

    def draw(seed: int):
        return (*base(seed), jax.random.PRNGKey(seed))

    return draw


def keyed_draw(queries: int, keys: int, dtype):
    """A draw `(query, key, value, rng, dout)`: the value draw's inputs, a dropout key of its seed and a
    cotangent."""
    base = value_drawing(queries, keys, dtype)

    def draw(seed: int):
        query, key, value = base(seed)
        dout = jax.random.normal(jax.random.PRNGKey(2000 + seed), query.shape, dtype)
        return query, key, value, jax.random.PRNGKey(1000 + seed), dout

    return draw


def grads_of(call):
    """`call`'s output and its gradients of the query, key and value, under the cotangent `dout`."""
    def run(query, key, value, rng, dout):
        out, pull = jax.vjp(lambda q, k, v: call(q, k, v, rng), query, key, value)
        return (out, *pull(dout))

    return run


def dropout_of(words: jax.Array, batch: int, heads: int, rate: float = RATE) -> template.Dropout:
    """The dropout hook of the seed `words`, each batch row and query head its own global index."""
    return template.Dropout(words, jnp.arange(batch, dtype=jnp.int32), jnp.arange(heads, dtype=jnp.int32),
                            rate)


def hooked(words: jax.Array, batch: int, heads: int, rate: float = RATE) -> template.Hooks:
    """The template's hooks with only the dropout hook of `dropout_of`."""
    return template.Hooks(drop=dropout_of(words, batch, heads, rate))


def reference_arm(case: dict, names: tuple[str, ...] = ()):
    """`case`'s reference path over its dense mask `case_keep(case)`, dropping at `RATE` from the call's
    key, with the score hooks `names` (`sinks`, `softcap`); a query that sees no key reads zero, as every
    attention call reads (`attention_kernel`)."""
    mask = np.asarray(case_keep(case))
    softcap = SOFTCAP if "softcap" in names else None

    def call(query, key, value, rng):
        live = jnp.asarray(mask.any(axis=-1))[:, :, None, None]
        sinks = jnp.asarray(SINKS, jnp.float32) if "sinks" in names else None
        out = reference_attention(query, key, value, mask=jnp.asarray(mask)[:, None], sinks=sinks,
                                  softcap=softcap, dropout_rate=RATE, dropout_seed=dropout_seed(rng))
        return jnp.where(live, out, 0)

    return call


def public_keywords(case: dict) -> dict:
    """`case`'s keywords of `scaled_dot_product_attention` for its documents, key bounds and block and image
    groups."""
    spans = arguments(case)
    return {"causal": spans.get("causal", False), "sliding_window": spans.get("sliding_window"),
            "segment_ids": spans.get("segment_ids"), "key_value_seq_lengths": spans.get("lengths"),
            "key_value_seq_starts": spans.get("starts"), "block_groups": spans.get("block_groups"),
            "image_groups": spans.get("image_groups")}


def public_arm(case: dict, implementation: str):
    """`case`'s dropping public call on `implementation`, as `(query, key, value, rng)`."""
    options = public_keywords(case)

    def call(query, key, value, rng):
        return scaled_dot_product_attention(query, key, value, implementation=implementation,
                                            dropout_rate=RATE, dropout_rng=rng, deterministic=False,
                                            **options)

    return call


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: jnp.dtype(dtype).name)
@pytest.mark.parametrize("name", DROPPED)
def test_a_dropping_template_call_is_on_par_with_the_reference_path_forward_and_backward(name, dtype):
    """The template's output and its gradients of the query, key, value and sinks, on a dropping call,
    on par with the reference path (`implementation='reference'`) on the same draw, both measured from
    float64 (check 1)."""
    case = CASES[name]
    queries, keys = geometry(case)
    assert_as_exact(jax.jit(pulled(case, "template")), jax.jit(pulled(case, "reference")),
                    dropping_draw(queries, keys, dtype, sinks=bool(case.get("sinks"))),
                    f"dropping template {name} {jnp.dtype(dtype).name}", seeds=SEEDS)


def test_a_dropping_call_runs_and_a_chosen_template_runs_it():
    """A dropping call runs, and `generation.chosen(attention='template')` runs it on the template, which
    takes it (bible §6: every kernel honours `generation.chosen()`)."""
    query = jnp.zeros((ROWS, QUERIES, HEADS, WIDTH), jnp.bfloat16)
    key = jnp.zeros((ROWS, KEYS, KV_HEADS, WIDTH), jnp.bfloat16)
    rng = jax.random.PRNGKey(0)

    def dropping_call():
        return scaled_dot_product_attention(query, key, key, dropout_rate=RATE, dropout_rng=rng,
                                            deterministic=False)

    assert dropping_call().shape == (ROWS, QUERIES, HEADS, WIDTH)
    with generation.chosen(attention="template"), generation.routes() as chosen:
        out = dropping_call()
    # The chosen kernel's contract: the call reports, and so runs, the kernel it was given.
    (named,) = [route for route in chosen if route.choice == "attention"]
    assert named.kernel == "template"
    assert out.shape == (ROWS, QUERIES, HEADS, WIDTH)


STRUCTURED = ("block-causal",)
"""Call forms the template reads as spans and every other path as the mask they mean: block groups."""


@pytest.mark.parametrize("name", STRUCTURED)
def test_a_dropping_named_template_call_reads_its_structured_visibility(name):
    """A dropping public call naming the template, over block groups, runs on the template's spans, on par
    with the reference path over the dense mask they mean, on the same draw, forward and backward (check 1):
    the call keeps its structure until the route is chosen."""
    case = SPAN_CASES[name]
    queries, keys = geometry(case)
    assert_as_exact(jax.jit(grads_of(public_arm(case, "template"))), jax.jit(grads_of(reference_arm(case))),
                    keyed_draw(queries, keys, jnp.float32), f"dropping structured template {name}",
                    seeds=SEEDS)


def first_seed(rate: float, keys: int, wanted) -> jax.Array:
    """The dropout words of the first draw seed whose keep pattern over one query's `keys` keys satisfies
    `wanted`, a predicate of the boolean row. The draw is the template's (`template.Draw`), vectorized over
    the seeds, so the witness's precondition is a fact of the draw itself."""
    seeds = jnp.arange(1 << 16, dtype=jnp.uint32)[:, None, None]
    draw = template.Draw((seeds, jnp.zeros_like(seeds)), jnp.int32(0), jnp.int32(0), rate)
    kept = np.asarray(draw.keep(jnp.zeros((1, 1), jnp.int32), jnp.arange(keys, dtype=jnp.int32)[None, :]))
    seed = next(index for index in range(kept.shape[0]) if wanted(kept[index, 0]))
    return jnp.asarray([seed, 0], jnp.uint32)


def probe(words: jax.Array, queries: int, keys: int, batch: int, heads: int, *, block: tuple[int, int]):
    """The keep pattern of a call over uniform weights and identity values: each output entry is its
    entry's draw times `1 / keys`, so its nonzero entries are the kept ones, as the portable mainloop
    computes them at the tiles `block`."""
    query = jnp.zeros((batch, queries, heads, 8), jnp.float32)
    key = jnp.zeros((batch, keys, heads, 8), jnp.float32)
    value = jnp.broadcast_to(jnp.eye(keys, dtype=jnp.float32)[None, :, None, :], (batch, keys, heads, keys))
    spans = template.spans(queries, keys, batch)
    out = attention_portable.xla_mainloop(attention_portable.Tiles(block[0], block[1], 8), query, key, value,
                                          spans, hooked(words, batch, heads))
    return out > 0


def seed_words(seed: int) -> jax.Array:
    """A call's two dropout words for the draw `seed`, the same on every arm."""
    return jax.random.bits(jax.random.PRNGKey(1000 + seed), (2,), jnp.uint32)


def test_the_mosaic_dropping_walk_refuses_fp16_weights_past_fp16s_largest():
    """At the fp16 witness's rate, 1 - 2^-16, a kept weight's multiplier, 2^16, passes fp16's largest, which
    the Mosaic dropping backward's dV sums in place take no scaled part of (`attention.drops_in_place`): its
    legality rule refuses an fp16 backward there while accepting the forward (row 9507), and takes a bf16
    call and an fp16 one at an ordinary rate; it refuses an fp16 backward from a state whose multiplier is no
    power of two while accepting the forward, a bf16 call, and an fp16 one at a rate of 1/2."""
    near_total = hooked(seed_words(0), ROWS, HEADS, 1.0 - 2.0 ** -16)

    def refusal(dtype, hooks, backward):
        return attention_mosaic.refused(dtype, WIDTH, WIDTH, hooks, backward=backward,
                                        family=mosaic_sm90.WGMMA)

    # A state beside an fp16 walk, which has no headroom, holds the multiplier itself (`sums_units`), each
    # tile's products taken down to it, which sums accumulated in place do not take.
    state = template.Initial(jnp.zeros((ROWS, HEADS, 1)), jnp.ones((ROWS, HEADS, 1)),
                             jnp.zeros((ROWS, HEADS, 1, WIDTH)))
    resumed = dataclasses.replace(hooked(seed_words(0), ROWS, HEADS), initial=state)
    halved = dataclasses.replace(hooked(seed_words(0), ROWS, HEADS, 0.5), initial=state)
    assert refusal(jnp.float16, near_total, backward=False) is None
    assert refusal(jnp.float16, resumed, backward=False) is None
    assert refusal(jnp.float16, near_total, backward=True).code == "dropout_rate"
    assert refusal(jnp.float16, resumed, backward=True).code == "dropout_rate"
    for backward in (False, True):
        assert refusal(jnp.bfloat16, near_total, backward) is None
        assert refusal(jnp.float16, hooked(seed_words(0), ROWS, HEADS), backward) is None
        assert refusal(jnp.bfloat16, resumed, backward) is None
        assert refusal(jnp.float16, halved, backward) is None


def identical_keys(seed: int, queries: int, keys: int, dtype):
    """A query, a cotangent, and a key and value repeating one row across the keys: every query's keys are
    identical, so its score cotangents must sum to zero over them."""
    streams = jax.random.split(jax.random.PRNGKey(seed), 3)
    row = jax.random.normal(streams[1], (ROWS, 1, KV_HEADS, WIDTH), jnp.float32).astype(dtype)
    query = jax.random.normal(streams[0], (ROWS, queries, HEADS, WIDTH), jnp.float32).astype(dtype)
    dout = jax.random.normal(streams[2], (ROWS, queries, HEADS, WIDTH), jnp.float32).astype(dtype)
    key = jnp.broadcast_to(row, (ROWS, keys, KV_HEADS, WIDTH))
    return query, key, key, dout


def test_identical_keys_give_an_exactly_zero_query_gradient_on_the_portable_mainloop():
    """Two identical keys and values, both kept at rate 1/4, in bf16. Each query's score cotangents sum to
    zero over its keys, and identical keys multiply each by the same key, so dQ is exactly zero, as the
    reference's is. A first D from the forward's narrowed dropped weights leaves dQ off zero (-3.26e-4)."""
    words = first_seed(RATE, 2, lambda kept: bool(kept.all()))
    query, key, value, dout = identical_keys(0, 3, 2, jnp.bfloat16)
    grads = attention_portable.backward(attention_portable.Tiles(8, 8, attention_triton.BLOCK), query, key,
                                        value, template.spans(3, 2, ROWS), hooked(words, ROWS, HEADS), dout)
    np.testing.assert_array_equal(np.asarray(grads.query, np.float32), np.zeros(query.shape, np.float32))


def test_a_kept_bf16_weight_is_scaled_in_fp32_and_rounded_once():
    """Ledger 1533: three equal weights of 1/3 at rate 0.1, in bf16. A kept weight is 1/3 times 1/0.9 in fp32,
    rounded once to bf16: 0.37109375 (190/512). Rounding the multiplier to bf16 first (1.109375) gives
    0.369140625 (189/512)."""
    rate = 0.1
    words = first_seed(rate, 3, lambda kept: bool(kept.any()))
    query = jnp.zeros((1, 1, 1, 4), jnp.bfloat16)
    key = jnp.zeros((1, 3, 1, 4), jnp.bfloat16)
    value = jnp.broadcast_to(jnp.eye(3, dtype=jnp.bfloat16)[None, :, None, :], (1, 3, 1, 3))
    out = reference_attention(query, key, value, dropout_rate=rate, dropout_seed=words)
    kept = np.asarray(dropout_keep(words, rate, (1, 1, 1, 3)))[0, 0, 0]
    row = np.asarray(out, np.float32)[0, 0, 0]
    np.testing.assert_array_equal(row[kept], np.full(int(kept.sum()), 0.37109375, np.float32))
    np.testing.assert_array_equal(row[~kept], np.zeros(int((~kept).sum()), np.float32))


def a_dropping_route_call_on_a_gpu_runs_finite():
    """On a GPU, a direct route call that drops runs, finite, on a mainloop that draws it (the Pallas-Triton
    mainloop's legality rule refuses it, `attention_triton.refused`, ledger row 1521)."""

    query, key, value = (jnp.ones((ROWS, 8, HEADS, WIDTH), jnp.bfloat16) for _ in range(3))
    call = functools.partial(attention_route.attend, query, key, value, template.spans(8, 8, ROWS),
                             template.Hooks(drop=dropout_of(seed_words(0), ROWS, HEADS)))
    assert bool(jnp.all(jnp.isfinite(call())))


def _mosaic_gradients(spans, hooks):
    """A training Mosaic call's gradients interpreted for an H100 (`attention_mosaic.backward` from its
    split forward's residuals, `D` from them, `attention_gradient.split_delta`) and the reference's
    (`template.reference` under `jax.vjp`), of `(query, key, value, dout)` at scale 1, for check 1."""
    def ours(query, key, value, dout):
        with generation.assumed("sm90", interpreted=True):
            _, *residuals = attention_mosaic.forward(query, key, value, spans, hooks, scale=1.0,
                                                     residuals=template.Kept.SPLIT, interpret=True)
            grads = attention_mosaic.backward(query, key, value, spans, hooks, dout, residuals=residuals,
                                              scale=1.0, interpret=True)
        return grads.query, grads.key, grads.value

    def reference(query, key, value, dout):
        _, pull = jax.vjp(lambda *qkv: template.reference(*qkv, spans, hooks, scale=1.0), query, key, value)
        return pull(dout)

    return ours, reference


def test_a_mosaic_dropping_backwards_kept_anchor_keeps_its_tiny_product():
    """A bf16 Mosaic call interpreted for an H100 at logits -0.5 and 0, dropout at rate 1 - 2^-53 keeping
    only the anchor, whose value is 2^-126 under a dO of 2^-40. Its product 2^-166 needs the power of 2^53
    before the contraction (`attention_gradient.split_delta`), or dQ's second coordinate is -6.86e-36
    instead of +1.13e-35 (the base review of 6a57b66de, F1). In the score cotangents the anchor's
    self-difference is exactly zero even though the tile's unscaled product rounds to zero, or the
    anchor's key gradient has the wrong sign. Both gradients are on par with the reference (check 1)."""
    words = jnp.asarray([3181759654, 0], jnp.uint32)
    hooks, spans = hooked(words, 1, 1, 1.0 - 2.0 ** -53), template.spans(1, 2, 1)
    query = jnp.zeros((1, 1, 1, WIDTH), jnp.bfloat16).at[..., 1].set(1)
    key = jnp.zeros((1, 2, 1, WIDTH), jnp.bfloat16).at[0, 0, 0, 1].set(-0.5)
    value = jnp.zeros((1, 2, 1, WIDTH), jnp.bfloat16).at[0, 1, 0, 0].set(2.0 ** -126)
    dout = jnp.zeros((1, 1, 1, WIDTH), jnp.bfloat16).at[..., 0].set(2.0 ** -40)
    ours, reference = _mosaic_gradients(spans, hooks)
    assert_as_exact(ours, reference, lambda seed: (query, key, value, dout),
                    "a dropping kept anchor's tiny product", seeds=FEWEST_SEEDS)


WALKS = ("portable", *(("mosaic",) if interprets() else ()))
"""The forwards a dropping edge's test walks: the plain-JAX mainloop's at tiles of 8, and in a CPU process the
Mosaic forward's interpreted as an H100 runs it, its split join's where it trains."""


def _walked(spans, hooks, training: bool, mainloop: str = "portable", **options) -> Callable:
    """`mainloop`'s call over `spans` under `hooks` (`WALKS`; its training walk's where `training`), its
    output alone, a function of `(query, key, value)` for check 1."""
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


@pytest.mark.parametrize("mainloop", WALKS)
@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
@pytest.mark.parametrize(("weight", "multiplier"), [(0.4999, 3.00085), (0.5002, 2.9998)],
                         ids=["rounded-at-its-reach", "rounded-with-its-multiplier"])
def test_an_fp16_kept_weight_near_fp16s_largest_keeps_its_output_finite(weight, multiplier, training,
                                                                        mainloop):
    """Two fp16 keys at logits 0 and log(`weight`), the first dropped and the second kept at the multiplier
    z, values 0 and fp16's largest: the output z w 65504 / (1 + w), 65513.82 and 65517.09, is below the
    65520 that rounds to inf, finite and on par with the reference (check 1) on both walks of each mainloop
    (`WALKS`), where one fp16
    rounding of the kept weight put it past: at the multiplier's reach of 4, 4w to 2 (the base review of
    70c1aa096, F1); with the multiplier, z w to 1.500977 (row 9505). The logit is two fp16 entries of the
    key, their sum in fp32 log(`weight`)."""
    rate = 1.0 - 1.0 / multiplier
    words = first_seed(rate, 2, lambda kept: not bool(kept[0]) and bool(kept[1]))
    logit = np.float32(np.log(weight))
    high = np.float16(logit)
    query = jnp.zeros((1, 1, 1, 8), jnp.float16).at[..., :2].set(1)
    key = (jnp.zeros((1, 2, 1, 8), jnp.float16).at[0, 1, 0, 0].set(high)
           .at[0, 1, 0, 1].set(np.float16(logit - np.float32(high))))
    value = jnp.zeros((1, 2, 1, 8), jnp.float16).at[0, 1].set(jnp.finfo(jnp.float16).max)
    spans, hooks = template.spans(1, 2, 1), hooked(words, 1, 1, rate)

    walked = _walked(spans, hooks, training, mainloop, scale=1.0)
    assert_as_exact(walked, lambda query, key, value: template.reference(query, key, value, spans, hooks,
                                                                         scale=1.0),
                    lambda seed: (query, key, value), "an fp16 kept weight near fp16's largest",
                    seeds=FEWEST_SEEDS)


def _anchor_below_least_subnormal():
    """`test_a_kept_anchor_below_fp16s_least_subnormal_keeps_its_term`'s call: its spans, hooks and operands
    `(query, key, value)`."""
    rate = 1.0 - 2.0 ** -14
    words = first_seed(rate, 2, lambda kept: not bool(kept[0]) and bool(kept[1]))
    query = jnp.zeros((1, 1, 1, 8), jnp.float16).at[..., 0].set(1)
    key = jnp.zeros((1, 2, 1, 8), jnp.float16).at[0, 0, 0, 0].set(-1)
    value = jnp.zeros((1, 2, 1, 8), jnp.float16).at[0, 1].set(2.0 ** 15)
    spans = template.spans(1, 2, 1)
    hooks = template.Hooks(initial=template.sinks(jnp.asarray([18.0], jnp.float16), 1, 1, 8),
                           drop=dropout_of(words, 1, 1, rate))
    return spans, hooks, (query, key, value)


@pytest.mark.parametrize("mainloop", WALKS)
@pytest.mark.parametrize("training", [False, True], ids=["inference", "training"])
def test_a_kept_anchor_below_fp16s_least_subnormal_keeps_its_term(training, mainloop):
    """One fp16 query over a sink at 18 and two keys at logits -1 and 0, values 0 and 2^15, at a rate of
    1 - 2^-14 under a draw dropping the first key and keeping the second, the row's anchor: its weight e^-18
    is below fp16's least subnormal, its term times the multiplier 2^14 is not, so the output is about
    8.18, on par with the reference (check 1) on both walks of each mainloop (`WALKS`), where the training
    walk's split sums rounded the anchor's own weight to fp16 before the multiplier took it, 0 (the base
    review of 70c1aa096, F2; row 9506)."""
    spans, hooks, operands = _anchor_below_least_subnormal()
    walked = _walked(spans, hooks, training, mainloop, scale=1.0)
    assert_as_exact(walked, lambda query, key, value: template.reference(query, key, value, spans, hooks,
                                                                         scale=1.0),
                    lambda seed: operands, "a kept anchor below fp16's least subnormal", seeds=FEWEST_SEEDS)


