"""The attention template's algebra/mainloop boundary (docs/design/kernel-templates.md §6): one algebra
(`attention_algebra`) under each mainloop. The plain-JAX one (`attention_portable`) is held to check 1
against the template's reference over every call form and hook, as the Triton one is
(`test_attention_triton.check`, `check_backward`): the gate and time decide, and no test asks two mainloops
for the same bits (bible §4). Exact claims stay exact within a mainloop: a scaled walk that leaves ordinary
rows the unscaled walk's bits, a query of one key whose gradient is zero. The algebra's own
`merge` is held to one pass over the keys it joins."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import as_written, products_held
from low_precision_support import edge_values
from reference_error import as_given, assert_as_exact
from test_attention_template import CASES, ROWS, arguments
from test_attention_triton import (
    BACKWARD_FORMS,
    FORMS,
    HOOKS,
    SCORE_HOOKS,
    check,
    check_backward,
    drawing,
    geometry,
    joint,
    score_hooks,
)

from dew.nn.kernels import tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra as algebra,
    attention_portable,
    attention_triton,
)
from dew.nn.kernels.templates.hooks import Hook, Side

pytestmark = pytest.mark.usefixtures("interpreted_as_an_a100")

TILES = (attention_triton.Tiles(32, 32, 4, 2), attention_triton.Tiles(64, 32, 4, 2),
         attention_triton.Tiles(32, 64, 4, 2))
"""The plain-JAX mainloop's tiles under check 1."""


@pytest.mark.parametrize("tiles", TILES[:1], ids=str)
@pytest.mark.parametrize("form", FORMS)
def test_the_plain_jax_forward_is_on_par_over_every_call_form(form, tiles):
    """Each call form's keys, fp32, no hooks, its output, maxima and denominators."""
    check(CASES[form], HOOKS["none"], jnp.float32, tiles, residuals=True, mainloop="portable")


@pytest.mark.parametrize("form", ["causal-documents-window"])
def test_the_plain_jax_forward_is_on_par_where_no_residuals_are_kept(form):
    """An inference forward (no residuals), which keeps no split sums."""
    check(CASES[form], HOOKS["none"], jnp.float32, TILES[0], mainloop="portable")


@pytest.mark.parametrize(("dtype", "natural"), [(jnp.bfloat16, False), (jnp.float32, True)],
                         ids=["bfloat16-fold", "float32-natural"])
@pytest.mark.parametrize("hooks", HOOKS)
def test_the_plain_jax_forward_is_on_par_under_every_hook(hooks, dtype, natural):
    """Each hook (softcap, ALiBi, sinks, the output gate, all at once) over a windowed causal call of
    packed documents, in both dtypes and both forms of the exponent."""
    check(CASES["causal-documents-window"], HOOKS[hooks], dtype, TILES[1], residuals=True, natural=natural,
          mainloop="portable")


@pytest.mark.parametrize("tiles", TILES[:1], ids=str)
@pytest.mark.parametrize("form", BACKWARD_FORMS)
def test_the_plain_jax_backward_is_on_par_over_every_call_form(form, tiles):
    """Each call form's gradients of the queries, keys and values, fp32, no hooks."""
    check_backward(CASES[form], (), jnp.float32, tiles, mainloop="portable")


@pytest.mark.parametrize(("hooks", "dtype", "accurate"),
                         [*((hooks, jnp.bfloat16, False) for hooks in SCORE_HOOKS),
                          ("softcap-sinks-alibi", jnp.float32, True)],
                         ids=[*(f"{hooks}-bfloat16-default" for hooks in SCORE_HOOKS),
                              "softcap-sinks-alibi-float32-accurate"])
def test_the_plain_jax_backward_is_on_par_under_every_score_hook(hooks, dtype, accurate):
    """Each score hook's gradients (its parameters' and the initial state's too) over a windowed causal
    call of packed documents, in both dtypes and both forms: the default, and the accurate (natural logits
    and the backward's accurate form)."""
    check_backward(CASES["causal-documents-window"], SCORE_HOOKS[hooks], dtype, TILES[1], natural=accurate,
                   accurate=accurate, mainloop="portable")


@pytest.mark.parametrize("hooks", ["none", "sinks", "softcap"])
def test_the_forwards_split_sums_give_the_first_passes_gradients(hooks):
    """The backward from the forward's split sums (`attention_gradient.split_delta`) and from the dQ launch's
    own first pass over the keys (`attention_gradient.off_anchor_delta`) on par (check 1, the reference's
    float64 gradients the truth), over a windowed causal call of packed documents: the training forward's sums
    are the first pass."""
    queries, keys = geometry(CASES["causal-documents-window"])
    spans = template.spans(queries, keys, ROWS, **arguments(CASES["causal-documents-window"]))
    score_mod, kinds, draw_hooks = score_hooks(SCORE_HOOKS[hooks], queries, keys, 32)
    draw_qkv = drawing(queries, keys, jnp.float32)

    def draw(seed):
        dout = jax.random.normal(jax.random.key(seed + 1000), (ROWS, queries, 4, 32), jnp.float32)
        return *draw_qkv(seed), dout, *draw_hooks(seed)

    def grads(*, split: bool):
        def run(query, key, value, dout, params, initial):
            given = tuple(Side(value, kind) for value, kind in zip(params, kinds, strict=True))
            hooked = template.Hooks(score=Hook(score_mod, given), initial=initial)
            found = attention_portable.backward(attention_portable.Tiles(32, 32, attention_triton.BLOCK),
                                                query, key, value, spans, hooked, dout, split=split)
            return found.query, found.key, found.value, found.score_params, found.initial

        return jax.jit(run)

    def truth(query, key, value, dout, params, initial):
        # The reference's own gradients, in the float64 the gate widens to.
        def attend(query, key, value, params, initial):
            given = tuple(Side(value, kind) for value, kind in zip(params, kinds, strict=True))
            return template.reference(query, key, value, spans,
                                      template.Hooks(score=Hook(score_mod, given), initial=initial))

        pull = jax.vjp(attend, query, key, value, params, initial)[1]
        return pull(dout)

    assert_as_exact(grads(split=True), grads(split=False), draw, f"split sums {hooks}", seeds=SPLIT_SEEDS,
                    truth_fn=truth)


SPLIT_SEEDS = 8
"""The split sums' site's declared draws (check 1)."""


MERGE_SEEDS = 8
"""The merge site's declared draws (check 1)."""


def forwards(query, key, value, spans, hooks=None, *, residuals=False, scale=None):
    """The Triton mainloop's forward, interpreted, and the plain-JAX one's, at 32 by 32 tiles."""
    tiles = attention_triton.Tiles(32, 32, 4, 2)
    with tuning.pinned({attention_triton.TritonForward: tiles}):
        triton = attention_triton.forward(query, key, value, spans, hooks, residuals=residuals,
                                          interpret=True, scale=scale)
    portable = attention_portable.xla_mainloop(attention_portable.Tiles(32, 32, attention_triton.BLOCK),
                                               query, key, value, spans, hooks, residuals=residuals,
                                               scale=scale)
    return triton, portable


@pytest.mark.parametrize("peak", [0.0, float(np.finfo(np.float32).min)], ids=["zero", "fp32-least"])
@pytest.mark.parametrize("causal", [False, True], ids=["full", "causal"])
def test_a_plain_call_of_no_keys_reads_its_initial_state_or_zero_in_both_mainloops(causal, peak):
    """A full or causal call of no keys walks no padding as keys: zero output from no state, and a resumed
    partial's own `acc / total` (1.5), in both mainloops, its maximum 0 or fp32's least, a real state's (a
    hook's mask by fp32's least, as transformers' are) and not one of no keys (row 4486)."""
    spans = template.spans(3, 0, 1, causal=causal)
    query = jnp.ones((1, 3, 2, 32), jnp.float32)
    empty = jnp.zeros((1, 0, 1, 32), jnp.float32)
    for out in forwards(query, empty, empty, spans):
        np.testing.assert_array_equal(np.asarray(out), 0)
    state = template.Initial(jnp.full((1, 2, 3), peak), jnp.full((1, 2, 3), 2.0),
                             jnp.full((1, 2, 3, 32), 3.0))
    for out in forwards(query, empty, empty, spans, template.Hooks(initial=state)):
        np.testing.assert_array_equal(np.asarray(out), 1.5)


@pytest.mark.parametrize("keys", [8, 128])
def test_an_fp16_backward_keeps_a_gradient_whose_scores_are_large_but_cancel(keys):
    """fp16 values of ±1000 over 8 or 128 equally scored keys, under an output cotangent of 1000: each
    score cotangent, ±1000000 unnormalized, is ±125000 normalized over 8 keys (past fp16's range) and
    ±31250 scaled too, and D is 0, so dQ is 0 in both mainloops, finite."""
    spans = template.spans(keys, keys, 1)
    query = jnp.zeros((1, keys, 1, 16), jnp.float16)
    key = jnp.zeros((1, keys, 1, 16), jnp.float16)
    value = jnp.zeros((1, keys, 1, 16), jnp.float16).at[0, :, 0, 0].set(
        jnp.where(jnp.arange(keys) % 2 == 0, 1000.0, -1000.0).astype(jnp.float16))
    dout = jnp.zeros((1, keys, 1, 16), jnp.float16).at[..., 0].set(1000.0)
    with tuning.pinned({attention_triton.TritonBackward: attention_triton.BackwardTiles(32, 32, 4, 2, 4, 2),
                        attention_triton.TritonForward: attention_triton.Tiles(32, 32, 4, 2)}):
        triton = attention_triton.backward(query, key, value, spans, None, dout, interpret=True)
    portable = attention_portable.backward(attention_portable.Tiles(32, 32, attention_triton.BLOCK), query,
                                           key, value, spans, None, dout)
    for found in (triton, portable):
        np.testing.assert_array_equal(np.asarray(found.query, np.float32), 0)


@pytest.mark.parametrize("natural", [False, True], ids=["default", "natural"])
def test_a_resumed_state_carried_far_is_as_exact_as_the_references(natural):
    """fp32, one query over one key whose logit is 40 to 87 above a resumed state's maximum (0), the
    state's weighted values 2^60 to 2^100 times a normal draw and its denominator 1, the key's value a
    normal draw: the output is the state's share carried over that distance. The factor the state takes
    to the key's maximum keeps the residual of its exponent's conversion to base 2 (`Forward.power`,
    `natural_exp`), so each mainloop holds check 1 against the reference's `exp`, where the hardware's base-2
    exponential of `x * log2(e)` rounded is about `|x|` ulps off. The Triton mainloop compiles on a GPU,
    whose exp2 is the hardware's own; XLA's CPU computes exp2 through exp."""
    spans = template.spans(1, 1, 4)

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 4)
        distance = jax.random.uniform(streams[0], (4, 1, 1, 1), jnp.float32, 40.0, 87.0)
        size = jnp.exp2(jnp.round(jax.random.uniform(streams[1], (4, 1, 1), jnp.float32, 60.0, 100.0)))
        acc = jax.random.normal(streams[2], (4, 1, 1, 8), jnp.float32) * size[..., None]
        value = jax.random.normal(streams[3], (4, 1, 1, 8), jnp.float32)
        return distance, value, acc

    def state(acc):
        return template.Hooks(initial=template.Initial(jnp.zeros((4, 1, 1)), jnp.ones((4, 1, 1)), acc))

    def triton(distance, value, acc):
        from generation_support import interprets

        with tuning.pinned({attention_triton.TritonForward: attention_triton.Tiles(32, 32, 4, 2)}):
            return attention_triton.forward(distance, jnp.ones_like(distance), value, spans, state(acc),
                                            scale=1.0, natural=natural, interpret=interprets())

    def portable(distance, value, acc):
        return attention_portable.xla_mainloop(attention_portable.Tiles(32, 32, attention_triton.BLOCK),
                                               distance, jnp.ones_like(distance), value, spans, state(acc),
                                               scale=1.0, natural=natural)

    def reference(distance, value, acc):
        return template.reference(distance, jnp.ones_like(distance), value, spans, state(acc), scale=1.0)

    for name, ours in (("triton", triton), ("portable", portable)):
        assert_as_exact(jax.jit(ours), jax.jit(reference), draw,
                        f"{name} resumed state carried far {'natural' if natural else 'default'}", seeds=8)


def test_a_padded_calls_padding_rows_stay_finite_and_read_zero():
    """A full bf16 call walked past its queries (`Forward.queries`, a mainloop's padding to whole tiles),
    whose padding rows see no key (`seen`): its plain and anchored training walks, scaled
    (`algebra.SCALED_WALK`), leave every row's output finite and the padding rows' 0."""
    queries, rows, keys, width = 20, 32, 32, 16
    spec = algebra.Forward("full", keys, ids=False, scale=width ** -0.5,
                           headroom=algebra.headroom(jnp.bfloat16), queries=queries)
    streams = jax.random.split(jax.random.key(0), 3)
    query, key, value = (jax.random.normal(stream, (count, width), jnp.float32).astype(jnp.bfloat16)
                         for stream, count in zip(streams, (rows, keys, keys), strict=True))
    coords = algebra.Coords(jnp.arange(rows)[:, None], jnp.arange(keys)[None, :])
    logits, products = algebra.logits_of(spec, jnp.matmul(query, key.T, preferred_element_type=jnp.float32),
                                         coords)

    def dot(a, b):
        return jnp.matmul(a, b, preferred_element_type=jnp.float32)

    def accumulate(acc, scale, parts, value):
        return acc + algebra.summed_products(parts, value, dot)

    keys_of = algebra.Keys(coords, logits, algebra.Operand(value.shape, value.dtype, lambda: value), dot,
                           products=products)
    state = algebra.plain_step(spec, algebra.started(spec, None, rows, width), keys_of)
    arg = algebra.argmax(algebra.no_argmax(rows), logits, coords.k_pos)
    start = algebra.anchored(spec, algebra.started(spec, None, rows, width), arg)
    anchored = algebra.anchored_step(spec, start, keys_of._replace(accumulate=accumulate))[0]
    for walked in (state, anchored):
        out = np.asarray(algebra.finish(spec, walked, initial=False)[0])
        assert np.isfinite(out).all()
        np.testing.assert_array_equal(out[queries:], 0.0)


ANCHORED_SEEDS = 8
"""The anchored training walk's site's declared draws (check 1)."""


@pytest.mark.parametrize("natural", [False, True], ids=["folded", "natural"])
def test_a_training_walk_at_its_anchor_known_is_on_par_with_the_gathering_walk(natural):
    """The training walk at each row's anchor and maximum known before it (`algebra.anchored`, from a walk of
    `argmax` over the logits alone; `anchored_step`), as Mosaic's training forward runs it, its split sums in
    the mainloop's accumulator (`Keys.accumulate`), unscaled, against the step that finds the anchor as it
    walks and gathers the old anchor's value row where it moves (`training_step`, the plain-JAX and Triton
    mainloops'): the same maxima and anchor keys, and its split sums, own weight and row sums on par (check 1
    against their float64 values), over bf16 key tiles whose maximum moves, ties among them."""
    queries, width, tile, tiles = 16, 32, 16, 4
    spec = algebra.Forward("full", tiles * tile, ids=False, scale=1.0, natural=natural)

    def draw(seed):
        rng = np.random.default_rng(seed)
        # Each tile's logits a step above the last's in some rows, so anchors move, ties on a coarse grid.
        logits = (np.round(rng.normal(size=(tiles, queries, tile)) * 2) / 2
                  + np.arange(tiles)[:, None, None] * rng.integers(0, 2, (1, queries, 1)))
        values = rng.normal(size=(tiles * tile, width))
        return jnp.asarray(logits, jnp.float32), jnp.asarray(values, jnp.bfloat16)

    def dot(a, b):
        return jnp.matmul(a, b, preferred_element_type=jnp.promote_types(jnp.result_type(a, b), jnp.float32))

    def keys_at(logits, values, index, accumulate=None):
        positions = algebra.Coords(jnp.arange(queries)[:, None], index * tile + jnp.arange(tile)[None, :])
        value = values[index * tile:(index + 1) * tile]
        values = algebra.Operand(value.shape, value.dtype, lambda: value)
        return algebra.Keys(positions, logits[index], values, dot, accumulate)

    def walk(logits, values, *, anchored: bool):
        nothing = jnp.zeros((queries,), logits.dtype)
        start = algebra.started(spec, None, queries, width)
        start = start._replace(acc=start.acc.astype(logits.dtype), m=start.m.astype(logits.dtype),
                               total=start.total.astype(logits.dtype))
        arg = algebra.Argmax(nothing - jnp.inf, jnp.zeros((queries,), jnp.int32))

        def gathered_rows(key):
            return values[key]

        def accumulated(acc, scale, parts, value):
            assert scale is None
            return acc + algebra.summed_products(parts, value, dot)

        if anchored:
            for index in range(tiles):
                arg = algebra.argmax(arg, logits[index], index * tile + jnp.arange(tile)[None, :])
            carry = algebra.anchored(spec, start, arg)
            for index in range(tiles):
                carry = algebra.anchored_step(spec, carry, keys_at(logits, values, index, accumulated))
        else:
            carry = (start, arg, nothing, nothing)
            for index in range(tiles):
                carry, _ = algebra.training_step(spec, carry, keys_at(logits, values, index), gathered_rows)
        state, arg, own, others_total = carry
        return state.acc, state.total, own, others_total, state.m, arg.peak, arg.key

    def truth(logits, values):
        # The walk's sums in float64, whose arithmetic assumes fp32 (`natural_exp`'s split product): each
        # key's weight against the keys' largest logit, the anchor the first key holding it.
        flat = jnp.moveaxis(logits, 0, 1).reshape(queries, tiles * tile)
        e = (jnp.exp if natural else jnp.exp2)(flat - flat.max(axis=-1, keepdims=True))
        at = jnp.arange(tiles * tile)[None, :] == jnp.argmax(flat, axis=-1)[:, None]
        others = jnp.where(at, 0.0, e)
        return others @ values, e.sum(axis=-1), jnp.where(at, e, 0.0).sum(axis=-1), others.sum(axis=-1)

    anchored, gathered = (jax.jit(functools.partial(walk, anchored=known)) for known in (True, False))
    logits, values = draw(0)
    # The maxima and anchor keys are the logits' own, exact in either walk.
    for mine, theirs in zip(anchored(logits, values)[4:], gathered(logits, values)[4:], strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))
    assert_as_exact(lambda *drawn: anchored(*drawn)[:4], lambda *drawn: gathered(*drawn)[:4], draw,
                    f"anchored training walk {'natural' if natural else 'folded'}", seeds=ANCHORED_SEEDS,
                    truth_fn=truth)


EDGE_SEEDS = {"a small denominator": 256, "a tiny weight over a large state": 8}
"""An edge case's declared check-1 seeds (`_scaled_draw`), sized by `seeds_for` paired on armada; a case
the reference holds exactly (`_accurate_dq`) or a GPU runs takes `GPU_EDGE_SEEDS`."""
GPU_EDGE_SEEDS = 32


def _scaled_draw(query, key, value, dout):
    """Check 1's draws of an edge case: its operands with the values and the output cotangent each scaled by
    one factor drawn in [1, 2), which every quantity linear in them follows and no equality among a value's
    entries, logit or weight moves, so the case stays at its edge at every seed."""
    def draw(seed):
        factors = np.random.default_rng([0xED6E, seed]).uniform(1.0, 2.0, 2)
        return query, key, (value * factors[0]).astype(value.dtype), (dout * factors[1]).astype(dout.dtype)
    return draw


def _reference_dq(spans, hooks, scale):
    """The reference's dQ of a draw (`template.reference`), the state's hooks in the operands' dtype."""
    def dq(query, key, value, dout):
        def attend(q, k, v):
            given = jax.tree.map(lambda x: x.astype(q.dtype) if isinstance(x, jax.Array) else x, hooks)
            return template.reference(q, k, v, spans, given, scale=scale)
        return jax.vjp(attend, query, key, value)[1](dout)[0]
    return dq


def _accurate_dq(query, key, value, spans, hooks, dout, scale, name):
    """The accurate form's dQ (`natural=True, accurate=True`: the keyed sums, each factor's mantissa and
    exponent apart, `gradient.dq_finish`) on the Triton mainloop interpreted and the plain-JAX one: finite,
    and each on par with the reference's own fp32 dQ over the case's draws (`_scaled_draw`, check 1, the
    truth its float64 run); where the reference's is float64's exactly, which check 1 cannot weigh, each
    float64's exactly too. The Triton mainloop's first draw's dQ and float64's."""
    tiles = {"block_q": 32, "block_k": 32, "pad": attention_triton.BLOCK}
    form = {"scale": scale, "natural": True, "accurate": True}

    def triton(query, key, value, dout):
        with tuning.pinned({attention_triton.TritonBackward: joint(TILES[1])}):
            return attention_triton.backward(query, key, value, spans, hooks, dout, interpret=True,
                                             **form).query

    def portable(query, key, value, dout):
        return attention_portable.backward(attention_portable.Tiles(**tiles), query, key, value, spans, hooks,
                                           dout, **form).query

    draw, reference = _scaled_draw(query, key, value, dout), _reference_dq(spans, hooks, scale)
    found = np.asarray(triton(*draw(0)))
    assert np.isfinite(found).all(), name
    theirs = np.asarray(jax.jit(reference)(*draw(0)))
    with jax.enable_x64(new_val=True):
        want = np.asarray(reference(*(jnp.asarray(x, jnp.float64) for x in draw(0))))
    if np.array_equal(theirs, want):
        for arm, ours in (("triton", found), ("portable", np.asarray(portable(*draw(0))))):
            np.testing.assert_array_equal(ours, want, err_msg=f"{name}, {arm}")
    else:
        for arm, run in (("triton", triton), ("portable", portable)):
            assert_as_exact(run, reference, draw, f"{name}, {arm}",
                            seeds=EDGE_SEEDS.get(name, GPU_EDGE_SEEDS))
    return found, want


@pytest.mark.parametrize("scale, slope, size", [(2.0, None, 2e38), (1.0, 2.0, 2e38), (2.0, 1.7e38, 0.25)],
                         ids=["scale-2", "slope-2", "slope-1.7e38"])
def test_a_querys_gradient_over_keys_near_fp32s_largest_is_finite_at_any_scale_and_slope(scale, slope, size):
    """One query of zeros over two equal keys at equal logits (each weighs 1/2) under a scale and a score
    hook's slope: the query's gradient is the cotangents' difference times the keys, 0, and D's refinement 0,
    so the accurate form's dQ is exactly 0 in both mainloops, as float64's
    (`attention_gradient.DqSums.keyed`): keys near fp32's largest at a scale or a slope of 2, whose sum under
    coefficients summing to 2 would overflow, and small keys under a score whose derivative, the slope times
    the scale, is fp32's largest, whose coefficients' magnitudes would (held as mantissas and exponents,
    `keyed_shift`). A derivative past fp32's largest is no fp32 number: XLA's compiled arithmetic forms it
    whole in the logits themselves (`template.scores` is NaN there), so no form of the backward is asked of
    it. The slope is a head's parameter, traced as a learned slope is."""
    query = jnp.zeros((1, 1, 1, 16), jnp.float32)
    key = jnp.zeros((1, 2, 1, 16), jnp.float32).at[:, :, :, 0].set(size)
    # Equal values, so the score cotangents are exactly 0 and dQ's own sum is 0 on any accumulation: the
    # test holds the weights' correction (`keyed`) alone.
    value = jnp.zeros((1, 2, 1, 16), jnp.float32).at[..., 0].set(1.0)
    dout = jnp.zeros((1, 1, 1, 16), jnp.float32).at[..., 0].set(1.0)
    spans = template.spans(1, 2, 1)
    hooks = template.Hooks() if slope is None else template.Hooks(
        score=Hook(lambda s, q_pos, k_pos, slope: slope * s,
                   (Side(jnp.full((1,), slope, jnp.float32), template.Kind.HEAD),)))
    found, want = _accurate_dq(query, key, value, spans, hooks, dout, scale, f"keys of {size}")
    np.testing.assert_array_equal(found, 0.0)
    np.testing.assert_array_equal(want, 0.0)


def test_a_quotient_below_the_least_normal_is_correctly_rounded_on_a_flushing_cpu():
    """`algebra.quotient` on XLA's CPU, which flushes a subnormal result (row 6302's finish): weighted values
    across fp32's subnormals and least normals over totals from 1 to 3 * 2^121, each quotient it raises (its
    weighted value over 124 binades under its total) bitwise the correctly rounded fp32 of its exact ratio,
    the constructed tie `0x00c00002 / 3` among them (a second rounding's one-ulp miss), and every other one
    bitwise XLA's own division."""
    values = edge_values(np.float32)
    totals = np.asarray([1.0, 3.0, 7.0, 2.0 ** 20 + 1, 2.0 ** 60, 3.0 * 2.0 ** 121], np.float32)
    acc = np.concatenate([values, np.asarray([0x00C00002], np.uint32).view(np.float32)])
    rows = np.broadcast_to(acc, (len(totals), len(acc)))
    on_cpu = jax.devices("cpu")[0]
    arguments = (jax.device_put(rows, on_cpu), jax.device_put(totals, on_cpu))

    def divided(acc, total):
        return algebra.quotient(lambda held: held / total[:, None], acc, total)

    found = np.asarray(jax.jit(divided)(*arguments))
    plain = np.asarray(jax.jit(lambda acc, total: acc / total[:, None])(*arguments))
    # A ratio of 24-bit significands lies over 2^-49 off any fp32 midpoint, so its float64 rounding rounds
    # to fp32 as the exact ratio does.
    exact = (rows.astype(np.float64) / totals[:, None].astype(np.float64)).astype(np.float32)
    raised = (rows != 0) & (np.frexp(rows)[1] - np.frexp(totals)[1][:, None] < -124)
    np.testing.assert_array_equal(found[raised].view(np.uint32), exact[raised].view(np.uint32))
    np.testing.assert_array_equal(found[~raised].view(np.uint32), plain[~raised].view(np.uint32))


LARGEST = float(np.finfo(np.float32).max)


def _finished_merged_output(outputs, maxima, totals):
    """Finished slices of one row each, their outputs, maxima (natural units) and denominators, merged as a
    decode step's slices merge (`algebra.finished_merged`) and finished normalized: the merged output."""
    spec = algebra.finished_form(algebra.Forward("full", 3, ids=False, scale=1.0, natural=True))
    count = len(outputs)
    states = [algebra.slice_state(spec, jnp.full((1, 1), outputs[i], jnp.float32),
                                  jnp.full((1,), maxima[i], jnp.float32),
                                  jnp.full((1,), totals[i], jnp.float32))
              for i in range(count)]
    stacked = algebra.Partial(*(jnp.stack(parts) for parts in zip(*(state[:3] for state in states),
                                                                    strict=True)))
    return algebra.finish(spec, algebra.finished_merged(spec, stacked, axis=0), initial=True,
                          normalized=True)[0]


CANCELLING_SEEDS = 16
"""The cancelling merge's declared draws (check 1)."""


def test_slices_that_cancel_near_fp32s_largest_merge_on_par_beside_a_least_normal_one():
    """Three finished slices of equal mass merged (`algebra.finished_merged`): two of outputs near +-2^127
    that cancel and one whose share of its output is near fp32's least normal, so the merged output is that
    third slice's share: on par with the plain fp32 convex combination against float64 (check 1). Summing
    the whole combination at half its size, as the largest outputs' terms are summed, would drop the third's
    last bits below the normal range (0 where the truth is 2^-126); summing the large terms' products
    unrounded, as a compiled sum did, left one product's rounding (3.6e30, row 6909)."""

    @_reaches_subnormals
    def draw(seed):
        streams = jax.random.split(jax.random.key(seed), 2)
        large = 2.0 ** 127 * (1 + jax.random.uniform(streams[0], (), jnp.float32))
        tiny = 3.0 * 2.0 ** -126 * (1 + jax.random.uniform(streams[1], (), jnp.float32))
        return jnp.stack([large, -large, tiny]).astype(jnp.float32), jnp.ones(3, jnp.float32)

    def merged(outputs, totals):
        return _finished_merged_output(outputs, jnp.zeros(3), totals)

    def plain(outputs, totals):
        return jnp.sum(totals / jnp.sum(totals) * outputs)[None, None]

    _on_par_jitted_and_op_by_op(merged, plain, draw, "slices cancelling beside a least normal one",
                                seeds=CANCELLING_SEEDS)


def _masses_past_fp32s_largest(seed):
    """Sixteen slices of masses near 2^124, whose total passes fp32's largest, under outputs near 1 and 2 by
    turns: a mean near 1.5, which shares formed over the total mass made 0 (their denominator inf). Each
    mass's reciprocal is normal, as XLA:CPU divides by a broadcast through its reciprocal (`_shares`)."""
    streams = jax.random.split(jax.random.key(seed), 2)
    totals = 2.0 ** 124 * (1 + 0.5 * jax.random.uniform(streams[0], (16,), jnp.float32))
    outputs = jnp.asarray([1.0, 2.0] * 8, jnp.float32) * (1 + 0.25 * jax.random.uniform(streams[1], (16,)))
    return outputs.astype(jnp.float32), totals


def _reaches_subnormals(draw):
    """`draw`, marked as one whose arithmetic reaches fp32's subnormals (`_on_par_jitted_and_op_by_op`)."""
    draw.reaches_subnormals = True
    return draw


@_reaches_subnormals
def _masses_near_fp32s_largest(seed):
    """Two slices of masses from 2^126 to 2^127 under outputs near 1: shares over the largest, which XLA:CPU
    divides by through its reciprocal, there below fp32's least normal (row 6904; the base review of
    7746edbd6, F1: masses of 2^127 merged to 0 where the mean is 1)."""
    streams = jax.random.split(jax.random.key(seed), 2)
    totals = 2.0 ** 126 * (1 + jax.random.uniform(streams[0], (2,), jnp.float32))
    outputs = 1 + 0.25 * jax.random.uniform(streams[1], (2,), jnp.float32)
    return outputs.astype(jnp.float32), totals.astype(jnp.float32)


def _scaled_masses(totals, *others):
    """`totals` and `others` scaled exactly (`jnp.ldexp`) by the power of two that takes the largest of
    `totals` into [1/2, 1): a reference's shares that divide by no mass, as XLA:CPU divides by a broadcast
    through its reciprocal (openxla/xla#51148), past 2^126 below fp32's least normal, even op by op (a
    jnp division is a program of its own)."""
    exponent = jnp.frexp(jnp.max(totals))[1]
    return tuple(jnp.ldexp(x, -exponent) for x in (totals, *others))


def _op_by_op(fn):
    """`fn` traced once per input signature and evaluated primitive-by-primitive (`eval_jaxpr`): keeps
    XLA:CPU's per-primitive fp32 subnormal handling (row 4023) without re-tracing `jax.jvp` or `jax.grad` in
    Python on every seed (row 10669)."""
    from jax.core import eval_jaxpr

    traced = {}

    def run(*inputs):
        leaves, treedef = jax.tree.flatten(inputs)
        key = (treedef, tuple((np.shape(x), jnp.result_type(x)) for x in leaves))
        if key not in traced:
            closed, shapes = jax.make_jaxpr(fn, return_shape=True)(*inputs)
            traced[key] = (closed.jaxpr, closed.consts, jax.tree.structure(shapes))
        jaxpr, consts, out_tree = traced[key]
        return jax.tree.unflatten(out_tree, eval_jaxpr(jaxpr, consts, *leaves))

    return run


def _on_par_jitted_and_op_by_op(ours, reference, draw, label: str, *, seeds: int,
                                run: str | None = None) -> None:
    """`ours` on par with `reference` against float64 (check 1), jitted and as written: its compiler
    rewrites a quotient divided again into one over the divisors' product, a division by a broadcast into a
    product with its reciprocal and a sum of products into one of unrounded products, so each order is held
    as written and as compiled. As written is op by op (`as_given`, which the gate runs uncompiled) where the
    draw reaches fp32's subnormals (`_reaches_subnormals`), which XLA's CPU keeps one primitive at a time and
    flushes in a compiled program (row 4023), traced once per signature (`_op_by_op`, row 10669); compiled
    with no rewrite, its products held from any fused multiply-add (`arm_arithmetic.as_written`,
    `products_held`, its own program run as given) for every other draw, where op by op compiled each
    primitive of the merge's windows apart (the cotangent cell 6.81 GiB op by op, 1.28 jitted). The reference
    runs op by op, so none of those rewrites reaches the bar it sets (row 6909: a compiled reference summing
    products shared Dew's error)."""
    reaches = getattr(draw, "reaches_subnormals", False)
    written = as_given(_op_by_op(ours) if reaches
                       else jax.jit(products_held(ours), compiler_options=as_written()))
    for program, mode in ((jax.jit(ours), "jitted"), (written, "as written")):
        if run is None or run == mode:
            assert_as_exact(program, as_given(reference), draw, f"{label} {mode}", seeds=seeds)


DERIVATIVE_SEEDS = 256
"""The merge derivative's sites' declared draws (check 1), each sized by `seeds_for` paired on armada."""


def _opposite_near_largest(seed):
    """Two slices of outputs of opposite signs within a factor 2 of fp32's largest, denominators 1 to 4."""
    streams = jax.random.split(jax.random.key(seed), 3)
    sizes = LARGEST * (1 - 0.5 * jax.random.uniform(streams[0], (2,), jnp.float32))
    totals = 1 + 3 * jax.random.uniform(streams[1], (2,), jnp.float32)
    return (sizes * jnp.asarray([1.0, -1.0], jnp.float32)).astype(jnp.float32), totals


@_reaches_subnormals
def _cancelling_beside_least_normal(seed):
    """Two slices of outputs near +-2^127 that cancel beside one whose output is near fp32's least normal."""
    streams = jax.random.split(jax.random.key(seed), 3)
    large = 2.0 ** 127 * (1 + jax.random.uniform(streams[0], (), jnp.float32))
    tiny = 3.0 * 2.0 ** -126 * (1 + jax.random.uniform(streams[1], (), jnp.float32))
    totals = 1 + jax.random.uniform(streams[2], (3,), jnp.float32)
    return jnp.stack([large, -large, tiny]).astype(jnp.float32), totals


def _subunit_masses_of_alternate_signs(seed):
    """Eight slices of outputs of alternate signs near 2^127, denominators near 1/8: a mean near zero over a
    total mass near 1, its derivatives near 2^127, where a gap over the largest mass alone reached 2^129
    (row 6886)."""
    streams = jax.random.split(jax.random.key(seed), 2)
    sizes = 2.0 ** 127 * (1 + 0.25 * jax.random.uniform(streams[0], (8,), jnp.float32))
    totals = 0.125 * (1 + 0.25 * jax.random.uniform(streams[1], (8,), jnp.float32))
    return (sizes * jnp.asarray([1.0, -1.0] * 4, jnp.float32)).astype(jnp.float32), totals


@_reaches_subnormals
def _subunit_masses_near_least_normal(seed):
    """Two slices of outputs of opposite signs near fp32's least normal, denominators near 1/8: a mean near
    zero over a total mass near 1/4, its derivatives near 6 x 2^-126, where a gap over the summed count
    first fell into the subnormals a CPU flushes (row 6894)."""
    streams = jax.random.split(jax.random.key(seed), 2)
    sizes = 1.5 * 2.0 ** -126 * (1 + 0.25 * jax.random.uniform(streams[0], (2,), jnp.float32))
    totals = 0.125 * (1 + 0.25 * jax.random.uniform(streams[1], (2,), jnp.float32))
    return (sizes * jnp.asarray([1.0, -1.0], jnp.float32)).astype(jnp.float32), totals


ALONG_SEEDS = 512
"""The merge derivative's forward sites' declared draws (check 1), each sized by `seeds_for` paired on
armada."""


def _subunit_masses_under_large_outputs(seed):
    """Two slices of masses near 2^-20 under outputs of opposite signs near 2^120: coefficients (o - out) / W
    near 2^139, past fp32's largest, where the derivative along masses near theirs is near 2^116."""
    streams = jax.random.split(jax.random.key(seed), 2)
    sizes = 2.0 ** 120 * (1 + 0.25 * jax.random.uniform(streams[0], (2,), jnp.float32))
    totals = 2.0 ** -20 * (1 + 0.25 * jax.random.uniform(streams[1], (2,), jnp.float32))
    return (sizes * jnp.asarray([1.0, -1.0], jnp.float32)).astype(jnp.float32), totals


@pytest.mark.parametrize("draw", [_opposite_near_largest, _cancelling_beside_least_normal,
                                  _subunit_masses_of_alternate_signs, _subunit_masses_near_least_normal],
                         ids=["opposite-near-largest", "cancelling-beside-least-normal",
                              "subunit-masses-of-alternate-signs", "subunit-masses-near-least-normal"])
def test_the_merges_derivative_as_to_its_denominators_is_on_par(draw):
    """The derivative of finished slices' merge (`algebra.finished_merged`, at one maximum) as to each
    slice's denominator, (o_j - out) / T, on par with the mean's own derivative formed in fp32 as
    o_j / T - out / T against float64 (check 1): slices of opposite signs near fp32's largest, whose sum's
    reverse pass overflowed (L/8 returned as inf, row 6827), slices cancelling near 2^127 beside a
    least-normal one, whose gaps halved would lose its bits, and eight of subunit masses under outputs of
    alternate signs near 2^127, whose gaps over the largest mass passed fp32 before their sum (row 6886),
    and two of subunit masses under outputs near fp32's least normal, whose gaps over the summed count first
    flushed to zero (row 6894)."""

    def ours(outputs, totals):
        return jax.grad(lambda each: _finished_merged_output(outputs, jnp.zeros_like(totals), each).sum())(
            totals)

    def reference(outputs, totals):
        total = jnp.sum(totals)
        return outputs / total - jnp.sum(totals / total * outputs) / total

    _on_par_jitted_and_op_by_op(ours, reference, draw, f"the merge's derivative, {draw.__name__}",
                                seeds=DERIVATIVE_SEEDS)


@pytest.mark.parametrize("run", ["jitted", "as written"])
@pytest.mark.parametrize("draw", [_opposite_near_largest, _subunit_masses_of_alternate_signs,
                                  _subunit_masses_under_large_outputs, _masses_past_fp32s_largest,
                                  _masses_near_fp32s_largest],
                         ids=["opposite-near-largest", "subunit-masses-of-alternate-signs",
                              "subunit-masses-under-large-outputs", "masses-past-fp32s-largest",
                              "masses-near-fp32s-largest"])
def test_the_merges_derivative_along_its_denominators_is_on_par(draw, run):
    """The derivative of finished slices' merge (`algebra.finished_merged`, at one maximum) along its
    denominators, every other one's direction an eighth of it, on par with the mean's own formed in fp32 as
    (sum(d o / L) - out sum(d / L)) over the masses' sum over L, a power of two near their largest
    (`_scaled_masses`), against float64 (check 1): the reverse pass's sites whose outputs reach `HALVED`
    (row 6827, 6886), outputs near 2^120 over masses near 2^-20, whose coefficients passed fp32 where the
    derivative did not (NaN where it is near 2^116, row 6905), and masses near and past fp32's largest
    (row 6904)."""

    def along(totals):
        return totals * (0.125 * (jnp.arange(totals.shape[0]) % 2 == 0))

    def ours(outputs, totals):
        return jax.jvp(lambda each: _finished_merged_output(outputs, jnp.zeros_like(totals), each), (totals,),
                       (along(totals),))[1]

    def reference(outputs, totals):
        shares, directions = _scaled_masses(totals, along(totals))
        out = jnp.sum(shares * outputs) / jnp.sum(shares)
        return ((jnp.sum(directions * outputs) - out * jnp.sum(directions)) / jnp.sum(shares))[None, None]

    _on_par_jitted_and_op_by_op(ours, reference, draw, f"the merge's derivative along, {draw.__name__}",
                                seeds=ALONG_SEEDS, run=run)


def _opposite_near_largest_over_unequal_masses(seed):
    """Two slices of outputs of opposite signs within a quarter of fp32's largest, masses near 1 and 1/4:
    the second's mass coefficient (o - out) / W near -1.28 times fp32's largest, past it."""
    streams = jax.random.split(jax.random.key(seed), 2)
    sizes = LARGEST * (1 - 0.25 * jax.random.uniform(streams[0], (2,), jnp.float32))
    totals = jnp.asarray([1.0, 0.25], jnp.float32) * (1 + 0.25 * jax.random.uniform(streams[1], (2,)))
    return (sizes * jnp.asarray([1.0, -1.0], jnp.float32)).astype(jnp.float32), totals.astype(jnp.float32)


def _along_one_to_two(draw):
    """`draw`'s slices with directions from 1 to 2 along their outputs."""
    def drawn(seed):
        outputs, totals = draw(seed)
        return outputs, totals, jnp.linspace(1.0, 2.0, outputs.shape[0], dtype=jnp.float32)

    drawn.__name__ = draw.__name__
    return drawn


@_reaches_subnormals
def _tiny_and_huge_masses_along_the_tiny(seed):
    """Two slices of masses near 2^-100 and 2^100 under outputs near 0, a direction near 2^100 along the
    first's output: its share near 2^-200, past fp32's least subnormal, where its term is near 2^-100 (the
    base review of 6f09a9627, F1: 0 where it is 2^-100)."""
    streams = jax.random.split(jax.random.key(seed), 3)
    totals = jnp.asarray([2.0 ** -100, 2.0 ** 100], jnp.float32) * (1 + jax.random.uniform(streams[0], (2,)))
    outputs = jax.random.uniform(streams[1], (2,), jnp.float32, -1.0, 1.0)
    first = 2.0 ** 100 * (1 + jax.random.uniform(streams[2], ()))
    return outputs, totals.astype(jnp.float32), jnp.zeros(2, jnp.float32).at[0].set(first)


@pytest.mark.parametrize("run", ["jitted", "as written"])
@pytest.mark.parametrize("draw", [_along_one_to_two(_opposite_near_largest_over_unequal_masses),
                                  _along_one_to_two(_subunit_masses_of_alternate_signs),
                                  _tiny_and_huge_masses_along_the_tiny],
                         ids=["opposite-near-largest-over-unequal-masses",
                              "subunit-masses-of-alternate-signs", "tiny-and-huge-masses-along-the-tiny"])
def test_the_merges_derivative_along_its_outputs_is_on_par(draw, run):
    """The derivative of finished slices' merge (`algebra.finished_merged`, at one maximum) along drawn
    directions of its outputs alone, on par with sum(w d) / sum(w) formed in fp32, against float64 (check
    1): its masses' tangents inactive form no term, where a zero times a mass coefficient past fp32's
    largest was NaN (the base review of 7746edbd6, F2: NaN where the derivative is 1), and a share below
    fp32's least subnormal is never formed where its term is normal (the base review of 6f09a9627, F1)."""

    def ours(outputs, totals, direction):
        return jax.jvp(lambda each: _finished_merged_output(each, jnp.zeros_like(totals), totals), (outputs,),
                       (direction,))[1]

    def reference(outputs, totals, direction):
        return (jnp.sum(totals * direction) / jnp.sum(totals))[None, None]

    _on_par_jitted_and_op_by_op(ours, reference, draw,
                                f"the merge's derivative along its outputs, {draw.__name__}",
                                seeds=ALONG_SEEDS, run=run)


MERGE_EDGE_SEEDS = 512
"""The merge derivative's and the decode merge's sites at fp32's edges' declared draws (check 1), each sized
by `seeds_for` paired on armada."""


SECOND_ORDER_SEEDS = 256
"""The merge's mixed second derivative's declared draws (check 1), sized by `seeds_for` paired on armada:
each order's two jvps over its draws pass the 120 s group target at the first-order sites' 512."""


def _equal_outputs_along_large_directions(seed):
    """Two slices of masses near 1 under equal outputs near 0 (a zero gap), masses along [2^60, 0] and outputs
    along [2^67, 0]: their mixed second derivative near 2^125, which a written chain's autodiff through
    `jnp.frexp` at the zero gap passed fp32's largest before its 2^-3 (the base review of 67b7edd06, F1:
    inf where it is 2^125)."""
    streams = jax.random.split(jax.random.key(seed), 4)
    totals = 1 + 0.25 * jax.random.uniform(streams[0], (2,), jnp.float32)
    outputs = jnp.full(2, jax.random.uniform(streams[1], (), jnp.float32, -1.0, 1.0))
    masses = jnp.zeros(2, jnp.float32).at[0].set(2.0 ** 60 * (1 + jax.random.uniform(streams[2], ())))
    along = jnp.zeros(2, jnp.float32).at[0].set(2.0 ** 67 * (1 + jax.random.uniform(streams[3], ())))
    return outputs, totals.astype(jnp.float32), masses, along


@_reaches_subnormals
def _a_subnormal_gap_along_units(seed):
    """Two slices of masses near 1 under outputs 0 and a subnormal near 2^-130, masses along [1, 0] and
    outputs along [0, 1]: a gap below fp32's least normal, where autodiff of `jnp.frexp` multiplied by
    2^-e = inf (train 934's review: NaN where the mixed second derivative is near -1/4)."""
    streams = jax.random.split(jax.random.key(seed), 4)
    totals = 1 + 0.25 * jax.random.uniform(streams[0], (2,), jnp.float32)
    outputs = jnp.zeros(2, jnp.float32).at[1].set(2.0 ** -130 * (1 + jax.random.uniform(streams[1], ())))
    masses = jnp.zeros(2, jnp.float32).at[0].set(1 + jax.random.uniform(streams[2], ()))
    along = jnp.zeros(2, jnp.float32).at[1].set(1 + jax.random.uniform(streams[3], ()))
    return outputs, totals.astype(jnp.float32), masses, along


@pytest.mark.parametrize("run", ["jitted", "as written"])
@pytest.mark.parametrize("draw", [_equal_outputs_along_large_directions, _a_subnormal_gap_along_units],
                         ids=["equal-outputs-along-large-directions", "a-subnormal-gap-along-units"])
def test_the_merges_mixed_second_derivative_is_on_par(draw, run):
    """The mixed second derivative of finished slices' merge (`algebra.finished_merged`, at one maximum) along
    drawn directions of its masses and its outputs, in both orders, on par with sum(dw (do - d out)) / W
    formed in fp32 over the masses' power of two (`_scaled_masses`), d out = sum(w do) / W, against float64
    (check 1): every order of the mean's derivative holds as its first does (the base review of 67b7edd06,
    F1: inf where it is 2^125; train 934's review: NaN at a subnormal gap where it is near -1/4)."""

    def ours(outputs, totals, masses, along):
        def merged(outputs, totals):
            return _finished_merged_output(outputs, jnp.zeros_like(totals), totals)

        masses_then_outputs = jax.jvp(lambda o: jax.jvp(lambda w: merged(o, w), (totals,), (masses,))[1],
                                      (outputs,), (along,))[1]
        outputs_then_masses = jax.jvp(lambda w: jax.jvp(lambda o: merged(o, w), (outputs,), (along,))[1],
                                      (totals,), (masses,))[1]
        return jnp.stack([masses_then_outputs, outputs_then_masses]).reshape(1, 2)

    def reference(outputs, totals, masses, along):
        shares, moved = _scaled_masses(totals, masses)
        moving = jnp.sum(shares * along) / jnp.sum(shares)
        second = jnp.sum(moved * (along - moving)) / jnp.sum(shares)
        return jnp.stack([second, second]).reshape(1, 2)

    _on_par_jitted_and_op_by_op(ours, reference, draw,
                                f"the merge's mixed second derivative, {draw.__name__}",
                                seeds=SECOND_ORDER_SEEDS, run=run)


def _unit_masses_along_two(seed):
    """Eight slices of masses near 1 under outputs of alternate signs near 1.8 x 2^127, the first mass's
    tangent near 2: a term near 7.7e37, which a chain doubling the tangent before its quotient passed."""
    streams = jax.random.split(jax.random.key(seed), 3)
    totals = 1 + 0.25 * jax.random.uniform(streams[0], (8,), jnp.float32)
    sizes = 1.8 * 2.0 ** 127 * (1 - 0.1 * jax.random.uniform(streams[1], (8,), jnp.float32))
    direction = jnp.zeros(8, jnp.float32).at[0].set(2 * (1 + 0.25 * jax.random.uniform(streams[2], ())))
    return (sizes * jnp.asarray([1.0, -1.0] * 4, jnp.float32)).astype(jnp.float32), totals, direction


def _masses_past_2_127_along_their_own(seed):
    """Two slices of masses near 1.5 x 2^127 under outputs of opposite signs near 0.9 x 2^127, their tangents
    near their own masses: a doubled tangent passed fp32's largest (NaN where the derivative is near 0)."""
    streams = jax.random.split(jax.random.key(seed), 3)
    totals = 1.5 * 2.0 ** 127 * (1 - 0.1 * jax.random.uniform(streams[0], (2,), jnp.float32))
    sizes = 0.9 * 2.0 ** 127 * (1 - 0.1 * jax.random.uniform(streams[1], (2,), jnp.float32))
    direction = totals * (1 - 0.5 * jax.random.uniform(streams[2], (2,), jnp.float32))
    return (sizes * jnp.asarray([1.0, -1.0], jnp.float32)).astype(jnp.float32), totals, direction


@_reaches_subnormals
def _masses_near_2_126_along_least_normal(seed):
    """Two slices of masses near 1.5 x 2^126 under outputs of opposite signs near 1.8 x 2^127, the first
    mass's tangent near 2^-125: a term near 2.8e-38, which a quotient on the way flushed."""
    streams = jax.random.split(jax.random.key(seed), 3)
    totals = 1.5 * 2.0 ** 126 * (1 + 0.25 * jax.random.uniform(streams[0], (2,), jnp.float32))
    sizes = 1.8 * 2.0 ** 127 * (1 - 0.1 * jax.random.uniform(streams[1], (2,), jnp.float32))
    direction = jnp.zeros(2, jnp.float32).at[0].set(2.0 ** -125 * (1 + jax.random.uniform(streams[2], ())))
    return (sizes * jnp.asarray([1.0, -1.0], jnp.float32)).astype(jnp.float32), totals, direction


def _unit_masses_under_small_outputs_along_2_127(seed):
    """Two slices of masses near 1 under outputs near 2 and -2, the first mass's tangent near 2^127: a term
    near it, which a chain doubling the tangent before halving it passed fp32's largest with (the base
    review of 405c2e725)."""
    streams = jax.random.split(jax.random.key(seed), 3)
    totals = 1 + 0.25 * jax.random.uniform(streams[0], (2,), jnp.float32)
    sizes = 2 * (1 + 0.1 * jax.random.uniform(streams[1], (2,), jnp.float32))
    first = 2.0 ** 127 * (1 + 0.4 * jax.random.uniform(streams[2], ()))
    direction = jnp.zeros(2, jnp.float32).at[0].set(first)
    return (sizes * jnp.asarray([1.0, -1.0], jnp.float32)).astype(jnp.float32), totals, direction


def _halves_over_masses(outputs, totals):
    """`(o - out) / 2` over the masses' power of two (`_scaled_masses`), the scaled masses' sum, and the
    power's exponent: a reference's gaps, neither past fp32 nor flushed at these sites."""
    exponent = jnp.frexp(jnp.max(totals))[1]
    shares = jnp.ldexp(totals, -exponent)
    summed = jnp.sum(shares)
    out = jnp.sum(shares * outputs) / summed
    return jnp.ldexp(outputs * 0.5 - out * 0.5, -exponent), summed


@pytest.mark.parametrize("run", ["jitted", "as written"])
@pytest.mark.parametrize("draw", [_unit_masses_along_two, _masses_past_2_127_along_their_own,
                                  _masses_near_2_126_along_least_normal,
                                  _unit_masses_under_small_outputs_along_2_127],
                         ids=["unit-masses-along-two", "masses-past-2^127-along-their-own",
                              "masses-near-2^126-along-least-normal",
                              "unit-masses-under-small-outputs-along-2^127"])
def test_the_merges_derivative_along_drawn_directions_is_on_par(draw, run):
    """The derivative of finished slices' merge (`algebra.finished_merged`, at one maximum) along drawn
    tangents of its denominators, on par with sum(d (o - out)) / W formed in fp32 over the masses' power
    of two and the tangents' own, exactly (`_halves_over_masses`), against float64 (check 1): a forward
    pass whose terms are finite where a chain's intermediate overflowed or flushed (train 931's review:
    inf where it is 7.7e37, NaN where it is near 0, 0 where it is 2.8e-38; the base review of 405c2e725:
    inf where it is 2^127)."""

    def ours(outputs, totals, direction):
        return jax.jvp(lambda each: _finished_merged_output(outputs, jnp.zeros_like(totals), each), (totals,),
                       (direction,))[1]

    def reference(outputs, totals, direction):
        halves, summed = _halves_over_masses(outputs, totals)
        exponent = jnp.frexp(jnp.max(jnp.abs(direction)))[1]
        return jnp.ldexp(jnp.sum(jnp.ldexp(direction, -exponent) * halves) / summed * 2, exponent)[None, None]

    _on_par_jitted_and_op_by_op(ours, reference, draw,
                                f"the merge's derivative along drawn directions, {draw.__name__}",
                                seeds=MERGE_EDGE_SEEDS, run=run)


def _equal_outputs_over_small_masses_under_a_large_cotangent(seed):
    """Two slices of masses near 2^-40 under equal outputs (a zero gap) and a cotangent near 2^100: the
    masses' gradients 0, the outputs' near 2^99, where a zero gap's growing exponent met the cotangent
    before its zero in the transposed chain (the base review of 826882bbf: NaN where the gradient is 0)."""
    streams = jax.random.split(jax.random.key(seed), 3)
    totals = 2.0 ** -40 * (1 + jax.random.uniform(streams[0], (2,), jnp.float32))
    outputs = jnp.full(2, jax.random.uniform(streams[1], (), jnp.float32, -1.0, 1.0))
    cotangent = 2.0 ** 100 * (1 + jax.random.uniform(streams[2], (), jnp.float32))
    return outputs, totals.astype(jnp.float32), cotangent


def test_the_merges_gradients_over_equal_outputs_are_on_par():
    """The reverse pass of finished slices' merge (`algebra.finished_merged`, at one maximum) as to its
    denominators and its outputs under a drawn cotangent, on par with c (o - out) / W and c w / W formed in
    fp32 over the masses' power of two, against float64 (check 1): a zero gap's term 0 however large the
    cotangent (the base review of 826882bbf)."""

    def ours(outputs, totals, cotangent):
        out, pull = jax.vjp(lambda o, w: _finished_merged_output(o, jnp.zeros_like(w), w), outputs, totals)
        d_outputs, d_masses = pull(jnp.full_like(out, cotangent))
        return jnp.concatenate([d_masses, d_outputs.reshape(-1)]).reshape(1, -1)

    def reference(outputs, totals, cotangent):
        exponent = jnp.frexp(jnp.max(totals))[1]
        shares = jnp.ldexp(totals, -exponent)
        summed = jnp.sum(shares)
        out = jnp.sum(shares * outputs) / summed
        d_masses = jnp.ldexp(cotangent * (outputs - out) / summed, -exponent)
        return jnp.concatenate([d_masses, cotangent * shares / summed]).reshape(1, -1)

    _on_par_jitted_and_op_by_op(ours, reference, _equal_outputs_over_small_masses_under_a_large_cotangent,
                                "the merge's gradients over equal outputs", seeds=MERGE_EDGE_SEEDS)


def _zero_gap(seed):
    """Two slices of drawn masses under equal outputs (a zero gap), drawn directions and a cotangent: train
    943's review's first input, where a jvp of the gradient was 2 where it is 1/4."""
    streams = jax.random.split(jax.random.key(seed), 5)
    totals = 1 + 0.25 * jax.random.uniform(streams[0], (2,), jnp.float32)
    outputs = jnp.full(2, jax.random.uniform(streams[1], (), jnp.float32, -1.0, 1.0))
    return (outputs, totals, jax.random.normal(streams[2], (2,)), jax.random.normal(streams[3], (2,)),
            jax.random.normal(streams[4], ()))


def _zero_mass(seed):
    """A slice of a drawn mass beside one of none (its weight 0), drawn outputs, directions and a cotangent:
    the review's second input, -1, 4 where it is -1, 1 (row 7124: a slice of zero total moves the mean along
    its own total by its gap)."""
    streams = jax.random.split(jax.random.key(seed), 5)
    totals = jnp.zeros(2, jnp.float32).at[0].set(1 + 0.25 * jax.random.uniform(streams[0], ()))
    outputs = jax.random.uniform(streams[1], (2,), jnp.float32, -1.0, 1.0)
    return (outputs, totals, jax.random.normal(streams[2], (2,)), jax.random.normal(streams[3], (2,)),
            jax.random.normal(streams[4], ()))


@_reaches_subnormals
def _subnormal_gap(seed):
    """Two slices of drawn masses under outputs 0 and a subnormal near 2^-130, drawn directions and a
    cotangent: the review's third input, inf where it is finite."""
    streams = jax.random.split(jax.random.key(seed), 5)
    totals = 1 + 0.25 * jax.random.uniform(streams[0], (2,), jnp.float32)
    outputs = jnp.zeros(2, jnp.float32).at[1].set(2.0 ** -130 * (1 + jax.random.uniform(streams[1], ())))
    return (outputs, totals, jax.random.normal(streams[2], (2,)), jax.random.normal(streams[3], (2,)),
            jax.random.normal(streams[4], ()))


@pytest.mark.parametrize("run", ["jitted", "as written"])
@pytest.mark.parametrize("order", ["mixed", "forward over reverse", "reverse over reverse"])
@pytest.mark.parametrize("draw", [_zero_gap, _zero_mass, _subnormal_gap],
                         ids=["zero-gap", "zero-mass", "subnormal-gap"])
def test_the_merges_derivatives_of_its_gradient_are_on_par(draw, order, run):
    """The derivatives of the gradient as to the masses of finished slices' merge (`algebra.finished_merged`,
    at one maximum) under a drawn cotangent c, each `order` its own program (one program of the three held
    an op-by-op run past 10 GiB): its jvp along drawn output directions d, c (d - sum(w d) / W) / W
    (`mixed`), and its jvp and gradient along drawn mass directions b, the Hessian's product -c (sum(b (o -
    out)) + (o - out) sum(b)) / W^2, forward over reverse and reverse over reverse, on par with those formed
    in fp32 over the masses' power of two, against float64 (check 1): a reverse pass's derivatives never
    read the frexp its terms are formed by (train 943's review: 2 where it is 1/4 at a zero gap, inf at a
    subnormal gap)."""

    def ours(outputs, totals, along_outputs, along_masses, cotangent):
        def gradient(o, w):
            return jax.grad(lambda each: cotangent * _finished_merged_output(o, jnp.zeros_like(each),
                                                                            each)[0, 0])(w)

        if order == "mixed":
            return jax.jvp(lambda o: gradient(o, totals), (outputs,), (along_outputs,))[1].reshape(1, -1)
        if order == "forward over reverse":
            return jax.jvp(lambda w: gradient(outputs, w), (totals,), (along_masses,))[1].reshape(1, -1)
        return jax.grad(lambda w: jnp.vdot(gradient(outputs, w), along_masses))(totals).reshape(1, -1)

    def reference(outputs, totals, along_outputs, along_masses, cotangent):
        shares, moved = _scaled_masses(totals, along_masses)
        exponent = jnp.frexp(jnp.max(totals))[1]
        summed = jnp.sum(shares)
        out = jnp.sum(shares * outputs) / summed
        if order == "mixed":
            mixed = cotangent * (along_outputs - jnp.sum(shares * along_outputs) / summed) / summed
            return jnp.ldexp(mixed, -exponent).reshape(1, -1)
        gaps = outputs - out
        hessian = -cotangent * (jnp.sum(moved * gaps) + gaps * jnp.sum(moved)) / (summed * summed)
        return jnp.ldexp(hessian, -exponent).reshape(1, -1)

    _on_par_jitted_and_op_by_op(ours, reference, draw,
                                f"the derivatives of the merge's gradient, {draw.__name__}, {order}",
                                seeds=SECOND_ORDER_SEEDS, run=run)


PLAIN_JAX_CERTIFIED = """
import json, sys
import jax.numpy as jnp
import numpy as np
from certified import certified

from dew.nn.kernels.templates import attention as template, attention_portable
from dew.nn.kernels.templates.hooks import Hook

dtype, form = getattr(jnp, sys.argv[1]), sys.argv[2]
forms = {"full": {}, "causal": {"causal": True}, "window": {"causal": True, "sliding_window": 8},
         "documents": {"causal": True, "segment_ids": np.asarray([[0] * 10 + [1] * 14])}}
tiles = attention_portable.Tiles(8, 8, 8)
spans = template.spans(24, 24, 1, **forms[form])
findings = {}
capped = template.Hooks(score=Hook(template.Capped(5.0)))
for hooks, hook in ((template.Hooks(), "plain"), (capped, "capped")):
    parts = {"forward": lambda q, k, v, do: attention_portable.xla_mainloop(tiles, q, k, v, spans, hooks,
                                                                            residuals=True),
             "backward": lambda q, k, v, do: attention_portable.backward(tiles, q, k, v, spans, hooks, do)}
    for part, fn in parts.items():
        for seed in range(2):
            rng = np.random.default_rng([6130, seed])
            drawn = [jnp.asarray(rng.standard_normal((1, 24, 2, 16)), dtype) for _ in range(4)]
            if found := certified(fn, *drawn)[1]:
                findings[f"{part}, {hook}, seed {seed}"] = found[:8]
print(json.dumps(findings))
"""
"""Attention's plain-JAX mainloop certified in a process of its own (argv: its dtype and form), its forward
with residuals and its backward, plain and under Gemma 2's cap, over two draws: each finding by its case."""


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"], ids=["fp32", "bf16"])
@pytest.mark.parametrize("form", ["full", "causal", "window", "documents"])
def test_the_plain_jax_mainloops_forward_and_backward_certify(dtype, form):
    """Attention's plain-JAX mainloop, the path every CPU and TPU call runs (`attention_portable`): its
    forward with residuals (`xla_mainloop`) and its backward from them (`backward`), a 24-token call under
    `form` (its keys whole, causal, in a causal window of 8, in two packed documents), plain and under Gemma
    2's cap (`template.Capped`), run one primitive at a time, every element of every operation within its
    own operation's certified contract (check 2, tests/certified.py), over drawn queries, keys, values and
    output cotangents, its tiles cutting the call into three of each. The library's own program as its users
    run it: in a process of its own at JAX's default matmul precision without the test lane's wide CPU
    arithmetic (the lane's `highest` takes fp32 products through float64 programs a check-2 bind of one
    primitive at a time does not run), so no program the suite traced is taken in its place."""
    import process_support

    from dew.nn import precision

    findings = process_support.fresh(PLAIN_JAX_CERTIFIED, dtype, form, platforms="cpu",
                                     variables={precision.WIDE_CPU_ARITHMETIC: "0",
                                                "JAX_DEFAULT_MATMUL_PRECISION": "default"})
    assert findings == {}, findings
