"""The attention template's algebra/mainloop boundary (docs/design/kernel-templates.md §6): one algebra
(`attention_algebra`) under each mainloop. The plain-JAX one (`attention_portable`) is held to check 1
against the template's reference over every call form and hook, as the Triton one is
(`test_attention_triton.check`, `check_backward`): the gate and time decide, and no test asks two mainloops
for the same bits (CONTRIBUTING.md, Code). Exact claims stay exact within a mainloop: a scaled walk that
leaves ordinary rows the unscaled walk's bits, a query of one key whose gradient is zero. The algebra's own
`merge` is held to one pass over the keys it joins."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from arm_arithmetic import as_written, products_held
from reference_error import as_given, assert_as_exact
from test_attention_template import CASES
from test_attention_triton import SCORE_HOOKS, check_backward, joint

from dew.nn.kernels import tuning
from dew.nn.kernels.templates import (
    attention as template,
    attention_algebra as algebra,
    attention_portable,
    attention_triton,
)

pytestmark = pytest.mark.usefixtures("interpreted_as_an_a100")

TILES = (attention_triton.Tiles(32, 32, 4, 2), attention_triton.Tiles(64, 32, 4, 2),
         attention_triton.Tiles(32, 64, 4, 2))
"""The plain-JAX mainloop's tiles under check 1."""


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


def test_backward_hoisted_row_stats_preserve_subnormals_and_leave_no_kernel_float_div():
    """Hoisting `safe_peak` and `correctly_rounded_divide(1, safe_total)` out of query-walked backward
    Mosaic kernels (`_Backward.inverted`) removes every floating-point `div` from the traced kernel body,
    keeps IEEE subnormal reciprocals and subnormal totals across the XLA-to-Mosaic boundary even under
    flushing backends (both `_prepared_rows` and `software_divide`), and matches the unhoisted tile algebra
    on normal rows across accurate and dropped modes."""
    from generation_support import _ON_CPU
    from reference_error import equations

    from dew.nn import division
    from dew.nn.float_bits import stored_zero
    from dew.nn.kernels import generation
    from dew.nn.kernels.templates import (
        attention_backward_algebra as bwd_algebra,
        attention_mosaic,
        attention_mosaic_backward as mosaic_bwd,
    )

    if _ON_CPU:
        q = jax.ShapeDtypeStruct((1, 4096, 16, 256), jnp.bfloat16)
        k = jax.ShapeDtypeStruct((1, 4096, 4, 256), jnp.bfloat16)
        row = jax.ShapeDtypeStruct((1, 16, 4096), jnp.float32)
        idx = jax.ShapeDtypeStruct((1, 16, 4096), jnp.int32)
        split = template.Split(jax.ShapeDtypeStruct((1, 16, 4096, 256), jnp.float32), row, row, row)
        spans = template.spans(4096, 4096, 1, causal=True)
        with generation.assumed("sm90"):
            jaxpr = jax.make_jaxpr(
                lambda q, k, v, do, r: attention_mosaic.backward(q, k, v, spans, None, do, residuals=r,
                                                                 accurate=False))(
                q, k, k, q, (row, row, idx, split)).jaxpr
        kernels = [eqn for eqn in equations(jaxpr)
                   if eqn.primitive.name in ("pallas_call", "core_map", "mpmd_map")]
        assert kernels, "expected a traced Mosaic GPU backward kernel"
        float_divs = [
            inner for kernel in kernels for inner in equations(kernel.params)
            if inner.primitive.name == "div" and jnp.issubdtype(inner.outvars[0].aval.dtype, jnp.floating)
        ]
        assert not float_divs, float_divs

    boundary_totals = jnp.array(
        [0.0, 1.0, 3.5, 2.0 ** 126, 2.0 ** 127, 3.0 * (2.0 ** 126), np.float32(2.0 ** -149)],
        jnp.float32,
    )
    expected_inv = np.array(
        [1.0, 1.0, np.float32(np.float64(1.0) / np.float64(3.5)), np.float32(2.0 ** -126),
         np.float32(2.0 ** -127), np.float32(np.float64(1.0) / np.float64(3.0 * (2.0 ** 126))),
         np.float32(np.inf)],
        np.float32,
    )
    boundary_peak = jnp.zeros_like(boundary_totals)
    prepared_inv = jax.jit(lambda p, t: mosaic_bwd._prepared_rows(p, t, accurate=True)[1])(
        boundary_peak, boundary_totals)
    software_inv = jax.jit(lambda t: division.software_divide(
        jnp.float32(1.0), jnp.where(stored_zero(t), jnp.float32(1.0), t)))(boundary_totals)
    np.testing.assert_array_equal(np.asarray(prepared_inv, np.float32).view(np.uint32),
                                  expected_inv.view(np.uint32))
    np.testing.assert_array_equal(np.asarray(software_inv, np.float32).view(np.uint32),
                                  expected_inv.view(np.uint32))

    logits = jnp.array([[-1.5, 0.25, -jnp.inf, 0.0], [2.0, -3.0, 1.0, 0.5],
                        [-jnp.inf, -jnp.inf, -jnp.inf, -jnp.inf], [0.0, 0.0, 0.0, 0.0]], jnp.float32)
    products = jnp.array([[0.5, -1.0, 2.0, 0.25], [-0.25, 3.0, 0.5, -0.5],
                          [jnp.inf, -jnp.inf, 0.0, 1.0], [1.0, -1.0, 0.5, -0.5]], jnp.float32)
    peak = jnp.array([0.25, 2.0, -jnp.inf, 0.0], jnp.float32)
    total = jnp.array([3.5, 1.0, 0.0, 2.0 ** 126], jnp.float32)
    anchor = jnp.array([0.5, 0.25, 0.0, -0.25], jnp.float32)
    delta = jnp.array([0.125, -0.5, 0.0, 0.75], jnp.float32)
    seen = jnp.array([[True, True, False, True], [True, True, True, True],
                      [False, False, False, False], [True, True, True, True]])
    keep = jnp.array([[1.0, 0.0, 1.0, 1.0], [1.0, 1.0, 0.0, 1.0],
                      [0.0, 0.0, 0.0, 0.0], [1.0, 1.0, 1.0, 1.0]], jnp.float32)
    at_anchor = jnp.array([[True, False, False, False], [False, False, True, False],
                           [False, False, False, False], [False, True, False, False]])
    for accurate in (False, True):
        row_peak, inv_total = mosaic_bwd._prepared_rows(peak, total, accurate=accurate)
        raw_w = bwd_algebra.derived_weights(keys_first=False, accurate=accurate, inverted=False).mapped(
            {"logits": logits, "peak": peak, "total": total})
        inv_w = bwd_algebra.derived_weights(keys_first=False, accurate=accurate, inverted=True).mapped(
            {"logits": logits, "peak": row_peak, "total": inv_total})
        for expected, actual in zip(raw_w, inv_w, strict=True):
            np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))
        for dropped in (False, True):
            tiles = {"logits": logits, "products": products, "peak": peak, "total": total,
                     "anchor": anchor, "delta": delta, "seen": seen, "at_anchor": at_anchor,
                     **({"keep": keep} if dropped else {})}
            raw_c = bwd_algebra.derived_cotangents(
                keys_first=False, dropped=dropped, masked=True, accurate=accurate, anchored=True,
                inverted=False).mapped(tiles)
            inv_c = bwd_algebra.derived_cotangents(
                keys_first=False, dropped=dropped, masked=True, accurate=accurate, anchored=True,
                inverted=True).mapped({**tiles, "peak": row_peak, "total": inv_total})
            for expected, actual in zip(raw_c, inv_c, strict=True):
                np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


def test_walked_launches_keeps_below_reach_rows_folded_per_row():
    """When one query row passes `FOLD_REACH` in a non-in-place `walked_launches` forward (Mosaic plain,
    Mosaic `Kept.SPLIT`, Mosaic `scaled_forward` `into_raw` with `in_place=False`, Mosaic `splits > 1`, and
    Triton `Kept.OUTPUT`), only that row takes the natural rewalk; every below-reach row keeps its exact
    folded bits in both output and residuals (row 14087)."""
    from dew.nn.kernels import generation, tuning
    from dew.nn.kernels.templates import attention_mosaic, attention_triton

    queries, keys, width = 16, 16, 32
    scale = float(width ** -0.5)
    streams = jax.random.split(jax.random.key(14087), 3)
    q_below = (200.0 * jax.random.normal(streams[0], (1, queries, 1, width), jnp.bfloat16)
               ).at[:, :, :, 0].set(jnp.bfloat16(2000.0))
    q_mixed = q_below.at[:, 0, :, 0].set(jnp.bfloat16(500000.0))
    q_all_high = jnp.broadcast_to(q_mixed[:, :1], q_mixed.shape)
    k = (0.01 * jax.random.normal(streams[1], (1, keys, 1, width), jnp.bfloat16)
         ).at[:, :, :, 0].set(jnp.bfloat16(1.0))
    v = (0.5 + 0.25 * jax.random.uniform(streams[2], (1, keys, 1, width), jnp.bfloat16, -1.0, 1.0))
    v_scaled = v * jnp.bfloat16(2.0 ** 123)
    k_split = jnp.concatenate([k] * 8, axis=1).at[:, 64:, :, 0].set(jnp.bfloat16(0.01))
    v_split = jnp.concatenate([v] * 8, axis=1)
    spans = template.spans(queries, keys, 1)
    spans_split = template.spans(queries, 128, 1)
    mosaic_tiles = attention_mosaic.Tiles(64, 64, 2, 1, family="mma.sync")
    triton_tiles = attention_triton.Tiles(16, 16, 4, 2)

    def check_rows(alone, natural, mixed, rewalked_row0, *, split_output: bool = False):
        alone_leaves = jax.tree.leaves(alone)
        nat_leaves = jax.tree.leaves(natural)
        mixed_leaves = jax.tree.leaves(mixed)
        high_leaves = jax.tree.leaves(rewalked_row0)
        if split_output:
            assert not np.array_equal(np.asarray(alone.padded[:, :, 1:queries]),
                                      np.asarray(natural.padded[:, :, 1:queries]))
            np.testing.assert_array_equal(np.asarray(mixed.padded[:, :, 1:queries]),
                                          np.asarray(alone.padded[:, :, 1:queries]))
            np.testing.assert_array_equal(np.asarray(mixed.stacked[:, :, :, :, 1:queries]),
                                          np.asarray(alone.stacked[:, :, :, :, 1:queries]))
            np.testing.assert_array_equal(np.asarray(mixed.padded[:, :, 0]),
                                          np.asarray(rewalked_row0.padded[:, :, 0]))
            np.testing.assert_array_equal(np.asarray(mixed.stacked[:, :, :, :, 0]),
                                          np.asarray(rewalked_row0.stacked[:, :, :, :, 0]))
            return
        assert not np.array_equal(np.asarray(alone_leaves[0][:, 1:]), np.asarray(nat_leaves[0][:, 1:]))
        for idx, (a, m, h) in enumerate(zip(alone_leaves, mixed_leaves, high_leaves, strict=True)):
            q_axis = 1 if idx == 0 else 2
            np.testing.assert_array_equal(np.take(np.asarray(m), range(1, queries), axis=q_axis),
                                          np.take(np.asarray(a), range(1, queries), axis=q_axis))
            np.testing.assert_array_equal(np.take(np.asarray(m), [0], axis=q_axis),
                                          np.take(np.asarray(h), [0], axis=q_axis))

    with generation.assumed("sm80"), tuning.pinned({attention_mosaic.MosaicForward: mosaic_tiles}):
        for residuals, key_arr, val_arr, call_spans, splits in (
            (template.Kept.NONE, k, v, spans, 1),
            (template.Kept.SPLIT, k, v, spans, 1),
            (template.Kept.OUTPUT, k, v_scaled, spans, 1),
            (template.Kept.OUTPUT, k_split, v_split, spans_split, 2),
        ):
            def run_mosaic(q, *, natural: bool, res=residuals, ka=key_arr, va=val_arr,
                           cs=call_spans, sp=splits):
                return attention_mosaic.forward(q, ka, va, cs, scale=scale, natural=natural,
                                                residuals=res, out_dtype=jnp.float32, splits=sp,
                                                interpret=True)

            check_rows(run_mosaic(q_below, natural=False), run_mosaic(q_below, natural=True),
                       run_mosaic(q_mixed, natural=False), run_mosaic(q_all_high, natural=False),
                       split_output=splits > 1)

    with tuning.pinned({attention_triton.TritonForward: triton_tiles}):
        def run_triton(q, *, natural: bool):
            return attention_triton.forward(q, k, v, spans, scale=scale, natural=natural,
                                            residuals=template.Kept.OUTPUT, out_dtype=jnp.float32,
                                            interpret=True)

        check_rows(run_triton(q_below, natural=False), run_triton(q_below, natural=True),
                   run_triton(q_mixed, natural=False), run_triton(q_all_high, natural=False))



