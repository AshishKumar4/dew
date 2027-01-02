"""Float-range and nested-derivative contracts of the norms' and precision's seams: the exact GELU, the
precision seams and default-precision calls, the fused norms and products, and the declared derivative
(`dew.nn.derivatives.surrogate`; ledger 2641; the harness is tests/contract_support.py)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from contract_support import (
    BOUND_ORDERS,
    OWN_FORWARD_ORDERS,
    REVERSE_ONLY,
    SCALES,
    assert_contract,
    assert_drawn_contract,
    normal_draw,
    on_a_tpu,
)
from reference_error import assert_rows_near

from dew.nn import activations, ngpt, precision
from dew.nn.activations import exact_gelu, gated_product
from dew.nn.aligned import aligned_sum


def test_an_exact_gelu_holds_every_order():
    """`activations.exact_gelu` (rounded once to its dtype in both directions): every order finite wherever
    float64 is a normal float32 and the plain formula, x (1 + erf(x / sqrt 2)) / 2, is."""
    (x,) = normal_draw(2641, (4, 7))
    (direction,) = normal_draw(2642, x.shape)
    (cotangent,) = normal_draw(2643, x.shape)

    def plain(x):
        return 0.5 * x * (1 + jax.scipy.special.erf(x / np.sqrt(2.0)))

    assert_contract(exact_gelu, (x,), (direction,), cotangent, "an exact gelu", truth_fn=plain,
                    plain_fn=plain)


def test_silu_holds_every_order():
    """`activations.silu` (`x / (1 + e^-x)`, Dew's one logistic: its exp accurate and a true division, its
    tangent declared, row 7062): every order finite wherever float64 is a normal float32 and JAX's silu
    is. So does Rime's SwiGLU composite (`rime_rows.swiglu`, silu(gate) times up), its value the
    composite's own and its tangent its decomposition's (`dew._rime.composites.common._emit`), against the
    plain formula."""
    from dew._rime.composites import rows as rime_rows

    (x,) = normal_draw(2671, (4, 7))
    (direction,) = normal_draw(2672, x.shape)
    (cotangent,) = normal_draw(2673, x.shape)
    assert_contract(activations.silu, (x,), (direction,), cotangent, "silu",
                    truth_fn=jax.nn.silu, plain_fn=jax.nn.silu)

    def gated(gate, up):
        return jax.nn.silu(gate) * up

    def drawn(seed: int, scale: float):
        # Its operands, nonzero directions and a nonzero cotangent; at the normal scale check 1's draw too.
        shape = (4, 64)
        return (normal_draw([2674, seed], shape, shape, scale=scale), normal_draw([2675, seed], shape, shape),
                normal_draw([2676, seed], shape)[0])

    assert_drawn_contract(rime_rows.swiglu, drawn, SCALES["normal"], "rime.swiglu", truth_fn=gated,
                          plain_fn=gated)
    # Its derivatives the formula's, not merely finite: its tangent, a remat's gradient and that gradient's
    # tangent (a nested order), at nonzero directions and cotangents.
    (gate, up), directions, pulled = drawn(0, SCALES["normal"])

    def orders(f):
        def pulled_back(*operands):
            def loss(*each):
                return jnp.sum(jax.checkpoint(f)(*each) * pulled)

            return jax.grad(loss, argnums=(0, 1))(*operands)

        return (jax.jvp(f, (gate, up), directions)[1], *pulled_back(gate, up),
                *jax.jvp(pulled_back, (gate, up), directions)[1])

    for at, (got, want) in enumerate(zip(orders(rime_rows.swiglu), orders(gated), strict=True)):
        assert_rows_near(got, want, f"rime.swiglu's derivative {at}", scaled=1e-5)


def test_accurate_exp_holds_every_order():
    """`precision.accurate_exp` as a TPU takes it (Dew's own exp, `e^x` and `2^x`, its tangent declared, row
    7062), traced for an assumed v5e: every order finite wherever float64 is a normal float32 and JAX's exp
    is."""
    (x,) = normal_draw(2681, (4, 7))
    (direction,) = normal_draw(2682, x.shape)
    (cotangent,) = normal_draw(2683, x.shape)
    for base2, plain in ((False, jnp.exp), (True, jnp.exp2)):
        assert_contract(on_a_tpu(functools.partial(precision.accurate_exp, base2=base2)), (x,), (direction,),
                        cotangent, plain.__name__, truth_fn=plain, plain_fn=plain)


@pytest.mark.parametrize("compensated", [False, True], ids=["exact", "compensated"])
def test_an_aligned_sum_holds_every_order(compensated):
    """`aligned.aligned_sum` of three-factor terms summed along an axis (a forked call's entry write, its
    terms aligned to the largest before the sum, its tangent the terms' own), exact and in its compensated
    form (its value and first derivative so, a solved sampler step's): every order finite wherever float64
    is a normal float32 and the plain sum of products is."""
    primals = normal_draw(7951, (2, 1, 1), (2, 6, 1), (2, 1, 5))
    directions = normal_draw(7952, (2, 1, 1), (2, 6, 1), (2, 1, 5))
    (cotangent,) = normal_draw(7953, (1, 6, 5))

    def aligned(weight, value, key):
        return aligned_sum([(weight, value, key)], axis=0, compensated=compensated)

    def plain(weight, value, key):
        return jnp.sum(weight * value * key, axis=0, keepdims=True)

    assert_contract(aligned, primals, directions, cotangent, "an aligned sum", truth_fn=plain,
                    plain_fn=plain)


def test_softplus_holds_every_order():
    """`precision.softplus` (its log1p by its own series, its derivative the logistic, row 7062): every
    order finite wherever float64 is a normal float32 and the plain formula, log(1 + exp(x)) as JAX writes
    it, is."""
    (x,) = normal_draw(2661, (4, 7))
    (direction,) = normal_draw(2662, x.shape)
    (cotangent,) = normal_draw(2663, x.shape)
    assert_contract(precision.softplus, (x,), (direction,), cotangent, "softplus",
                    truth_fn=jax.nn.softplus, plain_fn=jax.nn.softplus)


def test_the_precision_seams_hold_every_order():
    """`precision`'s correctly rounded division (a primitive of its own), compensated sum, rounded operand,
    sum of products rounded once and unit norm at an eps of its caller's, over rows of four and of one
    (each a custom derivative): every order finite wherever float64 is a normal float32 and the plain
    formula, the division, the sum, the identity, the sum of products and the norm as JAX writes them, is. The
    rounded operand's value is the cast's and its derivative the identity's, exactly."""
    numerator, denominator = normal_draw(2648, (5, 4), (5, 4))
    numerator_direction, denominator_direction = normal_draw(2649, (5, 4), (5, 4))
    (cotangent,) = normal_draw(2650, (5, 4))
    # Denominators a quarter of the scale or more from zero, so the quotient is a normal float32 wherever
    # float64's is.
    denominator = jnp.copysign(jnp.abs(denominator) + 0.25, denominator)
    assert_contract(precision.correctly_rounded_divide, (numerator, denominator),
                    (numerator_direction, denominator_direction), cotangent,
                    "a correctly rounded division", truth_fn=jnp.divide, plain_fn=jnp.divide)
    (summed,) = normal_draw(2651, (3, 64))
    (summed_direction,) = normal_draw(2652, summed.shape)
    (summed_cotangent,) = normal_draw(2653, (3,))

    def plain_sum(values):
        return jnp.sum(values, axis=1)

    assert_contract(lambda values: precision.compensated_sum(values, (1,)), (summed,), (summed_direction,),
                    summed_cotangent, "a compensated sum", truth_fn=plain_sum, plain_fn=plain_sum)
    (residual,) = normal_draw(2654, summed.shape, scale=2 ** -25)
    assert_contract(lambda values, low: precision.compensated_sum(values, (1,), residual=low),
                    (summed, residual), (summed_direction, summed_direction), summed_cotangent,
                    "a compensated sum of pairs",
                    truth_fn=lambda values, low: plain_sum(values + low),
                    plain_fn=lambda values, low: plain_sum(values) + plain_sum(low))
    for dtype in (jnp.bfloat16, jnp.float16):
        rounding = functools.partial(precision.rounded_operand, dtype=dtype)
        # Its value the cast's and its derivative the identity's, exactly, forward and reverse.
        value, tangent = jax.jvp(rounding, (numerator,), (numerator_direction,))
        (pulled,) = jax.vjp(rounding, numerator)[1](cotangent)
        for found, expected in ((value, numerator.astype(dtype).astype(numerator.dtype)),
                                (tangent, numerator_direction), (pulled, cotangent)):
            np.testing.assert_array_equal(np.asarray(found), np.asarray(expected), err_msg=str(dtype))
        assert_contract(rounding, (numerator,), (numerator_direction,), cotangent,
                        f"an operand rounded to {jnp.dtype(dtype).name}",
                        plain_fn=lambda x, dtype=dtype: x.astype(dtype).astype(x.dtype))

    def plain_unit(x):
        # A unit norm at an eps of its caller's, its value's static: its derivative the one derivation's.
        return x * jax.lax.rsqrt(jnp.sum(jnp.square(x), axis=-1, keepdims=True) + 1e-3)

    # Rows of one element too, whose unit row and inverse length are alike in shape, each laid by its role.
    for width in (4, 1):
        assert_contract(lambda x: precision.l2norm(x, 1e-3), (numerator[:, :width],),
                        (numerator_direction[:, :width],), cotangent[:, :width],
                        f"a unit norm of {width} at another eps", truth_fn=plain_unit,
                        plain_fn=plain_unit)

    def plain_terms(x, eps, dt, slope):
        return x + eps * dt + slope * dt ** 2

    def terms_once(x, eps, dt, slope):
        return precision.summed_once((x,), ((eps, dt), (slope, dt ** 2)))

    (scale,) = normal_draw(2657, (5, 1))
    (scale_direction,) = normal_draw(2658, (5, 1))
    assert_contract(terms_once, (numerator, denominator, scale, numerator),
                    (numerator_direction, denominator_direction, scale_direction, numerator_direction),
                    cotangent, "a sum of products rounded once", truth_fn=plain_terms,
                    plain_fn=plain_terms)


def test_generated_compensated_words_hold_every_order():
    from dew.nn.derived._generated import added_words, multiplied_words

    def written(a, b, c, d):
        return (a * b) + (c + d)

    def compensated(a, b, c, d):
        high, low = added_words(multiplied_words(a, b), added_words(c, d))
        return high + low

    shape = (2, 5)
    values = tuple(normal_draw(2670 + i, shape)[0] for i in range(4))
    directions = tuple(normal_draw(2680 + i, shape)[0] for i in range(4))
    (cotangent,) = normal_draw(2690, shape)
    assert_contract(compensated, values, directions, cotangent, "generated compensated words",
                    truth_fn=written, plain_fn=written, taking=BOUND_ORDERS)


def test_a_straight_through_rounding_holds_every_order():
    """`derivatives.straight_through` (a declared surrogate): its value the rounded operand's bit for bit, a
    negative zero kept, and every order finite wherever float64 is a normal float32 and the plain formula,
    the rounding as JAX writes it, is."""
    from dew.nn.derivatives import straight_through

    (x,) = normal_draw(2654, (5, 4))
    (direction,) = normal_draw(2655, x.shape)
    (cotangent,) = normal_draw(2656, x.shape)
    rounded = x.at[0, 0].set(-0.0).astype(jnp.bfloat16)
    value = np.asarray(straight_through(x, rounded))
    np.testing.assert_array_equal(value, np.asarray(rounded.astype(x.dtype)))
    assert np.signbit(value[0, 0])
    np.testing.assert_array_equal(np.asarray(jax.grad(lambda x: straight_through(x, rounded).sum())(x)),
                                  np.ones(x.shape, np.float32))
    assert_contract(lambda x: straight_through(x, x.astype(jnp.bfloat16)), (x,), (direction,), cotangent,
                    "a straight-through rounding",
                    plain_fn=lambda x: x.astype(jnp.bfloat16).astype(x.dtype))


def test_a_largest_peak_holds_the_float_maximums_derivative_at_every_order():
    """`fake_quant.largest_peak` (a declared tangent): its value each row's largest magnitude by its words, a
    NaN kept, its derivative the float maximum's, the cotangent shared among tied maxima as `jnp.max` shares
    it, and every order finite wherever float64 is a normal float32 and the plain formula, the float
    maximum of magnitudes as JAX writes it, is (row 14202)."""
    from dew.nn.fake_quant import largest_peak

    (x,) = normal_draw(14202, (4, 6))
    (direction,) = normal_draw(14203, x.shape)
    (cotangent,) = normal_draw(14204, (4,))
    np.testing.assert_array_equal(np.asarray(largest_peak((1,), x)), np.asarray(jnp.max(jnp.abs(x), axis=1)))
    assert np.isnan(np.asarray(largest_peak((1,), x.at[2, 3].set(jnp.nan)))[2])
    tied = jnp.asarray([[3.0, -3.0, 1.0]], jnp.float32)
    np.testing.assert_array_equal(np.asarray(jax.grad(lambda x: largest_peak((1,), x).sum())(tied)),
                                  np.asarray([[0.5, -0.5, 0.0]], np.float32))
    assert_contract(functools.partial(largest_peak, (1,)), (x,), (direction,), cotangent,
                    "a largest peak", plain_fn=lambda x: jnp.max(jnp.abs(x), axis=1))


def plain_rms(x, epsilon: float = 1e-6):
    """x over its root mean square, the RMS norm as written."""
    return x / jnp.sqrt(jnp.mean(jnp.square(x), axis=-1, keepdims=True) + epsilon)


def _declared_cube(declare: str):
    """The cube declared through `dew.nn.derivatives`' builder `declare` as a rule its numerics need as
    written (`Protected`), its rule the cube's own derivative (a backward over residuals, or a tangent), so
    every order it takes is the plain formula's."""
    from dew.nn import derivative_kinds, derivatives

    def cube(x):
        return x * x * x

    if declare.endswith("tangent"):
        def tangent(primals, tangents):
            [x], [dx] = primals, tangents
            return cube(x), 3 * x * x * dx
        return getattr(derivatives, declare)(derivative_kinds.Protected(), cube, tangent)

    def forward(x):
        return cube(x), x

    def backward(x, cotangent):
        return (3 * x * x * cotangent,)
    return getattr(derivatives, declare)(derivative_kinds.Protected(), cube, forward, backward)


@pytest.mark.parametrize("declare", ["declared_derivative", "declared_tangent"])
def test_a_declared_derivative_holds_every_order(declare):
    """`dew.nn.derivatives`' declaring builders (a reverse-mode derivative and a tangent, each of a kind): a
    cube declared with its own derivative holds every order it takes finite wherever float64 is a normal
    float32 and the plain formula is; a reverse-mode rule takes no forward order, as a bare `jax.custom_vjp`
    takes none (`REVERSE_ONLY`)."""
    declared = _declared_cube(declare)
    (x,) = normal_draw(4012, (5,))
    (direction,) = normal_draw(4013, (5,))
    (cotangent,) = normal_draw(4014, (5,))
    assert_contract(declared, (x,), (direction,), cotangent, declare,
                    plain_fn=lambda x: x * x * x,
                    without=() if declare.endswith("tangent") else REVERSE_ONLY)


@pytest.mark.parametrize("tap", ["_tap", "_tapped", "_relayed"])
def test_a_loops_gradient_taps_hold_every_order(tap):
    """A looped decoder's gradient taps (`dew.nn.pass_rules.gradient_taps`, a drawn count's passes): a
    parameter's zero tap, a read through a tap and a tap's relay each hold every order they take finite
    wherever float64 is a normal float32 and the plain formula is, their derivatives the plain formula's;
    the read a reverse-mode rule, which takes no forward order (`REVERSE_ONLY`)."""
    from jax.lax import stop_gradient

    from dew.nn import pass_rules

    plain = {"_tap": lambda value: value - stop_gradient(value),
             "_tapped": lambda value, tap: stop_gradient(value) + tap - stop_gradient(tap),
             "_relayed": lambda tap: tap}[tap]
    shapes = [(5,)] * (2 if tap == "_tapped" else 1)
    primals, direction = normal_draw(4031, *shapes), normal_draw(4032, *shapes)
    (cotangent,) = normal_draw(4033, (5,))
    assert_contract(getattr(pass_rules, tap), primals, direction, cotangent, f"a loop's {tap}",
                    plain_fn=plain, without=REVERSE_ONLY if tap == "_tapped" else ())


def test_a_host_parameters_gradient_tap_lies_in_host_memory_as_its_tangent_does():
    """A parameter a layout keeps in host memory (`Layout(host=("variables",))`) through a loop's gradient
    taps, traced under `jax.jvp`: its tap, a read through it and its relay each in host memory, value and
    tangent alike, where the tap's zero lay in device memory beside its parameter's host tangent and JAX
    refused the rule."""
    from dew.nn import pass_rules

    leaf = jax.device_put(jnp.ones(32, jnp.float32), jax.devices()[0])
    hosted = jax.device_put(leaf, leaf.sharding.with_memory_kind("pinned_host"))

    def tapped(value):
        tap = pass_rules._tap(value)
        return pass_rules._tapped(value, tap), pass_rules._relayed(tap)

    spaces = []

    def differentiated(value):
        outputs = jax.jvp(tapped, (value,), (value,))
        spaces.extend(jax.typeof(leaf).memory_space for leaf in jax.tree.leaves(outputs))
        return outputs

    jax.make_jaxpr(differentiated)(hosted)
    assert len(spaces) == 4 and all(space is jax.memory.Space.Host for space in spaces), spaces


@pytest.mark.parametrize("mode", ["alone", "reads", "differentiated"],
                         ids=["its meaning alone", "its meaning reading its value", "its meaning's value"])
def test_a_bound_meaning_holds_every_order(mode):
    """`dew.nn.derivatives.bind` of a meaning realized otherwise: a cube's value rounded to bfloat16 (its
    realization, bit for bit), its every derivative JAX's of the float32 cube (its meaning), forward mode
    too, a static argument out of order reaching both in place; every order finite wherever float64 is a
    normal float32 and the cube is, and a second derivative the meaning's, never the rounding's (zero).
    With its meaning reading the value (`Statement.reads_value`): told the realization's rounded cube held
    still (its derivatives the cube's times one where the value is bfloat16's, zero where it is not, so a
    meaning told its own float32 cube would read zero), every derivative the same. With a differentiated
    call's value its meaning's (`Realization.differentiated_meaning`): under `jax.value_and_grad` the value
    the float32 cube, the realization never run beside it (a fused launch's value beside its meaning's
    tangent ran the recurrence twice), every derivative the same."""
    from dew.nn.derivatives import Realization, Statement, bind

    realized = []

    def rounded_cube(scale, x, dtype):
        realized.append(x)
        return (scale * x * x * x).astype(dtype).astype(x.dtype)

    def cubed(scale, x, dtype, value=None):
        if value is None:
            return scale * x * x * x
        return scale * x * x * x * (value == value.astype(jnp.bfloat16).astype(value.dtype))

    cube = bind(Statement("test_a_bound_meaning_holds_every_order", meaning=cubed, nondiff_argnums=(2, 0),
                          reads_value=mode == "reads"),
                Realization(rounded_cube, differentiated_meaning=mode == "differentiated"))
    (x,) = normal_draw(3281, (5,))
    (direction,) = normal_draw(3282, (5,))
    (cotangent,) = normal_draw(3283, (5,))
    np.testing.assert_array_equal(np.asarray(cube(2.0, x, jnp.bfloat16)),
                                  np.asarray(rounded_cube(2.0, x, jnp.bfloat16)))
    if mode == "differentiated":
        realized.clear()
        value, _ = jax.value_and_grad(lambda x: cube(2.0, x, jnp.bfloat16).sum())(x)
        assert not realized, "a differentiated call ran its realization beside its meaning"
        np.testing.assert_array_equal(np.asarray(value), np.asarray((2.0 * x * x * x).sum()))
    second = jax.grad(lambda x: jax.grad(lambda x: cube(2.0, x, jnp.bfloat16).sum())(x).sum())(x)
    # Its second order JAX's of its meaning, the same program.
    np.testing.assert_array_equal(np.asarray(second), np.asarray(jax.grad(
        lambda x: jax.grad(lambda x: (2.0 * x * x * x).sum())(x).sum())(x)))
    assert_contract(lambda x: cube(2.0, x, jnp.bfloat16), (x,), (direction,), cotangent,
                    "a bound meaning", truth_fn=lambda x: 2.0 * x * x * x,
                    plain_fn=lambda x: 2.0 * x * x * x)


def test_a_stated_reverse_holds_every_order():
    """`dew.nn.derivatives.bind` of a meaning with its own first-order reverse (`Realization.pulled`, a
    stated reverse): its gradient the pullback's, reading what its forward saves (the cube's square: three
    times it times the cotangent), its forward mode and every order above the first JAX's of the meaning;
    every order finite wherever float64 is a normal float32 and the cube is."""
    from dew.nn.derivatives import Realization, Statement, bind

    def cube(x):
        return x * x * x

    def forward(x):
        return cube(x), x * x

    def pulled(square, operands, cotangent, live):
        del operands
        return (3.0 * square * cotangent,) if live else ()

    bound = bind(Statement("test_a_stated_reverse_holds_every_order", meaning=cube),
                 Realization(cube, pulled=pulled, forward=forward))
    (x,) = normal_draw(3291, (5,))
    (direction,) = normal_draw(3292, (5,))
    (cotangent,) = normal_draw(3293, (5,))
    np.testing.assert_array_equal(np.asarray(jax.vjp(bound, x)[1](cotangent)[0]),
                                  np.asarray(3.0 * (x * x) * cotangent))
    assert_contract(bound, (x,), (direction,), cotangent, "a stated reverse", truth_fn=cube,
                    plain_fn=cube)


def test_a_surrogate_holds_every_order():
    """`dew.nn.derivatives.surrogate` (a custom JVP: the value one function's, the derivative a declared
    rule's): a cube rounded to bfloat16, differentiated as the cube's float32 derivative, every order finite
    wherever float64 is a normal float32 and the plain formula is, its value the rounded cube's bit for bit
    and its gradient the declared rule's, the same arithmetic, bit for bit; static arguments named out of
    order reach the value in place and the rule in their positions' order; and a derivative of a
    derivative meets the declared rule again: the straight-through rounding's (`precision.rounded_operand`)
    forward derivative of the gradient of its square is twice the direction, unrounded, as the rule
    declares at every order."""
    from dew.nn.derivatives import surrogate

    def rounded_cube(x, dtype):
        return (x * x * x).astype(dtype).astype(x.dtype)

    cube = surrogate(rounded_cube, lambda dtype, primals, tangents, value: 3 * primals[0] ** 2 * tangents[0],
                     nondiff_argnums=(1,))
    (x,) = normal_draw(3271, (5,))
    (direction,) = normal_draw(3272, (5,))
    (cotangent,) = normal_draw(3273, (5,))
    np.testing.assert_array_equal(np.asarray(cube(x, jnp.bfloat16)),
                                  np.asarray(rounded_cube(x, jnp.bfloat16)))
    np.testing.assert_array_equal(np.asarray(jax.grad(lambda x: cube(x, jnp.bfloat16).sum())(x)),
                                  np.asarray(3 * x**2))
    assert_contract(lambda x: cube(x, jnp.bfloat16), (x,), (direction,), cotangent, "a surrogate",
                    truth_fn=lambda x: x * x * x, plain_fn=lambda x: x * x * x)

    scaled = surrogate(lambda scale, x, dtype: rounded_cube(scale * x, dtype),
                       lambda scale, dtype, primals, tangents, value: scale * tangents[0],
                       nondiff_argnums=(2, 0))
    value, moved = jax.jvp(lambda x: scaled(2.0, x, jnp.bfloat16), (x,), (direction,))
    np.testing.assert_array_equal(np.asarray(value), np.asarray(rounded_cube(2.0 * x, jnp.bfloat16)))
    np.testing.assert_array_equal(np.asarray(moved), np.asarray(2.0 * direction))

    def square(x):
        return jnp.sum(precision.rounded_operand(x, jnp.bfloat16) ** 2)

    unrounded = jnp.full((5,), 1 + 2.0**-12, jnp.float32)
    np.testing.assert_array_equal(np.asarray(jax.jvp(jax.grad(square), (x,), (unrounded,))[1]),
                                  np.asarray(2 * unrounded))


def test_the_fused_norms_and_products_hold_every_order():
    """`norm_swiglu`'s fused pre-norm seam, a hyper-connection's injected grouped seam, RMS norm, RMS norm
    with an activation after it (its tangent on the tile declared), gated norm, SiLU product and packed SiLU
    product, and a hyper-connection site's normed mixes of its bf16 streams (`stream_mixes`, its stated
    reverse; each through `derivatives.linear_tangent`), interpreted on a CPU as the norm tests call them,
    each launched as its selector's choice launches it, on the logical axes production names (`RESIDUAL` a
    norm's rows, `MLP_HIDDEN` a product's), so a mesh runs it per shard: every order finite wherever float64
    is a normal float32 and the plain formula, the norm and the product as written, is."""
    import test_norm_swiglu as norms

    from dew.nn.hyper_connections import stream_mixes
    from dew.nn.kernels import gated_read, norm_swiglu
    from dew.nn.norms import _rms_body
    from dew.nn.sharding import MLP_HIDDEN, RESIDUAL

    def projected(rows, scale):
        statistic = jax.lax.stop_gradient(jnp.square(rows).sum(axis=-1, keepdims=True))
        body = functools.partial(_rms_body, epsilon=1e-6, dtype=rows.dtype, scale_offset=False,
                                 scale_after_cast=False, fp32_statistics=True)
        return norm_swiglu.rms_norm(rows, scale, 1e-6, rows.dtype, offset=False, after_cast=False,
                                    portable=body, axes=RESIDUAL, total=statistic)

    rows = (2, 3, 16)
    x, branch, gate, up = normal_draw(2661, rows, rows, rows, rows)
    (scale,) = normal_draw(2662, (16,))
    dx, dbranch, dgate, dup = normal_draw(2663, rows, rows, rows, rows)
    (dscale,) = normal_draw(2664, (16,))
    (cotangent,) = normal_draw(2665, rows)
    # A token's four streams, the branch its write joins them, an injection a stream, a weight a row a stream.
    streams, dstreams = normal_draw(2666, (2, 3, 4, 16), (2, 3, 4, 16))
    token, dtoken = normal_draw(2667, (2, 3, 16), (2, 3, 16))
    injection, dinjection = normal_draw(2668, (2, 3, 4), (2, 3, 4))
    weights, dweights = normal_draw(2669, (4, 16), (4, 16))
    # A hyper-connection's mixing logits, four streams a token.
    mixing, dmixing = normal_draw(2697, (2, 3, 4, 4), (2, 3, 4, 4))
    (mixed,) = normal_draw(2698, (2, 3, 4, 4))
    # A memory's four lanes over a token's features, its mixing matrix and rates, and the pass's total.
    lanes, dlanes = normal_draw(2699, (4, 2, 3, 16), (4, 2, 3, 16))
    blend, dblend = normal_draw(2700, (2, 3, 4, 4), (2, 3, 4, 4))
    rate, drate = normal_draw(2701, (2, 3, 4), (2, 3, 4))
    total, dtotal = normal_draw(2702, (2, 3, 16), (2, 3, 16))
    (blended,) = normal_draw(2703, (4, 2, 3, 16))
    # A site's map of a token's four streams to its twenty-four mixes, and the mixes' cotangent.
    hc_fn, dhc_fn = normal_draw(2704, (24, 64), (24, 64))
    (mixes,) = normal_draw(2705, (2, 3, 24))

    def gated_mean(up, normed):
        return (jax.nn.sigmoid(up) * normed).reshape(*up.shape[:-1], 4, 4).mean(-2)

    def read(up, normed):
        return gated_read.read(up, normed, 4, gated_mean, axes=RESIDUAL)

    sites = {
        "a gated stream read": (read, gated_mean, (gate, up), (dgate, dup), cotangent[..., :4]),
        "a pre-norm seam": (
            norms.joined(norms.fused_seam(1e-6, jnp.float32, offset=False, after_cast=False, axes=RESIDUAL)),
            norms.joined(lambda x, branch, scale: (x + branch, plain_rms(x + branch) * scale)),
            (x, branch, scale), (dx, dbranch, dscale), jnp.concatenate([cotangent, cotangent], axis=-1)),
        "an injected grouped seam": (
            norms.joined(norms.fused_injected(1e-6, jnp.float32, axes=(*RESIDUAL[:-1], None, RESIDUAL[-1]))),
            norms.joined(plain_injected), (streams, token, injection, weights),
            (dstreams, dtoken, dinjection, dweights),
            jnp.concatenate([dstreams, dstreams], axis=-1)),
        "a hyper-connection's collapsed read": (
            norms.joined(norms.fused_collapsed(1e-6, jnp.float32, axes=RESIDUAL)),
            norms.joined(plain_collapsed),
            (streams, injection, scale), (dstreams, dinjection, dscale),
            jnp.concatenate([cotangent, cotangent], axis=-1)),
        "a Sinkhorn-normalized softmax": (norms.fused_sinkhorn(axes=(*RESIDUAL[:-1], None, None)),
                                          plain_sinkhorn, (mixing,), (dmixing,), mixed),
        "a memory's blend": (norms.fused_blend(axes=RESIDUAL), plain_blend, (lanes, blend, rate, total),
                             (dlanes, dblend, drate, dtotal), blended),
        "a hyper-connection site's mixes": (
            lambda streams, fn: stream_mixes(streams.astype(jnp.bfloat16), fn, 1e-6), plain_mixes,
            (streams, hc_fn), (dstreams, dhc_fn), mixes),
        "a projection's RMS norm": (projected, lambda x, w: plain_rms(x) * w, (x, scale), (dx, dscale),
                                    cotangent),
        "an unweighted RMS norm": (norms.fused_unweighted(1e-6, axes=RESIDUAL), plain_rms, (x,), (dx,),
                                   cotangent),
        "an RMS norm with an activation": (norms.fused_activated(1e-6, jax.nn.swish, axes=RESIDUAL),
                                           lambda x, scale: jax.nn.swish(plain_rms(x) * scale), (x, scale),
                                           (dx, dscale), cotangent),
        "a gated RMS norm": (norms.fused_gated(1e-6, jnp.float32, "silu", axes=RESIDUAL),
                             lambda x, gate, scale: plain_rms(x) * scale * jax.nn.silu(gate),
                             (x, gate, scale), (dx, dgate, dscale), cotangent),
        "a SiLU product": (norms.fused_swiglu(axes=MLP_HIDDEN), lambda gate, up: jax.nn.silu(gate) * up,
                           (gate, up), (dgate, dup), cotangent),
        "a packed SiLU product": (norms.fused_packed(axes=MLP_HIDDEN),
                                  lambda gate_up: jax.nn.silu(gate_up[..., 0, :]) * gate_up[..., 1, :],
                                  (jnp.stack([gate, up], axis=-2),), (jnp.stack([dgate, dup], axis=-2),),
                                  cotangent),
    }
    for name, (fn, plain, primals, direction, pulled_back) in sites.items():
        assert_contract(fn, primals, direction, pulled_back, name, truth_fn=plain, plain_fn=plain)


def plain_injected(streams, branch, inject, scale):
    """A hyper-connection's write and its streams' norms as written: the streams plus each one's injection
    times the token's branch, and each stream over its root mean square times `1 + w`, its row of the
    weight."""
    stream = streams + inject[..., None] * branch[..., None, :]
    return stream, plain_rms(stream) * (1 + scale)


def plain_collapsed(streams, pre, scale):
    """A hyper-connection's read and its norm as written: the streams summed at their weights, and the read
    over its root mean square times `1 + w`."""
    read = jnp.sum(pre[..., None] * streams, axis=-2)
    return read, plain_rms(read) * (1 + scale)


def plain_mixes(streams, fn):
    """A hyper-connection site's mixes as written: its streams rounded to bf16, each token's flattened and
    over their root mean square, times the map."""
    rounded = streams.astype(jnp.bfloat16).astype(streams.dtype)
    return plain_rms(rounded.reshape(*rounded.shape[:-2], -1)) @ fn.T


def plain_blend(lanes, mixing, rate, total):
    """A memory's blend as written: each lane the matrix's mix of the lanes, toward the total at its rate."""
    mixed = jnp.einsum('...ij,j...d->i...d', mixing, lanes)
    beta = jnp.moveaxis(rate, -1, 0)[..., None]
    return (1 - beta) * mixed + beta * total[None]


def plain_sinkhorn(logits):
    """A softmax normalized by Sinkhorn's alternating sums as written: each row's softmax plus the epsilon,
    its columns then rows and columns ten times over each line's sum plus it."""
    eps = 1e-6
    comb = jax.nn.softmax(logits) + eps
    comb = comb / (jnp.sum(comb, axis=-2, keepdims=True) + eps)
    for _ in range(9):
        comb = comb / (jnp.sum(comb, axis=-1, keepdims=True) + eps)
        comb = comb / (jnp.sum(comb, axis=-2, keepdims=True) + eps)
    return comb


def plain_l2norm(x):
    """A unit norm as its formula reads (`precision.l2norm` before its own derivative, row 12771): the rows
    in at least fp32 over the root of their sums of squares and the eps, rounded once to their dtype, every
    derivative JAX's of it."""
    wide = x.astype(precision.at_least_fp32(x.dtype))
    return (wide * jax.lax.rsqrt(jnp.sum(jnp.square(wide), axis=-1, keepdims=True) + precision.L2NORM_EPS)
            ).astype(x.dtype)


def plain_stepped(residual, branch, alpha):
    """nGPT's join as its formula reads, each unit norm `plain_l2norm`'s: the reference its two-pass
    reverse (`ngpt.stepped`) is held to."""
    wide = precision.at_least_fp32(jnp.result_type(residual, branch, alpha))
    start, end = (plain_l2norm(x).astype(wide) for x in (residual, branch))
    rate = jnp.abs(alpha.astype(wide) * STEP)
    return plain_l2norm(start + rate * (end - start)).astype(residual.dtype)


def plain_hidden(gate, up, gate_gain, up_gain):
    """nGPT's normed hidden as its formula reads (`GatedMLP._ngpt_hidden` before its two-pass reverse):
    the gained gate and up rounded to their dtype, their SiLU product in at least fp32, unit-normed."""
    wide = precision.at_least_fp32(jnp.result_type(gate, up))
    gated = (gate.astype(wide) * ngpt.gain(gate_gain, HIDDEN, wide)).astype(gate.dtype)
    upped = (up.astype(wide) * ngpt.gain(up_gain, HIDDEN, wide)).astype(up.dtype)
    product = gated_product("swiglu", implementation="xla")
    return plain_l2norm(product(gated.astype(wide), upped.astype(wide)).astype(gate.dtype))


STEP, HIDDEN = 0.05, 4.0
"""A join's step scale and the hidden gains' factor, at a model's magnitudes."""


@pytest.mark.parametrize("edge", SCALES)
def test_ngpts_join_and_normed_hidden_hold_every_order(edge):
    """nGPT's join (`ngpt.stepped`), normed hidden (`ngpt.normed_hidden`) and unit norm (`precision.l2norm`,
    its queries', keys', stream's and cross-attention join's, row 12771), each JAX's derivatives of its
    formula: every order finite wherever float64 is a normal float32 and the plain formula, the norms, the
    step, the gains and the product as written, is; at every scale (`SCALES`), the unit norm's witness of
    the default finite at adversarial row lengths."""
    residual, branch, gate, up = normal_draw(2671, (3, 16), (3, 16), (3, 16), (3, 16), scale=SCALES[edge])
    alpha, gate_gain, up_gain = normal_draw(2672, (16,), (16,), (16,))
    directions = normal_draw(2673, (3, 16), (3, 16), (16,), (3, 16), (3, 16), (16,), (16,),
                             scale=SCALES[edge])
    (cotangent,) = normal_draw(2674, (3, 16))
    product = gated_product("swiglu", implementation="xla")
    sites = {
        "nGPT's join": (lambda residual, branch, alpha: ngpt.stepped(residual, branch, alpha, STEP),
                        plain_stepped, (residual, branch, alpha), directions[:3]),
        "nGPT's normed hidden": (lambda gate, up, gate_gain, up_gain: ngpt.normed_hidden(
                                     gate, up, gate_gain, up_gain, HIDDEN, product),
                                 plain_hidden, (gate, up, gate_gain, up_gain), directions[3:]),
        "nGPT's unit norm": (precision.l2norm, plain_l2norm, (residual,), directions[:1]),
    }
    for name, (fn, plain, primals, direction) in sites.items():
        # The join and the hidden are bound launches; the unit norm's tangent is declared, every order.
        assert_contract(fn, primals, direction, cotangent, f"{name} {edge}", truth_fn=plain, plain_fn=plain,
                        taking=None if name == "nGPT's unit norm" else BOUND_ORDERS)
        if name == "nGPT's join":
            continue
        # A normalized row far under `sqrt(eps)` (the hidden at 2^-63, its product near 2^-123) keeps its
        # eps-dominated value: never a zero where the plain formula's is finite and nonzero (no cancellation
        # stands between them, as the join's difference may).
        plain_value = np.asarray(plain(*primals))
        zeroed = (np.asarray(fn(*primals)) == 0) & np.isfinite(plain_value) & (plain_value != 0)
        assert not zeroed.any(), f"{name} {edge}: zeros where the plain formula's {plain_value[zeroed][:4]}"


def test_a_default_precision_call_holds_every_order_it_takes():
    """A function traced at the default matmul precision (`precision.at_precision('default')`, a custom VJP):
    every order it takes finite wherever float64 is a normal float32 and the product as written is; it takes
    no forward derivative of itself, nor a second (ledger 2658), every forward derivative of its gradient
    running."""
    def product(x, y):
        return x @ y

    primals = normal_draw(1208, (5, 16), (16, 3))
    direction = normal_draw(1209, (5, 16), (16, 3))
    (cotangent,) = normal_draw(1210, (5, 3))
    assert_contract(precision.at_precision('default')(product), primals, direction, cotangent,
                    "a default-precision call", truth_fn=product, plain_fn=product,
                    without=OWN_FORWARD_ORDERS)


def test_a_module_reading_its_parameters_formed_together_holds_every_order():
    """An input and the parameters a module reads through `derivatives.formed_together` (identity, its
    tangents tied by `with_tangents_formed`, row 11713): every order of a product of them, in the input and
    each parameter, finite wherever float64 is a normal float32 and wherever the plain product's (the same
    without the tie) is, at values near float32's ends."""
    from dew.nn.derivatives import formed_together

    primals = normal_draw(11713, (4, 8), (8,), (8,))
    direction = normal_draw(11714, (4, 8), (8,), (8,))
    (cotangent,) = normal_draw(11715, (4, 8))

    def read(x, gain, shift, fixed, count):
        return (x * gain + shift) * fixed + count.astype(x.dtype)

    def plain(x, gain, shift):
        return read(x, gain, shift, jnp.ones(8), jnp.arange(8))

    def tied(x, gain, shift):
        # Beside the moving parameters a fixed float one and an integer one, whose tangents are symbolic zeros
        # (an integer's JAX's `float0`): they pass as they came (row 11713's review).
        x, parameters = formed_together(x, (gain, shift, jnp.ones(8), jnp.arange(8)))
        return read(x, *parameters)

    assert_contract(tied, primals, direction, cotangent, "parameters formed together", plain_fn=plain,
                    taking=BOUND_ORDERS)
