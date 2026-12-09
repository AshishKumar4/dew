"""Check 2 as a gate (tests/certified.py `certified`, `assert_certified`): a computation run one
primitive at a time, natively, each equation held to its own operation's contract, as the lane
computes (`lane`, measured on it), and a primitive without a contract refused."""

import contextlib
import itertools

import certified as ct
import interval_certificates as ic
import jax
import jax.numpy as jnp
import ml_dtypes
import native_certificates as nc
import numpy as np
import op_certificates as oc
import pytest
import recurrence_witness as rw
from generation_support import INTERPRETS
from jax.ad_checkpoint import checkpoint_name
from jax.extend import core as jcore
from jax.extend.core import primitives

from dew.nn.kernels import generation


def _named(value):
    """A parametrized primitive's id, its own name; any other argument's as pytest names it."""
    return value.name if isinstance(value, jcore.Primitive) else None


def _wide_exp(x):
    """`exp` of fp32 operands in float64, an fp32 cast of it rounding once more (NumPy's own float32 `exp`
    lies two steps off)."""
    return np.exp(np.asarray(x, np.float64))


@pytest.mark.parametrize(("probe", "rounded", "wrong"), [
    (ic.tanh_reach, np.tanh, np.float32(np.nan)), (ic.tanh_reach, np.tanh, np.float32(1.5)),
    (ic.exp2_reach, np.exp2, np.float32(np.nan)), (ic.exp2_reach, np.exp2, np.float32(-1.0)),
    (ic.exp2_reach, np.exp2, np.float32(np.inf)), (ic.exp_reach, _wide_exp, np.float32(np.nan)),
    (ic.exp_reach, _wide_exp, np.float32(-1.0)), (ic.exp_reach, _wide_exp, np.float32(np.inf))])
def test_a_reach_probe_refuses_a_result_no_rounding_gives(probe, rounded, wrong):
    """A lane's tanh, exp2 or exp whose result at zero is no rounding of it (a quiet NaN, a tanh past 1, a
    negative exponential, an infinite one where its value at 0 is 1) is refused before its reach is measured
    (`interval_certificates.tanh_reach`, `exp2_reach`, `exp_reach`), never read as two billion grid steps;
    the function rounded in fp32 is measured."""
    def lane(x):
        return np.where(x == 0, wrong, rounded(x).astype(np.float32))

    assert probe(lambda x: rounded(x).astype(np.float32)) <= 1
    with pytest.raises(ArithmeticError):
        probe(lane)


def test_an_operation_is_its_primitive_and_another_bearing_its_name_is_refused():
    """Check 2 knows an operation by its primitive object: one of another library's or a user's that bears
    the name of JAX's `add`, and here even computes a sum, has no contract and is refused, where a lookup by
    name certified it by JAX's sum's contract; JAX's own add of the same operands certifies."""
    named = jcore.Primitive("add")
    named.def_impl(lambda a, b: np.add(a, b))
    named.def_abstract_eval(lambda a, b: a)
    operands = np.float32([1.5, 2.25]), np.float32([3.0, -4.5])
    assert len(ct.certified(lambda a, b: named.bind(a, b), *operands)[1]) == 1
    assert ct.certified(jnp.add, *operands)[1] == []


@pytest.mark.parametrize("primitive, fn, operands", [
    (jax.lax.add_p, jnp.add, 2), (primitives.add_jaxvals_p, jnp.add, 2), (jax.lax.sub_p, jnp.subtract, 2),
    (jax.lax.mul_p, jnp.multiply, 2), (jax.lax.div_p, jnp.divide, 2), (jax.lax.sqrt_p, jnp.sqrt, 1),
    (jax.lax.rsqrt_p, jax.lax.rsqrt, 1), (jax.lax.log_p, jnp.log, 1), (jax.lax.exp_p, jnp.exp, 1),
    (jax.lax.logistic_p, jax.lax.logistic, 1), (jax.lax.log1p_p, jnp.log1p, 1),
    (jax.lax.expm1_p, jnp.expm1, 1), (jax.lax.sin_p, jnp.sin, 1), (jax.lax.cos_p, jnp.cos, 1),
    (jax.lax.log2_p, jax.lax.log2, 1), (jax.lax.tanh_p, jnp.tanh, 1)],
    ids=_named)
def test_each_contract_holds_the_lanes_own_operation_and_refuses_a_step_off_it(primitive, fn, operands):
    """The lane's own result of each operation on random float32 operands, subnormal products and
    quotients included, holds its contract at the lane's measured reach; the same result moved past
    that reach at an element (twice the reach's steps, past both neighbours of the exact value and every
    step the reach allows beyond them) breaks it there and nowhere else, and one step off breaks a
    correctly rounded operation's."""
    rng = np.random.default_rng(1)
    values = [np.float32(rng.uniform(0.01, 4, 256) * rng.choice([1, 2.0 ** -70], 256))
              for _ in range(operands)]
    if primitive in (jax.lax.sqrt_p, jax.lax.rsqrt_p, jax.lax.log_p):
        values = [np.abs(values[0])]
    result = np.asarray(jax.jit(fn)(*values))
    contract = ct.CONTRACTS[primitive]
    assert np.all(contract({}, values, result, oc.FLOAT32))
    # A cotangents' sum is held at add's reach, as it lowers as add does.
    reach = ct.lane().reach[jax.lax.add_p if primitive is primitives.add_jaxvals_p else primitive, "float32"]
    stepped = result.copy()
    stepped[3] = np.nextafter(stepped[3], np.float32(np.inf)) if stepped[3] else np.float32(1e-30)
    for _ in range(2 * max(reach, 1)):
        stepped[7] = np.nextafter(stepped[7], np.float32(-np.inf))
    held = contract({}, values, stepped, oc.FLOAT32)
    assert not held[7] and np.all(np.delete(held, [3, 7]))
    if reach == 0:
        assert not held[3]


def test_a_floats_split_is_held_exactly_and_a_step_off_either_part_breaks_it():
    """`scaled.split_p`'s contract (`certified._split_part`): the law's own split of float32 values at every
    scale, a subnormal and both zeros among them, holds it in its significand and its exponent, each a
    value's alone; a significand a step off, or an exponent one off, breaks it at that element alone (the
    merge P0's base review 3: a derivative of the law split its quotients' binades, which check 2 had no
    contract for)."""
    from dew.algebra import scaled

    x = np.float32([1.5, -3.0, 2.0 ** 100, 2.0 ** -120, 2.0 ** -140, 0.0, -0.0, 7.0 * 2.0 ** -126])
    significand, exponent = (np.asarray(part) for part in jax.jit(scaled.split_p.bind)(x))
    contract, parts = ct.CONTRACTS[scaled.split_p], ct.RESULT_OPERANDS[scaled.split_p]
    held = [contract({}, parts({}, [x], index), result, oc.FLOAT32)
            for index, result in enumerate((significand, exponent))]
    assert all(np.all(each) for each in held)
    stepped, shifted = significand.copy(), exponent.copy()
    stepped[0] = np.nextafter(stepped[0], np.float32(np.inf))
    shifted[2] += 1
    broken = contract({}, parts({}, [x], 0), stepped, oc.FLOAT32)
    assert not broken[0] and np.all(broken[1:])
    broken = contract({}, parts({}, [x], 1), shifted, oc.FLOAT32)
    assert not broken[2] and np.all(np.delete(broken, 2))


def _formed_high(anchors, joined, *, units):
    """The law's factors (`windows._factors_value`) formed `2^-12` high: a factor's fault."""
    from dew.algebra import windows

    significand, exponent = windows._factors_value(anchors, joined, units=units)
    return np.asarray(significand) * np.float32(1 + 2.0 ** -12), exponent


@pytest.mark.parametrize(("stated", "anchors"), [
    ({}, ([0.0, -1.5, -0.25], [0.0])),
    ({"scale": 0.125, "compensated": False}, ([-262144.0, -262144.0, -262144.0], [0.015625]))],
    ids=["compensated", "plain units' fold"])
def test_the_ratios_factor_check_refuses_a_factor_formed_off_its_exponential(stated, anchors):
    """`ratios.ratio_p`'s contract checks each exponential factor a ratio reads apart from the code that forms
    it (`certified._factors_hold`), the exponential of its specified exponent enclosed in mpmath: compensated
    units' exact `s (a - b)`, plain units' fold with its difference, coefficient and product each rounded in
    float32 (`certified._plain_fold`, some 0.24% off the exact exponential at a scale of 1/8 and anchors
    -262144 and 1/64, which the compensated bound refused: the merge P0's base review 12, F3). The law's own
    factors hold, and factors formed `2^-12` high are refused, which the law and the contract's own sums
    would both have read (base review 10, F6: a factor's fault passed on both sides)."""
    from dew.algebra import ratios, windows

    form = ratios.Ratio(((1.0, (("v", 0), ("e", 1, 2))),), (), 0, reduced=True, units=windows.Units(**stated))
    laid = [np.float64([1.0, 2.0, 3.0]), *map(np.float64, anchors)]
    assert ct._factors_hold(form, laid, oc.FLOAT32)
    assert not ct._factors_hold(form, laid, oc.FLOAT32, formed=_formed_high)


MOST = float(np.finfo(np.float32).max)
"""Float32's largest value."""


def test_the_ratios_contract_holds_a_refused_factor_over_a_zero_denominator_to_zero():
    """`exp(2^22) / 0`: a numerator factor past the law's ceiling (refused, NaN) over a denominator that is
    exactly zero, a row of no mass, which the law lands as +0 (`means._quotient`, whatever its numerator).
    Check 2's ratio contract holds the law's +0 and refuses a NaN in its place; it held the NaN and refused
    the +0 (the merge P0's base review 13, F3)."""
    from dew.algebra import ratios, windows

    form = ratios.Ratio(((1.0, (("v", 0), ("e", 1, 2))),), ((1.0, (("v", 3),)),), 0, reduced=True,
                       units=windows.Units(scale=1.0))
    operands = [np.float32([1.0]), np.float32([2.0 ** 22]), np.float32([0.0]), np.float32([0.0])]
    landed = np.asarray(jax.jit(lambda *xs: ratios.ratio_p.bind(*xs, form=form))(*operands))
    assert ct._ratio_holds({"form": form}, operands, landed, oc.FLOAT32)
    assert not ct._ratio_holds({"form": form}, operands, np.full_like(landed, np.nan), oc.FLOAT32)


def test_the_ratios_factor_check_refuses_a_zero_factor_its_exponent_holds_within_its_floor():
    """Anchors `-45425.75` and `0` at scale 1: the factor's exact base-2 exponent is `windows.FLOOR + 0.496`,
    within the floor and far past the rounding of the exponent the law compares with it, so a zero formed for
    it is refused, the law's own factor held; a binade either side of a cutoff passed the zero (the merge
    P0's base review 11, F4)."""
    from dew.algebra import ratios, windows

    form = ratios.Ratio(((1.0, (("v", 0), ("e", 1, 2))),), (), 0, reduced=True,
                        units=windows.Units(scale=1.0))
    laid = [np.float64([1.0]), np.float64([-45425.75]), np.float64([0.0])]

    def zero(anchors, joined, *, units):
        significand, exponent = windows._factors_value(anchors, joined, units=units)
        return np.zeros_like(np.asarray(significand)), exponent

    assert ct._factors_hold(form, laid, oc.FLOAT32)
    assert not ct._factors_hold(form, laid, oc.FLOAT32, formed=zero)


def test_a_sum_holds_in_any_order_and_a_lost_term_breaks_it():
    """A float32 sum taken left to right, pairwise or the lane's own way holds the sum's bound; a sum
    missing one term of a cancelling row breaks it."""
    rng = np.random.default_rng(2)
    terms = np.float32(rng.standard_normal((64, 512)))
    terms[0] = np.float32([1.0, 2.0 ** -12, -1.0, *([0.0] * 509)])
    params = {"axes": (1,)}
    sequential = np.array([np.float32(0) + np.cumsum(row, dtype=np.float32)[-1] for row in terms])
    for native in (np.asarray(jnp.sum(jnp.asarray(terms), 1)), sequential,
                   np.float32(terms.reshape(64, 2, 256).sum(2, dtype=np.float32).sum(1, dtype=np.float32))):
        assert np.all(ct.CONTRACTS[jax.lax.reduce_sum_p](params, [terms], native, oc.FLOAT32))
    lost = sequential.copy()
    lost[0] = np.float32(0.0)
    assert not ct.CONTRACTS[jax.lax.reduce_sum_p](params, [terms], lost, oc.FLOAT32)[0]


@pytest.mark.parametrize("reverse", [False, True], ids=["forward", "reversed"])
def test_a_cumulative_sum_holds_each_prefixs_bound_and_a_lost_term_breaks_it(reverse):
    """A cumulative sum, forward and reversed, of float32 terms over seven binades and of integers that
    wrap: the lane's own holds at every prefix; one prefix missing its largest term breaks there; an integer
    one off breaks."""
    rng = np.random.default_rng(6)
    terms = np.float32(rng.normal(size=(3, 17)) * 2.0 ** rng.integers(-3, 4, (3, 17)))
    native = np.asarray(jax.lax.cumsum(terms, axis=1, reverse=reverse))
    params = {"axis": 1, "reverse": reverse}
    assert np.all(ct.CONTRACTS[jax.lax.cumsum_p](params, [terms], native, oc.FLOAT32))
    taken = np.arange(8, 17) if reverse else np.arange(0, 9)
    lost = native.copy()
    lost[1, 8] -= terms[1, taken[np.argmax(np.abs(terms[1, taken]))]]
    assert not ct.CONTRACTS[jax.lax.cumsum_p](params, [terms], lost, oc.FLOAT32)[1, 8]
    ints = np.int32([[2 ** 31 - 1, 1, 5], [-7, 3, 2]])
    native = np.asarray(jax.lax.cumsum(ints, axis=1, reverse=reverse))
    assert np.all(ct.CONTRACTS[jax.lax.cumsum_p](params, [ints], native, None))
    assert not np.all(ct.CONTRACTS[jax.lax.cumsum_p](params, [ints], native + np.int32(1), None))


def test_a_dot_holds_its_bound_and_an_element_twice_past_it_breaks_it():
    rng = np.random.default_rng(3)
    a, b = np.float32(rng.standard_normal((5, 300))), np.float32(rng.standard_normal((300, 4)))
    params = {"dimension_numbers": (((1,), (0,)), ((), ()))}
    native = np.asarray(jax.jit(lambda a, b: jnp.dot(a, b, precision="highest"))(a, b))
    assert np.all(ct.CONTRACTS[jax.lax.dot_general_p](params, [a, b], native, oc.FLOAT32))
    off = native.copy()
    off[1, 2] += 2 * oc.gamma(300, oc.FLOAT32) * float(np.abs(a[1]) @ np.abs(b[:, 2]))
    held = ct.CONTRACTS[jax.lax.dot_general_p](params, [a, b], off, oc.FLOAT32)
    assert not held[1, 2] and held.sum() == held.size - 1


def test_a_scatter_add_holds_its_bound_and_a_lost_update_breaks_it():
    """A scatter-add of float32 updates, several landing on one element and one dropped out of range: the
    lane's own result holds each element's sum in any order, and an element missing its largest update
    breaks there alone; an integer scatter-add wraps, and one off breaks."""
    rng = np.random.default_rng(7)
    operand = np.float32(rng.standard_normal((6, 3)))
    indices = np.int32([[1], [4], [1], [1], [9]])
    updates = np.float32(rng.standard_normal((5, 3)) * 2.0 ** rng.integers(-6, 6, (5, 3)))

    def added(operand, indices, updates):
        return operand.at[indices[:, 0]].add(updates, mode="drop")

    params, given, (native,) = _first_equation(added, [operand, indices, updates], jax.lax.scatter_add_p)
    native = np.asarray(native)
    contract = ct.CONTRACTS[jax.lax.scatter_add_p]
    assert np.all(contract(params, given, native, oc.FLOAT32))
    lost = native.copy()
    lost[1, 0] -= updates[[0, 2, 3], 0][np.argmax(np.abs(updates[[0, 2, 3], 0]))]
    held = contract(params, given, lost, oc.FLOAT32)
    assert not held[1, 0] and held.sum() == held.size - 1
    ints = [np.int32([[2 ** 31 - 1], [0]]), np.int32([[0], [0]]), np.int32([[1], [5]])]
    params, given, (native,) = _first_equation(lambda o, i, u: o.at[i[:, 0]].add(u), ints,
                                               jax.lax.scatter_add_p)
    assert np.all(contract(params, given, np.asarray(native), None))
    assert not np.all(contract(params, given, np.asarray(native) + np.int32(1), None))


@pytest.mark.parametrize("ragged", ["rows", "contracting"])
def test_a_ragged_dot_holds_each_groups_bound_and_an_element_twice_past_it_breaks_it(ragged):
    """A ragged dot in each form a mixture of experts takes: each row times its group's weights (its
    forward, its input's gradient) and each group's rows alone summed (its weights' gradient), with rows
    past every group. The lane's own result holds every element's sum in any order, and one element moved
    twice its bound breaks there alone."""
    rng = np.random.default_rng(8)
    sizes = np.int32([3, 0, 4])
    lhs = np.float32(rng.standard_normal((9, 5)))
    if ragged == "rows":
        rhs = np.float32(rng.standard_normal((3, 5, 4)))

        def product(lhs, rhs, sizes):
            return jax.lax.ragged_dot(lhs, rhs, sizes, precision="highest")
    else:
        rhs = np.float32(rng.standard_normal((9, 4)))
        numbers = jax.lax.RaggedDotDimensionNumbers(dot_dimension_numbers=(((0,), (0,)), ((), ())),
                                                     lhs_ragged_dimensions=(0,), rhs_group_dimensions=())

        def product(lhs, rhs, sizes):
            return jax.lax.ragged_dot_general(lhs, rhs, sizes, numbers, precision="highest")

    params, given, (native,) = _first_equation(product, [lhs, rhs, sizes], primitives.ragged_dot_general_p)
    native = np.asarray(native)
    contract = ct.CONTRACTS[primitives.ragged_dot_general_p]
    assert np.all(contract(params, given, native, oc.FLOAT32))
    off = native.copy()
    at = (1, 2) if ragged == "rows" else (2, 1, 2)
    off[at] += 2 * oc.gamma(9, oc.FLOAT32) * float(np.abs(lhs).sum() * np.abs(rhs).max())
    held = contract(params, given, off, oc.FLOAT32)
    assert not held[at] and held.sum() == held.size - 1


@pytest.mark.parametrize("power", [-7, -2, 3, 8])
def test_an_integer_power_holds_its_chain_of_roundings_and_a_value_twice_past_it_breaks_it(power):
    """x to an integer power, by squarings and multiplies and a reciprocal where the power is negative: the
    lane's own result holds within its roundings' bound of the exact power, a zero's pole and an infinity's
    power named exactly; a value twice the bound off, or a negative zero's power of the other sign, breaks
    there alone."""
    rng = np.random.default_rng(9)
    x = np.float32(rng.uniform(0.25, 4, 64) * rng.choice([-1, 1], 64))
    x[:3] = np.float32([0.0, np.inf, -0.0])
    native = np.asarray(jax.lax.integer_pow(x, power))
    contract = ct.CONTRACTS[jax.lax.integer_pow_p]
    params = {"y": power}
    assert np.all(contract(params, [x], native, oc.FLOAT32))
    off = native.copy()
    off[5] = np.float32(float(off[5]) * (1 + 2 * oc.gamma(abs(power) + 1, oc.FLOAT32)))
    held = contract(params, [x], off, oc.FLOAT32)
    assert not held[5] and held.sum() == held.size - 1
    # A negative zero's power, of its sign or a pole of it, with its sign flipped.
    off = native.copy()
    off[2] = -off[2]
    held = contract(params, [x], off, oc.FLOAT32)
    assert not held[2] and held.sum() == held.size - 1


def test_a_computation_is_certified_through_its_calls_and_a_primitive_without_a_contract_refused():
    """`certified` runs a jitted call's and a cond's bodies one primitive at a time, and finds the
    primitive no contract covers, by its path."""
    def computed(x, flag):
        inner = jax.jit(lambda x: jnp.log(x * x + 1))(x)
        return jax.lax.cond(flag, lambda v: v * 2, lambda v: v - 1, inner)

    x = np.float32(np.linspace(0.1, 3, 32))
    outputs, findings = ct.certified(computed, x, np.bool_(1))
    assert findings == []
    # The op-by-op run's outputs are the operations' own: x·x, + 1, log, · 2, each the lane's.
    stepped = np.asarray(jnp.multiply(jnp.log(jnp.add(jnp.multiply(x, x), np.float32(1))), np.float32(2)))
    np.testing.assert_array_equal(outputs, stepped)
    _, findings = ct.certified(lambda x: jnp.tan(x), x)
    assert len(findings) == 1 and "no contract for tan" in findings[0]
    with pytest.raises(AssertionError):
        ct.assert_certified(lambda x: jnp.tan(x), lambda seed: (x,), "tangent", seeds=1)


def test_check2_refuses_a_run_of_no_seeds():
    """`assert_certified` over no seeds checks nothing and is refused (row 13546), however uncertifiable
    the function: the tangent the run-wide control already refuses at one seed."""
    x = np.float32(np.linspace(0.1, 3, 32))
    for seeds in (0, -1):
        with pytest.raises(ValueError):
            ct.assert_certified(lambda x: jnp.tan(x), lambda seed: (x,), "tangent", seeds=seeds)


def _first_equation(fn, operands, primitive):
    """The first equation binding `primitive` check 2 holds running `fn` on `operands`
    (`certified.observing`): its params, the operands its contract was given and its results."""
    with ct.observing() as seen:
        ct.certified(fn, *operands)
    found = next(((params, given, results) for held, params, given, results in seen if held is primitive),
                 None)
    assert found is not None, f"no {primitive.name} equation"
    return found


def _off_by_one_element(result):
    """`result` with its first element moved by one step of its storage (a flipped low bit)."""
    wrong = np.array(result, copy=True)
    flat = wrong.reshape(-1)
    if flat.dtype == np.bool_:
        flat[0] = not flat[0]
    elif np.issubdtype(flat.dtype, np.integer):
        flat[0] = flat[0] + 1
    else:
        bits = flat.view(ct._bits(flat).dtype)
        bits[0] ^= 1
    return wrong


@pytest.mark.parametrize("primitive, fn, operands", [
    (jax.lax.pad_p, lambda a: jax.lax.pad(a, np.float32(-3), ((1, 2, 0), (-1, 1, 2))),
     [np.float32(np.arange(12).reshape(3, 4))]),
    (jax.lax.iota_p, lambda: jax.lax.broadcasted_iota(jnp.int32, (3, 5), 1), []),
    (jax.lax.gather_p, lambda a, i: a[i],
     [np.float32(np.arange(20).reshape(5, 4)), np.int32([[4], [0], [2]])]),
    (jax.lax.gather_p, lambda a, i: jnp.take_along_axis(a, i, axis=1, mode="clip"),
     [np.float32(np.arange(20).reshape(5, 4)), np.int32([[0, 9], [3, -2], [1, 1], [2, 0], [3, 3]])]),
    (jax.lax.gather_p, lambda a, i: jnp.take(a, i, axis=0, mode="fill", fill_value=-1.0),
     [np.float32(np.arange(20).reshape(5, 4)), np.int32([1, 7, -1, 4])]),
    (jax.lax.gather_p, lambda a, i: jax.vmap(lambda row, at: row[at])(a, i),
     [np.float32(np.arange(20).reshape(5, 4)), np.int32([3, 0, 1, 2, 3])]),
    (jax.lax.gather_p, lambda a, i: jnp.take_along_axis(a, i, axis=1, mode="clip"),
     [np.arange(20).reshape(5, 4).astype(ml_dtypes.bfloat16),
      np.int32([[0, 9], [3, -2], [1, 1], [2, 0], [3, 3]])]),
    (jax.lax.gather_p, lambda a, i: a[i],
     [np.arange(20).reshape(5, 4).astype(ml_dtypes.bfloat16), np.int32([[4], [0], [2]])]),
    (jax.lax.stack_p, lambda a, b: jnp.stack([a, b], axis=1), [np.float32([1, 2, 3]), np.float32([4, 5, 6])]),
    (jax.lax.optimization_barrier_p, lambda a, b: jax.lax.optimization_barrier((a, b)),
     [np.float32([1, 2]), np.float32([[3, 4, 5]])]),
    (jax.lax.rev_p, lambda a: jax.lax.rev(a, (0, 1)), [np.float32(np.arange(12).reshape(3, 4))]),
    (jax.lax.split_p, lambda a: jax.lax.split(a, (1, 3), axis=1), [np.float32(np.arange(12).reshape(3, 4))]),
    (primitives.name_p, lambda a: checkpoint_name(a, "held"), [np.float32([1, 2, 3])]),
    (jax.lax.dynamic_slice_p, lambda a, i: jax.lax.dynamic_slice(a, (i, 1), (2, 2)),
     [np.float32(np.arange(12).reshape(4, 3)), np.int32(3)]),
    (jax.lax.sort_p, jax.lax.sort, [np.float32([2, -0.0, 0.0, np.nan, -np.inf, 1, 1, -1])]),
    (jax.lax.sort_p, lambda k, v: jax.lax.sort((k, v), num_keys=1, is_stable=True),
     [np.int32([3, 1, 3, 0, 1]), np.int32([0, 1, 2, 3, 4])]),
    (jax.lax.sort_p, lambda k, v: jax.lax.sort((k, v), num_keys=1, is_stable=True),
     [np.float32([0.0, -np.nan, -0.0, 1, np.nan]), np.int32([0, 1, 2, 3, 4])]),
    (jax.lax.top_k_p, lambda a: jax.lax.top_k(a, 3),
     [np.float32([[1, np.nan, -0.0, 0.0, 2], [1, 1, 1, -1, 0]])]),
    (jax.lax.unstack_p, lambda a: jnp.unstack(a, axis=1), [np.float32(np.arange(12).reshape(3, 4))]),
    (jax.lax.tile_p, lambda a: jnp.tile(a, 3), [np.int32([1, 2])]),
    (jax.lax.stop_gradient_p, jax.lax.stop_gradient, [np.float32([1, -0.0, 3])]),
    (jax.lax.xor_p, jnp.bitwise_xor, [np.uint32([1, 5, 2 ** 31]), np.uint32([3, 3, 1])]),
    (jax.lax.shift_right_arithmetic_p, jax.lax.shift_right_arithmetic,
     [np.int32([-8, 8, -1, 5]), np.int32([1, 2, 40, -1])]),
    (jax.lax.rem_p, jax.lax.rem, [np.int32([-7, 7, -7, 9]), np.int32([3, -3, -3, 4])]),
    (jax.lax.rem_p, jax.lax.rem, [np.float32([-7.5, 7.25, 1e10, -0.0]), np.float32([2, -3, 3, 5])]),
    (jax.lax.sign_p, jax.lax.sign, [np.float32([-0.0, 0.0, -2.5, np.nan, np.inf])]),
    (jax.lax.sign_p, jax.lax.sign, [np.int32([-5, 0, 7])]),
    (jax.lax.round_p, lambda a: jax.lax.round(a, jax.lax.RoundingMethod.TO_NEAREST_EVEN),
     [np.float32([0.5, 1.5, 2.5, -0.5, -2.5, 0.49999997, 1e10])]),
    (jax.lax.round_p, lambda a: jax.lax.round(a, jax.lax.RoundingMethod.AWAY_FROM_ZERO),
     [np.float32([0.5, 1.5, 2.5, -0.5, -2.5, 0.49999997, 1e10])]),
    (jax.lax.reduce_precision_p, lambda a: jax.lax.reduce_precision(a, exponent_bits=8, mantissa_bits=7),
     [np.float32([2.0 ** -130, 2.0 ** -140, 1 + 2.0 ** -8, 1 + 3 * 2.0 ** -8, 3.4e38, np.nan])]),
    (jax.lax.reduce_precision_p, lambda a: jax.lax.reduce_precision(a, exponent_bits=4, mantissa_bits=3),
     [np.float32([2.0 ** -9, 2.0 ** -12, 1 + 2.0 ** -4, 1 + 3 * 2.0 ** -4, 250.0, -248.0])]),
    (jax.lax.scatter_p, lambda a, i, u: a.at[i[:, 0]].set(u, mode="drop"),
     [np.float32(np.arange(12).reshape(4, 3)), np.int32([[2], [0], [7]]),
      np.float32(-np.arange(9).reshape(3, 3))]),
    (jax.lax.scatter_p, lambda a, i, u: a.at[i[:, 0]].set(u),
     [np.zeros((4, 2), bool), np.int32([[3], [1]]), np.ones((2, 2), bool)]),
    (jax.lax.ceil_p, jnp.ceil, [np.float32([-0.5, 0.5, 2.0, -2.25, 1e10, -0.0, np.inf])]),
    (jax.lax.clz_p, jax.lax.clz, [np.int32([0, 1, -1, 2 ** 30, 255])]),
    (jax.lax.argmax_p, lambda a: jnp.argmax(a, axis=1),
     [np.float32([[1, 3, 3, 2], [-0.0, 0.0, -1, -2], [-np.inf, -np.inf, -np.inf, -np.inf]])]),
    (jax.lax.dynamic_update_slice_p, lambda a, u, i: jax.lax.dynamic_update_slice(a, u, (i, 1)),
     [np.float32(np.arange(12).reshape(4, 3)), np.float32(-np.ones((2, 2))), np.int32(3)]),
], ids=["pad", "iota", "gather", "gather clipped", "gather filled", "gather batched", "gather clipped bf16",
        "gather bf16", "stack", "barrier", "rev", "split", "name", "dynamic slice clamped", "sort",
        "sort keyed", "sort keyed zeros and nans", "top_k", "unstack",
        "tile", "stop_gradient", "xor", "shift", "rem", "rem float", "sign", "sign int", "round even",
        "round away", "reduce to bf16", "reduce to e4m3", "scatter", "scatter bool", "ceil", "clz",
        "argmax", "dynamic update slice clamped"])
def test_each_move_holds_its_own_result_and_refuses_one_element_off_it(primitive, fn, operands):
    """Every move check 2 certifies by a numpy oracle of XLA's semantics (`CONTRACTS`), padding with
    interior and negative edges, an iota, a gather in each mode and batched, a stack, an optimization
    barrier of two operands, a reversal, a split in two, a checkpoint primitive, a dynamic slice clamped to
    fit,
    a sort in the total order (its zeros and NaNs placed) and keyed (its zeros tied and its NaNs, either
    sign, last), a top_k, an unstack, a tile, a
    stop_gradient, the integer bit operations, a remainder, a sign, a rounding to an integral value either
    way, a reduction of precision to bfloat16 and to E4M3 (subnormals, ties and overflow among them) and a
    scatter: the program certifies,
    its contract holding the lane's own result at every element, and the contract refuses that result
    with one element a step off."""
    assert ct.certified(fn, *operands)[1] == []
    params, given, results = _first_equation(fn, operands, primitive)
    contract = ct.CONTRACTS[primitive]
    for index, result in enumerate(results):
        native = np.asarray(result)
        # As `_held` hands it: a result of its own position reads its own part of the operands alone.
        operands = (ct.RESULT_OPERANDS[primitive](params, given, index) if primitive in ct.RESULT_OPERANDS
                    else given)
        assert np.all(contract(params, operands, native, None)), primitive
        assert not np.all(contract(params, operands, _off_by_one_element(native), None)), primitive


def test_one_minus_square_is_held_as_its_lowered_product_and_a_value_past_its_roundings_breaks_it():
    """lax.one_minus_square (tanh's derivative) certifies as the program JAX lowers it to, (1 + x)(1 - x):
    the lane's own result within its three roundings of the exact 1 - x², its overflow past fp32's range,
    its NaN and its infinities as that program makes them, and at x = ±1 its exact +0; a result four steps
    off is refused, as are a -0 or a subnormal at x = ±1 and a zero at either one's inner neighbour (row
    13502)."""
    # Past fp32's range the product overflows (2^64 and 2^100 to -inf) where 1 - x² itself is finite; just
    # below 2^64 its rounded factors' product, 2^128 - 2^105 + 2^80, is finite and so is its result.
    below = np.nextafter(np.float32(2.0 ** 64), np.float32(0))
    values = np.float32([0.0, 0.5, -0.999, 1.0, 3.0, 1e-20, 2.0 ** -70, np.inf, np.nan, 1.8e19, 2.0 ** 64,
                         2.0 ** 100, below])
    assert ct.certified(jax.lax.one_minus_square, values)[1] == []
    native = np.asarray(jax.lax.one_minus_square(values))
    contract = ct.CONTRACTS[jax.lax.one_minus_square_p]
    assert np.all(contract({}, [values], native, oc.FLOAT32))
    stepped = native.copy()
    for _ in range(4):
        stepped[1] = np.nextafter(stepped[1], np.float32(np.inf))
    assert list(np.flatnonzero(~contract({}, [values], stepped, oc.FLOAT32))) == [1]
    # An infinity where the product is finite, and a finite value where it overflows, are refused.
    mutant = native.copy()
    mutant[-1], mutant[-2] = -np.inf, np.float32(-3e38)
    assert list(np.flatnonzero(~contract({}, [values], mutant, oc.FLOAT32))) == [len(values) - 2,
                                                                                 len(values) - 1]
    # At x = ±1 a factor is exactly zero and so is the product, +0, which no rounding moves.
    inside = np.nextafter(np.float32(1), np.float32(0))
    ends = np.float32([1.0, -1.0, inside, -inside])
    native = np.asarray(jax.lax.one_minus_square(ends))
    assert np.all(contract({}, [ends], native, oc.FLOAT32)) and not np.signbit(native[:2]).any()
    for wrong in (np.float32(-0.0), np.float32(1e-45)):
        mutant = native.copy()
        mutant[:2] = wrong
        assert list(np.flatnonzero(~contract({}, [ends], mutant, oc.FLOAT32))) == [0, 1]
    mutant = native.copy()
    mutant[2:] = 0.0
    assert list(np.flatnonzero(~contract({}, [ends], mutant, oc.FLOAT32))) == [2, 3]


def test_a_move_of_keys_holds_their_data_and_a_word_off_breaks_it():
    """A broadcast of PRNG keys, as a step's key reaches every row of a draw, moves each key's data whole:
    the lane's own result holds, and one word of one key's data off breaks it there alone."""
    keys = jax.random.split(jax.random.key(3), 2)

    def broadcast(keys):
        return jax.random.key_data(jax.lax.broadcast_in_dim(keys, (3, 2), (1,)))

    assert ct.certified(broadcast, keys)[1] == []
    params, given, (result,) = _first_equation(lambda keys: jax.lax.broadcast_in_dim(keys, (3, 2), (1,)),
                                               [keys], jax.lax.broadcast_in_dim_p)
    contract = ct.CONTRACTS[jax.lax.broadcast_in_dim_p]
    assert np.all(contract(params, given, result, None))
    words = np.array(jax.random.key_data(result))
    words[1, 0, 0] ^= 1
    held = contract(params, given, jax.random.wrap_key_data(words), None)
    assert not held[1, 0] and held.sum() == held.size - 1


def test_a_compensated_sum_holds_its_pairs_and_a_pair_a_step_off_breaks():
    """A compensated pair reduction (`dew.nn.precision.summed_pairs`', its combine `renormalized_add`)
    certifies: its `(hi, lo)` pairs hold the exact sum to fp32's precision squared, and a pair whose `hi` is
    a step off, an error a plain sum's rounding could make, breaks there alone, as a non-finite `hi` of a sum
    near the range's top that cannot overflow does."""
    from dew.nn.precision import compensated_sum, summed_pairs

    def pairs(x):
        return summed_pairs((x, jnp.zeros_like(x)), (1,))

    rng = np.random.default_rng(10)
    values = np.float32(rng.standard_normal((3, 64)) * 2.0 ** rng.integers(-8, 8, (3, 64)))
    assert ct.certified(lambda x: compensated_sum(x, (1,)), values)[1] == []
    params, given, results = _first_equation(pairs, [values], jax.lax.reduce_p)
    held = ct._pair_held(params, given, [np.asarray(result) for result in results], oc.FLOAT32)
    assert all(np.all(ok) for ok in held)
    high = _off_by_one_element(np.asarray(results[0]))
    held = ct._pair_held(params, given, [high, np.asarray(results[1])], oc.FLOAT32)
    assert not held[0][0] and held[0].sum() == held[0].size - 1
    # Sums near the range's top that no order overflows, the largest value alone and as two halves among
    # them: a non-finite `hi` breaks each.
    largest = np.finfo(np.float32).max
    top = np.float32([[2.0 ** 127, 0], [largest, 0], [largest / 2, largest / 2]])
    params, given, results = _first_equation(pairs, [top], jax.lax.reduce_p)
    native = [np.asarray(result) for result in results]
    assert all(np.all(ok) for ok in ct._pair_held(params, given, native, oc.FLOAT32))
    for wrong in (np.nan, np.inf, -np.inf):
        high = np.full(3, wrong, np.float32)
        held = ct._pair_held(params, given, [high, np.asarray(results[1])], oc.FLOAT32)
        assert not held[0].any(), wrong
    # Two largest values overflow in every order, a TwoSum of an infinite sum making both halves NaN: the
    # lane's NaN pair holds, an infinity of either sign breaks it.
    twice = np.float32([[largest, largest]])
    params, given, results = _first_equation(pairs, [twice], jax.lax.reduce_p)
    native = [np.asarray(result) for result in results]
    assert np.isnan(native[0]).all()
    assert all(np.all(ok) for ok in ct._pair_held(params, given, native, oc.FLOAT32))
    for wrong in (np.inf, -np.inf):
        held = ct._pair_held(params, given, [np.float32([wrong]), native[1]], oc.FLOAT32)
        assert not held[0].any(), wrong


def test_a_one_pass_compensated_sum_holds_its_plain_sum_and_one_a_term_short_breaks():
    """A compensated sum's one-pass reduction (`dew.nn.precision.summed_total`'s, its combine
    `_paired_and_plain`) certifies its pair and its plain sum, the total's inf or NaN fallback, as a plain
    reduction's of its terms (in any order, its zero start no term): a plain sum short its row's largest
    term, the fault the contract exists for, breaks that row alone; a pair whose `hi` is a step off breaks
    the pair's verdicts there and not the plain one's (row 11842); a plain sum past three terms' allowance
    but within four's breaks, where the start once counted as a term held it, and an empty axis's plain
    sum of -0 breaks (row 11840)."""
    from dew.nn.precision import compensated_sum

    def one_pass(values):
        params, given, results = _first_equation(lambda x: compensated_sum(x, (1,)), [values],
                                                 jax.lax.reduce_p)
        return params, given, [np.asarray(result) for result in results]

    rng = np.random.default_rng(11)
    values = np.float32(rng.standard_normal((3, 64)) * 2.0 ** rng.integers(-8, 8, (3, 64)))
    params, given, native = one_pass(values)
    assert all(np.all(ok) for ok in ct._pair_and_plain_held(params, given, native, oc.FLOAT32))
    short = native[2].copy()
    short[0] = np.float32(np.sum(np.delete(values[0], np.argmax(np.abs(values[0]))), dtype=np.float64))
    plain = ct._pair_and_plain_held(params, given, [*native[:2], short], oc.FLOAT32)[2]
    assert not plain[0] and plain[1:].all()
    high, low, plain = ct._pair_and_plain_held(params, given, [_off_by_one_element(native[0]), *native[1:]],
                                                oc.FLOAT32)
    assert not high[0] and not low[0] and high[1:].all() and plain.all()

    # Three ones: the first float32 past their three terms' bound (`_terms_hold`), which the zero start
    # read as a fourth term held.
    params, given, native = one_pass(np.ones((1, 3), np.float32))
    terms, flushes = np.ones((1, 3)), ct.lane().flushes
    past = np.float32(3.0)
    while ct._terms_hold(np.float32([past]), terms, oc.FLOAT32, flushes)[0]:
        past = np.nextafter(past, np.float32(np.inf))
    started = np.concatenate([np.zeros((1, 1)), terms], -1)
    assert ct._terms_hold(np.float32([past]), started, oc.FLOAT32, flushes)[0]
    assert not ct._pair_and_plain_held(params, given, [*native[:2], np.float32([past])], oc.FLOAT32)[2][0]

    # An empty axis: its sums the reduction's zero, +0 held and -0 broken.
    params, given, native = one_pass(np.zeros((2, 0), np.float32))
    assert ct._pair_and_plain_held(params, given, native, oc.FLOAT32)[2].all()
    negative = np.full_like(native[2], -0.0)
    assert not ct._pair_and_plain_held(params, given, [*native[:2], negative], oc.FLOAT32)[2].any()


@pytest.mark.parametrize("predict", [False, True])
def test_a_rows_online_softmax_holds_its_terms_and_a_sum_or_column_off_breaks(predict, monkeypatch):
    """A row's online softmax (`dew.objectives.lm.chunked._row_terms`' reduction), as its users run it,
    without the suite's float64 CPU reductions: its maximum exact, its sums of exponentials within their
    bound and, where it predicts, the maximum's first column; a sum a thousandth off, or a column one off,
    breaks that row alone."""
    from dew.nn.precision import WIDE_CPU_ARITHMETIC
    from dew.objectives.lm.chunked import _row_terms

    monkeypatch.delenv(WIDE_CPU_ARITHMETIC, raising=False)

    rng = np.random.default_rng(11)
    logits = np.float32(rng.standard_normal((4, 48)) * 4)
    logits[1, 7] = logits[1, 30] = logits[1].max() + 1
    labels = np.int32([3, 0, 47, 12])

    def terms(logits, labels):
        return _row_terms(logits, predict, labels)

    assert ct.certified(terms, logits, labels)[1] == []
    params, given, results = _first_equation(terms, [logits, labels], jax.lax.reduce_p)
    native = [np.asarray(result) for result in results]
    assert all(np.all(ok) for ok in ct._softmax_held(params, given, native, oc.FLOAT32))
    wrong = [value.copy() for value in native]
    wrong[1][2] *= np.float32(1.001)
    held = ct._softmax_held(params, given, wrong, oc.FLOAT32)
    assert not held[1][2] and held[1].sum() == held[1].size - 1
    if predict:
        wrong = [value.copy() for value in native]
        wrong[3][1] += 1
        held = ct._softmax_held(params, given, wrong, oc.FLOAT32)
        assert not held[3][1] and held[3].sum() == held[3].size - 1


def test_a_key_made_and_folded_holds_its_bits_and_one_off_breaks():
    """A key made from a seed and folded with data, inside a program, holds the bits a separate key of the
    same seed and data has; one bit off breaks it."""
    seed, data = np.uint32(7), np.uint32(42)

    def keyed(seed, data):
        return jax.random.key_data(jax.random.fold_in(jax.random.key(seed), data))

    assert ct.certified(keyed, seed, data)[1] == []
    for primitive in (primitives.random_seed_p, primitives.random_fold_in_p):
        params, given, (result,) = _first_equation(keyed, [seed, data], primitive)
        contract = ct.CONTRACTS[primitive]
        assert np.all(contract(params, given, result, None)), primitive
        data_of = np.array(jax.random.key_data(result))
        data_of.reshape(-1)[0] ^= 1
        assert not np.all(contract(params, given, jax.random.wrap_key_data(data_of), None)), primitive


def test_an_integer_division_truncates_wraps_and_refuses_one_off():
    """An integer division truncates toward zero, its most negative value over -1 wrapping to itself, at
    every width: the lane's own result holds, and one off breaks."""
    a = np.int32([-7, 7, -7, 9, -(2 ** 31)])
    b = np.int32([2, -2, -2, 4, -1])
    native = np.asarray(jax.lax.div(a, b))
    contract = ct.CONTRACTS[jax.lax.div_p]
    assert np.all(contract({}, [a, b], native, None))
    assert not np.all(contract({}, [a, b], native + np.int32(1), None))
    # At a width past int64's magnitudes: the most negative int64 halved, an unsigned value past int64.
    for a, b, quotient in ((np.int64([-(2 ** 63)]), np.int64([2]), np.int64([-(2 ** 62)])),
                           (np.uint64([2 ** 64 - 2]), np.uint64([2]), np.uint64([2 ** 63 - 1]))):
        assert contract({}, [a, b], quotient, None).all()
        assert not contract({}, [a, b], quotient + quotient.dtype.type(1), None).any()


def test_calls_are_certified_inside_and_unsupported_types_refused():
    """A rematerialised body is run one primitive at a time; a float16, float64-free complex or float8
    value has no contract of ours, and a key's wrapping is held to its data."""
    x = np.float32(np.linspace(1, 2, 8))
    _, findings = ct.certified(jax.checkpoint(lambda x: jnp.log(x) * x), x)
    assert findings == []
    _, findings = ct.certified(jax.checkpoint(lambda x: jnp.tan(x)), x)
    assert findings and "remat" in findings[0] and "tan" in findings[0]
    for dtype in (jnp.float16, jnp.complex64, jnp.float8_e4m3fn):
        _, findings = ct.certified(lambda x, dtype=dtype: x.astype(dtype).reshape(2, 4), x)
        assert findings and "no format" in findings[0], dtype
    data = np.uint32([0, 7])
    assert ct.certified(lambda data: jax.random.key_data(jax.random.wrap_key_data(data)), data)[1] == []


def _truncating_sum(values: np.ndarray) -> np.float32:
    """`values` summed in fp32 in their order, each add truncated toward zero, as a tensor core adds: the
    exact sum as TwoSum's high and low parts, its nearest fp32 value stepped toward zero wherever that
    overshoots the exact sum, low part included."""
    total = np.float32(0)
    for value in values:
        high, low = oc.two_sum(np.float64(total), np.float64(value))
        stepped = np.float32(high)
        # The nearest value less the exact sum is (stepped - high) - low, its first difference exact.
        beyond = np.float64(stepped) - high
        if (high > 0 and beyond > low) or (high < 0 and beyond < low):
            stepped = np.nextafter(stepped, np.float32(0))
        total = stepped
    return total


def _outer(left, right) -> np.ndarray:
    """`[rows, columns, depth]`: each element's products, its row of `left` times its row of `right`."""
    return left[:, None, :] * right[None, :, :]


def _without(products: nc.Terms, at) -> nc.Terms:
    """`products` with each element's term at `at` (`[...]`, an index along the last axis) lost."""
    exact, magnitudes = products.exact.copy(), products.magnitudes.copy()
    for found in (exact, magnitudes):
        np.put_along_axis(found, np.asarray(at)[..., None], 0.0, -1)
    return nc.Terms(exact, magnitudes)


def _truncating_sums(products: np.ndarray, rng) -> np.ndarray:
    """Each element's `products` (summed along the last axis) summed by `_truncating_sum` in an order of its
    own, as float64."""
    flat = products.reshape(-1, products.shape[-1])
    return np.asarray([_truncating_sum(row[rng.permutation(row.size)]) for row in flat],
                      np.float64).reshape(products.shape[:-1])


def _stepped_sums(products: np.ndarray, width: int, rng, exact: bool) -> list[np.ndarray]:
    """The fp32 accumulator of each element's `products` (summed along the last axis) after each depth step
    of `width` of them, from zero: each step's partial summed from zero by truncating adds in an order of its
    own and added by an IEEE add (`exact`, as exact sums promote it), or each step's products added into the
    accumulator itself by truncating adds, as the tensor cores add without exact sums."""
    flat = products.reshape(-1, products.shape[-1])
    states = [np.zeros(flat.shape[0], np.float32)]
    for start in range(0, flat.shape[-1], width):
        rows = (row[rng.permutation(row.size)] for row in flat[:, start:start + width])
        states.append(np.asarray([np.float32(running + _truncating_sum(row)) if exact else
                                  _truncating_sum(np.concatenate([[running], row]))
                                  for running, row in zip(states[-1], rows, strict=True)], np.float32))
    return [np.asarray(state, np.float64).reshape(products.shape[:-1]) for state in states]


def _steps_held(states: list, products: nc.Terms, width: int) -> list[np.ndarray]:
    """Each depth step's witness (`promoted_step_holds`) of `states`, the accumulators `_stepped_sums` gives,
    against the true `products`."""
    return [nc.promoted_step_holds(before, after, products[..., j * width:(j + 1) * width], flushes=False)
            for j, (before, after) in enumerate(itertools.pairwise(states))]


def _steps_apart(states: list, products: nc.Terms, width: int, fault_ends) -> list[np.ndarray]:
    """Each depth step's separation (`separated`) of the witness's interval on the true `products`
    (`promoted_step_ends`) from a fault's, `fault_ends(before, step)` of the accumulator before the step and
    the step's slice of the depth."""
    def apart(j, before):
        step = slice(j * width, (j + 1) * width)
        return nc.separated(nc.promoted_step_ends(before, before, products[..., step], flushes=False),
                            fault_ends(before, step))

    return [apart(j, before) for j, before in enumerate(states[:-1])]


def test_a_native_dot_holds_truncating_sums_in_any_order_and_refuses_a_lost_product_or_a_narrow_partial():
    """The native-dot contract (row 2084's link 1): a GEMM's output summed from its exact bf16 products in
    fp32 by truncating adds in any order, then rounded once to bf16 (or kept in fp32), holds at every
    element, same-sign products included, whose truncations all err one way. Each fault is refused where it
    lands (`assert_refused`): the same sums with their largest product lost, at more than 95% of the
    elements; and the first half's partial rounded to bf16 before an IEEE add of the rest's, as the native
    fault adds them, wherever that rounding outweighs the sum's own: at more than 65% of the elements of
    Gaussian draws, whose partials sometimes cancel to a bf16 value's neighbourhood, and more than 90% of
    draws of one sign."""
    rng = np.random.default_rng(3)
    for signed in (True, False):
        left, right = (np.asarray(ml_dtypes.bfloat16(rng.normal(size=shape) if signed else
                                                     rng.uniform(0.5, 2.0, size=shape)), np.float64)
                       for shape in ((16, 128), (4, 128)))
        products = nc.terms(_outer, left, right, fmt=oc.BFLOAT16)
        summed = _truncating_sums(products.exact, rng)
        for out, native in ((oc.FLOAT32, summed), (oc.BFLOAT16, summed.astype(ml_dtypes.bfloat16))):
            held = nc.native_dot_holds(np.asarray(native, np.float64), products, out, flushes=False)
            assert np.all(held), (signed, out.name)
        lost = _without(products, np.argmax(np.abs(products.exact), -1))
        first, rest = (_truncating_sums(half.exact, rng) for half in (products[..., :64], products[..., 64:]))
        narrow = np.float32(first.astype(ml_dtypes.bfloat16)) + np.float32(rest)
        narrowed = nc.narrow_partial_ends(products[..., :64], products[..., 64:], flushes=False)
        truth = nc.native_dot_ends(products, oc.FLOAT32, flushes=False)
        fault_lost = nc.native_dot_ends(lost, oc.FLOAT32, flushes=False)
        # One sign's partials never cancel near a bf16 value: the emulation's claim there is 0.9.
        for faulty, fault, share in ((_truncating_sums(lost.exact, rng), fault_lost, nc.LOST_SHARE),
                                     (narrow, narrowed, nc.NARROW_SHARE if signed else 0.9)):
            held = nc.native_dot_holds(np.asarray(faulty, np.float64), products, oc.FLOAT32, flushes=False)
            nc.assert_refused(held, nc.separated(truth, fault), share)


def test_a_native_dot_holds_tf32_products_and_refuses_bf16_ones_tf32_ones_for_bf16_and_a_truncation():
    """The TF32 contract (row 2084's link 2): a GEMM of fp32 operands at the default precision, its products
    of their TF32 values (`tf32_operand`) summed in fp32 by truncating adds in any order, holds at every
    element; the products of its operands' bf16 values where TF32 is declared, its TF32 products where bf16
    ones are, and the products of its operands truncated to TF32 where the tensor cores round them are each
    refused where they land (`assert_refused`): the first two at more than 85% of the elements, the
    truncation at more than 75% of Gaussian draws, whose products' errors partly cancel, and at more than 95%
    of draws of one sign, whose products all err toward zero."""
    rng = np.random.default_rng(5)

    def bf16(value):
        return np.asarray(value.astype(ml_dtypes.bfloat16), np.float64)

    for signed in (True, False):
        left, right = (np.asarray((rng.normal(size=shape) if signed else rng.uniform(0.5, 2.0, size=shape))
                                  .astype(np.float32), np.float64) for shape in ((32, 128), (8, 128)))
        tf32, wide, truncated = (nc.terms(_outer, read(left), read(right), fmt=fmt) for read, fmt in (
            (oc.tf32_operand, oc.TFLOAT32), (bf16, oc.BFLOAT16),
            (lambda value: oc.truncated(value, oc.TFLOAT32), oc.TFLOAT32)))
        native = _truncating_sums(tf32.exact, rng)
        assert np.all(nc.native_dot_holds(native, tf32, oc.FLOAT32, flushes=False)), signed
        swapped, other, cut = nc.TF32_SHARES[signed]
        for faulty, declared, given, share in ((_truncating_sums(wide.exact, rng), tf32, wide, swapped),
                                               (native, wide, tf32, other),
                                               (_truncating_sums(truncated.exact, rng), tf32, truncated,
                                                cut)):
            held = nc.native_dot_holds(faulty, declared, oc.FLOAT32, flushes=False)
            nc.assert_refused(held, nc.separated(*(nc.native_dot_ends(products, oc.FLOAT32, flushes=False)
                                                   for products in (declared, given))), share)


def test_a_promoted_step_holds_each_partials_ieee_add_and_refuses_a_truncating_add_or_a_lost_product():
    """The exact-sums witness (row 2084's link 2): an fp32 accumulator to which each depth step's partial,
    summed from zero by truncating adds in any order, is added by an IEEE add holds at every step, on draws at
    one scale and falling 2^-12 past the first step. Each fault is refused where it lands (`assert_refused`):
    a step with its largest product lost, at more than 95% of that step's elements, and nowhere else; and,
    on a falling draw of one sign, the same steps' products added into the accumulator by truncating adds,
    as the tensor cores add without exact sums (`truncating_step_ends`), at more than 40% of the later
    steps' elements, about those whose exact sum lies past the midpoint between two fp32 values, which a
    truncation leaves below and a rounding above."""
    rng = np.random.default_rng(7)
    width = 16
    for signed in (True, False):
        left, right = (np.asarray(ml_dtypes.bfloat16(rng.normal(size=shape) if signed else
                                                     rng.uniform(0.5, 2.0, size=shape)), np.float64)
                       for shape in ((16, 64), (4, 64)))
        for fall in (1.0, 2.0 ** -12):
            products = nc.terms(_outer, left * np.where(np.arange(64) < width, 1.0, fall), right,
                                fmt=oc.BFLOAT16)
            held = _steps_held(_stepped_sums(products.exact, width, rng, exact=True), products, width)
            assert all(np.all(step) for step in held), (signed, fall)
        lost = _without(products, 2 * width + np.argmax(np.abs(products.exact[..., 2 * width:3 * width]), -1))
        states = _stepped_sums(lost.exact, width, rng, exact=True)
        held = _steps_held(states, products, width)
        apart = _steps_apart(states, products, width, lambda before, step, lost=lost: nc.promoted_step_ends(
            before, before, lost[..., step], flushes=False))
        nc.assert_refused(held[2], apart[2], nc.LOST_SHARE)
        assert all(np.all(held[j]) for j in (0, 1, 3)), signed
        if not signed:
            # A truncation's bound toward zero holds where the accumulator and every product share a sign.
            states = _stepped_sums(products.exact, width, rng, exact=False)
            held = _steps_held(states, products, width)
            apart = _steps_apart(states, products, width, lambda before, step, terms=products: (
                nc.truncating_step_ends(before, terms[..., step], flushes=False)))
            assert not np.any(np.stack(held) & np.stack(apart))
            nc.assert_refused(np.stack(held[1:]), np.stack(apart[1:]), nc.TRUNCATED_SHARE)


@INTERPRETS
@pytest.mark.parametrize("regime", rw.REGIMES)
def test_the_recurrence_step_witness_holds_the_interpreted_mainloop(regime):
    """Check 2's step witness of the recurrence template (row 2084, link 3) on Mosaic GPU's interpreter, the
    mainloop's own code on the CPU's IEEE dots: every record of a bf16 call of three chunks, its inverses,
    weighted keys, corrected values, outputs and stored and fp32 memories, lies inside its launch step's
    enclosure on the native records the step reads (`recurrence_witness.enclosed`), each chunk's from the
    fp32 memory it enters, under each regime of decay (`REGIMES`); the certify build is the production
    program bit for bit (`recorded`), and each chunk's stored entering memory is the fp32 memory the chunks
    before it leave, rounded as stored (end_j == start_{j+1})."""
    run = rw.recorded(*rw.draw(0, regime))
    held = rw.witness(run, rw.interpreted_lane())
    for name in rw.RECORDS:
        assert np.all(held[name]), (name, np.mean(held[name]))


@INTERPRETS
@pytest.mark.parametrize("begins", [1.0, 1.25], ids=["on the grid", "inside a chunk"])
def test_the_recurrence_step_witness_holds_a_packed_call(begins):
    """The step witness (row 2084 (e)) on a packed bf16 call of three chunks whose second document begins at
    the second chunk or a quarter into it: the launches lay each document's chunks (`rw.laid_chunks`), its
    first chunk entering the zero memory a document starts from, held as stored, and every record lies
    inside its step's enclosure."""
    import jax.numpy as jnp

    operands = rw.draw(0, "mild")
    chunk = rw.recorded(*operands, carried=False).chunk
    starts = jnp.zeros((1, operands[0].shape[1]), bool).at[0, int(begins * chunk)].set(True)
    run = rw.recorded(*operands, starts=starts, max_segments=2)
    held = rw.witness(run, rw.interpreted_lane())
    for name in rw.RECORDS:
        assert np.all(held[name]), (name, np.mean(held[name]))


@INTERPRETS
@pytest.mark.parametrize("width", [64, 128], ids=["doubling prefix", "running prefix"])
def test_the_recurrence_step_witness_holds_a_decay_a_key_dimension_and_refuses_one_a_head(width):
    """The step witness (row 2084 (e)) under a decay a key dimension (`rw.assert_key_decays_witnessed`):
    every record of a bf16 call of three chunks inside its step's enclosure, and a kernel reading each
    token's mean decay for all its keys refused, at 64 keys (its prefix the doubling scan) and 128 (a
    running sum down each column, `intra._running`)."""
    rw.assert_key_decays_witnessed(rw.interpreted_lane(), width=width)


@INTERPRETS
@pytest.mark.parametrize(("dtype", "part"), [
    pytest.param(None, "forward", id="bf16 clamped"),
    pytest.param(None, "backward", id="bf16 clamped backward"),
    pytest.param(jnp.float32, "forward", id="fp32 compensated"),
])
def test_the_recurrence_step_witness_holds_an_unbounded_steep_column(dtype, part):
    """The step witness (row 2084 (e)) under a decay a key dimension no bound declares, one key dimension of
    one token a chunk at -2^26 beside mild ones (`rw.assert_clamped_key_decays_witnessed`): every record of a
    call of three chunks inside its step's enclosure, a bf16 call's fast backward's too, its decays clamped
    before its rounded prefix; an fp32 call's forward, its prefix the compensated pair (row 12067). The bf16
    call's forward and backward a case each (together 133 s, row 12636)."""
    rw.assert_clamped_key_decays_witnessed(rw.interpreted_lane(), dtype=dtype, part=part)


@INTERPRETS
@pytest.mark.parametrize("route", [None, "sm80"], ids=["its target's", "an A100's"])
def test_the_recurrence_step_witness_holds_a_write_gate_on_the_keys_side_and_refuses_one_dropped(route):
    """The step witness (row 2084 (e)) where the write gate takes the keys' side, Mamba2's SSD under the fast
    forms (`rw.assert_keys_gated_witnessed`): every record a bf16 call of three chunks or more keeps inside
    its step's enclosure, its boundaries in limbs, a kernel reading every write gate as one refused and one
    read from swapped limbs refused; on the group's target and an A100's, whose chunk its price and shared
    memory hold (`template.chunk_of`)."""
    with generation.assumed(route, interpreted=True) if route else contextlib.nullcontext():
        rw.assert_keys_gated_witnessed(rw.interpreted_lane())


@INTERPRETS
def test_the_recurrence_step_witness_holds_values_passed_in_parts_and_refuses_them_rounded():
    """The step witness (row 2084 (c), (d), (e)) where the launches hold the values they pass in parts
    (`rw.assert_parts_witnessed`): an fp32 call with the delta rule and without it, and a bf16 call without it
    unrounded (Lightning's), every record each keeps inside its step's enclosure; the fp32 call run in bf16
    refused."""
    rw.assert_parts_witnessed(rw.interpreted_lane())


@INTERPRETS
@pytest.mark.parametrize("form", list(rw.BACKWARD_FORMS))
def test_the_recurrence_step_witness_holds_the_fast_backward(form):
    """The step witness (row 2084 (e)) of the fast backward in one of its forms
    (`rw.assert_backward_form_witnessed`): every record each of its launches keeps, for a call of three
    chunks, inside its step's enclosure; a form the template stops training on the interpreted target fails,
    never skips (`rw.UNTRAINED`, row 13550). A form a cell, each under the group target (together 179 s, row
    5543)."""
    rw.assert_backward_form_witnessed(rw.interpreted_lane(), form)


@INTERPRETS
def test_the_recurrence_step_witness_refuses_a_backward_that_read_other_gradients():
    """The step witness refuses a fast backward that read another output's and final memory's gradients
    (`rw.assert_claimed_gradients_refused`): its records, claimed for those given."""
    rw.assert_claimed_gradients_refused(rw.interpreted_lane())


@INTERPRETS
def test_the_recurrence_step_witness_holds_a_decay_a_key_dimensions_fast_backward():
    """The step witness (row 2084 (e)) of a decay a key dimension's fast backward
    (`rw.assert_key_backward_witnessed`): every record each launch keeps inside its step's enclosure."""
    rw.assert_key_backward_witnessed(rw.interpreted_lane())


@INTERPRETS
def test_the_recurrence_step_witness_refuses_a_dropped_carry_and_a_state_rounded_to_bf16():
    """The step witness's faults on the interpreted mainloop, each refused where it lands
    (`rw.assert_carry_faults_refused`): a dropped carry and a state rounded to bf16 where fp32 is held."""
    rw.assert_carry_faults_refused(rw.interpreted_lane())


@INTERPRETS
def test_the_recurrence_step_witness_refuses_rounded_cumulative_sums_and_an_off_by_one_boundary():
    """The step witness's faults on the interpreted mainloop, each refused where it lands
    (`rw.assert_step_faults_refused`): decays from a difference of fp32 cumulative sums (row 2066's defect)
    and each chunk's boundary a token early."""
    rw.assert_step_faults_refused(rw.interpreted_lane())


def test_a_cpus_float64_sum_is_taken_whole_only_as_dews_own():
    """Check 2 takes a platform's choice whole only where its platform's branch is Dew's CPU float64 sum of a
    float32 product and nothing else (`precision.float64_summed`, every equation of it within
    `precision.WIDE_SUM_SCOPE`): Dew's own sum of a product certifies, its result held to the float32
    product's contract; a CPU branch summing the same product in float64 beside a float64 operation of its
    own, its final product within that contract, is walked equation by equation and its float64 arithmetic
    refused (row 15976's sum, the cut loop's step's)."""
    from dew.nn.precision import float64_summed

    rng = np.random.default_rng(15976)
    x, y = (jnp.asarray(rng.standard_normal(shape), jnp.float32) for shape in ((3, 8), (8, 4)))
    assert ct.certified(lambda a, b: float64_summed(jnp.matmul, a, b), x, y)[1] == []

    def own(a, b):
        def wide(a, b):
            with jax.enable_x64(new_val=True):
                widened = a.astype(jnp.float64)
                moved = widened + 0.0 * jnp.sin(widened)
                return jnp.matmul(moved, b.astype(jnp.float64),
                                  precision=jax.lax.Precision.HIGHEST).astype(jnp.float32)
        return jax.lax.platform_dependent(a, b, cpu=wide, default=jnp.matmul)
    findings = ct.certified(own, x, y)[1]
    assert findings and all("float64" in finding for finding in findings)


def test_a_cpus_float64_sum_beside_no_sole_product_is_walked():
    """A platform's choice whose platform's branch is a float64 sum within Dew's wide sum's scope
    (`precision.WIDE_SUM_SCOPE`) but whose default branch is no one float32 product of its operands (a
    product and a sum after it) holds no product's contract to hold the sum's result to: check 2 walks
    that branch equation by equation and refuses its float64 arithmetic, never taking it whole (row 16029)."""
    from dew.nn.precision import WIDE_SUM_SCOPE

    rng = np.random.default_rng(16029)
    x, y = (jnp.asarray(rng.standard_normal(shape), jnp.float32) for shape in ((3, 8), (8, 4)))

    def scoped(a, b):
        def wide(a, b):
            with jax.named_scope(WIDE_SUM_SCOPE), jax.enable_x64(new_val=True):
                return (jnp.matmul(a.astype(jnp.float64), b.astype(jnp.float64),
                                   precision=jax.lax.Precision.HIGHEST) + 1.0).astype(jnp.float32)
        return jax.lax.platform_dependent(a, b, cpu=wide, default=lambda a, b: jnp.matmul(a, b) + 1.0)
    findings = ct.certified(scoped, x, y)[1]
    assert findings and all("float64" in finding for finding in findings)
