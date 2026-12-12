"""Test range transfers by running the same program over a grid of operand boxes.
Each row of four equal entries is also one reduction group and one product's contracted axis.
The bound comes from the traced program. Actual values come from its compiled arithmetic."""

import itertools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import lax

from dew.algebra import terms

FLOATS = (jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64)
INTEGERS = (jnp.int8, jnp.uint8, jnp.int16, jnp.uint16, jnp.int32, jnp.uint32, jnp.int64, jnp.uint64)
DTYPES = (*FLOATS, *INTEGERS, jnp.bool_)
POWERS = (None, -3, 0, 2, 6, 7, 15, 31)
PAIRED = (None, -3, 2, 7, 31)


def _wider(dtype):
    """The dtype a product of `dtype` operands accumulates in wider."""
    if dtype in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
        return jnp.float32
    if jnp.issubdtype(dtype, jnp.integer) and dtype.itemsize < 4:
        return jnp.int32 if jnp.issubdtype(dtype, jnp.signedinteger) else jnp.uint32
    return dtype


def _grouped(x):
    return x.reshape(-1, 4)


UNARY = {
    "neg": lax.neg, "abs": lax.abs, "sign": lax.sign, "floor": lax.floor, "ceil": lax.ceil, "round": lax.round,
    "exp": lax.exp, "exp2": lax.exp2, "tanh": lax.tanh, "logistic": lax.logistic, "sin": lax.sin, "cos": lax.cos,
    "erf": lax.erf, "square": lax.square, "is_finite": lax.is_finite, "not": lax.bitwise_not,
    "integer_pow": lambda x: lax.integer_pow(x, 3), "reduce_sum": lambda x: jnp.sum(_grouped(x), axis=1),
    "reduce_max": lambda x: jnp.max(_grouped(x), axis=1), "reduce_min": lambda x: jnp.min(_grouped(x), axis=1),
    "reshape": lambda x: x.reshape(-1, 2),
    **{f"to {jnp.dtype(to).name}": (lambda x, to=to: x.astype(to)) for to in DTYPES},
}
BINARY = {
    "add": lax.add, "sub": lax.sub, "mul": lax.mul, "max": lax.max, "min": lax.min, "and": lax.bitwise_and,
    "or": lax.bitwise_or, "xor": lax.bitwise_xor, "lt": lax.lt, "eq": lax.eq,
    "select_n": lambda x, y: lax.select(x > y, x, y),
    "dot_general": lambda x, y: jnp.einsum("ik,ik->i", _grouped(x), _grouped(y)),
    "dot_general wider": lambda x, y: lax.dot_general(_grouped(x), _grouped(y), (((1,), (1,)), ((0,), (0,))),
                                                      preferred_element_type=_wider(x.dtype)),
}
FLOATING = {"floor", "ceil", "round", "exp", "exp2", "tanh", "logistic", "sin", "cos", "erf", "is_finite"}


def _admits(name: str, dtype) -> bool:
    if name in ("not", "and", "or", "xor"):
        return not jnp.issubdtype(dtype, jnp.floating)
    if dtype == jnp.bool_:
        return name.startswith("to ") or name in ("reshape", "lt", "eq", "max", "min", "select_n")
    return jnp.issubdtype(dtype, jnp.floating) or (
        name not in FLOATING and not (name == "abs" and jnp.issubdtype(dtype, jnp.unsignedinteger)))


def _values(dtype, bound: int | None, *, arity: int) -> np.ndarray:
    """The operand values of `dtype` within `2**bound` a check reads: a boolean's, an 8-bit integer's each
    one, a 16-bit integer's each one for a unary equation, any wider one's box corners (`_corners`), a
    float's edges (the bound, the 24 powers of two under it, each one's neighbours, zero, the least
    subnormal and normal) and 64 draws between, each with its negation; with no bound, the dtype's own
    range."""
    dtype = jnp.dtype(dtype)
    if dtype == jnp.bool_:
        return np.asarray([False, True] if bound is None or bound >= 0 else [False])
    if jnp.issubdtype(dtype, jnp.integer):
        integers = jnp.iinfo(dtype)
        if integers.bits == 8 or (integers.bits == 16 and arity == 1):
            every = np.arange(int(integers.min), int(integers.max) + 1)
            return (every if bound is None else every[np.abs(every) <= 2 ** bound]).astype(dtype)
        return _corners(dtype, bound)
    floats = jnp.finfo(dtype)
    top = float(floats.max) if bound is None else min(2.0 ** bound, float(floats.max))
    highest = math.frexp(top)[1] - 1
    powers = [2.0 ** k for k in range(highest - 24, highest + 1)]
    edges = np.asarray([*powers, top, float(floats.smallest_subnormal), float(floats.tiny)], dtype)
    # Each edge's neighbours, its bits' one apart (every edge positive).
    unsigned = np.dtype(f"uint{8 * dtype.itemsize}")
    bits = edges.view(unsigned)
    neighbours = [np.asarray(bits + 1, unsigned).view(dtype), np.asarray(bits - 1, unsigned).view(dtype)]
    # Scaled after the draw: float64's whole range is past the generator's span.
    draws = (np.random.default_rng(0).uniform(-1.0, 1.0, 64) * top).astype(dtype)
    found = np.concatenate([edges, *neighbours, draws, np.zeros(1, dtype)]).astype(np.float64)
    found = np.concatenate([found, -found])
    return found[np.isfinite(found) & (np.abs(found) <= top)].astype(dtype)


def _corners(dtype, bound: int | None) -> np.ndarray:
    """An integer dtype's box of values within `2**bound` by its corners and its transfers' critical points:
    its ends, their neighbours inside it, zero (where an absolute value, a square and an even power take
    their least) and one, each signed where the dtype holds it (in Python's integers, exact at 64 bits)."""
    integers = jnp.iinfo(dtype)
    largest = 2 ** bound if bound is not None and bound >= 0 else 0
    high = int(integers.max) if bound is None else min(largest, int(integers.max))
    low = int(integers.min) if bound is None else max(-high, int(integers.min))
    picked = {value for end in (low, high) for value in (end, end - 1, end + 1)} | {0, 1, -1}
    return np.asarray(sorted(value for value in picked if low <= value <= high), dtype)


def _boxes(table, boxes):
    """One trace and executable per operator table. Padding repeats actual corners."""
    def program(*operands):
        return [fn(*operands) for fn in table.values()]

    run = jax.jit(program)
    length = 4 * max(math.prod(column.size for column in columns) for _, _, columns in boxes)
    for label, declared, columns in boxes:
        grid = np.meshgrid(*columns, indexing="ij")
        operands = [jnp.asarray(np.resize(np.repeat(column.ravel(), 4), length)) for column in grid]
        region = terms.region(jax.make_jaxpr(program)(*operands), declared, forms=terms.Skeleton)
        for name, output, value in zip(table, region.outputs, run(*operands), strict=True):
            power = None if output is None else region.magnitudes.get(terms.key(output))
            yield name, label, power, np.asarray(value)


def _check(name, box, power, value):
    if power is None:
        return
    if not jnp.issubdtype(value.dtype, jnp.floating):
        # Convert the two extremes to Python integers before taking abs, even for int64.min.
        assert max(abs(int(value.min())), abs(int(value.max()))) <= 2 ** power, (name, box, power)
        return
    finite = np.isfinite(value)
    if power < jnp.finfo(value.dtype).maxexp:
        assert finite.all(), (name, box, power, value[~finite][:4])
    if power < np.finfo(np.float64).maxexp:
        assert (np.abs(value[finite].astype(np.float64)) <= 2.0 ** power).all(), (name, box, power)


@pytest.mark.parametrize("dtype", DTYPES, ids=lambda dtype: jnp.dtype(dtype).name)
def test_every_stated_bound_holds_at_its_boxs_corners(dtype):
    dtype = jnp.dtype(dtype)
    with jax.enable_x64():
        for arity, table, powers in ((1, UNARY, POWERS), (2, BINARY, PAIRED)):
            admitted = {name: fn for name, fn in table.items() if _admits(name, dtype)}
            values = {p: _values(dtype, p, arity=arity) for p in powers}
            boxes = [(bounds, {i: 2.0 ** p for i, p in enumerate(bounds) if p is not None},
                      [values[p] for p in bounds]) for bounds in itertools.product(powers, repeat=arity)]
            for result in _boxes(admitted, boxes):
                _check(*result)

        if not (jnp.issubdtype(dtype, jnp.signedinteger) or jnp.issubdtype(dtype, jnp.floating)):
            return
        # See whether each narrowing conversion still justifies a nonpositive exponent.
        def converted(x):
            return [(y := x.astype(target), jnp.exp(y.astype(jnp.float64))) for target in DTYPES]

        for p in (0, 7, 31):
            signed = _values(dtype, p, arity=1)
            x = jnp.asarray(signed[signed <= 0])
            closed = jax.make_jaxpr(converted)(x)
            region = terms.region(closed, {0: (-2.0 ** p, 0.0)}, forms=terms.Skeleton)
            for expr, (actual, _) in zip(region.outputs[1::2], converted(x), strict=True):
                if region.magnitudes.get(terms.key(expr)) == terms.UNIT + 1:
                    assert (np.asarray(actual) <= 0).all(), (actual.dtype, p)


EPSILON = 2.0 ** -10


def _signed(value):
    """A value at most 1 in magnitude where `value` is at least 0, which the region states where it reads
    `value` so, and infinite where `value` is -2 or under: a sign the region claims falsely shows as a bound
    an infinity breaks."""
    return 1.0 / (jnp.maximum(value + 1.0, -1.0) + 1.0)


def _negative_zero(x):
    """A value at least 0 as the region reads it, a negative zero wherever `x` is above 0."""
    return lax.neg(jnp.minimum(x, 0.0))


APART = {
    "quotient": lambda x, y: x / y,
    "reciprocal root": lambda x, y: x * lax.rsqrt(y),
    "root": lambda x, y: x / lax.sqrt(y),
    "root of a magnitude": lambda x, y: lax.sqrt(lax.abs(x)) * y,
    "logarithm": lambda x, y: x * lax.log(y),
    "logarithm of two": lambda x, y: x * lax.log2(y),
    "power": lambda x, y: lax.pow(y, x),
    "negative integer power": lambda x, y: x * lax.integer_pow(y, -2),
    "odd negative integer power": lambda x, y: x * lax.integer_pow(y, -3),
    "over a negation": lambda x, y: x / lax.neg(y),
    "over a product": lambda x, y: x / (y * y),
    "over a square": lambda x, y: x / lax.square(y),
    "over an integer power": lambda x, y: x / lax.integer_pow(y, 3),
    "over a reciprocal": lambda x, y: x / lax.integer_pow(y, -1),
    "over a reciprocal root": lambda x, y: x / lax.rsqrt(y),
    "over an absolute value": lambda x, y: x / lax.abs(lax.neg(y)),
    "over a square and a constant": lambda x, y: y / (lax.square(x) + EPSILON),
    "over an absolute value and a constant": lambda x, y: y / (lax.abs(x) + EPSILON),
    "over a logistic and a constant": lambda x, y: y / (lax.logistic(x) + EPSILON),
    "over an exponential": lambda x, y: y / lax.exp(jnp.maximum(jnp.minimum(x, 8.0), -8.0)),
    "over an exponential of two": lambda x, y: y / lax.exp2(jnp.maximum(jnp.minimum(x, 8.0), -8.0)),
    "over a maximum with a constant": lambda x, y: y / jnp.maximum(x, EPSILON),
    "over a maximum of negatives": lambda x, y: x / lax.max(lax.neg(y), lax.neg(y + y)),
    "over a minimum": lambda x, y: x / lax.min(y, 2.0 * y),
    "over a minimum with a negative": lambda x, y: x / jnp.minimum(lax.neg(y), x),
    "over a selection": lambda x, y: x / lax.select(x > 0, y, y + y),
    "over a quotient": lambda x, y: x / (y / (lax.abs(x) + 1.0)),
    "over a sum along an axis": lambda x, y: _grouped(x) / jnp.sum(_grouped(y), axis=1, keepdims=True),
    "over a least along an axis": lambda x, y: _grouped(x) / jnp.min(_grouped(y), axis=1, keepdims=True),
    "over a largest along an axis": lambda x, y: _grouped(x) / jnp.max(_grouped(y), axis=1, keepdims=True),
    "over a transposed layout": lambda x, y: _grouped(x) / jnp.squeeze(_grouped(y).T[None], 0).T,
    "over a broadcast of a broadcast": lambda x, y: _grouped(x)[:, None] / jnp.broadcast_to(
        jnp.broadcast_to(jnp.min(_grouped(y), axis=1, keepdims=True), _grouped(y).shape)[:, None],
        (y.size // 4, 2, 4)),
    "over a difference": lambda x, y: x / (y - lax.neg(y)),
    "normalized": lambda x, y: _grouped(x) * lax.rsqrt(
        jnp.sum(lax.square(_grouped(x)), axis=1, keepdims=True) / 4.0 + EPSILON),
    "over a narrower float": lambda x, y: x / y.astype(jnp.float16).astype(x.dtype),
    # A value that may have overflowed: nothing that shrinks it is bounded, and no floor is made of it.
    "a square that may overflow, divided": lambda x, y: lax.square(lax.square(y)) / 32768.0,
    "a square that may overflow, rooted": lambda x, y: lax.sqrt(lax.square(lax.square(y))),
    "a square that may overflow, its logarithm": lambda x, y: lax.log(lax.square(lax.square(y))),
    "a square that may overflow, to a half": lambda x, y: lax.pow(lax.square(lax.square(y)), 0.5 + 0.0 * x),
    "over a quotient by a square that may overflow": lambda x, y: x / (y / lax.square(lax.square(y))),
    "over a reciprocal root of a square that may overflow": lambda x, y: x / lax.rsqrt(
        lax.square(lax.square(y))),
    # A possible overflow outlives a conversion to a wider float, and so does the NaN two make.
    "a narrow square that may overflow, widened and rooted": lambda x, y: lax.sqrt(
        lax.square(y.astype(jnp.float16)).astype(y.dtype)),
    "a square that may overflow, through an integer, divided": lambda x, y: (
        lax.square(lax.square(y)) * EPSILON).astype(jnp.int32).astype(y.dtype) / y,
    "over a maximum with a difference that may be no number": lambda x, y: x / jnp.maximum(
        lax.square(lax.square(y)) - lax.square(lax.square(y)), 1.0),
    # A root and a logarithm of a value that may be under zero are no numbers; a difference of one side's
    # values may be zero.
    "a root of a signed value": lambda x, y: y * lax.sqrt(x),
    "a reciprocal root of a signed value": lambda x, y: y * lax.rsqrt(x),
    "a logarithm of a signed value": lambda x, y: y * lax.log(x),
    "over a difference of one side's values": lambda x, y: x / (y + y - y),
    # A sign the region reads of each operation that makes or keeps one (`_signed`).
    "the sign of a quotient": lambda x, y: y * _signed(lax.abs(x) / y),
    "the sign of a reciprocal root": lambda x, y: y * _signed(lax.rsqrt(y)),
    "the sign of a reciprocal": lambda x, y: y * _signed(lax.integer_pow(y, -1)),
    "the sign of a root": lambda x, y: y * _signed(lax.sqrt(lax.abs(x))),
    "the sign of a product": lambda x, y: y * _signed(lax.abs(x) * y),
    "the sign of a negated negation": lambda x, y: y * _signed(lax.neg(lax.neg(y))),
    "the sign of a minimum": lambda x, y: y * _signed(lax.min(lax.abs(x), y)),
    "the sign of a sum along an axis": lambda x, y: _grouped(y) * _signed(
        jnp.sum(lax.abs(_grouped(x)), axis=1, keepdims=True)),
    # A zero is at least 0 with either sign, and its reciprocal takes its sign: no sign is read through one.
    "the sign of a quotient by a zero": lambda x, y: y * _signed(y / _negative_zero(x)),
    "the sign of a reciprocal root of a zero": lambda x, y: y * _signed(lax.rsqrt(_negative_zero(x))),
    "the sign of a reciprocal of a zero": lambda x, y: y * _signed(lax.integer_pow(_negative_zero(x), -1)),
    "the sign of a cubed reciprocal of a zero": lambda x, y: y * _signed(
        lax.integer_pow(_negative_zero(x), -3)),
}


def _fourth_overflows(dtype, top: int) -> bool:
    """Whether `square(square(y))` of a `y` up to `2**top` may overflow `dtype`."""
    return 4 * top >= int(jnp.finfo(dtype).maxexp)


OVERFLOWING = {
    **dict.fromkeys((
        "a square that may overflow, divided", "a square that may overflow, rooted",
        "a square that may overflow, its logarithm", "a square that may overflow, to a half",
        "over a reciprocal root of a square that may overflow",
        "over a maximum with a difference that may be no number",
        "a square that may overflow, through an integer, divided"), _fourth_overflows),
    # Its divisor's floor is `y`'s (`2**(top - 6)`) less the fourth power's bound, kept as a normal power of
    # the dtype alone: float16 holds none under `2**-14`.
    "over a quotient by a square that may overflow": lambda dtype, top: _fourth_overflows(dtype, top) or (
        top - 6 - 4 * top < int(jnp.finfo(dtype).minexp)),
    # float16's square, whatever dtype reads it after.
    "a narrow square that may overflow, widened and rooted":
        lambda dtype, top: 2 * top >= int(jnp.finfo(jnp.float16).maxexp),
}
"""The programs no bound is stated of where a value of theirs may have overflowed, by whether it may for a
`y` up to `2**top` in a dtype: what reads an infinity, or the NaN two make, is bounded by nothing; nor is a
quotient by a value whose composed floor the dtype holds no normal power of."""
NEVER = {"the sign of a quotient by a zero", "the sign of a reciprocal root of a zero",
         "the sign of a reciprocal of a zero", "the sign of a cubed reciprocal of a zero",
         "a root of a signed value", "a reciprocal root of a signed value", "a logarithm of a signed value",
         "over a difference of one side's values"}


@pytest.mark.parametrize("dtype", FLOATS, ids=lambda dtype: jnp.dtype(dtype).name)
def test_floor_and_sign_transfers(dtype):
    limits = jnp.finfo(dtype)
    largest = int(limits.maxexp) - 1
    boxes = []
    for floor in (-10, -3, 0, 4, int(limits.minexp), largest - 6):
        positive = _values(dtype, floor + 6, arity=2)
        positive = positive[positive.astype(np.float64) >= 2.0 ** floor]
        for bound in (-3, 2, 7, largest):
            signed = _values(dtype, bound, arity=2)
            declared = {0: 2.0 ** bound, 1: (2.0 ** floor, 2.0 ** (floor + 6))}
            boxes.append(((floor, bound), declared, (signed, positive)))
    with jax.enable_x64(new_val=dtype == jnp.float64):
        for name, box, power, value in _boxes(APART, boxes):
            unbounded = name in NEVER or (name in OVERFLOWING and OVERFLOWING[name](dtype, box[0] + 6))
            if unbounded or box == (-3, 2):
                assert (power is None) == unbounded, (name, box, power)
            _check(name, box, power, value)


@pytest.mark.parametrize(("fn", "declared"), [
    (lambda x, t: jnp.tanh(x / t), {}),
    (lambda x, t: jnp.sign(x / t), {}),
    (lambda x, t: jnp.square(x * 256.0).astype(jnp.float16) * 2.0 ** -16, {0: (1.0, 1.0), 1: (1.0, 1.0)}),
], ids=["a tanh of a quotient by an undeclared value", "a sign of one", "a product of an overflowed value"])
def test_a_bound_over_the_reals_is_stated_of_operands_proven_finite_alone(fn, declared):
    """A bound over the reals is stated of a value its operands are proven finite numbers of alone (row 5780):
    a quotient by a value nothing holds away from zero may be a NaN, and a square that overflowed float16 times
    a small scale is an infinity; a declared interval away from zero proves the quotient finite."""
    operands = (jnp.ones((4,), jnp.float32), jnp.zeros((4,), jnp.float32))
    closed = jax.make_jaxpr(fn)(*operands)
    region = terms.region(closed, declared)
    assert region.magnitudes.get(terms.key(region.outputs[0])) is None
    if not declared:
        bounded = terms.region(closed, {0: (-1.0, 1.0), 1: (1.0, 2.0)})
        power = bounded.magnitudes[terms.key(bounded.outputs[0])]
        corners = fn(jnp.array([-1., -1., 1., 1.]), jnp.array([1., 2., 1., 2.]))
        assert power is not None and jnp.all(jnp.abs(corners) <= 2.0 ** power)
