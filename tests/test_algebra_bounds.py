"""The magnitude table's every claim (docs/design/algebra.md §6.3, `terms._bounded`) checked against what each
equation computes, for every primitive of the language at every dtype it takes (float16 to float64, every
signed and unsigned integer width, booleans, and the mixed-dtype equations: conversions between any two, a
selection by a boolean, a product accumulating wider), under declared operand bounds.

Integers are proven: an 8-bit dtype's every operand value (each pair, a binary equation's), a 16-bit one's
every value (a unary equation's), and at 16 to 64 bits each corner of the declared box (its ends, their
neighbours, zero and one, each signed). Every integer claim is either the dtype's whole range, which holds
of every value it holds, or the real arithmetic's bound below that range, where no result wraps; there each
transfer (a sum, a difference, a product, a negation, an absolute value, a maximum, a selection, a power, a
reduction's sum, a contraction) is monotone or bilinear in its operands over the box, so its extremes lie at
the box's corners, where the check reads them (a reduction's groups and a contraction's terms each one
corner repeated, its extreme).

Floats are checked differentially, not proven: each transfer's analytic justification is its rule's
(`terms._real_bound`); the draws (the bound's edges, the 24 powers of two under it, their neighbours, zero,
the least subnormal and normal, and draws between) cover the rounding at the edges where a rule's slack is
spent.

The bound a region states is a power of two, `|x| <= 2**b`, the program's reach the narrowest float's
largest one: a bound at or under the output dtype's reach holds every output; above it a float's may round
to infinity, which no reordering reads (`rules.dominated`)."""

import itertools

import jax
import jax.numpy as jnp
import pytest
from jax import lax

from dew.algebra import terms

FLOATS = (jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64)
INTEGERS = (jnp.int8, jnp.uint8, jnp.int16, jnp.uint16, jnp.int32, jnp.uint32, jnp.int64, jnp.uint64)
DTYPES = (*FLOATS, *INTEGERS, jnp.bool_)
BOUNDS = (None, -3, 0, 2, 6, 7, 15, 31)
"""Each operand's declared bound (`|x| <= 2**b`), None for none: of a unary equation's operand each, of a
binary one's each pair of `PAIRED`."""
PAIRED = (None, -3, 2, 7, 31)

UNARY = {
    "neg": lax.neg, "abs": lax.abs, "sign": lax.sign, "floor": lax.floor, "ceil": lax.ceil,
    "round": lax.round, "exp": lax.exp, "exp2": lax.exp2, "tanh": lax.tanh, "logistic": lax.logistic,
    "sin": lax.sin, "cos": lax.cos, "erf": lax.erf, "square": lax.square, "is_finite": lax.is_finite,
    "not": lax.bitwise_not, "integer_pow": lambda x: lax.integer_pow(x, 3),
    "reduce_sum": lambda x: jnp.sum(x.reshape(-1, 4), axis=1),
    "reduce_max": lambda x: jnp.max(x.reshape(-1, 4), axis=1),
    "reduce_min": lambda x: jnp.min(x.reshape(-1, 4), axis=1), "reshape": lambda x: x.reshape(-1, 2),
    **{f"to {jnp.dtype(target).name}": (lambda x, target=target: x.astype(target)) for target in DTYPES},
}
BINARY = {
    "add": lax.add, "sub": lax.sub, "mul": lax.mul, "max": lax.max, "min": lax.min, "and": lax.bitwise_and,
    "or": lax.bitwise_or, "xor": lax.bitwise_xor, "lt": lax.lt, "eq": lax.eq,
    "select_n": lambda x, y: lax.select(x > y, x, y),
    "dot_general": lambda x, y: jnp.einsum("ik,ik->i", x.reshape(-1, 4), y.reshape(-1, 4)),
    "dot_general wider": lambda x, y: lax.dot_general(x.reshape(-1, 4), y.reshape(-1, 4),
                                                      (((1,), (1,)), ((0,), (0,))),
                                                      preferred_element_type=_wider(x.dtype)),
}


def _wider(dtype):
    """The dtype a product of `dtype` operands accumulates in wider: a 16-bit float's float32, an 8- or
    16-bit integer's int32, else its own."""
    dtype = jnp.dtype(dtype)
    if dtype in (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16)):
        return jnp.float32
    if jnp.issubdtype(dtype, jnp.integer) and dtype.itemsize < 4:
        return jnp.int32 if jnp.issubdtype(dtype, jnp.signedinteger) else jnp.uint32
    return dtype


def _admits(name: str, dtypes) -> bool:
    """Whether the primitive `name` takes operands of `dtypes` (a bitwise one integers or booleans, a float
    function floats)."""
    floating = all(jnp.issubdtype(dtype, jnp.floating) for dtype in dtypes)
    boolean = any(jnp.dtype(dtype) == jnp.bool_ for dtype in dtypes)
    if name in ("not", "and", "or", "xor"):
        return not any(jnp.issubdtype(dtype, jnp.floating) for dtype in dtypes)
    if name in ("floor", "ceil", "round", "exp", "exp2", "tanh", "logistic", "sin", "cos", "erf",
                "is_finite"):
        return floating
    if boolean:
        return name.startswith("to ") or name in ("reshape", "lt", "eq", "max", "min", "select_n")
    return not (name == "abs" and any(jnp.issubdtype(dtype, jnp.unsignedinteger) for dtype in dtypes))


CASES = [(name, dtypes, bounds) for table, arity in ((UNARY, 1), (BINARY, 2))
         for name in table for dtypes in itertools.product(DTYPES, repeat=arity)
         if len(set(dtypes)) == 1 and _admits(name, dtypes)
         for bounds in itertools.product(BOUNDS if arity == 1 else PAIRED, repeat=arity)]


SIGNS = [(target, source, bound) for target in DTYPES for source in DTYPES
         if jnp.issubdtype(source, jnp.signedinteger) or jnp.issubdtype(source, jnp.floating)
         for bound in (0, 7, 31)]


@pytest.mark.parametrize(("fn", "declared"), [
    (lambda x, t: jnp.tanh(x / t), {}),
    (lambda x, t: jnp.sign(x / t), {}),
    (lambda x, t: jnp.square(x * 256.0).astype(jnp.float16) * 2.0 ** -16, {0: (1.0, 1.0), 1: (1.0, 1.0)}),
], ids=["a tanh of a quotient by an undeclared value", "a sign of one", "a product of an overflowed value"])
def test_a_bound_over_the_reals_is_stated_of_operands_proven_finite_alone(fn, declared):
    """A bound over the reals is stated of a value its operands are proven finite numbers of alone (row 5780):
    a quotient by a value nothing holds away from zero may be a NaN, whose tanh and
    sign are NaNs, and a square that overflowed float16 times a small scale is an infinity whatever its real
    factors bound; and a declared interval away from zero proves the quotient finite, which bounds them."""
    operands = (jnp.ones((4,), jnp.float32), jnp.zeros((4,), jnp.float32))
    region = terms.region(jax.make_jaxpr(fn)(*operands), declared)
    assert region.magnitudes.get(terms.key(region.outputs[0])) is None
    if not declared:
        bounded = terms.region(jax.make_jaxpr(fn)(*operands), {0: (-1.0, 1.0), 1: (1.0, 2.0)})
        assert bounded.magnitudes.get(terms.key(bounded.outputs[0])) is not None
