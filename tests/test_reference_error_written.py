"""Check 1's accuracy claim held as written (`reference_error._written_twin`, docs/design/testing.md's check
1): Dew's arm against its reference compiled alike and against the same reference compiled as written,
without XLA's rewrites and fusions, so a rewrite both arms carry fails (row 6909)."""

import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import GateFailure, assert_as_exact


def _cancelling(seed):
    """Three outputs, +-2^127 (1 + u) and 3 2^-126 (1 + u'), of equal masses."""
    rng = np.random.default_rng(seed)
    large = np.float32(2.0 ** 127 * (1 + rng.uniform()))
    tiny = np.float32(3.0 * 2.0 ** -126 * (1 + rng.uniform()))
    return np.asarray([large, -large, tiny], np.float32), np.ones(3, np.float32)


def _combined(outputs, totals):
    """The outputs' convex combination by their masses."""
    return jnp.sum(totals / jnp.sum(totals) * outputs)[None, None]


DIVISOR = np.float32(1.3 * 2.0 ** 127)
"""A divisor whose reciprocal lies below float32's least normal, 2^-126: XLA's algebraic simplifier rewrites a
quotient by it, a constant, as a product by its reciprocal (`HandleDivide`'s `A / Const`, which it takes
without fast math too, where post22's XLA reassociates `(A / B) / C` only under it), a subnormal holding a
few of the quotient's bits, or none where the CPU reads subnormals as zero."""


def _dividing(seed):
    """A dividend's four entries near 2^100 (1 + u): their quotients by DIVISOR near 2^-27, normal floats."""
    rng = np.random.default_rng(seed)
    return ((2.0 ** 100 * (1 + rng.uniform(size=4))).astype(np.float32),)


def _divided(a):
    """`a` divided by the constant DIVISOR."""
    return jnp.divide(a, DIVISOR)


def test_a_rewrite_both_arms_would_carry_fails_dews_arm_against_its_reference_as_written():
    """A quotient by a constant whose reciprocal is subnormal (DIVISOR), one function as both arms: compiled
    with XLA's algebraic simplifier, as Dew's arm is (the gate's switch turns off YNNPACK's and XLA:CPU's
    fusions, not the simplifier, `arm_forms.switched_off`), `a / DIVISOR` is `a * (1 / DIVISOR)`, whose
    subnormal factor keeps a few of the quotient's bits or none. On par with the reference compiled alike,
    both wrong, Dew's arm fails against the reference compiled as written (`_written_twin`), which divides
    as written, within half an ulp of the truth, by far more than PARITY to the power WRITTEN. (The convex
    combination of +-2^127 and a least normal, row 6909's, failed so through XLA:CPU's fused multiply-add,
    which the switch now turns off; `(a / b) / c` did through `a / (b * c)` until XLA took that rewrite
    under fast math alone.)"""
    with pytest.raises(AssertionError) as raised:
        assert_as_exact(_divided, _divided, _dividing, "a quotient XLA's simplifier rewrites", seeds=8)
    assert raised.type is GateFailure




def test_a_twins_products_are_rounded_as_written_its_fusions_kept():
    """`a * b + c` of `c` the product rounded and negated: compiled with every pass, a fusion sums the product
    unrounded beside `c` (XLA:CPU's fused multiply-add) and leaves its rounding error; compiled as a twin is,
    its fusions kept and its products held (`arm_arithmetic.products_held`), it sums the rounded product,
    zero at every element, as NumPy's float32 does."""
    import jax
    from arm_arithmetic import as_written, products_held

    rng = np.random.default_rng(6909)
    a, b = (rng.standard_normal(4096).astype(np.float32) for _ in range(2))
    c = -(a * b)

    def summed(a, b, c):
        return a * b + c

    assert np.count_nonzero(np.asarray(jax.jit(summed)(a, b, c))) > 0
    twin = jax.jit(products_held(summed), compiler_options=as_written())
    np.testing.assert_array_equal(np.asarray(twin(a, b, c)), np.zeros(4096, np.float32))


def test_a_reference_compiled_without_ynnpacks_fusions_is_held_as_written_too():
    """The quotient as its reference compiled by its site without YNNPACK's fusions (`without_ynn`), a
    policy and not a claim: written apart from Dew, its own function is compiled as written too
    (`_written_twin`), and Dew's arm fails against it as against the plain function."""
    from reference_error import without_ynn

    with pytest.raises(GateFailure):
        assert_as_exact(_divided, without_ynn(_divided), _dividing, "a quotient XLA's simplifier rewrites",
                        seeds=8)


def test_a_written_comparisons_bound_decides_its_own_look():
    """A ratio between PARITY and its square (a stable one in RMS ratio terms by its log) passes the
    comparison as written at its first look, its factors squared (`staged_site`'s `powers`), where the plain
    comparison's bound fails it there: the written comparison's own bound decides where it stops, never the
    plain one's (head review)."""
    from dew.parity import NO_ZERO_ROWS, PARITY, _Draws, staged_site
    from dew.parity_stages import looks

    ratio = (PARITY + PARITY ** 2) / 2

    def drawn(start, stop):
        count = stop - start
        # Each seed's squared errors' logs: Dew's at `ratio` squared over the reference's one.
        return _Draws(["leaf"], np.full((count, 1), 2 * np.log(ratio)), np.zeros((count, 1)),
                      np.zeros((count, 1, 2)), [[NO_ZERO_ROWS]] * count, np.ones((count, 1), bool), (0,))

    ((over, _),), _, _ = staged_site([drawn], 64, ["plain"], [1])
    assert over
    ((over, unresolved),), stopped, _ = staged_site([drawn], 64, ["written"], [2])
    assert not over and not unresolved and stopped == looks(64)[0]

