"""Check 1's accuracy claim held as written (`reference_error._written_twin`, docs/design/testing.md's check
1): Dew's arm against its reference compiled alike and against the same reference compiled as written,
without XLA's rewrites and fusions, so a rewrite both arms carry fails (row 6909)."""

import jax.numpy as jnp
import numpy as np
import pytest
from reference_error import GateFailure, assert_as_exact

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


def test_a_reference_compiled_without_ynnpacks_fusions_is_held_as_written_too():
    """The quotient as its reference compiled by its site without YNNPACK's fusions (`without_ynn`), a
    policy and not a claim: written apart from Dew, its own function is compiled as written too
    (`_written_twin`), and Dew's arm fails against it as against the plain function."""
    from reference_error import without_ynn

    with pytest.raises(GateFailure):
        assert_as_exact(_divided, without_ynn(_divided), _dividing, "a quotient XLA's simplifier rewrites",
                        seeds=8)
