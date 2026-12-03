"""The scaled construct's and the law's degenerate inputs (`dew.algebra.scaled`, `dew.algebra.means`): zero
and minus zero, a subnormal, the least normal, one, the format's largest, products and quotients past its
range, tangents of one, 2^100 and 2^-100, zero and subnormal totals, mixed scales, outputs an ulp apart, and
products by an inexact constant feeding a compensated sum under a jit (the contraction ledger 7856 found).
The construct's operations are values (`scaled`'s account): each its float64 truth landed once, bit for bit.
The law's are ratios (`ratios.ratio_p`, `means`'s account): its value and the first two orders of its
derivative, each a ratio of its operands, its factors as formed and the order beneath it as landed, held
equation by equation to the ratio's contract by check 2 of the gate (`certified.assert_certified`,
`certified._ratio_holds`: the exact ratio within the compensated sum's bound); its formulas are held at
drawn states by tests/test_algebra_scaled.py's float64 truths. A merged total's sums cancel nothing, so it is
its exact value landed once, bit for bit. A scaled operand is read as it is, a subnormal from its bits, where
XLA:CPU's arithmetic flushes one (the merge P0's head review, F2), and a plain float `applied` multiplies as
that multiply reads it; a subnormal result lands as zero, as XLA:CPU flushes one."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from certified import assert_certified

from dew.algebra import means

LARGEST = float(np.finfo(np.float32).max)
LEAST = float(np.finfo(np.float32).tiny)

"""Each operand's degenerate values."""

"""Each tangent an operand moves by."""


"""Each binary operation of the construct, floats in and out, and its truth in float64."""


def _orders(fn, direction):
    """`fn`'s value, its derivative along `direction`, and its second along it twice, one function."""
    def along(moved):
        return jax.jvp(fn, (moved,), (direction,))

    def orders(moved):
        (value, first), (_, second) = jax.jvp(along, (moved,), (direction,))
        return value, first, second

    return orders


"""Each binary operation of the law, a ratio of one state."""


"""Each merge's degenerate states and units: the inexact scale's every term a product by inexact factors
and an inexact constant (its units' scale) feeding a compensated sum under a jit."""

"""The operand a merge moves along."""


def test_a_finished_rows_gradient_past_the_format_sums_its_quotients_before_they_land():
    """A finished state's accumulated row `[[1]]` broadcast across totals 0.25 and 0.5 (`means.finished`),
    pulled back by `2^126` and `-2^127`: its gradient `2^126 / 0.25 - 2^127 / 0.5` is exactly 0, its
    quotients past the format summed before they land (`Ratio.across`), each pulled-back ratio within its
    contract (check 2); landed apart they were `+-inf`, and their sum NaN (the merge P0's base review F1).
    Its derivative along the totals, at a cotangent of ones, is each quotient's own, `-(1 / 0.25^2 + 1 /
    0.5^2)` = -20, never the summed quotient's; past the format, along totals `[x, 2x]`, which keep the
    cancellation at every order, its first three derivatives are exactly 0, each a ratio of its own closed
    form within its contract (check 2): landed, `+-2^128` were infinite operands of its first derivative, and
    the tangents of quotients held in [1, 2) overflowed at its second (the merge P0's base reviews 3 and 4,
    F1)."""
    totals = np.asarray([0.25, 0.5], np.float32)

    def pulled(accumulated, totals, cotangent):
        return jax.vjp(lambda a: means.finished(a, totals), accumulated)[1](cotangent)[0]

    accumulated = np.ones((1, 1), np.float32)
    past = np.asarray([[2.0 ** 126], [-(2.0 ** 127)]], np.float32)
    assert np.asarray(jax.jit(pulled)(accumulated, totals, past)).tolist() == [[0.0]]
    assert_certified(lambda a: pulled(a, totals, past), lambda seed: (accumulated,), "a row past the format",
                     seeds=1)
    ones = np.ones((2, 1), np.float32)
    moved = jax.jit(lambda t: jax.jvp(lambda t: pulled(accumulated, t, ones), (t,), (jnp.ones_like(t),))[1])
    assert np.asarray(moved(totals)).tolist() == [[-20.0]]

    # Along totals [x, 2x] the cotangent's quotients cancel at every order, `(-1)^k k! sum_c c_c d_c^k /
    # t_c^(k+1)` = 0: along the totals themselves, and along `2^126` and `2^127`, past the format at each.
    for along in (totals, np.asarray([2.0 ** 126, 2.0 ** 127], np.float32)):
        def moved_along(k, along=along):
            fn = functools.partial(pulled, accumulated, cotangent=past)
            for _ in range(k):
                fn = functools.partial(lambda inner, t: jax.jvp(inner, (t,), (along,))[1], fn)
            return fn

        for order in (1, 2, 3):
            assert np.asarray(jax.jit(moved_along(order))(totals)).tolist() == [[0.0]], (along, order)
            assert_certified(moved_along(order), lambda seed: (totals,),
                             f"a row past the format moved along {along.tolist()}, order {order}", seeds=1)


CANCELLING = {
    "a pair past 2^127": 2.0 ** 127 * (1 + 2.0 ** -23),
    "the largest pair": LARGEST,
    "a pair at 2^126": 2.0 ** 126 * (1 + 2.0 ** -23),
}
"""Each pair of outputs that cancel exactly beside three least normals (the cancelling states' cells)."""


