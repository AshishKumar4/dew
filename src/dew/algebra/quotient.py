"""A quotient by a row's total from the row's reciprocal (`row_quotient`): IEEE float32 division bit for bit,
one division a row and fused multiply-adds an element, the derived finish's division a kernel states
(`dew.algebra.derive.Reduction.quotient`) where a division of each element is its register peak (an H100's
attention forward at a head of 256: 245 live of 255, 203 with the row's reciprocal).

With `y = RN(1/t)`, `q0 = RN(a y)` is within one and a half units of the quotient's last place, and one
correction `q1 = RN(q0 + RN(a - t q0) y)` brings it within one: a faithful quotient, whose remainder
`r1 = a - t q1` an fma computes exactly. Markstein's theorem (P. Markstein, IA-64 and Elementary Functions,
Theorem 8.10) then gives `RN(q1 + r1 y) = RN(a / t)`. The remainder is exact while the quotient's units lie
on float32's grid: its least part `ulp(t) ulp(q1)` is a multiple of 2^-149 wherever `|q1| >= 2^-103`, so a
quotient below `SMALL` is computed on a numerator scaled by `SCALE` (exactly), its scaled quotient correctly
rounded there with its exact remainder, then rounded to the subnormal grid it lands on: to the nearest grid
point, ties to even, by a magic addition (`GRID`), a scaled quotient lying exactly halfway between two grid
points (`HALF`) moved past it only where its remainder says the true quotient lies beyond. A remainder of
zero, or a NaN one (an infinite numerator, or a massless row's total of zero, whose reciprocal is infinite),
leaves the quotient as it is: a signed zero keeps its sign, and `inf / t`, `a / 0` and `0 / 0` are IEEE's.
Its domain: a total of zero or in [1, 2^126], any numerator."""

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

type Array = jax.Array | np.ndarray

SMALL = 2.0 ** -100
"""The least first quotient (`RN(a y)`) the direct path takes: its remainders exact, its corrections
normal."""

SCALE = 2.0 ** 90
"""The scaled path's factor on the numerator, exact: a quotient down to 2^-152 lands at least 2^-62 scaled,
the direct path's exact grid, and a numerator under `SMALL` times a total of at most 2^126 stays finite."""

GRID = 2.0 ** -36
"""The least normal float32 scaled (2^-126 2^90), and the magic addend whose sum with a smaller scaled
quotient's magnitude has a last place of the scaled subnormal grid (2^-149 2^90 = 2^-59)."""

HALF = 2.0 ** -60
"""Half the scaled subnormal grid: a scaled quotient this far from its grid point lies halfway."""


type Fma = Callable[[Array, Array, Array], Array]
"""`fma(x, y, z)`: `x y + z` rounded once."""


def ieee_reciprocal(total: Array) -> Array:
    """`RN(1 / total)`: a division JAX and NumPy round to nearest (a Mosaic kernel's own division need not:
    its plain one lowers to `div.full.f32`, so its caller passes its `div.rn.f32`)."""
    return 1.0 / total


def row_quotient(a: Array, total: Array, *, fma: Fma,
                 reciprocal: Callable[[Array], Array] = ieee_reciprocal) -> Array:
    """`a / total` in float32, bit for bit, both float32, `total` broadcastable to `a` (a row's total, its
    other axes one): `reciprocal(total)`, which must be `RN(1 / total)` (`ieee_reciprocal`), once a row, and
    each element's quotient by `fma(x, y, z)` (x y + z, rounded once: a kernel's own) and products (the
    module's account), the scaled path's arithmetic on the small quotients' numerators alone, so no other
    element's raises an overflow; operands of any other dtypes their own division. Over host arrays (NumPy's)
    it computes on the host, its subnormals kept, which XLA:CPU flushes to zero."""
    xp = np if isinstance(a, np.ndarray) and isinstance(total, np.ndarray) else jnp
    if a.dtype != np.float32 or total.dtype != np.float32:
        return a / total
    inverse = reciprocal(total)
    first = a * inverse
    direct = _corrected(xp, a, first, total, inverse, fma)
    small_ones = xp.abs(first) < SMALL
    scaled = xp.where(small_ones, a, xp.zeros_like(a)) * SCALE
    quotient = _corrected(xp, scaled, scaled * inverse, total, inverse, fma)
    remainder = fma(-total, quotient, scaled)
    magnitude = xp.abs(quotient)
    point = xp.copysign((magnitude + GRID) - GRID, quotient)
    apart = quotient - point
    beyond = (xp.abs(apart) == HALF) & (xp.abs(remainder) > 0) & ((remainder > 0) == (apart > 0))
    gridded = xp.where(beyond, point + 2.0 * apart, point)
    small = xp.where(magnitude >= GRID, quotient, gridded) * (1.0 / SCALE)
    return xp.where(small_ones, small, direct)


def _corrected(xp, a, first, total, inverse, fma):
    """`first` (`RN(a y)`) corrected twice by its remainder (the module's account): `RN(a / total)` where the
    remainders lie on float32's grid; each correction skipped where its remainder is zero or NaN."""
    def step(quotient):
        remainder = fma(-total, quotient, a)
        return xp.where(xp.abs(remainder) > 0, fma(remainder, inverse, quotient), quotient)

    return step(step(first))
