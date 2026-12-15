"""A Mosaic GPU kernel's integer and boolean scalars folded as its lowering computes them (`folded`), where
the count holds them concretely (`emission._Counting.held_values`): a width's wrap, a quotient's truncation
and a remainder's sign the program's own, none where Mosaic GPU leaves the result undefined or types it
otherwise than XLA."""

import jax.numpy as jnp
import numpy as np
from jax import lax

from dew.nn import programs


def folded(equation, operands: list) -> list:
    """`equation` over its concrete integer and boolean scalar operands, each admitted at its atom's dtype
    (`programs.admitted`), as its primitive computes it on the GPU (`programs.scalar_folded`): a width's wrap,
    a quotient's truncation and a remainder's sign the program's own; unknown where it computes none, for a
    quotient or remainder by zero or of the least integer by -1, undefined in LLVM's `sdiv` and `srem`
    (Mosaic GPU's integer division), and where Mosaic GPU types it otherwise than XLA (`typed_alike`)."""
    if not typed_alike(equation):
        return [None]
    if equation.primitive in (lax.div_p, lax.rem_p) and _undefined(*operands):
        return [None]
    if equation.primitive in _SHIFTS and not 0 <= int(operands[1]) < jnp.iinfo(operands[0].dtype).bits:
        # Poison where Mosaic GPU computes it (MLIR's `shli`, `shrsi`, `shrui`), XLA's saturating fold apart.
        return [None]
    (out,) = equation.outvars
    return [programs.scalar_folded(equation.primitive, operands, equation.params, out.aval.dtype)]


_SHIFTS = frozenset({lax.shift_left_p, lax.shift_right_logical_p, lax.shift_right_arithmetic_p})
"""The shifts, which Mosaic GPU lowers to MLIR's own (`shli`, `shrsi`, `shrui`): poison by an amount past the
operand's width (base review bb25f261d F1)."""


def typed_alike(equation) -> bool:
    """Whether `equation`'s operands hold one type and it states no output dtype apart from it: where Mosaic
    GPU's lowerings compute it as XLA does. Mosaic GPU types any other by rules of its own, which the fold
    declines rather than restates."""
    types = {np.dtype(atom.aval.dtype) for atom in equation.invars}
    stated = equation.params.get("out_dtype")
    return len(types) <= 1 and (stated is None or {np.dtype(stated)} == types)


def _undefined(dividend: np.generic | np.ndarray, divisor: np.generic | np.ndarray) -> bool:
    """Whether an integer quotient or remainder is undefined in a Mosaic GPU kernel, whose division
    lowers to MLIR's `divsi` and `remsi` (LLVM's `sdiv` and `srem`) or `divui` and `remui`: by zero, or a
    signed least integer by -1. The host's XLA guards and defines both (`programs.scalar_folded` folds them
    its way), so a kernel's fold refuses them here."""
    if divisor == 0:
        return True
    return divisor == -1 and dividend == jnp.iinfo(dividend.dtype).min
