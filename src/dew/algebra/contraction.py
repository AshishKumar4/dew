"""Scaled multilinear contractions (`scaled_contract`): a scalar times an einsum of operands as a reference
forms it, the scalar on its first operand, its derivatives JAX's."""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax.numpy as jnp
import numpy as np


def portable_einsum(subscripts: str, *operands):
    """A portable contraction as an einsum (`recurrence_algebra.portable_einsum`)."""
    from dew.nn.kernels import recurrence_algebra

    return recurrence_algebra.portable_einsum(subscripts, *operands)


@functools.cache
def scaled_contract(subscripts: str, scale: float | np.floating,
                    scale_dtype: np.dtype | None) -> Callable:
    """A multilinear contraction times `scale`: an einsum with the scale on its first operand
    (`portable_einsum`), its derivatives JAX's. Equal-valued literals of different dtypes promote differently,
    so the cache keeps their dtype too."""
    from dew.nn.sharding import varied_alike

    def contraction(*operands):
        # The casts' transposes sum a varying cotangent back to each whole operand.
        operands = varied_alike(operands)
        factor = scale if scale_dtype is None else jnp.asarray(scale, dtype=scale_dtype)
        return portable_einsum(subscripts, factor * operands[0], *operands[1:])

    return contraction


