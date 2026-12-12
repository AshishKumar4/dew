"""Scaled multilinear contractions (`scaled_contract`, `contracted`): a scalar times an einsum of operands as
a reference forms it (on its first operand, `scaled_contract`; after its product, `contracted`), its
derivatives JAX's."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence

import jax.numpy as jnp
import numpy as np


def portable_einsum(subscripts: str, *operands):
    """A portable contraction as an einsum (`recurrence_algebra.portable_einsum`)."""
    from dew.nn.kernels import recurrence_algebra

    return recurrence_algebra.portable_einsum(subscripts, *operands)


def contracted(axes: Sequence[str], output: str, operands: tuple, scale, dtype, *,
               einsum: Mapping | None = None):
    """The contraction of `operands` (each along its `axes`) to `output` in `dtype`, at `einsum`'s keywords
    where given (the site's own dot's precision and preferred element type), times `scale` after it, as the
    site's own product takes it: every derivative its operations to the bit."""
    return jnp.einsum(f"{','.join(axes)}->{output}", *(jnp.asarray(operand, dtype) for operand in operands),
                      **dict(einsum or {})) * scale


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


