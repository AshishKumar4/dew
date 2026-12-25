"""The meanings of the derivatives the engine derives (`tools.algebra.tangent_cases`' declarations): each the
function as written whose JAX derivative its tangent is, by its declaration's name (`MEANINGS`). Plain JAX
alone, read at run time where an operand's dtype has no generated form (`dew.nn.derived.tangents.tangent`):
its JAX derivative the tangent. Their float64 truths, generation's alone, are the declarations'."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def _wide(x):
    """`x` in at least float32, as the sites form their values."""
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


def _reduced(x) -> tuple[int, ...]:
    """A row reduction's axes: every one after its rows."""
    return tuple(range(1, x.ndim))


def compensated_sum(x):
    """A row's sum in at least float32, rounded once to its dtype: `precision.compensated_sum`'s meaning,
    its compensated arithmetic the value."""
    return jnp.sum(_wide(x), axis=_reduced(x)).astype(x.dtype)


def compensated_pair_sum(high, low):
    """A row's sum of a pair of words, the residual already in the high word's working dtype, rounded once to
    the high word's dtype: `precision.compensated_sum`'s meaning with its residual."""
    return jnp.sum(_wide(high) + low, axis=_reduced(high)).astype(high.dtype)


def largest_peak(x):
    """A row's largest magnitude: `fake_quant.largest_peak`'s meaning, its words' maximum the value."""
    return jnp.max(jnp.abs(x), axis=_reduced(x))


def exp(x):
    """`e^x`: `precision.accurate_exp`'s meaning."""
    return jnp.exp(x)


def exp2(x):
    """`2^x`: `precision.accurate_exp`'s meaning, base two."""
    return jnp.exp2(x)


def softplus(x):
    """`log(1 + e^x)` in at least float32, rounded once to `x`'s dtype: `precision.softplus`'s meaning, as
    `log(e^x + e^0)` (`jnp.logaddexp`), smooth at zero, its slope one half there."""
    return jnp.logaddexp(_wide(x), 0.0).astype(x.dtype)


def logistic(x):
    """`activations.logistic`'s meaning (`activations.logistic_meaning`, the one module calling JAX's)."""
    from dew.nn import activations

    return activations.logistic_meaning(x)


def gelu_exact(x):
    """`0.5 x erfc(-x / sqrt(2))` in at least float32, rounded once to `x`'s dtype:
    `activations.exact_gelu`'s meaning."""
    return jax.nn.gelu(_wide(x), approximate=False).astype(x.dtype)


def squash(r):
    """`r / (1 + |r|)`, ATK's fast squash (`dew.nn.kernels.preconditioned`), bounded in (-1, 1)."""
    return r / (1.0 + jnp.abs(r))


def unit_rows(x, eps: float | None = None):
    """A row over its L2 length and the row's inverse length: `w rsqrt(sum(w^2) + eps)` of the row `w` in at
    least float32 and `rsqrt(sum(w^2) + eps)`, eps under the root (`precision.L2NORM_EPS` where None):
    `precision.l2norm`'s meaning, its inverse length an output of its own, so an order above the first reads
    it through the derived rule, never `rsqrt`'s own derivative. The eps is a static of the value: the law
    that derives its tangent (`tools.algebra.unit_norm`) reads it nowhere."""
    from dew.nn.precision import L2NORM_EPS

    wide = _wide(x)
    floor = L2NORM_EPS if eps is None else eps
    inverse = jax.lax.rsqrt(jnp.sum(jnp.square(wide), axis=_reduced(x), keepdims=True) + floor)
    return wide * inverse, jnp.squeeze(inverse, _reduced(x))


MEANINGS = {"compensated_sum": compensated_sum, "compensated_pair_sum": compensated_pair_sum,
            "largest_peak": largest_peak, "exp": exp, "exp2": exp2, "softplus": softplus,
            "logistic": logistic, "gelu_exact": gelu_exact, "squash": squash, "unit_rows": unit_rows}
"""Each derived tangent's meaning, by its declaration's name."""


