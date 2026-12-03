"""The meanings of the derivatives the engine derives (`dew.algebra.tangent_cases`' declarations): each
the function as written whose JAX derivative its tangent is, by its declaration's name (`MEANINGS`), with its
float64 truth where that derivative rounds it away (`TRUTHS`). Plain JAX alone, read at run time where
float64 operands take the truth's own tangent (`dew.algebra.tangents.tangent`)."""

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


def logistic_truth(x, direction):
    """The logistic's derivative as `s(x) s(-x)`, which float64's `s (1 - s)` rounds to zero past 37."""
    from dew.nn import activations

    return direction * activations.logistic_meaning(x) * activations.logistic_meaning(-x)


def gelu_exact(x):
    """`0.5 x erfc(-x / sqrt(2))` in at least float32, rounded once to `x`'s dtype:
    `activations.exact_gelu`'s meaning."""
    return jax.nn.gelu(_wide(x), approximate=False).astype(x.dtype)


MEANINGS = {"compensated_sum": compensated_sum, "compensated_pair_sum": compensated_pair_sum,
            "largest_peak": largest_peak, "exp": exp, "exp2": exp2, "softplus": softplus,
            "logistic": logistic, "gelu_exact": gelu_exact}
"""Each derived tangent's meaning, by its declaration's name."""

TRUTHS = {"logistic": logistic_truth}
"""Each derived tangent's float64 truth over `(*primals, *directions)` where its meaning's own derivative
rounds it away (`generate.TangentForm.truth`), by its declaration's name."""
