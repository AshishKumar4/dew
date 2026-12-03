"""The derivatives the engine derives in place of written tangent rules (`dew.algebra.tangents`,
docs/design/algebra.md §1.3): each declared by its meaning as written, the function whose JAX derivative its
tangent is, at the cases its sites call it at, drawn over its domain and over the ranges its written rule was
made to hold (the adversarial families), and generated beside this module (`tangent_cases_derived.py`,
`python -m dew.algebra.generate`). A site binds its declaration by name (`tangents.derived`)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dew.algebra.generate import Cases, TangentForm, declare

ELEMENTS = 4096
"""An elementwise case's length: its form reads the extent from its operands, so one length serves all."""

FLOATS = (jnp.float32, jnp.bfloat16, jnp.float16, jnp.float64)
"""The working dtypes an elementwise activation's tangent is generated for."""


def _wide(x):
    """`x` in at least float32, as the sites form their values."""
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


def _uniform(low: float, high: float):
    """Primals drawn uniform on `[low, high]` at their operands' shapes and dtypes."""
    def drawn(seed: int, operands) -> tuple:
        rng = np.random.default_rng(seed)
        return tuple(np.asarray(rng.uniform(low, high, operand.shape), operand.dtype) for operand in operands)
    return drawn


def _elementwise(meaning, dtypes, domain: tuple[float, float], families: dict, *,
                 seeds: int = 16) -> TangentForm:
    """An elementwise meaning's declaration: one rank-one case a dtype of `dtypes`, drawn uniform on
    `domain`, and each family's range drawn alike."""
    cases = tuple((jax.ShapeDtypeStruct((ELEMENTS,), dtype),) for dtype in dtypes)
    return TangentForm(meaning, Cases(cases, _uniform(*domain), seeds=seeds, families={
        label: _uniform(*bounds) for label, bounds in families.items()}))


def exp(x):
    """`e^x`: `precision.accurate_exp`'s meaning."""
    return jnp.exp(x)


def exp2(x):
    """`2^x`: `precision.accurate_exp`'s meaning, base two."""
    return jnp.exp2(x)


def softplus(x):
    """`log(1 + e^x)` in at least float32, rounded once to `x`'s dtype: `precision.softplus`'s meaning."""
    return jax.nn.softplus(_wide(x)).astype(x.dtype)


def logistic(x):
    """`1 / (1 + e^-x)` in at least float32, rounded once to `x`'s dtype: `activations.logistic`'s meaning."""
    return jax.nn.sigmoid(_wide(x)).astype(x.dtype)


def gelu_exact(x):
    """`0.5 x erfc(-x / sqrt(2))` in at least float32, rounded once to `x`'s dtype:
    `activations.exact_gelu`'s meaning."""
    return jax.nn.gelu(_wide(x), approximate=False).astype(x.dtype)


declare(__name__, "exp", _elementwise(exp, (jnp.float32, jnp.float64), (-20.0, 20.0), {
    "wide ranges": (-103.0, 88.0)}))
declare(__name__, "exp2", _elementwise(exp2, (jnp.float32, jnp.float64), (-30.0, 30.0), {
    "wide ranges": (-149.0, 127.0)}))
declare(__name__, "softplus", _elementwise(softplus, FLOATS, (-8.0, 8.0), {
    "wide ranges": (-100.0, 100.0), "past float32's exponentials": (-1e4, 1e4)}))
declare(__name__, "logistic", _elementwise(logistic, FLOATS, (-8.0, 8.0), {
    "wide ranges": (-100.0, 100.0), "past float32's exponentials": (-1e4, 1e4),
    # The tail where `s (1 - s)` rounds the slope to zero, which the accurate policy holds (BIBLE §6).
    "the upper tail": (17.0, 85.0)}))
declare(__name__, "gelu_exact", _elementwise(gelu_exact, FLOATS, (-6.0, 6.0), {
    "wide ranges": (-30.0, 30.0), "far tails": (-1e4, 1e4)}))
