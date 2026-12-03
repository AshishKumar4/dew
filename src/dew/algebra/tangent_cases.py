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

ROWS, WIDTH = 64, 48
"""A rows case's rows and reduced width, each its own extent, which its form reads from its operands."""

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


def _rows(meaning, dtypes, draw, families: dict, *, seeds: int = 16) -> TangentForm:
    """A row reduction's declaration: one `[ROWS, WIDTH]` case a dtype of `dtypes`, reduced along its last
    axis (the binder moves a site's reduced axes there, `tangents.tangent`)."""
    cases = tuple((jax.ShapeDtypeStruct((ROWS, WIDTH), dtype),) for dtype in dtypes)
    return TangentForm(meaning, Cases(cases, draw, seeds=seeds, families=families), layout="rows")


def _normal(scale: float):
    """Primals drawn standard normal times `scale`."""
    def drawn(seed: int, operands) -> tuple:
        rng = np.random.default_rng(seed)
        return tuple(np.asarray(rng.standard_normal(operand.shape) * scale, operand.dtype)
                     for operand in operands)
    return drawn


def _tied(seed: int, operands) -> tuple:
    """Rows whose largest magnitude is held by several entries, of either sign: a maximum's tie, whose
    derivative shares the direction among them."""
    rng = np.random.default_rng(seed)
    found = []
    for operand in operands:
        x = rng.standard_normal(operand.shape)
        peak = np.abs(x).max(-1, keepdims=True) + 1.0
        tied = rng.random(operand.shape) < 0.1
        x = np.where(tied, np.sign(rng.standard_normal(operand.shape)) * peak, x)
        found.append(np.asarray(x, operand.dtype))
    return tuple(found)


def largest_peak(x):
    """A row's largest magnitude: `fake_quant.largest_peak`'s meaning, its words' maximum the value."""
    return jnp.max(jnp.abs(x), axis=-1)


def compensated_sum(x):
    """A row's sum in at least float32, rounded once to its dtype: `precision.compensated_sum`'s meaning,
    its compensated arithmetic the value."""
    return jnp.sum(_wide(x), axis=-1).astype(x.dtype)


def compensated_pair_sum(high, low):
    """A row's sum of a pair of words in at least float32, rounded once to the high word's dtype:
    `precision.compensated_sum`'s meaning with its residual."""
    return jnp.sum(_wide(high) + _wide(low), axis=-1).astype(high.dtype)


def exp(x):
    """`e^x`: `precision.accurate_exp`'s meaning."""
    return jnp.exp(x)


def exp2(x):
    """`2^x`: `precision.accurate_exp`'s meaning, base two."""
    return jnp.exp2(x)


def softplus(x):
    """`log(1 + e^x)` in at least float32, rounded once to `x`'s dtype, as its forward forms it
    (`precision.softplus_series`): the larger part plus `log1p` of the smaller's exponential, whose
    derivative reads no constant operand's (`jax.nn.softplus`'s log-sum-exp with zero carries that zero's
    term)."""
    wide = _wide(x)
    return (jnp.maximum(wide, 0.0) + jnp.log1p(jnp.exp(-jnp.abs(wide)))).astype(x.dtype)


def logistic(x):
    """`activations.logistic`'s meaning (`activations.logistic_meaning`, the one module calling JAX's)."""
    from dew.nn import activations

    return activations.logistic_meaning(x)


def gelu_exact(x):
    """`0.5 x erfc(-x / sqrt(2))` in at least float32, rounded once to `x`'s dtype:
    `activations.exact_gelu`'s meaning."""
    return jax.nn.gelu(_wide(x), approximate=False).astype(x.dtype)


# Each declaration generated over those before it (`generate._bootstrap`): the sums first, which other
# sites' values read.
declare(__name__, "compensated_sum", _rows(compensated_sum, FLOATS, _normal(1.0), {
    "wide ranges": _normal(2.0 ** 60)}))
declare(__name__, "compensated_pair_sum", TangentForm(compensated_pair_sum, Cases(
    tuple((jax.ShapeDtypeStruct((ROWS, WIDTH), dtype),) * 2 for dtype in FLOATS), _normal(1.0), seeds=16,
    families={"wide ranges": _normal(2.0 ** 60)}), layout="rows"))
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
declare(__name__, "largest_peak", _rows(largest_peak, FLOATS, _normal(1.0), {
    "tied maxima": _tied, "wide ranges": _normal(2.0 ** 60)}))
