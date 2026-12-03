"""The derivatives the engine derives in place of written tangent rules (`dew.algebra.tangents`,
docs/design/algebra.md §1.3): each declared by its meaning as written, the function whose JAX derivative its
tangent is, at the cases its sites call it at, drawn over its domain and over the ranges its written rule was
made to hold (the adversarial families), and generated beside this module (`tangent_cases_derived.py`,
`python -m dew.algebra.generate`). A site binds its declaration by name (`tangents.derived`). Each is
generated over those declared before it (`generate._bootstrap`): a declaration whose meaning reads another's
site follows it."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from dew.algebra.generate import Cases, TangentForm, declare

ELEMENTS = 4096
"""An elementwise case's length: its form reads the extent from its operands, so one length serves all."""

ROWS = (64, 48), (64, 6, 8), (64, 3, 4, 5)
"""A row reduction's cases: rows first, then one, two and three reduced axes, each axis an extent of its own,
which its form reads from its operands."""

FLOATS = (jnp.float32, jnp.bfloat16, jnp.float16, jnp.float64)
"""The working dtypes a tangent is generated for; another (a float8) works in at least float32
(`tangents.tangent`)."""


def _wide(x):
    """`x` in at least float32, as the sites form their values."""
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


def _reduced(x) -> tuple[int, ...]:
    """A row reduction's axes: every one after its rows."""
    return tuple(range(1, x.ndim))


def _uniform(low: float, high: float):
    """Primals drawn uniform on `[low, high]` at their operands' shapes and dtypes."""
    def drawn(seed: int, operands) -> tuple:
        rng = np.random.default_rng(seed)
        return tuple(np.asarray(rng.uniform(low, high, operand.shape), operand.dtype) for operand in operands)
    return drawn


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
        axes = tuple(range(1, len(operand.shape)))
        peak = np.abs(x).max(axis=axes, keepdims=True) + 1.0
        tied = rng.random(operand.shape) < 0.1
        x = np.where(tied, np.sign(rng.standard_normal(operand.shape)) * peak, x)
        found.append(np.asarray(x, operand.dtype))
    return tuple(found)


def _elementwise(meaning, dtypes, domain: tuple[float, float], families: dict, *, seeds: int = 16,
                 truth=None) -> TangentForm:
    """An elementwise meaning's declaration: one rank-one case a dtype of `dtypes`, drawn uniform on
    `domain`, and each family's range drawn alike."""
    cases = tuple((jax.ShapeDtypeStruct((ELEMENTS,), dtype),) for dtype in dtypes)
    return TangentForm(meaning, Cases(cases, _uniform(*domain), seeds=seeds, families={
        label: _uniform(*bounds) for label, bounds in families.items()}), truth=truth)


def _rows(meaning, operands_of, draw, families: dict, *, seeds: int = 16) -> TangentForm:
    """A row reduction's declaration: a case a dtype of `FLOATS` and a count of reduced axes (`ROWS`), its
    operands `operands_of(shape, dtype)`."""
    cases = tuple(operands_of(shape, dtype) for dtype in FLOATS for shape in ROWS)
    return TangentForm(meaning, Cases(cases, draw, seeds=seeds, families=families), layout="rows")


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


def _logistic_truth(x, direction):
    """The logistic's derivative as `s(x) s(-x)`, which float64's `s (1 - s)` rounds to zero past 37."""
    from dew.nn import activations

    return direction * activations.logistic_meaning(x) * activations.logistic_meaning(-x)


def gelu_exact(x):
    """`0.5 x erfc(-x / sqrt(2))` in at least float32, rounded once to `x`'s dtype:
    `activations.exact_gelu`'s meaning."""
    return jax.nn.gelu(_wide(x), approximate=False).astype(x.dtype)


def _one(shape, dtype) -> tuple:
    return (jax.ShapeDtypeStruct(shape, dtype),)


def _pair(shape, dtype) -> tuple:
    """A compensated pair's words: the high word, and its residual in the high word's working dtype."""
    return (jax.ShapeDtypeStruct(shape, dtype),
            jax.ShapeDtypeStruct(shape, jnp.promote_types(dtype, jnp.float32)))


declare(__name__, "compensated_sum", _rows(compensated_sum, _one, _normal(1.0), {
    "wide ranges": _normal(2.0 ** 60)}))
declare(__name__, "compensated_pair_sum", _rows(compensated_pair_sum, _pair, _normal(1.0), {
    "wide ranges": _normal(2.0 ** 60)}))
declare(__name__, "largest_peak", _rows(largest_peak, _one, _normal(1.0), {
    "tied maxima": _tied, "wide ranges": _normal(2.0 ** 60)}))
declare(__name__, "exp", _elementwise(exp, (jnp.float32, jnp.float64), (-20.0, 20.0), {
    "wide ranges": (-103.0, 88.7)}))
declare(__name__, "exp2", _elementwise(exp2, (jnp.float32, jnp.float64), (-30.0, 30.0), {
    "wide ranges": (-149.0, 127.99)}))
declare(__name__, "softplus", _elementwise(softplus, FLOATS, (-8.0, 8.0), {
    "wide ranges": (-100.0, 100.0), "past float32's exponentials": (-1e4, 1e4)}))
declare(__name__, "logistic", _elementwise(logistic, FLOATS, (-8.0, 8.0), {
    "wide ranges": (-100.0, 100.0), "past float32's exponentials": (-1e4, 1e4),
    # The tail where `s (1 - s)` rounds the slope to zero, which the accurate policy holds (BIBLE §6).
    "the upper tail": (17.0, 85.0)}, truth=_logistic_truth))
declare(__name__, "gelu_exact", _elementwise(gelu_exact, FLOATS, (-6.0, 6.0), {
    "wide ranges": (-30.0, 30.0), "far tails": (-1e4, 1e4)}))
