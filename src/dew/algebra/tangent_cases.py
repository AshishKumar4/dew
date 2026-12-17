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
from dew.algebra.tangent_meanings import (
    compensated_pair_sum,
    compensated_sum,
    exp,
    exp2,
    gelu_exact,
    largest_peak,
    logistic,
    softplus,
    squash,
    unit_rows,
)

ELEMENTS = 4096
"""An elementwise case's length: its form reads the extent from its operands, so one length serves all."""

ROWS = (64, 48), (64, 6, 8), (64, 3, 4, 5), (64, 2, 3, 4, 5)
"""A row reduction's cases: rows first, then one to four reduced axes, each axis an extent of its own, which
its form reads from its operands. Its form is one text over its operands' rank, held to the program chosen at
each of these (`generate._rank_free`), so it runs at any count of reduced axes."""

FLOATS = (jnp.float32,)
"""The working dtype a tangent is generated for: a narrower float's (bfloat16, float16, a float8) tangent
works in it and rounds once, as its value does, and float64's is its meaning's own JAX derivative
(`tangents.tangent`) but where a declaration generates its own (`WIDE`)."""


WIDE = (*FLOATS, jnp.float64)
"""The dtypes a tangent is generated for where its meaning's own derivative rounds it away or has a pole in
float64 too, its float64 call's form the engine's (`tangents.tangent`): a stated truth is generation's
alone, never read at run time."""


def logistic_truth(x, direction):
    """The logistic's derivative as `s(x) s(-x)`, which float64's `s (1 - s)` rounds to zero past 37."""
    from dew.nn import activations

    return direction * activations.logistic_meaning(x) * activations.logistic_meaning(-x)


def squash_truth(r, direction):
    """The squash's derivative `dr / (1 + |r|)^2`, which float64's own quotient rule
    `((1 + |r|) - |r|) dr / (1 + |r|)^2` rounds to zero past `|r|` of 2^53."""
    return direction / (1.0 + jnp.abs(r)) ** 2


def squash_baseline(r, direction):
    """The squash's tangent as its site computed it before the engine derived it (`TangentForm.baseline`):
    `dr / (1 + |r|) / (1 + |r|)`, its direction divided twice, never the quotient rule's `(1 + |r| - |r|)`
    nor the square past `|r|` of 2^64."""
    held = 1.0 + jnp.abs(r)
    return direction / held / held


def unit_rows_baseline(x, direction):
    """The unit norm as PyTorch writes it and its autograd differentiates it, the same function: each row
    over `sqrt(sum(x^2) + eps)` beside that length's inverse, differentiated by JAX's own rules for the
    division and the root (`TangentForm.baseline`): an independent writing of the meaning, whose error
    against float64 is the bar the default meets."""
    from dew.nn.precision import L2NORM_EPS

    axes = tuple(range(1, x.ndim))

    def normalized(x):
        length = jnp.sqrt(jnp.sum(x * x, axis=axes, keepdims=True) + L2NORM_EPS)
        return x / length, jnp.squeeze(1 / length, axes)

    return jax.jvp(normalized, (x,), (direction,))[1]


def _uniform(low: float, high: float):
    """Primals drawn uniform on `[low, high]` at their operands' shapes and dtypes."""
    def drawn(seed: int, operands) -> tuple:
        rng = np.random.default_rng(seed)
        return tuple(np.asarray(rng.uniform(low, high, operand.shape), operand.dtype) for operand in operands)
    return drawn


def _by_width(wide: tuple[float, float], narrow: tuple[float, float]):
    """Primals drawn uniform on `wide` for float64 operands and on `narrow` for the others: a family whose
    range only a float64 case holds apart (a narrower float's own is another family's)."""
    def drawn(seed: int, operands) -> tuple:
        rng = np.random.default_rng(seed)
        return tuple(np.asarray(rng.uniform(*(wide if np.dtype(operand.dtype) == np.float64 else narrow),
                                            operand.shape), operand.dtype) for operand in operands)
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


def _finite_tails(seed: int, operands) -> tuple:
    """Primals across each dtype's upper and lower finite tails (`±[0.5 * fmax, fmax]`, including exact
    `±fmax`), catching product orders that overflow an intermediate before scaling it down."""
    rng = np.random.default_rng(seed)
    found = []
    for operand in operands:
        fmax = float(np.finfo(operand.dtype).max)
        signs = np.where(rng.random(operand.shape) < 0.5, -1.0, 1.0)
        mags = rng.uniform(0.5, 1.0, operand.shape) * fmax
        values = np.asarray(signs * mags, operand.dtype)
        if values.size >= 2:
            values.flat[0] = np.asarray(fmax, operand.dtype)
            values.flat[1] = np.asarray(-fmax, operand.dtype)
        found.append(values)
    return tuple(found)


def _elementwise(meaning, dtypes, domain: tuple[float, float], families: dict, *, seeds: int = 16,
                 truth=None, ranges: dict | None = None, baseline=None) -> TangentForm:
    """An elementwise meaning's declaration: one rank-one case a dtype of `dtypes`, drawn uniform on
    `domain`, and each family's range drawn alike; each of `ranges` held in range alone
    (`TangentForm.ranges`); `baseline` its site's former arithmetic (`TangentForm.baseline`)."""
    # A float64 case typed with 64-bit values on, which a type of float64 holds only then.
    with jax.enable_x64(new_val=jnp.float64 in dtypes):
        cases = tuple((jax.ShapeDtypeStruct((ELEMENTS,), dtype),) for dtype in dtypes)
    drawn = {label: _uniform(*bounds) if isinstance(bounds, tuple) else bounds
             for label, bounds in families.items()}
    ranged = {label: _uniform(*bounds) if isinstance(bounds, tuple) else bounds
              for label, bounds in (ranges or {}).items()}
    return TangentForm(meaning, Cases(cases, _uniform(*domain), seeds=seeds, families=drawn), truth=truth,
                       ranges=ranged, baseline=baseline)


def _rows(meaning, operands_of, draw, families: dict, *, seeds: int = 16) -> TangentForm:
    """A row reduction's declaration: a case a dtype of `FLOATS` and a count of reduced axes (`ROWS`), its
    operands `operands_of(shape, dtype)`."""
    cases = tuple(operands_of(shape, dtype) for dtype in FLOATS for shape in ROWS)
    return TangentForm(meaning, Cases(cases, draw, seeds=seeds, families=families), layout="rows")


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
declare(__name__, "exp", _elementwise(exp, FLOATS, (-20.0, 20.0), {
    "wide ranges": (-103.0, 87.0)}, ranges={"the top binade": (87.0, 88.72)}))
declare(__name__, "exp2", _elementwise(exp2, FLOATS, (-30.0, 30.0), {
    "wide ranges": (-149.0, 126.0)}, ranges={"the top binade": (127.0, 127.99)}))
declare(__name__, "softplus", _elementwise(softplus, FLOATS, (-8.0, 8.0), {
    "wide ranges": (-100.0, 100.0), "past float32's exponentials": (-1e4, 1e4)}))
declare(__name__, "logistic", _elementwise(logistic, WIDE, (-8.0, 8.0), {
    "wide ranges": (-100.0, 100.0), "past float32's exponentials": (-1e4, 1e4),
    # The upper tails, where `s` rounds to 1 (past 17 in float32, past 37 in float64), so `s (1 - s)`
    # computes a zero slope though the true one, about `e^-x`, stays a normal number (to 87 and 708): a
    # form is judged there against the float64 truth, so one that rounds the slope away is not admitted.
    "the upper tail": (17.0, 85.0), "float64's upper tail": (85.0, 700.0)}, truth=logistic_truth))
declare(__name__, "gelu_exact", _elementwise(
    gelu_exact,
    FLOATS,
    (-6.0, 6.0),
    {"wide ranges": (-30.0, 30.0), "far tails": (-1e4, 1e4)},
    ranges={"finite tails": _finite_tails},
))
declare(__name__, "squash", _elementwise(squash, WIDE, (-8.0, 8.0), {
    "wide ranges": (-1e4, 1e4), "near zero": (-2.0 ** -20, 2.0 ** -20),
    # Where `1 + |r|` rounds to `|r|` (ATK's center of -2^25; float64's past 2^53), and past where
    # `(1 + |r|)^2` overflows.
    "saturated": (-2.0 ** 30, 2.0 ** 30),
    "saturated in float64": _by_width((-2.0 ** 60, 2.0 ** 60), (-2.0 ** 30, 2.0 ** 30))},
    ranges={"past float32's squares": (-1e30, 1e30)},
    truth=squash_truth, baseline=squash_baseline))
with jax.enable_x64(new_val=True):
    # A float64 case typed with 64-bit values on, which a type of float64 holds only then: its form the
    # engine's, so no float64 call reads the meaning, whose eps is the default's, at run time.
    _UNIT_ROWS = tuple((jax.ShapeDtypeStruct((64, 48), dtype),) for dtype in WIDE)
declare(__name__, "unit_rows", TangentForm(unit_rows, Cases(_UNIT_ROWS, _normal(1.0), seeds=16, families={
    # Rows near the root of the eps (2^-12 an entry, eps a share of the sum of squares), and past 2^42,
    # where `r^3` leaves float32's normals.
    "short rows": _normal(2.0 ** -12), "long rows": _normal(2.0 ** 48)}),
    layout="rows", baseline=unit_rows_baseline))
