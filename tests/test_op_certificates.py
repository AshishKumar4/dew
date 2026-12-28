"""The per-operation certificates' exact oracle (tests/op_certificates.py) against exact rational
rounding: random operands, and the operands where a float64 evaluation would round wrongly or a
format's edges decide (ties, a fused multiply-add's low part, subnormal cells, overflow, signed zero)."""


import numpy as np
import op_certificates as oc
import pytest

FORMATS = [oc.FLOAT32, oc.BFLOAT16]


def _interval_rounded(function, values, fmt: oc.Format) -> np.ndarray:
    """RN in `fmt` of `function` (of mpmath's interval context and an interval) at each value, by
    interval arithmetic alone, at rising precision."""
    out = []
    for value in values:
        for precision in (96, 192, 384):
            with oc.interval_precision(precision) as iv:
                ends = oc.interval_ends(function(iv, iv.mpf(float(value))), precision)
            lower, upper = (oc.fraction_rounded(end, fmt) for end in ends)
            if lower == upper:
                out.append(lower)
                break
        else:
            raise AssertionError(value)
    return np.array(out)


def _near_midpoints(values, estimate, fmt: oc.Format, count: int) -> np.ndarray:
    """The `count` values whose estimate lies nearest a midpoint of `fmt`, relative to it."""
    spacing = np.ldexp(1.0, np.maximum(np.frexp(estimate)[1] - 1, fmt.emin) - (fmt.precision - 1))
    offset = np.abs((estimate / spacing) % 1 - 0.5) * spacing / np.abs(estimate)
    return values[np.argsort(offset)[:count]]


@pytest.mark.parametrize("fmt", FORMATS, ids=lambda fmt: fmt.name)
def test_exp_rounds_as_interval_arithmetic_does(fmt):
    """Random arguments over exp's whole range in `fmt`, the ones whose float64 exp lies nearest a
    midpoint (the oracle's interval path), and the edges: underflow to subnormals and zero, overflow."""
    rng = np.random.default_rng(4)
    values = oc.exact_cast(rng.uniform(-110.0, 90.0, 1 << 20), fmt)
    values = values[np.isfinite(values)]
    hard = _near_midpoints(values, np.exp(values), fmt, 64)
    edges = oc.exact_cast(np.array([-103.97, -103.28, -87.34, -87.33, 88.72, 88.73, 0.0, -0.0, 1e-30]), fmt)
    sample = np.concatenate([values[:2000], hard, edges])
    expected = _interval_rounded(lambda iv, x: iv.exp(x), sample, fmt)
    assert not oc.mismatches(oc.exp_rounded(sample, fmt), expected, fmt).any()


