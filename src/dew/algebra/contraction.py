"""Scaled multilinear contractions (`scaled_contract`): a scalar times an einsum of operands, bound to its
meaning, the contraction as a ratio of its operands with the scalar its coefficient (`contracted_ratio`),
whose every derivative and transpose the algebra derives a ratio again, so a subnormal scale is held apart as
an unlanded factor at every order, as `dew.algebra.scan` reads states."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence

import jax.numpy as jnp
import numpy as np

from dew.algebra import ratios, windows
from dew.nn.derivatives import Realization, Statement, bind
from dew.nn.kernels.templates.axes import laid


def portable_einsum(subscripts: str, *operands):
    """A portable contraction as an einsum (`recurrence_algebra.portable_einsum`)."""
    from dew.nn.kernels import recurrence_algebra

    return recurrence_algebra.portable_einsum(subscripts, *operands)


def subnormal_reader_scale(scale: float | np.floating, dtype) -> np.floating | None:
    """The typed scale to hold apart if multiplying it into the reader could flush it."""
    if jnp.issubdtype(dtype, jnp.floating) and 0 < abs(float(scale)) < float(jnp.finfo(dtype).tiny):
        return dtype.type(scale)
    return None


def contracted_ratio(axes: Sequence[str], output: str, operands: tuple, scale, dtype, *,
                     einsum: Mapping | None = None, annihilating: bool = False):
    """The contraction of `operands` (each laid along its `axes`) to `output`, times `scale`, as one ratio of
    its operands with the scale its coefficient (`ratios.Ratio`, IEEE products): the scale and the operands
    unlanded factors of one product, so neither a subnormal scale underflows an input nor a product leaves the
    format before the scale meets it, and every derivative and transpose a ratio again
    (`ratios._ratio_jvp`, `_ratio_transpose`), its first, where the scale is normal, one einsum's own
    operations (`ratios._plain_tangent`), at `einsum`'s keywords where given (`Ratio.einsum`: the site's own
    dot's precision and preferred element type). `annihilating`, a guarded product's: a zero factor kills its
    term whatever the others (a zero direction or cotangent meeting an infinite operand gives 0, not NaN), in
    its value, every derivative and every transpose, the windowed engine's products (`Ratio.ieee_products`
    off) at every order but the first, whose plain contraction annihilates them too (`Ratio.guarded`), where
    IEEE products keep `0 inf`."""
    reduced = tuple(dict.fromkeys(tag for used in axes for tag in used if tag not in output))
    layout = (*output, *reduced)
    factors = [laid(operand.astype(dtype), used, layout)
               for used, operand in zip(axes, operands, strict=True)]
    over = tuple(range(len(output), len(layout)))
    terms = ((float(scale), tuple(("v", i) for i in range(len(factors)))),)
    form = ratios.Ratio(terms, (), 0, reduced=False, units=windows.Units(), over=over,
                        ieee_products=not annihilating, guarded=annihilating,
                        einsum=tuple(sorted((einsum or {}).items())))
    value = ratios.ratio(factors, form)
    return jnp.squeeze(value, axis=over) if over else value


@functools.cache
def scaled_contract(subscripts: str, scale: float | np.floating,
                    scale_dtype: np.dtype | None) -> Callable:
    """A multilinear contraction times `scale`: its value an einsum with the scale on its first operand, or
    its ratio where that would flush the scale (`subnormal_reader_scale`); bound to its meaning, the ratio
    (`contracted_ratio`), every derivative the algebra's. Equal-valued literals of different dtypes
    promote differently, so the cache keeps their dtype too."""
    from dew.nn.sharding import varied_alike

    inputs, output = subscripts.split("->")
    axes = inputs.split(",")

    def promoted(operands) -> np.dtype:
        return jnp.result_type(scale if scale_dtype is None else jnp.asarray(scale, dtype=scale_dtype),
                               *operands)

    def value(*operands):
        factor = scale if scale_dtype is None else jnp.asarray(scale, dtype=scale_dtype)
        if subnormal_reader_scale(scale, jnp.result_type(factor, operands[0])) is not None:
            return contracted_ratio(axes, output, operands, scale, promoted(operands))
        return portable_einsum(subscripts, factor * operands[0], *operands[1:])

    def meaning(*operands):
        return contracted_ratio(axes, output, operands, scale, promoted(operands))

    rule = bind(Statement("test_the_chunked_delta_rule_holds_every_order", meaning=meaning),
                Realization(value))

    def contraction(*operands):
        # The casts' transposes sum a varying cotangent back to each whole operand.
        return rule(*varied_alike(operands))

    return contraction
