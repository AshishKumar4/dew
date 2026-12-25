"""The unit norm's law (docs/design/algebra.md §1.3): a row over its L2 length, `y = w r` for the row `w` and
its inverse length `r = rsqrt(c + sum(w^2))`, differentiates through its own outputs, `dr = -r (r <y, t>)`
and `dy = r (t - y <y, t>)`: the direction's radial part taken away before it is scaled, every term at the
row's scale, where the meaning's own derivative reads `r / (c + sum(w^2))`, `r^3`, which float32 flushes
past rows of about 2^42. A derived tangent whose meaning is a unit norm beside its inverse length (`laws`)
is proposed this form beside the engine's own (`error.proposed`'s `laws`), which the gate admits or refuses
as any other: the law is the engine's, the choice the gate's. The form reads the forward's two outputs and
the direction alone, never the row, so an order above the first differentiates the outputs through the
derived rule again."""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jax.extend import core as jcore

_LAYOUT = frozenset({jax.lax.broadcast_in_dim_p, jax.lax.reshape_p, jax.lax.squeeze_p})
"""Equations that only lay a value out (its elements unchanged): read through where a norm is matched."""


@dataclasses.dataclass(frozen=True)
class _Norm:
    """A meaning's unit norm: the output places of its unit row and its inverse length, and the axes its sum
    of squares reduces."""

    unit: int
    inverse: int
    axes: tuple[int, ...]


def laws(meaning: Callable, primals: Sequence[jax.ShapeDtypeStruct]) -> list[tuple[str, Callable]]:
    """The unit norm's form of `meaning`'s tangent where `meaning` (of one primal) is a unit norm beside its
    inverse length (`_matched`), over `(primal, direction, *values)` returning its tangents and then its
    values, as a derived tangent's whole derivative does (`dew.nn.derived.tangents.derivative`); none for any
    other meaning."""
    norm = _matched(jax.make_jaxpr(meaning)(*primals)) if len(primals) == 1 else None
    if norm is None:
        return []

    def tangent(primal, direction, *values):
        del primal
        unit, inverse = values[norm.unit], values[norm.inverse]
        scale = jnp.expand_dims(inverse, norm.axes) if inverse.ndim < unit.ndim else inverse
        along = direction.astype(unit.dtype)
        radial = jnp.sum(unit * along, axis=norm.axes, keepdims=True)
        moved = {norm.unit: scale * (along - unit * radial),
                 norm.inverse: jnp.reshape(-(scale * (scale * radial)), inverse.shape)}
        return (*(moved[place] for place in range(len(values))), *values)

    return [("the unit norm's law", tangent)]


def _matched(closed) -> _Norm | None:
    """`closed`'s unit norm where its one input `x` makes two outputs, `w r` and `r` (each laid out as it is,
    `_LAYOUT`), for `w` the input (or its widening) and `r = rsqrt(c + sum(w^2))` over some axes and a
    constant `c`; None for any other program."""
    jaxpr = closed.jaxpr
    if len(jaxpr.invars) != 1 or len(jaxpr.outvars) != 2:
        return None
    (row,) = jaxpr.invars
    made = {var: equation for equation in jaxpr.eqns for var in equation.outvars}

    def source(atom):
        # The value `atom` lays out, read back through its layout-only equations.
        while isinstance(atom, jcore.Var) and (equation := made.get(atom)) is not None \
                and equation.primitive in _LAYOUT:
            atom = equation.invars[0]
        return atom

    def widened(atom) -> bool:
        if atom is row:
            return True
        equation = made.get(atom) if isinstance(atom, jcore.Var) else None
        return (equation is not None and equation.primitive is jax.lax.convert_element_type_p
                and equation.invars[0] is row)

    def squares(atom):
        # The row `w` whose squares `atom` is: `square(w)`, `w ** 2` or `w * w`.
        equation = made.get(atom) if isinstance(atom, jcore.Var) else None
        if equation is None:
            return None
        if equation.primitive is jax.lax.square_p or (
                equation.primitive is jax.lax.integer_pow_p and equation.params["y"] == 2):
            return equation.invars[0]
        if equation.primitive is jax.lax.mul_p and equation.invars[0] is equation.invars[1]:
            return equation.invars[0]
        return None

    def inverse_length(atom):
        # `(w, axes)` where `atom` is `rsqrt(c + sum(w^2, axes))` for a constant `c` at least zero.
        equation = made.get(atom) if isinstance(atom, jcore.Var) else None
        if equation is None or equation.primitive is not jax.lax.rsqrt_p:
            return None
        added = made.get(equation.invars[0]) if isinstance(equation.invars[0], jcore.Var) else None
        if added is None or added.primitive is not jax.lax.add_p:
            return None
        literals = [atom for atom in added.invars if isinstance(atom, jcore.Literal)]
        others = [atom for atom in added.invars if not isinstance(atom, jcore.Literal)]
        if len(literals) != 1 or len(others) != 1 or jnp.ndim(literals[0].val) != 0:
            return None
        summed = made.get(source(others[0])) if isinstance(source(others[0]), jcore.Var) else None
        if summed is None or summed.primitive is not jax.lax.reduce_sum_p:
            return None
        widest = squares(summed.invars[0])
        if widest is None or not widened(widest) or float(literals[0].val) < 0:
            return None
        return widest, tuple(summed.params["axes"])

    for unit, inverse in ((0, 1), (1, 0)):
        found = inverse_length(source(jaxpr.outvars[inverse]))
        product = made.get(jaxpr.outvars[unit]) if isinstance(jaxpr.outvars[unit], jcore.Var) else None
        if found is None or product is None or product.primitive is not jax.lax.mul_p:
            continue
        widest, axes = found
        factors = {source(atom) for atom in product.invars}
        if factors == {widest, source(jaxpr.outvars[inverse])}:
            return _Norm(unit, inverse, axes)
    return None
