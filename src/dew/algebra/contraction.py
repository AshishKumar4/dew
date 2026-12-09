"""Scaled multilinear contractions (`scaled_contract`): a scalar times an einsum of operands, bound as its own
meaning, whose first-order transposes and forward tangent are the contraction again, its scalar applied
before its products, and a subnormal scale held apart as an unlanded factor (`subnormal_contract`), as
`dew.algebra.scan` reads states."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence

import jax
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


def subnormal_contract(axes: Sequence[str], output: str, operands: tuple, scale, dtype):
    """Contract operands and a scale as unlanded factors of one product (`ratios.Ratio`), never a subnormal
    scale an underflowed input nor a product past the format before the scale meets it: every derivative
    and transpose of it a ratio again (`ratios._ratio_jvp`, `_ratio_transpose`), so at every order too."""
    reduced = tuple(dict.fromkeys(tag for used in axes for tag in used if tag not in output))
    layout = (*output, *reduced)
    factors = [laid(operand.astype(dtype), used, layout)
               for used, operand in zip(axes, operands, strict=True)]
    factors.append(jnp.asarray(np.asarray(scale, dtype)))
    over = tuple(range(len(output), len(layout)))
    terms = ((1.0, tuple(("v", i) for i in range(len(factors)))),)
    form = ratios.Ratio(terms, (), 0, reduced=False, units=windows.Units(), over=over, ieee_products=True)
    value = ratios.ratio(factors, form)
    return jnp.squeeze(value, axis=over) if over else value


@functools.cache
def scaled_contract(subscripts: str, scale: float | np.floating, scale_dtype: np.dtype | None):
    """A multilinear contraction whose transposes apply its scalar before their products. Equal-valued
    literals of different dtypes promote differently, so the cache keeps their dtype too. Bound to its
    meaning, its scale and operands unlanded factors of one product (`subnormal_contract`, whose every
    derivative is a ratio again: no order forms a product past the format before the scale meets it,
    `derivatives.bind`):
    its value the einsum, the scale on its first operand (the unlanded form at a subnormal scale); its
    first-order reverse each operand's transposed contraction, its scale applied first and cast to the
    operand's dtype; its forward mode two moving operands' terms in one contraction (`_joined`), any other
    count's each term's; every order above the first the meaning's."""
    from dew.nn.sharding import varied_alike

    inputs, output = subscripts.split("->")
    axes = inputs.split(",")

    def value(*operands):
        factor = scale if scale_dtype is None else jnp.asarray(scale, dtype=scale_dtype)
        first = jnp.result_type(factor, operands[0])
        if subnormal_reader_scale(scale, first) is not None:
            return subnormal_contract(axes, output, operands, scale, jnp.result_type(factor, *operands))
        return portable_einsum(subscripts, factor * operands[0], *operands[1:])

    def tangent(held, live, directions):
        if len(axes) == len(live) == 2:
            return _joined(subscripts, scale, scale_dtype)(held, directions)
        return sum(rule(*(direction if at == index else part for at, part in enumerate(held)))
                   for index, direction in zip(live, directions, strict=True))

    def pulled(saved, held, cotangent, live):
        del saved
        cotangents = []
        for index in live:
            others = tuple(part for at, part in enumerate(held) if at != index)
            remaining = [axis for at, axis in enumerate(axes) if at != index]
            transposed = ",".join((*remaining, output)) + "->" + axes[index]
            # A strong scalar can widen a contraction whose operand's cotangent stays narrower.
            cotangents.append(scaled_contract(transposed, scale, scale_dtype)(
                *others, cotangent).astype(held[index].dtype))
        return tuple(cotangents)

    def meaning(*operands):
        factor = scale if scale_dtype is None else jnp.asarray(scale, dtype=scale_dtype)
        return subnormal_contract(axes, output, operands, scale, jnp.result_type(factor, *operands))

    rule = bind(Statement("test_the_chunked_delta_rule_holds_every_order", meaning=meaning),
                Realization(value, pulled=pulled, tangent=tangent))

    def contraction(*operands):
        # The casts' transposes sum a varying cotangent back to each whole operand.
        return rule(*varied_alike(operands))

    return contraction


@functools.cache
def _joined(subscripts: str, scale: float | np.floating, scale_dtype: np.dtype | None) -> Callable:
    """The tangent of a two-operand `scaled_contract` moving at both, at its operands `held` along their
    `directions`: one contraction of its two terms (each a direction in its operand's place, the other operand
    held) laid side by side along a label of their own, so their products sum once, where each term's own
    contraction rounded apart and their sum cancelled (a replay's read of its state where both its reader and
    the state move: Mamba-3's chunked forward mode past its token recurrence's error under the gate's
    unfused compile, the 0.12.1 pin). The side-by-side contraction is `scaled_contract`'s own, so its
    scalar meets the first operand before its products. Terms an Explicit mesh places apart at one operand (a
    direction split where its operand is whole) are taken apart: laid side by side, the one array would need
    one placement of them."""
    from dew.nn.sharding import explicit_placement

    inputs, output = subscripts.split("->")
    axes = inputs.split(",")
    label = next(tag for tag in "klmnopqrstuvwxyz" if tag not in subscripts)
    beside = scaled_contract(",".join(axis + label for axis in axes) + "->" + output, scale, scale_dtype)
    rule = scaled_contract(subscripts, scale, scale_dtype)

    def joined(held, directions):
        terms = [[direction if at == index else part for at, part in enumerate(held)]
                 for index, direction in enumerate(directions)]
        slots = [[term[at] for term in terms] for at in range(len(axes))]
        if any(len({explicit_placement(jax.typeof(part)) for part in slot}) > 1 for slot in slots):
            return sum(rule(*term) for term in terms)
        # Concatenated, not stacked: under vmap an Explicit split of one term's batch reaches the other's.
        return beside(*(jnp.concatenate([part[..., None] for part in slot], axis=-1) for slot in slots))

    return joined
