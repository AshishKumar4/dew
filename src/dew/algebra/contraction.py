"""Scaled multilinear contractions (`scaled_contract`): a scalar times an einsum of operands whose every
derivative and transpose is the contraction again, its scalar applied before its products, and a subnormal
scale held apart as an unlanded factor (`subnormal_contract`), as `dew.algebra.scan` reads states."""

from __future__ import annotations

import functools
from collections.abc import Sequence

import jax.numpy as jnp
import numpy as np

from dew.algebra import ratios, windows
from dew.nn.derivatives import Protected, contracted, declared_tangent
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
    """Contract operands and a subnormal scale as unlanded factors, not as an underflowed input."""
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
    literals of different dtypes promote differently, so the cache keeps their dtype too."""
    from jax.custom_derivatives import SymbolicZero

    from dew.nn.kernels import generation
    from dew.nn.sharding import varied_alike

    inputs, output = subscripts.split("->")
    axes = inputs.split(",")

    def value(*operands):
        factor = scale if scale_dtype is None else jnp.asarray(scale, dtype=scale_dtype)
        first = jnp.result_type(factor, operands[0])
        if subnormal_reader_scale(scale, first) is not None:
            return subnormal_contract(axes, output, operands, scale, jnp.result_type(factor, *operands))
        return portable_einsum(subscripts, factor * operands[0], *operands[1:])

    def tangent(primals, tangents):
        out = value(*primals)
        live = tuple(index for index, part in enumerate(tangents) if not isinstance(part, SymbolicZero))
        if not live:
            return out, jnp.zeros_like(out)
        moving = tuple(tangents[index] for index in live)

        def applied(held, directions):
            return sum(rule(*(direction if at == index else part for at, part in enumerate(held)))
                       for index, direction in zip(live, directions, strict=True))

        def pulled(held, cotangent):
            cotangents = []
            for index in live:
                others = tuple(part for at, part in enumerate(held) if at != index)
                remaining = [axis for at, axis in enumerate(axes) if at != index]
                transposed = ",".join((*remaining, output)) + "->" + axes[index]
                # A strong scalar can widen a contraction whose operand's cotangent stays narrower.
                cotangents.append(scaled_contract(transposed, scale, scale_dtype)(
                    *others, cotangent).astype(held[index].dtype))
            return tuple(cotangents)

        return out, generation.linear_map(applied, pulled, primals, moving)

    rule = contracted("test_the_chunked_delta_rule_holds_every_order")(
        declared_tangent(Protected(), value, tangent, symbolic_zeros=True))

    def contraction(*operands):
        # The casts' transposes sum a varying cotangent back to each whole operand.
        return rule(*varied_alike(operands))

    return contraction
