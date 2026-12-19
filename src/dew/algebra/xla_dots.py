"""The products the algebra pass leaves to XLA, each with what reads its result alone written into JAX's
own dot (`written`, `fusion.fused_program`'s): the custom-call boundaries' census found, beside each cuBLAS
call XLA keeps, a sum over its batch dimensions and a convert narrowing its float32 sums, each a kernel of
its own and a round trip through memory, which XLA folds into neither call."""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
from jax.extend import core as jcore

from dew.algebra import forms
from dew.algebra.fusion import LOWERED_AS_REWRITTEN, Index, Written
from dew.nn.kernels import generation
from dew.nn.programs import canonical_precision, dot_arithmetic, dtype_of, own_preset
from dew.nn.sharding import explicit_placement


def written(index: Index, held: set[int]) -> list[Written]:
    """The products of `index`'s body no region of which the pass takes (`held` none of them), each with
    what reads its result alone written into JAX's own dot (the custom-call boundaries' proposal: XLA folds
    neither into a cuBLAS call, each a kernel of its own and a round trip through memory): a sum over its
    batch dimensions, those dimensions contracted in the dot instead (`_batch_summed`: a transposed batched
    dot's weight gradients), where the run's forms are the fast ones (`setting.accurate`: a reordering of the
    sums, which the accurate forms keep as written); and a narrowing convert of its float32 sums of 16-bit
    operands, the dot storing that dtype from its own preset's float32 sums, rounded once as the convert
    rounded them (`_narrowed_dot`), where the program lowers as rewritten (`LOWERED_AS_REWRITTEN`: a JVP
    past it gives each of its tangent's products the narrow type, rounding each before their sum where the
    program as written rounds their sum once). Each only where the value it absorbs has no other reader; the
    sums' order within float32 changes (check 1, not bit for bit). Each one's places join `held`."""
    from dew.algebra import setting

    reorders, narrows = not setting.accurate(), LOWERED_AS_REWRITTEN.get()
    jaxpr, dots = index.jaxpr, []
    for place, equation in enumerate(jaxpr.eqns):
        if place in held or equation.primitive is not jax.lax.dot_general_p:
            continue
        params, places, made = dict(equation.params), [place], equation.outvars[0]
        if reorders and (summing := _sole_reader(index, made, held)) is not None and (
                summed := _batch_summed(params, jaxpr.eqns[summing])) is not None:
            params, made = summed, jaxpr.eqns[summing].outvars[0]
            places.append(summing)
        if narrows and (converting := _sole_reader(index, made, held)) is not None and (
                narrowed := _narrowed_dot(params, equation.invars, jaxpr.eqns[converting])) is not None:
            params, made = narrowed, jaxpr.eqns[converting].outvars[0]
            places.append(converting)
        if len(places) == 1:
            continue
        inputs = tuple(var for var in equation.invars if isinstance(var, jcore.Var))
        if len(inputs) != len(equation.invars):
            continue
        held.update(places)
        dots.append(Written(tuple(places), inputs, (made,), place, functools.partial(_dotted, params),
                            ("xla dot", index.structure(inputs, tuple(places), (made,)))))
    return dots


def _dotted(params: Mapping, lhs: jax.Array, rhs: jax.Array) -> jax.Array:
    """JAX's dot of `lhs` and `rhs` under the dot equation's `params` (`written`)."""
    return jax.lax.dot_general_p.bind(lhs, rhs, **params)


def _sole_reader(index: Index, var: jcore.Var, held: set[int]) -> int | None:
    """The one equation of `index`'s body reading `var`, none held, where its body returns it not."""
    readers = index.readers.get(var, set())
    if var in index.escaping or len(readers) != 1:
        return None
    (place,) = readers
    return None if place in held else place


def _batch_summed(params: dict, summing: jcore.JaxprEqn) -> dict | None:
    """A dot's `params` with the batch dimensions `summing` sums its result over contracted instead, where it
    is a plain sum of the dot's own dtype over batch dimensions alone (its result's leading ones) and the
    dot places its result by none (`out_sharding`); None otherwise. The dot lands its sums where the sum
    placed them (`sharding.explicit_placement`): batch dimensions Explicit axes split on both operands,
    contracted, are a split contraction whose result's placement JAX asks to be told."""
    if summing.primitive is not jax.lax.reduce_sum_p:
        return None
    (lhs_contract, rhs_contract), (lhs_batch, rhs_batch) = params["dimension_numbers"]
    axes = tuple(summing.params["axes"])
    if (not axes or max(axes) >= len(lhs_batch)
            or params.get("out_sharding") is not None
            or summing.params.get("out_sharding") is not None
            or dtype_of(summing.invars[0]) != dtype_of(summing.outvars[0])):
        return None
    kept = [at for at in range(len(lhs_batch)) if at not in axes]
    return {**params, "dimension_numbers": (
        (tuple(lhs_contract) + tuple(lhs_batch[at] for at in axes),
         tuple(rhs_contract) + tuple(rhs_batch[at] for at in axes)),
        (tuple(lhs_batch[at] for at in kept), tuple(rhs_batch[at] for at in kept))),
        "out_sharding": explicit_placement(forms.aval(summing.outvars[0]))}


def _narrowed_dot(params: dict, operands: Sequence, converting: jcore.JaxprEqn) -> dict | None:
    """A dot's `params` storing its result in the dtype `converting` narrows its float32 sums to, where that
    is the dtype of both its 16-bit float operands, the dot sums them exactly in float32 (`_sums_once`) and
    the platform runs their own preset (`programs.own_preset`) storing it; None otherwise."""
    if converting.primitive is not jax.lax.convert_element_type_p:
        return None
    narrow = jnp.dtype(converting.params["new_dtype"])
    own = own_preset(narrow)
    if (own is None or converting.params.get("weak_type") or converting.params.get("sharding") is not None
            or {dtype_of(operand) for operand in operands} != {narrow}
            or jnp.dtype(params.get("preferred_element_type") or narrow) != jnp.float32
            or not _sums_once(params.get("precision"), narrow) or not _own_runs(narrow)):
        return None
    return {**params, "precision": own, "preferred_element_type": narrow}


def _sums_once(precision, dtype) -> bool:
    """Whether a dot of two `dtype` operands under `precision` is their float32 sums: no mode named (the
    backend's float32 sums of 16-bit operands, `programs.dot_arithmetic`), or the dtype's own preset."""
    return (dot_arithmetic(precision, dtype, dtype) is None
            or canonical_precision(precision) == own_preset(dtype))


def _own_runs(dtype) -> bool:
    """Whether the platform a call is placed on runs a 16-bit dtype's own preset (`programs.own_preset`):
    bfloat16's where its dot runs (`generation.bf16_dot_runs`), float16's on a GPU alone."""
    if jnp.dtype(dtype) == jnp.bfloat16:
        return generation.bf16_dot_runs()
    return generation.placed_platform() == 'gpu'
