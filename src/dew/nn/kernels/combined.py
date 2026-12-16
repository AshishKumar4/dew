"""A grouped product's rows weighed and summed into their tokens within its own call (`gemm.gemm`'s `scatter`
given a `Combined`): a mixture of experts' down projection and its combine as one, whose reverse reads each
token's cotangent where it lies, no `[slots, width]` cotangent of the product's rows formed.

The forward writes the product's rows and sums each token's routes at their slots, each weighed, at least
fp32, rounded once (`summed`: the routed sums' launch where its selector takes it, `routed.ROUTED`). Its
reverse reads the tokens' cotangent through each slot's token (`Combined.rows`), as a scattered product's
launches read theirs through its table: the input gradient's product is each slot's token's cotangent
through the matrix, which each slot's weight then scales (`pulled`, the operand's cotangent the forward's
reverse formed, `moe._combined_routes`' rounding); the kernel gradient reads the rows each scaled by its
slot's weight (`scaled_operand`, the operand's prologue), the cotangent's rows through the same table; and
each route's weight takes its token's cotangent against its slot's row, the product's row through the
matrix being that row (`pulled`: the input gradient's product against the operand, no saved rows)."""

import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.custom_derivatives import zero_from_primal

from dew.nn.kernels.routed import gather_sum, routed_launch
from dew.nn.kernels.templates.gemm import Gather, rows_permuted
from dew.nn.kernels.templates.gemm.hooks import Parted
from dew.nn.precision import at_least_fp32


class Combined(NamedTuple):
    """A product's rows weighed and summed into their tokens (the module's docstring): `order`, int32
    `[slots]`, the sorted routes, the product's rows in that order; `table`, int32 `[tokens, top_k]`, each
    token's slots (`order`'s inverse); `weights` `[tokens, top_k]`, each route's weight; `scales` `[slots]`,
    each slot's weight in the product's row order (`weights` at `order`, held from their derivative: the
    routes' weights take theirs through `weights` alone). A call of no epilogue and no stacked layer."""

    order: jax.Array
    table: jax.Array
    weights: jax.Array
    scales: jax.Array

    @property
    def rows(self) -> Gather:
        """Each of the product's rows' token: its sorted slot's (`order`) quotient by the top-k, in range (a
        token's), read by a launch as the sort left it (`Gather`), no table of tokens formed."""
        return Gather(self.order, self.table.shape[1], in_range=True)


def summed(out, combined: Combined | None):
    """The product's rows `out` (`[slots, width]`) weighed and summed into each token (`[tokens, width]`): at
    least fp32 and the weights' width, rounded once to the rows' dtype, on the routed sums' launch where its
    selector takes it; `out` as it is for no `combined`."""
    if combined is None:
        return out
    table, weights = combined.table, combined.weights
    if routed_launch(out, table, weights):
        return gather_sum(out, table, weights, name="combined_routes")
    return weighted(out, table, weights)


def weighted(rows: jax.Array, table: jax.Array, weights: jax.Array) -> jax.Array:
    """Each token's `rows` at its slots (`table`, `[tokens, top_k]`) weighed and summed (`weighted_slots`):
    a combine's meaning, as XLA sums it."""
    return weighted_slots(rows[table.ravel()].reshape(*table.shape, rows.shape[-1]), weights)


def weighted_slots(slots: jax.Array, weights: jax.Array) -> jax.Array:
    """Each token's slots `[..., top_k, width]` weighed by their `weights` `[..., top_k]` and summed over the
    slots, in at least fp32 (the weights' dtype where wider), rounded once to the slots' dtype: an expert
    dispatch's combine, a device's own slots' (`weighted`) and an exchange's landed back
    (`moe._dispatched`)."""
    wide = jnp.result_type(at_least_fp32(slots.dtype), weights.dtype)
    return jnp.sum(slots.astype(wide) * weights.astype(wide)[..., None], axis=-2).astype(slots.dtype)


def scaled(rows: jax.Array, scales: jax.Array) -> jax.Array:
    """Each of `rows` times its slot's weight, at least fp32 and the weights' width, rounded once to the
    rows' dtype."""
    wide = jnp.result_type(at_least_fp32(rows.dtype), scales.dtype)
    return (rows.astype(wide) * scales.astype(wide)[:, None]).astype(rows.dtype)


def _scaled_prologue(prologue, rows: jax.Array, *sides: jax.Array) -> jax.Array:
    """`prologue(rows, *sides[:-1])`, each row then times its slot's weight (`sides[-1]`)."""
    return scaled(prologue(rows, *sides[:-1]), sides[-1])


def scaled_operand(multiplied: tuple, combined) -> tuple:
    """The kernel gradient's operand (`multiplied`: its rows, prologue, side operands and their axes) with
    each row times its slot's weight, the slot's weight a side operand along its rows: `(w * x)^T dy` is
    `x^T (w * dy)`, so its cotangent is read as it lies; any other scatter's (`combined`) as it is. A parted
    prologue (`hooks.Parted`) stays one, its function's result scaled, so a launch reads its ranges."""
    if not isinstance(combined, Combined):
        return multiplied
    rows, prologue, arrays, axes = multiplied
    formed = (scaled if prologue is None
              else Parted(functools.partial(_scaled_prologue, prologue.fn), prologue.parts)
              if isinstance(prologue, Parted) else functools.partial(_scaled_prologue, prologue))
    return rows, formed, (*arrays, combined.scales), (*axes, ('rows',))


def pulled(product: jax.Array, operand: jax.Array, combined: Combined) -> tuple[jax.Array, jax.Array]:
    """From the input gradient's `product` (each slot's token's cotangent through the matrix, `[slots,
    depth]`) and the forward's `operand` rows: the operand's cotangent, each row times its slot's weight,
    and each route's weight's cotangent (`[tokens, top_k]`), its slot's row of `product` against the
    operand's, summed at least fp32 and rounded once to the weights' dtype."""
    wide = jnp.result_type(at_least_fp32(product.dtype), operand.dtype, combined.weights.dtype)
    per_slot = jnp.sum(product.astype(wide) * operand.astype(wide), axis=-1)
    weights = per_slot[combined.table.ravel()].reshape(combined.table.shape).astype(combined.weights.dtype)
    return scaled(product, combined.scales), weights


def weighed(scatter, live: set, start: int) -> bool:
    """Whether a reverse pass differentiates a `Combined` scatter's routes' weights: its leaves from `start`
    among the operands' (`leaves`' order), those differentiated at `live`."""
    return isinstance(scatter, Combined) and start + 2 in live


def leaves(scatter, weights: jax.Array | None) -> tuple:
    """The cotangents of a product's `scatter`'s leaves: none for a permutation's, nor for a `Combined`'s
    tables and slots' weights (held), its routes' weights' `weights`."""
    if not isinstance(scatter, Combined):
        return (zero_from_primal(scatter),)
    return (zero_from_primal(scatter.order), zero_from_primal(scatter.table),
            zero_from_primal(scatter.weights) if weights is None else weights,
            zero_from_primal(scatter.scales))


def through(launch: Callable) -> Callable:
    """`launch` (`gemm`'s value on grouped operands) taking a `Combined` scatter: its rows written in their
    own order, then summed into their tokens (`summed`); any other scatter its own."""
    @functools.wraps(launch)
    def combined(*args, scatter=None, **kwargs):
        if not isinstance(scatter, Combined):
            return launch(*args, scatter=scatter, **kwargs)
        return summed(launch(*args, scatter=None, **kwargs), scatter)

    return combined


def read(cotangent, scatter, *, epilogue, first) -> tuple:
    """A scattered product's cotangent (`gemm`'s `scatter`) and the table its gradients' launches read it
    through: read where its rows landed (row 1376), or gathered here for an epilogue's derivative, which
    reads it row by row, or a stack's layer's input gradient, whose launch reads no slots, no table then; a
    combined product's tokens' cotangent read through each slot's token (`Combined.rows`), of a call of no
    epilogue and no stacked layer, whose reverse weighs the slots' rows (`pulled`, `scaled_operand`)."""
    if isinstance(scatter, Combined):
        return cotangent, scatter.rows
    if scatter is None or (epilogue is None and first is None):
        return cotangent, scatter
    return jax.tree.map(lambda d: rows_permuted(d, scatter), cotangent), None
