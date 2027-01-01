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

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax.custom_derivatives import zero_from_primal
from jax.typing import DTypeLike

from dew.nn.kernels._gemm.hooks import Parted
from dew.nn.kernels.grouped_rows import Gather, rows_permuted, rows_taken_oob
from dew.nn.kernels.routed import gather_sum, routed_kernel
from dew.nn.precision import at_least_fp32, widened_reduction


@functools.partial(
    jax.tree_util.register_dataclass,
    data_fields=("order", "table", "weights", "scales", "initial", "places"),
    meta_fields=("wide", "deferred"),
)
@dataclasses.dataclass(frozen=True)
class Combined:
    """A product's rows weighed and summed into their tokens (the module's docstring): `order`, int32
    `[slots]`, the sorted routes, the product's rows in that order; `table`, int32 `[tokens, top_k]`, each
    token's slots (`order`'s inverse); `weights` `[tokens, top_k]`, each route's weight; `scales` `[slots]`,
    each slot's weight in the product's row order (`weights` at `order`, held from their derivative: the
    routes' weights take theirs through `weights` alone); `initial`, `[tokens, width]` where given, each
    token's sum's first term (a mixture's shared experts' output, its routes' added to it in the one wide
    sum before its rounding), its cotangent the tokens' own; `wide`, when True, keeps the combined token
    accumulator (`weighted_slots`': at least fp32, the weights' and the initial's dtype where wider) so
    linear terms (an adapter's down update, the devices' own experts' sums) share one final round to the
    compute dtype. A call of no epilogue and no stacked layer. `places`, where the product's rows lie in an
    order of their own (a device's own experts' rows among every device's, `own_experts.OwnExperts`): each
    row's sorted route (`[rows]`, the routes' count for a row of none) and each sorted route's row
    (`[slots]`, the rows' count for a route of no row of the product's, read as zeros), whose combine runs
    after the product, never in its call (`expert_routes._sums_after`). `deferred`, where `wide`: its caller
    rounds the accumulator to the products' dtype once its other terms join (`deferred_wide`: an adapter's
    update, the devices' own experts' sums), so its output's cotangent holds no more than that dtype does,
    which its reverse reads it in whole (`read`); else the accumulator is the dispatch's output
    (`expert_dispatch`'s `summed_dtype`), its cotangent as wide, the part of it that reading drops taken into
    the routes' weights' cotangent (`pulled`'s `dropped`)."""

    order: jax.Array
    table: jax.Array
    weights: jax.Array
    scales: jax.Array
    initial: jax.Array | None = None
    places: tuple[jax.Array, jax.Array] | None = None
    wide: bool = False
    deferred: bool = False

    def accumulator(self, rows: DTypeLike) -> jnp.dtype:
        """The dtype its sum of product rows in `rows` accumulates in (`combined_dtype`)."""
        return combined_dtype(rows, self.weights.dtype, None if self.initial is None else self.initial.dtype)

    @property
    def rows(self) -> Gather:
        """Each of the product's rows' token: its sorted slot's (`order`) quotient by the top-k, in range (a
        token's), read by a launch as the sort left it (`Gather`), no table of tokens formed."""
        return Gather(self.order, self.table.shape[1], in_range=True)


def combined_dtype(rows: DTypeLike, weights: DTypeLike, initial: DTypeLike | None = None) -> jnp.dtype:
    """The dtype a combine of rows in `rows` weighed by weights in `weights` after an initial term in
    `initial` sums in: at least fp32, the weights' and the initial's where wider (`weighted_slots`), which a
    wide combine (`Combined.wide`) keeps."""
    return at_least_fp32(rows, weights, *(() if initial is None else (initial,)))


def summed_first(landing: Combined, slots: int, dtype: DTypeLike) -> Combined | None:
    """`landing`'s tokens as each device holding part of the sums of their routes' rows sums its part into
    them, where a token's accumulator moves fewer bytes across the devices than its routes' rows would
    (`slots` of them, of `dtype`): in the whole sum's accumulator (`weighted_slots`'), the weights widened to
    it, a wider first term's width kept, and that term left out, added once after the devices' sums. None
    where the rows move no more (a route a token, or two of a half-width product's), which the devices then
    add, the tokens summed from them after. Own experts' rows (`own_experts.OwnExperts`) and a tensor axis's
    shares of the down product's depth (`expert_shares.summed_landed`) take it."""
    wide = landing.accumulator(dtype)
    if landing.table.shape[0] * wide.itemsize >= slots * jnp.dtype(dtype).itemsize:
        return None
    return deferred_wide(dataclasses.replace(landing, weights=landing.weights.astype(wide), initial=None))


def deferred_wide(landing: Combined, initial: jax.Array | None = None) -> Combined:
    """`landing` kept in its accumulator (`Combined.wide`) until other terms join it, its rounding deferred to
    its caller, who rounds it to the products' dtype where `landing` rounded (`Combined.deferred`), or keeps
    it as the dispatch's own wide output where `landing` did (`expert_dispatch`'s `summed_dtype`); `initial`
    in place of its first term where given."""
    first = landing.initial if initial is None else initial
    return dataclasses.replace(landing, initial=first, wide=True,
                               deferred=landing.deferred or not landing.wide)


def summed_routes(out: jax.Array, table: jax.Array, weights: jax.Array,
                  initial: jax.Array | None = None, *, wide: bool = False,
                  oob_fill: bool = False) -> jax.Array:
    """`out` (`[slots, width]`) weighed and summed into each token (`[tokens, width]`) after `initial`:
    at least fp32 and the weights' and initial's width, rounded once to `out.dtype` (or kept in that
    accumulator when `wide`), on the routed sums' launch where its selector takes it."""
    first = None if initial is None else initial.dtype
    out_dtype = combined_dtype(out.dtype, weights.dtype, first) if wide else None
    if routed_kernel(out, table, weights, initial=initial, output=out_dtype) == 'rime':
        return gather_sum(out, table, weights, initial=initial, dtype=out_dtype)
    return weighted(out, table, weights, initial, out_dtype=out_dtype, oob_fill=oob_fill)


def summed(out, combined: Combined | None):
    """The product's rows `out` (`[slots, width]`) weighed and summed into each token (`[tokens, width]`),
    after its `initial` where given (`summed_routes`); `out` as it is for no `combined`."""
    if combined is None:
        return out
    return summed_routes(out, combined.table, combined.weights, combined.initial, wide=combined.wide)


def weighted(rows: jax.Array, table: jax.Array, weights: jax.Array, initial: jax.Array | None = None,
             *, out_dtype=None, oob_fill: bool = False) -> jax.Array:
    """Each token's `rows` at its slots (`table`, `[tokens, top_k]`) weighed and summed after its `initial`
    where given (`weighted_slots`): a combine's meaning, as XLA sums it."""
    flat = table.ravel()
    taken = rows_taken_oob(rows, flat) if oob_fill else rows[flat]
    return weighted_slots(taken.reshape(*table.shape, rows.shape[-1]), weights, initial, out_dtype=out_dtype)


def weighted_slots(slots: jax.Array, weights: jax.Array, initial: jax.Array | None = None,
                   *, out_dtype=None) -> jax.Array:
    """Each token's slots `[..., top_k, width]` weighed by their `weights` `[..., top_k]` and summed over the
    slots, its `initial` `[..., width]` where given a term of the same sum, in at least fp32 (the weights' and
    the initial's dtype where wider), rounded once to `out_dtype` (the slots' dtype when None): an expert
    dispatch's combine, a device's own slots' (`weighted`) and an exchange's landed back (`moe._dispatched`).
    The initial joins the reduction's output, where XLA forms it: joined to the terms before it, it had them
    all written out."""
    wide = combined_dtype(slots.dtype, weights.dtype, None if initial is None else initial.dtype)
    summed = jnp.sum(slots.astype(wide) * weights.astype(wide)[..., None], axis=-2)
    return (summed if initial is None else initial.astype(wide) + summed).astype(
        slots.dtype if out_dtype is None else out_dtype)


def scaled(rows: jax.Array, scales: jax.Array, dtype=None) -> jax.Array:
    """Each of `rows` times its slot's weight, at least fp32 and the weights' width, rounded once to `dtype`
    (the rows' where None)."""
    wide = at_least_fp32(rows.dtype, scales.dtype)
    return (rows.astype(wide) * scales.astype(wide)[:, None]).astype(rows.dtype if dtype is None else dtype)


@dataclasses.dataclass(frozen=True)
class Weighed:
    """A kernel gradient's operand rows weighed (`scaled_operand`): through `prologue` where given, rounded
    to the rows' dtype as the forward's operand is, each row then times its slot's weight (its last side)
    rounded once to `dtype`, the rows' where None: a launch's stage holds them so; where the kernel
    gradient multiplies a wider cotangent, its width (`weighed_at`), so `(w * x)^T dy` rounds no `w * x`
    the program's `x^T (w * dy)` never forms."""

    prologue: Callable | None
    dtype: jnp.dtype | None = None

    def __call__(self, rows: jax.Array, *sides: jax.Array) -> jax.Array:
        formed = rows if self.prologue is None else self.prologue(rows, *sides[:-1]).astype(rows.dtype)
        return scaled(formed, sides[-1], self.dtype)


def weighed_at(prologue, dtype) -> tuple:
    """`prologue` and the dtype a kernel gradient forms its rows in (`gemm._formed_rows`): a
    `scaled_operand`'s weighing (`Weighed`, a parted one's function too) into `dtype` where given, the one
    decision both read; any other prologue as it is, its rows formed in their own dtype (None)."""
    weighing = prologue.fn if isinstance(prologue, Parted) else prologue
    if dtype is None or not isinstance(weighing, Weighed):
        return prologue, None
    into = dataclasses.replace(weighing, dtype=jnp.dtype(dtype))
    return (Parted(into, prologue.parts) if isinstance(prologue, Parted) else into), jnp.dtype(dtype)


def scaled_operand(multiplied: tuple, combined) -> tuple:
    """The kernel gradient's operand (`multiplied`: its rows, prologue, side operands and their axes) with
    each row times its slot's weight, the slot's weight a side operand along its rows: `(w * x)^T dy` is
    `x^T (w * dy)`, so its cotangent is read as it lies; any other scatter's (`combined`) as it is. A parted
    prologue (`hooks.Parted`) stays one, its function's result scaled, so a launch reads its ranges."""
    if not isinstance(combined, Combined):
        return multiplied
    rows, prologue, arrays, axes = multiplied
    formed = (Weighed(None) if prologue is None else Parted(Weighed(prologue.fn), prologue.parts)
              if isinstance(prologue, Parted) else Weighed(prologue))
    return rows, formed, (*arrays, combined.scales), (*axes, ('rows',))


def pulled(product: jax.Array, operand: jax.Array, combined: Combined, dropped: jax.Array | None = None
           ) -> tuple[jax.Array, jax.Array]:
    """From the input gradient's `product` (each slot's token's cotangent through the matrix, `[slots,
    depth]`) and the forward's `operand` rows: the operand's cotangent, each row times its slot's weight,
    and each route's weight's cotangent (`[tokens, top_k]`), its slot's row of `product` against the
    operand's, both at the working width (at least fp32, the weights' where wider) and summed there, rounded
    once to the weights' dtype, as Dew's products sum: a CPU's over the fp32 terms widened exactly and
    rounded once (`precision.widened_reduction`), where its loop over the row rounded each step, a route
    weight's cotangent past twice the plain formula's error; wider terms its plain sum on every platform.
    `dropped`, the input gradient's product of the part of a wide combine's cotangent its reading narrowed
    away (`Combined.deferred`), its slots' sums added into the routes' weights' alone at their width."""
    gradient, per_slot = slot_gradients(product, operand, combined.scales, combined.weights.dtype)
    if dropped is not None:
        per_slot = per_slot + slot_gradients(dropped, operand, combined.scales, combined.weights.dtype)[1]
    return gradient, routed_weights(per_slot, combined)


def slot_gradients(product, operand, scales, weights_dtype):
    """The independent slot derivatives before returning each weight to its route."""
    wide = at_least_fp32(product.dtype, operand.dtype, weights_dtype)
    (per_slot,) = widened_reduction(_slot_sums, product.astype(wide), operand.astype(wide))
    return scaled(product, scales), per_slot


def routed_weights(per_slot: jax.Array, combined: Combined) -> jax.Array:
    """Each route's weight's cotangent (`[tokens, top_k]`) from its slot's (`per_slot`, `[slots]` in the
    product's row order: its row of the input gradient's product against the operand's, summed at the working
    width), at its token's place (`Combined.table`), rounded once to the weights' dtype: `pulled`'s."""
    return per_slot[combined.table.ravel()].reshape(combined.table.shape).astype(combined.weights.dtype)


def _slot_sums(product: jax.Array, operand: jax.Array) -> tuple[jax.Array]:
    """Each slot's row of `product` against its row of `operand`, both of one dtype (`pulled`'s)."""
    return (jnp.sum(product * operand, axis=-1),)


def weighed(scatter, live: set, start: int) -> bool:
    """Whether a reverse pass differentiates a `Combined` scatter's routes' weights: its leaves from `start`
    among the operands' (`leaves`' order), those differentiated at `live`."""
    return isinstance(scatter, Combined) and start + 2 in live


def leaves(scatter, weights: jax.Array | None, cotangent: jax.Array | None) -> tuple:
    """The cotangents of a product's `scatter`'s leaves: none for a permutation's, nor for a `Combined`'s
    tables and slots' weights (held), its routes' weights' `weights`, and its initial's the tokens'
    `cotangent` as the output took it, before any narrowing its products read (`read`): the sum's first
    term's, the tokens' own, in its dtype; zeros where no reverse pass reaches the output."""
    if not isinstance(scatter, Combined):
        return (zero_from_primal(scatter),)
    initial = scatter.initial
    added = (() if initial is None
             else (zero_from_primal(initial) if cotangent is None else cotangent.astype(initial.dtype),))
    return (zero_from_primal(scatter.order), zero_from_primal(scatter.table),
            zero_from_primal(scatter.weights) if weights is None else weights,
            zero_from_primal(scatter.scales), *added)


def through(launch: Callable) -> Callable:
    """`launch` (`gemm`'s value on grouped operands) taking a `Combined` scatter: its rows written in their
    own order, then summed into their tokens (`summed`); any other scatter its own."""
    @functools.wraps(launch)
    def combined(*args, scatter=None, **kwargs):
        if not isinstance(scatter, Combined):
            return launch(*args, scatter=scatter, **kwargs)
        return summed(launch(*args, scatter=None, **kwargs), scatter)

    return combined


def read(cotangent, saved, scatter, *, epilogue, first, named, out_dtype=None) -> tuple:
    """A scattered product's cotangent, named outputs and the table its gradients' launches read it
    through: read where its rows landed (row 1376), or gathered here for an epilogue's derivative, which
    reads it row by row, or a stack's layer's input gradient, whose launch reads no slots, no table then; a
    combined product's tokens' cotangent read through each slot's token (`Combined.rows`), of a call of no
    epilogue and no stacked layer, whose reverse weighs the slots' rows (`pulled`, `scaled_operand`). When
    `scatter.wide` deferred the single final round to `out_dtype`, restores the `out_dtype` cotangent so
    backward GEMMs stay in the compute dtype."""
    from dew.nn.kernels._gemm import hooks, quantized

    if isinstance(scatter, Combined):
        if scatter.wide and out_dtype is not None and cotangent is not None:
            cotangent = cotangent.astype(out_dtype)
        return cotangent, saved, scatter.rows
    if scatter is None:
        return cotangent, saved, None
    forms = hooks.stated_forms(epilogue)

    def gather(value):
        return rows_permuted(value, scatter)

    saved = quantized.on_rows(saved, forms, gather, indices=named)
    if epilogue is None and first is None:
        return cotangent, saved, scatter
    return quantized.on_rows(cotangent, forms, gather), saved, None
