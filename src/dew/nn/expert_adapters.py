"""What an adapter holds of an expert bank (`dew.lora` over `dew.nn.moe.ExpertLinear`): its low-rank factors,
an expert's a pair, and the experts it trains whole (`KEPT_EXPERTS`), declared beside the frozen bank where
its layer declares it (`declared_factors`, `declared_slices`) and set into it where a merge or an export
writes it (`with_experts`, `expert_matrix`).

An adapter set's (`dew.lora.AdapterSet`) hold each adapter's: every factor's experts carry the set's variants
on an axis after them, its adapters in turn and then the base alone, whose factors are zero
(`variant_factors`); its trained experts are a leaf of the groups each adapter trains, an expert and an
adapter (`variant_slices`, `expert_routes.Variants`)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from flax import linen as nn

from dew import quantization
from dew.collective import read_home
from dew.mesh import LogicalAxes

from .backbones.layer_names import Deferred, StoredRow, built_or_deferred
from .expert_low_rank import bank_axes
from .expert_parameters import Layered
from .kept_slices import StackedLeaf, with_slices
from .sharding import LOW_RANK_FACTORS, declared

KEPT_EXPERTS = "trained_experts"
"""The leaf beside an expert bank's kernel holding the experts of it an adapter trains whole, `[selected, in,
out]` (`LoRA.trained` naming one expert's module of a source written an expert apart,
`WeightLayout.expert_index`): the bank frozen and its trained experts this leaf of their own, which the rows
routed to them multiply by (`kept_slices`), merged and saved as those experts (`dew.lora`'s
`_Bound.slices`); and beside a table a source writes in parts, the parts it trains
(`engram.ShardedTable`)."""

# PEFT's init: A as torch's Linear default, kaiming-uniform with a=sqrt(5),
# which is uniform on +-1/sqrt(fan_in); B zero, so a fresh adapter is the
# identity.
INIT_A = nn.initializers.variance_scaling(1 / 3, "fan_in", "uniform")
INIT_A_EXPERTS = nn.initializers.variance_scaling(1 / 3, "fan_in", "uniform", batch_axis=(0,))
"""`INIT_A` of each expert of a bank's `lora_A` (`[experts, in, r]`), its fan-in the expert's inputs."""
INIT_B = nn.initializers.zeros
FACTOR_DTYPE = jnp.float32
"""What an adapter's factors are stored in, whatever its base's storage: attached, loaded or
initialized by the model rebuilt from its record."""


def declared_factors(module: nn.Module, axes: LogicalAxes, shapes: Sequence[tuple[int, ...]], *,
                     whole: bool, variants: int, dispatch: str, grouped: bool = False) -> None:
    """Declare an expert bank's factors, of `shapes` (`[experts, in, r]` and `[experts, r, out]`), in its
    setup, each with the bank's `axes` on its side of the rank (`expert_low_rank.bank_axes`), boxed with its
    mixture's `dispatch` (`sharding.ExpertBox`): of its every expert where `whole`, replicated when `grouped`
    (shared factors across contiguous expert blocks), else of some alone, and over a set each expert's
    `variants`."""
    for factor, init, (experts, *side) in zip(LOW_RANK_FACTORS, (INIT_A_EXPERTS, INIT_B), shapes,
                                              strict=True):
        shape = (experts, *(variants,) * (variants > 1), *side)
        boxed = declared(init, bank_axes(axes, factor, len(shape), whole=whole, grouped=grouped) or None,
                         dispatch)
        module.param(factor, boxed, shape, FACTOR_DTYPE)


def declared_slices(module: nn.Module, leaf: StackedLeaf, slices: tuple[int, ...], variants: int) -> None:
    """Declare the `slices` of the frozen leaf `module` holds (`leaf`, the same module) that train whole
    beside it (`KEPT_EXPERTS`), or over a set's `variants` of a bank the groups of them: a leaf of their
    own over the leaf's `slice_axes`, drawn as the frozen one's own rows, which its reader takes in their
    places (`StackedLeaf.kept`)."""
    stacked = leaf.stacked()

    def drawn(_key, *_):
        # Drawn by a model's init alone, whose bank is its float parameter, or one a serving rule stored
        # quantized there, its rows' values as stored (row 21803): a packed bank is a load's, whose slices an
        # adapter refuses where it binds (`dew.lora`).
        stack, layer = (stacked.stack, stacked.layer) if isinstance(stacked, Layered) else (stacked, None)
        rows = np.asarray(slices) // variants

        def taken(leaf) -> jax.Array:
            whole = jnp.asarray(leaf)
            return (whole if layer is None else whole[layer])[rows]

        held = jax.tree.map(taken, stack)
        return quantization.dequantized(held) if isinstance(held, quantization.Annotated) else held

    module.param(KEPT_EXPERTS, declared(drawn, leaf.slice_axes(len(slices))))


def expert_matrix(stored, row: int, bank) -> Deferred:
    """The matrix `stored` (a `bank` itself, or its trained experts) holds at `row`, alone and in the bank's
    dtype, read home only as an export writes it."""
    def built() -> np.ndarray:
        held = stored if isinstance(stored, np.ndarray | jax.Array | StoredRow) else np.asarray(stored)
        return read_home(held[row])

    return Deferred(tuple(stored.shape[1:]), bank.dtype, built)


def with_experts(kernel, kept, experts: tuple[int, ...]) -> jax.Array | Deferred:
    """A bank `kernel` (`[experts, in, out]`) with the rows of `experts` the trained `kept`, in its dtype;
    over leaves an export reads as it writes them (`stored_layers`), the bank it builds as it writes it."""
    return built_or_deferred(lambda kernel, kept: with_slices(jnp.asarray(kernel), experts, kept),
                             kernel, kept)


def rank_padded(leaf: jax.Array | None, axis: int, shape: tuple[int, ...], rank: int) -> jax.Array:
    """A factor of an adapter set's adapter, its rank `axis` zero-padded to `rank`; zeros of a factor shaped
    as `shape` at that rank where the adapter leaves the target be."""
    if leaf is None:
        return jnp.zeros((*shape[:axis], rank, *shape[axis + 1:]), FACTOR_DTYPE)
    widths = [(0, 0)] * leaf.ndim
    widths[axis] = (0, rank - leaf.shape[axis])
    return jnp.pad(leaf, widths)


def variant_factors(factor: str, held: Sequence[tuple[jax.Array, tuple[int, ...]] | None],
                    experts: tuple[int, ...], rank: int) -> jax.Array:
    """A set's `factor` of a bank, `[..., experts, variants, in, r]` or `[..., experts, variants, r, out]`
    past the axes before the experts' own (a run's layers): each adapter's (`held`, its leaf and the experts
    it holds; None where it leaves the bank be) over the set's `experts`, its rank zero-padded to the set's,
    then the base's zeros."""
    like = next(each[0] for each in held if each is not None)
    lead, axis = like.ndim - 3, like.ndim - (1 if factor == LOW_RANK_FACTORS[0] else 2)
    shape = (*like.shape[:lead], len(experts), *like.shape[lead + 1:])

    def laid(each: tuple[jax.Array, tuple[int, ...]] | None) -> jax.Array:
        whole = rank_padded(None, axis, shape, rank)
        if each is None:
            return whole
        leaf, own = each
        rows = np.asarray([experts.index(expert) for expert in own])
        return whole.at[(slice(None),) * lead + (rows,)].set(rank_padded(leaf, axis, leaf.shape, rank))

    return jnp.stack([laid(each) for each in (*held, None)], axis=lead + 1)


def variant_slices(kept: Mapping[int, tuple[jax.Array, tuple[int, ...]]], variants: int
                   ) -> tuple[tuple[int, ...], jax.Array]:
    """The groups of a bank a set's adapters train whole, in order (an expert's `variants` contiguous,
    `Variants.groups`), and their matrices, `[..., groups, in, out]`: `kept` each such adapter's leaf and
    the experts it holds, by the adapter's place."""
    rows = {expert * variants + place: (leaf, row) for place, (leaf, experts) in kept.items()
            for row, expert in enumerate(experts)}
    groups = tuple(sorted(rows))
    return groups, jnp.stack([rows[group][0][..., rows[group][1], :, :] for group in groups], axis=-3)


__all__ = ["FACTOR_DTYPE", "INIT_A", "INIT_A_EXPERTS", "INIT_B", "KEPT_EXPERTS", "declared_factors",
           "declared_slices", "expert_matrix", "rank_padded", "variant_factors", "variant_slices",
           "with_experts"]
