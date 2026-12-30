"""What each layer of a stack publishes under one name for a later pass over the same layers to read
(`PassPublished`): a looped block's first pass's keys and values (`decoder_stack.PASS_KV`), each layer's row
held as the stack's runs wrote it, so like layers stay one scanned run."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable
from typing import TypeGuard

import jax
import jax.numpy as jnp
import numpy as np

from ..mixer_base import PassKV


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class PassPublished:
    """What each layer of a stack publishes under one name for a later pass over the same layers to read
    (`LayerSpec.pass_names`), held as the runs wrote it: pieces, each the layers it holds (`indices`, in
    the order its rows lie) and their rows stacked on a leading axis, a scanned run's as its scan stacked
    them, a run of one's a row of one. A later pass's run reads its layers' rows as one piece where they
    are one (`taken`), so a scan's publication passes to the same scan of the next pass as it is."""

    pieces: tuple[tuple[tuple[int, ...], object], ...] = ()

    def tree_flatten(self):
        return tuple(rows for _, rows in self.pieces), tuple(indices for indices, _ in self.pieces)

    @classmethod
    def tree_unflatten(cls, held, rows):
        return cls(tuple(zip(held, rows, strict=True)))

    def taken(self, indices: tuple[int, ...]):
        """The rows of layers `indices` stacked in their order: the piece holding them as it is, else each
        layer's row gathered."""
        for held, rows in self.pieces:
            if held == indices:
                return rows
        return jax.tree.map(lambda *leaves: jnp.stack(leaves), *(self.row(index) for index in indices))

    def row(self, index: int):
        """Layer `index`'s row."""
        rows, at = {layer: (rows, at) for held, rows in self.pieces for at, layer in enumerate(held)}[index]
        return jax.tree.map(lambda leaf: leaf[at], rows)

    def holds(self, indices: tuple[int, ...]) -> bool:
        """Whether it holds a row of every layer of `indices`."""
        return set(indices) <= {layer for held, _ in self.pieces for layer in held}

    def with_rows(self, indices: tuple[int, ...], rows) -> PassPublished:
        """These rows beside the rows of layers `indices`, stacked in their order."""
        return PassPublished((*self.pieces, (indices, rows)))

    def by_rows(self, move: Callable, batch: int) -> PassPublished:
        """These rows with `move` applied to each array the call's `batch` rows lie along (`[layers, B,
        ...]`, the rows its second axis, which `move` moves: a compacted pass's or a walk's rows of the
        call's), an array every row shares (`[layers, 1, ...]`, a rotation's angles) as it is."""
        def moved(leaf):
            if (isinstance(leaf, jax.Array | np.ndarray | jax.ShapeDtypeStruct) and len(leaf.shape) > 1
                    and leaf.shape[1] == batch):
                return move(leaf)
            return leaf
        return PassPublished(tuple((indices, jax.tree.map(moved, rows)) for indices, rows in self.pieces))

    def holds_tokens(self, batch: int, length: int) -> bool:
        """Whether each array of these rows lies along the call's `batch` rows and `length` tokens
        (`[layers, B, S, ...]`) or is one every row shares (`[layers, 1, ...]`): what a compacted pass or a
        walk moves a token at a time (`relaid`)."""
        return all(len(leaf.shape) < 2 or leaf.shape[1] == 1 or tuple(leaf.shape[1:3]) == (batch, length)
                   for leaf in jax.tree.leaves(self))

    def relaid(self, move: Callable, batch: int, segments=None) -> PassPublished:
        """These rows moved by `move` along the call's `batch` rows (`by_rows`), each key's document
        (`PassKV.documents`) the one `segments` gives the place it moves to (`[B', S']`, a compacted pass's
        rows or a walk's new windows, which number their documents anew), so a query there reads its own
        document's keys alone; as they were where `segments` is None."""
        moved = self.by_rows(move, batch)

        def documented(held, layers: int):
            if not isinstance(held, PassKV) or held.documents is None or segments is None:
                return held
            return held._replace(documents=jnp.broadcast_to(
                jnp.asarray(segments, held.documents.dtype), (layers, *segments.shape)))
        return PassPublished(tuple(
            (indices, jax.tree.map(functools.partial(documented, layers=len(indices)), rows,
                                   is_leaf=lambda node: isinstance(node, PassKV)))
            for indices, rows in moved.pieces))


def rows_held(value, layers: tuple[int, ...]) -> TypeGuard[PassPublished]:
    """Whether `value`, a store's entry under the name a first pass publishes its layers' rows under
    (`LayerSpec.pass_names`), holds a row of every layer of `layers` (`PassPublished.holds`): what a later
    pass's run reads, its layer's own row of it (`decoder_stack.layer_store`), and a refined query's store
    holds for each layer reading it (`looping.refined`); none else, any other value no publication of
    rows."""
    return isinstance(value, PassPublished) and value.holds(layers)


def run_layers(first: int, repeats: int, period: int, positions: tuple[int, ...]) -> tuple[int, ...]:
    """The layers of a run from layer `first` of `repeats` repeats of `period` layers at `positions` of the
    period, in the order its scan stacks their rows: repeat by repeat."""
    return tuple(first + repeat * period + position for repeat in range(repeats) for position in positions)
