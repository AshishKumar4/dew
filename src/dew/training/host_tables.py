"""A run's trained lookup tables kept in host memory (row 19525).

A table `Layout.host_parameters` keeps in pinned host memory that the run trains is read by its rows on the
host (`dew.nn.host_memory.rows_at`), its gradient those rows' cotangents added into it there
(`_host_scattered`), and its moments, its average and its window's sum lie beside it (`Layout.hosted`): no
array of its size reaches the device. Every step's arithmetic on it runs where it lies (`lying`), and its
optimizer's update too (`split`): the update runs once over the leaves on the device, the tables left out as
optax's own masks leave a leaf out (`optax.MaskedNode`), and once on the host over the tables alone, each
call reading its own leaves. That is the update one call over every leaf makes wherever each of its results
reads one parameter's leaves alone (an elementwise optimizer's, its state's scalars, a step count, the same in
both calls), which the step holds it to (`dew.training.transaction.optimizer_update`); Dew's clip, which
reads every leaf, clips both by the whole gradient's norm, held for them (`dew.nn.host_memory.held`): each
leaf's sum of squares taken where it lies, two scalars crossing between the host and the device.
"""

from __future__ import annotations

import contextlib
from collections.abc import Callable, Sequence

import jax
import optax

from dew.distributed.held_rows import HeldRows
from dew.nn.host_memory import global_norm, held, looked_up, lying, on_host
from dew.optim import _widened

type Update = Callable[..., tuple]
"""An optimizer's update as a step calls it: of its gradient, state, parameters and the step's extra
arguments (`dew.training.transaction.optimizer_update`), to its updates and new state."""


def hosted(params) -> tuple[bool, ...]:
    """Whether each leaf of `params` is a trained table in host memory: one its layers read by its rows
    (`looked_up`), lying on the host."""
    return tuple(on_host(leaf) and looked_up(path, leaf.ndim)
                 for path, leaf in jax.tree_util.tree_flatten_with_path(params)[0])


def positions(tree, params) -> list[int | None]:
    """The parameter each leaf of `tree` (an optimizer's state, or a tree laid out as `params`) belongs to,
    by its place among `params`' leaves: each subtree laid out as `params` holds one leaf of a parameter at
    each of its places a mask leaves holding one; None for any other leaf (a step count)."""
    laid = laid_as(params)
    found: list[int | None] = []
    for node in jax.tree.leaves(tree, is_leaf=laid):
        if laid(node):
            found += [place for place, leaf in enumerate(jax.tree.leaves(node, is_leaf=placeholder))
                      if not placeholder(leaf)]
        else:
            found.append(None)
    return found


def logical(update: Update, tables: HeldRows) -> Update:
    """Run the solver at the shapes it initialized. Padding must not change a reduction's
    denominator, a factorization threshold or the axes selected by a factored optimizer.
    The host-side commit puts the zeros back where the sharded state stores them."""
    params = tables.under(("params",))
    moments = tables.under(("opt_state",))

    def apply(gradient, state, weights, extras):
        updates, after = update(params.trimmed(gradient), moments.trimmed(state),
                                params.trimmed(weights), extras)
        return params.padded(updates), moments.padded(after)

    return apply


def split(update: Update, gradient, state, params, extras: tuple, *, widening: bool) -> tuple:
    """`update` of `gradient` from `state` over `params`, its tables in host memory (`hosted`) updated on the
    host apart from the leaves on the device, and its updates and new state those of the two calls merged:
    each subtree laid out as `params` takes each call's own leaves, any other node the device's call's. An
    optimizer that clips by Dew's clip first (`widening`, `dew.optim.widens`) clips both by the norm of the
    whole gradient widened as that clip reads it, held for them (`held`)."""
    kept = hosted(params)
    apart = tuple(not keep for keep in kept)
    norm = global_norm(jax.tree.map(lying(_widened), gradient, params)) if widening else None

    def called(trees: tuple, extras: tuple, norm: jax.Array | None) -> tuple:
        # `update` of the leaves `trees` (gradient, state, parameters) view, clipped by `norm` where held.
        gradient, state, params = trees
        with contextlib.nullcontext() if norm is None else held(norm):
            return update(gradient, state, params, extras)

    def views(at: Sequence[bool]) -> tuple:
        return tuple(_viewed(tree, params, at) for tree in (gradient, state, params))

    device = called(views(apart), extras, norm)
    host = lying(called)(views(kept), extras, norm)
    return tuple(_merged(on_device, on_host_, params, kept)
                 for on_device, on_host_ in zip(device, host, strict=True))


def placeholder(node) -> bool:
    """A leaf an optimizer's state holds of no parameter of its own: one a mask leaves out (optax's
    `MaskedNode`), or the absent scale of an unquantized moment (None)."""
    return node is None or isinstance(node, optax.MaskedNode)


def laid_as(params) -> Callable[..., bool]:
    """Whether a node of an optimizer's state lays its leaves out as `params`' tree, a placeholder
    (`placeholder`) one of its leaves."""
    layout = jax.tree.structure(params)
    return lambda node: jax.tree.structure(node, is_leaf=placeholder) == layout


def _viewed(tree, params, kept: Sequence[bool]):
    """`tree` with each subtree laid out as `params` holding its leaves at `kept` alone, the others left out
    as optax's masks leave them (`optax.MaskedNode`)."""
    laid, layout = laid_as(params), jax.tree.structure(params)

    def view(node):
        if not laid(node):
            return node
        leaves = jax.tree.leaves(node, is_leaf=placeholder)
        return layout.unflatten([leaf if keep else optax.MaskedNode()
                                 for leaf, keep in zip(leaves, kept, strict=True)])

    return jax.tree.map(view, tree, is_leaf=laid)


def _merged(on_device, on_host_, params, kept: Sequence[bool]):
    """The device call's tree (`on_device`) with the host call's leaves at `kept` in each subtree laid out as
    `params`."""
    laid, layout = laid_as(params), jax.tree.structure(params)

    def merge(device_node, host_node):
        if not laid(device_node):
            return device_node
        pairs = zip(jax.tree.leaves(device_node, is_leaf=placeholder),
                    jax.tree.leaves(host_node, is_leaf=placeholder), kept, strict=True)
        return layout.unflatten([host_leaf if keep else device_leaf
                                 for device_leaf, host_leaf, keep in pairs])

    return jax.tree.map(merge, on_device, on_host_, is_leaf=laid)
