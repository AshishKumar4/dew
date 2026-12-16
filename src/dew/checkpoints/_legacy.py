"""Leaves an earlier Dew wrote under other names than the run's template gives them: a loop memory's tables
(`dew.nn.pass_rules.legacy_tables`), named while its update took the writing pass's row. A restore asks the
step for each such leaf under the name the step holds it by (`legacy_renames`, `rekeyed`) and hands it back
under the template's, every tree that mirrors the parameters (an optimizer's moments) alike (row 17119)."""

from __future__ import annotations

import collections
from collections.abc import Mapping

import jax
import orbax.checkpoint as ocp
from flax.core import FrozenDict

from dew.checkpoints._packed import _names

Renames = Mapping[tuple[str, ...], Mapping[str, str]]
"""Each mapping of a tree by its path's names (`_packed._names`), with its keys a step holds otherwise: each
by the name the step holds it under."""


def legacy_renames(template, stored) -> dict[tuple[str, ...], dict[str, str]]:
    """The keys of `template` (a restore's tree) the step holding `stored` (Orbax's metadata of it) holds
    under an earlier Dew's names (`pass_rules.legacy_tables`), each mapping's by its path."""
    from dew.nn.pass_rules import legacy_tables

    def keys(tree) -> dict[tuple[str, ...], set[str]]:
        held = collections.defaultdict(set)
        for names in ocp.tree.to_flat_dict(tree):
            held[tuple(names[:-1])].add(names[-1])
        return held

    held = keys(stored)
    return {path: renamed for path, names in keys(template).items()
            if (renamed := legacy_tables(names, held.get(path, set())))}


def holds_legacy(tree) -> bool:
    """Whether `tree` (a step's tree, or Orbax's metadata of it) holds a leaf under an earlier Dew's name
    (`pass_rules.legacy_named`): the one cheap check before a reader derives its renames."""
    from dew.nn.pass_rules import legacy_named

    return any(legacy_named(str(names[-1])) for names in ocp.tree.to_flat_dict(tree))


def rekeyed(tree, renames: Renames, path: tuple[str, ...] = ()):
    """`tree` with each mapping at a path `renames` names keyed as it says there, every other node and leaf
    as it is."""
    if not renames:
        return tree
    if isinstance(tree, Mapping):
        names = renames.get(path, {})
        held = {names.get(key, key): rekeyed(value, renames, (*path, str(key)))
                for key, value in tree.items()}
        return FrozenDict(held) if isinstance(tree, FrozenDict) else held
    children, structure = jax.tree_util.tree_flatten_with_path(tree, is_leaf=lambda node: node is not tree)
    if jax.tree_util.treedef_is_leaf(structure):
        return tree
    return jax.tree_util.tree_unflatten(structure, [rekeyed(child, renames, (*path, *_names(key)))
                                                    for key, child in children])


def rekeyed_fields(fields: dict, renames: Renames) -> dict:
    """`fields` (a restore's tree, by state field) with each field `renames` names a mapping of rekeyed as it
    says (`rekeyed`), every other as it is."""
    renamed = {path[0] for path in renames}
    return {name: rekeyed(tree, renames, (name,)) if name in renamed else tree
            for name, tree in fields.items()}


def named_as(tree, template):
    """`tree`, read as a step holds it, under the names `template` (the run's model's tree, its shapes)
    gives each leaf an earlier Dew wrote under another (`legacy_renames`), every other as it is, and without
    those no table of the model reads (a shortcut's jump rows), which a resume's template asks none of: a
    saved model's read named as a resume names it (row 17204)."""
    return _unread_dropped(rekeyed(tree, inverse(legacy_renames(template, tree))))


def _unread_dropped(tree):
    """`tree` without each mapping's entries still under an earlier Dew's names (`named_as`)."""
    from dew.nn.pass_rules import legacy_named

    if not isinstance(tree, Mapping):
        return tree
    held = {key: _unread_dropped(value) for key, value in tree.items()
            if not (isinstance(key, str) and legacy_named(key))}
    return FrozenDict(held) if isinstance(tree, FrozenDict) else held


def inverse(renames: Renames) -> dict[tuple[str, ...], dict[str, str]]:
    """`renames` the other way: each stored name back to the template's."""
    return {path: {held: own for own, held in names.items()} for path, names in renames.items()}
