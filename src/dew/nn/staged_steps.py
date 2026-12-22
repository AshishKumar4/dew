"""A staged call's kept steps and their fold (row 19341): a module's record of what each of a staged call's
tokens steps (`FoldsSteps`, `dew.nn.linear.FusedSteps`), kept in place of its leaves after each token
(`kv_cache.kept_steps`), and the leaves each row keeps after its accepted tokens, folded from those before
the call where it keeps a part of them (`folded_leaves`, `kv_cache.committed`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Protocol

import jax
import jax.numpy as jnp


class FoldsSteps(Protocol):
    """A staged call's record of what each token it fed steps (`fed`, each row's count of them), in place of
    some leaves after each token: those a row keeps after its first accepted tokens are folded from the
    leaves before the call, in the order the call wrote them (`kv_cache.kept_steps`;
    `dew.nn.linear.FusedSteps`: one launch, its state written once and no output)."""

    @property
    def fed(self) -> jax.Array: ...

    def folded(self, leaves: tuple[jax.Array, ...], kept: jax.Array) -> tuple[jax.Array, ...]: ...


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Folding:
    """A module's kept steps (`kv_cache.STEPS`, `kv_cache.kept_steps`): `steps`, folding the leaves `names` in
    their order."""

    steps: FoldsSteps
    names: tuple[str, ...] = dataclasses.field(metadata={"static": True})


def folded_leaves(before: Mapping[str, object], after: Mapping[str, object], steps: Mapping[str, object],
                  kept_tokens: jax.Array, whole: jax.Array | None
                  ) -> dict[tuple, tuple[jax.Array, jax.Array]]:
    """Each leaf a module's kept steps (`kv_cache.STEPS`, `Folding`) fold, by its path in `before`: its value
    after each row's first `kept_tokens` `[rows]`, folded from `before`'s for the rows that keep a part of
    the tokens they fed (none of them, or all, or a row `whole` names, idle in it), beside whether each row
    kept all it fed (`FoldsSteps.fed`), whose value is `after`'s, which `kv_cache.committed` selects. The
    fold launches only where some row keeps a part (a block whose rows accept all their tokens or none runs
    none), a scanned run's a layer at a time."""
    from dew.nn.kv_cache import row_axis

    befores, afters = (dict(jax.tree_util.tree_flatten_with_path(tree)[0]) for tree in (before, after))
    folded = {}
    for path, record in jax.tree_util.tree_flatten_with_path(
            steps, is_leaf=lambda node: isinstance(node, Folding))[0]:
        if not isinstance(record, Folding):
            continue
        paths = [(*path[:-1], jax.tree_util.DictKey(name)) for name in record.names]
        held, left = (tuple(leaves[place] for place in paths) for leaves in (befores, afters))
        axis = row_axis(paths[-1])
        # Every layer of a scanned run fed its rows alike.
        fed = record.steps.fed
        full = kept_tokens >= (fed if jnp.ndim(fed) < 2 else fed.reshape(-1, fed.shape[-1])[0])
        partial = (kept_tokens > 0) & ~full & (True if whole is None else ~whole)
        kept = jnp.where(partial, kept_tokens, 0)

        def fold(record=record, held=held, axis=axis, kept=kept):
            if axis:
                return jax.lax.map(lambda layer: layer[0].folded(layer[1], kept), (record.steps, held))
            return record.steps.folded(held, kept)

        parts = jax.lax.cond(jnp.any(partial), fold, lambda left=left: left)
        folded.update({place: (part, full) for place, part in zip(paths, parts, strict=True)})
    return folded
