"""What a staged decode call (`dew.nn.kv_cache.staged`, a speculative block's one verify) keeps of its tokens,
and the cache it leaves once each row has chosen how many of them it keeps (`committed`).

A leaf the call overwrites is kept after every token it feeds, a leading axis of them (`kv_cache.kept`); a
convolution's ring is left as the call found it beside the tokens' own entries, of which a row's kept ones are
then written (`dew.nn.history_ring.settled_ring`); or, where one launch steps the call's tokens whole, as the
record of what each steps (`FoldsSteps`, `dew.nn.linear.FusedSteps`; row 19341), kept in place of its leaves
after each token (`kept_steps`): a row that keeps a part of its tokens has the leaves folded from those before
the call (`folded_leaves`)."""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Protocol

import jax
import jax.numpy as jnp
from flax import linen as nn

from dew.nn.history_ring import RING_DOCUMENTS, settled_ring
from dew.nn.kv_cache import CURSOR, RING, ROW_CURSORS, STAGED, Opening, kept, leaf_name, row_axis

STEPS = "staged_steps"
"""The `STAGED` entry of a module that keeps its tokens' steps (`Folding`) in place of its leaves after
each token."""


class FoldsSteps(Protocol):
    """A staged call's record of what each token it fed steps (`fed`, each row's count of them), in place of
    some leaves after each token: those a row keeps after its first accepted tokens are folded from the
    leaves before the call, in the order the call wrote them (`kept_steps`;
    `dew.nn.linear.FusedSteps`: one launch, its state written once and no output)."""

    @property
    def fed(self) -> jax.Array: ...

    def folded(self, leaves: tuple[jax.Array, ...], kept: jax.Array) -> tuple[jax.Array, ...]: ...


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class Folding:
    """A module's kept steps (`STEPS`, `kept_steps`): `steps`, folding the leaves `names` in
    their order."""

    steps: FoldsSteps
    names: tuple[str, ...] = dataclasses.field(metadata={"static": True})


def folded_leaves(before: Mapping[str, object], after: Mapping[str, object], steps: Mapping[str, object],
                  kept_tokens: jax.Array, whole: jax.Array | None
                  ) -> dict[tuple, tuple[jax.Array, jax.Array]]:
    """Each leaf a module's kept steps (`STEPS`, `Folding`) fold, by its path in `before`: its value
    after each row's first `kept_tokens` `[rows]`, folded from `before`'s for the rows that keep a part of
    the tokens they fed (none of them, or all, or a row `whole` names, idle in it), beside whether each row
    kept all it fed (`FoldsSteps.fed`), whose value is `after`'s, which `committed` selects. The
    fold launches only where some row keeps a part (a block whose rows accept all their tokens or none runs
    none), a scanned run's a layer at a time."""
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


def kept_steps(steps: FoldsSteps, finals: Mapping[str, tuple[nn.Variable | Opening, object]]) -> None:
    """Write each of a staged call's `finals` (by its leaf's name: its variable and its value after the call's
    last token alone) and keep `steps`, which fold them, in the `STAGED` collection of the module holding
    them (`STEPS`): what a commit folds of each row's accepted tokens from the leaves before the call
    (`committed`), the leaves declared once, here. A call that opened the cache keeps none, as it writes none
    (`Opening`)."""
    for name, (held, value) in finals.items():
        kept(held, value, name, folded=True)
    held = next(held for held, _ in finals.values())
    if isinstance(held, Opening):
        return
    if not held.scope.is_mutable_collection(STAGED):
        raise ValueError(f"a staged call keeps its tokens' steps in the {STAGED!r} collection, which this "
                         f"call holds immutable: apply it with {STAGED!r} mutable")
    held.scope.put_variable(STAGED, STEPS, Folding(steps, tuple(finals)))


def committed(before: Mapping[str, object], after: Mapping[str, object], steps: Mapping[str, object],
              kept_tokens: jax.Array, whole: jax.Array | None = None) -> dict:
    """The cache a staged call (`staged`) leaves where each row keeps the first `kept_tokens` `[rows]` of
    the tokens it fed, from the cache `before` the call, the one `after` it and the states the call kept
    after every token (`steps`, its `STAGED` collection): each cursor (`ROW_CURSORS`) moved on by the kept
    tokens of those the call moved it by (a cursor the call left, a drafter's, as it was); each leaf
    `steps` holds its value after the row's last kept token, `before`'s where the row keeps none; a ring
    (`RING`) `after`'s with the row's kept tokens' entries written; every other leaf `after`'s: the call wrote
    it at its tokens' places behind the cursor or keyed by them, or not at all, as `kept` holds a staged
    call's writes to (a leaf it overwrites keeps a value after each token in `steps`), so a slot past the
    cursor is read by no call and written again as the row refills it. A row `whole` names (`[rows]`, one
    whose call rebuilt its caches) keeps `after`'s every leaf. A module that kept its tokens' steps (`STEPS`,
    `FoldsSteps`) has the leaves they name folded from `before`'s, a scanned run's layer by layer."""
    stepped, entered, left_at = (dict(jax.tree_util.tree_flatten_with_path(tree)[0])
                                 for tree in (steps, before, after))
    folded = folded_leaves(before, after, steps, kept_tokens, whole)

    def keep(path: tuple[jax.tree_util.KeyEntry, ...], held, wrote):
        axis = row_axis(path)
        rows = (1,) * axis + (-1,) + (1,) * (jnp.ndim(held) - axis - 1)
        each = stepped.get(path)
        if leaf_name(path) in ROW_CURSORS:
            left = held + jnp.minimum(kept_tokens.reshape(rows).astype(held.dtype), wrote - held)
        elif path in folded:
            # A row keeping none of its tokens holds what it held, one keeping all it fed what the call
            # left, the rest their fold (`folded_leaves`).
            part, full = folded[path]
            left = jnp.where((kept_tokens == 0).reshape(rows), held,
                             jnp.where(full.reshape(rows), wrote, part.astype(held.dtype)))
        elif each is not None and leaf_name(path) == RING:
            # Its row's kept tokens, none of a row whose cursor the call left or whose caches it rebuilt,
            # written to the ring the call handed on, so the one before it is read no more.
            cursor = (*path[:-1], jax.tree_util.DictKey(CURSOR))
            first, last = (leaves[cursor][0] if axis else leaves[cursor] for leaves in (entered, left_at))
            taken = jnp.minimum(kept_tokens, last - first)
            documents = stepped.get((*path[:-1], jax.tree_util.DictKey(RING_DOCUMENTS)))
            return settled_ring(wrote, each, first, taken if whole is None else jnp.where(whole, 0, taken),
                                documents[0] if axis and documents is not None else documents)
        elif each is not None:
            index = jnp.clip(kept_tokens - 1, 0, each.shape[axis] - 1)
            index = index.reshape((1,) * (axis + 1) + rows[axis:])
            last = jnp.squeeze(jnp.take_along_axis(each, index, axis=axis), axis)
            left = jnp.where((kept_tokens > 0).reshape(rows), last.astype(held.dtype), held)
        else:
            return wrote
        return left if whole is None else jnp.where(whole.reshape(rows), wrote, left)

    return jax.tree_util.tree_map_with_path(keep, before, after)
