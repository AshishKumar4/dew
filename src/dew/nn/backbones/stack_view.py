"""A stack's view of its layers (`StackView`): which stored layers each scanned run, each periodic run's
position and each pipeline stage runs, the keys a store holds them under, and how a stage-local state stacks
them; with the placement of a pipeline's stage axis its runs share (`_on_stage_axis`, `_whole`)."""

from __future__ import annotations

import dataclasses
import functools
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import PartitionSpec as P

from dew.batch import FROZEN, merge
from dew.mesh import STAGE_AXIS

from ..sharding import constrained, with_stacked_axes, with_unstacked_axes
from .layer_names import LAYER_ROWS, LAYERS, group_name, mapped_leaves, rowed, stacked_rows
from .layer_plan import scan_plan

type RowStack[Leaf] = Callable[[list[Leaf], tuple[int, ...]], Leaf]
"""How a run's rows become one leaf (`StackView.stage_form`): the rows, stage-major, and the leading
dimensions they fill; arrays, their shapes or their shardings."""

type RowCut[Leaf] = Callable[[tuple, Leaf, tuple[int, ...]], Sequence[Leaf]]
"""How a stacked leaf at a path becomes its rows (`StackView.layer_form`), `RowStack`'s inverse."""

type Holding = Literal["bank", "rows"]
"""How a collection holds a run of a one-stage state: stacked under `stages` (a bank), or on its stored
layers, which the scan reads a row an iteration where they lie (`LAYER_ROWS`)."""


@dataclasses.dataclass(frozen=True)
class RunRows:
    """Who holds one scanned run of a one-stage state (`StackView.run_rows`): each collection's holdings
    of it, the layers each of its slots holds (its period's positions, one for a run of single layers),
    where its norms lie inside it (`dew.nn.in_backward.NORMS`: under its period's first position), and the
    leaves `FROZEN` holds of it, read-only (their paths inside the run, a periodic run's under its
    position's key): the rows `thaw` joins into `LAYER_ROWS["params"]` where `params` holds none itself."""

    held: Mapping[str, frozenset[Holding]]
    period: int
    norms: tuple[str, ...]
    frozen: frozenset[tuple[str, ...]]


def _one_stage(leaf: jax.Array) -> jax.Array:
    """A one-stage state's leaf without its stage axis, a reshape (`StackView.staged_shape`)."""
    return leaf.reshape(leaf.shape[1:])


def _refuse_unlike(collection: str, trees: Sequence, names: Sequence[str]) -> None:
    """Refuse layers one bank or the pipeline stages' like positions read
    whose `collection` differs in structure, as layers a checkpoint quantizes
    differently do: a bank is one array per leaf, and every stage runs stage
    0's body. Layers held apart run as scanned runs of their own instead
    (`layer_names.layer_structures`)."""
    structures = [jax.tree.structure(tree) for tree in trees]
    unlike = [name for name, structure in zip(names, structures, strict=True) if structure != structures[0]]
    if unlike:
        raise ValueError(f"collection {collection!r} differs between {names[0]} and {', '.join(unlike)}, "
                         "which one bank or pipeline stage reads as like layers; hold these layers "
                         "unbanked, on one stage")


@dataclasses.dataclass(frozen=True)
class _Stacked:
    """A group of stored layers a `StackView` stacks into one leaf: its `keys` below `stages` (a run's inside
    name, and a periodic run's position after it), its stored `layers` in their rows' order, and the leading
    dimensions they fill in a stage-local state (`staged`, `StackView.staged_shape`, a periodic position's
    `[stages, repeats]`) and in a scan's form (`stacked`, `StackView.stacked_shape`, a position's
    `[repeats]`)."""

    keys: tuple[str, ...]
    layers: list[str]
    staged: tuple[int, ...]
    stacked: tuple[int, ...]

    def take(self, collection: str, tree: dict) -> list | None:
        """Take all stored rows of a run together. A sparse collection may omit whole runs."""
        rows = [tree.pop(layer) for layer in self.layers if layer in tree]
        if not rows:
            return None
        if len(rows) != len(self.layers):
            raise ValueError(f"collection {collection!r} holds some of the layers {sorted(self.layers)} "
                             "and not the others; a run reads every one of its layers or none")
        _refuse_unlike(collection, rows, self.layers)
        return rows


def _placed(tree: dict, keys: tuple[str, ...], value) -> None:
    """`value` placed in `tree` under the nested `keys`."""
    *above, last = keys
    for key in above:
        tree = tree.setdefault(key, {})
    tree[last] = value


def _popped(tree: dict, keys: tuple[str, ...]):
    """The value under the nested `keys` taken out of `tree`, an emptied run's entry with it."""
    name, *below = keys
    if not below:
        return tree.pop(name)
    run = dict(tree[name])
    value = _popped(run, tuple(below))
    if run:
        tree[name] = run
    else:
        del tree[name]
    return value


def _holds_keys(tree: Mapping, keys: tuple[str, ...]) -> bool:
    """Whether `tree` holds an entry under the nested `keys`."""
    node: object = tree
    for key in keys:
        if not isinstance(node, Mapping) or key not in node:
            return False
        node = node[key]
    return True


def _written_at(tree: Mapping, keys: tuple[str, ...], rows: tuple[int, ...], held: Mapping,
                value: Mapping) -> dict:
    """`tree` with the subtree `held` at `keys` written from `value`'s leaves at its own paths
    (`layer_names.mapped_leaves`): replaced where `rows` is empty, else each leaf's row at `rows` written in
    place, cast to the run's dtype."""
    given = dict(mapped_leaves(value))
    structure = jax.tree.structure(held, is_leaf=lambda node: not isinstance(node, Mapping))
    own = jax.tree.unflatten(structure, [given[keys] for keys, _ in mapped_leaves(held)])

    def row_written(stacked, leaf):
        leaf = leaf.astype(stacked.dtype)[(None,) * len(rows)]
        return jax.lax.dynamic_update_slice(stacked, leaf, (*rows, *(0,) * (leaf.ndim - len(rows))))

    def written(node: Mapping, depth: int) -> dict:
        if depth < len(keys) - 1:
            return {**node, keys[depth]: written(node[keys[depth]], depth + 1)}
        return {**node, keys[-1]: jax.tree.map(row_written, held, own) if rows else own}
    return written(tree, 0)


@dataclasses.dataclass(frozen=True)
class StackView:
    """Map per-layer checkpoint trees to and from the leading axes used by scans and pipelines.
    `_groups` gives the same layer order to loading, training and gradient recovery. Collections
    already stored in that form stay there, including a cache as it grows. Variables outside the
    span pass through unchanged. For a periodic run, each position owns one bank over the repeats."""
    groups: tuple[tuple[int, int], ...]
    stages: int = 1
    microbatches: int = 1
    broadcast: tuple[str, ...] = ()
    banked: tuple[str, ...] = ()
    batch_axis: int = 0
    prefixes: tuple[str, ...] = (LAYERS,)
    offset: int = 0
    """The first stored layer a pipeline's stages run (`StageSplit.prefix`); the layers before it
    and after its stages stay as they are stored."""
    staged: tuple[str, ...] = ()
    periods: tuple[int | None, ...] = ()
    """Each run's period, None for a flat scan. A residual-read sub-block has its own reads and carry
    even at period one (`SpanReads`, `_run_module`). Each position gets its own bank, e.g.
    `layers_3_10/layers_0` holds layers 3, 5, 7 and 9 at period two."""

    @classmethod
    def planned(cls, keys, spans, *, limit=None, periodic=False, base: int = 0):
        """Keep loop, block and exit boundaries, even when equal specs straddle a boundary."""
        runs = [run for start, end in spans
                for run in scan_plan(keys, start, end, limit=limit, periodic=periodic)]
        return cls(tuple((base + start, count) for (start, count), _ in runs),
                   periods=tuple(period if period > 1 else None for _, period in runs))

    @classmethod
    def plain(cls, first: int, end: int):
        return cls(tuple((index, 1) for index in range(first, end)))

    @property
    def repeats(self) -> bool:
        return any(count > 1 for _, count in self.groups)

    @functools.cached_property
    def per_stage(self) -> int:
        return sum(count for _, count in self.groups)

    def stacked_shape(self, count: int) -> tuple[int, ...]:
        """The leading dimensions a run of `count` layers stacks into: the stages, then the run's
        own layers, each where there is more than one."""
        return tuple(size for size in (self.stages, count) if size > 1)

    def staged_shape(self, count: int) -> tuple[int, ...]:
        """The leading dimensions a run of `count` layers takes in a stage-local state (`stage_form`): the
        stages, one on one stage, then the run's own layers where there is more than one. A state reads
        as stacked by stage whatever its count (`stage_count`), and the scan on one stage reads its run
        through the one stage's index, which costs no copy."""
        return (self.stages, *((count,) if count > 1 else ()))

    def _inside_name(self, first: int, count: int, prefix: str = LAYERS) -> str | None:
        """A run's name inside, None for a layer the view leaves as it is."""
        if count > 1:
            return group_name(first, count, prefix)
        return f'{prefix}{first}' if self.stages > 1 else None

    @functools.cached_property
    def _groups(self) -> tuple[_Stacked, ...]:
        """Enumerate the physical runs once. A period contributes one stacked row per position,
        with that position's layers in repeat order. A pipeline orders its rows stage first."""
        groups = []
        periods = self.periods or (None,) * len(self.groups)
        for (first, count), period in zip(self.groups, periods, strict=True):
            for prefix in self.prefixes:
                name = self._inside_name(first, count, prefix)
                if name is None:
                    continue
                stride = period or 1
                repeats = count // stride
                for position in range(stride):
                    keys = (name,) if period is None else (name, f"{prefix}{position}")
                    layers = [f"{prefix}{self.offset + stage * self.per_stage + index}"
                              for stage in range(self.stages)
                              for index in range(first + position, first + count, stride)]
                    groups.append(_Stacked(keys, layers, self.staged_shape(repeats),
                                           self.stacked_shape(repeats)))
        return tuple(groups)

    @functools.cached_property
    def _by_layer(self) -> dict[str, tuple[_Stacked, int]]:
        """Stored names index the same row order used by the scan and checkpoint writer."""
        return {name: (group, row) for group in self._groups for row, name in enumerate(group.layers)}

    @functools.cached_property
    def _by_keys(self) -> dict[tuple[str, ...], _Stacked]:
        return {group.keys: group for group in self._groups}

    @functools.cached_property
    def _names(self) -> frozenset[str]:
        return frozenset(keys[0] for keys in self._by_keys)

    def holds(self, tree: Mapping) -> bool:
        return (any(name in tree.get('stages', {}) for name in self._names)
                or any(layer in tree for layer in self._by_layer))

    def splits(self, tree: Mapping) -> bool:
        """Whether `tree`, one collection, holds a bank's rows unlike one another, some of its layers and not
        the others or some leaves of one alone, which no bank stacks (`_refuse_unlike`). A collection can omit
        a whole bank."""
        return any(len({jax.tree.structure(tree.get(layer)) for layer in group.layers}) > 1
                   for group in self._groups)

    def mirrored(self, collections: Mapping[str, Mapping]) -> StackView | None:
        """Leave runs with different selected leaves on their layers. Each position of a
        periodic run compares only its own rows. A pipeline cannot split a run across stages."""
        apart = {group.keys[0] for group in self._groups for tree in collections.values()
                 if len({jax.tree.structure(tree.get(name)) for name in group.layers}) > 1}
        if not apart:
            return self
        if self.stages > 1:
            return None
        groups, periods = [], []
        periods_in = self.periods or (None,) * len(self.groups)
        for (start, count), period in zip(self.groups, periods_in, strict=True):
            if any(self._inside_name(start, count, prefix) in apart for prefix in self.prefixes):
                groups.extend((index, 1) for index in range(start, start + count))
                periods.extend([None] * count)
            else:
                groups.append((start, count))
                periods.append(period)
        view = dataclasses.replace(self, groups=tuple(groups), periods=tuple(periods))
        return view if view.repeats else None

    def run_layers(self, name: str) -> tuple[list[str], int] | None:
        group = self._by_keys.get((name,))
        return None if group is None else (group.layers, len(group.layers) // self.stages)

    def staged_layers(self, keys: Sequence[str]) -> tuple[list[str], int, int] | None:
        """Below stages, one key identifies a run, two a periodic run's position."""
        group = self._by_keys.get(tuple(keys[:1])) or self._by_keys.get(tuple(keys[:2]))
        return None if group is None else (group.layers, len(group.staged), len(group.keys))

    def formed(self, tree: Mapping) -> bool:
        return any(name in tree for name in self._names) and self._by_layer.keys().isdisjoint(tree)

    def staged_keys(self, layer: str) -> tuple[str, ...] | None:
        row = self._by_layer.get(layer)
        return None if row is None else row[0].keys

    def run_rows(self, collections: Mapping[str, Mapping]) -> dict[str, RunRows]:
        """Each run of this view on one stage, by its name inside, in the scan's order, as `collections` hold
        it (`RunRows`), each the tree at this view's stack within its collection (`params` beside `FROZEN`,
        before `thaw`)."""
        named: dict[str, list[_Stacked]] = {}
        for group in self._groups:
            named.setdefault(group.keys[0], []).append(group)
        found = {}
        for name, groups in named.items():
            positions = [group.keys[1:] for group in groups]
            held: dict[str, frozenset[Holding]] = {}
            for collection, tree in collections.items():
                ways: tuple[tuple[Holding, bool], ...] = (
                    ("bank", name in tree.get('stages', {})),
                    ("rows", any(layer in tree for group in groups for layer in group.layers)))
                held[collection] = frozenset(holding for holding, holds in ways if holds)
            frozen = collections.get(FROZEN, {})
            leaves = ({path for path, _ in mapped_leaves(frozen['stages'][name])}
                      if name in frozen.get('stages', {}) else set())
            for group, position in zip(groups, positions, strict=True):
                if group.layers[0] in frozen:
                    leaves |= {(*position, *path) for path, _ in mapped_leaves(frozen[group.layers[0]])}
            found[name] = RunRows({collection: holds for collection, holds in held.items() if holds},
                                  len(groups), positions[0], frozenset(leaves))
        return found

    def bank_names(self) -> list[str]:
        """Return every run's stored name, in order. A banked store uses these names as keys."""
        return [self._inside_name(first, count) or f'layers_{first}'
                for first, count in self.groups]

    def stack(self, variables: Mapping[str, Mapping]) -> dict:
        inside = {}
        # A box keeps its parameter's axes, the stacked layer axis named none (`stack_layers`): a draw's
        # boxes are the draw's, which a run's second trace (`nn.map_variables` at init) does not redraw.
        for collection, tree in variables.items():
            tree = dict(tree)
            if collection in self.banked:
                inside[collection] = tree
                continue
            if self.stages == 1 and collection in self.staged:
                # A stage-local state on one stage holds each run as the scan reads it, under the one
                # stage's index (`staged_shape`), its run's name beside the layers outside it: read in
                # place, the index a reshape. A loop's part reads its own runs (`run_loop`); the other
                # parts' stay as they are held, which `unstack` leaves them.
                own = self._names
                held = tree.get('stages', {})
                runs = {name: with_unstacked_axes(jax.tree.map(_one_stage, run), 1)
                        for name, run in held.items() if name in own}
                kept = {name: run for name, run in held.items() if name not in own}
                # The layers it keeps on their stored layers beside its runs (a frozen base the objective
                # joins into its parameters, and packed frozen weights in `QUANTIZATION` such as
                # `FROZEN_FP8`) are read a row an iteration where they lie (`_rows_read`).
                tree.pop('stages', None)
                rows = self._stacked_runs(collection, tree, None)
                inside[collection] = {**tree, **runs, **({'stages': kept} if kept else {})}
                for name, run in rows.items():
                    inside.setdefault(LAYER_ROWS, {}).setdefault(name, {})[collection] = run
                continue
            if self.stages == 1:
                for name, run in self._stacked_runs(collection, tree, stacked_rows).items():
                    # A bank already stored under the run's name holds the
                    # leaves its rows lack (`banked_collections`); the rows
                    # stack into it.
                    tree[name] = merge(tree[name], run) if name in tree else run
                inside[collection] = tree
                continue
            if collection not in self.staged:
                tree = self.stage_form(collection, tree, lambda rows, shape: _on_stage_axis(
                    jnp.asarray(stacked_rows(rows, shape))))
            elif 'stages' in tree:
                # A stage-local state's runs as its stages map them, each on its stage's devices.
                tree['stages'] = jax.tree.map(_on_stage_axis, tree['stages'])
            # The layers a pipeline runs outside its stages (`StageSplit`) run beside it, so their
            # entries, a prefix's sown statistics among them, stay out of the stages' scan; the
            # entries the stages write merge back beside them.
            stored = re.compile(f"({'|'.join(map(re.escape, self.prefixes))})\\d+")
            inside[collection] = {name: value for name, value in tree.items() if not stored.fullmatch(name)}
        return inside

    def unstack(self, variables: Mapping[str, Mapping]) -> dict:
        outside = {}
        runs = self._names
        for collection, tree in variables.items():
            if self.stages == 1 and collection in self.staged:
                held = {name: with_stacked_axes(jax.tree.map(lambda leaf: leaf[None], value), 1)
                        for name, value in tree.items() if name in runs}
                outside[collection] = {name: value for name, value in tree.items() if name not in runs}
                # Another part's runs (`stack`), as they are held.
                held = {**outside[collection].pop('stages', {}), **held}
                if held:
                    outside[collection]['stages'] = held
                continue
            if collection == LAYER_ROWS:
                continue
            if collection in self.banked or collection in self.staged:
                outside[collection] = dict(tree)
                continue
            broadcast = collection in self.broadcast

            def rows(path, leaf, shape, broadcast=broadcast):
                count = math.prod(shape) // self.stages
                return [self._leaf(stage, offset if count > 1 else None, broadcast, path, leaf)
                        for stage in range(self.stages) for offset in range(count)]
            outside[collection] = self.layer_form(tree, rows)
        return outside

    def stage_form[Leaf](self, collection: str, tree: Mapping, stack: RowStack[Leaf]) -> dict:
        """Stack a collection below `stages` in stage-major order. `stack` can operate on arrays,
        abstract shapes or shardings. `layer_form` uses the same groups in reverse."""
        tree = dict(tree)
        runs = self._stacked_runs(collection, tree, stack, staged=True)
        if runs:
            tree['stages'] = {**tree.get('stages', {}), **runs}
        return tree

    def layer_form[Leaf](self, tree: Mapping, cut: RowCut[Leaf]) -> dict:
        """`tree` with each run back on its stored layers, `cut(path, leaf, shape)` giving a stacked
        leaf's rows in `stage_form`'s order: under `stages` in a pipeline's form, under the run's
        bank name on one stage. What a run leaves beside its layers stays."""
        tree = dict(tree)
        staged = self.stages > 1 or 'stages' in tree
        held = dict(tree.pop('stages', {})) if staged else tree
        for group in self._groups:
            name, *below = group.keys
            if name not in held or not all(key in held[name] for key in below):
                continue
            shape = group.staged if staged else group.stacked

            def rows_of(path, leaf, shape=shape, layers=group.layers):
                rows = tuple(cut(path, leaf, shape))
                if len(rows) != len(layers):
                    raise ValueError(f"{jax.tree_util.keystr(path)} of shape {np.shape(leaf)} under a run "
                                     f"stacked {shape} cuts into {len(rows)} rows, not its {len(layers)} "
                                     "layers'")
                return rows
            # Each layer's tree rebuilt from its rows of every leaf, the run's own structure kept: a
            # tuple the run's tree holds (an optimizer's state) is a node, not a leaf's rows.
            leaves, structure = jax.tree_util.tree_flatten_with_path(_popped(held, group.keys))
            rows = [rows_of(path, leaf) for path, leaf in leaves]
            for index, layer in enumerate(group.layers):
                tree[layer] = with_unstacked_axes(structure.unflatten([cuts[index] for cuts in rows]),
                                                  len(shape))
        return tree if held is tree or not held else {**tree, 'stages': held}

    def _stacked_runs[Leaf](self, collection: str, tree: dict, stack: RowStack[Leaf] | None, *,
                            staged: bool = False) -> dict:
        """Stack the same rows for a scan, a stage-local store or a frozen bank."""
        runs: dict = {}
        for group in self._groups:
            rows = group.take(collection, tree)
            if rows is None:
                continue
            if stack is None:
                _placed(runs, group.keys, rowed(rows))
                continue
            shape = group.staged if staged else group.stacked
            stacked = jax.tree.map(lambda *leaves, shape=shape: stack(list(leaves), shape), *rows)
            _placed(runs, group.keys, with_stacked_axes(stacked, len(shape)))
        return runs

    def stored_layer(self, tree: Mapping, layer: int, part: str, prefix: str = LAYERS):
        """Restore a stored layer from its stage and offset, preserving any unstacked leaves."""
        def read(leaf, rows):
            for row in rows:
                leaf = jax.lax.index_in_dim(leaf, row, keepdims=False)
            return leaf

        parts = self._parts(tree, f'{prefix}{layer}', part)
        return functools.reduce(merge, (jax.tree.map(functools.partial(read, rows=rows), held)
                                        for _, rows, held in parts))

    def with_stored_layer(self, tree: Mapping, layer: int, part: str, value, prefix: str = LAYERS) -> dict:
        """`tree` with stored layer `layer`'s subtree `part` replaced by `value`, each leaf written where
        `stored_layer` read it: on the layer's own entry, or at its row of a run in place, cast to the run's
        dtypes, its other rows as stored."""
        for keys, rows, held in self._parts(tree, f'{prefix}{layer}', part):
            tree = _written_at(tree, (*keys, part), rows, held, value)
        return dict(tree)

    def _parts(self, tree: Mapping, layer: str, part: str
               ) -> list[tuple[tuple[str, ...], tuple[int, ...], Mapping]]:
        """Each place `tree` holds some of stored layer `layer`'s `part`, its own entry's first: the keys down
        to the subtree that holds it, the row's indices there (`run_at`; none on its own entry), and `part`'s
        subtree there."""
        found = [(keys, rows, node[part]) for keys, rows, node in self.locations(tree, layer)
                 if part in node]
        if not found:
            raise ValueError(f"no stored layer holds {layer}'s {part}")
        return found

    def locations(self, tree: Mapping, layer: str, *others: StackView, banked: bool = False):
        """Unique paths holding a layer across a stored tree and any staged views."""
        if layer in tree:
            yield (layer,), (), tree[layer]
        seen = set()
        for view in (self, *others):
            held = view.run_at(tree, layer, top_only=banked and self is view)
            if held is not None and held not in seen:
                seen.add(held)
                keys, rows = held
                yield keys, rows, functools.reduce(lambda node, key: node[key], keys, tree)

    def run_of(self, layer: str) -> tuple[tuple[str, ...], int, tuple[str, ...]] | None:
        """Where the view's scan reads stored layer `layer` in a run (`_groups`): the run's keys below the
        stack, the layer's row of it and the run's layers in their rows' order; None for a layer it reads on
        its own (`run_at` where a tree holds the run)."""
        located = self._by_layer.get(layer)
        if located is None:
            return None
        group, row = located
        return group.keys, row, tuple(group.layers)

    def run_at(self, tree: Mapping, layer: str, *,
               top_only: bool = False) -> tuple[tuple[str, ...], tuple[int, ...]] | None:
        """The actual path and row indices of a banked layer. A pipeline's runs are local to
        the stage, so a matching name outside `stages` cannot be one of those runs."""
        located = self._by_layer.get(layer)
        if located is None:
            return None
        group, row = located
        if not top_only and _holds_keys(tree.get('stages', {}), group.keys):
            at = (row,) if len(group.staged) == 1 else divmod(row, group.staged[-1])
            return ('stages', *group.keys), at
        if self.stages == 1 and _holds_keys(tree, group.keys):
            return group.keys, (row,)
        return None

    def scan_form[Row](self, rows: Mapping[str, Row], stack: Callable[[list[Row]], Row]) -> dict:
        """`rows`, subtrees by stored layer name (`layers_5`), as the view's scan on one stage reads them
        (`stack`'s form): each group of layers it stacks into one (a run, a periodic run's position,
        `_groups`) stacked by `stack` from its layers' rows in their order under the keys it lies at
        inside, a group whose first layer has no row left out, and each layer no run stacks under its own
        name. What a decode cache's specs are laid out by, as the scan carries them
        (`decoder_cache.trunk_cache`)."""
        held = dict(rows)
        form: dict = {}
        for group in self._groups:
            if group.layers[0] in held:
                _placed(form, group.keys, stack([held.pop(layer) for layer in group.layers]))
        return {**held, **form}

    def _leaf(self, stage: int, offset: int | None, broadcast: bool, path, leaf):
        """One layer's leaf, at `path` below its run, out of a run's stacked one, taken with
        `index_in_dim`: an index array would be a gather, which over a host-resident bank needs
        host-memory indices a save or export does not hold.
        """
        if self.stages == 1:
            assert offset is not None, "a run of one is not stacked, so the view keeps it"
            return jax.lax.index_in_dim(leaf, offset, axis=0, keepdims=False)
        if broadcast:
            leaf = leaf[stage]
            return leaf if offset is None else leaf[offset]
        real = leaf[stage:stage + self.microbatches, stage]
        if offset is not None:
            real = real[:, offset]
        # A count a layer sows once a microbatch stays one per microbatch.
        if real.ndim == 1:
            return real
        output = path[:1] == (jax.tree_util.DictKey("__call__"),)
        return _whole(real, self.batch_axis if output else 0)


def _on_stage_axis(leaf):
    """`leaf`, its leading dimension placed on the stage axis of the mesh in context, the rest as the layout
    and the batch's placement propagate them: an Explicit stage axis by the leaf's type, resharded there, its
    other dimensions as its type places them; an Auto one by a constraint (`constrained`, which places Auto
    axes alone). Every map of the pipeline reads its operands on the stage axis (row 20953: under an
    Explicit stage axis its slots were placed on none, and the map refused them)."""
    if STAGE_AXIS in jax.sharding.get_abstract_mesh().explicit_axes:
        held = tuple(jax.typeof(leaf).sharding.spec)
        leaf = jax.sharding.reshard(leaf, P(STAGE_AXIS, *(*held, *(None,) * leaf.ndim)[1:leaf.ndim]))
    return constrained(leaf, P(STAGE_AXIS, *([P.UNCONSTRAINED] * (leaf.ndim - 1))))


def _off_stage_axis(leaf):
    """`leaf`, its leading dimension on the stage axis, whole on every stage: an Explicit axis's resharded,
    as JAX types no reshape across it nor pick by an index on it; an Auto one's propagation gathers it."""
    if STAGE_AXIS not in jax.sharding.get_abstract_mesh().explicit_axes:
        return leaf
    return jax.sharding.reshard(leaf, P(None, *tuple(jax.typeof(leaf).sharding.spec)[1:]))


def _whole(value, axis: int):
    """The batch `microbatched` cut, back in one piece and in its order."""
    moved = jnp.moveaxis(value, 0, axis + 1)
    shape = moved.shape
    return moved.reshape((*shape[:axis], shape[axis] * shape[axis + 1], *shape[axis + 2:]))
