"""Leaves an earlier Dew wrote otherwise than the run's template holds them: a loop memory's tables under
other names (`dew.nn.pass_rules.legacy_tables`, row 17119), a message clock's tables with a row a knot,
some no count of passes reaches (`dew.nn.cross_pass.legacy_clock_rows`, row 17181), and a loop bridge's
calibration among the parameters or a frozen split where the run holds it among its constants
(`dew.nn.pass_rules.legacy_collections`, row 19376). A read asks the step for
each such leaf as the step holds it (`migration`, `asked`) and hands it back as the template holds it
(`migrated`), every tree that mirrors the parameters alike (an optimizer's moments, an average, a frozen
collection): the one migration a resume, a frozen collection's read and a saved model's read share (rows
17203, 17204)."""

from __future__ import annotations

import collections
import functools
import types
from collections.abc import Callable, Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
import orbax.checkpoint as ocp
from flax.core import FrozenDict

from dew.batch import merge
from dew.checkpoints._bank_rows import bank_of, rows_of
from dew.checkpoints._packed import _names
from dew.nn.backbones.layer_names import group_layers

Path = tuple[str, ...]


class Rows(NamedTuple):
    """How a step holds a leaf's rows it holds more of than the template (`Migration.rows`)."""

    kept: tuple[int, ...]
    """The step's rows the template keeps, in its order."""
    stored: int
    """The step's count of them."""
    axis: int
    """The leaf's axis they sit on: past the axes a tree stacks the parameters' leaf over (a DiLoCo group's
    state, each group's along its first), the first of the parameters' own."""


class Migration(NamedTuple):
    """How a step an earlier Dew wrote holds a template's leaves (`migration`)."""

    renames: Mapping[Path, Mapping[str, str]]
    """Each mapping of the template by its path's names (`_packed._names`), with its keys the step holds
    otherwise: each by the name the step holds it under."""
    rows: Mapping[Path, Rows]
    """Each leaf of the template, by its path's names, stacked over rows the step holds more of (`Rows`)."""
    dropped: Mapping[Path, frozenset[str]]
    """Each mapping's keys, as the step holds them, that hold no leaf of the template (a shortcut's jump
    rows, a knot no count reaches), which a read of the step's every leaf leaves out."""
    wrapped_schedules: Mapping[Path, object] = types.MappingProxyType({})
    """Each scheduled hyperparameter state (`RateState` / `ProgressState`) whose pre-change checkpoint stored
    an Optax `WrappedScheduleState(count)`, mapped to its template state so restore reads `count` alone and
    rebuilds the stateful schedule retaining every optimizer moment."""
    short_horizons: Mapping[Path, tuple[frozenset[str], object]] = types.MappingProxyType({})
    """Each schedule's state (`RateState`) the step holds fewer step horizons of than the template states (a
    schedule's derived ones an earlier Dew held none of, `dew.optim.OneCycle.horizons`' fall): the names it
    holds, which a restore reads alone, beside the template's state, whose own horizons fill the rest, as
    every run states them (`dew.optim_schedules.with_rates`)."""
    moved: Mapping[Path, Path] = types.MappingProxyType({})
    """Each leaf of the template, by its path's names, the step holds in another collection, by the path the
    step holds it at (`pass_rules.legacy_collections`: a loop bridge's calibration a Dew kept among the
    parameters, stepped by its optimizer, or a run froze, which the run holds among its constants); its
    optimizer's mirrors of it, which the template keeps none of, `dropped`. A frozen split's leaf is read
    from the collection's record in the store, which the read of the moved template asks
    (`asks_records`)."""
    led: frozenset[Path] = frozenset()
    """Each optimizer state of the template, by its path's names, the step holds one chain deeper, after a
    stateless transform's (`optax.EmptyState`): a Gauss-Newton run's, which an earlier Dew led with a second
    cap of the gradient its solve never read (`dew.optim.OptimConfig.build`), `_led`."""


def _led(template, own: Mapping[Path, Mapping[str, object]],
         held: Mapping[Path, Mapping[str, object]]) -> frozenset[Path]:
    """Each path of `template`'s (a restore's tree, its leaves `own`) Gauss-Newton solver state the step
    holding `held` holds one chain deeper (`Migration.led`): the shortest under which every leaf of the
    template's lies at the path past it and index 1 in the step, and none where the template's does."""
    from dew.gauss_newton import solves_equations

    if not solves_equations(template):
        return frozenset()
    leaves = [(*path, name) for path, names in own.items() for name in names]

    def lies(leaf: Path) -> bool:
        return leaf[-1] in held.get(leaf[:-1], {})

    found = set()
    for leaf in leaves:
        if lies(leaf) or any(leaf[:len(head)] == head for head in found):
            continue
        under = next((leaf[:at] for at in range(1, len(leaf))
                      if all(lies((*each[:at], "1", *each[at:])) and not lies(each)
                             for each in leaves if each[:at] == leaf[:at])), None)
        if under is not None:
            found.add(under)
    return frozenset(found)


def _paths(tree) -> set[str]:
    """`tree`'s leaves' paths by their names alone (`keystr`'s simple form): a registered dataclass's
    fields (a packed bank's, `dew.nn.kernels.formats.NvFp4`) are attributes in a tree and keys in Orbax's
    metadata of it, the same leaves at the same paths."""
    return {jax.tree_util.keystr(path, simple=True, separator="/")
            for path, _ in jax.tree_util.tree_flatten_with_path(tree)[0]}


def layered_banks[Tree: Mapping](template: Tree | None, stored) -> tuple[Tree | None, Mapping | None]:
    """`template`, a stored collection's read, and the template it is read through: its banks' layers
    (`spread`), each row where its bank lies (`row_sharding`), where it holds banks `stored` (Orbax's metadata
    of the store) holds on their layers alone, an earlier Dew's frozen model, whose read the caller stacks
    (`dew.inference.banks.stacked_bank`); else None and `template` as it is (row 19635)."""
    from dew.inference.banks import row_sharding, spread

    def rows(bank, count: int) -> list[jax.ShapeDtypeStruct]:
        sharding = getattr(bank, "sharding", None)
        return [jax.ShapeDtypeStruct(bank.shape[1:], bank.dtype,
                                     sharding=None if sharding is None else row_sharding(sharding))] * count

    if template is None:
        return None, None
    layered, held = spread(template, rows), _paths(stored)
    if _paths(layered) == _paths(template) or _paths(template) <= held or not _paths(layered) <= held:
        return None, template
    return template, layered


def _under(tree: Mapping, held: Mapping, *, inside: bool) -> dict:
    """The part of `tree` whose leaves lie at paths `held` holds (`inside`), or the rest of it."""
    kept = {}
    for name, value in tree.items():
        if name not in held:
            part = {} if inside else value
        elif isinstance(value, Mapping) and isinstance(held[name], Mapping):
            part = _under(value, held[name], inside=inside)
        else:
            part = value if inside else {}
        if not isinstance(part, Mapping) or part:
            kept[name] = part
    return kept


def cut_banks(template: Mapping, stored: Mapping) -> tuple[Mapping, Callable[[Mapping], Mapping] | None]:
    """`layered_banks`' inverse: `template`, one level of a stored collection's read, with the leaves of its
    layers that `stored` holds in a bank under the run's name (a one-stage run's frozen model, or one its
    CPU owned) read as that bank (`bank_of`), each by the layers that ask it, all of a run's or some, whose
    leaves need not be the same ones; and what makes the layers of the read (`rows_of`). The template and None
    where it holds none so. So a run continues over a layout that keeps those layers apart, a pipeline's
    stages among them (row 20966), and a template may ask for one layer of a run (row 21057)."""
    reads, taken = dict(template), {}
    for name, bank in stored.items():
        layers = group_layers(name) if isinstance(bank, Mapping) else None
        if layers is None or len(layers) == 1 or name in template:
            continue
        rows = {at: row for at, index in enumerate(layers)
                if isinstance(layer := reads.get(f"layers_{index}"), Mapping)
                and (row := _under(layer, bank, inside=True))}
        if not rows:
            continue
        held = {_names(path): leaf for path, leaf in jax.tree_util.tree_leaves_with_path(bank)}
        asked: dict[Path, dict[int, jax.ShapeDtypeStruct]] = {}
        for at, row in rows.items():
            for path, leaf in jax.tree_util.tree_leaves_with_path(row):
                asked.setdefault(_names(path), {})[at] = leaf
        taken[name] = {at: f"layers_{layers[at]}" for at in rows}, rows, asked
        banks = {path: bank_of(held.get(path), len(layers), wanted) for path, wanted in asked.items()}
        # Every leaf some layer asks, in that layer's containers.
        reads[name] = jax.tree_util.tree_map_with_path(
            lambda path, _, banks=banks: banks[_names(path)], functools.reduce(merge, rows.values()))
        for each in taken[name][0].values():
            reads[each] = _under(reads[each], bank, inside=False)
            if not reads[each]:
                del reads[each]
    if not taken:
        return template, None

    def layered(read: Mapping) -> dict:
        tree = {name: value for name, value in read.items() if name not in taken}
        for name, (names, rows, asked) in taken.items():
            cut = {_names(path): rows_of(leaf, asked[_names(path)])
                   for path, leaf in jax.tree_util.tree_leaves_with_path(read[name])}
            for at, each in names.items():
                tree[each] = merge(tree.get(each, {}), jax.tree_util.tree_map_with_path(
                    lambda path, _, at=at, cut=cut: cut[_names(path)][at], rows[at]))
        return tree
    return reads, layered


def banked_read(template: Mapping | None, stored
                ) -> tuple[Mapping | None, Callable[[Mapping], Mapping] | None]:
    """`template` as a read of `stored` (Orbax's metadata of it) takes it, and what lays that read back
    as `template` holds it: the banks of each subtree that `stored` holds on their layers alone, an earlier
    Dew's frozen model (`layered_banks`), read over their layers and stacked
    (`dew.inference.banks.stacked_bank`), and the layers it holds banked read as their banks and cut
    (`cut_banks`), the first such subtree down each path; None where none is, the read `template`'s own.
    Every tier's read of a collection takes it alike: the frozen store's and a local step's inline trees
    (rows 19635, 19826)."""
    from dew.inference.banks import stacked_bank, stacked_like

    banks, layered = layered_banks(template, stored)
    if banks is not None:
        return layered, lambda read: stacked_like(banks, read, stacked_bank)
    if template is None or not isinstance(stored, Mapping):
        return template, None
    reads, cut = cut_banks(template, stored)
    if cut is not None:
        return reads, cut
    reads, stacks = dict(template), {}
    for name, value in template.items():
        if isinstance(value, Mapping) and isinstance(stored.get(name), Mapping):
            reads[name], stack = banked_read(value, stored[name])
            if stack is not None:
                stacks[name] = stack
    if not stacks:
        return template, None
    return reads, lambda read: {name: stacks[name](value) if name in stacks else value
                                for name, value in read.items()}


WEIGHTS: Path = ("variables", "params")
"""Where a restore's template holds the run's parameters, whose modules every mirror of them follows
(`_mirrored`)."""


def migration(template, stored, records: tuple[str, Mapping[str, Mapping[str, str]]] | None = None
              ) -> Migration:
    """How the step holding `stored` (Orbax's metadata of it, or a tree as it reads) holds `template`'s leaves
    (a read's tree): each module's tables an earlier Dew named otherwise (`pass_rules.legacy_tables`), else
    its clock's tables of a row a knot (`cross_pass.legacy_clock_rows`), derived on the parameters' module a
    tree mirrors (`_mirrored`) and taken for the leaves the mirror holds: a module's queries count its rows,
    which an average of some of its leaves alone, or an optimizer's moments of them, need not hold. Where a
    read of the template may move a leaf from a collection the step records apart (`asks_records`), the
    records' leaves are read beside the step's own (`records`: its directory and its records by tree,
    `stored_records`)."""
    from dew.nn.cross_pass import legacy_clock_rows
    from dew.nn.pass_rules import legacy_collections, legacy_tables

    if records is not None and asks_records(template):
        stored = beside_records(stored, stored_records(*records))
    held, own = _leaves(stored), _leaves(template)
    sources = _mirrored(own)
    renames, rows, dropped = {}, {}, {}
    for path, names in own.items():
        written = held.get(path, {})
        # A memory's tables an earlier Dew named otherwise, and its clock's of a knot no count reaches: one
        # step may hold both (a message loop's memory before row 17119 of every knot of its clock).
        source = sources.get(path, path)
        # The clock's rows of the module's own leaves, past the axis a scanned run's bank stacks its layers'
        # over (`_unbanked`: a frozen base a CPU holds banked, row 17388).
        banked, plain = _unbanked(source, own[source])
        clocked, kept, unread = legacy_clock_rows(plain, _unbanked(source, held.get(source, {}))[1])
        # Each kept table's rows past those axes and those this tree stacks the parameters' leaf over.
        axes = {name: banked + len(names.get(name, ())) - len(own[source][name]) for name in kept}
        if source != path:
            # The parameters' rows, renames and leaves left out, of the leaves this mirror holds alike: its
            # stacking axes as the step's, its rows the parameters' there.
            clocked = {name: held_as for name, held_as in clocked.items() if name in names}
            kept = {name: taken for name, taken in kept.items() if axes[name] >= 0
                    and names[name][:axes[name] + 1] == (*written.get(name, ())[:axes[name]], len(taken))
                    and written.get(name, ())[axes[name]:axes[name] + 1]
                    == held[source][name][banked:banked + 1]}
            unread = frozenset(name for name in unread if name in written)
        renamed = {**legacy_tables(names, written), **clocked}
        if renamed:
            renames[path] = renamed
            targets = set(renamed.values())
            unread |= {name for name in written
                       if name not in targets and (name not in names or name in renamed)}
        if unread:
            dropped[path] = frozenset(unread)
        rows.update({(*path, name): Rows(taken, written[name][axes[name]], axes[name])
                     for name, taken in kept.items()})
    from dew.optim_schedules import RateState, _scheduled

    states = [(_names(keypath), leaf)
              for keypath, leaf in jax.tree_util.tree_flatten_with_path(template, is_leaf=_scheduled)[0]
              if _scheduled(leaf)]
    wrapped_schedules = {path: leaf for path, leaf in states if set(held.get(path, ())) == {"count"}}
    short_horizons = {path: (frozenset(stored), leaf) for path, leaf in states
                      if isinstance(leaf, RateState) and "updates" in held.get(path, ())
                      and (stored := set(held.get((*path, "horizons"), ()))) < set(leaf.horizons)}
    # Each leaf the step holds in another collection, read from the first place it holds it at.
    moved: dict[Path, Path] = {}
    for path, names in own.items():
        for name, places in legacy_collections(path, names).items():
            place = next((tuple(each) for each in places if name in held.get(tuple(each), {})), None)
            if name not in held.get(path, {}) and place is not None:
                moved[(*path, name)] = (*place, name)
    for path, gone in _moved_mirrors(moved, held, own).items():
        dropped[path] = dropped.get(path, frozenset()) | gone
    return Migration(renames, rows, dropped, wrapped_schedules, short_horizons, moved,
                     _led(template, own, held))


def _mirrored(own: Mapping[Path, object]) -> dict[Path, Path]:
    """Each module path of a restore's template (`own`, by path) beside the parameters' module it mirrors:
    the one under the run's weights (`WEIGHTS`) whose path below them ends its own (an optimizer's moments',
    an average's), the longest where several do; none in a template holding no weights (a stored
    collection's)."""
    weights: dict[str, list[Path]] = collections.defaultdict(list)
    for path in own:
        if path[:len(WEIGHTS)] == WEIGHTS and len(path) > len(WEIGHTS):
            weights[path[-1]].append(path)
    sources = {}
    for path in own:
        ending = [each for each in weights.get(path[-1] if path else "", ())
                  if len(each) - len(WEIGHTS) <= len(path)
                  and path[len(path) - len(each) + len(WEIGHTS):] == each[len(WEIGHTS):]]
        if ending:
            sources[path] = max(ending, key=len)
    return sources


def asks_records(template) -> bool:
    """Whether a read of `template` (a restore's tree) may move a leaf from a collection a step records apart
    in its store (`Migration.moved`, a frozen split's), so its migration reads the records' leaves beside
    the step's own (a loop bridge's calibration among its constants, `pass_rules.legacy_collections`)."""
    from dew.nn.pass_rules import legacy_collections

    return any(legacy_collections(path, names) for path, names in _leaves(template).items())


def stored_records(directory: str, frozen: Mapping[str, Mapping[str, str]]
                   ) -> Mapping[str, Mapping[str, object]]:
    """Orbax's metadata of each collection a step records in its store (`frozen`, by tree and collection, each
    its record's digest) under `directory`; a record gone from the store is the store's read's to refuse
    (`Checkpoints._frozen_values`)."""
    from etils import epath

    from dew.checkpoints._handlers import _handler
    from dew.checkpoints._state_trees import _item_metadata
    from dew.checkpoints._step_files import FROZEN_STORE

    with ocp.Checkpointer(_handler()) as checkpointer:
        return {tree: {name: dict(_item_metadata(checkpointer.metadata(path)))
                       for name, digest in names.items()
                       if (path := epath.Path(directory) / FROZEN_STORE / digest).exists()}
                for tree, names in frozen.items()}


def beside_records(stored, records: Mapping[str, Mapping[str, object]]):
    """`stored` (Orbax's metadata of a step) with each collection a step records apart (`records`: by tree,
    `a/b`, and collection, its record's metadata) at its place in its tree: what a migration reads of the
    step's leaves (`migration`)."""
    held = {name: dict(tree) if isinstance(tree, Mapping) else tree for name, tree in dict(stored).items()}
    for tree, recorded in records.items():
        node = held
        for key in tree.split("/"):
            node = node.setdefault(key, {})
        node.update(recorded)
    return held


def _moved_mirrors(moved: Mapping[Path, Path], held: Mapping[Path, Mapping[str, object]],
                   own: Mapping[Path, object]) -> dict[Path, frozenset[str]]:
    """The keys of the step's mirrors of each module its moved leaves (`Migration.moved`) leave among the
    run's weights (`WEIGHTS`; an optimizer's moments of it, an average's: each module of the step's whose
    path ends as the module's does below them, as `_mirrored` reads a template's), which a read of the
    template keeps none of: the moved leaves' names where the template holds the mirror, else the mirror's
    own key at its parent where every leaf it holds moved."""
    leaves: dict[Path, set[str]] = collections.defaultdict(set)
    for stored in moved.values():
        if stored[:len(WEIGHTS)] == WEIGHTS:
            leaves[stored[:-1]].add(stored[-1])
    gone: dict[Path, set[str]] = collections.defaultdict(set)
    for module, names in leaves.items():
        below = module[len(WEIGHTS):]
        for path, keys in held.items():
            if path == module or len(path) < len(below) or path[len(path) - len(below):] != below:
                continue
            if path in own:
                gone[path] |= names & set(keys)
            elif set(keys) <= names:
                gone[path[:-1]].add(path[-1])
    return {path: frozenset(keys) for path, keys in gone.items() if keys}


def _relocated(tree, moves: Mapping[Path, Path]):
    """`tree`, a field's state (its nested mappings, or a DiLoCo group's `Replicas` and whatever containers
    hold them, as `_state_trees._at` reads them), with the leaf at each of `moves`' paths taken to the path it
    names (`Migration.moved`, a cross-collection move), each mapping the move leaves empty left out."""
    from dew.checkpoints._state_trees import _at, _with

    def without(tree, path: Path, name: str) -> dict:
        # The mapping at `path` without its `name`: a move's source lies below mappings in the step's tree.
        parent = _at(tree, path)
        assert isinstance(parent, Mapping), path
        return {key: value for key, value in parent.items() if key != name}

    moved = tree
    for source, target in moves.items():
        leaf = _at(moved, source)
        *parents, name = source
        node = without(moved, tuple(parents), name)
        while not node and parents and isinstance(_at(moved, tuple(parents[:-1])), Mapping):
            *parents, name = parents
            node = without(moved, tuple(parents), name)
        moved = _with(_with(moved, tuple(parents), node), target, leaf)
    return FrozenDict(moved) if moves and isinstance(tree, FrozenDict) else moved


def asked(tree, held: Migration, recorded: Mapping[Path, object] | None = None):
    """`tree` (a read's template) as the step holds it (`migration`): each leaf stacked over more rows there
    asked in the step's shape, placed as the template places it over the axes `recorded` (Orbax's metadata
    of a local step's leaves, by path: the placement its read is held to, `_check_placement`) states the
    step's leaf was written over, else whole along its rows (`row_free`), which a template's placement of
    fewer rows need not divide, every other axis (a DiLoCo group's) as the template's; and each mapping keyed
    by the step's names."""
    def widened(path, leaf):
        names = _names(path)
        found = held.rows.get(names)
        if found is None:
            return leaf
        *parent, name = names
        written = (*parent, held.renames.get(tuple(parent), {}).get(name, name))
        shape = (*leaf.shape[:found.axis], found.stored, *leaf.shape[found.axis + 1:])
        return jax.ShapeDtypeStruct(shape, leaf.dtype, sharding=_written_placement(
            getattr(leaf, "sharding", None), None if recorded is None else recorded.get(written), leaf.ndim,
            found.axis))

    tree = _relocated(tree, held.moved)
    tree = _rekeyed(jax.tree_util.tree_map_with_path(widened, tree) if held.rows else tree, held.renames)
    if held.led:
        from dew.checkpoints._state_trees import _at, _with

        for path in held.led:
            tree = _with(tree, path, (optax.EmptyState(), _at(tree, path)))
    if not held.wrapped_schedules and not held.short_horizons:
        return tree
    from dew.optim_schedules import RateState, _scheduled, wrapped_schedule_state_type

    def wrap_legacy(keypath, leaf):
        path = _names(keypath)
        if _scheduled(leaf) and path in held.wrapped_schedules:
            return wrapped_schedule_state_type()(count=leaf.updates)
        if path in held.short_horizons and isinstance(leaf, RateState):
            kept = held.short_horizons[path][0]
            return leaf._replace(horizons={name: value for name, value in leaf.horizons.items()
                                           if name in kept})
        return leaf

    return jax.tree_util.tree_map_with_path(wrap_legacy, tree, is_leaf=_scheduled)


def _written_placement(placement, written, rank: int, axis: int):
    """`placement` (a template's leaf's) over the axes a step records it wrote its leaf over (`written`,
    Orbax's metadata of it: its partition spec as recorded, no mesh of the writer's rebuilt; an average's
    byte planes' leading axis left out), else whole along its rows on `axis` (`row_free`). The admitted
    mesh's check of the step (`_check_placement`) holds the read to it."""
    sharding = getattr(written, "sharding", None)
    if not (isinstance(placement, jax.sharding.NamedSharding)
            and isinstance(sharding, ocp.metadata.NamedShardingMetadata)):
        return row_free(placement, axis)
    spec = tuple(entry if entry is None or isinstance(entry, str) else tuple(entry)
                 for entry in sharding.partition_spec)[len(written.shape) - rank:]
    named = {name for entry in spec if entry is not None
             for name in (entry if isinstance(entry, tuple) else (entry,))}
    if not named <= set(placement.mesh.axis_names):
        # Written over another mesh, which the step's placement check refuses, naming it.
        return row_free(placement, axis)
    return jax.sharding.NamedSharding(placement.mesh, jax.sharding.PartitionSpec(*spec),
                                      memory_kind=placement.memory_kind)


def _concrete(target_leaf, placed, path: Path, field: str) -> jax.Array:
    """A schedule state's field `field` at `path`, as the restore's template holds it concretely (the run's
    rates and horizons, which an earlier Dew's step held none of), placed as `placed` places its count;
    refused on an abstract template, which holds no value of it."""
    if isinstance(target_leaf, jax.Array):
        return (target_leaf if placed is None or target_leaf.sharding == placed
                else jax.device_put(target_leaf, placed))
    raise ValueError(
        f"cannot migrate the schedule state at {path!r} an earlier Dew wrote onto an abstract template "
        f"(missing concrete {field}): restore with an initialized or configured TrainState template "
        "(e.g. Trainer.initial_state() or Trainer.fit)")


def migrated(tree, held: Migration, placed=None):
    """`tree`, read as the step holds it, as the template holds it (`migration`): each mapping keyed by the
    template's names, the keys holding none of its leaves left out, and each stacked leaf its rows the
    template keeps on its rows' axis (`Rows.axis`), placed where `placed` (a tree as the template holds it:
    shardings, or leaves holding one) places the template's leaf, its placement derived on the rows the
    template holds and not on the step's (rows 17181, 17320), else whole along its rows (`row_free`): a
    device array put there, one in host memory taken in its devices' own, a shape or a placement's leaf
    carrying it, a host array's rows taken."""
    named = _relocated(migrated_paths(tree, held), {stored: own for own, stored in held.moved.items()})
    if held.led:
        from dew.checkpoints._state_trees import _at, _with

        for path in held.led:
            # The step's chain of the earlier cap's state and the solver's, the solver's alone kept.
            chain = _at(named, path)
            assert isinstance(chain, tuple), chain
            named = _with(named, path, chain[1])
    if held.short_horizons:
        from dew.optim_schedules import STEPPED_HORIZONS, RateState, _scheduled

        def filled(keypath, leaf):
            # A horizon its Dew's step derived from the ones it held, so derived from them as restored; any
            # other the run's own (a legacy `WrappedScheduleState`'s host-derived ones, `unwrap_legacy`).
            path = _names(keypath)
            if path not in held.short_horizons or not isinstance(leaf, RateState):
                return leaf
            target = held.short_horizons[path][1]
            assert isinstance(target, RateState)
            placed_sh = leaf.updates.sharding if isinstance(leaf.updates, jax.Array) else None
            return leaf._replace(horizons={
                name: leaf.horizons[name] if name in leaf.horizons
                else STEPPED_HORIZONS[name](leaf.horizons) if name in STEPPED_HORIZONS
                else _concrete(entry, placed_sh, path, f"horizons[{name!r}]")
                for name, entry in target.horizons.items()})

        named = jax.tree_util.tree_map_with_path(filled, named, is_leaf=_scheduled)
    if held.wrapped_schedules:
        from dew.optim_schedules import ProgressState, RateState, placed_like, wrapped_schedule_state_type

        wrapped_cls = wrapped_schedule_state_type()

        def is_wrapped(node) -> bool:
            return isinstance(node, wrapped_cls)

        def unwrap_legacy(keypath, leaf):
            path = _names(keypath)
            if not isinstance(leaf, wrapped_cls) or path not in held.wrapped_schedules:
                return leaf
            target = held.wrapped_schedules[path]
            assert isinstance(target, RateState | ProgressState)
            updates = leaf.count
            placed_sh = updates.sharding if isinstance(updates, jax.Array) else None

            def require_concrete(target_leaf, field_name: str) -> jax.Array:
                return _concrete(target_leaf, placed_sh, path, field_name)

            def zero_progress(target_leaf) -> jax.Array:
                if isinstance(target_leaf, jax.Array):
                    return target_leaf
                if isinstance(updates, jax.Array):
                    return placed_like(0, target_leaf, placed_sh)
                return jnp.zeros(target_leaf.shape, target_leaf.dtype)

            rates = {name: require_concrete(entry, f"rates[{name!r}]")
                     for name, entry in target.rates.items()}
            if isinstance(target, RateState):
                horizons = {name: require_concrete(entry, f"horizons[{name!r}]")
                            for name, entry in target.horizons.items()}
                return RateState(updates, rates, horizons)
            marks = {name: zero_progress(entry) for name, entry in target.marks.items()}
            return ProgressState(updates, rates, marks, zero_progress(target.held))

        named = jax.tree_util.tree_map_with_path(unwrap_legacy, named, is_leaf=is_wrapped)
    if not held.rows:
        return named
    targets = {} if placed is None else {_names(path): getattr(leaf, "sharding", leaf) for path, leaf
                                         in jax.tree_util.tree_flatten_with_path(placed)[0]}

    def kept(path, leaf):
        found = held.rows.get(_names(path))
        if found is None or isinstance(leaf, np.ndarray):
            return leaf if found is None else np.take(leaf, np.asarray(found.kept), axis=found.axis)
        rows = np.asarray(found.kept)
        target = targets.get(_names(path)) or row_free(getattr(leaf, "sharding", leaf), found.axis)
        if isinstance(leaf, jax.ShapeDtypeStruct):
            shape = (*leaf.shape[:found.axis], len(rows), *leaf.shape[found.axis + 1:])
            return jax.ShapeDtypeStruct(shape, leaf.dtype, sharding=target)
        if isinstance(leaf, jax.Array):
            # Its rows taken in its devices' own memory, a host-held leaf's (a CPU's banked base) brought
            # there, where the gather's indices are.
            memory = next(iter(leaf.devices())).default_memory().kind
            held_in = jax.device_put(leaf, leaf.sharding.with_memory_kind(memory))
            return jax.device_put(jnp.take(held_in, rows, axis=found.axis), target)
        return target

    return jax.tree_util.tree_map_with_path(kept, named)


def migrated_paths(tree, held: Migration):
    """`tree`, read as the step holds it, keyed as the template keys it (`migrated`'s renames and drops), each
    leaf as it is: what a read finds at each of the template's paths, whatever rows the step holds more of,
    for any leaf (a path in the step carried as one, `dew.inference.tasks.SavedRun`; row 17434: a value
    migration of such leaves dropped those it takes rows of)."""
    back = {path: {stored: own for own, stored in names.items()} for path, names in held.renames.items()}
    return _rekeyed(tree, back, dropped=held.dropped)


def row_free(placement, axis: int = 0):
    """`placement` (a sharding, or None) whole along its leaf's rows on `axis`, its other axes placed as it
    places them: a leaf whose rows a migration takes (`migrated`) read in the step's count of them, which
    no placement of the template's count need divide, and none derived for its own."""
    from dew.nn.sharding import spec_partitions

    if not isinstance(placement, jax.sharding.NamedSharding):
        return placement
    parts = spec_partitions(placement.spec)
    if len(parts) <= axis:
        return placement
    spec = placement.spec.update(partitions=(*parts[:axis], None, *parts[axis + 1:]))
    return jax.sharding.NamedSharding(placement.mesh, spec, memory_kind=placement.memory_kind)


def asked_fields(fields: dict, held: Migration, recorded=None) -> dict:
    """`fields` (a restore's tree, by state field) as the step holds each (`asked`), each leaf a local step
    holds more rows of where it records writing it (`recorded`: Orbax's metadata of the step's fields)."""
    written = None if recorded is None else {tuple(map(str, names)): leaf
                                             for names, leaf in ocp.tree.to_flat_dict(recorded).items()}

    def below(name):
        return None if written is None else {path[1:]: leaf for path, leaf in written.items()
                                             if path[0] == name}

    return {name: asked(tree, _below(held, name), below(name)) for name, tree in fields.items()}


def migrated_fields(fields: dict, held: Migration, placed: dict | None = None) -> dict:
    """`fields` (a restore's tree, by state field), read as the step holds each, as the template holds it
    (`migrated`), each compacted leaf where `placed` (the template, by state field) places it."""
    return {name: migrated(tree, _below(held, name), None if placed is None else placed.get(name))
            for name, tree in fields.items()}


def holds_legacy(tree) -> bool:
    """Whether `tree` (a step's tree, or Orbax's metadata of it) holds a leaf an earlier Dew wrote otherwise:
    one under an earlier name (`pass_rules.legacy_named`), a clock of a row a knot
    (`cross_pass.holds_every_knot`), or a loop bridge's calibration (`pass_rules.BRIDGE_CALIBRATION`) held
    anywhere but among its constants (`pass_rules.legacy_collections`): the one cheap check before a reader
    derives its migration."""
    from dew.nn.cross_pass import holds_every_knot
    from dew.nn.pass_rules import BRIDGE, BRIDGE_CALIBRATION, legacy_named

    held = _leaves(tree)
    if any(legacy_named(name) for names in held.values() for name in names):
        return True
    if any(path[-1:] == (BRIDGE,) and "constants" not in path and BRIDGE_CALIBRATION & set(names)
           for path, names in held.items()):
        return True
    return any(holds_every_knot(_unbanked(path, names)[1]) for path, names in held.items())


def _leaves(tree) -> dict[Path, dict[str, tuple[int, ...]]]:
    """`tree`'s leaves' shapes (a step's tree, Orbax's metadata of it, or a template), by their mapping's path
    and their name in it."""
    held: dict[Path, dict[str, tuple[int, ...]]] = collections.defaultdict(dict)
    for names, leaf in ocp.tree.to_flat_dict(tree).items():
        held[tuple(map(str, names[:-1]))][str(names[-1])] = tuple(getattr(leaf, "shape", ()))
    return held


def _unbanked(path: Path, names: Mapping[str, tuple[int, ...]]) -> tuple[int, dict[str, tuple[int, ...]]]:
    """The leading axes the banks of scanned runs stack the leaves at `path` over (one a run's name among its
    parts, `layers_3_7`: `dew.nn.backbones.layer_names.group_layers`), and `names`' shapes past them: the
    module's own, a layer's, whose clock counts its rows."""
    from dew.nn.backbones.layer_names import group_layers, layer_index

    banked = sum(1 for part in path if group_layers(part) is not None and layer_index(part) is None)
    return banked, {name: shape[banked:] for name, shape in names.items()}


def _below(held: Migration, name: str) -> Migration:
    """`held`'s entries below a restore's field `name`, their paths from it."""
    def below[Value](entries: Mapping[Path, Value]) -> dict[Path, Value]:
        return {path[1:]: value for path, value in entries.items() if path[:1] == (name,)}

    moved = {own[1:]: stored[1:] for own, stored in held.moved.items() if own[:1] == stored[:1] == (name,)}
    return Migration(below(held.renames), below(held.rows), below(held.dropped),
                     below(held.wrapped_schedules), below(held.short_horizons), moved,
                     frozenset(path[1:] for path in held.led if path[:1] == (name,)))


def _rekeyed(tree, renames: Mapping[Path, Mapping[str, str]], path: Path = (), *,
             dropped: Mapping[Path, frozenset[str]] | None = None):
    """`tree` with each mapping at a path `renames` names keyed as it says there, its keys `dropped` names
    there left out, every other node and leaf as it is."""
    if not renames and not dropped:
        return tree
    if isinstance(tree, Mapping):
        names, gone = renames.get(path, {}), (dropped or {}).get(path, frozenset())
        held = {names.get(key, key): _rekeyed(value, renames, (*path, str(key)), dropped=dropped)
                for key, value in tree.items() if str(key) not in gone}
        return FrozenDict(held) if isinstance(tree, FrozenDict) else held
    children, structure = jax.tree_util.tree_flatten_with_path(tree, is_leaf=lambda node: node is not tree)
    if jax.tree_util.treedef_is_leaf(structure):
        return tree
    return jax.tree_util.tree_unflatten(structure, [_rekeyed(child, renames, (*path, *_names(key)),
                                                             dropped=dropped)
                                                    for key, child in children])
