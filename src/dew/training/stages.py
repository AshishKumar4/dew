"""A stage-local train state: each run of layers a pipeline over the stage axis repeats, held stacked by
stage on its stage's own devices, its optimizer state and average with it.

A pipeline over the stage axis runs stage s on stage s's devices, the run's layers stacked by stage
(`dew.nn.backbones.decoder_stack.StackView`). A state that keeps them as `layers_N` keeps every layer
on every device, since one program cannot take a leaf that lives on some of its devices alone, and its
step restacks them. So the trainer keeps the run in the pipeline's own form, `stages/{name}`,
`[stages, ...]` with the leading dimension on the stage axis (`StackView.stage_form`), as MaxText's
pipeline keeps its stacked weights. The optimizer's moments, the EMA, the accumulated gradient and the
narrow copies mirror the parameters, so they follow, and a device holds 1/S of the run. The pipeline
reads that form as it is (`StackView.staged`).

Invariants:
- Where it lies. The objective says where each run lies and how it stacks (`Objective.stage_sites`,
  its models' `StagedStacks`): a decoder's run its stages repeat (`split_stages`), a stack of like
  blocks' (`block_sites`), a nested frozen model's below its root (`DecoderBank.root`: a distillation's
  teacher). Nothing else changes form: embeddings, a head and the layers before and
  after the run stay as the layout lays them.
- One form in memory, one on disk. A state the trainer builds, restores or is given holds every run
  stacked by stage, and a checkpoint holds every layer as `layers_N`, the tree every other reader (an
  export, a loader, an average, a resume onto another stage count or none) reads. The conversion is
  at the checkpoint's seam alone (`HeldForm.saved`, `StageLocal.restored`), through each stage's
  own devices: a stage's rows are arrays there, and no layer is gathered onto another stage's.
- Per layer, exactly. The optimizer steps the stacked leaves, so a rule that reads a leaf as one layer
  reads it as the stored layers it stacks (`dew.nn.sharding.stacked_layers`): Dew's
  weight-decay mask, Muon's matrix axes, a param group's patterns, int8 moments' size threshold,
  LAMB's trust ratio, LaProp's adaptive clip and QK-Clip's per-layer maxima each give what they give
  unstacked. An optax transformation given as it is runs over the stacked leaf, so the run keeps its runs
  stage-local where its update over the stacked leaves computes each layer as its update over the stored
  layers does, row by row the same expression of that layer's entries, a sum over every layer the sum of
  its layers' (`whole_reading`), and keeps every layer whole on every stage otherwise, the replicated
  layout's memory, which trains it exactly: a trust ratio over a leaf, or a build that decides by its
  leaves' shapes (rows 3934, 3995).

Rejected: the stage axis as one more axis the state splits over, as fsdp splits it, which keeps each
leaf one layer but moves the run's parameters to their stage and its gradients back every step, the
traffic a pipeline exists to avoid; and a checkpoint in the stacked form, which every reader of
`layers_N` would have to learn, for every stage count.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import logging
import math
import secrets
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, overload

import jax
import jax.extend.core as jcore
import jax.numpy as jnp
import numpy as np
import optax
import rime as _rime
from jax._src import core as jax_core
from jax.sharding import AbstractMesh, Mesh, NamedSharding

from dew._cache import Same
from dew._coordination import agreed
from dew.batch import FROZEN, Variables, at_path, everything, select
from dew.distributed.held_rows import NO_TABLES, HeldRows
from dew.mesh import STAGE_AXIS, LayoutRefused, kept_axes
from dew.nn import programs
from dew.nn.kernels.options import owned_program, program
from dew.nn.programs import branches, cumulative, reduction, scan_body, scan_counts
from dew.nn.sharding import boxed, held_by_stage, prefix_whole, spec_partitions, stored_at, with_partitions

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints
    from dew.data.dataset import DataPartition
    from dew.distributed.placement import Layout
    from dew.nn.backbones.decoder_stack import DecoderBank
    from dew.nn.backbones.stack_view import RowCut, RowStack
    from dew.nn.sharding import Schedule
    from dew.objectives.base import Objective
    from dew.state import TrainState

_log = logging.getLogger(__name__)


def ema_fields[L, E](objective: Objective[L, E], variables: Variables) -> Variables | None:
    """The mirror a fresh state holds, on the original paths of the draw, before stacking."""
    from dew.nn.dense import NVFP4_HISTORY, NVFP4_PENDING

    ema = objective.ema
    if ema is None:
        return None
    return select(variables, lambda path: path[0] != NVFP4_PENDING
                  and (path[0] != NVFP4_HISTORY or objective.ema_is_reference) and ema.follows(path))


def _walked(tree, sites: Sequence[DecoderBank], convert: Callable[[DecoderBank, str, Mapping], Mapping],
            path: tuple[str, ...] = ()):
    """`tree` with every mapping that holds a site's run converted by `convert(site, where, node)`: a
    variables tree's collection's subtree at the site's namespace, and a mirror's of the parameters
    (an optimizer's moment, an accumulated gradient) whose root is the first mapping its containers
    reach (`DecoderBank.lies`). `path` is the node's keys from that first mapping. Every other mapping keeps
    its own kind (an optimizer's record that is a mapping of its own, a `FrozenDict`), rebuilt from its
    pytree definition, as the step that reads it takes it."""
    if not isinstance(tree, Mapping):
        return jax.tree.map(lambda node: _walked(node, sites, convert) if isinstance(node, Mapping) else node,
                            tree, is_leaf=lambda node: isinstance(node, Mapping))
    for site in sites:
        if site.lies(path) and site.view.holds(tree):
            return convert(site, "/".join(path), tree)
    children, definition = jax.tree_util.tree_flatten_with_path(tree, is_leaf=lambda node: node is not tree)
    if definition.num_leaves == 1 and children[0][1] is tree:
        return tree
    return definition.unflatten([_walked(child, sites, convert, (*path, _key(where)))
                                 for where, child in children])


def _key(where: jax.tree_util.KeyPath) -> str:
    """The name of a mapping's child from its one-step key path: a dict's key, or a record's field."""
    return jax.tree_util.keystr(where, simple=True)


def stage_mesh(mesh: Mesh, stage: int) -> Mesh:
    """Stage `stage`'s devices of `mesh`, as a mesh of the same axes with a stage axis of one: a row of
    a stacked leaf sits there with the spec the layout gives its layer; a mesh with no stage axis, its
    one stage's, whole."""
    if STAGE_AXIS not in mesh.axis_names:
        return mesh
    return Mesh(np.take(mesh.devices, [stage], axis=mesh.axis_names.index(STAGE_AXIS)), mesh.axis_names,
                axis_types=mesh.axis_types)


def _layer_rows(path, leaf: jax.Array, shape: tuple[int, ...]) -> list[jax.Array]:
    """`layer_names.array_rows`, imported where a run is cut, as `_stacked_rows` is."""
    from dew.nn.backbones.layer_names import array_rows

    return array_rows(path, leaf, shape)


def _stacked_rows(rows: Sequence[jax.Array], shape: tuple[int, ...]) -> jax.Array:
    """`layer_names.stacked_rows` on the devices, imported where a run is stacked: a run with no stage axis
    reads none of the decoder stack, as before stage-local storage (the axis registry its modules fill on
    import declares a parameter of another model by its name alone, ledger 1153)."""
    from dew.nn.backbones.layer_names import stacked_rows

    return jnp.asarray(stacked_rows(rows, shape))


def _sharded(sharding: NamedSharding, mesh: Mesh | AbstractMesh, spec: Sequence) -> NamedSharding:
    return NamedSharding(mesh, with_partitions(sharding.spec, tuple(spec), over=mesh.axis_names),
                         memory_kind=sharding.memory_kind)


def _row_shardings(path, sharding: NamedSharding, shape: tuple[int, ...]) -> list[NamedSharding]:
    """A stacked leaf's rows' shardings (`RowCut`): each the spec its `sharding` gives it past the `shape` of
    its stack, on every stage of its mesh."""
    return [_sharded(sharding, sharding.mesh, spec_partitions(sharding.spec)[len(shape):])] * math.prod(shape)


@dataclasses.dataclass(frozen=True)
class HeldForm:
    """The form a trainer holds a state in past its stored one (module docstring): the runs `sites` declare
    stacked by stage over `stages` stages, on one stage the runs its decoder's scan reads stacked
    (`StackView.stage_form` under one stage's index), and the host tables `tables` holds padded past their
    own rows (`HeldRows`, row 19475). A state carries the form it is held in (`TrainState.form`), the one
    place that says it, so whatever writes or exports the state reads it there: a trainer's checkpoint, a
    `Checkpoints.save` of it outside one and `Trainer.stored` alike hold every layer as `layers_N` and each
    table's own rows recorded (row 20766). It names no mesh or device, every placement it makes being its
    leaves' own, so a state's tree, which holds it as its static part, keys the programs that take it as its
    shapes do."""

    sites: tuple[DecoderBank, ...] = ()
    stages: int = 1
    tables: HeldRows = NO_TABLES
    """The host tables the run holds padded past their own rows (`HeldRows`, row 19475): its checkpoints write
    them as it holds them and record their own rows, a restore reads them onto its placement's rows from any
    count of devices', and an export holds their own rows alone (`stored`)."""

    @property
    def carried(self) -> HeldForm | None:
        """The form a state held in this one carries (`TrainState.form`): its runs, stage count and tables
        alone, or none where it holds the state as it is stored."""
        if not (self.sites or self.tables.entries):
            return None
        return HeldForm(self.sites, self.stages, self.tables)

    def _stacks(self, site: DecoderBank, where: str) -> bool:
        """Whether the run's subtree at `where` is one this state stacks: every collection's over a
        pipeline's stages; on one stage the parameters' alone, and every mirror of them (an optimizer's
        moment, an accumulated gradient, whose root is the site's namespace). There the step reads its other
        collections as its model does: the frozen one banked by run once, as it is placed
        (`dew.training.execution.banked_frozen`), the small ones stacked in the step."""
        if self.stages > 1:
            return True
        keys = tuple(where.split("/")) if where else ()
        return keys == site.namespace or keys[:1] == ("params",)

    def staged[Leaf](self, tree, stack: RowStack[Leaf] = _stacked_rows):
        """`tree`, any tree that holds or mirrors variables, with each run it stacks (`_stacks`) stacked by
        stage, its rows made one leaf by `stack(rows, shape)` (`StackView.stage_form`): arrays, shapes or
        shardings. A run already stacked stays as it is."""
        return _walked(tree, self.sites, lambda site, where, node: site.view.stage_form(where, node, stack)
                       if self._stacks(site, where) else node)

    def staged_held[Leaf](self, tree, stack: RowStack[Leaf]):
        """`staged` for a held tree (`Objective.held_variables`), which a draw completes
        (`Objective.complete_variables`): a collection holding some of a run's layers and not the others stays
        on its layers, which the draw stacks with the rest."""
        return _walked(tree, self.sites, lambda site, where, node: site.view.stage_form(where, node, stack)
                       if self._stacks(site, where) and not site.view.splits(node) else node)

    def layered[Leaf](self, tree, cut: RowCut[Leaf] = _layer_rows):
        """`staged`'s inverse, `cut(path, leaf, shape)` giving a stacked leaf's rows
        (`StackView.layer_form`)."""
        return _walked(tree, self.sites, lambda site, where, node: site.view.layer_form(node, cut)
                       if self._stacks(site, where) else node)

    def holds(self, variables: Mapping) -> bool:
        """Whether `variables` hold their runs stacked by stage: a run's subtree, where `_walked` finds it
        (`DecoderBank.lies`: at its site's namespace, in a collection below its root or at the root), holding
        its stages. Read by the keys on the way to each site alone: a 40-layer run's variables walked whole
        and rebuilt took its cold start 4 s."""
        for site in self.sites:
            below = at_path(variables, site.root)
            trees = (below, *below.values()) if isinstance(below, Mapping) else ()
            nodes = (at_path(tree, site.namespace) for tree in trees)
            if any(isinstance(node, Mapping) and "stages" in node and site.view.holds(node)
                   for node in nodes):
                return True
        return False

    @overload
    @staticmethod
    def state(state: TrainState, convert: Callable) -> TrainState: ...

    @overload
    @staticmethod
    def state(state: Mapping[str, object], convert: Callable) -> Mapping[str, object]: ...

    @staticmethod
    def state(state: TrainState | Mapping[str, object], convert: Callable
              ) -> TrainState | Mapping[str, object]:
        """`state` (a `TrainState`, its shapes, its placement, or a mapping of some of its fields) with
        `convert` applied to every field that holds or mirrors the variables: the variables, the
        optimizer state, the EMA, the narrow copies and the accumulated gradient."""
        if isinstance(state, Mapping):
            return {name: convert(value) if name in _MIRRORS else value for name, value in state.items()}
        fields = {name: convert(getattr(state, name)) for name in _MIRRORS}
        if state.accumulation is not None:
            fields["accumulation"] = dataclasses.replace(state.accumulation,
                                                         gradient=convert(state.accumulation.gradient))
        return dataclasses.replace(state, **fields)

    def staged_shapes(self, tree):
        """`tree`'s shapes with each run's stacked by stage."""
        return self.staged(tree, lambda rows, shape: jax.ShapeDtypeStruct((*shape, *rows[0].shape),
                                                                          rows[0].dtype))

    def row_shapes(self, tree):
        """`tree`'s shapes with each stacked run's back on its stored layers, unplaced."""
        return self.layered(tree, lambda path, leaf, shape: [
            jax.ShapeDtypeStruct(leaf.shape[len(shape):], leaf.dtype)] * math.prod(shape))

    @property
    def apart(self) -> bool:
        """Whether the state it saves (`saved`) holds rows each on its own stage's devices, on part of a pool
        (`dew.checkpoints.submesh.HeldApart`): a pipelined run's over more than one stage."""
        return bool(self.sites) and self.stages > 1

    def saved(self, state: TrainState) -> TrainState:
        """`state` as a checkpoint holds it, every layer `layers_N`, each row an array on its own
        stage's devices made from that stage's shards: a device copies its own rows, and nothing
        moves between stages. Compiles the restore restack (`restored`) and, on one stage, the fit's
        donated unstack (`whole`) ahead off the step, so a resume compiles nothing new; over `state`'s shapes
        where programs are collected (`options.collecting`: a run's warm-up and a build compiled ahead,
        `dew.training._written.saved_programs`), its cuts and those among the programs collected
        (`compile_ahead`)."""
        def cut(path, leaf: jax.Array | jax.ShapeDtypeStruct, shape: tuple[int, ...]) -> list:
            sharding = leaf.sharding
            assert isinstance(sharding, NamedSharding) and isinstance(sharding.mesh, Mesh), (
                "a stacked leaf is placed on the stage axis of its run's devices")
            rows, count = [], math.prod(shape) // self.stages
            for stage in range(self.stages):
                devices = stage_mesh(sharding.mesh, stage)
                piece = _stage_piece(leaf, devices,
                                     _sharded(sharding, devices, (None, *spec_partitions(sharding.spec)[1:])))
                row = _sharded(sharding, devices, spec_partitions(sharding.spec)[len(shape):])
                # Each row a checkpoint holds on its own stage's devices, on part of a pool (`apart`).
                rows.extend(program(_cut_piece, static_argnames="stacked", out_shardings=(row,) * count)(
                    piece, stacked=len(shape)))
                _stacked_ahead(count, leaf.shape[len(shape):], leaf.dtype, row, shape[1:],
                               prefix_whole(row, len(shape)))
            return rows

        def saved_tree(tree):
            if self.stages == 1:
                self._whole_ahead(tree)
            return self.layered(tree, cut)

        return self.state(state, saved_tree)

    def _whole_entries(self, variables):
        entries: list[tuple[DecoderBank, Mapping]] = []

        def collect(site: DecoderBank, where: str, node: Mapping) -> Mapping:
            # Each stacked run taken out in the one walk, its place held for the layers it becomes.
            if not (self._stacks(site, where) and "stages" in node):
                return node
            entries.append((site, node["stages"]))
            rest = {key: value for key, value in node.items() if key != "stages"}
            return _Unstacked(len(entries) - 1, rest)

        return _walked(variables, self.sites, collect), entries

    def _whole_ahead(self, variables) -> None:
        """Compile a one-stage fit's donated unstack (`whole(..., consumed=True)`) ahead where a save runs,
        so a resume of a run killed before its fit returns finds it in the persistent cache."""
        from dew.checkpoints._state_trees import compile_ahead

        _, entries = self._whole_entries(variables)
        if not entries:
            return
        sites = tuple(site for site, _ in entries)
        stacked = tuple(jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype,
                                                                       sharding=leaf.sharding), held)
                        for _, held in entries)
        leaves = jax.tree.leaves(stacked)
        if not leaves:
            return
        placements = self._placements(entries)
        key = ("stage-whole", sites, jax.tree.structure(stacked),
               tuple((leaf.shape, np.dtype(leaf.dtype), leaf.sharding) for leaf in leaves),
               jax.tree.structure(placements), tuple(jax.tree.leaves(placements)))
        compile_ahead(key, lambda: _unstack(placements, consumed=True), sites, stacked,
                      what="a stage-local stored unstack")

    def _placements(self, entries) -> tuple:
        """Where each stacked run's layers go back (`whole`'s, and its unstack compiled ahead's)."""
        return tuple(site.view.layer_form({"stages": jax.tree.map(lambda leaf: leaf.sharding, held)},
                                          _row_shardings)
                     for site, held in entries)

    def whole(self, variables, *, consumed: bool = False):
        """`variables` with each stacked run back on its stored layers, each layer on every stage
        (`Trainer.stored`'s), their stacked arrays donated where they are `consumed`. It costs what a
        state that held every layer on every device held throughout; variables that hold no stacked run are
        returned as they are."""
        template, entries = self._whole_entries(variables)
        if not entries:
            return variables
        sites, stacked = tuple(site for site, _ in entries), tuple(held for _, held in entries)
        unstacked = (_unstack(self._placements(entries), consumed=consumed)(sites, stacked)
                     if jax.tree.leaves(stacked) else _layered_entries(sites, stacked))
        return jax.tree.map(lambda held: {**held, **unstacked[held.index]} if isinstance(held, _Unstacked)
                            else held, template, is_leaf=lambda node: isinstance(node, _Unstacked))

    def unstacked(self, state: TrainState, *, consumed: bool = False) -> TrainState:
        """`state` with every field that holds or mirrors the variables holding each layer whole on every
        stage (`whole`), as one device's run holds it, its tables as they are held, and the form it then
        carries saying so. It holds what storing every layer on every stage would; where `state` is
        `consumed` (a fit's last, which it hands on in this form alone), each field's stacked arrays are
        donated to its own, so no field is held twice (row 4833)."""
        unstacked = self.state(state, functools.partial(self.whole, consumed=consumed))
        return dataclasses.replace(unstacked, form=dataclasses.replace(self, sites=()).carried)

    def stored(self, state: TrainState) -> TrainState:
        """`state` in its stored form, as an export reads it (`Trainer.stored`): each layer `layers_N`, whole
        on every stage (`unstacked`), each table at its own rows (`HeldRows.trimmed`), carrying no form."""
        return dataclasses.replace(self.tables.trimmed(self.unstacked(state)), form=None)


@dataclasses.dataclass(frozen=True)
class StageLocal(HeldForm):
    """How a trainer over `mesh` holds its state (`HeldForm`) and places, stacks, checks and restores it
    there; with no site, every conversion leaves a tree as it is. `read_whole` names the transforms of an
    optimizer given built that kept every layer whole on every stage instead (`whole_reading`), which the
    run's plan reports (`Trainer.plan`); none otherwise."""

    mesh: Mesh = dataclasses.field(kw_only=True)
    read_whole: tuple[str, ...] = ()

    @classmethod
    def of(cls, objective, mesh: Mesh, *, layout: Layout, local: bool = True,
           optimizer: optax.GradientTransformation | None = None, progressed: bool = False) -> StageLocal:
        """How a trainer over `mesh` keeps `objective`'s pipelined runs, or on one stage the runs its
        decoder's scan reads (`Objective.stage_sites` at one stage), and the tables `layout` holds padded.
        Runs keep their layers separate where the objective declares none, where every stage holds
        all the layers (not `local`:
        `Layout.stage_local`, a CPU-owned state, a DiLoCo run), or `optimizer`,
        a transformation Dew does not build, holds a transform that may read a parameter whole
        (`whole_reading`): no per-layer view of a transform whose reductions only its own code knows is
        exact short of each layer a leaf of its own, which one program holds on every stage alone, so the
        run keeps every layer whole on every stage, as `Layout(stage_local=False)` does, said once and
        named in its plan (`read_whole`). Dew's own optimizers read a stacked leaf as its layers."""
        from dew.nn.kernels.generation import Choice, kernel_named

        shapes = objective.drawn_shapes()
        axes, extents = objective.parameter_declarations
        with boxed(axes):
            tables = HeldRows.of(layout, mesh, shapes, declared=extents)
        plain = cls((), mesh.shape.get(STAGE_AXIS, 1), tables, mesh=mesh)
        if not local:
            return plain
        stages = plain.stages
        declared = objective.stage_sites(shapes, stages)
        if not declared:
            if stages > 1:
                _log.info("%s declares no run a pipeline over %d stages stacks (Objective.stage_sites), so "
                          "its state keeps every layer whole on every stage", type(objective).__name__,
                          stages)
            return plain
        # A run a collection holds in part (a stack frozen by layer index or by leaf, a teacher's beside
        # leaves of it its student shares) stays on its stored layers in every collection, which the pipeline
        # restacks as it would any stored layers; so does a looped block whose passes read it gathered by
        # layer (`DecoderBank.gathered`). One no collection holds (a teacher's its student shares whole) is
        # none of this state's.
        from dew.inference.banks import in_namespace

        gather = (gathering_planned(objective, shapes, mesh, layout=layout)
                  if stages == 1 and kernel_named(Choice.LAYER_SCAN) is None else None)
        selected = (ema_fields(objective, shapes) if objective.ema is not None
                    and objective.ema.select is not everything else None)
        sites = []
        for site in declared:
            if site.gathered or (gather is not None and (site.root, site.namespace) == ((), gather.root)):
                continue
            held = in_namespace(at_path(shapes, site.root) or {}, site.namespace).values()
            if any(map(site.view.splits, held)) or not any(map(site.view.holds, held)):
                continue
            if selected is not None:
                view = site.view.mirrored(in_namespace(at_path(selected, site.root) or {}, site.namespace))
                if view is None:
                    continue
                site = dataclasses.replace(site, view=view)
            sites.append(site)
        staged = dataclasses.replace(plain, sites=tuple(sites))
        whole = whole_reading(optimizer, shapes, staged, progressed=progressed)
        if whole and stages == 1:
            # One stage's state keeps its runs on their layers, which its step runs apart (`scanned`).
            _log.info("the optimizer given built may read a stacked leaf otherwise than layer by layer (%s), "
                      "so the state keeps its runs on their layers, each run's layers run apart",
                      "; ".join(whole))
            return plain
        if whole:
            _log.warning("the optimizer given built may read a stacked leaf otherwise than layer by layer "
                         "(%s), so each pipelined run keeps every layer whole on every stage, without "
                         "stage-local storage's 1/%d of the run a device; a named optimizer "
                         "(OptimConfig(optimizer=...)) reads each stored layer and keeps them stage-local",
                         "; ".join(whole), stages)
            return dataclasses.replace(plain, read_whole=tuple(whole))
        return staged

    def init_optimizer(self, optimizer: optax.GradientTransformation, params) -> optax.OptState:
        """Initialize over logical rows, including when only the donor's placement pads them.
        Trim inside the traced initializer so a schedule probe never copies a donor's table."""
        with self.held():
            return optimizer.init(self.tables.under(("params",)).trimmed(params))

    def received(self, objective, state: TrainState) -> TrainState:
        """`state`, one a run handed on (`fit`'s), read as this run's step starts from it: a run stacked
        by stage over another count, or by a run where this one keeps every layer whole, back on its
        stored layers (`_unstacked_from`), and, where this run's stages stack them, a frozen model's banked by
        run (a one-stage scan's, a host layout's) back on its layers too, as a pipeline reads none (row 20966:
        a distillation's teacher)."""
        from dew.inference.banks import spread
        from dew.nn.backbones.layer_names import holds_banks

        state = self._unstacked_from(objective, state)
        if self.stages > 1 and holds_banks(state.variables):
            state = dataclasses.replace(state, variables=spread(state.variables))
        return state

    def _unstacked_from(self, objective, state: TrainState) -> TrainState:
        """`state` with each run its donor stacked by stage otherwise than this run does back on its stored
        layers (`objective`'s stage sites at the count it holds, one stage's included), every mirror
        alike. The destination's logical rows apply regardless of where a donor snapshot lies. A state that
        carries the form it is held in (`TrainState.form`) is unstacked by that form, its donor's
        (`HeldForm.unstacked`), each layer whole and its tables as the donor held them, which `supplied` then
        resizes onto this run's shards: this run's own sites, of another layout, find other banks than the
        donor stacked (row 20833: under dropout a residual-read loop's layers are held apart, and a one-stage
        donor's run stacked at its period was never undone)."""
        from dew.nn.backbones.layer_names import stacked_by_stage, stage_count

        if stacked_by_stage(state.variables):
            held = stage_count(state.variables)
            # The same stage count can still hold different banks, e.g. both actor and
            # critic stacked where this run only stacks the critic.
            if (not self.sites or held != self.stages or jax.tree.structure(state.variables)
                    != jax.tree.structure(self.staged_shapes(objective.drawn_shapes()))):
                if state.form is not None:
                    state = state.form.unstacked(state)
                else:
                    shapes = jax.tree.map(lambda x: jax.ShapeDtypeStruct(np.shape(x), x.dtype),
                                          state.variables)
                    sites = objective.stage_sites(shapes, held)
                    state = self.state(state, lambda tree: _walked(
                        tree, sites, lambda site, where, node: site.view.layer_form(node, _layer_rows)))
        from dew.training._windows import normalized_supplied

        return normalized_supplied(state, self.mesh)

    def placement(self, rows):
        """The placement of a stage-local tree from `rows`, its stored layers' placement: a run's leaf
        on the stage axis, then the spec of each row, which a like run's rows share."""
        def stacked(shardings: list[NamedSharding], shape: tuple[int, ...]) -> NamedSharding:
            unlike = next((sharding for sharding in shardings if sharding != shardings[0]), None)
            if unlike is not None:
                raise ValueError(f"a pipeline stacks like layers, and the layout places them apart "
                                 f"({shardings[0]} and {unlike}); place a run's layers alike")
            return self._stacked_sharding(shardings[0], len(shape))
        return self.staged(rows, stacked)

    def _stacked_sharding(self, row: NamedSharding, stacked: int) -> NamedSharding:
        stage = STAGE_AXIS if STAGE_AXIS in self.mesh.axis_names else None
        return _sharded(row, self.mesh, (stage, *[None] * (stacked - 1), *spec_partitions(row.spec)))

    def rows_placement(self, placement):
        """`placement`'s stored layers' own: each row the spec its stacked leaf gives it past the stack,
        on every stage (`_row_shardings`)."""
        return self.layered(placement, _row_shardings)

    @contextlib.contextmanager
    def held(self, *within: contextlib.AbstractContextManager) -> Iterator[None]:
        """The context a step traces and a layout reads the state in, every rule reading each stacked
        run's leaves as the stored layers they stack (`held_by_stage`), entered with `within`."""
        with held_by_stage(self.sites), contextlib.ExitStack() as entered:
            for context in within:
                entered.enter_context(context)
            yield

    def check(self, layout: Layout, variables, placement, mesh: Mesh) -> None:
        """`layout.check` of `variables` placed as `placement`, read as their stored layers: what it
        bounds is what the layout replicates of a layer."""
        layout.check(self.row_shapes(variables), self.rows_placement(placement), mesh)

    def placed(self, state: TrainState, placement_of: Callable[[TrainState], TrainState]) -> TrainState:
        """The placement of `state` (`Trainer.shardings`): `placement_of`'s of a state as it is, or of
        its stored layers' shapes, its stacked runs' placed on the stage axis (`placement`)."""
        if not self.holds(state.variables):
            return placement_of(state)
        return self.state(placement_of(self.state(state, self.row_shapes)), self.placement)

    def laid(self, state: TrainState) -> TrainState:
        """`state`, its runs already stacked by stage (`staged`), with its tables padded to its placement's
        held rows (`HeldRows.padded`) and carrying the form it is then held in (`carried`): the step's."""
        return dataclasses.replace(self.tables.padded(state), form=self.carried)

    def supplied_shapes(self, state: TrainState) -> tuple[TrainState, TrainState]:
        """Shapes at the destination's vocabulary extents, before and after stacking the runs, carrying the
        form the state takes (`carried`) and preserving each array's existing `NamedSharding` so stacked
        per-leaf placements survive supplied-state validation."""
        def _shaped(leaf):
            if isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct)):
                sharding = getattr(leaf, "sharding", None)
                return jax.ShapeDtypeStruct(
                    leaf.shape, leaf.dtype,
                    sharding=sharding if isinstance(sharding, NamedSharding) else None)
            return jax.eval_shape(lambda given: given, leaf)

        whole = jax.tree.map(_shaped, dataclasses.replace(state, form=self.carried))
        if self.tables.entries:
            whole = self.tables.padded(whole)
        return whole, self.state(whole, self.staged_shapes) if self.sites else whole

    def supplied(self, state: TrainState, validated: Callable[[TrainState], TrainState], *,
                 consumed: bool = False, sources: TrainState | None = None) -> tuple[TrainState, TrainState]:
        """A state given whole, wherever its arrays are (one device's, another mesh's), its runs stacked by
        stage onto the placement `validated` gives the stacked state's shapes, and that placement: placed
        whole on this mesh first, as `validated` places it, and stacked there. A state the caller hands on
        (`consumed`, a fit's `state=`, which its first step donates on a plain layout alike) gives its
        moving arrays to the stacking (`apart`), so its leaves the stacking keeps alias theirs and its
        layers' are freed as their stacks are made: borrowed, the devices held the state twice through
        the run's plan search (row 12463: a second fit of a 4B run held 69 GiB, 34.6 GiB its state, and
        fit no rung). Its frozen trees, which the objective's tree shares, are never given. `sources`, the
        state as its caller handed it where `state` was made of it (`received`'s banks cut to another stage
        count, `afresh`'s schedules), gives its moving arrays over the same way."""
        stack = functools.partial(self.state, convert=self.staged)
        # The form it takes, which its shapes and placement carry alike (`supplied_shapes`).
        state = dataclasses.replace(state, form=self.carried)
        whole, staged = self.supplied_shapes(state)
        placement = validated(staged)
        laid = validated(whole) if self.sites else placement
        # Resize each table and every mirror directly onto the destination shards. Trimming
        # first on the source mesh would replicate rows that mesh does not divide.
        if self.tables.entries:
            # A fit checks the concrete handoff. A placement traced over a model draw
            # has only abstract values, with no shards or rows to inspect.
            if jax_core.trace_state_clean():
                agreed("supplied vocabulary rows", functools.partial(self.tables.check_padding, state))
            state = self.tables.padded(state, laid)
        from dew.distributed.host import released, transfer
        from dew.state import apart, together  # read where called, as this module reads dew.state's types

        if not consumed:
            placed = transfer(state, laid)
            if self.sites:
                placed = owned_program(stack, out_shardings=placement)(placed)
            return placed, placement

        # Placed whole giving the handed arrays over (`donate`, where a placement other than theirs copies
        # them), then stacked giving the placed ones over; the handed arrays no placement or stacking
        # aliased are freed after (`host.released`), as nothing reads the handed state again: a
        # placement JAX reshards by slicing gives nothing over, and a layer stacked anew aliases nothing.
        (handed, frozen), (moving_laid, frozen_laid) = apart(state), apart(laid)
        given = () if sources is None else apart(sources)[0]
        moving = transfer(handed, moving_laid, donate=True)
        placed_frozen = transfer(frozen, frozen_laid)
        if self.sites:
            stacking = owned_program(lambda moving, frozen: stack(together(moving, frozen)),
                                     out_shardings=placement, donate_argnums=0)
            stacked = stacking(moving, placed_frozen)
        else:
            stacked = together(moving, placed_frozen)
        # Never one the stacked state holds itself (an input a program hands back as its output).
        kept = {id(leaf) for leaf in jax.tree.leaves(stacked)}
        released([leaf for leaf in jax.tree.leaves((moving, handed, given))
                  if isinstance(leaf, jax.Array) and id(leaf) not in kept])
        return stacked, placement

    @overload
    def restore(self, checkpoints: Checkpoints, template: TrainState, step: int | str | None,
                share: DataPartition | None = None) -> tuple[TrainState, bytes | None]: ...

    @overload
    def restore(self, checkpoints: Checkpoints, template: Mapping[str, object], step: int | str | None,
                share: DataPartition | None = None) -> tuple[Mapping[str, object], bytes | None]: ...

    def restore(self, checkpoints: Checkpoints, template: TrainState | Mapping[str, object],
                step: int | str | None, share: DataPartition | None = None
                ) -> tuple[TrainState | Mapping[str, object], bytes | None]:
        """`checkpoints.restore` of `template`, a state or some of its fields, each stacked run's
        layers read onto their own stage's devices (`checkpointed`) and stacked there (`restored`), as the
        run's own resume, which reads no parameter its run trains narrower than it was saved
        (`continuing`)."""
        from dew.checkpoints._state_trees import continuing

        # A host table read onto its placement's rows from the rows the step holds it in, its own or another
        # count of devices' (`HeldRows.reading`).
        with self.tables.reading(), continuing():
            restored, position = checkpoints.restore(self.state(template, self.checkpointed), step,
                                                     share=share)
        return self.state(restored, self.restored), position

    def refuse_unpipelined(self, schedule: Schedule, objective) -> None:
        """Refuse a stage axis under a model whose traced step ran no pipeline (`schedule`)."""
        stages = self.mesh.shape.get(STAGE_AXIS, 1)
        if stages > 1 and not schedule.pipelined:
            raise LayoutRefused(
                f"the stage axis of {stages} holds a pipeline's stages of a stack of like layers (a "
                f"decoder's, a DiT's or a ViT's blocks, a UNet level's transformers) that it splits "
                f"evenly, and {type(objective).__name__}'s model runs none, so every stage would "
                f"compute the whole step; give those devices to the data or fsdp axis")

    def checkpointed(self, shapes):
        """`shapes`, placed, as a checkpoint's rows: each stored layer's shape on its own stage's
        devices (`stage_mesh`), with the spec its stacked leaf gives it past the stack."""
        def cut(path, leaf: jax.ShapeDtypeStruct, shape: tuple[int, ...]) -> list[jax.ShapeDtypeStruct]:
            count = math.prod(shape) // self.stages
            return [jax.ShapeDtypeStruct(leaf.shape[len(shape):], leaf.dtype, sharding=_sharded(
                leaf.sharding, stage_mesh(self.mesh, row // count),
                spec_partitions(leaf.sharding.spec)[len(shape):]))
                for row in range(math.prod(shape))]
        return self.layered(shapes, cut)

    def restored(self, tree):
        """`saved`'s inverse of one of a state's trees, read onto `checkpointed`'s placement: each run's rows
        stacked on their own stages' devices, their buffers given up to it (`owned_stack`)."""
        def stack(rows: list[jax.Array], shape: tuple[int, ...]) -> jax.Array:
            from dew.inference.banks import owned_stack

            row = rows[0].sharding
            assert isinstance(row, NamedSharding), "a checkpoint's row is read onto its stage's devices"
            # The rows are the restore's own arrays, no other leaf's: the stack takes them over.
            return owned_stack(rows, self._stacked_sharding(row, len(shape)), shape, donated=True)
        return self.staged(tree, stack)


class _Unstacked(dict):
    """A stacked run's place in a tree `HeldForm.whole` takes apart: the rest of its node, beside which
    its layers go, and its entry's `index` among the runs it unstacks. A dict of its own kind, which no
    pytree registry flattens, so the tree's one map back finds it whole."""

    def __init__(self, index: int, rest: Mapping):
        super().__init__(rest)
        self.index = index


_MIRRORS = ("variables", "opt_state", "ema", "compute")
"""The train-state fields that hold or mirror the variables, which a stage-local state stacks alike."""


def _stage_piece(leaf: jax.Array | jax.ShapeDtypeStruct, devices: Mesh, sharding: NamedSharding
                 ) -> jax.Array | jax.ShapeDtypeStruct:
    """A stage's piece of a stacked `leaf`, placed by `sharding` on the stage's `devices`: an array of the
    shards it holds there, or its shape where `leaf` is one. A process outside the stage holds none of its
    piece, whose dtype it states (row 10780)."""
    shape = (1, *leaf.shape[1:])
    if isinstance(leaf, jax.ShapeDtypeStruct):
        return jax.ShapeDtypeStruct(shape, leaf.dtype, sharding=sharding)
    held = set(devices.devices.flat)
    return jax.make_array_from_single_device_arrays(
        shape, sharding, [shard.data for shard in leaf.addressable_shards if shard.device in held],
        dtype=leaf.dtype)


def _cut_piece(piece: jax.Array, *, stacked: int) -> tuple[jax.Array, ...]:
    """A stage's piece of a leaf stacked over `stacked` leading dimensions, as its rows (`array_rows`)."""
    return tuple(_layer_rows((), piece, piece.shape[:stacked]))


def _unstack(placements: tuple, *, consumed: bool):
    """The program `HeldForm.whole` takes its stacked runs back onto their layers by, at `placements`,
    their stacked arrays donated where `consumed`: the one its unstack compiled ahead compiles."""
    return program(_layered_entries, static_argnums=0, out_shardings=placements,
                   donate_argnums=(1,) if consumed else ())


def _stacked_ahead(count: int, row_shape: tuple[int, ...], dtype, row_sharding: NamedSharding,
                   within: tuple[int, ...], piece_sharding: NamedSharding) -> None:
    """Compile a stage piece's restore restack (`banks.restack`) ahead, off the step, so a resume finds it in
    the persistent compilation cache (`compile_ahead`)."""
    from dew.checkpoints._state_trees import compile_ahead
    from dew.inference.banks import restack

    abstract = [jax.ShapeDtypeStruct(row_shape, dtype, sharding=row_sharding)] * count
    key = ("stage-restack", count, row_shape, np.dtype(dtype), row_sharding, within, piece_sharding)
    compile_ahead(key, lambda: restack(piece_sharding, donated=True), abstract,
                  what="a stage-local restore stack", leading=(1, *within))


def _layered_entries(sites: tuple[DecoderBank, ...], stacked: tuple[Mapping, ...]) -> tuple[dict, ...]:
    return tuple(site.view.layer_form({"stages": held}, _layer_rows)
                 for site, held in zip(sites, stacked, strict=True))


@dataclasses.dataclass(frozen=True)
class GatheredLeaf:
    """A gathered read, the extra elements per device and the gradient it keeps until the last pass."""
    path: tuple[str, ...]
    shape: tuple[int, ...]
    extra: int
    itemsize: int
    summed: bool


@dataclasses.dataclass(frozen=True)
class GatheredLoop:
    root: tuple[str, ...]
    span: tuple[int, int]
    leaves: tuple[GatheredLeaf, ...]


def gathering_planned[L, E](objective: Objective[L, E], variables: Variables, mesh: Mesh, *,
                             layout: Layout | None = None, token_axes: Sequence[str] = ()
                             ) -> GatheredLoop | None:
    """The loop's FSDP reads, if any grows on this mesh. Before placement, use the run's layout
    on the draw. During fit search, read the shardings already on the candidate. An independent
    stack in another part of the objective has no bearing on the choice."""
    from dew.nn.backbones.layer_names import stacks_run
    from dew.nn.backbones.loop_gathering import gathered_axes, gathered_passes, stream_axes
    from dew.nn.protocols import Looped
    from dew.training.narrow import dict_keys, stored_root

    looped = objective.looped(variables)
    if looped is None:
        return None
    decoder, store = looped
    if (not isinstance(decoder, Looped) or decoder.loop is None or not decoder.loop.planned_read
            or decoder.loop.steps < 2 or stacks_run(store.get("params", {}))):
        return None
    span = gathered_passes(decoder, store, mesh, planned=True)
    if span is None:
        return None
    root = stored_root(variables, store) or ()
    with objective.boxes(), stored_at(*root):
        if layout is not None:
            from dew.distributed.placement import placed_shapes

            token_axes = stream_axes(layout.axis_rules)
            placed = placed_shapes(variables, layout.shardings(mesh, variables))
            # An objective can omit subtrees even at the same root, such as a distillation's
            # feature projections beside the student.
            selected = objective.looped(placed)
            if selected is None:
                return None
            decoder, store = selected
        from dew.mesh import STATE_AXES
        from dew.nn.dense import QUANTIZATION
        from dew.nn.expert_parameters import retained_expert_axes

        dropped = gathered_axes(tuple(axis for axis in token_axes if mesh.shape.get(axis, 1) > 1))
        state_only = frozenset(a for a in STATE_AXES if mesh.shape.get(a, 1) > 1 and a not in dropped)
        entries = []
        for collection in ("params", FROZEN, QUANTIZATION):
            for path, leaf in jax.tree_util.tree_leaves_with_path(store.get(collection, {})):
                keys = dict_keys(path)
                if not decoder.gathered_reads(keys, leaf.ndim) or decoder.reads_in_place(keys, leaf.ndim):
                    continue
                full_path = tuple(jax.tree_util.DictKey(k) for k in (collection, *root)) + tuple(path)
                entries.append((full_path, keys, leaf,
                                collection == "params" and decoder.summed_reads(keys, leaf.ndim)))
        retained = retained_expert_axes(
            [(full_path, leaf.shape,
              leaf.sharding.spec if isinstance(leaf.sharding, NamedSharding)
              else jax.sharding.PartitionSpec(), summed)
             for full_path, _, leaf, summed in entries],
            mesh, dropped)
        reads = []
        for (_, keys, leaf, summed), owned in zip(entries, retained, strict=True):
            if isinstance(leaf.sharding, NamedSharding):
                spec = leaf.sharding.spec
                dropped_for = (dropped - owned.owned) | (state_only - owned.owned) | owned.release
                kept = kept_axes(spec, lambda axis, _d=dropped_for: axis not in _d)
                held = NamedSharding(mesh, kept).shard_shape(leaf.shape)
                local = NamedSharding(mesh, spec).shard_shape(leaf.shape)
            else:
                held = local = leaf.shape
            reads.append(GatheredLeaf(keys, held, math.prod(held) - math.prod(local),
                                      leaf.dtype.itemsize, summed))
    return GatheredLoop(root, span, tuple(reads)) if any(read.extra for read in reads) else None


def whole_reading(optimizer: optax.GradientTransformation | None, shapes, local: StageLocal, *,
                  progressed: bool = False) -> list[str]:
    """Why `optimizer`'s update over a run's leaves stacked as `local` stacks them
    (`StageLocal.staged_shapes`) may compute otherwise than its update over the stored layers: none where,
    called as a commit calls it (`dew.training.transaction.optimizer_update`, handed the run's progress where
    it is `progressed`, a run bounded in examples, as the commit hands it), every leaf it returns, its
    update's and its state's, is of the stacked layers' shapes and, row by row, the same expression of its
    row's leaves over the stack as over each layer (`_expressions`), as optax's moments, decay, rates and
    schedules are, M3's products batched on the rows, and a clip by the global norm, its layers' sum (rows
    3995, 4035, 4036). A reduction or a product across a stacked leaf's layers, a call it cannot see into, a
    QK-Clip's read of the forward's maxima, or a choice its build makes otherwise over a stacked tree (a mask
    by rank, a tree of the layers' paths) is named, and keeps every layer whole: LAMB's trust ratio,
    Adafactor's factored moments. None for Dew's own optimizers (None), which read a stacked leaf as its
    layers, and for a run with no stacked site."""
    from dew.gauss_newton import solves_equations
    from dew.optim import clips_qk
    from dew.training.transaction import optimizer_update

    if optimizer is None or not local.sites:
        return []
    with local.held():
        layer_params = local.tables.under(("params",)).trimmed(shapes["params"])
        layer_state = jax.eval_shape(optimizer.init, layer_params)
        if solves_equations(layer_state):
            # Its update is a solve of the step's system over every parameter at once (`dew.gauss_newton`),
            # read from the statistics the step hands it, not its gradient a layer at a time.
            return ["a Gauss-Newton solve, over every parameter at once"]
        if clips_qk(layer_state):
            return ["a QK-Clip, which reads the attention maxima its forward reports for each layer"]
        params = local.staged_shapes({"params": layer_params})["params"]
        try:
            built = jax.eval_shape(optimizer.init, params)
            # A mask can split the optimizer's mirrors even where its parameters stack.
            state = local.staged_shapes(layer_state)
        except ValueError:
            return ["a transformation whose parameter or optimizer tree differs across layers"]
        if _schema(built) != _schema(state):
            return ["a transformation whose build reads its tree's shapes, deciding otherwise when stacked"]
        held_leaves = len(jax.tree.leaves((layer_params, layer_state, layer_params)))
        places = jax.tree.unflatten(jax.tree.structure((layer_params, layer_state, layer_params)),
                                    range(held_leaves))
        inputs = jax.tree.leaves((local.staged({"params": places[0]}, _row_places)["params"],
                                  local.staged(places[1], _row_places),
                                  local.staged({"params": places[2]}, _row_places)["params"]))
        # The run's progress, where its commit hands one, an input of both programs, as the commit hands it:
        # a run bounded in examples hands an update taking extra arguments its progress, which an update
        # on the run's progress reads (`optim_schedules`), and any other run none.
        clock = ((jax.ShapeDtypeStruct((), jnp.float32),)
                 if progressed and isinstance(optimizer, optax.GradientTransformationExtraArgs) else ())

        def update(gradient, opt_state, held, *progress):
            # As a commit calls it, handed no attention maxima (no QK-Clip, above).
            return optimizer_update(optimizer, gradient, opt_state, held,
                                    progress=progress[0] if progress else None)

        returned = jax.eval_shape(update, layer_params, layer_state, layer_params, *clock)
        made = jax.tree.unflatten(jax.tree.structure(returned), range(len(jax.tree.leaves(returned))))
        outputs = jax.tree.leaves((local.staged({"params": made[0]}, _row_places)["params"],
                                   local.staged(made[1], _row_places)))
        staged = (local.staged_shapes({"params": returned[0]})["params"], local.staged_shapes(returned[1]))
        if _schema(jax.eval_shape(update, params, state, params, *clock)) != _schema(staged):
            return ["an update whose results over the stack are not the stacked layers' shapes"]
        # The progress, the layer program's last input, is the same input of the stacked one.
        given = [*inputs, *range(held_leaves, held_leaves + len(clock))]
        return _expressions(jax.make_jaxpr(update)(layer_params, layer_state, layer_params, *clock),
                            jax.make_jaxpr(update)(params, state, params, *clock), given, outputs)


def _schema(tree) -> tuple:
    """`tree`'s structure and each leaf's shape and dtype."""
    return jax.tree.structure(tree), tuple((leaf.shape, leaf.dtype) for leaf in jax.tree.leaves(tree))


@dataclasses.dataclass(frozen=True)
class _Rows:
    """A stacked leaf's rows, by their places among the layer tree's leaves, stage-major (`staged`), over
    its `lead` leading axes."""

    places: tuple[int, ...]
    lead: int


def _row_places(rows, shape) -> _Rows:
    return _Rows(tuple(rows), len(shape))


def _expressions(layered, stacked, inputs: Sequence, outputs: Sequence) -> list[str]:
    """Where the program `stacked`, over the leaves `inputs` (each a layer program input's place, or the
    `_Rows` it stacks), computes any of its `outputs` (each likewise) otherwise than `layered` computes
    each row: an output is the same expression of the inputs, row by row, where both programs, their
    calls inlined (`dew.training.staging.flattened`), compute it by the same equations of the same
    primitives, parameters and constants over the same inputs' rows (`_Numbering`). An equation of the
    stack reads each row as its layer's does where it holds the rows on its leading axes and its
    parameters are the layer's over them (`_row_form`): an entrywise one, a product, a reduction, a
    transpose, a reshape or a broadcast of each row. A sum over every axis of a stack is the sum of its
    rows', and a scalar's sums of non-negative floating terms are one sum whatever their order
    (`_Numbering.summed`), as a clip by the global norm forms it: the two programs' sums then round
    within one bound of the exact sum, though not to one value, so a comparison after them may decide
    otherwise at its threshold (the admission row 4036 asked for, a global-norm clip stage-local). Row
    r of a stack of n rows is read against row r of every stacked input of n rows; a stack of another
    count is no row's. A program that acts beside what it returns (an effect: a callback's read of a whole
    stack, or of a layer's own leaf), the layer's or the stack's, is compared by no result, wherever it
    acts."""
    from dew.training.staging import flattened

    if layered.jaxpr.effects or stacked.jaxpr.effects:
        # Either program's: an effect over a layer's leaf the stack reads otherwise is no row of it either.
        return ["it acts beside what it returns (a callback), which no result compares and a stage holding "
                "its own layers would act on otherwise"]
    numbering = _Numbering()
    lay_equations, lay_results = flattened(layered.jaxpr, layered.jaxpr.invars, layered.consts)
    stack_equations, stack_results = flattened(stacked.jaxpr, stacked.jaxpr.invars, stacked.consts)
    lay = numbering.program(lay_equations, {var: numbering.number(("input", place))
                                            for place, var in enumerate(layered.jaxpr.invars)}, {})
    named = {var: tuple(numbering.number(("input", place)) for place in given.places)
             if isinstance(given, _Rows) else numbering.number(("input", given))
             for var, given in zip(stacked.jaxpr.invars, inputs, strict=True)}
    leads = {var: given.lead for var, given in zip(stacked.jaxpr.invars, inputs, strict=True)
             if isinstance(given, _Rows)}
    stack = numbering.program(stack_equations, named, leads)
    refusals = []
    for output, returned in zip(outputs, stack_results, strict=True):
        places = output.places if isinstance(output, _Rows) else (output,)
        rows = _rows_of(numbering.read(stack, returned), output, leads.get(returned), numbering.uniform)
        if rows is None or any(row != numbering.read(lay, lay_results[place])
                               for row, place in zip(rows, places, strict=True)):
            refusals.append(f"its output {places[0]} computes its layer otherwise over the stack, or by no "
                            "expression of its layer")
    return refusals


def _rows_of(number, output, lead: int | None, uniform: set[int]) -> tuple | None:
    """Each row's number of a result the stacked program numbered `number`, returned as `output`: a
    stack's rows on the leading axes `output` holds them on; one number of no stack, each row's only where
    it is one value at every entry (`uniform`, a scalar's broadcast); None where the two disagree."""
    if not isinstance(output, _Rows):
        return None if isinstance(number, tuple) or number is None else (number,)
    if not isinstance(number, tuple):
        return None if number not in uniform else (number,) * len(output.places)
    if len(number) != len(output.places) or lead != output.lead:
        return None
    return number


def _keyed(value) -> Hashable:
    """An equation's parameters, or a literal's value, as `_Numbering` keys them: one key wherever they
    compute alike in this process (`rime.canonical_parameter_key`, `own=False` so live device arrays keep
    process-local identity without D2H), a part it cannot digest by itself."""
    digest, held = _rime.canonical_parameter_key(value, domain="dew.stages.v1", own=False)
    return digest, tuple(map(Same, held))


class _Numbering:
    """Numbers for expressions, one an expression however often it is formed: an input, a constant, or an
    equation's result over numbered operands (`_expressions`), keyed by the primitive and its parameters
    (`_keyed`); a stack's value numbered row by row, a tuple of its rows' numbers."""

    def __init__(self):
        self.numbers: dict[Hashable, int] = {}
        self.sums: dict[int, tuple[int, int, int]] = {}
        self.words: dict[int, tuple[int, int]] = {}
        """Each summed term's two words, drawn at random for this numbering once its programs are traced
        (`summed`)."""
        self.nonnegative: set[int] = set()
        """The numbers of values no entry of which is negative: squares, magnitudes, their sums and roots,
        whose sums reassociated round within the same bound in any order (no cancellation), so their
        order is no part of their expression (`summed`)."""
        self.uniform: set[int] = set()
        """The numbers of a scalar's broadcasts, a value the same at every entry, so the same in each row of
        a stack of its shape."""

    def number(self, key: Hashable) -> int:
        return self.numbers.setdefault(key, len(self.numbers))

    def summed(self, terms: Sequence[int]) -> int:
        """The number of the sum of `terms`, each non-negative (`nonnegative`), each sum among them read as
        its own terms, in any order: the multiset of its terms, named by its count of terms and two exact
        sums of each term's two words times its multiplicity, a few integers a sum however many terms it
        holds, so no sum keeps its prefixes. The words are drawn at random, 64 bits each, once the programs
        are traced (`words`): two distinct multisets differ in some term's multiplicity, and the one value
        of that term's word that would make their sums agree, the rest drawn, is a 2**-64 chance a word,
        so whatever the programs compute, two sums are named alike unequal with a 2**-128 chance. A word
        fixed by its term, or a sum kept modulo a power of two, a program could reach a collision of
        (doubling a sum 64 times empties it modulo 2**64)."""
        first = second = count = 0
        for term in terms:
            held = self.sums.get(term)
            if held is None:
                held = (*self.words.setdefault(term, (secrets.randbits(64), secrets.randbits(64))), 1)
            first, second, count = first + held[0], second + held[1], count + held[2]
        total = self.number(("sum", first, second, count))
        self.sums[total] = (first, second, count)
        self.nonnegative.add(total)
        return total

    def read(self, numbers: dict, value) -> int | tuple[int, ...] | None:
        """`value`'s number among a program's `numbers` (`program`): a literal's of its own."""
        if isinstance(value, jcore.Literal):
            number = self.number(("literal", str(value.aval), _keyed(value.val)))
            held = np.asarray(value.val)
            if held.dtype.kind == "f" and bool(np.all(held >= 0)):
                # A literal with no negative entry, a sum's starting zero among them (`summed`).
                self.nonnegative.add(number)
            return number
        return numbers.get(value)

    def equation(self, equation, params: Mapping, operands: Sequence, shapes: Sequence) -> list[int]:
        """The numbers of `equation`'s results over `operands` of `shapes` under `params`: an entry of a
        scalar's broadcast is the scalar, whatever shape it fills; an entrywise result's entry is its
        operands' entries'; any other's reads its operands' shapes too. A scalar's sum of scalars is one
        sum of their terms (`summed`)."""
        primitive = equation.primitive
        spread = primitive is jax.lax.broadcast_in_dim_p and tuple(shapes[0]) == ()
        if primitive is jax.lax.add_p and all(tuple(shape) == () for shape in shapes) and all(
                operand in self.nonnegative for operand in operands):
            return [self.summed(operands)]
        keyed = _keyed({key: setting for key, setting in params.items() if not (spread and key in _SHAPED)})
        # An entrywise result over operands of one shape, or scalars, reads no shape; one that broadcasts
        # an operand's axes of one entry reads which.
        mapped = programs.entrywise(primitive)
        free = spread or (mapped and len({tuple(shape) for shape in shapes} - {()}) <= 1)
        read = () if free else tuple(map(tuple, shapes))
        made = [self.number((equation.primitive, keyed, tuple(operands), read, index))
                for index in range(len(equation.outvars))]
        # A scalar's broadcast, and an entrywise result of such broadcasts and scalars, is one value at every
        # entry.
        uniform = all(operand in self.uniform or tuple(shape) == ()
                      for operand, shape in zip(operands, shapes, strict=True))
        if spread or (free and mapped and uniform):
            self.uniform.update(made)
        if _keeps_sign(equation, params, operands, self.nonnegative):
            self.nonnegative.update(made)
        return made

    def program(self, equations, named: dict, leads: dict) -> dict:
        """Each value of `equations` over the inputs `named` to its expression's number, in program order, a
        stack's its rows' numbers, its leading axes of rows in `leads`, which this extends by each stack it
        makes; a value that reads a stack otherwise than row by row (`made`) has none."""
        numbers = dict(named)
        for equation in equations:
            operands = [self.read(numbers, operand) for operand in equation.invars]
            if any(operand is None for operand in operands):
                continue
            made = self.made(equation, operands, [leads.get(operand) if isinstance(number, tuple) else None
                                                   for operand, number in zip(equation.invars, operands,
                                                                              strict=True)])
            if made is None:
                continue
            for out, (number, lead) in zip(equation.outvars, made, strict=True):
                numbers[out] = number
                if lead is not None:
                    leads[out] = lead
        return numbers

    def made(self, equation, operands: list, leads: list) -> list[tuple] | None:
        """`equation`'s results over numbered `operands` (a stack's held on its `leads`), each its number
        and the leading axes of rows of a stack it makes: a loop or a branch read through its programs
        (`inlined`); a stack's rows moved whole (`_moved`); an equation of no stack as it is; and one over
        a stack row by row (`_row_form`), or a sum over every axis of one (`_full_sum`). None where a row
        reads another."""
        if equation.primitive in (jax.lax.scan_p, jax.lax.cond_p):
            return self.inlined(equation, operands, leads)
        moved = _moved(equation, operands, leads)
        if moved is not None:
            return [moved]
        stacked = [index for index, operand in enumerate(operands) if isinstance(operand, tuple)]
        shapes = [operand.aval.shape for operand in equation.invars]
        if not stacked:
            return [(number, None) for number in self.equation(equation, equation.params, operands, shapes)]
        if len({(len(operands[index]), leads[index]) for index in stacked}) != 1:
            return None
        count, held = len(operands[stacked[0]]), leads[stacked[0]]
        whole = tuple(shapes[stacked[0]])
        mapped = programs.entrywise(equation.primitive)
        for index, operand in enumerate(operands):
            if index in stacked or not mapped or tuple(shapes[index]) != whole:
                continue
            # An entrywise equation's operand of no stack of a stack's shape: each row's the same where it
            # is a scalar's broadcast; any other's is read whole beside each row, a key no layer's
            # expression holds (its shape among the key's).
            if operand in self.uniform:
                operands[index] = (operand,) * count
                stacked.append(index)
        row_shapes = [shape[held:] if index in stacked else shape for index, shape in enumerate(shapes)]
        every = _full_sum(equation, held)
        if every is not None and all(row in self.nonnegative for row in operands[0]):
            # A sum over every axis of a stack of no negative entry: the sum of each row's sum over its own
            # axes, in any order (`summed`).
            return [(self.summed([self.equation(equation, every, [operands[0][row]], row_shapes)[0]
                                  for row in range(count)]), None)]
        form = _row_form(equation, held, set(stacked), shapes)
        if form is None:
            return None
        by_row = [self.equation(equation, form, [operand[row] if isinstance(operand, tuple) else operand
                                                 for operand in operands], row_shapes)
                  for row in range(count)]
        return [(tuple(made[index] for made in by_row), held) for index in range(len(equation.outvars))]

    def inlined(self, equation, operands: list, leads: list) -> list[tuple] | None:
        """A loop's (`scan`) or a branch's (`cond`) results read through its programs over `operands`: a loop
        transfers its carry through the same body until it repeats or runs out of steps. Each branch's
        results are one where they agree, else the branch's choice among
        them, row by row of a stack. A loop that scans a stack along its rows' first axis (`lax.map` over
        layers, `batch_size` rows a step where the rows lie over two axes) reads its next rows at each step
        (`_step_rows`), its stacked results the rows again."""
        from dew.training.staging import flattened

        def run(inputs, body, returned, values: list, held: list) -> list[tuple] | None:
            inner = {var: lead for var, lead in zip(inputs, held, strict=True)
                     if lead is not None}
            numbers = self.program(body, dict(zip(inputs, values, strict=True)), inner)
            out = [self.read(numbers, value) for value in returned]
            if any(number is None for number in out):
                return None
            return [(number, inner.get(value) if isinstance(number, tuple) else None)
                    for number, value in zip(out, returned, strict=True)]

        params = equation.params
        if equation.primitive is jax.lax.scan_p:
            consts, carries = scan_counts(equation)
            length = params["length"]
            scanned, along = operands[consts + carries:], leads[consts + carries:]
            # A stack scanned along its rows' first axis (`lax.map` over layers, `batch_size` rows a step
            # where its rows lie over two axes): each step its next rows, a stack of the rest of its rows'
            # axes or one row, the loop as long as that axis.
            closed = scan_body(equation)
            inputs = closed.jaxpr.invars
            body, returned = flattened(closed.jaxpr, inputs, closed.consts)
            carry = list(zip(operands[consts:consts + carries], leads[consts:consts + carries], strict=True))
            steps: list[list[tuple]] = []
            order = range(length - 1, -1, -1) if params["reverse"] else range(length)
            seen: dict[tuple, int] = {}
            for at, step in enumerate(order):
                # Without a sliced input the carry determines the whole transfer. Once it repeats, the
                # remaining outputs repeat in the same period, and only the tail can change the carry.
                if not scanned:
                    start = seen.setdefault(tuple(carry), at)
                    if start != at:
                        cycles, tail = divmod(length - at, at - start)
                        # The keys are the distinct incoming carries in visit order.
                        carry = list(tuple(seen)[start + tail])
                        if steps:
                            steps.extend(steps[start:] * cycles + steps[start:start + tail])
                        break
                sliced = [_step_rows(value, lead, step, length) if isinstance(value, tuple)
                          else (self.number(("scanned", value, step)), None)
                          for value, lead in zip(scanned, along, strict=True)]
                values = [*operands[:consts], *(number for number, _ in carry),
                          *(number for number, _ in sliced)]
                held = [*leads[:consts], *(lead for _, lead in carry), *(lead for _, lead in sliced)]
                out = run(inputs, body, returned, values, held)
                if out is None:
                    return None
                carry = out[:carries]
                if len(out) > carries:
                    steps.append(out[carries:])
            if params["reverse"]:
                steps.reverse()
            stacked = []
            for index in range(len(equation.outvars) - carries):
                each = [step[index] for step in steps]
                if not any(isinstance(value, tuple) for value in scanned):
                    if any(isinstance(number, tuple) for number, _ in each):
                        # A stack a step makes of what it carries, on an axis of steps ahead of its rows'.
                        return None
                    # A loop's stacked results, its steps' on a new axis ahead, keyed by their shapes too.
                    shape = tuple(equation.outvars[carries + index].aval.shape)
                    named = self.number(("stacked steps", shape, tuple(number for number, _ in each)))
                    stacked.append((named, None))
                    continue
                # Over a stack scanned along its rows, each step's rows again, on one more axis of rows.
                leads_of = {lead for _, lead in each}
                if len(leads_of) != 1:
                    return None
                lead = leads_of.pop()
                stacked.append((tuple(row for number, _ in each
                                      for row in (number if isinstance(number, tuple) else (number,))),
                                1 if lead is None else lead + 1))
            return [*carry, *stacked]
        index, *given = operands
        if isinstance(index, tuple):
            return None
        ran = [run(branch.jaxpr.invars, *flattened(branch.jaxpr, branch.jaxpr.invars, branch.consts),
                   given, leads[1:]) for branch in branches(equation)]
        if any(branch is None for branch in ran):
            return None
        chosen = []
        for outs in zip(*ran, strict=True):
            if len(set(outs)) == 1:
                chosen.append(outs[0])
            elif all(not isinstance(number, tuple) for number, _ in outs):
                chosen.append((self.number(("branch", index, tuple(number for number, _ in outs))), None))
            else:
                # A branch's stack against another's value of no stack, the same each row (a scalar's
                # broadcast), row by row; stacks of other rows than each other's are no branch's choice.
                shapes = {(len(number), lead) for number, lead in outs if isinstance(number, tuple)}
                if len(shapes) != 1:
                    return None
                count, lead = shapes.pop()
                each = [number if isinstance(number, tuple) else (number,) * count for number, _ in outs]
                rows = zip(*each, strict=True)
                chosen.append((tuple(self.number(("branch", index, row)) for row in rows), lead))
        return chosen


def _keeps_sign(equation, params: Mapping, operands: Sequence,
                nonnegative: set[int]) -> bool:
    """Whether `equation` under `params` over `operands` makes no negative entry, its operands and
    results all real floating point (an integer's magnitude or square can overflow negative, a
    complex square is no ordering at all): a square (`x * x`, `square`, an even integer power), a
    magnitude, an exponential, or a sum, product, maximum, quotient, root or floating conversion of
    values that make none."""
    values = [*equation.invars, *equation.outvars]
    if not all(jnp.issubdtype(value.aval.dtype, jnp.floating) for value in values):
        return False
    primitive = equation.primitive
    if primitive in (jax.lax.abs_p, jax.lax.exp_p, jax.lax.square_p) or (
            primitive is jax.lax.mul_p and len(operands) == 2 and operands[0] == operands[1]):
        return True
    if primitive is jax.lax.integer_pow_p and params.get("y", 1) % 2 == 0:
        return True
    kept = (jax.lax.add_p, jax.lax.mul_p, jax.lax.div_p, jax.lax.max_p, jax.lax.sqrt_p, jax.lax.rsqrt_p,
            jax.lax.reduce_sum_p, jax.lax.reduce_max_p, jax.lax.convert_element_type_p,
            jax.lax.broadcast_in_dim_p, jax.lax.reshape_p, jax.lax.squeeze_p)
    return primitive in kept and all(operand in nonnegative for operand in operands)


def _step_rows(rows: tuple, lead: int, step: int, length: int) -> tuple:
    """The rows a loop of `length` steps scanning a stack of `rows` over its first `lead` axes reads at
    `step`: its `step`th share of them, a stack over the rest of those axes, one row where they were one."""
    share = len(rows) // length
    taken = rows[step * share:(step + 1) * share]
    return (taken[0], None) if lead == 1 else (taken, lead - 1)


def _moved(equation, operands: list, leads: list) -> tuple | None:
    """Recognize movements of complete rows, including M3's joined matrices.
    Leading singleton axes preserve their order. Multiple replicas would interleave them."""
    primitive, params = equation.primitive, equation.params
    if primitive not in (jax.lax.reshape_p, jax.lax.squeeze_p, jax.lax.slice_p, jax.lax.concatenate_p):
        return None
    shape = tuple(equation.invars[0].aval.shape)
    number, lead = operands[0], leads[0]
    out = tuple(equation.outvars[0].aval.shape)
    if primitive in (jax.lax.reshape_p, jax.lax.squeeze_p):
        if primitive is jax.lax.reshape_p and params.get("dimensions") is not None:
            return None
        held = 0 if lead is None else lead
        row = shape[held:]
        if len(out) < len(row) or (row and out[len(out) - len(row):] != row):
            return None
        rows = out[:len(out) - len(row)]
        count = 1 if lead is None else len(number)
        if math.prod(rows) != count or (primitive is jax.lax.squeeze_p and rows):
            return None
        if not rows:
            # One row, its value again.
            return (number[0], None) if isinstance(number, tuple) else None
        return ((number,) if lead is None else number), len(rows)
    if lead is None:
        return None
    if primitive is jax.lax.slice_p:
        strides = params["strides"]
        if strides is not None and any(stride != 1 for stride in strides):
            return None
        start, limit = params["start_indices"], params["limit_indices"]
        cuts = [i for i, size in enumerate(shape) if start[i] or limit[i] != size]
        if not cuts:
            return number, lead
        axis = cuts[0]
        if len(cuts) == 1 and axis < lead and math.prod(shape[:axis]) == 1:
            inner = math.prod(shape[axis + 1:lead])
            return number[start[axis] * inner:limit[axis] * inner], lead
    if primitive is jax.lax.concatenate_p:
        axis = params["dimension"]
        if axis < lead and math.prod(shape[:axis]) == 1 and all(depth == lead for depth in leads):
            return tuple(row for operand in operands for row in operand), lead
    return None


_SHAPED = frozenset({"shape", "broadcast_dimensions", "sharding"})
"""A scalar's broadcast's parameters that name the shape it fills, which a stacked leaf's holds more of."""


def _shifted(axes, held: int) -> tuple[int, ...] | None:
    """`axes` of a stack held on `held` leading axes as a row's, None where one is a row's own."""
    if any(axis < held for axis in axes):
        return None
    return tuple(int(axis) - held for axis in axes)


def _full_sum(equation, held: int) -> Mapping | None:
    """A sum of a stack over every axis (`reduce_sum`), as each row's sum over its own axes's parameters;
    None for any other equation."""
    if equation.primitive is not jax.lax.reduce_sum_p:
        return None
    rank = len(equation.invars[0].aval.shape)
    if tuple(sorted(equation.params["axes"])) != tuple(range(rank)):
        return None
    return {**equation.params, "axes": tuple(range(rank - held))}


def _row_form(equation, held: int, stacked: set[int], shapes: Sequence) -> Mapping | None:
    """`equation`'s parameters as one of its rows reads them, its stacked operands' (`stacked`) rows on their
    `held` leading axes and its results' too: an entrywise one over operands of its result's shape or
    scalars; a broadcast, a reshape, a transpose or a pad that keeps the rows' axes leading; a reduction,
    a cumulative one, a squeeze, an expansion or a concatenation along a row's own axes; a product of rows
    batched on their leading axes, or of a stack's rows and one operand of no stack. None where a row
    reads another, or the rows leave their leading axes."""
    primitive, params = equation.primitive, dict(equation.params)
    out = equation.outvars[0].aval.shape
    rows = shapes[next(iter(stacked))][:held]
    if tuple(out[:held]) != tuple(rows):
        return None
    if programs.entrywise(primitive):
        # Each operand of its result's shape, a scalar, or of one entry along an axis it broadcasts.
        fits = all(tuple(shape) == () or (len(shape) == len(out) and all(
            size in (whole, 1) for size, whole in zip(shape, out, strict=True))) for shape in shapes)
        return params if fits else None
    if primitive is jax.lax.broadcast_in_dim_p:
        dims = tuple(params["broadcast_dimensions"])
        if dims[:held] != tuple(range(held)):
            return None
        return {**params, "shape": tuple(params["shape"])[held:],
                "broadcast_dimensions": _shifted(dims[held:], held)}
    if primitive is jax.lax.reshape_p:
        if params.get("dimensions") is not None:
            return None
        return {**params, "new_sizes": tuple(params["new_sizes"])[held:]}
    if primitive is jax.lax.transpose_p:
        order = tuple(params["permutation"])
        if order[:held] != tuple(range(held)):
            return None
        return {**params, "permutation": _shifted(order[held:], held)}
    for key in ("axes", "dimensions"):
        if key in params and _along(primitive):
            moved = _shifted(tuple(params[key]), held)
            return None if moved is None else {**params, key: moved}
    if primitive is jax.lax.concatenate_p and stacked != set(range(len(shapes))):
        return None
    for key in ("axis", "dimension"):
        if key in params and _along(primitive):
            moved = _shifted((params[key],), held)
            return None if moved is None else {**params, key: moved[0]}
    if primitive is jax.lax.pad_p:
        config = tuple(params["padding_config"])
        if stacked != {0} or any(tuple(int(edge) for edge in axis) != (0, 0, 0) for axis in config[:held]):
            return None
        return {**params, "padding_config": config[held:]}
    if primitive is jax.lax.slice_p:
        starts, limits = tuple(params["start_indices"]), tuple(params["limit_indices"])
        strides = None if params["strides"] is None else tuple(params["strides"])
        if (stacked != {0} or starts[:held] != (0,) * held or limits[:held] != tuple(rows)
                or (strides is not None and strides[:held] != (1,) * held)):
            return None
        return {**params, "start_indices": starts[held:], "limit_indices": limits[held:],
                "strides": None if strides is None else strides[held:]}
    if primitive is jax.lax.dot_general_p:
        (lhs_c, rhs_c), (lhs_b, rhs_b) = params["dimension_numbers"]
        if stacked == {0, 1}:
            if tuple(lhs_b[:held]) != tuple(range(held)) or tuple(rhs_b[:held]) != tuple(range(held)):
                return None
            numbers = ((_shifted(lhs_c, held), _shifted(rhs_c, held)),
                       (_shifted(lhs_b[held:], held), _shifted(rhs_b[held:], held)))
        elif stacked == {0} and not lhs_b and not rhs_b and _shifted(lhs_c, held) is not None:
            numbers = ((_shifted(lhs_c, held), tuple(rhs_c)), ((), ()))
        else:
            return None
        return {**params, "dimension_numbers": numbers}
    return None


def _along(primitive) -> bool:
    """Whether `primitive` runs along axes its parameters name, which a row reads where none is a row's own:
    a reduction, a cumulative one, a squeeze or a concatenation."""
    return reduction(primitive) or cumulative(primitive) or primitive in (jax.lax.squeeze_p,
                                                                          jax.lax.concatenate_p)
