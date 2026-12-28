"""An accelerator realization over immutable banks of a CPU-owned state.

Only objective evaluation and its pullback cross this boundary. The optimizer,
accumulation and checkpoint trees retain their original logical leaf identities.
Each snapshot bank is assembled and transferred before the next is built; no
whole parameter tree is ever materialized on the accelerator.

The CPU owns what moves. A leaf the objective's trainable filter froze never
changes, so the state holds it where a realization reads it (`resident`):
a layer's leaf in the pinned host memory its bank streams from, anything
outside the stack in the accelerator's own memory. Its snapshot is itself,
one array for the whole run, and the per-step copy is of the moving leaves
alone. A scanned run stacks its frozen rows once, the first step that reads
them, and keeps that bank for as long as the rows it was built from stay.

The pullback is over the moving leaves alone. A resident leaf, or a bank
stacked from resident rows only, enters the objective as a value the vjp
does not differentiate, the way the resident transaction passes `frozen`:
the forward keeps nothing for a cotangent no optimizer reads, and the
cotangent of a frozen row is never traced rather than dropped after the
fact. What the backward needs of a resident bank is the bank itself, read
from where it sits.
"""
from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from flax.traverse_util import flatten_dict, unflatten_dict
from jax.sharding import AbstractMesh, Mesh, NamedSharding, PartitionSpec as P

from dew.batch import FROZEN, PROBES, Variables, at_path, merge, placed_at, select, thaw
from dew.distributed.batches import batch_shardings
from dew.distributed.host import transfer
from dew.distributed.placement import placed_shapes
from dew.inference.banks import (
    assembled,
    bank_sharding,
    bank_sites,
    banked,
    banked_placement,
    entry_tree,
    in_namespace,
    logical,
    narrowed,
    one_layer,
    placed_stack,
    without_banks,
)
from dew.nn.backbones.decoder_stack import LAYER_ROWS, DecoderBank, rowed
from dew.nn.backbones.layer_names import holds_banks, layer_index
from dew.nn.inspection import unscaled, unscaling
from dew.nn.kernels.options import Option, abstract_signature, owned_program, program
from dew.objectives.drawn import held_traced, held_untraced
from dew.training.memory import at_effort, compiled_if_it_fits, step_options
from dew.training.transaction import Realization, discovered_probes, placed_as_rows, refuse_unread_probes

if TYPE_CHECKING:
    from dew.batch import Batch
    from dew.data.pipeline import DeviceStep
    from dew.distributed.placement import Placement
    from dew.state import TrainState
    from dew.training.stages import StageLocal

BANK_MEMORY = "pinned_host"
"""Where a layer's bank sits beside the accelerator: the stack fetches one
layer of it at a time as it reaches it (`run_stack`). The CPU backend has
the space too, so a CPU-only run exercises the same fetching loop."""


def _without_banks(variables, sites):
    """`variables` without the banks the stacks of `sites` store, at every root (`without_banks`)."""
    return {**without_banks(variables, _own(sites)),
            **{collection: _without_banks(variables[collection], _within(sites, collection))
               for collection in _nested(sites) if collection in variables}}


def _in_stack(path: tuple[str, ...], sites) -> bool:
    """Whether a `params`-relative leaf path is one of a declared stack's layers."""
    return any(path[:len(site.namespace)] == site.namespace
               and len(path) > len(site.namespace)
               and layer_index(path[len(site.namespace)]) is not None
               for site in sites)


def stack_sites(objective, variables) -> tuple[DecoderBank, ...]:
    """The objective's declared layer stacks over `variables` as its model reads them, the frozen leaves
    back in `params` (`thaw`), which a host layout streams as banks: their runs end where the model's
    rows differ (`CausalTransformer.bank_sites`), so the frozen banks, the execution's snapshot and the
    model's own scan agree on every run."""
    store = thaw(variables)
    return bank_sites(objective, store) if objective.bank_sites(store) else ()


def _own(sites) -> tuple[DecoderBank, ...]:
    """The `sites` in the run's own tree, at no nested root (`DecoderBank.root`)."""
    return tuple(site for site in sites if not site.root)


def _nested(sites) -> tuple[str, ...]:
    """The collections holding a nested root's stacks of `sites`, each once."""
    return tuple(dict.fromkeys(site.root[0] for site in sites if site.root))


def _within(sites, collection: str) -> tuple[DecoderBank, ...]:
    """The `sites` below `collection`, seen from the variables it holds."""
    return tuple(dataclasses.replace(site, root=site.root[1:])
                 for site in sites if site.root[:1] == (collection,))


def _parted(rows: list[Variables]) -> tuple[list[Variables], list[Variables]]:
    """A frozen run's rows (`one_layer`'s) as the leaves every row holds, and apart, each row's others."""
    leaves = [flatten_dict(row) for row in rows]
    every = set(leaves[0]).intersection(*leaves[1:])
    return ([unflatten_dict({keys: held[keys] for keys in every}) for held in leaves],
            [unflatten_dict({keys: leaf for keys, leaf in held.items() if keys not in every})
             for held in leaves])


def frozen_trees(variables, sites):
    """The frozen trees of `variables` a host layout places beside the accelerator, each as its path, the
    tree, and the `sites` over it seen from it: the run's frozen collection, and both collections of each
    nested model that trains nothing at its root (`DecoderBank.root`), a distillation's teacher whole,
    its own frozen split (a LoRA base) beside its params. A root `variables` does not hold has none: an
    EMA averages the student alone."""
    for root in dict.fromkeys(((), *(site.root for site in sites))):
        held = tuple(dataclasses.replace(site, root=()) for site in sites if site.root == root)
        for path in ((*root, "params"), (*root, FROZEN)) if root else ((FROZEN,),):
            tree = at_path(variables, path)
            if tree is not None:
                yield path, tree, held


def unscanned(sites) -> str | None:
    """Why a host layout cannot hold the stacks `sites` in bank memory, None where it can: a stack a caller
    runs as a plain loop (`decoder_stages.banks_scanned`), whose layer fetches the compiler hoists together
    (`resident`)."""
    loops = [".".join(site.namespace) or "<root>" for site in sites if not site.scanned]
    if not loops:
        return None
    return (f"{PLAIN_LOOP}; the decoder at {', '.join(loops)} runs a plain loop (layer_scan='plain', a "
            "check's reference arm), whose layer fetches the compiler hoists together, so name no "
            "layer_scan, under which its banks scan (and set bank_layers to bound a run)")


PLAIN_LOOP = "a host layout streams a scanned stack"
"""How `unscanned`'s refusal begins, which a layout's choice says as a warning (`streaming.said`)."""


def frozen_laid(objective, variables, *, host: bool) -> tuple[tuple[tuple[str, ...], Variables, tuple], ...]:
    """The frozen trees of `variables` a placement lays out as their layers (`frozen_placement`), each its
    path, the tree and the stacks over it: a CPU-owned (`host`) run's every one (`frozen_trees`), which it
    banks beside the accelerator; any other run's collections that hold banks (a frozen model's,
    `held_banks`), which need no stack's view to read."""
    if host:
        return tuple(frozen_trees(variables, stack_sites(objective, variables)))
    return tuple(((name,), tree, ()) for name, tree in variables.items()
                 if name != "params" and holds_banks(tree))


def frozen_placement(frozen, sites, rows, accelerator: Mesh | None):
    """Where a frozen tree (`frozen_laid`) with the stacks `sites` over it sits, from `rows`, the layout's
    placement of its layers (`spread`): a CPU-owned run's beside its `accelerator`, a stack's rows in bank
    memory and a scanned run's shared rows one bank (`resident`); any other run's where the layout placed
    its layers, each bank where its first layer's would (`banked_placement`). Once placed, the tree holds
    those banks, whose leading layer axis the layout's rules do not name, and its arrays say where they
    sit."""
    leaves = jax.tree.leaves(frozen)
    if leaves and all(isinstance(leaf, jax.Array) for leaf in leaves):
        return jax.tree.map(lambda leaf: leaf.sharding, frozen)
    return banked_placement(frozen, rows) if accelerator is None else resident(rows, sites, accelerator)


def resident(placement, sites, accelerator):
    """Return where the frozen collection sits beside the accelerator.

    A stack's layers go to bank memory and the rest to device memory, each
    leaf on the shard the layout named. The leaves a scanned run holds in
    every row are placed as that run's bank, layer axis in front (`banked`).

    Only a scanned stack is placed in bank memory: its scan fetches one row
    per iteration, so the device holds one layer of the bank at a time. A
    plain loop's fetches have no order between them, so the scheduler hoists
    them all to the front and the whole stack lands on the device. That is
    the memory the layout was asked to avoid, so a stack a caller runs as a
    plain loop (`decoder_stages.banks_scanned`) is refused by name (`unscanned`)."""
    refused = unscanned(sites)
    if refused is not None:
        raise ValueError(refused)
    def leaf(path, sharding):
        keys = tuple(entry.key for entry in path)
        kind = BANK_MEMORY if _in_stack(keys, sites) else None
        return NamedSharding(accelerator, sharding.spec, memory_kind=kind)
    placed = jax.tree_util.tree_map_with_path(leaf, placement)
    return banked(placed, sites, lambda rows, path: bank_sharding(rows[0], memory_kind=BANK_MEMORY))


def _bank_shardings(placed, accelerator, count):
    """Place one bank in bank memory, layer axis in front when it stacks rows."""
    def place(sharding):
        row = NamedSharding(accelerator, sharding.spec, memory_kind=BANK_MEMORY)
        return bank_sharding(row, memory_kind=BANK_MEMORY) if count > 1 else row

    return jax.tree.map(place, placed)


def _after(device: tuple[DeviceStep, ...] | None, objective, variables, batch, execution):
    """`objective._loss` over the batch the dataset's `device` steps make of `batch`, carrying any
    post-`DeviceStep` admission verdict (`Objective.admit_device`, row 18804) outside `Aux`."""
    admitted = None
    if device is not None:
        for step in device:
            batch = step(batch)
        prior = objective.admit_device(batch) if device else None
        admitted = objective.admit_at(batch, execution.updates, prior)
    stats, aux = objective._loss(variables, batch, execution)
    return stats, (aux, admitted)


def _forward(loss, primal, frozen, store, batch, execution, scale=None, *, layout):
    """`loss` of the moving leaves `primal` beside the `frozen` ones, the
    store's other collections, the batch and the step's clock and keys, with
    its pullback. Compiled once for its objective (`HostExecution`), it hands
    back a pullback whose static part is the same program each realization,
    so `_trainable_cotangent` traces once rather than once an attempt. A step
    that watches its outputs' cotangents (`Step.watched`) differentiates its
    watched modules' probes beside the moving leaves, laid out as its model
    calls read them (`discovered_probes`), its pullback giving both, each
    probe's cotangent read unscaled by the loss `scale` the backward is
    seeded with, an argument of the program (`dew.nn.inspection.unscaled`)."""
    treedef, held = layout

    def merged(trainable):
        moved, kept = iter(trainable), iter(frozen)
        return treedef.unflatten([next(kept) if known else next(moved) for known in held])

    watched = execution.watched
    if watched is None or not watched.cotangents:
        return jax.vjp(lambda trainable: loss({**store, "params": merged(trainable)}, batch, execution),
                       primal, has_aux=True)
    probes = discovered_probes(loss, {**store, "params": merged(primal)}, batch, execution)

    def evaluate(trainable, probes):
        return loss({**store, "params": merged(trainable), PROBES: probes}, batch, execution)
    with unscaled(scale):
        stats, back, (aux, admitted) = jax.vjp(evaluate, primal, probes, has_aux=True)
    refuse_unread_probes(probes, aux)
    return stats, back, (aux, admitted)


def _probed_cotangent(back, cotangent, *, sites, paths, layout):
    """`_trainable_cotangent` of a watching step's pullback, and its probes' cotangents beside it: the
    pullback run once for both (`_forward`), as the device path runs it."""
    pulled = back(cotangent)
    return _selected(pulled[0], sites=sites, paths=paths, layout=layout), pulled[1]


def _trainable_cotangent(back, cotangent, *, sites, paths, layout):
    """Run the pullback, the unstack and the selection as one computation.

    `back` crosses this boundary as its own pytree, so the residuals are
    arguments rather than captured constants. It returns one cotangent per
    moving store leaf (`_selected`).
    """
    return _selected(back(cotangent)[0], sites=sites, paths=paths, layout=layout)


def _selected(moving, *, sites, paths, layout):
    """The pullback's cotangents of the moving store leaves (`moving`), in the store's shape: `layout` (the
    store's treedef and which of its leaves are held) puts them back, a held leaf's place empty, so a mixed
    bank's frozen rows are the dead values the compiler drops and its moving rows are selected under their
    logical paths."""
    treedef, held = layout
    cotangents = iter(moving)
    placed = treedef.unflatten([None if known else next(cotangents) for known in held])
    gradient = logical({"params": placed}, sites)["params"]
    trainable = frozenset(paths)
    return select(gradient, lambda path: path in trainable)


def spec_on(mesh: Mesh):
    """Where `HostExecution`'s moves to `mesh` place a leaf: the partition spec it has, or replicated where
    it states none (a scalar clock, a key crossing the boundary)."""
    def placement(leaf):
        sharding = getattr(leaf, "sharding", None)
        return NamedSharding(mesh, sharding.spec if isinstance(sharding, NamedSharding) else P())
    return placement


def _stack(*rows):
    """A bank of `rows`, stacked on the CPU (`HostExecution._stack_rows`)."""
    return jnp.stack(rows)


class _Abstract:
    """A realization's moves of shapes (`HostExecution.inputs`' `moved`): each leaf the shape it would
    take, placed where the move would place it (`placed_shapes`, its weak type kept, so the step's programs
    over shapes are keyed as its calls over arrays are, `OuterProgram.abstract_of`), and a bank of rows
    its stack's shape."""

    def placed(self, tree, placement):
        return placed_shapes(tree, placement, weak=True)

    def _stack_rows(self, rows, sharding):
        return jax.ShapeDtypeStruct((len(rows), *rows[0].shape), rows[0].dtype, sharding=sharding)

    def _moved(self, tree, mesh):
        return self.placed(tree, jax.tree.map(spec_on(mesh), tree))

    def rows(self, index, batch):
        return placed_as_rows(index, batch)


class _Collected(_Abstract):
    """A realization's moves of shapes within `options.collecting` (`HostExecution.collected`): as
    `_Abstract`'s, a bank's stack its program's, compiled over its rows' shapes on the CPU as a
    realization over arrays runs it (`HostExecution._stacked`)."""

    def __init__(self, execution: HostExecution):
        self.execution = execution

    def _stack_rows(self, rows, sharding):
        stacked = self.execution._stacked(*self._moved(rows, self.execution.cpu))
        return self.placed(stacked, sharding)


def on_mesh(mesh: Mesh | AbstractMesh):
    """`mesh` in context, as a program traced on it reads it: an abstract mesh (a target's devices this
    process holds none of, `generation.gpu_mesh`) as JAX's abstract mesh, a mesh of devices as `set_mesh`."""
    return jax.sharding.use_abstract_mesh(mesh) if isinstance(mesh, AbstractMesh) else jax.set_mesh(mesh)


def _already_on(tree, mesh: Mesh | AbstractMesh) -> bool:
    """Whether every leaf of `tree` already resides on (or is abstractly placed on) `mesh`."""
    leaves = jax.tree.leaves(tree)
    if not leaves:
        return False
    mesh_devices = None if isinstance(mesh, AbstractMesh) else frozenset(mesh.devices.flat)
    for leaf in leaves:
        sharding = getattr(leaf, "sharding", None)
        if sharding is None:
            return False
        if isinstance(mesh, AbstractMesh):
            if not isinstance(sharding, NamedSharding) or sharding.mesh != mesh:
                return False
        elif (mesh_devices is None or not isinstance(sharding, jax.sharding.Sharding)
              or not (frozenset(sharding.device_set) <= mesh_devices)):
            return False
    return True


@dataclasses.dataclass(frozen=True)
class HostPlan:
    """The streamed host execution `streaming.streamed` admitted, handed to `HostRun` startup so it is built
    and compiled once (row 19178), keyed by what admitted it; its prepared split batches are the
    execution's own (`HostExecution._admitted_prepares`)."""

    key: tuple
    execution: HostExecution


class HostExecution:
    """Runs one objective evaluation and its pullback on the accelerator.

    The CPU owns the state. This class places a snapshot of it on the
    accelerator, runs the loss there, and hands back a pullback. It keeps no
    state of its own between attempts.
    """
    def __init__(self, objective, layout, accelerator, cpu, sites: tuple[DecoderBank, ...],
                 device: tuple[DeviceStep, ...] = (), gathered: int | None = None, split: int = 1):
        self.objective, self.layout = objective, layout
        # The bytes its step's all-gathers combine up to (`layer_gathers`), its plan's.
        self.gathered = gathered
        self.accelerator, self.cpu = accelerator, cpu
        # The trainer's banks over the state it owns (`stack_sites`), the runs its frozen banks keep;
        # a gradient reaches the run's own stacks alone, a nested root (a teacher) training nothing.
        self.sites, self.own = sites, _own(sites)
        self.device = device
        self.split = split
        self._pre_transformed = False
        self._admitted_prepares: dict[
            object, tuple[jax.stages.Compiled, tuple[Batch, ...] | None, object]] = {}
        self.unstack = functools.partial(program(logical, static_argnames="sites"), sites=self.own)
        self._stacked = program(_stack)

    def prepare_program(self):
        """Shared `host_prepare:{split}` `OuterProgram` used by both streamed admission and `HostRun`."""
        from dew.training._candidates import prepare_split_batch

        return self.objective.program(
            f"host_prepare:{self.split}",
            functools.partial(prepare_split_batch, self.device, self.objective, split=self.split),
            holds=self.device,
        )

    def _preparation(self, batch, updates, moved):
        """The logical batch and its committed clock on the mesh that admits it."""
        return (moved.placed(batch, batch_shardings(self.accelerator, batch)),
                moved._moved(updates, self.accelerator))

    def admits_split_batch(self, batch, updates
                           ) -> tuple[bool, tuple[Batch, ...] | None, jax.ShapeDtypeStruct | None]:
        """Determine abstractly whether split preparation produces a whole-step admission
        verdict. When `admitted is None`, transforms remain inline inside
        `forward` with zero `host_prepare` compile or batch round-trip (row 19177)."""
        from dew.training._candidates import split_preparation

        if self.split <= 1 or not split_preparation(self.device, self.objective):
            self._pre_transformed = False
            return False, None, None
        with on_mesh(self.accelerator):
            args = self._preparation(batch, updates, _Abstract())
            prepared_micros, admitted = jax.eval_shape(self.prepare_program(), *args)
        needed = admitted is not None
        self._pre_transformed = needed
        return needed, (prepared_micros if needed else None), admitted

    def prepare_split(self, batch, updates, *, keep_on_device: bool = True):
        """Transform all `self.split` microbatches once on the accelerator and compute one logical step
        admission verdict before any host microbatch advances (`prepare_split_batch`, rows 18804, 19177).
        When `keep_on_device=True`, prepared microbatches stay on `self.accelerator` and only the scalar
        `admitted` verdict transfers to `self.cpu`."""
        is_abstract = isinstance(jax.tree.leaves(batch)[0], jax.ShapeDtypeStruct)
        moved = _Collected(self) if is_abstract else self
        with on_mesh(self.accelerator):
            args = self._preparation(batch, updates, moved)
            cached = self._admitted_prepares.get(abstract_signature(args))
            if cached is not None:
                executable, prepared_shapes, admitted_shape = cached
                if is_abstract:
                    prepared, admitted = prepared_shapes, admitted_shape
                else:
                    prepared, admitted = executable(*args)
            else:
                prepared, admitted = self.prepare_program()(*args)
        if keep_on_device:
            return prepared, moved._moved(admitted, self.cpu)
        return moved._moved((prepared, admitted), self.cpu)

    def forward(self, step: Mapping[str, Option]):
        """The loss and its pullback, compiled for the objective's modules as they are now, under the
        `step`'s XLA options (`step_options`): the objective owns the program, which its fit ladder
        replaces with its model. The dataset's device steps run in it, on the accelerator, before the
        loss, so it holds them (`holds`)."""
        step_device = None if self._pre_transformed else self.device
        return self.objective.program(
            "host_forward_prepared" if self._pre_transformed else "host_forward",
            functools.partial(_forward, functools.partial(_after, step_device, self.objective)),
            static_argnames=("layout",), holds=step_device or (), step=step)

    def step_options(self, variables, batch) -> dict[str, Option]:
        """The XLA options the resident step compiles under (`step_compiler_options`), which the host
        step's forward and pullback take too, so the two differ by the host boundary alone: the
        tokens each accelerator device steps of `batch`, whether the step trains next to frozen
        weights, and the accelerator's devices: the resident step's own (`memory.step_options`) on the
        accelerator's mesh, at XLA's default effort (`memory.at_effort`), since a host step's plan holds no
        place to read it again without XLA's effort, which holds more."""
        own = step_options(self.objective, batch, variables, self.accelerator, self.gathered)
        return dict(at_effort(own, pipelined=False) or {})

    def snapshot(self, variables, *, moved=None):
        """The declared stacks as banks, everything else as it is stored, each moved by `moved` (this
        execution, where None): `_Abstract()`, the shapes and placements it would hold, of `variables`'
        shapes, nothing moved, what a plan reads before the state is placed (`compiled_whole`); `_Collected`,
        those shapes with its banks' stacks compiled (`collected`).

        The frozen split is undone by reference, so a bank holds every one of
        a layer's parameter leaves and a partially frozen run does not stack
        two sparse trees of different shape. The canonical state keeps its
        own `params` and `frozen` collections; this merged view exists only
        for the duration of one realization. A frozen leaf already sits
        where the snapshot puts it, so `transfer` hands it back as it is; a
        frozen bank (`banked`) is read as the state holds it, and the rows
        stacked here are the moving ones and the frozen leaves only some
        rows hold.
        """
        if variables is None:
            return None
        moved = self if moved is None else moved
        if not self.sites:
            return moved.placed(variables, self.layout.shardings(self.accelerator, variables))
        # The layout names a leaf's axes as its module declares them, which a
        # bank's leading layer axis is not; a bank is already placed, so the
        # placement is asked about everything but the banks.
        placement = self.layout.shardings(self.accelerator, _without_banks(variables, self.sites))
        return self._assembled(variables, placement, self.sites, moved)

    @staticmethod
    def placed(tree, placement):
        """`tree` moved where `placement` places it (`transfer`)."""
        return transfer(tree, placement)

    def _assembled(self, variables, placement, sites, moved, *, frozen: bool = False):
        """`snapshot` of `variables` placed by `placement`: the stacks of `sites` in their own tree as
        banks, each nested root's (`DecoderBank.root`) assembled the same way in the collection holding
        it, a `frozen` tree's (a nested root's, which trains nothing), and everything else as it is stored,
        each moved by `moved` (`placed`, `_stack_rows`)."""
        nested, own = _nested(sites), _own(sites)
        whole, placement = thaw(variables), thaw(placement)
        weights = {"params": whole["params"]}
        places = {"params": placement["params"]}
        # Objective-owned mutable collections retain their logical paths:
        # router effects, for example, match per-layer sows to per-layer bias.
        # Only model weights adopt execution banks.
        entries = {**{collection: tree for collection, tree in whole.items()
                      if collection != "params" and collection not in nested}, **entry_tree(weights, own)}
        store = moved.placed(entries, narrowed(placement, entries))

        def bank(site, first: int, count: int, name: str):
            """A group's bank from the state: its rows stacked on the CPU into the bank's placement
            (`_stack_rows`) over the frozen bank the state holds, or its one layer placed as it is. A
            `frozen` tree's leaves only some of its rows hold (a teacher's own rows of a leaf it shares with
            its student at its other layers, `dew.objectives.distillation`) are read where they lie, a row
            each (`LAYER_ROWS`), not stacked into a second bank of them each step (row 19304)."""
            banks = in_namespace(weights, site.namespace)["params"]
            rows = [one_layer(weights, index, namespace=site.namespace)
                    for index in range(first, first + count)]
            held = {"params": banks[name]} if count > 1 and name in banks else {}
            if not any(rows):
                return held or None

            def spread(index: int, tree, layers: int):
                laid = flatten_dict(one_layer(places, index, namespace=site.namespace))
                return _bank_shardings(unflatten_dict({keys: laid[keys] for keys in flatten_dict(tree)}),
                                       self.accelerator, layers)
            if count == 1:
                return moved.placed(rows[0], spread(first, rows[0], 1))
            rows, apart = _parted(rows) if frozen else (rows, [{}] * count)
            if rows[0]:
                held = merge(held, jax.tree_util.tree_map_with_path(
                    lambda path, sharding, *leaves: moved._stack_rows(leaves, sharding),
                    spread(first, rows[0], count), *rows))
            if any(apart):
                held = {**held, LAYER_ROWS: {"params": rowed(
                    [moved.placed(row, spread(first + offset, row, 1)).get("params", {})
                     for offset, row in enumerate(apart)])}}
            return held

        return {**merge(store, assembled(own, bank)),
                **{collection: self._assembled(variables[collection], placement[collection],
                                               _within(sites, collection), moved, frozen=True)
                   for collection in nested if collection in variables}}

    def _stack_rows(self, rows, sharding):
        """Stack the rows of one bank leaf into the bank's placement.

        The stack runs on the CPU backend whatever the rows' placement: a
        moving row is the CPU's already, and a frozen row sits in the
        accelerator's pinned host memory, where a stack traced against the
        state mesh cannot reach it and a stack on the accelerator would
        materialise the whole bank in device memory, which is exactly what
        the bank's placement avoids. One bank crosses host memory at a time.
        """
        return transfer(self._stacked(*self.on_cpu(rows)), sharding)

    @staticmethod
    def _moved(tree, mesh):
        """Move `tree` to `mesh`, each leaf keeping the partition spec it has (`spec_on`)."""
        return transfer(tree, jax.tree.map(spec_on(mesh), tree))

    @staticmethod
    def rows(index, batch):
        """`index`, an entry for each of `batch`'s rows, placed as its rows are (`placed_as_rows`)."""
        return placed_as_rows(index, batch)

    def on_cpu(self, tree):
        """Move `tree` to the CPU mesh, where the state lives."""
        return self._moved(tree, self.cpu)

    def on_accelerator(self, tree):
        """Move `tree` to the accelerator mesh, where the loss runs."""
        return self._moved(tree, self.accelerator)

    def inputs(self, variables, batch, step, *, moved=None):
        """What one realization hands the accelerator (`realize`): the moving leaves of the state's snapshot
        (`snapshot`), the vjp's primal; its frozen leaves, rows and banks, the state's own arrays, which the
        vjp reads as values; its other collections; the batch placed on the accelerator; and the step, which
        crosses whole, so its examples' draws are the resident step's (`Step.sample`), its averaged weights
        the snapshot's and its places the batch's rows'; with the layout `_trainable_cotangent` reads.
        Each moved by `moved` (this execution, where None; `snapshot`): `_Abstract()`, their shapes, placed
        where the moves would place them, nothing moved, what a plan compiles before anything is placed
        (`compiled_whole`)."""
        moved = self if moved is None else moved
        with jax.set_mesh(self.cpu):
            store = self.snapshot(variables, moved=moved)
            ema = self.snapshot(step.ema, moved=moved)
        assert store is not None, "a realization always receives model variables"
        # A frozen leaf by its path: the frozen collection's leaves stand at their own paths in the
        # snapshot's parameters (`thaw`), a stack's banked rows at their bank's, which the vjp differentiates
        # as its moving rows (`snapshot`): one answer over arrays and over their shapes alike, which a run's
        # startup pass reads (`collected`).
        frozen_paths = {path for path, _ in
                        jax.tree_util.tree_flatten_with_path(variables.get(FROZEN, {}))[0]}
        named, treedef = jax.tree_util.tree_flatten_with_path(store["params"])
        leaves = [leaf for _, leaf in named]
        held = tuple(path in frozen_paths for path, _ in named)
        primal = [leaf for leaf, known in zip(leaves, held, strict=True) if not known]
        frozen = [leaf for leaf, known in zip(leaves, held, strict=True) if known]
        with on_mesh(self.accelerator):
            if not (self._pre_transformed and _already_on(batch, self.accelerator)):
                batch = moved.placed(batch, batch_shardings(self.accelerator, batch))
            here = moved._moved(step.replace(ema=None), self.accelerator).replace(ema=ema)
            if here.example_index is not None:
                here = here.replace(example_index=moved.rows(here.example_index, batch))
        rest = {name: tree for name, tree in store.items() if name != "params"}
        return primal, frozen, rest, batch, here, (treedef, held)

    def compiled_prepare(self, batch, updates) -> tuple[jax.stages.Compiled | None, Batch | None]:
        """Compile the shared `host_prepare:{split}` GPU executable when `admit_device` needs whole-step
        split admission, caching the executable for reuse by `HostRun` (rows 19022, 19177, 19178)."""
        needed, prepared_micros, admitted = self.admits_split_batch(batch, updates)
        if not needed:
            return None, None
        with on_mesh(self.accelerator):
            args = self._preparation(batch, updates, _Abstract())
            prep = self.prepare_program()
            refusals: list[Exception] = []
            executable = compiled_if_it_fits(prep.lower(*args), prep.options, refusals,
                                             relower=lambda: prep.lower(*args))
            if executable is not None:
                self._admitted_prepares[abstract_signature(args)] = (
                    executable, prepared_micros, admitted)
        return executable, None if prepared_micros is None else prepared_micros[0]

    def compiled_whole(self, variables, batch, step) -> tuple[jax.stages.Compiled | None, tuple]:
        """The accelerator's work of one realization and its pullback as one program over the shapes of
        `variables`, `batch` and `step` as a realization hands them over (`inputs`), compiled for the
        accelerator under the step's options (`step_options`) as a plan's candidates compile
        (`compiled_if_it_fits`: None where XLA refuses it for memory): what a plan reads of a step that
        streams its parameters from the host before anything is placed
        (`dew.training.memory.streamed_price`), its FLOPs the forward's and the pullback's and its memory the
        forward's residuals held into the pullback, as the two programs a realization runs hold them; and
        those inputs, which an admission counts."""
        primal, frozen, rest, placed, here, layout = self.inputs(variables, batch, step, moved=_Abstract())
        moving = tuple(tuple(entry.key for entry in path) for path, _ in
                       jax.tree_util.tree_leaves_with_path(variables["params"]))
        step_device = None if self._pre_transformed else self.device
        loss = functools.partial(_after, step_device, self.objective)

        # A watching step's pullback hands its probes' cotangents beside the moving leaves', as a sampled
        # step's realization does (`_realized`'s `probed`): one program holding both, its outputs counted.
        pulled = (_probed_cotangent if step.watched is not None and step.watched.cotangents
                  else _trainable_cotangent)

        def whole(primal, frozen, rest, batch, step):
            stats, back, (aux, admitted) = _forward(loss, primal, frozen, rest, batch, step, layout=layout)
            return stats, aux, admitted, pulled(back, jax.tree.map(jnp.ones_like, stats), sites=self.own,
                                                paths=moving, layout=layout)

        with on_mesh(self.accelerator):
            compiled = owned_program(whole, step=self.step_options(variables, batch))
            arguments = (primal, frozen, rest, placed, here)
            refusals: list[Exception] = []
            executable = compiled_if_it_fits(compiled.lower(*arguments), compiled.options, refusals,
                                             relower=lambda: compiled.lower(*arguments))
        return executable, arguments

    def realize(self, variables, batch, step):
        """Evaluate the objective on the accelerator, over a snapshot of the state (`inputs`).

        The moving leaves are the vjp's primal; every frozen leaf, row or
        bank enters as a value. The forward then keeps nothing for a
        cotangent no optimizer reads. The statistics and the report come home
        to the CPU, while the pullback stays here and runs on the accelerator
        when it is called.
        """
        # A host step's pass over its state's shapes (its run's startup, `options.collecting`) realizes
        # over shapes: every program it runs compiled there (`collected`).
        if isinstance(jax.tree.leaves(variables)[0], jax.ShapeDtypeStruct):
            return self.collected(variables, batch, step)
        return self._realized(variables, batch, step, self)

    def collected(self, variables, batch, step) -> Realization:
        """`realize` over the shapes of `variables`, `batch` and `step` within `options.collecting`: every
        program a realization runs (its banks' stacks, the forward, the unstack of its collections and,
        once called, the pullback) compiled over them as a realization over arrays of those shapes calls
        it, the run then stepping on them (`OuterProgram`'s `_shaped`), its results' shapes in place of
        values (`_Collected`): a host step's startup pass (`dew.training.compiler`)."""
        return self._realized(variables, batch, step, _Collected(self))

    def _realized(self, variables, batch, step, moved) -> Realization:
        """`realize`'s body, each move made by `moved` (`inputs`): one path over arrays and over shapes."""
        moving = tuple(tuple(entry.key for entry in path) for path, _ in
                       jax.tree_util.tree_leaves_with_path(variables["params"]))
        primal, frozen, rest, batch, here, layout = self.inputs(variables, batch, step, moved=moved)
        watched = step.watched
        # A watching step's loss scale, which its probes unscale their cotangents by, crosses with it
        # (`_forward`); a step that watches none reads none, its program the one an uninspected run runs.
        scale = None
        if watched is not None and watched.cotangents and (held := unscaling()) is not None:
            scale = moved._moved(held, self.accelerator)
        with on_mesh(self.accelerator):
            options = self.step_options(variables, batch)
            stats, back, (aux, admitted) = self.forward(options)(
                primal, frozen, rest, batch, here, scale, layout=layout)
        stats, aux, admitted = moved._moved((stats, aux, admitted), self.cpu)
        if aux.variables is not None:
            with jax.set_mesh(self.cpu):
                aux = dataclasses.replace(aux, variables=self.unstack(aux.variables))

        def pulled_by(cotangent_of):
            def pulled(cotangent):
                # A shared owner is one bank input, so native reverse mode already
                # sums every use's contribution into it.
                with on_mesh(self.accelerator):
                    # The pullback runs its int8 dots here, apart from the forward's program, with an
                    # int8 backward (`Quantization.bwd_qtype`) on the options that ask for it.
                    compiled = program(cotangent_of, step=options,
                                       static_argnames=("sites", "paths", "layout"))
                    found = compiled(back, moved._moved(cotangent, self.accelerator), sites=self.own,
                                     paths=moving, layout=layout)
                return moved._moved(found, self.cpu)
            return pulled

        probed = (None if watched is None or not watched.cotangents
                  else pulled_by(_probed_cotangent))
        return Realization(stats, aux, pulled_by(_trainable_cotangent), probed, admitted)


def banked_frozen(objective, variables, stack, release=None, *, nested: bool = False):
    """`variables` with each scanned run's shared leaves of every frozen tree (`frozen_trees`) stacked
    into one bank (`dew.inference.banks.banked`), the runs `objective`'s stacks declare (`stack_sites`),
    where `nested`, those of the models it nests alone (`DecoderBank.root`: a distillation's teacher), whose
    every leaf is frozen: `stack(rows, path)` is given each bank's path from the root of `variables`, and
    `release(tree, namespace, index, keys, row)` the path of the frozen tree a row left and its row of the
    bank.

    That is the shape a placement and a checkpoint template take, and the
    arrays the state holds. A tree that nests no model, no collection of it holding a model's own, has
    none of `nested`'s, whose stacks no view is drawn for."""
    if nested and not any(isinstance(tree, Mapping) and ("params" in tree or FROZEN in tree)
                          for name, tree in variables.items() if name not in ("params", FROZEN)):
        return variables
    for path, tree, sites in tuple(frozen_trees(variables, stack_sites(objective, variables))):
        if nested and path == (FROZEN,):
            continue
        variables = placed_at(variables, path, banked(
            tree, sites, lambda rows, keys, path=path: stack(rows, (*path, *keys)),
            None if release is None else functools.partial(release, path)))
    return variables


def held_banks(objective, held: Variables | None, placement=None, *, shared: bool = False,
               stacked: set[int] | None = None) -> Variables | None:
    """`held`, `objective`'s held tree (`Objective.held_variables`), as a run's state holds the models it
    nests that train nothing (`banked_frozen`'s `nested`: a distillation's teacher): each of their scanned
    runs one bank, which the objective's `init` passes through as it is (`Objective.initializer_of`), so
    the state's banks are the held ones and no start copies them. Where `placement` (the state's variables')
    is given, each bank is made on the host as the run's start places it (`host_bank`); where the run keeps
    the bank apart from its step and so `shared` with the objective (a CPU-owned run's, `placed_host`), the
    held tree holds each row it left as its row of the bank (`held_release`): the objective holds each bank
    once, its layers' shapes, and draws and seeds another run as before; a device run's start takes each
    bank it stacked over (`dew.training.distributed.placed_start`'s `owned`), their ids into `stacked`.
    Without `placement`, each bank is its shape alone, which a start's trace and a start compiled ahead
    read."""
    if held is None:
        return None

    def stack(rows, path):
        if placement is None:
            return jax.ShapeDtypeStruct((len(rows), *np.shape(rows[0])), rows[0].dtype)
        target = at_path(placement, path)
        assert isinstance(target, jax.sharding.NamedSharding), path
        return host_bank(rows, target, stacked)

    return banked_frozen(objective, held, stack, held_release(held) if shared else None, nested=True)


def held_initializer(objective, resolved, staging: Callable[[], StageLocal], placement=None, *,
                     shared: bool = False):
    """`objective`'s initializer (`Objective.initializer`, a subclass's own among them), its held operands
    (`variables`, the held tree `initializer_of` binds) as `held_banks` lays the objective's held tree out
    (`shared` its) and `staged_held` the runs `staging` keeps stage-local, and the positions among its leaves
    of the banks it stacked, which nothing else holds: where `placement` is given, the banks placed there,
    which a start takes over as they are (`dew.training.distributed.placed_start`'s `owned`). A bank its rows
    are the rows of (`host_memory.whole_bank`) is the objective's, its placement perhaps its very buffers,
    which a start copies. The operands banked are the ones the initializer binds, whatever tree they hold (a
    subclass's snapshot of its own beside the objective's held tree, row 19919); an initializer binding no
    held tree, or one laid out otherwise than the objective's, is the objective's as it is (row 19831: a
    subclass's own initializer was rebuilt as the base's, which `Trainer.initial_state` honors). The host
    tables `staging` holds padded are padded as its placement holds them (`HeldRows.operands`). `staging` is
    read only where the initializer binds the held tree: a fresh draw's start reads its staging within its
    trace, once the draw has recorded the shapes the staging decides by (`Objective.drawn_shapes`), so the
    start traces the objective's draw once (row 20727)."""
    stacked: set[int] = set()
    bound = resolved.keywords.get("variables")
    if bound is None or jax.tree.structure(bound) != jax.tree.structure(
            held_traced(objective.held_variables())):
        return resolved, frozenset()
    operands, staged = held_untraced(bound), staging()
    if staged.tables.entries:
        operands = staged.tables.operands(operands, placement, stacked)
    banked = held_banks(objective, operands, placement, shared=shared, stacked=stacked)
    banked = held_traced(staged_held(staged, banked, placement, stacked))
    initializer = type(resolved)(resolved.func, *resolved.args, **{**resolved.keywords, "variables": banked})
    return initializer, frozenset(position for position, leaf in enumerate(jax.tree.leaves(initializer))
                                  if id(leaf) in stacked)


def staged_held(staging: StageLocal, held: Variables | None, placement=None,
                stacked: set[int] | None = None) -> Variables | None:
    """`held` with each run `staging` keeps stage-local stacked as the state holds it
    (`StageLocal.staged_held`): where `placement` (the state's variables') is given, each made one bank where
    the state places it (`host_bank`), its id into `stacked`, which the start takes over as it is and its
    draw passes through, its layers cut and stacked back (`layer_names.restacking`), rather than each layer
    placed whole on every device, apart from the state, and a copy stacked beside them; without
    `placement`, each its shape alone, which a start's trace and a start compiled ahead read."""
    from dew.nn.backbones.layer_names import Stacked, stacked_rows
    from dew.training.narrow import dict_keys

    if held is None or not staging.sites:
        return held
    if placement is None:
        return staging.staged_held(held, lambda rows, shape: jax.ShapeDtypeStruct(
            (*shape, *np.shape(rows[0])), rows[0].dtype))

    def placed(path, leaf):
        if not isinstance(leaf, Stacked):
            return leaf
        target = at_path(placement, dict_keys(path))
        # A run the state keeps nowhere is the held tree's alone, stacked where its rows lie, placed as every
        # held leaf no variable takes is (`placed_held`).
        return (host_bank(leaf.rows, target, stacked, leaf.leading) if isinstance(target, NamedSharding)
                else stacked_rows(leaf.rows, leaf.leading))

    return jax.tree_util.tree_map_with_path(placed, staging.staged_held(held, Stacked),
                                            is_leaf=lambda leaf: isinstance(leaf, Stacked))


def host_bank(rows, target: jax.sharding.NamedSharding, stacked: set[int] | None = None,
              shape: tuple[int, ...] | None = None) -> jax.Array:
    """A scanned run's `rows` as one bank of leading `shape` (their count where None) placed at `target`, its
    id into `stacked` where it is made: the bank every row is its row of, in its order, where one is
    (`whole_bank`: an objective's held rows a placed run left it, row 19303), as it is; rows an earlier run
    placed on its devices (a teacher a pool's FSDP fit trained, global arrays whose shards no one host holds,
    row 19755) stacked where they lie (`placed_stack`); else the rows stacked on the host one device shard at
    a time (`StackedRows`), whatever memory each lies in (a held tree an earlier run placed holds some on the
    host and some on a device, a shared layer it pruned stays), each row's pages let go once the bank lands,
    so the host holds one shard of the bank in transit, never the stack. A row a placed run left, in either
    memory, is read off the shards of it this process holds, laid on the devices that hold its part of the
    bank first (`_owned_row`), each row by the reader of its own kind: a global row no one host holds whole
    is never read whole, nor laid where its bank holds none of it (row 20834)."""
    from dew.distributed.host import HostSource, StackedRows, place_leaf
    from dew.nn.host_memory import on_host, whole_bank

    shape = (len(rows),) if shape is None else shape
    whole = whole_bank(rows, shape)
    if whole is not None:
        return place_leaf(whole, target)
    if all(isinstance(row, jax.Array) for row in rows) and not on_host(rows):
        bank = placed_stack(rows, target, shape)
    else:
        bank = place_leaf(StackedRows(tuple(
            _owned_row(row, number, target, shape) if isinstance(row, jax.Array)
            else row if isinstance(row, HostSource) else np.asarray(row)
            for number, row in enumerate(rows)), shape), target)
    if stacked is not None:
        stacked.add(id(bank))
    return bank


def _owned_row(row: jax.Array, number: int, target: NamedSharding, shape: tuple[int, ...]) -> jax.Array:
    """`row`, row `number` of a bank of leading `shape` at `target`, laid in its own memory on the devices
    that hold its part of the bank alone, as the bank lays its rows (`drop_leading`): the bank's mesh at the
    block of each leading axis its place falls in, so a bank stacked by stage moves a row to its own stage's
    devices only, where each holds the part of it its shard of the bank reads (`StackedRows.read`)."""
    from dew.distributed.host import place_leaf
    from dew.mesh import spec_partitions
    from dew.nn.sharding import drop_leading

    mesh = target.mesh
    assert isinstance(mesh, Mesh), "a bank is placed on a mesh of devices"
    devices = mesh.devices
    for place, size, part in zip(np.unravel_index(number, shape), shape,
                                 spec_partitions(target.spec, len(shape))[:len(shape)], strict=True):
        axes = () if part is None else part if isinstance(part, tuple) else (part,)
        sizes = [mesh.shape[axis] for axis in axes]
        block = int(place) // (size // math.prod(sizes))
        for axis, at in zip(axes, np.unravel_index(block, sizes), strict=True):
            devices = np.take(devices, [at], axis=mesh.axis_names.index(axis))
    owning = Mesh(devices, mesh.axis_names, axis_types=mesh.axis_types)
    laid = drop_leading(NamedSharding(owning, target.spec), len(shape), memory_kind=row.sharding.memory_kind)
    return row if row.sharding.is_equivalent_to(laid, row.ndim) else place_leaf(row, laid)


def held_release(held: Variables | None):
    """`banked_frozen`'s `release` into `held`, the objective's held tree the rows came from: each row the
    bank replaced as the bank's row (`StoredRow`) where it was, under the held tree's own frozen split
    where it came split, or under its params where init split it; a nested model's, under its own tree
    (`frozen_trees`)."""
    def release(tree, namespace, index, keys, row):
        node = (None if held is None else held.get(FROZEN, held.get("params")) if tree == (FROZEN,)
                else at_path(held, tree))
        for component in (*namespace, f"layers_{index}", *keys[:-1]):
            node = node.get(component) if isinstance(node, dict) else None
        if isinstance(node, dict) and keys[-1] in node:
            node[keys[-1]] = row

    return release


def placed_host(objective, fresh: Callable[[], TrainState], state_mesh: Mesh,
                shardings: Placement[TrainState]) -> TrainState:
    """A fresh CPU-owned state, `fresh()` built on `state_mesh`'s first device, its leaves streamed into
    place one at a time.

    The tree is built eagerly on the CPU, where the held leaves the
    objective hands over are read by reference and nothing of size is
    computed. Each leaf is then moved to its placement and the source let
    go as it lands (`host.stream`): a moving leaf to the companion, a
    frozen one to where it stays resident (`resident`). The transient is
    one leaf, not the tree, and one JIT could not have returned to the two
    device sets anyway.
    """
    from dew.distributed.host import stream
    held = objective.held_variables()
    with jax.default_device(state_mesh.local_devices[0]):
        state = fresh()
        # The run's own frozen split (a LoRA base, which init splits from the held parameters) becomes its
        # bank here, the nested models' came banked and placed (`held_banks`): each bank lands where it stays
        # resident before the next is stacked (`host_bank`), and the held tree holds the bank's row
        # (`held_release`) where each row was.
        def stack(rows, path):
            target = at_path(shardings.variables, path)
            assert isinstance(target, jax.sharding.NamedSharding), path
            return host_bank(rows, target)

        state = dataclasses.replace(
            state, variables=banked_frozen(objective, state.variables, stack, held_release(held)))
    params = stream(state.variables, shardings.variables, held)
    ema = None if state.ema is None else stream(state.ema, shardings.ema)
    rest = dataclasses.replace(state, variables=None, ema=None)
    placed = transfer(rest, dataclasses.replace(shardings, variables=None, ema=None))
    return dataclasses.replace(placed, variables=params, ema=ema)
