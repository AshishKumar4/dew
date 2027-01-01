"""Where a run's arrays live: the device mesh (`MeshSpec`), the parameter and state layout over it
(`Layout`, from the logical axes every module declares, `dew.nn.sharding`, and the rule table,
`dew.mesh`), and what a placed tree holds (`placed_bytes`, `placed_shapes`). A run's batches on the
devices are `dew.distributed.batches`'. It sits below the objectives and the trainer, which place
their state by it, and imports nothing of theirs."""

from __future__ import annotations

import collections
import dataclasses
import fnmatch
import json
import math
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import jax
import numpy as np
from jax.experimental import mesh_utils
from jax.sharding import AbstractMesh, AxisType, Mesh, NamedSharding, PartitionSpec as P
from jax.tree_util import KeyPath

from dew._coordination import from_every_process
from dew._devices import device_memory
from dew.batch import FROZEN, Variables, unboxed
from dew.mesh import (
    DATA_AXIS,
    DEFAULT_RULES,
    DILOCO_AXIS,
    FSDP_AXIS,
    MESH_AXES,
    SEQUENCE_AXIS,
    STAGE_AXIS,
    STATE_AXES,
    LayoutRefused,
    LogicalAxes,
    LogicalAxisRules,
    MeshAxes,
    batch_axes,
    bound_rules,
    kept_axes,
    logical_spec,
    mesh_axes,
    spec_axes,
    vocabulary_held,
)
from dew.nn.expert_parameters import retained_expert_axes
from dew.nn.host_memory import looked_up
from dew.nn.sharding import (
    also_boxed,
    boxed_axes,
    boxed_dispatches,
    declared_axes,
    parameter_path,
    ruled,
    spec_partitions,
)
from dew.state import VARIABLE_FIELDS

if TYPE_CHECKING:
    from _typeshed import DataclassInstance

# The role axes no parameter splits over: diloco holds DiLoCo's replica
# groups, each with its own copy, data holds a batch's replicas, and stage a
# pipeline's stages, whose runs the trainer stacks by stage onto it itself
# (`dew.training.stages`). `Layout` refuses a rule placing a parameter there.
# Every other axis a mesh has, Dew's own (expert, fsdp, tensor, sequence) or a
# native mesh's, holds a parameter where the rules put one.
UNSPLIT_AXES = (DILOCO_AXIS, DATA_AXIS, STAGE_AXIS)

EXPERTS = "exp"
"""The logical axis a mixture's expert banks declare their experts along (`dew.nn.moe`), which the rules
place on the expert axis: each device holds its experts whole there, so that split is no stored share."""


def parameter_axes(names) -> tuple[str, ...]:
    """The mesh axes among `names` (a mesh's `axis_names`) a parameter can
    split over: all but `UNSPLIT_AXES`."""
    return tuple(axis for axis in names if axis not in UNSPLIT_AXES)


def state_spec(spec_on: Callable[[Mesh | AbstractMesh], P], mesh: Mesh | AbstractMesh) -> P:
    """The spec of a leaf of the persistent state on `mesh`, from `spec_on`, its spec on a mesh.

    What `spec_on` places on fsdp splits over fsdp and each other state axis
    (`STATE_AXES`: expert, sequence) above one that the leaf's spec does not
    place already and that is not Explicit (whose placement the program's types
    carry and the partitioner does not choose): an expert bank keeps its expert
    split on its experts and joins only sequence. The spec is read on `mesh`
    with the group as one fsdp axis of its sizes' product, so the rules'
    divisibility and fallbacks judge the group, and each fsdp entry then names
    the group, in mesh order. Where the group divides no dimension fsdp would
    take, or its spec moves a split of another axis (a vocabulary the group
    times tensor cannot divide), the spec is `spec_on`'s on `mesh`."""
    plain = spec_on(mesh)
    joined = tuple(axis for axis in STATE_AXES if axis != FSDP_AXIS and mesh.shape.get(axis, 1) > 1
                   and axis not in spec_axes(plain) and axis not in explicit_axes(mesh))
    if not joined:
        return plain
    fsdp = mesh.shape.get(FSDP_AXIS, 1)
    sizes = {**mesh.shape, **dict.fromkeys(joined, 1),
             FSDP_AXIS: fsdp * math.prod(mesh.shape[axis] for axis in joined)}
    added = () if FSDP_AXIS in mesh.axis_names else (FSDP_AXIS,)
    names = (*mesh.axis_names, *added)
    abstract = mesh.abstract_mesh if isinstance(mesh, Mesh) else mesh
    grouped = spec_on(abstract.update(axis_sizes=tuple(sizes[name] for name in names), axis_names=names,
                                      axis_types=(*mesh.axis_types, *(AxisType.Auto for _ in added))))
    def others(spec: P) -> list[MeshAxes]:
        entries = list(kept_axes(spec, lambda axis: axis != FSDP_AXIS and axis not in joined))
        return entries + [None] * (len(grouped) + len(plain) - len(entries))

    if FSDP_AXIS not in spec_axes(grouped) or others(grouped) != others(plain):
        return plain
    group = tuple(axis for axis in STATE_AXES if axis in joined or (axis == FSDP_AXIS and fsdp > 1))

    def held(entry: MeshAxes) -> MeshAxes:
        axes = tuple(name for axis in mesh_axes(entry) for name in (group if axis == FSDP_AXIS else (axis,)))
        return None if not axes else axes[0] if len(axes) == 1 else axes

    return P(*map(held, grouped))


def device_mesh(mesh: MeshSpec | Mesh) -> Mesh:
    """The device mesh `mesh` names: a native `jax.sharding.Mesh` as it is,
    whatever its axes, or the one a `MeshSpec` builds."""
    return mesh if isinstance(mesh, Mesh) else mesh.build()


def explicit_axes(mesh: MeshSpec | Mesh | AbstractMesh) -> tuple[str, ...]:
    """The axes of `mesh` whose sharding the program's types carry (`AxisType.Explicit`)."""
    if isinstance(mesh, MeshSpec):
        return tuple(mesh.explicit)
    return tuple(axis for axis, kind in zip(mesh.axis_names, mesh.axis_types, strict=True)
                 if kind == AxisType.Explicit)


type Placement[TreeT] = TreeT
"""`TreeT`'s own structure, with a `NamedSharding` at every leaf.

A placement is built by mapping over the tree it places, so it is that tree's
type: the same dataclass with the same fields, the same records under the same
keys. Only the leaves differ, and Python has no way to say "this structure
with those leaves". So the parameter carries the structure and this name
carries the leaves. Every caller reads the leaves as shardings, through
`jax.jit`, `device_put` or `Layout.check`."""


@dataclasses.dataclass(frozen=True)
class MeshSpec:
    """Device counts for the mesh's sharding axes; the data axis takes the devices left over."""
    fsdp: int = 1
    expert: int = 1
    """Devices the expert dimension of an MoE layer is split over. They compute their own rows of every
    other layer, so the persistent state splits over them with fsdp where they split no experts
    (`STATE_AXES`)."""
    tensor: int = 1
    """Devices the mlp, head and vocabulary widths are split over, in addition
    to fsdp. 1 keeps every width on fsdp alone."""
    sequence: int = 1
    """Devices the batch's sequence dimension is split over; 1 keeps whole
    sequences. The persistent state splits over them with fsdp (`STATE_AXES`)."""
    stage: int = 1
    """Pipeline stages the layer stack is split into, each on its own devices.
    1 runs the whole stack on every device. How many microbatches a step
    feeds through them is the trainer's (`Trainer.microbatches`)."""
    replicas: int = 1
    """Groups of hosts the data axis spans, for hybrid sharded data
    parallelism. Every other axis, fsdp included, stays inside one group. So
    the parameter gathers and gradient reduce-scatters run over the fast
    links, and only the gradient all-reduce between replicas crosses the
    slow network. A group is a whole number of granules. A granule is the
    devices that share a slice_index (a TPU slice, and on multi-host GPU a
    host or an NVLink domain), or one process when every device reports the
    same slice. At 1, `jax.make_mesh` places the devices of a single slice;
    devices on several slices still take the hybrid layout, with each slice
    as one replica when the slice count divides the data axis."""
    diloco: int = 1
    """DiLoCo's replica groups (`dew.training.diloco`), the mesh's outermost axis: each trains its own
    inner copy of the model on its own share of every batch's rows over the devices of the rest of the
    mesh, and the groups meet only when the outer model averages them, every few updates. Across several
    slices, the groups take whole slices where they divide them, so only that average crosses the slow
    network. 1 is no DiLoCo."""
    explicit: tuple[str, ...] = ()
    """The axes whose sharding an array's type carries (JAX's Explicit mode),
    where every other axis is left to the partitioner (Auto). An Explicit
    axis is placed where an array is made and follows the operations from
    there; a model's sharding constraints name only the Auto ones."""

    def __post_init__(self):
        unknown = sorted(set(self.explicit) - set(MESH_AXES))
        if unknown:
            raise ValueError(f"explicit names the mesh's axes {list(MESH_AXES)}, got {unknown}")
        if self.stage < 1:
            raise ValueError(f"stage counts pipeline stages, got {self.stage}")
        if self.replicas < 1:
            raise ValueError(f"replicas counts host groups, got {self.replicas}")
        if self.diloco < 1:
            raise ValueError(f"diloco counts replica groups, got {self.diloco}")

    def build(self, devices: Sequence | None = None) -> Mesh:
        """Build the seven-axis device mesh this spec describes.

        Parameters shard over 'fsdp', 'expert' and 'tensor'. A batch's rows
        shard over 'data', 'expert' and 'fsdp', its sequence dimension over
        'sequence', and the layer stack over 'stage'.

        Expert parallelism splits an MoE layer's expert dimension, which no
        dense model has. So that dimension gets its own axis, and 'fsdp' is
        left for the model's widths. The tensor axis splits the mlp, head and
        vocabulary widths alongside fsdp, as `DEFAULT_RULES` places them. The
        sequence axis splits long sequences, and the stage axis splits a
        decoder's layers into pipeline stages, each stage on its own devices.

        An axis of size 1 splits nothing, and with every size at 1 the mesh is
        plain data parallelism. So the same code path serves every topology
        without a flag. The axes are Auto, so GSPMD infers the collectives,
        but for those `explicit` names.

        `devices` lists the devices of one slice in the order to use them, any
        devices a mesh holds (a compile-only GPU's among them). The mesh takes
        them row-major over `MESH_AXES`, so neighbouring entries land on the
        last axes. When it is unset, the mesh uses every device, in the order
        `jax.make_mesh` gives the platform's topology.

        When `replicas` is above 1, or the devices are on several slices, the
        mesh is built the way MaxText builds a multislice one, through
        `mesh_utils.create_hybrid_device_mesh`. The data axis takes `replicas`
        groups of granules as its outer factor, and each group lays out the
        rest of the mesh over its own devices. A group of more than one granule
        splits fsdp across them, because fsdp's traffic (a gather and a
        reduce-scatter per layer) is the only kind that tolerates the slower
        link.

        Raises `LayoutRefused` when the expert, fsdp, tensor, sequence and
        stage sizes multiply to a number that does not divide the device count,
        or when `replicas` does not divide both the granule count and the data
        axis.
        """
        named = devices is not None
        devices = list(devices) if devices is not None else jax.devices()
        sizes = {"diloco": self.diloco, "expert": self.expert, "fsdp": self.fsdp, "tensor": self.tensor,
                 "sequence": self.sequence, "stage": self.stage}
        sharded = math.prod(sizes.values())
        if any(size < 1 for size in sizes.values()):
            raise LayoutRefused(f"every axis of a mesh is at least 1, and {sizes} is not")
        if len(devices) % sharded:
            split = " x ".join(f"{axis} {size}" for axis, size in sizes.items() if size > 1)
            raise LayoutRefused(f"{split} is {sharded} devices a data replica, which does not divide "
                                f"the {len(devices)} devices")
        shape = (self.diloco, len(devices) // sharded, self.expert, self.fsdp, self.tensor, self.sequence,
                 self.stage)
        # `jax.make_mesh` lays one slice out by the platform's topology, which on
        # GPU is the devices sorted by id whatever order they came in; a list the
        # caller names is the layout itself, filled in its own order. Devices on
        # several slices, every GPU host its own, take the hybrid layout even as
        # one replica.
        types = tuple(AxisType.Explicit if axis in self.explicit else AxisType.Auto for axis in MESH_AXES)
        if self.replicas == 1 and self.diloco == 1 and len({_slice(device) for device in devices}) == 1:
            if named:
                return Mesh(np.asarray(devices).reshape(shape), MESH_AXES, axis_types=types)
            return jax.make_mesh(shape, MESH_AXES, devices=devices, axis_types=types)
        return Mesh(hybrid_devices(self, shape, devices), MESH_AXES, axis_types=types)


def _rule_table(rules: LogicalAxisRules | Mapping[str, MeshAxes]) -> LogicalAxisRules:
    """Return `rules` as the tuple of pairs flax reads, in precedence order.

    They are written as a mapping in code, as pairs on the command line, and
    arrive as lists from a JSON record."""
    pairs = rules.items() if isinstance(rules, Mapping) else rules
    return tuple((name, axes if axes is None or isinstance(axes, str) else tuple(axes))
                 for name, axes in pairs)


def _slice(device) -> int:
    """The slice a device sits on; one outside any process pool, such as a
    lone CPU process's, carries no slice_index and sits on the one there is.
    jax's Device declares no such field, so it is read at this boundary."""
    return device.slice_index if hasattr(device, "slice_index") else 0


def _by_process(devices) -> bool:
    """Whether `devices`' granules are their processes, all of them on one slice (`hybrid_devices`)."""
    return len({_slice(device) for device in devices}) == 1


def granule_ids(devices) -> list[int]:
    """Each of `devices`' granule, the unit the slow network joins (`hybrid_devices`): its slice where the
    devices report more than one, else its process."""
    by_process = _by_process(devices)
    return [device.process_index if by_process else _slice(device) for device in devices]


def crosses_granules(mesh: Mesh, axes) -> bool:
    """Whether two of `mesh`'s devices that differ along one of `axes` alone sit apart on the slow network:
    an axis whose positions it joins, a two-host run's data axis. Accelerators sit apart across their
    slices alone (`_slice`: a GPU host's boot or NVLink fabric, a TPU slice), however many processes share
    one: several GPU ranks on one host share its links (`dew launch`'s processes per host). CPU devices,
    whose slice states no link, sit apart by process, each standing for a host."""
    devices = np.asarray(mesh.devices)
    held = np.asarray([device.process_index if device.platform == "cpu" else _slice(device)
                       for device in devices.flat]).reshape(devices.shape)
    return any(np.any(held != np.take(held, [0], axis=mesh.axis_names.index(axis)))
               for axis in axes if axis in mesh.axis_names)


def hybrid_devices(spec: MeshSpec, shape: tuple[int, ...], devices: list) -> np.ndarray:
    """The device array of a mesh whose data axis spans `spec.replicas` host groups.

    A granule is the unit the slow network joins: whatever the devices'
    `slice_index` groups where they report more than one, and the process
    where they all share one. A multislice TPU run reports one slice index
    per TPU slice. XLA numbers GPU slices per host boot or per NVLink fabric
    (`BuildGlobalTopology`, xla/pjrt/distributed/topology_util.cc), so on
    several GPU hosts a granule is a host or an NVLink domain however many
    processes each runs. CPU pools, the hosts of one TPU slice, and
    several processes on one machine share slice 0, and there the process
    is the granule.

    Devices on several slices with no replicas asked for put the slices on
    the data axis where it divides, as MaxText's default DCN data
    parallelism does, so only the gradient sum crosses the slow network;
    otherwise the slices split fsdp.
    """
    by_process = _by_process(devices)
    granules = len(set(granule_ids(devices)))
    # DiLoCo's groups take whole granules where they divide them, the rest of the mesh inside each.
    groups = spec.diloco if granules % spec.diloco == 0 else 1
    granules //= groups
    data_width = shape[1]
    replicas = spec.replicas
    if replicas == 1 and not by_process and data_width % granules == 0:
        replicas = granules
    if granules % replicas or data_width % replicas:
        raise LayoutRefused(
            f"replicas {replicas} must divide both the {granules} granules "
            f"(slices, or processes) the devices form and the data axis of {data_width}")
    per_replica = granules // replicas
    if spec.fsdp % per_replica:
        raise LayoutRefused(
            f"each of the {replicas} replicas spans {per_replica} granules, "
            f"which only the fsdp axis may cross, and fsdp {spec.fsdp} does not "
            "divide over them")
    dcn = (groups, replicas, 1, per_replica, 1, 1, 1)
    ici = tuple(size // outer for size, outer in zip(shape, dcn, strict=True))
    return mesh_utils.create_hybrid_device_mesh(
        ici, dcn, devices, process_is_granule=by_process, allow_split_physical_axes=True)


def parameter_spec(shape: tuple, fsdp_size: int, min_shard_size: int) -> P:
    """Shard the largest evenly-divisible axis over 'fsdp', else replicate.

    Applied to every leaf of the train state, params, optimizer moments and
    EMA copies alike. The moments and the copies have the same shapes as the
    params they track, so they pick up the same spec without anyone having to
    describe the optimizer's layout.
    """
    if fsdp_size == 1 or int(np.prod(shape, dtype=np.int64)) < min_shard_size:
        return P()
    for axis in sorted(range(len(shape)), key=lambda i: -shape[i]):
        if shape[axis] % fsdp_size == 0:
            return P(*([None] * axis), FSDP_AXIS)
    return P()


HOST_RESIDENT = ("variables", "opt_state", "ema")
"""The train-state fields a layout may keep in pinned host memory between
steps. Naming variables selects a CPU-owned complete transaction state, including
optimizer, EMA and accumulation. The accelerator scan fetches parameter rows
and rematerialization refetches them in backward. Naming only opt_state or
ema retains accelerator execution with pinned-host storage (`Layout.hosted`)."""


def _variable_path(path) -> str:
    """Spell a leaf's logical path as `host_parameters` patterns are written:
    `params/layers_3/self_attn/q_proj/kernel`, the collection first."""
    return jax.tree_util.keystr(path, simple=True, separator="/")


@dataclasses.dataclass(frozen=True)
class _Variable:
    path: KeyPath
    collection: str


def _bank_row_entries(path: tuple, leaf) -> list[tuple[tuple, tuple[int, ...], P, frozenset[str]]] | None:
    """Expand a banked layer leaf (`layers_a_b`, uniform or periodic) into its physical per-layer row
    entries `(row_path, row_shape, row_spec, lead_axes)` for `retained_expert_axes` (row 21839)."""
    from dew.nn.backbones.layer_names import group_layers
    from dew.nn.sharding import boxed_at, parameter_path

    shape, spec = leaf.shape, leaf.sharding.spec
    if not shape or boxed_at(parameter_path(path)) is not None:
        return None
    for pos, entry in enumerate(path):
        if (isinstance(entry, jax.tree_util.DictKey) and isinstance(entry.key, str)
                and (run := group_layers(entry.key)) is not None and len(run) > 1):
            lead_axes = frozenset(mesh_axes(spec_partitions(spec, leaf.ndim)[0]))
            row_spec = P(*spec_partitions(spec, leaf.ndim)[1:])
            if shape[0] == len(run):
                return [((*path[:pos], jax.tree_util.DictKey(f"layers_{layer}"), *path[pos + 1:]),
                         shape[1:], row_spec, lead_axes) for layer in run]
            if (pos + 1 < len(path) and isinstance(path[pos + 1], jax.tree_util.DictKey)
                    and isinstance(path[pos + 1].key, str)
                    and path[pos + 1].key.isdigit() and len(run) % shape[0] == 0):
                period = len(run) // shape[0]
                sub = int(path[pos + 1].key)
                if 0 <= sub < period:
                    return [((*path[:pos], jax.tree_util.DictKey(f"layers_{layer}"), *path[pos + 2:]),
                             shape[1:], row_spec, lead_axes) for layer in run[sub::period]]
            return None
    return None


def _retained_for_validation(flat: Sequence, mesh: Mesh) -> dict[int, frozenset[str]]:
    """Map each variable leaf index in `flat` on `mesh` to its exchange-owned axes, expanding banked layer
    runs (`layers_a_b`) to their physical rows and intersecting ownership across rows (row 21839)."""
    expanded: list[tuple[int, tuple, tuple[int, ...], P, frozenset[str]]] = []
    for entry_index, (path, leaf) in enumerate(flat):
        if leaf.sharding.mesh != mesh or _within_variables(path) is None:
            continue
        rows = _bank_row_entries(path, leaf)
        if rows is not None:
            for row_path, row_shape, row_spec, lead_axes in rows:
                expanded.append((entry_index, row_path, row_shape, row_spec, lead_axes))
        else:
            expanded.append((entry_index, path, leaf.shape, leaf.sharding.spec, frozenset()))
    resolved = retained_expert_axes(
        [(row_path, row_shape, row_spec, False) for _, row_path, row_shape, row_spec, _ in expanded],
        mesh, ())
    retained: dict[int, frozenset[str]] = {}
    for (entry_index, _, _, _, lead_axes), retained_axes in zip(expanded, resolved, strict=True):
        owned = retained_axes.owned - lead_axes
        retained[entry_index] = owned if entry_index not in retained else (retained[entry_index] & owned)
    return retained


def _within_variables(path: KeyPath) -> _Variable | None:
    """A Flax collection and its variable are named scopes. Inside the
    variable any pytree can hold the value. A tuple or optimizer state
    before that boundary instead holds mirrors of parameter paths."""
    from dew.nn.dense import collection_index

    if path and isinstance(path[0], jax.tree_util.GetAttrKey):
        if path[0].name not in VARIABLE_FIELDS:
            return None
        path = path[1:]
    names = []
    for key in path:
        if not isinstance(key, jax.tree_util.DictKey):
            break
        names.append(key.key)
    # A teacher can own its own collections. A group named after a
    # collection alone (e.g. {"frozen": adam}) holds no named variable.
    at = collection_index(tuple(names)) or 0
    if not names or (len(names) == at + 1 and len(names) < len(path)):
        return None
    return _Variable(path, names[at])


def host_selected(patterns: tuple[str, ...], path: str) -> bool:
    """Whether `path` is one of the variables `patterns` names.

    A pattern is an `fnmatch` glob over the path, and a pattern that names a
    subtree covers it whole, so `params/layers_3` selects that layer's every
    leaf and `params/layers_*` the stack's.
    """
    return any(fnmatch.fnmatchcase(path, pattern)
               or fnmatch.fnmatchcase(path, f"{pattern}/*") for pattern in patterns)


@dataclasses.dataclass(frozen=True)
class LeafPlacement:
    """Where one leaf of a placed state lives (`Validation.leaves`)."""
    spec: P
    """The mesh axes each of its dimensions splits over."""
    shard_shape: tuple[int, ...]
    """The part of it each device holds."""
    memory_kind: str
    """The memory that part sits in: `device`, or the host memory a layout keeps it in
    (`pinned_host`), which takes none of the device's."""


@dataclasses.dataclass(frozen=True)
class Validation:
    """What a placed state holds on a mesh before the first step (`Layout.validate`)."""
    leaves: dict[str, LeafPlacement]
    """Each leaf's placement by its path (`variables/params/...`), in the state's order."""
    device_bytes: dict[int, int]
    """The bytes each device of the mesh holds of the state in its own memory between steps,
    by the device's id."""
    capacity: dict[int, int]
    """The bytes each device has, by its id, as its allocator or its stated memory gives them
    (`dew._devices.device_memory`); a device that states none, such as a CPU, is absent."""
    batch_axes: tuple[str, ...]
    """The mesh axes a batch's rows split over (`batch_axes`)."""
    collectives: dict[str, tuple[str, ...]]
    """The collectives a training step runs over each axis of the mesh above size one, by the
    role the placement gives the axis, in HLO's names (`_implied_collectives`)."""
    unbound: dict[str, tuple[str, ...]]
    """Each logical axis the variables declare that no rule names, with the leaves that
    declare it. A leaf keeps the dimensions it names whole on every device where a rule
    places another of its names, and takes the shape heuristic where none does (`shardings`)."""
    by_shape: tuple[str, ...] = ()
    """Every parameter the shape heuristic placed (`parameter_spec`), by its path, once whichever trees hold
    it. The layout keeps it so (training.md, the layout), and names it."""
    unruled: Mapping[str, LogicalAxes] = dataclasses.field(default_factory=dict)
    """The logical axes the module of each of `by_shape` declared, none of which a rule names; one whose
    module declared none is absent."""

    def shaped(self) -> Iterator[str]:
        """What a run's log says of the parameters placed by shape (`by_shape`), apart by why."""
        names = sorted({name for axes in self.unruled.values() for name in axes if name is not None})
        for why, paths in (("their modules declaring no axes", {*self.by_shape} - self.unruled.keys()),
                           (f"no rule naming their axes ({', '.join(names)})", self.unruled.keys())):
            if paths:
                yield (f"the layout placed {len(paths)} parameters by their shape, {why}: "
                       f"{', '.join(sorted(paths))}")


@dataclasses.dataclass(frozen=True)
class Layout:
    """Decides how a train state is placed on a mesh.

    `rules` map the logical axis names that modules declare (`dew.nn.sharding`)
    onto mesh axes, in precedence order. They place the parameters, and the
    trainer sets them in context so they also place the activations a compiled
    step constrains. An axis of size 1 splits nothing, so the same table serves
    every topology.

    What the rules place on fsdp also splits over the sequence and expert axes,
    whose devices compute their own positions and rows with the same weights,
    where they split the leaf no other way (`STATE_AXES`).
    `shardings` refuses rules that place a parameter on the data or stage
    axis. The data axis holds the batch's replicas, each with the whole
    state. The stage axis holds a pipeline's stages: the trainer keeps each
    run a pipeline repeats stacked by stage on it, each row placed as these
    rules place its layer (`dew.training.stages.StageLocal.placement`).

    Below `min_shard` elements a parameter costs more in collectives than it
    saves in memory, so it stays replicated. `tolerance` is the fraction of
    shardable parameter elements a layout may leave replicated before `check`
    refuses it.

    `host` names the fields of `HOST_RESIDENT` to keep in pinned host memory
    between steps. For `opt_state` and `ema`, the step fetches the field to the
    device, updates it as usual and writes it back, so the values are the same
    and only where they are stored changes. Naming `variables` instead moves
    the whole TrainState to the CPU, including the optimizer state, the EMA and
    gradient accumulation. The optimizer update then runs on a CPU companion of
    this mesh, and the parameter copies on the accelerators are read-only
    snapshots for running the step, never a second master copy. Every process
    needs at least as many CPU devices as accelerators, set before JAX
    initializes; neither this layout nor the trainer changes the count, and a
    process's surplus CPUs, and the processes the mesh leaves out, stay out of
    the companion (`companion_mesh`).

    `host_parameters` lists the variables a placement keeps in pinned host
    memory, as globs over their logical paths (`params/layers_*`): an
    inference placement's (`offloaded`), whose layer stack fetches each layer's
    parameters as it reaches that layer, and a fit's (`hosted`), whose frozen
    base's lookup tables (`frozen/.../engram/...`) its layers read by their rows
    where they lie. A selected leaf keeps the spec the rules give it, and only
    its memory kind changes. When
    `host_parameters` is set, `check` refuses a placement that keeps every
    parameter on the device, so the patterns are never silently ignored.

    `frozen_whole` keeps the frozen collection (`FROZEN`, a LoRA run's base)
    whole over the axes it would be stored in shares over (`STATE_AXES`),
    split only over the other axes the rules give it (a tensor split, an
    expert bank's experts, stay). A frozen leaf has no
    gradient and no optimizer state, so a split over them saves only its
    memory, and the step gathers it whole forward and again backward.
    `check` counts no leaf it keeps whole, and a leaf `host_parameters` also
    names is kept so in pinned host memory.
    """
    rules: LogicalAxisRules | Mapping[str, MeshAxes] = DEFAULT_RULES
    min_shard: int = 2 ** 16
    tolerance: float = 0.02
    host: tuple[str, ...] = ()
    host_parameters: tuple[str, ...] = ()
    frozen_whole: bool = False
    stage_local: bool = True
    """Whether a pipelined run's layers, with their optimizer state and EMA, are kept stacked by stage on
    their own stage's devices (`dew.training.stages`), about 1/S of the run on each; False keeps every
    layer whole on every stage, which an optax transformation that may read a stacked leaf whole needs.
    Either trains the same arithmetic, bit for bit."""
    data_axes: tuple[str, ...] = ()
    """The axes a batch's rows split over, ahead of the rules' own
    `activation_batch` entries: a native mesh's names for its data-parallel
    axes, which the run's data shares, its batch placement and its row
    counts read (`dew.mesh.batch_axes`). Empty leaves the rules as
    they are."""

    def __post_init__(self):
        if not 0.0 <= self.tolerance <= 1.0:
            raise ValueError(
                f"sharding tolerance must be between 0 and 1, got {self.tolerance}")
        object.__setattr__(self, "rules", _rule_table(self.rules))
        object.__setattr__(self, "data_axes", tuple(self.data_axes))
        host = tuple(self.host)
        unknown = sorted(set(host) - set(HOST_RESIDENT))
        if unknown:
            raise ValueError(
                f"host names the train-state fields kept in pinned host memory, "
                f"{list(HOST_RESIDENT)}, got {unknown}")
        object.__setattr__(self, "host", host)
        object.__setattr__(self, "host_parameters", tuple(self.host_parameters))

    @property
    def axis_rules(self) -> LogicalAxisRules:
        """The rules as the (name, axes) pairs flax reads, in precedence order,
        `data_axes` first."""
        rules = self.rules
        assert isinstance(rules, tuple), "__post_init__ keeps the rules as pairs"
        return ((("activation_batch", self.data_axes),) if self.data_axes else ()) + rules

    def _refuse_unknown(self, mesh: Mesh | AbstractMesh) -> None:
        """Refuse rules naming an axis `mesh` lacks. Dew's own rules (`DEFAULT_RULES`) name its role
        axes (`MESH_AXES`) for any mesh, and one without such an axis takes it as size 1; a rule of
        your own names an axis you mean to split over, and one the mesh lacks would split nothing."""
        defaults = set(_rule_table(DEFAULT_RULES))
        named = {axis for rule in self.axis_rules for axis in mesh_axes(rule[1])
                 if rule not in defaults or axis not in MESH_AXES}
        unknown = sorted(named - set(mesh.axis_names))
        if unknown:
            raise ValueError(f"the rules name the axes {unknown}, which this mesh, with axes "
                             f"{list(mesh.axis_names)}, does not have")

    def hosted[StateT: DataclassInstance](self, placement: StateT, state) -> StateT:
        """`placement`, the shardings of a train state (`state`'s, its arrays or their shapes), with each
        field `host` names in pinned host memory but its leaves of no dimensions: an update count, a
        schedule's rate and horizons, a hyperparameter, which the run's own code reads as a value outside the
        step (a fresh or restored state's rate, `dew.optim_schedules.with_rates`), computed on where it
        lies, and which XLA computes on in device memory alone (row 15761: E1200
        CompileTimeHostOffloadOutputLocationMismatch before a GH200's first step). Their bytes are none worth
        keeping off the device; the moments, one value a parameter's element, are. And each variable
        `host_parameters` names in pinned host memory (`_on_host`): a lookup table, which its layers read by
        their rows where it lies (`dew.nn.host_memory.rows_at`, row 19339); a trained one with every copy
        of it the step keeps beside it, its moments and its window's sum (`dew.training.host_tables`, row
        19525), so its step's update reads none of it on the device."""
        hosted = dataclasses.replace(placement, **{field: jax.tree.map(
            lambda sharding, leaf: sharding.with_memory_kind("pinned_host") if getattr(leaf, "shape", ())
            else sharding, getattr(placement, field), getattr(state, field)) for field in self.host})
        if not self.host_parameters:
            return hosted
        trained = {"params": state.variables.get("params", {})}
        tables = [tuple(parameter_path(at))[1:] for at, _ in jax.tree_util.tree_leaves_with_path(trained)
                  if host_selected(self.host_parameters, _variable_path(at))]

        def mirrored(at, sharding):
            names = tuple(parameter_path(at))
            held = any(names[-len(table):] == table for table in tables)
            return sharding.with_memory_kind("pinned_host") if held else sharding

        return self._on_host(dataclasses.replace(hosted, **{
            field: jax.tree_util.tree_map_with_path(mirrored, getattr(hosted, field))
            for field in ("opt_state", "accumulation") if tables and getattr(hosted, field) is not None}))

    def shardings[TreeT](self, mesh: Mesh, tree: TreeT) -> Placement[TreeT]:
        """Return a NamedSharding for each leaf of `tree`, from the axes its module declared.

        A parameter its module boxed (`nn.with_logical_partitioning`) takes the
        axes it carries, in `tree` or in the trainer's `boxed` table, when the
        rules place one of them (`ruled`). A leaf
        whose path no module declares falls back to a shape heuristic,
        which splits its largest dimension that fsdp divides evenly over fsdp.
        So the axes of one model family can be declared at a time. Either
        way, what lands on fsdp splits over the sequence and expert axes too
        where the group divides it (`state_spec`). A leaf below `min_shard` elements is
        replicated either way.

        Flax metadata that a caller's own module attached is removed, because
        the state the trainer creates from these shardings holds plain arrays.
        Raises ValueError when the rules place a leaf on the data or stage
        axis (`UNSPLIT_AXES`) or on an Explicit axis, or name an axis
        the mesh lacks.
        """
        self._refuse_unknown(mesh)

        def leaf_sharding(path, value):
            return NamedSharding(mesh, self.leaf_spec(mesh, path, value))

        with also_boxed(boxed_axes(tree)):
            return jax.tree_util.tree_map_with_path(leaf_sharding, unboxed(tree))

    def leaf_spec(self, mesh: Mesh | AbstractMesh, path, value) -> P:
        """Where `shardings` places the leaf at `path` (a variables tree's, `('params', ..., 'kernel')`) of
        `value`'s shape on `mesh`, the axes its module declared read from the table in context (`boxed`, a
        trainer's step traces under its own) as the rules place them, or the shape heuristic; a leaf below
        `min_shard` or on a mesh no parameter axis splits whole, what lands on fsdp split over the sequence
        and expert axes too where they divide it (`state_spec`), a frozen leaf whole (`frozen_whole`);
        refused on the data or stage axis and on an Explicit axis. The one rule a parameter's placement is
        read by, so a projection taking its weight per shard where the layout puts it
        (`dew.nn.kernels.projections`) reads this layout's placement and no second statement of it."""
        sharded_devices = math.prod(mesh.shape[axis] for axis in parameter_axes(mesh.axis_names))
        axes = self._axes(path, value.ndim, self.axis_rules)
        size = int(np.prod(value.shape, dtype=np.int64))
        if axes is None:
            def spec_on(placed):
                return parameter_spec(value.shape, placed.shape.get(FSDP_AXIS, 1), self.min_shard)
        elif sharded_devices == 1 or size < self.min_shard:
            def spec_on(placed):
                return P()
        else:
            def spec_on(placed):
                return logical_spec(axes, value.shape, rules=self.axis_rules, mesh=placed)
        if self._kept_whole(path):
            # Whole over the axes it would be stored in shares over; an expert bank's experts stay apart.
            spec = kept_axes(spec_on(mesh), lambda axis: axis not in (FSDP_AXIS, SEQUENCE_AXIS))
        else:
            spec = state_spec(spec_on, mesh)
        placed = spec_axes(spec)
        if outside := sorted(placed & set(UNSPLIT_AXES)):
            raise ValueError(
                f"the rules place {_variable_path(path)} on {outside}; the data axis "
                f"holds the batch's replicas, and the stage axis the pipeline")
        if typed := sorted(placed & set(explicit_axes(mesh))):
            raise ValueError(
                f"the rules place {_variable_path(path)} on the Explicit axes {typed}; the "
                f"partitioner places parameters, over Auto axes (jax.make_mesh's axis_types)")
        return spec

    def _named(self, path, ndim: int) -> LogicalAxes | None:
        """The axes this layout names the leaf at `path` itself, read ahead of its module's: none here,
        torchax's `TorchLayout` by a module's torch names."""
        del path, ndim
        return None

    def _axes(self, path, ndim: int, rules: LogicalAxisRules | None = None) -> LogicalAxes | None:
        """The logical axes of the leaf at `path`: those this layout names it (`_named`), else those its
        module declared, or None. Under `rules`, those placement reads alone, whoever declares them (`ruled`):
        None is then the shape heuristic's, which placement, `check` and `validate` all ask here."""
        named = self._named(path, ndim)
        if named is not None and (rules is None or ruled(named, rules)):
            return named
        return declared_axes(path, ndim, rules)

    def _splitting(self, path, value) -> set[str]:
        """The parameter axes the rules could split the leaf at `path` over:
        those its declared names' rules name, or fsdp, which the shape
        heuristic splits an undeclared leaf over."""
        axes = self._axes(path, value.ndim, self.axis_rules)
        if axes is None:
            return {FSDP_AXIS}
        return set(parameter_axes(axis for name, assignment in self.axis_rules if name in axes
                                  for axis in mesh_axes(assignment)))

    def _kept_whole(self, path) -> bool:
        """Whether a leaf sits in the frozen collection `frozen_whole` keeps
        whole: `FROZEN` heads a variables tree, the tree placed or one of a
        train state's (`VARIABLE_FIELDS`). The optimizer's state mirrors the
        trained parameters' paths, so a module or a group named so is none."""
        variable = _within_variables(path) if self.frozen_whole else None
        return variable is not None and variable.collection == FROZEN

    def offloaded[TreeT](self, mesh: Mesh, tree: TreeT) -> Placement[TreeT]:
        """Return `shardings`, with the memory kind each leaf's path asks for.

        Leaves that `host_parameters` selects go to pinned host memory. Each
        leaf keeps the spec the rules give it, so a selected parameter is the
        same shard in another memory space, and its layer issues the same
        collectives as when the parameter stays on the device.

        Every pattern must match at least one variable, or this raises
        ValueError. A pattern that matches nothing is a typo or a stale path.
        Without the error the run would keep those weights on the device, and
        the only sign would be the memory it did not save. So each pattern is
        checked on its own.
        """
        placed = self.shardings(mesh, tree)
        return self._on_host(placed) if self.host_parameters else placed

    def held_shape(self, mesh: Mesh | AbstractMesh, path, shape: tuple[int, ...]) -> tuple[int, ...]:
        """The shape a placement holds the leaf at `path` (a variables tree's, or a train state's) of `shape`
        in, under the axes its module declared in context (`_declared`): a variable `host_parameters` names
        held in host memory, each of its vocabulary axes (a declared `vocab`, rows read by their ids alone)
        rounded up to a multiple of the devices its rule splits it over where they do not divide it, so its
        host shards stay split rather than copied whole to every host, the rows past it addressed by no id
        (row 19475); every other leaf as it is."""
        within = _within_variables(path)
        if (not self.host_parameters or within is None
                or not host_selected(self.host_parameters, _variable_path(within.path))
                or not looked_up(within.path, len(shape))):
            return shape
        return vocabulary_held(shape, self._axes(path, len(shape)) or (), rules=self.axis_rules, mesh=mesh)

    def _on_host[TreeT](self, placed: TreeT) -> TreeT:
        """`placed`, the shardings of a variables tree or a train state's, each variable `host_parameters`
        names (`_within_variables`) in pinned host memory, every pattern naming one."""
        def named(path) -> str | None:
            within = _within_variables(path)
            return None if within is None else _variable_path(within.path)

        paths = [path for at, _ in jax.tree_util.tree_flatten_with_path(placed)[0]
                 if (path := named(at)) is not None]
        unmatched = [pattern for pattern in self.host_parameters
                     if not any(host_selected((pattern,), path) for path in paths)]
        if unmatched:
            raise ValueError(
                f"host_parameters {unmatched} names none of this tree's "
                f"{len(paths)} variables; the paths start {sorted(paths)[:3]}")

        def memory_of(at, sharding):
            path = named(at)
            selected = path is not None and host_selected(self.host_parameters, path)
            return sharding.with_memory_kind("pinned_host") if selected else sharding

        return jax.tree_util.tree_map_with_path(memory_of, placed)

    def check(self, params: Variables, shardings: Placement[Variables], mesh: Mesh) -> None:
        """Refuse a placement that replicates too much of the model or ignores `host_parameters`.

        This is MaxText's guardrail (base.yml sharding_tolerance) against a
        mesh whose parameter axes divide none of the model's dimensions. On
        such a mesh the shape heuristic replicates every parameter, and nothing
        else reports it.

        MaxText measures the excess per-chip memory over perfect sharding
        across every parameter. This check takes the same ratio over the
        parameters of at least `min_shard` elements whose rules name a
        parameter axis this mesh splits. Smaller ones are replicated on
        purpose, so counting them would fail models that are merely small;
        one no rule splits over this mesh's axes is replicated by the mesh's
        choice, as a data axis replicates every parameter. The sequence and
        expert axes split only where they divide what the rules place on fsdp
        (`state_spec`), so a leaf they cannot split is the rules' to count,
        and a mesh of sequence or expert alone refuses none.

        Raises `LayoutRefused` when the replicated fraction is above
        `tolerance`, naming the five largest replicated parameters, and
        ValueError when `host_parameters` is set but every parameter in
        `shardings` stays on the device. A mesh whose parameter axes all have
        size 1 passes the replication check.
        """
        if self.host_parameters and not any(
                sharding.memory_kind == "pinned_host"
                for sharding in jax.tree.leaves(shardings)):
            raise ValueError(
                f"host_parameters {list(self.host_parameters)} keeps those weights "
                f"in pinned host memory, which a stack that fetches a layer's "
                f"parameters as it reaches it reads, and a layer its lookup table's rows; "
                f"this placement keeps every parameter on the device. Place the weights for "
                f"generation with a dew.inference.banks.LayerBanks source's place, or a fit's "
                f"through its Layout (Layout.hosted)")
        if all(mesh.shape[axis] == 1 for axis in parameter_axes(mesh.axis_names)):
            return

        path_leaves, _ = jax.tree_util.tree_flatten_with_path(unboxed(params))
        splits = {axis for axis in parameter_axes(mesh.axis_names) if mesh.shape[axis] > 1}
        with also_boxed(boxed_axes(params)):
            splittable = [bool(self._splitting(path, param) & splits)
                          for path, param in path_leaves]
        shardable_elements = 0
        replicated = []
        for (path, param), sharding, has_rule in zip(
                path_leaves, jax.tree.leaves(shardings), splittable, strict=True):
            elements = int(np.prod(param.shape, dtype=np.int64))
            if elements < self.min_shard or not has_rule or self._kept_whole(path):
                continue
            shardable_elements += elements
            if any(axis in mesh_axes(assignment)
                   for assignment in spec_partitions(sharding.spec)
                   for axis in parameter_axes(mesh.axis_names)):
                continue
            replicated.append((elements, jax.tree_util.keystr(path), param.shape))

        if not shardable_elements:
            return
        fraction = sum(elements for elements, _, _ in replicated) / shardable_elements
        if fraction <= self.tolerance:
            return

        details = "\n".join(
            f"  {name}: shape={tuple(shape)}, elements={elements}"
            for elements, name, shape in sorted(replicated, reverse=True)[:5])
        raise LayoutRefused(
            f"{fraction:.2%} of shardable parameter elements are replicated, over "
            f"the sharding tolerance of {self.tolerance:.2%}.\n"
            f"Largest replicated parameters:\n{details}")

    def validate(self, mesh: Mesh, state) -> Validation:
        """Report what `state` holds on `mesh` before the first step, and refuse a state a
        device cannot hold.

        MaxText prints each parameter's logical and physical sharding before it trains
        (`print_shardings_params`), and Megatron reports the weight and optimizer bytes a GPU
        holds from a formula over the model's config (`report_theoretical_memory`). Here both
        are read off the placement itself, so they hold for any rules, mesh and optimizer.

        `state` is placed, or is about to be: each leaf an array, or a `jax.ShapeDtypeStruct`
        carrying the `NamedSharding` it is placed with (`shardings`, `Trainer.shardings`), so
        nothing is allocated. The report (`Validation`) gives each leaf's split and the part each
        device holds, the bytes each device of `mesh` keeps between steps, the axes a batch's rows
        split over, the collectives a step runs over each axis (`Validation.collectives`), and the
        logical axes the variables declare that no rule names (`Validation.unbound`). A leaf in
        host memory (`host`), or on devices outside `mesh` (a CPU-owned state's companion), takes
        none of a device's memory. Rules naming an axis `mesh` lacks raise ValueError here, as
        `shardings` refuses them.

        Each device of `mesh` gives the bytes an allocation fails against (`dew._devices.device_memory`):
        its allocator's limit where it is this process's own, under whatever memory fraction the process
        set, and a compile-only GPU's derived from the memory stated for it, so a state is checked for
        GPUs on a host that holds none (`dew.nn.kernels.generation.compile_only_gpus`). A CPU device states
        none, and is not checked.

        Raises `LayoutRefused`, naming the device and what it holds by field, when a device
        would hold more than its capacity between steps: the state cannot be placed there,
        before any of the step's temporaries, which the plan checks against the compiled step
        (`dew.training.planning`).
        """
        self._refuse_unknown(mesh)
        leaves: dict[str, LeafPlacement] = {}
        devices = set(mesh.devices.flat)
        # The ids of `mesh`'s devices each leaf's mesh shares, matched as devices, not ids: a CPU
        # companion's devices number themselves as the accelerators do.
        shared: dict[Mesh, frozenset[int]] = {}
        # What the devices' own memory holds, leaf by leaf: its field, its devices, a device's bytes of it.
        held: list[tuple[str, frozenset[int], int]] = []
        flat = jax.tree_util.tree_flatten_with_path(state)[0]
        # The axes of `mesh` that split some variable, a mixture's experts' own split on their dimension
        # apart where its dispatch exchanges their rows over it (`expert_routes.exchange_axes`, its stated
        # dispatch read as `declared_dispatch` reads it): each device holds its experts whole, which no step
        # gathers (`dew.nn.moe`); a bank its mixture dispatches globally is gathered over them (row 19577).
        split: set[str] = set()
        # A variable's declared axes alone (`_within_variables`), read once for the experts' banks and the
        # axes no rule names (`_unbound`): a leaf outside the variables mirrors a parameter's path with
        # dimensions no declaration names (a DiLoCo outer copy, a loop's gathered layers). None where its
        # module declares none. The parameters placed by shape are those placement reads no axes of
        # (`leaf_spec`).
        with bound_rules(self.axis_rules), also_boxed(boxed_axes(state), boxed_dispatches(state)):
            stated = [self._axes(path, leaf.ndim) if _within_variables(path) is not None else None
                      for path, leaf in flat]
            # Each named once, whichever trees hold it (the variables, their EMA).
            by_shape = {_variable_path(inner.path): axes
                        for (path, leaf), axes in zip(flat, stated, strict=True)
                        if (inner := _within_variables(path)) is not None
                        and _variable_path(inner.path[:1]) == "params"
                        and self._axes(path, leaf.ndim, self.axis_rules) is None}
            retained = _retained_for_validation(flat, mesh)
        for index, (path, leaf) in enumerate(flat):
            sharding = leaf.sharding
            if sharding.mesh == mesh and _within_variables(path) is not None:
                apart = retained.get(index, frozenset())
                split |= {axis for axis in spec_axes(sharding.spec) if axis not in apart}
            # A sharding that names no memory places in its devices' default, their own.
            kind = sharding.memory_kind or "device"
            shard = sharding.shard_shape(leaf.shape)
            leaves[_variable_path(path)] = LeafPlacement(sharding.spec, shard, kind)
            if kind == "device":
                on = sharding.mesh
                if on not in shared:
                    shared[on] = frozenset(device.id for device in devices.intersection(on.devices.flat))
                held.append((_variable_path(path[:1]), shared[on], placed_bytes(leaf)))
        totals = collections.Counter()
        for _, ids, size in held:
            totals[ids] += size
        device_bytes = dict.fromkeys(mesh.device_ids.ravel().tolist(), 0)
        for ids, size in totals.items():
            for device in ids:
                device_bytes[device] += size
        limits = {device.id: limit for device in mesh.local_devices
                  if (limit := device_memory(device).get("bytes_limit")) is not None}
        _refuse_overfull(held, device_bytes, limits)
        with bound_rules(self.axis_rules):
            rows = batch_axes(mesh)
        paths = [path for path, _ in flat]
        return Validation(leaves, device_bytes, limits, rows, _implied_collectives(mesh, rows, split),
                          self._unbound(paths, stated), tuple(by_shape),
                          {path: axes for path, axes in by_shape.items() if axes is not None})

    def _unbound(self, paths: list[KeyPath], stated: list[LogicalAxes | None]) -> dict[str, tuple[str, ...]]:
        """The logical axes the variables at `paths` declare (`stated`) that no rule names, each with the
        leaves that declare it, read from every declaration: a box none of whose names a rule places too,
        which `shardings` leaves to the shape heuristic (`ruled`)."""
        named = {name for name, _ in self.axis_rules}
        found: dict[str, list[str]] = collections.defaultdict(list)
        for path, axes in zip(paths, stated, strict=True):
            for name in axes or ():
                if name is not None and name not in named:
                    found[name].append(_variable_path(path))
        return {name: tuple(held) for name, held in found.items()}


def _implied_collectives(mesh: Mesh, rows: tuple[str, ...], split: set[str]) -> dict[str, tuple[str, ...]]:
    """The collectives a training step runs over each axis of `mesh` above size one, by the role a
    placement gives the axis, in HLO's names (`dew.telemetry.trace.COLLECTIVES`).

    An axis whose devices each compute their own share of a batch, its rows (`rows`) or the
    sequence axis's positions, sums the step's loss and the gradients of what it holds whole
    (all-reduce). Where it also splits a variable (`split`), it gathers the variable whole to use
    it (all-gather) and sums each gradient into its shares (reduce-scatter), as fully sharded data
    parallelism does: a row axis, and the sequence axis, which holds the state in shares beside
    fsdp (`STATE_AXES`). These are the GPU's step's: XLA:CPU partitions a gradient's sum into
    shares as a whole sum each device slices (all-reduce), which no GPU program runs (a sequence
    axis of two H100s reduce-scatters, tests/test_layout_validation.py). An axis that splits a
    variable and no batch, tensor, sums the
    partial products of the width it splits (all-reduce). The stage axis hands each microbatch's
    activations on (collective-permute); the runs it splits are each stage's own, whose gradients no
    other stage sums. How the experts on the expert axis meet their tokens, an
    all-to-all or a gather by the layer's dispatch (`dew.nn.moe`), and the attention's exchange
    over the sequence axis, an all-to-all or a gather by its heads and lengths
    (`dew.nn.attention_parallel.sequence_parallel_attention`), are the model's choice, not the
    placement's, and are not named."""
    implied = {}
    for axis, size in mesh.shape.items():
        if size == 1:
            continue
        shares = axis in rows or axis == SEQUENCE_AXIS
        ops = ["all-reduce"] if shares or (axis in split and axis != STAGE_AXIS) else []
        if shares and axis in split:
            ops += ["all-gather", "reduce-scatter"]
        if axis == STAGE_AXIS:
            ops.append("collective-permute")
        if ops:
            implied[axis] = tuple(ops)
    return implied


class Overfull(LayoutRefused):
    """A state some device would hold more of than it has (`Layout.validate`): the bytes the device furthest
    over holds past its room (`short`) and its bytes of each field of the state (`fields`), which a layout
    keeping some of them in the host's memory frees (`dew.training.streaming`)."""

    def __init__(self, message: str, short: int, fields: Mapping[str, int]):
        super().__init__(message)
        self.short, self.fields = short, dict(fields)


def _refuse_overfull(held: list[tuple[str, frozenset[int], int]], device_bytes: Mapping[int, int],
                     limits: Mapping[int, int]) -> None:
    """Refuse a state some device of the pool would hold more of than its `limits`, on every process alike
    (`Layout.validate`): each process reads its own devices' limits, from `held`, both by device id, and the
    refusal names the device furthest over of any process and its bytes by field, so every process chooses
    the run's next layout off one reading (`dew.training.streaming.spill_need`; a process whose own devices
    held the state, its peer's refused, left the pool's agreement unrefused)."""
    found = None
    if over := [device for device, limit in limits.items() if device_bytes[device] > limit]:
        fullest = max(over, key=lambda device: device_bytes[device] - limits[device])
        fields = collections.Counter()
        for field, ids, size in held:
            if fullest in ids:
                fields[field] += size
        found = [device_bytes[fullest] - limits[fullest], dict(fields), fullest, device_bytes[fullest],
                 limits[fullest]]
    every = [each for each in from_every_process(found) if each is not None]
    if not every:
        return
    short, fields, fullest, size, limit = max(every, key=lambda each: each[0])
    parts = ", ".join(f"{field} {taken / 2 ** 30:.2f}"
                      for field, taken in sorted(fields.items(), key=lambda each: -each[1]))
    raise Overfull(
        f"device {fullest} would hold {size / 2 ** 30:.2f} GiB of the state between steps "
        f"({parts} GiB), over the {limit / 2 ** 30:.2f} GiB it has. Split the state over more "
        f"devices (a larger fsdp axis), keep the optimizer state and the EMA in pinned host memory "
        f"(Layout(host=('opt_state', 'ema'))), or keep Adam's moments in bfloat16 "
        f"(AdamW(state_dtype='bfloat16'))", short, fields)


def placeable(field) -> bool:
    """Whether a device can hold every leaf of `field`: arrays of numbers, or
    their shapes (`jax.ShapeDtypeStruct`) where a run reads a batch before
    placing it, not strings, bytes or Python objects, such as a caption or
    an image's catalog URL."""
    return all(isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct)) or (
        not isinstance(leaf, (str, bytes)) and np.asarray(leaf).dtype.kind not in "OSUV")
        for leaf in jax.tree.leaves(field))


def _shards(tree, placement=None, memory: str | None = None):
    """Visit each device array once, with its placement and the size of one shard."""
    leaves = jax.tree.leaves(tree)
    placed = None if placement is None else jax.tree.leaves(placement)
    if placed is not None and len(placed) != len(leaves):
        raise ValueError(f"a placement of {len(placed)} leaves places a tree of {len(leaves)}")
    for index, leaf in enumerate(leaves):
        if isinstance(leaf, jax.Array | jax.ShapeDtypeStruct):
            sharding = leaf.sharding if placed is None else placed[index]
            if memory is None or (sharding.memory_kind or "device") == memory:
                yield sharding, math.prod(sharding.shard_shape(leaf.shape)) * leaf.dtype.itemsize


def placed_bytes(tree, placement: Placement | None = None, *, device: Hashable | None = None,
                 memory: str | None = None) -> int:
    """One shard per array, optionally restricted to a memory kind and a particular device."""
    return sum(size for sharding, size in _shards(tree, placement, memory)
               if device is None or device in sharding.device_set)


def device_bytes(tree, devices, placement: Placement | None = None, *, memory: str | None = None
                 ) -> dict[Hashable, int]:
    """Total each distinct placement once, then credit the devices holding its shards."""
    sizes = collections.Counter()
    for sharding, size in _shards(tree, placement, memory):
        sizes[sharding] += size
    return {device: sum(size for sharding, size in sizes.items() if device in sharding.device_set)
            for device in devices}


ALLOCATION_BYTES = 256
"""The unit a BFC pool rounds each request up to (openxla/xla's tsl/framework/bfc_allocator.cc,
`kMinAllocationSize`): a shard of 4 bytes takes 256 of its pool."""


def charged(size: int) -> int:
    """The bytes a device's allocator charges an allocation of `size` (`ALLOCATION_BYTES`)."""
    return -(-size // ALLOCATION_BYTES) * ALLOCATION_BYTES


def allocation(tree) -> tuple[int, int]:
    """Return allocator charge and the payload XLA counts among its arguments."""
    sizes = [size for _, size in _shards(tree)]
    return sum(map(charged, sizes)), sum(sizes)


def allocated_bytes(tree) -> int:
    return allocation(tree)[0]


_FIXED_DTYPES = frozenset((
    np.dtype(jax.numpy.bfloat16), np.dtype(np.float32), np.dtype(np.float16),
    np.dtype(np.int32), np.dtype(np.uint32), np.dtype(np.bool_),
))


def placed_shapes[TreeT](tree: TreeT, placement: Placement[TreeT], *, weak: bool = False) -> TreeT:
    """`tree`'s arrays as their shapes, each carrying where `placement` puts it: what a
    lowering, a restore and `Layout.validate` read of a state not yet placed. Each in the dtype a
    program reads it as: a host float64 leaf a float32 one where x64 is off. Strongly typed, as a state
    placed from them is; weakly typed where `weak` and the leaf is (`weak_typed`): a host step's pass over
    the shapes of the arrays its calls take, which keys its programs as those calls do
    (`dew.training.execution`, `OuterProgram.abstract_of`)."""
    def _placed_leaf(leaf, sharding):
        kind = type(leaf)
        if kind is jax.ShapeDtypeStruct:
            dt = leaf.dtype
            canon = dt if dt in _FIXED_DTYPES else jax.dtypes.canonicalize_dtype(
                dt, allow_extended_dtype=True)
            is_weak = weak and leaf.weak_type
            if (canon == dt and leaf.sharding == sharding and leaf.weak_type == is_weak
                    and leaf.format.layout is None):
                return leaf
            return jax.ShapeDtypeStruct(leaf.shape, canon, sharding=sharding, weak_type=is_weak)
        dt = leaf.dtype
        canon = dt if dt in _FIXED_DTYPES else jax.dtypes.canonicalize_dtype(dt, allow_extended_dtype=True)
        shape = leaf.shape if isinstance(leaf, jax.Array | np.ndarray) else np.shape(leaf)
        return jax.ShapeDtypeStruct(shape, canon, sharding=sharding, weak_type=weak and weak_typed(leaf))

    return jax.tree.map(_placed_leaf, tree, placement)


def weak_typed(leaf: jax.typing.ArrayLike | jax.ShapeDtypeStruct) -> bool:
    """Whether `leaf`, an array, a shape or a host value, is weakly typed: a host value never is."""
    if isinstance(leaf, jax.Array):
        return jax.typeof(leaf).weak_type
    return leaf.weak_type if isinstance(leaf, jax.ShapeDtypeStruct) else False


@runtime_checkable
class RefinesLayout(Protocol):
    """A model that places its own tree's leaves: a tier-3 model's torch-named tree, which no module
    declares axes for, placed by its tensor-parallel plan (`dew.interop.torchax_fallback.TorchLayout`).
    A run's objective (`Objective.placement`) and a source's load hand it the run's layout, and it keeps
    every choice the layout makes."""

    def placement(self, layout: Layout) -> Layout: ...


def link_topology(mesh: Mesh, axis: str) -> str:
    """What a figure of `mesh`'s `axis` is a figure of: the axis, the mesh's axes and their widths in
    order, and its devices in the mesh's order, each by id, process, kind and slice. A device's id is
    its place in its system, so two meshes of one shape over other devices, or over the same devices
    grouped otherwise along the axis, are other links; one built again over the same placement is the
    same."""
    devices = [[device.id, device.process_index, device.device_kind, _slice(device)]
               for device in mesh.devices.flat]
    return json.dumps([axis, [[name, width] for name, width in mesh.shape.items()], devices])


__all__ = ["Layout", "LeafPlacement", "MeshSpec", "RefinesLayout", "Validation"]
