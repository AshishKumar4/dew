"""Save and restore a run's training state and data position with Orbax.

A checkpoint holds every train-state field `TrainState` marks checkpointed
(`dew.state.CHECKPOINTED`): the clocks, the variables, the optimizer
state, the EMA, the key, the loss scaler and a partial accumulation window,
and, when the data iterator can report one, `position`. The narrow compute
copies derive from the variables and are rebuilt on resume. A position
is either global, which any partition of the data can read, or one share's own
offset, which only a reader of that same share can read; `dew._position` marks
the difference and `read_position` acts on it. A state that is not a training
run's, such as a simulation's, is saved as a mapping of arrays and restored
through a mapping template, with the same asynchronous writes, retention and
step index.

The EMA copy is stored as its difference from the weights, the run's and each
DiLoCo group's (`_averages_held`). Each EMA leaf with
its weight's floating dtype and shape is stored as the XOR of the two, split
into byte planes (a leading uint8 axis, least significant byte first). An
average agrees with the weights it follows in its leading bits, and the zstd
compression Orbax applies to every array stores the resulting runs of zeros
cheaply: the EMA of a 176M-parameter DiT at step 1.35M takes 25% fewer bytes.
The step's custom metadata records which leaves are stored this way, so
`restore` and `stored` return them bit for bit as they were trained, and a
checkpoint that records none reads as it was written.

Each kept step stores its weights whole; a best step is not a delta of the
latest. Measured on a 1.8M-parameter byte-level decoder trained 3,000 steps
on Tiny Shakespeare (AdamW, warmup and cosine decay), with each step written
through these same Orbax writes: an earlier step's parameters stored as XOR
planes against the latest take 8% fewer bytes 2,700 steps back, 15% fewer
1,000 back, 23% fewer 100 back and 30% fewer 10 back, and its Adam moments
7% to 17% fewer. Over a best and a latest step that is 4% to 15% of their
parameters' bytes. Storing one step against another would make retention keep
a base alive while any delta reads it, or re-encode the best step at every
save, which that saving does not pay for.

Besides the persistent directory, a run can keep a local checkpoint on every
host, written more often, so a preempted pod resumes from its own disks rather
than from remote storage. This is Orbax's emergency checkpointing
(orbax.checkpoint.experimental.emergency). The local checkpoints are built here
from the same pieces it uses, an `ArrayHandler` with no primary host and no
replica dedup, so every process writes every shard it holds. Orbax's manager
itself is not used, for two reasons: it takes over the persistent directory
with a single fixed-shape state item (no metrics, so no best step, and no room
for the per-process data position), and it restores a local checkpoint only
where each data-parallel replica is a whole set of hosts, which is not true
when the fsdp axis spans hosts. The semantics match Orbax's: two directories,
and the newest checkpoint every process can read wins.

A host that lost its local copy (replaced, its disk wiped, or killed before its
write landed) recovers it from the replicas that hold it, as Orbax's emergency
manager restores a slice from a surviving one: where every shard such a process
held has a copy on a process that still holds the newest local step (the
data-parallel replicas of a layout whose fsdp axis stays within hosts), the
newest local step is still the pool's (`_local_latest`), the others restore it
from their disks, and each shard reaches the process that lost it from one
replica, over the mesh's own collectives (`_from_replicas`). A layout whose
shards have no replica on another host sends the pool to the persistent
checkpoint, as before.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import datetime
import json
import math
import threading
from collections.abc import Callable, Mapping, Sequence, Set
from types import TracebackType
from typing import TYPE_CHECKING, Literal, overload

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from etils import epath
from orbax.checkpoint.checkpoint_manager import AsyncOptions, MultiprocessingOptions
from orbax.checkpoint.checkpoint_managers import preservation_policy as preservation

from dew import _records
from dew._cleanup import attempted
from dew._coordination import agreed, broadcast_from_process_zero, from_every_process, seen_by_every_process
from dew._files import is_uri, write_atomically
from dew._records import JSON, duration, json_value, record, share, text
from dew.batch import PARAMETER_ROOTS, Variables, under_roots
from dew.checkpoints import _host
from dew.checkpoints._integrity import _digest
from dew.checkpoints._laid import NOT_LAID, Envelope as Envelope, _Laid
from dew.checkpoints._packed import _stored, _stored_template, _unstored
from dew.checkpoints._payloads import (
    _NEEDS,
    MODEL,
    ONE_ITEM,
    PROFILES,
    PROJECTED,
    RESUME,
    ROLES,
    _facts,
    _from_payloads,
    _frozen_held,
    _held_payloads,
    _in_payloads,
    _payload,
    _profile_path,
    _refuse_cut_resume,
    _refuse_profiles_alone,
    _refuse_whole_item,
    _StepFacts,
)
from dew.checkpoints._published import (
    Retained,
    generation,
    merged,
    published_for,
    published_records,
    published_scores,
    swept,
)
from dew.checkpoints._replicas import Grid, _covered, _from_replicas, _zeros
from dew.checkpoints._state_trees import (
    TreePath,
    _at,
    _averaged,
    _by_path,
    _clip_states_unpooled,
    _decode_delta,
    _ema_deltas,
    _from_delta_planes,
    _held_apart,
    _item_metadata,
    _named,
    _plane_template,
    _profile_record,
    _profiles_at,
    _snapshot_weights,
    _variable_trees,
    _with,
    _with_ema_deltas,
    ahead_done,
    parameter_storage,
)
from dew.checkpoints._step_records import (
    Selected,
    counted_processes,
    gather_positions,
    read_position,
    step_record,
)
from dew.checkpoints.averaging import (
    Averaged as Averaged,
    NotOneModel as NotOneModel,
    averaged as averaged,
    averaged_pinned as averaged_pinned,
)
from dew.checkpoints.submesh import SubmeshArrays, save_args
from dew.mesh import LogicalAxes
from dew.nn import sharding
from dew.nn.finite import refuse_non_finite
from dew.nn.precision import at_least_fp32
from dew.registry import from_record, to_record
from dew.telemetry.profile import region

if TYPE_CHECKING:
    import optax
    from flax.training.dynamic_scale import DynamicScale

    from dew.data.dataset import DataPartition
    from dew.data.text import Tokenizer
    from dew.distributed.host import HostPlacement
    from dew.interop.weights import Storage
    from dew.state import Accumulation, TrainState

# One field of the train state as a checkpoint holds it: a scalar array, a
# tree of arrays, or one of the records the state carries beside them. The
# gathered data position rides along under its own name as uint8 rows.
type StateLeaf = (jax.Array | np.ndarray | Variables | optax.OptState
                  | DynamicScale | Accumulation | None)

Resume = Literal["auto", "require", "never"]
"""Whether a run continues its directory's latest checkpoint (`Checkpoints.resumed`)."""

FROZEN_STORE = "frozen"
"""The directory beside the steps that holds every variables collection but
`params` once, the run's and each DiLoCo group's (`_variable_trees`), under the
digest of its content (`_digest`). A step records
each collection's digest and holds `params` and the optimizer state itself,
so weights no step moves (a LoRA run's frozen base, a pipeline's towers) are
written once a run, and a collection a step does move (batch statistics) is
written again only when it changes. A digest no kept step records is
deleted. The step names it relative to the run directory, so a copied run
still restores."""

RUN_FILE = "run.json"
COOLDOWN_FILE = "cooldown.json"
"""The cooldown branch a run began at a step and has not finished (`Checkpoints.cooldown`), kept beside
the step's checkpoint, which it outlives: a resume from that step runs it first."""
"""The one file at the root of every run directory, beside its steps, that
makes it a run: what `dew.pipeline` looks for, locally and on the Hub, and
what `dew.io.publish` ships with a step. A run built from a config holds the
class record `RunConfig.save` writes, which rebuilds it; a run defined in
Python holds `PYTHON_RUN`, which its first checkpoint writes."""

PYTHON_RUN: dict[str, JSON] = {
    "rebuildable": False,
    "defined": "in Python, without a recorded RunConfig: each checkpoint records the inference "
               "declaration it loads by, and no record rebuilds the run. A run built as a "
               "dew.config.RunConfig in Python, and trained by its run(), writes a run.json that rebuilds it "
               "(docs/recipes.md, Python experiments)",
}
"""The root record of a run defined in Python (`RUN_FILE`), beside which the trainer's checkpoints say
why its record cannot rebuild it (`Checkpoints.python_run`)."""


REPLICA_SLICE_BYTES = 1 << 20
"""The least a replica writes of an array whose copies the save's devices hold (Orbax's
`min_slice_bytes_for_replica_parallel`); a smaller one is written whole by one replica. Orbax's standard
handler cuts every replicated array across its replicas however small, a slice program each, which made a
run's saves several times slower than slices of at least 1 MiB (row 3512)."""


def _types() -> ocp.type_handlers.TypeHandlerRegistry:
    """Orbax's standard type handlers (`supported_types`), its jax.Array handler cutting no replica's
    slice below `REPLICA_SLICE_BYTES`. Built through Orbax's public API, that handler keeps no array
    metadata store, by which alone Orbax types a key it reads, so a step records each key's
    implementation itself (`key_record`), which a restore types the key's data by (`_keyed`)."""
    arrays = SubmeshArrays(min_slice_bytes_for_replica_parallel=REPLICA_SLICE_BYTES)
    return ocp.type_handlers.create_type_handler_registry(*(
        (kind, arrays if kind is jax.Array else ocp.type_handlers.get_type_handler(kind))
        for kind in ocp.type_handlers.supported_types()))


def _handler(**options) -> ocp.PyTreeCheckpointHandler:
    """Orbax's pytree handler as every save of Dew's takes it: moving its arrays to pinned host memory
    with an explicit copy before it reads them, on every backend whose devices have that memory (a
    CPU's do, as a GPU's), which Orbax leaves to GPUs by default. Its implicit read instead would be
    refused under a steady state's transfer guard (tests/steady_state.py), which Dew's JAX build holds
    a CPU array's reads to as a GPU's. Its types are Dew's (`_types`) where `options` name none."""
    return ocp.PyTreeCheckpointHandler(enable_pinned_host_transfer=True,
                                       **{"type_handler_registry": _types(), **options})


ORDERED_DIRECTORIES = AsyncOptions(create_directories_asynchronously=False)
"""A local save creates its step's tmp directory, then its items', before it returns.

orbax 0.12.4 creates them by default in background threads that wait on
signals keyed by the save's operation id alone (google/orbax#3621), so in a
pool another process's "directories created" can release this process's
item writer early. Its `parents=True` mkdir then creates the step's
directory, and the step's own `exist_ok=False` mkdir raises FileExistsError
(a CI shard's pool hung on it). Two-process local runs on two cores raised
it in 13 of 53 with the threads unordered and in 0 of 70 with them in
order. In order, a save call on local disk took 14.0 ms against 6.9.

Only the local manager, whose processes each write a directory of their
own, takes it. The persistent manager's primary creates one shared
directory, and its signal is meant to release every process's writer, so
a key shared across processes is the design there; its saves keep
creating directories in the background, which matters on GCS, where a
synchronous mkdir chain costs far more than on local disk."""


def location(directory: str) -> epath.Path:
    """Return the directory a run writes to: a bucket URI unchanged, a local path made absolute.

    `epath` reads and writes both, but `Path.resolve` turns `gs://bucket/run`
    into a local `gs:/bucket/run`, so only a path with no scheme is resolved.
    """
    path = epath.Path(directory)
    return path if is_uri(directory) else path.resolve()


def _grids_recorded(written: Mapping[str, JSON]) -> JSON:
    """The grids a local step records (`Grid.each`), one a mesh: a step an earlier Dew wrote records its one
    mesh's alone (`grid`), read as the list of it."""
    if "grids" in written:
        return written["grids"]
    return None if written.get("grid") is None else [written["grid"]]


@dataclasses.dataclass(frozen=True)
class Keep:
    """Keeps the union of the latest steps, periodic steps, wall-time-spaced steps and a predicate's steps.

    `interval` keeps checkpoints at least this much wall time apart; it does
    not keep every old checkpoint. `where` receives a retained-step record
    with its metrics. `weights_only` keeps the steps `every`, `interval` and
    `where` keep, beyond the latest, as their model alone (`ROLES`): the newest
    steps stay whole for a resume, and an archive of a long run holds no
    optimizer state it never resumes.
    """
    latest: int = 2
    every: int | None = None
    interval: datetime.timedelta | str | None = None
    where: Callable[[Kept], bool] | None = dataclasses.field(default=None, metadata={'record': False})
    weights_only: bool = False

    def __post_init__(self):
        if self.latest < 0 or (self.every is not None and self.every < 1):
            raise ValueError("Keep needs latest >= 0 and every >= 1")
        interval = duration(self.interval) if isinstance(self.interval, str) else self.interval
        if interval is not None and interval.total_seconds() <= 0:
            raise ValueError("Keep.interval must be positive")
        object.__setattr__(self, 'interval', interval)


@dataclasses.dataclass(frozen=True)
class Ranking:
    """How an evaluation ranked these weights; checkpoint storage records it without computing it."""
    metric: str
    value: float
    mode: Literal['min', 'max'] = 'min'
    top: int = 1
    weights_only: bool = False

    @property
    def score(self) -> float | None:
        """The value as a lower-is-better score, None where it ranks nothing (a nonfinite value)."""
        if not math.isfinite(self.value):
            return None
        return self.value if self.mode == 'min' else -self.value


def _recorded_rank(metrics):
    # Orbax records the metrics file only when best_fn is configured. The
    # retention policy and named readers use every independently stored rank;
    # this hands orbax the first, or None for a save that recorded none.
    return metrics.get(next((key for key in metrics if key.startswith('checkpoint/rank/')), None))


class Metrics(Mapping):
    """Recorded scalars indexed by their names or by the objects that produced them."""
    def __init__(self, values: Mapping[str, float]):
        self._values = values

    def __getitem__(self, key):
        from dew.scores import recorded_name

        return self._values[key if isinstance(key, str) else recorded_name(key, self._values)]

    def __iter__(self):
        return iter(self._values)

    def __len__(self):
        return len(self._values)


@dataclasses.dataclass(frozen=True)
class Kept:
    step: int
    metrics: Metrics
    ranked_by: str | None
    """The ranking the step is ranked by: its save's primary, else its first."""
    mode: str | None
    """That ranking's direction, 'min' or 'max'; None where it scored the step nothing."""
    kind: str = 'state'
    """'state' for a train state, 'weights' for a step that holds its model
    alone (a weights-only snapshot, or a step kept for its model past the
    latest), 'profiles' for a step kept for its post-hoc EMA profiles alone,
    'tree' for a mapping saved in place of a train state."""
    rankings: Mapping[str, dict] = dataclasses.field(default_factory=dict)


def _kept(step: int, metrics: Mapping[str, float], custom: Mapping, payloads: Sequence[str]) -> Kept:
    """The record of the step saved with `metrics` and `custom` metadata, which holds `items`."""
    rules = custom.get('rankings') or {}
    kind = ('tree' if custom.get('tree') else
            'weights' if custom.get('weights_only') or (MODEL in payloads and RESUME not in payloads) else
            'profiles' if tuple(payloads) == (PROFILES,) else 'state')
    ranked_by = custom.get('primary') or next(iter(rules), None)
    return Kept(step=step, metrics=Metrics(metrics), ranked_by=ranked_by,
                mode=rules.get(ranked_by, {}).get('mode'), kind=kind, rankings=copy.deepcopy(rules))


def _step_custom(step_directory: str) -> Mapping[str, object] | None:
    """The custom metadata the step at `step_directory` records, Orbax reading the step's metadata alone,
    opening no manager; None for a directory that is no Orbax step. One whose metadata does not read
    raises, naming it."""
    if not (epath.Path(step_directory) / "_CHECKPOINT_METADATA").exists():
        return None
    try:
        return ocp.metadata.get_step_metadata(step_directory).custom_metadata or {}
    except ValueError as error:
        raise ValueError(f"{step_directory}'s step metadata does not read") from error


def step_artifact(step_directory: str) -> JSON:
    """The inference declaration the step at `step_directory` records (`Checkpoints.artifact`,
    `_step_custom`); None where it records none, holds no model (kept for its profiles alone) or is no
    Orbax step."""
    custom = _step_custom(step_directory)
    if custom is None or not {MODEL, ONE_ITEM} & set(_held_payloads(step_directory)):
        return None
    return json_value(custom.get("artifact"), "artifact")


def frozen_entries(step_directory: str) -> list[str]:
    """The `FROZEN_STORE` entries the step at `step_directory` records (`_step_custom`) of the items it holds
    (`_frozen_held`), relative to its run directory, which `dew.io.publish` carries beside it; none for a
    directory that is no Orbax step."""
    custom = _step_custom(step_directory)
    frozen = {} if custom is None else _frozen_held(record(custom.get("frozen") or {}, "frozen"),
                                                    _held_payloads(step_directory))
    digests = {text(digest, "frozen digest") for names in frozen.values()
               for digest in record(names, "frozen").values()}
    return [f"{FROZEN_STORE}/{digest}" for digest in sorted(digests)]


def _check_shared(directory: str) -> None:
    """Refuse a directory the processes of a pool do not all see.

    Orbax writes one checkpoint across a pool: every process writes the
    shards it holds, process 0 writes the metadata and commits the step once
    they all have, and a restore reads shards other processes wrote. On
    disks of their own, process 0 commits a step without the others' shards
    while they see no step at all, so a resume trains different states on
    different processes. Process 0 leaves a file in the directory and every
    process looks for it; a bucket is one store for every process already.
    """
    if jax.process_count() == 1 or is_uri(directory):
        return
    blind = [index for index, saw in enumerate(seen_by_every_process(directory)) if not saw]
    if blind:
        raise ValueError(
            f"The checkpoint directory {directory} is not shared: process(es) {blind} of "
            f"{jax.process_count()} do not see the file process 0 wrote there. A checkpoint "
            f"is written by every process of the pool and read back by any, so the "
            f"directory has to be one every process reads and writes, on a shared "
            f"filesystem or in a bucket. Each host's own disk can hold local checkpoints "
            f"beside it (local_directory). A process may miss it holding a lookup it cached before the "
            f"directory or one above it was moved or remade on an NFS server (`lookupcache`).")


def _landed_in_place(store: ocp.CheckpointManager, tree: Mapping[str, object]) -> None:
    """A save of `tree` by `store` landed before it returns where orbax writes an array of it from the
    array's own buffer: the persistent and the local save alike. Orbax copies each array to host memory
    before its async write and holds the copy until the write lands. An array already in pinned host
    memory, as a host layout keeps the optimizer state and the EMA copy, stays where it is (`np.asarray` of
    it is a view), so the caller's buffer is what the write reads, and the step after a save donates that
    buffer: a GPU refuses ("Donation requested for buffer with external reference")."""
    if any(isinstance(leaf, jax.Array) and leaf.sharding.memory_kind == "pinned_host"
           for leaf in jax.tree.leaves(tree)):
        with region("checkpoint.write_in_place"):
            store.wait_until_finished()


def placement(tree: Mapping[str, StateLeaf]) -> dict[str, str]:
    """Return the placement of each array leaf of `tree` as a string, keyed by path:
    its sharding and which slice of it each of this process's devices holds.

    A pool's local checkpoint restores onto this placement and no other (`_check_placement`). The sharding's
    text names its mesh's axes and sizes but not the order of its devices, and two
    meshes over the same devices in another order give each process other slices."""
    def owned(leaf) -> str:
        slices = leaf.sharding.addressable_devices_indices_map(leaf.shape)
        held = sorted((device.id, tuple((index.start, index.stop) for index in indices))
                      for device, indices in slices.items())
        return f"{leaf.sharding} holding {held}"

    leaves, _ = jax.tree_util.tree_flatten_with_path(tree)
    return {jax.tree_util.keystr(path): owned(leaf)
            for path, leaf in leaves
            if isinstance(leaf, (jax.Array, jax.ShapeDtypeStruct)) and leaf.sharding is not None}


def _read(want, dtype) -> ocp.ArrayRestoreArgs:
    """How a stored leaf is read for its template leaf `want` (None where there is none): in `dtype`, which
    Orbax casts it to on the host, where `want` places it (a leaf `want` does not place, where it was saved),
    or on the host where there is no template or JAX cannot hold that dtype now (a float64 saved with x64 on,
    read with it off). A step's leaves read in the template's dtype; a stored collection's in its own, which
    its digest checks, and `_placed` casts and places them. A key reads as its data."""
    if jnp.issubdtype(dtype, jax.dtypes.prng_key):
        return ocp.ArrayRestoreArgs(sharding=getattr(want, 'sharding', None))
    if want is None or jax.dtypes.canonicalize_dtype(dtype) != np.dtype(dtype):
        return ocp.ArrayRestoreArgs(restore_type=np.ndarray)
    return ocp.ArrayRestoreArgs(sharding=getattr(want, 'sharding', None), dtype=dtype,
                                global_shape=getattr(want, 'shape', None))


def _keyed(leaf, want, keys: Mapping[str, str]):
    """A key `want` asks for, read (`_read`) as its key data, which no array metadata store types (`_types`):
    a key of the implementation the step records for `want`'s dtype (`key_record`), or of a concrete `want`'s
    own; its key data where neither names one (a step an earlier Dew wrote), which `request_key` types."""
    if jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key):
        return leaf
    impl = keys.get(want.dtype.name)
    if impl is None and isinstance(want, jax.Array):
        impl = jax.random.key_impl(want)
    return leaf if impl is None else jax.random.wrap_key_data(leaf, impl=impl)


def _placed(tree, template, keys: Mapping[str, str]):
    """`tree`'s read leaves as `template` holds them, in its dtypes and
    placements. A concrete template leaf the checkpoint lacks comes back
    itself, and a key as a key of the implementation its step records (`_keyed`)."""
    def placed(leaf, want):
        if jnp.issubdtype(want.dtype, jax.dtypes.prng_key):
            return _keyed(leaf, want, keys)
        if leaf is want or (isinstance(leaf, jax.Array) and leaf.dtype == want.dtype):
            return leaf
        sharding = getattr(want, 'sharding', None)
        if isinstance(leaf, np.ndarray) and sharding is not None:
            # A host leaf cast on the host and put where it is wanted, no other device holding it on the way.
            return jax.device_put(leaf.astype(want.dtype), sharding)
        value = jnp.asarray(leaf).astype(want.dtype)
        return value if sharding is None else jax.device_put(value, sharding)
    return jax.tree.map(placed, tree, template)


def _keys(snapshot: _StepFacts) -> Mapping[str, str]:
    """The implementation of each key a step holds, by its dtype's name (`key_record`); none for a
    step an earlier Dew wrote."""
    return (snapshot.custom_metadata or {}).get("keys") or {}


def _refuse_reshaped(template, stored, where: str) -> None:
    """Refuse the leaves of `template` that `stored` (Orbax's metadata) holds
    in another shape, by their names; a key is stored as its key data."""
    held = ocp.tree.to_flat_dict(stored)
    wrong = [f"{'/'.join(name)} {tuple(held[name].shape)} for {tuple(want.shape)}"
             for name, want in ocp.tree.to_flat_dict(template).items()
             if name in held and not jnp.issubdtype(want.dtype, jax.dtypes.prng_key)
             and tuple(held[name].shape) != tuple(want.shape)]
    if wrong:
        raise ValueError(f"The checkpoint at {where} holds {', '.join(wrong[:6])}"
                         f"{f' and {len(wrong) - 6} more' if len(wrong) > 6 else ''}: restore it into "
                         f"the shapes it was written with.")


def _paths(tree) -> set[str]:
    """`tree`'s leaves' paths by their names alone (`keystr`'s simple form): a registered dataclass's
    fields (a packed bank's, `dew.nn.kernels.formats.NvFp4`) are attributes in a tree and keys in Orbax's
    metadata of it, the same leaves at the same paths."""
    return {jax.tree_util.keystr(path, simple=True, separator="/")
            for path, _ in jax.tree_util.tree_flatten_with_path(tree)[0]}


def _refuse_lacking(lacking: set[str], where: str, unread: Set[str] = frozenset()) -> None:
    """Refuse a template whose leaves `lacking` the checkpoint at `where` does not hold, naming what it
    holds in their place: its `unread` leaves, those the template does not ask, beside a lacking one (a
    layout another model or an earlier Dew wrote, a projection group's members stored packed among them).
    Paths are `_paths`'."""
    if lacking:
        names = sorted(lacking)
        beside = {name.rsplit("/", 2)[0] for name in names}
        instead = sorted(name for name in unread if name.rsplit("/", 2)[0] in beside)
        more = " and more" if len(instead) > 4 else ""
        held = f" It holds {', '.join(instead[:4])}{more} in their place." if instead else ""
        raise ValueError(
            f"The checkpoint at {where} holds no {', '.join(names[:6])}"
            f"{f' or {len(names) - 6} more leaves' if len(names) > 6 else ''}, which this run's state has: "
            f"another model or objective wrote it, or an earlier Dew that laid them out otherwise.{held} "
            f"Restore it with the model and the Dew that wrote it, or start a fresh run from its weights.")


RETIRED_RATE = ("learning_rate_scale", "learning_rate_shape")
"""The hyperparameters Dew's optimizer injected before it held a schedule's own rate fields
(`dew.optim_schedules.RateState`): a rate's scale and its schedule's shape, two scalars side by side in an
injected state's hyperparameters, which a resume refuses by name rather than as a mismatched tree."""


INJECTED_STATE = ("count", "hyperparams", "inner_state")
"""The fields of Optax's injected state (`optax.inject_hyperparams`), which a checkpoint's metadata
holds as a mapping's keys, as Orbax names a NamedTuple's."""


def _retired_rate(tree) -> bool:
    """Whether a checkpoint's optimizer-state metadata `tree` holds the retired rate: an injected
    state (`INJECTED_STATE`) whose hyperparameters hold both of `RETIRED_RATE`, and not a param group
    or a parameter of either name, which sits in a group's states or a parameter's moments."""
    if isinstance(tree, Mapping):
        held = tree.get("hyperparams") if set(INJECTED_STATE) <= tree.keys() else None
        if isinstance(held, Mapping) and set(RETIRED_RATE) <= held.keys():
            return True
        return any(_retired_rate(value) for value in tree.values())
    return isinstance(tree, list | tuple) and any(_retired_rate(value) for value in tree)


def _written(state_tree: Mapping[str, StateLeaf], placed: Mapping[str, str]) -> Mapping[str, StateLeaf]:
    """`state_tree` without the arrays a local step did not write (`placed`, its leaves' `placement` by
    path): leaves a restore's template holds made, which the restore keeps as they are (`restore`), so
    where they lie is no step's (row 5628)."""
    def kept(path: jax.tree_util.KeyPath, leaf):
        unwritten = isinstance(leaf, jax.Array) and jax.tree_util.keystr(path) not in placed
        return None if unwritten else leaf

    return jax.tree_util.tree_map_with_path(kept, dict(state_tree))


def _merged(written: Mapping[str, StateLeaf], whole: Mapping[str, StateLeaf]) -> dict:
    """`written` (`_written`'s, a leaf the step never wrote None) with each such leaf `whole`'s."""
    return jax.tree.map(lambda leaf, given: given if leaf is None else leaf, dict(written), dict(whole),
                        is_leaf=lambda leaf: leaf is None)


def _state_tree(template, stored) -> dict:
    """The fields of `template` (a state, or a mapping read whole) a step holding `stored` restores: every
    checkpointed one but an optional one it holds none of (`OPTIONAL`)."""
    from dew.state import CHECKPOINTED, OPTIONAL
    if isinstance(template, Mapping):
        return dict(template)
    return {name: getattr(template, name) for name in CHECKPOINTED if name in stored or name not in OPTIONAL}


def _check_template(template, metadata, stored, *, mapping: bool) -> None:
    """Refuse a train-state template the checkpoint at hand cannot fill.

    A mapping template names the leaves it wants and is checked by the
    restore itself. A whole train state has to find every required field, and
    its scaler and EMA have to be present or absent together with the
    checkpoint's. A `mapping` step, a mapping saved in place of a train
    state, has none of them.
    """
    if template is None or isinstance(template, Mapping):
        return
    if mapping:
        raise ValueError("the checkpoint holds a mapping saved in place of a train state; restore it "
                         "through a mapping template, or with none")
    if _retired_rate(metadata.get("opt_state")):
        raise ValueError(
            "the checkpoint's optimizer state holds its rate as a scale times a schedule's shape "
            f"({' and '.join(RETIRED_RATE)}), which Dew's optimizer no longer forms: it holds the "
            "schedule's own rate fields (dew.optim_schedules.RateState), so a run cannot resume it. "
            "Resume it with the Dew that wrote it, or start a fresh run from its weights in a directory of "
            "its own.")
    from dew.state import CHECKPOINTED, OPTIONAL
    if missing := set(CHECKPOINTED).difference(stored, OPTIONAL):
        raise ValueError(f"training checkpoint lacks required state fields {sorted(missing)}")
    if (metadata["scale"] is None) != (template.scale is None):
        raise ValueError("checkpoint dynamic-scaler configuration differs from this run")
    if (metadata["ema"] is None) != (template.ema is None):
        raise ValueError("checkpoint EMA configuration differs from this run")


def _host_devices() -> list:
    """This process's first CPU device, which a read onto the host restores onto (`Checkpoints.variables`'
    `on_host`); refused where the process opened no CPU backend."""
    try:
        return jax.local_devices(backend="cpu")[:1]
    except RuntimeError as error:
        raise ValueError("a read onto the host restores onto this process's CPU device, and it opened none; "
                         "launch with JAX_PLATFORMS=cuda,cpu (or your accelerator,cpu) before JAX "
                         "initializes, or load onto the accelerator") from error


def host_or_placed(on_host: bool, mesh, layout) -> None:
    """Refuse a read onto the host (`on_host`) beside a `mesh` or `layout`, which place what it reads: every
    load that takes both checks them here (`Checkpoints.variables`, `dew.inference.models.ReleasedRun`,
    `dew.interop.Pretrained.load`)."""
    if on_host and (mesh is not None or layout is not None):
        raise ValueError("on_host reads the variables into host arrays, and mesh and layout place them; "
                         "pass one")


def _host_read(*, from_local: bool) -> ocp.ArrayRestoreArgs:
    """How a leaf that no template places is read. It is typed as a host array, so Orbax reads no sharding
    file and warns about none. A local checkpoint knows device arrays only, so its leaves land on one of this
    process's devices and come home from there."""
    if from_local:
        return ocp.ArrayRestoreArgs(sharding=jax.sharding.make_single_device_sharding(jax.local_devices()[0]))
    return ocp.ArrayRestoreArgs(restore_type=np.ndarray)


def _position_reads(metadata, *, from_local: bool) -> tuple[dict, dict]:
    """The data position's restore template and the args that read it.

    The table's shape follows the process count and the iterator's position,
    so it comes from the checkpoint's own metadata rather than the run's
    template. `read_position` reads the table on the host, so it is read
    there (`_host_read`) wherever the state goes.
    """
    template = jax.tree.map(lambda meta: jax.ShapeDtypeStruct(meta.shape, meta.dtype),
                            dict(metadata['position']))
    return template, jax.tree.map(lambda _: _host_read(from_local=from_local), template)


def _filled(template, restored: dict, step: int):
    """Return `restored` as the train state `template` describes, or as it stands.

    A whole train state is refused where the serialized step or accumulation
    window disagrees with the directory it came from, since both are part of
    the resume contract.
    """
    if template is None or isinstance(template, Mapping):
        return restored
    if int(restored["step"]) != step:
        raise ValueError("checkpoint directory and serialized attempted step disagree")
    if (not isinstance(template.window_size, jax.ShapeDtypeStruct)
            and int(restored["window_size"]) != int(template.window_size)):
        raise ValueError("checkpoint accumulation window_size differs from this run")
    from dew.state import CHECKPOINTED, OPTIONAL
    # A field no checkpoint holds (the narrow copies) starts over: the
    # template's are of its own parameters, not the restored ones. An optional one the checkpoint
    # holds none of is None (`OPTIONAL`).
    started = {field.name: field.default for field in dataclasses.fields(template)
               if field.name not in CHECKPOINTED}
    state = template.replace(**restored, **started,
                             **{name: None for name in OPTIONAL if name not in restored})
    window = state.window
    if window is None or window.fill is not None:
        return state
    return state.with_window(dataclasses.replace(window, fill=_held_occupancy(state, template.window.fill)))


def _held_occupancy(state, placed: jax.ShapeDtypeStruct) -> jax.Array:
    """The occupancy of `state`'s window as the previous format saved it, which kept none
    (`_occupancy_unsaved`), placed as `placed` says: its windows began where the clock was a multiple of
    their size, each group's under DiLoCo, but where a commit had emptied it (`transaction.cleared`, every
    count it holds zero: no microbatch's statistics, mass, tokens or attempt), as a shortened commit closing
    a run's last window left it at any clock, which the format saved whole."""
    window = state.window
    clock = state.microstep if state.inner is None else state.inner.microstep
    held = jax.tree.leaves((window.statistics, window.mass, window.tokens, window.attempts))
    # Each group's window its own: a leaf's first axis is the groups' under DiLoCo.
    kept = 1 if state.inner is not None else 0
    holds = jnp.zeros(clock.shape, bool)
    for leaf in held:
        holds = holds | jnp.any(leaf != 0, axis=tuple(range(kept, leaf.ndim)))
    fill = jnp.where(holds, clock % state.window_size, 0).astype(jnp.int32)
    return fill if placed.sharding is None else jax.device_put(fill, placed.sharding)


_WINDOWS = (("accumulation",), ("inner", "accumulation"))
"""Where a step's state tree holds its window: the run's own, or under DiLoCo its groups'."""


def _occupancy_unsaved(template, metadata):
    """A restore's `template`, a train state's, without the occupancy (`Accumulation.fill`) of a window the
    checkpoint saved in the previous format, which kept none: every branch of the restore reads that tree,
    and `_filled` derives the occupancy (`_held_occupancy`). Any other template as it is."""
    from dew.state import TrainState

    if not isinstance(template, TrainState) or template.window is None:
        return template
    stored = next((_at(metadata, path) for path in _WINDOWS if _at(metadata, path) is not None), None)
    if stored is None or "fill" in stored:
        return template
    return template.with_window(dataclasses.replace(template.window, fill=None))


_OPTIMIZERS = (("opt_state",), ("inner", "opt_state"))
"""Where a step's state tree holds an optimizer's state: the run's own (under DiLoCo the outer one's), and
under DiLoCo its groups' inner one's."""


def _clip_pooled_unsaved(template, metadata):
    """A restore's `template`, a train state's, whose QK-Clip states hold their held microsteps' pooled
    maxima (`dew.optim.QKClipState.pooled`), where the checkpoint was saved before the state held them: in
    each optimizer's state the tree holds (`_OPTIMIZERS`, a DiLoCo run's inner one's among them), each such
    leaf made as no microstep held back (zero), which every such checkpoint's run held none of (its trainer
    refused a clip under a held update), so the restore keeps it as made. The one translation of that form
    at the restore boundary (CONTRIBUTING), deleted at 1.0. Any other template as it is."""
    from dew.optim import QKClipState, clips_qk
    from dew.state import TrainState

    if not isinstance(template, TrainState):
        return template

    def made(leaf):
        held = jnp.zeros(leaf.shape, leaf.dtype)
        return held if leaf.sharding is None else jax.device_put(held, leaf.sharding)

    def unpooled(state):
        if not isinstance(state, QKClipState):
            return state
        return state._replace(pooled={key: made(leaf) for key, leaf in state.pooled.items()})

    def translated(opt_state, path):
        if not clips_qk(opt_state) or not _clip_states_unpooled(_at(metadata, path)):
            return opt_state
        return jax.tree.map(unpooled, opt_state, is_leaf=lambda node: isinstance(node, QKClipState))

    outer, inner = _OPTIMIZERS
    template = dataclasses.replace(template, opt_state=translated(template.opt_state, outer))
    if template.inner is None:
        return template
    return dataclasses.replace(template, inner=dataclasses.replace(
        template.inner, opt_state=translated(template.inner.opt_state, inner)))


@dataclasses.dataclass(frozen=True)
class _ArrayFacts:
    """An array of a step's item metadata as a holder hands it to a process that lost its copy: its shape
    and dtype, "key" for a key's, whose own dtype names its implementation, which no check of a restore
    reads. Written and read by its fields (`dew.registry.to_record`, `from_record`)."""

    shape: tuple[int, ...]
    dtype: str


def _tree_record(tree) -> JSON:
    """A step's item metadata as JSON: its nesting ({"tree": {...}} a mapping's, {"list": [...]} a
    sequence's), each array its facts (`_ArrayFacts`), which a process that lost its local copy reads its
    restore's checks from (`_StepFacts`, `_from_tree_record`)."""
    if isinstance(tree, Mapping):
        return {"tree": {str(key): _tree_record(value) for key, value in tree.items()}}
    if isinstance(tree, (list, tuple)):
        return {"list": [_tree_record(value) for value in tree]}
    if tree is None:
        return None
    key = jnp.issubdtype(tree.dtype, jax.dtypes.prng_key)
    return to_record(_ArrayFacts(tuple(tree.shape), "key" if key else str(np.dtype(tree.dtype))), _ArrayFacts)


def _from_tree_record(recorded: JSON):
    """The tree `_tree_record` wrote, its arrays as `jax.ShapeDtypeStruct`s."""
    if recorded is None:
        return None
    entry = record(recorded, "tree record")
    if "tree" in entry:
        nested = record(entry["tree"], "tree")
        return {key: _from_tree_record(json_value(value, key)) for key, value in nested.items()}
    if "list" in entry:
        listed = entry["list"]
        assert isinstance(listed, list), "a list record holds a list"
        return [_from_tree_record(value) for value in listed]
    # Its dtype is the spelling a step's metadata holds ("key" a key's), read as written.
    facts = from_record(_ArrayFacts, entry, dtypes=False)
    return jax.ShapeDtypeStruct(facts.shape,
                                jax.random.key(0).dtype if facts.dtype == "key" else np.dtype(facts.dtype))


def _table_record(table: Mapping[str, np.ndarray]) -> JSON:
    """A position table as the JSON a holder hands every process (`_from_holder`): the bytes the artifact
    codec encodes a mapping of arrays in (`dew.data.sources.codec`), each array's dtype, shape and bytes
    its own, as hex (A10: a second array record beside the codec)."""
    from dew.data.sources.codec import encode

    return encode(dict(table)).hex()


def _from_table_record(recorded: JSON) -> dict[str, np.ndarray]:
    """The position table `_table_record` recorded."""
    from dew.data.sources.codec import decode

    table = record(decode(bytes.fromhex(_records.text(recorded, "table"))), "table")
    return {name: np.asarray(value) for name, value in table.items()}


class _RankedSteps(preservation.PreservationPolicy):
    """Orbax's retention of a run's steps: each step its rules give a reason to keep, the readers of its
    items (`roles`), which `Checkpoints._project` cuts it to once the save that changed them has landed."""

    def __init__(self, checkpoints):
        self.checkpoints = checkpoints

    def should_preserve(self, checkpoints: Sequence[preservation.PolicyCheckpointInfo], *,
                        context: preservation.PreservationContext) -> Sequence[bool]:
        held = self.roles(checkpoints, context)
        deleting = self.checkpoints._deleting
        # Orbax deletes a step no reader keeps once this save lands (its `_finalize`): one the last cut's
        # deletion is still in waits for it to end first, any other leaves it running. Orbax asks after
        # it dispatches the save's write, so what the deletion failed on waits for the run's next join.
        if deleting is not None and any(not held[checkpoint.step] and checkpoint.step in deleting[2]
                                        for checkpoint in checkpoints):
            deleting[0].join()
        newest = max((checkpoint.step for checkpoint in checkpoints), default=None)
        self.checkpoints._plan = None if newest is None else (newest, held)
        self.checkpoints._planned = checkpoints, context
        return [bool(held[checkpoint.step]) for checkpoint in checkpoints]

    def roles(self, checkpoints: Sequence[preservation.PolicyCheckpointInfo],
              context: preservation.PreservationContext) -> dict[int, frozenset[str]]:
        """The readers each step is kept for (`ROLES`), as the union of the run's rules: the latest steps a
        resume reads, whole, and the latest a model's reader reads, their models; every `every`-th,
        wall-time-spaced and predicate step, whole or, under
        `Keep.weights_only`, its model; each ranking's best, whole or, ranked `weights_only`, its model;
        and each post-hoc EMA snapshot, its profiles (row 4311)."""
        owner, keep = self.checkpoints, self.checkpoints.keep
        # Committed steps as their records hold them, the scores published for their saves among them.
        records = published_records(owner, [checkpoint.step for checkpoint in checkpoints])
        checkpoints = [Retained(checkpoint.step, records[checkpoint.step][0], checkpoint.time)
                       if checkpoint.step in records else checkpoint for checkpoint in checkpoints]
        ordered = sorted(checkpoints, key=lambda checkpoint: checkpoint.step)
        roles: dict[int, set[str]] = {checkpoint.step: set() for checkpoint in ordered}

        def chosen(steps, policy, role):
            for checkpoint, kept in zip(steps, policy.should_preserve(steps, context=context), strict=True):
                if kept:
                    roles[checkpoint.step].add(role)

        kept_whole = MODEL if keep.weights_only else RESUME
        # Orbax's selectors over the steps in order: the latest among those a resume reads, and among those
        # a model's reader reads, a weights-only snapshot's or average's (`Decide.save`), their models;
        # and every `every`-th step.
        for role in (RESUME, MODEL):
            held_by = [checkpoint for checkpoint in ordered if role in owner._roles_held(checkpoint.step)]
            if keep.latest:
                chosen(held_by, preservation.LatestN(n=keep.latest), role)
        if keep.every:
            chosen(ordered, preservation.EveryNSteps(interval_steps=keep.every), kept_whole)
        ranks = {key for checkpoint in checkpoints for key in checkpoint.metrics or {}
                 if key.startswith('checkpoint/rank/')}
        for rank in ranks:
            name = rank.removeprefix('checkpoint/rank/')
            # Orbax's BestN over the steps a ranking scored, its scores lower-is-better (`reverse`) and the
            # newest first, so that of two tied steps its stable sort keeps the older.
            scored = sorted((checkpoint for checkpoint in checkpoints if rank in (checkpoint.metrics or {})),
                            key=lambda checkpoint: -checkpoint.step)
            best = preservation.BestN(get_metric_fn=lambda metrics, rank=rank: metrics[rank], reverse=True,
                                      n=owner._rank_limits.get(name, 1))
            for checkpoint, kept in zip(scored, best.should_preserve(scored, context=context), strict=True):
                if kept:
                    custom = records.get(checkpoint.step, (None, owner._custom(checkpoint.step)))[1]
                    rule = (custom.get('rankings') or {}).get(name) or {}
                    roles[checkpoint.step].add(MODEL if rule.get('weights_only') else RESUME)
        previous = None
        interval = duration(keep.interval) if isinstance(keep.interval, str) else keep.interval
        # Orbax's EveryNSeconds takes whole seconds; Keep.interval is a timedelta, kept exact here.
        for checkpoint in ordered:
            if interval and (previous is None or checkpoint.time - previous >= interval):
                roles[checkpoint.step].add(kept_whole)
                previous = checkpoint.time
            if keep.where:
                try:
                    selected = keep.where(_kept(checkpoint.step, checkpoint.metrics or {},
                                                owner._custom(checkpoint.step),
                                                owner._payloads(checkpoint.step)))
                except KeyError:
                    selected = False
                if selected:
                    roles[checkpoint.step].add(kept_whole)
            if checkpoint.step in owner._profile_snapshots:
                roles[checkpoint.step].add(PROFILES)
            if checkpoint.step == owner._provisional:
                roles[checkpoint.step].add(RESUME)
        return {step: frozenset().union(*(_NEEDS[role] for role in held)) & owner._roles_held(step)
                for step, held in roles.items()}


def _rmtrees(paths: Sequence[epath.Path], failures: list[OSError]) -> None:
    """Delete each of `paths`, keeping what fails in `failures` (`Checkpoints._deleted`)."""
    for path in paths:
        try:
            path.rmtree()
        except FileNotFoundError:
            continue
        except OSError as error:
            failures.append(error)


class Checkpoints:
    """Manages the checkpoints of one run in one directory.

    Constructing one opens nothing; the orbax managers are created on first use. The directory keeps the
    latest `keep` steps, so a resume has something recent, plus the step with the lowest `loss` metric a save
    reported. A save without metrics can never become the best step.

    `local_directory` names a path on every host's own disk where the run
    keeps one more checkpoint, the latest, which `fit` writes every
    `local_every` steps, or at each share of the run it names, such as `5%`,
    as `fit` resolves its other cadences (`dew.training.budget.every_step`).
    Each process writes the shards its devices hold under its own
    subdirectory, so the same path works for a pod and for one host running
    several processes. `latest` is the newest step every process can
    read, local or persistent, and `restore` reads it from wherever it is. A
    pool's local checkpoint restores onto the placement it was written with,
    because no process holds another process's shards (`_check_placement`);
    one process's, and the persistent checkpoint, restore onto any mesh.
    """

    def __init__(self, directory: str, *, keep: int | Keep = Keep.latest,
                 local_directory: str | None = None, local_every: int | str | None = None):
        if (local_directory is None) != (local_every is None):
            raise ValueError(
                "local checkpoints take both local_directory and local_every: where "
                "every host writes its copy, and every how many steps")
        if isinstance(local_every, str):
            share(local_every)
        elif local_every is not None and local_every < 1:
            raise ValueError(f"local_every must be at least 1, got {local_every}")
        self.directory = str(location(directory))
        self.keep = Keep(latest=keep) if isinstance(keep, int) else keep
        self._rank_limits: dict[str, int] = {}
        self._rank_modes: dict[str, str] = {}
        self._pending: tuple[int, dict[str, float]] | None = None
        # Each committed step's record, read once: its metrics and custom metadata, which `Kept`
        # views are derived from. A save in flight stages its metadata apart, until it commits.
        self._committed: dict[int, tuple[Mapping[str, float], dict, tuple[str, ...]]] = {}
        self._staged: dict[int, tuple[dict, tuple[str, ...]]] = {}
        # The readers each step was kept for at the last retention, and the newest step then, applied once
        # that step's save has landed (`_project`).
        self._plan: tuple[int, dict[int, frozenset[str]]] | None = None
        self._swept = False
        # Process 0's deletion of the items the last projection cut, run behind the pool (`_project`), and
        # what it failed on.
        self._deleting: tuple[threading.Thread, list[OSError], frozenset[int]] | None = None
        self.local_directory = None if local_directory is None else str(location(local_directory))
        self.local_every = local_every
        # Why the run these checkpoints keep has no record that rebuilds it (`python_run`).
        self._reasons: tuple[str, ...] = ()
        self._manager = None
        self._local_manager = None
        self._profile_snapshots: set[int] = set()
        self._provisional: int | None = None
        self._planned: tuple[Sequence[preservation.PolicyCheckpointInfo],
                             preservation.PreservationContext] | None = None
        self._metadata: tuple[bool, int, _StepFacts] | None = None
        self._reading_resume: tuple[Selected, contextlib.ExitStack] | None = None
        # The newest local step, the processes holding it and where its arrays lie, where some process
        # lost its copy and recovers it from them (`_local_latest`); None where every process holds it.
        self._recovery: tuple[int, frozenset[int], tuple[Grid, ...]] | None = None
        # The digests the save still in flight records, which no kept step lists yet.
        self._frozen_pending: set[str] = set()

    def _candidates(self, rankings: Sequence[Ranking]) -> tuple[Ranking, ...]:
        eligible = [rank for rank in rankings if rank.score is not None]
        if not eligible:
            return ()
        self._open().check_for_errors()
        retained = {checkpoint.step: checkpoint.metrics for checkpoint in self.kept()}
        if self._pending is not None and self._open().is_saving_in_progress():
            step, scores = self._pending
            retained[step] = Metrics(scores)
        else:
            self._pending = None
        candidates = []
        for rank in eligible:
            score = rank.score
            assert score is not None
            key = f'checkpoint/rank/{rank.metric}'
            held = sorted(scores[key] for scores in retained.values() if key in scores)
            if len(held) < rank.top or score < held[rank.top - 1]:
                candidates.append(rank)
        return tuple(candidates)

    def would_keep(self, ranking: Ranking | Sequence[Ranking]) -> bool:
        """Return whether an evaluation would enter the best-K set of any of its trackers."""
        return bool(self._candidates((ranking,) if isinstance(ranking, Ranking) else ranking))

    def _cache_step(self, step: int, store: ocp.CheckpointManager) -> None:
        """Record `step`'s committed metrics and custom metadata, which its staged save, if any, became: its
        metrics item as `store` reads it (`metrics`) and its own metadata file
        (`ocp.metadata.get_step_metadata`), as `_custom` reads it, not the manager's metadata, which opens
        every array's TensorStore besides (row 3763)."""
        custom = ocp.metadata.get_step_metadata(self.path(step)).custom_metadata
        self._committed[step] = (dict(store.metrics(step) or {}), copy.deepcopy(custom or {}),
                                 _held_payloads(self.path(step)))
        self._staged.pop(step, None)

    def _custom(self, step: int) -> dict:
        """The custom metadata `step` was saved with: a save in flight's as staged, a committed step's as this
        process read it, or else from its committed metadata, which Orbax reads opening no manager."""
        if step in self._staged:
            return self._staged[step][0]
        if step in self._committed:
            return self._committed[step][1]
        return ocp.metadata.get_step_metadata(self.path(step)).custom_metadata or {}

    def _payloads(self, step: int) -> tuple[str, ...]:
        """The items `step` holds (`_held_payloads`): a save in flight's as it writes them, a committed step's
        as this process read them."""
        if step in self._staged:
            return self._staged[step][1]
        if step in self._committed:
            return self._committed[step][2]
        return _held_payloads(self.path(step))

    def _roles_held(self, step: int) -> frozenset[str]:
        """The readers `step`'s items serve (`ROLES`): its items, or for a step of one item (`ONE_ITEM`),
        every reader of its whole state but where it was saved as its model alone, and its profiles where
        it records them; a step another writer is saving, whose items Dew has not read, as a whole one."""
        payloads = self._payloads(step)
        if payloads and ONE_ITEM not in payloads:
            return frozenset(payloads)
        custom = self._custom(step) if payloads else {}
        if custom.get('weights_only'):
            return frozenset({MODEL})
        return frozenset({MODEL, RESUME, *((PROFILES,) if custom.get('profiles') is not None else ())})

    def committed(self) -> list[int]:
        """The steps whose checkpoints have committed, oldest first, read from the store at each call
        without opening it or writing to it, as `latest` reads it: what a process beside the one
        that trains (an evaluation worker) reads as the run saves, a save in flight listed once it
        commits. `kept` is this process's own view, its retained steps and their metadata."""
        # The name format lists finalized steps alone (a GCS step once its commit marker is written), so
        # nothing here opens the store or reads what this process cached of it.
        return sorted(found.step for found in ocp.step.standard_name_format().find_all(self.directory))

    def kept(self) -> list[Kept]:
        """Return the committed retained steps, oldest first; their immutable metadata is cached.
        The steps are those this process's store saw open or saved itself; a process that reads a
        run another saves into lists its new steps with `committed`."""
        persistent = self._open()
        active = set(persistent.all_steps())
        for step in set(self._committed) - active:
            del self._committed[step]
        for step in sorted(active - set(self._committed)):
            if self._complete(step):
                self._cache_step(step, persistent)
        # Each committed record with its save's published scores; `_kept` copies the rules callers change.
        records = published_records(self, active)
        return [_kept(step, *records[step], self._committed[step][2])
                for step in sorted(active) if step in records]

    def python_run(self, reasons: Sequence[str]) -> None:
        """Why no record rebuilds the run these checkpoints keep, each part of it a run's record cannot
        state, which `PYTHON_RUN` carries where a run defined in Python first saves (`Trainer.fit`
        names them from its own fields) and `RunConfig.read` shows."""
        self._reasons = tuple(reasons)

    def _identify_run(self) -> None:
        """Write `PYTHON_RUN`, with why the run is not rebuildable (`python_run`), at the run's root unless a
        run record is already there (`RUN_FILE`), as a config's run writes its own before it trains."""
        root = epath.Path(self.directory)
        if jax.process_index() == 0 and not (root / RUN_FILE).exists():
            root.mkdir(parents=True, exist_ok=True)
            record = {**PYTHON_RUN, "reasons": list(self._reasons)}
            write_atomically(root / RUN_FILE, json.dumps(record, indent=2, sort_keys=True))

    def cooldown(self, step: int) -> Mapping[str, object] | None:
        """The cooldown branch the run began at `step` and has not finished, as it was resolved there
        (`dew.training.cooldown`); None where none is (`COOLDOWN_FILE`)."""
        path = epath.Path(self.directory) / COOLDOWN_FILE
        pending = record(json.loads(path.read_text()), COOLDOWN_FILE) if path.exists() else None
        return pending if pending is not None and pending.get("step") == step else None

    def cooling(self, pending: Mapping[str, object] | None) -> None:
        """Keep `pending` as the cooldown branch the run has begun, or with None that it has none
        unfinished; process zero writes it, beside the steps (`cooldown`)."""
        if jax.process_index() != 0:
            return
        path = epath.Path(self.directory) / COOLDOWN_FILE
        if pending is None:
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomically(path, json.dumps(dict(pending), sort_keys=True))

    def artifact(self, step: int | str | None = None) -> JSON:
        """Return the selected step's inference declaration, from its custom metadata alone (`_custom`), as
        `control` reads a committed step's: the manager's metadata opens every array's TensorStore besides
        (1.7 s of a U-Net run's reload, which reads it before anything, row 3763); a local step's as its
        process holds it.

        It is None when the step's objective declares no inference record."""
        return json_value(self._custom_of(self.pinned(step)).get('artifact'), 'artifact')

    def training(self, step: int) -> JSON:
        """What the objective's loss computed at `step` (`Objective.training_record`), which a resume holds
        the run to (`dew.training.startup.computation_differs`); None for a step saved outside `fit` or before
        Dew recorded it."""
        return json_value(self._custom_of(step).get('training'), 'training')

    def control(self, step: int) -> dict:
        """The run's control `step` resumes with: its save's, or that save's published with its late scores,
        read from their one file (`published_for`, `merged`'s generation check, its local copy's alike)."""
        custom = merged({}, self._custom_of(step), published_for(self.directory, step))[1]
        return copy.deepcopy(dict(record(custom.get('control', {}), 'control')))

    def _custom_of(self, step: int) -> Mapping[str, object]:
        """The custom metadata `step` was saved with, alone (`_custom`): the local step's as its process
        holds it, a committed one's from the persistent directory."""
        if self._reading_resume is not None and step == self._reading_resume[0].step:
            return self._reading_resume[0].custom
        if step == self._local_latest():
            return self._step_metadata(step, local=True).custom_metadata or {}
        return self._custom(step)

    def _best_step(self, name: str | None) -> int | None:
        retained = self.kept()
        name = name or next((kept.ranked_by for kept in reversed(retained) if kept.ranked_by), None)
        if name is None:
            return None
        key = f'checkpoint/rank/{name}'
        candidates = [(checkpoint.metrics[key], checkpoint.step)
                      for checkpoint in retained if key in checkpoint.metrics]
        return min(candidates)[1] if candidates else None

    def pinned(self, step: int | str | None = None) -> int:
        """The exact step `step` selects: itself, the best by a ranking, or, for None or `latest`, the
        newest committed now that holds a model (a step kept for its model alone among them). A later save
        does not move it."""
        return self._pinned(step, MODEL)

    def _pinned(self, step: int | str | None, reads: str) -> int:
        """`pinned`, None and `latest` selecting the newest step that holds what a reader of `reads` reads
        (`ROLES`): a resume's the latest (`latest`)."""
        step = self._resolved(step, reads)
        if step is None:
            raise FileNotFoundError(f"{self.directory} holds no checkpoint")
        return step

    def resolve(self, step: int | str | None) -> int | None:
        """The step `step` selects (`pinned`), None where it is None and no step holds a model."""
        return self._resolved(step, MODEL)

    def _resolved(self, step: int | str | None, reads: str) -> int | None:
        if step is None or step == 'latest':
            return self.latest if reads == RESUME else self._newest(reads, self._local_latest())
        if not isinstance(step, str):
            return step
        if step != 'best' and not step.startswith('best:'):
            raise ValueError(f"unknown checkpoint selector {step!r}")
        best = self._best_step(None if step == 'best' else step.removeprefix('best:'))
        if best is None:
            raise FileNotFoundError(f"{self.directory} holds no ranked checkpoint for {step}")
        return best

    def _open(self) -> ocp.CheckpointManager:
        if self._manager is None:
            _check_shared(self.directory)
            options = ocp.CheckpointManagerOptions(
                preservation_policy=_RankedSteps(self), best_fn=_recorded_rank, best_mode='min',
                create=True, enable_async_checkpointing=True)
            # A step's items (`ROLES`), or the one item of a step an earlier Dew wrote or a mapping's.
            self._manager = ocp.CheckpointManager(
                self.directory, options=options,
                item_handlers={name: _handler() for name in (*ROLES, ONE_ITEM)})
            # Each ranking's limit and direction as the run's steps record them, the scores published for
            # their saves among them.
            for step, (_, custom) in published_records(self, self._manager.all_steps()).items():
                if custom.get('profiles') is not None:
                    self._profile_snapshots.add(step)
                for name, rule in (custom.get('rankings') or {}).items():
                    self._rank_limits[name] = rule['top']
                    self._rank_modes[name] = rule['mode']
        return self._manager

    def _step_metadata(self, step: int, *, local: bool = False) -> _StepFacts:
        """The most recently inspected committed step, shared by shape and value reads.

        Orbax's metadata opens every array's TensorStore. A restore following
        `stored` needs that same immutable metadata, not a second opening of
        all those arrays. A save invalidates it so a later inspection observes
        the newly committed step. Only one step's metadata is retained. A
        local step this process lost is read as the first process holding it
        read it, which every process hands on alike.
        """
        held = self._metadata
        if held is not None and held[:2] == (local, step):
            return held[2]
        metadata: _StepFacts
        recovery = self._recovery
        if local and recovery is not None and recovery[0] == step:
            def read() -> JSON:
                own = _facts(self._open_local().metadata(step))
                return {"custom": own.custom_metadata, "tree": _tree_record(_item_metadata(own))}

            recorded = record(self._from_holder(recovery[1], read), "recovered step")
            metadata = (_StepFacts(dict(record(recorded["custom"], "custom metadata")),
                                   record(_from_tree_record(json_value(recorded["tree"], "tree")),
                                          "item metadata"))
                        if self._lost(step) else _facts(self._open_local().metadata(step)))
        elif local:
            metadata = _facts(self._open_local().metadata(step))
        else:
            metadata = _facts(self._open().metadata(step), self._payloads(step))
        selected = None if self._reading_resume is None else self._reading_resume[0]
        if selected is not None and step == selected.step and (
                (metadata.custom_metadata or {}).get("save") != selected.custom.get("save")):
            raise ValueError(f"checkpoint {step} in {self.directory} was replaced during resume")
        self._metadata = local, step, metadata
        return metadata

    @property
    def local_path(self) -> str:
        """Return this process's own local directory."""
        if self.local_directory is None:
            raise ValueError("this run keeps no local checkpoints")
        return str(epath.Path(self.local_directory) / f"process{jax.process_index()}")

    def _open_local(self) -> ocp.CheckpointManager:
        if self._local_manager is None:
            # Each process is a pool of one for its local manager: it writes
            # its own metadata, and every shard it holds, one copy per
            # process, so each process's directory is complete for its
            # devices, and orbax's barriers wait for this process alone. Over
            # the whole pool, a save that failed in one process's background
            # thread (FileExistsError creating its tmp directory, a CI shard
            # on 2026-10-05) left that process's finalize waiting at a
            # barrier the others had passed, and the pool hung until orbax's
            # 600 s timeout; alone, the failure reaches the process's next
            # save, which raises and ends the pool.
            # Only device arrays are registered, because orbax writes a host
            # array from process 0 alone whatever the options say; the
            # position table rides as a replicated device array instead. The
            # prefix keeps this manager's barriers apart from the persistent
            # one's and from the other processes' own.
            me = jax.process_index()
            multiprocessing = MultiprocessingOptions(primary_host=me, active_processes={me},
                                                     barrier_sync_key_prefix=f'local{me}')
            registry = ocp.type_handlers.create_type_handler_registry(
                (jax.Array, SubmeshArrays(primary_host=None, replica_id=None, use_replica_parallel=False)))
            # orbax creates no directory for a manager over a subset of the pool.
            epath.Path(self.local_path).mkdir(parents=True, exist_ok=True)
            options = ocp.CheckpointManagerOptions(
                max_to_keep=1, create=False, cleanup_tmp_directories=True,
                enable_async_checkpointing=True, multiprocessing_options=multiprocessing,
                async_options=ORDERED_DIRECTORIES)
            self._local_manager = ocp.CheckpointManager(
                self.local_path, options=options,
                item_handlers=_handler(
                    use_ocdbt=True, use_zarr3=True, multiprocessing_options=multiprocessing,
                    type_handler_registry=registry))
        return self._local_manager

    def _local_latest(self) -> int | None:
        """Return the local step every process holds, or None.

        Each process keeps one local step, its newest; a resume can read a
        local step only if every process has it, so the processes agree
        here, and a host that lost its copy or was killed before its write
        landed sends the whole pool to the persistent checkpoint.
        """
        if self._reading_resume is not None:
            return self._reading_resume[0].local
        if self.local_directory is None:
            return None
        # A process that holds no local directory holds no local step, and asking makes none (`_newest`).
        unopened = self._local_manager is None and not epath.Path(self.local_path).is_dir()
        steps = from_every_process(None if unopened else self._open_local().latest_step())
        self._recovery = None
        if None not in steps and len(set(steps)) == 1:
            return steps[0]
        newest = max((step for step in steps if step is not None), default=None)
        if newest is None:
            return None
        # A process that lost its copy recovers it where the processes holding it hold a copy of
        # every shard it held (`_covered`).
        holders = frozenset(index for index, step in enumerate(steps) if step == newest)
        recorded = self._from_holder(holders, lambda: _grids_recorded(
            self._open_local().metadata(newest).custom_metadata or {}))
        grids = tuple(from_record(Grid, grid) for grid in recorded) if isinstance(recorded, list) else None
        if grids is None or not _covered(grids, holders):
            return None
        self._recovery = newest, holders, grids
        return newest

    def _from_holder(self, holders: frozenset[int], read: Callable[[], JSON]) -> JSON:
        """What `read` gives on the first of `holders`, the processes holding the local step a process
        lost, handed to every process: a read that fails on the holder raises on all (`agreed`, row 12175)."""
        held = agreed("a holder's read", lambda: read() if jax.process_index() == min(holders) else None)
        return from_every_process(held)[min(holders)]

    def _lost(self, step: int) -> bool:
        """Whether this process lost its copy of local `step`, which it recovers from the processes
        that hold it (`_local_latest`)."""
        return self._recovery is not None and self._recovery[0] == step and (
            jax.process_index() not in self._recovery[1])

    def _complete(self, step: int) -> bool:
        if step in self._committed:
            return step in self._open().all_steps()
        path = epath.Path(self.path(step))
        return path.exists() and ocp.utils.is_checkpoint_finalized(path)

    @property
    def latest(self) -> int | None:
        """Return the newest committed step a resume can read, local or persistent (`_newest`)."""
        if self._reading_resume is not None:
            return self._reading_resume[0].step
        return self._newest(RESUME, self._local_latest())

    def _newest(self, reads: str | None, local: int | None) -> int | None:
        """Newest step holding `reads` among committed persistent saves and the local whole state."""
        steps = (self._manager.all_steps() if self._manager is not None
                 else [found.step for found in ocp.step.standard_name_format().find_all(self.directory)])
        found = (step for step in sorted(steps, reverse=True)
                 if self._complete(step) and (reads is None or reads in self._roles_held(step)))
        persistent = next(found, None)
        return max((s for s in (persistent, local) if s is not None), default=None)

    def resumed(self, resume: Resume = "auto") -> int | None:
        """The step a run continues under `resume`, the `latest`, or None where it starts afresh:
        "auto" continues one where the directory holds it; "require" refuses a directory with none,
        so a job that must continue never trains from scratch; "never" refuses one that holds any step,
        a model's alone (a weights-only save, which no resume reads) among them, which a run started
        afresh would write beside. A trainer refuses, under "auto" too, a directory whose steps none of
        which resumes are another run's (`dew.training.Trainer`'s one check of it, row 9019)."""
        latest = self.latest
        if resume == "require" and latest is None:
            raise ValueError(f"resume='require' continues a run, and {self.directory} holds no checkpoint "
                             "to continue")
        held = None if resume != "never" else latest if latest is not None else self._newest(None, None)
        if held is not None:
            raise ValueError(f"resume={resume!r} starts a run afresh here, and {self.directory} holds a step "
                             f"at {held}{'' if latest is not None else ' that no run resumes'}; give the new "
                             "run a directory of its own")
        return latest

    @property
    def best(self) -> int | None:
        return self._best_step(None)

    def path(self, step: int) -> str:
        return str(epath.Path(self.directory) / str(step))

    def source(self, step: int) -> str:
        """Return the directory `restore` reads `step` from.

        That is this process's local directory when the step is the local one
        every process holds, and the persistent directory otherwise; a local step
        this process lost is read from the first process's copy that holds it.
        """
        if step != self._local_latest():
            return self.directory
        if self._lost(step) and self._recovery is not None:
            holder = epath.Path(self.local_directory or '') / f'process{min(self._recovery[1])}'
            return f"{holder} (a replica)"
        return self.local_path

    def _hold(self, artifact: JSON, tokenizer: Tokenizer | None) -> None:
        """The run holding `tokenizer`, where given, as `artifact`, a step's inference declaration, states
        it, and each other source it records the files of (`dew.inference.tasks.hold_sources`)."""
        from dew.inference.tasks import hold_sources

        hold_sources(artifact, self.directory, tokenizer)

    def save(
        self,
        step: int,
        state: TrainState | Mapping[str, object],
        saved: bytes | None = None,
        metrics: Mapping[str, float] | None = None,
        *,
        share: DataPartition | None = None,
        ranking: Ranking | Sequence[Ranking] | None = None,
        control: dict | None = None,
        weights_only: bool = False,
        primary: str | None = None,
        artifact: JSON = None,
        rollout: Mapping[str, object] | None = None,
        tokenizer: Tokenizer | None = None,
        provisional: bool = False,
        _laid: _Laid = NOT_LAID,
    ) -> None:
        """Write `state` under `step`, asynchronously, a train state with its rollout's tree of arrays where
        it holds one (`rollout`), which `rollout_state` reads back, and the run holding `tokenizer`, where
        given, the one the step's inference declaration (`artifact`) states the files of, before the step is
        written (`dew.inference.tasks.hold_sources`): a committed step's tokenizer is in its run. A run's
        trainer states how it laid the state out (`_Laid`): a pipeline's rows held apart are written each
        array on part of the pool by the processes holding it, each leaf one global array placed alike on
        every process, never a value each process holds of its own under one name, which Orbax refuses as
        host-local.

        `state` is a run's `TrainState`, or a mapping of arrays in its place for a state that is not a
        training run's, such as a simulation's, which has no optimizer, average or loss scale. `boxed` is the
        axes the model's modules box on their own parameters (`dew.nn.sharding.boxed_axes`), which the state
        holds unboxed; `variables` places with them. A mapping is written as it is, with `metrics`, `ranking`
        and `control` as a train state's are, and `restore` reads it back through a mapping template; it takes
        no data position, share, weights-only split, rung, artifact or training record (`training`, what the
        objective's loss computes, `Objective.training_record`, which a resume compares). It is written whole
        at every step, without the store a train state's static collections go to (`FROZEN_STORE`), so large
        arrays no step changes are better kept out of it.

        Sharded arrays go straight to Orbax. Gathering them onto the host first would serialise the whole
        state through one process and defeat the purpose of an async checkpointer. A stream reports its
        position as JSON bytes, which tensorstore has no dtype for, so the bytes are stored as uint8 rows, one
        per process, next to the data `share` that process read. A global position and a share's offset are
        stored the same way and told apart on restore. A position without its share is refused, since no
        reader could be matched to it. A failed write surfaces from `wait`, which deliberately does not catch
        it: a checkpoint that did not land is lost data.

        A state with arrays in pinned host memory is written before this returns, because the write reads
        those arrays' own buffers and the next step donates them. Giving Orbax a copy instead would make the
        next step wait only for the copy, but it would hold a second copy of that state in pinned host memory
        until the write lands: 12 bytes a parameter for fp32 Adam moments and EMA, 84 GB at 7B parameters, on
        hosts that keep the state there because device memory is short.
        """
        mapping = isinstance(state, Mapping)
        if mapping and (saved is not None or share is not None or weights_only or _laid != NOT_LAID
                        or artifact is not None or rollout is not None or tokenizer is not None):
            raise ValueError("a mapping is saved as it is: it takes no data position, share, weights-only "
                             "split, rung, artifact, training record or rollout, which a train state's save "
                             "records")
        if not mapping:
            # No tier writes a non-finite state, before any write or retention (`refuse_non_finite`): the
            # state checked whole, then the part its checkpoint holds staged (`_Laid.held`).
            refuse_non_finite(state, step, lambda: self.latest)
        persistent = self._open()
        self._project()
        if mapping:
            profiles, state_tree, frozen, deltas = None, _stored(dict(state)), {}, {}
            payloads = {ONE_ITEM: state_tree}
        else:
            self._identify_run()
            # A run's trainer hands its objective's tokenizer (`Trainer`); a direct save holds none.
            self._hold(artifact, tokenizer)
            profiles, state_tree, frozen, deltas, payloads = self._state_items(state, saved, share, rollout,
                                                                               weights_only, _laid)
        profile_metadata = None if profiles is None else {**_profile_record(profiles[1]),
                                                          'at': _named(profiles[0])}
        self._metadata = None
        if profiles is not None:
            self._profile_snapshots.add(step)
        scores = {**(metrics or {}), **({'checkpoint/weights_only': 1.0} if weights_only else {})}
        rankings = () if ranking is None else (ranking,) if isinstance(ranking, Ranking) else ranking
        rules = self._ranked(rankings, scores)
        custom = {**step_record(deltas, control, _laid.rung, artifact, _laid.training, _laid.boxed,
                                state_tree),
                  "profiles": profile_metadata, "rankings": rules,
                  "primary": primary or (rankings[0].metric if rankings else None),
                  "weights_only": weights_only, "frozen": frozen, "tree": mapping,
                  "save": broadcast_from_process_zero(generation())}
        # The retention policy reads this step's record without waiting for its metadata to commit;
        # a save Orbax refuses leaves the step's committed record as it was, and one it takes replaces it.
        self._staged[step] = (copy.deepcopy(custom),
                              tuple(name for name in (*ROLES, ONE_ITEM) if name in payloads))
        held, self._provisional = self._provisional, step if provisional else None
        try:
            with region("checkpoint.submit"):
                persistent.save(step, args=ocp.args.Composite(**{
                    name: ocp.args.PyTreeSave(tree, save_args=save_args(tree, _laid.held_apart))
                    for name, tree in payloads.items()}),
                                metrics=scores, force=True, custom_metadata=custom)
        except BaseException:
            self._staged.pop(step)
            self._provisional = held
            raise
        self._committed.pop(step, None)
        self._pending = (step, scores)
        self._frozen_pending = {digest for held in frozen.values() for digest in held.values()}
        # Pinned-host state is written before returning (`_landed_in_place` says why).
        _landed_in_place(persistent, state_tree)

    def scored(self, step: int, metrics: Mapping[str, float], ranking: Sequence[Ranking] = (),
               control: Mapping[str, object] | None = None) -> None:
        """Publish `metrics`, their rankings and the run's `control` as their evaluation left it, for `step`,
        saved without them, beside its state, which stays as it was (`_published.published_scores`)."""
        published_scores(self, step, metrics, tuple(ranking), control)

    def _ranked(self, rankings: Sequence[Ranking], scores: dict[str, float]) -> dict[str, dict]:
        """Each of a save's `rankings` that scored it, as its step records it, its score added to the
        step's `scores`; every ranking's direction and limit held for the run's retention, a direction
        another of the run's steps ranked otherwise refused."""
        rules = {}
        for rank in rankings:
            previous = self._rank_modes.get(rank.metric)
            if previous is not None and previous != rank.mode:
                raise ValueError(f"ranking direction for {rank.metric!r} differs from this run's checkpoints")
            self._rank_modes[rank.metric] = rank.mode
            self._rank_limits[rank.metric] = rank.top
            if rank.score is not None:
                scores[f'checkpoint/rank/{rank.metric}'] = rank.score
                rules[rank.metric] = dataclasses.asdict(rank)
        return rules

    def _project(self) -> None:
        """Cut each committed step to the items its readers read, as the retention that ran with the newest
        save decided (`_RankedSteps.roles`, row 4311), once that save has landed: as Orbax deletes a step no
        reader keeps only once the save that dropped it commits (its `_finalize`), so a save that fails leaves
        every step as it was. Process 0 records a step's kept items beside them (`PROJECTED`), then deletes
        the rest, and hands every process the steps it cut; a step whose deletion was cut short reads as cut,
        and its leftovers go at the first projection of a later process. It runs where every process of the
        pool does, in `save`, `wait` and `close`, before the store's collection reads the steps' references
        (`_frozen`). Process 0 deletes behind the pool, which waits on it for the cut alone: the next
        projection and `close` join it, raising what it failed on (`_deleted`), and a save whose retention
        drops a step the deletion is still in waits for it to end there (`_RankedSteps.should_preserve`)."""
        persistent = self._manager
        if persistent is None:
            self._plan = None
            return
        if self._plan is None:
            return
        # One deletion at a time: a new cut waits for the last, whose failure is raised before this plan
        # is taken, so the run's next wait or close still cuts to it.
        self._deleted()
        plan, self._plan = self._plan, None
        persistent.wait_until_finished()
        newest, roles = plan
        cuts: dict[str, list[str]] = {}
        doomed: list[epath.Path] = []
        if jax.process_index() == 0 and self._complete(newest):
            steps = set(persistent.all_steps())
            swept(self, steps)
            for step, needed in roles.items():
                payloads = self._payloads(step)
                if not needed or step not in steps or ONE_ITEM in payloads or not self._complete(step):
                    continue
                root = epath.Path(self.path(step))
                kept = [name for name in ROLES if name in needed and name in payloads]
                leftover = not self._swept and any((root / name).exists() for name in ROLES
                                                   if name not in kept)
                if len(kept) == len(payloads) and not leftover:
                    continue
                write_atomically(root / PROJECTED, json.dumps(kept))
                doomed += [root / name for name in ROLES if name not in kept and (root / name).exists()]
                cuts[str(step)] = kept
        cuts = broadcast_from_process_zero(cuts)
        if doomed:
            failures: list[OSError] = []
            deleting = threading.Thread(target=_rmtrees, args=(doomed, failures),
                                        name="checkpoint projection")
            deleting.start()
            self._deleting = deleting, failures, frozenset(int(step) for step in cuts)
        self._swept = True
        for step, kept in cuts.items():
            if int(step) in self._committed:
                metrics, custom, _ = self._committed[int(step)]
                self._committed[int(step)] = metrics, custom, tuple(kept)
            if int(step) in self._staged:
                self._staged[int(step)] = self._staged[int(step)][0], tuple(kept)
        if cuts:
            self._metadata = None

    def _deleted(self) -> None:
        """Join the last projection's deletion (`_project`), raising what it failed on: a step whose
        deletion failed reads as cut, and its leftovers go at a later process's first projection."""
        deleting, self._deleting = self._deleting, None
        if deleting is None:
            return
        thread, failures, _ = deleting
        thread.join()
        if failures:
            raise failures[0]

    def _frozen(self, state_tree: dict[str, StateLeaf], held_apart: bool = False
                ) -> tuple[Mapping[str, object], dict[str, dict[str, str]]]:
        """Return `state_tree` with the collections but `params` of each of its variables trees
        (`_variable_trees`: the variables and the EMA, the run's and each DiLoCo group's, stacked) held
        in the store (`FROZEN_STORE`), and each one's digest under its tree's name, which the step records.

        An EMA collection no average moves has its weights' content, so it is
        the same entry. A collection the store lacks is written now, before
        the step, by every process, as process 0 finds the store. A stored
        collection that no kept step, this step nor the one still in flight
        records is deleted first, by process 0.
        """
        trees = _variable_trees(state_tree)
        held = {_named(path): {str(name): value for name, value in collections.items()
                               if name != 'params' and jax.tree.leaves(value)}
                for path, collections in trees.items()}
        digests = {tree: {name: _digest(value) for name, value in values.items()}
                   for tree, values in held.items()}
        root = epath.Path(self.directory) / FROZEN_STORE
        recorded = {digest for values in digests.values() for digest in values.values()}
        if jax.process_index() == 0 and root.exists():
            referenced = {*recorded, *self._frozen_pending}
            for kept in self.kept():
                frozen = _frozen_held(self._custom(kept.step).get('frozen') or {}, self._payloads(kept.step))
                for values in frozen.values():
                    referenced.update(values.values())
            for path in root.iterdir():
                if path.name not in referenced and ocp.utils.is_checkpoint_finalized(path):
                    path.rmtree()
        listed = root.exists() and jax.process_index() == 0
        stored = set(broadcast_from_process_zero([path.name for path in root.iterdir()] if listed else []))
        written: set[str] = set()
        for tree, values in held.items():
            for name, value in values.items():
                digest = digests[tree][name]
                if digest not in written and digest not in stored:
                    with region("checkpoint.frozen"), ocp.Checkpointer(_handler()) as checkpointer:
                        checkpointer.save(root / digest, args=ocp.args.PyTreeSave(
                            value, save_args=save_args(value, held_apart)))
                    written.add(digest)
        kept_tree: Mapping[str, object] = state_tree
        for path, collections in trees.items():
            values = held[_named(path)]
            kept_tree = _with(kept_tree, path, {name: value for name, value in collections.items()
                                                if name not in values})
        return kept_tree, digests

    def _with_frozen(self, restored: dict, frozen: Mapping[str, Mapping[str, str]],
                     held: Mapping[str, Mapping] | None, *, on_host: bool = False) -> dict:
        """`restored` with each collection the step records in the store read back into its tree, onto
        `held`'s templates (`_held_apart`) or, with none, as host arrays; `on_host`, the parts `held`'s
        templates name, as host arrays in their stored dtypes."""
        for tree, names in frozen.items():
            path = tuple(tree.split('/'))
            templates = None if held is None else held.get(tree, {})
            collections = _at(restored, path)
            if collections is None and templates:
                collections = {}
            if isinstance(collections, Mapping):
                wanted = names if templates is None else {name: names[name] for name in templates}
                restored = _with(restored, path, {**collections, **self._frozen_values(wanted, templates,
                                                                                       on_host=on_host)})
        return restored

    def _frozen_values(self, digests: Mapping[str, str], templates: Mapping | None, *,
                       on_host: bool = False) -> dict[str, Variables]:
        """Read each collection a step records from the store, onto its template's placement and dtype, or as
        host arrays in its stored dtypes (no template, or `on_host`: the part its template names), refusing
        one whose content no longer has the digest the step recorded."""
        values = {}
        # The store read as it was written (`_handler`): a stage's rows of a collection on its own devices.
        with ocp.Checkpointer(_handler()) as checkpointer:
            for name, digest in digests.items():
                path = epath.Path(self.directory) / FROZEN_STORE / digest
                if not path.exists():
                    raise FileNotFoundError(
                        f"{path} is gone: the step records its {name} collection there, so the run "
                        f"directory was copied or published without its {FROZEN_STORE}/ directory")
                stored = dict(_item_metadata(checkpointer.metadata(path)))
                # A collection's records' digests asked in the shapes its store holds (`_stored_template`).
                template = (None if templates is None or name not in templates
                            else _stored_template(templates[name], stored))
                # A template may ask for part of the collection, as a bank reader does
                # one layer of a frozen base; the part is read through the same partial
                # restore a step's own leaves take, and only a whole read can check the
                # content against the digest the step recorded.
                # By its leaves' paths: Orbax's metadata holds a tuple's elements in a list
                # (`orbax.checkpoint.tree.serialize_tree`), the same leaves at the same paths.
                whole = template is None or _paths(template) == _paths(stored)
                if template is not None and not whole:
                    from dew.inference.banks import narrowed
                    kept = narrowed(template, stored)
                    _refuse_lacking(_paths(template) - _paths(kept), f"{path} ({name})")
                    stored, template = narrowed(stored, template), kept
                if template is not None:
                    _refuse_reshaped(template, stored, f"{path} ({name})")
                    # Read into the template's containers: a sown collection's tuples (Flax's `sow`), which
                    # the metadata lists.
                    stored = ocp.tree.from_flat_dict(ocp.tree.to_flat_dict(stored), target=template)
                restore_args = (
                    jax.tree.map(lambda meta: _read(None, meta.dtype), stored) if template is None or on_host
                    else jax.tree.map(lambda meta, want: _read(want, meta.dtype), stored, template))
                tree = checkpointer.restore(path, args=ocp.args.PyTreeRestore(
                    item=stored, restore_args=restore_args, partial_restore=not whole))
                if whole:
                    found = _digest(tree)
                    if found != digest:
                        raise ValueError(f"{path} holds content with digest {found}, not the {digest} the "
                                         f"step recorded for its {name} collection")
                if template is not None and not on_host:
                    # A stored collection holds no key.
                    tree = _placed(tree, template, {})
                values[name] = tree
        return values

    def profile_steps(self) -> list[int]:
        """Return the complete checkpoints that hold post-hoc EMA snapshots, oldest first."""
        persistent = self._open()
        return sorted(step for step in self._profile_snapshots if step in persistent.all_steps()
                      and epath.Path(self.path(step)).exists()
                      and ocp.utils.is_checkpoint_finalized(self.path(step))
                      and PROFILES in self._roles_held(step))

    def profile_metadata(self, step: int) -> tuple[int, tuple[float, ...]]:
        """Return a snapshot's recorded updates and relative standard deviations, without its averages: the
        run's updates, under DiLoCo the first group's, whose clocks are the run's (`_profile_updates`)."""
        return self._profile_updates(step)[0][0], self._profile_updates(step)[1]

    def _profile_updates(self, step: int) -> tuple[tuple[int, ...], tuple[float, ...], bool]:
        """A snapshot's recorded updates of each holder of its profiles, one, or under DiLoCo each group's
        (`_profile_record`), their stds, and whether they are the groups', stacked over them."""
        self.kept()
        profiles = self._custom(step).get('profiles')
        if profiles is None:
            raise ValueError(f"the checkpoint at step {step} holds no post-hoc EMA snapshot")
        updates = profiles['updates']
        grouped = isinstance(updates, list)
        return (tuple(int(count) for count in updates) if grouped else (int(updates),),
                tuple(profiles['stds']), grouped)

    def restore_profiles(self, step: int) -> tuple[Variables, ...]:
        """Read only a snapshot's averages, as host arrays, from its retained checkpoint: under DiLoCo each
        group's, stacked over the groups on a first axis (`_profiles_at`)."""
        self.profile_metadata(step)
        facts = self._step_metadata(step)
        host = _host_read(from_local=False)
        if PROFILES in facts.trees:
            held = facts.trees[PROFILES]
            restored = self._restored(step, None, {PROFILES: jax.tree.map(lambda _: host, held)}, local=False,
                                      partial=False, by_payload=True)
            return tuple(restored[PROFILES]['averages'])
        raise ValueError(f"the checkpoint at step {step} holds its post-hoc EMA profiles in its optimizer's "
                         "state, one item, as an earlier Dew wrote it: read them with the Dew that wrote it")

    def posthoc_ema(self, std: float, step: int | None = None) -> Variables:
        """Return the post-hoc EMA with relative standard deviation `std` at checkpoint `step`.

        `step` defaults to the latest snapshot. The result is host arrays in the params' structure and dtypes.
        It sums every snapshot up to `step`, from every tracked profile, with the weights `coefficients`
        solves for, reading one snapshot at a time and accumulating in fp32 or wider. Use the result where the
        run's params go: `merge(variables, {"params": checkpoints.posthoc_ema(...)})`.

        Under DiLoCo the profiles are each group's, of the parameters its inner
        solver makes (`DiLoCo.started` moves the configured optimizer into the
        groups), and a group's rejected updates are its own, so each group's
        weights are solved from its own update counts: the result is the groups'
        mean of their own reconstructions, as the groups' EMAs average each its
        own group's parameters, not an average of the outer model's trajectory,
        which no profile follows.
        """
        steps = self.profile_steps()
        if not steps:
            raise FileNotFoundError(f"{self.directory} holds no EMA profile snapshots; train with "
                                    f"OptimConfig.ema_profiles to keep them")
        step = steps[-1] if step is None else step
        if step not in steps:
            raise ValueError(f"{self.directory} holds EMA profile snapshots at steps {steps}, not {step}")
        held = [(each, *self._profile_updates(each)) for each in steps if each <= step]
        grouped = held[-1][3]
        weights = [_snapshot_weights([(each, updates[group], stds) for each, updates, stds, _ in held],
                                     step, std) for group in range(len(held[-1][1]))]
        total, dtypes = None, None
        for each, *_ in held:
            if not any((each, 0) in solved for solved in weights):
                continue
            for index, average in enumerate(self.restore_profiles(each)):
                factors = [solved.get((each, index), 0.0) for solved in weights]

                def weighted(leaf, factors=factors):
                    # Each group's weight on its own row of the stacked average.
                    return (np.reshape(np.asarray(factors), (-1,) + (1,) * (leaf.ndim - 1)) if grouped
                            else factors[0])
                if total is None:
                    dtypes = jax.tree.map(lambda leaf: leaf.dtype, average)
                    total = jax.tree.map(lambda leaf: weighted(leaf) * leaf.astype(at_least_fp32(leaf.dtype)),
                                         average)
                else:
                    total = jax.tree.map(lambda sum_, leaf: sum_ + weighted(leaf) * leaf, total, average)
        if grouped:
            total = jax.tree.map(lambda leaf: np.mean(leaf, axis=0), total)
        return jax.tree.map(lambda leaf, dtype: leaf.astype(dtype), total, dtypes)

    def _state_items(self, state: TrainState, saved: bytes | None, share: DataPartition | None,
                     rollout: Mapping[str, object] | None, weights_only: bool, laid: _Laid) -> tuple:
        """`state`'s items as `save` writes them, the part its checkpoint holds staged as `laid` lays it out
        (`_Laid.held`): its profiles where it records them, its tree less its frozen trees and its EMA as
        deltas (`_with_ema_deltas`), those frozen trees, the deltas and the payloads its items make
        (`_in_payloads`), its model alone where `weights_only`."""
        if weights_only and rollout is not None:
            raise ValueError("a weights-only snapshot resumes nothing, so it holds no rollout's state")
        state_tree = self._stage_item(state, saved, share, rollout, laid, weights_only=weights_only)
        profiles = None if weights_only else _profiles_at(state_tree)
        state_tree, frozen = self._frozen(state_tree, laid.held_apart)
        state_tree, deltas = _with_ema_deltas(state_tree)
        return profiles, state_tree, frozen, deltas, _in_payloads(state_tree, None if profiles is None
                                                                  else profiles[0])

    def save_local(
        self,
        step: int,
        state: TrainState,
        saved: bytes | None,
        *,
        share: DataPartition | None = None,
        control: dict | None = None,
        artifact: JSON = None,
        rollout: Mapping[str, object] | None = None,
        _laid: _Laid = NOT_LAID,
    ) -> None:
        """Write `state` under `step` to this process's local directory, asynchronously, with its
        rollout's tree where it holds one (`rollout`, replicated: every process writes it whole), laid out
        as `save` takes it (`_Laid`).

        The new step replaces the previous local step. As with `save`, a state with arrays in pinned host
        memory is written before this returns. The placement is saved with the state, which a pool's resume is
        held to (`_check_placement`). A non-finite state is refused before the previous local step is touched
        (`refuse_non_finite`): a local copy is the one a restarted node reads first."""
        refuse_non_finite(state, step, lambda: self.latest)
        state_tree = self._stage_item(state, saved, share, rollout, _laid)
        written = placement(state_tree)
        grids = Grid.each({name: leaf for name, leaf in state_tree.items() if name != 'position'})
        coded, deltas = _with_ema_deltas(state_tree)
        state_tree = dict(coded)
        if saved is not None:
            state_tree['position'] = jax.tree.map(
                lambda leaf: jax.device_put(leaf, state.step.sharding), state_tree['position'])
        local = self._open_local()
        # A local step at or past this one is the one a run cut short left on this process, where the pool
        # resumed from an earlier step because another process held none it could recover (`_local_latest`):
        # the resumed run writes it anew, which Orbax refuses beside it (StepAlreadyExistsError).
        for stale in [held for held in local.all_steps() if held >= step]:
            local.delete(stale)
        self._metadata = None
        with region("checkpoint.submit_local"):
            local.save(
                step,
                args=ocp.args.PyTreeSave(state_tree, save_args=save_args(state_tree, _laid.held_apart)),
                force=True,
                custom_metadata={
                    **step_record(deltas, control, _laid.rung, artifact, _laid.training, _laid.boxed,
                                  state_tree),
                    # The persistent save's generation beside it, whose published scores it then takes.
                    "save": self._custom(step).get("save") if step in {*self._staged, *self._committed}
                    else None,
                    "processes": jax.process_count(),
                    "placement": written,
                    "grids": None if grids is None else [to_record(grid, Grid) for grid in grids],
                },
            )
        _landed_in_place(local, state_tree)

    def _stage_item(self, state: TrainState, saved: bytes | None, share: DataPartition | None,
                    rollout: Mapping[str, object] | None, laid: _Laid, *,
                    weights_only: bool = False) -> dict[str, StateLeaf]:
        """`state` as a persistent and a local save stage it: the part its checkpoint holds, as `laid` lays
        it out (`_Laid.held`), one item (`_item`), a weights-only snapshot's with no data position."""
        return self._item(laid.held(state, weights_only=weights_only), None if weights_only else saved, share,
                          rollout, weights_only=weights_only)

    @staticmethod
    def _item(state: TrainState, saved: bytes | None, share: DataPartition | None,
              rollout: Mapping[str, object] | None = None, *,
              weights_only: bool = False) -> dict[str, StateLeaf]:
        from dew.state import held_fields
        state_tree = {name: _stored(getattr(state, name)) for name in held_fields(weights_only=weights_only)}
        if rollout is not None:
            state_tree['rollout'] = _stored(dict(rollout))
        if saved is not None:
            if share is None:
                raise ValueError(
                    "a data position is where one share of the data stopped; save it "
                    "with the share its stream read (share=DataPartition(...))")
            state_tree['position'] = gather_positions(saved, share)
        return state_tree

    def environment(self, step: int) -> Mapping[str, object] | None:
        """The code and machine that wrote `step`'s data position (`dew.data.plan.running_environment`), or
        None for a step that holds none, or one written before steps recorded it."""
        held = self._custom_of(step).get("environment")
        return None if held is None else record(held, "a step's environment")

    def _rung(self, step: int) -> JSON:
        """The rung the step trained on, or None for a state saved outside `fit`."""
        return json_value(self._custom_of(step).get('rung'), 'rung')

    def _boxed(self, step: int | str | None = None) -> dict[tuple[str, ...], LogicalAxes]:
        """The axes the model at `step` boxed on its own parameters, as `save`
        recorded them; a checkpoint saved without them has none."""
        resolved = self.pinned(step)
        snapshot = self._step_metadata(resolved, local=resolved == self._local_latest())
        recorded = (snapshot.custom_metadata or {}).get('boxed') or []
        if not isinstance(recorded, list):
            raise ValueError(f"step {resolved}'s boxed axes are a list of path and names records, "
                             f"got {recorded!r}")
        table = {}
        for entry in recorded:
            entry = _records.record(entry, 'boxed')
            names = entry['names']
            if not isinstance(names, list):
                raise ValueError(f"step {resolved}'s boxed names are a list, got {names!r}")
            table[_records.strings(entry['path'], 'boxed path')] = tuple(
                None if name is None else _records.text(name, 'boxed name') for name in names)
        return table

    def variables(self, *, step: int | str | None = None, ema: bool | None = None,
                  mesh=None, layout=None, param_dtype: jax.typing.DTypeLike | Storage | None = None,
                  parameter_roots: tuple[tuple[str, ...], ...] = PARAMETER_ROOTS,
                  unread: tuple[tuple[str, ...], ...] = (), on_host: bool = False) -> Variables:
        """Read the selected step's live or averaged variables onto the requested layout, or with
        `on_host` into NumPy arrays (no `mesh` or `layout` beside it): a persistent step's straight from
        its files, no JAX device holding them on the way (`_host.host_variables`), so a process that opened
        no CPU backend reads them too; a local step, which holds device arrays alone, restored onto this
        process's CPU device and fetched. A pool's local step, each process holding its own shards of it, is
        refused it (`_check_placement`).

        Parameter storage conversion applies only to the owner's parameter
        roots; other collections retain their recorded dtypes and placement.
        The subtrees at `unread`'s paths are neither placed nor read
        (`dew._records.UNREAD`).
        """
        from dew.batch import FROZEN, without
        from dew.distributed.placement import (
            Layout as DefaultLayout,
            MeshSpec as DefaultMesh,
            device_mesh as resolve_mesh,
        )
        from dew.inference.banks import banked_placement, placed_rows, spread

        step = self.pinned(step)
        if MODEL not in self._roles_held(step):
            raise ValueError(f"step {step} of {self.directory} holds {_payload(self._payloads(step))} alone, "
                             "which its retention keeps it for, and no model; read a step that holds one")
        stored = self.stored(step)
        template = {"variables": without(stored["variables"], unread)}
        if ema and stored.get("ema") is None:
            raise ValueError("the run keeps no EMA; request the live policy with ema=False")
        with_ema = stored.get("ema") is not None if ema is None else ema
        if with_ema:
            template["ema"] = without(stored["ema"], unread)
        host_or_placed(on_host, mesh, layout)
        if on_host and step == self._local_latest() and jax.process_count() > 1:
            raise ValueError(f"step {step} is held locally, each process holding its own shards of it, so no "
                             "process reads it whole onto its host; read a persistent step, or read this one "
                             "without on_host, placed as it was written")
        if on_host and step != self._local_latest():
            return _host.host_variables(self, step, template, unread, param_dtype=param_dtype,
                                       parameter_roots=parameter_roots)
        # On the host, restored onto this process's CPU device, every collection as a placed read restores
        # it, then fetched as host arrays: no accelerator holds them on the way.
        device_mesh = resolve_mesh(DefaultMesh().build(_host_devices()) if on_host
                                   else DefaultMesh() if mesh is None else mesh)
        chosen_layout = DefaultLayout() if layout is None else layout
        placement = self._read_placement(step, template, device_mesh, chosen_layout)
        # A CPU-owned run stores its frozen collection banked: each bank reads onto its first layer's
        # placement.
        frozen = template["variables"].get(FROZEN)
        if frozen is not None:
            placement["variables"] = {**placement["variables"], FROZEN: banked_placement(
                frozen, placement["variables"][FROZEN])}
        params = self.materialized(template, placement, step=step, param_dtype=param_dtype,
                                   parameter_roots=parameter_roots)
        if frozen is not None:
            params = {**params, FROZEN: spread(params[FROZEN], placed_rows)}
        return jax.device_get(params) if on_host else params

    def _read_placement(self, step: int, template: Mapping[str, Variables], mesh, layout,
                        kept: Variables | None = None) -> dict[str, Variables]:
        """Each tree of a read's `template` (`variables`') placed onto `layout` over `mesh` under the axes the
        step's modules boxed (`_boxed`), at the step's own paths and collections, its frozen collection a
        layer's row at a time, as the layout places a CPU-owned run's banked one (`spread`), each row of a
        bank where its first layer's places the bank (`banked_placement`) and a restored bank's rows land
        (`placed_rows`), the variables' placement checked (`Layout.check`) over the leaves of them `kept`
        names where given (a host tree a caller places, `placed`), else over all: the one placement a read of
        the step restores onto (`variables`) and a host read of it is placed by (`placement`)."""
        from dew.batch import FROZEN
        from dew.inference.banks import banked_placement, narrowed, row_sharding, shape_rows, spread

        frozen = template["variables"].get(FROZEN)
        rows = template if frozen is None else {
            **template, "variables": {**template["variables"], FROZEN: spread(frozen, shape_rows)}}
        checked = rows["variables"] if kept is None else narrowed(rows["variables"], kept)
        with sharding.boxed(self._boxed(step)):
            placement = {name: layout.shardings(mesh, tree) for name, tree in rows.items()}
            layout.check(checked, narrowed(placement["variables"], checked), mesh)
        if frozen is not None:
            banks = banked_placement(frozen, placement["variables"][FROZEN])
            placement["variables"] = {**placement["variables"], FROZEN: spread(
                banks, lambda bank, count: [row_sharding(bank)] * count)}
        return placement

    def placed(self, step: int | str | None, tree: Variables, *, mesh=None, layout=None,
               param_dtype: jax.typing.DTypeLike | Storage | None = None,
               parameter_roots: tuple[tuple[str, ...], ...] = PARAMETER_ROOTS) -> Variables:
        """`tree`, host arrays of `step`'s variables (`variables(on_host=True)`'s), placed onto `layout`
        over `mesh` as `variables` places a read of them, under the run's boxed axes, each floating leaf
        under `parameter_roots` cast to `param_dtype` on the host where one is given (`_host.placed`)."""
        return _host.placed(self, step, tree, mesh=mesh, layout=layout, param_dtype=param_dtype,
                            parameter_roots=parameter_roots)

    def placement(self, step: int | str | None, *, mesh=None, layout=None,
                  unread: tuple[tuple[str, ...], ...] = ()) -> HostPlacement:
        """Where `placed` places `step`'s variables, the subtrees at `unread`'s paths left out, read off the
        step once and resolved at its own paths and collections as `variables` places a read of it
        (`_host.placement`): a load that holds its weights on the host places them again by it after the
        step is gone, and one that holds a part of them (a run's model part) projects it with that part
        (`HostPlacement.projected`)."""
        return _host.placement(self, step, mesh=mesh, layout=layout, unread=unread)

    def materialized(self, template: Mapping[str, Variables], placement: Mapping[str, Variables], *,
                     step: int, param_dtype: jax.typing.DTypeLike | Storage | None = None,
                     parameter_roots: tuple[tuple[str, ...], ...] = PARAMETER_ROOTS) -> Variables:
        """The variables at `step` whose leaves `template` names (`stored`'s, under `"variables"`, and
        under `"ema"` the averaged ones, merged over them), restored onto `placement`'s shardings, no
        other leaf read; the floating leaves under `parameter_roots` read in the storage `param_dtype`
        names where one is given (`dew.interop.weights.Storage`: a dtype by `checkpoint_dtype`'s rule, a
        head's bias kept fp32 at least as a source's load keeps it, or a task's decoding storage), the rest
        in their stored dtypes. Every load of a run's variables restores through it: a whole run's onto its
        layout (`variables`) and a bank's rows onto theirs (`dew.inference.banks.CheckpointBanks`)."""
        from dew.batch import merge
        storage = parameter_storage(param_dtype)

        def stored_as(path: tuple, leaf: jax.ShapeDtypeStruct, sharding) -> jax.ShapeDtypeStruct:
            # Each leaf in the dtype its storage holds it in, or else in the dtype this process holds its
            # stored one in: a stored float64 a float32 where x64 is off.
            if storage is None or not (jnp.issubdtype(leaf.dtype, jnp.floating)
                                       and under_roots(path[1:], parameter_roots)):
                return jax.ShapeDtypeStruct(leaf.shape, jax.dtypes.canonicalize_dtype(
                    leaf.dtype, allow_extended_dtype=True), sharding=sharding)
            return jax.ShapeDtypeStruct(leaf.shape, jax.dtypes.canonicalize_dtype(
                storage.leaf(path[1:], np.dtype(leaf.dtype))), sharding=sharding)

        typed = jax.tree_util.tree_map_with_path(stored_as, dict(template), dict(placement))
        values, _ = self.restore(typed, step=step)
        params = values.pop("variables")
        return merge(params, values["ema"]) if "ema" in values else params

    def stored(self, step: int | str | None = None) -> Variables:
        """Return what the checkpoint at `step` holds, without reading its values.

        `step` defaults to the latest. Each state field comes back as a
        shape/dtype tree, and an unset field as None. A step its retention
        keeps for its model holds the model's fields (its post-hoc EMA
        profiles, where it keeps them too, are `restore_profiles`'s); one kept
        for its profiles alone is refused.
        """
        step = self.pinned(step)
        snapshot = self._step_metadata(step, local=step == self._local_latest())
        _refuse_profiles_alone(step, snapshot)
        metadata = _item_metadata(snapshot)
        stored = {name: None if value is None else
                  jax.tree.map(lambda meta: jax.ShapeDtypeStruct(meta.shape, meta.dtype), value)
                  for name, value in dict(metadata).items()}
        for path, deltas in _ema_deltas(snapshot).items():
            stored = _with(stored, path, jax.tree_util.tree_map_with_path(
                lambda keys, leaf, deltas=deltas: deltas.get(keys, leaf), _at(stored, path)))
        frozen = epath.Path(self.directory) / FROZEN_STORE
        with ocp.PyTreeCheckpointer() as checkpointer:
            for tree, names in ((snapshot.custom_metadata or {}).get('frozen') or {}).items():
                path = tuple(tree.split('/'))
                collections = _at(stored, path)
                if isinstance(collections, Mapping):
                    stored = _with(stored, path, {**collections, **{
                        name: jax.tree.map(lambda meta: jax.ShapeDtypeStruct(meta.shape, meta.dtype), dict(
                            _item_metadata(checkpointer.metadata(frozen / digest))))
                        for name, digest in names.items()}})
        return stored

    def accumulation_template(self, step: int):
        """Return the persisted pending-array shapes, a DiLoCo run's groups' stacked, without reading them."""
        from dew.state import CHECKPOINTED, OPTIONAL, Accumulation
        metadata = _item_metadata(self._step_metadata(step, local=step == self._local_latest()))
        if missing := set(CHECKPOINTED).difference(metadata.keys(), OPTIONAL):
            raise ValueError(f"training checkpoint lacks required state fields {sorted(missing)}")
        pending = metadata["accumulation"] or (metadata.get("inner") or {}).get("accumulation")
        if pending is None:
            return None
        arrays = jax.tree.map(lambda meta: jax.ShapeDtypeStruct(meta.shape, meta.dtype), dict(pending))
        for name in ("statistics", "effects", "batch_statistics", "replayed_statistics"):
            if arrays.get(name) is not None:
                arrays[name] = tuple(arrays[name])
        if "fill" not in arrays:
            # The previous format kept no occupancy, which `_filled` derives from the clock, at its shape.
            clock = metadata["microstep"] if metadata.get("inner") is None else metadata["inner"]["microstep"]
            arrays["fill"] = jax.ShapeDtypeStruct(clock.shape, jnp.int32)
        return Accumulation(**arrays)

    def window_size(self, step: int) -> int:
        """The microbatches an update of the state at `step` pools (`TrainState.window_size`), read alone on
        the host: the split a resume of it steps at, which a step compiled ahead for it compiles at
        (`dew.training.compiler.resumed_stepping`)."""
        from_local = step == self._local_latest()
        snapshot = self._step_metadata(step, local=from_local)
        _refuse_cut_resume(step, snapshot, 'window size')
        stored = _item_metadata(snapshot)['window_size']
        wanted = {'window_size': jax.ShapeDtypeStruct(stored.shape, stored.dtype)}
        restored = self._restored(step, wanted, {'window_size': _read(None, stored.dtype)}, local=from_local)
        return int(np.asarray(restored['window_size']))

    def position(self, step: int, share: DataPartition) -> bytes | None:
        """The data position the reader of `share` resumes from at `step` (`read_position`), read
        alone, before any state is restored: a run opens its data there and reads its first batch
        while its state is still unplaced (`Trainer.fit`). None where the step saved no position."""
        from_local = step == self._local_latest()
        snapshot = self._step_metadata(step, local=from_local)
        _refuse_cut_resume(step, snapshot, 'data position')
        metadata = _item_metadata(snapshot)
        if 'position' not in metadata or (snapshot.custom_metadata or {}).get('tree'):
            return None
        def read() -> dict[str, np.ndarray]:
            wanted, reads = _position_reads(metadata, from_local=from_local)
            restored = self._restored(step, {'position': wanted}, {'position': reads}, local=from_local)
            return jax.tree.map(np.asarray, dict(restored['position']))

        recovery = self._recovery
        # A lost step's table is the first holder's, every row of the pool's, handed on.
        table = (_from_table_record(self._from_holder(recovery[1], lambda: _table_record(read())))
                 if from_local and recovery is not None and recovery[0] == step else read())
        return read_position(table, self.source(step), share)

    def rollout_state(self, step: int, template: Mapping[str, object]) -> dict | None:
        """The rollout's tree the step at `step` holds (`save`'s `rollout`), read alone and placed as
        `template`'s leaves (`jax.ShapeDtypeStruct`s) are; None for a step saved without one."""
        from_local = step == self._local_latest()
        snapshot = self._step_metadata(step, local=from_local)
        _refuse_cut_resume(step, snapshot, "rollout's state")
        metadata = _item_metadata(snapshot)
        if 'rollout' not in metadata:
            return None
        # A step saved before the rollout held a key holds the rest, which the rollout reads without it.
        held = metadata['rollout']
        typed = {key: value for key, value in template.items() if key in held}
        wanted = _stored_template({'rollout': typed}, metadata)
        _refuse_reshaped(wanted, metadata, self.source(step))
        restored = self._restored(step, wanted, jax.tree.map(lambda want: _read(want, want.dtype), wanted),
                                  local=from_local)
        return _unstored(_placed(dict(restored['rollout']), wanted['rollout'], _keys(snapshot)), typed)

    @overload
    def restore[StateT](self, template: StateT, step: int | str | None = None, *,
                        share: DataPartition | None = None) -> tuple[StateT, bytes | None]: ...

    @overload
    def restore(self, template: None = None, step: int | str | None = None, *,
                share: DataPartition | None = None) -> tuple[Variables, bytes | None]: ...

    def restore(self, template=None, step: int | str | None = None, *,
                share: DataPartition | None = None):
        """Restore the state at `step` and the data position of `share`.

        `template` is a pytree of `jax.ShapeDtypeStruct` naming the state
        leaves to restore. When a leaf has a sharding, the array is placed
        there, so a checkpoint written on one mesh restores onto whatever mesh
        this run uses. `None` restores every leaf as a host array. A template
        leaf that the checkpoint lacks raises an error naming it, unless the
        template holds it as a concrete array, which is then kept as it is.

        A step that is the local one every process holds is read from the
        local directory, a pool's onto the placement it was written with
        (`_check_placement`); any other step is read from the persistent
        directory. The data position is
        returned as the bytes the reader of `share` resumes from (see
        `read_position`). Without a share, as for a caller that reads weights
        and no data, it is None.
        """
        resumes = template is not None and not isinstance(template, Mapping)
        step = self._pinned(step, RESUME if resumes else MODEL)
        from_local = step == self._local_latest()
        where = self.source(step) if from_local else self.path(step)
        if from_local and template is None and jax.process_count() > 1:
            raise ValueError(
                f"The local checkpoint at {where} holds each process's own shards, "
                f"so a pool cannot read step {step} as host arrays; restore it with "
                f"the template of a run placed as it was written, or read the "
                f"persistent checkpoint at {self.path(step)}")
        snapshot = self._step_metadata(step, local=from_local)
        mapping = bool((snapshot.custom_metadata or {}).get('tree'))
        if resumes and not from_local and RESUME not in self._roles_held(step):
            raise ValueError(f"step {step} of {self.directory} holds {_payload(self._payloads(step))} alone: "
                             "a weights-only snapshot, or a step kept for its weights or profiles, resumes "
                             "nothing; resume a whole checkpoint")
        if resumes and not from_local:
            _refuse_whole_item(step, snapshot, self.directory)
        _refuse_profiles_alone(step, snapshot)
        metadata = _item_metadata(snapshot)
        stored = metadata.keys()
        _check_template(template, metadata, stored, mapping=mapping)
        placed = template
        template = _clip_pooled_unsaved(_occupancy_unsaved(template, metadata), metadata)
        # Read as the checkpoint holds it, each packed matrix its record, rebuilt once the read is whole.
        typed, template = template, None if template is None else _stored_template(template, metadata)
        frozen = (snapshot.custom_metadata or {}).get('frozen') or {}
        held: dict[str, dict] | None = None
        if template is None:
            restored = self._host_restored(step, snapshot, metadata, local=from_local)
        elif from_local and self._lost(step):
            restored, held = self._lost_shards(step, template, frozen, snapshot, metadata, where)
        else:
            state_tree = _state_tree(template, stored)
            held = _held_apart(state_tree, frozen)
            if from_local:
                self._check_placement(step, state_tree)
            targets, deltas = {}, _ema_deltas(snapshot)
            for path, planes in deltas.items():
                if _at(state_tree, path) is not None:
                    templated, targets[path] = _plane_template(_at(state_tree, path), planes)
                    state_tree = _with(state_tree, path, templated)
            _refuse_reshaped(state_tree, metadata, where)
            restore_args = jax.tree.map(lambda want: _read(want, want.dtype), state_tree)
            if 'position' in stored and not mapping and share is not None:
                state_tree['position'], restore_args['position'] = _position_reads(
                    metadata, from_local=from_local)
            try:
                # partial_restore: a key the checkpoint holds and the template
                # does not is skipped instead of refused. A template asking for
                # stored collections alone asks the step for nothing.
                restored = {} if not state_tree else self._restored(step, state_tree, restore_args,
                                                                     local=from_local)
            except (TypeError, ValueError) as mismatch:
                if mapping:
                    raise ValueError(
                        f"The checkpoint at {where} holds a mapping that does not fit this "
                        f"template ({mismatch}); restore it with the structure, shapes and "
                        f"dtypes it was saved with.") from mismatch
                # Model, optimizer and retained record shapes are a resume contract.
                raise ValueError(
                    f"The checkpoint at {where} does not fit this run's "
                    f"train state ({mismatch}). A checkpoint carries the optimizer "
                    f"state (opt_state), so a resume needs the model, the optimizer "
                    f"and the gradient accumulation it was written with. Resume it "
                    f"with those, or start a fresh run in a directory of its own."
                ) from mismatch
            _refuse_lacking({jax.tree_util.keystr(path, simple=True, separator="/") for path, leaf
                             in jax.tree_util.tree_flatten_with_path(dict(restored))[0]
                             if isinstance(leaf, jax.ShapeDtypeStruct)}, where,
                            _paths(dict(metadata)) - _paths(state_tree))
            keys = _keys(snapshot)
            restored = {name: value if name == 'position' else _placed(value, state_tree[name], keys)
                        for name, value in restored.items()}
            for path, wanted in targets.items():
                restored = _with(restored, path, self._averages(step, metadata, restored, path, wanted,
                                                                deltas[path], local=from_local))
        if from_local and template is not None:
            restored = self._recovered(step, dict(restored),
                                       positioned='position' in stored and not mapping and share is not None)
        restored = self._with_frozen(dict(restored), frozen, held)
        table = None if mapping else restored.pop('position', None)
        saved = None if table is None or share is None else read_position(table, where, share)
        if typed is not None:
            named = typed if isinstance(typed, Mapping) else {name: getattr(typed, name) for name in restored}
            restored = _unstored(restored, {name: named[name] for name in restored})
        restored = _filled(placed, restored, step)
        return restored, saved

    def _host_restored(self, step: int, snapshot, metadata, *, local: bool, asked=None) -> dict:
        """Every leaf `step` holds as a host array (`restore` with no template), or those `asked` names (its
        files' leaves' shapes, an average's byte planes as planes), each EMA read stored as its planes'
        differences from the weights read back into the average it holds (`_from_delta_planes`)."""
        untyped = _host_read(from_local=local)
        read = jax.tree.map(lambda _: untyped, dict(metadata) if asked is None else asked)
        restored = self._restored(step, asked, read, local=local, partial=asked is not None)
        restored = dict(jax.tree.map(np.asarray, restored) if local else restored)
        for path, deltas in _ema_deltas(snapshot).items():
            if _at(restored, path) is None:
                continue
            weights = _by_path(_at(restored, _averaged(path)))
            restored = _with(restored, path, jax.tree_util.tree_map_with_path(
                lambda keys, leaf, deltas=deltas, weights=weights: _from_delta_planes(leaf, weights[keys])
                if keys in deltas else leaf, _at(restored, path)))
        return restored

    def _averages(self, step: int, metadata, restored, path: TreePath, targets: dict, deltas: dict, *,
                  local: bool) -> Variables:
        """Return the restored average at `path` with each plane stack of `targets` turned
        back into the leaf it holds, typed and placed as the template has it.

        Undoing a difference takes the weight it was taken from, in its
        stored dtype. The weights the restore has just read serve where the
        template asked for them in that dtype, off pinned host memory; the
        rest are read here, placed as the leaves they undo.
        """
        lives, unread = {}, {}
        weights_path = _averaged(path)
        held = _by_path(_at(restored, weights_path))
        for keys, target in targets.items():
            weight = held.get(keys)
            if (isinstance(weight, jax.Array) and weight.dtype == deltas[keys].dtype
                    and weight.sharding.memory_kind != "pinned_host"):
                lives[keys] = weight
            else:
                sharding = getattr(target, "sharding", None)
                unread[keys] = jax.ShapeDtypeStruct(
                    deltas[keys].shape, deltas[keys].dtype,
                    sharding=None if sharding is None else sharding.with_memory_kind("device"))
        if unread:
            # The stored params tree, its containers kept, with every leaf
            # but the ones to read held back by orbax's placeholder.
            weights = _with({}, weights_path, jax.tree_util.tree_map_with_path(
                lambda keys, _: unread.get(keys, ocp.PLACEHOLDER), _at(dict(metadata), weights_path)))
            read = self._restored(step, weights, jax.tree.map(
                lambda leaf: ocp.ArrayRestoreArgs(sharding=getattr(leaf, "sharding", None)), weights),
                local=local)
            lives.update({keys: leaf for keys, leaf in _by_path(_at(read, weights_path)).items()
                          if keys in unread})

        def average(keys, planes):
            if keys not in targets:
                return planes
            target = targets[keys]
            value = _decode_delta(planes, lives[keys], np.dtype(target.dtype))
            sharding = getattr(target, "sharding", None)
            return value if sharding is None else jax.device_put(value, sharding)
        return jax.tree_util.tree_map_with_path(average, _at(restored, path))

    def _restored(self, step: int, asked, restore_args, *, local: bool, partial: bool = True,
                  by_payload: bool = False) -> dict:
        """What `step` holds of its named state as `asked` asks (a template of it; None for every leaf
        `restore_args` names), read as `restore_args` say: a local step's one item, or from the persistent
        step's items that hold those leaves (`_in_payloads`), one of a step an earlier Dew wrote among them
        (`ONE_ITEM`). Every read of a step's arrays goes through it. `by_payload` reads `restore_args`'s own
        payloads, by name, as they are. A read that needs an item the step does not hold, which its
        retention cut (`_project`), is refused naming what the step holds."""
        if local:
            return dict(self._open_local().restore(step, args=ocp.args.PyTreeRestore(
                item=asked, restore_args=restore_args, partial_restore=partial)))
        facts = self._step_metadata(step)
        if ONE_ITEM in facts.payloads:
            one = ocp.args.PyTreeRestore(item=asked, restore_args=restore_args, partial_restore=partial)
            return dict(self._open().restore(step, args=ocp.args.Composite(**{ONE_ITEM: one}))[ONE_ITEM])
        at = _profile_path(facts.custom_metadata)
        args = restore_args if by_payload else _in_payloads(restore_args, at)
        trees = {} if asked is None else _in_payloads(asked, at)
        # An item whose leaves the read holds back (`ocp.PLACEHOLDER`) is not read.
        wanted = [name for name, tree in args.items()
                  if any(leaf is not ocp.PLACEHOLDER for leaf in jax.tree.leaves(trees.get(name, tree)))]
        missing = set(wanted) - set(facts.payloads)
        if missing:
            raise ValueError(f"step {step} of {self.directory} holds {_payload(facts.payloads)} alone, which "
                             "its retention keeps it for (Keep, a weights-only ranking, a post-hoc EMA "
                             f"snapshot); it holds no {_payload(missing)}: read a step that holds them")
        if not wanted:
            return {}
        restored = self._open().restore(step, args=ocp.args.Composite(**{name: ocp.args.PyTreeRestore(
            item=trees.get(name), restore_args=args[name], partial_restore=partial) for name in wanted}))
        read = {name: dict(restored[name]) for name in wanted}
        return read if by_payload else _from_payloads(read, at)

    def _check_placement(self, step: int, state_tree: Mapping[str, StateLeaf]) -> None:
        """Refuse a pool's local step written for another placement of the state: each process holds its
        own shards of it, so another placement would read a shard no process's directory holds. A step one
        process wrote holds every shard in its directory, and restores onto any placement of this one
        process's devices (its host's included: `variables(on_host=True)`). Only the leaves the step wrote
        are read from it: a leaf the template holds made, which the step lacks (a scheduled solver's
        horizons, of a step written before a state held them), is kept where it is (row 5628)."""
        with region("checkpoint.validate"):
            written = self._open_local().metadata(step).custom_metadata or {}
            processes = written.get('processes')
            if processes == jax.process_count() == 1:
                return
            placed = self._placement(step)
            wanted = placement(_written(state_tree, placed))
            moved = [path for path in wanted if placed.get(path) != wanted[path]]
            if processes == jax.process_count() and not moved:
                return
            if processes != jax.process_count():
                difference = (f"written by {counted_processes(processes or 0)}, and this run has "
                              f"{counted_processes(jax.process_count())}")
            else:
                difference = (f"written with {moved[0]} placed as {placed.get(moved[0])}, and this run "
                              f"places it as {wanted[moved[0]]}")
            raise ValueError(
                f"The local checkpoint at {self.local_path} holds step {step} {difference}; "
                f"it holds each process's own shards, so it restores onto the mesh, "
                f"layout and process count it was written with. Resume with those, or "
                f"delete {self.local_directory} to resume from the persistent checkpoint "
                f"at step {self._open().latest_step()} in {self.directory}.")

    def _lost_shards(self, step: int, template, frozen, snapshot: _StepFacts, metadata,
                     where: str) -> tuple[dict, dict | None]:
        """What a process that lost its copy of local `step` restores before its replicas give it
        their shards (`_recovered`): zeros where its template places each leaf, the template checked
        against what the processes holding the step wrote; and the frozen trees held apart."""
        state_tree = _state_tree(template, metadata)
        held = _held_apart(state_tree, frozen)
        self._check_recovered(step, state_tree)
        # Each average is stored as byte planes of its difference from its weights, checked as such.
        checked = dict(state_tree)
        for path, planes in _ema_deltas(snapshot).items():
            if _at(checked, path) is not None:
                checked = _with(checked, path, _plane_template(_at(checked, path), planes)[0])
        _refuse_reshaped(checked, metadata, where)
        # A key's zeros typed as its holders' read is (`_placed`), so the replicas recover one key alike; a
        # leaf the step never wrote, which the template holds made, is kept as made (`_written`).
        written = _written(state_tree, self._placement(step))
        zeros = _placed(jax.tree.map(_zeros, written), written, _keys(snapshot))
        return _merged(zeros, state_tree), held

    def _placement(self, step: int) -> Mapping[str, str]:
        """Where local `step`'s writer placed each leaf it wrote (`placement`), by its path."""
        return (self._step_metadata(step, local=True).custom_metadata or {}).get('placement', {})

    def _recovered(self, step: int, restored: dict, *, positioned: bool) -> dict:
        """`restored`, local `step` as each process read it, each shard the first holder's where some
        process lost its copy (`_from_replicas`), and its position table the first holder's where
        `positioned`, which holds every process's row (`gather_positions`); as it is otherwise."""
        recovery = self._recovery
        if recovery is None or recovery[0] != step:
            return restored
        _, holders, grids = recovery
        table = restored.pop('position', None)
        # The leaves the step wrote, from their holders; one it never wrote is each process's own as made.
        restored = _merged(_from_replicas(_written(restored, self._placement(step)), grids, holders),
                           restored)
        if positioned:
            restored['position'] = _from_table_record(self._from_holder(
                holders, lambda: _table_record(jax.tree.map(np.asarray, dict(table or {})))))
        return restored

    def _check_recovered(self, step: int, state_tree: Mapping[str, StateLeaf]) -> None:
        """Refuse a local step this process lost where this run places the state otherwise than the
        processes holding it wrote it: its replicas hold the shards of that placement alone. A leaf the
        template holds made, which the step lacks, every process holds as made (`_written`)."""
        recovery = self._recovery
        written = (self._step_metadata(step, local=True).custom_metadata or {})
        if recovery is not None and written.get('processes') == jax.process_count() and (
                Grid.each(_written(state_tree, self._placement(step))) == recovery[2]):
            return
        raise ValueError(
            f"This process lost its copy of local step {step}, which the processes "
            f"{sorted(recovery[1]) if recovery else []} hold placed on the mesh, layout and process count "
            f"they wrote it with; this run places the state otherwise. Resume with those, or delete "
            f"{self.local_directory} to resume from the persistent checkpoint in {self.directory}.")

    def close(self) -> None:
        """Wait for pending writes, then close the Orbax managers and the threads and metadata stores
        they hold, each even where another, or its own wait, failed: Orbax reports a failed
        asynchronous write once, from the wait, and its close still releases the manager. The first
        failure is raised with the rest noted on it. A closed `Checkpoints` reopens its managers on
        its next use."""
        attempted(self._closing())

    def __enter__(self) -> Checkpoints:
        return self

    def __exit__(self, kind: type[BaseException] | None, raised: BaseException | None,
                 traceback: TracebackType | None) -> None:
        """`close`, with a failure noted on the error the body raised, which stays the one raised."""
        attempted(self._closing(), primary=raised)

    def _closing(self) -> list[tuple[str, Callable[[], None]]]:
        """The steps that close the open managers, which this forgets: each one's wait, then each
        one's close."""
        opened = [writer for writer in (self._manager, self._local_manager) if writer is not None]

        def detached():
            self._manager, self._local_manager, self._pending = None, None, None
        # The projection reads the run's steps through its own manager (`_complete`), so it runs attached.
        cut = ([] if self._manager is None else [("Checkpoint projection", self._project)])
        cut.append(("Checkpoint deletion", self._deleted))
        return [*(("Checkpoint wait", writer.wait_until_finished) for writer in opened),
                ("Checkpoint compiles ahead", ahead_done), *cut,
                ("Checkpoint detach", detached), *(("Checkpoint close", writer.close) for writer in opened)]

    def wait(self) -> None:
        """Block until pending async writes have landed on disk.

        Saving is async so it stays off the training loop's critical path;
        anything that reads a checkpoint back has to call this first.
        """
        with region("checkpoint.wait"):
            attempted([*(("Checkpoint wait", writer.wait_until_finished)
                         for writer in (self._manager, self._local_manager) if writer is not None),
                       ("Checkpoint compiles ahead", ahead_done)])
            self._pending = None
            self._project()
