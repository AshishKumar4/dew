"""Save and restore a run's training state and data position with Orbax.

A checkpoint holds every train-state field `TrainState` marks checkpointed (`dew.state.CHECKPOINTED`): the
clocks, the variables, the optimizer state, the EMA, the key, the loss scaler and a partial accumulation
window, and, when the data iterator can report one, `position`. The narrow compute copies derive from the
variables and are rebuilt on resume. A position is either global, which any partition of the data can read, or
one share's own offset, which only a reader of that same share can read; `dew._position` marks the difference
and `read_position` acts on it. A state that is not a training run's, such as a simulation's, is saved as a
mapping of arrays and restored through a mapping template, with the same asynchronous writes, retention and
step index.

The EMA copy is stored as its difference from the weights, the run's and each DiLoCo group's
(`_averages_held`). Each EMA leaf with its weight's floating dtype and shape is stored as the XOR of the two,
split into byte planes (a leading uint8 axis, least significant byte first). An average agrees with the
weights it follows in its leading bits, and the zstd compression Orbax applies to every array stores the
resulting runs of zeros cheaply: the EMA of a 176M-parameter DiT at step 1.35M takes 25% fewer bytes. The
step's custom metadata records which leaves are stored this way, so `restore` and `stored` return them bit for
bit as they were trained, and a checkpoint that records none reads as it was written.

Each kept step stores its weights whole; a best step is not a delta of the latest. Measured on a
1.8M-parameter byte-level decoder trained 3,000 steps on Tiny Shakespeare (AdamW, warmup and cosine decay),
with each step written through these same Orbax writes: an earlier step's parameters stored as XOR planes
against the latest take 8% fewer bytes 2,700 steps back, 15% fewer 1,000 back, 23% fewer 100 back and 30%
fewer 10 back, and its Adam moments 7% to 17% fewer. Over a best and a latest step that is 4% to 15% of their
parameters' bytes. Storing one step against another would make retention keep a base alive while any delta
reads it, or re-encode the best step at every save, which that saving does not pay for.

Besides the persistent directory, a run can keep a local checkpoint on every host, written more often, so a
preempted pod resumes from its own disks rather than from remote storage. This is Orbax's emergency
checkpointing (orbax.checkpoint.experimental.emergency). The local checkpoints are built here from the same
pieces it uses, an `ArrayHandler` with no primary host and no replica dedup, so every process writes every
shard it holds. Orbax's manager itself is not used, for two reasons: it takes over the persistent directory
with a single fixed-shape state item (no metrics, so no best step, and no room for the per-process data
position), and it restores a local checkpoint only where each data-parallel replica is a whole set of hosts,
which is not true when the fsdp axis spans hosts. The semantics match Orbax's: two directories, and the newest
checkpoint every process can read wins.

A host that lost its local copy (replaced, its disk wiped, or killed before its write landed) recovers it from
the replicas that hold it, as Orbax's emergency manager restores a slice from a surviving one: where every
shard such a process held has a copy on a process that still holds the newest local step (the data-parallel
replicas of a layout whose fsdp axis stays within hosts), the newest local step is still the pool's
(`_local_latest`), the others restore it from their disks, and each shard reaches the process that lost it
from one replica, over the mesh's own collectives (`_from_replicas`).

A layout whose shards have no replica on another host reads the local step before it: the pool keeps the
newest one it can read as it writes the next (`_local.readable`, `_local.made_room`), so a run that ends
while some have written a step and others have not, as its disk fills or its host dies, still resumes from
local disks. Only where a host's disk is lost with both does the pool go to the persistent checkpoint.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import datetime
import functools
import json
import math
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence, Set
from types import TracebackType
from typing import TYPE_CHECKING, Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from etils import epath
from orbax.checkpoint.checkpoint_managers import preservation_policy as preservation

from dew import _coordination, _records
from dew._cleanup import attempted
from dew._coordination import Admitted, agreed, agreed_same, agreed_values, from_every_process
from dew._files import is_uri, write_atomically
from dew._interrupts import interrupts_held, interrupts_let, interrupts_let_within
from dew._records import JSON, duration, json_value, record, share, strings
from dew.batch import PARAMETER_ROOTS, Variables
from dew.checkpoints import _commits, _host, _local, _planes
from dew.checkpoints._bank_rows import BankRows, RowsRestore
from dew.checkpoints._handlers import CODEC, CompressionSpec, PlaneCodec as PlaneCodec, _handler
from dew.checkpoints._integrity import _digest, digest_paths
from dew.checkpoints._laid import NOT_LAID, Envelope as Envelope, _Laid, _Snapshot, laid_out, stored_fields
from dew.checkpoints._legacy import (
    Migration,
    _paths,
    asked,
    asked_fields,
    banked_read,
    migrated,
    migrated_fields,
    migration,
)
from dew.checkpoints._packed import (
    _stored,
    _stored_template,
    _unstored,
    check_packed,
    digest_records,
    typed_tree,
)
from dew.checkpoints._payloads import (
    MODEL,
    ONE_ITEM,
    PROFILES,
    PROJECTED,
    RESUME,
    ROLES,
    _facts,
    _from_payloads,
    _held_payloads,
    _in_payloads,
    _payload,
    _profile_node,
    _profile_path,
    _refuse_cut_resume,
    _refuse_profiles_alone,
    _refuse_whole_item,
    _StepFacts,
    roles_held,
)
from dew.checkpoints._published import (
    RankedSteps,
    generation,
    merged,
    published_beside,
    published_records,
    published_scores,
    swept,
)
from dew.checkpoints._replicas import (
    _COUNT,
    _FLAG,
    _TABLE,
    Grid,
    _from_replicas,
    _merged,
    _Wire,
    _written,
    _zeros,
)
from dew.checkpoints._room import (
    Deletion,
    Room,
    cleared,
    deletion_settled,
    fresh_confirmed,
    landed,
    maintained,
    need,
    written,
)
from dew.checkpoints._run_record import (
    PYTHON_RUN as PYTHON_RUN,
    RUN_FILE as RUN_FILE,
    held_record,
    identified,
)
from dew.checkpoints._state_trees import (
    DELTA_ENCODING,
    TreePath,
    _at,
    _averaged,
    _by_path,
    _clip_states_unpooled,
    _decode_delta_tree,
    _decode_host_deltas,
    _decode_profile_averages_device,
    _decode_profile_averages_host,
    _delta_encoding,
    _ema_deltas,
    _fields_of,
    _held_apart,
    _item_metadata,
    _logical_averages,
    _named,
    _plane_templates,
    _profile_deltas,
    _profile_location,
    _profile_metadata,
    _profiles_at,
    _refuse_narrowed,
    _refuse_reshaped,
    _snapshot_weights,
    _variable_trees,
    _with,
    _with_ema_deltas,
    ahead_done,
    parameter_storage,
    stored_as_parameter,
    stored_shapes,
)
from dew.checkpoints._step_files import (
    FROZEN_STORE,
    frozen_entries as frozen_entries,
    frozen_swept,
    step_artifact as step_artifact,
    stored_memory_timing,
)
from dew.checkpoints._step_records import (
    EARLIER_WINDOW,
    Selected,
    _check_shared,
    any_step,
    counted_processes,
    gather_positions,
    position_table,
    read_position,
    saved_metrics,
    saved_under,
    step_header,
    step_record,
)
from dew.checkpoints.averaging import (
    Averaged as Averaged,
    NotOneModel as NotOneModel,
    averaged as averaged,
    averaged_pinned as averaged_pinned,
)
from dew.checkpoints.submesh import save_args
from dew.distributed.held_rows import NO_TABLES, HeldRows
from dew.mesh import LogicalAxes
from dew.nn import sharding
from dew.nn.finite import refuse_non_finite
from dew.nn.precision import at_least_fp32
from dew.registry import from_record, to_record
from dew.telemetry.profile import region
from dew.telemetry.records import CheckpointSkipped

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

COOLDOWN_FILE = "cooldown.json"
"""The cooldown branch a run began at a step and has not finished (`Checkpoints.cooldown`), kept beside
the step's checkpoint, which it outlives: a resume from that step runs it first."""
COOLING = "cooldown"
"""Where a local step's record holds that branch as it stood at the step (`Checkpoints.cooldown`)."""
COOLED_FILE = "cooled.json"
"""In a process's local directory, the local saves whose recorded branch a run ended since (`COOLING`)."""


def location(directory: str) -> epath.Path:
    """Return the directory a run writes to: a bucket URI unchanged, a local path made absolute.

    `epath` reads and writes both, but `Path.resolve` turns `gs://bucket/run`
    into a local `gs:/bucket/run`, so only a path with no scheme is resolved.
    """
    path = epath.Path(directory)
    return path if is_uri(directory) else path.resolve()


@dataclasses.dataclass(frozen=True)
class Keep:
    """Keep latest, periodic, wall-time-spaced, predicate, and (when `ranked`) best-ranked steps.
    `weights_only` keeps archive steps beyond `latest` as model weights alone (`ROLES`)."""
    latest: int = 2
    every: int | None = None
    interval: datetime.timedelta | str | None = None
    where: Callable[[Kept], bool] | None = dataclasses.field(default=None, metadata={'record': False})
    weights_only: bool = False
    ranked: bool = True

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
    implicit: bool = False

    @property
    def score(self) -> float | None:
        """The value as a lower-is-better score, None where it ranks nothing (a nonfinite value)."""
        if not math.isfinite(self.value):
            return None
        return self.value if self.mode == 'min' else -self.value


def _recorded_rank(metrics):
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


def _in_place(tree: Mapping[str, object]) -> bool:
    """Whether a save of `tree` lands before it returns, as one orbax writes from an array's own buffer:
    the persistent and the local save alike. Orbax copies each array to host memory before its async write
    and holds the copy until the write lands. An array already in pinned host memory, as a host layout keeps
    the optimizer state and the EMA copy, stays where it is (`np.asarray` of it is a view), so the caller's
    buffer is what the write reads, and the step after a save donates that buffer: a GPU refuses ("Donation
    requested for buffer with external reference")."""
    return any(isinstance(leaf, jax.Array) and leaf.sharding.memory_kind == "pinned_host"
               for leaf in jax.tree.leaves(tree))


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
    its digest checks, and `_placed` casts and places them. A key reads as its data. A leaf reads into its
    template's shape, which `_refuse_reshaped` holds to the stored one but for a host table's zero rows past
    its own, which Orbax pads or cuts (row 19475)."""
    if jnp.issubdtype(dtype, jax.dtypes.prng_key):
        return ocp.ArrayRestoreArgs(sharding=getattr(want, 'sharding', None))
    if want is None or jax.dtypes.canonicalize_dtype(dtype) != np.dtype(dtype):
        return ocp.ArrayRestoreArgs(restore_type=np.ndarray)
    if isinstance(want, BankRows):
        return RowsRestore(dtype=dtype, bank=want)
    return ocp.ArrayRestoreArgs(sharding=getattr(want, 'sharding', None), dtype=dtype,
                                global_shape=getattr(want, 'shape', None), strict=False)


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
    """`tree`'s read leaves as `template` holds them, in its dtypes and placements. A concrete template leaf
    the checkpoint lacks comes back itself, a key as one of the implementation its step records (`_keyed`)."""
    def placed(leaf, want):
        if jnp.issubdtype(want.dtype, jax.dtypes.prng_key):
            return _keyed(leaf, want, keys)
        if leaf is want or isinstance(want, BankRows) or (
                isinstance(leaf, jax.Array) and leaf.dtype == want.dtype):
            return leaf  # A bank as it is read: its rows are cast and laid by `rows_of`.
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


def _state_tree(template, stored: Mapping[str, object]) -> dict:
    """The fields of `template` (a state, or a mapping read whole) a step holding `stored` (its fields'
    metadata, by name) restores: every checkpointed one but an optional one it holds none of (`OPTIONAL`),
    absent or written as none, as an earlier Dew wrote a state that held none (row 21618's review: a custom
    step's tokens waiting, which this Dew's state holds and an earlier one's held none of, were restored
    onto from none)."""
    from dew.state import CHECKPOINTED, OPTIONAL
    if isinstance(template, Mapping):
        return dict(template)
    return {name: getattr(template, name) for name in CHECKPOINTED
            if stored.get(name) is not None or name not in OPTIONAL}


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


def host_or_placed(on_host: bool, mesh, layout) -> None:
    """Refuse a read onto the host (`on_host`) beside a `mesh` or `layout`, which place what it reads: every
    load that takes both checks them here (`Checkpoints.variables`, `dew.inference.models.ReleasedRun`,
    `dew.interop.Pretrained.load`)."""
    if on_host and (mesh is not None or layout is not None):
        raise ValueError("on_host reads the variables into host arrays, and mesh and layout place them; "
                         "pass one")


def _filled(template, restored: dict, step: int):
    """Return `restored` as the train state `template` describes, or as it stands.

    A whole train state is refused where the serialized step or accumulation
    window disagrees with the directory it came from, since both are part of
    the resume contract.
    """
    if isinstance(template, Mapping):
        return restored
    if int(restored["step"]) != step:
        raise ValueError("checkpoint directory and serialized attempted step disagree")
    if (not isinstance(template.window_size, jax.ShapeDtypeStruct)
            and int(restored["window_size"]) != int(template.window_size)):
        raise ValueError("checkpoint accumulation window_size differs from this run")
    from dew.state import CHECKPOINTED, LAID, OPTIONAL
    # A field no checkpoint holds (the narrow copies) starts over: the
    # template's are of its own parameters, not the restored ones. An optional one the checkpoint
    # holds none of is None (`OPTIONAL`). The state is read onto the template's form, which it keeps (`LAID`).
    started = {field.name: field.default for field in dataclasses.fields(template)
               if field.name not in CHECKPOINTED and field.name not in LAID}
    return template.replace(**restored, **started,
                            **{name: None for name in OPTIONAL if name not in restored})


_WINDOWS = (("accumulation",), ("inner", "accumulation"))
"""Where an earlier Dew's step held a window (`Checkpoints.inside_update`): the run's own, or under DiLoCo its
groups'."""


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


def _rmtrees(paths: Sequence[epath.Path], failures: list[Exception]) -> None:
    """Delete each of `paths`, keeping what fails in `failures`, of any kind (a bucket's transport error is no
    `OSError`), which the agreement settling the deletion raises on every process
    (`_room.deletion_settled`): a projection's deletion's work (`_room.Deletion`)."""
    for path in paths:
        try:
            path.rmtree()
        except FileNotFoundError:
            continue
        except Exception as error:
            failures.append(error)


class _Save(NamedTuple):
    """Small records used by retention while the arrays are in flight and after commit."""

    metrics: Mapping[str, float]
    custom: dict
    payloads: tuple[str, ...]


class Checkpoints:
    """Manages the checkpoints of one run in one directory.

    Constructing one opens nothing; the orbax managers are created on first use. The directory keeps the
    latest `keep` steps, so a resume has something recent, plus the step with the lowest `loss` metric a save
    reported. A save without metrics can never become the best step.

    `local_directory` names a path on every host's own disk where the run
    keeps its latest step, which `fit` writes every `local_every` steps, or at
    each share of the run it names, such as `5%`, as `fit` resolves its other
    cadences (`dew.training.budget.every_step`), and the one before it, until
    the next is to be written and every process holds the latest.
    Each process writes the shards its devices hold under its own
    subdirectory, so the same path works for a pod and for one host running
    several processes. `latest` is the newest step every process can
    read, local or persistent, and `restore` reads it from wherever it is. A
    pool's local checkpoint restores onto the placement it was written with,
    because no process holds another process's shards (`_check_placement`);
    one process's, and the persistent checkpoint, restore onto any mesh.

    A save its storage fails (`dew.checkpoints._room`: no room, an unshared or stale directory, a permission,
    a deadline) never ends a run. One short of room clears its partial write and deletes the steps older than
    the last known-good one until what it writes fits; a step mid-run still failing is skipped (`skips`, its
    cause and remedy said), the run training on, its local copy written; a run's last is tried again, its
    trained state held, up to `wait` seconds, on SIGUSR1 to process 0, on Enter, or in a directory typed
    there (`dew.checkpoints._room.RESCUE`), its local copy written before its failure is raised. A failure
    of the code, or an interrupt, ends the run at once.
    """

    codec: CompressionSpec | PlaneCodec = CODEC
    """The codec its saves store each array in (`CODEC`); a step written under another reads as written."""

    def __init__(self, directory: str, *, keep: int | Keep = Keep.latest,
                 local_directory: str | None = None, local_every: int | str | None = None,
                 wait: float = 3600.0, codec: CompressionSpec | PlaneCodec | None = None):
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
        self.codec: CompressionSpec | PlaneCodec = type(self).codec if codec is None else codec
        # A save its storage fails (`dew.checkpoints._room`): a step mid-run skipped and a run's last tried
        # again for up to `wait` seconds. `_room` reads a directory's room (`Room`; a test sets a double);
        # `skips` holds the saves skipped, in order, on either tier.
        self.wait_seconds, self._room = wait, Room()
        self.skips: list[CheckpointSkipped] = []
        self._said = 0
        # The steps whose saves last settled skipped, each whether for want of room: the one outcome every
        # wait, recovery and published score reads (`_room.landed`, `lost`), a step leaving it as a save of
        # it is made again, where `skips` is the history a run reports.
        self._lacking: dict[int, bool] = {}
        # The persistent save in flight, its step and bytes, until a wait settles it (`_room.settled`), and
        # the bytes the save being made still writes: its payloads' and the frozen collections it stores anew.
        self._unlanded: tuple[int, int] | None = None
        self._writing, self._storing, self._seam, self._program = 0, False, False, False
        # The step an owner's attempt saves (`_room.attempted`), which meets each failure of the save's and
        # recovers from it itself: a save of none, a direct one, settles its own as every wait does (`save`).
        self._attempting: int | None = None
        self._rank_limits: dict[str, int] = {}
        self._rank_modes: dict[str, str] = {}
        self._pending: int | None = None
        # Each committed step's record, read once: its metrics and custom metadata, which `Kept`
        # views are derived from. A save in flight stages its metadata apart, until it commits.
        self._committed: dict[int, _Save] = {}
        self._staged: dict[int, _Save] = {}
        # The readers each step was kept for at the last retention, and the newest step then, applied once
        # that step's save has landed (`_project`).
        self._plan: tuple[int, dict[int, frozenset[str]]] | None = None
        self._swept = False
        # Process 0's deletion of the items the last projection cut, run behind the pool (`_project`), and
        # what it failed on.
        self._deleting: tuple[Deletion | None, frozenset[int]] | None = None
        self.local_directory = None if local_directory is None else str(location(local_directory))
        self.local_every = local_every
        # Why no record rebuilds the run (`python_run`); a configured run's own record, the one it admitted,
        # where process 0 last wrote it (`hold_run`) and where it claimed a rescue (`_room.rescued`).
        self._reasons: tuple[str, ...] = ()
        self._run_record: dict[str, JSON] | None = None
        self._admitted: frozenset[str] = frozenset()
        self._recorded: str | None = None
        self._claimed: str | None = None
        self._manager = None
        self._local_manager = None
        self._profile_snapshots: set[int] = set()
        self._provisional: int | None = None
        self._planned: tuple[Sequence[preservation.PolicyCheckpointInfo],
                             preservation.PreservationContext] | None = None
        self._metadata: tuple[bool, int, str, _StepFacts, dict] | None = None
        self._reading_resume: tuple[Selected, contextlib.ExitStack] | None = None
        self._cooling: Mapping[str, object] | None = None  # The cooldown branch begun, not ended (`cooling`)
        self._cooling_saves: set[str] = set()  # The local saves that recorded it, or a resume read it from
        self._unconfirmed = False  # A fresh run's directory left unlisted (`_room.fresh_confirmed`)
        # The local save this process wrote last, its step and save id, and the one in flight.
        self._local_written: tuple[int, str] | None = None
        self._local_unlanded: _local.Unlanded | None = None
        self._recovery: _local.Recovery | None = None
        # The local save the pool reads, its step and the directory this process holds it in.
        self._local_place: tuple[int, str] | None = None
        # The digests the save still in flight records, which no kept step lists yet.
        self._frozen_pending: set[str] = set()
        self._commits = _commits.Commits()

    def _rank_active(self, rule: Mapping[str, object] | None) -> bool:
        """Single ranking eligibility rule for retention, candidates, and `best` (row 19146)."""
        return self.keep.ranked or (bool(rule) and rule.get("implicit") is False)

    def _eligible(self, rankings: Sequence[Ranking]) -> list[Ranking]:
        """The `rankings` with a score that rank (`_rank_active`)."""
        return [rank for rank in rankings
                if rank.score is not None and self._rank_active(dataclasses.asdict(rank))]

    def _candidates(self, rankings: Sequence[Ranking], *, opened: bool = True) -> tuple[Ranking, ...]:
        """The `rankings` whose scores enter their best-K sets against the steps kept and the save in flight
        (`_rank_active`; row 19331), as this process reads them (`kept`; `_room.ranked_candidates`)."""
        eligible = self._eligible(rankings)
        if not eligible:
            return ()
        store = self._open() if opened else self._manager
        if self._pending is not None and store is not None and not store.is_saving_in_progress():
            self._pending = None
        retained = {checkpoint.step: checkpoint for checkpoint in self.kept(opened=opened)}
        if self._pending is not None and (entry := self._known(self._pending)) is not None:
            retained.setdefault(self._pending,
                                _kept(self._pending, entry.metrics, entry.custom, entry.payloads))
        candidates = []
        for rank in eligible:
            assert rank.score is not None
            key = f'checkpoint/rank/{rank.metric}'
            held = sorted(checkpoint.metrics[key] for checkpoint in retained.values()
                          if key in checkpoint.metrics
                          and self._rank_active(checkpoint.rankings.get(rank.metric)))
            if len(held) < rank.top or rank.score < held[rank.top - 1]:
                candidates.append(rank)
        return tuple(candidates)

    def would_keep(self, ranking: Ranking | Sequence[Ranking]) -> bool:
        """Return whether an evaluation would enter the best-K set of any of its trackers."""
        return bool(self._candidates((ranking,) if isinstance(ranking, Ranking) else ranking))

    def _cache_step(self, step: int, store: ocp.CheckpointManager | None) -> None:
        """Cache the header and metrics as the staged write commits, opening no array store."""
        custom = ocp.metadata.get_step_metadata(self.path(step)).custom_metadata
        metrics = saved_metrics(self.path(step)) if store is None else store.metrics(step)
        self._committed[step] = _Save(dict(metrics or {}), copy.deepcopy(custom or {}),
                                      _held_payloads(self.path(step)))
        self._staged.pop(step, None)

    def _known(self, step: int) -> _Save | None:
        return self._staged.get(step) or self._committed.get(step)

    def _custom(self, step: int) -> dict:
        held = self._known(step)
        return held.custom if held else ocp.metadata.get_step_metadata(self.path(step)).custom_metadata or {}

    def _payloads(self, step: int) -> tuple[str, ...]:
        held = self._known(step)
        return held.payloads if held else _held_payloads(self.path(step))

    def _roles_held(self, step: int) -> frozenset[str]:
        """The readers `step`'s items serve (`roles_held`), without reading metadata for split payloads."""
        return roles_held(self._payloads(step), lambda: self._custom(step))

    def committed(self) -> list[int]:
        """The steps whose checkpoints have committed, oldest first, read from the store at each call
        without opening it or writing to it, as `latest` reads it: what a process beside the one
        that trains (an evaluation worker) reads as the run saves, a save in flight listed once it
        commits. `kept` is this process's own view, its retained steps and their metadata."""
        # The name format lists finalized steps alone (a GCS step once its commit marker is written), so
        # nothing here opens the store or reads what this process cached of it.
        return sorted(found.step for found in ocp.step.standard_name_format().find_all(self.directory))

    def kept(self, *, opened: bool = True) -> list[Kept]:
        """Return the committed retained steps, oldest first; their immutable metadata is cached. The steps
        are those this process's store saw open or saved itself, or, not `opened`, its directory lists where
        the store is not open (`_room.ranked_candidates`); a reader lists another's with `committed`."""
        persistent = self._open() if opened else self._manager
        active = set(persistent.all_steps() if persistent is not None else self.committed())
        for step in set(self._committed) - active:
            del self._committed[step]
        for step in sorted(active - set(self._committed)):
            if self._complete(step):
                self._cache_step(step, persistent)
        # Each committed record with its save's published scores; `_kept` copies the rules callers change.
        records = published_records(self, active, persistent)
        return [_kept(step, *records[step], self._committed[step].payloads)
                for step in sorted(active) if step in records]

    def python_run(self, reasons: Sequence[str]) -> None:
        """Why no record rebuilds the run these checkpoints keep, each part of it a run's record cannot
        state, which `PYTHON_RUN` carries where a run defined in Python first saves (`Trainer.fit`
        names them from its own fields) and `RunConfig.read` shows."""
        self._reasons = tuple(reasons)

    def hold_run(self, record: Mapping[str, JSON], admitted: Collection[str] = ()) -> None:
        """Hold `record`, a configured run's (`dew.config.RunConfig.record`), as its root's record
        (`RUN_FILE`) in place of any its resume `admitted` (the texts it reads), written past its directory's
        check as its fit starts (`_room.preflight`), else at its first save in each directory (row 21680)."""
        self._run_record, self._recorded = json.loads(json.dumps(record)), None
        self._admitted = frozenset(admitted)

    def cooldown(self, step: int) -> Mapping[str, object] | None:
        """The cooldown branch the run began at `step` and has not finished, as it was resolved there
        (`dew.training.cooldown`); None where none is: as the step's own local save recorded it where a
        resume chose it from that tier (`COOLING`; row 21783: a resume from the local tier, the persistent
        one failing, read it there), else as its file beside the persistent steps (`COOLDOWN_FILE`)."""
        chosen = None if self._reading_resume is None else self._reading_resume[0]
        if chosen is not None and chosen.step == step == chosen.local and COOLING in chosen.custom:
            # Its branch as the copy recorded it, none where a run ended it since (`COOLED_FILE`; row 21813).
            save, held = chosen.custom.get("save"), chosen.custom[COOLING]
            pending = None if held is None or save in self._cooled() else record(held, COOLING)
            self._cooling_saves.update([str(save)] if pending is not None else [])
        else:
            path = epath.Path(self.directory) / COOLDOWN_FILE
            pending = record(json.loads(path.read_text()), COOLDOWN_FILE) if path.exists() else None
        return pending if pending is not None and pending.get("step") == step else None

    def cooling(self, pending: Mapping[str, object] | None) -> None:
        """Keep `pending` as the cooldown branch the run has begun, or with None that it has none
        unfinished; process zero writes it, beside the steps (`cooldown`), and each local save records it,
        process zero naming the local saves that recorded a branch it ends (`COOLED_FILE`)."""
        self._cooling = None if pending is None else dict(pending)
        if jax.process_index() != 0:
            return
        path = epath.Path(self.directory) / COOLDOWN_FILE
        if pending is None:
            if self.local_directory is not None and self._cooling_saves:
                cooled = epath.Path(self.local_path) / COOLED_FILE
                cooled.parent.mkdir(parents=True, exist_ok=True)
                write_atomically(cooled, json.dumps(sorted(self._cooled() | self._cooling_saves)))
            self._cooling_saves.clear()
            path.unlink(missing_ok=True)
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        write_atomically(path, json.dumps(dict(pending), sort_keys=True))

    def apart(self, step: int) -> bool:
        """Whether the standing resume chose `step` from the local tier as some process failed to list the
        persistent one (`Selected.apart`), which the run reads nothing of until it saves there again."""
        chosen = None if self._reading_resume is None else self._reading_resume[0]
        return chosen is not None and chosen.apart and chosen.step == step

    def _cooled(self) -> frozenset[str]:
        """The local saves whose recorded cooldown branch ended (`COOLED_FILE`), process zero's list."""
        path = epath.Path(self.local_path) / COOLED_FILE
        return frozenset(strings(json.loads(path.read_text()), COOLED_FILE)) if path.exists() else frozenset()

    def memory_timing(self, step: int) -> str:
        """The timing step `step`'s looped memory ran at: as its inference declaration states it, a step this
        Dew saved (`stated_memory_timing`, its declaration as written: no read of it asks this back), else as
        its tables' names say (`stored_memory_timing`), read off its persistent directory, or off the local
        replica a process holding it read where a process lost its own (`_from_holder`)."""
        if (stated := _records.stated_memory_timing(saved_under(self, step, "artifact"))) is not None:
            return stated
        local = step == self._local_latest()
        recovery = self._recovering(step) if local else None

        def read() -> str:
            root = _local.root(self, step) if local else self.directory
            return stored_memory_timing(str(epath.Path(root) / str(step)), self.directory)

        return read() if recovery is None else self._from_holder(recovery.holders, read)

    def artifact(self, step: int | str | None = None) -> JSON:
        """Return the selected step's inference declaration from its custom metadata (`_custom`)."""
        pinned = self.pinned(step)
        held = saved_under(self, pinned, "artifact")
        if held is None or not _records.record_needs_memory_timing(held):
            return held
        return _records.with_record_memory_timing(held, self.memory_timing(pinned))

    def training(self, step: int) -> JSON:
        """Return `step`'s training record, as it was written."""
        return saved_under(self, step, "training")

    def control(self, step: int) -> dict:
        """Return `step`'s control record merged with any late published scores (`published_beside`)."""
        custom = merged({}, self._custom_of(step), published_beside(self, step))[1]
        return copy.deepcopy(dict(record(custom.get('control', {}), 'control')))

    def _header(self, step: int, *, local: bool, root: str | None = None):
        """`step`'s header, a local save's where this process holds it (`root`, else `_local.root`)."""
        path = (epath.Path(root or _local.root(self, step)) / str(step) if local
                else epath.Path(self.path(step)))
        header = step_header(path)
        if header is None:
            raise ValueError(f"checkpoint {step} in {self.directory} is no longer available")
        return header

    def _custom_of(self, step: int) -> Mapping[str, object]:
        """Use the admitted header or recover a missing replica from its holder."""
        if self._reading_resume is not None and step == self._reading_resume[0].step:
            return self._reading_resume[0].custom
        if step != self._local_latest():
            return self._custom(step)
        if self._recovering(step) is not None:
            return self._step_metadata(step, local=True).custom_metadata or {}
        return self._header(step, local=True).custom_metadata or {}

    def local_save(self, step: int) -> str | None:
        """The save id of the local tier's copy of `step`, this process's (`save_local`) or the copy's own
        record's, None where it holds none: a persistent save of the step under it is one save with the copy
        (`dew.training._written`; rows 16520, 17772)."""
        if self._local_written is not None and self._local_written[0] == step:
            return self._local_written[1]
        held = self._custom_of(step).get("save") if step == self._local_latest() else None
        return held if isinstance(held, str) else None

    def _best_step(self, name: str | None) -> int | None:
        retained = self.kept()
        name = name or next((ranking for kept in reversed(retained)
                             for ranking in ([kept.ranked_by] if kept.ranked_by else list(kept.rankings))
                             if self._rank_active(kept.rankings.get(ranking))), None)
        if name is None:
            return None
        key = f'checkpoint/rank/{name}'
        candidates = [(checkpoint.metrics[key], checkpoint.step)
                      for checkpoint in retained
                      if key in checkpoint.metrics and self._rank_active(checkpoint.rankings.get(name))]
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
        """The persistent store's manager, opened by every process of the pool at once with the run's
        inventory of its steps read through it (their rankings' limits and directions, the published scores
        among them, and their post-hoc snapshots), both held once every process has both, a manager an open
        failed anywhere closed on every process that made one (row 21815: a failed inventory left the manager
        held without its rankings' directions; row 21817: one process's failed read left its peers at Orbax's
        meeting past it, which `_opened` asks no longer)."""
        if self._manager is None:
            made: list[ocp.CheckpointManager] = []

            def opened() -> tuple[ocp.CheckpointManager, tuple[dict, dict, set]]:
                made.append(store := self._opened())
                limits, modes, profiles = {}, {}, set()
                for step, (_, custom) in published_records(self, store.all_steps(), store).items():
                    profiles.update([step] if custom.get('profiles') is not None else [])
                    for name, rule in (custom.get('rankings') or {}).items():
                        limits[name], modes[name] = rule['top'], rule['mode']
                return store, (limits, modes, profiles)

            with _coordination.within(_coordination.every_process()):
                try:
                    store, (limits, modes, profiles) = _coordination.together(
                        "the checkpoint store's opening", opened)
                except BaseException as failure:
                    attempted([("Checkpoint store close", held.close) for held in made], primary=failure)
                    raise
            self._manager = store
            self._rank_limits.update(limits)
            self._rank_modes.update(modes)
            self._profile_snapshots.update(profiles)
        return self._manager

    def _read_step[T](self, phase: str, step: int | str | None, reads: str,
                      work: Callable[[Admitted, int, bool], T], placed=None) -> T:
        """`work(admitted, step, local)`, a read of the step `step` selects for a reader of `reads`
        (`_pinned`), onto where `placed`'s leaves are, as one operation (`admitting`) of the processes that
        make it, known before anything of it can fail: every one, where the run keeps no local steps or the
        step is none, as Orbax ends each read of the persistent store at a barrier of them all; those that
        share this one's agreements where the step is a local one, each reading its own."""
        if self.local_directory is None:
            local = False
            return _coordination.admitting(phase, placed, lambda admitted: work(
                admitted, self._pinned(step, reads), local), among=_coordination.every_process())

        def selected(_: Admitted) -> tuple[int, bool]:
            found = self._pinned(step, reads)
            return found, found == self._local_latest()

        def read() -> T:
            sharing = _coordination.participants()
            found, local = _coordination.admitting(f"{phase}'s step", None, selected, among=sharing)
            if not local and sharing != _coordination.every_process():
                raise ValueError(f"step {found} of {self.directory} is no local one, and processes {sharing} "
                                 "alone read it, of a run that keeps local steps: a persistent step is read "
                                 "by every process of the pool together")
            return _coordination.admitting(phase, placed, lambda admitted: work(admitted, found, local),
                                           among=sharing)
        return _coordination.together(phase, read)

    def _opened(self) -> ocp.CheckpointManager:
        """A new manager of the persistent store (`_open`), its saves joined over the pool (`_commits`): its
        root made first, where absent, by process 0 alone, in an agreement of the pool's, and not by Orbax
        (`create`), whose every process looks for it ahead of a meeting of Orbax's own that a peer whose look
        failed never comes to (row 21841); Orbax's root metadata, which no save of Dew's writes, unsynced, so
        no meeting of Orbax's follows its reads of the steps it finds (row 21817)."""
        def rooted() -> None:
            root = epath.Path(self.directory)
            if jax.process_index() == 0 and not root.exists():
                root.mkdir(parents=True, exist_ok=True)

        agreed("the checkpoint store's root", rooted)
        _check_shared(self.directory)
        options = ocp.CheckpointManagerOptions(
            preservation_policy=RankedSteps(self), best_fn=_recorded_rank, best_mode='min',
            create=False, enable_async_checkpointing=True, async_options=_commits.untimed(),
            file_options=_commits.FILES, save_root_metadata=False)
        # A step's items (`ROLES`), or the one item of a step an earlier Dew wrote or a mapping's.
        handlers = {name: _handler(self.codec) for name in (*ROLES, ONE_ITEM)}
        store = ocp.CheckpointManager(self.directory, options=options, item_handlers=handlers)
        self._commits.over(_commits.writer_of(store))
        return store

    def _step_metadata(self, step: int, *, local: bool = False) -> _StepFacts:
        """Share Orbax's array metadata and each plane item's one descriptor, validated as it opens (rows
        19176, 19692), across reads until a save or close while the step's stored generation holds; a missing
        local copy's, its first surviving holder's for every rank (`_from_holder`), every holder's validated
        first."""
        root = epath.Path(_local.root(self, step)) / str(step) if local else epath.Path(self.path(step))
        recovery = self._recovering(step) if local else None
        stored: str | None = None
        opened: dict = {}
        if recovery is not None:
            # Every surviving holder's copy validated under one agreement before any restores from its own, a
            # refusal the pool's (row 19321: a second holder's alone, raised in its restore while its peers
            # waited in `_from_replicas`); the first's read for every rank (`_from_holder`).
            agreed("the surviving copies' planes", lambda: None if recovery.lost else
                   _planes.validate_step_planes(root, use_zarr3=True))

            def read() -> JSON:
                with _local.reading(self, step) as steps:
                    own = _facts(steps.metadata(step))
                return {"custom": own.custom_metadata, "tree": _tree_record(_item_metadata(own))}

            recorded = record(self._from_holder(recovery.holders, read), "recovered step")
            metadata = _StepFacts(dict(record(recorded["custom"], "custom metadata")), record(
                _from_tree_record(json_value(recorded["tree"], "tree")), "item metadata"))
        else:
            stored = _planes.step_generation(root)
            held = self._metadata
            if held is not None and held[:3] == (local, step, stored):
                return held[3]
            local_read = _local.reading(self, step) if local else contextlib.nullcontext()
            with _planes.reading(opened), local_read as steps:
                metadata = _facts(steps.metadata(step)) if steps is not None else _facts(
                    self._open().metadata(step), self._payloads(step))
        selected = None if self._reading_resume is None else self._reading_resume[0]
        if selected is not None and step == selected.step and (
                (metadata.custom_metadata or {}).get("save") != selected.custom.get("save")):
            raise ValueError(f"checkpoint {step} in {self.directory} was replaced during resume")
        self._metadata = None if stored is None else (local, step, stored, metadata, opened)
        return metadata

    def _reading(self, step: int, *, local: bool):
        """`step`'s arrays read through the plane descriptors its metadata opened (`_step_metadata`)."""
        held = self._metadata
        return _planes.reading(held[4] if held is not None and held[:2] == (local, step) else None)

    @property
    def local_path(self) -> str:
        """Return this process's own local directory."""
        if self.local_directory is None:
            raise ValueError("this run keeps no local checkpoints")
        return str(epath.Path(self.local_directory) / f"process{jax.process_index()}")

    def _open_local(self) -> ocp.CheckpointManager:
        if self._local_manager is None:
            # orbax creates no directory for a manager over a subset of the pool.
            epath.Path(self.local_path).mkdir(parents=True, exist_ok=True)
            # The steps it keeps are deleted by what the pool holds of them (`_local.made_room`).
            self._local_manager = _local.steps(self, self.local_path, writes=True)
            _commits.ended_whole(_commits.writer_of(self._local_manager))
        return self._local_manager

    def _local_latest(self, *, pinned: tuple[int, object] | None = None) -> int | None:
        """The newest local step the pool can read, or the one of `pinned` (`_local.latest`)."""
        if self._reading_resume is not None:
            return self._reading_resume[0].local
        if self.local_directory is None:
            return None
        found = _local.latest(self, pinned)
        self._recovery, self._local_place = found.recovery, found.place
        return found.step

    def _from_holder[T: JSON](self, holders: frozenset[int], read: Callable[[], T]) -> T:
        """Share the first holder's read or its failure with those that share this process's agreements."""
        held = agreed("a holder's read", lambda: read() if jax.process_index() == min(holders) else None)
        return _coordination.by_rank(from_every_process(held))[min(holders)]

    def _recovering(self, step: int) -> _local.Recovery | None:
        recovery = self._recovery
        return recovery if recovery is not None and recovery.step == step else None

    def _complete(self, step: int) -> bool:
        """Whether `step` committed: as the open store lists it where it caches the step, else as its
        directory holds it finalized, no store opened, whose opening meets every process (row 21745: a step
        process 0 alone cached unopened, `kept`'s `opened`, opened it on process 0 alone)."""
        if step in self._committed and self._manager is not None:
            return step in self._manager.all_steps()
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
        latest = None if resume == "never" else self.latest
        if resume == "require" and latest is None:
            raise ValueError(f"resume='require' continues a run, and {self.directory} holds no checkpoint "
                             "to continue")
        held, unread = (None, False) if resume != "never" else any_step(self)
        if resume == "never":
            # Every process's listing agreed: a fresh run its storage failed to list is checked as it saves.
            self._unconfirmed = any(_coordination.by_rank(from_every_process(unread)).values())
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

    def standing[T](self, work: Callable[[], T]) -> T:
        """`work` within a scope in which this process's local saves stand as this handle lists them
        (`_local.kept`), the scope entered and left held and `work` alone let in (`interrupts_let_within`), so
        no interrupt leaves its listing standing past it (the review of the swept reads' fix)."""
        return work() if self.local_directory is None else interrupts_let_within(_local.kept(), work)

    def source(self, step: int) -> str:
        """The selected tier's directory: a local save's where it stands (`_local.root`), or its replica's."""
        return self._local_source(step) if step == self._local_latest() else self.directory

    def _local_source(self, step: int) -> str:
        recovery = self._recovering(step)
        if recovery is not None and recovery.lost:
            return f"{recovery.place} (a replica)"
        return _local.root(self, step)

    def _hold(self, artifact: JSON, tokenizer: Tokenizer | None) -> None:
        """The run's record (`_run_record.identified`) and the run holding `tokenizer`, where given, as
        `artifact`, a step's inference declaration, states it, and each other source it records the files of
        (`dew.interop.saved_sources.hold_sources`): process 0's writes beside a step, agreed before the frozen
        store's sweep, so one its storage fails meets every process at one agreement, a fault of the save
        (row 21679: process 0 failed them alone, met its peers' sweep with its fault, and the rounds
        crossed), within the save's storage seam, a bucket's transport's failure its storage's (row 21727);
        a declaration naming another tokenizer refused before it, the program's own, every process's read of
        its tokenizer's files agreed (row 21746: one process's refusal left its peers at the writes)."""
        from dew.interop.saved_sources import declared_tokenizer, hold_sources

        declared = None if tokenizer is None else agreed(
            "the declaration's tokenizer read", lambda: declared_tokenizer(artifact, tokenizer))

        def held() -> None:
            identified(self)
            hold_sources(artifact, self.directory, declared)

        with self._storage(seam=True):
            agreed("the run's record and held sources written", held)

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
        _save: str | None = None,
    ) -> None:
        """Write `state` under `step`, asynchronously, a train state with its rollout's tree of arrays where
        it holds one (`rollout`), which `rollout_state` reads back, and the run holding `tokenizer`, where
        given, the one the step's inference declaration (`artifact`) states the files of, before the step
        is written (`dew.interop.saved_sources.hold_sources`): a committed step's tokenizer is in its run. A
        train state's form (`TrainState.form`), however its save is reached, writes its stacked runs as their
        layers, a pipeline's rows each array on part of the pool by the processes holding it, each leaf one
        global array placed alike on every process (never a value each process holds of its own under one
        name, which Orbax refuses as host-local), and its host tables as held, their own rows recorded.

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
        # The bytes it writes (`_frozen`, sized by `_room.written`), whether it fails at storage (`_storage`).
        self._writing, self._storing, self._seam, self._program = 0, False, False, False
        fresh_confirmed(self)
        if isinstance(state, Mapping):
            if (saved is not None or share is not None or weights_only or _laid != NOT_LAID
                    or artifact is not None or rollout is not None or tokenizer is not None):
                raise ValueError("a mapping is saved as it is: it takes no data position, share, "
                                 "weights-only split, rung, artifact, training record or rollout, "
                                 "which a train state's save records")
            snapshot = _Snapshot(_stored(dict(state)))
            self._writing = need(snapshot.tree)
            rows, apart = NO_TABLES, False
        else:
            snapshot = self._stage_item(step, state, saved, share, rollout, _laid, weights_only=weights_only)
            # The form the state is held in, its own (`TrainState.form`), however its save was reached.
            rows, apart = laid_out(state)
        # The save in flight settled first (`_room.landed`), as Orbax's own save raises its failure where it
        # waits for it, the store opened past it (row 21682: a settle let go the manager the save wrote to).
        landed(self)
        with self._storage(seam=True):  # A store let go reopened, a bucket's transport its storage's (21747).
            persistent = self._open()
        self._project()
        if isinstance(state, Mapping):
            profiles, state_tree, frozen, paths, deltas, profile_deltas = None, snapshot.tree, {}, {}, {}, {}
            payloads = {ONE_ITEM: state_tree}
        else:
            # A run's trainer hands its objective's tokenizer (`Trainer`); a direct save holds none.
            self._hold(artifact, tokenizer)
            profiles = None if weights_only else _profiles_at(snapshot.tree)
            held, frozen, paths = self._frozen(snapshot.tree, apart, frozen_ema=_laid.frozen_ema, rows=rows)
            state_tree, deltas, profile_deltas = (
                _with_ema_deltas(held) if any(frozen.values()) else snapshot.encoded)
            payloads = _in_payloads(state_tree, None if profiles is None else profiles[0])
        profile_metadata = _profile_metadata(snapshot.tree, profiles)
        self._metadata = None
        if profiles is not None:
            self._profile_snapshots.add(step)
        scores = {**(metrics or {}), **({'checkpoint/weights_only': 1.0} if weights_only else {})}
        rankings = () if ranking is None else (ranking,) if isinstance(ranking, Ranking) else ranking
        rules = self._ranked(rankings, scores)
        identity = _save or generation()
        enc = DELTA_ENCODING if (deltas or profile_deltas) else None
        custom = {**step_record(state_tree, deltas, _laid, control, artifact, identity,
                                profile_deltas=profile_deltas, delta_encoding=enc, full_tree=snapshot.tree,
                                tables=rows),
                  "profiles": profile_metadata, "rankings": rules,
                  "primary": primary or (rankings[0].metric if rankings else None),
                  "weights_only": weights_only, "frozen": frozen, "tree": isinstance(state, Mapping),
                  **({"frozen_paths": paths} if paths else {})}
        if _save is not None and step in persistent.all_steps():
            # A save of a generation the store holds at the step, every item it writes among that step's, is
            # that save landed: a resume's local copy, chosen as the persistent listing failed, whose
            # persistent write the store lists once it recovers, saved again as the run's end rolls back to
            # it (row 21840: Orbax refuses a step it holds, `force` or not). Agreed, its read storage's.
            with self._storage(seam=True):
                held_already = agreed_same("a save's generation held", lambda: (
                    self._custom(step).get("save") == _save and set(payloads) <= self._roles_held(step)))
            if held_already:
                self._provisional = step if provisional else None
                self._lacking.pop(step, None)
                return
        # The retention policy reads this step's record without waiting for its metadata to commit;
        # a save Orbax refuses leaves the step's committed record as it was, and one it takes replaces it.
        self._staged[step] = _Save(scores, copy.deepcopy(custom),
                                   tuple(name for name in (*ROLES, ONE_ITEM) if name in payloads))
        held, self._provisional = self._provisional, step if provisional else None
        try:
            with region("checkpoint.submit"), self._storage():
                self._submit(persistent, step, payloads, scores, custom, apart)
        except BaseException:
            self._staged.pop(step)
            self._provisional = held
            raise
        self._committed.pop(step, None)
        self._pending, self._unlanded = step, (step, self._writing)
        self._lacking.pop(step, None)
        self._frozen_pending = {digest for held in frozen.values() for digest in held.values()}
        if _in_place(state_tree):
            self._landed_in_place(step, persistent)

    def _landed_in_place(self, step: int, persistent: ocp.CheckpointManager) -> None:
        """Step `step`'s save of pinned-host state written before `save` returns (`_in_place` says why): an
        owner's attempt meets the write's failure, as a storage write's, and recovers from it
        (`_room.attempted`); a direct save settles it as every wait on the writer does (`_room.landed`),
        one its storage failed skipped, never a failure Orbax consumed left for a later wait to read as
        landed."""
        with region("checkpoint.write_in_place"):
            if self._attempting == step:
                with self._storage(seam=True):
                    interrupts_let(persistent.wait_until_finished)
            else:
                landed(self)

    def _submit(self, persistent: ocp.CheckpointManager, step: int, payloads: Mapping[str, object],
                scores: Mapping[str, float], custom: Mapping[str, object], held_apart: bool) -> None:
        """Hand Orbax step `step`'s `payloads` to write, its `scores` and `custom` metadata beside them."""
        _commits.operations_aligned()
        persistent.save(step, args=ocp.args.Composite(**{
            name: ocp.args.PyTreeSave(tree, save_args=save_args(tree, held_apart))
            for name, tree in payloads.items()}), metrics=scores, force=True, custom_metadata=dict(custom))

    @contextlib.contextmanager
    def _storage(self, seam: bool = False) -> Iterator[None]:
        """The span of a save's writes to storage, past every check of its own: a failure raised in it is a
        storage write's (`_storing`, which `_room.attempted` reads), one raised before it, a save's own
        refusal (a ranking's direction, a leaf it cannot hold), never reads as a full disk; and one a writer's
        wait raised (`seam`, `_room.faulted`), no code of the program's run in it, a storage fault."""
        self._storing, self._seam, self._program = True, seam, False
        yield
        self._storing = self._seam = False

    def scored(self, step: int, metrics: Mapping[str, float], ranking: Sequence[Ranking] = (),
               control: Mapping[str, object] | None = None) -> None:
        """Publish the evaluation's metrics, rankings and updated control fields for this save. A resume
        reads those updates without changing the progress counters of the saved training state."""
        published_scores(self, step, metrics, tuple(ranking), control)

    def _ranked(self, rankings: Sequence[Ranking], scores: dict[str, float], *,
                held: bool = True) -> dict[str, dict]:
        """Each of a save's `rankings` that scored it, as its step records it, its score added to the
        step's `scores`; a direction another of the run's steps ranked otherwise refused, and, `held`, every
        ranking's direction and limit held for the run's retention (a late score's, once it is published on
        every process, `dew.checkpoints._published`)."""
        rules, modes = {}, dict(self._rank_modes)
        for rank in rankings:
            previous = modes.setdefault(rank.metric, rank.mode)
            if previous != rank.mode:
                raise ValueError(f"ranking direction for {rank.metric!r} differs from this run's checkpoints")
            if held:
                self._rank_modes[rank.metric] = rank.mode
                self._rank_limits[rank.metric] = rank.top
            if rank.score is not None:
                scores[f'checkpoint/rank/{rank.metric}'] = rank.score
                rules[rank.metric] = dataclasses.asdict(rank)
        return rules

    def _project(self) -> None:
        """Cut retained steps to their readers' items once the newest save commits. A failed save leaves
        every step as it was. Process 0 records each step's kept items (`PROJECTED`), then deletes
        the rest, and hands every process the steps it cut; a step whose deletion was cut short reads as cut,
        and its leftovers go at the first projection of a later process. It runs where every process of the
        pool does, in `save`, `wait` and `close`, before the store's collection reads the steps' references
        (`_frozen`). Process 0 deletes behind the pool, which waits on it for the cut alone: the next
        projection and `close` join it, raising what it failed on (`deletion_settled`), and a save whose
        retention drops a step the deletion is still in waits for it to end there
        (`RankedSteps.should_preserve`)."""
        persistent = self._manager
        if persistent is None:
            self._plan = None
            return
        if self._plan is None:
            return
        # One deletion at a time: a new cut waits for the last, whose failure is raised before this plan
        # is taken, so the run's next wait or close still cuts to it.
        deletion_settled(self)
        plan, self._plan = self._plan, None
        landed(self)
        newest, roles = plan
        deletions: list[Deletion] = []

        def cut() -> dict[str, list[str]]:
            """Process 0's cut of the steps (its storage's one writer), what a killed save left cleared first,
            and its worker deleting what the cut drops started, agreed with the pool, so a deletion, a write
            or a worker that fails to start there ends every process alike."""
            cuts: dict[str, list[str]] = {}
            if jax.process_index() != 0 or not self._complete(newest):
                return cuts
            steps = set(persistent.all_steps())
            swept(self, steps)
            if not self._swept:
                # What a process killed as it saved left of its steps, no save of this one in flight.
                cleared(self.directory)
            doomed: list[epath.Path] = []
            for step, needed in roles.items():
                if not needed or step not in steps or not self._complete(step):
                    continue
                payloads = self._payloads(step)
                if ONE_ITEM in payloads:
                    continue
                root = epath.Path(self.path(step))
                kept = [name for name in ROLES if name in needed and name in payloads]
                leftover = not self._swept and any((root / name).exists() for name in ROLES
                                                   if name not in kept)
                if len(kept) == len(payloads) and not leftover:
                    continue
                write_atomically(root / PROJECTED, json.dumps(kept))
                doomed.extend(root / name for name in ROLES if name not in kept and (root / name).exists())
                cuts[str(step)] = kept
            if doomed:
                deletions.append(Deletion(functools.partial(_rmtrees, doomed)))
            return cuts

        # The cut made, agreed and published as one: an interrupt lands once every process holds the cut's
        # deletion, process 0 its worker, and reads each step it cut by the items it kept, or, the cut agreed
        # by none, once process 0's worker has ended (row 21477: one landing as the agreement let it go left
        # process 0 holding no deletion its peers met it to settle; the review of its fix: one landing as the
        # hold ended left the handle reading the items the deletion takes).
        with interrupts_held():
            try:
                _, told = agreed_values("a projection's cut of the steps", cut,
                                        lambda cuts: json_value(cuts, "a projection's cut"))
            except BaseException as failed:
                for deletion in deletions:
                    deletion.drained()
                if not isinstance(failed, Exception):
                    raise
                # One its storage fails is said and cut at a later save's projection (row 21655).
                maintained(self, "a projection's cut", failed)
                return
            cuts = record(told[0], "a projection's cut")
            if cuts:
                # Every process holds the cut's deletion, process 0 its worker, which every one settles at
                # one meeting (`deletion_settled`).
                self._deleting = deletions[0] if deletions else None, frozenset(int(step) for step in cuts)
                self._metadata = None
            self._swept = True
            for step, kept in cuts.items():
                payloads = tuple(strings(kept, "a step's kept items"))
                for cache in (self._committed, self._staged):
                    if int(step) in cache:
                        cache[int(step)] = cache[int(step)]._replace(payloads=payloads)

    def _frozen(self, state_tree: dict[str, StateLeaf], held_apart: bool = False, *,
                frozen_ema: bool = False, rows: HeldRows = NO_TABLES
                ) -> tuple[Mapping[str, object], dict[str, dict[str, str]], dict]:
        """Deduplicate frozen collections (and `ema['params']` when `frozen_ema`) into `FROZEN_STORE`, each
        by its digest, a host table's at its own rows (`rows`)."""
        trees = _variable_trees(state_tree)
        held = {_named(path): {str(name): value for name, value in collections.items()
                               if (name != 'params' or (frozen_ema and path[-1] == 'ema'))
                               and jax.tree.leaves(value)}
                for path, collections in trees.items()}
        digests, paths = {}, {}
        for path in trees:
            tree = _named(path)
            digests[tree] = {}
            for name, value in held[tree].items():
                digest = _digest(value, rows.under((*path, name)))
                key = _planes.frozen_store_key(digest, value, self.codec)
                digests[tree][name] = key
                paths[key] = digest_paths(value)
        root = epath.Path(self.directory) / FROZEN_STORE
        self._writing = need(state_tree)
        with self._storage(seam=True):  # Its listing and deletions storage's, a bucket's transport's (21786).
            stored = frozen_swept(self, {digest for values in digests.values() for digest in values.values()})
        anew = {digests[tree][name]: value for tree, values in held.items() for name, value in values.items()
                if digests[tree][name] not in stored}
        apart = sum(need(value) for values in held.values() for value in values.values())
        self._writing = need(state_tree) - apart + sum(need(value) for value in anew.values())
        for digest, value in anew.items():
            with self._storage(seam=True):
                self._store(root / digest, value, held_apart)
            self._writing -= need(value)
        kept_tree: Mapping[str, object] = state_tree
        for path, collections in trees.items():
            values = held[_named(path)]
            remaining = {name: value for name, value in collections.items() if name not in values}
            kept_tree = ({name: value for name, value in kept_tree.items() if name != path[0]}
                         if not remaining and len(path) == 1 else _with(kept_tree, path, remaining))
        return kept_tree, digests, paths

    def _store(self, path: epath.Path, value: Variables, held_apart: bool) -> None:
        """One collection held apart written into the frozen store at `path` (`_frozen`)."""
        _commits.operations_aligned()
        writer = ocp.AsyncCheckpointer(_handler(self.codec), async_options=_commits.untimed(),
                                       file_options=_commits.FILES)
        with region("checkpoint.frozen"), self._commits.over(writer) as checkpointer:
            checkpointer.save(path, args=ocp.args.PyTreeSave(value, save_args=save_args(value, held_apart)))

    def _with_frozen(self, restored: dict, custom: Mapping, held: Mapping[str, Mapping] | None,
                     admitted: Admitted, *, on_host: bool = False) -> dict:
        """`restored` with each collection the step records in the store read back into its tree, onto
        `held`'s templates (`_held_apart`) or, with none, as host arrays; `on_host`, the parts `held`'s
        templates name, as host arrays in their stored dtypes."""
        for tree, names in (custom.get("frozen") or {}).items():
            path = tuple(tree.split('/'))
            templates = None if held is None else held.get(tree, {})
            collections = _at(restored, path)
            if collections is None and names and (templates is None or templates):
                collections = {}
            if isinstance(collections, Mapping):
                wanted = names if templates is None else {name: names[name] for name in templates}
                with HeldRows.read().under(path).reading():
                    values = self._frozen_values(wanted, templates, custom, path, admitted, on_host=on_host)
                restored = _with(restored, path, {**collections, **values})
        return restored

    def _frozen_values(self, digests: Mapping[str, str], templates: Mapping | None, custom: Mapping,
                       owner: tuple[str, ...], admitted: Admitted, *, on_host: bool = False
                       ) -> dict[str, Variables]:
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
                stored = typed_tree(stored, custom, root=(*owner, name), records=True)
                # A collection's records' digests asked in the shapes its store holds (`_stored_template`).
                template = (None if templates is None or name not in templates
                            else _stored_template(templates[name], stored))
                # A frozen model's runs the store holds on their layers and this run banked, or the reverse,
                # read as the store holds them (`banked_read`), as a local step's inline trees are.
                template, stack = banked_read(template, stored)
                # A collection an earlier Dew wrote otherwise (a loop memory's tables under other names, a
                # clock's of a row a knot), asked as the store holds it and handed back as the template holds
                # it (rows 17203, 17181).
                legacy = Migration({}, {}, {}) if template is None else migration(template, stored)
                template = None if template is None else asked(template, legacy)
                # A template may ask for part of the collection, one layer of a frozen base, say; the part is
                # read through the same partial restore a step's own leaves take, and only a whole read can
                # check the content against the digest the step recorded, a bank's by its every row.
                # By paths, as Orbax's metadata lists a tuple's elements (`ocp.tree.serialize_tree`).
                whole, written = True, stored
                if template is not None:
                    requested, source = ocp.tree.to_flat_dict(template), ocp.tree.to_flat_dict(stored)
                    _refuse_lacking({"/".join(key) for key in requested.keys() - source.keys()},
                                     f"{path} ({name})")
                    whole = requested.keys() == source.keys() and (on_host or all(
                        want.whole for want in requested.values() if isinstance(want, BankRows)))
                    check_packed(template, custom, root=(*owner, name))
                    with HeldRows.read().under((name,)).reading():
                        _refuse_reshaped(template, stored, f"{path} ({name})")
                    # Read into the template's containers: a sown collection's tuples (Flax's `sow`).
                    stored = ocp.tree.from_flat_dict({key: source[key] for key in requested}, target=template)
                restore_args = (
                    jax.tree.map(lambda meta: _read(None, meta.dtype), stored) if template is None or on_host
                    else jax.tree.map(lambda meta, want: _read(want, meta.dtype), stored, template))
                admitted(f"the frozen store's {digest}")  # As a step's own arrays (`_restored`).
                tree = checkpointer.restore(path, args=ocp.args.PyTreeRestore(
                    item=stored, restore_args=restore_args, partial_restore=not whole))
                if whole:
                    tables = HeldRows.read().under((name,))
                    paths = custom.get("frozen_paths", {}).get(digest)
                    before = tree if paths is not None or template is None else digest_records(tree, written)
                    direct = template is None or on_host or not tables.entries
                    recorded = tables.source if direct and tables.source is not None else tables
                    found = _digest(before, recorded, paths=paths)
                    if found != digest.split("-", 1)[0]:
                        raise ValueError(f"{path} holds content with digest {found}, not the {digest} the "
                                         f"step recorded for its {name} collection")
                if template is not None and not on_host:
                    # A stored collection holds no key.
                    tree = _placed(tree, template, {})
                values[name] = migrated(tree, legacy, None if templates is None else
                                        templates.get(name) if stack is None else template)
                if stack is not None:
                    values[name] = stack(values[name])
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
        updates, stds, _ = self._profile_updates(step)
        return updates[0], stds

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
        def read(admitted: Admitted) -> tuple[Variables, ...]:
            self.profile_metadata(step)
            facts = self._step_metadata(step)
            if PROFILES not in facts.trees:
                raise ValueError(f"the checkpoint at step {step} holds its post-hoc EMA profiles in its "
                                 "optimizer's state, one item, as an earlier Dew wrote it: read them with "
                                 "the Dew that wrote it")
            host = _host.host_read(from_local=False)
            asked = {PROFILES: jax.tree.map(lambda _: host, facts.trees[PROFILES])}
            restored = self._restored(step, None, asked, admitted, local=False, partial=False,
                                      by_payload=True)
            custom = facts.custom_metadata or {}
            decoded = _decode_profile_averages_host(restored[PROFILES]['averages'], custom)
            rows = HeldRows.recorded(custom.get("held"))
            path, _ = _profile_location(custom)
            return rows.under(path or ("opt_state",)).trimmed(decoded)
        return _coordination.admitting("checkpoint profiles", None, read, among=_coordination.every_process())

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
        own group's parameters, not an average of the outer model's trajectory, which no profile follows.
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
        _save: str | None = None,
    ) -> None:
        """Write `state` under `step` to this process's local directory, asynchronously, with its
        rollout's tree where it holds one (`rollout`, replicated: every process writes it whole), laid out
        as `save` takes it (`_Laid`): a save of its own, one with its step's persistent save where they share
        its id (`_save`, `dew.training._written`'s paired writes, `local_save`; row 16520).

        The newest step before it the pool can read stays until the next local save (`_local.made_room`), so
        one of them is whole at every moment. As with `save`, a state with arrays in pinned host memory is
        written before this returns. The placement is saved with the state, which a pool's resume is held to
        (`_check_placement`).
        A non-finite state is refused before an earlier local step is touched (`refuse_non_finite`): a local
        copy is the one a restarted node reads first."""
        # Held from its start through its last agreement (`_local.made_room`, `_local.submitted`): an
        # interrupt lands inside the next agreed operation of the save, every process's failure of it, never
        # between two of its rounds, where its peers would wait at the next for this one (the review of the
        # swept reads' fix); one arriving in its last round is handed on past it.
        with interrupts_held():
            snapshot = self._stage_item(step, state, saved, share, rollout, _laid)
            rows, apart = laid_out(state)
            written = placement(snapshot.tree)
            grids = Grid.each({name: leaf for name, leaf in snapshot.tree.items() if name != 'position'})
            coded, deltas, profile_deltas = snapshot.encoded
            state_tree = dict(coded)
            if saved is not None:
                state_tree['position'] = jax.tree.map(
                    lambda leaf: jax.device_put(leaf, state.step.sharding), state_tree['position'])
            identity = _save or generation()
            if (order := _local.made_room(self, step)) is None:
                return  # Skipped, its storage failing its room (`_local.made_room`).
            self._local_written = step, identity
            self._cooling_saves.update([identity] if self._cooling is not None else [])
            self._metadata = None
            profiles = _profiles_at(snapshot.tree)
            profile_metadata = _profile_metadata(snapshot.tree, profiles)
            enc = DELTA_ENCODING if (deltas or profile_deltas) else None
            custom = {**step_record(state_tree, deltas, _laid, control, artifact, identity,
                                    profile_deltas=profile_deltas, delta_encoding=enc,
                                    full_tree=snapshot.tree, tables=rows),
                      "order": order, "profiles": profile_metadata, "processes": jax.process_count(),
                      "placement": written, "agreed": True, COOLING: self._cooling, **held_record(self),
                      "grids": None if grids is None else [to_record(grid, Grid) for grid in grids]}
            with region("checkpoint.submit_local"):
                # Its writer opened, its directory made on a first save, inside the submission's agreement.
                _local.submitted(self, step, state_tree, lambda: self._open_local().save(
                    step, args=ocp.args.PyTreeSave(state_tree, save_args=save_args(state_tree, apart)),
                    force=True, custom_metadata=custom), identity)
            if _in_place(state_tree):
                # Pinned-host state is written before returning (`_in_place` says why).
                with region("checkpoint.write_in_place"):
                    _local.landed(self)

    def _stage_item(self, step: int, state: TrainState, saved: bytes | None, share: DataPartition | None,
                    rollout: Mapping[str, object] | None, laid: _Laid, *, weights_only: bool = False
                    ) -> _Snapshot:
        """Validate before retention changes, then stage only the fields being saved."""
        from dew.state import held_fields

        if laid.snapshot is not None:
            return laid.snapshot
        if weights_only and rollout is not None:
            raise ValueError("a weights-only snapshot resumes nothing, so it holds no rollout's state")
        refuse_non_finite(state, step, lambda: self.latest)
        state = stored_fields(state, weights_only=weights_only)
        state_tree = {name: _stored(getattr(state, name)) for name in held_fields(weights_only=weights_only)}
        if rollout is not None:
            state_tree['rollout'] = _stored(dict(rollout))
        if saved is not None and not weights_only:
            if share is None:
                raise ValueError(
                    "a data position is where one share of the data stopped; save it "
                    "with the share its stream read (share=DataPartition(...))")
            state_tree['position'] = gather_positions(saved, share)
        return _Snapshot(state_tree)

    def environment(self, step: int) -> Mapping[str, object] | None:
        """The code and machine that wrote `step`'s data position (`dew.data.plan.running_environment`), or
        None for a step that holds none, or one written before steps recorded it."""
        held = self._custom_of(step).get("environment")
        return None if held is None else record(held, "a step's environment")

    def _rung(self, step: int) -> JSON:
        """The rung the step trained on, or None for a state saved outside `fit`."""
        return saved_under(self, step, "rung")

    def boxed_axes(self, step: int | str | None = None) -> dict[tuple[str, ...], LogicalAxes]:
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

        A pool's processes read them together, from the store's opening to the last of them, so an interrupt
        one takes ends the read on every one or on none (`admitting`).
        """
        return self._read_step("run's variables", step, MODEL, lambda admitted, step, local: self._variables(
            admitted, step, ema, mesh, layout, param_dtype, parameter_roots, unread, local=local,
            on_host=on_host))

    def _variables(self, admitted: Admitted, step: int, ema: bool | None, mesh, layout,
                   param_dtype: jax.typing.DTypeLike | Storage | None, parameter_roots, unread, *,
                   local: bool, on_host: bool) -> Variables:
        from dew.batch import without
        from dew.distributed.placement import (
            Layout as DefaultLayout,
            MeshSpec as DefaultMesh,
            device_mesh as resolve_mesh,
        )
        from dew.inference.banks import banked_placement, placed_rows, spread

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
        if on_host:
            if not local:
                host = _host.host_variables(self, step, template, unread, admitted, param_dtype=param_dtype,
                                            parameter_roots=parameter_roots)
                return typed_tree(host, self._custom_of(step), root=("variables",))
            if jax.process_count() > 1:
                raise ValueError(f"step {step} is held locally, each process holding its own shards of it, "
                                 "so no process reads it whole onto its host. Read a persistent step, "
                                 "or read this one without on_host, placed as it was written")
        # On the host, restored onto this process's CPU device, every collection as a placed read restores
        # it, then fetched as host arrays: no accelerator holds them on the way.
        device_mesh = resolve_mesh(DefaultMesh().build(_host.host_devices()) if on_host
                                   else DefaultMesh() if mesh is None else mesh)
        chosen_layout = DefaultLayout() if layout is None else layout
        placement = self._read_placement(step, template, device_mesh, chosen_layout)
        # Each frozen tree's banks (`dew.training.execution.banked_frozen`) read onto their first layer's.
        frozen = {name: tree for name, tree in template["variables"].items() if name != "params"}
        placement["variables"] = {**placement["variables"], **{
            name: banked_placement(tree, placement["variables"][name]) for name, tree in frozen.items()}}
        params = self.materialized(template, placement, step=step, param_dtype=param_dtype,
                                   parameter_roots=parameter_roots)
        params = {**params, **{name: spread(params[name], placed_rows) for name in frozen}}
        return jax.device_get(params) if on_host else params

    def _read_placement(self, step: int, template: Mapping[str, Variables], mesh, layout,
                        kept: Variables | None = None) -> dict[str, Variables]:
        """Each tree of a read's `template` (`variables`') placed onto `layout` over `mesh` under the axes the
        step's modules boxed (`boxed_axes`), at the step's own paths and collections, its frozen collection a
        layer's row at a time, as the layout places a run's banked one (`spread`), each row of a
        bank where its first layer's places the bank (`banked_placement`) and a restored bank's rows land
        (`placed_rows`), the variables' placement checked (`Layout.check`) over the leaves of them `kept`
        names where given (a host tree a caller places, `placed`), else over all: the one placement a read of
        the step restores onto (`variables`) and a host read of it is placed by (`placement`)."""
        from dew.inference.banks import banked_placement, narrowed, row_sharding, shape_rows, spread

        frozen = {name: tree for name, tree in template["variables"].items() if name != "params"}
        rows = {**template, "variables": {**template["variables"], **{
            name: spread(tree, shape_rows) for name, tree in frozen.items()}}}
        checked = rows["variables"] if kept is None else narrowed(rows["variables"], kept)
        from dew.quantization import bank_axes

        with sharding.boxed(bank_axes(self.boxed_axes(step), rows["variables"])):
            placement = {name: layout.shardings(mesh, tree) for name, tree in rows.items()}
            layout.check(checked, narrowed(placement["variables"], checked), mesh)
        placement["variables"] = {**placement["variables"], **{
            name: spread(banked_placement(tree, placement["variables"][name]),
                         lambda bank, count: [row_sharding(bank)] * count) for name, tree in frozen.items()}}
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
            # Each leaf the run holds among its parameters (`stored_as_parameter`) in its storage's dtype, or
            # else in the dtype this process holds its stored one in: a stored float64 a float32 without x64.
            cast = jnp.issubdtype(leaf.dtype, jnp.floating) and stored_as_parameter(path[1:], parameter_roots)
            dtype = (leaf.dtype if storage is None or not cast
                     else storage.leaf(path[1:], np.dtype(leaf.dtype)))
            return jax.ShapeDtypeStruct(leaf.shape, jax.dtypes.canonicalize_dtype(
                dtype, allow_extended_dtype=True), sharding=sharding)

        typed = jax.tree_util.tree_map_with_path(stored_as, dict(template), dict(placement))
        values, _ = self.restore(typed, step=step)
        params = values.pop("variables")
        return merge(params, values["ema"]) if "ema" in values else params

    def stored(self, step: int | str | None = None) -> Variables:
        """Return what the checkpoint at `step` holds, without reading its values, each host table its
        placement held padded at its own rows (`HeldRows`)."""
        step = self.pinned(step)
        snapshot = self._step_metadata(step, local=step == self._local_latest())
        _refuse_profiles_alone(step, snapshot)
        p_path, p_node, p_deltas = _profile_deltas(snapshot)
        stored = _logical_averages(stored_shapes(_item_metadata(snapshot)), _ema_deltas(snapshot),
                                   p_path, p_deltas, p_node)
        frozen = epath.Path(self.directory) / FROZEN_STORE
        with ocp.Checkpointer(_handler()) as checkpointer:
            for tree, names in ((snapshot.custom_metadata or {}).get('frozen') or {}).items():
                path = tuple(tree.split('/'))
                collections = _at(stored, path)
                if collections is None and names:
                    collections = {}
                if isinstance(collections, Mapping):
                    stored = _with(stored, path, {**collections, **{
                        name: stored_shapes(_item_metadata(checkpointer.metadata(frozen / digest)))
                        for name, digest in names.items()}})
        assert isinstance(stored, Mapping)
        # Each host table at its own rows, which the step records (row 19475).
        custom = snapshot.custom_metadata or {}
        stored = HeldRows.recorded(custom.get('held')).trimmed(stored)
        return typed_tree(stored, custom)

    def inside_update(self, step: int) -> bool:
        """Whether an earlier Dew saved `step` inside an update: with the update's start in place of its
        window (its control's `EARLIER_WINDOW`), from which its resume replayed it, or with a window holding
        microbatches, any DiLoCo group's, read by what the window holds: its occupancy (`Accumulation.fill`)
        where it saved one, else its pooled counts, as the format before saved an emptied window whole
        wherever the clock stood off a window's boundary, a shortened commit's among them. This one saves
        where an update commits."""
        if EARLIER_WINDOW[0] in self.control(step):
            return True

        def read(facts: _StepFacts, restored: Callable[[dict], dict]) -> bool:
            metadata = _item_metadata(facts)
            windows = [(path, window) for path in _WINDOWS
                       if isinstance(window := _at(metadata, path), Mapping) and window]
            if not windows:
                return False
            path, window = windows[0]
            counts = ("fill",) if "fill" in window else ("statistics", "mass", "tokens", "attempts")
            held = _with(None, path, {name: window[name] for name in counts if window.get(name) is not None})
            return any(bool(np.any(np.asarray(leaf) != 0)) for leaf in jax.tree.leaves(restored(held)))
        return self._resumed(step, "accumulation window", read, _FLAG)[0]

    def _resume_facts(self, step: int, field: str, *, local: bool) -> _StepFacts:
        """What the metadata of a `step` a resume reads `field` of says."""
        facts = self._step_metadata(step, local=local)
        _refuse_cut_resume(step, facts, field)
        return facts

    def _resumed[T](self, step: int, field: str, read: Callable[[_StepFacts, Callable[[dict], dict]], T],
                    wire: _Wire[T]) -> tuple[T, str]:
        """What `read` makes of a resumable `step`'s own `field`, given the step's facts and what reads the
        leaves a tree of their metadata names as host arrays: by the pool together, its checks among them
        (`_read_step`), or, where a process lost its local copy, by the first holder of one for them all,
        what it read alone crossing the `wire`; and where this process reads the step."""
        def taken(admitted: Admitted, step: int, local: bool) -> tuple[T, str]:
            facts = self._resume_facts(step, field, local=local)

            def own(admitted: Admitted) -> T:
                return read(facts, lambda held: self._restored(
                    step, *_host.host_fields(held, local=local), admitted, local=local))
            recovery = self._recovering(step) if local else None
            found = own(admitted) if recovery is None else wire.crossed(
                lambda carried: self._from_holder(recovery.holders, carried), lambda: own(lambda _: None))
            return found, self._local_source(step) if local else self.directory
        return self._read_step(field, step, RESUME, taken)

    def window_size(self, step: int) -> int:
        """Read the saved split before compiling a resume."""
        return self._resumed(step, "window size", lambda facts, restored: int(np.asarray(
            restored({"window_size": _item_metadata(facts)["window_size"]})["window_size"])), _COUNT)[0]

    def position(self, step: int, share: DataPartition) -> bytes | None:
        """Read one share's cursor from the saved table. A surviving replica holds every row."""
        table, where = self._resumed(step, "data position", position_table, _TABLE)
        return None if table is None else read_position(table, where, share)

    def rollout_state(self, step: int, template: Mapping[str, object]) -> dict | None:
        """Restore the rollout alone at the template's placement when the step saved one."""
        def read(admitted: Admitted, step: int, from_local: bool) -> dict | None:
            snapshot = self._resume_facts(step, "rollout's state", local=from_local)
            metadata = _item_metadata(snapshot)
            if 'rollout' not in metadata:
                return None
            # A step saved before the rollout held a key holds the rest, which the rollout reads without it.
            typed = {key: value for key, value in template.items() if key in metadata['rollout']}
            wanted = _stored_template({'rollout': typed}, metadata)
            check_packed(wanted, snapshot.custom_metadata or {})
            _refuse_reshaped(wanted, metadata, self._local_source(step) if from_local else self.directory)
            restored = self._restored(step, wanted, jax.tree.map(
                lambda want: _read(want, want.dtype), wanted), admitted, local=from_local)
            return _unstored(_placed(dict(restored['rollout']), wanted['rollout'], _keys(snapshot)), typed)
        return self._read_step("rollout restore", step, RESUME, read, template)

    @overload
    def restore[StateT](self, template: StateT, step: int | str | None = None, *,
                        share: DataPartition | None = None) -> tuple[StateT, bytes | None]: ...

    @overload
    def restore(self, template: None = None, step: int | str | None = None, *,
                share: DataPartition | None = None) -> tuple[Variables, bytes | None]: ...

    def restore(self, template=None, step: int | str | None = None, *,
                share: DataPartition | None = None):
        """Restore the state at `step` and the data position of `share`.

        `template` is a pytree of `jax.ShapeDtypeStruct` naming the state leaves to restore. A leaf's sharding
        places its array there, so a checkpoint written on one mesh restores onto whatever mesh this run uses.
        `None` restores every leaf as a host array. A template leaf the checkpoint lacks raises, named, unless
        the template holds it as a concrete array, which is then kept as it is.

        A step that is the local one every process holds is read from the local directory, a pool's onto the
        placement it was written with (`_check_placement`); any other step is read from the persistent
        directory. The data position is returned as the bytes the reader of `share` resumes from (see
        `read_position`). Without a share, as for a caller that reads weights and no data, it is None.
        """
        resumes = template is not None and not isinstance(template, Mapping)
        return self._read_step(
            "checkpoint restore", step, RESUME if resumes else MODEL,
            lambda admitted, found, local: self._onto(template, found, share, admitted, from_local=local),
            template)

    def _onto(self, template, step: int, share: DataPartition | None, admitted: Admitted, *,
              from_local: bool):
        """`restore`, calling `admitted` past this process's own part (its reads of the step's records, its
        checks, a local step's own shards), before each read and exchange the pool makes together."""
        from dew.state import TrainState

        resumes = template is not None and not isinstance(template, Mapping)
        where = self._local_source(step) if from_local else self.path(step)
        if from_local and template is None and jax.process_count() > 1:
            raise ValueError(
                f"The local checkpoint at {where} holds each process's own shards, so a pool cannot read "
                f"step {step} as host arrays; restore it with the template of a run placed as it was "
                f"written, or read the persistent checkpoint at {self.path(step)}")
        snapshot = self._step_metadata(step, local=from_local)
        mapping = bool((snapshot.custom_metadata or {}).get('tree'))
        if resumes and not from_local:
            if RESUME not in self._roles_held(step):
                raise ValueError(f"step {step} of {self.directory} holds {_payload(self._payloads(step))}"
                                 " alone: a weights-only snapshot, or a step kept for its weights or "
                                 "profiles, resumes nothing; resume a whole checkpoint")
            _refuse_whole_item(step, snapshot, self.directory)
        _refuse_profiles_alone(step, snapshot)
        metadata = _item_metadata(snapshot)
        frozen = (snapshot.custom_metadata or {}).get('frozen') or {}
        frozen_top = {t for t in frozen if "/" not in t and t not in metadata}
        checked_meta = {**metadata, **{t: {} for t in frozen_top}} if frozen_top else metadata
        stored = checked_meta.keys()
        _check_template(template, checked_meta, stored, mapping=mapping)
        placed = template
        template = _clip_pooled_unsaved(template, checked_meta)
        # Earlier example budgets fit in a scalar int32. Checkpoints are taken at a commit, so
        # no open window holds another copy of the clock.
        clock = checked_meta.get("consumed")
        scalar_clock = False
        if (isinstance(template, TrainState) and template.consumed is not None
                and clock is not None and clock.shape == () and clock.dtype == np.int32
                and template.consumed.shape == (2,)):
            scalar_clock = True
            template = dataclasses.replace(template, consumed=jax.ShapeDtypeStruct(
                (), np.int32, sharding=template.consumed.sharding))
        typed, template = template, None if template is None else _stored_template(template, checked_meta)
        held: dict[str, dict] | None = None
        legacy = Migration({}, {}, {})
        # Each host table compared, read and digested at its own rows, which the step records (row 19475).
        recorded = HeldRows.recorded((snapshot.custom_metadata or {}).get('held'))
        with HeldRows.read().reading(recorded):
            if template is None:
                restored = self._host_restored(step, snapshot, metadata, admitted, local=from_local)
            else:
                restored, held, legacy = self._restore_device_tree(
                    step, template, snapshot, metadata, checked_meta, stored, frozen, frozen_top,
                    where, share, admitted, from_local=from_local, mapping=mapping)
            # Each compacted leaf where the run's template places it, derived on its held rows (17320).
            restored = self._with_frozen(dict(restored), snapshot.custom_metadata or {}, held, admitted)
            restored = migrated_fields(restored, legacy, _fields_of(placed, restored))
        table = None if mapping else restored.pop('position', None)
        saved = None if table is None or share is None else read_position(table, where, share)
        if typed is None:
            return typed_tree(restored, snapshot.custom_metadata or {}), saved
        named = typed if isinstance(typed, Mapping) else {name: getattr(typed, name) for name in restored}
        restored = _unstored(restored, {name: named[name] for name in restored})
        if scalar_clock:
            low = restored["consumed"].astype(jnp.uint32)
            restored["consumed"] = jnp.stack((low, jnp.zeros_like(low)))
        return _filled(placed, restored, step), saved

    def _restore_device_tree(self, step: int, template, snapshot, metadata, checked_meta, stored, frozen,
                             frozen_top, where: str, share: DataPartition | None,
                             admitted: Admitted, *, from_local: bool, mapping: bool
                             ) -> tuple[dict, dict[str, dict], Migration]:
        state_tree, deltas = _state_tree(template, checked_meta), _ema_deltas(snapshot)
        p_path, p_node, p_deltas = _profile_deltas(snapshot)
        encoding = _delta_encoding(snapshot)
        logical = _logical_averages(checked_meta, deltas, p_path, p_deltas, p_node)
        legacy = migration(state_tree, logical, (self.directory, frozen))
        state_tree = asked_fields(state_tree, legacy,
                                  metadata if from_local and jax.process_count() > 1 else None)
        held = _held_apart(state_tree, frozen)
        if frozen_top:
            state_tree = {k: v for k, v in state_tree.items() if k not in frozen_top or v}
        # A frozen model's runs this run holds banked that an earlier Dew's step holds on their layers in its
        # own tree (a local step's, `save_local`, which holds no frozen store), read over their layers and
        # stacked as the frozen store's are (`banked_read`, `_frozen_values`; row 19826).
        reads = {name: banked_read(value, metadata[name]) if isinstance(value, Mapping) and name in metadata
                 else (value, None) for name, value in state_tree.items()}
        state_tree = {name: read for name, (read, _) in reads.items()}
        recovery = self._recovering(step) if from_local else None
        placement = (snapshot.custom_metadata or {}).get("placement", {})
        if from_local:
            self._check_placement(step, state_tree, snapshot, recovery)
        # The extra leading axis of a byte-plane stack belongs to the encoding.
        # Compare model rows before replacing the requests with their storage form.
        check_packed(state_tree, snapshot.custom_metadata or {})
        if (recorded := HeldRows.read().source) is not None and recorded.entries:
            logical = typed_tree(logical, snapshot.custom_metadata or {}, records=True)
        _refuse_reshaped(state_tree, logical, where)
        _refuse_narrowed(state_tree, logical, where)
        state_tree, targets, p_plan = _plane_templates(
            state_tree, deltas, p_path, p_deltas, p_node)
        positioned = 'position' in stored and not mapping and share is not None
        if recovery is not None and recovery.lost:
            written = _written(state_tree, placement)
            zeros = _placed(jax.tree.map(_zeros, written), written, _keys(snapshot))
            restored = _merged(zeros, state_tree)
        else:
            restore_args = jax.tree.map(lambda want: _read(want, want.dtype), state_tree)
            if positioned:
                state_tree['position'], restore_args['position'] = _host.host_fields(
                    dict(metadata["position"]), local=from_local)
            try:
                restored = {} if not state_tree else self._restored(
                    step, state_tree, restore_args, admitted, local=from_local)
            except (TypeError, ValueError) as mismatch:
                if mapping:
                    raise ValueError(
                        f"The checkpoint at {where} holds a mapping that does not fit this "
                        f"template ({mismatch}); restore it with the structure, shapes and "
                        f"dtypes it was saved with.") from mismatch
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
        # Past a local step's own shards, or a lost copy's zeros, before the exchange that fills it; and past
        # the checks of what a read gave, before what the pool computes of it together.
        admitted("the arrays it makes of them")
        if recovery is not None:
            restored = self._recovered(dict(restored), placement, recovery, positioned)
        for path, wanted in targets.items():
            restored = _with(restored, path, self._averages(step, metadata, restored, path, wanted,
                                                            deltas[path], admitted, local=from_local,
                                                            encoding=encoding))
        restored = {name: value if (stack := reads.get(name, (None, None))[1]) is None else stack(value)
                    for name, value in _decode_profile_averages_device(restored, p_plan, encoding).items()}
        return restored, held, legacy

    def _host_restored(self, step: int, snapshot, metadata, admitted: Admitted, *, local: bool, asked=None
                       ) -> dict:
        """Restore every leaf (or `asked`) as host arrays, decoding EMA and chained profile deltas."""
        untyped = _host.host_read(from_local=local)
        read = jax.tree.map(lambda _: untyped, dict(metadata) if asked is None else asked)
        restored = self._restored(step, asked, read, admitted, local=local, partial=asked is not None)
        restored = dict(jax.tree.map(np.asarray, restored) if local else restored)
        return _decode_host_deltas(restored, snapshot)

    def _averages(self, step: int, metadata, restored, path: TreePath, targets: dict, deltas: dict,
                  admitted: Admitted, *, local: bool, encoding: str = "xor") -> Variables:
        """Decode byte-plane deltas at `path` against their stored weights onto each target placement."""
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
                    target.shape, deltas[keys].dtype,
                    sharding=None if sharding is None else sharding.with_memory_kind("device"))
        if unread:
            recovery = self._recovering(step) if local else None
            if recovery is not None and recovery.lost:
                values = [_zeros(unread[key]) for key in unread]
            else:
                weights = _with({}, weights_path, jax.tree_util.tree_map_with_path(
                    lambda keys, _: unread.get(keys, ocp.PLACEHOLDER), _at(dict(metadata), weights_path)))
                args = jax.tree.map(lambda leaf: ocp.ArrayRestoreArgs() if leaf is ocp.PLACEHOLDER
                                    else _read(leaf, leaf.dtype), weights)
                read = self._restored(step, weights, args, admitted, local=local)
                loaded = _by_path(_at(read, weights_path))
                values = [loaded[key] for key in unread]
            # A cast or host copy cannot undo the XOR. Recover the original words too.
            if recovery is not None:
                values = _from_replicas(values, recovery.grids, recovery.holders)
            lives.update(zip(unread, values, strict=True))

        return _decode_delta_tree(_at(restored, path), targets, lives, encoding)

    def _restored(self, step: int, asked, restore_args, admitted: Admitted, *, local: bool,
                  partial: bool = True, by_payload: bool = False) -> dict:
        """What `step` holds of its named state as `asked` asks (a template of it; None for every leaf
        `restore_args` names), read as `restore_args` say: a local step's one item, or from the persistent
        step's items that hold those leaves (`_in_payloads`), one of a step an earlier Dew wrote among them
        (`ONE_ITEM`). Every read of a step's own arrays goes through it. The persistent tier's is every
        process's, wherever its arrays land, as Orbax ends it at a barrier of them all, so all of them agree
        first (`admitted`, `_read_step`); a local step's is its process's own.
        `by_payload` reads `restore_args`'s own payloads, by name, as they are. An item the step does not
        hold, which its retention cut (`_project`), is refused naming what it holds."""
        if local:
            with self._reading(step, local=True), _local.reading(self, step) as steps:
                return dict(steps.restore(step, args=ocp.args.PyTreeRestore(
                    item=asked, restore_args=restore_args, partial_restore=partial)))
        facts, reading = self._step_metadata(step), self._reading(step, local=False)
        at, node = _profile_path(facts.custom_metadata), _profile_node(facts.custom_metadata)
        if one := ONE_ITEM in facts.payloads:
            args, trees, wanted = {ONE_ITEM: restore_args}, {ONE_ITEM: asked}, [ONE_ITEM]
        else:
            args = restore_args if by_payload else _in_payloads(restore_args, at, node)
            trees = {} if asked is None else _in_payloads(asked, at, node)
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
        composite = ocp.args.Composite(**{name: ocp.args.PyTreeRestore(
            item=trees.get(name), restore_args=args[name], partial_restore=partial) for name in wanted})
        admitted(f"step {step}'s {', '.join(sorted(wanted))}")
        with reading:
            restored = self._open().restore(step, args=composite)
        read = {name: dict(restored[name]) for name in wanted}
        return read[ONE_ITEM] if one else read if by_payload else _from_payloads(read, at, node)

    def _check_placement(self, step: int, state_tree: Mapping[str, StateLeaf], snapshot: _StepFacts,
                         recovery: _local.Recovery | None) -> None:
        """Validate the admitted metadata, using replica grids where the local shards are missing.
        A single writer can restore to any placement in its process."""
        with region("checkpoint.validate"):
            custom = snapshot.custom_metadata or {}
            processes = custom.get("processes")
            if processes == jax.process_count() == 1:
                return
            placed = custom.get("placement", {})
            written = _written(state_tree, placed)
            if processes != jax.process_count():
                difference = (f"written by {counted_processes(processes or 0)}, and this run has "
                              f"{counted_processes(jax.process_count())}")
            elif recovery is not None and recovery.lost:
                if Grid.each(written) == recovery.grids:
                    return
                difference = f"held by processes {sorted(recovery.holders)} on another mesh or layout"
            else:
                wanted = placement(written)
                moved = next((path for path in wanted if placed.get(path) != wanted[path]), None)
                if moved is None:
                    return
                difference = f"written with {moved} placed as {placed.get(moved)}, now {wanted[moved]}"
            # Read without opening the store, which the pool agrees on together: a process refused here alone
            # took that round against the others' word that they go on (`admitting`), and left them there.
            persistent = (self.directory if recovery is not None and recovery.lost
                          else f"step {max(self.committed(), default=None)} in {self.directory}")
            raise ValueError(
                f"Local step {step} at {self.local_path} was {difference}. Restore with its original "
                f"mesh, layout and process count, or delete {self.local_directory} to resume from "
                f"the persistent checkpoint at {persistent}.")

    def _recovered(self, restored: dict, placement, recovery: _local.Recovery, positioned: bool) -> dict:
        """Exchange only written leaves. Keep any unsaved fields each rank supplied in its template."""
        table = restored.pop("position", None)
        arrays = _from_replicas(_written(restored, placement), recovery.grids, recovery.holders)
        restored = _merged(arrays, restored)
        if positioned:
            restored["position"] = _TABLE.crossed(
                lambda carried: self._from_holder(recovery.holders, carried),
                lambda: jax.tree.map(np.asarray, dict(table or {})))
        return restored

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
        """The steps that close the open managers, which this forgets: each one's wait, the persistent save
        in flight settled as every wait on it is (`_room.landed`), the local writer's failure raised; then
        each one's close."""
        opened = [writer for writer in (self._manager, self._local_manager) if writer is not None]
        # A local save submitted on every process is settled on every process, its writer open or not: one
        # whose first copy found no room to open it holds the save in flight as its peers do.
        unlanded = self._local_unlanded is not None
        waits = [*([("Checkpoint wait", lambda: landed(self))] if self._manager is not None else []),
                 *([("Checkpoint wait", lambda: _local.landed(self))] if unlanded else [])]

        def detached():
            self._manager, self._local_manager, self._pending = None, None, None
            self._unlanded = self._local_unlanded = None
            self._planned = self._plan = None
            self._metadata = self._recovery = None
            self._committed.clear()
            self._staged.clear()
        # The projection reads the run's steps through its own manager (`_complete`), so it runs attached.
        cut = ([] if self._manager is None else [("Checkpoint projection", self._project)])
        cut.append(("Checkpoint deletion", lambda: deletion_settled(self)))
        return [*waits, ("Checkpoint compiles ahead", ahead_done), *cut,
                ("Checkpoint detach", detached), *(("Checkpoint close", writer.close) for writer in opened)]

    def wait(self) -> None:
        """Block until pending async writes have landed on disk."""
        with region("checkpoint.wait"):
            # The persistent save in flight settled by its own writer's failure alone: one short of room is
            # skipped, every process alike (`_room.landed`); the local writer's and the compiles' raised.
            # A local save submitted on every process is settled on every process, its writer open or not.
            unlanded = self._local_unlanded is not None
            try:
                attempted([*([("Checkpoint wait", lambda: _local.landed(self))] if unlanded else []),
                           ("Checkpoint compiles ahead", ahead_done)])
            finally:
                landed(self)
            self._pending = None
            self._project()

    def written(self, step: int, write: Callable[[], None], *, final: bool, say: Callable[[str], None],
                local: Callable[[], None] | None = None) -> bool:
        """`write`, the save of step `step`, whether it saved, recovered where its storage fails it
        (`dew.checkpoints._room.written`): a step mid-run skipped, a run's last (`final`) tried again, its
        trained state held, its `local` copy written where it never lands, the save in flight before it."""
        return written(self, step, write, final=final, say=say, local=local)

    @property
    def skipped(self) -> list[int]:
        """The steps whose persistent saves were skipped, in order (`skips`)."""
        return [skip.step for skip in self.skips if skip.directory == self.directory]

    def unsaid(self) -> list[CheckpointSkipped]:
        """The saves skipped (`skips`) since this was last read, those a run reports, a save in flight's among
        them once a wait settled it."""
        unsaid, self._said = self.skips[self._said:], len(self.skips)
        return unsaid

    def lost(self, step: int) -> bool:
        """Whether step `step`'s save, as it last settled, was skipped (`_lacking`), a save of it in
        flight landed first, every process alike: a run's last step, saved before the run knew it was its
        last, saved again."""
        if self._unlanded is not None and self._unlanded[0] == step:
            self.wait()
        return step in self._lacking


_local.stand_reads(Checkpoints)
