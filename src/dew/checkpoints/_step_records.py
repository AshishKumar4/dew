"""What a checkpoint's step records beside its state: the table of every process's data position
(`PositionTable`) and the step's record of its EMA deltas, control state, rung,
inference artifact, boxed axes and keys' implementations (`step_record`), which a persistent and a local
save share."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import errno
import json
import logging
import re
import sys
from collections.abc import Callable, Iterator, Mapping
from typing import TYPE_CHECKING, Literal, NamedTuple, Self

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from etils import epath
from orbax.checkpoint._src.path import atomicity_defaults

from dew import _position
from dew._coordination import (
    PeerFailure,
    agreed,
    agreed_same,
    by_rank,
    from_every_process,
    looked_by_every_process,
    pool_size,
)
from dew._files import is_uri
from dew._interrupts import interrupts_held_but
from dew._records import JSON, json_value, listed, record, strings, text
from dew.checkpoints._state_trees import _item_metadata
from dew.mesh import LogicalAxes

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints
    from dew.checkpoints._laid import _Laid
    from dew.checkpoints._payloads import _StepFacts
    from dew.data.dataset import DataPartition
    from dew.distributed.held_rows import HeldRows

_log = logging.getLogger(__name__)


# These counters identify the progress of the saved arrays. A later evaluation can change its stop
# controls, but cannot make that saved step consume another example, token or microbatch.
COMMITTED_TOKENS = "committed_tokens"
CONSUMED_COMMITTED = "consumed_committed"
CONSUMED_EXAMPLES = "consumed_examples"
DISPATCHED_MICROBATCHES = "dispatched_microbatches"
EARLIER_WINDOW = ("window_from", "window_accumulation", "window_rows", "window_collections")
"""The fields an earlier Dew wrote of a save inside an update, whose resume replayed the update from its
start (`Checkpoints.inside_update`)."""
PROGRESS_FIELDS = frozenset((COMMITTED_TOKENS, CONSUMED_COMMITTED, CONSUMED_EXAMPLES,
                             DISPATCHED_MICROBATCHES, *EARLIER_WINDOW))


def entries(path: epath.Path) -> frozenset[str] | None:
    """What the directory at `path` holds, by name, one listing; None where nothing is there. Its storage's
    failure is raised: `exists` and `is_dir`, which Orbax judges a checkpoint by (`is_checkpoint_finalized`),
    read an I/O error as absence, and a step read as absent or unfinished is one its reader deletes or writes
    over."""
    try:
        return frozenset(entry.name for entry in path.iterdir())
    except NotADirectoryError:
        return frozenset()
    except Exception as failed:
        if _nothing_there(path, failed):
            return None
        raise


def _nothing_there(path: epath.Path, failed: Exception) -> bool:
    """Whether a listing of `path` `failed` for want of anything there. TensorFlow, which etils lists a bucket
    through where it is installed, raises an error of its own for that, and the same one where it could not
    tell (its `is_directory` reads any failure as no directory), so its `exists`, which raises then, is
    asked."""
    tensorflow = sys.modules.get("tensorflow")
    return isinstance(failed, FileNotFoundError) or (
        tensorflow is not None and isinstance(failed, tensorflow.errors.NotFoundError) and not path.exists())


def named_steps(directory: str) -> list[int]:
    """The steps the entries of a run's `directory` are named for, oldest first, whatever they hold."""
    return sorted(int(name) for name in entries(epath.Path(directory)) or () if name.isdecimal())


UNCOMMITTED = ocp.path.atomicity_types.TMP_DIR_SUFFIX
"""What Orbax names a write with, past its checkpoint's name, until it commits it by a rename."""

SET_APART = re.compile(rf"\d+{re.escape(UNCOMMITTED)}.*|dew-deleted-\d+-[0-9a-f]{{8}}")
"""The whole name of a step's directory that is none: a write Orbax has not committed, or a step its owner was
deleting (`dew.checkpoints._room.set_aside`), named so no listing of Orbax's reads it."""


def _unmarked(path: epath.Path, held: Callable[[], frozenset[str] | None]) -> bool:
    """Whether Orbax commits a checkpoint at `path` by a marker, as in a bucket, which renames nothing, and
    what it `held` lacks one."""
    commits = atomicity_defaults.get_default_temporary_path_class(path)
    return (commits is ocp.path.atomicity.CommitFileTemporaryPath
            and ocp.path.atomicity_types.COMMIT_SUCCESS_FILE not in (held() or ()))


def unfinished(path: epath.Path) -> bool:
    """Whether the checkpoint at `path`, in a directory that holds Orbax's alone, is one it never
    committed."""
    return UNCOMMITTED in path.name or _unmarked(path, lambda: entries(path))


Place = Literal["absent", "unfinished", "stands", "other"]


def place(step: epath.Path) -> Place:
    """What is at the directory named for a `step`, off its one listing (`entries`): nothing; a write Orbax
    began, its record there, and never committed; a committed step; or something else, a directory that holds
    nothing among them, whoever made it, read by no run and deleted by none."""
    held = entries(step)
    if held is None:
        return "absent"
    if "_CHECKPOINT_METADATA" not in held:
        return "other"
    return "unfinished" if _unmarked(step, lambda: held) else "stands"


def stands(step: epath.Path) -> bool:
    """Whether a committed step stands at the directory named for it (`place`)."""
    return place(step) == "stands"


def step_header(path: epath.Path):
    """Read a step without opening its array stores. A missing step differs from a damaged one."""
    if not (path / "_CHECKPOINT_METADATA").exists():
        return None
    try:
        return ocp.metadata.get_step_metadata(path)
    except ValueError as error:
        raise ValueError(f"{path}'s step metadata does not read") from error


@dataclasses.dataclass(frozen=True)
class Selected:
    """The step and tier a resume chose, including a fresh start when neither tier has a step."""

    step: int | None
    local: int | None
    custom: Mapping[str, object]
    legacy_commit: int | None = None
    apart: bool = False
    """Whether the step is the local tier's, chosen as some process failed to list the persistent tier
    (`_newest_agreed`), which every process agrees."""

    @classmethod
    def of(cls, checkpoints: Checkpoints, prepared: Selected | None = None, *, fresh: bool = False
           ) -> Selected:
        """Choose a resume at build time. On reopen read the same step and tier from storage before
        touching the run record or the data, even if a newer step exists beside it. A run started afresh
        (`fresh`, `resume="never"`) chooses none, listing nothing (row 21711)."""
        alone = pool_size() == 1
        apart = prepared is not None and prepared.apart
        if prepared is None or prepared.step is None:
            local = checkpoints._local_latest()
            step, apart = (None, False) if fresh else _newest_agreed(checkpoints, local, alone=alone)
            if prepared is not None and step is not None:
                raise ValueError(f"a checkpoint appeared in {checkpoints.directory} after preparation")
            if step is None:
                return cls(None, local, {})
        else:
            step = prepared.step
            local = (checkpoints._local_latest(pinned=(step, prepared.custom.get("save")))
                     if prepared.local == step else None)
            if step == prepared.local and step != local:
                raise ValueError(f"local checkpoint {step} is no longer available in {checkpoints.directory}")

        def metadata(step: int = step) -> Selected:
            header = checkpoints._header(step, local=local == step)
            custom = header.custom_metadata or {}
            identity = custom.get("save")
            stamp = header.commit_timestamp_nsecs if identity is None else None
            if prepared is not None and (prepared.custom.get("save") != identity or (
                    identity is None and (stamp is None or stamp != prepared.legacy_commit))):
                raise ValueError(f"checkpoint {step} in {checkpoints.directory} was replaced during resume")
            return cls(step, local, custom, stamp, apart)

        if alone:
            return metadata()
        recovery = checkpoints._recovering(step) if local == step else None
        selected = agreed("resume metadata", lambda: None if recovery and recovery.lost else metadata())
        if recovery is not None:
            # Only holders have a legacy commit timestamp. Lost replicas read a holder's record.
            def held() -> JSON:
                assert selected is not None
                return json_value(selected.custom, "local checkpoint")

            custom = checkpoints._from_holder(recovery.holders, held)
            if selected is None:
                selected = cls(step, local, record(custom, "local checkpoint"), apart=apart)
        assert selected is not None
        agreed_same("checkpoint generation", lambda: selected.custom.get("save"))
        return selected


def saved_metrics(step: str) -> Mapping[str, float] | None:
    """The scores a committed step's save recorded beside it, read where the step's directory `step` holds
    them (Orbax's own `metrics` item, which `CheckpointManager.metrics` restores), no store opened; none
    where it holds none (row 21729's review: the step's header holds none of them, and a reopened run read
    its ranked steps as scoreless)."""
    path = epath.Path(step) / "metrics" / "metrics"
    return json.loads(path.read_text()) if path.exists() else None


def newest_taken(checkpoints: Checkpoints) -> int | None:
    """The newest step a directory of the persistent tier is named for, whatever it holds but a write Orbax
    never committed: what a run started afresh never writes beside."""
    return next((step for step in sorted(checkpoints._named(), reverse=True)
                 if place(epath.Path(checkpoints.path(step))) != "unfinished"), None)


def any_step(checkpoints: Checkpoints) -> tuple[int | None, bool]:
    """The newest step `checkpoints` hold of either tier, whatever it holds, a directory only named as one
    among them (`newest_taken`), which a run started afresh
    (`resume="never"`) never writes beside (`Checkpoints.resumed`), and whether its storage failed the
    persistent tier's listing, said, the local tier's step kept, which the run's first save checks again
    (`dew.checkpoints._room.fresh_confirmed`; row 21711: an unreadable directory ended a run that resumes
    none; its review: a local step a failed listing hid was written beside; row 21814: the directory's steps
    were never read again before its first save wrote beside them)."""
    from dew.checkpoints._room import storage_failed

    local = checkpoints._local_latest()
    try:
        found = newest_taken(checkpoints)
        return max((step for step in (found, local) if step is not None), default=None), False
    except Exception as unread:
        if not storage_failed(unread):
            raise
        _log.warning("resume='never' starts the run afresh, and the persistent checkpoints in %s could not "
                     "be listed (%s); its first save lists them again", checkpoints.directory, repr(unread))
        return local, True


def _newest_agreed(checkpoints: Checkpoints, local: int | None, *, alone: bool) -> tuple[int | None, bool]:
    """The newest step a resume reads (`Checkpoints._newest`) of the persistent tier and this
    process's `local` one, as every process agrees it (`agreed_same`), and whether it is the local one apart
    from the persistent tier: where some process's storage fails that tier's listing (`storage_failed`, a
    bucket's transport's among it), every process's local step, where each holds that same one, said; the
    listing's failure raised on every process otherwise, the failing process's own, a peer's on the others,
    never read as a tier with no step (row 21711: an I/O error listing the persistent tier ended a run whose
    local tier held its resume); a failure of the program's raised so, every process told it first (row
    21784: a transport's failure on one process left its peers at the agreement)."""
    from dew.checkpoints._payloads import RESUME
    from dew.checkpoints._room import storage_failed

    unread: Exception | None = None
    try:
        found = checkpoints._newest(RESUME, local)
    except Exception as failure:
        found, unread = local, failure
    kind = None if unread is None else "storage" if storage_failed(unread) else "program"
    told = by_rank(from_every_process([kind, local]))
    failing = [rank for rank, (said, _) in told.items() if said is not None]
    if (program := next((rank for rank in failing if told[rank][0] == "program"), None)) is not None:
        if kind == "program" and unread is not None:
            raise unread
        raise PeerFailure(f"process {program}'s listing of the persistent checkpoints in "
                          f"{checkpoints.directory} failed, no fault of its storage",
                          phase="newest checkpoint", rank=program)
    if not failing:
        return (found if alone else agreed_same("newest checkpoint", lambda: found)), False
    if local is None or {held for _, held in told.values()} != {local}:
        if unread is not None:
            raise unread
        raise PeerFailure(f"process {failing[0]} could not list the persistent checkpoints in "
                          f"{checkpoints.directory}, and the pool holds no one local step to resume",
                          phase="newest checkpoint", rank=failing[0])
    _log.warning("the persistent checkpoints in %s could not be listed on process(es) %s; the run resumes "
                 "its local step %d", checkpoints.directory, failing, local)
    return local, True


@contextlib.contextmanager
def chose(checkpoints: Checkpoints, prepared: Selected | None = None, *, fresh: bool = False
          ) -> Iterator[tuple[contextlib.ExitStack, Selected]]:
    """One lifetime from choosing a step (`Selected.of`, checking again the generation a build `prepared`)
    through placing its arrays, and the choice: its local saves stand as they were chosen
    (`Checkpoints.standing`'s scope) until the scope closes, as a fit closes it once placed
    (`Trainer._started_fit`). Nested readers borrow that scope and its choice. Entered and left within its
    owner's hold, the owner's work alone let in (`selecting`: `Trainer._fit`, `Trainer.place`;
    `TrainerConfig.read_resume`; a fit closes it as it starts within one, `interrupts_let_within`), so the
    scope is taken, published with what lets it go, and let go whole however its owner ends (the review of the
    swept reads' fix)."""
    from dew.checkpoints import _local  # Which reads this module's step headers.

    if (reading := checkpoints._reading_resume) is not None:
        yield reading[1], reading[0]
        return

    def released() -> None:
        checkpoints._reading_resume = None

    with contextlib.ExitStack() as scope:
        local = checkpoints.local_directory is not None
        scope.enter_context(_local.kept() if local else contextlib.nullcontext())
        selected = Selected.of(checkpoints, prepared, fresh=fresh)
        scope.callback(released)
        checkpoints._reading_resume = (selected, scope)
        yield scope, selected


def selecting[T](checkpoints: Checkpoints | None, work: Callable[[contextlib.ExitStack], T], *,
                 fresh: bool = False) -> T:
    """`work` given `chose`'s scope, where a run reads `checkpoints`, or a scope of its own where it reads
    none, entered and left within a hold, `work` alone let in (`interrupts_held_but`), so the choice and its
    saves' scope stand whole however `work` ends (the review of the swept reads' fix)."""
    if checkpoints is None:
        with interrupts_held_but() as let, contextlib.ExitStack() as scope:
            return let(lambda: work(scope))
    with interrupts_held_but() as let, chose(checkpoints, fresh=fresh) as (scope, _):
        return let(lambda: work(scope))


def saved_under(checkpoints: Checkpoints, step: int, key: str) -> JSON:
    """The marker stored under `key` on the step a resume selected, including a local copy."""
    return json_value(checkpoints._custom_of(step).get(key), key)


def step_record(tree: Mapping[str, object], deltas: Mapping[str, list[str]], laid: _Laid,
                control: dict | None, artifact: JSON, identity: str, *,
                profile_deltas: Mapping[str, list[str]] | None = None,
                delta_encoding: str | None = None, full_tree: Mapping, tables: HeldRows) -> dict:
    """Metadata shared by both tiers. The control snapshot belongs to this exact update. Record the
    writer's environment when the step carries a cursor, so data resume can explain a mismatch, and each
    host table's own rows, which the state's form (`tables`) holds padded past (row 19475)."""
    from dew.checkpoints._packed import packed_fields
    from dew.data.plan import running_environment

    return {"deltas": dict(deltas), "control": copy.deepcopy(control or {}), "rung": laid.rung,
            "packed": packed_fields(full_tree),
            "artifact": artifact, "training": laid.training, "boxed": boxed_record(laid.boxed),
            **({"held": tables.record()} if tables.entries else {}),
            "keys": key_record(tree), "save": identity,
            **({"profile_deltas": dict(profile_deltas)} if profile_deltas else {}),
            **({"delta_encoding": delta_encoding} if delta_encoding is not None else {}),
            **({"environment": running_environment()} if "position" in tree else {})}


def key_record(tree: Mapping[str, object] | None) -> dict[str, str]:
    """Map PRNG key dtypes to their implementations for restores without Orbax's dtype store."""
    keys = (leaf for leaf in jax.tree.leaves(tree)
            if isinstance(leaf, jax.Array) and jnp.issubdtype(leaf.dtype, jax.dtypes.prng_key))
    impls = {key.dtype.name: jax.random.key_impl(key) for key in keys}
    return {name: impl for name, impl in impls.items() if isinstance(impl, str)}


def boxed_record(boxed: Mapping[tuple[str, ...], LogicalAxes] | None) -> list[dict[str, list[str | None]]]:
    """The boxed axes as a step's metadata holds them, one path and its names each (`boxed_read`)."""
    return [{"path": list(path), "names": list(names)} for path, names in (boxed or {}).items()]


def boxed_read(recorded: object) -> dict[tuple[str, ...], LogicalAxes]:
    """The axes `boxed_record` wrote, by path: none of a step that recorded none."""
    def named(entry: JSON, key: str) -> tuple[tuple[str, ...], LogicalAxes]:
        fields = record(entry, key)
        return strings(fields["path"], "boxed path"), listed(
            fields["names"], "boxed names", what="a list of axes' names",
            read=lambda name, at: None if name is None else text(name, at))

    return dict(listed(recorded or (), "boxed axes", read=named, what="a list of paths and their names"))


def counted_processes(count: int) -> str:
    return f"{count} process" + ("es" if count != 1 else "")


class PositionTable(NamedTuple):
    """Every process's data position as a step's tree holds it (`_asdict`): `rows`, a byte string a process,
    padded to one length; their unpadded `lengths`; and `shares`, the (index, count) of the data shard each
    read, which the earliest steps hold none of."""

    rows: np.ndarray
    lengths: np.ndarray
    shares: np.ndarray | tuple[()] = ()

    @classmethod
    def gathered(cls, saved: bytes, share: DataPartition) -> Self:
        """Every process's `saved` position and the share it read, the same table on every rank."""
        told = from_every_process([saved.hex(), share.index, share.count])
        every = [bytes.fromhex(hexed) for hexed, _, _ in told]
        # The integer width a jax array of int64 takes, as the table's always had.
        integer = jax.dtypes.canonicalize_dtype(np.int64)
        lengths = np.asarray([len(entry) for entry in every], integer)
        rows = np.zeros((len(every), int(lengths.max())), np.uint8)
        for row, entry in zip(rows, every, strict=True):
            row[:len(entry)] = np.frombuffer(entry, np.uint8)
        return cls(rows, lengths, np.asarray([[index, count] for _, index, count in told], integer))

    def position(self, where: str, share: DataPartition) -> bytes:
        """Translate a global cursor by record count, ignoring mount paths. A share-local cursor
        belongs only to readers of that same share. In both cases replicas must agree."""
        written = len(self.lengths)
        # Row order, not set order: bytes hash differently per interpreter, and
        # which of the refusals below a broken checkpoint gets is a diagnostic.
        rows = [np.asarray(row[:int(length)], np.uint8).tobytes()
                for row, length in zip(self.rows, self.lengths, strict=True)]
        if _position.translates(rows[0]):
            first = _position.place(rows[0])
            if any(_position.place(row) != first for row in rows[1:]):
                raise ValueError(
                    f"The checkpoint at {where} holds a global data position that "
                    f"differs between the {counted_processes(written)} that wrote it. A global "
                    f"position is one place in one order, so those processes read "
                    f"different orders and no single one of their positions is this "
                    f"run's.")
            return rows[0]
        held = [(int(index), int(count)) for index, count in np.asarray(self.shares)]
        mine = [row for row, written_share in zip(rows, held, strict=bool(held))
                if written_share == (share.index, share.count)]
        if not mine:
            raise _position.PlanChanged(
                ("topology",),
                f"The checkpoint at {where} holds data positions for the shares "
                f"{sorted(set(held))} (index, count), and this reader reads share "
                f"{share.index} of {share.count}. A position is where one share of "
                f"the data stopped and cannot be translated to another share, so "
                f"resume it on a mesh whose processes read those shares: {_position.PER_SHARE}.")
        if any(row != mine[0] for row in mine[1:]):
            raise ValueError(
                f"The checkpoint at {where} holds positions for share {share.index} "
                f"of {share.count} that differ between the processes that read it; "
                f"a share's readers read the same records, so no one of them is "
                f"where the share stopped.")
        return mine[0]


def position_table(facts: _StepFacts, restored: Callable[[dict], dict]) -> dict[str, np.ndarray] | None:
    """A step's saved data position table as host arrays (`Checkpoints.position`), read by `restored`; None
    where it saved none, or saved its position in its tree."""
    metadata = _item_metadata(facts)
    if "position" not in metadata or facts.mapping:
        return None
    return jax.tree.map(np.asarray, dict(restored({"position": dict(metadata["position"])})["position"]))


class UnsharedDirectory(OSError):
    """A checkpoint directory some processes of a pool do not see as process 0 writes it (`_check_shared`):
    a storage fault, which a run skips its save for, the run training on, and the next save tries again (row
    21655: refused as a misuse of the directory, it ended a run two hours in). Its errno is the file those
    processes miss (`ENOENT`), so no judgment of its room reads it as a full disk's (`_room.short`)."""

    def __init__(self, message: str):
        super().__init__(errno.ENOENT, message)


def _check_shared(directory: str) -> list[str]:
    """Refuse a directory the processes of a pool do not all see (`UnsharedDirectory`); the warnings of those
    that read it through an NFS mount caching lookups (`dew._coordination.cached_lookups`), which may miss a
    file another host wrote there, each naming its rank, its mount and the fix.

    Orbax writes one checkpoint across a pool: every process writes the
    shards it holds, process 0 writes the metadata and commits the step once
    they all have, and a restore reads shards other processes wrote. On
    disks of their own, process 0 commits a step without the others' shards
    while they see no step at all, so a resume trains different states on
    different processes. Process 0 leaves a file in the directory and every
    process looks for it; a bucket is one store for every process already.
    """
    if jax.process_count() == 1 or is_uri(directory):
        return []
    looks = by_rank(looked_by_every_process(directory))
    cached = [f"process {rank} reads {directory} through the NFS mount {look.cached}, which caches lookups: "
              f"remount it with `-o lookupcache=none` on that host" for rank, look in looks.items()
              if look.cached is not None]
    cached += [f"process {rank} could not read its mounts ({look.unread}), so whether it reads {directory} "
               "through an NFS mount caching lookups is unknown" for rank, look in looks.items()
               if look.unread is not None]
    blind = [rank for rank, look in looks.items() if not look.seen]
    if blind:
        raise UnsharedDirectory(
            f"The checkpoint directory {directory} is not shared: process(es) {blind} of "
            f"{jax.process_count()} do not see the file process 0 wrote there. A checkpoint "
            f"is written by every process of the pool and read back by any, so the "
            f"directory has to be one every process reads and writes, on a shared "
            f"filesystem or in a bucket. Each host's own disk can hold local checkpoints "
            f"beside it (local_directory). A process may miss it holding a lookup it cached before the "
            f"directory or one above it was moved or remade on an NFS server, or before the file was "
            f"written (`lookupcache`)" + "".join(f"; {warning}" for warning in cached))
    return cached
