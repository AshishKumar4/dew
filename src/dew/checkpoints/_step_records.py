"""What a checkpoint's step records beside its state: the table of every process's data position
(`gather_positions`, `read_position`) and the step's record of its EMA deltas, control state, rung,
inference artifact, boxed axes and keys' implementations (`step_record`), which a persistent and a local
save share."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
from collections.abc import Iterator, Mapping
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from etils import epath

from dew import _position
from dew._coordination import agreed, agreed_same, from_every_process, pool_size
from dew._records import JSON, json_value, record
from dew.mesh import LogicalAxes

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints
    from dew.checkpoints._laid import _Laid
    from dew.data.dataset import DataPartition


# These counters identify the progress of the saved arrays. A later evaluation can change its stop
# controls, but cannot make that saved step consume another example, token or microbatch.
COMMITTED_TOKENS = "committed_tokens"
CONSUMED_COMMITTED = "consumed_committed"
CONSUMED_EXAMPLES = "consumed_examples"
DISPATCHED_MICROBATCHES = "dispatched_microbatches"
WINDOW_FROM = "window_from"
"""Where a save inside an update holds the start of the update beside the state: the step it began at, which
a resume replays on from to the step saved (`dew.training._written.window_started`)."""
WINDOW_ACCUMULATION = "window_accumulation"
"""The steps such an update pools, which its replay pools alike."""
WINDOW_ROWS = "window_rows"
"""The rows each of such an update's batches held, in their order, which its replay's are held to."""
WINDOW_COLLECTIONS = "window_collections"
"""The collections such an update's start holds (`dew.state.WindowStart.mutable`), which its restore reads."""
PROGRESS_FIELDS = frozenset((COMMITTED_TOKENS, CONSUMED_COMMITTED, CONSUMED_EXAMPLES,
                             DISPATCHED_MICROBATCHES, WINDOW_FROM, WINDOW_ACCUMULATION, WINDOW_COLLECTIONS,
                             WINDOW_ROWS))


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

    @classmethod
    def of(cls, checkpoints: Checkpoints, prepared: Selected | None = None) -> Selected:
        """Choose a resume at build time. On reopen read the same step and tier from storage before
        touching the run record or the data, even if a newer step exists beside it."""
        from dew.checkpoints._payloads import RESUME

        alone = pool_size() == 1
        if prepared is None or prepared.step is None:
            local = checkpoints._local_latest()

            def newest() -> int | None:
                return checkpoints._newest(RESUME, local)

            step = newest() if alone else agreed_same("newest checkpoint", newest)
            if prepared is not None and step is not None:
                raise ValueError(f"a checkpoint appeared in {checkpoints.directory} after preparation")
            if step is None:
                return cls(None, local, {})
        else:
            step = prepared.step
            local = checkpoints._local_latest(pinned=step) if prepared.local == step else None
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
            return cls(step, local, custom, stamp)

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
                selected = cls(step, local, record(custom, "local checkpoint"))
        assert selected is not None
        agreed_same("checkpoint generation", lambda: selected.custom.get("save"))
        return selected


@contextlib.contextmanager
def selecting(checkpoints: Checkpoints | None, prepared: Selected | None = None
              ) -> Iterator[contextlib.ExitStack]:
    """One lifetime from choosing a step through placing its arrays. Nested readers borrow that scope."""
    if checkpoints is not None and checkpoints._reading_resume is not None:
        yield checkpoints._reading_resume[1]
        return
    with contextlib.ExitStack() as scope:
        if checkpoints is not None:
            checkpoints._reading_resume = (prepared or Selected.of(checkpoints), scope)

            @scope.callback
            def released() -> None:
                checkpoints._reading_resume = None
        yield scope


def saved_under(checkpoints: Checkpoints, step: int, key: str) -> JSON:
    """The marker stored under `key` on the step a resume selected, including a local copy."""
    return json_value(checkpoints._custom_of(step).get(key), key)


def step_record(tree: Mapping[str, object], deltas: Mapping[str, list[str]], laid: _Laid,
                control: dict | None, artifact: JSON, identity: str, *,
                profile_deltas: Mapping[str, list[str]] | None = None,
                delta_encoding: str | None = None) -> dict:
    """Metadata shared by both tiers. The control snapshot belongs to this exact update. Record the
    writer's environment when the step carries a cursor, so data resume can explain a mismatch."""
    from dew.data.plan import running_environment

    return {"deltas": dict(deltas), "control": copy.deepcopy(control or {}), "rung": laid.rung,
            "artifact": artifact, "training": laid.training, "boxed": boxed_record(laid.boxed),
            # Each host table's own rows, which its placement holds padded past (row 19475).
            **({"held": laid.staging.tables.record()}
               if laid.staging is not None and laid.staging.tables.entries else {}),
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
    """The boxed axes as a step's metadata holds them, one path and its names each."""
    return [{"path": list(path), "names": list(names)} for path, names in (boxed or {}).items()]


def counted_processes(count: int) -> str:
    return f"{count} process" + ("es" if count != 1 else "")


def gather_positions(saved: bytes, share: DataPartition) -> dict:
    """Gather a position table on every rank. Each row is a padded byte string with its unpadded
    length and the data shard it read. For a global cursor, read_position checks the rows agree
    before a different partition uses them."""
    told = from_every_process([saved.hex(), share.index, share.count])
    every = [bytes.fromhex(hexed) for hexed, _, _ in told]
    # The integer width a jax array of int64 takes, as the table's always had.
    integer = jax.dtypes.canonicalize_dtype(np.int64)
    lengths = np.asarray([len(entry) for entry in every], integer)
    rows = np.zeros((len(every), int(lengths.max())), np.uint8)
    for row, entry in zip(rows, every, strict=True):
        row[:len(entry)] = np.frombuffer(entry, np.uint8)
    return {'rows': rows, 'lengths': lengths,
            'shares': np.asarray([[index, count] for _, index, count in told], integer)}


def _row(table: dict, index: int) -> bytes:
    """Return one row of a `gather_positions` table, without its padding."""
    row = np.asarray(table['rows'][index], np.uint8)
    return row[:int(table['lengths'][index])].tobytes()


def read_position(table: dict, where: str, share: DataPartition) -> bytes:
    """Translate a global cursor by record count, ignoring mount paths. A share-local cursor
    belongs only to readers of that same share. In both cases replicas must agree."""
    written = len(table['lengths'])
    # Row order, not set order: bytes hash differently per interpreter, and
    # which of the refusals below a broken checkpoint gets is a diagnostic.
    rows = [_row(table, index) for index in range(written)]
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
    held = [(int(index), int(count)) for index, count in np.asarray(table['shares'])]
    mine = [row for row, written_share in zip(rows, held, strict=True)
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
