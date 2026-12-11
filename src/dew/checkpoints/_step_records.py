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

from dew import _position
from dew._coordination import agreed, agreed_same, from_every_process, pool_size
from dew._records import JSON, json_value
from dew.mesh import LogicalAxes

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints
    from dew.data.dataset import DataPartition


# These counters identify the progress of the saved arrays. A later evaluation can change its stop
# controls, but cannot make that saved step consume another example, token or microbatch.
COMMITTED_TOKENS = "committed_tokens"
CONSUMED_COMMITTED = "consumed_committed"
CONSUMED_EXAMPLES = "consumed_examples"
DISPATCHED_MICROBATCHES = "dispatched_microbatches"
PROGRESS_FIELDS = frozenset((COMMITTED_TOKENS, CONSUMED_COMMITTED, CONSUMED_EXAMPLES,
                             DISPATCHED_MICROBATCHES))


@dataclasses.dataclass(frozen=True)
class Selected:
    """The step and tier a resume chose, including a fresh start when neither tier has a step."""

    step: int | None
    local: int | None
    custom: Mapping[str, object]

    @classmethod
    def of(cls, checkpoints: Checkpoints, prepared: Selected | None = None) -> Selected:
        """Choose a resume at build time. On reopen read the same step and tier from storage before
        touching the run record or the data, even if a newer step exists beside it."""
        from dew.checkpoints import _step_custom
        from dew.checkpoints._payloads import RESUME

        alone = pool_size() == 1
        local = checkpoints._local_latest() if prepared is None or prepared.step == prepared.local else None
        if prepared is None or prepared.step is None:
            def newest() -> int | None:
                return checkpoints._newest(RESUME, local)

            step = newest() if alone else agreed_same("resume checkpoint", newest)
            if prepared is not None and step is not None:
                raise ValueError(f"a checkpoint appeared in {checkpoints.directory} after preparation")
            if step is None:
                return cls(None, local, {})
        else:
            step = prepared.step
            if step == prepared.local and step != local:
                raise ValueError(f"local checkpoint {step} is no longer available in {checkpoints.directory}")

        def metadata(step: int = step) -> Mapping[str, object]:
            custom = (checkpoints._step_metadata(step, local=True).custom_metadata
                      if local == step else _step_custom(checkpoints.path(step)))
            if custom is None or (prepared is not None and prepared.custom.get("save") != custom.get("save")):
                raise ValueError(f"checkpoint {step} in {checkpoints.directory} was replaced during resume")
            return custom

        custom = metadata() if alone else agreed("resume metadata", metadata)
        if not alone:
            agreed_same("checkpoint generation", lambda: custom.get("save"))
        return cls(step, local, custom)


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
    """What `step` of `checkpoints` was saved with under `key` among its custom metadata, None where it
    holds none: the local step's as its process holds it, a committed one's from the persistent directory.
    Read by a resume of an earlier run's marks (`dew.config.earlier.TYPED_OPTIMIZER`), no public API's."""
    return json_value(checkpoints._custom_of(step).get(key), key)


def step_record(deltas: Mapping[str, list[str]], control: dict | None, rung: JSON, artifact: JSON,
                training: JSON, boxed: Mapping[tuple[str, ...], LogicalAxes] | None,
                tree: Mapping[str, object] | None = None) -> dict:
    """What a persistent and a local save both record of a step: the leaves of each average it stores as
    their differences from their weights, by the average's name, its control state, its rung, its inference
    artifact, what its objective's loss computes (`training`, `Objective.training_record`), its boxed axes,
    the implementation of each key its `tree` holds (`key_record`), and, where it holds a data position,
    the code and machine that wrote it (`running_environment`), which the position itself holds none of
    (row 5862)."""
    from dew.data.plan import running_environment

    held = tree is not None and "position" in tree
    return {"deltas": dict(deltas), "control": copy.deepcopy(control or {}), "rung": rung,
            "artifact": artifact, "training": training, "boxed": boxed_record(boxed),
            "keys": key_record(tree),
            **({"environment": running_environment()} if held else {})}


def key_record(tree: Mapping[str, object] | None) -> dict[str, str]:
    """Each key's implementation among `tree`'s arrays, by its dtype's name (`key<rbg>`: "rbg"), which a
    restore types the key's stored data by (`dew.checkpoints._keyed`), as Orbax's array metadata store
    would, which the handler Dew saves with keeps none of (`dew.checkpoints._types`). An implementation
    JAX names none of, which no name restores, is left out."""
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
    """Gather every process's iterator position into the checkpoint's `position` table.

    'rows' is a uint8 [process_count, longest] array with one row per
    process, 'lengths' the unpadded length of each, and 'shares' the
    `[index, count]` of the data share each process read. A process reports
    the position it holds, and Orbax writes a host array from process 0
    alone, so the rows are gathered onto every process before a save. The
    rows differ in length, so their lengths are stored with them.

    There is one row per process whatever kind the position is. A global
    position is the same bytes on every process, and gathering it lets
    `read_position` check that the rows agree before another partition reads it.
    """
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
    """Read the position the reader of `share` resumes from, out of a saved table.

    A global position is a record count over an order that is the same at
    any partition, so every row is a valid position for every reader;
    `dew._position` declares that property and `read_position` relies on it.
    Its rows agree where they name one place (`dew._position.place`): the
    bytes of processes that mounted the data at different paths differ in
    the paths alone.
    A share's own offset resumes only readers of that same share, whichever
    processes they are, and any other reader is refused with the shares named.
    """
    written = len(table['lengths'])
    # Row order, not set order: bytes hash differently per interpreter, and
    # which of the refusals below a broken checkpoint gets is a diagnostic.
    rows = [_row(table, index) for index in range(written)]
    if _position.translates(rows[0]):
        if any(_position.place(row) != _position.place(rows[0]) for row in rows[1:]):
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
