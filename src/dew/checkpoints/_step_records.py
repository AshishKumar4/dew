"""What a checkpoint's step records beside its state: the table of every process's data position
(`gather_positions`, `read_position`) and the step's record of its EMA deltas, control state, rung,
inference artifact, boxed axes and keys' implementations (`step_record`), which a persistent and a local
save share."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from etils import epath

from dew import _position
from dew._coordination import agreed, agreed_same, from_every_process, pool_size
from dew._files import write_atomically
from dew._records import JSON, json_value, record
from dew.mesh import LogicalAxes

if TYPE_CHECKING:
    from dew.checkpoints import Checkpoints
    from dew.checkpoints._laid import _Laid
    from dew.checkpoints._payloads import _StepFacts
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
    commit_ns: int | None = None
    attestation_ns: int | None = None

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
            commit_ns = header.commit_timestamp_nsecs
            stamp = commit_ns if identity is None else None
            if prepared is not None and (prepared.custom.get("save") != identity or (
                    identity is None and (stamp is None or stamp != prepared.legacy_commit))):
                raise ValueError(f"checkpoint {step} in {checkpoints.directory} was replaced during resume")
            return cls(step, local, custom, stamp, commit_ns, commit_ns)

        if alone:
            return metadata()
        recovery = checkpoints._recovering(step) if local == step else None
        selected = agreed("resume metadata", lambda: None if recovery and recovery.lost else metadata())
        if recovery is not None:
            # Holders supply both custom metadata and commit timestamp to lost replicas.
            def held() -> JSON:
                assert selected is not None
                return {"custom": json_value(selected.custom, "local checkpoint"),
                        "commit": selected.commit_ns}

            payload = record(checkpoints._from_holder(recovery.holders, held), "local checkpoint")
            if selected is None:
                raw_commit = payload.get("commit")
                commit_ns = raw_commit if isinstance(raw_commit, int) else None
                selected = cls(step, local, record(payload["custom"], "local checkpoint"),
                               commit_ns=commit_ns, attestation_ns=None)
        assert selected is not None
        if local == step:
            own_r0 = selected.commit_ns if (jax.process_index() == 0
                                            and (recovery is None or not recovery.lost)) else None
            r0_commit = from_every_process(own_r0)[0]
            attest = r0_commit if isinstance(r0_commit, int) else None
            selected = dataclasses.replace(selected, attestation_ns=attest)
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


LEGACY_RAMP_FILE = "legacy_ramp.json"
"""Frozen `(step, save)`-bound ramp provenance captured before `run.json` is overwritten on resume."""


@dataclasses.dataclass(frozen=True)
class StepProvenance:
    """Identity of the checkpoint step whose cursor `read_position` is loading."""

    run_directory: str
    step: int
    save: str | None
    commit_ns: int | None
    is_latest: bool
    attestation_ns: int | None = None


def _read_local_attested_json(path: epath.Path, attestation_ns: int,
                              run_directory: str) -> Mapping[str, object] | None:
    """Open local `run.json` once, fstat that exact descriptor against `attestation_ns`, verify the journal,
    and decode the same descriptor's bytes so concurrent atomic replacement cannot split mtime and body."""
    raw = str(path)
    if "://" in raw:
        return None
    content: bytes | None = None
    with contextlib.suppress(OSError), open(raw, "rb") as handle:
        if os.fstat(handle.fileno()).st_mtime_ns <= attestation_ns:
            content = handle.read()
    if content is None or _journal_overwritten(run_directory, attestation_ns):
        return None
    parsed: object = None
    with contextlib.suppress(UnicodeDecodeError, json.JSONDecodeError):
        parsed = json.loads(content)
    return parsed if isinstance(parsed, Mapping) else None


def _read_json_mapping(path: epath.Path) -> Mapping[str, object] | None:
    if not path.exists():
        return None
    raw: object = None
    with contextlib.suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
        raw = json.loads(path.read_text())
    return raw if isinstance(raw, Mapping) else None


def _journal_overwritten(run_directory: str, commit_ns: int) -> bool:
    """Whether a local `tracking/records.jsonl` records a `RunRecord` started after `commit_ns`."""
    if "://" in run_directory:
        return False
    journal = epath.Path(run_directory) / "tracking" / "records.jsonl"
    if not journal.exists():
        return False
    lines: list[str] = []
    with contextlib.suppress(OSError, UnicodeDecodeError):
        lines = journal.read_text().splitlines()
    for line in lines:
        entry: object = None
        with contextlib.suppress(json.JSONDecodeError):
            entry = json.loads(line)
        if isinstance(entry, Mapping) and entry.get("type") == "RunRecord":
            recorded_at = entry.get("time")
            if isinstance(recorded_at, (int, float)) and int(recorded_at * 1_000_000_000) > commit_ns:
                return True
    return False


def _header_commit_ns(checkpoints: Checkpoints, step: int, *, local: bool) -> int | None:
    with contextlib.suppress(ValueError):
        commit = checkpoints._header(step, local=local).commit_timestamp_nsecs
        return commit if isinstance(commit, int) else None
    return None


def _commit_origin(checkpoints: Checkpoints, step: int, *, local: bool) -> tuple[int | None, int | None]:
    """`(commit_ns, attestation_ns)` for `step`: `commit_ns` is the header's commit timestamp (recovered
    from a surviving holder on lost local replicas); `attestation_ns` is rank 0's own commit timestamp
    broadcast to all local readers (None when rank 0 lost its local replica), the only clock comparable to
    rank 0's `run.json` and journal."""
    if checkpoints._reading_resume is not None and checkpoints._reading_resume[0].step == step:
        selected = checkpoints._reading_resume[0]
        return selected.commit_ns, selected.attestation_ns
    if not local:
        commit = _header_commit_ns(checkpoints, step, local=False)
        return commit, commit
    recovery = checkpoints._recovering(step)
    if recovery is not None:
        held = checkpoints._from_holder(recovery.holders,
                                        lambda: _header_commit_ns(checkpoints, step, local=True))
        commit = held if isinstance(held, int) else None
    else:
        commit = _header_commit_ns(checkpoints, step, local=True)
    if recovery is not None and 0 not in recovery.holders:
        return commit, None
    if pool_size() == 1:
        return commit, commit
    own_r0 = _header_commit_ns(checkpoints, step, local=True) if jax.process_index() == 0 else None
    r0_commit = from_every_process(own_r0)[0]
    return commit, (r0_commit if isinstance(r0_commit, int) else None)


def step_provenance(checkpoints: Checkpoints, step: int,
                    snapshot: _StepFacts | None = None,
                    local: bool | None = None) -> StepProvenance:
    """Generation-bound provenance for `step`, reusing in-memory `snapshot` and `Selected` metadata."""
    from dew.checkpoints._payloads import RESUME

    local_latest = checkpoints._local_latest()
    from_local = (step == local_latest) if local is None else local
    held = checkpoints._custom_of(step) if snapshot is None else (snapshot.custom_metadata or {})
    raw_save = held.get("save")
    newest = checkpoints._newest(RESUME, local_latest)
    commit_ns, attestation_ns = _commit_origin(checkpoints, step, local=from_local)
    return StepProvenance(
        run_directory=checkpoints.directory,
        step=step,
        save=raw_save if isinstance(raw_save, str) else None,
        commit_ns=commit_ns,
        is_latest=newest is None or step >= newest,
        attestation_ns=attestation_ns,
    )


def _recorded_local_dir(raw: Mapping[str, object] | None) -> str | None:
    """Local tier directory recorded in `run.json` (`trainer.local_directory / trainer.name`), if any."""
    if raw is None:
        return None
    fields = raw.get("fields")
    trainer = fields.get("trainer") if isinstance(fields, Mapping) else None
    inner = trainer.get("fields", trainer) if isinstance(trainer, Mapping) else None
    if not isinstance(inner, Mapping):
        return None
    local_root, name = inner.get("local_directory"), inner.get("name")
    return os.path.join(local_root, name) if isinstance(local_root, str) and isinstance(name, str) else None


def newest_committed_step(
    directory: str | epath.Path,
    role: str | None = None,
    *,
    steps: Sequence[int] | None = None,
    complete: Callable[[int], bool] | None = None,
    roles_of: Callable[[int], frozenset[str]] | None = None,
) -> int | None:
    """Newest finalized step in `directory` holding `role` (or any finalized step when `role` is None),
    shared by `Checkpoints._newest` and legacy ramp preservation without opening array stores."""
    from dew.checkpoints._payloads import _held_payloads, roles_held

    root = epath.Path(directory)
    if steps is None:
        if not root.exists():
            return None
        steps = [found.step for found in ocp.step.standard_name_format().find_all(str(root))]
    for step in sorted(steps, reverse=True):
        step_path = root / str(step)
        is_complete = (complete(step) if complete is not None
                       else step_path.exists() and ocp.utils.is_checkpoint_finalized(step_path))
        if not is_complete:
            continue
        if role is None:
            return step
        held = (roles_of(step) if roles_of is not None else roles_held(
            _held_payloads(str(step_path)),
            lambda p=step_path: {} if (h := step_header(p)) is None else (h.custom_metadata or {}),
        ))
        if role in held:
            return step
    return None


def _directory_step_header(directory: epath.Path) -> tuple[int, ocp.metadata.StepMetadata] | None:
    """Newest finalized resumable step and its header in `directory`, using the shared step selector."""
    from dew.checkpoints._payloads import RESUME

    step = newest_committed_step(directory, RESUME)
    if step is None:
        return None
    header = step_header(directory / str(step))
    return None if header is None else (step, header)


def _latest_directory_provenances(run_directory: str) -> list[StepProvenance]:
    """Provenances for every eligible outgoing resume generation across `run_directory` (its newest
    resumable durable step) and the outgoing `run.json`'s own rank-0 local tier (its newest resumable local
    step when at least as new as the durable step), ordered local-first."""
    root = epath.Path(run_directory)
    durable = _directory_step_header(root)
    local_root = _recorded_local_dir(_read_json_mapping(root / "run.json"))
    local = _directory_step_header(epath.Path(local_root) / "process0") if local_root is not None else None
    selected: list[tuple[int, ocp.metadata.StepMetadata]] = []
    if local is not None and (durable is None or local[0] >= durable[0]):
        selected.append(local)
    if durable is not None:
        selected.append(durable)
    found: list[StepProvenance] = []
    for step, header in selected:
        raw_save = (header.custom_metadata or {}).get("save")
        save = raw_save if isinstance(raw_save, str) else None
        commit = header.commit_timestamp_nsecs
        commit_ns = commit if isinstance(commit, int) else None
        found.append(StepProvenance(
            run_directory=run_directory, step=step, save=save, commit_ns=commit_ns, is_latest=True,
            attestation_ns=commit_ns))
    return found


def _matches_legacy_entry(entry: Mapping[str, object],
                          provenance: StepProvenance) -> Mapping[str, object] | None:
    if entry.get("save") != provenance.save:
        return None
    if provenance.save is None and (provenance.commit_ns is None
                                    or entry.get("commit") != provenance.commit_ns):
        return None
    attested = entry.get("record")
    return attested if isinstance(attested, Mapping) else None


def _step_ramp_record(provenance: StepProvenance) -> Mapping[str, object] | None:
    """Attested ramp provenance for `provenance`, or None when provenance is absent, malformed, remote
    without save-owned sidecar, recovered from a non-rank-0 host clock without sidecar, or stale."""
    root = epath.Path(provenance.run_directory)
    legacy_file = root / LEGACY_RAMP_FILE
    if legacy_file.exists():
        legacy = _read_json_mapping(legacy_file)
        if legacy is None:
            return None
        steps = legacy.get("steps")
        if not isinstance(steps, Mapping):
            return None
        recorded = steps.get(str(provenance.step))
        entries = recorded if isinstance(recorded, list) else [recorded]
        for entry in entries:
            if (isinstance(entry, Mapping)
                    and (attested := _matches_legacy_entry(entry, provenance)) is not None):
                return attested
        return None
    if (not provenance.is_latest or provenance.attestation_ns is None
            or "://" in provenance.run_directory):
        return None
    return _read_local_attested_json(root / "run.json", provenance.attestation_ns, provenance.run_directory)


def preserve_legacy_ramp(run_directory: str, extra: Sequence[StepProvenance] = ()) -> None:
    """Freeze all attested outgoing legacy generations across `run_directory`, its outgoing `run.json`'s
    rank-0 local tier, and any already-admitted generation in `extra` once before `run.json` is overwritten,
    so an interrupted relaxed resume, moved local tier, local-tier loss, or direct `RunConfig.save` keeps
    every attested generation's ramp and never attributes the new `run.json`'s ramp to an older cursor."""
    from dew.data.ramp import recorded_ramp_record

    root = epath.Path(run_directory)
    legacy_file = root / LEGACY_RAMP_FILE
    if legacy_file.exists() or not (root / "run.json").exists():
        return
    same_dir = str(root)
    scoped_extra = tuple(entry for entry in extra if str(epath.Path(entry.run_directory)) == same_dir)
    candidates = (*_latest_directory_provenances(run_directory), *scoped_extra)
    if not candidates:
        return
    steps: dict[str, list[dict[str, object]]] = {}
    seen: set[tuple[int, str | None, int | None]] = set()
    for candidate in candidates:
        raw = _step_ramp_record(candidate)
        attested = None if raw is None else recorded_ramp_record(raw)
        if attested is None:
            continue
        identity = (candidate.step, candidate.save,
                    None if candidate.save is not None else candidate.commit_ns)
        if identity in seen:
            continue
        seen.add(identity)
        steps.setdefault(str(candidate.step), []).append({
            "save": candidate.save,
            **({} if candidate.save is not None else {"commit": candidate.commit_ns}),
            "record": attested,
        })
    write_atomically(legacy_file, json.dumps({"steps": steps}, indent=2, sort_keys=True))


type ProvenanceSource = StepProvenance | Callable[[], StepProvenance | None] | None


def _with_run_ramp(saved: bytes, provenance: ProvenanceSource) -> bytes:
    """Backfill legacy `ramp_steps` from attested generation provenance in a single cursor pass, resolving
    `provenance` lazily only when a pre-train cursor holds an unannotated rampable plan (row 18824)."""
    if provenance is None:
        return saved
    from dew.data.ramp import ramp_held

    def record_source() -> Mapping[str, object] | None:
        resolved = provenance() if callable(provenance) else provenance
        return None if resolved is None else _step_ramp_record(resolved)

    return ramp_held(saved, record_source)


def read_position(table: dict, where: str, share: DataPartition, *,
                  provenance: ProvenanceSource = None) -> bytes:
    """Translate a global cursor by record count, ignoring mount paths. A share-local cursor
    belongs only to readers of that same share. In both cases replicas must agree."""
    written = len(table['lengths'])
    # Row order, not set order: bytes hash differently per interpreter, and
    # which of the refusals below a broken checkpoint gets is a diagnostic.
    rows = [_row(table, index) for index in range(written)]
    from dew.data.balance import shares_held

    if _position.translates(rows[0]):
        first = _position.place(rows[0])
        if any(_position.place(row) != first for row in rows[1:]):
            raise ValueError(
                f"The checkpoint at {where} holds a global data position that "
                f"differs between the {counted_processes(written)} that wrote it. A global "
                f"position is one place in one order, so those processes read "
                f"different orders and no single one of their positions is this "
                f"run's.")
        # The shares its processes read over, which a position saved before its plan stated them holds.
        saved = shares_held(rows[0], int(np.asarray(table['shares'])[0][1]))
        return _with_run_ramp(saved, provenance)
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
    # Its share's own, read over the share count its writers read, which a position saved before its plan
    # stated that count holds (row 17627's review: a read of phases' finished phases read none).
    return _with_run_ramp(shares_held(mine[0], share.count), provenance)
