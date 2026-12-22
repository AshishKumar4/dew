"""What a checkpoint's step records beside its state: the table of every process's data position
(`gather_positions`, `read_position`) and the step's record of its EMA deltas, control state, rung,
inference artifact, boxed axes and keys' implementations (`step_record`), which a persistent and a local
save share."""

from __future__ import annotations

import contextlib
import contextvars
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
            # Holders supply both custom metadata and canonical holder commit timestamp to all ranks.
            def held() -> JSON:
                assert selected is not None
                return {"custom": json_value(selected.custom, "local checkpoint"),
                        "commit": selected.commit_ns}

            payload = record(checkpoints._from_holder(recovery.holders, held), "local checkpoint")
            raw_commit = payload.get("commit")
            commit_ns = raw_commit if isinstance(raw_commit, int) else None
            if selected is None:
                selected = cls(step, local, record(payload["custom"], "local checkpoint"),
                               commit_ns=commit_ns, attestation_ns=None)
            else:
                selected = dataclasses.replace(selected, commit_ns=commit_ns)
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
                saved: bytes | None = None,
                profile_deltas: Mapping[str, list[str]] | None = None,
                delta_encoding: str | None = None) -> dict:
    """Metadata shared by both tiers. The control snapshot belongs to this exact update. Record the
    writer's environment when the step carries a cursor, so data resume can explain a mismatch, and mark
    `ramp_stated` when the cursor already states its ramp policy so modern saves skip legacy ramp
    migration (row 18805)."""
    from dew.data.plan import running_environment
    from dew.data.ramp import needs_ramp_steps

    ramp_stated = "position" in tree and saved is not None and not needs_ramp_steps(saved)
    return {"deltas": dict(deltas), "control": copy.deepcopy(control or {}), "rung": laid.rung,
            "artifact": artifact, "training": laid.training, "boxed": boxed_record(laid.boxed),
            # Each host table's own rows, which its placement holds padded past (row 19475).
            **({"held": laid.staging.tables.record()}
               if laid.staging is not None and laid.staging.tables.entries else {}),
            "keys": key_record(tree), "save": identity,
            **({"profile_deltas": dict(profile_deltas)} if profile_deltas else {}),
            **({"delta_encoding": delta_encoding} if delta_encoding is not None else {}),
            **({"environment": running_environment()} if "position" in tree else {}),
            **({"ramp_stated": True} if ramp_stated else {})}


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

ADAPTATION_PROVENANCE_FILE = "adaptation_provenance.json"
"""Explicit `(step, save)`-bound `ADAPTATION_WEIGHTED` migration provenance for markerless training-only
checkpoints lacking both `artifact["adaptation"]` and a resolvable writer revision (row 18849)."""


def adaptation_clean_revision(custom: Mapping[str, object]) -> str | None:
    """Return the saved writer revision when `custom["environment"]` records a clean build (row 18947)."""
    env = custom.get("environment")
    if isinstance(env, Mapping) and env.get("clean") is True and isinstance(rev := env.get("revision"), str):
        return rev
    return None


def adaptation_generation_id(custom: Mapping[str, object], commit_ns: int | None = None) -> str:
    """Attested generation identity for `ADAPTATION_PROVENANCE_FILE`: `custom["save"]` when present,
    or `commit_timestamp_nsecs` for legacy headers lacking a save ID (never descriptive metadata)."""
    raw_save = custom.get("save")
    if isinstance(raw_save, str) and raw_save:
        return f"save:{raw_save}"
    if isinstance(commit_ns, int):
        return f"commit:{commit_ns}"
    raise ValueError("checkpoint header lacks both save ID and commit timestamp to attest its generation")


def selected_generation(checkpoints: Checkpoints, step: int) -> tuple[Mapping[str, object], int | None]:
    """Return `(custom_metadata, canonical_commit_ns)` for `step`, sharing one pool-wide holder
    commit timestamp across all ranks for local saves (both all-present and recovered; row 18849)."""
    local = step == checkpoints._local_latest()
    custom = checkpoints._custom_of(step)
    commit_ns, attestation_ns = _commit_origin(checkpoints, step, local=local)
    return custom, (attestation_ns if attestation_ns is not None else commit_ns)


def selected_generations(checkpoints: Checkpoints, step: int
                         ) -> tuple[Mapping[str, object], tuple[int | None, ...]]:
    """Return `(custom_metadata, attested_commit_ns_tuple)` for binding `step` at migration time.
    For multi-process markerless local saves, collects every verified holder's Orbax commit timestamp so
    exact resume survives losing rank 0 without rebinding (row 19020)."""
    local = step == checkpoints._local_latest()
    custom, canonical = selected_generation(checkpoints, step)
    raw_save = custom.get("save")
    if (isinstance(raw_save, str) and raw_save) or not local or pool_size() == 1:
        return custom, (canonical,)
    recovery = checkpoints._recovering(step)
    all_commits = from_every_process(_header_commit_ns(checkpoints, step, local=True))
    holders = None if recovery is None else recovery.holders
    attested: list[int | None] = [
        ts for rank, ts in enumerate(all_commits)
        if isinstance(ts, int) and (holders is None or rank in holders)
    ]
    if canonical is not None and canonical not in attested:
        attested.insert(0, canonical)
    return custom, (tuple(dict.fromkeys(attested)) or (canonical,))


def bind_adaptation_weighted(directory: str | Checkpoints, step: int | str | None = None, *,
                             weighted: bool, custom: Mapping[str, object] | None = None,
                             commit_ns: int | Sequence[int | None] | None = None) -> None:
    """Persist an explicit `(step, generation)` `ADAPTATION_WEIGHTED` provenance binding without erasing
    coexisting durable/local generations at the same numeric step (rows 18849, 19020)."""
    if not isinstance(directory, str):
        directory.bind_adaptation_weighted(step, weighted=weighted)
        return
    if not isinstance(step, int):
        raise TypeError(f"step must be an int when binding by directory path, got {step!r}")
    root = epath.Path(directory)
    if custom is None:
        header = step_header(root / str(step))
        if header is None:
            raise ValueError(f"checkpoint {step} in {directory} does not exist")
        custom = header.custom_metadata or {}
        commit_ns = header.commit_timestamp_nsecs
    commits: tuple[int | None, ...] = (
        (commit_ns,) if commit_ns is None or isinstance(commit_ns, int) else tuple(commit_ns))
    generations = tuple(dict.fromkeys(adaptation_generation_id(custom, ts) for ts in commits))
    path = root / ADAPTATION_PROVENANCE_FILE
    existing = _read_json_mapping(path)
    raw_steps = existing.get("steps") if isinstance(existing, Mapping) else None
    steps: dict[str, dict[str, bool]] = {}
    if isinstance(raw_steps, Mapping):
        for key, value in raw_steps.items():
            if not isinstance(value, Mapping):
                continue
            old_gen, old_w = value.get("generation"), value.get("weighted")
            if isinstance(old_gen, str) and isinstance(old_w, bool):
                steps[str(key)] = {old_gen: old_w}
            else:
                entries = {str(gk): gv for gk, gv in value.items() if isinstance(gv, bool)}
                if entries:
                    steps[str(key)] = entries
    by_gen = dict(steps.get(str(step), {}))
    for generation in generations:
        by_gen[generation] = bool(weighted)
    steps[str(step)] = by_gen
    write_atomically(path, json.dumps({"steps": steps}, indent=2, sort_keys=True))


def bound_adaptation_weighted(directory: str, step: int, generation: str) -> bool | None:
    """Return an explicitly bound `ADAPTATION_WEIGHTED` boolean for `(step, generation)` in `directory`."""
    path = epath.Path(directory) / ADAPTATION_PROVENANCE_FILE
    loaded = _read_json_mapping(path)
    steps = loaded.get("steps") if isinstance(loaded, Mapping) else None
    entry = steps.get(str(step)) if isinstance(steps, Mapping) else None
    if not isinstance(entry, Mapping):
        return None
    if isinstance(found := entry.get(generation), bool):
        return found
    if entry.get("generation") == generation and isinstance(legacy := entry.get("weighted"), bool):
        return legacy
    return None


@dataclasses.dataclass(frozen=True)
class StepProvenance:
    """Identity of the checkpoint step whose cursor `read_position` is loading."""

    run_directory: str
    step: int
    save: str | None
    commit_ns: int | None
    is_latest: bool
    attestation_ns: int | None = None


_PRESERVED_RUN_DIR: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "_PRESERVED_RUN_DIR", default=None)


@contextlib.contextmanager
def preserved_run_directory(run_directory: str) -> Iterator[None]:
    """Mark `run_directory` as already preserved during an enclosing `RunConfig.train` save so
    `RunConfig.save` skips repeating tier scans for that directory while still preserving any other
    directory written by a subclass override (row 18805)."""
    token = _PRESERVED_RUN_DIR.set(str(epath.Path(run_directory)))
    try:
        yield
    finally:
        _PRESERVED_RUN_DIR.reset(token)


def _read_local_json_with_mtime(path: epath.Path) -> tuple[Mapping[str, object], int] | None:
    """Open local `run.json` once, fstat its descriptor, and decode its JSON mapping from that exact fd."""
    raw = str(path)
    if "://" in raw:
        return None
    content: bytes | None = None
    mtime_ns: int | None = None
    with contextlib.suppress(OSError), open(raw, "rb") as handle:
        mtime_ns = os.fstat(handle.fileno()).st_mtime_ns
        content = handle.read()
    if content is None or mtime_ns is None:
        return None
    parsed: object = None
    with contextlib.suppress(UnicodeDecodeError, json.JSONDecodeError):
        parsed = json.loads(content)
    return (parsed, mtime_ns) if isinstance(parsed, Mapping) else None


def _latest_journal_run_ns(run_directory: str) -> int | None:
    """Newest `RunRecord` timestamp (ns) in local `tracking/records.jsonl`, read once (row 18805)."""
    if "://" in run_directory:
        return None
    journal = epath.Path(run_directory) / "tracking" / "records.jsonl"
    if not journal.exists():
        return None
    lines: list[str] = []
    with contextlib.suppress(OSError, UnicodeDecodeError):
        lines = journal.read_text().splitlines()
    latest: int | None = None
    for line in lines:
        entry: object = None
        with contextlib.suppress(json.JSONDecodeError):
            entry = json.loads(line)
        if isinstance(entry, Mapping) and entry.get("type") == "RunRecord":
            recorded_at = entry.get("time")
            if isinstance(recorded_at, (int, float)):
                stamp = int(recorded_at * 1_000_000_000)
                latest = stamp if latest is None or stamp > latest else latest
    return latest


def _read_local_attested_json(path: epath.Path, attestation_ns: int,
                              run_directory: str) -> Mapping[str, object] | None:
    """Open local `run.json` once, fstat that exact descriptor against `attestation_ns`, verify the journal,
    and decode the same descriptor's bytes so concurrent atomic replacement cannot split mtime and body."""
    found = _read_local_json_with_mtime(path)
    if found is None:
        return None
    parsed, mtime_ns = found
    if mtime_ns > attestation_ns or _journal_overwritten(run_directory, attestation_ns):
        return None
    return parsed


def _read_json_mapping(path: epath.Path) -> Mapping[str, object] | None:
    if not path.exists():
        return None
    raw: object = None
    with contextlib.suppress(OSError, UnicodeDecodeError, json.JSONDecodeError):
        raw = json.loads(path.read_text())
    return raw if isinstance(raw, Mapping) else None


def _journal_overwritten(run_directory: str, commit_ns: int) -> bool:
    """Whether a local `tracking/records.jsonl` records a `RunRecord` started after `commit_ns`."""
    latest = _latest_journal_run_ns(run_directory)
    return latest is not None and latest > commit_ns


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


def _latest_directory_provenances(
    run_directory: str, *, outgoing_raw: Mapping[str, object] | None = None,
) -> list[StepProvenance]:
    """Provenances for every eligible outgoing legacy resume generation across `run_directory` (its newest
    resumable durable step) and the outgoing `run.json`'s own rank-0 local tier (its newest resumable local
    step when at least as new as the durable step), ordered local-first, skipping modern saves whose headers
    already record `ramp_stated` (row 18805)."""
    root = epath.Path(run_directory)
    durable = _directory_step_header(root)
    raw_run = _read_json_mapping(root / "run.json") if outgoing_raw is None else outgoing_raw
    local_root = _recorded_local_dir(raw_run)
    local = _directory_step_header(epath.Path(local_root) / "process0") if local_root is not None else None
    selected: list[tuple[int, ocp.metadata.StepMetadata]] = []
    if local is not None and (durable is None or local[0] >= durable[0]):
        selected.append(local)
    if durable is not None:
        selected.append(durable)
    found: list[StepProvenance] = []
    for step, header in selected:
        custom = header.custom_metadata or {}
        if custom.get("ramp_stated") is True:
            continue
        raw_save = custom.get("save")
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


def preserve_legacy_ramp(run_directory: str, extra: Sequence[StepProvenance] = (), *,
                         incoming_ramped: bool = True) -> None:
    """Freeze all attested outgoing legacy generations across `run_directory`, its outgoing `run.json`'s
    rank-0 local tier, and any already-admitted generation in `extra` once before `run.json` is overwritten,
    so an interrupted relaxed resume, moved local tier, local-tier loss, or direct `RunConfig.save` keeps
    every attested generation's ramp and never attributes the new `run.json`'s ramp to an older cursor.
    Skips remote URIs without an existing sidecar (where mutable `run.json` is never attested), modern
    self-describing saves (checked per outgoing tier), unramped-to-unramped overwrites (where neither
    outgoing nor incoming `run.json` states a ramp), and repeated calls for the same directory, reading
    outgoing facts and each distinct legacy generation once (rows 18805, 19090)."""
    from dew.data.ramp import recorded_ramp_record

    if "://" in run_directory:
        return
    root = epath.Path(run_directory)
    same_dir = str(root)
    legacy_file = root / LEGACY_RAMP_FILE
    if "://" in same_dir or _PRESERVED_RUN_DIR.get() == same_dir or legacy_file.exists():
        return
    outgoing = _read_local_json_with_mtime(root / "run.json")
    if outgoing is None:
        return
    outgoing_raw, outgoing_mtime_ns = outgoing
    attested = recorded_ramp_record(outgoing_raw)
    scoped_extra = tuple(entry for entry in extra if str(epath.Path(entry.run_directory)) == same_dir)
    if attested is None and not incoming_ramped and not scoped_extra:
        return
    directory_candidates = _latest_directory_provenances(run_directory, outgoing_raw=outgoing_raw)
    # Deduplicate distinct legacy generations before attesting so an unattested `extra` cannot shadow a
    # valid durable entry (row 17939) and each generation is attested at most once (row 18805).
    distinct: dict[tuple[int, str | None, int | None], StepProvenance] = {}
    for candidate in (*directory_candidates, *scoped_extra):
        if not candidate.is_latest or candidate.attestation_ns is None:
            continue
        identity = (candidate.step, candidate.save,
                    None if candidate.save is not None else candidate.commit_ns)
        distinct.setdefault(identity, candidate)
    if not distinct:
        return
    journal_latest = None if attested is None else _latest_journal_run_ns(run_directory)
    steps: dict[str, list[dict[str, object]]] = {}
    if attested is not None:
        for candidate in distinct.values():
            assert candidate.attestation_ns is not None
            if outgoing_mtime_ns > candidate.attestation_ns or (
                    journal_latest is not None and journal_latest > candidate.attestation_ns):
                continue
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
