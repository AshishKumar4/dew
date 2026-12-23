"""Dew's stored kernel picks (`tuning.KernelOp.get_autotuning_cache`): each launch measured on GPUs of one
model, its derived config and the times of the configs that ran, in Dew's own JSON (`tuning.encoded`,
`tuning.decoded`), one store a GPU model, jaxlib and jax beside XLA's own (`dew._cache.kernel_picks_path`),
merged under a file lock or a bucket's conditional write (`_store`). What a launch's selection reads of them
(`_stored_picks`) and what the opt-in tuner writes (`tuning_run`), below both: a selection loads no tuner,
so no key of a launch's stored decisions holds the tuner's measuring code."""

from __future__ import annotations

import dataclasses
import json
import logging
import os
from collections.abc import Mapping
from typing import TYPE_CHECKING, NamedTuple

import filelock
import tokamax

from dew import _cache, _records
from dew._files import is_uri, write_atomically
from dew._records import JSON
from dew.nn.kernels import tuning
from dew.nn.kernels.tuning import (
    KernelOp,
    Timings,
    Unreadable,
    _field,
    _identity,
    _launch_key,
    _LaunchKey,
    _pairs,
    _Picks,
    decoded,
    encoded,
)

if TYPE_CHECKING:
    from dew.nn.kernels import tuning_evidence

_log = logging.getLogger(__name__)


def _launch_json(ba: tokamax.BoundArguments) -> dict[str, JSON]:
    """A launch as JSON: its op as its picks name it (`_identity`) and its arguments, a hook among them
    by what it computes (`KernelOp.identified`)."""
    op = ba.op
    hooks = op.HOOKS if isinstance(op, KernelOp) else ()
    return {"op": encoded(_identity(op)),
            "arguments": {name: encoded(op.identified(name, value) if isinstance(op, KernelOp)
                                        and name in hooks else value)
                          for name, value in ba.arguments.items()}}


def _launch(entry: object) -> tokamax.BoundArguments:
    """The launch `_launch_json` wrote; `Unreadable` where this checkout cannot rebuild it: its op's
    class or fields, or arguments that are not exactly its kernel's parameters."""
    if not isinstance(entry, dict) or not isinstance(entry.get("arguments"), dict):
        raise Unreadable(f"a stored launch is no mapping of an op and its arguments: {entry!r}")
    arguments = entry["arguments"]
    op = decoded(entry.get("op"))
    if not isinstance(op, tokamax.Op):
        raise Unreadable(f"a stored launch's op is no tokamax Op: {op!r}")
    ba = tokamax.BoundArguments(op, {name: decoded(value) for name, value in arguments.items()})
    if set(arguments) != set(ba.signature.parameters) - {"config"}:
        raise Unreadable(f"{type(op).__name__}'s stored arguments are not this checkout's: "
                         f"{sorted(arguments)}")
    return ba


def _timing_json(timing: tokamax.BenchmarkData) -> dict[str, JSON]:
    """Every field of one config's times as JSON, which `_timing` reads back."""
    return {"compile_time_ms": timing.compile_time_ms, "lower_time_ms": timing.lower_time_ms,
            "evaluation_times_ms": list(timing.evaluation_times_ms),
            "metadata": encoded(dict(timing.metadata)), "peak_memory_mb": timing.peak_memory_mb}


def _timing(fields: dict[str, JSON]) -> tokamax.BenchmarkData:
    """The times `_timing_json` wrote; `Unreadable` where a field is not its type."""
    metadata = decoded(fields["metadata"])
    if not isinstance(metadata, dict):
        raise Unreadable(f"a stored timing's metadata is no mapping: {metadata!r}")
    peak = fields["peak_memory_mb"]
    return tokamax.BenchmarkData(
        compile_time_ms=_field(_records.number, fields["compile_time_ms"], "compile_time_ms"),
        lower_time_ms=_field(_records.number, fields["lower_time_ms"], "lower_time_ms"),
        evaluation_times_ms=_field(_records.numbers, fields["evaluation_times_ms"], "evaluation_times_ms"),
        metadata=metadata,
        peak_memory_mb=None if peak is None else _field(_records.number, peak, "peak_memory_mb"))


_TIMING_FIELDS = frozenset(_timing_json(tokamax.BenchmarkData(
    compile_time_ms=0.0, lower_time_ms=0.0, evaluation_times_ms=(), metadata={}, peak_memory_mb=None)))
"""The fields of `tokamax.BenchmarkData` a launch's stored timings keep (`_timing_json`, `_timing`): every
field of the dependency's dataclass."""


if {field.name for field in dataclasses.fields(tokamax.BenchmarkData)} != _TIMING_FIELDS:
    raise ImportError(f"tokamax.BenchmarkData's fields are {dataclasses.fields(tokamax.BenchmarkData)}, and "
                      f"the stored timings keep {sorted(_TIMING_FIELDS)}")


def _timings_json(timings: Timings) -> list[JSON]:
    """The configs that ran and every field of their times, as JSON (`_timing_json`), which `_timings`
    reads back."""
    return [[encoded(config), _timing_json(timing)] for config, timing in timings._ran()]


def _timings(entries: JSON) -> Timings:
    """The timings `_timings_json` wrote (`_timing`); `Unreadable` where they are not."""
    measured = Timings()
    for config, fields in _pairs(entries):
        if not isinstance(fields, dict) or set(fields) != _TIMING_FIELDS:
            raise Unreadable(f"a stored timing is not this checkout's: {fields!r}")
        measured[config] = _timing(fields)
    return measured


def dumps_picks(device_kind: str, picks) -> str:
    """`picks`, `(launch, Timings)` pairs measured on GPUs of `device_kind`, as the JSON Dew stores
    them (`_read`): each launch with its derived config (`tuning_run.gaps`) and the configs that ran, in its
    jax's own file (`cache.kernel_picks_path`)."""
    return _picks_json(device_kind, [_entry(_described(ba), timings) for ba, timings in picks])


def _picks_json(device_kind: str, entries: list[dict[str, JSON]]) -> str:
    """A store's JSON of GPUs of `device_kind`, its `entries` each a launch's (`_entry`)."""
    return json.dumps({"device_kind": device_kind, "data": entries})


def _entry(description: dict[str, JSON], timings: Timings) -> dict[str, JSON]:
    """One described launch with all its successful measurements."""
    return {**description, "timings": _timings_json(timings)}


def _described(ba: tokamax.BoundArguments, admission: tuning_evidence.Admission | None = None
               ) -> dict[str, JSON]:
    """A launch as its stored entry states it, its timings aside: the launch and its derived config, its
    `admission`'s where its candidates were admitted (`Observed.admission`), else read at the placement its
    caller holds (`_placed_in`)."""
    if admission is not None:
        return {**_launch_json(ba), "derived": encoded(admission.derived)}
    config = ba.heuristics_config
    knobs = ba.op.tuning_config(config) if isinstance(ba.op, KernelOp) else config
    return {**_launch_json(ba), "derived": encoded(knobs)}


type _Fresh = Mapping[_LaunchKey, tuple[dict[str, JSON], Timings]]


class _Pick(NamedTuple):
    """Preserve a launch's exact JSON when another launch is remeasured, including its original hooks."""
    launch: tokamax.BoundArguments
    entry: dict[str, JSON]
    timings: Timings


type _Store = dict[_LaunchKey, _Pick]


def _stored_key(ba: tokamax.BoundArguments) -> _LaunchKey:
    """Only a saved launch can carry another checkout's operand types or unhashable fields."""
    try:
        key = _launch_key(ba)
        hash(key)
        return key
    except (AttributeError, IndexError, TypeError, ValueError) as error:
        raise Unreadable(f"{type(ba.op).__name__}'s stored arguments key as no launch of this checkout's: "
                         f"{error}") from error


def _read(path: str) -> tuple[_Store, list]:
    """A failed lookup measures anew. A writer must read its predecessor or fail."""
    try:
        return _partitioned(path, tuning._contents(path))
    except OSError as unread:
        _log.warning("the kernel picks at %s cannot be read, so they are measured anew: %s",
                     path, str(unread))
        return {}, []


def _partitioned(path: str, held: bytes | None, *, merging: bool = False) -> tuple[_Store, list]:
    """Read each launch independently. Keep a foreign entry intact for the checkout that wrote it. A writer
    merging into the store (`merging`, `_store`) reads it strictly (`_stored`)."""
    ours: _Store = {}
    foreign = []
    for entry in _stored(path, held, merging=merging):
        try:
            launch = _launch(entry)
            timings = _timings(entry.get("timings"))
            ours[_stored_key(launch)] = _Pick(launch, entry, timings)
        except Unreadable:
            foreign.append(entry)
    return ours, foreign


class Unmerged(RuntimeError):
    """A store a writer cannot read (`_store`): its bytes kept as they are, the measurements not stored."""


def _stored(path: str, held: bytes | None, *, merging: bool = False) -> list:
    """The entries of the store at `path` holding `held` (`tuning._contents`), as JSON; none where it is
    missing. Where it is no store: none to a lookup, its picks measured anew; to a writer merging into it
    (`merging`), `Unmerged`, raised before anything is published, so no store's measurements are replaced
    by a run's alone."""
    if held is None:
        return []
    try:
        entries = json.loads(held)["data"]
        if not isinstance(entries, list):
            raise TypeError(f"its entries are no list: {type(entries).__name__}")
        return entries
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        if merging:
            raise Unmerged(f"the kernel picks at {path} are no store this checkout reads ({error}): they are "
                           "kept, and this run's measurements are not stored") from error
        _log.warning("the kernel picks at %s are not a store, so they are measured anew: %s",
                     path, str(error))
        return []


def _stored_picks(kind: str) -> dict[tuple[tokamax.Op, str], _Picks]:
    """The picks stored for GPUs of `kind` that this checkout reads (`_read`), by op,
    none where the process keeps no picks (`dew._cache.keeps_picks`)."""
    if not _cache.keeps_picks():
        return {}
    stored, _ = _read(_cache.kernel_picks_path(kind))
    picks: dict[tuple[tokamax.Op, str], _Picks] = {}
    for (op, key), pick in stored.items():
        if isinstance(op, KernelOp) and pick.timings:
            picks.setdefault((_identity(op), kind), _Picks())[key] = pick.timings
    return picks


def _store(device_kind: str, fresh: _Fresh) -> None:
    """Merge into the latest version under a file lock or the bucket's conditional write. If another
    writer wins a bucket race, recompute the merge against the new version."""
    path = _cache.kernel_picks_path(device_kind)

    def merged(held: bytes | None) -> str:
        stored, foreign = _partitioned(path, held, merging=True)
        entries = []
        for key, (description, timings) in fresh.items():
            # A failed rerun never erases a timing. Narrow searches keep other configs' measurements.
            previous = stored.pop(key, None)
            ran = timings.prune_errors()
            if previous is not None:
                ran = Timings({**previous.timings, **ran})
            entries.append(_entry(description, ran))
        return _picks_json(device_kind, [*(pick.entry for pick in stored.values()), *entries, *foreign])

    if is_uri(path):
        while True:
            held = tuning._versioned(path)
            contents, version = (None, None) if held is None else held
            if tuning._published(path, merged(contents).encode(), version):
                return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with filelock.FileLock(path + '.lock'):
        write_atomically(path, merged(tuning._contents(path)))
