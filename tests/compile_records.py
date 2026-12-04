"""Compile-only gates' compile records, kept by what decides them (owner, 2026-12-04: the gates compiled every
unchanged launch and program again each train; a group of nine sm100 forward cells spent 59 of 186 s in
XLA's compile, certification's of each launch alone 48 s of it).

A compile record is what a compile-only client's compile of one lowered program yields that a gate reads: its
Mosaic GPU and Triton kernels' binaries as the executable states them, the PTX Mosaic printed as it compiled
them, and for a program its thunks and route. Each is a function of exactly what `key` digests, so it is kept
in the shared test cache (tools/armada/records.py's store, beside compile_evidence's) by that digest:

- the lowered program's text (`jax.stages.Lowered.as_text`), which holds every kernel's Mosaic module (its
  launch bounds, register caps and shared bytes among them) and Triton call, its shardings and devices;
- the compile's options as XLA takes them (`report.targeted`), and the process's XLA flags and Mosaic GPU
  settings (`XLA_FLAGS`, `MOSAIC_GPU_*` but its dump settings, which name where it prints alone);
- the jax and jaxlib builds and the CUDA plugins', which hold XLA, its GPU compiler, Mosaic GPU's compiler
  and Triton's (`builds`);
- the ptxas Mosaic assembles with (its version, `compile_evidence.version`) and the arch it targets;
- the compile-only devices it compiles for (their kind, which names the target sm).

Nothing a certification reads past the compile is kept: a binary's model (`Binary.with_model`, the launch's
traced registers) and its verdict are read afresh from the kept binary each run, as compile_evidence's checks
are. A record that cannot be read, a store that cannot be reached, or a run with no cache configured is a
miss, compiled as before, never a failure.
"""

import contextlib
import dataclasses
import functools
import hashlib
import importlib.metadata
import json
import os
from collections.abc import Callable
from pathlib import Path

import compile_evidence
import jax
import jaxlib

from dew.nn.kernels.templates import assembled

SCHEMA = 1
"""The form of a kept record's body: a change to it takes the next, so no reader reads another's."""
PREFIX = f"{compile_evidence.records.CACHE_PREFIX}/compile-records/"
"""Where the test cache keeps compile records, beside compile evidence's."""
DUMPS = "MOSAIC_GPU_DUMP_TO"
"""Where Mosaic GPU prints a module's PTX as it compiles it, which a gate reads (`kernel_compile._dumped`)."""
STORE: list[Callable] = []
"""A store in place of the test cache's, `[read, write]` (a witness's own); the test cache's where empty."""
_TUPLES = frozenset(field.name for field in dataclasses.fields(assembled.Binary)
                    if "tuple" in str(field.type))
"""A binary's fields a kept body holds as lists: its record's tuples."""


PLUGINS = ("jax-cuda12-plugin", "jax-cuda12-pjrt", "jax-cuda13-plugin", "jax-cuda13-pjrt")
"""The CUDA plugins' distributions, whose builds hold XLA's GPU compiler and Mosaic GPU's."""


@functools.cache
def builds() -> str:
    """The jax, jaxlib and CUDA plugin builds this process compiles with, each as its distribution states it
    (none where it is not installed)."""
    installed = []
    for name in PLUGINS:
        try:
            installed.append([name, importlib.metadata.version(name)])
        except importlib.metadata.PackageNotFoundError:
            installed.append([name, None])
    return json.dumps([jax.__version__, jaxlib.__version__, installed])


@functools.cache
def settings() -> str:
    """The process's settings a compile reads beside its program: its XLA flags, and Mosaic GPU's environment
    but the dumps' (where it prints, not what it compiles)."""
    mosaic = sorted((name, value) for name, value in os.environ.items()
                    if name.startswith("MOSAIC_GPU_") and not name.startswith("MOSAIC_GPU_DUMP"))
    return json.dumps([os.environ.get("XLA_FLAGS", ""), mosaic])


def key(lowered: jax.stages.Lowered, options: object, devices: object, ptxas: Path | None,
        arch: str) -> str:
    """The test cache's key of the record of `lowered`'s compile under `options` for `devices` (their kinds),
    its kernels assembled by `ptxas` for `arch`: the digest of the schema, the builds (`builds`), the
    process's compile settings (`settings`), ptxas's version, the target, the options and the program's text
    (the module's docstring)."""
    stated = json.dumps([SCHEMA, builds(), settings(), compile_evidence.version(ptxas), arch, repr(options),
                         repr(devices)])
    return PREFIX + hashlib.sha256(stated.encode() + b"\0" + lowered.as_text().encode()).hexdigest()


def binary_of(found: dict) -> assembled.Binary:
    """A binary as a kept body (`body`) holds it."""
    fields = {name: tuple(value) if name in _TUPLES and isinstance(value, list) else value
              for name, value in found.items()}
    fields["notes"] = tuple(assembled.AssemblerNote(**note) for note in found.get("notes", ()))
    return assembled.Binary(**fields)


def printed(directory: str | None) -> dict[str, tuple[int, int]]:
    """Each PTX file in `directory` as it stands (its modification time and size): what a compile prints
    there is what changed across it (`kept`)."""
    if directory is None or not Path(directory).is_dir():
        return {}
    return {path.name: ((status := path.stat()).st_mtime_ns, status.st_size)
            for path in Path(directory).glob("*.ptx")}


def kept(stated_key: str, made: Callable[[], dict]) -> dict:
    """The record `stated_key` names (a JSON object, its `dumps` the PTX files the compile printed by name),
    read where it is kept, its PTX printed again where Mosaic GPU prints now (`DUMPS`), as the compile would
    have printed it; else `made`, its printing read off the dumps' directory, and kept where this run may
    write."""
    found = _read(stated_key)
    directory = os.environ.get(DUMPS)
    if isinstance(found, dict) and found.get("schema") == SCHEMA and isinstance(found.get("dumps"), dict):
        if directory is not None:
            for name, text in found["dumps"].items():
                Path(directory, name).write_text(text)
        return found
    before = printed(directory)
    fresh = made()
    after = printed(directory)
    fresh["dumps"] = {name: Path(directory, name).read_text() for name, stamp in after.items()
                      if before.get(name) != stamp}
    fresh["schema"] = SCHEMA
    _write(stated_key, fresh)
    return fresh


def _read(stated_key: str) -> object:
    if STORE:
        return STORE[0](stated_key)
    unreachable = (OSError, ValueError, compile_evidence.records.Unread)
    if (token := compile_evidence._token(writing=False)) is None:
        return None
    try:
        return compile_evidence.records.recorded(stated_key, token)
    except unreachable:
        return None


def _write(stated_key: str, body: dict) -> None:
    if STORE:
        STORE[1](stated_key, body)
        return
    if (token := compile_evidence._token(writing=True)) is not None:
        with contextlib.suppress(OSError, ValueError, compile_evidence.records.Unread):
            compile_evidence.records.written(stated_key, token, json.dumps(body).encode())
