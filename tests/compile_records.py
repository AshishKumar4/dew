"""Compile-only gates' compile records, kept by what decides them (the gates once compiled every
unchanged launch and program again each train; a group of nine sm100 forward cells spent 59 of 186 s in
XLA's compile, certification's of each launch alone 48 s of it).

A compile record is what a compile-only client's compile of one lowered program yields that a gate reads, as
the compiler states it: its executable's thunks (each kernel's binary in its custom call's state, which
every reader decodes afresh each run, `assembled.carried_entries`), the PTX Mosaic printed as it compiled
them, and for a routed program its compiled module, which its route is read from (`kernel_compile._route`)
each run. Each is a function of exactly what `key` digests, so it is kept
in the shared test cache (tools/armada/records.py's store, beside compile_evidence's) by that digest:

- the lowered program's text (`jax.stages.Lowered.as_text`), which holds every kernel's Mosaic module (its
  launch bounds, register caps and shared bytes among them) and Triton call, its shardings and devices;
- the compile's options as XLA takes them (`compiling.targeted`), and the process's XLA flags and Mosaic GPU
  settings (`XLA_FLAGS`, `MOSAIC_GPU_*` but its dump settings, which name where it prints alone);
- the jax and jaxlib builds and the CUDA plugins', which hold XLA, its GPU compiler, Mosaic GPU's compiler
  and Triton's (`builds`);
- the ptxas Mosaic assembles with (its version, `compile_evidence.version`) and the arch it targets;
- the compile-only devices it compiles for (their kind, which names the target sm).

Nothing a reader makes of a compile is kept: each binary, its model (`Binary.with_model`, the launch's traced
registers) and its verdict are read afresh from the kept thunks each run, as compile_evidence's checks are,
so a change to a reader judges kept records again without compiling. A record that cannot be read, a store
that cannot be reached, or a run with no cache configured is a miss, compiled as before, never a failure.
"""

import base64
import contextlib
import functools
import hashlib
import importlib.metadata
import json
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path

import compile_evidence
import jax
import jaxlib

from dew.nn.kernels.templates import assembled, compiling

SCHEMA = 3
"""The form of a kept record's body: a change to it takes the next, so no reader reads another's."""
PREFIX = f"{compile_evidence.records.CACHE_PREFIX}/compile-records/"
"""Where the test cache keeps compile records, beside compile evidence's."""
DUMPS = "MOSAIC_GPU_DUMP_TO"
"""Where Mosaic GPU prints a module's PTX as it compiles it, which a gate reads (`kernel_compile._dumped`)."""
PTX_ENTRY = re.compile(r"\.entry\s+([A-Za-z_$][\w$]*)")
"""A PTX module's kernel function, `<kernel>_mosaic_gpu_kernel` (`assembled.KERNEL_FUNCTION`)."""
STORE: list[Callable] = []
"""A store in place of the test cache's, `[read, write]` (a witness's own); the test cache's where empty."""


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


def key(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None, devices: object,
        ptxas: Path | None, arch: str) -> str:
    """The test cache's key of the record of `lowered`'s compile under `options` for `devices` (their kinds),
    its kernels assembled by `ptxas` for `arch`: the digest of the schema, the builds (`builds`), the
    process's compile settings (`settings`), ptxas's version, the target, the options, whether its reader
    prints Mosaic GPU's PTX (`DUMPS`: a record whose compile printed it holds it, `printed_for`) and the
    program's text (the module's docstring)."""
    settings_key = compiling.option_key(lowered, options) or repr(None)
    stated = json.dumps([SCHEMA, builds(), settings(), compile_evidence.version(ptxas), arch, settings_key,
                         repr(devices), DUMPS in os.environ])
    return PREFIX + hashlib.sha256(stated.encode() + b"\0" + lowered.as_text().encode()).hexdigest()


def encoded(thunks: list[tuple[str, bytes]]) -> list[list[str]]:
    return [[name, base64.b64encode(proto).decode()] for name, proto in thunks]


def thunks_of(body: dict) -> list[tuple[str, bytes]]:
    return [(name, base64.b64decode(proto)) for name, proto in body["thunks"]]


def printed(directory: str | None) -> dict[str, tuple[int, int]]:
    """Each PTX file in `directory` as it stands (its modification time and size): what a compile prints
    there is what changed across it (`kept`)."""
    if directory is None or not Path(directory).is_dir():
        return {}
    return {path.name: ((status := path.stat()).st_mtime_ns, status.st_size)
            for path in Path(directory).glob("*.ptx")}


def kept(stated_key: str, made: Callable[[], dict], *, printing: bool = False) -> dict:
    """The record `stated_key` names (a JSON object, its `dumps` the PTX files the compile printed by name),
    read where it is kept, its PTX printed again where Mosaic GPU prints now (`DUMPS`), as the compile would
    have printed it; else `made`, its printing read off the dumps' directory, and kept where this run may
    write. A `printing` compile's record (a launch compiled alone, or a program, beside whose own dumps its
    compile writes the PTX its process printed before, `kernel_compile._held_printed`) is read and kept only
    where it holds its kernels' PTX where the process prints (`printed_for`): a program's that held none of a
    kernel its process compiled before served every later process none (train 1653)."""
    found = _read(stated_key)
    directory = os.environ.get(DUMPS)
    if (isinstance(found, dict) and found.get("schema") == SCHEMA and isinstance(found.get("dumps"), dict)
            and (not printing or printed_for(found, directory))):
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
    if not printing or printed_for(fresh, directory):
        _write(stated_key, fresh)
    return fresh


def printed_for(body: dict, directory: str | None) -> bool:
    """Whether the record `body` holds the PTX its reader needs: any where it prints none (`directory`, its
    `DUMPS`, None), else a module of each Mosaic GPU kernel its thunks run (`assembled.carried_entries`,
    each kernel by its name and launch). A compile in a process whose Mosaic GPU compiled a module before,
    outside the gate, prints none of it (Mosaic compiles a module once a process); kept, it served every
    later reader no PTX to judge (the kernels audit of 2026-12-05, row 15492)."""
    if directory is None:
        return True
    if "thunks" not in body:
        return False
    wanted = {assembled.launch_name(binary.kernel, binary.launch)
              for binary, _ in assembled.carried_entries(thunks_of(body)) if binary.kind == "mosaic_gpu"}
    return wanted <= usable_dumps(body["dumps"]).keys()


def usable_dumps[K](dumps: Mapping[K, str]) -> dict[str, K]:
    """Each PTX dump of `dumps` (by its key: a file, a record's name of it) its reader binds, by the name and
    launch its first entry names (`assembled.kernel_of`, any uniquification index kept): one dump a name, a
    name two dumps share bound to neither, no name telling their modules apart. The gate's binder reads
    these (`kernel_compile._read_printed`), and a kept record holds them for each kernel it runs
    (`printed_for`), so no record passes whose PTX the gate cannot bind (row 15662)."""
    found: dict[str, list[K]] = {}
    for key, text in dumps.items():
        if (entry := PTX_ENTRY.search(text)) is not None:
            found.setdefault(assembled.launch_name(*assembled.kernel_of(entry.group(1))), []).append(key)
    return {name: keys[0] for name, keys in found.items() if len(keys) == 1}


def _read(stated_key: str) -> object:
    """The body `stated_key` names where it is kept, None where it is not, or the store cannot be read (a
    miss: `kept` compiles)."""
    if STORE:
        return STORE[0](stated_key)
    found = None
    if (token := compile_evidence._token(writing=False)) is not None:
        with contextlib.suppress(OSError, ValueError, compile_evidence.records.Unread):
            found = compile_evidence.records.recorded(stated_key, token)
    return found


def _write(stated_key: str, body: dict) -> None:
    """`body` kept under `stated_key` where this run may write; a store that cannot be written keeps none."""
    if STORE:
        STORE[1](stated_key, body)
        return
    if (token := compile_evidence._token(writing=True)) is not None:
        compile_evidence.WRITES.put(stated_key, token, json.dumps(body).encode())
