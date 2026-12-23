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
import dataclasses
import functools
import hashlib
import importlib.metadata
import json
import logging
import os
import re
from collections.abc import Callable, Mapping
from pathlib import Path

import compile_evidence
import jax
import jaxlib

from dew._builds import rime_compiler_identity
from dew.nn.kernels.templates import assembled, compiling, kernel_names

SCHEMA = 3
"""The form of a kept record's body: a change to it takes the next, so no reader reads another's."""
PREFIX = "compile-records/"
"""Where the test cache keeps compile records, beside compile evidence's (`compile_evidence.PREFIX`)."""
DUMPS = "MOSAIC_GPU_DUMP_TO"
"""Where Mosaic GPU prints a module's PTX as it compiles it, which a gate reads (`kernel_compile._dumped`)."""
PTX_ENTRY = re.compile(r"\.entry\s+([A-Za-z_$][\w$]*)")
"""A PTX module's kernel function, `<kernel>_mosaic_gpu_kernel` (`kernel_names.KERNEL_FUNCTION`)."""
STORE: list[Callable] = []
"""A store in place of the test cache's, `[read, write]` (a witness's own); the test cache's where empty."""


PLUGINS = ("jax-cuda12-plugin", "jax-cuda12-pjrt", "jax-cuda13-plugin", "jax-cuda13-pjrt")
"""The CUDA plugins' distributions, whose builds hold XLA's GPU compiler and Mosaic GPU's."""


@functools.cache
def builds() -> str:
    """The jax, jaxlib, CUDA plugin, and Rime compiler builds (`dew._builds.rime_compiler_identity`) this
    process compiles with, each as its distribution states it (none where it is not installed)."""
    installed = []
    for name in PLUGINS:
        try:
            installed.append([name, importlib.metadata.version(name)])
        except importlib.metadata.PackageNotFoundError:
            installed.append([name, None])
    rime_ver, rime_digest = rime_compiler_identity()
    return json.dumps([jax.__version__, jaxlib.__version__, installed, rime_ver, rime_digest])


def settings() -> str:
    """The process's settings a compile reads beside its program: its XLA flags, and Mosaic GPU's environment
    but the dumps' (where it prints, not what it compiles)."""
    mosaic = sorted((name, value) for name, value in os.environ.items()
                    if name.startswith(("MOSAIC_GPU_", "JAX_MOSAIC_GPU_"))
                    and not name.startswith("MOSAIC_GPU_DUMP"))
    return json.dumps([os.environ.get("XLA_FLAGS", ""), mosaic])


def key(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None, devices: object,
        ptxas: Path | None, arch: str) -> str:
    """The test cache's key of the record of `lowered`'s compile under `options` for `devices` (their kinds),
    its kernels assembled by `ptxas` for `arch`: the digest of the schema, the builds (`builds`), the
    process's compile settings (`settings`), ptxas's version, the target, the options, whether its reader
    prints Mosaic GPU's PTX (`DUMPS`, `Compile.covered`) and the
    program's text (the module's docstring)."""
    settings_key = compiling.option_key(lowered, options) or repr(None)
    stated = json.dumps([SCHEMA, builds(), settings(), compile_evidence.version(ptxas), arch, settings_key,
                         repr(devices), DUMPS in os.environ])
    return PREFIX + hashlib.sha256(stated.encode() + b"\0" + lowered.as_text().encode()).hexdigest()


def printed(directory: str | None) -> dict[Path, tuple[int, int]]:
    """Snapshot PTX files before or after compilation. Mosaic can reuse a file name."""
    if directory is None:
        return {}
    return {path: ((status := path.stat()).st_mtime_ns, status.st_size)
            for path in Path(directory).glob("*.ptx")}


@dataclasses.dataclass
class Compile:
    """A compiler result shared by the record writer, its readers and the live gate."""
    thunks: list[tuple[str, bytes]]
    module: bytes | None = None

    @functools.cached_property
    def entries(self) -> list[tuple[assembled.Binary, bytes]]:
        return assembled.carried_entries(self.thunks)

    def covered(self, dumps: Mapping[str, str]) -> bool:
        """A dump may supply exactly one module. Two dumps of one name supply neither."""
        wanted = {binary.traced for binary, _ in self.entries if binary.kind == "mosaic_gpu"}
        return wanted <= usable_dumps(dumps).keys()

    def record(self, dumps: dict[str, str], program: bool) -> dict:
        body = {"schema": SCHEMA, "dumps": dumps,
                "thunks": [[name, base64.b64encode(proto).decode()] for name, proto in self.thunks]}
        if program:
            body["program"] = True
        if self.module is not None:
            body["module"] = base64.b64encode(self.module).decode()
        return body


def _restored(body: object, directory: str | None, routed: bool) -> Compile | None:
    """Restore only a complete record, before writing any of its dumps."""
    if not isinstance(body, dict) or body.get("schema") != SCHEMA:
        return None
    dumps, thunks, module = body.get("dumps"), body.get("thunks"), body.get("module")
    if not isinstance(dumps, dict) or not all(
            isinstance(name, str) and Path(name).name == name and name.endswith(".ptx")
            and isinstance(text, str) for name, text in dumps.items()):
        return None
    if not isinstance(thunks, list) or not all(
            isinstance(item, list) and len(item) == 2 and all(isinstance(part, str) for part in item)
            for item in thunks):
        return None
    if routed and not (isinstance(module, str) and module):
        return None
    try:
        kept = Compile([(name, base64.b64decode(proto, validate=True)) for name, proto in thunks],
                       base64.b64decode(module, validate=True) if routed else None)
    except ValueError as error:
        logging.getLogger(__name__).warning("unreadable compiler record: %s", str(error))
        return None
    if any(not assembled.proto_fields(proto) for _, proto in kept.thunks):
        return None
    if directory is not None:
        if not kept.covered(dumps):
            return None
        for name, text in dumps.items():
            Path(directory, name).write_text(text)
    return kept


def kept(stated_key: str, made: Callable[[], Compile], *, program=False, routed=False) -> Compile:
    """Every reader gets the same thunks, route module and unambiguous PTX as a fresh compile."""
    directory = os.environ.get(DUMPS)
    body = (STORE[0] if STORE else compile_evidence.read)(stated_key)
    if (hit := _restored(body, directory, routed)) is not None:
        return hit
    before = printed(directory)
    fresh = made()
    dumps = {path.name: path.read_text() for path, stamp in printed(directory).items()
             if before.get(path) != stamp}
    if directory is None or fresh.covered(dumps):
        if STORE:
            STORE[1](stated_key, fresh.record(dumps, program))
        else:
            compile_evidence.write(stated_key, lambda: fresh.record(dumps, program))
    return fresh


def usable_dumps[K](dumps: Mapping[K, str]) -> dict[str, K]:
    """Each PTX dump of `dumps` (by its key: a file, a record's name of it) its reader binds, by the name and
    launch its first entry names (`kernel_names.kernel_of`, any uniquification index kept): one dump a name, a
    name two dumps share bound to neither, no name telling their modules apart. The gate's binder reads
    these (`kernel_compile._read_printed`), and a kept record holds them for each kernel it runs
    (`Compile.covered`), so no record passes whose PTX the gate cannot bind (row 15662)."""
    found: dict[str, list[K]] = {}
    for key, text in dumps.items():
        if (entry := PTX_ENTRY.search(text)) is not None:
            named = kernel_names.launch_name(*kernel_names.kernel_of(entry.group(1)))
            found.setdefault(named, []).append(key)
    return {name: keys[0] for name, keys in found.items() if len(keys) == 1}
