"""Share executable thunks and, for routed tests, the compiled HLO module.
The installation, CUDA compiler, target, options and lowered program determine the cache key.
"""

import base64
import dataclasses
import functools
import hashlib
import importlib.metadata
import json
import logging
import os
from collections.abc import Callable
from pathlib import Path

import compile_evidence
import jax
import jaxlib

from dew._builds import rime_xla_digest
from dew.nn.kernels.templates import assembled, compiling

SCHEMA = 4
"""The form of a kept record's body: a change to it takes the next, so no reader reads another's."""
PREFIX = "compile-records/"
"""The namespace for executable records in the shared test cache."""

PLUGINS = ("jax-cuda12-plugin", "jax-cuda12-pjrt", "jax-cuda13-plugin", "jax-cuda13-pjrt")


@functools.cache
def builds() -> str:
    """The jax, jaxlib and CUDA plugin builds this process compiles with, each as its distribution states it
    (none where it is not installed), and the library of Rime's the plugins call (`rime_xla_digest`)."""
    installed = []
    for name in PLUGINS:
        try:
            installed.append([name, importlib.metadata.version(name)])
        except importlib.metadata.PackageNotFoundError:
            installed.append([name, None])
    return json.dumps([jax.__version__, jaxlib.__version__, installed, rime_xla_digest()])


def key(lowered: jax.stages.Lowered, options: jax.stages.CompilerOptions | None, devices: object,
        ptxas: Path | None, arch: str) -> str:
    """Hash the complete compiler inputs, including the pinned Rime library."""
    settings_key = compiling.option_key(lowered, options) or repr(None)
    stated = json.dumps([SCHEMA, builds(), os.environ.get("XLA_FLAGS"), compile_evidence.version(ptxas),
                         arch, settings_key, repr(devices)])
    return PREFIX + hashlib.sha256(stated.encode() + b"\0" + lowered.as_text().encode()).hexdigest()


@dataclasses.dataclass
class Compile:
    """A compiler result shared by the record writer, its readers and the live gate."""
    thunks: list[tuple[str, bytes]]
    module: bytes | None = None

    def record(self) -> dict:
        encoded = [[name, base64.b64encode(proto).decode()] for name, proto in self.thunks]
        body = {"schema": SCHEMA, "thunks": encoded}
        if self.module is not None:
            body["module"] = base64.b64encode(self.module).decode()
        return body


def _restored(body: object, routed: bool) -> Compile | None:
    """Restore the executable evidence only when complete for this query."""
    if not isinstance(body, dict) or body.get("schema") != SCHEMA:
        return None
    thunks, module = body.get("thunks"), body.get("module")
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
    return kept


def kept(stated_key: str, made: Callable[[], Compile], *, routed=False) -> Compile:
    """Read a complete compile record or publish the fresh compilation."""
    if (hit := _restored(compile_evidence.read(stated_key), routed)) is not None:
        return hit
    fresh = made()
    compile_evidence.write(stated_key, fresh.record)
    return fresh
