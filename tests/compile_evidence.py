"""Compile-only gates' assembler evidence, kept by what decides it (the compile gates' cells
assembled the same programs train after train, 3.7 hours of attention's alone).

A Mosaic GPU kernel's evidence is what JAX's CUDA build's ptxas says of its PTX and makes of it, and what
nvdisasm lists of that: ptxas's report as Mosaic GPU reads it (`jax.extend.mosaic_gpu.assembly_report`:
its entry's registers, its spilled bytes, its notes of a loss), the cubin, or its refusal, and the listing.
Each is a function of the PTX text, the target, ptxas's mode and the two tools' versions alone, so it is kept
in the shared test cache (tools/armada/records.py's store, under `PREFIX`) by the digest of exactly those
(`key`), as the tools stated it: every check reads it afresh each run (the gate's reading of a report's
notes, a binary's SASS rules), so a change to a check judges kept evidence again without assembling, and
only what ptxas or nvdisasm would say anew is made. A red is kept as faithfully as a green: a refusal is
evidence too. A run with no cache configured, or one that cannot reach it, assembles.
"""

import base64
import contextlib
import functools
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from tool_support import load

from dew._files import written_once

records = load("records", "tools/armada")

SCHEMA = 2
"""The form of a kept evidence's body: a change to it takes the next, so no reader reads another's."""
PREFIX = f"{records.CACHE_PREFIX}/compile-evidence/"
"""Where the test cache keeps compile evidence, beside rows' records."""
BASE64 = re.compile(r"[A-Za-z0-9+/]*={0,2}")
"""A kept cubin's form, strict base64 (its length a multiple of four besides), which decodes without fail."""
WRITE_TOKEN, READ_TOKEN = "DEW_XLA_CACHE_TOKEN", "DEW_XLA_CACHE_READ_TOKEN"
"""The test cache's tokens: a run that may write keeps what it makes; one that may only read reads."""


# Only compile artifacts use this spool. Result epochs, verdicts, and required evidence keep their own
# publication rules. Within a task an immutable key can be sealed by any compiler thread or child.
class Publications:
    def __init__(self):
        self.queued = 0
        self.skipped = 0
        self.lock = threading.Lock()

    def put(self, key: str, token: str, body: bytes) -> None:
        try:
            artifacts = os.environ.get("ARMADA_ARTIFACTS")
            owned_store = os.environ.get("DEW_COMPILE_OUTBOX_STORE")
            if artifacts and owned_store and owned_store == os.environ.get("DEW_XLA_CACHE_URL"):
                target = Path(artifacts, "compile-cache-outbox", key)
                target.parent.mkdir(parents=True, exist_ok=True)
                written_once(target, body)
            else:
                # A non-fleet tool has no agent/outbox. One bounded request, never a cross-kernel circuit.
                ok = records.written(key, token, body, tries=1, until=time.monotonic() + 1)
                if not ok:
                    raise OSError("optional store unavailable")
        except (OSError, ValueError, records.Unread) as error:
            with self.lock:
                self.skipped += 1
            print(f"optional compile evidence not queued: {error}", file=sys.stderr)
        else:
            with self.lock:
                self.queued += 1


WRITES = Publications()


class Evidence(NamedTuple):
    """What ptxas said of a kernel's PTX (`assembly_report`'s: the registers its entry runs at and the bytes
    it spilled, each None where ptxas states none of one entry, and its notes of a loss as (code, message)),
    the cubin it made, or why it made none (`refusal`, its error), and nvdisasm's listing of the cubin (None
    where it made none, or no disassembler is installed)."""

    registers: int | None
    spilled: int | None
    notes: tuple[tuple[str, str], ...]
    refusal: str | None
    cubin: bytes | None
    listing: str | None


@functools.cache
def version(tool: Path | None) -> str:
    """`tool`'s own word on its version (`--version`), or `none` where there is no tool: part of every key, so
    a toolkit moved under a lock keys every kernel afresh."""
    if tool is None:
        return "none"
    return subprocess.run([str(tool), "--version"], capture_output=True, text=True, check=True).stdout.strip()


def key(ptx: str, arch: str, relocatable: bool, ptxas: Path, disassembler: Path | None,
        flags: tuple[str, ...] = ()) -> str:
    """The test cache's key of the evidence of `ptx` assembled for `arch` by `ptxas` (relocatably or whole)
    under the assembler's added `flags` (`kernel_compile.assembly_flags`), listed by `disassembler`: the
    digest of the schema, both tools' versions, the target, the mode, the flags and the PTX."""
    stated = json.dumps([SCHEMA, version(ptxas), version(disassembler), arch, relocatable, list(flags)])
    return PREFIX + hashlib.sha256(stated.encode() + b"\0" + ptx.encode()).hexdigest()


def _token(writing: bool) -> str | None:
    """The test cache's token this run holds to write (`writing`) or to read, None where it holds none."""
    if "DEW_XLA_CACHE_URL" not in os.environ:
        return None
    return os.environ.get(WRITE_TOKEN) or (None if writing else os.environ.get(READ_TOKEN))


def read(key: str) -> object:
    """Optional raw compiler or assembler record. A cache outage cannot decide a verdict."""
    if (token := _token(writing=False)) is not None:
        with contextlib.suppress(OSError, ValueError, records.Unread):
            return records.recorded(key, token)
    return None


def write(key: str, body: Callable[[], dict]) -> None:
    """Serialize only when this run may publish evidence."""
    if (token := _token(writing=True)) is not None:
        WRITES.put(key, token, json.dumps(body()).encode())


def _count(value: object) -> bool:
    """Whether `value` is a kept count: null or a non-negative integer (a boolean none)."""
    return value is None or (type(value) is int and value >= 0)


def _read(found: object) -> Evidence | None:
    """A kept body read, None (a miss, made again) where it is not this schema's whole form: an object of
    this schema, ptxas's registers and spilled bytes each null or a count, its notes a list of [code,
    message] strings, and either a refusal (a string, no cubin, no listing) or its cubin as strict base64 and
    nvdisasm's listing null or a string (14494: a body missing its cubin read as a kept refusal, and one whose
    cubin did not decode failed the gate)."""
    if not (isinstance(found, dict) and found.get("schema") == SCHEMA
            and {"registers", "spilled", "notes", "refusal", "cubin", "listing"} <= found.keys()):
        return None
    registers, spilled, notes = found["registers"], found["spilled"], found["notes"]
    refusal, cubin, listing = found["refusal"], found["cubin"], found["listing"]
    if not (_count(registers) and _count(spilled) and isinstance(notes, list)
            and all(isinstance(note, list) and len(note) == 2 and all(isinstance(part, str) for part in note)
                    for note in notes)):
        return None
    stated = tuple(tuple(note) for note in notes)
    if refusal is not None:
        refused = isinstance(refusal, str) and cubin is None and listing is None
        return Evidence(registers, spilled, stated, refusal, None, None) if refused else None
    if listing is not None and not isinstance(listing, str):
        return None
    if not (isinstance(cubin, str) and len(cubin) % 4 == 0 and BASE64.fullmatch(cubin)):
        return None
    return Evidence(registers, spilled, stated, None, base64.b64decode(cubin, validate=True), listing)


def evidence(stated_key: str, made: Callable[[], Evidence]) -> Evidence:
    """A cached assembler run, or its fresh output including any refusal."""
    if (kept := _read(read(stated_key))) is not None:
        return kept
    fresh = made()
    def body():
        cubin = None if fresh.cubin is None else base64.b64encode(fresh.cubin).decode()
        return {"schema": SCHEMA, "registers": fresh.registers, "spilled": fresh.spilled,
                "notes": [list(note) for note in fresh.notes], "refusal": fresh.refusal, "cubin": cubin,
                "listing": fresh.listing}

    write(stated_key, body)
    return fresh
