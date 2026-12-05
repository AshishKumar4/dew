"""Compile-only gates' assembler evidence, kept by what decides it (Main, 2026-11-30: the compile gates' cells
assembled the same programs train after train, 3.7 hours of Attention's alone).

A Mosaic GPU kernel's evidence is what JAX's CUDA build's ptxas says of its PTX and makes of it, and what
nvdisasm lists of that: ptxas's report, the cubin and the listing. Each is a function of the PTX text, the
target, ptxas's mode and the two tools' versions alone, so it is kept in the shared test cache
(tools/armada/records.py's store, under `PREFIX`) by the digest of exactly those (`key`), as raw tool output:
every check reads it afresh each run (the gate's reading of a report, a binary's SASS rules), so a change to a
check judges kept evidence again without assembling, and only what ptxas or nvdisasm would say anew is made. A
red is kept as faithfully as a green: a report of a refusal is evidence too. A run with no cache configured,
or one that cannot reach it, assembles.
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
import tempfile
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

from tool_support import load

records = load("records", "tools/armada")

SCHEMA = 1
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
                with tempfile.NamedTemporaryFile(dir=target.parent, prefix=".new-", delete=False) as tmp:
                    staged = Path(tmp.name)
                    try:
                        tmp.write(body)
                        tmp.flush()
                        os.fsync(tmp.fileno())
                        # The identical content key may already have a sealed publication.
                        with contextlib.suppress(FileExistsError):
                            os.link(staged, target)
                    finally:
                        staged.unlink(missing_ok=True)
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
    """What ptxas said of a kernel's PTX (`text`), the cubin it made (None where it took none) and nvdisasm's
    listing of it (None where it made none, or no disassembler is installed)."""

    text: str
    cubin: bytes | None
    listing: str | None


@functools.cache
def version(tool: Path | None) -> str:
    """`tool`'s own word on its version (`--version`), or `none` where there is no tool: part of every key, so
    a toolkit moved under a lock keys every kernel afresh."""
    if tool is None:
        return "none"
    return subprocess.run([str(tool), "--version"], capture_output=True, text=True, check=True).stdout.strip()


def key(ptx: str, arch: str, relocatable: bool, ptxas: Path, disassembler: Path | None) -> str:
    """The test cache's key of the evidence of `ptx` assembled for `arch` by `ptxas` (relocatably or whole),
    listed by `disassembler`: the digest of the schema, both tools' versions, the target, the mode and the
    PTX."""
    stated = json.dumps([SCHEMA, version(ptxas), version(disassembler), arch, relocatable])
    return PREFIX + hashlib.sha256(stated.encode() + b"\0" + ptx.encode()).hexdigest()


def _token(writing: bool) -> str | None:
    """The test cache's token this run holds to write (`writing`) or to read, None where it holds none."""
    if "DEW_XLA_CACHE_URL" not in os.environ:
        return None
    return os.environ.get(WRITE_TOKEN) or (None if writing else os.environ.get(READ_TOKEN))


def _read(found: object) -> Evidence | None:
    """A kept body read, None (a miss, made again) where it is not this schema's whole form: an object of
    this schema, ptxas's report a string, its cubin present as null (a refusal, kept as one) or as strict
    base64, and nvdisasm's listing present as null or a string, none beside a refusal (14494: a body missing
    its cubin read as a kept refusal, and one whose cubin did not decode failed the gate)."""
    if not (isinstance(found, dict) and found.get("schema") == SCHEMA and isinstance(found.get("text"), str)
            and "cubin" in found and "listing" in found):
        return None
    cubin, listing = found["cubin"], found["listing"]
    if listing is not None and not isinstance(listing, str):
        return None
    if cubin is None:
        return Evidence(found["text"], None, None) if listing is None else None
    if not (isinstance(cubin, str) and len(cubin) % 4 == 0 and BASE64.fullmatch(cubin)):
        return None
    return Evidence(found["text"], base64.b64decode(cubin, validate=True), listing)


def evidence(stated_key: str, made: Callable[[], Evidence]) -> Evidence:
    """The evidence `stated_key` names, read from the test cache where it is kept, else `made` and kept there
    where this run may write; a cache that cannot be read or written is a miss, never a failure of the
    gate."""
    unreachable = (OSError, ValueError, records.Unread)
    if (token := _token(writing=False)) is not None:
        try:
            found = records.recorded(stated_key, token)
        except unreachable:
            found = None
        if found is not None and (kept := _read(found)) is not None:
            return kept
    fresh = made()
    if (token := _token(writing=True)) is not None:
        body = {"schema": SCHEMA, "text": fresh.text, "listing": fresh.listing,
                "cubin": None if fresh.cubin is None else base64.b64encode(fresh.cubin).decode()}
        WRITES.put(stated_key, token, json.dumps(body).encode())
    return fresh
