"""Store compile-only results through the test cache and its publication outbox."""

import contextlib
import functools
import json
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

from tool_support import load

WRITE_TOKEN, READ_TOKEN = "DEW_XLA_CACHE_TOKEN", "DEW_XLA_CACHE_READ_TOKEN"
"""The test cache's tokens: a run that may write keeps what it makes; one that may only read reads."""


@functools.cache
def records() -> ModuleType:
    """tools/armada/records.py, loaded by the first record read or written, so a test that compiles nothing
    does not depend on it."""
    return load("records", "tools/armada")


# Each record is left for the node's agent where one publishes this task's (`records.left`). Within a task an
# immutable key can be sealed by any compiler thread or child.
class Publications:
    def __init__(self):
        self.queued = 0
        self.skipped = 0
        self.lock = threading.Lock()

    def put(self, key: str, token: str, body: bytes) -> None:
        store = records()
        whole = f"{store.CACHE_PREFIX}/{key}"
        try:
            # A non-fleet tool has no agent/outbox. One bounded request, never a cross-kernel circuit.
            if not store.left(whole, body) and not store.written(whole, token, body, tries=1,
                                                                 until=time.monotonic() + 1):
                raise OSError("optional store unavailable")
        except (OSError, ValueError, store.Unread) as error:
            with self.lock:
                self.skipped += 1
            print(f"optional compile evidence not queued: {error}", file=sys.stderr)
        else:
            with self.lock:
                self.queued += 1


WRITES = Publications()


@functools.cache
def version(tool: Path | None) -> str:
    """`tool`'s own word on its version (`--version`), or `none` where there is no tool: part of every key, so
    a toolkit moved under a lock keys every kernel afresh."""
    if tool is None:
        return "none"
    return subprocess.run([str(tool), "--version"], capture_output=True, text=True, check=True).stdout.strip()


def _token(writing: bool) -> str | None:
    """The test cache's token this run holds to write (`writing`) or to read, None where it holds none."""
    if "DEW_XLA_CACHE_URL" not in os.environ:
        return None
    return os.environ.get(WRITE_TOKEN) or (None if writing else os.environ.get(READ_TOKEN))


def read(key: str) -> object:
    """Optional raw compiler or assembler record. A cache outage cannot decide a verdict."""
    if (token := _token(writing=False)) is not None:
        store = records()
        with contextlib.suppress(OSError, ValueError, store.Unread):
            return store.recorded(f"{store.CACHE_PREFIX}/{key}", token)
    return None


def write(key: str, body: Callable[[], dict]) -> None:
    """Serialize only when this run may publish evidence."""
    if (token := _token(writing=True)) is not None:
        WRITES.put(key, token, json.dumps(body()).encode())
