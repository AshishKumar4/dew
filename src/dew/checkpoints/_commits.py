"""A pool's persistent saves ended on every process alike. Orbax commits a save on a thread of each process,
which waits for that process's writes, meets the others at a barrier, and has process 0 rename or mark the
step while the rest wait for it at a second. Only a process that succeeded comes to either, so one process's
failed write held the others there for Orbax's twenty minutes, to end on a timeout that names neither the
process nor its full disk. Here each barrier is the pool's agreement on what every process met there
(`_met`): all of them end on a failure once the slowest has written, each on its own or on a `PeerFailure`
naming the first that met one."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import orbax.checkpoint as ocp
from etils import epath
from orbax.checkpoint import future

from dew._coordination import PeerFailure, agreeing_apart, by_rank, every_process, from_every_process
from dew._interrupts import HEARD
from dew.checkpoints._published import generation


def _met(stream: str, phase: str, error: Exception | None) -> None:
    """Every process's `phase` of the save in flight, `error` what this one failed on, agreed in `stream`'s
    rounds: returns where none failed, else raises on each its own error, or a `PeerFailure`. No failure is
    published while the others are waited for, which would end the pool under a peer's longer write."""
    with agreeing_apart(stream):
        told = by_rank(from_every_process(None if error is None else f"{type(error).__name__}: {error}"))
    rank, said = next(((rank, said) for rank, said in told.items() if said is not None), (0, None))
    if error is not None:
        # Heard by every process, as an agreement's own failure is, so each unwinds alike.
        vars(error)[HEARD] = every_process()
        raise error
    if said is not None:
        raise PeerFailure(f"Process phase {phase} failed on rank {rank}: {said}", phase=phase, rank=rank)


class _Writes(future.ChainedFuture):
    """This process's writes of a save as the one future its commit thread waits for: ended as the pool's end,
    and past process 0, which commits the step next, as its commit ends."""

    def __init__(self, writes: Sequence[future.Future], stream: str):
        super().__init__(writes, cb=lambda: None)
        self._stream = stream

    def result(self, timeout: float | None = None) -> None:
        error = None
        try:
            super().result(timeout)
        except Exception as failed:
            error = failed
        _met(self._stream, "checkpoint write", error)
        if jax.process_index() != 0:
            _met(self._stream, "checkpoint commit", None)


def _agreed_already(*, key: str, timeout_ms: int) -> None:
    """Orbax's barriers between a save's writes and its commit and past it: agreements here (`_met`)."""


OPTIONS = ocp.AsyncOptions(barrier_sync_fn=_agreed_already)
"""The options of a checkpointer whose commits `Commits.over` joins."""


class Commits:
    """The background commits of a store's saves, joined over its pool: one save in flight at a time, each
    submitted through `submitted` to a checkpointer of `OPTIONS` that `over` was handed."""

    def __init__(self) -> None:
        self._stream: str | None = None
        self._begun = False

    def over(self, writer: ocp.AsyncCheckpointer) -> ocp.AsyncCheckpointer:
        """`writer`, its commit threads joined over the pool."""
        commits = writer._async_manager
        begin = commits.start_async_commit

        def start_async_commit(directory: epath.Path, commit_futures: Sequence[future.Future],
                               on_commit_callback: Callable[[], None]) -> None:
            stream = self._stream
            assert stream is not None, "a save is submitted through `submitted`"

            def commit() -> None:
                error = None
                try:
                    on_commit_callback()
                except Exception as failed:
                    error = failed
                _met(stream, "checkpoint commit", error)

            self._begun = True
            begin(directory, [_Writes(commit_futures, stream)], commit)

        commits.start_async_commit = start_async_commit
        return writer

    def submitted(self, save: Callable[[], object]) -> None:
        """`save`, a save handed to Orbax. One that fails on this process before its commit thread began tells
        the peers whose threads wait for its writes."""
        if self._stream is None:
            self._stream = f"commits/{generation()}"
        self._begun = False
        try:
            save()
        except Exception as failed:
            if not self._begun:
                _met(self._stream, "checkpoint write", failed)
            raise
