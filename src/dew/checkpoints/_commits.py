"""A save's background commit ended whole, and a pool's on every process alike. Orbax writes a save's arrays
on threads of each process and commits it on one more, which waits for the writes one after another, meets the
other processes at a barrier, and has process 0 rename or mark the step while the rest wait for it at a
second. It gives up at the first write that fails, the rest still writing into a directory its save's owner
then clears; and only a process that succeeded comes to a barrier, so one process's failure held the others
there for Orbax's twenty minutes, to end on a timeout that names neither the process nor its full disk.

Here a commit ends once every write of its process has (`_ended`), and a pool's persistent saves meet at
agreements in place of the barriers, as each is submitted, written and committed (`Commits`): a failure ends
the save on every process, each on its own or on a `PeerFailure` naming the first that met one."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence

import jax
import orbax.checkpoint as ocp
from etils import epath
from orbax.checkpoint import future

from dew._cleanup import attempted
from dew._coordination import (
    PeerFailure,
    agreed,
    agreeing_apart,
    by_rank,
    every_process,
    from_every_process,
)
from dew._interrupts import HEARD
from dew.checkpoints._published import generation


def _ended(writes: Sequence[future.Future], until: float | None) -> Exception | None:
    """Every one of `writes` ended, those one chains among them, which it would leave running past the first
    to fail, each waited for no later than `until` (`time.monotonic`): the first failure, None where all were
    written."""
    first = None
    for write in writes:
        failed = _ended(write._futures, until) if isinstance(write, future.ChainedFuture) else None
        if failed is None:
            try:
                write.result(None if until is None else max(until - time.monotonic(), 0.0))
            except Exception as met:
                failed = met
        first = first or failed
    return first


class _Writes:
    """This process's writes of a save as the one future its commit thread waits for: every one of them ended,
    then `settled` with the first failure, which raises it."""

    def __init__(self, writes: Sequence[future.Future], settled: Callable[[Exception | None], None]):
        self._writes, self._settled = writes, settled

    def result(self, timeout: float | None = None) -> None:
        self._settled(_ended(self._writes, None if timeout is None else time.monotonic() + timeout))

    def cancel(self) -> None:
        for write in self._writes:
            write.cancel()


def writer_of(manager: ocp.CheckpointManager) -> ocp.AsyncCheckpointer:
    """The checkpointer `manager` writes its saves through."""
    writer = manager._checkpointer
    assert isinstance(writer, ocp.AsyncCheckpointer), "a manager that saves asynchronously"
    return writer


def _raised(error: Exception | None) -> None:
    if error is not None:
        raise error


def ended_whole(writer: ocp.AsyncCheckpointer) -> None:
    """Each of `writer`'s saves ended only once every write of its is, on this process alone: the local
    tier's, whose processes commit apart."""
    commits = writer._async_manager
    begin = commits.start_async_commit

    def start_async_commit(directory: epath.Path, commit_futures: Sequence[future.Future],
                           on_commit_callback: Callable[[], None]) -> None:
        begin(directory, [_Writes(commit_futures, _raised)], on_commit_callback)

    commits.start_async_commit = start_async_commit


def _met(stream: str, phase: str, error: BaseException | None) -> None:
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


def _agreed_already(*, key: str, timeout_ms: int) -> None:
    """Orbax's barriers between a save's writes and its commit and past it: agreements here (`_met`)."""


OPTIONS = ocp.AsyncOptions(barrier_sync_fn=_agreed_already)
"""The options of a checkpointer whose saves `Commits.over` joins."""


class Commits:
    """A store's saves, one in flight at a time, joined over its pool through each checkpointer of `OPTIONS`
    handed to `over`. The commit thread's agreements keep a stream of their own, beside the main thread's."""

    def __init__(self) -> None:
        self._stream: str | None = None

    def over(self, writer: ocp.AsyncCheckpointer) -> ocp.AsyncCheckpointer:
        """`writer`, each of its saves submitted, written and committed on every process or on none."""
        commits, submit = writer._async_manager, writer.save
        begin, begun = commits.start_async_commit, [False]

        def written(stream: str, error: Exception | None) -> None:
            _met(stream, "checkpoint write", error)
            if jax.process_index() != 0:
                # Process 0 commits the step next, and says whether it did.
                _met(stream, "checkpoint commit", None)

        def start_async_commit(directory: epath.Path, commit_futures: Sequence[future.Future],
                               on_commit_callback: Callable[[], None]) -> None:
            stream = self._stream
            assert stream is not None, "a commit begins in its save"

            def commit() -> None:
                error = None
                try:
                    on_commit_callback()
                except Exception as failed:
                    error = failed
                _met(stream, "checkpoint commit", error)

            begun[0] = True
            begin(directory, [_Writes(commit_futures, lambda error: written(stream, error))], commit)

        def save(*args, **options) -> None:
            if self._stream is None:
                self._stream = f"commits/{generation()}"
            begun[0] = False
            try:
                # Before Orbax's manager takes the save for made, at a barrier a process that failed never
                # comes to.
                agreed("checkpoint submission", lambda: submit(*args, **options))
            except BaseException as failed:
                if not begun[0]:
                    # The commit threads its peers began wait for this process's writes.
                    _met(self._stream, "checkpoint write", failed)
                # Its own commit thread ends as they say so, before anything clears what it wrote, and what
                # it ended on is this failure's.
                attempted([("the save's writes", commits.wait_until_finished)], primary=failed)
                raise

        commits.start_async_commit, writer.save = start_async_commit, save
        return writer
