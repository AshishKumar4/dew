"""A save's background commit ended whole, and a pool's on every process alike. Orbax writes a save's arrays
on threads of each process and commits it on one more, which waits for the writes one after another, meets the
other processes at a barrier, and has process 0 rename or mark the step while the rest wait for it at a
second. It gives up at the first write that fails, the rest still writing into a directory its save's owner
then clears; and only a process that succeeded comes to a barrier, so one process's failure held the others
there for Orbax's twenty minutes, to end on a timeout that names neither the process nor its full disk.

Here a commit ends once every write of its process has (`_failures`), and a pool's persistent saves meet at
agreements in place of the barriers, as each is submitted, written and committed (`Commits`): a failure ends
the save on every process, each on its own or on a `PeerFailure` naming the first that met one."""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import orbax.checkpoint as ocp
from etils import epath
from orbax.checkpoint._src.futures import future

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
from dew.checkpoints._room import says_full


class _Failure(NamedTuple):
    """What a part of a save failed on, and whether it told Orbax's signals so (`signalled`), as the making of
    the save's directory does: every write that waits for it, here and on the peers, then fails for it."""

    error: BaseException
    signalled: bool = False


def _failures(writes: Sequence[future.Future], until: float | None) -> list[_Failure]:
    """What each of `writes` failed on, those one chains in its place, every one of them ended: one still
    running at `until` (`time.monotonic`) is cancelled and waited for, so none writes past this."""
    failures = []
    for write in writes:
        if isinstance(write, future.ChainedFuture):
            if chained := _failures(write._futures, until):
                failures += chained
                continue
        try:
            write.result(None if until is None else max(until - time.monotonic(), 0.0))
        except TimeoutError as late:
            write.cancel()
            with contextlib.suppress(Exception):
                write.result()
            failures.append(_Failure(late))
        except Exception as failed:
            waited = write._f if isinstance(write, future.CommitFutureAwaitingContractedSignals) else write
            failures.append(_Failure(failed, isinstance(waited, future.CommitFuture)
                                     and bool(waited._t._send_signals)))
    return failures


def _cause(failures: Sequence[_Failure]) -> _Failure | None:
    """The one of `failures` their save ends on, the others noted on it: one that signalled, which the rest
    follow from, else one that says anything but a want of room, so no want of room hides it."""
    if not failures:
        return None
    causes = [failure for failure in failures if failure.signalled] or failures
    cause = next((failure for failure in causes if not says_full(failure.error)), causes[0])
    for failure in failures:
        if failure is not cause:
            cause.error.add_note(f"beside {failure.error!r}")
    return cause


class _Writes:
    """This process's writes of a save as the one future its commit thread waits for: every one of them ended,
    then `settled` with what they failed on, which raises it."""

    def __init__(self, writes: Sequence[future.Future], settled: Callable[[_Failure | None], None]):
        self._writes, self._settled = writes, settled

    def result(self, timeout: float | None = None) -> None:
        until = None if timeout is None else time.monotonic() + timeout
        self._settled(_cause(_failures(self._writes, until)))

    def cancel(self) -> None:
        for write in self._writes:
            write.cancel()


def writer_of(manager: ocp.CheckpointManager) -> ocp.AsyncCheckpointer:
    """The checkpointer `manager` writes its saves through."""
    writer = manager._checkpointer
    assert isinstance(writer, ocp.AsyncCheckpointer), "a manager that saves asynchronously"
    return writer


def _raised(failure: _Failure | None) -> None:
    if failure is not None:
        raise failure.error


def ended_whole(writer: ocp.AsyncCheckpointer) -> None:
    """Each of `writer`'s saves ended only once every write of its is, on this process alone: the local
    tier's, whose processes commit apart."""
    commits = writer._async_manager
    begin = commits.start_async_commit

    def start_async_commit(directory: epath.Path, commit_futures: Sequence[future.Future],
                           on_commit_callback: Callable[[], None]) -> None:
        begin(directory, [_Writes(commit_futures, _raised)], on_commit_callback)

    commits.start_async_commit = start_async_commit


def _met(stream: str, phase: str, failure: _Failure | None) -> None:
    """Every process's `phase` of the save in flight, `failure` what this one failed on, agreed in `stream`'s
    rounds: returns where none failed, else raises on each its own error, or a `PeerFailure` where it met none
    or a peer's signalled failure brought its own about. No failure is published while the others are waited
    for, which would end the pool under a peer's longer write."""
    with agreeing_apart(stream):
        told = by_rank(from_every_process(None if failure is None else [
            f"{type(failure.error).__name__}: {failure.error}", failure.signalled]))
    failed = {rank: said for rank, said in told.items() if said is not None}
    if not failed:
        return
    signalled = [rank for rank, (_, tells) in failed.items() if tells]
    if failure is not None and (failure.signalled or not signalled):
        # Heard by every process, as an agreement's own failure is, so each unwinds alike.
        vars(failure.error)[HEARD] = every_process()
        raise failure.error
    rank = min(signalled or failed)
    raise PeerFailure(f"Process phase {phase} failed on rank {rank}: {failed[rank][0]}", phase=phase,
                      rank=rank) from (None if failure is None else failure.error)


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

        def written(stream: str, failure: _Failure | None) -> None:
            _met(stream, "checkpoint write", failure)
            if jax.process_index() != 0:
                # Process 0 commits the step next, and says whether it did.
                _met(stream, "checkpoint commit", None)

        def start_async_commit(directory: epath.Path, commit_futures: Sequence[future.Future],
                               on_commit_callback: Callable[[], None]) -> None:
            stream = self._stream
            assert stream is not None, "a commit begins in its save"

            def commit() -> None:
                failure = None
                try:
                    on_commit_callback()
                except Exception as failed:
                    failure = _Failure(failed)
                _met(stream, "checkpoint commit", failure)

            begun[0] = True
            begin(directory, [_Writes(commit_futures, lambda failure: written(stream, failure))], commit)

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
                    _met(self._stream, "checkpoint write", _Failure(failed))
                # Its own commit thread ends as they say so, before anything clears what it wrote, and what
                # it ended on is this failure's.
                attempted([("the save's writes", commits.wait_until_finished)], primary=failed)
                raise

        commits.start_async_commit, writer.save = start_async_commit, save
        return writer
