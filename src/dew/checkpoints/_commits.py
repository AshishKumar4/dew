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

import time
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import orbax.checkpoint as ocp
from etils import epath
from orbax.checkpoint._src.futures import future

from dew._cleanup import attempted
from dew._coordination import PeerFailure, agreed, agreeing_apart, by_rank, every_process, from_every_process
from dew._interrupts import HEARD
from dew.checkpoints._published import generation
from dew.checkpoints._room import says_full


class _Failure(NamedTuple):
    """What one write of a save failed on, and the signals Orbax had it send and wait for: the making of a
    directory sends one the writes in it wait for, here and on the peers. A write that fails sends its error
    in place of each, and one that waited for that signal fails with it unbegun, sending it on in its turn."""

    error: BaseException
    sent: frozenset[str] = frozenset()
    awaited: frozenset[str] = frozenset()


def _failures(writes: Sequence[future.Future], until: float | None) -> list[_Failure]:
    """What each of `writes` failed on, those one chains in its place, every one of them ended: one still
    running at `until` (`time.monotonic`) is cancelled and waited for, so none writes past this."""
    failures = []
    for write in writes:
        if isinstance(write, future.ChainedFuture) and (chained := _failures(write._futures, until)):
            failures += chained
            continue
        try:
            write.result(None if until is None else max(until - time.monotonic(), 0.0))
        except TimeoutError as late:
            write.cancel()
            try:
                write.result()
            except Exception as ended:
                late.add_note(f"stopped: {ended!r}")
            failures.append(_Failure(late))
        except Exception as failed:
            commit = write._f if isinstance(write, future.CommitFutureAwaitingContractedSignals) else write
            sent, awaited = ((commit._t._send_signals, commit._t._receive_signals)
                             if isinstance(commit, future.CommitFuture) else ((), ()))
            failures.append(_Failure(failed, frozenset(signal.value for signal in sent),
                                     frozenset(signal.value for signal in awaited)))
    return failures


def _signalled(failures: Sequence[_Failure]) -> frozenset[str]:
    """The signals `failures` sent their errors in place of."""
    return frozenset().union(*(failure.sent for failure in failures))


def _own(failures: Sequence[_Failure], signals: frozenset[str]) -> list[BaseException]:
    """What `failures` say of their own writes, `signals` those that carried an error: each but that of a
    write left unbegun for one of them. One that says anything but a want of room comes first, so no want of
    room hides it."""
    return sorted((failure.error for failure in failures if not failure.awaited & signals),
                  key=lambda error: bool(says_full(error)))


def _raised(own: Sequence[BaseException]) -> None:
    """The first of `own`, what a save ends on, raised with the others noted on it; nothing of none."""
    if own:
        for beside in own[1:]:
            own[0].add_note(f"beside {beside!r}")
        raise own[0]


class _Writes:
    """This process's writes of a save as the one future its commit thread waits for: every one of them ended,
    then `settled` with what they failed on, which raises it."""

    def __init__(self, writes: Sequence[future.Future], settled: Callable[[Sequence[_Failure]], None]):
        self._writes, self._settled = writes, settled

    def result(self, timeout: float | None = None) -> None:
        self._settled(_failures(self._writes, None if timeout is None else time.monotonic() + timeout))

    def cancel(self) -> None:
        for write in self._writes:
            write.cancel()


def writer_of(steps: ocp.CheckpointManager) -> ocp.AsyncCheckpointer:
    """The checkpointer the manager of `steps` writes its saves through."""
    writer = steps._checkpointer
    assert isinstance(writer, ocp.AsyncCheckpointer), "a manager that saves asynchronously"
    return writer


def ended_whole(writer: ocp.AsyncCheckpointer) -> None:
    """Each of `writer`'s saves ended only once every write of its is, on this process alone: the local
    tier's, whose processes commit apart."""
    commits = writer._async_manager
    begin = commits.start_async_commit

    def start_async_commit(directory: epath.Path, commit_futures: Sequence[future.Future],
                           on_commit_callback: Callable[[], None]) -> None:
        begin(directory, [_Writes(commit_futures, lambda failures: _raised(
            _own(failures, _signalled(failures))))], on_commit_callback)

    commits.start_async_commit = start_async_commit


def _met(stream: str, phase: str, failures: Sequence[_Failure]) -> None:
    """Every process's `phase` of the save in flight, `failures` what this one met, agreed in `stream`'s
    rounds: returns where none failed, else raises on each its own failure (`_own`), or where it met none but
    what a peer's brought about, a `PeerFailure` naming that peer. No failure is published while the others
    are waited for, which would end the pool under a peer's longer write."""
    sent = _signalled(failures)
    said = next((f"{type(error).__name__}: {error}" for error in _own(failures, sent)), None)
    with agreeing_apart(stream):
        told = by_rank(from_every_process([sorted(sent), said]))
    failed = {rank: said for rank, (_, said) in told.items() if said is not None}
    if not failed:
        return
    own = _own(failures, frozenset().union(*(sent for sent, _ in told.values())))
    for error in own:
        # Heard by every process, as an agreement's own failure is, so each unwinds alike.
        vars(error)[HEARD] = every_process()
    _raised(own)
    rank = min((rank for rank in failed if told[rank][0]), default=min(failed))
    raise PeerFailure(f"Process phase {phase} failed on rank {rank}: {failed[rank]}", phase=phase, rank=rank)


def _agreed_already(*, key: str, timeout_ms: int) -> None:
    """Orbax's barriers between a save's writes and its commit and past it: agreements here (`_met`)."""


OPTIONS = ocp.AsyncOptions(barrier_sync_fn=_agreed_already)
"""The options of a checkpointer whose saves `Commits.over` joins, with `FILES`."""

FILES = ocp.options.FileOptions(skip_sync_file_validations=True)
"""A save's destination checked and cleared by the write that makes its directory, whose failure the others
are told (`_Failure`), not by process 0 ahead of a barrier its peers would wait at."""


class Commits:
    """A store's saves, one in flight at a time, joined over its pool through each checkpointer of `OPTIONS`
    handed to `over`. The commit thread's agreements keep a stream of their own, beside the main thread's."""

    def __init__(self) -> None:
        self._stream: str | None = None

    def over(self, writer: ocp.AsyncCheckpointer) -> ocp.AsyncCheckpointer:
        """`writer`, each of its saves submitted, written and committed on every process or on none."""
        commits, submit = writer._async_manager, writer.save
        begin, begun = commits.start_async_commit, [False]

        def written(stream: str, failures: Sequence[_Failure]) -> None:
            _met(stream, "checkpoint write", failures)
            if jax.process_index() != 0:
                # Process 0 commits the step next, and says whether it did.
                _met(stream, "checkpoint commit", ())

        def start_async_commit(directory: epath.Path, commit_futures: Sequence[future.Future],
                               on_commit_callback: Callable[[], None]) -> None:
            stream = self._stream
            assert stream is not None, "a commit begins in its save"

            def commit() -> None:
                failures = []
                try:
                    on_commit_callback()
                except Exception as failed:
                    failures = [_Failure(failed)]
                _met(stream, "checkpoint commit", failures)

            begun[0] = True
            begin(directory, [_Writes(commit_futures, lambda failures: written(stream, failures))], commit)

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
                    _met(self._stream, "checkpoint write", [_Failure(failed)])
                # Its own commit thread ends as they say so, before anything clears what it wrote, and what
                # it ended on is this failure's.
                attempted([("the save's writes", commits.wait_until_finished)], primary=failed)
                raise

        commits.start_async_commit, writer.save = start_async_commit, save
        return writer
