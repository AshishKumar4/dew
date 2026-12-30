"""A save's background commit ended whole, and a pool's on every process alike. Orbax writes a save's arrays
on threads of each process and commits it on one more, which waits for the writes one after another, meets the
other processes at a barrier, and has process 0 rename or mark the step while the rest wait for it at a
second. It gives up at the first write that fails, the rest still writing into a directory its save's owner
then clears; and only a process that succeeded comes to a barrier, so one process's failure held the others
there for Orbax's twenty minutes, to end on a timeout that names neither the process nor its full disk.

Here a commit ends once every write of its process has (`_failures`), and a pool's persistent saves meet at
agreements in place of the barriers, as each is submitted, written and committed (`Commits`): a failure ends
the save on every process, each on its own or on a `PeerFailure` naming the first that met one. Process 0
commits between the two agreements, both inside the wait Orbax's thread begins with, and the writes keep the
save's deadline (`OPTIONS`) where Orbax kept its own past the first agreement, which ended process 0's thread
before its commit while its peers waited at the second for it."""

from __future__ import annotations

import dataclasses
import time
from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import orbax.checkpoint as ocp
from etils import epath
from orbax.checkpoint._src.futures import future, synchronization

from dew._cleanup import attempted
from dew._coordination import (
    PeerFailure,
    agreed,
    agreed_values,
    agreeing_apart,
    by_rank,
    every_process,
    from_every_process,
)
from dew._interrupts import HEARD
from dew._records import integers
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
    by `until` (`time.monotonic`) where it is given, else by the timeout the thread waits with, then `settled`
    with what they failed on, which raises it."""

    def __init__(self, writes: Sequence[future.Future], settled: Callable[[Sequence[_Failure]], None],
                 until: float | None = None):
        self._writes, self._settled, self._until = writes, settled, until

    def result(self, timeout: float | None = None) -> None:
        until = self._until
        if until is None and timeout is not None:
            until = time.monotonic() + timeout
        self._settled(_failures(self._writes, until))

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
"""The options of the saves `Commits.over` joins, with `FILES`: its `timeout_secs` the deadline each process's
writes of a save keep, counted from its commit's start (`Commits`); Orbax's checkpointer takes them
`untimed`."""

UNTIMED = 100 * 365 * 24 * 3600
"""Orbax's own deadline of a commit `Commits` joins, past any run (a century): Orbax checks it past the
agreements, where it would end process 0's commit thread with every peer waiting for that commit."""


def operations_aligned() -> None:
    """Bring this process's count of Orbax's saves to the furthest any process of the pool reached, every
    process at one meeting, as each of the pool's own saves begins (`Checkpoints._submit`, `_store`). Orbax
    numbers each save of a process's writers by one count, the pool's and its disk's alike, and a save of the
    pool's names the barriers its processes meet at by that number (`AsyncCheckpointer.save`): a local save
    one process never began (its writer unopened, a failure raised before Orbax counts it, a run that ended
    there and a handle the pool saves through after) leaves that process's count behind the others', and the
    pool's save waiting at barriers no other process names."""
    counted = synchronization.OperationIdGenerator

    def count() -> int:
        return int(counted.get_current_operation_id())

    _, told = agreed_values("the pool's count of Orbax saves", count, lambda reached: reached)
    furthest = max(integers(told, "each process's count of Orbax saves"))
    while count() < furthest:
        counted.next_operation_id()


def untimed() -> ocp.AsyncOptions:
    """`OPTIONS` as Orbax's checkpointer of the saves `Commits.over` joins takes them: no deadline of its own
    (`UNTIMED`), the writes keeping theirs."""
    return dataclasses.replace(OPTIONS, timeout_secs=UNTIMED)

FILES = ocp.options.FileOptions(skip_sync_file_validations=True)
"""A save's destination checked and cleared by the write that makes its directory, whose failure the others
are told (`_Failure`), not by process 0 ahead of a barrier its peers would wait at."""


class Commits:
    """A store's saves, one in flight at a time, joined over its pool through each checkpointer of `OPTIONS`
    handed to `over`. The commit thread's agreements keep a stream of their own, beside the main thread's."""

    def __init__(self) -> None:
        self._stream: str | None = None

    def over(self, writer: ocp.AsyncCheckpointer) -> ocp.AsyncCheckpointer:
        """`writer` (of `untimed` options), each of its saves submitted, written and committed on every
        process or on none."""
        commits, submit = writer._async_manager, writer.save
        begin, begun = commits.start_async_commit, [False]

        def start_async_commit(directory: epath.Path, commit_futures: Sequence[future.Future],
                               on_commit_callback: Callable[[], None]) -> None:
            stream = self._stream
            assert stream is not None, "a commit begins in its save"

            def committed(failures: Sequence[_Failure]) -> None:
                """Every process's writes agreed, then process 0's commit, which it makes here, so no
                deadline of Orbax's stands between the two and every process leaves with the one outcome."""
                _met(stream, "checkpoint write", failures)
                commit = []
                if jax.process_index() == 0:
                    try:
                        on_commit_callback()
                    except Exception as failed:
                        commit = [_Failure(failed)]
                _met(stream, "checkpoint commit", commit)

            begun[0] = True
            until = time.monotonic() + OPTIONS.timeout_secs
            begin(directory, [_Writes(commit_futures, committed, until)], lambda: None)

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
