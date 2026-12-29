"""How a pool of processes agrees and ends together.

`agreed` and `agree_process_phase` run a phase on every process and agree on
its outcome, and a process that fails publishes it so its peers end too
(`end_pool_on_failure`). Training, evaluation, loading and serving all
coordinate through these, so they live apart from any one of them; a tree's
global leaves gathered to the host with that agreement are `dew.collective`'s,
whose gather compiles through the kernels' compile point, which this module
reads none of.
"""


from __future__ import annotations

import atexit
import collections
import concurrent.futures.thread
import contextlib
import contextvars
import dataclasses
import hashlib
import itertools
import json
import logging
import os
import signal
import socket
import sys
import threading
import time
import types
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax

from dew import _cache, _environment
from dew._records import JSON, scoped

if TYPE_CHECKING:
    from jax._src.distributed import State

_log = logging.getLogger(__name__)


PARTICIPANTS: contextvars.ContextVar[tuple[int, ...]] = _cache.untraced(
    contextvars.ContextVar("participants", default=()))
"""The ranks doing this work, empty where no mesh has named them (`within`)."""


def spanned(mesh: jax.sharding.Mesh | None) -> tuple[int, ...]:
    """The processes whose devices `mesh` holds, or this one alone where there is no mesh."""
    return (jax.process_index(),) if mesh is None else tuple(sorted(
        {device.process_index for device in mesh.devices.flat}))


def placed_on(tree) -> tuple[int, ...]:
    """The processes whose devices `tree`'s leaves, arrays or shapes, are placed on, in order: those that all
    take part in a read or a program over them, as each finds it for itself; none where no leaf is placed."""
    shardings = {leaf.sharding for leaf in jax.tree.leaves(tree)
                 if isinstance(getattr(leaf, "sharding", None), jax.sharding.Sharding)}
    return tuple(sorted({device.process_index for sharding in shardings for device in sharding.device_set}))


def within(processes: tuple[int, ...]) -> contextlib.AbstractContextManager[None]:
    """Limit host agreements and compilation cache reads to the processes sharing this mesh."""
    return scoped(PARTICIPANTS, processes)


def participants() -> tuple[int, ...]:
    """The ranks in an agreement, in order. Outside a mesh's scope the pool operates as a whole."""
    return PARTICIPANTS.get() or tuple(range(jax.process_count()))


def byte_groups[T](arrays: Sequence[T], budget: int, *, nbytes: Callable[[T], int],
                   joins: Callable[[T, T], bool] = lambda first, array: True) -> list[list[int]]:
    """`arrays`' positions in consecutive groups of at most `budget` bytes (`nbytes`), in order, an
    array larger than the budget alone, and an array that `joins(first, array)` refuses to join its
    group's first array starting a group of its own."""
    groups: list[list[int]] = []
    size = 0
    for index, array in enumerate(arrays):
        if groups and joins(arrays[groups[-1][0]], array) and size + nbytes(array) <= budget:
            groups[-1].append(index)
            size += nbytes(array)
        else:
            groups.append([index])
            size = nbytes(array)
    return groups


def from_every_process(value) -> list:
    """Every rank's JSON-encodable `value`, in rank order, in one round of the
    coordination service. For the small host values a pool shares; a device
    array goes through a collective. A rank that failed before it meets the
    others here, its word its failure, heard as at any agreement (`_agree`)."""
    if len(participants()) == 1:
        return [json.loads(json.dumps(value))]
    return [json.loads(word) for word in _agree("every process's value", None, json.dumps(value))]


def spans_part_of_pool(devices: Iterable) -> bool:
    """Whether `devices` are some processes' of a pool and not every one's, on any backend (a stage of one
    process's devices, `dew.training.stages`; a CPU-owned state's companion mesh spans every process, as its
    accelerator's does)."""
    return {device.process_index for device in devices} != set(participants())


def read_by_holders[T](reads: list[T | None], spans: Sequence[Iterable]) -> list[T]:
    """Each part's `reads`, as this process read it where it holds a device of the part's `spans` and None
    where it holds none, as a process holding it read it: the rest taken from one, in one round
    (`from_every_process`) where some part spans part of the pool (`spans_part_of_pool`), every process
    deciding alike by the spans alone. Each part is held by some process. The reads are JSON values."""
    if any(spans_part_of_pool(devices) for devices in spans):
        every = from_every_process(reads)
        reads = [next(read for read in (rank[at] for rank in every) if read is not None)
                 for at in range(len(reads))]
    held = [read for read in reads if read is not None]
    assert len(held) == len(reads), "a part no process holds a device of"
    return held


def broadcast_from_process_zero(value):
    """A JSON-encodable value broadcast from rank zero to every rank (`from_every_process`)."""
    return from_every_process(value if jax.process_index() == participants()[0] else None)[0]


def seen_by_every_process(directory: str) -> list[bool]:
    """Whether each process of the pool, in rank order, finds a file process 0 writes in the local
    `directory` (made if absent): whether they all read it as one directory, on a filesystem they
    share, rather than each on a disk of its own."""
    mark = os.path.join(directory, f".dew-shared-{broadcast_from_process_zero(os.urandom(8).hex())}")

    def written() -> None:
        if jax.process_index() == participants()[0]:
            os.makedirs(directory, exist_ok=True)
            with open(mark, "w"):
                pass

    # Process 0's write agreed, so a write it cannot make (a read-only or full disk) raises on every
    # process rather than leaving them waiting for a mark that never lands (row 12176); its removal alike.
    agreed("the shared directory's mark", written)
    _revalidated(directory)
    seen = from_every_process(os.path.exists(mark))
    agreed("the shared directory's mark removed",
           lambda: os.remove(mark) if jax.process_index() == participants()[0] else None)
    return seen


def _revalidated(directory: str) -> None:
    """`directory` and every directory above it opened, from the root down: an NFS client checks a directory's
    attributes against its server's at its open (close-to-open consistency) and, where it changed, looks its
    names up again, so a lookup it cached before the directory was moved aside and another made under its
    path, or before a file was written in it, is not read in place of the server's (a run directory moved
    and remade on the server: a peer read the old one until remounted with `lookupcache=none`). A
    directory it may not open is passed: the lookup below reads it as it stands."""
    path = os.path.abspath(directory)
    for depth in range(1, len(path.split(os.sep)) + 1):
        ancestor = os.sep.join(path.split(os.sep)[:depth]) or os.sep
        try:
            os.close(os.open(ancestor, os.O_RDONLY | os.O_DIRECTORY))
        except OSError as unopened:
            _log.debug("the shared directory's ancestor %s is not revalidated: %s", ancestor, str(unopened))


def agreed[T](phase: str, operation: Callable[[], T]) -> T:
    """Run `operation` on every rank, then agree on the outcome before going on.

    A rank that fails reports its error at the agreement point instead of
    raising alone, so its peers hear about it there rather than hanging at
    the next collective. The peers raise `PeerFailure`; the failing rank
    re-raises its own error. On one process this is a plain call.
    """
    return agreed_count(phase, operation, lambda _: True)[0]


def agreed_next[T](phase: str, stream: Iterator[T]) -> T | None:
    """`stream`'s next item, read on every rank and agreed (`agreed`), or None where it has ended on
    every rank; refused on all of them where it ended on some and not the others."""
    read, ended = agreed_count(phase, lambda: next(stream, None), lambda read: read is None)
    if 0 < ended < len(participants()):
        raise StreamsEnded(f"{phase}: the stream ended on {ended} of {len(participants())} processes and "
                           "the others read on: each process's stream must hold as many items",
                           phase=phase, ended=ended)
    return read


def agreed_reads[T](phase: str, stream: Iterator[T],
                    said: Callable[[T], JSON]) -> tuple[T | None, list[JSON]]:
    """`stream`'s next item on this rank, or None where it has run out, with what `said` gives of each rank's
    item (None for a rank whose stream has run out), in rank order, learned in one round: a pool's shares
    that end apart, each reading on until every one has (a run on the examples clock). A rank that fails
    stops every rank, as `agreed` does."""
    return agreed_values(phase, lambda: next(stream, None),
                         lambda read: None if read is None else said(read))


def agreed_values[T](phase: str, operation: Callable[[], T],
                     said: Callable[[T], JSON]) -> tuple[T, list[JSON]]:
    """Return the local result and a small verdict from every rank, including any failure in this round."""
    held: tuple[T] | None = None
    error: BaseException | None = None
    word = ""
    try:
        held = (operation(),)
        word = json.dumps(said(held[0]))
    except BaseException as failure:
        error = _unheard(failure)
    if len(participants()) == 1:
        if error is not None:
            raise error
        words = [word]
    else:
        words = _agree(phase, error, word)
    assert held is not None
    return held[0], [json.loads(spoken) for spoken in words]


def _unheard(failure: BaseException) -> BaseException:
    """`failure`, an operation's on its way to its agreement, which takes it there; one a round every
    process took has carried already (a peer's, `PeerFailure`, or this process's own, `HEARD`) raised as it
    is instead: every process that took that round unwinds as this one does, so a further round would wait
    for processes gone (train 1383's review F3: a peer's failure heard in a gather's round, then its write
    agreement taken alone)."""
    if _heard(failure):
        raise failure
    return failure


def _heard(failure: BaseException) -> bool:
    """Whether a round every process took carried `failure` already: a peer's (`PeerFailure`), or this
    process's own, which its agreement marked (`HEARD`)."""
    return vars(failure).get(HEARD) == participants()


def agreed_count[T](phase: str, operation: Callable[[], T], counted: Callable[[T], bool]) -> tuple[T, int]:
    """`agreed`, with how many ranks' outcomes `counted` holds for, learned in the same round."""
    held: tuple[T] | None = None
    error: BaseException | None = None
    try:
        held = (operation(),)
    except BaseException as failure:
        error = _unheard(failure)
    count = agree_process_phase(error, phase=phase, available=held is not None and counted(held[0]))
    assert held is not None
    return held[0], count


def agreed_same[T](phase: str, find: Callable[[], T], said: Callable[[T], JSON] | None = None) -> T:
    """What each rank finds for itself, refused when the ranks differ.

    For what every process reads or looks up on its own and the pool must
    share, such as its data, its newest checkpoint or the plan of a gather.
    `find` returns a JSON value, or `said` one of what it found, and the ranks compare a digest of it, so
    a large one costs no more to agree than a small one. A failure in `find`
    is agreed as in `agreed`; a rank that found something else than process
    0 is refused on every rank, both values named, which takes a second
    round. On one process this is a plain call.
    """
    held: tuple[T] | None = None
    error: BaseException | None = None
    try:
        held = (find(),)
    except BaseException as failure:
        error = _unheard(failure)
    if len(participants()) == 1:
        if error is not None:
            raise error
        assert held is not None
        return held[0]
    found = "" if held is None else json.dumps(held[0] if said is None else said(held[0]), sort_keys=True)
    with interrupts_held():
        digests = _agree(phase, error, hashlib.sha256(found.encode()).hexdigest())
        other = next((rank for rank, digest in enumerate(digests) if digest != digests[0]), None)
        if other is not None:
            # Every rank saw the same digests, so all take this second round, which names the values.
            shown = _round(_shown(found), phase)
            ranks = participants()
            raise PoolDiffers(f"the {phase} differs between the processes: process {ranks[other]} has "
                              f"{shown[other]}, and process {ranks[0]} has {shown[0]}",
                              phase=phase, process=ranks[other])
    assert held is not None
    return held[0]


def _shown(text: str, limit: int = 4096) -> str:
    """`text` as an agreement carries it to the other ranks: whole up to `limit` characters."""
    return text if len(text) <= limit else text[:limit - 32] + " ... [truncated]"


class PeerFailure(RuntimeError):
    """Raised when another process failed at a phase agreement that this process passed: the agreement's
    `phase` and the first `rank` that failed there."""

    def __init__(self, message: str, *, phase: str, rank: int):
        super().__init__(message)
        self.phase, self.rank = phase, rank
        vars(self)[HEARD] = participants()


class PeerCancelled(BaseException):
    """Raised where another process's work at an outcome agreement (`agreed_outcome`) was cancelled (an
    interrupt, an exit: no `Exception`): the agreement's `phase` and the first `rank` cancelled there. As the
    cancellation it reports, never an `Exception`, so a caller going on past ordinary failures stops on
    every process alike, never going on where that process unwinds (row 17461)."""

    def __init__(self, message: str, *, phase: str, rank: int):
        super().__init__(message)
        self.phase, self.rank = phase, rank


class PoolDiffers(ValueError):
    """Raised on every process where what each found for itself at `phase` differs between them
    (`agreed_same`): the first `process` that found other than process 0."""

    def __init__(self, message: str, *, phase: str, process: int):
        super().__init__(message)
        self.phase, self.process = phase, process


class StreamsEnded(ValueError):
    """Raised on every process where a stream read at `phase` ended on `ended` of them and the others
    read on (`agreed_next`)."""

    def __init__(self, message: str, *, phase: str, ended: int):
        super().__init__(message)
        self.phase, self.ended = phase, ended


_patience_seconds = 24 * 3600.0
"""How long ranks that reached an agreement wait on the host for the rest, one day unless
`agreement_patience` sets it. Host work before an agreement, such as process 0 uploading the final
checkpoint, can take hours; the pool bounds device executions, not this."""


def agreement_patience(seconds: float) -> None:
    """Bound how long a rank that reached an agreement waits on the host for the rest, one day by
    default: a pool whose host phases are short can learn sooner of a rank stalled before one."""
    global _patience_seconds
    if not seconds > 0:
        raise ValueError(f"an agreement's patience is a positive number of seconds, not {seconds!r}")
    _patience_seconds = seconds

_agreements: collections.defaultdict[str | None, Iterator[int]] = collections.defaultdict(itertools.count)
"""The rounds each stream of agreements has met at (`_round`), the pool's own (None) and each named one."""


class _Stream(threading.local):
    """The stream a thread agrees in (`agreeing_apart`), None the pool's own."""

    name: str | None = None


_stream = _Stream()


def agreement_stream() -> str | None:
    """The stream this thread agrees in (`agreeing_apart`), None the pool's own: what its ranks have agreed in
    it is this thread's to read, where another stream's rounds may not have reached every rank yet."""
    ranks, stream = PARTICIPANTS.get(), _stream.name
    if ranks and len(ranks) < jax.process_count():
        names = ",".join(map(str, ranks))
        return f"ranks/{names}" if stream is None else f"ranks/{names}/{stream}"
    return stream


@contextlib.contextmanager
def agreeing_apart(stream: str) -> Iterator[None]:
    """Within the block, this thread's agreements are `stream`'s own rounds, numbered apart from the pool's
    and from every other stream's, so work beside the main thread's (a program compiled behind a server's
    steps) agrees while that thread does, whichever of them meets first on each rank. Every rank runs the same
    agreements of a stream in the same order, one thread at a time, as it does the pool's. A failure is the
    process's, heard on any stream (`publish_failure`)."""
    held, _stream.name = _stream.name, stream
    try:
        yield
    finally:
        _stream.name = held


def _place() -> str:
    """The next of this thread's stream's meetings (`agreeing_apart`), as every process names it."""
    stream = agreement_stream()
    return f"{next(_agreements[stream])}" if stream is None else f"{stream}/{next(_agreements[stream])}"


def first_ready(ready: Callable[[], bool], changed: threading.Event, *, phase: str) -> None:
    """Return on every process of a pool once `ready` holds on one of them, all waiting here together, at one
    place among their agreements. A process that waited by itself for work of its own would hold one that goes
    on at their next agreement (row 19762).

    Whoever changes what `ready` reads sets `changed` and no more: this thread alone tells the pool, so what
    the service takes or refuses is the wait's, and no caller's who gave the work (row 19768). A process that
    fails here ends the others' wait, and none returns before they agree none failed (`agreed`): each raises
    otherwise, where a peer that went on would meet the failed one at nothing after (row 19778). As patient as
    an agreement (`agreement_patience`), and told as `phase`'s once past the first of `watched_seconds`."""
    client, key = _client(), f"dew/ready/{_place()}"
    heard: Produced[str] = Produced()

    def listen() -> None:
        try:
            heard.set_result(client.blocking_key_value_get(key, int(_patience_seconds * 1000)))
        except BaseException as failure:
            heard.set_exception(failure)
        changed.set()

    told = watched_seconds()[0]
    telling = threading.Timer(told, _log.warning, (
        "every process has waited %g s for %s: none of them is ready to go on", told, phase))
    telling.daemon = True

    def waited() -> None:
        try:
            threading.Thread(target=listen, name="dew-first-ready", daemon=True).start()
            telling.start()
            while True:
                # Cleared before the look, so what comes after it ends the wait below.
                changed.clear()
                if heard.done():
                    break
                if ready():
                    # A peer may have said so first.
                    client.key_value_set(key, "", allow_overwrite=True)
                    break
                changed.wait()
            heard.result()
        except BaseException:
            with contextlib.suppress(RuntimeError):  # The service itself may be what failed.
                client.key_value_set(key, "", allow_overwrite=True)
            raise
        finally:
            telling.cancel()

    agreed(phase, waited)
    _forgotten(key)


def agree_process_phase(error: BaseException | None, *, phase: str,
                        available: bool = True) -> int:
    """Propagate host errors, then count ranks declaring availability.

    All live ranks must reach this boundary. It cannot rescue a blocked
    device collective: a rank that failed between steps meets peers still
    inside the next step's collectives, which wait for it for ever on a GPU.
    So a failing rank first publishes its error (`publish_failure`), which
    ends the pool within `FAILURE_GRACE_SECONDS` unless the agreement
    completes and withdraws it. Errors take priority over unavailable input.
    """
    if len(participants()) == 1:
        if error is not None:
            raise error
        return int(available)
    return _agree(phase, error, str(int(available))).count("1")


OUTCOME = "outcome of"
"""What an outcome's words name their agreement by (`agreed_outcome`), so a round crossing another is told."""


def agreed_outcome(error: BaseException | None, *, phase: str, survives: bool = True) -> Exception | None:
    """Every rank's outcome of the work `phase` names, `error` this rank's failure in it (None where it
    passed), a failure a caller goes on past told apart from a fatal one: an `Exception` where it `survives`
    such, any other (an interrupt, an exit) never. None where no rank failed. Where any rank's failure is
    fatal, it is raised on every rank: the rank's own error where it met one (noted with the fatal rank's),
    else a `PeerFailure` naming it. Else the failure each rank goes on past: its own, or a `PeerFailure`
    naming the first rank's, every rank going on alike.

    A rank that failed before an agreement inside the work meets its peers there, at the agreement's round:
    its word a failure's, as an agreement's (`_agree`) reads one, so each peer raises there and comes to the
    outcome next, where this rank, its outcome's round crossed by theirs (each word names the agreement it
    is of, `OUTCOME`), meets them again; its failure published (`publish_failure`) while it waits, so a peer
    that reaches no agreement, held in a collective, ends the pool within `FAILURE_GRACE_SECONDS`. A peer's
    word of any other agreement is a fatal failure: the ranks' agreements no longer pair.

    A cancellation (no `Exception`: an interrupt, an exit) is its own word, apart from an ordinary failure a
    rank does not go on past (`survives` False): every rank not cancelled itself raises `PeerCancelled`
    naming the first cancelled, its own failure its cause, so no rank meets a cancellation as an
    `Exception` its caller goes on past (row 17461: a peer of an interrupt raised a `PeerFailure`)."""
    cancelled = error is not None and not isinstance(error, Exception)
    fatal = error is not None and (cancelled or not survives)
    if len(participants()) == 1:
        if error is not None and fatal:
            raise error
        return error if isinstance(error, Exception) else None
    tag = f" ({OUTCOME} {phase})"
    kind = "cancelled" if cancelled else "fatal" if fatal else "recoverable"
    word = f"= {tag}" if error is None else f"! {kind}: {_shown(f'{type(error).__name__}: {error}')}{tag}"
    with interrupts_held():
        while True:
            published = error is not None and publish_failure(error, f"phase {phase}")
            words = _round(word, phase)
            if published:
                withdraw_failure()
            if error is None or all(said.endswith(tag) for said in words):
                break
        failed = {rank: said for rank, said in zip(participants(), words, strict=True)
                  if said != f"= {tag}"}
        if not failed:
            return None

        def severity(said: str) -> int:
            """0 for a cancellation, 1 for another failure that ends every rank, 2 for one they go on past."""
            if said.startswith("! cancelled: "):
                return 0
            return 1 if not said.endswith(tag) or said.startswith("! fatal: ") else 2

        # The failure every rank names: the first cancelled, else the first fatal one, else the first.
        rank = min(failed, key=lambda held: (severity(failed[held]), held))
        ending, named = severity(failed[rank]) < 2, failed[rank][2:].removesuffix(tag)
        if severity(failed[rank]) == 0 and not cancelled:
            stop = PeerCancelled(f"Process phase {phase} was cancelled on rank {rank}: {named}", phase=phase,
                                 rank=rank)
            # Heard as every process took this round (`HEARD`): an enclosing agreement it unwinds through
            # takes no round of its own, which the cancelled process skips (`_unheard`; row 17461's review).
            vars(stop)[HEARD] = participants()
            if error is not None:
                raise stop from error
            raise stop
        peer = PeerFailure(f"Process phase {phase} failed on rank {rank}: {named}", phase=phase, rank=rank)
        if error is not None and (fatal or ending):
            if not fatal:
                error.add_note(peer.args[0])
            vars(error)[HEARD] = participants()
            raise error
        if ending:
            raise peer
        return error if isinstance(error, Exception) else peer


def _agree(phase: str, error: BaseException | None, word: str) -> list[str]:
    """Every rank's `word`, in rank order, once no rank failed at `phase`.

    A rank that failed passes its error instead, and every rank raises: that
    one its own error, noted with the first failure, the others a
    RuntimeError naming it. Its published failure (`publish_failure`) is
    withdrawn once every rank has met the agreement.
    """
    word = f"= {word}" if error is None else f"! {_shown(f'{type(error).__name__}: {error}')}"
    with interrupts_held():
        published = error is not None and publish_failure(error, f"phase {phase}")
        words = _round(word, phase)
        failed = [rank for rank, said in enumerate(words) if said.startswith("!")]
        if not failed:
            return [said[2:] for said in words]
        if published:
            withdraw_failure()
        first = participants()[failed[0]]
        context = f"Process phase {phase} failed on rank {first}: {words[failed[0]][2:]}"
        if error is not None:
            error.add_note(context)
            vars(error)[HEARD] = participants()
            raise error
        raise PeerFailure(context, phase=phase, rank=first)


def _round(word: str, phase: str) -> list[str]:
    """Every rank's `word` for one agreement at `phase`, in rank order.

    The ranks meet on the host, at the coordination service: each writes its
    word, meets the service's barrier, reads every rank's and meets a second
    barrier once it has. Process 0 hosts the service, and a process 0 that
    raised at once after reading, as a refusal does, would take the service
    down under a peer still reading. A rank still busy on its host keeps the
    others waiting there rather than inside an execution, which the pool's
    bound (`dew.training.runtime.EXECUTION_TIMEOUT`) would end, and no device
    computation runs, so a round costs a few round trips to process 0 at any
    pool size (`docs/performance.md`). A round is the next of the thread's
    stream (`agreeing_apart`), its number and its place in the service the
    stream's own.

    Its caller holds interrupts (`interrupts_held`) from before it to past what
    it does with the words (`_agree`, `agreed_outcome`, `agreed_same`; a
    barrier's wait, in jaxlib, lets none land anyway). One landing between the
    two barriers would leave the others at the second while this rank went on
    to the next round, and one landing before a peer's failure is read would
    have this rank take a round its peers, unwinding, never come to.
    """
    client, ranks = _client(), participants()
    directory, patience = f"dew/agreement/{_place()}", int(_patience_seconds * 1000)
    client.key_value_set(f"{directory}/{jax.process_index()}", word)
    with _watched(directory, phase):
        client.wait_at_barrier(directory, patience, ranks)
    said = dict(client.key_value_dir_get(directory))
    client.wait_at_barrier(f"{directory}/read", patience, ranks)
    _forgotten(directory)
    return [said[f"{directory}/{index}"] for index in ranks]


def _forgotten(key: str) -> None:
    """Have the first participant delete `key` after every reader has finished."""
    if jax.process_index() == participants()[0]:
        try:
            _client().key_value_delete(key)
        except jax.errors.JaxRuntimeError as refused:
            _log.warning("the coordination service keeps %s, which every process has read: %s", key,
                         str(refused))


FAILURE_DIRECTORY = "dew/failure/"
FAILURE_KEY = FAILURE_DIRECTORY + "published"
"""The coordination-service key a failing process writes its error under."""

FAILURE_GRACE_SECONDS = 60.0
"""How long a published failure may go unheard before every process ends."""

FAILURE_POLL_SECONDS = 5.0
"""How often a pool's failure watch reads the coordination service."""

LEFT_DIRECTORY = "dew/left/"
"""Where each process, leaving the program on an error it has printed, says so under its rank
(`end_pool_on_failure`)."""

LEAVING_SECONDS = 10.0
"""How long a process leaving on a failure its pool heard at an agreement waits for the others, which leave on
that failure too, to print theirs and say so (`LEFT_DIRECTORY`)."""


WATCHED_SECONDS = (60.0, 300.0, 1800.0, 3600.0)
"""How long a rank has waited at an agreement each time it says which ranks have not reached it (`_watched`):
a minute, five, thirty, an hour, then each hour after; `DEW_AGREEMENT_WARN_SECONDS` (its waits,
comma-separated seconds, the last repeated) states others (`watched_seconds`)."""


def watched_seconds() -> tuple[float, ...]:
    """The waits a rank warns at (`WATCHED_SECONDS`), as `DEW_AGREEMENT_WARN_SECONDS` states them where it
    does, read as a wait begins. A statement of no positive finite waits, in increasing order, is refused."""
    stated = _environment.read("DEW_AGREEMENT_WARN_SECONDS")
    if stated is None:
        return WATCHED_SECONDS
    try:
        waits = tuple(float(part) for part in stated.split(","))
    except ValueError:
        waits = ()
    if not waits or not all(0 < wait < float("inf") for wait in waits) or list(waits) != sorted(set(waits)):
        raise ValueError(f"DEW_AGREEMENT_WARN_SECONDS states increasing positive seconds, comma-separated, "
                         f"not {stated!r}")
    return waits


class _Wait(NamedTuple):
    """A thread's wait at an agreement (`_watched`): its directory, its phase, when it began, the waits still
    to warn at and the wait each warning after them is apart (the last stated)."""

    directory: str
    ranks: tuple[int, ...]
    phase: str
    began: float
    marks: list[float]
    step: float


_waiting: dict[int, _Wait] = {}
"""The agreements this process's threads wait at, by thread (`_watched`)."""
_watching = threading.Condition()
_watcher: list[threading.Thread] = []
_stopped = threading.Event()
"""Set as the program ends, before jax's clients close (`stop_at_exit`): the watcher reads no more."""
WATCH_READ_MS = 100
"""How long the watcher's read of one rank's word waits (`_watch`): each read ends within it, so an exit,
which waits up to five seconds for the watcher, finds it out of jaxlib after at most one."""


@contextlib.contextmanager
def _watched(directory: str, phase: str) -> Iterator[None]:
    """The block a rank waits for every rank's word at `directory` in, the agreement at `phase`: once it has
    waited each of its waits (`watched_seconds`), it warns which ranks have stated none yet, read off the
    coordination service by one watcher thread beside the wait, so a rank stalled elsewhere (inside a compile
    its peers never enter, a hung read) is named while its peers wait for it, a few times a day, where they
    waited silent up to the agreement's patience (row 16011). A wait that ends before its first wait reads
    nothing. The watcher ends with the program (`stop_at_exit`), and starts again in a child a fork left
    without it."""
    with _watching:
        waits = watched_seconds()
        _waiting[threading.get_ident()] = _Wait(
            directory, participants(), phase, time.monotonic(), list(waits), waits[-1])
        if not (_watcher and _watcher[0].is_alive()) and not _stopped.is_set():
            watcher = threading.Thread(target=_watch, name="agreement watcher", daemon=True)
            _watcher[:] = [watcher]
            watcher.start()
            # Its reads are milliseconds where the service answers; the bound is for one that stopped.
            stop_at_exit(watcher, _stop_watching, timeout=5.0)
        _watching.notify()
    try:
        yield
    finally:
        with _watching:
            del _waiting[threading.get_ident()]


def _stop_watching() -> None:
    """End the watcher (`_watch`) at its next turn."""
    with _watching:
        _stopped.set()
        _watching.notify_all()


def _watch() -> None:
    """Warn of each wait past its next mark (`_watched`), sleeping until the soonest mark, until the program
    ends (`_stopped`), which it reads before each read of a rank's word, each bounded (`WATCH_READ_MS`). A
    wait is warned of only where it still waits once its ranks are read, and only of the ranks whose word it
    did not find; the watcher goes on whatever a read meets."""
    while True:
        with _watching:
            if _stopped.is_set():
                return
            now = time.monotonic()
            due = [(thread, wait) for thread, wait in _waiting.items() if now - wait.began >= wait.marks[0]]
            for _, wait in due:
                passed = wait.marks.pop(0)
                if not wait.marks:
                    wait.marks.append(passed + wait.step)
            soonest = min((wait.began + wait.marks[0] for wait in _waiting.values()), default=None)
            if not due:
                _watching.wait(None if soonest is None else max(soonest - now, 0.0))
                continue
        for thread, wait in due:
            silent = []
            for rank in wait.ranks:
                # The pool's coordination service is read while it is up and the program goes on.
                if _stopped.is_set() or not jax.distributed.is_initialized():
                    return
                try:
                    _client().blocking_key_value_get(f"{wait.directory}/{rank}", WATCH_READ_MS)
                except jax.errors.JaxRuntimeError:  # its word not there within the read, or the service gone
                    silent.append(rank)
            with _watching:
                # An agreement that completed while it was read (its directory then deleted) says nothing.
                live = _waiting.get(thread) is wait and not _stopped.is_set()
            if live and silent:
                _log.warning("rank %d has waited %.0f s at the agreement on %s for ranks %s",
                             jax.process_index(), time.monotonic() - wait.began, wait.phase, silent)


def _distributed() -> State:
    """jax.distributed's state in this process: its client, the pool's size
    as it formed and its preemption service.

    JAX exports whether the pool formed (`jax.distributed.is_initialized`)
    and none of the rest; its own multihost_utils and orbax read this
    object, and Dew reads it here alone. orbax names no public accessor
    (`orbax.checkpoint.multihost`, once imported, has none), and a jax that
    keeps the state elsewhere is refused, naming its version, not read wrong.
    """
    try:
        from jax._src.distributed import global_state
    except ImportError as error:
        raise RuntimeError(f"jax {jax.__version__} keeps no jax.distributed state where Dew reads "
                           "its pool; install the jax release dewml requires") from error
    return global_state


def _client():
    """The pool's jax.distributed client."""
    client = _distributed().client
    if client is None:
        raise RuntimeError("this process is in no pool: jax.distributed.initialize has not run")
    return client


def pool_size() -> int:
    """The processes of this process's pool as it formed, read without
    opening the backend, which jax.process_count() would open."""
    return _distributed().num_processes


def preemption_service() -> bool:
    """Whether the pool runs jax's preemption service
    (jax_enable_preemption_service)."""
    return _distributed().preemption_sync_manager is not None


def this_process() -> str:
    """This process as `host:pid`, named without the backend, which may be
    the thing that failed or be opening in another thread."""
    return f"{socket.gethostname()}:{os.getpid()}"


def publish_failure(error: BaseException, where: str) -> bool:
    """Write this process's failure where every process's watch sees it.

    Returns False when another failure is already there: the first stands.
    """
    text = f"{os.urandom(4).hex()} {this_process()} failed in {where}: "
    try:
        _client().key_value_set(FAILURE_KEY, (text + f"{type(error).__name__}: {error}")[:2048])
    except jax.errors.JaxRuntimeError:  # the key exists: a failure is already published
        return False
    return True


def withdraw_failure() -> bool:
    """Remove the published failure once the pool has heard it at an agreement; False where the service
    holds it no more, process 0 having ended with the agreement's refusal and taken the service with it,
    so no watch can read it either."""
    try:
        _client().key_value_delete(FAILURE_KEY)
    except jax.errors.JaxRuntimeError:
        return False
    return True


HEARD = "dew_pool_heard"
"""The mark an error this process raised at an agreement its peers heard carries (`_agree`, in its
`__dict__`), which leaving the program on it (`end_pool_on_failure`) reads to publish it no more: the pool
knows it, and its service may be gone. On the error itself, so no list keeps errors and their tracebacks
alive."""


def stop_at_exit(thread: threading.Thread, stop: Callable[[], None], *,
                 timeout: float | None) -> Callable[[], None]:
    """End `thread` before Python finalizes, and return what withdraws that.

    A thread still inside jaxlib when Python finalizes is ended with
    pthread_exit (CPython before 3.14), and the unwind through jaxlib's C++
    GIL guard aborts a finished program with SIGABRT. The handler calls
    `stop` and waits up to `timeout` seconds, or until the thread ends where
    it is None, as for a thread that `stop` ends only once its device work
    returns; atexit runs it before jax's own, registered earlier, so jax's
    clients are still open.
    """

    def finish() -> None:
        try:
            stop()
        finally:
            thread.join(timeout)

    atexit.register(finish)
    return lambda: atexit.unregister(finish)


def _in_each_forked_child(anew: Callable[[], None]) -> None:
    """`anew`, which makes a state of the parent's afresh, run in each child this process forks, where
    processes fork: Windows' `os` registers nothing at fork, and a process there, which forks none, imports
    this module as any other does (Dew's kernels and its programs among its importers)."""
    if hasattr(os, "register_at_fork"):
        os.register_at_fork(after_in_child=anew)


_WORKING: dict[Callable[[], None], threading.Thread] = {}
"""What waits for each thread whose work the program's end waits for (`begun_behind`), beside the thread, in
the order begun."""
_in_each_forked_child(_WORKING.clear)  # A child has none of its parent's threads.


def _wait_for_work() -> None:
    """Wait for each thread of `_WORKING` (`_drained`), interrupts held for the whole wait (`interrupts_held`)
    and handed on once no work is left: the process's end has to wait for every one, and a thread it let go
    would run on into its teardown. One landing before the hold takes hold leaves every thread registered,
    for the next of the hooks that call this to wait for."""
    with interrupts_held():
        _drained()


def _drained() -> None:
    """Wait for each thread of `_WORKING`, the last asked first, every one even where a wait raises, the first
    such failure raised once none is left: each thread withdraws its own as it ends."""
    failed: BaseException | None = None
    while True:
        # As they are now, read while no work begins (`_BEGINNING`), and waited for past it.
        with _BEGINNING:
            waits = list(_WORKING)
        if not waits:
            break
        try:
            waits[-1]()
        except BaseException as error:
            failed = failed or error
    if failed is not None:
        raise failed


# Python calls these hooks as its main thread ends, the last registered first, before it waits for the threads
# the program left running and long before atexit's. Importing `concurrent.futures.thread` registered the one
# that closes every thread pool of the process to more work, so this one, registered after it, runs while the
# work it waits for still has the pools it compiles on.
vars(threading)["_register_atexit"](_wait_for_work)
# And for what those threads began since: registered as this module is read, it runs after an engine's stop.
atexit.register(_wait_for_work)


def begun_behind(run: Callable[[], None], *, name: str, waiting: Callable[[], None]) -> threading.Thread:
    """`run` begun on a thread of its own `name`d so, whose work ends by itself and nothing stops, a compile
    inside jaxlib (`stop_at_exit` says why none may be left there): the program's end waits for it, calling
    `waiting` as it begins to, before Python closes the process's thread pools, which that work may use
    (`_wait_for_work`); a test file's release waits for it too (`work_held`). It withdraws itself as it
    ends, and is registered once started, never while a release holds work (`_BEGINNING`), so every thread a
    wait finds has started. Its start is settled under `_BEGINNING` and read there, so the release that lets
    the thread read it is the only signal between them, and the start runs with interrupts held
    (`interrupts_held`), so none lands between its thread's start and its registration: a start that raised
    leaves it unregistered, ending without running `run`, as a thread that never started does."""
    started = False

    def work() -> None:
        with _BEGINNING:
            settled = started
        try:
            if settled:
                run()
        finally:
            _WORKING.pop(finish, None)

    thread = threading.Thread(target=work, name=name, daemon=True)

    def finish() -> None:
        try:
            waiting()
        finally:
            thread.join()

    with interrupts_held(), _BEGINNING:
        thread.start()
        _WORKING[finish] = thread
        started = True
    return thread


@contextlib.contextmanager
def interrupts_held() -> Iterator[None]:
    """Within the block, no interrupt lands on this thread: on the main thread, where Python runs a signal's
    handler, the interrupt's (SIGINT's: Python's `KeyboardInterrupt`, or the one the program set) is set
    aside for one that keeps what arrives, and handed what arrived as the block ends, as if it had landed
    there; elsewhere none lands, nor where the program set no handler of Python's. So what a block publishes
    for another thread and what it starts to end that (a count's future and its thread,
    `dew.telemetry.instrumentation.counting`; a rung record's pending write and what writes it,
    `dew.training.rungs.kept_counted`; a thread's start and its registration, `begun_behind`) stands whole
    or not at all, never a future nothing ends or a wait nothing wakes. A lock the main thread takes with
    `with` is taken so too (`_BEGINNING`, a rung record's `_WRITING_HELD`): from Python 3.14 the statement
    calls the lock's `__enter__` as a call, past which Python runs a signal's handler before the block's exit
    is armed, and an interrupt landing there leaves the lock held for ever. A block inside another keeps what
    arrives for the outer one, the holds' one handler (`_Interrupts`) routing it."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    standing = signal.getsignal(signal.SIGINT)
    if isinstance(standing, _Interrupts):
        interrupts, outermost = standing, False
    elif callable(standing):
        # One handler for every hold, the outermost's: an inner hold, and a block it lets interrupts into
        # (`interrupts_let`), only switches what it does, never the handler itself.
        interrupts, outermost = _Interrupts(standing), True
    else:
        yield
        return
    hold, heard = _Hold(), None
    try:
        interrupts.holds.append(hold)
        if outermost:
            signal.signal(signal.SIGINT, interrupts)
        yield
    except BaseException as failure:
        heard = vars(failure).get(HEARD)
        raise
    finally:
        try:
            if outermost:
                # The program's handler put back while this hold still keeps what arrives: CPython runs one
                # pending as a handler changes by the handler it replaces, which keeps it here. Put back, the
                # holds' handler is held by this call alone, and the program's handler by it, however the
                # rest of this ends.
                signal.signal(signal.SIGINT, interrupts.program)
        finally:
            if hold in interrupts.holds:
                interrupts.holds.remove(hold)
        # Handed on past the hold: to the enclosing one, or to the program's handler, back in its place.
        if hold.arrived:
            try:
                (interrupts.program if outermost else interrupts)(signal.SIGINT, hold.arrived[0])
            except BaseException as landed:
                # Over a failure the pool heard, heard with it: the others unwind it as this rank does its
                # interrupt, and meet it at no further agreement (`_unheard`).
                if heard is not None:
                    vars(landed)[HEARD] = heard
                raise


def interrupts_let[T](work: Callable[[], T]) -> T:
    """`work()`, called within a block the innermost hold encloses (`interrupts_held`), interrupts landing in
    it as they would outside it, handed to the handler the holds set aside, what any of them kept before it
    among them as it begins, and held again as its call returns or raises: the hold's one handler switched,
    never swapped. So an operation that owns what it begins (a build's drain, `StepCompiler.kept_after` of
    `dew.training.compiler`) holds interrupts from before it begins anything and lets them in for its work
    alone: one lands in the work, or past the drain, never between, where it would leave the work to the
    next operation's drain. A call, not a block: a block's exit is a call of its own, as it begins one
    landing still let in, raised there before the block's own code runs again (row 20855: a generator's
    block, its exit begun, skipped its drain, and the interrupt's traceback kept the suspended drain)."""
    main = threading.current_thread() is threading.main_thread()
    standing = signal.getsignal(signal.SIGINT) if main else None
    if not isinstance(standing, _Interrupts) or not standing.holds or standing.firm:
        return work()
    hold = standing.holds[-1]
    # An attribute's read and store call nothing, so no interrupt lands before the protected call begins.
    # A let within another's work on the same hold (a fit's start inside its loop's) leaves it letting them in
    # as it found it: one ending it held, and a later step's interrupt waited for the next let or the fit's
    # end (the review of row 20855's landing).
    was, hold.forwarding = hold.forwarding, True
    try:
        # What any enclosing hold kept lands here, the first point any of them lets one in, as one arriving
        # now would: kept by the outer one alone, it waited for it to end, the work blocked till then (the
        # review of row 20854's head: a compile interrupted as it took its slot waited for another's).
        if arrived := [frame for each in standing.holds for frame in each.arrived]:
            for each in standing.holds:
                each.arrived.clear()
            standing.program(signal.SIGINT, arrived[0])
        return work()
    finally:
        hold.forwarding = was


def interrupts_let_within[T](context: contextlib.AbstractContextManager[None],
                             work: Callable[[], T]) -> T:
    """`work()` within `context`, entered and left with interrupts held, so none leaves this thread in a
    context half set or half put back; one landing in `work` lands as it would around the call: let in, or
    kept where an enclosing hold keeps it. A call, not a block, as `interrupts_let` is."""
    around = _innermost_hold()
    kept = around is not None and not around.forwarding
    with interrupts_held(), context:
        return work() if kept else interrupts_let(work)


@interrupts_held()
def admitting[T](phase: str, placed, work: Callable[[Callable[[], None]], T]) -> T:
    """`work(admitted)`, work each rank begins on its own (reads, checks) and goes on with as a collective, a
    read onto where `placed`'s leaves are placed: it calls `admitted` between the two, where the outcome of
    the first is agreed (`agreed`), once, by every rank that holds a device of them (`placed_on`), so none
    enters the collective past another's failure; one that never calls it agrees as it ends. A tree placed on
    one rank's devices, or on none, agrees nothing.

    A call, which owns its agreement: interrupts are held through it, let in for the first part alone
    (`interrupts_let`) and kept from the agreement to its end (`_Hold.firm`). One landing before the
    agreement is this rank's failure, told there; one landing later is handed on once this rank has done
    with the others what it told them it would, never between, which would leave them waiting in the
    collective, or for a word this rank never gives. One rank's work lets them in throughout."""
    ranks, hold = placed_on(placed), _innermost_hold()
    pending = len(ranks) > 1

    def agree(error: BaseException | None = None) -> None:
        nonlocal pending
        if pending:
            # A store calls nothing, so none lands between it and the agreement.
            if hold is not None:
                hold.firm = True
            pending = False
            with within(ranks):
                agree_process_phase(None if error is None else _unheard(error), phase=phase)

    try:
        done = interrupts_let(lambda: work(agree))
    except BaseException as failure:
        agree(failure)
        raise
    agree()
    return done


class _Interrupts:
    """SIGINT's handler while any hold stands (`interrupts_held`), the holds' own, owning the program's
    handler it stands in for and the holds, the innermost last: an interrupt is kept by the innermost hold,
    or handed to the program's handler where the innermost lets them in (`interrupts_let`). Nothing else
    holds it, so the program's handler is let go with it once put back."""

    def __init__(self, program: Callable[[int, types.FrameType | None], None]):
        self.program = program
        self.holds: list[_Hold] = []

    @property
    def firm(self) -> bool:
        """Whether any hold keeps what arrives whatever a call within it lets in (`_Hold.firm`)."""
        return any(hold.firm for hold in self.holds)

    def __call__(self, number: int, frame: types.FrameType | None) -> None:
        if self.holds and (self.firm or not self.holds[-1].forwarding):
            self.holds[-1].arrived.append(frame)
        else:
            self.program(number, frame)


@dataclasses.dataclass(eq=False)
class _Hold:
    """An interrupt hold of the main thread's (`interrupts_held`): the frames the interrupts it kept arrived
    in, whether a block within it lets them in (`interrupts_let`), and whether it is `firm`: keeping them to
    its end whatever a call within it lets in, a compile's among them (`admitting`, past its agreement)."""

    arrived: list[types.FrameType | None] = dataclasses.field(default_factory=list)
    forwarding: bool = False
    firm: bool = False


def _innermost_hold() -> _Hold | None:
    """The main thread's innermost hold (`interrupts_held`), None on another thread or where none stands."""
    if threading.current_thread() is not threading.main_thread():
        return None
    standing = signal.getsignal(signal.SIGINT)
    return standing.holds[-1] if isinstance(standing, _Interrupts) and standing.holds else None


class Produced[T](concurrent.futures.Future[T]):
    """A future work on another thread ends (`produced`, a count's, a write's, a compile's) and the main
    thread may read: each of its calls safe as an interrupt lands (`interrupts_held`), and its end noticed
    whatever its callbacks do.

    Each call of a reader's taking the future's condition takes it with interrupts held, as a producer on
    the main thread ends one (`settled`, or under a hold of its own): from Python 3.14 a `with`
    statement's lock is taken by a call past which Python runs a signal's handler before the block's exit is
    armed, and one landing there leaves the condition taken, so the thread ending the future, and the
    process's end with it, waits for ever. A wait for its end (`ended`, `result`, `exception`) waits on a
    gate of its own, an interrupt landing in it as in any other wait, the gates let go by the future's first
    callback, registered as it is made, before anything else can register one (`_End`): a callback
    registered before a wait, waiting itself on what the waiting thread does next, holds no wait (row
    20857: a gate registered at the wait, after such a callback, was never let go)."""

    def __init__(self) -> None:
        super().__init__()
        self._end = _End()
        with interrupts_held():
            super().add_done_callback(self._end.ended)

    def ended(self, timeout: float | None = None) -> bool:
        """Wait for its end, or `timeout` seconds; whether it has ended."""
        return self._end.waited(timeout)

    def result(self, timeout: float | None = None) -> T:
        self.ended(timeout)
        with interrupts_held():
            return super().result(0)

    def exception(self, timeout: float | None = None) -> BaseException | None:
        self.ended(timeout)
        with interrupts_held():
            return super().exception(0)

    def done(self) -> bool:
        with interrupts_held():
            return super().done()

    def running(self) -> bool:
        with interrupts_held():
            return super().running()

    def cancelled(self) -> bool:
        with interrupts_held():
            return super().cancelled()

    def cancel(self) -> bool:
        with interrupts_held():
            return super().cancel()

    def add_done_callback(self, fn) -> None:
        with interrupts_held():
            super().add_done_callback(fn)

    @classmethod
    def started(cls) -> Produced[T]:
        """One running as its readers take it, so none cancels the work the others wait for."""
        made = cls()
        with interrupts_held():
            made.set_running_or_notify_cancel()
        return made

    @classmethod
    def settled(cls, value: T) -> Produced[T]:
        """One already ended with `value`."""
        made = cls.started()
        with interrupts_held():
            made.set_result(value)
        return made


class _End:
    """Whether a future has ended (`Produced`), and the gate of each wait for it, let go as it ends."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.done = False
        self.gates: list[threading.Lock] = []

    def ended(self, _: concurrent.futures.Future) -> None:
        with interrupts_held(), self.lock:
            self.done = True
            gates, self.gates = self.gates, []
        for gate in gates:
            gate.release()

    def waited(self, timeout: float | None) -> bool:
        """Wait on a gate of this wait's own until the future ends, or `timeout` seconds; whether it ended. A
        wait an interrupt or the time ends leaves its gate to the end, which lets it go unread."""
        gate = threading.Lock()
        gate.acquire()
        with interrupts_held(), self.lock:
            if self.done:
                return True
            self.gates.append(gate)
        return gate.acquire(timeout=-1 if timeout is None else timeout)


def produced[T](pool: concurrent.futures.Executor, work: Callable[[], T]) -> Produced[T]:
    """`work()` run by `pool`, its outcome its future's (`Produced`), which a reader on the main thread waits
    on as an interrupt lands, a cancel before it runs never running it; submitted with interrupts held, as
    the pool takes its lock by a `with` statement, so none leaves it taken. A submission the pool refuses
    ends the future with its refusal, then raises it; one it took is its worker's alone to end."""
    made: Produced[T] = Produced()

    def run() -> None:
        if not made.set_running_or_notify_cancel():
            return
        try:
            outcome = work()
        except BaseException as error:
            made.set_exception(error)
        else:
            made.set_result(outcome)

    with interrupts_held():
        # Within the hold, what the except takes is the pool's refusal alone: an interrupt arriving meanwhile
        # is handed on past it, the work submitted then the pool's to end.
        try:
            pool.submit(run)
        except BaseException as refused:
            made.set_running_or_notify_cancel()
            made.set_exception(refused)
            raise
    return made


_BEGINNING = threading.Lock()
"""Held while work begins behind (`begun_behind`) and while a release holds it (`work_held`)."""


def _begin_anew() -> None:
    """A forked child's own `_BEGINNING`: one its parent's other thread held as it forked stays held in the
    child, whose first `begun_behind` would wait for ever."""
    global _BEGINNING
    _BEGINNING = threading.Lock()


_in_each_forked_child(_begin_anew)


def work_finished() -> None:
    """Wait for every thread the program's end would (`begun_behind`), the last begun first, those begun
    meanwhile among them, without the notice each gives there."""
    # As they are now, as `_wait_for_work` takes them, each joined past `_BEGINNING`, where it withdraws its
    # own as it ends: a wait an interrupt ends leaves it for the program's end to wait for.
    while True:
        with interrupts_held(), _BEGINNING:
            if not (threads := list(_WORKING.values())):
                return
        threads[-1].join()


@contextlib.contextmanager
def work_held() -> Iterator[None]:
    """Within the block, no work runs behind: what had begun has ended (`work_finished`) and none begins until
    the block ends (`begun_behind` waits for it). A test file's release of what JAX holds
    (`jax.clear_caches`), which such work still tracing adds to as it walks it ("dictionary changed size
    during iteration"). Never joined while held: work that begins more as it ends is waited for first. Taken
    with interrupts held (`interrupts_held`), so none leaves it taken past the block."""
    held = False
    try:
        while not held:
            work_finished()
            with interrupts_held():
                _BEGINNING.acquire()
                held = not _WORKING
                if not held:
                    _BEGINNING.release()
        yield
    finally:
        if held:
            _BEGINNING.release()


def end_pool_on_failure(grace: float | None = None) -> None:
    """End this process when a failure goes unheard, or when it fails itself.

    A process that raises past its program, or meets a peer's failure it
    cannot hear, would otherwise hang in a collective no GPU backend times
    out, or in jax.distributed's 300 s shutdown barrier. So an uncaught
    exception prints, publishes and leaves at once, and a watch thread ends
    the process `grace` seconds (`FAILURE_GRACE_SECONDS` as it is at the
    call, by default) after any published failure no agreement withdrew;
    `dew launch`, srun and a pod's scheduler then stop the rest. A process
    leaving on a failure the pool heard at an agreement, which every process
    leaves on, leaves once the others have printed theirs (`_left`).

    It needs only the coordination service, so it goes in before the backend
    opens, and its watch ends with the program (`stop_at_exit`).
    """
    grace = FAILURE_GRACE_SECONDS if grace is None else grace
    previous = sys.excepthook
    client = _client()

    def leave(kind: type[BaseException], value: BaseException,
              trace: types.TracebackType | None) -> None:
        previous(kind, value, trace)
        # An error an agreement's peers heard (`HEARD`) ends them already, and its service may be gone.
        if not vars(value).get(HEARD):
            publish_failure(value, "the program")
        sys.stdout.flush()
        sys.stderr.flush()
        _left(client, heard=_heard(value))
        os._exit(130 if issubclass(kind, KeyboardInterrupt) else 1)

    def published() -> str | None:
        # A directory read finds nothing without an error, where reading the
        # key alone raises every time no failure is there.
        return dict(client.key_value_dir_get(FAILURE_DIRECTORY)).get(FAILURE_KEY)

    stop = threading.Event()

    def watch() -> None:
        while not stop.wait(FAILURE_POLL_SECONDS):
            try:
                seen = published()
                if seen is None:
                    continue
                if stop.wait(grace):
                    return
                if published() != seen:  # an agreement heard and withdrew it
                    continue
            except jax.errors.JaxRuntimeError:  # the pool's coordination service is gone
                continue
            sys.stderr.write(f"{seen.split(' ', 1)[1]}\nNo agreement heard that failure in "
                             f"{grace:.0f} s, so this process waits in a collective that will "
                             f"not complete; {this_process()} ends.\n")
            sys.stderr.flush()
            os._exit(1)

    watcher = threading.Thread(target=watch, name="dew-failure-watch", daemon=True)
    sys.excepthook = leave
    watcher.start()
    # Every client leaves the pool's service in jax's exit handler, after this
    # one, so the service still answers a read under way within milliseconds.
    # The bound only keeps an exit from waiting on a service that stopped
    # answering.
    stop_at_exit(watcher, stop.set, timeout=5.0)


def _left(client, *, heard: bool) -> None:
    """Say that this process, leaving the program on an error it has printed, has left (`LEFT_DIRECTORY`);
    leaving on one its pool heard at an agreement (`heard`), which every process took and so leaves on too,
    wait up to `LEAVING_SECONDS` for every other to have said so first. A process that left before the rest
    had printed theirs would end them: process 0 holds the pool's coordination service, and a process that
    outlives it is ended by its coordination agent wherever it is, as one still withdrawing its published
    failure at the agreement was, before it printed its own error; and any process's exit has `dew launch`,
    srun or a pod's scheduler stop the others, by a SIGTERM that ends a pool running no preemption service."""
    state = _distributed()
    with contextlib.suppress(jax.errors.JaxRuntimeError):  # the service gone: no process left to wait for it
        client.key_value_set(f"{LEFT_DIRECTORY}{state.process_id}", "")
    if not heard:
        return
    deadline = time.monotonic() + LEAVING_SECONDS
    silent = [rank for rank in range(state.num_processes) if rank != state.process_id]
    # A read that ends unsaid ends the wait: a process that caught the failure, or died.
    with contextlib.suppress(jax.errors.JaxRuntimeError):
        while silent and (remaining := deadline - time.monotonic()) > 0:
            client.blocking_key_value_get(f"{LEFT_DIRECTORY}{silent[0]}", max(int(remaining * 1000), 1))
            del silent[0]
    if not silent or state.process_id:
        # Process 0 alone names the silent: the service is its own, where another's read may meet it gone.
        return
    # The wait is over: one read names the peers still unsaid, with no call that waits.
    with contextlib.suppress(jax.errors.JaxRuntimeError):
        said = dict(client.key_value_dir_get(LEFT_DIRECTORY))
        silent = [peer for peer in silent if f"{LEFT_DIRECTORY}{peer}" not in said]
    if silent:
        sys.stderr.write(f"ranks {silent} did not leave on the failure within {LEAVING_SECONDS:.0f} s; "
                         "process 0 leaves, ending the pool's coordination service\n")
        sys.stderr.flush()
