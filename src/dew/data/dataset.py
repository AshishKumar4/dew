"""The compiled `Loader`, shared reader partitions and checkpoint contracts.

Every stream is opened for a `DataPartition`, the share of each global batch
its reader reads. The trainer gets it from the mesh (`DataPartition.of`),
because processes that a pipeline or a split sequence spans hold the same rows
and so read the same share. A loader reads the share it is given and nothing
else.

An indexed global order resumes from a record count across process counts.
Unknown-length, rejecting and token-budget orders instead save Grain's
per-share state and refuse changed topology before a reader opens.
"""

from __future__ import annotations

import abc
import base64
import bisect
import contextlib
import dataclasses
import functools
import itertools
import json
import logging
import math
import statistics
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Literal,
    NamedTuple,
    Protocol,
    TypeGuard,
    overload,
    runtime_checkable,
)

import grain.python as pygrain
import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

from dew import _cgroups as cgroups, _pool, _position
from dew._records import boolean, integer, json_value, listed, record, strings
from dew.batch import DRAWS, EXAMPLES_CONSUMED, PHASE, VALID_ROWS, Batch, Draws, Phase, padded_rows
from dew.data.explained import Sized, TrainingRead, explained
from dew.data.staging import PhaseStaging, Ramp, Stage, Tail, records_through, stages_from, steps_through
from dew.data.tokens import column_dtype, concatenate_columns
from dew.data.workers import WORKER_PROCESS_BYTES, worker_start
from dew.mesh import LayoutRefused, batch_axes
from dew.registry import from_record, to_record

_log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from dew.data.mixing import CorpusCounts, Left, _Frontier
    from dew.data.pipeline import DeviceStep
    from dew.data.plan import DataResume, Plan


@dataclasses.dataclass(frozen=True)
class DataPartition:
    """The share of every global batch a reader reads: the `index`th of `count` equal, disjoint shares.

    A loader cuts its record order as `index :: count`, so the shares of
    global batch k together hold the same records at every count, and a record
    count marks the same place in the stream whatever the count. The trainer
    gets the share a process reads from the mesh (`DataPartition.of`).
    Processes whose devices hold the same rows read the same share, because
    the axes between them split a sequence or hold a pipeline's stages, not
    rows. `DataPartition()` is a single reader of every row, which is what a
    single process reads.
    """

    index: int = 0
    count: int = 1
    readers: int = 1
    """The number of processes that read this share.

    Each reads the same records. A source whose rows can differ between reads
    of one share, such as a network fetch that drops failed records, must
    either refuse more than one reader or read on the first reader alone and
    send its batch to the others (`dew.distributed.batches.first_reader_batch`).
    """
    reader: int = 0
    """This process's place among the share's readers, in process order (0 for the first)."""
    row_multiple: int = 1
    """Number of distinct row shards this reader feeds within its host."""
    window: int = 1
    """The steps an update pools (`Trainer`'s accumulation): a batch ramp changes stage only where an
    update begins (`Ramp.stages`). It cuts the stream into steps and names no data, so it is no part
    of what a share reads."""
    step: float | None = None
    """The seconds a step of the run reading the share takes, which keeps its automatic workers to as many
    as keep up with it (`Loading.kept_up`): `math.inf` where the run has not timed its step yet, which starts
    one; None where no step reads it, sized as automatic loading measured the read alone. Like `window`, no
    part of what a share reads."""
    ramp: tuple[Stage, ...] = ()
    """The batches a batch ramp steps the read's order by (`dew.data.ramp.ramped`), each from the record of
    the order it begins at (`stages_from`; a run of phases', the run's records, each phase stepping by its
    own, `PhasedStream`); none where every step is its batch. A balance deals each step the run takes
    (`dew.data.balance.Dealing`), so the rows of every step are one set over any shares or row shards."""

    def __post_init__(self):
        if self.window < 1:
            raise ValueError(f"a data partition's window is the steps an update pools, at least 1; got "
                             f"{self.window}")
        if self.step is not None and not self.step > 0:
            raise ValueError(f"a data partition's step is the seconds a step takes, more than 0; got "
                             f"{self.step}")
        if not 0 <= self.index < self.count or not 0 <= self.reader < self.readers:
            raise ValueError(
                f"a data partition is share index of count, 0 <= index < count, read "
                f"by one or more readers, of which this is reader 0 <= reader < readers; "
                f"got index {self.index} of {self.count} read by {self.readers}, reader "
                f"{self.reader}"
            )

    @classmethod
    def of(cls, mesh: Mesh, window: int = 1, step: float | None = None) -> DataPartition:
        """Return the share of every global batch this process reads on `mesh`.

        A batch's rows split over the row axes and no others: those the rules
        in context give `activation_batch` (`batch_axes`). The sequence axis
        splits positions, the tensor axis splits widths, and the stage axis
        holds a pipeline's stages, so processes whose devices
        hold the same row shards need the same rows. The processes therefore
        fall into groups by the rows they hold. Each group reads one share,
        numbered by the first row shard it holds, and every process in the
        group reads it (`readers`); `reader` is this process's place among
        them, in process order.

        A hand-built device order can produce groups whose rows overlap without
        being the same rows. No share can then be read whole by each group, so
        such a mesh is refused.
        """
        return dataclasses.replace(_partition(mesh, batch_axes(mesh)), window=window, step=step)

    def bounded(self, examples: int, records: int | None = None) -> int:
        """This share's examples of the pool's first `examples`, where each share reads records of its own
        dealt `index :: count` (`cut`) from a root of `records` a pass, each pass over its own: its records
        in every whole pass the bound spans, and its records among those the last pass reaches. Where no
        pass's count is known ahead (a step before the bound drops records), the examples themselves are
        dealt so, every count-th from its index."""
        if records is None:
            return len(range(self.index, examples, self.count))
        if not records:
            return 0
        passes, rest = divmod(examples, records)
        return passes * len(range(self.index, records, self.count)) + len(range(self.index, rest, self.count))

    def held(self, rows: int, offset: int = 0) -> tuple[slice, bool]:
        """Which of `rows` rows a validation read of this share holds, and whether they are real:
        every count-th from its index, `offset` places on as a resume's count inside a batch leaves
        it (`GlobalStream`); where that holds none of rows that hold some, the first in their place,
        not real (`FilledBatch` marks them so), so every share reads a batch where any does and
        none scores another's row."""
        mine = self.cut(offset)
        if rows and not range(rows)[mine]:
            return slice(1), False
        return mine, True

    def filled(self, batch: Batch, rows: int) -> Batch:
        """This share of a validation batch, with repeats marked to fill its local `rows`."""
        if self.count == 1:
            return FilledBatch(rows).map(batch)
        held, real = self.held(rows_of(batch))
        return FilledBatch(rows, real=real).map(take_batch(batch, held))

    def cut(self, offset: int = 0) -> slice:
        """This share's rows of an order or a batch: every count-th from its first (`first`)."""
        return slice(self.first(offset), None, self.count)

    def first(self, offset: int = 0) -> int:
        """This share's first row of an order or a batch: its index, `offset` places on as a resume's
        count inside a batch leaves it (`GlobalStream`)."""
        return (self.index + offset) % self.count

    def rows(self, batch: int) -> int:
        """Return how many rows of a `batch`-row global batch one share holds.

        `batch` must split evenly into the shares: a remainder would train on
        fewer records a step than the run reports, and a batch smaller than
        the share count would leave a share with nothing.
        """
        if batch % self.count:
            raise ValueError(
                f"batch {batch} does not split into {self.count} equal shares, "
                f"one for each group of processes that reads its own rows"
            )
        rows = batch // self.count
        if rows % self.row_multiple:
            raise ValueError(f"batch {batch} must divide across {self.count * self.row_multiple} row shards")
        return rows

    @property
    def dealt(self) -> DataPartition:
        """What of the partition deals a global order's rows (its shares, row shards and ramp,
        `dew.data.balance.dealt_rows`), the rest at its defaults: what a read of phases replays the rows each
        trained by, and keys them (`dew.data.compile._phased`, row 17633)."""
        return DataPartition(count=self.count, row_multiple=self.row_multiple, ramp=self.ramp)


@functools.cache
def _partition(mesh: Mesh, rows: tuple[str, ...]) -> DataPartition:
    shards = math.prod(mesh.shape[axis] for axis in rows)
    held: dict[int, set[int]] = {}
    placement = NamedSharding(mesh, P(rows or None)).devices_indices_map((shards,))
    for device, index in placement.items():
        held.setdefault(device.process_index, set()).add(index[0].start or 0)
    groups = sorted({frozenset(rows) for rows in held.values()}, key=min)
    if sum(len(group) for group in groups) != shards or len({len(group) for group in groups}) != 1:
        raise LayoutRefused(
            f"the processes of this mesh hold the row shards "
            f"{ {process: sorted(rows) for process, rows in sorted(held.items())} }, "
            f"which overlap without being the same; each group of processes has to "
            f"hold rows no other group holds, so it can read them as its own share"
        )
    mine = frozenset(held[jax.process_index()])
    readers = sorted(process for process, rows in held.items() if frozenset(rows) == mine)
    return DataPartition(
        index=groups.index(mine),
        count=len(groups),
        readers=len(readers),
        reader=readers.index(jax.process_index()),
        row_multiple=len(mine),
    )


type Reader = Callable[[DataPartition], Iterator[Batch]]
"""Opens a fresh iterator over one share of every global batch, the share the
partition names. The iterator is its caller's to close."""


@runtime_checkable
class Records(Protocol):
    """Returns records by index, which is how the loaders read a source.

    A record is one example's fields, in the shape `Batch` names, or the
    packed bytes an ArrayRecord file holds, which the spec's own transform
    unpacks into fields. A record may be missing (None). A memory read and a
    cache leave a missing record out and count it, records held in memory
    leave it out of an order batched by index, and a stream skips it; any
    other source read in an order batched by index must hold every record.

    Grain's own `RandomAccessDataSource` declares the same two methods with the
    record as a type parameter. That parameter is invariant, so a source
    declared through it cannot be passed to a loader that names a different
    record type. This protocol names what the loaders actually read.
    """

    def __len__(self) -> int: ...

    def __getitem__(self, index: int, /) -> Batch | bytes | None: ...


class IndexedRows[Row](pygrain.MapDataset[Row]):
    """A Grain map whose integer access is owned by the transform. Grain owns slicing and repetition;
    the raw index may include an epoch, so only a transform that repeats identical rows reduces it."""

    @abc.abstractmethod
    def record(self, index: int) -> Row | None: ...

    @overload
    def __getitem__(self, index: slice) -> pygrain.MapDataset[Row]: ...
    @overload
    def __getitem__(self, index: int) -> Row | None: ...
    def __getitem__(self, index: int | slice) -> Row | pygrain.MapDataset[Row] | None:
        return self.slice(index) if isinstance(index, slice) else self.record(index)


type Indexed = Records | Sequence[Batch]
"""Records read by index: a source that answers grain's two methods, or a
plain sequence of them. A spec that lists its records in memory hands over
the sequence, the way the video specs list their clips."""


@runtime_checkable
class Closeable(Protocol):
    """A stream that holds resources a stopped run must release, such as worker processes,
    file handles or a shared memory block."""

    def close(self) -> None: ...


def closed[Held](held: Held) -> None:
    """`held` (a stream, a source, a reader) closed where it holds resources a stopped run must release
    (`Closeable`); nothing else."""
    if isinstance(held, Closeable):
        held.close()


@runtime_checkable
class Stoppable(Protocol):
    """A stream that can be asked to stop before it is drained."""

    def request_stop(self) -> None: ...


@runtime_checkable
class Budgeted(Protocol):
    """A stream that reports how long stopping it may take.

    It is separate from `Stoppable` because a stream can report a budget
    without accepting a stop request. A wrapper forwards each one separately.
    """

    @property
    def stop_seconds(self) -> float | None: ...


@runtime_checkable
class ReadsInProcess(Protocol):
    """A training stream that says whether it reads in the training process, its order its loading
    workers' count's and that count none (`dew.data.readers._PerShare`, row 5852)."""

    @property
    def in_process(self) -> bool: ...


class Forwarding:
    """Forwards a stream wrapper's stop signal, stop budget, close, identity and where it ends to its
    source.

    Subclasses keep the source at `_source` and override `close` for their own
    cleanup around `super().close()`.
    """

    def _forwarded(self) -> Iterator[Batch] | None:
        """The wrapped source, or None before a subclass sets one.

        This lookup is the boundary between the wrapper and whatever it
        wraps. A subclass declares `_source` with its own stream type,
        narrower than anything this base could state, and a wrapper may be
        constructed before it has a source. The three hooks below ask the
        Stoppable and Closeable protocols of what it returns.
        """
        return getattr(self, "_source", None)

    def request_stop(self) -> None:
        source = self._forwarded()
        if isinstance(source, Stoppable):
            source.request_stop()

    @property
    def in_process(self) -> bool:
        """Whether the stream it reads now reads in the training process (`ReadsInProcess`)."""
        source = self._forwarded()
        return isinstance(source, ReadsInProcess) and source.in_process

    @property
    def stop_seconds(self) -> float | None:
        source = self._forwarded()
        seconds = source.stop_seconds if isinstance(source, Budgeted) else None
        return None if seconds is None else float(seconds)

    def close(self) -> None:
        source = self._forwarded()
        closed(source)

    def identity(self) -> str:
        return stream_identity(self._forwarded())

    @property
    def ends(self) -> Ends:
        return stream_ends(self._forwarded())


_QUIET_STOP_SECONDS = 5.0
"""How long a stop of grain's workers runs before it says what it waits for
(`Loading.announced_stop`)."""


def grain_kill_seconds() -> float:
    """How long Grain waits for a stopped worker process to exit before it kills it, as Grain states it
    (`process_prefetch._PROCESS_KILL_TIMEOUT_S`, the value its stop passes to `Process.join`)."""
    from grain._src.python.dataset.transformations import process_prefetch

    return process_prefetch._PROCESS_KILL_TIMEOUT_S


WORKER_BUFFER = 1
"""The batches each worker process reads ahead where none is asked for (`Loading`, `Pipeline.workers`):
Grain's own (`per_worker_buffer_size`), two gaining nothing where row 2508 timed them. Automatic loading may
hold more for bursty batches (`Loading.resolved`)."""


SAMPLED_BATCHES = 9
"""The batches automatic loading measures to size its buffers and its workers (`Loading.resolved`): the
first, which opens the read, and eight after it, over which a step that makes several batches' rows at
once is paid."""


@dataclasses.dataclass(frozen=True)
class Host:
    """What automatic loading sizes its workers and buffers by (`Loading.resolved`): the CPUs this
    process may run on, its CPU affinity bounded by its cgroup's quota, and the bytes of memory it
    may still take, the host's available memory bounded by what its cgroup's limit leaves, so a
    container's limits size it, not the machine's."""

    cpus: int
    memory: int
    worker_start: float | None = None
    """How long a loading worker takes to start here, in seconds; measured on this process's host where
    None (`worker_start`)."""
    worker_bytes: int | None = None
    """The bytes a loading worker holds alone before it holds a batch; measured on this process's host where
    None (`worker_start`)."""

    @property
    def started(self) -> float:
        """A loading worker's start here, as stated or as this process's host measures it."""
        return worker_start()[0] if self.worker_start is None else self.worker_start

    @property
    def worker_held(self) -> int:
        """A loading worker's own bytes here, as stated or as this process's host measures them."""
        return worker_start()[1] if self.worker_bytes is None else self.worker_bytes

    @classmethod
    def current(cls, root: Path = cgroups.ROOT, membership: Path = cgroups.MEMBERSHIP,
                share: _pool.HostShare | None = None) -> Host:
        """This process's host: the CPUs and memory it may take of it, its share among its pool's processes
        there (`dew._pool.host_resources`, through the cgroups `membership` names it in under `root`)."""
        return cls(*_pool.host_resources(root, membership, share))


def batch_bytes(batch: Batch) -> int:
    """The bytes of a batch's leaves, as arrays hold them."""
    return sum(np.asarray(leaf).nbytes for leaf in jax.tree_util.tree_leaves(batch))


def _ahead(python: float, slowest: float, room: int) -> int:
    """The batches a loading worker holds ready (`Loading.resolved`): as many as its slowest batch takes
    mean ones (`python` seconds) to make, to the nearest, at least Grain's one (`WORKER_BUFFER`) and at
    most the `room` its memory leaves."""
    wanted = round(slowest / python) if python > 0 else WORKER_BUFFER
    return max(WORKER_BUFFER, min(wanted, room))


@dataclasses.dataclass(frozen=True)
class Loading:
    """Read throughput settings, as Grain's four knobs.

    None of the four changes which records a run sees or what they contain, so
    a host can tune them for its disk and still produce identical batches. The
    shuffle seed is not one of them: it sets the order records arrive in and
    keys the per-record rng that augments and captions them.

    Each knob counts something different:

    - `workers`: worker processes;
    - `threads`: reads one worker keeps in flight;
    - `read_buffer`: reads one worker holds ahead;
    - `worker_buffer`: whole batches one worker holds ready for the training
      process, Grain's one (`WORKER_BUFFER`) where None, or as many as automatic
      loading sizes (`resolved`).

    `threads` and `read_buffer` count the elements a read produces: a whole
    batch where the order is indexed, which is cut into batches by index
    before any reader starts, as Grain's own indexed pipelines are, and a
    record where the order streams and is batched as it arrives.

    The defaults, 16 reads in flight and 16 held ahead, keep enough reads in
    flight for a remote store's latency while holding few batches: with two
    workers, Dew read images at parity with plain Grain under the same
    settings, where 64 and 128 buffered several times the memory per worker
    and matched Grain only because Grain itself slowed down there.

    Zero workers is Grain's own default: threads in the training process read
    the records. Each worker process imports the program again, so it costs
    seconds and a process's memory before the first batch, and pays off only
    once decoding or augmentation is slower than the threads.

    A training read whose chain names no loading reads with automatic workers
    (`workers="auto"`, `dew.data.compile.compile`), which `resolved` sizes from
    what it measures: workers where the Python a batch takes over the batches the
    run reads, its stated steps, pays for their starts, as many as cost the run
    least, at most as many as the host's CPUs and memory hold, else none. In the
    training process the records' Python holds the interpreter the step's
    dispatch needs, which workers take off it (row 4862). Workers
    change no record and no order: a global order's batches are the ones its
    records' indices make, and a read cut per share
    hands on its inputs in their order (`dew.data.lowering._Build.in_order`), so
    its batches and its position are a read in none's. A stream cut per share,
    which its workers would read each in shards of its own, its batches their
    count's, reads in the process under automatic loading; a count it names
    reads it in that many.
    """

    workers: int | Literal["auto"] = 0
    threads: int = 16
    read_buffer: int = 16
    worker_buffer: int | None = None
    ram_budget_mb: int | None = None
    max_workers: int | None = None
    cache: bool = True
    """Whether a run reads its chains' leading deterministic steps from the records an earlier run
    made of the same records (`dew.data.cache.automatic_root`), which changes none of them."""
    host: Host | None = None
    """The host automatic workers are sized for (`resolved`): this process's (`Host.current`) where None,
    or another's, its CPUs, memory and a worker's start as it states them."""
    warn_over: float = 0.01
    """The share of a corpus's attempted records it may reject before the read warns, once (data.md, the
    counts): a streamed read's counter (`dew.data.mixing.Accepted`) and a memory read's preparation
    (`dew.data.mixing.warn_rejections`) alike. A filter that drops more than one record in a hundred is
    worth a look; a read that expects to drop more states its own."""
    sized: Sized | None = dataclasses.field(default=None, compare=False, kw_only=True)
    """What automatic loading measured as it sized these settings (`resolved`), which `Loader.explain`
    names; None where nothing sized them. Keyword-only and last: no setting a caller passes in order."""

    def resolved(self, records: pygrain.IterDataset, *, reads: int, batches: int | None = None) -> Loading:
        """These settings with automatic workers and read buffer sized for `host` (this process's
        by default) from its CPUs and its memory together. At startup it times a bounded sample of
        batches (their mean and slowest, the first left out where it can be) beside the batches' bytes
        and the host's CPU and memory budgets, and sizes the workers and the read-ahead from them; the
        settings do not change as the read runs. Grain 0.2.18, which Dew pins, has no autotuning that
        measures: its `autotune` and `AutotuneParameter` raise NotImplementedError. Its static pick
        (`pick_performance_config`) sizes workers from memory alone, `ram_budget_mb` over one batch's
        bytes, capped at `multiprocessing.cpu_count()`, the machine's CPUs, where a container or a
        job's affinity may run on a few of them (`Host.current` reads both), so it starts a worker for
        each of the machine's CPUs on a large host.

        A worker for each CPU, as tf.data's parallelism takes each schedulable one, where there is
        more than one: on one CPU a worker adds a process and no parallelism, so the reading process
        reads. On four CPUs, an image read in four workers read as many images a second as in eight, and in
        three fewer. At most `max_workers` of them, and no more than half the memory the process may still
        take holds (`ram_budget_mb` where given), each a process of its own (`WORKER_PROCESS_BYTES`) holding
        its `worker_buffer` batches and `read_buffer` reads, the read buffer itself no more reads than that
        half holds. `records` are the batches the read makes without workers, `SAMPLED_BATCHES` of which are
        measured; `reads` is how many reads make one: one where the order is read by batch, its rows where
        it streams records. A read that makes no batch reads without workers.

        Workers take the read's Python off the training process, whose step's dispatch waits on the
        interpreter it holds (row 4862), and each costs a process's start first, its imports, which Grain
        starts one after another. They start where they pay for themselves over the run, as many as cost
        the run least where it waits on them, the count beside the square root of the mean time a sampled
        batch takes to make, read in turn with no thread reading ahead, each after the first, which opens
        the read, times the `batches` the run reads (its planned steps), over a worker's start there
        (`Host.started`), at most as many as the CPUs and the memory hold. A short run, one whose batches
        take no Python to speak of, or one whose length nothing states (None), which no measure shows they
        pay for, reads in the process.

        Each worker holds as many batches ahead (`worker_buffer`, where none is asked) as its slowest
        sampled batch takes mean ones to make (`_ahead`), within the memory its share of the budget
        leaves. Grain's workers hand on their batches in turn, so a worker the training process takes
        from every T seconds stalls it on a batch that takes longer than its buffer's T each, and
        where the workers keep up with the step, which is where a buffer is ever full, T is at least
        that mean batch: a read of even batches holds one, Grain's own, and one whose slowest batch
        takes four mean ones holds four. The step's own time is not known as the read opens,
        before any step runs, and no read resizes as it runs (Grain fixes its buffers as its workers
        start), so the read is sized for the step it can least wait on; a fit reads in one worker until it
        has timed its step, then reopens its read at its position in as many as keep up with it
        (`kept_up`, `DataPartition.step`)."""
        if self.workers != "auto":
            return self
        host = Host.current() if self.host is None else self.host
        # The CPUs workers may take: none of one CPU, where a worker adds a process and no parallelism, at
        # most `max_workers`.
        cpus = host.cpus if host.cpus > 1 else 0
        cpus = cpus if self.max_workers is None else min(cpus, self.max_workers)
        reading, sampled, seconds = iter(records), [], []
        # One batch where no measure would size a worker (a run of no stated length, no CPU a worker may
        # take): its bytes size the read-ahead alone, the rest's times sizing nothing (row 13540: nine
        # decoded at startup and made again).
        for _ in range(1 if batches is None or not cpus else SAMPLED_BATCHES):
            began = time.perf_counter()
            batch = next(reading, None)
            if batch is None:
                break
            sampled.append(batch)
            seconds.append(time.perf_counter() - began)
        if not sampled:
            return dataclasses.replace(self, workers=0)
        # Their mean, which a step making several batches at once is paid in, as the run pays it.
        python = statistics.fmean(seconds[1:] or seconds)
        slowest = max(seconds[1:] or seconds)
        batch = max(1, sum(batch_bytes(value) for value in sampled) // len(sampled))
        read = max(1, batch // reads)
        budget = host.memory // 2 if self.ram_budget_mb is None else self.ram_budget_mb * 2**20
        read_buffer = min(self.read_buffer, budget // read)
        ahead = WORKER_BUFFER if self.worker_buffer is None else self.worker_buffer
        process = host.worker_held if batches is not None and cpus else WORKER_PROCESS_BYTES
        held = process + ahead * batch + read_buffer * read
        workers = 0 if batches is None else max(0, min(cpus, budget // held))
        if workers and batches is not None and (started := host.started) > 0:
            # W workers started one after another, then reading P seconds of Python a batch over B batches,
            # cost W + R / W starts where the run waits on them, R = B * P / start: least at the integer
            # beside sqrt(R) that costs less, k + 1 over k where R > k * (k + 1); none where R < 1.
            paid = python * batches / started
            least = math.isqrt(int(paid))
            workers = 0 if paid < 1 else min(workers, least + 1 if paid > least * (least + 1) else least)
        if workers and self.worker_buffer is None:
            room = budget // workers - process - read_buffer * read
            ahead = _ahead(python, slowest, room // batch)
        if not workers:
            _log.info("automatic loading reads in the process: %s batches of %.2f ms of Python each, on %d "
                      "CPUs", batches, python * 1e3, host.cpus)
        _log.info("automatic loading reads in %d workers holding %d reads and %d batches ahead, sized for %d "
                  "CPUs and %.2f GiB", workers, read_buffer, ahead, host.cpus, budget / 2**30)
        sized = Sized(sampled=len(sampled), python=python, slowest=slowest, batch_bytes=batch, cpus=host.cpus,
                      budget=budget, batches=batches)
        return dataclasses.replace(self, workers=workers, read_buffer=read_buffer, worker_buffer=ahead,
                                   sized=sized)

    def kept_up(self, step: float | None) -> Loading:
        """These settings with automatic workers (`sized`) kept to as many as keep up with a step of `step`
        seconds: P seconds of Python a batch over W workers hand the step a batch every P / W seconds, so
        `ceil(P / step)` keep up with it and one more holds a slow batch's turn (Grain's workers hand on in
        turn), the rest only starts; at most as many as `resolved` sized, which counts no step and so reads
        a slow step in many more workers than keep up with it. As they are where no step reads them (None) or
        nothing sized them (workers a chain or its loading states)."""
        if step is None or self.sized is None or not self.worker_count:
            return self
        kept = min(self.worker_count, math.ceil(self.sized.python / step) + 1)
        return self if kept == self.worker_count else dataclasses.replace(self, workers=kept)

    def unsized(self) -> Loading:
        """This loading for a read automatic loading sizes nothing for, a pass that is no run's training
        read (a record pass, a snapshot, `iterate`): automatic workers read in the process, every other
        setting as it is (a chain that sets its threads alone, `Pipeline.threads`)."""
        return dataclasses.replace(self, workers=0) if self.workers == "auto" else self

    @property
    def ahead(self) -> int:
        """The batches each worker holds ready (`worker_buffer`), Grain's one where none is set."""
        return WORKER_BUFFER if self.worker_buffer is None else self.worker_buffer

    @property
    def worker_count(self) -> int:
        if self.workers == "auto":
            raise ValueError("automatic Loading must be resolved on its Grain pipeline")
        return self.workers

    @property
    def stop_seconds(self) -> float:
        """How long stopping this many workers may take before it counts as a hang.

        This is Grain's own bound. A stop first waits for the batch being read.
        Grain then stops the worker processes one after another, each finishing
        its current batch before it exits, and kills a worker that has not
        exited within Grain's kill timeout; the read gets the same time. Slow
        stops are normal: four workers took 5.1 to 7.4 s to stop on 12 vCPUs.
        """
        # The 5.1 to 7.4 s stop was examples/sft_gemma4.py's four workers.
        return float(
            grain_kill_seconds()
            * (1 + (self.max_workers or Host.current().cpus) if self.workers == "auto" else 1 + self.workers)
        )

    @contextlib.contextmanager
    def announced_stop(self) -> Iterator[None]:
        """Stop the workers inside this context, explaining on stderr if the stop takes long.

        If the stop runs past 5 seconds (`_QUIET_STOP_SECONDS`), it prints once
        what it is waiting for, so a long stop does not look like a hang.
        """
        announcer = self._announcer()
        try:
            yield
        finally:
            if announcer is not None:
                announcer.cancel()
                announcer.join()

    def _announcer(self) -> threading.Timer | None:
        """A started timer that prints what a stop of these workers waits for
        once `_QUIET_STOP_SECONDS` pass. None with no workers, and None where
        no thread can start (at interpreter shutdown, or at the process's
        thread limit), since the stop must run with or without its line."""
        if not self.workers or self.workers == "auto":
            return None
        line = (
            f"waiting for {self.workers} grain workers to stop, "
            f"up to {self.workers * grain_kill_seconds()} s"
        )
        timer = threading.Timer(_QUIET_STOP_SECONDS, _log.warning, (line,))
        timer.daemon = True
        try:
            timer.start()
        except RuntimeError as refused:
            _log.warning("stopping %s grain workers without a progress line: %s", self.workers, refused)
            return None
        return timer


LONG_RUN = 1024
"""The run of rejected records or empty shards in a row a read first logs (`logged_run`): longer
than an ordinary filter's runs or a sharded store's empty files, so a filter that keeps nothing or a
store of empty files is named from the first line. An endless read reads on through any run; none
proves the store holds nothing to keep."""


def logged_run(run: int, first: int = 1) -> bool:
    """Whether a read logs a run of `run` empty reads in a row: at `first`, then at each doubling, so a
    run that goes on is named again ever more rarely."""
    return run >= first and not run & (run - 1)


class _StatedReader(Protocol):
    def __call__(self, partition: DataPartition, balance_dealing: str = ...) -> tuple[str, Ends]: ...


class _PhaseStated(Protocol):
    def __call__(self, balance_dealing: str = ...) -> tuple[str, Ends]: ...


class _OpenOffset(Protocol):
    def __call__(self, offset: int, *, balance_dealing: str = ...) -> Lowered: ...


@dataclasses.dataclass(frozen=True)
class Loader:
    """Opens the batches a run trains and validates on.

    `train(partition)` opens an endless shuffled stream. `val(partition)`
    opens one pass over the held-out records in a fixed order, which ends by
    itself; `val` is None when nothing is held out. Both read the share of
    each global batch that `partition` names (`DataPartition`). `batch` is the
    global batch and `records` the number of training records behind it, so
    `steps_per_epoch` is one pass over them. `ramped` sets `ramp` when the run
    grows its batch over its first records, and `batch` is then the batch the
    ramp ends at. `held_out` is how many records of the training split a spec
    kept back for validation, which `fit` reports when the run starts; it is 0
    when validation is a separate split or there is none.

    Each factory call returns a fresh iterator, and the code that opened it
    owns closing it. Close it after use when it is `Closeable`; every wrapper
    around a stream (host steps, ramps, phases, the readers) forwards `close`
    to the stream it wraps. Never close the shared dataset or its backing
    store. A batch an iterator yields stays valid until its consumer asks for
    the next one. A consumer that keeps batches longer copies them, since a
    batch made by worker processes lives in shared memory and holds a
    descriptor for as long as it is kept. A source's optional `request_stop`
    is a separate, thread-safe signal; it does not make it safe to call the
    final `close` while another thread is still iterating.

    Image and video fields are uint8 in [0, 255], text is the tokenized
    `{"input_ids", "attention_mask"}` dict under "text", and a token window
    is int32 ids under "text".

    Whether a run resumes its data position depends on the iterator.
    Grain-backed iterators have `get_state` and `set_state`, and host
    transforms forward the pair. A stream with neither trains, and a resume
    of its checkpoint is refused, unless its reader declares that it reads
    the same batches each time it opens (`replayed`), which positions it by
    replay. An indexed global-order position resumes on any
    partition, over one corpus or a weighted mixture. A stream that batches
    its own records reports its share's own position, and `dew.checkpoints`
    resumes it only on a reader of that share.
    """

    train: Reader
    val: Reader | None
    records: int | None
    batch: int
    ramp: Ramp | None = None
    held_out: int = 0
    counts: Mapping[str, CorpusCounts] = dataclasses.field(default_factory=dict)
    validation_counts: Mapping[str, CorpusCounts] = dataclasses.field(default_factory=dict)
    plan: Plan | None = None
    stated: _StatedReader | None = dataclasses.field(default=None, repr=False)
    """What its training read of a share states before it opens (`dew.data.compile`): its identity, which a
    pool agrees (`Identified.identity`), and where it ends (`Identified.ends`), refused as its reader would
    be, no reader made for it, so a read of phases states a later phase's without opening it
    (`StepPhases`); None where only the opened read states them (data handed as it is read, phases)."""
    resume: DataResume | None = None
    """How its readers treat a resumed position (`dew.data.plan.DataResume`), the one a run that reads it
    resumes by (`dew.training.Trainer.data_resume`); None for data handed as it is read."""
    statistics: Callable[[], Mapping[str, float]] = dataclasses.field(default=dict, repr=False)
    batch_tokens: int | None = None
    device: tuple[DeviceStep, ...] = ()
    """The training batch's steps the compiled training step runs, on the
    accelerator, after the reader delivers it (`DeviceStep`): the first
    phase's, of a read of phases, each phase's its own loader's (`phases`)."""
    fields: Mapping[str, tuple[int | None, ...]] = dataclasses.field(default_factory=dict)
    """Each field's per-row shape its chain fixes (`Dataset.facts`' `fields`; None an axis it leaves free),
    which every training batch is held to on its host before its transfer
    (`dew.training.distributed.Produced`); empty where the chain fixes none (a step that does not say what
    it makes, a stream handed as it is read)."""
    widths: Mapping[str, object] = dataclasses.field(default_factory=dict)
    """The run's static widths its steps bound (`run_widths`): the facts its objective's run-scoped
    steps read (`Configured.scope`), such as a decision's `slots`, which a saved run of the objective
    records (`Objective.bind_widths`); empty where they read none."""
    tail: Tail = "dropped"
    """What becomes of the records an epoch leaves short of a whole batch: read, carried into the
    next epoch by an order that reads on or kept and filled by one that keeps them, so an epoch's
    steps count their batch; or dropped, so they count none (`Tail`)."""
    order_records: int | None = None
    """The records a training read of a global order that ends hands out over all its passes, the
    same on every share, by which a batch ramp ends its last step (`RampedStream`); None where the
    order never ends or its read counts none ahead."""
    examples: int | None = None
    """The records the training read is bounded to before they are packed (`compile`'s
    `examples`), whose steps a run's `examples=` budget takes (`example_steps`); None where it is
    not bounded."""
    pass_examples: int | None = None
    """The source examples one pass of a training read with no record count holds (`records` None: an
    objective makes rows of them, or a pack lays them out, after the order, or a filter cuts it per share),
    as its read states them (`dew.data.compile._pass_examples`): an epoch of it; None where nothing
    states them, or the read has a record count."""
    epochs: int | None = None
    """The epochs a training read with no record count is bounded to, `examples` their passes over its
    source examples (`pass_examples`), as a run of that many reads it (`dew.data.compile.fitted`); None
    for a read bounded otherwise or not at all."""
    bound_ends: bool = True
    """Whether a read bounded in `examples` ends where its bound does, having read every one: no take or
    slice after the bound ends it first, which a run on the examples clock refuses
    (`dew.training._fit.clocked`), whose last batch consumes the examples no batch counted (`drained`)."""
    token_ends: tuple[int | None, ...] | None = None
    """The committed tokens each phase of a schedule ends at (`dew.data.pipeline.phases` on `Tokens`), the
    last where the data ends or None where it runs on, which the trainer reads its commits against and ends
    the phase at (`PhasedStream.ending`); None for a read on no token clock."""
    batches: tuple[int, ...] = ()
    """Each phase's batch, of a read of phases (`dew.data.pipeline.Phases`), which every plan of the run's
    step cuts (`dew.training.planning.splits`); none for a read of one batch, `batch`'s."""
    phases: tuple[Loader, ...] = ()
    """Each phase's own loader, of a read of phases (`dew.data.phases`): the fields its chain fixes, which a
    batch read in that phase is held to (`dew.training.distributed.Produced`), the device steps its step
    runs (`each_device`), and the batches its own reader delivers, which a step planned for it before the
    run reaches it is laid out over (`dew.training.ahead.phase_batch`); none for a read of one."""
    token_batches: tuple[int | None, ...] = ()
    """Each phase's token batch, of a read of phases (`batches`), which one update's tokens divide into one
    accumulation for every phase (`dew.training.UpdateBatch.of_tokens`); none for a read of one batch,
    `batch_tokens`'."""
    stages: tuple[Stage, ...] = ()
    """A read of phases' batches on the step clock, each from the record it starts at (`PhasedStream.stages`),
    which its steps a count of records takes are counted through (`steps_through`); none for one of one
    batch, or on the token clock, whose phases begin where the run's commits reach them."""
    reading: TrainingRead | None = None
    """How its training read reads, as its compile chose and sized it (`explain`); None for data handed as it
    is read."""

    def explain(self, partition: DataPartition | None = None) -> str:
        """The training read as its compile lowered and sized it, a line a fact: its batch, its read and who
        chose it, the workers and buffers it reads in, each corpus's as a reader of `partition`'s share builds
        them (one share's where None, said so), and what automatic loading measured to size them, a faster
        read its sources could take, and its plan's order, steps, derived facts and caches. It renders what
        the compile recorded and reads nothing."""
        return explained(self, partition)

    @property
    def each_device(self) -> tuple[tuple[DeviceStep, ...], ...]:
        """Each phase's device steps (`phases`), or the one read's (`device`)."""
        return tuple(phase.device for phase in self.phases) if self.phases else (self.device,)

    @property
    def each_fields(self) -> tuple[Mapping[str, tuple[int | None, ...]], ...]:
        """The fields each phase's chain fixes (`phases`, `fields`), or the one read's."""
        return tuple(phase.fields for phase in self.phases) if self.phases else (self.fields,)

    @property
    def each_token_batch(self) -> tuple[int | None, ...]:
        """Each phase's token batch (`token_batches`), or the one batch's (`batch_tokens`) of a read of one:
        what an update of tokens divides (`dew.training.UpdateBatch.of_tokens`)."""
        return self.token_batches or (self.batch_tokens,)

    @property
    def steps_per_epoch(self) -> int | None:
        return None if self.records is None else self._steps(self.records)

    def _steps(self, records: int, window: int = 1) -> int:
        """The steps that read `records` records, a last short batch counted where it is read: a batch
        ramp's where one ramps the read (phases of its one batch end at its steps, `PhasedStream.ramp`),
        else its stages', else its batch's."""
        if self.ramp is not None:
            return self.ramp.steps_for(records, self.batch, window, self.tail)
        if self.stages:
            return steps_through(self.stages, records, self.tail)
        return -(-records // self.batch) if self.tail == "read" else records // self.batch

    def epoch_steps(self, epochs: int = 1, window: int = 1) -> int:
        """Return the number of steps that `epochs` passes over the records take, in updates of
        `window` steps (`Ramp.stages`), refusing passes too short to fill a batch.

        A batch ramp grows the batch over the run's first records once, so its
        smaller early steps count once across all the passes, not once a pass.
        A stream without a record count has no epoch, so a run over it must
        give its length in steps instead.
        """
        if self.records is None:
            raise ValueError(
                "epochs need a dataset with a record count or a count of the source examples a pass holds "
                "(`pass_examples`), and this one streams without either: a filter or a step of the caller's "
                "before its packing or its objective's rows cuts its order per share. Read it whole first "
                "(.read('memory')), or give the run length in steps, examples or tokens"
            )
        records = epochs * self.records
        steps = self._steps(records, window)
        if steps == 0:
            raise ValueError(f"{records} records do not fill one batch of {self.batch}, so {epochs} epochs "
                             "are no steps at all: read more data, lower the batch, or count the run in "
                             "steps")
        return steps

    def example_steps(self, examples: int, window: int = 1) -> int | None:
        """The steps that read the `examples` source examples this loader's training read is bounded to
        (`examples`), with every row the objective makes of each, its last batch short where they end
        inside one, in whole updates of `window` steps, where a global order's plan counts them ahead
        (`order_records`); None for one read in its own order, as a pack that runs as rows arrive makes,
        or one an objective expands after the bound, which no pass reads ahead to count, such as a pool's
        read whose shares each read records of their own and so end steps apart: its run keeps its
        progress in the examples its batches consume (`dew.batch.EXAMPLES_CONSUMED`), a pool's every share
        reading on until each has run out (`dew.training._fit.pooled_read`). A pool's read in one global
        order plans as one process's does, every share ending at its steps, a share the order's last batch
        ends before stepping batches of no real row (`dew.data.lowering._evened`). Refused where the read is
        bounded to another count, and where the last steps would make no whole update, so some examples
        would train nothing."""
        if self.examples != examples:
            held = "not bounded" if self.examples is None else f"bounded to {self.examples}"
            raise ValueError(f"examples={examples} reads a training chain bounded to that many records "
                             f"before packing, and this loader's is {held}; give fit the Dataset chain, "
                             "which it bounds and compiles")
        if self.order_records is None:
            return None
        steps = self._steps(self.order_records, window)
        if steps % window:
            raise ValueError(f"{examples} examples fill {steps} batches, which are not whole updates of "
                             f"{window} steps: the last {steps % window} would update nothing; change the "
                             "examples, the batch or the accumulation")
        return steps


CAPTION = "caption"
"""The batch field a captioning dataset writes its text in, before a run's
conditions read it."""


type Position = bytes | Mapping[str, object]
"""Where a stream stopped, as the stream reports it.

Dew's own envelope is bytes, and Grain reports a JSON object, which
`dew.distributed.batches` encodes before a checkpoint stores it.
`dew._position` tells which of the two kinds a saved position is."""


@runtime_checkable
class Checkpointable(Protocol):
    """A data stream that can report where it stopped and resume from there.

    Grain's iterators satisfy this, and so does `GlobalStream`, and so does
    a stream a reader declares to replay (`replayed`). The state itself is
    opaque here; `dew._position` tells which of its two kinds a checkpoint
    holds.
    """

    def get_state(self) -> Position: ...

    def set_state(self, state: Position) -> None: ...


class Cursored(abc.ABC):
    """A Dew stream whose place after a batch is typed (`cursor`), taken by a prefetch after every batch and
    encoded where a checkpoint stores it (`dew._position.stored`):
    its `get_state` that encoding, unless a subclass's own writes another (`typed`)."""

    @abc.abstractmethod
    def cursor(self) -> _position.Cursor:
        """Where the stream stands after its last batch, typed."""

    def get_state(self) -> bytes:
        return _position.encoded(self.cursor())


def typed(stream: Checkpointable | GlobalReader | None) -> TypeGuard[Cursored]:
    """Whether `stream`'s position is its cursor's encoding (`Cursored`), so its cursor stands for it."""
    return isinstance(stream, Cursored) and type(stream).get_state is Cursored.get_state


def _place(stream: Checkpointable | GlobalReader) -> _position.Global:
    """The global place `stream` stands at: its cursor where it stands for it (`typed`), else its state's."""
    if typed(stream) and isinstance(place := stream.cursor(), _position.Global):
        return place
    return _position.read(_global_position(stream.get_state()))


def restore_parent(parent: pygrain.DatasetIterator, state: Mapping[str, object], key: str,
                   what: str) -> None:
    """Set `parent`, the stream a wrapper reads, to the position the wrapper's own `state` saved for it
    under `key`, `what` naming it where the record is no position."""
    parent.set_state(record(state[key], what))


type Ends = Literal["never", "together", "apart"]
"""Where a training stream ends (`Identified.ends`): never; at the same read on every share, by
construction, as one global order cut into shares each stepping as many batches of it does; or where
it may run out on some processes and not others."""


@runtime_checkable
class Identified(Protocol):
    """A training stream that names the records it reads and says where it
    ends (`Ends`).

    Each process of a pool opens its own stream, over its own copy of the
    corpus, and `Trainer.fit` refuses a pool whose streams name different
    records before any process reads one. It agrees every read of a stream
    that may run out on some processes and not others, so a process whose
    stream ran out stops its peers before they step without it; one that
    never ends, or ends on every share together, is agreed at its first
    read (`dew.training._fit.FitRun.agrees`).
    """

    ends: Ends

    def identity(self) -> str: ...


def batch_digest(batch: Batch) -> str:
    """A digest of what `batch` holds, as the codec reads content (`content_fingerprint`): its fields
    by name, their values' dtypes, shapes and every element, a Dew dataclass's fields, its strings,
    bytes and scalars, and the type of any object the codec has no schema for."""
    # The sources read this module's batches, so their package imports it first.
    from dew.data.sources.codec import content_fingerprint

    return content_fingerprint(batch, opaque=True).hex()


class Replayed(Forwarding, Iterator[Batch]):
    """The batches of a stream declared to read the same batches each time
    `reopen()` opens it, positioned by how many it has read and a digest of
    the last.

    A resume reopens the stream and reads that many again. The digest of the
    batch at the position is a guard, not a proof: a stream whose batch there
    differs is refused, and one that agrees there and differs elsewhere, one
    drawing on a process-wide RNG or the clock after that batch, passes and
    resumes on other data. Hashing every batch costs the reader about a
    millisecond a megabyte."""

    def __init__(self, reopen: Callable[[], Iterator[Batch]], source: Iterator[Batch] | None = None):
        self._reopen = reopen
        self._source: Iterator[Batch] | None = iter(reopen()) if source is None else source
        self._read, self._last = 0, None

    def __next__(self) -> Batch:
        if self._source is None:
            raise StopIteration
        batch = next(self._source)
        self._read += 1
        self._last = batch_digest(batch)
        return batch

    def get_state(self) -> dict[str, int | str | None]:
        return {"read": self._read, "last": self._last}

    def set_state(self, state: Mapping[str, object]) -> None:
        read, last = integer(state.get("read"), "replay count"), state.get("last")
        if read < 0 or (not isinstance(last, str) if read else last is not None):
            raise ValueError(f"a replayed stream's position is the count it read and the last one's "
                             f"digest, not {dict(state)!r}")
        self.close()
        self._source = iter(self._reopen())
        try:
            digest = None
            if read:
                _log.info("replaying %d batches of %s to resume", read, stream_identity(self._source))
                remaining = read
                try:
                    while remaining > 1:
                        next(self._source)
                        remaining -= 1
                    batch = next(self._source)
                except StopIteration:
                    raise ValueError(f"the stream ran out after {read - remaining} batches, short of the "
                                     f"{read} a resume reads again") from None
                # A digest Dew saved naming its token layout at dew.layout, between the layout's move and row
                # 17340, one its batch is too (`content_fingerprints`).
                from dew.data.sources.codec import content_fingerprints

                digest, *earlier = (held.hex() for held in content_fingerprints(batch, opaque=True))
                if last not in (digest, *earlier):
                    raise ValueError(f"this stream does not replay deterministically: its batch {read} reads "
                                     "back other data than before the checkpoint. Make it Checkpointable "
                                     "(get_state and set_state) or read it through dew.data")
        except BaseException:
            self.close()
            raise
        self._read, self._last = read, digest

    def close(self) -> None:
        source, self._source = self._source, None
        closed(source)


def replayed(reader: Reader) -> Reader:
    """`reader`, declared to read the same batches each time it opens, as a
    script restarted from the top reads them: its streams are positioned by
    replay (`Replayed`), so a run over it resumes where it stopped."""

    def opened(partition: DataPartition) -> Iterator[Batch]:
        return Replayed(lambda: reader(partition))

    return opened


def stream_identity(stream: Iterator[Batch] | None) -> str:
    """What `stream` reads, as `Identified` names it, or else its type."""
    return stream.identity() if isinstance(stream, Identified) else type(stream).__name__


def stream_ends(stream: Iterator[Batch] | None) -> Ends:
    """Where `stream` says it ends (`Identified.ends`); "apart" for one that says nothing, as a stream
    of the caller's may run out on any process."""
    return stream.ends if isinstance(stream, Identified) else "apart"


def tapped(stream: Reader, on_batch: Callable[[Batch], None]) -> Reader:
    """Return `stream` with `on_batch` called on every batch as it is read, leaving the batch unchanged.

    The callback runs on whatever thread reads the stream, including the
    trainer's prefetch worker, so a consumer sees each batch as soon as it is
    read.
    """

    def stage(batch: Batch) -> Batch:
        on_batch(batch)
        return batch

    return mapped(stream, stage)


def mapped(stream: Reader, stage: Callable[[Batch], Batch]) -> Reader:
    """Return `stream` with `stage` applied to each batch, forwarding stop, close and position."""

    def start(partition: DataPartition) -> Iterator[Batch]:
        source = iter(stream(partition))
        if isinstance(source, Checkpointable):
            return _CheckpointableMapping(source, stage)
        return _Mapping(source, stage)

    return start


class _Mapping(Forwarding):
    """The stream's iterator with one stage applied to each batch."""

    def __init__(self, source: Iterator[Batch], stage: Callable[[Batch], Batch]):
        self._source: Iterator[Batch] | None = source
        self._stage = stage

    def __iter__(self):
        return self

    def __next__(self) -> Batch:
        if self._source is None:
            raise StopIteration
        return self._stage(next(self._source))

    def close(self) -> None:
        try:
            super().close()
        finally:
            # request_stop must still reach a source waiting inside close.
            self._source = None


class _CheckpointableMapping(_Mapping):
    """Runs the same stage over a stream that reports and restores its
    position, forwarding both. The methods are written out because the
    protocol reads attributes statically, where a forwarding
    `__getattr__` would only satisfy `hasattr`."""

    def get_state(self) -> Position:
        source = self._source
        if not isinstance(source, Checkpointable):
            raise RuntimeError("the mapped iterator is closed")
        return source.get_state()

    def set_state(self, state: Position) -> None:
        source = self._source
        if not isinstance(source, Checkpointable):
            raise RuntimeError("the mapped iterator is closed")
        source.set_state(state)


def describe(source: Indexed | pygrain.MapDataset[Batch]) -> str:
    """`source`'s own description, or its type when it has none.

    A saved position names the order it counts into, and the source names
    that order. A resumed run compares two descriptions, so it needs one that
    survives the process that wrote it (`dew/data/sources/text.py` writes
    such a repr). A source without its own is named by type, since the
    default repr is this process's address and two addresses would refuse
    every resume. So is a list or tuple of records, whose repr is every
    record it holds.
    """
    described = type(source).__repr__ is not object.__repr__ and not isinstance(source, (list, tuple))
    return repr(source) if described else type(source).__name__


class FilledBatch(pygrain.MapTransform):
    """A batch of fewer than `rows` records filled out with repeats of its own rows (`dew.batch.padded_rows`),
    and `VALID_ROWS` marking the real ones: those of its own a batch that marks them already marks real.
    Without `real` every row is a repeat. A whole batch is as it was, or where `marked`, marks its rows too,
    so every batch of a read holds one tree whether or not it is filled (`dew.data.lowering._evened`)."""

    def __init__(self, rows: int, *, real: bool = True, marked: bool = False):
        self._rows, self._real, self._marked = rows, real, marked

    def map(self, element: Batch) -> Batch:
        held = rows_of(element)
        if held == self._rows and self._real:
            return {VALID_ROWS: np.ones(held, bool), **element} if self._marked else element
        indices, repeats = padded_rows(held, self._rows)
        valid = ~repeats & self._real
        if VALID_ROWS in element:
            valid = valid & np.asarray(element[VALID_ROWS], bool)[indices]
        filled = {**take_batch(element, indices), VALID_ROWS: valid}
        if EXAMPLES_CONSUMED in element:
            # A repeat consumes nothing: its row's examples are the real row's.
            filled[EXAMPLES_CONSUMED] = np.where(valid, filled[EXAMPLES_CONSUMED], 0).astype(np.int32)
        return filled


def rows_of(batch: Mapping[str, object]) -> int:
    """The records `batch` holds, read off its first field that has rows.

    A batch may carry a field that is one value for the whole step rather
    than one per record, and that field says nothing about how many records
    there are; a batch of such fields alone holds none. Any mapping of
    fields answers, so the trainer's own batch type reaches this as it is.
    """
    leaves = jax.tree.leaves(batch, is_leaf=lambda column: isinstance(column, list))
    return next((len(leaf) if isinstance(leaf, list) else np.shape(leaf)[0]
                 for leaf in leaves if isinstance(leaf, list) or np.shape(leaf)), 0)


def take_rows(column, indices: np.ndarray):
    """`column`'s rows at `indices`: a list or tuple of per-row records as its own type, an array
    along its leading axis."""
    if isinstance(column, list | tuple):
        return type(column)(column[int(index)] for index in indices)
    return column[indices]


def take_batch(batch: Batch, indices: int | slice | np.ndarray) -> Batch:
    """`batch`'s rows at `indices` in the fields that hold one value a row (`row_field`: arrays along their
    leading axis, opaque lists of object records, `take_rows`), and every other field, one the whole step
    holds, as it is."""
    rows = rows_of(batch)

    def taken(column):
        if not row_field(column, rows):
            return column
        return take_rows(column, indices) if isinstance(indices, np.ndarray) else column[indices]

    # A plain list or tuple is a column of per-row records, as `take_rows` takes it; a NamedTuple a structure.
    return jax.tree.map(taken, batch, is_leaf=lambda column: type(column) in (list, tuple))


def row_field(column, rows: int) -> bool:
    """Whether a batch's field `column` holds one value a row of its `rows` (`rows_of`): a list or tuple of
    that many, an array along its leading axis; any other field holds one value for the whole step (a
    step-wide array, a shared conditioning row, a host count, `dew.batch.ConsumedCount`). The one test of
    it, which `take_batch`, `Objective.scored_tokens` and `dew.distributed.batches.shared_host_fields`
    read."""
    if isinstance(column, list | tuple):
        return len(column) == rows
    return np.shape(column)[:1] == (rows,)


class Unstacked(ValueError):
    """The records of one batch hold a field in different shapes or structures, which no array
    stacks (`record_batch`)."""


def _stacked(value) -> bool:
    """Whether Grain stacks `value` into one array: numbers of any dtype JAX counts as one (bfloat16 and
    the float8s among them, which NumPy kinds as voids), booleans, strings and bytes, and mappings of
    them, and a record a registered pytree holds of them (a laid row's `dew.layout.Coordinates`), which
    Grain stacks leaf by leaf; not lists, object arrays, structured records or other records."""
    if isinstance(value, Mapping):
        return bool(value) and all(_stacked(field) for field in value.values())
    if not isinstance(value, (list, tuple)) and not jax.tree_util.treedef_is_leaf(jax.tree.structure(value)):
        leaves = jax.tree.leaves(value)
        return bool(leaves) and all(_stacked(leaf) for leaf in leaves)
    if not isinstance(value, (np.ndarray, np.generic, jax.Array, int, float, complex, str, bytes)):
        return False
    dtype = np.asarray(value).dtype
    return dtype.kind in "SU" or jnp.issubdtype(dtype, jnp.bool_) or jnp.issubdtype(dtype, jnp.number)


SHARED_BYTES = 1 << 16
"""A batch column smaller than this crosses from a loading worker pickled, not in a shared-memory
segment of its own: making, mapping, closing and unlinking a segment costs the reader more than
copying a few KiB through the worker's queue (`DatasetOptions.min_shm_size`). A batch's 32
captions, a shared segment each step, cost an image read 5 to 7% of its throughput."""


def _shareable(values: Sequence[object]) -> bool:
    """Whether a column of `values` stacks into an array of at least `SHARED_BYTES` numbers: a string
    column's width is only known once stacked, and a column of strings is seldom large."""
    leaves = jax.tree.leaves(values[0])
    return (all(np.asarray(leaf).dtype.kind not in "SU" for leaf in leaves)
            and len(values) * sum(np.asarray(leaf).nbytes for leaf in leaves) >= SHARED_BYTES)


def record_batch(rows: Sequence[Batch], *, shared: bool = False) -> Batch:
    """Numeric and text columns stacked by leaf, with object columns (a conversation's messages, a record's
    tools) kept as record lists, at every level of a nested record: a mapping every record holds with the same
    fields is batched field by field, so an opaque field in it leaves its neighbours stacked (row 9054: one
    held them all as a list). With `shared`, a column large enough to be worth it (`SHARED_BYTES`) is stacked
    into shared memory, for a loading worker to hand over without a copy."""
    if not rows:
        raise ValueError("a batch needs at least one record")
    if any(row.keys() != rows[0].keys() for row in rows[1:]):
        raise ValueError("the records of one batch must hold the same fields")
    batched: Batch = {}
    for name in rows[0]:
        values = [row[name] for row in rows]
        if all(_stacked(value) for value in values):
            batched[name] = _column(values, shared=shared and _shareable(values))
        elif all(isinstance(value, Mapping) and value and value.keys() == values[0].keys()
                 for value in values) and _stacks_any(fields := record_batch(values, shared=shared)):
            batched[name] = fields
        else:
            batched[name] = values
    return batched


def _stacks_any(batched: Batch) -> bool:
    """Whether a nested record's batch (`record_batch`) stacked any of its fields: one whose every field is
    opaque (a tool's names, its schema) stays its records' list, as a record of opaque fields alone is."""
    return any(not isinstance(column, list) for column in batched.values())


def _column(values: Sequence[object], *, shared: bool):
    """Stack each leaf into its final host or Grain shared-memory array without narrowing a mixed column."""
    def stack(*leaves):
        if len(leaves) == 1:
            return np.expand_dims(leaves[0], axis=0)
        dtype = column_dtype(leaves)
        if shared:
            out = pygrain.SharedMemoryArray((len(leaves), *np.shape(leaves[0])), dtype=dtype)
            return np.stack(leaves, out=out, casting="unsafe")
        return np.stack(leaves, dtype=dtype, casting="unsafe")

    try:
        return jax.tree.map(stack, *values)
    except ValueError as error:
        shapes = sorted({str(jax.tree.map(np.shape, value)) for value in values})
        raise Unstacked(f"the field's records do not stack: {'; '.join(shapes[:6])}") from error


def stacked(rows: Sequence[Batch], stack: Callable[[Sequence[Batch]], Batch]) -> Batch:
    """`rows` stacked into one batch by `stack`, with its failure to
    stack them said in terms of what to change. Every batch Dew makes of
    rows is stacked here, so a reader and the loading tuner that samples it
    refuse alike.

    The usual cause is a field of varying length, as token ids are before
    anything cuts or packs them. A batch function of the caller's own raises
    its own errors unchanged.
    """
    try:
        return stack(rows)
    except Unstacked as failed:
        raise ValueError(
            "the records of one batch hold a field in different shapes, and a batch "
            "stacks each field into one array: cut or pad a variable-length field, such "
            "as token ids, to one length, or pack documents into fixed windows (Training "
            "data, Packing). The shapes are in the cause below"
        ) from failed


class GlobalStream(Cursored):
    """Reads a global shuffled order cut into shares, checkpointed by global record count (`dew._position`).

    Global batch `k` is records `[k * batch, (k + 1) * batch)`, and share `p` of `n` reads every `n`th row
    from `p`, so checkpoints resume across process counts. `open_at(offset, balance_dealing=...)` returns an
    unstarted `Lowered` read with its lowering rules (`lowered_alike`), staged on `set_state` and consumed
    on first iteration; `order` and `plan` guard against mismatched resumes (`Plan.check`). Finite global
    orders pad exhausted shares so every share stops together (`ends`)."""

    def __init__(
        self,
        open_at: _OpenOffset,
        batch: int,
        plan: Plan,
        loading: Loading,
        *,
        resume: DataResume = "exact",
        endless: bool = True,
        published: Callable[[Mapping[str, object] | None], None] | None = None,
    ):
        self._open = open_at
        # The rules the read it reads took as its lowering made it, which its positions name, and the read a
        # restore made at its offset, which its first batch starts.
        self._noted: Mapping[str, str] = {}
        self._made: tuple[int, Lowered] | None = None
        # Each read's Grain position handed on as it is read, a closed reader's as None: what its loading
        # workers' positions carry beside their rows (`dew.data.readers.WorkerMirrors`, row 4339).
        self._published = published
        self.ends: Ends = "never" if endless else "together"
        self._batch = batch
        self._order = json.dumps(plan.spelled_order(), sort_keys=True)
        self._records = 0
        self._reads: pygrain.DatasetIterator[Batch] | None = None
        self._loading = loading
        self._base_plan = plan
        self._plan = plan
        self._plan_record = plan.record()  # Rebuilt only when a restored cursor resolves another dealing.
        self._resume: DataResume = resume
        self.manifest_changes: tuple[str, ...] = ()
        self.stop_seconds = loading.stop_seconds

    @property
    def _balance_dealing(self) -> str:
        from dew.data.balance import resolved_dealing
        return resolved_dealing(self._plan.rules)

    def __iter__(self) -> Iterator[Batch]:
        return self

    def __next__(self) -> Batch:
        if self._reads is None:
            kept, self._made = self._made, None
            made = (kept[1] if kept is not None and kept[0] == self._records
                    else self._open(self._records, balance_dealing=self._balance_dealing))
            self._reads, self._noted = iter(made.read), made.rules
        batch = next(self._reads)
        # Counted after the batch: a step the stream did not deliver is not
        # a step a resume may skip.
        self._records += self._batch
        if self._published is not None:
            self._published(self._reads.get_state())
        return batch

    def seek(self, records: int) -> None:
        """Seek to `records` within the admitted plan/balance dealing, keeping a staged reader there."""
        if self._records == records and (
            self._reads is not None or (self._made is not None and self._made[0] == records)
        ):
            return
        kept = self._made if self._made is not None and self._made[0] == records else None
        self.close()
        self._records, self._made = records, kept

    def cursor(self) -> _position.Global:
        from dew.data.plan import lowered

        return _position.Global(records=self._records, order=self._order,
                                plan=lowered(self._plan_record, self._noted))


    @property
    def records(self) -> int:
        return self._records

    @property
    def order(self) -> str:
        """The order's description, which a saved position is compared against."""
        return self._order


    def identity(self) -> str:
        """The plan's identity (`Plan.identity`), which a pool agrees before it reads: hosts whose copies of a
        corpus hold other records, or whose steps make other values, are refused however the sources describe
        themselves."""
        return self._plan.identity()

    def set_state(self, state: bytes) -> None:
        saved = _position.read(state)
        changes = self.manifest_changes if saved.plan is None else self._base_plan.check(
            saved.plan, resume=self._resume)
        if saved.completed:
            raise ValueError(
                f"the saved data position is {saved.records} records into a phased run "
                f"past {len(saved.completed)} phase(s), and this run reads one order "
                f"({self._order}); resume it with the phases that wrote it"
            )
        from dew.data.plan import same_order, saved_version

        # The saved order as its plan's version described its stages (`Plan.order_under`).
        if not same_order(saved.order, self._base_plan.order_under(saved_version(saved.plan))):
            raise _position.PlanChanged(
                ("order",),
                f"the saved data position is {saved.records} records into "
                f"{saved.order}, and this run reads {self._order}; a record count "
                f"is a place in one order and another place in another, so resume "
                f"the corpus, record count and seed the checkpoint was written with"
            )
        if saved.plan is None:
            resolved_plan, dealing = self._plan, self._balance_dealing
        else:
            from dew.data.balance import resolved_dealing
            dealing = resolved_dealing(record(saved.plan.get("rules", {}), "saved data plan rules"))
            resolved_plan = self._base_plan.with_balance_dealing(dealing)
        kept = (self._made if self._made is not None and self._made[0] == saved.records
                and self._balance_dealing == dealing else None)
        if saved.plan is not None and saved.records:
            from dew.data.plan import lowered_alike
            made = self._open(saved.records, balance_dealing=dealing)
            lowered_alike(saved.plan, made.rules)
            kept = saved.records, made
        self.close()
        self.manifest_changes, self._records, self._made = changes, saved.records, kept
        self._plan, self._plan_record = resolved_plan, resolved_plan.record()
        self._noted = kept[1].rules if kept is not None else {}

    def close(self) -> None:
        reads, self._reads, self._made = self._reads, None, None
        if reads is not None:
            if self._published is not None:
                self._published(None)
            with self._loading.announced_stop():
                reads.close()


class Lowered(NamedTuple):
    """A share's read as its lowering made it (`dew.data.lowering._Build.lowered`), none of it started, and
    the rules that lowering took making it (`dew.data.plan.LOWERED`), which its positions name."""

    read: pygrain.IterDataset[Batch] | pygrain.DatasetIterator[Batch]
    rules: Mapping[str, str]


@runtime_checkable
class GlobalReader(Protocol):
    @property
    def records(self) -> int: ...
    @property
    def order(self) -> str: ...
    def __next__(self) -> Batch: ...
    def get_state(self) -> Position: ...
    def set_state(self, state: bytes) -> None: ...
    def seek(self, records: int) -> None: ...
    def close(self) -> None: ...
    def identity(self) -> str: ...


@dataclasses.dataclass(frozen=True)
class Ranges:
    """Consecutive ranges of `counts` items each, as an indexed store's shards hold their records, a run's
    phases its records and a ramp's stages its batches: which range holds an item (`locate`, or `holding`
    where a range that runs on follows them), where a range starts (`start`) and the items of them all. A
    range of no items holds none, so an item is never located in one."""

    counts: tuple[int, ...]

    @classmethod
    def ending(cls, ends: Sequence[int]) -> Ranges:
        """The ranges that end at each of `ends`, the first starting at 0."""
        return cls(tuple(end - start for start, end in itertools.pairwise((0, *ends))))

    @functools.cached_property
    def ends(self) -> tuple[int, ...]:
        return tuple(itertools.accumulate(self.counts))

    def __len__(self) -> int:
        return self.ends[-1] if self.ends else 0

    def start(self, index: int) -> int:
        """Where range `index` starts: past the last, where the range that runs on after them does."""
        return self.ends[index - 1] if index else 0

    def locate(self, position: int) -> tuple[int, int]:
        """The range that holds the item at `position` of them all, and its place in that range."""
        if not 0 <= position < len(self):
            raise IndexError(position)
        index = self.holding(position)
        return index, position - self.start(index)

    def holding(self, position: int) -> int:
        """The range that holds the item at `position`, one past the last for an item past them all:
        the range that runs on after them, as a run's last phase or a ramp's final batch does."""
        return bisect.bisect_right(self.ends, position)


def phase_ends(ends: Sequence[int | None], unit: Literal["step", "token", "record"]) -> tuple[int, ...]:
    """The ends of every phase but the last, which runs on (`None`), each past the one before it and
    above zero, counted in `unit`s: steps or committed tokens where a run writes its phases (`Phases`),
    records where it reads them (`PhasedStream`)."""
    if not ends or ends[-1] is not None:
        raise ValueError(f"phases need one end per phase, in {unit}s, the last None, which runs on")
    bounded = tuple(end for end in ends[:-1] if end is not None)
    rising = all(later > earlier for earlier, later in itertools.pairwise((0, *bounded)))
    if len(bounded) != len(ends) - 1 or not rising:
        raise ValueError(f"every phase but the last ends at a {unit}, past the one before it and above "
                         f"zero, not {list(ends)}")
    return bounded


def phase_at(ends: Sequence[int | None], at: int) -> int:
    """The phase that reads `at`, a record or a step on the phases' clock: the first whose end, known, is
    past it; the last phase's, whose end none states, where none is."""
    return next((index for index, end in enumerate(ends) if end is None or at < end), len(ends))


class PhasedStream(Cursored):
    """Reads one global order per phase (`GlobalReader`), switching at step or committed-token boundaries.

    Phase `k` starts at record zero when the global count reaches phase `k - 1`'s end. Saved positions
    (`position.Global`) hold the global count, current phase order/plan, and completed phases with ends,
    allowing later phases to be appended or moved while refusing changes to completed phases or the current
    phase's already-read prefix. Single-order checkpoints resume into phase 0. On the committed-token clock
    (`tokens`), phase ends resolve when commits reach each token budget (`ending`); under a batch ramp
    (`ramp`), step-clock phases end at `records_through` and each phase opens stepping by the ramp from its
    start (`DataPartition.ramp`, `stages_from`)."""

    ends: Ends = "never"

    def __init__(self, phases: Sequence[tuple[Callable[[tuple[int, ...], tuple[Stage, ...], tuple[int, ...],
                                                        tuple[str, ...]], GlobalReader], int | None]],
                 stop_seconds: float, *, batches: Sequence[int], staging: PhaseStaging | None = None,
                 tokens: Sequence[int | None] | None = None, steps: Sequence[int | None] | None = None,
                 ramp: Sequence[Stage] | None = None,
                 order_records: Callable[[tuple[int, ...], tuple[int, ...], tuple[str, ...]],
                                         int | None] | None = None):
        ends = [end for _, end in phases]
        if len(batches) != len(phases):
            raise ValueError(f"phases need one batch each: {len(phases)} phases and {len(batches)} batches")
        self.batches, self._staging = tuple(batches), staging
        if tokens is None:
            phase_ends(ends, "record")
        elif any(end is not None for end in ends) or len(tokens) != len(ends):
            raise ValueError("a phase on the token clock ends where the run's commits reach its tokens, "
                             "so it has no end in records until the run reaches it")
        self._tokens = None if tokens is None else tuple(tokens)
        self._ends: list[int | None] = ends[:-1]
        self._open = [open_phase for open_phase, _ in phases]
        self._streams: dict[int, GlobalReader] = {}
        self._ramp: tuple[Stage, ...] = ()
        self._shifts: dict[int, int] = {}
        self._dealings: dict[int, str] = {}
        self._records, self._current, self._ramped = 0, None, False
        self.stop_seconds = stop_seconds
        self._steps = None if steps is None else tuple(steps)
        self._order_records = order_records
        if ramp is not None:
            self._configure_ramp(ramp)
        for index in range(len(phases) if tokens is None else 1):
            self._stream(index)

    def _configure_ramp(self, stages: Sequence[Stage]) -> bool:
        if self._steps is None:
            raise TypeError("phases on the committed-token clock end at the step whose commit reaches their "
                            "tokens, which a batch ramp's steps cut no other way; a token budget refuses a "
                            "ramp alike")
        final = stages[-1].batch
        if any(batch != final for batch in self.batches):
            raise TypeError(f"a batch ramp grows the run's batch to {final} rows, and these phases read "
                            f"{list(self.batches)}; phases of other batches stage the run themselves, so "
                            "ramp phases of the ramp's one batch")
        applied = tuple(stages)
        if self._ramped and self._ramp == applied:
            return False
        for index in range(len(self._open)):
            if (stream := self._streams.pop(index, None)) is not None:
                stream.close()
        self._ends = [None if until is None else records_through(applied, until)
                      for until in self._steps[:-1]]
        self._ramped, self._ramp = True, applied
        return True

    def ramp(self, stages: Sequence[Stage]) -> None:
        """End each phase after its steps as a batch ramp's `stages` cut them (`Ramp.stages`)."""
        if self._configure_ramp(stages):
            for index in range(len(self._open)):
                self._stream(index)

    @property
    def stages(self) -> tuple[Stage, ...]:
        """Its phases' batches on the step clock, each from the record it begins a stage at (`PhaseStaging`);
        none on the token clock."""
        return () if self._staging is None else self._staging.stages

    @property
    def staged_at(self) -> tuple[int, ...]:
        """The records each later phase that begins a stage (`PhaseStaging.begins`) begins at as a batch ramp
        cuts the run (`ramp`), which the ramp's stages state beside its rows' (`RampedStream.stages`)."""
        staging = self._staging
        return () if not self._ramped or staging is None else tuple(
            end for phase, end in enumerate(self._ends, 1) if end is not None and staging.begins(phase))

    def __iter__(self) -> Iterator[Batch]:
        return self

    def _shift(self, phase: int) -> int:
        """The records of `phase` its order's own reader was opened past (`_shifts`, a restart's), 0 for
        most."""
        return self._shifts.get(phase, 0)

    def _stream(self, phase: int) -> GlobalReader:
        """Phase `phase`'s reader, opened with the ends of the phases before it (`_opened`)."""
        if phase not in self._streams:
            self._streams[phase] = self._opened(phase, self._ends, self._shifts, self._dealings)
        return self._streams[phase]

    def _opened(self, phase: int, ends: Sequence[int | None], shifts: Mapping[int, int],
                dealings: Mapping[int, str]) -> GlobalReader:
        """Phase `phase`'s reader continuing prior phases ending at `ends`, shifted by `shifts`, and dealt
        under `dealings`, stepping by any active ramp from this phase's start."""
        from dew.data.balance import prior_dealings
        before = tuple(end for end in ends[:phase] if end is not None)
        if len(before) < phase:
            raise ValueError(f"phase {phase} opens where the phases before it end, which the run has not "
                             "reached")
        dealt = stages_from(self._ramp, self._start(phase, ends) + shifts.get(phase, 0)) if self._ramp else ()
        return self._open[phase](
            before, dealt, tuple(shifts.get(index, 0) for index in range(phase)),
            prior_dealings(phase, dealings))

    def _start(self, phase: int, ends: Sequence[int | None] | None = None) -> int:
        """The record phase `phase` starts at, where the phases end at `ends` (this run's)."""
        start = (self._ends if ends is None else ends)[phase - 1] if phase else 0
        if start is None:
            raise ValueError(f"phase {phase} starts where the run has not reached")
        return start

    def _resolve(self, phase: int, end: int | None) -> None:
        """Phase `phase` of the token clock ends at `end` records, or at none the run has reached; the
        phases after it, opened at its old end, open again where they now start."""
        if self._ends[phase] == end:
            return
        if end is not None and end < self._start(phase):
            raise ValueError(f"phase {phase} cannot end at record {end}, before it starts")
        self._ends[phase] = end
        for later in [index for index in self._streams if index > phase]:
            if later == self._current:
                self._current = None
            self._streams.pop(later).close()

    def __next__(self) -> Batch:
        if self._staging is not None:
            # Refused at its first batch, by the rule a position it was restored to names (`set_state`).
            self._staging.aligned()
        phase = phase_at(self._ends, self._records)
        if phase != self._current:
            if self._current is not None:
                self._streams[self._current].close()
            stream = self._stream(phase)
            stream.seek(self._records - self._start(phase) - self._shift(phase))
            self._current = phase
        stream = self._streams[phase]
        # The stream's own count, which it advances only for a batch it
        # delivered; its checkpoint envelope is for checkpoints.
        before = stream.records
        batch = next(stream)
        read = stream.records - before
        end = self._ends[phase] if phase < len(self._ends) else None
        if end is not None and self._records + read > end:
            if not self._ramped:
                raise ValueError(
                    f"a step of {read} records crossed the phase boundary at record "
                    f"{end}; phases end on step boundaries"
                )
            # A ramp's step ends the phase inside this batch: its first records to the end, each share
            # holding every count-th of them from its own place (`RampedStream`), the rest none of the run's.
            kept, read = (end - self._records) // (read // rows_of(batch)), end - self._records
            batch = take_batch(batch, slice(kept))
        self._records += read
        return {**batch, PHASE: Phase(phase)}


    def cursor(self) -> _position.Global:
        return self.at(self._records)

    def at(self, records: int) -> _position.Global:
        """This run's place where it has read `records` records: their phase, the phases before it with their
        ends, and its plans and origin. A batch ramp's count (`RampedStream.cursor`) stands apart from the
        records these phases have read, ahead of them where a resume skips the start of a batch and behind
        them where the ramp buffers its rest, and the place is its count's."""
        # The phase of the last record read: at a boundary nothing of the next
        # phase is read yet, so the finished one is still current and a
        # resume may change what follows it or extend it. A phase the token
        # clock ended is completed where it ended, as no list of phases
        # says where that is.
        if self._tokens is not None:
            phase = phase_at(self._ends, records)
        else:
            phase = phase_at(self._ends, records - 1) if records else 0
        plans = [_place(self._stream(index)).plan for index in range(phase + 1)]
        completed = tuple((self._stream(index).order, self._start(index + 1)) for index in range(phase))
        return _position.Global(
            records=records,
            order=self._stream(phase).order,
            completed=completed,
            plan={"phases": plans} if any(plan is not None for plan in plans) else None,
            tokens=() if self._tokens is None else tuple(int(end) for end in self._tokens[:phase]
                                                         if end is not None),
            origin=self._shift(phase),
            shifts=tuple(self._shift(index) for index in range(phase)) if self._shifts else (),
            # A run an earlier Dew staged saved again as it was saved, so each resume stages it alike.
            stages=None if self._staging is not None and self._staging.earlier else _position.STAGES,
        )

    def set_state(self, state: bytes) -> None:
        from dew.data.balance import saved_phase_dealings
        saved = _position.read(state)
        unread = bool(saved.completed) and saved.records == saved.completed[-1][1] and not saved.origin
        ends, shifts = self._restored_ends(saved), saved.shifted
        dealings = saved_phase_dealings(saved.plan, len(saved.completed), unread=unread)
        staged: dict[int, GlobalReader] = {}

        def stream(index: int) -> GlobalReader:
            if index not in staged:
                staged[index] = self._opened(index, ends, shifts, dealings)
            return staged[index]

        try:
            self._compared(saved, ends, shifts, stream)
        except BaseException:
            for reader in staged.values():
                reader.close()
            raise
        for reader in self._streams.values():
            reader.close()
        self._current = None
        self._ends, self._shifts, self._dealings = ends, shifts, dealings
        self._streams, self._records = staged, saved.records
        if self._tokens is None:  # Every phase of the step clock open, as the run opened them.
            for index in range(len(self._open)):
                self._stream(index)
        if self._staging is not None:
            # Staged by the rule it was saved under: an earlier Dew's where a run of phases (phases it
            # completed, or its plan's) names none (`_position.STAGES`), a single order's resumed into phases
            # by this Dew's.
            phased = bool(saved.completed) or (saved.plan is not None and "phases" in saved.plan)
            self._staging.restored(earlier=saved.stages is None and phased)

    def _restored_ends(self, saved: _position.Global) -> list[int | None]:
        """The ends a restore of `saved` reads by: this run's on the step clock; on the token clock, those its
        commits reached and none past them, refused where its phases ended at other tokens."""
        ends = list(self._ends)
        if self._tokens is None:
            return ends
        if len(saved.completed) > len(ends):
            raise _position.PlanChanged(("phases",), f"the saved run finished {len(saved.completed)} phases, "
                                        f"and this run has {len(ends) + 1}")
        finished = self._tokens[:len(saved.completed)]
        if saved.tokens != finished:
            # Its records end where the saved run's commits reached the phases' tokens, which a phase ending
            # at other tokens would read on from as though the run had reached them.
            raise _position.PlanChanged(("phases.tokens",),
                                        f"the saved run finished its phases at {list(saved.tokens)} "
                                        f"committed tokens, and this run's end at {list(finished)}; a phase "
                                        "the run has read cannot change under it")
        for index in range(len(ends)):
            end = saved.completed[index][1] if index < len(saved.completed) else None
            if end is not None and end < self._start(index, ends):
                raise ValueError(f"phase {index} cannot end at record {end}, before it starts")
            ends[index] = end
        return ends

    def _compared(self, saved: _position.Global, ends: Sequence[int | None], shifts: Mapping[int, int],
                  stream: Callable[[int], GlobalReader]) -> None:
        """Refuse `saved` where this run's phases, ending at `ends` and opened past `shifts`, read otherwise:
        each phase's saved order and plan given to its own reader (`stream`, `GlobalStream.set_state`), a
        position with no plan compared by its orders as this Dew describes them."""
        from dew.data.plan import same_order

        # A phase the run ended the one before at and read nothing of yet (a token schedule's, saved at the
        # step whose commit opened it) opens as this run writes it: its order's saved start binds nothing a
        # resume holds the run to, the phases before it everything.
        unread = bool(saved.completed) and saved.records == saved.completed[-1][1] and not saved.origin
        if saved.plan is not None:
            plans = saved.plan.get("phases") if "phases" in saved.plan else [saved.plan]
            if not isinstance(plans, list) or len(plans) != len(saved.completed) + 1:
                raise ValueError("saved phase plans do not cover the completed and current phases")
            for index, plan in enumerate(plans[:len(saved.completed)] if unread else plans):
                if index >= len(self._open) or (plan is not None and not isinstance(plan, Mapping)):
                    raise _position.PlanChanged(("phases",), "a saved phase is not part of this run")
                end = saved.completed[index][1] if index < len(saved.completed) else saved.records
                order = saved.completed[index][0] if index < len(saved.completed) else saved.order
                stream(index).set_state(_position.encode(_position.Global(
                    records=end - self._start(index, ends) - shifts.get(index, 0), order=order, plan=plan)))
        planless = saved.plan is None
        for index, (order, end) in enumerate(saved.completed):
            if (index >= len(ends) or ends[index] != end
                    or (planless and not same_order(order, stream(index).order))):
                raise _position.PlanChanged(
                    (f"phases.{index}",),
                    f"the saved run finished phase {index} reading {order} to record "
                    f"{end}, and this run's phase {index} is not that; a phase the "
                    f"run has read cannot change under it"
                )
        phase = len(saved.completed)
        if phase >= len(self._open) or (planless and not unread
                                        and not same_order(saved.order, stream(phase).order)):
            raise _position.PlanChanged(
                (f"phases.{phase}",),
                f"the saved position is {saved.records} records into phase {phase}, "
                f"reading {saved.order}, and this run's phase {phase} reads something "
                f"else; resume with the order the checkpoint was written in"
            )
        end = ends[phase] if phase < len(ends) else None
        if end is not None and saved.records > end:
            raise _position.PlanChanged(
                (f"phases.{phase}",),
                f"the saved run has read {saved.records} records, past this run's end "
                f"of phase {phase} at {end}"
            )

    def restarted(self, steps: int, saved: bytes | None) -> bytes:
        """This run's position where a resume starts its data again at step `steps`, the run's, from `saved`,
        its position under another data plan where it is readable: the phase the run's progress stands in
        opened at its own start, its order's reader shifted by the records the run had read of it
        (`_position.Global.origin`), so every boundary falls where the run's progress places it. On the step
        clock the progress is `steps`, the records this stream's own batches make of them; on the token clock
        the phases the run's commits ended, at the records `saved` states, or none where nothing of `saved` is
        readable, its committed tokens then ending them from the start (`dew.training._fit.stage_reached`).
        Its data started again by this Dew, it stages by this Dew's rule (`_position.STAGES`)."""
        if self._staging is not None:
            self._staging.restored(earlier=False)
        if self._tokens is None:
            records = 0
            for phase, batch in enumerate(self.batches):
                end = self._ends[phase] if phase < len(self._ends) else None
                held = steps if end is None else min(steps, (end - self._start(phase)) // batch)
                records, steps = records + held * batch, steps - held
                if not steps:
                    break
            return self.placed(records, saved)
        place = None if saved is None else _position.decode(saved)
        if place is None:
            return self.get_state()
        phase, records = min(len(place.completed), len(self._ends)), place.records
        for index in range(len(self._ends)):
            self._resolve(index, place.completed[index][1] if index < phase else None)
        tokens = tuple(int(end) for end in self._tokens[:phase] if end is not None)
        shifts = tuple(place.shifted.get(index, 0) for index in range(phase))
        opened = {**dict(enumerate(shifts)), phase: records - self._start(phase)}
        plan, dealings = self._dealt(place, phase)
        completed = tuple((self._order(index, opened, dealings), place.completed[index][1])
                          for index in range(phase))
        return _position.encode(_position.Global(
            records=records, order=self._order(phase, opened, dealings), completed=completed, tokens=tokens,
            origin=opened[phase], shifts=shifts if any(shifts) else (), plan=plan))

    def skipped(self, state: bytes) -> int:
        """The records before `state`, a batch ramp's count, of the batch its phase's order reads it inside
        (`ramp`), skipped once its phase reopens there (`resumed`); none for a phase `set_state` refuses."""
        place = _position.read(state)
        phase = len(place.completed)
        if phase >= len(self.batches):
            return 0
        return (place.records - self._start(phase) - place.origin) % self.batches[phase]

    def resumed(self, state: bytes) -> None:
        """`set_state` at a batch ramp's count: the place checked as the count's, then its phase reopened at
        the start of the batch it stands inside (`skipped`)."""
        skip = self.skipped(state)
        self.set_state(state)
        self._records -= skip

    def order_end(self) -> int | None:
        """The run's count where its last phase's order ends under a ramp (`ramp`): its records as the plan
        its reader is opened by reads them, past the ends of the phases before it and the shifts restarts
        opened each past (`_opened`), and past its own shift; None where it runs on."""
        last = len(self._open) - 1
        if self._order_records is None or not self._ramped:
            return None
        from dew.data.balance import prior_dealings
        before = tuple(end for end in self._ends[:last] if end is not None)
        records = self._order_records(
            before, tuple(self._shift(index) for index in range(last)),
            prior_dealings(last, self._dealings))
        return None if records is None else self._start(last) + self._shift(last) + records

    def placed(self, records: int, saved: bytes | None = None) -> bytes:
        """This run's position on the step clock where its progress has read `records` records, the phase
        that reads the next opened at its own start, its order's reader shifted by the records the run had
        read of it (`restarted`; a ramp's, `RampedStream.restarted`), at a phase's end the next phase at its
        start; each phase before it past the shift an earlier restart opened it past, as the run's position
        `saved` states it, else as this run holds it, so each later phase continues what it trained."""
        phase = phase_at(self._ends, records)
        place = None if saved is None else _position.decode(saved)
        held = self._shifts if place is None else place.shifted
        shifts = tuple(held.get(index, 0) for index in range(phase))
        opened = {**dict(enumerate(shifts)), phase: records - self._start(phase)}
        plan, dealings = self._dealt(place, phase)
        completed = tuple((self._order(index, opened, dealings), self._start(index + 1))
                          for index in range(phase))
        return _position.encode(_position.Global(
            records=records, order=self._order(phase, opened, dealings), completed=completed,
            origin=opened[phase], shifts=shifts if any(shifts) else (), plan=plan))

    def _dealt(self, place: _position.Global | None, phase: int) -> tuple[dict | None, Mapping[int, str]]:
        """The plans and balance dealings of the phases before `phase` where a restart opens `phase` again:
        each phase the run's position `place` completed and this run reads alike (its reader restored to
        the phase's saved end under its saved plan, `GlobalStream.set_state`) by the rule it was dealt by
        there (`resolved_dealing`), so the restart's orders, and each later phase continuing a corpus they
        share, read it as the run did; any other phase by this run's rule. The plans kept ride the restart's
        position (`_position.Global.plan`, its own phase planless), which its restore checks again
        (`_compared`). None and this run's dealings where `place` states no plan."""
        if place is None or place.plan is None:
            return None, self._dealings
        from dew.data.balance import resolved_dealing

        plans = place.plan.get("phases") if "phases" in place.plan else [place.plan]
        carried: list[Mapping | None] = []
        dealings: dict[int, str] = {}
        for index in range(phase):
            plan = plans[index] if index < len(place.completed) and isinstance(plans, list) else None
            rules = plan.get("rules") if isinstance(plan, Mapping) else None
            if not isinstance(rules, Mapping):
                carried.append(None)
                continue
            dealing = resolved_dealing(rules)
            order, end = place.completed[index]
            reader = self._opened(index, self._ends, place.shifted, {**dealings, index: dealing})
            try:
                reader.set_state(_position.encode(_position.Global(
                    records=end - self._start(index) - place.shifted.get(index, 0), order=order, plan=plan)))
            except _position.PlanChanged:
                carried.append(None)  # A phase this run reads otherwise: dealt by this run's rule.
                continue
            finally:
                reader.close()
            carried.append(plan)
            dealings[index] = dealing
        return {"phases": [*carried, None]}, dealings

    def _order(self, phase: int, shifts: Mapping[int, int], dealings: Mapping[int, str] | None = None) -> str:
        """Phase `phase`'s order where a restart opened the phases past `shifts` (`_opened`), the phases
        dealt by `dealings` (this run's where None)."""
        dealings = self._dealings if dealings is None else dealings
        if dealings == self._dealings and all(shifts.get(index, 0) == self._shift(index)
                                              for index in range(phase + 1)):
            return self._stream(phase).order
        reader = self._opened(phase, self._ends, shifts, dealings)
        try:
            return reader.order
        finally:
            reader.close()

    def ending(self, state: bytes) -> bytes:
        """`state`, a position of this run on the committed-token clock, with the phase it stands in
        ended where it stands and the next opened there: where the run's commits reached the phase's
        tokens, which the trainer reads (`dew.training.Trainer.fit`)."""
        if self._tokens is None:
            raise ValueError("phases on the step clock end at the steps they were written with")
        self.set_state(state)
        phase = phase_at(self._ends, self._records)
        if phase >= len(self._ends):
            raise ValueError("the last phase runs on; it has no end to reach")
        self._resolve(phase, self._records)
        return self.get_state()

    def identity(self) -> str:
        # A phase on the token clock opens where the run reaches it: the pool agrees on those open (the
        # trainer agrees again as it opens a later one) and on where every phase ends.
        ends = (f"records {list(self._ends)}" if self._tokens is None
                else f"committed tokens {list(self._tokens)}")
        return "; ".join([*(self._streams[index].identity() for index in sorted(self._streams)),
                          f"phases ending at {ends}"])

    def close(self) -> None:
        if self._current is not None:
            self._streams[self._current].close()
        self._current = None


class StepPhases(Forwarding):
    """Reads phases on the step clock one after another, each its own stream, opened at the step the
    phase before it ends: a read per share among them, cut per share where its order is (a stream batched
    by its tokens after steps that drop rows), whose records no global count places. Phase `p` reads
    `ends[p] - ends[p - 1]` batches, one a step, its last running on (None); each batch says the phase it
    was read in (`PHASE`). Each phase's reader is made where the run enters it and read from its first step
    (`opened`, which a run's statistics count it from), what it reads and where it ends stated before it
    opens (`stated`, its loader's `Loader.stated`), so the pool agrees every phase's (`identity`) and the
    run takes where the phases end (`ends`) with no later phase's reader made, nor a finished one's made
    again; its stop, its stop's budget and its close are the open phase's (`Forwarding`). Its position is
    the phase it stands in, the steps the run has read, and that phase's reader's own position, which
    resumes it as its own; a phase the run completed is refused where this run's ends it elsewhere or
    reads it otherwise. What a phase's reader read ahead of its end is never trained on: the next phase
    reads its own from its first step. Its stages (`stages`, `PhaseStaging`) state each phase from its first
    step, as `PhasedStream`'s do.

    A read on the committed-token clock (`tokens`, the committed tokens each phase ends at, the last's where
    the data ends or None) knows no phase's end in steps ahead: the trainer ends the phase it stands in at
    the step whose commit reaches its tokens (`ending`), from the position that step's batch left
    (`dew.training._fit.phases_ended`), so what its reader read past that step is none of the run's, and
    the position carries the steps it ended at and the tokens it ended by, which a restore holds this run's
    to; a phase one commit passed ends where it starts, reading nothing, a corpus it shares carried through
    it as it stands. It has no stages, its phases beginning where the run's commits reach them.

    A corpus phases share continues from where the earlier phase left it (`shared`, each phase's mix
    members later phases read on, by member key, and the corpus each is): every draw of it the run trained
    is trained once, none lost (`_Frontier`). Each batch says the draws it trains (`DRAWS`), which it reads
    off and drops; at a boundary each such member's earliest position in the ending phase's (the mix's own,
    or the copy a packer or shuffle replays from) is its low pull, and the next phase that reads the corpus
    starts it there, drawing past the pulls the run trained (`dew.data.mixing.Stamping`). Its position holds
    what it carries to later phases (`carried`) and the draws trained in the phase it stands in
    (`trained`), each empty in a position saved before phases shared corpora."""

    CONTINUES: ClassVar[str] = "stamped"
    """The `phases` rule a read of phases that share a corpus records in its position (docs/design/data.md,
    the rules): a later phase continues a shared corpus from the stamped draws the run trained
    (`_Frontier`). A plan of 13 reads no such phases (`dew.data.compile`)."""

    def __init__(self, readers: Sequence[Callable[[], Iterator[Batch]]], ends: Sequence[int | None], *,
                 batches: Sequence[int], stated: Sequence[_PhaseStated],
                 opened: Callable[[int], None] = lambda phase: None,
                 shared: Sequence[Mapping[str, str]] = (), tokens: Sequence[int | None] | None = None,
                 staging: PhaseStaging | None, shares: int):
        if len(readers) != len(ends) or len(batches) != len(ends) or len(stated) != len(ends):
            raise ValueError(f"phases need one end, one batch and one statement each: {len(readers)} phases, "
                             f"{len(ends)} ends, {len(batches)} batches, {len(stated)} statements")
        if tokens is not None and (len(tokens) != len(ends) or any(end is not None for end in ends)):
            raise ValueError("a phase on the token clock ends where the run's commits reach its tokens, so "
                             "it has no end in steps until the run reaches it")
        self._make, self._ends, self._opened, self._shares = list(readers), list(ends[:-1]), opened, shares
        # Each phase's statement, read once a field rule and resolved balance dealing (`_statement`).
        self._statements = list(stated)
        self._stated: dict[tuple[int, int, bool, str | None, str], tuple[str, Ends]] = {}
        self._phase_dealings: dict[int, str] = {}
        self._tokens = None if tokens is None else tuple(tokens)
        self.batches = tuple(batches)
        if (staging is None) != (tokens is not None):
            raise ValueError("phases on the step clock stage the run (`PhaseStaging`), on the token clock "
                             "none, beginning where the run's commits reach them")
        self._staging = staging
        self._readers: dict[int, Iterator[Batch]] = {}
        self._steps = 0
        self._current: int | None = None
        self._source: Iterator[Batch] | None = None
        self._shared = [dict(members) for members in shared] or [{} for _ in readers]
        # By corpus, each mix read's position of it as the phase before left it, its low pull and the pulls
        # past it the run trained; and the draws trained by mix read and member in the phase it stands in.
        self._carried: dict[str, list[Left]] = {}
        self._trained: dict[tuple[str, str], _Frontier] = {}
        # The corpora whose carried draws a phase read per share left, which hold its share's alone.
        self._apart: set[str] = set()
        # Whether the phase it read last, and left, kept a position any process count reads (`_left`).
        self._translates = False

    def __iter__(self) -> Iterator[Batch]:
        return self

    @property
    def stages(self) -> tuple[Stage, ...]:
        """Each phase's batch from its first step (`PhaseStaging`), as `PhasedStream`'s; none on the token
        clock."""
        return () if self._staging is None else self._staging.stages

    @property
    def in_process(self) -> bool:
        """Whether the phase it reads, or reads first, reads in the training process (`ReadsInProcess`)."""
        source = self._source if self._source is not None else self._reader(phase_at(self._ends, self._steps))
        return isinstance(source, ReadsInProcess) and source.in_process

    def _reader(self, phase: int) -> Iterator[Batch]:
        if phase not in self._readers:
            self._readers[phase] = self._make[phase]()
        return self._readers[phase]

    def _stream(self, phase: int, *, carry: bool = True) -> Iterator[Batch]:
        """Phase `phase`'s reader, read from here on, the one read before it closed: the corpora the phase
        before left that it reads on carried into it (`carry`; a restore's own position holds them)."""
        if phase != self._current:
            self._left()
            self._source, self._current = self._reader(phase), phase
            if carry:
                self._started(phase, self._source)
            self._opened(phase)
        assert self._source is not None
        return self._source

    def _left(self, *, carry: bool = True) -> None:
        """The phase it reads left, its reader closed: the corpora it shares carried on from the draws the run
        trained (`_carry_from`) where it `carry`, and not where a restore's position holds them."""
        if self._current is not None:
            closing = self._readers.pop(self._current)
            if carry:
                # Whether the phase it read last kept a position any process count reads, which a boundary
                # save that holds no reader's says for it (`get_state`, `dew._position.translates`); a reader
                # a restore retires says nothing, the restored position saying it.
                own = closing.get_state() if isinstance(closing, Checkpointable) else None
                self._translates = own is not None and _position.translates(
                    own if isinstance(own, bytes) else json.dumps(own).encode())
                self._carry_from(self._current)
            closed(closing)
        self._current, self._source = None, None

    def _unread(self, phase: int) -> bool:
        """Whether phase `phase` is one the run ended the one before at and has read nothing of (a token
        schedule's, at the step whose commit opened it), which no reader of it need be opened to save."""
        return bool(phase) and phase != self._current and self._steps == self._ends[phase - 1]

    def __next__(self) -> Batch:
        if self._staging is not None:
            # Refused at its first batch, by the rule a position it was restored to names (`set_state`).
            self._staging.aligned()
        phase = phase_at(self._ends, self._steps)
        batch = dict(next(self._stream(phase)))
        self._steps += 1
        draws = batch.pop(DRAWS, None)
        if self._shared[phase]:
            if not isinstance(draws, Draws):
                raise ValueError(f"phase {phase}'s batch holds no draws ({DRAWS!r}), which the phase "
                                 "after it continues its shared corpora from: a host step that rebuilds "
                                 "batches keeps the field")
            for node, member, pull, position in draws.draws:
                frontier = self._trained.get((node, member))
                if frontier is None:
                    raise ValueError(f"phase {phase} trained a draw of mix read {node}, which its position "
                                     "at its start names not: read the phases that share a corpus in the "
                                     "same loading workers")
                frontier.add(pull, position)
        batch[PHASE] = Phase(phase)
        return batch

    def _carry_from(self, phase: int) -> None:
        """Each corpus phase `phase`, just left, shares with a later phase, as the run left it
        (`_Frontier.left`), by mix read in the order the phase's position named them, carried to the phase
        that reads it next (`carried`): held apart a share (`apart`) where the phase's reads are its
        share's alone, its reader's position no other process count's (`_translates`, `_left`)."""
        for member, corpus in self._shared[phase].items():
            self._carried[corpus] = [frontier.left() for (_, held), frontier in self._trained.items()
                                     if held == member]
            (self._apart.discard if self._translates else self._apart.add)(corpus)
        self._trained.clear()

    def _started(self, phase: int, reader: Iterator[Batch]) -> None:
        """The draws phase `phase`, opening, continues each corpus it shares from (`trained`), by mix read
        and member: each read's position of it at the start (`dew.data.mixing.mix_reads`)."""
        from dew.data.mixing import _Frontier, mix_reads

        members = self._shared[phase]
        if not members:
            return
        if not isinstance(reader, Checkpointable):
            raise TypeError(f"phase {phase}'s stream keeps no position for its shared corpora")
        own = reader.get_state()
        state = json.loads(own) if isinstance(own, bytes) else json_value(own, "a phase's position")
        reads = mix_reads(state, members, self._carried)
        if any(corpus in self._carried for corpus in members.values()):
            reader.set_state(json.dumps(state).encode() if isinstance(own, bytes)
                             else record(state, "phase position"))
        self._trained = {(node, member): _Frontier.started(left)
                         for node, held in reads.items() for member, left in held.items()}

    def _phase(self) -> int:
        """The phase its position stands in: that of the last step read, as at a boundary nothing of the
        next phase is read yet; on the token clock the next, where the run's commits ended the phase it read
        at that step (`ending`), as no list of phases says where."""
        if self._tokens is not None:
            return phase_at(self._ends, self._steps)
        return phase_at(self._ends, self._steps - 1) if self._steps else 0

    def get_state(self) -> bytes:
        phase = self._phase()
        # A phase the run has read nothing of yet holds no position of its own: the phases before it, left
        # and their corpora carried, are the whole of it, and it opens as the reader that reads it is written.
        unread = self._unread(phase)
        if unread:
            self._left()
            own = None
        else:
            stream = self._stream(phase)
            if not isinstance(stream, Checkpointable):
                raise TypeError(f"phase {phase}'s stream keeps no position")
            own = stream.get_state()
        from dew.data.mixing import Left

        carried = {corpus: [to_record(left, Left) for left in held] for corpus, held in self._carried.items()}
        trained = [[node, member, frontier.record()] for (node, member), frontier in self._trained.items()]
        # The corpora whose carried draws are its share's alone, which no other process count reads
        # (`dew._position.translates`); none where every one is the pool's, as a position saved before.
        apart = {"apart": sorted(self._apart)} if self._apart else {}
        shared = ({"phases": self.CONTINUES, "carried": carried, "trained": trained, **apart}
                  if any(self._shared) else {})
        # The committed tokens the phases it finished on the token clock ended by, beside the steps they did.
        tokens = {} if self._tokens is None else {"tokens": list(self._tokens[:phase])}
        from dew.data.plan import PLAN_VERSIONS, described_under

        # Its phases named by the rule its phase's reader writes its plan by (`Plan.record`), this Dew's.
        with described_under(PLAN_VERSIONS[-1]):
            identities = [self._identity(index) for index in range(phase + (not unread))]
        # The count of shares it is read over (`_position.Phased.shares`), which its checkpoint states too.
        return json.dumps({_position.STEP_PHASES: {
            "steps": self._steps, "phase": phase, "ends": self._ends[:phase], **shared, **tokens,
            "shares": self._shares,
            "identities": identities,
            "position": None if own is None else base64.b64encode(
                own if isinstance(own, bytes) else json.dumps(own).encode()).decode(),
            "encoded": isinstance(own, bytes),
            # The rule it stages by (`_position.STAGES`), none where it goes on as an earlier Dew staged it.
            **({} if self._staging is not None and self._staging.earlier else {"stages": _position.STAGES}),
            **({"translates": self._translates} if unread else {})}}).encode()

    def restarted(self, steps: int, saved: bytes | None = None) -> bytes:
        """This run's position where a resume starts its data again at step `steps`, the run's: the phase
        that step stands in, its own stream opened at its start, and the run's steps, so each later phase
        ends at the step it was written to; on the token clock the first, which the run's commits then end
        where they reached (`dew.training._fit.phases_ended`). Its data started again by this Dew, it
        stages by this Dew's rule (`_position.STAGES`). Each phase before it the run's position `saved`
        completed keeps the balance dealing its identity was matched under there (`_read_alike`), so its
        identity, and a later phase continuing a corpus it shares, read it as the run did."""
        self._steps = steps
        if saved is not None:
            self._phase_dealings = self._completed_dealings(saved, self._phase())
        if self._staging is not None:
            self._staging.restored(earlier=False)
        return self.get_state()

    def _completed_dealings(self, saved: bytes, phase: int) -> dict[int, str]:
        """The dealings of the phases before `phase` the position `saved` completed, matched by their
        identities there (`_read_alike`); none where those phases read otherwise in this run."""
        from dew.data.plan import saved_identity, saved_version

        place = _position.phased(record(record(json.loads(saved), "saved phases' position").get(
            _position.STEP_PHASES), "saved phases' position"))
        kept = min(phase, place.phase)
        own_plan = None if place.position is None else _position.saved_plan(place.position)
        version = None if own_plan is None else saved_version(own_plan)
        matched = self._read_alike([saved_identity(held) for held in place.identities], kept, version,
                                   place.shares)
        return {} if matched is None else dict(matched)

    def set_state(self, state: bytes) -> None:
        from dew.data.plan import saved_identity, saved_version

        saved = record(record(json.loads(state), "saved phases' position").get(_position.STEP_PHASES),
                       "saved phases' position")
        place = _position.phased(saved)
        phase, ends, steps, tokens = place.phase, list(place.ends), place.steps, list(place.tokens)
        own = place.position
        identities = [saved_identity(held) for held in place.identities]
        # The plan version its phase's own reader recorded, which its identities describe their steps by; this
        # Dew's where it recorded none, as no reader of an unread phase did.
        own_plan = None if own is None else _position.saved_plan(own)
        version = None if own_plan is None else saved_version(own_plan)
        held = self._held_ends(ends, steps, tokens)
        matched = (None if phase >= len(self._make) or ends != held[:phase]
                   else self._read_alike(identities, phase, version, place.shares))
        if matched is None:
            raise _position.PlanChanged(
                ("phases",), f"the saved run finished phases ending at steps {ends}, and this run's phases "
                f"end at {held[:phase]}, or read them otherwise; a phase the run has read cannot "
                "change under it")
        self._ends = held
        end = self._ends[phase] if phase < len(self._ends) else None
        if end is not None and steps > end:
            raise _position.PlanChanged(
                (f"phases.{phase}",), f"the saved run has read {steps} steps, past this run's end of phase "
                f"{phase} at {end}")
        rule = saved.get("phases")
        if (rule == self.CONTINUES) != any(self._shared):
            raise _position.PlanChanged(("rules.phases",),
                              f"the saved run's phases continue a corpus they share by the phases rule "
                              f"{rule!r}, and this run's by "
                              f"{self.CONTINUES if any(self._shared) else None!r} "
                              "(docs/design/data.md, the rules): resume it by the data plan version it was "
                              "saved under, as a run config's resume does")
        # What a position saved before phases shared corpora holds of them: none.
        from dew.data.mixing import Left

        self._carried = {corpus: [from_record(Left, entry) for entry in listed(
            entries, f"carried corpus {corpus}", read=json_value, what="a list of mix reads")]
            for corpus, entries in record(saved.get("carried", {}), "carried corpora").items()}
        from dew.data.mixing import _Frontier

        self._trained = {}
        self._apart = set(strings(saved.get("apart", []), "corpora carried apart"))
        trained = listed(saved.get("trained", []), "trained draws", read=json_value, what="a list of draws")
        for entry in trained:
            match entry:
                case [str(node), str(member), dict() as frontier]:
                    self._trained[(node, member)] = _Frontier.of(frontier)
                case _:
                    raise ValueError(f"a phase's trained draws are a mix read, a member and its frontier, "
                                     f"got {entry!r}")
        if own is None:
            self._translates = boolean(saved.get("translates", False), "whether its position translates")
        if own is None or (self._current is not None and self._current != phase):
            # The phase it read until now, left without carrying: the saved position holds what it carries. A
            # phase the run read nothing of opens as this run writes it, where it next reads (`__next__`), the
            # corpora it carries carried into it: the phases before it are all a resume holds the run to.
            self._left(carry=False)
        self._steps, dealings = steps, dict(matched)
        if own is not None:
            stream = self._stream(phase, carry=False)
            if not isinstance(stream, Checkpointable):
                raise TypeError(f"phase {phase}'s stream keeps no position")
            stream.set_state(own if place.encoded else json.loads(own))
            if own_plan is not None and isinstance(rules := own_plan.get("rules"), Mapping):
                from dew.data.balance import resolved_dealing
                dealings[phase] = resolved_dealing(rules)
        self._phase_dealings = dealings
        if self._staging is not None:
            # Staged by the rule it was saved under, once restored: an earlier Dew's where none
            # (`_position.STAGES`).
            self._staging.restored(earlier="stages" not in saved)

    def _held_ends(self, ends: list[int], steps: int, tokens: list[int]) -> list[int | None]:
        """The ends a restore of a position that finished phases at `ends`, in steps, having read `steps`,
        holds its phases to: on the step clock this run's, the saved run's commits having ended none
        (`tokens`); on the token clock those the saved run's commits reached, each by the tokens this run ends
        it at, rising within the steps it read, and none past them, which this run reaches as it reads."""
        if self._tokens is None:
            if tokens:
                raise _position.PlanChanged(("phases.tokens",), f"the saved run's commits ended its phases "
                                            f"at {tokens} committed tokens, and this run's end at steps")
            return self._ends
        finished = list(self._tokens[:len(ends)])
        if tokens != finished:
            # Its steps end where the saved run's commits reached the phases' tokens, which a phase ending at
            # other tokens would read on from as though the run had reached them.
            raise _position.PlanChanged(("phases.tokens",), f"the saved run finished its phases at {tokens} "
                                        f"committed tokens, and this run's end at {finished}; a phase the "
                                        "run has read cannot change under it")
        if any(later < earlier for earlier, later in itertools.pairwise((0, *ends, steps))):
            raise ValueError(f"saved phase ends {ends} are not steps rising to the {steps} the run read: the "
                             "position was written by dew and is damaged")
        return [*ends, *[None] * (len(self._ends) - len(ends))]

    def _read_alike(self, saved: Sequence[str], phase: int, version: int | None, shares: int | None
                    ) -> dict[int, str] | None:
        """Match completed-phase identities, admitting historical `WorkBalance.LEGACY_DEALING` per phase."""
        from dew.data.balance import match_completed_dealings
        return match_completed_dealings(saved, phase, self._identity, version, shares)

    def _identity(self, phase: int, dealing: str | None = None) -> str:
        """Phase `phase`'s plan identity (`Loader.stated`)."""
        return self._statement(phase, dealing)[0]

    def _statement(self, phase: int, dealing: str | None = None) -> tuple[str, Ends]:
        """Phase `phase`'s statement (`Loader.stated`), cached by field rule and balance dealing rule."""
        from dew.data.pipeline import WorkBalance
        from dew.data.plan import rule_in_force, shares_unstated_in_force, tokenizers_in_force
        rule = self._phase_dealings.get(phase, WorkBalance.DEALING) if dealing is None else dealing
        key = (phase, rule_in_force(), tokenizers_in_force(), shares_unstated_in_force(), rule)
        if key not in self._stated:
            self._stated[key] = self._statements[phase](rule)
        return self._stated[key]

    def identity(self) -> str:
        # A phase on the token clock ends where the run reaches it: the pool agrees on where every phase does.
        ends = (f"steps {list(self._ends)}" if self._tokens is None
                else f"committed tokens {list(self._tokens)}")
        return "; ".join([*(self._identity(index) for index in range(len(self._make))),
                          f"phases ending at {ends}"])

    def ending(self, state: bytes) -> bytes:
        """`state`, a position of this run on the committed-token clock, with the phase it stands in ended at
        the steps it read and the next opened there, each corpus the ended phase shares carried from the
        draws trained to that step (`_Frontier`), none read past it: where the run's commits reached the
        phase's tokens, which the trainer reads (`dew.training._fit.phases_ended`)."""
        if self._tokens is None:
            raise ValueError("phases on the step clock end at the steps they were written with")
        self.set_state(state)
        phase = self._phase()
        if phase >= len(self._ends):
            raise ValueError("the last phase runs on; it has no end to reach")
        self._ends[phase] = self._steps
        return self.get_state()

    @property
    def ends(self) -> Ends:
        # Any phase's reader may run out before its end, as the last may: the run ends where the first
        # one does, on every share together only where each phase's does.
        stated = {self._statement(phase)[1] for phase in range(len(self._statements))}
        return "apart" if "apart" in stated else "together" if "together" in stated else "never"

    def close(self) -> None:
        for reader in self._readers.values():
            closed(reader)
        self._readers.clear()
        self._source, self._current = None, None


@runtime_checkable
class Resumable(Checkpointable, Protocol):
    """A batch stream that can resume where it stopped; this is what a batch ramp wraps."""

    def __next__(self) -> Batch: ...


def _global_position(state: Position) -> bytes:
    """`state`'s own bytes, or the refusal that it is no global position.

    A ramp cuts its step out of a global record order, so it reads the
    source's position. Grain's own state counts one process's shard and holds
    no global count.
    """
    if not isinstance(state, bytes):
        raise TypeError(
            f"a batch ramp reads a global record position, and this stream "
            f"reports {type(state).__name__}, which counts one process's shard"
        )
    return state


def _joined(kept: Batch, new: Batch) -> Batch:
    """The rows of `kept` then `new`, a ramp's buffer as a read adds to it: a batch that marks its
    real rows (`VALID_ROWS`), a kept short one, beside one that does not, all of whose rows are."""
    if (VALID_ROWS in kept) != (VALID_ROWS in new):
        kept, new = (batch if VALID_ROWS in batch else {**batch, VALID_ROWS: np.ones(rows_of(batch), bool)}
                     for batch in (kept, new))

    rows = rows_of(kept)

    def join(held, read):
        # A field the whole step holds (`row_field`), a batch function's shared value, is the stream's own.
        if not row_field(held, rows):
            return held
        return held + read if isinstance(held, list) else concatenate_columns((held, read))

    return jax.tree.map(join, kept, new, is_leaf=lambda column: isinstance(column, list))


__all__ = [
    "Budgeted",
    "Checkpointable",
    "Closeable",
    "DataPartition",
    "Forwarding",
    "GlobalStream",
    "Identified",
    "Loader",
    "Loading",
    "PhasedStream",
    "Ramp",
    "Reader",
    "Records",
    "Resumable",
    "Stage",
    "Stoppable",
    "mapped",
]
