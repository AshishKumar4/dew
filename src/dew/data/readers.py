"""Checkpointed Grain readers, host stages and canonical finite shares."""

from __future__ import annotations

import copy
import dataclasses
import importlib.metadata
import os
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from types import MappingProxyType
from typing import Protocol

import grain.python as pygrain
import numpy as np

from dew import _position
from dew._records import JSON, json_value, record
from dew.batch import EXAMPLES_CONSUMED, VALID_ROWS, Batch
from dew.data.dataset import (
    DataPartition,
    Ends,
    Forwarding,
    GlobalReader,
    Lowered,
    Position,
    Reader,
    _CheckpointableMapping,
    closed,
)
from dew.data.mixing import CorpusCounts, data_metrics, state_counts
from dew.data.pipeline import HostStep, Map
from dew.data.plan import COUNTERS, DataResume, Plan, PlanChanged, lowered, lowered_alike
from dew.data.shared import SharedMapping
from dew.data.storage import MIRRORED, Mirrored, PositionText, carried_mirrors

GRAIN = importlib.metadata.version("grain")
"""The `grain` rule a per-share read's plan records (`dew.data.plan.Plan.rules`): the Grain whose iterators'
states its position holds, which a resume under another restores through its iterators at once
(`_PerShare._grain_restores`)."""


READER_FIELDS = (EXAMPLES_CONSUMED, VALID_ROWS)
"""A batch's fields its reader owns, which a host step after the batch neither reads nor writes
(`_HostSteps`): the examples it consumes and which of its rows are real."""


@dataclasses.dataclass(frozen=True)
class _HostSteps:
    steps: tuple[HostStep, ...]

    def __call__(self, value: Batch) -> Batch:
        from dew.data.lowering import _outputs

        # The examples the batch consumes and which of its rows are real are the reader's accounting,
        # which no step of the batch's own sees or changes: a projection or a fresh model-input dict
        # keeps them (row 3937: a projection dropped an evaluation's real-row mask).
        kept = {name: value[name] for name in READER_FIELDS if name in value}
        held = {name: column for name, column in value.items() if name not in kept}
        for step in self.steps:
            held = record(_outputs(Map(step), None, held)[0], "host map result")
        return {**held, **kept}


class _Host(_CheckpointableMapping):
    def __init__(self, source: Iterator[Batch], steps: tuple[HostStep, ...]):
        super().__init__(source, _HostSteps(steps))
        # The global reader this reads, kept through close: it states its order
        # and position, and reads on from a position set again, as a phased run
        # does of a finished phase. Closed, this reads nothing until then.
        self._global = source if isinstance(source, GlobalReader) else None

    def get_state(self) -> Position:
        return super().get_state() if self._global is None else self._global.get_state()

    def set_state(self, state: Position) -> None:
        source = self._source
        self._source = self._global or source
        try:
            super().set_state(state)
        except BaseException:
            self._source = source
            raise

    def seek(self, records: int) -> None:
        if self._global is None:
            raise TypeError("host-stage parent has no global seek")
        self._source = self._global
        self._global.seek(records)

    @property
    def records(self) -> int:
        if self._global is None:
            raise TypeError("host-stage parent has no global record count")
        return self._global.records

    @property
    def order(self) -> str:
        if self._global is None:
            raise TypeError("host-stage parent has no global order")
        return self._global.order

    def reads_alike(self, plan: Mapping[str, object], records: int) -> bool:
        if self._global is None:
            raise TypeError("host-stage parent has no global plan")
        return self._global.reads_alike(plan, records)


class _CanonicalPass(Iterator[Batch]):
    def __init__(self, reader: Reader, partition: DataPartition, batch: int):
        import jax

        self._partition = partition
        self._batch = batch
        self._source = reader(DataPartition()) if jax.process_index() == 0 else None

    def __next__(self) -> Batch:
        import jax
        from jax.experimental import multihost_utils

        from dew._coordination import agreed, broadcast_from_process_zero
        from dew.data.sources.codec import decode, encode

        root = jax.process_index() == 0

        def read_payload() -> bytes:
            if self._source is None:
                return b""
            held = next(self._source, None)
            return b"" if held is None else encode(held)

        payload = agreed("canonical validation read", read_payload)
        size = broadcast_from_process_zero(len(payload))
        if not size:
            raise StopIteration
        if jax.process_count() > 1:
            buffer = np.frombuffer(payload, np.uint8).copy() if root else np.zeros(size, np.uint8)
            payload = np.asarray(multihost_utils.broadcast_one_to_all(buffer, is_source=root)).tobytes()
        whole = record(decode(payload), "canonical validation batch")
        return self._partition.filled(whole, self._partition.rows(self._batch))

    def close(self) -> None:
        closed(self._source)
        self._source = None


@dataclasses.dataclass
class _Published:
    """A position a reader published, and its counts (`state_counts`) once they are asked, with the mirror
    counters of the workers of a reader it closed or restored past (`retired`): one object, which a
    publication replaces whole, so a reading on another thread sees a consistent pair."""

    state: Mapping[str, object] | None
    read: Mapping[str, CorpusCounts] | None = None
    retired: Mapping[str, dict[str, float]] = dataclasses.field(default_factory=dict)


class WorkerMirrors(pygrain.IterDataset[Batch]):
    """A loading worker's rows as they are, its position carrying what its own process's mirrors did since
    its iterator began (`Mirrored`): Grain's worker queue hands the reading process each row's position,
    and the reading process sees no worker's mirror itself, so a run's statistics count a worker's mirror
    reads from the position its reader last published (`_Statistics`, row 4339)."""

    def __init__(self, parent: pygrain.IterDataset[Batch]):
        super().__init__(parent)
        self._rows = parent

    def __iter__(self) -> pygrain.DatasetIterator[Batch]:
        return _WorkerMirrorsIterator(iter(self._rows))


class _WorkerMirrorsIterator(pygrain.DatasetIterator[Batch]):
    def __init__(self, parent: pygrain.DatasetIterator[Batch]):
        super().__init__(parent)
        self._read = parent
        # This process's one iterator, named apart from every other worker's and a later one's.
        self._process = f"{os.getpid()}:{uuid.uuid4().hex}"
        # Its own reads alone: a worker forked from a process that read through a mirror holds its counts.
        self._mirrored = Mirrored.now()

    def __next__(self) -> Batch:
        return next(self._read)

    def get_state(self) -> Mapping[str, object]:
        return {"parent": self._read.get_state(),
                MIRRORED: {"process": self._process, "counts": self._mirrored.metrics()}}

    def set_state(self, state: Mapping[str, object]) -> None:
        # A position a worker saved before it carried its mirrors' counters is its rows' alone (row 4339).
        # Carried to 1.0 (ledger 1552).
        self._read.set_state(record(state["parent"], "worker position") if MIRRORED in state else state)


@dataclasses.dataclass
class _PublishedCounts:
    """Reader-owned snapshots retained without retaining its Grain iterator: the position last published,
    whose counts are read from it as they are asked, a run logging them every few steps, not read from
    each batch's position (row 4079). A publication replaces the whole `_Published`, so counts read off
    one, on another thread than the reader's, are that one's and kept on it alone."""

    published: _Published = dataclasses.field(default_factory=lambda: _Published(None))

    @property
    def counts(self) -> Mapping[str, CorpusCounts]:
        published = self.published
        if published.read is None:
            state = published.state
            published.read = MappingProxyType({} if state is None else state_counts(state))
        return published.read

    @property
    def mirrors(self) -> dict[str, dict[str, float]]:
        """Every loading worker's mirror counters this reader's positions carried (`carried_mirrors`), a
        closed reader's workers' among them."""
        published = self.published
        return {**published.retired, **carried_mirrors(published.state)}

    def publish(self, state: Mapping[str, object] | None) -> None:
        retired = self.mirrors if state is None else self.published.retired
        self.published = _Published(state, retired=retired)



class _OpenShare(Protocol):
    def __call__(self, *, balance_dealing: str = ...) -> Lowered: ...


class _PerShare(Forwarding, Iterator[Batch]):
    """Lazy Grain reader with owner-published positions and counters."""

    @property
    def ends(self) -> Ends:
        """Never where its order repeats without end, else on any share apart: its shares cut the
        order each its own."""
        return "never" if self._endless else "apart"

    @property
    def stop_seconds(self) -> float:
        """Its Loading's stop budget: the Grain iterator it wraps reports none, so the reader that
        owns the iterator states it, as the global reader does."""
        return self._stop_seconds

    @property
    def in_process(self) -> bool:
        """Whether it reads in the training process, its order its workers' count's and that count none
        (its plan's topology, row 5852): a run states its workers (`.workers(n)`) or reads `.elastic()`."""
        topology = self._plan.topology
        return not topology.get("elastic") and topology.get("workers") == 0

    def __init__(
        self,
        open_reader: _OpenShare,
        plan: Plan,
        resume: DataResume,
        *,
        stop_seconds: float,
        endless: bool = True,
        replicated: bool = False,
    ):
        self._open, self._base_plan, self._plan = open_reader, plan, plan
        self._resume: DataResume = resume
        self._stop_seconds = stop_seconds
        self._endless = endless
        # An elastic read's position (`position.REPLICATED`), the same on every reader.
        self._replicated = replicated
        self._read: pygrain.DatasetIterator[Batch] | None = None
        self._started = False
        self._saved: Mapping[str, object] | None = None
        self._state: Mapping[str, object] | None = None
        self._statistics = _PublishedCounts()
        # Its resolved plan's record, written once per resolved plan, and its positions' text, each member's
        # written once while its positions hold it (`PositionText`).
        self._plan_record = SharedMapping.of(plan.record())
        # The record its positions name: its resolved plan's, naming the rules the read it reads took as its
        # lowering made it (`dew.data.plan.lowered`), which a restore compares before it restores the read.
        self._named_record: Mapping[str, object] = self._plan_record
        self._position_text = PositionText()

    def _forwarded(self) -> pygrain.DatasetIterator[Batch] | None:
        return self._read

    def _reader(self) -> pygrain.DatasetIterator[Batch]:
        """Open and restore the reader on its iteration thread, every loading worker's process
        started at once (`start_prefetch`). Grain's interleave of its workers makes their iterators
        unstarted where it is asked its position before its first read, as a flat map over it asks
        at its start (a pooled read's, `_Build.handed`), and where it is restored, and each then
        starts at its first turn, after the one before it has read: a spawn and an import apart,
        3.5 s each on a 4-CPU host, so 30 workers read their first two minutes at 73 rows/s on an
        A100 host (ledger row 1846)."""
        reader = self._opened()
        if not self._started:
            reader.start_prefetch()
            self._started = True
        return reader

    def _opened(self) -> pygrain.DatasetIterator[Batch]:
        """The reader opened at its saved position, if any, its loading workers not started: a position asked
        before the first read (a resume's fresh state, `dew.training._fit.resumed_on`) starts none, so a
        replacement whose saved plan `set_state` refuses never started its prefetch (data.md §10)."""
        if self._read is None:
            from dew.data.balance import resolved_dealing

            made = self._open(balance_dealing=resolved_dealing(self._plan.rules))
            self._name(made.rules)
            self._read = iter(made.read)
            self._started = False
            if self._saved is not None:
                self._read.set_state(self._saved)
        return self._read

    def __next__(self) -> Batch:
        reader = self._reader()
        try:
            value = next(reader)
        except StopIteration:
            self._publish(reader.get_state())
            raise
        self._publish(reader.get_state())
        return value

    def _publish(self, state: Mapping[str, object]) -> None:
        self._state = state
        self._statistics.publish(state)

    def get_state(self) -> bytes:
        state = self._state
        if state is None:
            state = self._opened().get_state()
            self._publish(state)
        # The position alone: the loading workers' mirror counters it carried are this read's metrics, not
        # its place (`PositionText` empties them), so every reader of an elastic read saves one position.
        saved = {_position.PLAN: self._named_record, _position.SHARE_COUNTERS: COUNTERS, "iterator": state}
        # A bare share's cursor marked Dew's (`SHARE_READ`), as an elastic read's envelope marks its own.
        return self._position_text({_position.REPLICATED: saved} if self._replicated
                                   else {_position.SHARE_READ: 1, **saved})

    def _name(self, rules: Mapping[str, str]) -> None:
        """Its positions naming `rules`, the rules its read's lowering took (`dew.data.plan.lowered`)."""
        self._named_record = self._plan_record if not rules else SharedMapping.of(
            dict(lowered(dict(self._plan_record), rules)))

    def reads_alike(self, plan: Mapping[str, object], records: int) -> bool:
        """Whether this share's read makes again the rows a saved `plan` made (`plan_alike`), lowered under
        its dealing to name its rules, none of it started or restored; a share's read lowers alike at any
        record (`records`)."""
        from dew.data.balance import plan_dealing
        from dew.data.plan import plan_alike

        del records
        made = self._open(balance_dealing=plan_dealing(plan))
        return plan_alike(self._base_plan, plan, self._resume, made.rules)

    def set_state(self, state: bytes) -> None:
        # Read whole before its kind is compared with this read's: a damaged position is damage, never the
        # lowering's change a relaxed resume starts the data again past (row 17475).
        held = _position.per_share_read(state)
        if held is None:
            raise PlanChanged(("lowering",), "the saved position is another read's (a global order's, a "
                              "ramp's or phases'), and this read is per share; resume it with the chain that "
                              "saved it")
        elastic, decoded = held
        written, saved = _position.share_parts(decoded)
        if self._replicated != elastic:
            raise PlanChanged(
                ("topology",),
                "this read is elastic, and the saved position is one share's own offset; resume it with the "
                "chain that saved it (without .elastic())" if self._replicated else
                "the saved position is an elastic read's, and this read is per share; resume it with "
                ".elastic() on the chain")
        self._base_plan.check(written, resume=self._resume)
        rules = record(written.get("rules", {}), "saved data plan rules")
        from dew.data.balance import resolved_dealing

        dealing = resolved_dealing(rules)
        resolved_plan = self._base_plan.with_balance_dealing(dealing)
        made = self._open(balance_dealing=dealing)
        # The rules its read takes as it is made, compared before the read restores anything; refused, the
        # reader reads on as it stood.
        lowered_alike(written, made.rules)
        read = self._grain_restores(made.read, saved, json_value(rules.get("grain"), "saved grain rule"))
        # Every check passed: the read, the resolved plan its positions name and its position taken together.
        self.close()
        self._statistics.publish(None)
        self._plan = resolved_plan
        self._plan_record = SharedMapping.of(resolved_plan.record())
        self._name(made.rules)
        self._read, self._started, self._saved = read, False, saved

    def _grain_restores(self, made: pygrain.IterDataset[Batch] | pygrain.DatasetIterator[Batch],
                        saved: Mapping[str, object], written: JSON) -> pygrain.DatasetIterator[Batch]:
        """`made`, a read, restored to the saved iterator state (`saved`) now, as its restore is asked,
        through the iterators that own it, so what they refuse is refused where a resume asks it
        (`dew.training._fit`, which a relaxed one reads afresh), never at the first read past it: a position
        of another cut of its store (`dew.data.shards._Passing`), a corrupt cursor of Dew's own
        (`MalformedPosition`), and, where a Grain of another version wrote it (`written`, its `grain` rule), a
        state that Grain's iterators read otherwise than this Grain's, naming both; one they read alike
        resumes. The read opened before it, its failure (a file it cannot open) is its own, never a
        version's (row 12178)."""
        read = iter(made)
        try:
            read.set_state(saved)
        except (_position.MalformedPosition, PlanChanged):
            # A corrupt cursor of Dew's own, or a position its plan refuses (another cut of its store),
            # whatever Grain wrote beside it: refused as it is.
            read.close()
            raise
        except (KeyError, TypeError, ValueError, IndexError) as error:
            read.close()
            if written == GRAIN:
                raise
            raise PlanChanged(("rules.grain",),
                              f"the saved data position's iterator state was written by grain {written}, "
                              f"which this grain {GRAIN} does not read (docs/design/data.md, the rules): "
                              f"resume with grain=={written}, or go on from the run's weights as a new run "
                              "that reads its data afresh") from error
        return read

    def identity(self) -> str:
        """What every share of the pool reads, which the pool agrees before it
        reads (`Plan.identity`): the plan without this share's index, which
        only the position it saves keeps, so a share resumes only its own rows."""
        return self._plan.identity()

    def statistics(self) -> Mapping[str, float]:
        """The metrics of the counters last published by the reading thread."""
        return data_metrics(self._statistics.counts.values())

    def close(self) -> None:
        if self._read is not None:
            self._read.close()
            self._read = None
        self._started = False
        self._state = None


class _Statistics:
    def __init__(self, counts: Mapping[str, CorpusCounts], since: Mirrored):
        self._counts = counts
        self._published: list[_PublishedCounts] = []
        # A global-order read's positions, read for its loading workers' mirrors alone (`mirrored`).
        self._mirrored: list[_PublishedCounts] = []
        # What this process's mirrors do from the run's start, its measure's reads among them, not an
        # earlier reader's (`since`, rows 5220, 5221, 5258).
        self._own = since

    def observe(self, stream: _PerShare) -> None:
        self._published.append(stream._statistics)

    def mirrored(self) -> Callable[[Mapping[str, object] | None], None]:
        """Where a global-order read hands each position it reads (`dew.data.dataset.GlobalStream`), for
        its loading workers' mirror counters (`WorkerMirrors`)."""
        published = _PublishedCounts()
        self._mirrored.append(published)
        return published.publish

    def prefix(self) -> Mapping[str, CorpusCounts]:
        """Each corpus's counts of the prefix a memory read ran, by name."""
        return self._counts

    def read(self) -> dict[str, CorpusCounts]:
        """Each corpus's counts the latest reader published of what it read past that prefix, by name."""
        return {name: counts for published in self._published for name, counts in published.counts.items()}

    def workers_mirrors(self) -> list[Mapping[str, float]]:
        """Each loading worker's mirror counters, which its readers' positions carried (`WorkerMirrors`,
        row 4339): another process's, never this one's, which `Mirrored` counts."""
        return [counts for published in (*self._published, *self._mirrored)
                for process, counts in published.mirrors.items() if not process.startswith(f"{os.getpid()}:")]

    def __call__(self) -> Mapping[str, float]:
        return statistics_of((self,))


def statistics_of(sources: Sequence[_Statistics]) -> Mapping[str, float]:
    """The metrics of a run read by the loaders `sources` count, in the order it read them (a phased run's
    phases): each corpus's counts of the prefix a memory read ran, a measurement two loaders made alike
    counted once (a corpus a later phase reads as the first prepares it, from its start) and one a later
    loader made otherwise (its phase's own steps over the corpus) counted beside it, followed by what
    each loader's readers read past it, summed over the loaders (a later phase reads on from where the
    one before it stopped, `CorpusCounts.followed`, `CorpusCounts.add`); and what this process's mirrors
    did since the first began (`Mirrored`, row 4299), once, beside every loading worker's."""
    prefix: dict[str, CorpusCounts] = {}
    read: dict[str, CorpusCounts] = {}
    measured: dict[str, list[CorpusCounts]] = {}
    for source in sources:
        for name, counts in source.prefix().items():
            if counts in measured.setdefault(name, []):
                continue
            measured[name].append(counts)
            if name in prefix:
                combined = copy.deepcopy(prefix[name])
                combined.add(counts)
                counts = combined
            prefix[name] = counts
        for name, counts in source.read().items():
            if name in read:
                summed = copy.deepcopy(read[name])
                summed.add(counts)
                counts = summed
            read[name] = counts
    corpora = {name: counts.followed(read.pop(name)) if name in read else counts
               for name, counts in prefix.items()}
    totals: dict[str, float] = {}
    workers = [counts for source in sources for counts in source.workers_mirrors()]
    for counts in (sources[0]._own.metrics(), *workers):
        for name, value in counts.items():
            totals[name] = totals.get(name, 0.0) + float(value)
    return {**data_metrics([*corpora.values(), *read.values()]), **totals}


class Replayed(Iterator[Batch]):
    """A Grain iterator whose first element was read already (`dew.data.handed.native_loader`'s probe of the
    batch): it gives that element first, then reads on, its position the one before it until it is given."""

    def __init__(self, source: pygrain.DatasetIterator, first: Batch, before):
        # The element and the position before it, let go once given: the stream holds no batch past it.
        self._source, self._held = source, (first, before)

    def __next__(self) -> Batch:
        if self._held is not None:
            (first, _), self._held = self._held, None
            return first
        return next(self._source)

    def get_state(self):
        return self._source.get_state() if self._held is None else self._held[1]

    def set_state(self, state) -> None:
        self._held = None
        self._source.set_state(state)

    def close(self) -> None:
        closed(self._source)
