"""A batch ramp's read: a training stream whose step grows over the run's first records (`ramped`,
`RampedStream`), the ramp's stages (`dew.data.dataset.Ramp`) cut from its batches."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator, Sequence

import numpy as np

from dew import _position
from dew._records import record
from dew.batch import VALID_ROWS, Batch
from dew.data.dataset import (
    Closeable,
    Cursored,
    DataPartition,
    FilledBatch,
    Forwarding,
    Loader,
    PhasedStream,
    Ramp,
    Ranges,
    Resumable,
    Stage,
    Tail,
    _global_position,
    _joined,
    _place,
    records_through,
    rows_of,
    take_batch,
)


class RampedStream(Forwarding, Cursored):
    """Grows a training stream's step over the run's first records.

    It wraps a stream whose position is a global record count (a
    `GlobalStream` or a host transform over one) and decides only how many of its
    records each step reads. Reads run one whole final-size batch ahead, and
    each step is cut from a rolling buffer, as in MaxText's loader. A step
    therefore reads the records the run would have read without the ramp, in
    the same order, and a stage change neither skips a record nor reads one
    twice.

    Records left in the buffer have not been trained on and are not counted in
    the position, which is the number of records handed out so far. A restore
    gives the source that count, so it reopens its read there.

    Over an elastic read (`elastic`), whose position is its order's, not a record
    count (`dew.data.Pipeline.elastic`), the position is the read's own where the
    ramp last read, and how many of that read's records its steps had handed over
    (`dew._position.Ramped`): a restore reopens the read there and skips them. The
    records left in the buffer are a suffix of that last read, as a step reads one
    whole batch only where the buffer holds less than its own. Every reader of an
    elastic read keeps every count-th record of each batch, so the records skipped
    are each reader's first ones and any process count resumes it (row 1913). A read's
    short last batch comes to every reader filled to its share's rows, its repeats
    marked (`FilledBatch`), so the ramp cuts every reader's rows alike and its steps
    carry the marks, a step past the read's last record all repeats; the records
    the position counts there include the repeats, on every reader alike (row 4811).

    Over phases on the step clock (`PhasedStream`, row 5401) each phase ends after its
    steps as this ramp cuts them, its last read cut where it ends (`PhasedStream.ramp`),
    so the buffer is empty where a phase ends and no step reads two phases' records;
    the ramp's stage is the run's progress, the records handed over, across the change.
    """

    # MaxText reference: common/data_loader.py:122-176.

    def __init__(self, source: Resumable | PhasedStream, stages: Sequence[Stage], partition: DataPartition, *,
                 tail: Tail = "dropped", order_records: int | None = None, elastic: bool = False):
        self._source, self._elastic = source, elastic
        # Phases on the step clock, which end where the ramp's steps do (`PhasedStream.ramp`): their position
        # holds the phase and each restart's shift (`origin`) as their own, the ramp's count its records.
        self._phases = source if isinstance(source, PhasedStream) else None
        self._stages = tuple(stages)
        # Where a global order ends, every share ends its last step at the same record: whole where
        # its short last step is dropped, holding the order's last records, the rest filled, where
        # it is read (`Loader.tail`).
        self._tail, self._order_records = tail, order_records
        # The stages that end, the final batch running on after them.
        self._ramp = Ranges.ending(tuple(stage.records for stage in stages[1:]))
        self._partition = partition
        self._records = 0
        # The records the run had handed over where its source was opened at its start, a restart's
        # (`_position.Global.origin`): the ramp's count less the source's own position at its restore.
        self._origin = 0
        self._held: Batch | None = None
        # Over an elastic read: its position before the ramp's last read of it, the records handed over
        # before that read; and the records of the next read a restore skips (an elastic read's, or the
        # phases' past the start of the batch a resumed step ends inside, `PhasedStream.inside`).
        self._mark: bytes | None = None
        self._marked = 0
        self._skip = 0

    def __iter__(self) -> Iterator[Batch]:
        return self

    @property
    def stages(self) -> tuple[Stage, ...]:
        """The batch this stream reads at each stage, and where each stage begins.

        The trainer reads them from the stream it opened. One compiled step per
        stage covers every shape a ramped run uses, and the mesh has to divide
        each of them. Over phases, every phase begins a stage too, of the ramp's
        batch where it begins (`PhasedStream.staged_at`), so an update a
        rejection left part filled is dropped there.
        """
        if self._phases is None or not self._phases.staged_at:
            return self._stages
        held = {stage.records: stage for stage in self._stages}
        for records in self._phases.staged_at:
            held.setdefault(records, Stage(self._stages[self._ramp.holding(records)].batch, records))
        return tuple(held[records] for records in sorted(held))

    def _stage(self) -> Stage:
        """The stage the records read so far leave the run in."""
        return self._stages[self._ramp.holding(self._records)]

    def __next__(self) -> Batch:
        stage = self._stage()
        rows = self._partition.rows(stage.batch)
        end = self._order_records if self._phases is None else self._phases.order_end()
        left = None if end is None else end - self._records
        if left is not None and (left <= 0 or (left < stage.batch and self._tail == "dropped")):
            raise StopIteration
        while self._held is None or rows_of(self._held) < rows:
            if self._elastic:
                # The records handed over before this read's first: those handed so far, less the ones a
                # restore skips of it, and the buffer's, which this step hands over first.
                self._mark = self._elastic_state()
                self._marked = self._records - self._skip + (0 if self._held is None else
                                                             rows_of(self._held) * self._partition.count)
            read = next(self._source, None)
            if read is None:
                break
            if self._skip:
                read = take_batch(read, slice(self._skip // self._partition.count, None))
                self._skip = 0
            # Over phases, an emptied buffer keeps no step's fields: the phase the next read is of is its own.
            emptied = self._phases is not None and self._held is not None and not rows_of(self._held)
            self._held = read if self._held is None or emptied else _joined(self._held, read)
        if self._held is None or not rows_of(self._held):
            raise StopIteration
        if left is not None and left < stage.batch:
            # The order's last step: its records the first `left` of the step, which this share's
            # rows hold every count-th of from its own place on, the rest repeats.
            step = FilledBatch(rows).map(take_batch(self._held, slice(min(rows, rows_of(self._held)))))
            real = np.arange(rows) * self._partition.count + self._partition.index < left
            self._held, self._records = None, self._records + stage.batch
            return {**step, VALID_ROWS: np.asarray(step.get(VALID_ROWS, real), bool) & real}
        if rows_of(self._held) < rows:
            # The source ended short of a whole step, in an order whose end no read counted ahead.
            raise StopIteration
        step = take_batch(self._held, slice(rows))
        self._held = take_batch(self._held, slice(rows, None))
        self._records += stage.batch
        return step

    def _elastic_state(self) -> bytes:
        """The elastic read's own position, the bytes its envelope is (`ramped` takes no other)."""
        state = self._source.get_state()
        if not isinstance(state, bytes):
            raise TypeError(f"an elastic read's position is bytes, not {type(state).__name__}")
        return state

    get_state = Cursored.get_state  # Its cursor's, not `Forwarding`'s source's.

    def cursor(self) -> _position.Cursor:
        if self._elastic:
            if self._mark is None or not self._held or not rows_of(self._held):
                # Every record read is handed over: the read resumes where it stands.
                return _position.Ramped(self._elastic_state(), self._skip, self._records)
            return _position.Ramped(self._mark, self._records - self._marked, self._records)
        source = self._source
        if isinstance(source, PhasedStream):
            # The phases' place at the ramp's count: its phase, the phases before it and their plans, not
            # those of the records the phases have read (a resume's are behind it, at a batch's start).
            return source.at(self._records)
        # The source's own count lags the ramp's where a restart opened it at its start (`origin`).
        return dataclasses.replace(_place(source), records=self._records, origin=self._origin)

    def set_state(self, state: bytes) -> None:
        self._held, self._mark = None, None
        if self._elastic:
            place = _position.ramped(state)
            if place is None:
                raise ValueError("this batch ramp reads an elastic read, and the saved position is no ramp's "
                                 "over one; resume it with the chain and ramp that saved it")
            if place.skip % self._partition.count:
                raise ValueError(f"the saved ramp's next read skips {place.skip} records, which "
                                 f"{self._partition.count} readers cannot share evenly")
            if place.skip:
                self._dealt_alike(_position.per_share_read(place.source)[1]().get(_position.PLAN))
            self._source.set_state(place.source)
            self._records, self._skip = place.records, place.skip
        elif self._phases is not None:
            # The phases read their orders in whole batches from each phase's start, and a ramp's step can
            # end inside one: checked at the ramp's count, the phases resume at that batch's start, the
            # records before the count skipped.
            skip = self._phases.resumed(state)
            if skip % self._partition.count:
                raise ValueError(f"the saved ramp's position is {skip} records into a batch of its phase, "
                                 f"which {self._partition.count} readers cannot share evenly")
            if skip:
                self._dealt_alike(_position.read(state).plan)
            self._records, self._skip = _position.read(state).records, skip
        else:
            place = _position.read(state)
            if (place.records - place.origin) % self._stages[-1].batch:
                self._dealt_alike(place.plan)
            self._source.set_state(_position.encode(dataclasses.replace(
                place, records=place.records - place.origin, origin=0)))
            self._records, self._origin = place.records, place.origin
        stage = self._stage()
        if (self._records - stage.records) % stage.batch:
            raise ValueError(
                f"the saved data position is {self._records} records in, and this "
                f"ramp reads {stage.batch} records a step from record "
                f"{stage.records} on, so no step of it ends there: the checkpoint "
                f"was written by a run that ramped differently"
            )

    def _dealt_alike(self, plan: object | None) -> None:
        """Refuse a position inside one of its read's batches (`plan`, the plan it was saved under) where a
        balance dealt that batch's rows over other shares or row shards than this reader's (`balance`, its
        plan's topology; `dew.data.balance`): the rows the batch gives past the position are others here, so
        a resume would train some twice and skip others. A batch's rows are one set over any of them, so a
        position at a batch's end resumes on any."""
        saved = {} if plan is None else record(plan, "saved data plan")
        topology = record(saved.get("topology", {}), "saved data plan topology")
        dealt, here = topology.get("balance"), [self._partition.count, self._partition.row_multiple]
        if dealt is not None and dealt != here:
            raise _position.PlanChanged(
                ("topology.balance",),
                f"the saved data position stands inside a batch whose balance dealt its rows over {dealt[0]} "
                f"share(s) of {dealt[1]} row shard(s) each, and this run reads over {here[0]} of {here[1]}, "
                "which deals the rest of that batch's rows otherwise: resume on the topology that saved it, "
                "or relaxed (`data_resume='relaxed'`) to start the ramp's stage again")

    def restarted(self, steps: int) -> bytes:
        """This ramp's position where a resume starts its data again at step `steps`, the run's: the records
        its own stages hand over in that many steps, which place its stage, its source opened at its start
        (`_position.Global.origin`; an elastic read's own position beside the ramp's count; phases', the phase
        those records stand in, `PhasedStream.placed`)."""
        records = records_through(self._stages, steps)
        if self._phases is not None:
            return self._phases.placed(records)
        if self._elastic:
            return _position.encode_ramped(_position.Ramped(self._elastic_state(), 0, records))
        place = _position.read(_global_position(self._source.get_state()))
        return _position.encode(dataclasses.replace(place, records=records, origin=records - place.records))

    def close(self) -> None:
        self._held = None
        super().close()


def ramped(dataset: Loader, ramp: Ramp) -> Loader:
    """`dataset` with the training batch growing to `dataset.batch` over `ramp`.

    A validation pass keeps the whole batch, since a score over a growing
    number of records is a score of a different thing each time.

    A stream whose position is a global record count ramps over that count:
    the ramp cuts that order into other steps, and the count it saves is the
    records it handed over. An elastic read ramps over its own position, the
    ramp's beside it (`RampedStream`'s `elastic`, row 1913). Phases on the step
    clock end after their steps as the ramp cuts them (`PhasedStream.ramp`). A
    stream that batches its own records reports a shard offset and is refused,
    by name.
    """
    # An impossible schedule fails here, not mid-run. Moving its stages to update boundaries
    # (`Ramp.stages`' window) cannot make one impossible, so this checks the schedule as given.
    ramp.stages(dataset.batch)

    def train(partition: DataPartition) -> Iterator[Batch]:
        stream = dataset.train(partition)
        if isinstance(stream, PhasedStream):
            stages = ramp.stages(dataset.batch, partition.window)
            try:
                stream.ramp(stages)
            except TypeError:
                stream.close()
                raise
            return RampedStream(stream, stages, partition, tail=dataset.tail)
        if isinstance(stream, Resumable):
            state = stream.get_state()
            # A global record count, or an elastic read's own position, which the ramp saves beside its own.
            elastic = isinstance(state, bytes) and _position.replicated(state) is not None
            if isinstance(state, bytes) and (_position.decode(state) is not None or elastic):
                return RampedStream(stream, ramp.stages(dataset.batch, partition.window), partition,
                                    tail=dataset.tail, order_records=dataset.order_records, elastic=elastic)
        if isinstance(stream, Closeable):
            stream.close()
        raise TypeError(
            f"a batch ramp cuts the step out of a global record order, and "
            f"{type(stream).__name__} hands over batches it has cut itself; ramp "
            f"a dataset compiled to a global record order"
        )

    return dataclasses.replace(dataset, train=train, ramp=ramp)


__all__ = ["RampedStream", "ramped"]
