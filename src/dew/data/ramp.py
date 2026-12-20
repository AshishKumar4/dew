"""A batch ramp's read: a training stream whose step grows over the run's first records (`ramped`,
`RampedStream`), the ramp's stages (`dew.data.dataset.Ramp`) cut from its batches."""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Callable, Iterator, Mapping, Sequence

import numpy as np

from dew import _position
from dew.batch import VALID_ROWS, Batch
from dew.data.dataset import (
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
    closed,
    records_through,
    rows_of,
    take_batch,
)
from dew.data.staging import stages_from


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

    Its read steps by the ramp's stages (`DataPartition.ramp`), from the run's record
    its order's first stands at (`opened`, again where a restore or restart shifts it:
    `origin`), so a balance deals each step it takes (`dew.data.balance.Dealing`): a
    step's rows are one set over any shares or row shards, and a position it saves at
    any step resumes over any (rows 17112, 17113).
    """

    # MaxText reference: common/data_loader.py:122-176.

    def __init__(self, source: Resumable | PhasedStream, stages: Sequence[Stage], partition: DataPartition, *,
                 tail: Tail = "dropped", order_records: int | None = None, elastic: bool = False,
                 opened: Callable[[int], Iterator[Batch]] | None = None):
        self._source, self._elastic = source, elastic
        # The read opened stepping by the ramp from the run's record its order's first stands at (none over
        # phases, which open each phase so themselves), and that record for the read open now.
        self._opened, self._dealt = opened, 0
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

    def order_end(self) -> int | None:
        """The run's count where the order its read stands in ends: its records past the run's record
        its source was opened at (`_origin`, a restart's, which reopens it at its start), as the phases' last
        phase ends past the shift its own reopening opened it at (`PhasedStream.order_end`); None where it
        runs on."""
        if self._phases is not None:
            return self._phases.order_end()
        return None if self._order_records is None else self._origin + self._order_records

    def _stage(self, records: int | None = None) -> Stage:
        """The stage `records` (the records read so far) leave the run in."""
        return self._stages[self._ramp.holding(self._records if records is None else records)]

    def __next__(self) -> Batch:
        stage = self._stage()
        rows = self._partition.rows(stage.batch)
        left = None if (end := self.order_end()) is None else end - self._records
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

    def _dealt_read(self, origin: int, *, again: bool = False) -> Resumable | PhasedStream:
        """Its read stepping by the ramp from the run's record `origin`, where its order's first stands there
        (a restored or restarted position's), so a balance deals the run's steps (`DataPartition.ramp`):
        opened afresh where it deals from elsewhere, or `again`, at its start; else its own."""
        if self._opened is None or (origin == self._dealt and not again):
            return self._source
        source = self._opened(origin)
        assert isinstance(source, Resumable), "a loader opens the kind of read it opened where the ramp began"
        return source

    def _dealt_from(self, origin: int, source: Resumable | PhasedStream) -> None:
        """`source`, its read stepping by the ramp from the run's record `origin`, in place of its own."""
        if source is not self._source:
            closed(self._source)
        self._source, self._dealt = source, origin

    def _restored(self, origin: int, state: bytes) -> None:
        """Its read restored to `state`, stepping by the ramp from the run's record `origin` (`_dealt_read`),
        taken once it restores: a position its read refuses leaves the ramp reading as it stood."""
        source = self._dealt_read(origin)
        try:
            source.set_state(state)
        except BaseException:
            if source is not self._source:
                closed(source)
            raise
        self._dealt_from(origin, source)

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
                return _position.Ramped(self._elastic_state(), self._skip, self._records, self._origin)
            return _position.Ramped(self._mark, self._records - self._marked, self._records, self._origin)
        source = self._source
        if isinstance(source, PhasedStream):
            # The phases' place at the ramp's count: its phase, the phases before it and their plans, not
            # those of the records the phases have read (a resume's are behind it, at a batch's start).
            return source.at(self._records)
        # The source's own count lags the ramp's where a restart opened it at its start (`origin`).
        return dataclasses.replace(_place(source), records=self._records, origin=self._origin)

    def set_state(self, state: bytes) -> None:
        # Every check before its read restores, which is taken last (`_restored`): a position refused leaves
        # the ramp reading as it stood, its buffer and count its own. Each refusal is the plan's that a
        # position another read saved differs from (`PlanChanged`), which a relaxed resume starts the data
        # again past (`restarted`, from the run's progress) and an exact one refuses (row 17437: a plain
        # error ended a relaxed resume a source or ramp changed under).
        elastic = _position.ramped(state)
        counted = None if elastic is not None else _position.decode(state)
        reads = "an elastic read" if self._elastic else "a global order"
        place = elastic if self._elastic else counted
        if place is None:
            # Another read's position: a Dew read's read whole by its own parser, a damaged one, or bytes of
            # no JSON, which no Dew read writes, a hard error (`_position.reader_position`); it, or a reader's
            # own JSON cursor of another format (a handed batch's count of steps), the plan's change, which a
            # relaxed resume starts the data again past (row 17437: a ramp's over an elastic read resumed over
            # a global order was read as a global count and refused plainly; row 17579 and its review: a
            # per-share read's, and a handed batch's count, were taken for damaged bytes).
            if elastic is None and counted is None and _position.dew_owned(state):
                _position.reader_position(state)
            saved = ("a ramp's over an elastic read" if elastic is not None else "a global record count"
                     if counted is not None else "another read's, which no ramp read")
            differs = ("ramp",) if self._elastic and counted is None else ("lowering",)
            raise _position.PlanChanged(differs, f"this batch ramp reads {reads}, and the saved position is "
                                        f"{saved}; resume it with the chain and ramp that saved it")
        stage = self._stage(place.records)
        if (place.records - stage.records) % stage.batch:
            raise _position.PlanChanged(
                ("ramp",),
                f"the saved data position is {place.records} records in, and this "
                f"ramp reads {stage.batch} records a step from record "
                f"{stage.records} on, so no step of it ends there: the checkpoint "
                f"was written by a run that ramped differently"
            )
        if isinstance(place, _position.Ramped):
            if place.skip % self._partition.count:
                raise _position.PlanChanged(("topology",), f"the saved ramp's next read skips {place.skip} "
                                            f"records, which {self._partition.count} readers cannot share "
                                            "evenly")
            self._restored(place.origin, place.source)
            skip, origin = place.skip, place.origin
        elif self._phases is not None:
            # The phases read their orders in whole batches from each phase's start, and a ramp's step can
            # end inside one: checked at the ramp's count, the phases resume at that batch's start, the
            # records before the count skipped.
            skip, origin = self._phases.skipped(state), self._origin
            if skip % self._partition.count:
                raise _position.PlanChanged(("topology",), f"the saved ramp's position is {skip} records "
                                            f"into a batch of its phase, which {self._partition.count} "
                                            "readers cannot share evenly")
            self._phases.resumed(state)
        else:
            self._restored(place.origin, _position.encode(dataclasses.replace(
                place, records=place.records - place.origin, origin=0)))
            skip, origin = self._skip, place.origin
        self._held, self._mark = None, None
        self._records, self._skip, self._origin = place.records, skip, origin

    def restarted(self, steps: int, saved: bytes | None = None) -> bytes:
        """This ramp's position where a resume starts its data again at step `steps`, the run's: the records
        its own stages hand over in that many steps, which place its stage, its source opened at its start
        (`_position.Global.origin`; an elastic read's own position beside the ramp's count; phases', the phase
        those records stand in, each phase before it past the shift the run's position `saved` states,
        `PhasedStream.placed`). Its read is opened again at its start stepping by the ramp from there, its
        first record the run's `records`th, and the position names the plan it deals by."""
        records = records_through(self._stages, steps)
        if self._phases is not None:
            return self._phases.placed(records, saved)
        self._dealt_from(records, self._dealt_read(records, again=True))
        if self._elastic:
            return _position.encode_ramped(_position.Ramped(self._elastic_state(), 0, records, records))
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
        stages = ramp.stages(dataset.batch, partition.window)

        def opened(origin: int) -> Iterator[Batch]:
            # Its read stepping by the ramp from the run's record `origin` (`DataPartition.ramp`).
            return dataset.train(dataclasses.replace(partition, ramp=stages_from(stages, origin)))

        stream = opened(0)
        if isinstance(stream, PhasedStream):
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
                return RampedStream(stream, stages, partition, tail=dataset.tail,
                                    order_records=dataset.order_records, elastic=elastic, opened=opened)
        closed(stream)
        raise TypeError(
            f"a batch ramp cuts the step out of a global record order, and "
            f"{type(stream).__name__} hands over batches it has cut itself; ramp "
            f"a dataset compiled to a global record order"
        )

    return dataclasses.replace(dataset, train=train, ramp=ramp)


def ramp_steps_label(stages: Sequence[Stage]) -> str:
    """`stages` formatted as `plan.RAMP_STEPS` and `balance_steps` state them."""
    return ",".join(f"{stage.batch}@{stage.records}" for stage in stages)


def needs_ramp_steps(position: bytes) -> bool:
    """Whether `position` holds a rampable non-`WorkBalance` data plan with unknown ramp provenance
    (lacking both `plan.RAMP_STEPS` and the `plan.RAMP_STATED` marker)."""
    from dew.data.plan import RAMP_STATED, RAMP_STEPS

    missing = False

    def inspect(plan: Mapping[str, object], offset: int | None) -> Mapping[str, object]:
        nonlocal missing
        if offset is None or plan.get(RAMP_STATED) is True:
            return plan
        rules = plan.get("rules")
        derived = plan.get("derived")
        if (isinstance(rules, Mapping) and "balance" not in rules
                and (not isinstance(derived, Mapping) or RAMP_STEPS not in derived)):
            missing = True
        return plan

    _position.replanned_at(position, inspect)
    return missing


def _plan_batch_size(plan: Mapping[str, object]) -> int | None:
    """Final batch size recorded in `plan`'s own outer `BatchStage` (`plan.described_order`)."""
    from dew.data.plan import described_order

    order = described_order(plan)
    if not isinstance(order, Mapping):
        return None
    stages = order.get("stages")
    if not isinstance(stages, list):
        return None
    for stage in reversed(stages):
        if isinstance(stage, Mapping) and stage.get("class") == "dew.data.pipeline.BatchStage":
            size = stage.get("size")
            if isinstance(size, int) and not isinstance(size, bool) and size > 0:
                return size
    return None


def _recorded_ramp(run_record: Mapping[str, object]) -> tuple[Ramp, int] | None:
    """The original `(ramp, window)` recorded in `run.json`; None when provenance is absent or invalid."""
    from dew import registry

    fields = run_record.get("fields")
    if not isinstance(fields, Mapping):
        return None
    trainer = fields.get("trainer")
    if not isinstance(trainer, Mapping):
        return None
    raw_ramp = trainer.get("batch_ramp")
    if raw_ramp is None or trainer.get("update_tokens") is not None:
        return None
    ramp: object = None
    with contextlib.suppress(TypeError, ValueError, KeyError):
        ramp = registry.from_record(Ramp, raw_ramp)
    if not isinstance(ramp, Ramp):
        return None
    acc = trainer.get("accumulation")
    if acc is None:
        return ramp, 1
    if isinstance(acc, int) and not isinstance(acc, bool) and acc >= 1:
        return ramp, acc
    return None


def recorded_ramp_record(run_record: Mapping[str, object]) -> Mapping[str, object] | None:
    """Minimal attested ramp provenance extracted from `run_record`, or None if unramped/invalid."""
    parsed = _recorded_ramp(run_record)
    if parsed is None:
        return None
    ramp, window = parsed
    return {"fields": {"trainer": {
        "batch_ramp": {"start": ramp.start, "increment": ramp.increment, "samples": ramp.samples},
        "accumulation": None if window == 1 else window,
    }}}


def ramp_held(
    position: bytes,
    run_record: Mapping[str, object] | Callable[[], Mapping[str, object] | None],
) -> bytes:
    """`position` with each rampable non-`WorkBalance` plan lacking `plan.RAMP_STEPS` populated from the
    attested `(batch_ramp, accumulation)` in `run_record` (or resolved lazily once on the first eligible plan
    when `run_record` is a callable, row 18824) and each saved plan's own recorded `BatchStage` size, walking
    cursors once through `_position.replanned_at` and preserving exact original bytes on no-ops."""
    from dew._records import record
    from dew.data.plan import RAMP_STATED, RAMP_STEPS

    resolved = False
    parsed: tuple[Ramp, int] | None = None
    if not callable(run_record):
        resolved = True
        parsed = _recorded_ramp(run_record)
        if parsed is None:
            return position

    def with_steps(plan: Mapping[str, object], offset: int | None) -> Mapping[str, object]:
        nonlocal resolved, parsed
        if offset is None or plan.get(RAMP_STATED) is True:
            return plan
        rules = record(plan.get("rules", {}), "saved data plan rules")
        derived = record(plan.get("derived", {}), "saved derived order")
        if "balance" in rules or RAMP_STEPS in derived:
            return plan
        if not resolved:
            resolved = True
            raw = run_record() if callable(run_record) else None
            parsed = None if raw is None else _recorded_ramp(raw)
        if parsed is None:
            return plan
        ramp, window = parsed
        final = _plan_batch_size(plan)
        if final is None:
            return plan
        stages: tuple[Stage, ...] | None = None
        with contextlib.suppress(ValueError):
            stages = stages_from(ramp.stages(final, window), offset)
        if stages is None:
            return plan
        return {**plan, "derived": {**derived, RAMP_STEPS: ramp_steps_label(stages)}}

    return _position.replanned_at(position, with_steps)


__all__ = [
    "RampedStream",
    "needs_ramp_steps",
    "ramp_held",
    "ramp_steps_label",
    "ramped",
    "recorded_ramp_record",
]
