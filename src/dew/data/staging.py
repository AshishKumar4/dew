"""The stages a run reads its batches in: a batch ramp's (`Ramp`), growing its batch over the run's first
records, and a read of phases' on the step clock (`PhaseStaging`), each where an update begins; and the
steps a count of records takes through them (`steps_through`, `records_through`), and the stages a read
opened partway through a run steps by (`stages_from`)."""

from __future__ import annotations

import bisect
import dataclasses
import itertools
from collections.abc import Sequence
from typing import Literal

type Tail = Literal["dropped", "read"]
"""What becomes of the records an epoch leaves short of a whole batch (`Loader.tail`): `read`, where
an order that reads on carries them into the next epoch's first batch or one that keeps its last
short batch fills it; `dropped`, where a training order that ends drops them."""


@dataclasses.dataclass(frozen=True)
class Stage:
    """One stage of a batch ramp: the global batch a step reads in it, and the record it starts at."""

    batch: int
    records: int


def _update_aligned(stages: tuple[Stage, ...], window: int) -> tuple[Stage, ...]:
    """`stages` each beginning at the first multiple of `window` steps at or after the step it begins
    at, counted from the run's first: every start is taken from the given schedule, not from the
    stage before it moved, so no stage drifts past its own end, and a stage left with no step is
    dropped. Each start's record is what the stages before it read up to it. A window is at least one
    step."""
    if window < 1:
        raise ValueError(f"a ramp aligns its stages to updates of at least one step; got a window of "
                         f"{window}")
    starts, step = [], 0
    for stage, after in itertools.pairwise(stages):
        starts.append(step)
        step += (after.records - stage.records) // stage.batch
    starts.append(step)
    moved = [-(-start // window) * window for start in starts]
    aligned, records = [], 0
    for index, (stage, start) in enumerate(zip(stages, moved, strict=True)):
        end = moved[index + 1] if index + 1 < len(stages) else None
        if end == start:
            continue
        if aligned:
            records += (start - aligned[-1][1]) * aligned[-1][0].batch
        aligned.append((Stage(batch=stage.batch, records=records), start))
    return tuple(stage for stage, _ in aligned)


@dataclasses.dataclass(frozen=True)
class Ramp:
    """Grows the global batch over the run's first records.

    A run starts at `start` records a step and adds `increment` each time the
    records read since the last increment reach `samples` divided by the
    number of increments. It stops at the batch the dataset was loaded with,
    and the difference must be a whole number of increments, as in MaxText's
    batch rampup.

    MaxText counts the batch per device, while Dew counts the global batch
    everywhere, so `start` and `increment` are records a step: MaxText's
    `per_device_batch_size_start` times the device count is `start` here.

    The stage a run is in depends only on the records it has read, which a
    checkpoint already holds as the data position, so a resumed run continues
    the ramp with nothing else saved. A stage lasts
    `ceil(samples / increments / batch)` steps, computed as one integer ratio
    instead of MaxText's two floating-point divisions, so the boundaries are
    exact. A run whose updates pool several steps (`DataPartition.window`)
    begins each stage where an update does, at the first update boundary at or
    after the step it would begin at, as MaxText and torchtitan apply a batch
    schedule per optimizer step: no update pools two stages' batches, and a
    boundary moves by less than one update. The records stay the position, so a
    run resumed under another window cuts its stages again. Where the ramp
    ends, MaxText's loader drops what is left of its buffered batch while Dew
    keeps reading, so from then on MaxText reads later records than Dew in each
    step, although the batch sizes match.
    """

    # MaxText reference: configs/base.yml:755-765 and
    # utils/rampup_batch.py:38-50,53-101.

    start: int
    increment: int
    samples: int

    def stages(self, final: int, window: int = 1) -> tuple[Stage, ...]:
        """Return every stage of the ramp up to `final`, the run's own global batch, each beginning
        where an update of `window` steps does.

        Each stage's batch has to split evenly into the mesh's rows, and so
        into the shares its readers read; the trainer checks every stage
        against the mesh before the run starts.
        """
        if min(self.start, self.increment, self.samples) < 1:
            raise ValueError(
                f"a batch ramp counts records: start={self.start}, "
                f"increment={self.increment} and samples={self.samples} are all "
                f"positive"
            )
        if final <= self.start:
            raise ValueError(
                f"a batch ramp grows into the run's batch: it starts at "
                f"{self.start} and the dataset's batch is {final}, so there is "
                f"nothing to ramp"
            )
        if (final - self.start) % self.increment:
            raise ValueError(
                f"a batch ramp reaches the run's batch in whole increments: "
                f"{final} - {self.start} is not a multiple of {self.increment}"
            )
        increments = (final - self.start) // self.increment
        stages, batch, records = [], self.start, 0
        while batch < final:
            stages.append(Stage(batch=batch, records=records))
            records += -(-self.samples // (increments * batch)) * batch
            batch += self.increment
        stages.append(Stage(batch=final, records=records))
        return _update_aligned(tuple(stages), window)

    def steps_for(self, records: int, final: int, window: int = 1, tail: Tail = "dropped") -> int:
        """Return the number of steps a run of updates of `window` steps takes to read `records`
        records under this ramp, a last step that holds fewer than a batch counted where it is read
        (`tail`).

        Early steps read fewer records, so a pass over a corpus takes more
        steps than it would with the final batch from the start.
        """
        return steps_through(self.stages(final, window), records, tail)


def phase_stages(batches: Sequence[int], starts: Sequence[int]) -> tuple[Stage, ...]:
    """The stages of a read of phases on the step clock (`Loader.stages`): each phase's batch from the record
    it `starts` at, every phase a stage of its own, which begins where an update does (`PhaseStaging`): an
    update's window holds one phase's microbatches, of its batch and layout, through its program, so a
    window a rejection left part filled is dropped there, as a ramp's stage drops it
    (`dew.training.Trainer._staged`)."""
    return tuple(Stage(batch, start) for batch, start in zip(batches, starts, strict=True))


@dataclasses.dataclass
class PhaseStaging:
    """How a read of phases on the step clock stages its run and refuses a phase that begins inside an update
    of `window` steps (`aligned`), by the rule its position names (`dew._position.STAGES`): this Dew's, every
    phase a stage of its own (`phase_stages`), any phase inside an update refused; or, resuming a position an
    earlier Dew wrote (`earlier`), that Dew's, which refused only a phase of other batch or device steps
    (`changed`) inside an update and staged a read in one global order only there (a read per share staged
    every phase), so the run goes on as it trained (row 15638: a translation of a saved run's record,
    deleted at 1.0). Its phases' batches (`batches`), each phase's first record (`starts`, a phase's steps of
    its own batch) and the step each but the last ends at (`ends`)."""

    batches: tuple[int, ...]
    starts: tuple[int, ...]
    ends: tuple[int | None, ...]
    changed: tuple[bool, ...]
    """Whether each phase's batch or device steps differ from the one before's (the first's: True)."""
    window: int = 1
    one_order: bool = True
    """Whether its phases read one global order (`dew.data.dataset.PhasedStream`), not each share its own
    (`dew.data.dataset.StepPhases`)."""
    earlier: bool = False
    checked: bool = dataclasses.field(default=False, compare=False)

    @classmethod
    def of(cls, batches: Sequence[int], ends: Sequence[int | None], changed: Sequence[bool], *,
           window: int = 1, one_order: bool = True) -> PhaseStaging:
        """The staging of phases of `batches` ending at the steps `ends` (the last running on)."""
        begins = (0, *(end for end in ends[:-1] if end is not None))
        starts = tuple(itertools.accumulate(((after - before) * batch for before, after, batch in zip(
            begins, begins[1:], batches, strict=False)), initial=0))
        return cls(tuple(batches), starts, tuple(ends[:-1]), tuple(changed), window, one_order)

    def restored(self, *, earlier: bool) -> None:
        """Stage by an earlier Dew's rule, or this Dew's, as a restored position names it, its refusal
        (`aligned`) checked again by that rule at the next batch."""
        self.earlier, self.checked = earlier, False

    def begins(self, phase: int) -> bool:
        """Whether phase `phase` begins a stage of its own."""
        return not (self.earlier and self.one_order) or self.changed[phase]

    @property
    def stages(self) -> tuple[Stage, ...]:
        """The stages its run steps in (`phase_stages`), by its position's rule."""
        staged = phase_stages(self.batches[:len(self.starts)], self.starts)
        return tuple(stage for phase, stage in enumerate(staged) if self.begins(phase))

    def aligned(self) -> None:
        """Refuse, once, before its first batch, a phase that begins inside an update: any by this Dew's
        rule, one of other batch or device steps alone by an earlier Dew's (`earlier`)."""
        if self.checked:
            return
        for index, until in enumerate(self.ends):
            if until is not None and until % self.window and (not self.earlier or self.changed[index + 1]):
                raise ValueError(f"phase {index + 1} begins at step {until}, inside an update of "
                                 f"{self.window} steps (accumulation {self.window}): an update pools one "
                                 f"phase's microbatches, so end phase {index} at a multiple of "
                                 f"{self.window} steps")
        self.checked = True


def steps_through(stages: Sequence[Stage], records: int, tail: Tail = "dropped") -> int:
    """The steps that read `records` records through `stages`, each stage's steps reading its batch from the
    record it starts at (a ramp's, `Ramp.stages`; phases of other batches, `Loader.stages`), a last step that
    holds fewer than a batch counted where it is read (`tail`)."""
    def whole(count: int, batch: int) -> int:
        return -(-count // batch) if tail == "read" else count // batch

    steps = 0
    for stage, next_stage in itertools.pairwise(stages):
        if records < next_stage.records:
            return steps + whole(records - stage.records, stage.batch)
        steps += (next_stage.records - stage.records) // stage.batch
    return steps + whole(max(records - stages[-1].records, 0), stages[-1].batch)


def records_through(stages: Sequence[Stage], steps: int) -> int:
    """The records `steps` steps read through `stages`, each stage's steps reading its batch from the record
    it starts at (`steps_through`'s inverse, the stages tiling the records)."""
    for stage, next_stage in itertools.pairwise(stages):
        held = (next_stage.records - stage.records) // stage.batch
        if steps < held:
            return stage.records + steps * stage.batch
        steps -= held
    return stages[-1].records + steps * stages[-1].batch


def stages_from(stages: Sequence[Stage], records: int) -> tuple[Stage, ...]:
    """`stages` (a ramp's, from the run's first record) as a read the run opens at its record `records` steps
    by them, in that read's own records: the stage holding `records` from the read's first, each later one
    where it begins past it. `records` ends a step of them (a phase's start, a restart's), so the read's
    steps are the run's."""
    if not stages:
        return ()
    held = bisect.bisect_right([stage.records for stage in stages], records) - 1
    return (Stage(stages[held].batch, 0),
            *(Stage(stage.batch, stage.records - records) for stage in stages[held + 1:]))
