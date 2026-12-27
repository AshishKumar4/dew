"""A run whose looped model runs a count of passes a phase of its data (`PhasePasses`, `Trainer`'s
`phase_passes`): each phase's step compiled with its own count over the one state, and the device steps
each phase's batch runs inside it (`PhasePasses.devices`), read off the phase a batch says it was read in.

A curriculum over a looped model's depth grows its pass count as its data moves on, one or two passes
while it learns the task's shape, more once it can use them. Each phase's step is the objective's own with
its looped modules run that many passes (`Looping.with_passes`), the same parameters and optimizer state,
compiled once a count; between steps the objective holds the last phase's, the model the run validates and
hands on.
"""

from __future__ import annotations

import contextlib
import functools
import inspect
import itertools
import math
import weakref
from collections.abc import Callable, Collection, Hashable, Iterator, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from typing import TYPE_CHECKING, ClassVar, Protocol

import jax
import numpy as np
from flax import linen as nn

from dew._records import (
    JSON,
    NUMERICS_KEY,
    OWN_PASSES_KEY,
    PASSES_KEY_FIELD,
    PHASE_PASSES_KEY,
    PRODUCTS_KEY,
    SAMPLED_PASSES_KEY,
    integer,
    listed,
)
from dew.batch import PHASE, Batch
from dew.nn.protocols import Looped, Looping
from dew.objectives.base import Objective

if TYPE_CHECKING:
    from dew.data.pipeline import DeviceStep
    from dew.state import TrainState


class Holding[L, E](Protocol):
    """What holds the objective a step is built from: a `Trainer`, and the `StepCompiler` that compiles
    it."""

    objective: Objective[L, E]


def _looped(module: nn.Module) -> bool:
    """Whether `module` runs a block of its layers in passes it can be given (`Looped`, `Looping`)."""
    return isinstance(module, Looped) and isinstance(module, Looping) and module.loop is not None


def _chooses_passes(module: nn.Module) -> bool:
    """Whether `module` loops by passes no count given per call runs (`Loop.counted_per_call`): one cache
    shared across them, each token handed on at an exit threshold, Euler passes or several blocks."""
    loop = module.loop if _looped(module) and isinstance(module, Looped) else None
    return loop is not None and not loop.counted_per_call


def _takes_counts(module: nn.Module, method: str | None) -> bool:
    """Whether `method`, the forward an objective reads `module` by (`Objective.counted_forward`), names the
    count of its loop's passes a call runs (`loop_passes`) among its own parameters, as Dew's decoders' and
    its multimodal wrapper's do; one that names it not, an adapter's handing its keywords on among them,
    states no count it reads."""
    forward = None if method is None else getattr(type(module), method, None)
    return forward is not None and "loop_passes" in inspect.signature(forward).parameters


def trained_counts(saved: list[JSON], counts: list[JSON]) -> list[JSON]:
    """A run's `counts` as a checkpoint's record of the phases it trained (`saved`, `training_record`'s)
    compares them: each phase it trained, and a null for each it did not; none past its last."""
    return [None if held is None else count for held, count in zip(saved, counts, strict=False)]


def phase_of(batch: Batch) -> int:
    """The phase `batch` was read in: its host `PHASE`'s index, 0 where its data has none (a loader's that
    marks no phase, its one phase's)."""
    return batch[PHASE].index if PHASE in batch else 0


def _counting[L, E](objective: Objective[L, E]) -> list[nn.Module]:
    """`objective`'s program modules the run's count of passes runs (`ProgramModule.counted`): those its
    counts are admitted against, copied at and priced by."""
    return [entry.module for entry in objective.program_key() if entry.counted]


def _horizons[L, E](objective: Objective[L, E]) -> tuple[int | None, ...]:
    """The final passes each of `objective`'s modules (`program_key`) trains through
    (`Loop.backprop_steps`), None for one that loops through every pass, loops not at all or runs its own
    passes (`ProgramModule.counted`)."""
    return tuple(entry.module.loop.backprop_steps if entry.counted and _looped(entry.module) else None
                 for entry in objective.program_key())


def _counted[L, E](objective: Objective[L, E], passes: int,
                   horizons: Sequence[int | None]) -> list[nn.Module]:
    """`objective`'s modules (`program_key`) with each looped one the run's count runs
    (`ProgramModule.counted`) run `passes` times, each training through its run's configured final
    passes (`horizons`, `_horizons` of the run's own objective) or all of them where `passes` is fewer: a
    module a rung restored at another count keeps the run's horizon, not the one that count clamped it to;
    every other module as it is."""
    return [_passed(entry.module, passes, horizon) if entry.counted else entry.module
            for entry, horizon in zip(objective.program_key(), horizons, strict=True)]


def _passed(module: nn.Module, passes: int, trained: int | None) -> nn.Module:
    """`module` run `passes` times where it loops (`Looping.with_passes`), else as it is, training through
    its final `trained` passes (`Loop.backprop_steps`), or all of them where `passes` is fewer."""
    if not _looped(module):
        return module
    assert isinstance(module, Looping)
    passed = module.with_passes(passes, backprop_steps=None if trained is None else min(trained, passes))
    assert isinstance(passed, nn.Module), "a looped module keeps its loop"
    return passed



def key_words(key: jax.Array) -> tuple[int, ...]:
    """The words of `key`'s data, read off this process's copy of it: a run's key, whole on every device it
    lies on (a trainer's own, a placed state's `key`)."""
    return tuple(int(word) for word in np.asarray(jax.random.key_data(key).addressable_data(0)).ravel())


class DrawBindings:
    """The key each state a placement or a compiled step made draws its run's pass counts under, held by the
    state itself while it lives (`bind`, `words`): a placement binds the state it returns, a drawing step
    the state each of its calls returns (`dew.training.compiler.DrawingStep`), so a state's descendants draw
    as its placement bound it, whichever placement came after (row 17806: one key held for the trainer was
    the last placement's, and one run key can name two placements' streams)."""

    def __init__(self) -> None:
        self._held: dict[int, tuple[int, ...]] = {}

    def bind(self, state: TrainState, words: tuple[int, ...]) -> None:
        """`state` drawing under `words` while it lives: its id, which no other object takes meanwhile, kept
        until it is collected."""
        self._held[id(state)] = words
        weakref.finalize(state, self._held.pop, id(state), None)

    def words(self, state: TrainState) -> tuple[int, ...] | None:
        """The words `state` was bound to (`bind`), None for a state no placement or step made."""
        return self._held.get(id(state))


def recorded_words(record: JSON) -> tuple[int, ...] | None:
    """The words of the key the run whose checkpoint's training record is `record` drew its pass counts
    under (`PhasePasses.drawn_record`), which a state placed from it draws under too; None where it records
    none (an earlier Dew's, whose run drew them under its trainer's own key, before its state's split)."""
    match record:
        case {"passes_key": list() as words}:
            return tuple(listed(words, "the saved pass key", read=integer, what="a key's words"))
        case _:
            return None

@dataclass
class PhasePasses[L, E]:
    """The run's own objective (`base`), a pass count a phase of its data (`counts`, none where every step
    runs the objective's own), the count the step being compiled runs (`current`, None for the
    objective's own), the objective at each count a step was built at (`objective_for`), and the device
    steps each phase's batches run (`devices`) and the step being compiled runs (`device`)."""

    base: Objective[L, E]
    counts: tuple[int, ...] = ()
    current: int | None = None
    built: dict[int, Objective[L, E]] = field(default_factory=dict)
    horizons: tuple[int | None, ...] = ()
    """The final passes each of `base`'s modules trains through (`_horizons`), which every count keeps."""
    sampled: SampledPasses | None = None
    """The law a run draws its pass count from per microbatch, in place of a count a phase (`SampledPasses`):
    its step one program a count from 1 to its cap, its cap the count the objective holds, whatever phase
    its data reads (`count`), with no later phase's step of its own (`counts` none)."""

    def draw(self, words: tuple[int, ...]) -> Callable[[int], int] | None:
        """The run's sampled pass count at a global position (`SampledPasses.count`) under the key `words`
        its state draws them under (`dew.training.trainer.Trainer.passes_words`, the placement's that made
        it), the one draw its drawing step reads at each microbatch's position
        (`dew.training.compiler.DrawingStep`) and a rollout at each of its batches'
        (`dew.training.rollout.PassDrawing`); None where the run draws none."""
        if self.sampled is None:
            return None
        return functools.partial(self.sampled.count, words)

    def drawn_record(self, words: tuple[int, ...]) -> dict[str, JSON]:
        """What a checkpoint records of the key `words` its state's pass counts draw under, which a resume
        adopts (`recorded_words`) and compares with nothing, the counts its run drew its own; none where the
        run draws none."""
        return {} if self.sampled is None else {PASSES_KEY_FIELD: list(words)}

    trained: frozenset[int] = frozenset()
    """The phases the fit's state was trained in, by index, where the run fixes their counts: as its fit
    starts (`began`), none for a fresh state, those the checkpoint it resumes recorded (`resumed`), every one
    for a state it was handed, whose training no record states; then those and each its main loop's steps
    took a batch of (`took`), never fewer, so a resume that moves its data back a phase forgets none it
    trained, and a step crossing two of a token clock's phases at once trains none of the one it skips;
    a cooldown's, an ahead compile's or an inspection's
    batch none (`at`). Those whose counts a checkpoint records (`training_record`'s `trained`), as its
    data's position holds the run to the phases it read alone (`dew.data.dataset.PhasedStream`)."""
    devices: tuple[tuple[DeviceStep, ...], ...] = ((),)
    """The device steps the step of a batch runs on it before its loss
    (`dew.data.dataset.Loader.each_device`, `read`): each phase's, by index, where the phases run other
    objects; else the one set every batch's runs. A phase's steps key its programs (`program`), so phases
    running the same objects share one, and a run of one set keys its programs as a run of none does."""
    firsts: tuple[int, ...] = (0,)
    """Each phase's first phase that runs the same device step objects (`devices`), which keys their
    programs (`program`)."""
    device: tuple[DeviceStep, ...] = ()
    """The device steps of the step being compiled (`at`): those of the phase its batch was read in (`steps`),
    which its trace, its inputs' shapes, a host step's forward and the trace's key run."""
    first: int = 0
    """The first phase that runs the step being compiled's device steps (`firsts`, `at`)."""
    phase: int = 0
    """The data phase the batch of the step being compiled was read in (`at`)."""

    @classmethod
    def of(cls, objective: Objective[L, E], stated: Sequence[int] | None,
           sampled: SampledPasses | None = None) -> PhasePasses[L, E]:
        """`stated` checked: each count at least one, the objective's modules looping, the last phase's count
        the one they hold, the model the run hands on. No counts where it states none; a run that draws its
        count per microbatch (`sampled`) holds its cap's, and states no count a phase beside it."""
        if sampled is not None:
            if stated is not None:
                raise ValueError("a run states its loop's pass counts once: one a phase of its data "
                                 "(phase_passes) or one drawn per microbatch (sampled_passes)")
            # Its loop holding the cap, checked as a phase's count is: a model that loops not is refused
            # first, as a phase's count refuses it.
            capped = cls.of(objective, (sampled.cap,))
            if not objective.reads_pass_counts:
                raise ValueError(f"{type(objective).__name__} runs its loop at the cap whatever count a "
                                 "microbatch draws, reading none (Objective.reads_pass_counts): "
                                 "sampled_passes trains an objective that does; phase_passes runs this one "
                                 "at a phase's count")
            if uncounted := [type(module).__name__ for module in _counting(objective) if _looped(module)
                             and not _takes_counts(module, objective.counted_forward(module))]:
                raise ValueError(f"{', '.join(uncounted)} loops and its forward takes no count of passes a "
                                 "call runs (`loop_passes`), so it would run every pass at the cap whatever "
                                 "count a microbatch draws: sampled_passes needs it; phase_passes runs it at "
                                 "a phase's count")
            if unrunnable := [type(module).__name__ for module in _counting(objective)
                              if _chooses_passes(module)]:
                raise ValueError(f"{', '.join(unrunnable)} loops by passes no count given per call runs "
                                 "(`Loop.counted_per_call`: a shared cache, an exit threshold, Euler passes "
                                 "or "
                                 "several blocks; `run_loop`, row 12300): sampled_passes refuses it; "
                                 "phase_passes runs it at a phase's count")
            # No phase's count beside it.
            return replace(capped, counts=(), current=sampled.cap, sampled=sampled)
        if stated is None:
            return cls(objective)
        counts = tuple(int(count) for count in stated)
        if not counts or min(counts) < 1:
            raise ValueError(f"phase_passes runs each phase at least one pass, got {list(counts)}")
        looped = [module for module in _counting(objective) if _looped(module)]
        if not looped:
            raise ValueError(f"phase_passes runs a looped model's passes, and {type(objective).__name__} "
                             "runs none (dew.nn.protocols.Looped)")
        held = {module.loop.steps for module in looped
                if isinstance(module, Looped) and module.loop is not None}
        if held != {counts[-1]}:
            raise ValueError(f"the objective's loop runs {sorted(held)} passes and the last phase "
                             f"{counts[-1]}: it holds the count the run hands on")
        return cls(objective, counts, horizons=_horizons(objective))

    def count(self, batch: Batch) -> int | None:
        """The count of the phase `batch` was read in (its host `PHASE`, phase 0 where its data has none);
        None where the run states no counts; the cap where it draws one per microbatch, whatever phase its
        data reads. A phase past the counts is refused, naming both."""
        return self._count_at(phase_of(batch))

    def _count_at(self, phase: int) -> int | None:
        """`count` of a batch of phase `phase`."""
        if self.sampled is not None:
            return self.sampled.cap
        if not self.counts:
            return None
        if phase >= len(self.counts):
            raise ValueError(f"a batch of the run's phase {phase} meets phase_passes of {len(self.counts)} "
                             "phase(s): one count a phase")
        return self.counts[phase]

    def steps(self, batch: Batch) -> tuple[DeviceStep, ...]:
        """The device steps of the phase `batch` was read in (`devices`, its host `PHASE`, phase 0 where its
        data has none), the one set where every phase runs it."""
        return self._selected(phase_of(batch))[1]

    def _selected(self, phase: int) -> tuple[int | None, tuple[DeviceStep, ...], int]:
        """What the step of a batch of phase `phase` runs, read once off the phase: its count (`count`), its
        device steps (`devices`), and the first phase that runs them (`firsts`), which keys its program
        (`program`). A phase past the run's phases is refused, naming both."""
        passes = self._count_at(phase)
        if len(self.devices) == 1:
            return passes, self.devices[0], 0
        if phase >= len(self.devices):
            raise ValueError(f"a batch of the run's phase {phase} meets device steps of {len(self.devices)} "
                             "phase(s): its data states them a phase")
        return passes, self.devices[phase], self.firsts[phase]

    def read(self, phased: Sequence[tuple[DeviceStep, ...]]) -> None:
        """Takes the device steps of each phase of a run's data (`Loader.each_device`), the one set where
        every phase's are the same objects (`devices`), each phase's first phase that runs its objects
        (`firsts`), and the first phase's as the step's until a batch says its own (`at`)."""
        from dew.data.pipeline import DeviceStep

        held = [DeviceStep.identity_of(steps) for steps in phased]
        firsts = tuple(held.index(identity) for identity in held)
        self.devices, self.firsts = (tuple(phased[:1]), (0,)) if not any(firsts) else (tuple(phased), firsts)
        self.device, self.first = self.devices[0], 0
    def training_record(self, objective: Objective[L, E], *, trained: Collection[int] | None = None
                        ) -> dict[str, JSON]:
        """What a run's steps compute beside its model, as a checkpoint records it and a resume holds it to
        (`dew.training.startup.computation_differs`): `objective`'s settings (`Objective.training_record`),
        the law a pass count drawn per microbatch follows (`SampledPasses`), whose change would draw
        another schedule of passes from the same key and positions (row 10783), and the passes each phase
        runs where the run fixes them (`phase_passes`), whose change computes another step of the phase a
        resume lands in (row 14126), those of the phases `trained` alone where it is given (a checkpoint's,
        its fit's `trained`), each other up to the last of them null: a resume may append phases or change
        those its run has not trained, as its data's position allows; a
        checkpoint records the numerics its programs run under beside it (`numerics_record`, row 13537),
        which a resume compares apart (`numerics_differs`). Where the run counts passes, the looped modules
        that run their own whatever its count (`ProgramModule.counted`, a frozen teacher's) by their places
        among `objective`'s (`own_passes`), which a resume compares as it compares any setting, where both
        records state it (`differing_records`): a checkpoint naming other modules ran another computation
        (row 17351), and one naming none was written by a run that ran them so, row 17327's, which resumes
        (row 17392: a resume refused it)."""
        own: list[JSON] = [place for place, entry in enumerate(objective.program_key())
                           if not entry.counted and _looped(entry.module)]
        counting = self.sampled is not None or bool(self.counts)
        return {**objective.training_record(), **self.passes_record(trained=trained),
                **({OWN_PASSES_KEY: own} if own and counting else {})}

    def passes_record(self, *, trained: Collection[int] | None = None) -> dict[str, JSON]:
        """The passes part of its `training_record`, the law a count is drawn by and each phase's count,
        which a run states as it is built, before its start is laid out (a configured run's admission,
        `dew.training.startup.passes_differ`)."""
        sampled = {} if self.sampled is None else {SAMPLED_PASSES_KEY: self.sampled.record()}
        counts: list[JSON] = (list(self.counts) if trained is None else
                              [count if index in trained else None
                               for index, count in enumerate(self.counts[:max(trained, default=-1) + 1])])
        # A run that fixes its phases' counts always records them, an empty list where its checkpoint trained
        # no phase, which binds none (`training_differs`), told from a record a checkpoint wrote before it
        # recorded them (such a checkpoint is held to its run's counts).
        fixed: dict[str, JSON] = {PHASE_PASSES_KEY: counts} if self.counts and self.sampled is None else {}
        return {**sampled, **fixed}

    def drawn_cap(self) -> int | None:
        """The cap of the pass count a run draws per microbatch, a batch's counted work's width
        (`prepare_counts`); None for any other run."""
        return None if self.sampled is None else self.sampled.cap

    def counted(self) -> list[Objective[L, E] | None] | None:
        """The run's objective at each count from 1 to its cap where it draws one per microbatch, whose work
        a batch counts at each (`prepare_counts`'s `counts`), None at a count its law never draws
        (`SampledPasses.drawn`), whose work no microbatch reads; None for any other run."""
        if self.sampled is None:
            return None
        drawn = set(self.sampled.drawn)
        return [self.objective_for(count) if count in drawn else None
                for count in range(1, self.sampled.cap + 1)]

    def begins(self, programs: Collection[Hashable]) -> bool:
        """Whether the step being compiled (`program`) begins a phase whose count and device steps no step the
        run compiled ran (`programs`, each such step's `program`), past the run's first: a step planned
        afresh, at its own split, where the run is at an update's end (`Trainer._planned_afresh`); never in a
        run whose phases differ in neither."""
        return self.program is not None and bool(programs) and self.program not in programs

    def at(self, batch: Batch) -> int | None:
        """The count of the phase `batch` was read in (`count`) and its device steps (`steps`), taken as the
        step being compiled's (`current`, `device`): the one place a step's phase is read before it is
        built."""
        self.phase = phase_of(batch)
        self.current, self.device, self.first = self._selected(self.phase)
        return self.current

    def took(self, batch: Batch) -> int | None:
        """`at`, for a batch the fit's main loop steps its state on: the phase it was read in held as
        trained (`trained`) besides."""
        if self.counts and self.sampled is None:
            self.trained = self.trained | {phase_of(batch)}
        return self.at(batch)

    def began(self, *, handed: bool) -> None:
        """Starts a fit's phases trained (`trained`): every phase for a state it was `handed`, none
        otherwise, which a resume's checkpoint then adds to (`resumed`)."""
        self.trained = frozenset(range(len(self.counts))) if handed else frozenset()

    def resumed(self, record: JSON) -> None:
        """Holds the phases the checkpoint a run resumes recorded passes of (its `training_record`; an older
        checkpoint's full list, or a prefix, each of its phases) as trained (`trained`)."""
        match record:
            case {"phase_passes": list() as counts}:
                self.trained |= {index for index, count in enumerate(counts) if count is not None}

    def key(self, signature: Hashable) -> Hashable:
        """The compiled step's key for a batch's `signature`: with what it runs beside it (`program`), one
        program a count and a set of device steps."""
        return self.key_at(signature, self.program)

    def key_of(self, batch: Batch, signature: Hashable) -> Hashable:
        """`key` of the step of `batch` itself, of `signature`, read off the phase its host fields say it was
        read in rather than the step being compiled's: the step a batch read ahead of the loop's is placed
        for (a prefetch worker's, `dew.training._fit.FitRun.placing`), and a later phase's as the loop
        keys it (`dew.training.ahead.phase_key`)."""
        passes, _, first = self._selected(phase_of(batch))
        return self.key_at(signature, self._program(passes, first))

    @property
    def program(self) -> Hashable:
        """What the step being compiled runs beside its batch (`current`, `first`; `_program`), which keys
        it (`key`) and the plan kept for it (`dew.training.compiler.StepCompiler._plan_key`)."""
        return self._program(self.current, self.first)

    def _program(self, passes: int | None, first: int) -> Hashable:
        """What a step at `passes` (None for the objective's own) running the device steps phase `first`
        runs first does beside its batch: its count, with that phase where the phases run other steps
        (`devices`), not its own, so a phase of the same steps and count is the same program."""
        return passes if len(self.devices) == 1 else (passes, first)

    @staticmethod
    def key_at(signature: Hashable, program: Hashable) -> Hashable:
        """The key of a step running `program` (`program`; None for the objective's own, of one set of device
        steps) for a batch's `signature`."""
        return signature if program is None else (signature, program)

    def run(self, objective: Objective[L, E], passes: int) -> None:
        """Run `objective`'s looped modules `passes` times, each keeping its other choices, the rest as is."""
        objective.substitute(_counted(objective, passes, self.horizons))

    def restored(self, objective: Objective[L, E]) -> None:
        """`objective`'s looped modules at the step's count again (`current`), where a rung restored the
        modules it was taken with; nothing where the step runs the objective's own."""
        if self.current is not None:
            self.run(objective, self.current)

    def bound(self, objective: Objective[L, E], *holders: Holding[L, E]) -> None:
        """`objective` the run's own from now on (`base`), each of `holders`' too, the copies of the one
        before it at a count let go (`built`): a resume's (`dew.training.restoring.admit_checkpoint`, the
        objective its step continues by, `Objective.resumed`), or the trainer's own again as a fit starts
        afresh, so a fit binds one no other fit, nor the objective its trainer was handed, holds."""
        if objective is not self.base:
            self.base, self.built = objective, {}
        for holder in holders:
            holder.objective = objective

    @contextlib.contextmanager
    def scoped(self, *holders: Holding[L, E]) -> Iterator[None]:
        """Each of `holders`' objective at the step's count while a step is built (`objective_for`), the one
        the step and its host runner hold; the run's own again after."""
        for holder in holders:
            holder.objective = self.objective_for(self.current)
        try:
            yield
        finally:
            for holder in holders:
                holder.objective = self.base

    def apart(self, phase: int) -> PhasePasses[L, E]:
        """These counts with their step at phase `phase`'s count and device steps over an objective of its
        own: `base`'s copy at that count (at its own where the run states none; at the cap of a run drawing
        its count per microbatch, whose policy it keeps, `sampled`), kept by no one else (`built` holds none
        of it), which a compile off the loop builds and climbs its step's rungs on
        (`dew.training.ahead.LaterPlans`) while the loop's objectives stay as they are."""
        passes, device, first = self._selected(phase)
        # A copy whatever its count, whose rungs the compile off the loop climbs in place (`Planned.at`).
        modules = ([entry.module for entry in self.base.program_key()] if passes is None
                   else _counted(self.base, passes, self.horizons))
        objective = self.base.substituted(modules)
        return PhasePasses(objective, self.counts, passes, dict.fromkeys(self.counts, objective),
                           self.horizons, sampled=self.sampled, devices=self.devices, firsts=self.firsts,
                           device=device, first=first)

    @property
    def phased(self) -> bool:
        """Whether its phases' steps differ by their counts (`counts`) or their device steps (`devices`)."""
        return bool(self.counts) or len(self.devices) > 1

    def objective_for(self, passes: int | None) -> Objective[L, E]:
        """The run's objective (`base`, at the last phase's count) at `passes` (a phase's `count`, the
        step's `current`): a copy of it whose looped modules run that many passes, kept for every step of
        the count, which a step, its host runner and its batches' counts (`Trainer._counted_batch`, on the
        prefetch worker) hold while validation and the model the run hands on read `base`. Read off
        `base`, never off a holder that holds a count's copy meanwhile; one copy a count, whichever thread
        asks first."""
        if passes is None or passes == (self.counts[-1] if self.sampled is None else self.sampled.cap):
            return self.base
        if passes not in self.built:
            variant = self.base.substituted(_counted(self.base, passes, self.horizons))
            variant._phase_source = weakref.ref(variant), weakref.ref(self.base)
            self.built.setdefault(passes, variant)
        return self.built[passes]


RATE_SPAN = 39
"""The standard deviations either side of its mode past which a count's integrand over the log rate (a
log-concave one, at least as narrow as its normal density) is 0 beside its peak in float64 (exp(-39² / 2)
underflows past the least subnormal): the span `SampledPasses.cumulative` integrates each count's over."""

MODE_NODES = 64
"""The Gauss-Legendre nodes a unit of count takes in `SampledPasses.cumulative`'s integral of the log rate's
mode over the count, whose integrand is analytic there."""


def _written_discrete(saved: dict[str, JSON]) -> bool:
    """Whether `saved` is a discrete pass law's record as the law wrote it beside a mean and a dispersion,
    before it took neither (`SampledPasses.normalize_saved`): its mean its choices' weighted mean, its
    dispersion 0 and its cap its largest choice."""
    mean, spread, cap = saved.get("mean"), saved.get("dispersion"), saved.get("cap")
    choices, weights = saved.get("choices"), saved.get("weights")
    if not (saved.get("law") == "discrete" and isinstance(mean, int | float)
            and isinstance(spread, int | float) and isinstance(cap, int) and isinstance(choices, list)
            and isinstance(weights, list)):
        return False
    counts = [each for each in choices if isinstance(each, int) and not isinstance(each, bool)]
    chances = [float(each) for each in weights
               if isinstance(each, int | float) and not isinstance(each, bool)]
    if not (counts and len(counts) == len(choices) == len(chances) == len(weights) and sum(chances) > 0):
        return False
    weighed = sum(count * chance for count, chance in zip(counts, chances, strict=True)) / sum(chances)
    return (math.isfinite(mean) and spread == 0.0 and cap == max(counts)
            and math.isclose(mean, weighed, rel_tol=1e-12))


@dataclass(frozen=True)
class SampledPasses:
    """A looped model's pass count drawn afresh for each microbatch a run steps (`count`), or for each batch a
    rollout draws, which every microbatch of it trains at (`dew.training.rollout.PassDrawing`), from a law
    bounded to `cap` (row 7660): `law` 'lognormal-poisson', the count `1 + N`, `N ~ Poisson(Λ)`,
    `log Λ ~ Normal(log(mean - 1) - dispersion² / 2, dispersion²)`, so `mean` is the count's mean before its
    bound, conditioned on 1 to `cap`, as recurrent-depth training draws it (Geiping et al. 2025, arXiv
    2502.05171), by the bounded law's inverse cumulative (`cumulative`), one uniform a draw however little of
    the unbounded law's mass the cap holds. A draw is a function of the run's key and the microbatch's global
    position alone,
    its place among every microbatch the run dispatched: every process draws alike, and a resume, a replan
    or a step of another split draws on as the run would have; a rollout's batch draws at the step it
    trains at, which a resume restores. `law` 'discrete' draws each of `choices`
    (counts 1 to `cap`) with chance its `weight` over their sum (row 17375: `{1, 2, 4}` at weights of one's
    choosing). Each law takes its own parameters alone: a log-normal Poisson count its `mean` and
    `dispersion`, in their places as written before the discrete law (`SampledPasses(4.0, 0.5, 8)`), a
    discrete one its `choices` and `weights`, by name. Its `cap` is stated (0, none, is refused). `hold` is
    the consecutive positions that share one draw, a microbatch's or a rollout run's steps: an engine whose
    cohorts each run at one count changes it once a hold, and the counts keep the law's shares, each hold's
    draw its own."""

    mean: float | None = None
    dispersion: float | None = None
    cap: int = 0
    law: str = "lognormal-poisson"
    _: KW_ONLY
    choices: tuple[int, ...] = ()
    weights: tuple[float, ...] = ()
    hold: int = 1

    LAWS: ClassVar[tuple[str, ...]] = ("lognormal-poisson", "discrete")

    def __post_init__(self) -> None:
        if self.law not in self.LAWS:
            raise ValueError(f"a sampled pass count follows one of the laws {list(self.LAWS)}, "
                             f"not {self.law!r}")
        if self.cap < 1:
            raise ValueError(f"a sampled pass count's cap is at least one pass, not {self.cap}")
        if type(self.hold) is not int or self.hold < 1:
            raise ValueError("a sampled pass count holds for a positive number of positions, "
                             f"not {self.hold!r}")
        if self.law == "discrete":
            self._discrete()
            return
        if self.choices or self.weights:
            raise ValueError("a log-normal Poisson pass count draws from its mean and dispersion, and takes "
                             f"no choices or weights, not {self.choices} and {self.weights}")
        if self.mean is None or self.dispersion is None:
            raise ValueError("a log-normal Poisson pass count draws from its mean and its dispersion, "
                             f"not {self.mean} and {self.dispersion}")
        if not (math.isfinite(self.mean) and self.mean > 1):
            raise ValueError("a log-normal Poisson pass count's mean is above 1, its least count, "
                             f"not {self.mean}")
        if not (math.isfinite(self.dispersion) and self.dispersion >= 0):
            raise ValueError("a log-normal Poisson pass count's dispersion is at least 0, "
                             f"not {self.dispersion}")

    def _discrete(self) -> None:
        """Refuse a discrete law whose choices or weights draw no count: each choice a count of 1 to `cap`,
        once, each weight finite and not negative, one a choice, their sum above 0; and one given a mean or
        a dispersion, which it draws by neither."""
        if self.mean is not None or self.dispersion is not None:
            raise ValueError("a discrete pass count draws from its choices and weights, and takes no mean or "
                             f"dispersion, not {self.mean} and {self.dispersion}")
        if not self.choices or len(self.choices) != len(self.weights):
            raise ValueError(f"a discrete pass count draws its choices {self.choices} each at a weight of "
                             f"its own, not {self.weights}")
        if len(set(self.choices)) != len(self.choices) or not all(
                isinstance(choice, int) and 1 <= choice <= self.cap for choice in self.choices):
            raise ValueError(f"a discrete pass count's choices are counts of 1 to its cap {self.cap}, each "
                             f"once, not {self.choices}")
        finite = all(math.isfinite(weight) and weight >= 0 for weight in self.weights)
        if not finite or sum(self.weights) <= 0:
            raise ValueError(f"a discrete pass count's weights are finite and not negative, their sum above "
                             f"0, not {self.weights}")

    @classmethod
    def normalize_saved(cls, saved: JSON) -> JSON:
        """`saved`, a saved run's record, each discrete law it holds at any depth, as its class's record
        (`{"class", "fields"}`) or its fields alone, read as the law records itself since it took no mean or
        dispersion (`_discrete`) where it was written before, beside them: its mean its choices' weighted
        mean, its dispersion 0 and its cap its largest choice, as that law wrote them (row 17559: such a
        saved run was refused). Any other record as it is, which the law then reads or refuses."""
        match saved:
            case dict() if _written_discrete(saved):
                return {name: value for name, value in saved.items() if name not in ("mean", "dispersion")}
            case dict():
                return {name: cls.normalize_saved(value) for name, value in saved.items()}
            case list():
                return [cls.normalize_saved(value) for value in saved]
        return saved

    def record(self) -> dict[str, JSON]:
        """The law as a checkpoint's training record holds it (`PhasePasses.passes_record`): its cap and law
        and the parameters it draws by alone, a log-normal Poisson count's mean and dispersion, as its runs
        recorded them before the discrete law, a discrete one's choices and weights; and its `hold` where it
        holds a draw past one position, as every run recorded the law before it held any."""
        held: dict[str, JSON] = {} if self.hold == 1 else {"hold": self.hold}
        if self.law == "discrete":
            return {"cap": self.cap, "law": self.law, "choices": list(self.choices),
                    "weights": list(self.weights), **held}
        return {"mean": self.mean, "dispersion": self.dispersion, "cap": self.cap, "law": self.law, **held}

    def count(self, key: Sequence[int], position: int) -> int:
        """The pass count of the run's microbatch at global `position` under the run's `key` (its words,
        `jax.random.key_data`): the bounded law's inverse cumulative (`cumulative`) at one uniform draw, the
        one every position of its `hold` reads."""
        block = int(position) // self.hold
        draws = np.random.Generator(np.random.Philox(np.random.SeedSequence([*map(int, key), block])))
        return 1 + int(np.searchsorted(self.cumulative, draws.random(), side="right"))

    @property
    def drawn(self) -> tuple[int, ...]:
        """The counts the law draws at a chance above 0, what a run counts a step's work at
        (`PhasePasses.counted`): a discrete law's choices of positive weight, a log-normal Poisson law's
        every count from 1 to its cap (row 17414)."""
        if self.law == "discrete":
            return tuple(choice for choice, weight in zip(self.choices, self.weights, strict=True)
                         if weight > 0)
        return tuple(range(1, self.cap + 1))

    @functools.cached_property
    def cumulative(self) -> np.ndarray:
        """The bounded law's cumulative probability at each count 1 to `cap`, its last 1, from each count's
        log probability less a term common to all: the Poisson's of the count less one at the rate
        `exp(location)` without dispersion (its common `-exp(location)` left out, which past a mean of
        2^53 would round every count's alike); else the Poisson's integrated over the log rate's normal
        density, its log integrand `n x - exp(x) - (x - location)² / (2 dispersion²) - log n!` concave in the
        log rate `x`: its peak value, its integral over the count of its mode (`_mode`, Laplace's envelope:
        the peak's derivative in `n` is the mode less `digamma(n + 1)`), so no count's peak is the difference
        of the exponential's large values; and its integral about its own mode scaled by the peak
        (`_about_mode`), never about `location`, from which a cap low beside the mean moves each count's mass
        far. Then conditioned on the cap. A discrete law's, each choice's weight over their sum."""
        if self.law == "discrete":
            chances = np.zeros(self.cap)
            chances[np.asarray(self.choices) - 1] = self.weights
            # Over the largest weight first, so finite weights however large sum finite (row 17413).
            chances /= chances.max()
            cumulative = np.cumsum(chances / chances.sum())
            # From the last count drawn on, 1 but for the sum's rounding, which no uniform draw may pass to a
            # count of no weight.
            cumulative[int(np.flatnonzero(chances)[-1]):] = 1.0
            return cumulative
        assert self.mean is not None and self.dispersion is not None, "a log-normal Poisson law holds both"
        mean, dispersion = self.mean, self.dispersion
        below = np.arange(self.cap)
        factorials = np.array([math.lgamma(n + 1) for n in below])
        location = math.log(mean - 1) - dispersion * dispersion / 2
        if location == -math.inf:
            # A dispersion whose square float64 cannot hold: a count past one is drawn with chance
            # exp(-dispersion² / 8) or less (its rate past its least value), 0 in float64.
            return np.ones(self.cap)
        if dispersion == 0:
            logs = below * location - factorials
        else:
            nodes, weights = np.polynomial.legendre.leggauss(MODE_NODES)
            counts = below[1:, None] + (nodes[None, :] - 1) / 2
            units = _mode(counts, location, dispersion) @ (weights / 2)
            modes = _mode(below.astype(float), location, dispersion)
            logs = (np.concatenate([[0.0], np.cumsum(units)]) - factorials
                    + np.array([_about_mode(float(mode), dispersion) for mode in modes]))
        probabilities = np.exp(logs - logs.max())
        cumulative = np.cumsum(probabilities / probabilities.sum())
        # The sum's last partial is 1 but for its rounding, which a uniform draw past it must not reach.
        cumulative[-1] = 1.0
        return cumulative


type PassPolicy = int | tuple[int, ...] | SampledPasses
"""The passes a looped model's loop runs each step of a run (`dew.config.DecoderRunConfig.passes`): one
count; one count a phase of the run's data (`Trainer`'s `phase_passes`); or a count drawn afresh for each
microbatch (`SampledPasses`, `Trainer`'s `sampled_passes`)."""


def _mode(counts: np.ndarray, location: float, dispersion: float) -> np.ndarray:
    """The log rate at which each count's log integrand peaks (`SampledPasses.cumulative`), at real counts
    `counts` too: the root of its derivative `dispersion² (count - exp(x)) - (x - location)`, decreasing in
    `x`, bisected between `location` and the count's log (a count of 0 left of `location` by
    `dispersion² exp(location)`, at most a million) to float64's last bit, its sign compared, never
    computed, where the exponential's terms overflow."""
    with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
        logs = np.log(np.where(counts > 0, counts, 1.0))
        reach = min(dispersion ** 2 * math.exp(min(location, 709.0)), 1e6)
        low = np.where(counts > 0, np.minimum(location, logs), location - reach)
        high = np.where(counts > 0, np.maximum(location, logs), location)
        while True:
            middle = (low + high) / 2
            if not np.any((middle > low) & (middle < high)):
                return low
            rising = dispersion ** 2 * (counts - np.exp(middle)) > middle - location
            low, high = np.where(rising, middle, low), np.where(rising, high, middle)


def _about_mode(mode: float, dispersion: float) -> float:
    """The log of a count's integrand over the log rate (`SampledPasses.cumulative`) about its `mode`, scaled
    by its peak and by the normal density's width: the integral over the standardized log rate `z` (`x = mode
    + dispersion z`) of `exp(-exp(mode) (expm1(dispersion z) - dispersion z) - z² / 2)`, the peak's own terms
    cancelled exactly by the mode's equation, so nothing in it is the difference of large values. In units
    of its peak's width (`1 / sqrt(1 + dispersion² exp(mode))`, held as its log so no dispersion's square
    overflows, `u = z / width`): its log's curvature is at least 1 in `u` above the mode and in `z` below it,
    so it is 0 beside its peak past `RATE_SPAN` units above and `RATE_SPAN` deviations below, or where it
    reaches 0 first; each side in panels doubling from one unit (scipy's adaptive quadrature on each), so no
    panel is wider than the integrand's own scale where it starts."""
    from scipy import integrate

    scale = math.exp(mode)
    # log(1 + dispersion² exp(mode)) as a softplus of its log, finite however large the dispersion.
    curvature = 2 * math.log(dispersion) + mode
    log_width = -(curvature + math.log1p(math.exp(-curvature)) if curvature > 0
                  else math.log1p(math.exp(curvature))) / 2
    width, stride = math.exp(log_width), math.exp(math.log(dispersion) + log_width)

    def integrand(u: float) -> float:
        t = stride * u
        # expm1(t) - t, its series where the difference would cancel.
        lost = t * t / 2 * (1 + t / 3 + t * t / 12) if abs(t) < 1e-4 else math.expm1(min(t, 709.0)) - t
        exponent = scale * lost + (width * u) ** 2 / 2
        return 0.0 if exponent > 745 else math.exp(-exponent)

    def panels(side: float, reach: float) -> list[float]:
        edges = [0.0, side]
        while abs(edges[-1]) < reach and integrand(edges[-1]) > 0:
            edges.append(side * min(2 * abs(edges[-1]), reach))
        return edges

    halves = (panels(1.0, RATE_SPAN), panels(-1.0, RATE_SPAN / width if width > 0 else math.inf)[::-1])
    total = sum(integrate.quad(integrand, start, end, epsabs=0, epsrel=1e-13, limit=200)[0]
                for edges in halves for start, end in itertools.pairwise(edges))
    return log_width + math.log(total)


def numerics_record() -> dict[str, JSON]:
    """The numerics a run's programs run under where it is read (`generation.numerics`: a trainer's
    `TrainerAdvanced.numerics`, a run config's precision, else JAX's own), as a checkpoint's training record
    holds them (`PhasePasses.training_record`): its forms, recipe and outputs, which no tree or loss scale
    shows (row 13537), and the precision its unpinned products multiply at as it is read, resolved
    (`effective_precision`) and named canonically (`precision_names`: 'highest' and 'float32' one), none
    where JAX's is unset, in place of the precision they declare, which names one only beside JAX's own
    setting: "default" and "highest" under JAX's "highest" compute alike (row 13708)."""
    from dew.nn.kernels import generation
    from dew.nn.numerics import Numerics
    from dew.nn.precision_values import effective_precision, precision_names
    from dew.registry import to_record

    numerics = to_record(generation.numerics(), Numerics)
    if isinstance(numerics, dict):
        numerics.pop("matmul", None)
    products: list[JSON] = [*sorted(precision_names(effective_precision(None)))]
    return {NUMERICS_KEY: numerics, PRODUCTS_KEY: products}
