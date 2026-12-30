"""Two plans of a step contested on the run's own updates (row 21134): no count bounds a program's elapsed
time from above, so only the two's runs tell which updates faster. Each update a contest takes is a real
update of the run's state by one plan's step, the state handed from one to the other only at an update's
boundary (`dew.state.update_open`), which the next one's runner lays out for its split (`laid_out`);
a save settles the contest first, the state it writes laid out for the plan taken, so a resume past it
replays that plan. The contest is its signature's one held step: on settling it holds the plan taken there,
at its own count and code, publishes that plan as the run's, and lets the other go."""

from __future__ import annotations

import dataclasses
import statistics
import time
import weakref
from collections.abc import Callable, Hashable
from typing import TYPE_CHECKING, Literal, NamedTuple

import jax

from dew._coordination import from_every_process
from dew._records import record
from dew.state import update_open
from dew.telemetry.instrumentation import CountedFlops, counting
from dew.training._lowering import LaunchedStep, launched_step
from dew.training._windows import laid_out
from dew.training.memory import code_bytes, local_devices, memory_record

if TYPE_CHECKING:
    from dew._records import JSON
    from dew.batch import Batch
    from dew.state import Accumulation, TrainState
    from dew.training._fit import FitRun
    from dew.training.compiler import Compiled, CompiledStep
    from dew.training.planning import Planned
    from dew.training.trainer import Trainer

TIMED = 3
"""The updates each plan is timed over, after one that warms it: the fewest whose median an update that
waited on the host or on another process does not move."""

ORDER = (0, 1, *(each for _ in range(TIMED) for each in (0, 1)))
"""Which plan each update of a contest runs, the run's (0) and its challenger's (1): each warmed once, then
the two in turn, so a drift over the contest weighs on both alike."""


class Contestant(NamedTuple):
    """One plan of a contest: its compile as the run takes it (`Compiled`: its count, memory, validation,
    plan and its record), the step it runs, the device code its programs hold, the microbatches its window
    holds an update (its split times the run's accumulation), and what it launches (`FitRun.launched`)."""

    compiled: Compiled
    step: CompiledStep
    code: int
    window: int
    launched: LaunchedStep

    @property
    def planned(self) -> Planned:
        """The plan it compiles."""
        assert self.compiled.planned is not None, "a contestant is a plan's compile"
        return self.compiled.planned


class Settled(NamedTuple):
    """How a contest settled (its plan record's `contest`): the plan it `taken`, and each plan's median
    seconds where every update ran (`seconds`), else what settled it (`by`: a save or the run's end before
    them, or updates another signature's steps shared, which left a plan fewer than `TIMED` timed)."""

    taken: Literal["plan", "challenger"]
    seconds: tuple[float, float] | None = None
    by: Literal["a save", "the run's end", "shared updates"] | None = None

    def record(self) -> dict[str, JSON]:
        """The plan record's `contest`."""
        return {"taken": self.taken, **({} if self.seconds is None else {"seconds": list(self.seconds)}),
                **({} if self.by is None else {"settled": self.by})}


Settle = Callable[[Contestant, Contestant, Settled, bool], None]
"""What a contest hands the plan it takes (`Contest.take`), the plan it lets go, how it settled, and
whether the state the run holds is its step's: the plan the trainer publishes as its last."""

Lay = Callable[["TrainState", int], "tuple[TrainState, Accumulation | None]"]
"""How a contest lays a state out for a window of the plan it takes (`laid_out`)."""


class Contest:
    """The step held for a signature while the run's plan and its challenger (`contestants`) contest it:
    each update it begins at a boundary run by one of them (`ORDER`), its calls waited on and timed but
    the first update of each, the contest moving on at the call that ends it (`update_open`), before the
    run counts, saves or logs past it. Only an update every call of which was its own is timed: one another
    signature's step shared (an update spans several batches, each of its own layout's step) moves it on
    untimed, and one another step opened it joins at the plan of that update's window (`met`), no update
    of its own (row 21280: a challenger's window met a step of another split inside an update). Once all
    have run, the one of the fewer seconds at its median, the pool's most, is taken (`taken`: the run's plan
    from there on, `settle`) and runs every call after; the run's plan where either ran fewer than `TIMED`
    whole. Held in the run's steps (`held`), it is the signature's one entry, charged both plans' code and
    holding the count of the plan its next call runs, which the run reads before the call
    (`StepCompiler.drawn`): settling holds the one taken there at its own count and code, publishes what it
    launches, and lets the other go. A save settles it first (`settle_for_save`), on the run's plan unless
    the contest has ended; a state the plan let go stepped last is laid out for the one taken (`lay`)."""

    def __init__(self, contestants: tuple[Contestant, Contestant], settle: Settle, lay: Lay) -> None:
        self.contestants: tuple[Contestant, ...] = contestants
        self.settle, self.lay = settle, lay
        self.taken: tuple[int, Contestant] | None = None
        """Which of the two it took (0 the run's plan, 1 its challenger) and that plan, once it has."""
        self.at = 0
        self.seconds: tuple[list[float], list[float]] = ([], [])
        self.update = 0.0
        """The seconds the update it began has run so far."""
        self.begun = self.whole = False
        """Whether an update it began at a boundary is under way (`ORDER[at]`'s), and whether every call of
        it so far was its own: only such an update is timed."""
        self.joining: int | None = None
        """The plan its calls run inside an update another step opened (`met`), the one of that update's
        window, till the update ends."""
        self.entry: tuple[weakref.ref[FitRun], Hashable] | None = None
        """Its run, held weakly (the run's steps hold the contest), and the signature it steps."""
        self.ran: tuple[int, jax.Array] | None = None
        """Which plan its last call ran (as `taken` names it) and the window size of the state it returned,
        which a save lays out for the plan taken where the one let go stepped it last (`settle_for_save`), as
        the runner reads a state it did not return by that leaf (`StepCompiler.runner`): no plan of it,
        which holds nothing of one it let go."""

    @property
    def turn(self) -> int:
        """Which plan its next call runs, as `taken` names it: the one taken, else the one joining an update,
        else the one whose update is next."""
        if self.taken is not None:
            return self.taken[0]
        return ORDER[self.at] if self.joining is None else self.joining

    @property
    def running(self) -> Contestant:
        """The plan its next call runs (`turn`)."""
        return self.contestants[self.turn] if self.taken is None else self.taken[1]

    @property
    def counted(self) -> CountedFlops | None:
        """The count of the plan its next call runs (`running`)."""
        return self.running.compiled.counted

    def held(self, run: FitRun, signature: Hashable) -> None:
        """Its entry in `run`'s steps (`FitRun.hold_step`), which settling holds the one taken at, and what
        the run's plan launches the run's there, made once (`Contestant.launched`; row 21279: the run's
        steps made it again, each role's callbacks twice), which settling replaces (`take`)."""
        self.entry = (weakref.ref(run), signature)
        run.launched[signature] = self.contestants[0].launched

    def met(self, size: int, opened: bool) -> bool:
        """Whether it runs a state another step laid out last (`dew.training._fit.FitRun.keyed`), its window
        of `size` microbatches, inside an update where `opened`: at a boundary, the update whose turn is
        next begun at its call; inside the update it began or joined, which that step shared, untimed; inside
        one another step opened, at the plan of that update's window (`joining`), till it ends, none of its
        own. An update it began that another step ended moves it on, untimed. False where neither plan's
        window is the open update's, nor one it took: a step at that update's split runs the state."""
        within = opened and size == self.running.window
        if self.taken is None and self.begun and not within:
            self.begun = False
            self._ended(timed=False, active=True)
        if self.taken is not None:
            return not opened or size == self.taken[1].window
        if self.joining is not None and not within:  # The update it joined ended at another step's call.
            self.joining = None
            self._entered(sum(each.code for each in self.contestants))
        if not opened or self.begun or self.joining is not None:
            self.whole = self.whole and not opened
            return True
        windows = [each.window for each in self.contestants]
        self.joining = ORDER[self.at] if windows[ORDER[self.at]] == size else (
            windows.index(size) if size in windows else None)
        self._entered(sum(each.code for each in self.contestants))
        return self.joining is not None

    def __call__(self, state: TrainState, batch: Batch, /, sampled: bool = False) -> tuple:
        if self.taken is not None:
            which, taken = self.taken
            stepped = taken.step(state, batch, sampled)
            self.ran = (which, stepped[0].window_size)
            return stepped
        joined, running = self.joining is not None, self.turn
        if not joined and not self.begun:
            self.begun, self.whole, self.update = True, True, 0.0
        began = time.perf_counter()
        stepped = jax.block_until_ready(self.contestants[running].step(state, batch, sampled))
        self.update += 0.0 if joined else time.perf_counter() - began
        self.ran = (running, stepped[0].window_size)
        # The update this call ends, none open past it: the contest moves on, or settles, at its boundary,
        # the state it hands on laid out for the plan taken where the one let go ran it.
        if not update_open(stepped[0], "a contest's update boundary"):
            if joined:
                self.joining = None
                self._entered(sum(each.code for each in self.contestants))
            else:
                self.begun = False
                self._ended(timed=self.whole, active=True)
            if self.taken is not None and self.taken[0] != running:
                stepped = (self.laid_for_taken(stepped[0]), *stepped[1:])
        return stepped

    def _ended(self, *, timed: bool, active: bool) -> None:
        """At the end of the update it began: that update timed for its plan where `timed` (every call its
        own) and past its first warm, the contest on to the next, and once every update has run, the faster
        taken where each plan ran `TIMED` timed, else the run's plan; `active` where the state the run holds
        is its own step's."""
        if timed and self.at >= 2:  # Past each plan's warming update.
            self.seconds[ORDER[self.at]].append(self.update)
        self.at, self.update = self.at + 1, 0.0
        if self.at < len(ORDER):
            self._entered(sum(each.code for each in self.contestants))
        elif any(len(each) < TIMED for each in self.seconds):
            self.take(0, Settled("plan", by="shared updates"), active=active)
        else:
            ours, theirs = (max(from_every_process(statistics.median(each))) for each in self.seconds)
            which = int(theirs < ours)
            self.take(which, Settled(("plan", "challenger")[which], seconds=(ours, theirs)), active=active)

    def take(self, which: int, settled: Settled, *, active: bool) -> None:
        """Take `contestants[which]` from here on: held at the run's steps entry at its own count and code,
        what it launches the run's (`FitRun.launched`), `settle` handed it, the one it lets go, how it
        `settled` and whether it is `active`, the state the run holds its step's."""
        taken, gone = self.contestants[which], self.contestants[1 - which]
        self.taken, self.contestants, self.joining = (which, taken), (taken,), None
        self._entered(taken.code)
        if (owner := self.owner()) is not None:
            run, signature = owner
            run.launched[signature] = taken.launched
        self.settle(taken, gone, settled, active)

    def owner(self) -> tuple[FitRun, Hashable] | None:
        """Its run, while that lives, and the signature it steps; None before it is held."""
        if self.entry is None or (run := self.entry[0]()) is None:
            return None
        return run, self.entry[1]

    def _entered(self, code: int) -> None:
        """Its entry in the run's steps holding the count of the plan whose update is next (`counted`),
        charged `code`, the device code of the plans it holds; none where the run let the entry go."""
        if (owner := self.owner()) is not None:
            run, signature = owner
            run.compiled.held_again(signature, (self, self.counted), code, lambda held: held[0] is self)

    def laid_for_taken(self, state: TrainState) -> TrainState:
        """`state`, at an update's boundary, laid out for the plan taken (`lay`), as its runner would lay it
        out at its next call: a state saved or handed on states that plan's split."""
        assert self.taken is not None, "a contest's plan is laid out once it is taken"
        which, taken = self.taken
        laid, _ = self.lay(state, taken.window)
        self.ran = (which, laid.window_size)
        return laid


def _held(run: FitRun) -> list[Contest]:
    """The contests the run's steps hold (`FitRun.compiled`), one let go past their budget none of them."""
    return [held[0] for held in run.compiled.values() if isinstance(held[0], Contest)]


def settle_for_save(run: FitRun, state: TrainState) -> TrainState:
    """Settle every contest the run's steps hold on the run's plan, where it has not ended, before a save
    writes the plan a resume takes (`dew.training._written.checkpoint_envelope`), and `state` laid out for
    the plan taken where the one let go stepped it last: no save holds a state an unsettled contest goes on
    from, nor the window of a plan the run no longer runs. A contest whose step made `state` (its last
    call's, `Contest.ran`) is the trainer's to publish; another signature's is settled for its own."""
    for contest in _held(run):
        ran = contest.ran
        active = ran is not None and state.window_size is ran[1]
        if contest.taken is None:
            contest.take(0, Settled("plan", by="a save"), active=active)
        assert contest.taken is not None
        if active and ran is not None and ran[0] != contest.taken[0]:
            state = contest.laid_for_taken(state)
    return state


def contests_ended(run: FitRun) -> None:
    """At the run's end (`Trainer._closed`), every contest its steps hold still open settled on the run's
    plan, the trainer's already, its challenger let go: a run its tokens or its data end inside a contest,
    no save past it."""
    for contest in _held(run):
        if contest.taken is None:
            contest.take(0, Settled("plan", by="the run's end"), active=False)


def window(remaining: int | None) -> bool:
    """Whether a run of `remaining` updates (None where its steps are not stated: a run its tokens or its
    data end) holds a whole contest (`ORDER`)."""
    return remaining is None or remaining >= len(ORDER)


def contested[L, E](trainer: Trainer[L, E], compiled: Compiled, run: FitRun | None, batch: Batch) -> Compiled:
    """`compiled`, a step for `batch`, its plan the trainer's (`Trainer._took`: its split, memory, FLOPs,
    validation and plan record), held as a contest (`Contest`) of its plan and the plan's challenger
    (`Planned.challenger`): only in a fit's `run` (none for a step at the split of an update another step
    opened, `FitRun.keyed`) that resumed no checkpoint (whose plan it replays, `FitRun.checkpointed`), whose
    stated steps hold a whole contest (`window`) and which draws no pass count a microbatch (whose drawing
    step is its own); the search holds only a challenger that hands the state on as the plan does
    (`repricing.alike`). Else as it is, the challenger let go: its executables let go of where the compiler
    holds them (`CodeBounded.let_go`). The trainer holds the plan's step, never the contest, which the run's
    steps own. The plan a contest takes is the one a checkpoint states (`StepCompiler.keep_plan`), and the
    trainer's where its step made the state the run holds, its record the contest's."""
    planned = compiled.planned
    if planned is None or (challenger := planned.challenger) is None:
        return trainer._took(compiled)
    plain = dataclasses.replace(compiled, planned=dataclasses.replace(planned, challenger=None))
    stepping, mesh, compiler = trainer._stepping(), trainer.device_mesh, trainer._compiler
    accumulation = stepping.settings.accumulation

    def let_go(gone: Planned, kept: Planned) -> None:
        held = {id(exe) for _, exe in kept.inventory()}
        compiler._executables.let_go(exe for _, exe in gone.inventory() if id(exe) not in held)

    # A run's steps are its batches, `accumulation` of them an update.
    if (run is None or run.checkpointed or trainer.phase_passes.sampled is not None
            or not window(None if run.steps is None else (run.steps - run.current) // accumulation)):
        let_go(challenger, planned)
        return trainer._took(plain)
    runner = compiler.runner(stepping, challenger, mesh)
    theirs = dataclasses.replace(
        plain, split=challenger.split, executable=challenger.executable, planned=challenger, step=runner,
        plan={**record(plain.plan, "the step's plan"), **challenger.record(),
              "kernels": challenger.candidate.kernels.record()},
        memory=memory_record(challenger.executable, local_devices(mesh), challenger.candidate.held,
                             fits=True),
        counted=CountedFlops(counting(challenger.executable), challenger.split),
        validation=stepping.validation(challenger.candidate.prepared))
    # Its plan's key and policy as its step was compiled, in its batch's phase: a save settling it may fall
    # in another phase, whose program keys another plan (`StepCompiler.keep_plan`).
    held, key = compiler.plan_of(batch), compiler.plan_key(batch)
    policy = () if held is None or held.policy is None else held.policy

    def settle(taken: Contestant, gone: Contestant, settled: Settled, active: bool) -> None:
        let_go(gone.planned, taken.planned)
        if active:
            trainer._took(dataclasses.replace(taken.compiled, plan={
                **record(taken.compiled.plan, "the step's plan"), "contest": settled.record()}))
        compiler.keep_plan(key, dict(taken.planned.rung), taken.planned.split, policy)

    def entered(each: Compiled, step: CompiledStep, plan: Planned) -> Contestant:
        code = max(from_every_process(code_bytes(*(exe for _, exe in plan.inventory()))))
        return Contestant(each, step, code, plan.split * accumulation, launched_step(plan, plan.executable))

    assert plain.step is not None, "a fit's plan is compiled to a step"
    contestants = (entered(trainer._took(plain), plain.step, planned),
                   entered(theirs, runner, challenger))
    return dataclasses.replace(plain, step=Contest(contestants, settle, laid_out))
