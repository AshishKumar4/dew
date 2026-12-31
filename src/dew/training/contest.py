"""Two plans of a step contested on the run's own updates (row 21134): no count bounds a program's elapsed
time from above, so only the two's runs tell which updates faster. Each update a contest takes is a real
update of the run's state by one plan's step, the state handed from one to the other only at an update's
boundary (`dew.state.update_open`), which the next one's runner lays out for its split (`laid_out`);
a save settles the contest first, the state it writes laid out for the plan taken, so a resume past it
replays that plan. The contest is its signature's one held step: on settling it holds the plan taken there,
at its own count and code, publishes that plan as the run's, and lets the other go."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import statistics
import time
import weakref
from collections.abc import Callable, Hashable, Iterator
from typing import TYPE_CHECKING, Literal, NamedTuple

import jax

from dew._coordination import from_every_process
from dew._records import record
from dew.state import Open, local_count, update_open
from dew.telemetry.instrumentation import CountedFlops, counting
from dew.telemetry.profile import region
from dew.telemetry.records import AxisLink, StepCompiled
from dew.training._lowering import LaunchedStep, launched_step
from dew.training._windows import laid_out
from dew.training.memory import code_bytes, local_devices, memory_record, recompute_record
from dew.training.repricing import Contests, alike

if TYPE_CHECKING:
    from dew._records import JSON
    from dew.batch import Batch
    from dew.distributed.batches import Signature
    from dew.state import Accumulation, TrainState
    from dew.training._fit import FitRun
    from dew.training.compiler import Compiled, CompiledStep
    from dew.training.planning import Planned
    from dew.training.repricing import Deferral
    from dew.training.trainer import Trainer
    from dew.training.transaction import Committed

TIMED = 3
"""The updates each plan is timed over, after one that warms it: the fewest whose median an update that
waited on the host or on another process does not move."""

ORDER = (0, 1, *(each for _ in range(TIMED) for each in (0, 1)))
"""Which plan each update of a contest runs, the run's (0) and its challenger's (1): each warmed once, then
the two in turn, so a drift over the contest weighs on both alike."""

_BRANCHING: contextvars.ContextVar[bool] = contextvars.ContextVar("dew contests branching", default=False)


@contextlib.contextmanager
def branching() -> Iterator[None]:
    """Steps run within it update a branch of the run apart from it (a cooldown's, `dew.training._cooling`),
    each contest the run's steps hold running the run's plan there (`Contest.plan`), untimed, its turns, its
    vote and what it ran untouched (row 21305: a cooldown's discarded updates finished a contest's vote and
    switched the run's plan)."""
    token = _BRANCHING.set(True)
    try:
        yield
    finally:
        _BRANCHING.reset(token)


def branched() -> bool:
    """Whether the steps run now update a branch of the run (`branching`)."""
    return _BRANCHING.get()


ALONE = (0,) * (1 + TIMED)
"""The updates the run's plan runs alone while its challenger is not compiled (`Deferred`): warmed once,
then timed, its median read against the floor of the challenger's update."""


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


type By = Literal["a save", "the run's end", "shared updates", "its floor", "its challenger's compile",
                  "its remaining updates"]
"""What settled a contest before both plans' updates ran (`Settled.by`)."""


class Settled(NamedTuple):
    """How a contest settled (its plan record's `contest`): the plan it `taken`, and each plan's median
    seconds where every update ran (`seconds`), else what settled it (`by`: a save or the run's end before
    them, updates another signature's steps shared, which left a plan fewer than `TIMED` timed, the
    floor of a challenger not compiled, which the plan's median read no slower than, or that challenger's
    compile, which found no plan to contest), with the plan's median and that floor (`floored`)."""

    taken: Literal["plan", "challenger"]
    seconds: tuple[float, float] | None = None
    by: By | None = None
    floored: tuple[float, float] | None = None

    def record(self) -> dict[str, JSON]:
        """The plan record's `contest`."""
        return {"taken": self.taken, **({} if self.seconds is None else {"seconds": list(self.seconds)}),
                **({} if self.by is None else {"settled": self.by}),
                **({} if self.floored is None else {"floored": list(self.floored)})}


class Attempted(NamedTuple):
    """What a deferred challenger's compile made (`Deferred.compile`, `Contest.decided`): the search's
    compile (`compiled`), none where it refused every place (`PlanRefused`), the contestant it admits
    (`challenger`), none where that compile hands the state on otherwise or is the run's own plan, and what
    its objective recomputed as it compiled (`remat`, `recompute_record`), read inside the compile's own
    scope, which the run's plan's is again past it."""

    compiled: Compiled | None
    challenger: Contestant | None
    remat: JSON = None


class Deferred(NamedTuple):
    """A challenger a contest holds uncompiled (`repricing.Deferral`): the fewest seconds its update takes
    (`floor`), and its compile over the state and batch of the update its plan's runs read slower than that
    (`compile`): what it made, its compile and the contestant it admits (`Attempted`)."""

    floor: float
    compile: Callable[[TrainState, Batch], Attempted]
    room: Callable[[], bool]
    """Whether the run's steps left hold a whole contest still (`admitted`), read as it decides."""


Settle = Callable[[Contestant, Contestant | None, Settled, bool], None]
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
    the contest has ended; a state the plan let go stepped last is laid out for the one taken (`lay`). A
    challenger it holds uncompiled (`deferred`: a place a search on attached GPUs compiled none of,
    `repricing.Deferral`) waits on the run's plan's updates alone (`ALONE`): it compiles where their median
    is past its floor, then contests as any challenger does, else the plan is taken (rows 21183, 21331)."""

    def __init__(self, contestants: tuple[Contestant, ...], settle: Settle, lay: Lay,
                 deferred: Deferred | None = None, *, apart: bool = True) -> None:
        self.contestants: tuple[Contestant, ...] = contestants
        self.settle, self.lay, self.deferred = settle, lay, deferred
        self.apart = apart
        """Whether an update a sampled call ran is of another dispatch than the run's others, which it counts
        for neither plan (`inspected`, `sampled_apart`): not where the run samples every update, each plan
        timed over its sampled dispatch then, the one it runs."""
        self.fresh = len(contestants) > 1
        """Whether no call has run its challenger yet (`unproven`): a flag, holding nothing of the plan a
        settling lets go."""
        self.order = ORDER if deferred is None else ALONE
        """Which plan each update it begins runs (`ORDER`; `ALONE` while its challenger is deferred)."""
        self.deciding = False
        """Whether its plan's updates alone have all run, its challenger compiled or let go at its next
        call at a boundary (`decided`)."""
        self.taken: tuple[int, Contestant] | None = None
        """Which of the two it took (0 the run's plan, 1 its challenger) and that plan, once it has."""
        self.at = 0
        self.seconds: tuple[list[float], list[float]] = ([], [])
        self.update = 0.0
        """The seconds the update it began has run so far."""
        self.begun = self.whole = self.inspected = False
        """Whether an update it began at a boundary is under way (`ORDER[at]`'s), whether every call of it so
        far was its own, only such an update timed, and whether a call of it ran sampled (`Inspection`):
        such an update counts for neither plan, the same plan's turn next, so each plan is timed over
        updates of one dispatch however the run's inspection falls (row 21310: inspecting every second
        update timed the challenger's updates sampled, the plan's not)."""
        self.joining: int | None = None
        """The plan its calls run inside an update another step opened (`met`), the one of that update's
        window, till the update ends."""
        self.opened_at = 0
        """The run's step at which the update it began last opened (`FitRun.current`)."""
        self.closed_by: jax.Array | None = None
        """What another step's call that ended the update it began states of it (`FitRun.ended_by`,
        `kept_of`), which it moves on by as it next meets the run's state (`met`, `dropped`)."""
        self.within: tuple[int, int] | None = None
        """Which update it began or joined (`Open.at`: the updates its state had committed then and the step
        its window began at), which a state another step laid out last stands in still or not, whatever its
        window's size (row 21329: at two batches an update, a step of another layout that ended its update
        and opened the next at the same size was read as inside its own, which never moved on; row 21449: a
        window a rejection dropped, and the next one opened at the same count, read as one)."""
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
        else the one whose update is next (`next`)."""
        if self.taken is not None:
            return self.taken[0]
        return self.next if self.joining is None else self.joining

    @property
    def next(self) -> int:
        """Which plan the next update it begins runs: its order's turn, else, its order run and its deferred
        challenger not yet decided at a boundary (`deciding`), its plan, which joins any update another step
        opened meanwhile, the challenger compiled at a boundary alone."""
        return 0 if self.deciding else self.order[self.at]

    @property
    def unproven(self) -> bool:
        """Whether its next call in the run runs its challenger first (`fresh`), whose first run the fit
        awaits as a newly compiled step's (`dew.training.contest.unproven`)."""
        return self.taken is None and self.fresh and self.turn == 1 and not branched()

    @property
    def due(self) -> bool:
        """Whether it stands where its deferred challenger is decided (`decided`): its plan's updates alone
        run, at a boundary, in the run rather than a branch of it. The fit decides it there, at its compile
        boundary before the call (`dew.training.trainer.Trainer._compiled_for`), a challenger's compile
        timed and recorded as a compile, none of the step's (row 21452)."""
        return (self.taken is None and self.deciding and self.joining is None and not self.begun
                and not branched())

    @property
    def plan(self) -> Contestant:
        """The run's plan: the one it took, else the one it contests."""
        return self.contestants[0] if self.taken is None else self.taken[1]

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
        each of its plans launches (`launching`), made once (`Contestant.launched`; row 21279: the run's
        steps made the plan's again, each role's callbacks twice)."""
        self.entry = (weakref.ref(run), signature)
        for which, contestant in enumerate(self.contestants):
            self.launching(which, contestant)

    def launching(self, which: int, contestant: Contestant) -> None:
        """What `contestant`, the plan `which` names, launches, the run's under a key and a digest of its own
        (`FitRun.signatures`), by which a profile window that ran it names it (`ran`) and the run's end
        records it (`StepLaunched`): each plan's its own, whichever the contest takes (row 21309: settling
        put the taken plan's in the other's place, and a window that ran the plan let go read the taken
        one's launches)."""
        from dew.training._fit import signature_digest

        if (owner := self.owner()) is not None:
            run, signature = owner
            run.launched[(signature, which)] = contestant.launched
            run.signatures[(signature, which)] = signature_digest((signature, which))

    def ran_by(self, which: int) -> None:
        """The plan `which` names the one the run's latest step ran (`FitRun.signature`, `launching`)."""
        if (owner := self.owner()) is not None:
            run, signature = owner
            run.signature = run.signatures.get((signature, which))

    def met(self, size: int, opened: Open) -> bool:
        """Whether it runs a state another step laid out last (`dew.training._fit.FitRun.keyed`), its window
        of `size` microbatches, inside the update `opened` names where it is open: at a boundary, the
        update whose turn is next begun at its call; inside the update it began or joined (`within`), which
        that step shared, untimed; inside one another step opened, at the plan of that update's window
        (`joining`), till it ends, none of its own. An update it began that another step ended moves it on,
        untimed. False where neither plan's window is the open update's, nor one it took: a step at that
        update's split runs the state."""
        within = bool(opened) and opened.at == self.within
        if not within:
            self.within = None
        if self.taken is None and self.begun and not within:
            self.begun, closed_by, self.closed_by = False, self.closed_by, None
            self._ended(timed=False, active=True, dropped=dropped(closed_by))
        if self.taken is not None:
            return not opened or size == self.taken[1].window
        if self.joining is not None and not within:  # The update it joined ended at another step's call.
            self.joining = None
            self._entered(sum(each.code for each in self.contestants))
        if not opened or self.begun or self.joining is not None:
            self.whole = self.whole and not opened
            return True
        windows, turn = [each.window for each in self.contestants], self.next
        self.joining = turn if windows[turn] == size else (windows.index(size) if size in windows else None)
        self.within = opened.at
        self._entered(sum(each.code for each in self.contestants))
        return self.joining is not None

    def __call__(self, state: TrainState, batch: Batch, /, sampled: bool = False) -> tuple:
        if branched():  # Naming nothing the run's: a branch's update is none of its provenance.
            return self.plan.step(state, batch, sampled)
        if self.taken is not None:
            which, taken = self.taken
            self.ran_by(which)
            stepped = taken.step(state, batch, sampled)
            self.ran = (which, stepped[0].window_size)
            return stepped
        assert not self.due, "a contest's deferred challenger is decided before its call (`decided`)"
        joined, running = self.joining is not None, self.turn
        if not joined and not self.begun:
            self.begun, self.whole, self.update, self.inspected = True, True, 0.0, False
            if (owner := self.owner()) is not None:
                self.opened_at = owner[0].current
        self.inspected = self.inspected or (sampled and not joined)
        self.ran_by(running)
        began = time.perf_counter()
        stepped = jax.block_until_ready(self.contestants[running].step(state, batch, sampled))
        self.fresh = self.fresh and running != 1
        self.update += 0.0 if joined else time.perf_counter() - began
        self.ran = (running, stepped[0].window_size)
        # The update this call ends, none open past it: the contest moves on, or settles, at its boundary,
        # the state it hands on laid out for the plan taken where the one let go ran it.
        opened = update_open(stepped[0], "a contest's update boundary")
        self.within = opened.at if opened else None
        if (owner := self.owner()) is not None and opened and not joined:
            # Its update, open, which another step's call may end (`FitRun.ended_by`).
            owner[0].awaiting = self
        elif owner is not None and owner[0].awaiting is self:
            owner[0].awaiting = None
        if not opened:
            if joined:
                self.joining = None
                self._entered(sum(each.code for each in self.contestants))
            else:
                self.begun = False
                self._ended(timed=self.whole, active=True, dropped=dropped(kept_of(stepped[-1])))
            if self.taken is not None and self.taken[0] != running:
                stepped = (self.laid_for_taken(stepped[0]), *stepped[1:])
        return stepped

    def _ended(self, *, timed: bool, active: bool, dropped: bool = False) -> None:
        """At the end of the update it began: that update timed for its plan where `timed` (every call its
        own) and past its first warm, the contest on to the next, and once every update has run, the faster
        taken where each plan ran `TIMED` timed, else the run's plan; `active` where the state the run holds
        is its own step's. An update of another dispatch (`inspected`), or one whose window was `dropped`
        uncommitted, counts for neither plan, the same plan's turn next (row 21509: a window a rejected
        closing attempt dropped was timed as its plan's update)."""
        if dropped or (self.inspected and self.apart):  # None of the order's.
            self.inspected, self.update = False, 0.0
            return
        self.inspected = False
        turn = self.order[self.at]
        if timed and turn in self.order[:self.at]:  # Past its plan's warming update.
            self.seconds[turn].append(self.update)
        self.at, self.update = self.at + 1, 0.0
        if self.at < len(self.order):
            self._entered(sum(each.code for each in self.contestants))
        elif self.deferred is not None:
            self.deciding = True
        elif any(len(each) < TIMED for each in self.seconds):
            self.take(0, Settled("plan", by="shared updates"), active=active)
        else:
            ours, theirs = (max(from_every_process(statistics.median(each))) for each in self.seconds)
            which = int(theirs < ours)
            self.take(which, Settled(("plan", "challenger")[which], seconds=(ours, theirs)), active=active)

    def decided(self, state: TrainState, batch: Batch) -> Attempted | None:
        """Its deferred challenger (`Deferred`), where it is `due`, over `state` and `batch`: compiled where
        its plan's median, the pool's most, is past the challenger's floor, every update of it was timed
        whole and the run's steps left hold a whole contest (`Deferred.room`), and contested from here
        (`ORDER`, the plan timed again beside it) where its compile admits it; else let go, the plan taken
        (row 21183: a start on attached GPUs compiled the finer split first however fast its remat
        updated). What its compile made (`Attempted`), a refused search's none; None where it compiled
        nothing."""
        # The search's own refusal, read where a deferred challenger compiles: a configuration that holds
        # none imports no planner (`tests/test_imports.py`).
        from dew.training.planning import PlanRefused

        deferred, self.deferred, self.deciding = self.deferred, None, False
        assert deferred is not None, "a contest decides a challenger it holds deferred"
        if len(self.seconds[0]) < TIMED:
            self.take(0, Settled("plan", by="shared updates"), active=True)
            return None
        median = max(from_every_process(statistics.median(self.seconds[0])))
        floored = (median, deferred.floor)
        by: By = "its floor" if median <= deferred.floor else "its remaining updates"
        attempted = None
        # Compiled only where the run's steps left hold the contest it would run (row 21183).
        if median > deferred.floor and deferred.room():
            by = "its challenger's compile"
            try:
                attempted = deferred.compile(state, batch)
            except PlanRefused:  # Every process's search refused it alike: the plan the run holds stands.
                attempted = Attempted(None, None)
        if attempted is None or attempted.challenger is None:
            self.take(0, Settled("plan", by=by, floored=floored), active=True)
            return attempted
        self.contestants, self.order = (self.contestants[0], attempted.challenger), ORDER
        self.fresh = True
        self.launching(1, attempted.challenger)
        self.at, self.seconds = 0, ([], [])
        self._entered(sum(each.code for each in self.contestants))
        return attempted

    def take(self, which: int, settled: Settled, *, active: bool) -> None:
        """Take `contestants[which]` from here on: held at the run's steps entry at its own count and code,
        `settle` handed it, the one it lets go (none where its challenger was never compiled, `Deferred`),
        how it `settled` and whether it is `active`, the state the run holds its step's."""
        taken = self.contestants[which]
        gone = self.contestants[1 - which] if len(self.contestants) > 1 else None
        self.taken, self.contestants, self.joining, self.deferred = (which, taken), (taken,), None, None
        self.fresh = False
        self._entered(taken.code)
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


def window(remaining: int | None, updates: int = len(ORDER)) -> bool:
    """Whether a run of `remaining` updates (None where its steps are not stated: a run its tokens or its
    data end) holds `updates`, by default a whole contest's (`ORDER`)."""
    return remaining is None or remaining >= updates


def admitted[L, E](trainer: Trainer[L, E], run: FitRun | None) -> Contests:
    """Which contests of its plans a compile in `run` admits (`Contests`): none outside a fit, nor in a
    branch of it (`branching`: a cooldown's, whose run shares the fit's steps and whose updates it discards;
    row 21444: a cooldown's new layout held a contest its branch alone ran), nor in a run that resumed a
    checkpoint (whose plan it replays, `FitRun.checkpointed`) or that draws its pass count a microbatch
    (whose drawing step is its own); a challenger's where the updates its stated steps hold that a contest
    times (`timed_updates`) hold a whole contest (`window`), a deferred one's where they hold its plan's
    updates alone too (`ALONE`). A search reads it before it compiles a challenger (`FitSearch.timed`,
    `repricing.outpaced`), and the contest holds no other (row 21183: a search deferred a finer split a run
    could never contest, which it let go)."""
    if run is None or branched() or run.checkpointed or trainer.phase_passes.sampled is not None:
        return Contests()
    timed = timed_updates(trainer, run)
    return Contests(challenged=window(timed), deferred=window(timed, len(ALONE) + len(ORDER)))


def sampled_apart[L, E](trainer: Trainer[L, E]) -> bool:
    """Whether an update the run's inspection samples (`Inspection.samples`) runs another dispatch than its
    others, which a contest times for neither plan (`Contest.apart`): where it samples some updates and
    not every one; not where it samples every one, each update then of one dispatch, the sampled one (row
    21447: under `Inspection(every=1)` no update was timed, and every step waited on the device till the
    run's end)."""
    return trainer.inspection is None or trainer.inspection.every != 1


def timed_updates[L, E](trainer: Trainer[L, E], run: FitRun) -> int | None:
    """The updates of the steps `run` states it has left that a contest times (`Contest._ended`): each,
    but each any step of which the run's inspection samples apart (`sampled_apart`, `Inspection.samples`):
    a contest counts an update sampled where any call of it is, whichever window of the inspection's its
    steps fall in (an update begun past a short window straddles two); None where the run states no
    steps."""
    # A run's steps are its batches, `accumulation` of them an update, from the next step on.
    if run.steps is None:
        return None
    accumulation = trainer.accumulation
    remaining = (run.steps - run.current) // accumulation
    inspection = trainer.inspection
    if inspection is None or not sampled_apart(trainer):
        return remaining
    every = inspection.every

    def sampled(low: int, high: int) -> int:  # The inspection's sampled windows among [low, high].
        return high // every - (low - 1) // every

    # The update `u` places on from here spans the inspection's window `first + u`, and, past a short
    # window, the next one too: each a sample apart where either is sampled (`every` > 1: never both).
    first = -(-(run.current + 1) // accumulation)
    missed = sampled(first, first + remaining - 1)
    if run.current % accumulation:
        missed += sampled(first + 1, first + remaining)
    return remaining - missed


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
    from dew.distributed.batches import batch_signature

    planned = compiled.planned
    if planned is None or (planned.challenger is None and planned.deferral is None):
        return trainer._took(compiled)
    challenger, deferral = planned.challenger, planned.deferral
    alone = dataclasses.replace(planned, challenger=None, deferral=None)
    plain = dataclasses.replace(compiled, planned=alone)
    stepping, mesh, compiler = trainer._stepping(), trainer.device_mesh, trainer._compiler
    accumulation = stepping.settings.accumulation

    def let_go(gone: Planned, kept: Planned) -> None:
        held = {id(exe) for _, exe in kept.inventory()}
        compiler._executables.let_go(exe for _, exe in gone.inventory() if id(exe) not in held)

    contests, apart = admitted(trainer, run), sampled_apart(trainer)
    if run is None or not (contests.challenged if challenger is not None else contests.deferred):
        if challenger is not None:
            let_go(challenger, planned)
        return trainer._took(plain)
    # Its plan's key and policy as its step was compiled, in its batch's phase: a save settling it may fall
    # in another phase, whose program keys another plan (`StepCompiler.keep_plan`); and the key its batches'
    # placement reads by (`placing`), in that phase too.
    held, key = compiler.plan_of(batch), compiler.plan_key(batch)
    policy = () if held is None or held.policy is None else held.policy
    signature = batch_signature(batch)
    placed, reads = trainer.phase_passes.key(signature), run.reads

    def settle(taken: Contestant, gone: Contestant | None, settled: Settled, active: bool) -> None:
        # The plan taken places its batches as it reads them from here, whether its settling compiled
        # anything or not (row 21560: a deferred challenger's batches placed whole, a plan taken uncompiled
        # left them so, its prefetch copying every leaf it never read). Its run's masks held alone, not the
        # run, which holds the contest this settles.
        reads[placed] = _batch_reads(taken.planned, signature)
        if gone is not None:
            let_go(gone.planned, taken.planned)
        if active:
            trainer._took(dataclasses.replace(taken.compiled, plan={
                **record(taken.compiled.plan, "the step's plan"), "contest": settled.record()}))
        compiler.keep_plan(key, dict(taken.planned.rung), taken.planned.split, policy)

    def entered(each: Compiled, step: CompiledStep, plan: Planned) -> Contestant:
        code = max(from_every_process(code_bytes(*(exe for _, exe in plan.inventory()))))
        return Contestant(each, step, code, plan.split * accumulation, launched_step(plan, plan.executable))

    def compiled_deferral(state: TrainState, ran: Batch) -> Attempted:
        """The place its search held uncompiled (`deferral`), compiled now over the run's state at an
        update's end (`challenged`), and the contestant it admits, none where it finds no plan to contest
        beside the run's: one that hands the state on otherwise, or the run's own plan, which a search past
        a miss there may reach."""
        assert deferral is not None, "a deferred challenger is the deferral's"
        found, remat = challenged(trainer, run, state, ran, deferral)
        if (found.planned is None or found.step is None
                or (found.planned.split, found.planned.at) == (planned.split, planned.at)
                or not alike(planned, found.planned, relaid=trainer.diloco is None)):
            if found.planned is not None:
                let_go(found.planned, planned)
            return Attempted(found, None, remat)
        return Attempted(found, entered(found, found.step, found.planned), remat)

    assert plain.step is not None, "a fit's plan is compiled to a step"
    ours = entered(trainer._took(plain), plain.step, planned)
    if challenger is None:
        assert deferral is not None, "a plan contested holds a challenger or a place it deferred"
        deferred = Deferred(deferral.floor, compiled_deferral, lambda: admitted(trainer, run).challenged)
        return dataclasses.replace(plain, step=Contest((ours,), settle, laid_out, deferred, apart=apart))
    runner = compiler.runner(stepping, challenger, mesh)
    theirs = dataclasses.replace(
        plain, split=challenger.split, executable=challenger.executable, planned=challenger, step=runner,
        plan={**record(plain.plan, "the step's plan"), **challenger.record(),
              "kernels": challenger.candidate.kernels.record()},
        memory=memory_record(challenger.executable, local_devices(mesh), challenger.candidate.held,
                             fits=True),
        counted=CountedFlops(counting(challenger.executable), challenger.split),
        validation=stepping.validation(challenger.candidate.prepared))
    return dataclasses.replace(plain, step=Contest((ours, entered(theirs, runner, challenger)), settle,
                                                   laid_out, apart=apart))


def challenger_compiled[L, E](trainer: Trainer[L, E], run: FitRun, key: Hashable, state: TrainState,
                              batch: Batch) -> StepCompiled | None:
    """The record of the compile of the deferred challenger the contest `run`'s steps hold at `key` decides
    (`Contest.decided`) where it is `due`, over the `state` and `batch` the fit's next call steps: decided
    at the fit's compile boundary before that call (`Trainer._compiled_for`), counted among the run's
    compiles (`FitRun.challenged`), its seconds the interval's compiling, none of the step's, whatever its
    search found: a plan the contest admits, one it lets go, or a refusal of every place, whose record
    states no fit nor plan. Its record names the challenger's signature (`Contest.launching`'s). None where
    no contest there is due or it compiled nothing (row 21452: compiled inside the step's region, its
    seconds read as the step's and no compile recorded)."""
    from dew.training._fit import signature_digest

    contest = run.compiled[key][0]
    if not isinstance(contest, Contest) or not contest.due:
        return None
    began = time.perf_counter()
    with region("compile"):
        attempted = contest.decided(state, batch)
    if attempted is None:
        return None
    run.challenged += 1
    found = attempted.compiled
    if found is None:  # A search refusing every place: no fit, plan or links to state.
        return StepCompiled(time.perf_counter() - began, attempted.remat, {},
                            signature=signature_digest((key, 1)))
    return StepCompiled(time.perf_counter() - began, attempted.remat, AxisLink.of(found.links), found.memory,
                        found.plan, signature_digest((key, 1)))


def unproven(run: FitRun) -> Compiled | None:
    """The compile of the contest's challenger the run's next call, of the step it keyed last
    (`FitRun.keyed_last`), runs first (`Contest.unproven`), compiled beside the plan or decided at its
    boundary: its first run awaited as a newly compiled step's (`dew.training.trainer.first_run`), not the
    plan's update before it (row 21452's review), and its own fit reported there, not the plan's (row
    21508); None where the call runs no such challenger."""
    held = run.compiled[run.keyed_last][0]
    return held.contestants[1].compiled if isinstance(held, Contest) and held.unproven else None


def kept_of(committed: Committed | None) -> jax.Array | None:
    """Whether a step's call that ends an update kept it: its own verdict where the step owns its clocks
    (`Committed.kept`, a custom step's admission), else the commits it states (`Committed.count`), a closing
    attempt that commits none dropping its window; None where it states none (row 21597's review: a custom
    step's call before its update's last commits none, and its window read as dropped)."""
    if committed is None:
        return None
    return committed.count if committed.kept is None else committed.kept


def dropped(kept: jax.Array | None) -> bool:
    """Whether the update a step's call ended was dropped, by what it states of it (`kept_of`, a value every
    device holds alike): a rejected closing attempt's window. A step stating none kept its own."""
    return kept is not None and not local_count(kept)


def placing[L, E](trainer: Trainer[L, E], run: FitRun, signature: Signature) -> None:
    """Which leaves of the run's batches of `signature` the prefetcher places for the step it keyed last
    (`FitRun.reads`, `placing`), published as that step compiles or its contest decides a challenger: the
    step's own (`step_reads`); a contest's every plan's (`_batch_reads`); none narrowed, every batch placed
    whole, while a contest holds a challenger deferred, whose reads are unknown till it compiles, so a batch
    the prefetcher queued before the decision holds every leaf whichever plan reads it (row 21452's review:
    a challenger's batch was placed as another step read it)."""
    from dew.training.distributed import step_reads

    held, key = run.compiled[run.keyed_last][0], trainer.phase_passes.key(signature)
    if isinstance(held, Contest) and held.deferred is not None:
        run.reads.pop(key, None)
    elif isinstance(held, Contest):
        read = [_batch_reads(each.planned, signature) for each in held.contestants]
        run.reads[key] = tuple(map(any, zip(*read, strict=True)))
    else:
        assert trainer.executable is not None, "a step's reads are its executable's"
        prepare = None if trainer._compiled is None else trainer._compiled.prepare_executable
        run.reads[key] = step_reads(trainer.executable, signature, prepare=prepare)


def _batch_reads(planned: Planned, signature: Signature) -> tuple[bool, ...]:
    """Which leaves of a batch of `signature` a plan's dispatches read (`step_reads`): its step's, its
    sampled step's and its prepare's (row 21452: a challenger compiled apart published none, and the batch
    its dispatch read was placed as another layout's step read it)."""
    from dew.training.distributed import step_reads

    prepare = None if planned.prepare is None else planned.prepare.executable
    steps = [planned.executable, *([] if planned.sampled is None else [planned.sampled.executable])]
    read = [step_reads(each, signature, prepare=prepare) for each in steps]
    return tuple(map(any, zip(*read, strict=True)))


def challenged[L, E](trainer: Trainer[L, E], run: FitRun, state: TrainState, batch: Batch,
                     deferral: Deferral) -> tuple[Compiled, JSON]:
    """The step over `batch` compiled at `deferral`'s split and place over `state`, the run's at an update's
    end, as a resumed run compiles its checkpoint's plan, which a search replays where it fits and prices
    nothing else (`StepCompiler.resolved`, `FitSearch.searched`): its layout's plans kept as they stood
    (`StepCompiler.plan_kept`), the plan this compile takes the run's only once a contest takes it (row
    21183). Within the run's compile, as a step the run meets anew compiles (`Trainer._compiled_step`)."""
    from dew.training.compiler import host_admitted
    from dew.training.restoring import with_state_objective

    compiler = trainer._compiler
    with (run.held(), host_admitted(), compiler.plan_kept(batch, kept=True),
          with_state_objective(trainer, state), trainer.phase_passes.scoped(trainer, compiler)):
        compiler.keep_plan(compiler.plan_key(batch), dict(deferral.rung), deferral.split, None)
        return compiler.compile(trainer._stepping(), state, batch), recompute_record(trainer.objective)
