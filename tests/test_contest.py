"""Two plans of a step contested on the run's own updates (`dew.training.contest`, row 21134): each update
a real update by one plan's step, handed on only at an update's boundary, the faster at its median taken
and held as the signature's one step, a save settling the contest first and stating the plan taken."""

import dataclasses
import functools
import gc
import json
import threading
import weakref
from collections.abc import Callable
from types import SimpleNamespace
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
import phase_device_worker
import pytest
from affine_run import FEATURES, Counting, Regression, Replaying, dataset
from recording import RecordingTracker
from test_step_phases import _Holds

from dew.checkpoints import Checkpoints
from dew.data import Memory, Phase as DataPhase, Steps, phases
from dew.data.compile import compile
from dew.data.dataset import Loader
from dew.data.pipeline import DeviceStep
from dew.distributed.batches import batch_signature, shard_batch
from dew.state import Open, TrainState, update_open
from dew.training import Layout, MeshSpec, Trainer, TrainerAdvanced, contest as contests
from dew.training._fit import FitRun, signature_digest
from dew.training.budget import Pause
from dew.training.compiler import CompiledStep, StepCompiler
from dew.training.contest import (
    ALONE,
    ORDER,
    TIMED,
    Attempted,
    Contest,
    Contestant,
    Deferred,
    Settle,
    Settled,
    contests_ended,
    settle_for_save,
    window,
)
from dew.training.inspection import Inspection
from dew.training.memory import CodeBounded
from dew.training.planning import FitSearch, PlanRefused
from dew.training.repricing import Contests, Deferral, Floor, Priced, Tried, alike, attempted
from dew.training.transaction import Committed


@pytest.fixture
def faked(monkeypatch) -> SimpleNamespace:
    """The contest's clock, which a fake step moves on by the seconds it states; its read of an update's
    boundary, the fake state's own; and the layouts it asks (`lay`), each a new window size."""
    held = SimpleNamespace(now=0.0, laid=[])
    monkeypatch.setattr(contests, "time", SimpleNamespace(perf_counter=lambda: held.now))
    monkeypatch.setattr(contests, "update_open",
                        lambda state, phase: Open(int(state.open), update=state.update))

    def lay(state, window):
        held.laid.append(window)
        return SimpleNamespace(**{**vars(state), "window_size": object()}), None

    held.lay = lay
    return held


class _Compiled:
    """A fake plan's compile as a contest reads it: its count and its plan, both its name, and its records of
    its fit and its plan, none."""

    def __init__(self, name: str):
        self.counted, self.planned = name, name
        self.memory, self.plan, self.links = None, None, {}


def _contestant(faked: SimpleNamespace, seconds: float, name: str, ran: list[str], code: int, window: int,
                calls: int = 1) -> Contestant:
    """A plan whose update takes `calls` calls of `seconds` each, all but the last leaving it open (an
    attempt rejected, its window empty), noting its `name` in `ran` at each, stating no commit (a custom
    step's own update, `contest.dropped`); what it launches its name."""

    def step(state, batch, sampled=False):
        del batch, sampled
        ran.append(name)
        faked.now += seconds
        within = (state.within + 1) % calls
        # An update named by the updates committed before it, one more where this call commits.
        update = state.update + (within == 0)
        stepped = SimpleNamespace(open=within > 0, within=within, window_size=object(), update=update)
        return stepped, None

    return Contestant(_Compiled(name), step, code, window, name)


def _noted(into: list) -> Settle:
    """A contest's settling noted in `into`: the plan taken, the one let go (none never compiled), how, and
    whether active."""
    return lambda taken, gone, settled, active: into.append(
        (taken.planned, None if gone is None else gone.planned, settled, active))


def _run(contest: Contest, calls: int, state=None) -> tuple[SimpleNamespace, list[str]]:
    """`calls` calls of `contest` from `state` (a fresh one), with the count it states before each, its
    deferred challenger decided before a call where it is due, as the fit decides it
    (`contest.challenger_compiled`)."""
    state = SimpleNamespace(open=False, within=0, window_size=object(), update=0) if state is None else state
    counted = []
    for _ in range(calls):
        if contest.due:
            contest.decided(state, None)
        counted.append(contest.counted)
        state, _ = contest(state, None)
    return state, counted


class _Run:
    """A fit's run as a contest reads it (`dew.training._fit.FitRun`): its steps, what each launches and runs
    beside its batch, each one's split, and the challengers' compiles it attempted; a fresh run of unstated
    steps, which admits a deferred challenger's contest (`contest.admitted`)."""

    def __init__(self):
        self.steps: int | None = None
        self.checkpointed = False
        self.compiled, self.launched, self.programs, self.splits = CodeBounded(), {}, set(), {}
        self.challenged, self.keyed_last, self.reads = 0, "signature", {}
        self.awaiting: Contest | None = None
        self.current = 0
        self.signatures: dict = {}
        self.signature: str | None = None


def _held(contest: Contest, code: int, run: _Run | None = None, signature: str = "signature") -> _Run:
    """`run` (a new one) whose steps hold `contest` for `signature`, charged `code`."""
    run = _Run() if run is None else run
    contest.held(run, signature)
    run.compiled.hold(signature, (contest, contest.counted), code)
    return run


def test_a_contest_runs_the_two_in_turn_and_holds_the_faster_as_its_signatures_one_step(faked):
    """The run's plan and its challenger update in turn (`ORDER`), each warmed once and then timed, the
    signature's entry holding the count of the plan whose update is next, which the run reads before each
    call; at the call that ends the last update, with no call past it, the challenger, faster at its
    median, is taken: held at the entry at its own count and code, its launches the run's, the plan let go,
    and run every update after. It ran the last update, so the state is left as it laid it out."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 100, 2), _contestant(faked, 1.0, "challenger", ran, 7, 4))
    contest = Contest(plans, _noted(settled), faked.lay)
    run = _held(contest, 107)
    state, counted = _run(contest, 1)
    assert run.compiled.values() == [(contest, "challenger")] and run.compiled.bytes == 107
    state, more = _run(contest, len(ORDER) - 1, state)
    assert ran == [("plan", "challenger")[each] for each in ORDER] == counted + more, ran
    assert settled == [("challenger", "plan", Settled("challenger", seconds=(2.0, 1.0)), True)], settled
    assert run.compiled.values() == [(contest, "challenger")] and run.compiled.bytes == 7
    # Each turn held its entry again, no compile made (row 21311).
    assert run.compiled.made == 1, run.compiled.made
    assert faked.laid == []
    _run(contest, 2, state)
    assert ran[len(ORDER):] == ["challenger"] * 2, ran


def test_an_update_of_several_calls_is_one_update_and_no_plan_takes_it_over_inside_it(faked):
    """An update the plan takes two calls over, its first attempt rejected and its window empty but the
    update open (`dew.state.update_open`), is one update: the contest moves on only at the call that
    ends it, and times it whole."""
    ran, settled = [], []
    plans = (_contestant(faked, 1.0, "plan", ran, 1, 2, calls=2),
             _contestant(faked, 1.5, "challenger", ran, 1, 4))
    contest = Contest(plans, _noted(settled), faked.lay)
    _run(contest, 2 * ORDER.count(0) + ORDER.count(1))
    assert ran == [name for each in ORDER for name in (["plan"] * 2 if each == 0 else ["challenger"])], ran
    assert settled == [("challenger", "plan", Settled("challenger", seconds=(2.0, 1.5)), True)], settled


@pytest.mark.parametrize(("updates", "laid"), [(4, [2]), (3, [])], ids=["challenger-last", "plan-last"])
def test_a_save_inside_a_contest_settles_on_the_runs_plan_and_states_that_plans_window(faked, updates, laid):
    """A save while the contest runs (`settle_for_save`, which every checkpoint's envelope asks first) takes
    the run's plan, the contest unsettled, so no save holds a state an unsettled contest goes on from; the
    state it saves laid out for the plan's window where the challenger stepped it last (four updates in),
    and as it is where the plan did (three); every update after is the plan's."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 1, 2), _contestant(faked, 1.0, "challenger", ran, 1, 4))
    contest = Contest(plans, _noted(settled), faked.lay)
    run = _held(contest, 2)
    state, _ = _run(contest, updates)
    saved = settle_for_save(run, state)
    assert faked.laid == laid and (saved is state) == (not laid), faked.laid
    assert settled == [("plan", "challenger", Settled("plan", by="a save"), True)], settled
    assert run.compiled.values() == [(contest, "plan")]
    _run(contest, 2, saved)
    assert ran == [("plan", "challenger")[each] for each in ORDER[:updates]] + ["plan"] * 2, ran


def test_a_save_before_a_challenger_ever_ran_lets_it_go_whole(faked):
    """A save after the plan's first update, its challenger never run (`settle_for_save`): the contest takes
    the plan and holds nothing of the challenger it lets go, whose compile is collected (row 21452's review:
    the challenger awaited its first run held it past the settling)."""
    ran, settled = [], []
    challenger = _contestant(faked, 1.0, "challenger", ran, 1, 4)
    gone = weakref.ref(challenger.compiled)
    contest = Contest((_contestant(faked, 2.0, "plan", ran, 1, 2), challenger), _noted(settled), faked.lay)
    del challenger
    run = _held(contest, 2)
    state, _ = _run(contest, 1)
    settle_for_save(run, state)
    gc.collect()
    assert ran == ["plan"] and settled[0][2] == Settled("plan", by="a save") and gone() is None, settled


def test_a_contest_its_runs_steps_let_go_is_neither_held_again_nor_settled(faked):
    """A contest whose entry the run's steps let go past their budget (a later signature's step held) is
    not held again as it moves on, nor settled by a save, which settles only what the steps hold."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 100, 2), _contestant(faked, 1.0, "challenger", ran, 7, 4))
    contest = Contest(plans, _noted(settled), faked.lay)
    run = _held(contest, 107)
    run.compiled.budget = 150
    run.compiled.hold("later", ("its step", None), 100)
    state, _ = _run(contest, 1)
    assert list(run.compiled) == ["later"] and run.compiled.bytes == 100
    settle_for_save(run, state)
    assert contest.taken is None and settled == []


def test_a_save_past_another_signatures_step_settles_a_contest_keeping_nothing_of_its_loser(faked):
    """A bucketing fit: signature A's challenger steps A's last update, signature B's plan steps the next
    at its own window, and a save settles both on their plans. The state is B's, left as it is: B's plan
    is the trainer's to publish, A's settled for A alone; and the contest of A, still held for A, keeps
    nothing of the challenger it let go."""
    ran, settled, run = [], [], _Run()

    def held(signature: str) -> tuple[Contest, weakref.ref]:
        plans = (_contestant(faked, 2.0, f"{signature} plan", ran, 1, 2),
                 _contestant(faked, 1.0, f"{signature} challenger", ran, 1, 4))
        contest = Contest(plans, _noted(settled), faked.lay)
        _held(contest, 2, run, signature)
        return contest, weakref.ref(plans[1].compiled)

    (a, gone), (b, _) = held("a"), held("b")
    state, _ = _run(a, 2)
    state, _ = _run(b, 1, state)
    saved = settle_for_save(run, state)
    gc.collect()
    assert ran == ["a plan", "a challenger", "b plan"], ran
    assert [(taken, active) for taken, _, _, active in settled] == [("a plan", False), ("b plan", True)]
    assert saved is state and faked.laid == [] and gone() is None
    assert [entry[0] for entry in run.compiled.values()] == [a, b]


def test_a_run_that_ends_inside_a_contest_lets_its_challenger_go_and_the_run_with_it(faked):
    """A run its tokens or its data end inside a contest, no save past it: its end (`contests_ended`,
    a cleanup of every fit) settles the contest on the run's plan, the trainer's already, and lets the
    challenger go; the contest holds its run weakly, so the run's steps owning it keep no cycle alive."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 1, 2), _contestant(faked, 1.0, "challenger", ran, 1, 4))
    gone = weakref.ref(plans[1].compiled)
    contest = Contest(plans, _noted(settled), faked.lay)
    del plans
    run = _held(contest, 2)
    _run(contest, 3)
    contests_ended(run)
    gc.collect()
    assert settled == [("plan", "challenger", Settled("plan", by="the run's end"), False)], settled
    assert gone() is None
    ended = weakref.ref(run)
    del run
    gc.collect()
    assert ended() is None and contest.owner() is None


def test_an_update_another_signatures_step_shares_moves_the_contest_on_untimed(faked):
    """A bucketing fit whose updates span two batches, each of its own layout's step: every update the
    contest begins at a boundary another signature's step ends, which the contest meets at its next call
    (`Contest.met`, as the run's steps ask it, `FitRun.keyed`): each moves the contest on, untimed, so
    neither plan ran a whole update and the run's plan is taken, nothing timed (row 21280)."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 1, 2, calls=2),
             _contestant(faked, 1.0, "challenger", ran, 1, 4, calls=2))
    contest = Contest(plans, _noted(settled), faked.lay)
    run = _held(contest, 2)
    for _ in ORDER:
        assert contest.met(0, Open())
        state, _ = _run(contest, 1)
        assert state.open
    assert contest.met(0, Open())
    assert ran == [("plan", "challenger")[each] for each in ORDER], ran
    assert settled == [("plan", "challenger", Settled("plan", by="shared updates"), True)], settled
    assert run.compiled.values() == [(contest, "plan")]


def test_a_contest_joins_an_update_another_step_opened_at_the_plan_of_its_window(faked):
    """Inside an update another signature's step opened at the challenger's window, the contest runs the
    challenger, holding its count, till that update ends, none of its own begun or timed; at the plan's
    turn after it, the plan's update is its own and timed. An update open at neither plan's window is not
    the contest's to run: the run's step at that update's split runs it (`FitRun.keyed`)."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 1, 2), _contestant(faked, 0.5, "challenger", ran, 1, 4,
                                                                        calls=2))
    contest = Contest(plans, _noted(settled), faked.lay)
    run = _held(contest, 2)
    assert not contest.met(3, Open(1, update=0)) and contest.joining is None
    assert contest.met(4, Open(1, update=0))
    assert run.compiled.values() == [(contest, "challenger")]
    opened = SimpleNamespace(open=True, within=1, window_size=object(), update=0)
    state, _ = _run(contest, 1, opened)
    assert not state.open and contest.at == 0 and contest.joining is None
    assert run.compiled.values() == [(contest, "plan")]
    _run(contest, 1, state)
    assert ran == ["challenger", "plan"] and contest.at == 1 and contest.seconds == ([], []), ran
    calls = sum(2 if each else 1 for each in ORDER[1:])
    _run(contest, calls)
    assert [len(each) for each in contest.seconds] == [TIMED, TIMED], contest.seconds
    assert settled == [("challenger", "plan", Settled("challenger", seconds=(2.0, 1.0)), True)], settled


def test_an_update_another_layout_ends_and_opens_again_at_its_window_moves_the_contest_on(faked):
    """At two batches an update, layouts A, B, B, A: the contest, A's step, begins an update; B's step ends
    it and B's next opens another at the same window; A, met inside that one, reads it as another step's by
    its name (`Open.update`, the updates committed before it), not by its window's size: its own update
    moves it on untimed, and it joins B's at the plan of its window, none of its own begun (row 21329: read
    by its size alone, B's update was A's own, timed as one whole, and A's turn never moved on)."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 1, 2, calls=2),
             _contestant(faked, 1.0, "challenger", ran, 1, 4, calls=2))
    contest = Contest(plans, _noted(settled), faked.lay)
    _held(contest, 2)
    state, _ = _run(contest, 1)
    assert state.open and contest.begun and contest.at == 0
    assert contest.met(2, Open(1, update=1))
    assert (contest.at, contest.begun, contest.joining, contest.seconds) == (1, False, 0, ([], []))
    state, _ = _run(contest, 1, SimpleNamespace(open=True, within=1, window_size=object(), update=1))
    assert not state.open and contest.at == 1 and ran == ["plan", "plan"], ran


@pytest.mark.parametrize("count", [0, 1])
def test_an_update_another_step_ends_moves_the_contest_on_only_where_it_committed(faked, count):
    """At two batches an update, layouts A, B, B, A: the contest, A's step, begins an update; B's step closes
    it, and B's next opens another at the same count of updates; A, met inside that one, reads it as another
    step's by the step its window began at (`Open.at`) and joins it at the plan of its window. Where B's
    closing call committed (`count` 1), A's own update moves the contest on untimed; where the loss scale
    rejected B's batch, the window dropped uncommitted (0), it counts for neither plan, the plan's turn next
    (`FitRun.ended_by`; row 21449: read by the count alone, B's update was A's own; row 21509's review: the
    dropped window moved the contest on as a shared update)."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 1, 2, calls=2),
             _contestant(faked, 1.0, "challenger", ran, 1, 4, calls=2))
    contest = Contest(plans, _noted(settled), faked.lay)
    run = _held(contest, 2)
    state, _ = _run(contest, 1)
    assert state.open and state.update == 0 and contest.begun and contest.at == 0 and run.awaiting is contest
    # B's call, the window's second, ends it: its commit outcome held for the contest, unread.
    run.keyed_last, run.current = "another", 1
    FitRun.ended_by(run, Committed.counted(jnp.asarray(count == 1), jnp.zeros(()), None, None), 2)
    assert run.awaiting is None and contest.met(2, Open(1, update=count, began=2))
    assert (contest.at, contest.begun, contest.joining, contest.seconds) == (count, False, 0, ([], []))


def test_a_rejected_closing_attempts_update_and_the_next_one_are_told_apart_at_one_count():
    """Two batches an update under a dynamic loss scale, the second batch out of float32's range: its
    closing attempt rejected, the update's window is dropped and commits nothing, and the next batch opens
    another at the same count of updates, which the read of the update a state stands in (`update_open`,
    `Open.at`) tells from the one dropped by the step each window began at (row 21449)."""
    trainer = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0), split=1, accumulation=2,
                      checkpoints=None, advanced=TrainerAdvanced(dynamic_scale=True))
    state, batch = trainer.place()[0], functools.partial(_scaled_batch, trainer, overflowing=1)
    step, opened = trainer.compile(state, batch(0)), []
    for position in range(3):
        state, *_ = step(state, batch(position))
        opened.append(update_open(state))
    first, dropped, then = opened
    assert first and not dropped and then and int(state.updates) == 0, opened
    assert first.update == then.update and first.at != then.at, opened


def test_a_sampled_contests_update_a_rejection_dropped_counts_for_neither_plan(monkeypatch):
    """Two batches an update under a dynamic loss scale, every update sampled (`Inspection(every=1)`), two
    plans contested over the run's step, the plan's second update's closing batch out of float32's range:
    that attempt rejected, its window dropped uncommitted, the update counts for neither plan, the plan's
    turn next, and the one after it, which commits, is the update the plan is timed over (row 21509: the
    dropped window was timed as the plan's update)."""
    clock = SimpleNamespace(now=0.0)
    monkeypatch.setattr(contests, "time", SimpleNamespace(perf_counter=lambda: clock.now))
    trainer = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0), split=1, accumulation=2,
                      checkpoints=None, advanced=TrainerAdvanced(dynamic_scale=True,
                                                                 inspection=Inspection(every=1)))
    state, batch = trainer.place()[0], functools.partial(_scaled_batch, trainer, overflowing=5)
    step = trainer.compile(state, batch(0))

    def timed(seconds: float) -> CompiledStep:
        def stepping(state: TrainState, batch, /, sampled: bool = False):
            clock.now += seconds
            return step(state, batch, sampled=sampled)

        return stepping

    plans = tuple(Contestant(_Compiled(name), timed(seconds), 1, 2, name)
                  for name, seconds in (("plan", 2.0), ("challenger", 1.0)))
    contest = Contest(plans, _noted([]), lambda state, window: (state, None), apart=False)
    _held(contest, 2)
    held = []
    for position in range(8):
        state, *_ = contest(state, batch(position), sampled=True)
        held.append((contest.at, [list(each) for each in contest.seconds]))
    # Four windows, the third dropped.
    assert int(state.updates) == 3, int(state.updates)
    assert held[5] == (2, [[], []]) and held[7] == (3, [[4.0], []]), held


@pytest.mark.mesh(devices=2)
def test_a_prepared_plan_takes_a_batch_as_one_of_one_part_where_its_prepare_alone_reads_a_field():
    """Two plans of one data step on the device, which reads the batch's `raw` rows as the model's
    features: one of two parts, its step taking each part as a companion program made it (`prepare`),
    which alone reads `raw`, JAX pruning it from the step's arguments, and one of one part. Each takes the
    batch with every field placed as a program of it reads it, alike, and hands the state on alike (row
    21507: a field its step was pruned of was read as no part of the prepared plan's, which was told
    apart)."""
    mesh = MeshSpec(fsdp=2)

    def planned(split: int):
        trainer = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0), split=split, mesh=mesh,
                          checkpoints=None, advanced=TrainerAdvanced(layout=Layout(min_shard=1)))
        trainer.device_mesh = mesh.build(jax.devices()[:2])
        trainer.phase_passes.read(((_Featured(),),))
        x = np.ones((8, FEATURES), np.float32)
        trainer.compile(trainer.place()[0], shard_batch(trainer.device_mesh, {"raw": x, "y": 2 * x[:, :2]}))
        return trainer._compiled.planned

    one, two = planned(1), planned(2)
    (_, _, batch, *_), _ = two.executable.input_shardings
    assert one.prepare is None and two.prepare is not None and batch["raw"] is None, batch
    assert alike(one, two) and alike(two, one)


class _Featured(DeviceStep):
    """A data step on the device reading the batch's `raw` rows as the model's features (`x`), a module's
    own so a plan's step stays keyable (`Stepping.step_key`)."""

    def __call__(self, batch):
        moved = dict(batch)
        moved["x"] = moved.pop("raw")
        return moved


def _scaled_batch(trainer: Trainer, position: int, overflowing: int) -> dict:
    """The run's batch at `position`, its rows out of float32's range at `overflowing`, where a dynamic loss
    scale rejects its attempt."""
    x = np.random.default_rng(position).normal(size=(8 * jax.device_count(), FEATURES)).astype(np.float32)
    x = x * np.float32(1e20) if position == overflowing else x
    return shard_batch(trainer.device_mesh, {"x": x, "y": 2 * x[:, :2]})


def test_a_deferred_challenger_compiles_only_where_the_plans_updates_read_slower_than_its_floor(faked):
    """A start on attached GPUs takes the remat at the coarser split and holds the finer split uncompiled,
    with its floor (`repricing.outpaced`, `Deferred`): the run's plan updates alone, warmed once and then
    timed, and at the boundary after them, where its median is no slower than that floor, it is taken and
    the finer split never compiled; where it is slower, the finer split compiles there, over the state at
    that boundary, and the two contest as any two plans do, the faster taken (row 21183: a two-GPU start
    compiled the finer split first, 98 s of its 540, however fast its remat updated)."""
    for floor, compiles, room in ((3.0, False, True), (1.5, True, True), (1.5, False, False)):
        ran, settled, compiled = [], [], []
        plan = _contestant(faked, 2.0, "plan", ran, 1, 2)
        challenger = _contestant(faked, 1.0, "challenger", ran, 1, 4)

        def compile_finer(state, batch, challenger=challenger, compiled=compiled):
            compiled.append(state.window_size)
            return Attempted(challenger.compiled, challenger)

        contest = Contest((plan,), _noted(settled), faked.lay,
                          Deferred(floor, compile_finer, lambda room=room: room))
        run = _held(contest, 1)
        _run(contest, len(ALONE))
        assert ran == ["plan"] * len(ALONE) and settled == [] and compiled == [], ran
        # Undecided, it meets an update another step opened at its plan's window: its plan joins it, and
        # it decides at the boundary that update's end makes, no compile inside it.
        assert contest.met(2, Open(1, update=len(ALONE)))
        joined = SimpleNamespace(open=True, within=0, window_size=object(), update=len(ALONE))
        state, _ = _run(contest, 1, joined)
        assert compiled == [] and ran[-1] == "plan" and settled == [], ran
        boundary = state.window_size
        _run(contest, 1 if not compiles else 1 + len(ORDER), state)
        del ran[len(ALONE)]
        if not compiles:
            # No slower than its floor, or the run's steps left too few for the contest it would run.
            by = "its floor" if room else "its remaining updates"
            assert compiled == [] and ran[len(ALONE):] == ["plan"], ran
            assert settled == [("plan", None, Settled("plan", by=by, floored=(2.0, floor)), True)], settled
        else:
            assert compiled == [boundary], compiled
            assert ran[len(ALONE):] == [("plan", "challenger")[each] for each in ORDER] + ["challenger"], ran
            assert settled == [("challenger", "plan", Settled("challenger", seconds=(2.0, 1.0)), True)]
        assert run.compiled.values() == [(contest, settled[0][0])]


def test_a_fits_compile_boundary_decides_a_due_challenger_as_one_of_its_compiles(faked):
    """A fit's compile boundary (`Trainer._compiled_for`) over the step its run holds for a batch, a contest
    whose plan's updates alone have run and whose challenger it decides there (`Contest.due`): its compile,
    which finds a plan the contest lets go, is one of the run's compiles (`FitRun.compiles`), its seconds the
    interval's compiling, its record a `StepCompiled` under the challenger's signature (row 21452: compiled
    inside the step's call, its seconds read as the step's, no compile recorded nor counted); the boundary
    after it decides and compiles nothing, no entry made of the run's steps, nor any challenger's first run
    awaited."""
    from dew.telemetry.records import StepCompiled
    from dew.training.interval import Interval
    from dew.training.startup import Startup

    ran, settled, tracker = [], [], RecordingTracker()
    trainer = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0), tracker=tracker, checkpoints=None)
    state = trainer.place()[0]
    x = np.zeros((8 * jax.device_count(), FEATURES), np.float32)
    batch = shard_batch(trainer.device_mesh, {"x": x, "y": x[:, :2]})
    run, interval = FitRun(0.0, Startup()), Interval(0.0, None)
    key = trainer.phase_passes.key(batch_signature(batch))

    def compile_finer(state, batch):
        faked.now += 5.0
        return Attempted(_Compiled("finer"), None)

    contest = Contest((_contestant(faked, 2.0, "plan", ran, 1, 2),), _noted(settled), faked.lay,
                      Deferred(1.5, compile_finer, lambda: True))
    contest.held(run, key)
    run.compiled.hold(key, (contest, contest.counted), 1)
    _run(contest, len(ALONE))
    compiles, made = run.compiles, run.compiled.made
    for _ in range(2):
        trainer._compiled_for(run.compiled, state, batch, run, interval)
    reported = [value for _, value in tracker.artifacts if isinstance(value, StepCompiled)]
    assert run.compiles == compiles + 1 and interval.compiling == 5.0, (run.compiles, interval.compiling)
    assert [(each.seconds, each.signature) for each in reported] == [(5.0, signature_digest((key, 1)))]
    assert settled[0][2].by == "its challenger's compile" and run.compiled.made == made, settled
    assert contests.unproven(run) is None


def test_a_challengers_first_run_is_awaited_at_its_own_first_call(faked):
    """A contest's challenger, compiled beside the plan or decided at its boundary: the fit awaits its first
    run as a newly compiled step's at the call that first runs it (`contest.unproven`), none of the plan's
    calls before it nor the challenger's after (row 21452's review: the check was spent on the plan's
    update first)."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 1, 2), _contestant(faked, 1.0, "challenger", ran, 1, 4))
    contest = Contest(plans, _noted(settled), faked.lay)
    run, awaited, state = _held(contest, 2), [], None
    for _ in ORDER:
        awaited.append(contests.unproven(run))
        state, _ = _run(contest, 1, state)
    # The challenger's own compile, whose fit its first run reports (row 21508: the plan's was).
    assert awaited == [None, plans[1].compiled, *[None] * (len(ORDER) - 2)], awaited


def test_a_deferred_contest_settling_on_its_plan_uncompiled_places_its_batches_as_its_plan_reads():
    """A fit's plan contested beside a challenger held deferred (`Deferral`): its batches are placed whole
    while it is undecided (`placing`), and once it settles on its plan with no compile, its plan's updates
    too few to time when it decides, they are placed as the plan's step reads them again (row 21560: placed
    whole for the rest of the run, its prefetch copying every leaf the step never read)."""
    from dew.training.distributed import step_reads

    trainer = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0), checkpoints=None)
    x = np.ones((8 * jax.device_count(), FEATURES), np.float32)
    batch = shard_batch(trainer.device_mesh, {"x": x, "y": 2 * x[:, :2]})
    state = trainer.place()[0]
    trainer.compile(state, batch)
    compiled = trainer._compiled
    assert compiled is not None and compiled.planned is not None
    deferring = dataclasses.replace(compiled.planned, deferral=Deferral(2, {}, 1.0))
    run = _Run()
    contest = contests.contested(trainer, dataclasses.replace(compiled, planned=deferring), run, batch).step
    assert isinstance(contest, Contest)
    _held(contest, 1, run)
    signature = batch_signature(batch)
    key = trainer.phase_passes.key(signature)
    assert trainer.executable is not None
    read = step_reads(trainer.executable, signature)
    # A mask its plan's step published before, which a deferral's unknown reads must not keep.
    run.reads[key] = tuple(not each for each in read)
    contests.placing(trainer, run, signature)
    assert key not in run.reads, run.reads
    assert contest.decided(state, batch) is None and contest.taken is not None
    assert run.reads[key] == read, run.reads


def test_a_deferred_challenger_its_search_refuses_leaves_the_run_on_its_plan(faked):
    """A deferred challenger whose compile at the boundary finds no fit, its search refusing it on every
    process alike (`PlanRefused`), is let go: the run's plan, admitted already, is taken and steps on, the
    refusal recorded as what settled the contest, none raised into the run."""
    ran, settled = [], []

    def refused(state, batch):
        # A search's refusal, its probes, which its message reads, beside the point here.
        raise PlanRefused.__new__(PlanRefused)

    contest = Contest((_contestant(faked, 2.0, "plan", ran, 1, 2),), _noted(settled), faked.lay,
                      Deferred(1.5, refused, lambda: True))
    _held(contest, 1)
    state, _ = _run(contest, len(ALONE))
    _run(contest, 2, state)
    assert ran == ["plan"] * (len(ALONE) + 2), ran
    missed = Settled("plan", by="its challenger's compile", floored=(2.0, 1.5))
    assert settled == [("plan", None, missed, True)], settled


def test_a_fit_admits_the_contests_its_steps_left_hold_and_none_outside_one():
    """What a compile's search reads of the contests its fit admits (`contest.admitted`, which
    `FitSearch.timed` and `repricing.outpaced` read before any challenger compiles): none outside a fit or
    in one resumed; a challenger's where its steps left hold a whole contest; a deferred one's where they
    hold its plan's updates alone first too, as a run of unstated steps does (row 21183: a search deferred a
    finer split a run could never contest, or contest in time, which it let go)."""
    trainer = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0))

    def run(steps: int | None, checkpointed: bool = False) -> SimpleNamespace:
        return SimpleNamespace(steps=steps, current=0, checkpointed=checkpointed)

    assert contests.admitted(trainer, None) == Contests()
    assert contests.admitted(trainer, run(None, checkpointed=True)) == Contests()
    assert contests.admitted(trainer, run(len(ORDER) - 1)) == Contests()
    assert contests.admitted(trainer, run(len(ORDER))) == Contests(challenged=True)
    both = Contests(challenged=True, deferred=True)
    assert contests.admitted(trainer, run(len(ALONE) + len(ORDER))) == both
    assert contests.admitted(trainer, run(None)) == both
    # In a branch of the fit (a cooldown's, whose updates the run discards), none (row 21444).
    with contests.branching():
        assert contests.admitted(trainer, run(None)) == Contests()

    def inspected(every: int, accumulation: int = 1) -> Trainer:
        return Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0), accumulation=accumulation,
                       advanced=TrainerAdvanced(inspection=Inspection(every=every)))

    # Every update sampled, each timed as the one dispatch it is; every second one, the others alone timed,
    # half the steps left (row 21447: no sampled update was timed, and a contest never ended).
    assert contests.admitted(inspected(1), run(len(ORDER))) == Contests(challenged=True)
    assert contests.admitted(inspected(2), run(2 * len(ORDER) - 2)) == Contests()
    assert contests.admitted(inspected(2), run(2 * len(ORDER) - 1)) == Contests(challenged=True)
    # Two batches an update: from the run's start, every second update sampled; from its second batch,
    # past a short window, every update straddles a sampled window of the inspection's, none timed.
    updates = 2 * 2 * len(ORDER)
    assert contests.admitted(inspected(2, 2), run(updates)) == Contests(challenged=True)
    past = SimpleNamespace(steps=1 + updates, current=1, checkpointed=False)
    assert contests.admitted(inspected(2, 2), past) == Contests()


def test_a_cooldowns_steps_run_the_runs_plan_and_leave_its_contest_as_it_was(faked):
    """A cooldown's branch, whose updates the run discards, steps through the run's steps
    (`contest.branching`): each runs the run's plan, untimed, the contest's turn, its timings and what it
    ran as they were, so the run's next update is its challenger's still and the vote is the run's own
    (row 21305: six discarded cooldown updates finished a contest's vote and switched the run's plan)."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 1, 2), _contestant(faked, 1.0, "challenger", ran, 1, 4))
    contest = Contest(plans, _noted(settled), faked.lay)
    run = _held(contest, 2)
    state, _ = _run(contest, 1)
    held = (contest.at, contest.ran, contest.seconds, run.compiled.values(), run.signature)
    with contests.branching():
        _run(contest, len(ORDER))
    assert ran == ["plan"] * (1 + len(ORDER)) and settled == [], ran
    assert (contest.at, contest.ran, contest.seconds, run.compiled.values(), run.signature) == held
    _run(contest, len(ORDER) - 1, state)
    assert ran[1 + len(ORDER):] == [("plan", "challenger")[each] for each in ORDER[1:]], ran
    assert settled == [("challenger", "plan", Settled("challenger", seconds=(2.0, 1.0)), True)], settled


def test_an_inspected_update_counts_for_neither_plan_and_each_is_timed_over_its_own_dispatch(faked):
    """A run inspecting every second update (`Inspection`), each sampled: an update a sampled call ran counts
    for neither plan, the same plan's turn next, so each plan runs a sampled update and then the update it
    is timed over, of one dispatch, and the contest's vote reads like updates (row 21310: the fixed order
    timed the challenger's updates sampled and the plan's not)."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 1, 2), _contestant(faked, 1.0, "challenger", ran, 1, 4))
    contest = Contest(plans, _noted(settled), faked.lay)
    _held(contest, 2)
    state = SimpleNamespace(open=False, within=0, window_size=object(), update=0)
    for update in range(2 * len(ORDER)):
        state, _ = contest(state, None, sampled=update % 2 == 0)
    assert ran == [("plan", "challenger")[each] for each in ORDER for _ in range(2)], ran
    assert settled == [("challenger", "plan", Settled("challenger", seconds=(2.0, 1.0)), True)], settled


def test_a_run_sampling_every_update_times_each_plan_over_its_sampled_updates(faked):
    """A run inspecting every update (`Inspection(every=1)`), each sampled: one dispatch, the sampled one, is
    every update's, so each plan is timed over it and the contest ends as any other (`Contest.apart`; row
    21447: every update was skipped as another dispatch's, and each step waited on the devices till the
    run's end)."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 1, 2), _contestant(faked, 1.0, "challenger", ran, 1, 4))
    contest = Contest(plans, _noted(settled), faked.lay, apart=False)
    _held(contest, 2)
    state = SimpleNamespace(open=False, within=0, window_size=object(), update=0)
    for _ in ORDER:
        state, _ = contest(state, None, sampled=True)
    assert ran == [("plan", "challenger")[each] for each in ORDER], ran
    assert settled == [("challenger", "plan", Settled("challenger", seconds=(2.0, 1.0)), True)], settled


def test_a_search_under_autopgle_holds_no_challenger_nor_deferral_beside_the_plan_it_guides():
    """Under JAX's AutoPGLE a search admits one plan, which it guides (`Planned.guided`): on devices that run
    steps it times none against another (`FitSearch.timed`), so its reprice (`repricing.attempted`), asked
    a place where the fit admits a deferred contest, holds none uncompiled beside the plan (`Deferral`) and
    reprices it by its estimate, as a compile-only search does; without AutoPGLE the same walk holds it
    uncompiled with its floor (row 21307: a contest could take a challenger the guide never guided; the
    review of its witness: one reading the property alone stayed green whatever the reprice did with it)."""
    trainer = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0))
    search = FitSearch(lambda *args, **kwargs: pytest.fail("the search lowers nothing here"),
                       lambda _: None, trainer.objective, trainer.device_mesh, xla_defaults=False,
                       narrow=True, ns_group=None, base=None, resumed=None,
                       contests=Contests(challenged=True, deferred=True))
    fit, place, asked = object(), object(), []
    priced = Priced(None, 2, 0.0, Floor(1.0, 1.0, 0.0))

    def order():
        yield place, 4

    def walked(timed: bool) -> Deferral | None:
        # The walk as a search on attached GPUs takes it, `timed` as the search reads it, each place dearer
        # than the fit by its estimate, so an untimed walk compiles none.
        walk = SimpleNamespace(timed=timed, contests=search.contests, folded={}, deferral=None,
                               rung_now=lambda: fit, at=asked.append, current=lambda: {"place": "asked"},
                               cheaper=lambda split, priced: False)
        assert attempted(walk, order(), [], priced) == (2 if timed else None)
        assert asked[-1] is fit
        return walk.deferral

    assert search.timed and walked(search.timed) == Deferral(4, {"place": "asked"}, 4.0)
    enabled = jax.config.jax_enable_pgle
    jax.config.update("jax_enable_pgle", val=True)
    try:
        assert not search.timed and walked(search.timed) is None
    finally:
        jax.config.update("jax_enable_pgle", val=enabled)


def test_a_contests_runs_steps_launch_each_plans_record_made_once_by_the_plan_that_ran(faked):
    """A contest held in a fit's steps (`FitRun.hold_step`) states what each plan launches as the record its
    contestant made (`Contestant.launched`), none made again for the same plan, whose role callbacks would
    log each read twice (row 21279), each under a digest of its own, and names each call's plan the run's
    latest (`FitRun.signature`), which a profile window that stops there records: the plan let go keeps its
    own, so a window that ran it reads its launches, not the plan taken's (row 21309)."""
    ran, settled = [], []
    plans = (_contestant(faked, 2.0, "plan", ran, 3, 2), _contestant(faked, 1.0, "challenger", ran, 4, 4))
    contest = Contest(plans, _noted(settled), faked.lay)
    run = _Run()
    FitRun.hold_step(run, "signature", (contest, contest.counted), object(), None, "program")
    plan, challenger = (run.signatures[("signature", which)] for which in (0, 1))
    assert run.launched == {("signature", 0): "plan", ("signature", 1): "challenger"}, run.launched
    assert plan != challenger and run.compiled.bytes == 7 and run.splits == {}
    named = []
    for _ in ORDER:
        _run(contest, 1)
        named.append(run.signature)
    assert named == [(plan, challenger)[each] for each in ORDER] and settled[0][0] == "challenger", named
    assert run.launched == {("signature", 0): "plan", ("signature", 1): "challenger"}, run.launched


@pytest.mark.mesh(devices=2)
def test_two_plans_are_contested_only_where_the_run_holds_it_and_they_hand_the_state_on_alike():
    """A run whose stated steps are fewer than a contest's holds none; one that states none may. Two plans
    hand the state on alike where each update of either takes it, its frozen trees and its batch placed
    alike and hands it back placed alike, whatever programs each runs between: a step committing its own
    update at one microbatch and a finer split's step beside a commit of its own (row 21450: told apart by
    their companions, never timed). A plan placing the state otherwise hands it on otherwise; and where the
    state's window is never laid out again (DiLoCo's), only plans of one split hand it on."""
    assert window(None) and window(len(ORDER)) and not window(len(ORDER) - 1)
    mesh = MeshSpec(fsdp=2)

    def planned(split: int, min_shard: int):
        trainer = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0), split=split, mesh=mesh,
                          checkpoints=None, advanced=TrainerAdvanced(layout=Layout(min_shard=min_shard)))
        trainer.device_mesh = mesh.build(jax.devices()[:2])
        x = np.ones((8, FEATURES), np.float32)
        trainer.compile(trainer.place()[0], shard_batch(trainer.device_mesh, {"x": x, "y": 2 * x[:, :2]}))
        return trainer._compiled.planned

    coarse, finer, whole = planned(1, 1), planned(2, 1), planned(1, 1_000_000)
    assert coarse.commit is None and finer.commit is not None, (coarse.commit, finer.commit)
    assert alike(coarse, finer) and alike(finer, coarse) and alike(coarse, planned(1, 1), relaid=False)
    assert not alike(coarse, whole) and not alike(coarse, finer, relaid=False)


def test_a_save_inside_a_contest_states_the_runs_plan_and_a_resume_replays_it_exactly(tmp_path, monkeypatch):
    """A fit whose search reprices on its devices, which time its updates (`FitSearch.timed`), the plan's
    place at four microbatches and then at eight beside its two (`repricing.attempted`): admitting a
    deferred contest, it holds the first uncompiled with its floor; else it compiles the first, tells it
    unlike where it hands the state on otherwise and asks the next, holds the first that fits and hands it on
    alike as the plan's challenger and compiles nothing past it (row 21278: every order was walked on, a
    compile each). It runs the two in turn on its own updates, each at its own split; a save inside the
    contest, after the challenger's update, settles it on the run's plan,
    whose split the checkpoint states and every update after runs, the challenger's executables let go
    whole. A run paused at that save and resumed replays the plan at its split and runs the updates the
    run straight through runs after the save, loss for loss, to its weights."""
    admitted, gone = FitSearch.admitted, []

    def challenged(search, candidates, first, *, cold=False):
        taken, _ = admitted(search, candidates, first, cold=cold)
        # At the place the search took, its plan at two microbatches and its challenger at four, which hand
        # the state on alike: the same companions and placements, the window the one thing a split shapes.
        search.at(taken.at)
        assert search.timed and search.fits_here(2)
        compiled, fits_here, told = [], search.fits_here, []
        priced = Priced(None, 2, 0.0, Floor(1.0, 1.0, 0.0))
        search.fits_here = lambda split: compiled.append(split) or fits_here(split)
        # Where the fit admits a deferred contest, the order's first place, another than the fit's, is held
        # uncompiled with its floor at its split (`Deferral`, four calls' reads of a second each) and its
        # place's record, the plan's timed updates to tell whether it compiles at all, the search back at
        # the fit.
        deferred = dataclasses.replace(taken.at, xla_defaults=not taken.at.xla_defaults)
        search.at(deferred)
        record = search.current()
        search.at(taken.at)
        contested, search.contests = search.contests, search.contests._replace(deferred=True)
        assert attempted(search, (place for place in [(deferred, 4), (taken.at, 8)]), [], priced) == 2
        assert (compiled, search.deferral) == ([], Deferral(4, record, 4.0)), (compiled, search.deferral)
        assert search.rung_now() == taken.at
        search.contests, search.deferral = contested, None

        def order():
            # The place at four handing the state on otherwise, as where DiLoCo's groups bind their split
            # (`FitSearch.relaid`): told so, and the next asked; then handing it on alike, held.
            search.relaid = False
            told.append((yield taken.at, 4))
            search.relaid = True
            told.append((yield taken.at, 4))
            told.append((yield taken.at, 8))

        assert attempted(search, order(), [], priced) == 2
        del search.fits_here
        assert (told, compiled) == ([Tried.UNLIKE], [4, 4]), (told, compiled)
        assert search.challenger.split == 4 and search.rung_now() == taken.at
        assert search.fits_here(2)
        planned = search.found(2)
        assert alike(planned, planned.challenger)
        gone.append(weakref.ref(planned.challenger.executable))
        return planned, tuple(search.probes)

    rows = 4 * jax.device_count()  # Whole rows a device at two and four microbatches.

    def fitted(directory: str, **fit) -> tuple[Trainer, TrainState, list[tuple[int, float]]]:
        tracker = RecordingTracker()
        trainer = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0), tracker=tracker,
                          checkpoints=Checkpoints(str(tmp_path / directory)))
        state = trainer.fit(dataset(functools.partial(Counting, rows), batch=rows), steps=len(ORDER),
                            checkpoint_every=len(ORDER) // 2, log_every=1, **fit)
        losses = [(step, scalars["train/loss"]) for step, scalars in tracker.scalars
                  if "train/loss" in scalars]
        return trainer, state, losses

    with monkeypatch.context() as patched:
        patched.setattr(FitSearch, "admitted", challenged)
        straight, ended, losses = fitted("straight")
        assert straight.plan["contest"] == {"settled": "a save", "taken": "plan"}, straight.plan
        assert straight.plan["split"] == 2 and gone, straight.plan
        gc.collect()
        assert all(each() is None for each in gone), [type(holder).__name__ for each in gone
                                                      for holder in gc.get_referrers(each())]
        fitted("resumed", stop=Pause(0.5))
    resumed, resumed_end, resumed_losses = fitted("resumed", resume="require")
    assert "contest" not in resumed.plan and resumed.plan["split"] == 2, resumed.plan
    assert int(resumed_end.step) == int(ended.step) == len(ORDER)
    after = len(ORDER) // 2
    assert [each for each in losses if each[0] > after] == resumed_losses, (losses, resumed_losses)
    jax.tree.map(np.testing.assert_array_equal, resumed_end.variables, ended.variables)


@pytest.mark.parametrize("turned", [False, True], ids=["inside-b", "a-to-b"])
def test_a_phased_runs_contest_settled_in_another_phase_keeps_its_own_plan_and_a_resume_replays_each(
        tmp_path, monkeypatch, turned):
    """Phases of one batch layout, each phase's device steps its own program: A's plan at two microbatches
    contests its challenger at four, B's at four its at two. A save inside B settles both on their plans,
    A's for A alone: the checkpoint states each program's split under its own key, A's two and B's four,
    never A's in B's place. Resumed there (`inside-b`), the run replays B at four from the state's window
    and, back in A, A at two from the checkpoint's split, where a search of A from its rung alone would
    take one. Saved instead at A's last update before the run turns back to B (`a-to-b`), the state's
    window laid out at A's two, the resumed run's first step, B's, takes B's four from the checkpoint, the
    window's split binding no plan (`RunShape.laid`). Either way it ends on the weights of the run straight
    through."""
    planning, admitted, saved = threading.local(), FitSearch.admitted, []
    planned_for, rung_for = StepCompiler._planned, StepCompiler.checkpoint_rung

    def planned(self, stepping, *args, **kwargs):
        planning.shifted = any(isinstance(each, phase_device_worker.Shifted) for each in stepping.device)
        return planned_for(self, stepping, *args, **kwargs)

    def challenged(search, candidates, first, *, cold=False):
        taken, _ = admitted(search, candidates, first, cold=cold)
        ours, theirs = (4, 2) if planning.shifted else (2, 4)
        search.at(taken.at)
        assert search.fits_here(theirs)
        search.challenger = search.found(theirs)
        assert search.fits_here(ours)
        return search.found(ours), tuple(search.probes)

    def rung(self):
        saved.append(rung_for(self))
        return saved[-1]

    def chain(tag: int, step) -> object:
        columns = phase_device_worker.columns(tag, 64, tag)
        held = Memory({name: columns[name] for name in ("x", "a", "b")}, identity=f"corpus{tag}")
        return held.map(_Holds("b"), identity=f"holds{tag}@1").repeat().batch(rows).map(step)

    rows = 4 * jax.device_count()  # Whole rows a device at two and four microbatches.
    scaled, shifted = phase_device_worker.Scaled(), phase_device_worker.Shifted()
    # Each phase ends at its step count (A to 6, B to 10, A to 16), the last running on.
    ends = (DataPhase(chain(0, scaled), Steps(6)), DataPhase(chain(1, shifted), Steps(10)))
    last = (DataPhase(chain(0, scaled), Steps(16)), DataPhase(chain(1, shifted))) if turned else (
        DataPhase(chain(0, scaled)),)
    data = compile(phases(*ends, *last), read="indexed", loading=phase_device_worker.READ)
    steps, at = (20, 16) if turned else (16, 8)

    def fitted(directory: str, **fit) -> tuple[Trainer, TrainState]:
        trainer = Trainer(phase_device_worker.Pooled(), optax.sgd(0.125), key=jax.random.key(0),
                          checkpoints=Checkpoints(str(tmp_path / directory)),
                          advanced=TrainerAdvanced(layout=Layout(min_shard=1, tolerance=1.0)))
        return trainer, trainer.fit(data, steps=steps, log_every=100, checkpoint_every=8, **fit)

    with monkeypatch.context() as patched:
        patched.setattr(StepCompiler, "_planned", planned)
        patched.setattr(FitSearch, "admitted", challenged)
        patched.setattr(StepCompiler, "checkpoint_rung", rung)
        _, ended = fitted("straight")
        stated = saved[at // 8 - 1]
        fitted("resumed", stop=Pause(at / steps))
    programs = {json.dumps(program) for _, program, _ in stated["programs"]}
    assert len(programs) == 2 and len({layout for layout, _, _ in stated["programs"]}) == 1, stated
    splits = {json.dumps(program): split for _, program, split in stated["splits"]}
    assert sorted(splits.values()) == [2, 4] and set(splits) == programs, stated
    resumed, resumed_end = fitted("resumed", resume="require")
    assert resumed.plan["split"] == (4 if turned else 2) and "contest" not in resumed.plan, resumed.plan
    assert int(resumed_end.step) == int(ended.step) == steps
    jax.tree.map(np.testing.assert_array_equal, resumed_end.variables, ended.variables)


class _Bucketed:
    """Fits over two batch layouts of one program, a wide batch and a narrow one, updating every
    `accumulation` batches, under a dynamic loss scale where `scaled`, each resuming the checkpoint the
    last saved in `directory`: `stated` saves one stating each layout's plan at a split of its own, two
    runs stating one split each and each reading its own layout alone; `fitted` resumes it."""

    def __init__(self, directory, accumulation: int = 1, *, scaled: bool = False):
        self.directory, self.accumulation, self.scaled = directory, accumulation, scaled
        self.wide, self.narrow = 8 * jax.device_count(), 4 * jax.device_count()

    def fitted(self, wide: Callable[[int], bool], steps: int, split: int | Literal["auto"] = "auto",
               poisoned: int | None = None) -> tuple[Trainer, TrainState]:
        """A run to `steps` of a wide batch at each position `wide` names, else a narrow one, its batch at
        `poisoned` out of float32's range, which a dynamic loss scale rejects."""

        def batch_at(position: int) -> dict[str, np.ndarray]:
            rows = self.wide if wide(position) else self.narrow
            x = np.random.default_rng(position).normal(size=(rows, FEATURES)).astype(np.float32)
            x = x * np.float32(1e20) if position == poisoned else x
            return {"x": x, "y": 2 * x[:, :2]}

        trainer = Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0), split=split,
                          accumulation=self.accumulation, checkpoints=Checkpoints(str(self.directory)),
                          advanced=TrainerAdvanced(dynamic_scale=self.scaled))
        loader = Loader(lambda partition: Replaying(batch_at), None, batch=self.wide, records=None,
                        batches=(self.wide, self.narrow))
        every = 2 * self.accumulation
        return trainer, trainer.fit(loader, steps=steps, log_every=100, checkpoint_every=every)

    def stated(self, wide: int, narrow: int) -> int:
        """The step of a checkpoint stating the wide layout's plan at `wide` microbatches and the narrow
        one's at `narrow`."""
        self.fitted(lambda position: True, 2 * self.accumulation, wide)
        self.fitted(lambda position: False, 4 * self.accumulation, narrow)
        return 4 * self.accumulation


def test_a_bucketed_resume_compiles_each_layout_at_the_split_its_checkpoint_states(tmp_path):
    """A checkpoint stating two batch layouts' plans of one program, the wide one's at four microbatches
    and the narrow one's at two, an update a step, resumed by a run that states no split: its wide batch
    compiles at four and its narrow batch, compiled last, at two (row 21277: the first layout's compile
    made its split the run's, and the second compiled at four)."""
    bucketed = _Bucketed(tmp_path)
    at = bucketed.stated(4, 2)
    trainer, state = bucketed.fitted(lambda position: position == at, at + 2)
    assert trainer.plan["split"] == 2 and int(state.step) == at + 2, trainer.plan


def test_a_resumed_layout_met_inside_another_layouts_update_keeps_its_own_plan_at_its_boundary(tmp_path):
    """A checkpoint stating the wide layout's plan at two microbatches and the narrow one's at four, an
    update every two batches, resumed by a run that states no split: its narrow layout's first batch falls
    inside an update its wide one opened, and steps at that update's two, compiled apart
    (`FitRun.keyed`); its next, opening an update, compiles at its own four, its plan kept; every update
    commits (row 21280: the narrow layout, met cold inside the update, compiled at two as its own plan and
    stepped there from then on)."""
    bucketed = _Bucketed(tmp_path, 2)
    at = bucketed.stated(2, 4)
    trainer, state = bucketed.fitted(lambda position: position == at, at + 4)
    assert trainer.plan["split"] == 4, trainer.plan
    assert (int(state.step), int(state.updates)) == (at + 4, (at + 4) // 2), state


def test_an_update_whose_first_attempt_was_rejected_runs_on_at_the_split_it_opened_at(tmp_path):
    """A checkpoint stating the wide layout's plan at two microbatches and the narrow one's at four, an
    update every two batches under a dynamic loss scale: an update whose wide batch the scale rejects, its
    window empty but the update open (`dew.state.update_open`), runs its narrow batch at two, which closes
    it, so every two batches commit an update (row 21280: an empty window read as no update, the narrow
    step laid a window of its own out over it, and the update closed a batch late, every update after it
    with it)."""
    bucketed = _Bucketed(tmp_path, 2, scaled=True)
    at = bucketed.stated(2, 4)
    wide = {at + 2, at + 4, at + 5}
    _, state = bucketed.fitted(lambda position: position in wide, at + 6, poisoned=at + 2)
    assert (int(state.step), int(state.updates)) == (at + 6, (at + 6) // 2), state


def test_a_resumed_lowering_lowers_the_step_at_the_split_its_checkpoint_states(tmp_path):
    """A run lowered for a GPU alone (`TrainerAdvanced.lower_for`) that resumes a checkpoint saved at four
    microbatches lowers its step at four, the split the checkpoint states of its program and its state's
    window was laid out at (`StepCompiler.resolved`), as the run resumed stating four lowers it, not as the
    run resumed stating one does: each of the three lowers over the one restored state."""
    from dew.nn.kernels.options import program_digest
    from dew.training._lowering import Lowered

    rows = 4 * jax.device_count()  # Whole rows a device at four microbatches.
    data = dataset(functools.partial(Counting, rows), batch=rows)

    def trainer(split: int | Literal["auto"], lowered: bool) -> Trainer:
        return Trainer(Regression(), optax.sgd(0.1), key=jax.random.key(0), split=split,
                       checkpoints=Checkpoints(str(tmp_path / "run")),
                       advanced=TrainerAdvanced(lower_for="sm90" if lowered else None))

    def lowered(split: int | Literal["auto"]) -> str:
        with pytest.raises(Lowered) as raised:
            trainer(split, lowered=True).fit(data, steps=4, checkpoint_every=None, resume="require")
        return program_digest(raised.value.lowered)

    trainer(4, lowered=False).fit(data, steps=2, checkpoint_every=2)
    assert lowered("auto") == lowered(4) != lowered(1)
