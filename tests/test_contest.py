"""Two plans of a step contested on the run's own updates (`dew.training.contest`, row 21134): each update
a real update by one plan's step, handed on only at an update's boundary, the faster at its median taken
and held as the signature's one step, a save settling the contest first and stating the plan taken."""

import dataclasses
import functools
import gc
import weakref
from types import SimpleNamespace

import jax
import numpy as np
import optax
import pytest
from affine_run import FEATURES, Counting, Regression, dataset
from recording import RecordingTracker

from dew.checkpoints import Checkpoints
from dew.distributed.batches import shard_batch
from dew.state import Open, TrainState, update_open
from dew.training import Layout, MeshSpec, Trainer, contest as contests
from dew.training.budget import Pause
from dew.training.contest import ORDER, Contest, Contestant, Settle, Settled, window
from dew.training.memory import CodeBounded
from dew.training.planning import FitSearch
from dew.training.repricing import Deferral, Floor, Priced, Tried, alike, attempted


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
                          checkpoints=None, layout=Layout(min_shard=min_shard))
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
