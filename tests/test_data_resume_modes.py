"""How a resume treats its data (`TrainerConfig.data_resume`, docs/design/data.md, resuming data): relaxed,
the default, reads on where the saved plan makes the same rows and starts the data again where it differs,
named in the run's records, its state resuming either way; exact refuses the difference."""

import dataclasses
import json
import shutil

import jax
import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet
import pytest
from process_support import run_pool
from recording import RecordingTracker
from resumed_support import positioned, stating_no_ramp_steps
from test_run_budgets import PEAK, Pulled, records

from dew import _position
from dew._records import record
from dew.config import RunConfig, TrainerConfig
from dew.data import Memory, Phase, Steps, phases
from dew.data.compile import compile
from dew.data.dataset import DataPartition, Ramp
from dew.data.pipeline import Pipeline
from dew.data.plan import PLAN_VERSION, RAMP_STEPS, PlanChanged
from dew.data.ramp import ramped
from dew.data.sources import Files
from dew.optim import OptimConfig
from dew.training import Checkpoints, Cooldowns, Trainer, TrainerAdvanced
from dew.training.ahead import first_step_batch

BATCH = 32


class _ScalarPulled(Pulled):
    """Module-level scalar `Pulled` objective recordable in `run.json` for Parquet-backed configured runs."""

    def fresh_variables(self, key, held):
        return {"params": {"w": jnp.zeros(())}}


class Declared(Pulled):
    """`Pulled` over the field it names alone, which its run declares off its first batch."""

    named_inputs = "x"


def rows(seed: int = 0) -> Pipeline:
    return Pipeline(Memory({"x": records(seed)[0]}))


def every(row) -> bool:
    """Every row kept: a filter, which reads an elastic read's order per share."""
    return True


def trainer(directory, data_resume: str = "relaxed", *, objective=Pulled, tier=Checkpoints,
            **options) -> Trainer:
    return Trainer(objective(), OptimConfig(lr=PEAK), key=0, checkpoints=tier(str(directory)),
                   advanced=TrainerAdvanced(data_resume=data_resume), **options)


def fitted(directory, data, steps: int, data_resume: str = "relaxed", *, ramp: Ramp | None = None,
           tier=Checkpoints, state=None):
    """A run of `Pulled` over `data`, a chain or arrays, under `ramp`, to `steps`, saved in `directory` after
    each, resumed from its last or begun from `state`."""
    if isinstance(data, Pipeline):
        data = compile(data, resume=data_resume)
    return trainer(directory, data_resume, tier=tier).fit(
        data if ramp is None else ramped(data, ramp), steps=steps, log_every=1, checkpoint_every=1,
        state=state)


def weight(state) -> np.ndarray:
    return np.asarray(state.variables["params"]["w"])


def test_a_relaxed_resume_stopped_inside_its_first_update_cools_from_the_new_orders_start(tmp_path):
    """Three steps to an update, saved where its first commits (step 3) over a shuffle of seed 1, then resumed
    relaxed and stopped at step 4, inside its next update, a whole update's cooldown asked there. Over a
    shuffle of seed 2 the prefetch worker admits the changed order by starting it again, so the run ends at
    step 3, where its window began, and the cooldown trains on the new order's first batches, the cursor its
    first microbatch carried (`DevicePrefetchIterator.before`), where the position the worker was offered,
    seed 1's, is one the cooldown's reader refuses. Its score is not the one of the same resume over seed 1,
    which reads on in the old order."""
    def cooled(onto: int) -> list[float]:
        directory, tracker = tmp_path / f"onto {onto}", RecordingTracker()

        def fit(seed: int, steps: int, data_resume: str, **options):
            return trainer(directory, data_resume, accumulation=3, tracker=tracker).fit(
                rows().shuffle(seed=seed).repeat().batch(8), steps=steps, log_every=100, **options)

        fit(1, 3, "exact")
        stopped = fit(onto, 4, "relaxed", validation=rows().batch(8), eval_every=100,
                      cooldowns=Cooldowns(at=(4,), length=3))
        assert int(stopped.step) == Checkpoints(str(directory)).latest == 3
        return [float(score) for _, scalars in tracker.scalars for metric, score in scalars.items()
                if metric.startswith("cooldown/")]

    reshuffled, kept = cooled(2), cooled(1)
    assert reshuffled and kept and reshuffled != kept, (reshuffled, kept)


def test_a_resume_opens_its_shares_stream_once_whether_compiled_ahead_or_run(tmp_path):
    """The batch a step compiled ahead of a resume starts on (`first_step_batch`) is read from its share's
    training stream opened once, its data resume decided, its position restored and its first batch read
    on that one stream (`dew.training._fit.resumed_first`): the batch the run reads on to, its third over
    unchanged data resumed at step 2, and over data shuffled otherwise the new order's first, as the run
    starts its data again. The run opens it once too: its loop reads on from the batch its input was declared
    off, at the position that stream settled, a restart's included (row 19679)."""
    trainer(tmp_path, objective=Declared).fit(rows().shuffle(seed=1).repeat().batch(8), steps=2,
                                              log_every=1, checkpoint_every=1)
    for seed, at in ((1, 2), (2, 0)):
        loader, opened = compile(rows().shuffle(seed=seed).repeat().batch(8)), []

        def train(partition, loader=loader, opened=opened):
            opened.append(partition)
            return loader.train(partition)

        counted = dataclasses.replace(loader, train=train)
        batch = first_step_batch(trainer(tmp_path, objective=Declared), counted, steps=4)
        assert len(opened) == 1, opened
        with positioned(loader.train) as stream:
            for _ in range(at):
                next(stream)
            np.testing.assert_array_equal(batch["x"], next(stream)["x"])
        assert int(trainer(tmp_path, objective=Declared).fit(counted, steps=4, log_every=1,
                                                             checkpoint_final=False).step) == 4
        assert len(opened) == 2, opened


ORDERED = rows().shuffle(seed=1).repeat().batch(BATCH)
GLOBAL = rows().repeat().batch(BATCH)
ELASTIC = rows().repeat().filter(every, identity="every@1").batch(BATCH).elastic()
AT_ONCE = Ramp(8, 24, 8)
"""A batch ramp from 8 records a step to 32 at the first step's end."""
OTHERS = {
    "a ramp no step of the next ends at": ((ORDERED, AT_ONCE), (ORDERED, Ramp(16, 16, 32))),
    # Its next step reads other records than the run's would (row 17581: resumed into its own steps).
    "a ramp a step of the next ends at": ((ORDERED, AT_ONCE), (ORDERED, Ramp(8, 8, 24))),
    "a ramp, then none": ((ORDERED, AT_ONCE), (ORDERED, None)),
    # A run of no ramp stated none, read as a position an earlier Dew saved (row 17581).
    "no ramp, a step of the next ending there": ((ORDERED, None), (ORDERED, Ramp(8, 8, 48))),
    # Read for a damaged share's (row 17475).
    "a global order, then an elastic read": ((GLOBAL, None), (ELASTIC, None)),
    # Read for a global count, and for damaged bytes (rows 17437, 17579).
    "a ramp over an elastic read, then a global order": ((ELASTIC, AT_ONCE), (GLOBAL, AT_ONCE)),
    "a per-share read, then a ramp over a global order": ((GLOBAL.read("streamed"), None), (GLOBAL, AT_ONCE)),
    "arrays handed whole, then a ramp over a global order": (
        ({"x": records(0, BATCH)[0]}, None), (GLOBAL, AT_ONCE))}
"""Reads whose run is saved at its first step, each under its ramp or none, and the read it is resumed over,
whose plan its position is not."""


@pytest.mark.parametrize("name", OTHERS)
def test_a_run_resumed_over_another_plans_read_starts_its_data_again_or_is_refused(name, tmp_path):
    """A run checkpointed at its first step and resumed over another read than saved it: an exact resume
    refuses the position as another plan's (`PlanChanged`), and a relaxed one starts its data again and trains
    on to its steps; over its own, an exact resume trains on."""
    (saved, under), (other, then) = OTHERS[name]
    fitted(tmp_path, saved, 1, ramp=under)
    with pytest.raises(PlanChanged):
        fitted(tmp_path, other, 3, "exact", ramp=then)
    assert int(fitted(tmp_path, saved, 2, "exact", ramp=under).step) == 2
    assert int(fitted(tmp_path, other, 3, ramp=then).step) == 3


def test_a_ramped_position_saved_before_plans_stated_its_steps_restarts_or_is_refused(tmp_path, monkeypatch):
    """A run checkpointed at the first step of a ramp by a Dew before plans stated a ramp's steps
    (`RAMP_STEPS`), resumed under a ramp a step of which ends there: nothing the position holds states the
    ramp that saved it, so an exact resume is refused, under its own ramp too, and a relaxed one starts its
    data again and trains on to its steps (row 17581: it resumed into the other ramp's steps, on a
    warning)."""
    with stating_no_ramp_steps(monkeypatch):
        fitted(tmp_path, ORDERED, 1, ramp=AT_ONCE)
    for ramp in (Ramp(8, 8, 24), AT_ONCE):
        with pytest.raises(PlanChanged):
            fitted(tmp_path, ORDERED, 3, "exact", ramp=ramp)
    assert int(fitted(tmp_path, ORDERED, 3, ramp=Ramp(8, 8, 24)).step) == 3


class _Silent(Checkpoints):
    """Checkpoints whose every process but the first reads positions that say nothing of a batch ramp."""

    def position(self, step, share):
        def silent(value):
            if isinstance(value, dict):
                return {name: silent(held) for name, held in value.items() if name != RAMP_STEPS}
            return [silent(held) for held in value] if isinstance(value, list) else value

        saved = super().position(step, share)
        return json.dumps(silent(json.loads(saved))).encode() if saved and jax.process_index() else saved


class SilentElsewhere(TrainerConfig):
    """A configured run's trainer whose checkpoints are `_Silent`."""

    def checkpoints(self, name, directory=None):
        return _Silent(self.directory(name) if directory is None else directory)


def corpus(directory) -> None:
    """The records a configured run in `directory` trains on."""
    directory.mkdir()
    (x,) = records(0, count=64)
    parquet.write_table(pa.table({"x": pa.array(x[:, 0], type=pa.float32())}), directory / "rows.parquet")


def configured(directory, ramp: tuple[int, int, int] | None, steps: int, data_resume: str,
               accumulation: int | None = None, trainer: type[TrainerConfig] = TrainerConfig):
    """A configured run over `directory`'s own corpus, batches of 32 under `ramp`, to `steps`."""
    source = Files(str(directory / "rows.parquet"), format="parquet")
    chain = Pipeline(source).shuffle(seed=1).repeat().batch(BATCH)
    return RunConfig(data=chain, optim=OptimConfig(lr=PEAK), trainer=trainer(
        name="run", checkpoint_dir=str(directory), steps=steps, log_every=1, eval_every=None,
        checkpoint_every=1, batch_ramp=None if ramp is None else Ramp(*ramp), data_resume=data_resume,
        run_profile=None, accumulation=accumulation)).train(_ScalarPulled(), chain, name="run")


def ramp_facts(position: bytes) -> list[str]:
    """The steps of a batch ramp each plan the saved `position` holds states."""
    derived = [record(plan["derived"], "derived facts") for plan in _position.plans(position)]
    return [str(facts[RAMP_STEPS]) for facts in derived if RAMP_STEPS in facts]


def test_a_run_whose_ramp_is_removed_never_reads_on_as_an_unramped_one(tmp_path, monkeypatch):
    """A configured run saved under a ramp before positions stated it, which reads as an unramped run's would,
    and resumed under none, is refused in either mode from the run's record, before that is written over, also
    once this Dew has saved the step again with its position's bytes; under its ramp a relaxed resume trains
    on from either. A position that states the ramp is another plan's (`OTHERS`)."""
    for name in ("unstated", "saved again"):
        corpus(tmp_path / name)
    with stating_no_ramp_steps(monkeypatch):
        state = configured(tmp_path / "unstated", (8, 24, 8), 1, "relaxed")
    held, again = (Checkpoints(str(tmp_path / name / "run")) for name in ("unstated", "saved again"))
    position = held.position(1, DataPartition())
    assert position is not None and not ramp_facts(position)
    again.save(1, state, position, share=DataPartition(), artifact=held.artifact(1))
    again.wait()
    assert again.position(1, DataPartition()) == position
    shutil.copy(tmp_path / "unstated" / "run" / "run.json", tmp_path / "saved again" / "run" / "run.json")
    for name in ("unstated", "saved again"):
        for data_resume in ("exact", "relaxed"):
            with pytest.raises(PlanChanged) as refused:
                configured(tmp_path / name, None, 2, data_resume)
            assert refused.value.differs == ("trainer.batch_ramp",)
        written = RunConfig.load(str(tmp_path / name / "run" / "run.json"))
        assert written.trainer.batch_ramp == Ramp(8, 24, 8)
        assert int(configured(tmp_path / name, (8, 24, 8), 2, "relaxed").step) == 2


@pytest.mark.parametrize("through", ["config", "trainer"])
def test_a_resume_onto_other_data_saves_where_that_data_stands_and_resumes_there(tmp_path, through):
    """A run of updates of two steps, stopped after one under a batch ramp and resumed relaxed with none,
    starts its data again, and its next save holds where that data stands: resumed, it lands where a run begun
    from the first update's state over that data does. Resumed under the ramp again it is refused before
    anything is written, the run's record as it was."""
    where, ramp = tmp_path / "runs", (8, 24, 16)
    corpus(where)

    def handed(steps: int, ramp=None, state=None, resume: str = "relaxed"):
        directory = tmp_path / "begun" if state is not None else where / "run"
        run = trainer(directory, resume, objective=_ScalarPulled, accumulation=2)
        chain = Pipeline(Files(str(where / "rows.parquet"), format="parquet")).shuffle(seed=1)
        data = compile(chain.repeat().batch(BATCH), resume=resume)
        return run.fit(data if ramp is None else ramped(data, Ramp(*ramp)), steps=steps, log_every=1,
                       checkpoint_every=1, state=state)

    def run(steps: int, ramp=None, resume: str = "relaxed"):
        return (handed(steps, ramp, resume=resume) if through == "trainer" else
                configured(where, ramp, steps, resume, 2))

    begun = handed(6, state=run(2, ramp))
    run(4)
    record = where / "run" / "run.json"
    written = record.read_bytes() if through == "config" else None
    with pytest.raises(ValueError):
        run(6, ramp, "exact")
    assert written is None or record.read_bytes() == written
    resumed = run(6)
    assert int(resumed.step) == int(begun.step) == 6
    np.testing.assert_array_equal(weight(resumed), weight(begun))


@pytest.mark.distributed
def test_a_pool_refuses_a_resume_whose_ramp_one_share_alone_does_not_state(tmp_path):
    """Two processes resuming a run saved under a batch ramp with none, the second's position saying nothing
    of it: that process refuses it and its peer hears so, neither waiting on the other's admission of its
    data, the run's record as it was."""
    corpus(tmp_path / "runs")
    reports = run_pool("unstated_ramp", tmp_path / "pool", 2, run_dir=str(tmp_path / "runs"))
    assert [report["refused"] for report in reports] == ["PeerFailure", "PlanChanged"]
    assert all(report["record kept"] for report in reports)


@pytest.mark.parametrize(("earlier", "phased"), [("plan version", False), ("plan version", True),
                                                 ("staging", True)])
def test_a_run_an_earlier_dew_saved_restarts_its_data_or_is_refused(tmp_path, earlier, phased):
    """A run whose position an earlier Dew saved, under the plan version before this Dew's, which may hold
    less than a position holds now, or of phases it staged by the rule before this Dew's, under this Dew's
    version too: an exact resume refuses it by what differs, and a relaxed one goes on from its weights and
    step, its data started again at the phase its progress stands in, past a phase it finished: it lands where
    a run begun from that state over that phase's corpus alone does."""
    corpora = [Pipeline(Memory({"x": records(key)[0]}), name=f"corpus-{key}").repeat().batch(BATCH)
               for key in (0, 1)]
    chain = phases(Phase(corpora[0], Steps(2)), Phase(corpora[1])) if phased else corpora[0]

    class Earlier(Checkpoints):
        """Checkpoints whose third step holds the position as the earlier Dew wrote it."""

        def position(self, step, share):
            saved = super().position(step, share)
            assert saved is not None
            held = json.loads(saved)
            place = held[_position.ENVELOPE]
            if step == 3 and earlier == "staging":
                place["stages"] = None
            elif step == 3:
                del place["stages"]
                for plan in place["plan"]["phases"] if phased else [place["plan"]]:
                    plan["version"] = PLAN_VERSION - 1
            return json.dumps(held).encode()

    trained = fitted(tmp_path / "run", chain, 3)
    with pytest.raises(PlanChanged) as refused:
        fitted(tmp_path / "run", chain, 5, "exact", tier=Earlier)
    assert refused.value.differs == (("stages",) if earlier == "staging" else ("version",))
    np.testing.assert_array_equal(weight(fitted(tmp_path / "run", chain, 3, tier=Earlier)), weight(trained))
    resumed = fitted(tmp_path / "run", chain, 5, tier=Earlier)
    begun = fitted(tmp_path / "begun", corpora[phased], 5, state=trained)
    assert int(resumed.step) == int(begun.step) == 5
    np.testing.assert_array_equal(weight(resumed), weight(begun))


def test_a_ramps_places_tell_apart_reads_its_restarts_opened_at_other_records():
    """Two positions of a batch ramp over an elastic read that differ only in the record a restart opened its
    read at (`Ramped.origin`), which the ramp restores two ways (`RampedStream.set_state`), are two places,
    as every field it restores by is (`_position.place`; row 17823: the origin was left out of the place, and
    positions so differing compared as one)."""
    with positioned(ramped(compile(ELASTIC, resume="relaxed"), AT_ONCE).train) as stream:
        next(stream)
        saved = stream.get_state()
    place = _position.ramped(saved)
    assert place is not None
    restarted = _position.encode_ramped(dataclasses.replace(place, origin=place.origin + 8))
    assert _position.place(saved) == _position.place(_position.encode_ramped(place))
    assert _position.place(restarted) != _position.place(saved)
