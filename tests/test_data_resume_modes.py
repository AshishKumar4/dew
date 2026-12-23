"""How a resume treats its data (`TrainerConfig.data_resume`, docs/design/data.md, resuming data): relaxed,
the default, reads on where the saved plan makes the same rows and starts the data again where it differs,
named in the run's records, its state resuming either way; exact refuses the difference."""

import contextlib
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
from resumed_support import stating_no_ramp_steps
from test_run_budgets import BATCH, PEAK, Pulled, records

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
from dew.training import Checkpoints, Trainer, TrainerAdvanced
from dew.training.ahead import first_step_batch


class _ScalarPulled(Pulled):
    """Module-level scalar `Pulled` objective recordable in `run.json` for Parquet-backed configured runs."""

    def fresh_variables(self, key, held):
        return {"params": {"w": jnp.zeros(())}}


class Declared(Pulled):
    """`Pulled` over the field it names alone, which its run declares off its first batch."""

    named_inputs = "x"


def _fit(directory, seed: int, steps: int, *, data_resume: str = "relaxed", objective=Pulled):
    """`Pulled` trained over a shuffle of seed `seed` of one corpus to `steps`, checkpointed in `directory`
    at every step, and what its run reported."""
    (x,) = records(0)
    chain = Pipeline(Memory({"x": x})).shuffle(seed=seed).repeat().batch(BATCH)
    tracker = RecordingTracker()
    trainer = Trainer(objective(), OptimConfig(lr=PEAK), key=0,
                      checkpoints=Checkpoints(str(directory)), tracker=tracker,
                      advanced=TrainerAdvanced(data_resume=data_resume))
    state = trainer.fit(chain, steps=steps, log_every=1, checkpoint_every=1)
    return state, tracker



def test_a_relaxed_resume_stopped_inside_its_first_update_cools_from_the_new_orders_start(tmp_path):
    """Three steps to an update, saved where its first commits (step 3) over a shuffle of seed 1, then resumed
    relaxed and stopped at step 4, inside its next update, a whole update's cooldown asked there. Over a
    shuffle of seed 2 the prefetch worker admits the changed order by starting it again, so the run ends at
    step 3, where its window began, and the cooldown trains on the new order's first batches, the cursor its
    first microbatch carried (`DevicePrefetchIterator.before`), where the position the worker was offered,
    seed 1's, is one the cooldown's reader refuses. Its score is not the one of the same resume over seed 1,
    which reads on in the old order."""
    from dew.training import Cooldowns

    (x,) = records(0)

    def cooled(name: str, seed: int) -> list[float]:
        def fit(seed: int, steps: int, data_resume: str, **options):
            trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, accumulation=3, tracker=tracker,
                              checkpoints=Checkpoints(str(tmp_path / name)),
                              advanced=TrainerAdvanced(data_resume=data_resume))
            chain = Pipeline(Memory({"x": x})).shuffle(seed=seed).repeat().batch(BATCH)
            return trainer.fit(chain, steps=steps, log_every=100, **options)

        tracker = RecordingTracker()
        fit(1, 3, "exact")
        stopped = fit(seed, 4, "relaxed", validation=Pipeline(Memory({"x": x})).batch(BATCH), eval_every=100,
                      cooldowns=Cooldowns(at=(4,), length=3))
        assert int(stopped.step) == Checkpoints(str(tmp_path / name)).latest == 3
        return [float(score) for _, scalars in tracker.scalars for metric, score in scalars.items()
                if metric.startswith("cooldown/")]

    reshuffled, kept = cooled("reshuffled", 2), cooled("kept", 1)
    assert reshuffled and kept and reshuffled != kept, (reshuffled, kept)


def test_a_resume_opens_its_shares_stream_once_whether_compiled_ahead_or_run(tmp_path):
    """The batch a step compiled ahead of a resume starts on (`first_step_batch`) is read from its share's
    training stream opened once, its data resume decided, its position restored and its first batch read
    on that one stream (`dew.training._fit.resumed_first`), where a read to decide the resume and another
    to read the batch each opened and restored it (product audit, 2026-12-03): the batch the run reads on
    to, its third over unchanged data resumed at step 2, and over data shuffled otherwise the new order's
    first, as the run starts its data again. The run opens it once too: its loop reads on from the batch its
    input was declared off, at the position that stream settled, a restart's included (row 19679)."""
    _fit(tmp_path, seed=1, steps=2, objective=Declared)
    (x,) = records(0)
    for seed, at in ((1, 2), (2, 0)):
        loader, opened = compile(Pipeline(Memory({"x": x})).shuffle(seed=seed).repeat().batch(BATCH)), []

        def train(partition, loader=loader, opened=opened):
            opened.append(partition)
            return loader.train(partition)

        def trainer() -> Trainer:
            return Trainer(Declared(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)))

        batch = first_step_batch(trainer(), dataclasses.replace(loader, train=train), steps=4)
        assert len(opened) == 1, opened
        stream = loader.train(opened[0])
        for _ in range(at):
            next(stream)
        np.testing.assert_array_equal(batch["x"], next(stream)["x"])
        assert int(trainer().fit(dataclasses.replace(loader, train=train), steps=4, log_every=1,
                                 checkpoint_final=False).step) == 4
        assert len(opened) == 2, opened


RAMP_RESUMES = {"8 records a step then 32, under one no step of which ends there": ((8, 24, 8), (16, 16, 32)),
                "8 records a step then 32, under one a step of which ends there, its next another":
                    ((8, 24, 8), (8, 8, 24)),
                "no ramp, under one a step of which ends there, its next another": (None, (8, 8, 48))}
"""Ramps a run is saved under at its first step's position and resumed under (each its start, increment and
samples; None, none): one ramping from 8 records a step to 32 at once, at 8 records, resumed from 16, and from
8 by 8, its next step 16 records; one of no ramp, at 32 records, resumed from 8 by 8 over 48, a step of which
ends at 32 and its next reads 24."""


@pytest.mark.parametrize("ramps", list(RAMP_RESUMES))
def test_a_ramped_run_resumed_under_another_ramp_restarts_or_is_refused(tmp_path, ramps):
    """A run of batches of 32 under a ramp or none, checkpointed at its first step, resumed under another ramp
    (`RAMP_RESUMES`): one no step of which ends at its position, or one a step of which does, whose next step
    reads other records than the run's would: a relaxed resume starts its data again and trains on to its
    steps, an exact one refuses the position as another plan's (`PlanChanged`, row 17437: the ramp's refusal
    was no plan's, which ended the relaxed resume too; row 17581: a ramp ending a step there resumed into its
    own steps, its plan stating none of them, and its review: a run of no ramp stated none, read as a position
    an earlier Dew saved); under its own, an exact resume trains on."""
    (x,) = records(0)

    def fit(ramp: tuple[int, int, int] | None, steps: int, data_resume: str):
        read = compile(Pipeline(Memory({"x": x})).shuffle(seed=1).repeat().batch(32), resume=data_resume)
        loader = read if ramp is None else ramped(read, Ramp(*ramp))
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(loader, steps=steps, log_every=1, checkpoint_every=1)

    saved, other = RAMP_RESUMES[ramps]
    fit(saved, 1, "relaxed")
    with pytest.raises(PlanChanged):
        fit(other, 3, "exact")
    assert int(fit(saved, 2, "exact").step) == 2
    assert int(fit(other, 3, "relaxed").step) == 3


def every(row) -> bool:
    """Every row kept: a filter, which reads an elastic read's order per share."""
    return True


def test_a_ramped_position_saved_before_plans_stated_its_steps_restarts_or_is_refused(tmp_path, monkeypatch):
    """A run of batches of 32 ramping from 8 records a step to 32 at once, checkpointed at its first step's 8
    records by a Dew before plans stated a ramp's steps (`RAMP_STEPS`), resumed under a ramp from 8 by 8, a
    step of which ends there, its next another: nothing the position holds states the ramp that saved it, so
    an exact resume is refused, under its own ramp too, and a relaxed one starts its data again and trains on
    to its steps (row 17581's review: it resumed into the other ramp's steps, on a warning)."""
    (x,) = records(0)

    def fit(ramp: tuple[int, int, int], steps: int, data_resume: str):
        read = compile(Pipeline(Memory({"x": x})).shuffle(seed=1).repeat().batch(32), resume=data_resume)
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(ramped(read, Ramp(*ramp)), steps=steps, log_every=1, checkpoint_every=1)

    with stating_no_ramp_steps(monkeypatch):
        fit((8, 24, 8), 1, "relaxed")
    for ramp in ((8, 8, 24), (8, 24, 8)):
        with pytest.raises(PlanChanged):
            fit(ramp, 3, "exact")
    assert int(fit((8, 8, 24), 3, "relaxed").step) == 3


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
    chain = Pipeline(source).shuffle(seed=1).repeat().batch(32)
    return RunConfig(data=chain, optim=OptimConfig(lr=PEAK), trainer=trainer(
        name="run", checkpoint_dir=str(directory), steps=steps, log_every=1, eval_every=None,
        checkpoint_every=1, batch_ramp=None if ramp is None else Ramp(*ramp), data_resume=data_resume,
        run_profile=None, accumulation=accumulation)).train(_ScalarPulled(), chain, name="run")


def ramp_facts(position: bytes) -> list[str]:
    """The steps of a batch ramp each plan the saved `position` holds states."""
    derived = [record(plan["derived"], "derived facts") for plan in _position.plans(position)]
    return [str(facts[RAMP_STEPS]) for facts in derived if RAMP_STEPS in facts]


def test_a_run_whose_ramp_is_removed_never_reads_on_as_an_unramped_one(tmp_path, monkeypatch):
    """A configured run saved under a ramp and resumed under none: a step whose position states the ramp is
    another plan's, which a relaxed resume starts the data again past and an exact one refuses; one saved
    before positions stated it, which reads as an unramped run's would, is refused in either mode from the
    run's record, before that is written over, also once this Dew has saved the step again with its position's
    bytes; under its ramp a relaxed resume trains on from either."""
    for name in ("stated", "unstated", "saved again"):
        corpus(tmp_path / name)
    configured(tmp_path / "stated", (8, 24, 8), 1, "relaxed")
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
    with pytest.raises(PlanChanged):
        configured(tmp_path / "stated", None, 2, "exact")
    assert int(configured(tmp_path / "stated", None, 2, "relaxed").step) == 2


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
        run = Trainer(_ScalarPulled(), OptimConfig(lr=PEAK), key=0, accumulation=2,
                      checkpoints=Checkpoints(str(directory)), advanced=TrainerAdvanced(data_resume=resume))
        chain = Pipeline(Files(str(where / "rows.parquet"), format="parquet")).shuffle(seed=1)
        data = compile(chain.repeat().batch(32), resume=resume)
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
    np.testing.assert_array_equal(np.asarray(resumed.variables["params"]["w"]),
                                  np.asarray(begun.variables["params"]["w"]))


@pytest.mark.distributed
def test_a_pool_refuses_a_resume_whose_ramp_one_share_alone_does_not_state(tmp_path):
    """Two processes resuming a run saved under a batch ramp with none, the second's position saying nothing
    of it: that process refuses it and its peer hears so, neither waiting on the other's admission of its
    data, the run's record as it was."""
    corpus(tmp_path / "runs")
    reports = run_pool("unstated_ramp", tmp_path / "pool", 2, run_dir=str(tmp_path / "runs"))
    assert [report["refused"] for report in reports] == ["PeerFailure", "PlanChanged"]
    assert all(report["record kept"] for report in reports)


def fitted(directory, chain: Pipeline, steps: int, data_resume: str, tier: type[Checkpoints] = Checkpoints,
           state=None):
    """A run of `Pulled` over `chain` to `steps`, saved in `directory` after each, resumed from its last or
    begun from `state`."""
    trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=tier(str(directory)),
                      advanced=TrainerAdvanced(data_resume=data_resume))
    return trainer.fit(compile(chain, resume=data_resume), steps=steps, log_every=1, checkpoint_every=1,
                       state=state)


def test_a_run_over_a_global_order_resumed_over_an_elastic_read_restarts_or_is_refused(tmp_path):
    """A run over a corpus's global order, checkpointed at its first step, resumed over the same corpus read
    elastically (`Pipeline.elastic`), with no ramp: its position is another lowering's, which a relaxed
    resume starts the data again past, training on to its steps, and an exact one refuses (`PlanChanged`,
    row 17475's review: the elastic read took the global position for a damaged share's)."""
    (x,) = records(0)
    fitted(tmp_path, Pipeline(Memory({"x": x})).repeat().batch(32), 1, "relaxed")
    elastic = Pipeline(Memory({"x": x})).repeat().filter(every, identity="every@1").batch(32).elastic()
    with pytest.raises(PlanChanged):
        fitted(tmp_path, elastic, 3, "exact")
    assert int(fitted(tmp_path, elastic, 3, "relaxed").step) == 3


@pytest.mark.parametrize(("earlier", "phased"), [("plan version", False), ("plan version", True),
                                                 ("staging", True)])
def test_a_run_an_earlier_dew_saved_restarts_its_data_or_is_refused(tmp_path, earlier, phased):
    """A run whose position an earlier Dew saved, under the plan version before this Dew's, which may hold
    less than a position holds now, or of phases it staged by the rule before this Dew's, under this Dew's
    version too: an exact resume refuses it by what differs, and a relaxed one goes on from its weights and
    step, its data started again at the phase its progress stands in, past a phase it finished: it lands where
    a run begun from that state over that phase's corpus alone does."""
    corpora = [Pipeline(Memory({"x": records(key)[0]}), name=f"corpus-{key}").repeat().batch(32)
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

    trained = fitted(tmp_path / "run", chain, 3, "relaxed")
    with pytest.raises(PlanChanged) as refused:
        fitted(tmp_path / "run", chain, 5, "exact", Earlier)
    assert refused.value.differs == (("stages",) if earlier == "staging" else ("version",))
    kept = fitted(tmp_path / "run", chain, 3, "relaxed", Earlier)
    np.testing.assert_array_equal(np.asarray(kept.variables["params"]["w"]),
                                  np.asarray(trained.variables["params"]["w"]))
    resumed = fitted(tmp_path / "run", chain, 5, "relaxed", Earlier)
    begun = fitted(tmp_path / "begun", corpora[phased], 5, "relaxed", state=trained)
    assert int(resumed.step) == int(begun.step) == 5
    np.testing.assert_array_equal(np.asarray(resumed.variables["params"]["w"]),
                                  np.asarray(begun.variables["params"]["w"]))


@pytest.mark.parametrize("saved", ["a ramp over an elastic read", "a per-share read", "arrays handed whole"])
def test_a_ramped_run_over_another_read_resumed_over_a_global_order_restarts_or_is_refused(tmp_path, saved):
    """A run whose position is another read's, checkpointed at its first step: its ramp's over an elastic read
    (`Pipeline.elastic`), a per-share read's own, its bare cursor (`read="streamed"`), or a run's handed its
    arrays whole, its count of steps (`dew.data.handed`), resumed with a ramp over the corpus's global order:
    its position is another lowering's, which a relaxed resume starts the data again past, training on to
    its steps, and an exact one refuses (`PlanChanged`, row 17437: the global ramp read the elastic one's
    position as a global count and refused it plainly; row 17579 and its review: it took a per-share read's,
    and a handed batch's count, for damaged bytes, a hard error a relaxed resume ended at too)."""
    (x,) = records(0)
    ramp = Ramp(start=8, increment=24, samples=8)

    def fit(loader, steps: int, data_resume: str):
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)),
                          advanced=TrainerAdvanced(data_resume=data_resume))
        return trainer.fit(loader, steps=steps, log_every=1, checkpoint_every=1)

    if saved == "a per-share read":
        fit(compile(Pipeline(Memory({"x": x})).repeat().batch(32), read="streamed"), 1, "relaxed")
    elif saved == "arrays handed whole":
        fit({"x": records(0, 32)[0]}, 1, "relaxed")
    else:
        elastic = Pipeline(Memory({"x": x})).repeat().filter(every, identity="every@1").batch(32).elastic()
        fit(ramped(compile(elastic, resume="relaxed"), ramp), 1, "relaxed")
    globally = Pipeline(Memory({"x": x})).repeat().batch(32)
    with pytest.raises(PlanChanged):
        fit(ramped(compile(globally, resume="exact"), ramp), 3, "exact")
    assert int(fit(ramped(compile(globally, resume="relaxed"), ramp), 3, "relaxed").step) == 3


def test_a_ramps_places_tell_apart_reads_its_restarts_opened_at_other_records():
    """Two positions of a batch ramp over an elastic read that differ only in the record a restart opened its
    read at (`Ramped.origin`), which the ramp restores two ways (`RampedStream.set_state`), are two places,
    as every field it restores by is (`_position.place`; row 17823: the origin was left out of the place, and
    positions so differing compared as one)."""
    (x,) = records(0)
    elastic = Pipeline(Memory({"x": x})).repeat().filter(every, identity="every@1").batch(32).elastic()
    reading = ramped(compile(elastic, resume="relaxed"), Ramp(start=8, increment=24, samples=8))
    with contextlib.closing(reading.train(DataPartition())) as stream:
        next(stream)
        saved = stream.get_state()
    read = _position.ramped(saved)
    assert read is not None
    restarted = _position.encode_ramped(dataclasses.replace(read, origin=read.origin + 8))
    assert _position.place(saved) == _position.place(_position.encode_ramped(read))
    assert _position.place(restarted) != _position.place(saved)


def test_a_ramp_handed_a_share_cursor_that_lost_its_plan_refuses_it_as_damaged():
    """A batch ramp over the corpus's global order, resuming relaxed, handed a per-share read's cursor
    (`read="streamed"`) that lost its plan (`dew_data_plan`), its counters' format and Grain iterator
    standing: the cursor is a Dew read's, read by its own decoder and refused as damaged, never taken for
    another lowering's position (`PlanChanged`), which a relaxed resume starts the data again past, as a
    custom reader's own cursor counting its reads is (row 17824: the damaged cursor was taken for a reader's
    own and silently discarded)."""
    (x,) = records(0)
    corpus = Pipeline(Memory({"x": x})).repeat().batch(32)
    with contextlib.closing(compile(corpus, read="streamed").train(DataPartition())) as saving:
        next(saving)
        cursor = json.loads(saving.get_state())
    del cursor["dew_data_plan"]
    ramp = ramped(compile(corpus, resume="relaxed"), Ramp(start=8, increment=24, samples=8))
    with contextlib.closing(ramp.train(DataPartition())) as resumed, pytest.raises(ValueError) as refused:
        resumed.set_state(json.dumps(cursor).encode())
    assert not isinstance(refused.value, PlanChanged), refused.value
    # A custom reader's own cursor, its progress and its child's position under the names a share's takes,
    # holds no mark of Dew's: another lowering's.
    custom = {"counters": 3, "iterator": {"offset": 7}}
    with contextlib.closing(ramp.train(DataPartition())) as resumed, pytest.raises(PlanChanged):
        resumed.set_state(json.dumps(custom).encode())
