"""How a resume treats its data (`TrainerConfig.data_resume`, docs/design/data.md, resuming data): relaxed,
the default, reads on where the saved plan makes the same rows and starts the data again where it differs,
named in the run's records, its state resuming either way; exact refuses the difference."""

import dataclasses
import os
from pathlib import Path

import numpy as np
import pytest
from data_support import Fetched
from recording import RecordingTracker
from test_run_budgets import BATCH, PEAK, Pulled, records

from dew.data import Memory, Phase, Steps
from dew.data.pipeline import Pipeline
from dew.optim import OptimConfig
from dew.telemetry.records import DataRestarted, FitStarted
from dew.training import Checkpoints, Trainer, TrainerAdvanced


def _fit(directory, seed: int, steps: int, *, data_resume: str = "relaxed"):
    """`Pulled` trained over a shuffle of seed `seed` of one corpus to `steps`, checkpointed in `directory`
    at every step, and what its run reported."""
    (x,) = records(0)
    chain = Pipeline(Memory({"x": x})).shuffle(seed=seed).repeat().batch(BATCH)
    tracker = RecordingTracker()
    trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0,
                      checkpoints=Checkpoints(str(directory)), tracker=tracker,
                      advanced=TrainerAdvanced(data_resume=data_resume))
    state = trainer.fit(chain, steps=steps, log_every=1, checkpoint_every=1)
    return state, tracker


def _reported(tracker, kind) -> list:
    return [value for _, value in tracker.artifacts if isinstance(value, kind)]


def test_a_relaxed_resume_whose_data_changed_starts_the_data_again_and_resumes_its_state(tmp_path):
    """A run resumed relaxed over its data shuffled by another seed starts its data again, the run's record
    naming the order's seed (`DataRestarted`), while its step and optimizer resume: it trains on from the
    step it saved, from the weights it saved, so it ends elsewhere than a fresh run of the new data."""
    _fit(tmp_path, seed=1, steps=2)
    resumed, tracker = _fit(tmp_path, seed=2, steps=4)
    (started,) = _reported(tracker, FitStarted)
    (restarted,) = _reported(tracker, DataRestarted)
    assert started.start_step == 2 and int(resumed.step) == 4
    assert restarted.step == 2 and any(name.startswith("order.") for name in restarted.differs)
    fresh, _ = _fit(tmp_path / "fresh", seed=2, steps=4)
    assert not np.array_equal(resumed.variables["params"]["w"], fresh.variables["params"]["w"])


def test_an_exact_resume_whose_data_changed_is_refused(tmp_path):
    """The same resume, exact, is refused before it trains a step."""
    _fit(tmp_path, seed=1, steps=2)
    with pytest.raises(ValueError):
        _fit(tmp_path, seed=2, steps=4, data_resume="exact")


def test_a_step_compiled_ahead_over_a_resume_whose_data_changed_starts_as_its_run_does(tmp_path):
    """The batch a step compiled ahead, or an offline view, starts a resumed run on (`first_step_batch`) is
    the one its run starts on: over data shuffled by another seed, resumed relaxed, the new order's first
    batch, as the run starts its data again; resumed exactly, refused, as the run is."""
    from dew.data.compile import compile
    from dew.training.ahead import first_step_batch

    _fit(tmp_path, seed=1, steps=2)
    (x,) = records(0)

    def first(directory, data_resume: str):
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0,
                          advanced=TrainerAdvanced(data_resume=data_resume),
                          checkpoints=None if directory is None else Checkpoints(str(directory)))
        loader = compile(Pipeline(Memory({"x": x})).shuffle(seed=2).repeat().batch(BATCH))
        return first_step_batch(trainer, loader, steps=4)

    np.testing.assert_array_equal(first(tmp_path, "relaxed")["x"], first(None, "relaxed")["x"])
    with pytest.raises(ValueError):
        first(tmp_path, "exact")

def test_a_step_compiled_ahead_over_a_resume_opens_its_shares_stream_once(tmp_path):
    """The batch a step compiled ahead of a resume starts on (`first_step_batch`) is read from its share's
    training stream opened once, its data resume decided, its position restored and its first batch read
    on that one stream (`dew.training._fit.resumed_first`), where a read to decide the resume and another
    to read the batch each opened and restored it (product audit, 2026-12-03): the batch the run reads on
    to, its third over unchanged data resumed at step 2, and over data shuffled otherwise the new order's
    first, as the run starts its data again."""
    from dew.data.compile import compile
    from dew.training.ahead import first_step_batch

    _fit(tmp_path, seed=1, steps=2)
    (x,) = records(0)
    for seed, at in ((1, 2), (2, 0)):
        loader, opened = compile(Pipeline(Memory({"x": x})).shuffle(seed=seed).repeat().batch(BATCH)), []

        def train(partition, loader=loader, opened=opened):
            opened.append(partition)
            return loader.train(partition)

        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, checkpoints=Checkpoints(str(tmp_path)))
        batch = first_step_batch(trainer, dataclasses.replace(loader, train=train), steps=4)
        assert len(opened) == 1, opened
        stream = loader.train(opened[0])
        for _ in range(at):
            next(stream)
        np.testing.assert_array_equal(batch["x"], next(stream)["x"])


def test_a_resume_whose_data_is_unchanged_reads_on_and_records_no_restart(tmp_path):
    """A relaxed resume of unchanged data reads on from its saved position, as an exact one does: the same
    weight as a run trained to the end without stopping, and no restart reported."""
    _fit(tmp_path, seed=1, steps=2)
    resumed, tracker = _fit(tmp_path, seed=1, steps=4)
    whole, _ = _fit(tmp_path / "whole", seed=1, steps=4)
    assert not _reported(tracker, DataRestarted)
    np.testing.assert_array_equal(resumed.variables["params"]["w"], whole.variables["params"]["w"])


def test_a_run_refuses_a_loader_compiled_to_resume_otherwise():
    """A loader compiled already resumes as it was compiled to (`compile(..., resume=)`), so a run that
    resumes its data otherwise is refused before it trains, and one of the same mode trains."""
    from dew.data.compile import compile

    (x,) = records(0)
    chain = Pipeline(Memory({"x": x})).shuffle(seed=1).repeat().batch(BATCH)
    for data_resume, compiled in (("relaxed", "exact"), ("exact", "relaxed")):
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0,
                          advanced=TrainerAdvanced(data_resume=data_resume))
        with pytest.raises(ValueError):
            trainer.fit(compile(chain, resume=compiled), steps=1)
    trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0, advanced=TrainerAdvanced(data_resume="exact"))
    assert int(trainer.fit(compile(chain, resume="exact"), steps=1).step) == 1


def test_an_exact_resume_of_volatile_data_is_refused_and_a_relaxed_one_reads_on():
    """A position over a volatile step is refused an exact resume, naming its volatility, whose fetched
    outcomes may change the row read next (row 9012: it was warned of and read on); a relaxed one reads
    on."""
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition, Loading
    from dew.data.plan import PlanChanged

    (x,) = records(0)
    chain = Pipeline(Memory({"x": x}), name="xs").map(Fetched(), identity="fetched@1").repeat().batch(BATCH)
    for resume in ("exact", "relaxed"):
        loader = compile(chain, read="streamed", loading=Loading(workers=0), resume=resume)
        stream = loader.train(DataPartition())
        next(stream)
        saved = stream.get_state()
        stream.close()
        resumed = loader.train(DataPartition())
        try:
            if resume == "exact":
                with pytest.raises(PlanChanged) as refused:
                    resumed.set_state(saved)
                assert "volatile" in refused.value.differs
            else:
                resumed.set_state(saved)
                next(resumed)
        finally:
            resumed.close()


def test_a_position_read_by_other_rules_names_every_one():
    """A position whose plan read by two rules this Dew reads otherwise is refused naming both
    (`PlanChanged.differs`), which a relaxed run's restart records."""
    import json

    from dew.data.compile import compile
    from dew.data.dataset import DataPartition, Loading
    from dew.data.pipeline import mix
    from dew.data.plan import PlanChanged

    def corpus(name, tag):
        return Pipeline(Memory({"x": np.full((16, 1), tag, np.float32)}, shard_rows=4), name=name).repeat()

    chain = mix([corpus("a", 1), corpus("b", 2)], seed=4).shuffle(seed=3, window=4).batch(2)
    loader = compile(chain, read="streamed", loading=Loading(workers=0))
    stream = loader.train(DataPartition())
    next(stream)
    decoded = json.loads(stream.get_state())
    stream.close()
    decoded["dew_data_plan"]["rules"].update(mix="another-schedule", shuffle="another-key")
    resumed = loader.train(DataPartition())
    try:
        with pytest.raises(PlanChanged) as refused:
            resumed.set_state(json.dumps(decoded).encode())
    finally:
        resumed.close()
    assert {"rules.mix", "rules.shuffle"} <= set(refused.value.differs)


def _phased(seed: int, batch: int = 8):
    """Two phases of `batch`-row batches: corpus `a` for three steps, then a mix of `b` and `c` shuffled by
    `seed`, read on; each record's id names its corpus."""
    from dew.data.pipeline import mix, phases

    def corpus(tag: int):
        x = np.random.default_rng(tag).normal(size=(32, 4)).astype(np.float32)
        return Pipeline(Memory({"x": x, "id": np.arange(tag * 100, tag * 100 + 32, dtype=np.int32)}),
                        name=str(tag))

    later = mix([corpus(2).repeat(), corpus(3).repeat()], seed=seed)
    return phases(Phase(corpus(1).repeat().batch(batch), Steps(3)), Phase(later.batch(batch)))


def _phased_fit(directory, seed: int, steps: int, batch: int = 8):
    tracker = RecordingTracker()
    trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0,
                      checkpoints=Checkpoints(str(directory)), tracker=tracker)
    return trainer.fit(_phased(seed, batch), steps=steps, log_every=1, checkpoint_every=1), tracker


def test_a_phased_run_resumed_relaxed_after_a_changed_mix_opens_its_phase_at_its_start(tmp_path):
    """A phased run saved two steps into its second phase, resumed relaxed with that phase's mix seeded
    otherwise, starts its data again where its progress stands: its first phase kept as completed at the
    records it ended at, its second phase's new order opened at its own start, every boundary on the run's
    record count (the position's `origin`), and its state resumed; the position it saves reads on there."""
    import json

    from dew.data.compile import compile
    from dew.data.dataset import DataPartition

    _phased_fit(tmp_path, seed=1, steps=5)
    resumed, tracker = _phased_fit(tmp_path, seed=2, steps=6)
    (restarted,) = _reported(tracker, DataRestarted)
    assert restarted.step == 5 and int(resumed.step) == 6
    with Checkpoints(str(tmp_path)) as checkpoints:
        saved = checkpoints.position(6, DataPartition())
    held = json.loads(saved)["dew_global_position"]
    # Three steps of the first phase, two of the second before the restart, one after it.
    assert (held["records"], held["completed"][0][1], held["origin"]) == (48, 24, 16)
    fresh = compile(_phased(2)).train(DataPartition())
    try:
        ids = [np.asarray(next(fresh)["id"]) for _ in range(5)]
    finally:
        fresh.close()
    stream = compile(_phased(2)).train(DataPartition())
    try:
        stream.set_state(saved)
        # Its second phase's new order from its start: the step after the restart read its first batch.
        assert np.array_equal(np.asarray(next(stream)["id"]), ids[4])
    finally:
        stream.close()


def test_a_run_bounded_in_examples_resumed_relaxed_after_its_data_changed_ends_at_its_bound(tmp_path):
    """A run bounded in examples that counts no steps ahead (`clocked_fit`), paused halfway and resumed
    relaxed over other records, starts its data again and ends at the step its own count of consumed
    examples reaches its bound, that step's rows all trained."""
    from test_run_budgets import CLOCKED_RECORDS, clocked_fit, clocked_records

    from dew.training import Pause

    paused, _ = clocked_fit(clocked_records(0)[0], 1, directory=tmp_path, stop=Pause(0.5))
    assert 0 < int(paused.consumed) < CLOCKED_RECORDS
    ended, tracker = clocked_fit(clocked_records(1)[0], 1, directory=tmp_path)
    assert _reported(tracker, DataRestarted)
    # Its last batch trained whole: the count it ends at reaches the bound, past it by part of that batch.
    assert CLOCKED_RECORDS <= int(ended.consumed) < CLOCKED_RECORDS + BATCH


def test_a_phased_run_resumed_relaxed_with_other_batches_keeps_its_phases_at_their_steps(tmp_path):
    """Phases on the step clock switch at the steps they name: a run saved at step 4, in its second phase,
    resumed relaxed with batches of 16 rows where it read 8, places its progress by its step in the new
    batches: its first phase completed at 3 steps of 16 rows, its second opened at its own start one step
    in, and the position it saves a step later reads on there."""
    import json

    from dew.data.dataset import DataPartition

    _phased_fit(tmp_path, seed=1, steps=4)
    resumed, tracker = _phased_fit(tmp_path, seed=1, steps=5, batch=16)
    assert _reported(tracker, DataRestarted) and int(resumed.step) == 5
    with Checkpoints(str(tmp_path)) as checkpoints:
        held = json.loads(checkpoints.position(5, DataPartition()))["dew_global_position"]
    assert (held["records"], held["completed"][0][1], held["origin"]) == (80, 48, 16)



@dataclasses.dataclass(frozen=True)
class Marking:
    """A record step that leaves a file in `directory` named by the process that ran it: a loading
    worker's, where one reads the chain."""

    directory: str

    def __call__(self, row):
        Path(self.directory, str(os.getpid())).touch()
        return row


def test_a_resumed_run_refused_by_its_saved_plan_starts_no_loading_worker(tmp_path):
    """A run read by a loading worker, resumed exactly over a chain shuffled by another seed than its saved
    position's, is refused before its reader starts any loading (data.md §10): its fresh position is asked
    first (`resumed_on`), which opens the reader and starts none of its workers, so no worker of the refused
    run reads a record. The fresh position started the reader's prefetch, every loading worker, before the
    refusal (spec alignment 2026-11-15, data.md's fifth finding; train 899's review: through the run's own
    resume)."""
    from dew._position import PlanChanged
    from dew.data.dataset import Loading

    (x,) = records(0)

    def fit(seed: int, marks: Path, steps: int):
        marks.mkdir()
        chain = (Pipeline(Memory({"x": x}, shard_rows=8)).map(Marking(str(marks)), identity="marking@1")
                 .shuffle(seed=seed, window=8).repeat().batch(BATCH).loading(Loading(workers=1)))
        trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0,
                          checkpoints=Checkpoints(str(tmp_path / "run")),
                          advanced=TrainerAdvanced(data_resume="exact"))
        return trainer.fit(chain.read("streamed"), steps=steps, log_every=1, checkpoint_every=1)

    def workers(marks: Path) -> set[str]:
        # The processes other than this one that ran the step: the run's loading workers.
        return {path.name for path in marks.iterdir()} - {str(os.getpid())}

    fit(0, tmp_path / "first", steps=2)
    assert workers(tmp_path / "first")
    with pytest.raises(PlanChanged):
        fit(1, tmp_path / "refused", steps=4)
    assert not workers(tmp_path / "refused")


def _positioned(directory: Path, shard_bytes: int, steps: int, *, data_resume: str = "relaxed"):
    """`Pulled` trained over a JSONL store of 256 rows read as a stream that numbers its rows (its store cut
    into fixed ranges of about `shard_bytes` each, `Files.positioned_manifest`), checkpointed in `directory`
    at every step, and what its run reported."""
    import json

    from test_run_budgets import FEATURES

    from dew.data import Files

    rows = directory.parent / "rows.jsonl"
    if not rows.exists():
        drawn = np.random.default_rng(0).normal(size=(256, FEATURES)).astype(np.float32)
        rows.write_text("".join(json.dumps({"x": row.tolist()}) + "\n" for row in drawn))
    files = Files(str(rows), shard_bytes=shard_bytes)
    files.provision()
    chain = Pipeline(files).map_with_index(_kept, identity="kept@1").read("streamed").repeat().batch(BATCH)
    tracker = RecordingTracker()
    trainer = Trainer(Pulled(), OptimConfig(lr=PEAK), key=0,
                      checkpoints=Checkpoints(str(directory)), tracker=tracker,
                      advanced=TrainerAdvanced(data_resume=data_resume))
    return trainer.fit(chain, steps=steps, log_every=1, checkpoint_every=1), tracker


def _kept(index, row):
    """A row as it is, its index read: what makes a stream number its rows."""
    del index
    return {"x": np.asarray(row["x"], np.float32)}


def test_a_positioned_stream_resumed_over_its_store_cut_otherwise_starts_again_relaxed_and_is_refused_exact(
        tmp_path):
    """A stream that numbers its rows saved over its store's fixed ranges, resumed over the same rows cut into
    other ranges (a single record each, as an earlier Dew's cut differed, train 1192's review of row 11637),
    reads none of its saved shards: resumed relaxed it starts its data again, named in its records by its
    shards (`DataRestarted`), its state resuming; resumed exactly it is refused for its shards before it
    trains (`PlanChanged`)."""
    from dew._position import PlanChanged

    _positioned(tmp_path / "run", 64 * 2**20, 2)
    resumed, tracker = _positioned(tmp_path / "run", 1, 4)
    (restarted,) = _reported(tracker, DataRestarted)
    assert restarted.step == 2 and int(resumed.step) == 4
    assert any(name.endswith("/shards") for name in restarted.differs), restarted.differs
    _positioned(tmp_path / "exact", 64 * 2**20, 2)
    with pytest.raises(PlanChanged) as refused:
        _positioned(tmp_path / "exact", 1, 4, data_resume="exact")
    assert any(name.endswith("/shards") for name in refused.value.differs), refused.value.differs
