"""How a resume treats its data (`TrainerConfig.data_resume`, docs/design/data.md, resuming data): relaxed,
the default, reads on where the saved plan makes the same rows and starts the data again where it differs,
named in the run's records, its state resuming either way; exact refuses the difference."""


import jax.numpy as jnp
import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet
import pytest
from recording import RecordingTracker
from test_run_budgets import PEAK, Pulled, records

from dew._records import record
from dew.config import RunConfig, TrainerConfig
from dew.data import Memory
from dew.data.compile import compile
from dew.data.dataset import Ramp
from dew.data.pipeline import Pipeline
from dew.data.plan import PlanChanged
from dew.data.ramp import ramped
from dew.data.sources import Files
from dew.optim import OptimConfig
from dew.training import Checkpoints, Cooldowns, Trainer

BATCH = 32


class _ScalarPulled(Pulled):
    """Module-level scalar `Pulled` objective recordable in `run.json` for Parquet-backed configured runs."""

    def fresh_variables(self, key, held):
        return {"params": {"w": jnp.zeros(())}}


def rows(seed: int = 0) -> Pipeline:
    return Pipeline(Memory({"x": records(seed)[0]}))


def every(row) -> bool:
    """Every row kept: a filter, which reads an elastic read's order per share."""
    return True


def trainer(directory, data_resume: str = "relaxed", *, objective=Pulled, tier=Checkpoints,
            **options) -> Trainer:
    return Trainer(objective(), OptimConfig(lr=PEAK), key=0, checkpoints=tier(str(directory)),
                   data_resume=data_resume, **options)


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
