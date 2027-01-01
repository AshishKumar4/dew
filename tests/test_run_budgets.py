"""A run's length as a count of examples, a pause partway through its budget, and a run whose data
runs out before its length."""

import contextlib
import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest
from resumed_support import resumed_pass

from dew.batch import EXAMPLES_CONSUMED
from dew.data import Memory
from dew.data.compile import compile
from dew.data.dataset import Closeable, DataPartition, Loader, Loading
from dew.data.pipeline import Pipeline
from dew.objectives import Aux, Objective
from dew.optim import Adam, Linear, OptimConfig
from dew.training import Checkpoints, Pause, Trainer

FEATURES = 4
RECORDS = 10
BATCH = 8
EXAMPLES = 41
"""Four passes over the records and one more record, which fill five batches and one of a single record:
three updates of two steps."""
ACCUMULATION = 2
PEAK = 0.2


class Pulled(Objective):
    """A weight pulled toward each batch's real rows: the mean over them and their coordinates of
    (w - x)^2, whose gradient over an update's window is 2 (w - the mean of its rows) / FEATURES."""

    def fresh_variables(self, key, held):
        return {"params": {"w": jnp.zeros(FEATURES)}}

    def loss(self, variables, batch, step):
        return self.row_mean(jnp.square(variables["params"]["w"] - batch["x"]), batch), Aux({})


def records(seed: int, count: int = RECORDS) -> tuple[np.ndarray]:
    """One draw of a corpus of unit normal rows."""
    return (np.random.default_rng(seed).normal(size=(count, FEATURES)).astype(np.float32),)


def chain(x: np.ndarray) -> Pipeline:
    return Pipeline(Memory({"x": x})).batch(BATCH)


def trainer(directory=None) -> Trainer:
    return Trainer(Pulled(), OptimConfig(optimizer=Adam(), schedule=Linear(peak_value=PEAK)), key=0,
                   accumulation=ACCUMULATION,
                   checkpoints=None if directory is None else Checkpoints(str(directory)))


@contextlib.contextmanager
def budget_reader(loader):
    stream = loader.train(DataPartition())
    try:
        yield stream
    finally:
        if isinstance(stream, Closeable):
            stream.close()


def test_each_completed_window_credits_its_source_documents_once():
    """An overlapping window defers its shared tokens; a gapped one takes the skipped tokens before it.
    Counts follow the last window using a token, not the size of the document read into the buffer."""
    chain = Pipeline(Memory([{"id": np.arange(a, b, dtype=np.int32)} for a, b in
                             ((0, 4), (4, 5), (5, 9), (9, 15))]))
    for stride, credits in ((2, [0, 1, 1, 0, 1, 0, 1]), (5, [0, 2, 1])):
        for read in ("memory", "streamed"):
            loader = compile(chain.windows(2, stride=stride, fields=("id",)).batch(1), read=read,
                             examples=4, loading=Loading(workers=0))
            with budget_reader(loader) as stream:
                got = [(np.asarray(batch["id"])[0].tolist(), int(np.sum(batch[EXAMPLES_CONSUMED])))
                       for batch in stream]
            assert got == [(list(range(i * stride, i * stride + 3)), credit)
                           for i, credit in enumerate(credits)]

    # A pack before the windows holds the marked documents eagerly. Its three-token windows each
    # end one example; the third gapped window owns the two ends at offsets eight and eleven.
    docs = Memory([{"id": np.arange(i, i + 3, dtype=np.int32)} for i in range(0, 15, 3)])
    chain = docs.pack(3, fields=("id",), bins=1).windows(2, stride=5, fields=("id",)).batch(1)
    loader = compile(chain, read="memory", examples=5, loading=Loading(workers=0))
    assert resumed_pass(loader, 3, [1], lambda batch: int(np.sum(batch[EXAMPLES_CONSUMED]))) == [1, 1, 2]


def test_an_examples_schedule_crosses_a_word_boundary_at_a_saved_update(tmp_path):
    """Each packed batch completes many examples. Scaling every count equally preserves the schedule."""
    from affine_run import Replaying

    from dew.state import Count, without_window

    (x,) = records(19, 4 * BATCH)

    class Packed(Replaying):
        def __next__(self):
            if self.position == 4:
                raise StopIteration
            return super().__next__()

    def run(scale, directory=None, stop=None):
        def batch_at(index):
            rows = np.zeros(BATCH, np.uint64)
            # The final two units were filtered after the last row. The stream's end credits them.
            rows[0] = (3, 1, 4, 1)[index] * scale
            return {"x": x[index * BATCH:(index + 1) * BATCH], EXAMPLES_CONSUMED: rows}

        bound = 11 * scale
        loader = Loader(train=lambda partition: Packed(batch_at), val=None, batch=BATCH, records=None,
                        examples=bound)
        return trainer(directory).fit(loader, examples=bound, log_every=1, stop=stop)

    unit = 1 << 30
    directory = tmp_path / "wide"
    paused = run(unit, directory, Pause(0.35))
    assert int(paused.step) == 2 and Count.host(paused.consumed) == 4 * unit
    resumed, plain = run(unit, directory), run(1)
    assert Count.host(resumed.consumed) == 11 * unit
    np.testing.assert_array_equal(resumed.variables["params"]["w"], plain.variables["params"]["w"])
    with Checkpoints(str(tmp_path / "scalar")) as saved:
        state = without_window(plain)
        saved.save(int(state.step), dataclasses.replace(state, consumed=jnp.int32(11)))
        saved.wait()
        read, _ = saved.restore(state)
        assert Count.host(read.consumed) == 11


def test_a_pause_at_its_budgets_end_completes_the_run_as_one_unpaused(tmp_path):
    """An examples run of three updates paused at its budget's end, Pause(1.0) and Pause(0.9), which rounds
    to its third, trains to its end as the run with no pause does, its losses and weight the same, with a
    checkpointer or none (row 15389). A fraction outside (0, 1] is refused, and so is one before the first
    update, Pause(0.1), which rounds to none."""
    (x,) = records(15389)
    unpaused = trainer().fit(chain(x), examples=EXAMPLES, log_every=1)
    for index, fraction in enumerate((1.0, 0.9)):
        for directory in (None, tmp_path / str(index)):
            state = trainer(directory).fit(chain(x), examples=EXAMPLES, log_every=1, stop=Pause(fraction))
            assert int(state.step) == int(unpaused.step)
            np.testing.assert_array_equal(np.asarray(state.variables["params"]["w"]),
                                          np.asarray(unpaused.variables["params"]["w"]))
    # A run of no steps paused at its whole pauses nowhere, as one of no pause (the review of row 15389).
    assert Pause(1.0).at(0, None, 1) == (None, None, None)
    for fraction in (0.0, 1.5):
        with pytest.raises(ValueError):
            Pause(fraction)
    with pytest.raises(ValueError):
        trainer(tmp_path / "early").fit(chain(x), examples=EXAMPLES, log_every=1, stop=Pause(0.1))
