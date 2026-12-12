"""A run's length as a count of examples, a pause partway through its budget, and a run whose data
runs out before its length."""

import collections
import contextlib
import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest
from recording import RecordingTracker
from reference_error import as_given

from dew.batch import EXAMPLES_CONSUMED, VALID_ROWS
from dew.data import Memory
from dew.data.compile import compile, fitted
from dew.data.dataset import Closeable, DataPartition, Loader, Loading
from dew.data.pipeline import ObjectiveData, Pipeline
from dew.distributed.batches import batch_signature
from dew.objectives import Aux, Objective
from dew.optim import Adam, Linear, OptimConfig
from dew.training import Checkpoints, Pause, Trainer, TrainerAdvanced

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


def records(seed: int) -> tuple[np.ndarray]:
    """The corpus of one draw: RECORDS rows of FEATURES coordinates from a unit normal."""
    return (np.random.default_rng(seed).normal(size=(RECORDS, FEATURES)).astype(np.float32),)


def chain(x: np.ndarray) -> Pipeline:
    return Pipeline(Memory({"x": x})).batch(BATCH)


@as_given
def descended(x):
    """The losses of each step and the weight after them, of Adam on `Pulled` over the first EXAMPLES
    records of `x` read in order, pass after pass, in batches of BATCH (the last holding the one
    record left) and updates of ACCUMULATION batches, at a rate falling linearly from PEAK to 0 over
    the updates, in `x`'s own dtype: the reference arm, and in float64 the truth. A step reports its
    batch's loss, and the step that closes an update the loss of the whole update's rows."""
    rows = x[np.arange(EXAMPLES) % RECORDS]
    batches = [rows[start:start + BATCH] for start in range(0, EXAMPLES, BATCH)]
    updates = len(batches) // ACCUMULATION
    w = first = second = jnp.zeros(FEATURES, x.dtype)
    losses = []
    for update in range(updates):
        window = batches[update * ACCUMULATION:(update + 1) * ACCUMULATION]
        held = jnp.concatenate(window)
        losses += [jnp.mean(jnp.square(w - batch)) for batch in window[:-1]]
        losses.append(jnp.mean(jnp.square(w - held)))
        gradient = 2 * jnp.sum(w - held, axis=0) / (len(held) * FEATURES)
        first, second = 0.9 * first + 0.1 * gradient, 0.999 * second + 0.001 * jnp.square(gradient)
        moved = (first / (1 - 0.9 ** (update + 1))) / (jnp.sqrt(second / (1 - 0.999 ** (update + 1))) + 1e-8)
        w = w - PEAK * (1 - update / updates) * moved
    return {"w": w, "loss": jnp.stack(losses)}


def trainer(directory=None, tracker=None) -> Trainer:
    return Trainer(Pulled(), OptimConfig(optimizer=Adam(), schedule=Linear(peak_value=PEAK)), key=0,
                   accumulation=ACCUMULATION, tracker=tracker,
                   checkpoints=None if directory is None else Checkpoints(str(directory)))


def losses(tracker: RecordingTracker) -> list[float]:
    return [scalars["train/loss"] for _, scalars in tracker.scalars if "train/loss" in scalars]


@as_given
def trained(x, directory=None, stops: tuple[Pause | None, ...] = (None,)):
    """The losses of every step and the final weight of an examples run over `x`, fitted once under
    each of `stops` in turn, each fit resuming the one before from `directory`."""
    stepped, state = [], None
    for stop in stops:
        tracker = RecordingTracker()
        state = trainer(directory, tracker).fit(chain(x), examples=EXAMPLES, log_every=1, stop=stop)
        stepped += losses(tracker)
    assert state is not None
    return {"w": np.asarray(state.variables["params"]["w"]), "loss": np.asarray(stepped)}


_LENGTHS = (3, 11, 5, 17, 2, 9, 4, 13, 6, 8, 3, 21)
"""Documents' lengths, several longer than a window, so a layout cuts them across two, three or more."""


def _pieces():
    """Documents of `_LENGTHS` tokens, each token unique: document `index`'s are `1000 * (index + 1)` on."""
    return [{"id": np.arange(length, dtype=np.int32) + 1000 * (index + 1)}
            for index, length in enumerate(_LENGTHS)]


_SPLIT = {
    "concat": (lambda chain: chain.pack(8, fields=("id",), policy="concat").shuffle(seed=1, window=4),
               "streamed"),
    "overlap": (lambda chain: chain.pack(8, fields=("id",), policy="concat", overlap=2)
                .shuffle(seed=2, window=3), "streamed"),
    "windows": (lambda chain: chain.windows(4, fields=("id",)).shuffle(seed=3, window=5), "streamed"),
    "strided": (lambda chain: chain.windows(4, stride=2, fields=("id",)).shuffle(seed=8, window=5),
                "streamed"),
    "twice": (lambda chain: chain.pack(8, fields=("id",), policy="concat").shuffle(seed=1, window=4)
              .shuffle(seed=5, window=3), "streamed"),
    "held": (lambda chain: chain.pack(8, fields=("id",), policy="concat").shuffle(seed=4), "memory"),
    "held windows": (lambda chain: chain.windows(4, stride=2, fields=("id",)).shuffle(seed=7), "memory"),
    "held twice": (lambda chain: chain.pack(8, fields=("id",), policy="concat").shuffle(seed=4)
                   .shuffle(seed=6, window=5), "memory"),
}
"""Layouts that cut documents across windows, each with a shuffle after it, or two: read as a stream, its
window shuffled, or by a memory read, which shuffles them all; windows `stride` apart overlap."""


def _drawn(loader, share, shares):
    """Each batch's tokens, each as often as the batch holds it, and the examples it consumes, as share
    `share` of `shares` reads them."""
    stream = loader.train(DataPartition(index=share, count=shares))
    read = []
    try:
        for batch in stream:
            real = np.asarray(batch.get(VALID_ROWS, np.ones(len(batch["id"]), bool)), bool)
            held = np.asarray(batch["id"])[real].ravel()
            tokens = collections.Counter(int(token) for token in held if token)
            read.append((tokens, int(np.sum(batch[EXAMPLES_CONSUMED]))))
    finally:
        if isinstance(stream, Closeable):
            stream.close()
    return read


def _kept(row):
    return row


POOLED = 3
"""The shares of the pools a bound in examples is dealt between, which the ten records' passes do not
split evenly."""


@dataclasses.dataclass(frozen=True)
class Pieced:
    """An objective's expansion of each record `id` into pieces of `lengths` tokens, each token `id`."""

    lengths: tuple[int, ...]
    identity = "pieced@1"

    def flat_map(self, element):
        return tuple({"text": np.full(length, int(element["id"]), np.int32)} for length in self.lengths)


@pytest.mark.parametrize("lengths", [(2, 5, 3), (2, 0, 5, 3)], ids=["pieces", "an-empty-piece"])
def test_an_example_first_fit_lays_apart_completes_in_the_window_emitted_after_its_every_piece(lengths):
    """A run bounded in examples whose objective makes pieces of 2, 5 and 3 tokens of each, packed first-fit
    into two windows of 5 at a time: the first window holds the first and last pieces, the second the 5, so
    an example completes in the batch that holds its second window, not its first, which holds its last
    piece; each batch, one window, consumes the examples whose every piece it and the batches before hold
    (row 5713). A piece of no tokens, laid nowhere, changes none of it."""
    from dew.batch import EXAMPLES_CONSUMED
    from dew.data.pipeline import Pack

    chain = Pipeline(Memory({"id": np.arange(1, 7, dtype=np.int32)}))
    objective = ObjectiveData(train=(Pieced(lengths),), pack=Pack(5, fields=("text",), bins=2))
    for read in ("streamed", "memory"):
        loader = compile(chain.batch(1), read=read, objective=objective, examples=6,
                         loading=Loading(workers=0))
        seen: collections.Counter[int] = collections.Counter()
        counted, total = set(), 0
        stream = loader.train(DataPartition())
        try:
            for batch in stream:
                held = np.asarray(batch["text"])
                # The documents each window holds, numbered from 1 (a window of one states none: its tokens).
                laid = batch["text_coordinates"].segments
                segments = (held > 0).astype(np.int32) if laid is None else np.asarray(laid)
                for segment in set(segments[segments > 0].tolist()):
                    seen[int(held[segments == segment][0])] += 1
                done = {example for example, pieces in seen.items() if pieces == 3} - counted
                assert int(np.sum(batch[EXAMPLES_CONSUMED])) == len(done), (seen, counted)
                counted |= done
                total += len(done)
        finally:
            if isinstance(stream, Closeable):
                stream.close()
        assert total == 6


def test_each_completed_window_credits_its_source_documents_once():
    """An overlapping window defers its shared tokens; a gapped one takes the skipped tokens before it.
    Counts follow the last window using a token, not the size of the document read into the buffer."""
    chain = Pipeline(Memory([{"id": np.arange(a, b, dtype=np.int32)} for a, b in
                             ((0, 4), (4, 5), (5, 9), (9, 15))]))
    for stride, credits in ((2, [0, 1, 1, 0, 1, 0, 1]), (5, [0, 2, 1])):
        for read in ("memory", "streamed"):
            loader = compile(chain.windows(2, stride=stride, fields=("id",)).batch(1), read=read,
                             examples=4, loading=Loading(workers=0))
            with contextlib.closing(loader.train(DataPartition())) as stream:
                got = [(np.asarray(batch["id"])[0].tolist(), int(np.sum(batch[EXAMPLES_CONSUMED])))
                       for batch in stream]
            assert got == [(list(range(i * stride, i * stride + 3)), credit)
                           for i, credit in enumerate(credits)]


@dataclasses.dataclass(frozen=True)
class Repeated:
    """An objective's expansion of each record into `id % 3 + 1` copies of its row, read after the bound;
    a frozen record, so a resumed run knows it for the step it saved."""

    def flat_map(self, element):
        return tuple({"x": element["x"]} for _ in range(int(element["id"]) % 3 + 1))


CLOCKED_RECORDS = 18
"""A clocked run's records: their 36 rows fill five batches, two updates of two and a last window of one."""
CLOCKED_END = PEAK / 4
"""Where a clocked run's rate ends, so its last update moves the weight too."""


def clocked_chain(x) -> Pipeline:
    """CLOCKED_RECORDS records of `x` beside their ids, read in order as a stream, in batches of BATCH
    rows."""
    ids = np.arange(1, CLOCKED_RECORDS + 1, dtype=np.int32)
    return Pipeline(Memory({"x": x, "id": ids})).read("streamed").batch(BATCH)


class DrawingFurther:
    """A rollout that draws one batch past its step's (`draws_further`) and makes its step of that one,
    or of the step's where the stream has run out, each its rows as host code reads them (`local_rows`)."""

    draws_further = True

    def __call__(self, state, batch, key, further, *, objective):
        from dew.nn.inputs import local_rows

        drawn = further()
        return {name: local_rows(column) for name, column in (batch if drawn is None else drawn).items()}


def test_a_window_the_previous_format_saved_restores_the_occupancy_its_contents_hold():
    """The previous checkpoint format saved a window with no occupancy of its own (`Accumulation.fill`),
    and saved it whole wherever the clock was off a window's boundary, an emptied one too: restored, its
    occupancy is its clock's place in its window where it holds a microbatch (three of four after three
    steps), and none where a shortened commit emptied it, at five accepted microbatches all the same. A
    window an earlier Dew saved summing each parameter's own gradient, where the step's sums a looped
    block's handed copies' stacked partials (`Accumulation.sums`), is laid out anew where empty and refused
    where part-filled (`state.kept_window`)."""
    import jax
    import optax

    from dew.checkpoints import _held_occupancy
    from dew.state import kept_window

    x = np.random.default_rng(0).normal(size=(9 * BATCH, FEATURES)).astype(np.float32)

    def fitted(**fit):
        return Trainer(Pulled(), optax.sgd(0.1), key=0, accumulation=4).fit(
            Pipeline(Memory({"x": x})).read("streamed").batch(BATCH), log_every=1, **fit)

    def unsaved(state):
        return state.with_window(dataclasses.replace(state.window, fill=None))

    def stacked(window):
        return dataclasses.replace(window, gradient=jax.tree.map(
            lambda leaf: jax.ShapeDtypeStruct((2, *leaf.shape), leaf.dtype), window.gradient))

    placed = jax.ShapeDtypeStruct((), np.int32)
    three, shortened = fitted(steps=3), fitted(examples=5 * BATCH)
    assert int(_held_occupancy(unsaved(three), placed)) == 3
    assert int(shortened.microstep) == 5 and int(_held_occupancy(unsaved(shortened), placed)) == 0
    assert not kept_window(shortened.window, stacked(shortened.window), read=True)
    with pytest.raises(ValueError):
        kept_window(three.window, stacked(three.window), read=True)


class Placed(Pulled):
    """`Pulled`, keeping the fields of every batch the trainer places for its step, as it reads each placed
    batch's row geometry (`Objective.row_tokens`)."""

    def __init__(self):
        super().__init__()
        self.fields: list[frozenset[str]] = []

    def row_tokens(self, batch):
        self.fields.append(frozenset(batch))
        return super().row_tokens(batch)


class Signed(Pulled):
    """`Pulled`, keeping the signature of each batch the trainer hands a step (`batch_signature`), as it
    reads each one's row geometry (`Objective.row_tokens`)."""

    def __init__(self):
        super().__init__()
        self.signed: list = []

    def row_tokens(self, batch):
        self.signed.append(batch_signature(batch))
        return super().row_tokens(batch)


def test_a_clocked_runs_cooldown_and_its_step_compiled_ahead_take_its_batches_as_its_fit_does():
    """Every step a clocked run compiles takes its batches marked whether they close their window
    (`closes_window`): its cooldown branch steps on batches of the signature its fit's are, and compiles
    no program of its own (the run's compile count unchanged through the branch), and a step compiled
    ahead for the run (`step_batch`) is handed a batch of that one signature, so the run takes the saved
    program as its own (rows 2527, 2434)."""
    from dew.training import Cooldowns
    from dew.training.ahead import first_step_batch, step_batch

    (x,) = clocked_records(0)
    optim = OptimConfig(optimizer=Adam(), schedule=Linear(peak_value=PEAK, end_value=CLOCKED_END))
    signed, tracker = Signed(), RecordingTracker()
    # A cooldown branch is scored by the run's validation, which reads the corpus's first batch.
    held = Pipeline(Memory({"x": x[:BATCH]})).batch(BATCH)
    Trainer(signed, optim, key=0, tracker=tracker).fit(
        clocked_chain(x), examples=CLOCKED_RECORDS, log_every=1, validation=held,
        cooldowns=Cooldowns(at=("50%",), length=1))
    assert len(signed.signed) > 1 and all(signature == signed.signed[0] for signature in signed.signed)
    logged = [scalars["train/compiles"] for _, scalars in tracker.scalars if "train/compiles" in scalars]
    assert logged and logged[0] == logged[-1]
    trainer = Trainer(Pulled(), optim, key=0)
    loader, _ = fitted(clocked_chain(x), None, objective=Pulled().data(), examples=CLOCKED_RECORDS)
    first = first_step_batch(trainer, loader, None, CLOCKED_RECORDS)
    assert batch_signature(step_batch(trainer, first)) == signed.signed[0]


def clocked_records(seed: int) -> tuple[np.ndarray]:
    """A clocked run's corpus of one draw: CLOCKED_RECORDS rows of FEATURES coordinates, unit normals."""
    return (np.random.default_rng(seed).normal(size=(CLOCKED_RECORDS, FEATURES)).astype(np.float32),)


@dataclasses.dataclass(frozen=True)
class Encoded:
    """A random step that encodes a record's `size` as that many tokens of `text` and up to `most` more, the
    fewest it makes of a record its size (`Shortest`): its records hold no `text` before it, as a decision
    row holds no tokens before its layout's encoding."""

    most: int = 3

    def __call__(self, row, rng):
        return {"text": np.zeros(int(row["size"]) + int(rng.integers(0, self.most + 1)), np.int32)}

    def shortest(self, row, field):
        return int(row["size"])


@dataclasses.dataclass(frozen=True)
class Unstated:
    """`Encoded`'s draw, stating no floor."""

    def __call__(self, row, rng):
        return Encoded()(row, rng)


def test_a_token_budget_reached_inside_a_split_step_keeps_the_window_its_later_parts_opened():
    """A step read in two microbatches whose first step's first part is rejected: the second step's first
    part commits the window its second part opened, reaching a budget of one token, and its second part
    opens the next. The run ends with that step and keeps the window its second part opened, its row
    pooled, so a continuation reads on exactly (training.md §4, row 6143's option 1; row 10982: a drop lost
    those rows silently)."""
    import jax
    import optax
    from affine_run import Replaying
    from test_trainer import Targeted

    from dew.state import occupied

    class TokenTargeted(Targeted):
        """`Targeted`, each row one valid target token."""

        counts_tokens = True

        def scored_tokens(self, batch):
            return jnp.ones(jnp.shape(batch["target"]), jnp.int32)

    rows = 2 * jax.device_count()
    targets = [(1e20, 1.0), (3.0, 5.0), (7.0, 9.0)]

    def batch_at(at: int):
        first, second = targets[min(at, len(targets) - 1)]
        return {"target": np.asarray([first, second] * (rows // 2), np.float32)}

    trainer = Trainer(TokenTargeted(), optax.sgd(0.0), key=jax.random.key(0), split=2,
                      advanced=TrainerAdvanced(dynamic_scale=True))
    loader = Loader(train=lambda partition: Replaying(batch_at), val=None, batch=rows, records=None)
    state = trainer.fit(loader, tokens=1, log_every=1)
    assert int(state.step) == 2 and int(state.updates) == 1
    assert state.window is not None and occupied(state.window) == 1 and int(state.microstep) == 3


def test_a_pause_at_its_budgets_end_completes_the_run_as_one_unpaused(tmp_path):
    """An examples run of three updates paused at its budget's end, Pause(1.0) and Pause(0.9), which rounds
    to its third, trains to its end as the run with no pause does, its losses and weight the same, with a
    checkpointer or none (row 15389). A fraction outside (0, 1] is refused, and so is one before the first
    update, Pause(0.1), which rounds to none."""
    x = np.random.default_rng(15389).normal(size=(RECORDS, FEATURES)).astype(np.float32)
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
