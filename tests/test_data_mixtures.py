"""Weighted corpora, packed windows, phases and the batch ramp: which records does global step k read? The
answer does not change when a run is killed and resumed, on another number of processes, or as its batch
grows. A pool of processes is its shares here (`DataPartition`); tests/test_multiprocess.py runs the same
claims in real processes."""

import collections
import contextlib
import itertools
import json
from pathlib import Path

import grain.python as pygrain
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import FEATURES, Affine
from recording import RecordingTracker, finite
from resumed_support import positioned
from token_support import write_token_corpus

from dew import _position
from dew.config import RunConfig, TrainerConfig
from dew.data import Files, Loading, Memory, Phase, Steps, Tokens, phases, presets
from dew.data.compile import compile, held
from dew.data.dataset import DataPartition, Loader, PhasedStream
from dew.data.pipeline import Pipeline, mix
from dew.data.sources import TokenFiles
from dew.objectives.base import Aux, Objective
from dew.optim import AdamW, OptimConfig
from dew.training import Checkpoints, Layout, MeshSpec, Trainer

READ = Loading(workers=0, threads=1, read_buffer=8, worker_buffer=1)
ONE = DataPartition()
READS = pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])


class Indexed:
    """Records that say which corpus and which record they are."""

    def __init__(self, tag: int, records: int):
        self.tag, self.records = tag, records

    def __repr__(self) -> str:
        return f"Indexed(tag={self.tag}, records={self.records})"

    def __len__(self) -> int:
        return self.records

    def __getitem__(self, index: int) -> dict:
        if not 0 <= index < self.records:
            raise IndexError(index)
        return {"id": np.int32(self.tag * 1000 + index)}


def corpus(tag: int, records: int, name: str | None = None) -> Pipeline:
    """The `tag`th corpus, its record `i` of id `1000 tag + i`."""
    return Pipeline(Memory(Indexed(tag, records)), name=name)


def ids(batches) -> list[list[int]]:
    """The record ids of each batch, in row order."""
    return [np.asarray(batch["id"]).tolist() for batch in batches]


def taken(stream, batches: int) -> list[list[int]]:
    return ids(itertools.islice(stream, batches))


def flat(steps) -> list:
    return list(itertools.chain.from_iterable(steps))


def of(tag: int, values) -> list[int]:
    """The places in corpus `tag` of its records among the ids `values`, in order."""
    return [value % 1000 for value in values if value // 1000 == tag]


def loaded(chain: Pipeline, read: str = "memory", **settings) -> Loader:
    return compile(chain, read=read, loading=READ, **settings)


def read_of(chain: Pipeline, batches: int, read: str = "memory", state: bytes | None = None,
            rows=ids, **settings) -> list:
    """The first `batches` steps of a training read of `chain`, from the position `state` where given."""
    with positioned(loaded(chain, read, **settings).train, state=state) as stream:
        return rows(itertools.islice(stream, batches))


def pooled(build, processes: int, batches: int, state: bytes | None = None, rows=ids) -> list:
    """The global batches a pool of `processes` reads, each row where the share that holds it put it: share p
    owns rows p, p + n, ... of a step. `build` opens the stream a share reads."""
    shards = []
    for index in range(processes):
        with positioned(build, DataPartition(index, processes), state=state) as stream:
            shards.append(rows(itertools.islice(stream, batches)))
    return [flat(zip(*step, strict=True)) for step in zip(*shards, strict=True)]


def cursor(build, batches: int, partition: DataPartition = ONE) -> bytes:
    with contextlib.closing(build(partition)) as stream:
        collections.deque(itertools.islice(stream, batches), maxlen=0)
        return stream.get_state()


# --- weighted mixtures ---------------------------------------------------------------


def two_corpora(weights=(0.75, 0.25), seed: int = 0) -> Pipeline:
    """Forty wiki and eight code records, each reshuffled every epoch and cycled, mixed at `weights`."""
    return mix([corpus(1, 40, "wiki").shuffle(seed).repeat(), corpus(2, 8, "code").shuffle(seed).repeat()],
               weights=weights)


def test_a_mixtures_steps_hold_each_corpus_share_at_any_process_count_and_resume_on_any():
    """The interleave is proportional per prefix: a step of four at 3:1 is three wiki records and one code
    record, every step, the small corpus coming round long before the large one is through, in its seed's
    order. The mixing runs ahead of the shard, so global batch k is the same records in the same places at
    any process count, and one process or four carry on where two stopped."""
    batches = read_of(two_corpora().batch(4), 10, seed=0)
    assert all(len(of(2, step)) == 1 and len(of(1, step)) == 3 for step in batches)
    wiki, code = of(1, flat(batches)), of(2, flat(batches))
    assert len(code) == 10 and len(set(code)) == 8 and len(set(wiki)) == len(wiki) == 30
    assert read_of(two_corpora().batch(4), 5, seed=0) == batches[:5]
    assert read_of(two_corpora(seed=1).batch(4), 5, seed=1) != batches[:5]

    def position(index, row):
        return {"id": np.asarray([row["id"], index], np.int64)}

    def places(steps):
        return [[tuple(map(int, pair)) for pair in batch["id"]] for batch in steps]

    build = loaded(two_corpora().map_with_index(position, identity="source-position@1").batch(8),
                   seed=0).train
    whole = pooled(build, 1, 6, rows=places)
    records = flat(whole)
    assert len(set(records)) == len({ident for ident, _ in records}) == len({index for _, index in records})
    state = cursor(build, 2, DataPartition(0, 2))
    for processes in (2, 4):
        assert pooled(build, processes, 6, rows=places) == whole
    for processes in (1, 4):
        assert pooled(build, processes, 4, state, rows=places) == whole[2:]


def grains_corpora(weights) -> pygrain.MapDataset:
    """Grain's own weighted mix (`MapDataset.mix`) of one repeated corpus a weight, each position the number
    of the corpus read there: the reference a mix's member order is held to."""
    return pygrain.MapDataset.mix([pygrain.MapDataset.range(1).map(lambda _, tag=tag: tag).repeat()
                                   for tag in range(len(weights))], weights)


@READS
def test_a_mix_ends_after_its_first_exhausted_members_last_record_whatever_its_read(read, tmp_path):
    """A held-out pass of a mix at 2:1 ends once the shorter member's one record is read, from memory, a take
    or files, whose missing offsets it provisions where a run's streamed validation refuses them."""
    many, one = ([{"id": start + i} for i in range(size)] for start, size in ((0, 100), (1000, 1)))

    def mixed(left, right) -> Pipeline:
        return mix([left, right], weights=[2, 1]).batch(1).read(read).loading(READ)

    def assert_pass(chain) -> None:
        with contextlib.closing(held(chain)(ONE)) as reader:
            assert ids(reader) == [[0], [1], [1000]]

    assert_pass(mixed(Memory(many), Memory(one)))
    assert_pass(mixed(Memory(many), Pipeline(Memory([{"id": 1000 + i} for i in range(100)])).take(1)))
    if read == "memory":
        return
    if read == "streamed":
        with contextlib.closing(compile(mixed(Memory(many), Memory(one))).train(ONE)) as reader:
            assert taken(reader, 6) == [[0], [1], [1000], [2], [3], [1000]]
    sources = []
    for name, records in (("many", many), ("one", one)):
        path = tmp_path / f"{name}.jsonl"
        path.write_text("".join(json.dumps(row) + "\n" for row in records))
        sources.append(Files(str(path), format="jsonl"))
    if read == "streamed":
        with pytest.raises(ValueError):
            loaded(Pipeline(Memory(one)).repeat().batch(1), read, validation=mixed(*sources))
        assert_pass(mixed(*sources))
    for source in sources:
        source.provision()
    assert_pass(mixed(*sources))


# --- stores of packed rows ---------------------------------------------------------------


def document_dir(root: Path, documents, eos: int = 0, tokenizer: str = "byte") -> str:
    """A token store whose stream is `documents`, each closed by eos."""
    stream = np.concatenate([np.asarray([*list(document), eos], np.uint16) for document in documents])
    return write_token_corpus(root, stream, vocab_size=256, eos_id=eos, tokenizer=tokenizer).train


def packed_corpus(root: Path, documents: int = 40, length: int = 3) -> str:
    """Document i is the value i + 1 repeated, so a window's values name the documents packed into it."""
    return document_dir(root, [[index + 1] * length for index in range(documents)])


def packed(url: str) -> Pipeline:
    """A token store's documents packed first-fit, two rows open, into rows of eight inputs."""
    return TokenFiles(url).pipe(presets.lm, None, seq_len=8, batch=None, pack="first-fit", bins=2)


def mixed_packed(stores: dict[str, float]) -> Pipeline:
    """Token stores' packed rows mixed by their tokens at their weights, each in a run's order."""
    return mix([packed(url).shuffle(0).repeat() for url in stores], weights=list(stores.values()),
               by="tokens")


def windows_of(batches) -> list[list[tuple[int, ...]]]:
    """Each batch as its rows' token windows."""
    return [[tuple(row) for row in np.asarray(batch["text"]).tolist()] for batch in batches]


def packed_rows(stream, batches: int) -> list[list[tuple[int, ...]]]:
    return windows_of(itertools.islice(stream, batches))


@pytest.fixture(scope="module")
def packed_pair(tmp_path_factory):
    root = tmp_path_factory.mktemp("packed-pair")
    return packed_corpus(root / "first"), document_dir(root / "second", [[101 + i] * 3 for i in range(24)])


def corpus_of(window: tuple[int, ...]) -> int:
    (found,) = {int(value > 100) for value in window if value}
    return found


def test_a_packed_step_is_the_same_windows_at_every_process_count_and_resumes_on_any(packed_pair):
    """The packing is planned over the whole corpus ahead of the shard: global batch k holds the same windows
    in the same places at every process count, saved on two and resumed on any, and of two corpora whole
    windows follow Grain's member order; and the processes of a pool cover a validation pass without
    overlapping."""
    weights = (3., 1.)
    alone = loaded(packed(packed_pair[0]).shuffle(0).repeat().batch(4)).train
    both = loaded(mixed_packed(dict(zip(packed_pair, weights, strict=True))).batch(4)).train
    for build in (alone, both):
        whole = pooled(build, 1, 12, rows=windows_of)
        state = cursor(build, 2, DataPartition(1, 2))
        assert whole[0] and _position.read(state).records == 8
        for processes in (1, 2, 4):
            assert pooled(build, processes, 12, rows=windows_of) == whole
            assert pooled(build, processes, 10, state, rows=windows_of) == whole[2:]
    grain = grains_corpora(weights)
    choices = [corpus_of(row) for row in flat(whole)]
    assert choices == [grain[at] for at in range(48)]
    assert all(sum(batch) == 1 for batch in itertools.batched(choices, 4))
    pass_over = held(packed(packed_pair[1]).batch(4).read("memory").loading(READ))
    rows = flat(windows_of(pass_over(ONE)))
    for processes in (2, 4):
        shards = [flat(windows_of(pass_over(DataPartition(index, processes)))) for index in range(processes)]
        assert sorted(flat(shards)) == sorted(rows)


class Asked(pygrain.IterDataset):
    """Corpus `tag` as its stages read it, counting in `gave` the documents it gives and in `asked` how often
    a reader asks its position."""

    def __init__(self, parent: pygrain.IterDataset, tag: int, gave: collections.Counter,
                 asked: collections.Counter):
        super().__init__(parent)
        self.documents, self.tag, self.gave, self.asked = parent, tag, gave, asked

    def __iter__(self) -> pygrain.DatasetIterator:
        return _Asked(self.documents.__iter__(), self)


class _Asked(pygrain.DatasetIterator):
    def __init__(self, parent: pygrain.DatasetIterator, corpus: Asked):
        super().__init__(parent)
        self.documents, self.corpus = parent, corpus

    def __next__(self):
        self.corpus.gave[self.corpus.tag] += 1
        return next(self.documents)

    def get_state(self):
        self.corpus.asked[self.corpus.tag] += 1
        return self.documents.get_state()

    def set_state(self, state):
        self.documents.set_state(state)


# --- mixtures measured in tokens ------------------------------------------------------------


# --- phases of mixtures -------------------------------------------------------------------


def stage(stores: str | dict[str, float]) -> Pipeline:
    """One token store's packed rows in a run's order, or a mix of several's (`{url: weight}`)."""
    return packed(stores).shuffle(0).repeat() if isinstance(stores, str) else mixed_packed(stores)


def phased_packed(*entries: tuple[str | dict[str, float], int | None]) -> Loader:
    """Phases each of `stage`'s rows until its step, in batches of four."""
    return loaded(phases(*(Phase(stage(stores), None if until is None else Steps(until))
                           for stores, until in entries)).batch(4))


def scheduled_packed(*entries: tuple[str | dict[str, float], float | None]) -> Loader:
    """`phased_packed`'s stages on the committed-token clock, each for its own tokens."""
    ends = itertools.accumulate(tokens for _, tokens in entries if tokens is not None)
    return loaded(phases(*(Phase(stage(stores), None if tokens is None else Tokens(next(ends)))
                           for stores, tokens in entries)).batch(4))


def test_phases_switch_the_mixture_at_a_step_and_resume_into_any_later_phases(packed_pair):
    """One unbroken step-clock order is the reference for both clocks, saved before and after the switch. A
    position resumes into phases that change what is ahead of it, a run of the first phase's mixture alone
    into phases that begin with it, at any process count, and is refused by any that change what it read."""
    first, second = packed_pair
    both = {first: 1.0, second: 1.0}
    steps = phased_packed((first, 3), (both, None)).train
    whole, saved = pooled(steps, 1, 8, rows=windows_of), cursor(steps, 5)
    assert all(corpus_of(row) == 0 for row in flat(whole[:3]))
    assert all(sum(map(corpus_of, batch)) == 2 for batch in whole[3:])
    history = _position.read(saved)
    assert history.records == 20 and history.completed[0][1] == 12
    alone = cursor(loaded(stage(first).batch(4)).train, 2)
    for state, reader, left in ((saved, steps, whole[5:]),
                                (saved, phased_packed((first, 3), (both, 9), (second, None)).train,
                                 whole[5:]),
                                (alone, steps, whole[2:])):
        for processes in (1, 2):
            assert pooled(reader, processes, len(left), state, rows=windows_of) == left
    for state, changed in ((saved, phased_packed((first, 2), (both, None))),
                           (saved, phased_packed((second, 3), (both, None))),
                           (saved, loaded(stage(both).batch(4))),
                           (alone, phased_packed((both, 4), (first, None))),
                           (alone, phased_packed((first, 1), (both, None)))):
        with positioned(changed.train) as restored, pytest.raises(ValueError):
            restored.set_state(state)

    tokens = scheduled_packed((first, 1000), (both, None)).train
    with positioned(tokens) as stream:
        assert packed_rows(stream, 3) == whole[:3]
        before = stream.get_state()
        assert all(corpus_of(row) == 0 for row in flat(packed_rows(stream, 2)))
    with positioned(tokens) as stream:
        assert isinstance(stream, PhasedStream)
        ended = stream.ending(before)
    place = _position.read(ended)
    assert place.completed[0][1] == 12 and place.tokens == (1000,)
    for shares in (1, 2):
        assert pooled(tokens, shares, 4, ended, rows=windows_of) == whole[3:7]
    with positioned(tokens, state=ended) as restored:
        assert packed_rows(restored, 2) == whole[3:5]
        past = restored.get_state()
    assert pooled(tokens, 1, 2, past, rows=windows_of) == whole[5:7]
    later = scheduled_packed((first, 1000), (both, 500), (second, None)).train
    assert pooled(later, 1, 2, ended, rows=windows_of) == whole[3:5]
    with positioned(scheduled_packed((first, 5000),
                                     (both, None)).train) as changed, pytest.raises(ValueError):
        changed.set_state(ended)


# --- the batch ramp: MaxText's schedule ----------------------------------------------------


# --- through the trainer --------------------------------------------------------------------


class Regression(Objective):
    """Squared error of an affine map on records that differ per index, so which records a step read shows up
    in the parameters."""

    def __init__(self):
        self.model = Affine()

    def fresh_variables(self, key, held):
        return self.model.init(key, np.zeros((1, FEATURES), np.float32))

    def errors(self, variables, batch):
        """Each record's mean squared error."""
        features = jnp.stack([jnp.sin(batch["id"].astype(jnp.float32) * (index + 1))
                              for index in range(FEATURES)], axis=-1)
        target = jnp.stack([features[:, 0] * 2, features[:, 1] - 1], axis=-1)
        return jnp.mean((self.model.apply(variables, features) - target) ** 2, axis=-1)

    def loss(self, variables, batch, step):
        return jnp.mean(self.errors(variables, batch)), Aux({})


class TokenCounted(Regression):
    """`Regression` whose records each commit `id % 3 + 1` real tokens, so a run's steps commit unevenly."""

    counts_tokens = True

    def scored_tokens(self, batch):
        return np.asarray(batch["id"]) % 3 + 1


def trainer_of(objective, directory: Path | None = None, *, rate=0.5, mesh=None, host=(), **settings
               ) -> Trainer:
    """A trainer of `objective` by plain SGD at `rate`, its checkpoints in `directory` where given."""
    return Trainer(objective, rate if isinstance(rate, optax.GradientTransformation) else optax.sgd(rate),
                   key=jax.random.key(0), mesh=MeshSpec() if mesh is None else mesh,
                   layout=Layout(host=host, min_shard=1, tolerance=1.0),
                   checkpoints=None if directory is None else Checkpoints(str(directory), keep=8), **settings)


def parameters(state) -> dict:
    return {"/".join(str(part) for part in path): np.asarray(leaf)
            for path, leaf in jax.tree_util.tree_flatten_with_path(state.variables)[0]}


def assert_same(left: dict, right: dict, why: str, *, tolerance: float = 0.0) -> None:
    """`left` and `right` the same numbers, leaf by leaf, each finite first: NaN equals NaN to an array
    comparison, so two runs trained to NaN would pass as one."""
    assert set(left) == set(right)
    for name in left:
        assert finite(left[name]) and finite(right[name]), f"{why}: {name} is not finite"
        np.testing.assert_allclose(left[name], right[name], rtol=10 * tolerance, atol=tolerance,
                                   err_msg=f"{why}: {name}")


def assert_alike(state, other, why: str, *, tolerance: float = 0.0) -> None:
    """Two runs landed on the same parameters (`assert_same`)."""
    assert_same(parameters(state), parameters(other), why, tolerance=tolerance)


def committed_by(tracker: RecordingTracker) -> list[float]:
    """The run's committed tokens by each of its steps."""
    return list(itertools.accumulate(scalars["train/committed_tokens"] for _, scalars in tracker.scalars
                                     if "train/committed_tokens" in scalars))


def scheduled_records(first_end: float = 50, end: float | None = None, steps: int | None = None) -> Pipeline:
    """Two corpora, the first until its tokens (or `steps`), the second reading on or to `end`."""
    first, second = (corpus(tag, 64).shuffle(tag - 1).repeat() for tag in (1, 2))
    return phases(Phase(first, Tokens(first_end) if steps is None else Steps(steps)),
                  Phase(second, None if end is None else Tokens(end))).batch(8)


@pytest.mark.parametrize("accumulation", [1, 2])
def test_a_schedule_ends_its_stage_at_the_step_whose_commit_reaches_its_tokens(tmp_path, accumulation):
    """A run on a schedule lands, bit for bit, where phases switching at the step whose commit brings its
    tokens to the stage's 50 land, the read ahead of the end untrained, its saved position holding where the
    stage ended; stopped before that step or at it, it resumes to the same parameters. The last stage's own
    tokens end the data, for a run configured with no length too (`RunConfig.train`)."""
    def trainer(name: str, **settings) -> Trainer:
        return trainer_of(TokenCounted(), tmp_path / name, accumulation=accumulation, **settings)

    tracker, data = RecordingTracker(), scheduled_records()
    scheduled = trainer("scheduled", tracker=tracker)
    whole = scheduled.fit(data, steps=8, log_every=1)
    committed = committed_by(tracker)
    step = next(index for index, tokens in enumerate(committed, 1) if tokens >= 50)
    assert 1 < step < 8
    assert_alike(whole, trainer("phased").fit(scheduled_records(steps=step), steps=8),
                "phases switching there")
    assert scheduled.checkpoints is not None
    _, saved = scheduled.checkpoints.restore(share=ONE)
    assert saved is not None and _position.read(saved).completed[0][1] == step * 8
    for stopped in (2, step):
        trainer(f"stopped-{stopped}").fit(data, steps=stopped)
        assert_alike(whole, trainer(f"stopped-{stopped}").fit(data, steps=8), f"resumed from step {stopped}")
    bound = committed[step - 1] + 30
    last = next(index for index, tokens in enumerate(committed, 1) if tokens >= bound)
    ended = trainer("ended")
    state = ended.fit(scheduled_records(end=bound))
    assert int(state.step) == last and ended.checkpoints is not None and ended.checkpoints.latest == last
    assert_alike(state, trainer("ran-on").fit(scheduled_records(steps=step), steps=last), "phases running on")
    if accumulation == 1:
        config = RunConfig(optim=OptimConfig(optimizer=AdamW(), lr=1e-3), trainer=TrainerConfig(
            checkpoint_dir=str(tmp_path / "configured"), log_every=1, eval_every=None, checkpoint_every=None))
        configured = config.train(TokenCounted(), scheduled_records(end=bound), name="scheduled")
        assert int(configured.step) == last
