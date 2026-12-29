"""Weighted corpora, packed windows, phases and the batch ramp: which records does global step k read? The
answer does not change when a run is killed and resumed, on another number of processes, or as its batch
grows. A pool of processes is its shares here (`DataPartition`); tests/test_multiprocess.py runs the same
claims in real processes."""

import collections
import contextlib
import dataclasses
import itertools
import json
import threading
from pathlib import Path

import grain.python as pygrain
import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from affine_run import FEATURES, Affine
from recording import RecordingTracker, finite
from resumed_support import positioned, resumed_pass
from scenario_contract import kept_until
from test_data_elastic import starved
from token_support import write_token_corpus

from dew import _position
from dew.batch import PHASE, VALID_ROWS, freeze, thaw
from dew.config import RunConfig, TrainerConfig
from dew.data import Files, Loading, Memory, Phase, Steps, Tokens, from_grain, phases, presets
from dew.data.analysis import STATED_SHARES
from dew.data.cache import Cache
from dew.data.compile import compile, fitted, held, iterate, publish, validation
from dew.data.dataset import (
    DataPartition,
    GlobalStream,
    Loader,
    Lowered,
    PhasedStream,
    Ramp,
    Stage,
    StepPhases,
)
from dew.data.images import EncodeCaptions
from dew.data.mixing import KeyedMix, ProportionalSelection, Proportions, TokenDeficit
from dew.data.pipeline import ObjectiveData, Pipeline, mix
from dew.data.plan import Manifest, Plan
from dew.data.ramp import ramped
from dew.data.records import decode, encode
from dew.data.sources import TokenFiles
from dew.data.steps.text import CountTargets
from dew.data.text import Tokenize
from dew.mesh import LayoutRefused
from dew.objectives.base import Aux, Objective, Ratio
from dew.optim import AdamW, OptimConfig
from dew.telemetry.compiles import Compiles
from dew.training import Checkpoints, Layout, MeshSpec, Trainer, TrainerAdvanced
from dew.training.ahead import first_step_batch
from dew.training.cooldown import Cooldowns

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


@READS
def test_a_corpus_reads_in_an_order_of_its_own_name_whichever_mixture_holds_it(read):
    """Corpora of one length shuffled by one seed read in orders of their own in a mix, each by its seed and
    its key there (row 3840); a chain read alone shuffles by its name, and a position it saved is refused by
    the chain under another."""
    window = {"window": 16} if read == "streamed" else {}

    def orders(*names: str) -> list[list[int]]:
        chain = mix([corpus(tag, 16, name).shuffle(5, **window).repeat() for tag,
                     name in enumerate(names, 1)])
        seen = flat(read_of(chain.batch(4), 8, read))
        return [of(tag, seen)[:12] for tag in range(1, len(names) + 1)]

    wiki, code = orders("wiki", "code")
    assert wiki != code and orders("wiki", "news")[0] == wiki
    if read != "indexed":
        return
    named = {name: corpus(1, 16, name).shuffle(5).repeat().batch(4) for name in ("wiki", "code")}
    resumed_pass(loaded(named["wiki"], read), 2, (1,), lambda batch: batch["id"].tolist())
    with positioned(loaded(named["code"], read).train) as other, pytest.raises(ValueError):
        other.set_state(cursor(loaded(named["wiki"], read).train, 1))


def grains_corpora(weights) -> pygrain.MapDataset:
    """Grain's own weighted mix (`MapDataset.mix`) of one repeated corpus a weight, each position the number
    of the corpus read there: the reference a mix's member order is held to."""
    return pygrain.MapDataset.mix([pygrain.MapDataset.range(1).map(lambda _, tag=tag: tag).repeat()
                                   for tag in range(len(weights))], weights)


@pytest.mark.parametrize(("weights", "lengths"), [
    ((1, 10, 15), (300, 40, 900)), ((0.3, 0.7), (300, 300)), ((71, 20, 9), (50, 800, 7)), ((1.0,), (12,))])
def test_dews_weighted_selection_reads_the_records_grains_mix_reads(weights, lengths):
    """Each position of a mixture reads the corpus and record Grain's own weighted mix reads there, until
    the corpus it stops at would read a record twice; an epoch of repeated corpora is Grain's positions by
    which every corpus has been read once; and a corpus of no records is refused, as Grain refuses it."""
    parents = [pygrain.MapDataset.range(1000 * index, 1000 * index + length)
               for index, length in enumerate(lengths, 1)]
    ours = pygrain.MapDataset.select_from_datasets(parents, ProportionalSelection(lengths, weights))
    assert list(ours) == list(pygrain.MapDataset.mix(parents, weights))
    with pytest.raises(ValueError):
        ProportionalSelection((*lengths[:-1], 0), weights)
    data = loaded(mix([corpus(tag, size, f"corpus-{tag}").repeat() for tag, size in enumerate(lengths, 1)],
                      weights=weights).batch(1))
    grains, reads, covered = grains_corpora(weights), [0] * len(lengths), 0
    while any(read < size for read, size in zip(reads, lengths, strict=True)):
        reads[grains[covered]] += 1
        covered += 1
    assert data.records == covered


def test_an_epoch_of_a_mix_of_corpora_written_without_repeats_reads_every_corpus_whole():
    """An epoch's steps read every record of the corpus it ends on once and every record of the others: the
    slow corpus's tail is not skipped by the mix starting over at its shortest corpus's end."""
    data, _ = fitted(mix([corpus(1, 40, "a"), corpus(2, 200, "b")], weights=(1, 10)).batch(4).read("memory")
                     .workers(0), None, objective=ObjectiveData())
    values = flat(taken(data.train(ONE), data.steps_per_epoch))
    assert sorted(of(1, values)) == list(range(40)) and set(of(2, values)) == set(range(200))


def test_a_seeded_mix_permutes_each_windows_corpus_choices_at_their_exact_shares_and_records_its_seed():
    """A mix seeded (`mix(seed=)`) reads its corpora in an order each window of the mix draws (300 positions
    for three equal weights), other than another seed's and Grain's schedule, each corpus 100 times a window,
    and counts any prefix as it read it (`Proportions.counts`), indexed or streamed. A phase after 100 steps
    reads on each corpus where the mix left it. Its record reads back to the same order, a plan of another
    seed refuses its own, as a shuffle's streamed window does, and corpora too short for a window end it at
    the first position that would read past one, alike either way."""
    def chosen(chain, read: str) -> list[int]:
        return [int(row["id"]) for row in iterate(chain, read=read)]

    def three(seed) -> Pipeline:
        return mix([corpus(tag, 600) for tag in (0, 1, 2)], seed=seed)

    schedule = [0, 1, 2] * 600
    for read in ("memory", "streamed"):
        plain, *seeded = ([value // 1000 for value in chosen(three(seed), read)] for seed in (None, 0, 1))
        assert plain == schedule and schedule not in seeded and seeded[0][:6] != seeded[1][:6]
        for seed, corpora in enumerate(seeded):
            proportions = Proportions.of((1.0, 1.0, 1.0), seed)
            assert all(np.bincount(window, minlength=3).tolist() == [100] * 3
                       for window in itertools.batched(corpora, 300))
            assert all(proportions.counts(prefix) == tuple(np.bincount(corpora[:prefix], minlength=3))
                       for prefix in range(0, len(corpora) + 1, 37))
    both = mix([corpus(0, 600).repeat(), corpus(1, 600).repeat()], seed=3)
    read = flat(read_of(phases(Phase(both, Steps(100)), Phase(both)).batch(4), 300))
    for tag in (0, 1):
        assert len(of(tag, read)) >= 600 and sorted(of(tag, read)[:600]) == list(range(600))

    chain = mix([Memory([{"id": 1000 * tag + at} for at in range(600)]) for tag in (0, 1, 2)], seed=4)
    assert chosen(decode(json.loads(json.dumps(encode(chain)))), "memory") == chosen(chain, "memory")
    for own, other in ((three(4), three(5)),
                       (corpus(0, 600).shuffle(0), corpus(0, 600).shuffle(0, streamed=16))):
        mine, theirs = (loaded(each.batch(4)).plan for each in (own, other))
        assert mine is not None and theirs is not None and mine.check(mine.record()) == ()
        with pytest.raises(ValueError):
            mine.check(theirs.record())
    short = [chosen(mix([corpus(0, 3), corpus(1, 5)], seed=0), read) for read in ("memory", "streamed")]
    assert short[0] == short[1] and len(set(short[0])) == len(short[0]) > 0


@pytest.mark.parametrize("read", ["indexed", "streamed"])
def test_an_unseeded_mix_reads_its_members_and_names_their_states_in_the_order_it_declares_them(read):
    """A mix of no seed reads 'z' before 'a' as it declares them, streamed as by index; and its position holds
    each member's state and counts in that order, so every process of a run writes the same bytes."""
    chain = mix([corpus(1, 64, "z").repeat(), corpus(2, 64, "a").repeat()]).batch(4)
    assert read_of(chain, 2, read) == [[1000, 2000, 1001, 2001], [1002, 2002, 1003, 2003]]
    names, found = ["zeta", "alpha", "mu", "beta", "omega", "delta", "kappa", "eta"], []

    def walk(value) -> None:
        if isinstance(value, dict):
            members = [key.split(":")[-1] for key in value]
            if len(value) == len(names) and set(members) == set(names):
                found.append(members)
        for entry in value.values() if isinstance(value, dict) else value if isinstance(value, list) else ():
            walk(entry)

    many = mix([corpus(tag, 8, name) for tag, name in enumerate(names)])
    build = loaded(many.filter(_unless_third, reason="third").batch(4), read).train
    for batches in (0, 1, 3):
        walk(json.loads(cursor(build, batches)))
    assert found and all(order == names for order in found), found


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


@pytest.mark.parametrize("by", ["records", "tokens"])
def test_a_member_absent_from_a_restored_mix_starts_at_its_first_row(by):
    """Restoring one snapshot to a live or a freshly opened mix gives the same suffix, a new member's among
    them, which the live mix has already opened and read."""
    def reader(keys):
        parents = [pygrain.MapDataset.source([{"id": f"{key}{i}"} for i in range(12)]).to_iter_dataset()
                   for key in keys]
        weights = [1] * len(keys)
        return iter(KeyedMix(parents, weights, keys) if by == "records" else
                    TokenDeficit(parents, weights, keys, tokens=lambda row: 1, names=keys, labels=keys,
                                 streaks=[None] * len(keys)))

    with contextlib.closing(reader(["a"])) as old:
        next(old)
        saved = old.get_state()
    suffixes = []
    for before in (6, 0):
        with contextlib.closing(reader(["a", "b"])) as opened:
            list(itertools.islice(opened, before))
            opened.set_state(saved)
            suffixes.append([row["id"] for row in itertools.islice(opened, 6)])
    assert suffixes[0] == suffixes[1]


@pytest.mark.parametrize(("by", "read"), [("tokens", "indexed"), ("tokens", "streamed"),
                                          ("records", "streamed")])
def test_a_finite_mixture_resumed_after_a_member_ends_reads_what_the_uninterrupted_one_reads(by, read):
    """Resumed at any step it reads the rest, the row a member had already started included, where a resume
    once advanced every member again and ended on one that was done."""
    chain = mix([_token_rows("a", 1, 3, count=1).repeat(1), _token_rows("b", 2, 8, count=3).repeat(1)],
                weights=[1, 3], by=by).batch(1)
    steps = len(read_of(chain, 100, read))
    assert steps > 1
    resumed_pass(loaded(chain, read), steps, range(1, steps), lambda batch: batch["id"].tolist())


@dataclasses.dataclass(frozen=True)
class Halved:
    """A host step that cuts each batch to a shape of its own."""

    single_reader = True

    def __call__(self, batch):
        return {"id": batch["id"][:2]}


def test_a_validation_pass_reads_each_record_at_most_once_and_marks_what_fills_it():
    """A mixed pass keeps the weights and each split's own order and stops before any corpus comes round; the
    copy filling a short batch stays marked through a host step that returns only the fields it projects (row
    3937); and a step that cuts a batch to a shape of its own runs on every batch of a training or a
    validation read, which one process reads alone."""
    def valid(batch) -> list[bool]:
        return np.asarray(batch.get(VALID_ROWS, np.ones(len(batch["id"]), bool))).tolist()

    mixed = mix([corpus(1, 40), corpus(2, 8)], weights=(0.75, 0.25))
    with contextlib.closing(validation(mixed, batch=4, loading=READ)(ONE)) as reader:
        read = [value for batch in reader for value,
                real in zip(batch["id"].tolist(), valid(batch), strict=True)
                if real]
    assert len(read) == len(set(read)) == 32
    assert read[:8] == [1000, 1001, 1002, 2000, 1003, 1004, 1005, 2001]
    projected = corpus(1, 3).batch(2).map(lambda batch: {"id": batch["id"]})
    with contextlib.closing(validation(projected, batch=2, loading=READ)(ONE)) as reader:
        assert [valid(batch) for batch in reader] == [[True, True], [True, False]]
    data = loaded(two_corpora().batch(4).map(Halved()),
                  validation=corpus(3, 6, "held").batch(4).map(Halved()))
    assert [len(batch) for batch in taken(data.train(ONE), 3)] == [2, 2, 2]
    for reader in (data.train, data.val):
        with pytest.raises(ValueError):
            reader(DataPartition(0, 2))


def test_a_mixture_that_is_not_one_is_refused(tmp_path):
    """A mixture is one or more chains of records, each with one finite positive weight, their tokens of one
    tokenizer: no batched member, whose steps after its batch would be dropped. A corpus whose first record
    fails raises its own error."""
    for count, weights in ((0, ()), (2, (1.0,)), (2, (1.0, 0.0)), (2, (1.0, -1.0))):
        with pytest.raises(ValueError):
            mix([corpus(tag, 8) for tag in range(count)], weights=weights)
    with pytest.raises(ValueError):
        loaded(mix([corpus(1, 4, "a").batch(1).map(Halved()), corpus(2, 4, "b")]).batch(1), "indexed")
    stores = {packed_corpus(tmp_path / "first"): 1.,
              document_dir(tmp_path / "second", [[101, 102, 103]], tokenizer="gpt2"): 1.}
    with pytest.raises(ValueError):
        loaded(mixed_packed(stores).batch(4))
    broken = corpus(1, 4, "broken").map(lambda row: {"id": row["absent"]})
    for read in ("indexed", "streamed"):
        with (positioned(loaded(mix([broken.repeat(), corpus(2, 4, "plain").repeat()]).batch(2), read).train)
              as stream, pytest.raises(KeyError)):
            next(stream)


class Seen:
    """`rows` records of a corpus that marks itself in `touched` whenever one of them is read."""

    def __init__(self, rows: int, corpus: int, touched: set[int]):
        self.rows, self.corpus, self.touched = rows, corpus, touched

    def __len__(self) -> int:
        return self.rows

    def __getitem__(self, index: int) -> dict:
        self.touched.add(self.corpus)
        return {"id": np.int64(self.corpus * 1000 + index)}


@pytest.mark.parametrize("members", [300, 4])
def test_a_mix_of_hundreds_of_corpora_reads_with_one_read_budget_and_only_the_corpora_it_draws(members):
    """A mix of many corpora, each shuffled, repeated and filtered as a run's sources are, holds no more
    threads than one read of them all and opens only the corpora it draws, here the two that carry its
    weight (row 2016: 300 thread pools, and every corpus's first row read)."""
    touched: set[int] = set()
    corpora = [Pipeline(from_grain(pygrain.MapDataset.source(Seen(64, tag, touched)), f"seen-{tag}"))
               .shuffle(tag).repeat().filter(lambda row: True, identity="kept@1") for tag in range(members)]
    data = compile(mix(corpora, [1.0, 1.0] + [1e-9] * (members - 2)).batch(8), read="indexed", seed=0,
                   loading=Loading(workers=0, threads=16, read_buffer=16, cache=False))
    before = threading.active_count()
    touched.clear()
    with contextlib.closing(data.train(ONE)) as reader:
        taken(reader, 4)
        assert threading.active_count() - before <= 16 and touched == {0, 1}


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


def test_a_packed_stream_asks_each_corpus_its_position_only_after_the_corpus_reads():
    """A packer notes the stream's position before each document, and a mixture's is every corpus's own: each
    corpus is asked once per document it gives (and twice as the stream opens), not once per document of the
    mixture; the stream still resumes where it stopped."""
    gave, asked = collections.Counter(), collections.Counter()

    def counting(tag: int) -> Pipeline:
        def counted(dataset: pygrain.MapDataset | pygrain.IterDataset) -> Asked:
            assert isinstance(dataset, pygrain.IterDataset)
            return Asked(dataset, tag, gave, asked)

        documents = Memory([{"text": np.full(3, tag * 100 + index, np.int32)} for index in range(40)])
        return Pipeline(documents).read("streamed").shuffle(tag, window=8).repeat().grain(
            counted, identity=f"asked-{tag}")

    chain = mix([counting(tag) for tag in range(1, 7)], weights=[1] * 6).pack(8, bins=2).batch(2)
    cursor(loaded(chain, "streamed").train, 8)
    assert set(gave) == set(range(1, 7)) and all(asked[tag] <= gave[tag] + 2 for tag in gave)
    resumed_pass(loaded(chain, "streamed"), 12, (8,), lambda batch: batch["text"].tolist())


def test_a_weighted_packed_pass_counts_and_scores_every_corpus(packed_pair, tmp_path):
    """The pass is the fewest windows in which every corpus has been read once, and the validation pass reads
    each held-out window at most once. A held-out file too short for one window ends its mixture before any
    row, where the training split still yields windows; a short training mixture is refused."""
    even = dict.fromkeys(packed_pair, 1.)
    alone = [loaded(packed(url).shuffle(0).repeat().batch(2)).records for url in packed_pair]
    # At even weights the mix reads its corpora in turn from the first, the larger.
    assert alone[0] == max(alone) and loaded(mixed_packed(even).batch(2)).records == 2 * max(alone) - 1
    passed = held(mix([packed(url) for url in even], weights=[1., 1.], by="tokens").batch(2).read("memory")
                  .loading(READ))
    scored = flat(windows_of(passed(ONE)))
    assert len(scored) == len(set(scored)) and {corpus_of(row) for row in scored} == {0, 1}
    short = Pipeline(TokenFiles(document_dir(tmp_path / "short", [[7]]))).windows(8)
    whole = Pipeline(TokenFiles(packed_pair[0])).windows(8)
    empty = mix([short, whole], by="tokens").batch(1)
    for read in ("memory", "indexed"):
        run = loaded(whole.repeat().batch(1), read, validation=empty)
        with contextlib.closing(run.train(ONE)) as training:
            assert next(training)["text"].shape == (1, 9)
        assert run.val is not None and not list(run.val(ONE))
        with pytest.raises(ValueError):
            loaded(empty, read).train(ONE)


# --- mixtures measured in tokens ------------------------------------------------------------


TEXTS = {"short": " ".join(["short"] * 3), "long": " ".join(["long"] * 10)}
"""Two members' text, one word three times and another ten, each a row a published generation holds."""


def published_tokens(directory, name: str, tag: int) -> Pipeline:
    """A published generation of sixteen tokenized rows of `TEXTS[name]`, each stating its targets, whose ids
    name the member, read by its name."""
    held_rows = Memory([{"text": TEXTS[name], "id": tag * 1000 + index} for index in range(16)],
                       identity=name)
    generation = publish(Pipeline(held_rows).map(Tokenize()).filter_map(CountTargets()),
                         Cache(str(directory / name)), read="indexed", loading=READ)
    return Pipeline(generation.source(), name=name)


def _token_rows(name: str, tag: int, tokens: int, count: int = 200) -> Pipeline:
    """`count` rows of `tokens` tokens each, so `tokens - 1` targets a row, whose ids name the member."""
    held_rows = [{"text": np.full(tokens, 3, np.int32), "id": np.int32(tag * 1000 + index)}
                 for index in range(count)]
    return Pipeline(Memory(held_rows), name=name).filter_map(CountTargets())


def _short_and_long() -> Pipeline:
    """Rows of one target and rows of nine, each corpus read on past its end, mixed by tokens."""
    return mix([_token_rows("short", 1, 2).repeat(), _token_rows("long", 2, 10).repeat()], by="tokens")


def _unless_third(held_row) -> bool:
    """Whether a row is not every third of the second corpus's, which a step after a mixture refuses."""
    return int(held_row["id"]) // 1000 != 2 or int(held_row["id"]) % 3 != 2


def test_a_token_mixture_of_published_generations_weighs_the_targets_each_states(tmp_path):
    """Generations of unequal targets a row mix by the targets each states (`CountTargets`): a member is drawn
    only while it leads the other by no more than one of the other's rows, through a saved position and its
    resume. Their streams draw as their indexed read does (row 9010)."""
    members = [published_tokens(tmp_path, "short", 1), published_tokens(tmp_path, "long", 2)]
    chain = mix(members, by="tokens").repeat().batch(1)
    read = flat(resumed_pass(loaded(chain, "indexed"), 44, (23,), lambda batch: batch["id"].tolist()))
    short, long = (len(Tokenize().map({"text": TEXTS[name]})["text"]) - 1 for name in ("short", "long"))
    each, targets = {1: short, 2: long}, {1: 0, 2: 0}
    assert short < long
    for tag in (value // 1000 for value in read):
        assert targets[tag] <= targets[3 - tag] + each[3 - tag], targets
        targets[tag] += each[tag]
    assert all(targets.values())

    def weighed(how: str, chains: list[Pipeline]) -> tuple[list, str]:
        loader = loaded(mix(chains, weights=[1, 3], by="tokens").repeat().batch(1), how)
        assert loader.plan is not None
        with contextlib.closing(loader.train(ONE)) as reader:
            return taken(reader, 40), str(loader.plan.order["shares"])

    streamed, shares = weighed("streamed", [member.prefetch() for member in members])
    assert shares == STATED_SHARES and streamed == weighed("indexed", members)[0]


def _positive_id(row) -> bool:
    return row["id"] > 0


def test_a_streamed_token_mix_weighs_the_rows_it_hands_on():
    """A streamed draw discards rows of no target before handing one on, and weighs the targets delivered: at
    equal shares its members alternate, resumed too, and a position that weighed stated counts is refused. A
    share whose rows hold a member's no target at all starves (`starved`)."""
    members = [Memory([{"id": tag * 1000 + i, "text": np.arange(length, dtype=np.int32)}
                       for i, length in enumerate(lengths)], identity=str(tag)).repeat()
               for tag, lengths in ((1, (1, 2, 1, 2)), (2, (2, 2, 2, 2)))]
    chain = mix(members, by="tokens").filter(_positive_id)
    data = loaded(chain.batch(1), resume="exact")
    read = flat(resumed_pass(data, 12, (3,), lambda batch: batch["id"].tolist()))
    assert [value // 1000 for value in read] == [1, 2] * 6
    order = json.loads(cursor(data.train, 3))
    order[_position.PLAN]["order"]["shares"] = STATED_SHARES
    with positioned(data.train) as resumed, pytest.raises(_position.PlanChanged):
        resumed.set_state(json.dumps(order).encode())
    shuffled = mix([members[0].shuffle(5, window=2), members[1]], by="tokens").filter(_positive_id)
    # Each order of a share's rows agrees whether it can supply a batch.
    reads = ((order.batch(2), rank, 2, 0, "memory") for rank in range(2) for order in (chain, shuffled))
    assert list(starved(*reads)) == [True, True, False, False]


@READS
def test_a_token_mixture_logs_the_tokens_it_drew_of_each_member_through_a_resume(read):
    """A mixture measured in tokens logs the target tokens it drew of each member
    (`data/weighed_tokens/<member>`), those of rows a step after it refused among them, across a saved
    position and its resume (row 4119)."""
    data = loaded(_short_and_long().filter(_unless_third, reason="third").batch(1), read)
    with contextlib.closing(data.train(ONE)) as stopped:
        given, state = flat(taken(stopped, 10)), stopped.get_state()
    with positioned(data.train, state=state) as resumed:
        given += flat(taken(resumed, 10))
        statistics = data.statistics()
    refused = sum(count for name, count in statistics.items() if name.endswith("/third"))
    assert refused > 0
    assert statistics["data/weighed_tokens/short"] == len(of(1, given))
    assert statistics["data/weighed_tokens/long"] == 9 * (len(of(2, given)) + refused)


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


def test_a_schedule_that_ends_no_phase_where_its_clock_counts_is_refused(packed_pair):
    """Phases end at rising steps, or at rising tokens of at least one each, the last running on; none mix
    clocks; only a stage on the token clock, and not the last, ends where the run stands (`ending`); and a
    ramp cuts none on the token clock, as a token budget refuses one."""
    first, second = (stage(url) for url in packed_pair)
    for stages in ((), (Phase(first), Phase(second, Tokens(10))), (Phase(first, Tokens(0.5)), Phase(second)),
                   (Phase(first, Steps(2)), Phase(second, Tokens(10)))):
        with pytest.raises(ValueError):
            phases(*stages)
    one, two = packed_pair
    for entries in (((one, 3), (two, 3), (one, None)), ((one, 3), (two, 5))):
        with pytest.raises(ValueError):
            phased_packed(*entries).train(ONE)
    scheduled = scheduled_packed((one, 10), (two, None))
    with pytest.raises(TypeError):
        ramped(scheduled, Ramp(2, 2, 8)).train(ONE)
    with positioned(scheduled.train) as stream:
        ended = stream.ending(cursor(scheduled.train, 1))
    phased = phased_packed((one, 3), (two, None))
    for loader, state in ((scheduled, ended), (phased, cursor(phased.train, 1))):
        with positioned(loader.train) as stream, pytest.raises(ValueError):
            stream.ending(state)


def test_every_phase_declares_the_most_documents_a_window_of_any_phase_holds_and_counts_its_own(
        packed_pair, tmp_path):
    """Packed phases step one program: phases whose windows hold one document and four both declare four
    (`Coordinates.max_segments`). A run's statistics count every phase it has opened, the corpus both read
    once, as a run of the first alone counts it."""
    whole = document_dir(tmp_path / "whole", [[index + 1] * 7 for index in range(8)])
    short = document_dir(tmp_path / "short", [[index + 101] for index in range(32)])
    with positioned(phased_packed((whole, 2), (short, None)).train) as stream:
        laid = [batch["text_coordinates"] for batch in itertools.islice(stream, 4)]
    assert [int(each.segments.max()) for each in laid] == [1, 1, 4, 4]
    assert {each.max_segments for each in laid} == {4}

    def counted(loader: Loader) -> list[float]:
        return [count for name, count in loader.statistics().items() if name.startswith("data/rows/")]

    first, second = packed_pair
    data = phased_packed((first, 3), ({first: 1.0, second: 1.0}, None))
    cursor(data.train, 4)
    (alone,) = counted(phased_packed((first, None)))
    assert len(counted(data)) == 2 and alone in counted(data) and all(count > 0 for count in counted(data))


def test_a_corpus_that_recurs_across_phases_continues_its_order_and_repeats_nothing():
    """Three corpora at four phases' shares, each phase reading its own mixture: a corpus read in an earlier
    phase picks up where that left it, in the order it reads alone, no record of it repeated before its epoch
    ends or skipped, at shares whose scaling to whole proportions Grain truncates (1, 10 and 15) too; so does
    a member whose order its read decides (`shuffle(streamed=)`), every record of whose pass a streamed mix
    reads once."""
    def own(tag: int, size: int) -> Pipeline:
        return corpus(tag, size, f"corpus-{tag}").shuffle(tag).repeat()

    def mixed(size: int, **weights: float) -> Pipeline:
        tags = [int(name[1:]) for name in weights]
        return own(tags[0], size) if len(tags) == 1 else mix([own(tag, size) for tag in tags],
                                                             weights=list(weights.values()))

    for size, stages, steps in (
            (1000, (({"c1": 71, "c2": 20, "c3": 9}, 10), ({"c1": 15, "c2": 85}, 20),
                    ({"c1": 57, "c2": 18, "c3": 25}, 30), ({"c2": 1.0}, None)), 40),
            (200, (({"c1": 1, "c2": 10, "c3": 15}, 2), ({"c1": 1, "c2": 10, "c3": 15}, None)), 6)):
        chain = phases(*(Phase(mixed(size, **weights), None if end is None else Steps(end))
                         for weights, end in stages)).batch(8)
        read = read_of(chain, steps, seed=0)
        for tag in (1, 2, 3):
            mine = of(tag, flat(read))
            assert mine == of(tag, flat(read_of(own(tag, size).batch(1), len(mine), seed=0)))
        if size == 1000:
            assert abs(len(of(2, flat(read[10:20]))) - 68) <= 1 and len(of(2, flat(read[30:]))) == 80

    def member(tag: int) -> Pipeline:
        return corpus(tag, 40, f"member-{tag}").shuffle(7, streamed=16)

    chain = phases(Phase(mix([member(1).repeat(), member(2).repeat()]), Steps(2)), Phase(member(1).repeat()))
    firsts = of(1, flat(read_of(chain.batch(4), 11)))[:40]
    assert firsts == of(1, flat(read_of(member(1).repeat().batch(4), 10))) and len(set(firsts)) == 40
    streamed = [int(held_row["id"]) for held_row in iterate(mix([member(1), member(2)]), read="streamed")]
    for tag in (1, 2):
        assert sorted(of(tag, streamed)) == list(range(40)) != of(tag, streamed)


def _ided(tag: int, *, endless: bool = True, text: bool = False, name: str | None = None) -> Pipeline:
    """Corpus `tag`'s 400 records, each its id (and three tokens of `text`, where asked), read on past its
    end where `endless`, by `name` (`corpus-<tag>` where given none)."""
    held_rows = (Indexed(tag, 400) if not text else
                 [{"id": np.int32(1000 * tag + at), "text": np.full(3, 3, np.int32)} for at in range(400)])
    chain = Pipeline(Memory(held_rows), name=name or f"corpus-{tag}")
    return chain.repeat() if endless else chain


REORDERED = {
    # A shuffle of the whole mix of finite corpora, its first phase's records scattered over every one.
    "whole": lambda: (mix([_ided(1, endless=False), _ided(2, endless=False)]).shuffle(5).batch(8),
                      mix([_ided(1), _ided(3)], weights=(0.25, 0.75)).batch(8)),
    "window": lambda: (mix([_ided(1), _ided(2)]).shuffle(5, window=16).batch(8),
                       mix([_ided(1), _ided(3)]).batch(8)),
    "seeded": lambda: (mix([_ided(1), _ided(2)], seed=3).shuffle(5, window=16).batch(8),
                       mix([_ided(1), _ided(3)]).batch(8)),
    "both": lambda: (mix([_ided(1), _ided(2)]).shuffle(5, window=16).batch(8),
                     mix([_ided(1), _ided(3)]).shuffle(6, window=8).batch(8)),
    "alone": lambda: (mix([_ided(1), _ided(2)]).shuffle(5, window=16).batch(8), _ided(1).batch(8)),
    # Two stores of one name in its mix, each its own corpus by its place there.
    "named-alike": lambda: (
        mix([_ided(1, name="same"), _ided(2, name="same")]).shuffle(5, window=16).batch(8),
        _ided(1, name="same").batch(8)),
    "member": lambda: (mix([_ided(1).shuffle(2, window=8), _ided(2)]).batch(8),
                       mix([_ided(1), _ided(3)]).batch(8)),
    # Its batches shuffled within windows of four, of which the first phase trains three.
    "batches": lambda: (mix([_ided(1), _ided(2)]).batch(8).shuffle(5, window=4),
                        mix([_ided(1), _ided(3)]).batch(8)),
}


@pytest.mark.parametrize("read", ["memory", "indexed"])
@pytest.mark.parametrize("case", sorted(REORDERED))
def test_a_corpus_a_phase_shuffled_after_its_mix_continues_in_the_next_with_each_record_trained_once(case,
                                                                                                    read):
    """Phases of one global order sharing a corpus, the first moving its rows after the corpus is drawn and so
    training some records past the count its mix drew and leaving some before it: the next phase starts at
    the first it left and draws past those it trained, the first places left in order, and a read stopped in
    either phase resumes (row 5522)."""
    first, second = REORDERED[case]()
    loader = loaded(phases(Phase(first, Steps(3)), Phase(second)), read)
    steps = resumed_pass(loader, 12, (2, 5), lambda batch: batch["id"].tolist())
    before, after = (of(1, flat(held_steps)) for held_steps in (steps[:3], steps[3:]))
    assert before != sorted(before) and len(set(before)) == len(before)
    left = [place for place in range(len(before) + len(after) + 400) if place not in set(before)]
    assert sorted(after) == left[:len(after)]


@pytest.mark.parametrize("switches", [(3,), (2, 5)], ids=["opening-shuffled", "middle-shuffled"])
def test_a_schedules_stage_shuffled_after_its_mix_continues_its_corpus_where_the_run_ended_it(switches):
    """A token boundary inside a shuffled mix window continues the same records as the corresponding step
    curriculum, also after an earlier phase has trained some rows."""
    chains = [mix([_ided(1, text=True), _ided(at + 2, text=True)]) for at in range(len(switches) + 1)]
    chains[-2] = chains[-2].shuffle(5, window=16)

    def loader(ends) -> Loader:
        return loaded(phases(*(Phase(chain.batch(8), end) for chain, end in zip(chains, ends, strict=True))))

    with positioned(loader([*map(Steps, switches), None]).train) as stream:
        expected = taken(stream, 12)
    token_clock = loader([*(Tokens((at + 1) * 10**9) for at in range(len(switches))), None])
    given, position = [], None
    for until in (*switches, len(expected)):
        with positioned(token_clock.train, state=position) as stream:
            assert isinstance(stream, PhasedStream)
            given.extend(taken(stream, until - len(given)))
            if until != len(expected):
                position = stream.ending(stream.get_state())
    assert given == expected
    middle = of(1, flat(given[(0, *switches)[-2]:switches[-1]]))
    trained = of(1, flat(given))
    assert middle != sorted(middle) and len(set(trained)) == len(trained)


@pytest.mark.parametrize(("read", "clock"), [("memory", "steps"), ("indexed", "steps"), ("streamed", "steps"),
                                             ("indexed", "tokens"), ("streamed", "tokens")])
def test_a_token_mixture_recurring_in_a_later_phase_continues_each_member_where_it_stopped(read, clock):
    """Members weighted alike by tokens, one target a row against nine, read nine rows of the first for each
    of the second; a later phase that mixes them again reads each on from the rows the first trained: from
    memory in one global order, else each phase its own stream (row 5475), and on the token clock from the
    position the step that ended the phase left, after four batches read past it."""
    end = Steps(10) if clock == "steps" else Tokens(40)
    train = loaded(phases(Phase(_short_and_long(), end), Phase(_short_and_long())).batch(1), read).train
    with positioned(train) as stream:
        batches = list(itertools.islice(stream, 10 if clock == "tokens" else 40))
        if clock == "tokens":
            place = stream.get_state()
            list(itertools.islice(stream, 4))
    if clock == "tokens":
        with positioned(train) as then:
            assert isinstance(then, StepPhases)
            then.ending(place)
            batches += itertools.islice(then, 30)
    assert [batch[PHASE].index for batch in batches] == [0] * 10 + [1] * 30
    given = flat(ids(batches))
    assert len(of(1, given[:10])) == 9
    for tag in (1, 2):
        assert of(tag, given) == list(range(len(of(tag, given))))


def test_phases_of_other_batches_each_read_their_own_steps_in_their_own_rows():
    """Phases batched by 8, 4 and 8 read their steps from step 1 and step 4, the corpus they share read on in
    its own order (rows 3940, 4812); and a pass of 64 records by phases of 8, then 4 from step 2, takes
    fourteen steps, as a ramp's stages count theirs (`Loader.stages`)."""
    first = corpus(1, 64).shuffle(0).repeat()
    read = read_of(phases(Phase(first.batch(8), Steps(1)), Phase(first.batch(4), Steps(4)),
                          Phase(first.batch(8))), 6)
    assert [len(batch) for batch in read] == [8, 4, 4, 4, 8, 8]
    assert flat(read) == flat(read_of(first.batch(4), 9))
    assert loaded(phases(Phase(first.batch(8), Steps(2)), Phase(first.batch(4)))).steps_per_epoch == 14


# --- the batch ramp: MaxText's schedule ----------------------------------------------------


def indexed_data(records: int, batch: int, seed: int = 0) -> Loader:
    """Records that say which they are, compiled to the global order every dataset reads through."""
    return compile(corpus(1, records).shuffle(seed).repeat().batch(batch), seed=seed, loading=READ)


def test_a_ramp_that_cannot_be_run_is_refused():
    """A schedule of no stage, or whose stages no share of the readers, no window or no stream can be cut by:
    only a stream whose position is a global record count is ramped."""
    for ramp, final in ((Ramp(4, 2, 48), 4), (Ramp(4, 2, 48), 3), (Ramp(4, 3, 48), 8), (Ramp(0, 2, 48), 8),
                        (Ramp(4, 2, 0), 8)):
        with pytest.raises(ValueError):
            ramp.stages(final)
    with positioned(ramped(indexed_data(64, 8), Ramp(6, 2, 48)).train, DataPartition(0, 4)) as stream, \
            pytest.raises(ValueError):
        next(stream)
    for refused in (lambda: DataPartition(window=0), lambda: Ramp(8, 8, 24).stages(16, window=0)):
        with pytest.raises(ValueError):
            refused()

    class OwnBatches:
        def __iter__(self):
            return self

        def __next__(self):
            return {"id": np.zeros((4,), np.int32)}

    class ShardOffset(OwnBatches):
        def get_state(self):
            return {"next_index": 3}

        def set_state(self, state):
            pass

    for stream in (OwnBatches, ShardOffset):
        with pytest.raises(TypeError):
            ramped(Loader(train=lambda partition, stream=stream: stream(), val=None, records=64, batch=8),
                   Ramp(4, 4, 16)).train(ONE)


def test_each_aligned_stage_begins_from_its_own_schedule_and_one_left_no_step_is_dropped():
    """A stage begins at the update boundary at or after its own start, not after the moved start before it,
    and one whose start and the next's meet there is gone; a run's length and intervals count the ramp's
    steps as the trainer's stream cuts them, an epoch's last step the one that completes it."""
    ramp = Ramp(start=4, increment=4, samples=12)
    for window, stages in ((1, ((4, 0), (8, 4), (12, 12), (16, 24))), (2, ((4, 0), (12, 8), (16, 32))),
                           (4, ((4, 0), (16, 16)))):
        assert ramp.stages(16, window=window) == tuple(Stage(batch, records) for batch, records in stages)
    for schedule, batch, records, steps in (
            *((Ramp(2, 2, 16), 4, records, (steps,)) for records,
              steps in ((5, 3), (16, 8), (17, 9), (40, 14),
                                                                          (41, 15))),
            (Ramp(8, 8, 32), 16, 64, (6, 10))):
        data = ramped(Loader(train=lambda partition: iter(()), val=None, records=records, batch=batch,
                             tail="read"), schedule)
        assert tuple(data.epoch_steps(epoch) for epoch in range(1, len(steps) + 1)) == steps
    data = ramped(indexed_data(64, 16), Ramp(8, 8, 24))
    assert TrainerConfig(epochs=1).total_steps(data) == 6
    config = TrainerConfig(epochs=1, accumulation=2)
    assert config.total_steps(data) == config.eval_interval(data) == config.checkpoint_interval(data) == 6


@pytest.mark.parametrize(("records", "keep", "passes", "real"), [
    (6, False, None, [4]), (7, True, None, [4, 3]), (5, True, None, [4, 1]), (12, False, 2, [4] * 6),
    (12, True, 2, [4] * 6)])
def test_a_ramp_over_an_order_that_ends_takes_the_steps_that_hold_its_records(records, keep, passes, real):
    """An order read once in batches of six under a ramp of four-record steps takes the steps its tail policy
    counts, the last holding the order's last records real and the rest filled, never a step of padding
    alone; one whose batches repeat reads every pass."""
    order = corpus(1, records)
    order = (order.batch(6, drop_remainder=not keep).repeat(passes) if passes
             else order.repeat(1).batch(6, drop_remainder=not keep))
    data = ramped(compile(order, loading=READ), Ramp(4, 2, 100))
    assert data.epoch_steps(passes or 1) == len(real)
    with positioned(data.train) as stream:
        steps = list(stream)
    valid = [np.asarray(step.get(VALID_ROWS, np.ones(4, bool)), bool) for step in steps]
    assert [int(each.sum()) for each in valid] == real
    given = flat(step["id"][each].tolist() for step, each in zip(steps, valid, strict=True))
    assert sorted(given) == sorted(1000 + at for at in range(sum(real) // (passes or 1))
                                   for _ in range(passes or 1))


def test_a_ramped_stream_reads_the_flat_streams_records_and_resumes_on_those_it_had_not_read():
    """A ramp cuts its steps out of the flat stream's own order, its position the records read: of a shuffled
    corpus, of batches a shuffle moves, whose count inside a batch names rows it moved, and through a
    captioned dataset's tokenized stream; restored in place, on a fresh read, on two shares and, inside its
    first batch, on four."""
    def lengths(captions):
        return {"length": np.asarray([len(caption) for caption in captions], np.int32)}

    rows = [{"id": np.int32(1000 + at), "caption": f"caption {at}"} for at in range(64)]
    captioned = (Pipeline(Memory(rows))
                 .shuffle(0).repeat().batch(4).map(EncodeCaptions(lengths, declared="lengths@1")))
    for chain in (corpus(1, 64).shuffle(0).repeat().batch(4),
                  corpus(1, 64).repeat().batch(4).shuffle(7, window=3), captioned):
        data = loaded(chain, seed=0)
        order = flat(taken(data.train(ONE), 24))
        build = ramped(data, Ramp(start=2, increment=1, samples=6)).train
        with positioned(build) as stream:
            first, state = taken(stream, 4), stream.get_state()
            rest = list(itertools.islice(stream, 20))
            stream.set_state(state)
            assert taken(stream, 6) == ids(rest)[:6]
        steps = first + ids(rest)
        assert [len(step) for step in steps] == [2, 2, 3] + [4] * 21
        assert flat(steps) == order[:len(flat(steps))] and _position.read(state).records == 11
        assert all(len(step["length"]) == len(step["id"]) for step in rest if "length" in step)
        for samples, shares, sizes, stops in ((8, 2, [2, 2, 2, 2, 4, 4], (3, 4)),
                                              (2, 4, [2, 4, 4, 4, 4], (1,))):
            build = ramped(data, Ramp(start=2, increment=2, samples=samples)).train
            whole = pooled(build, 1, len(sizes))
            assert list(map(len, whole)) == sizes
            for stop in stops:
                where = cursor(build, stop, DataPartition(1, 2) if shares == 2 else ONE)
                assert _position.read(where).records == 2 * stop
                for processes in (1, shares):
                    assert pooled(build, processes, len(sizes) - stop, where) == whole[stop:]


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


class Composite(Regression):
    """`Regression` whose statistics are a pair it reduces itself, which an accumulation window keeps by
    replaying the window's batches."""

    def loss(self, variables, batch, step):
        errors = self.errors(variables, batch)
        return (jnp.sum(errors), jnp.asarray(errors.shape[0], errors.dtype)), Aux({})

    def reduce_loss(self, stats):
        total, count = stats
        return total / count, count > 0


class Pooled(Regression):
    """`Regression` as its records' summed error and their count, which an accumulation window pools."""

    def loss(self, variables, batch, step):
        errors = self.errors(variables, batch)
        return Ratio(jnp.sum(errors), jnp.asarray(errors.shape[0], errors.dtype)), Aux({})


class Rejecting(Pooled):
    """`Pooled` whose loss is not finite on a batch holding the record `rejected`, its kernel frozen where
    `frozen`: resident on the accelerator beside a host-master run's moving weights."""

    def __init__(self, rejected: int, *, frozen: bool = False):
        super().__init__()
        self.rejected, self.frozen = rejected, frozen

    def fresh_variables(self, key, held):
        variables = super().fresh_variables(key, held)
        return freeze(variables, lambda path: "kernel" in str(path)) if self.frozen else variables

    def loss(self, variables, batch, step):
        stats, aux = super().loss(thaw(variables), batch, step)
        poisoned = jnp.any(batch["id"] == self.rejected)
        return Ratio(jnp.where(poisoned, jnp.inf, stats.total), stats.mass), aux


class TokenCounted(Regression):
    """`Regression` whose records each commit `id % 3 + 1` real tokens, so a run's steps commit unevenly."""

    counts_tokens = True

    def scored_tokens(self, batch):
        return np.asarray(batch["id"]) % 3 + 1


def trainer_of(objective, directory: Path | None = None, *, rate=0.5, mesh=None, host=(), advanced=None,
               **settings) -> Trainer:
    """A trainer of `objective` by plain SGD at `rate`, its checkpoints in `directory` where given."""
    return Trainer(objective, rate if isinstance(rate, optax.GradientTransformation) else optax.sgd(rate),
                   key=jax.random.key(0), mesh=MeshSpec() if mesh is None else mesh,
                   advanced=TrainerAdvanced(layout=Layout(host=host, min_shard=1, tolerance=1.0),
                                            **(advanced or {})),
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


def endless_chains(name: str) -> tuple[Pipeline, Pipeline]:
    """A chain a fit reads without being given a repeat, and the chain it reads: phases or a mix whose corpora
    repeat themselves as written; phases of passes batched on their own repeated after each phase's batch; and
    phases or a mix whose repeats are bounded, repeated before the batch."""
    first, second = corpus(1, 64).shuffle(0), corpus(2, 64).shuffle(1)
    if name in ("phases", "mix"):
        chain = (phases(Phase(first.repeat(), Steps(3)), Phase(second.repeat())) if name == "phases"
                 else mix([first.repeat(), second.repeat()])).batch(8)
        return chain, chain
    if name == "batched-phases":
        chain = phases(Phase(first.batch(8), Steps(3)), Phase(second.batch(8)))
        return chain, chain.repeat()
    bounded = (phases(Phase(first.repeat(), Steps(2)), Phase(second)).take(16) if name == "bounded-phases"
               else mix([first.repeat().take(12), second.repeat().take(12)]))
    return bounded.batch(8), bounded.repeat().batch(8)


@pytest.mark.parametrize("name", ["phases", "mix", "batched-phases", "bounded-phases", "bounded-mix"])
def test_a_fit_repeats_a_chain_only_where_its_read_can_end(name):
    """A fit reads a dataset without a repeat endlessly by adding one where its read can end
    (`analysis.reach`), landing where the chain written with that repeat lands."""
    chain, read = endless_chains(name)
    assert_alike(trainer_of(Regression()).fit(chain, steps=5),
                trainer_of(Regression()).fit(compile(read, seed=0), steps=5), f"{name} as the fit reads it")


def test_a_fit_over_phases_of_other_batches_steps_each_in_updates_of_its_own():
    """A fit accumulating two steps an update over phases of 16, 8 and 16 records a step compiles a program a
    batch and trains as the three phases fitted one after another, no update spanning two phases; a phase of
    another batch that begins inside an update is refused at the read's first batch."""
    corpora = [corpus(tag, 64).shuffle(tag).repeat() for tag in (1, 2, 3)]
    batches, ends = (16, 8, 16), (2, 6, 8)
    phased = phases(*(Phase(held_corpus.batch(batch), None if end is None else Steps(end))
                      for held_corpus, batch, end in zip(corpora, batches, (*ends[:-1], None), strict=True)))
    with Compiles("step") as compiles:
        state = trainer_of(Regression(), accumulation=2).fit(loaded(phased), steps=ends[-1])
    assert int(state.step) == ends[-1] and compiles.count == 2
    chained = None
    for held_corpus, batch, end in zip(corpora, batches, ends, strict=True):
        chained = trainer_of(Regression(), accumulation=2).fit(loaded(held_corpus.batch(batch)), steps=end,
                                                              state=chained)
    assert_alike(state, chained, "phases fitted one after another")
    for end in (4, 3):
        train = loaded(phases(Phase(corpora[0].batch(16), Steps(end)), Phase(corpora[0].batch(8)))).train
        with (positioned(train, DataPartition(window=2)) as stream,
              pytest.raises(ValueError) if end % 2 else contextlib.nullcontext()):
            next(stream)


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


def test_a_cooldown_branch_ends_a_schedules_stage_where_a_run_decayed_there_does():
    """A cooldown branch from before a schedule's first stage ends trains across its end, at the step whose
    commit brings the branch's own tokens there: it scores, bit for bit, what a run whose rate decays from the
    same step does. One longer than the tokens left reads to the schedule's end and records no score; and the
    run either left trains on as one with no cooldown."""
    held_out, peak = corpus(3, 16).batch(8), 0.5
    constant = optax.inject_hyperparams(optax.sgd)(learning_rate=peak)

    def run(data, rate=constant, tracker=None, **fit):
        return trainer_of(TokenCounted(), rate=rate, tracker=tracker).fit(data, log_every=1,
                                                                          validation=held_out,
                                                                          **fit)

    branch, decayed, data = RecordingTracker(), RecordingTracker(), scheduled_records()
    branched = run(data, tracker=branch, steps=8, eval_every=8,
                   cooldowns=Cooldowns(at=(2,), length=4, shape="linear"))
    decaying = optax.inject_hyperparams(optax.sgd)(learning_rate=optax.join_schedules(
        [optax.constant_schedule(peak), optax.linear_schedule(peak, 0.0, 4)], [2]))
    run(data, decaying, decayed, steps=6, eval_every=6)
    committed = committed_by(decayed)
    assert committed[1] < 50 <= committed[-1], "the branch's steps cross the stage's end"
    finals = [scalars["val/loss"] for _, scalars in decayed.scalars if "val/loss" in scalars]
    scored = {step: scalars["cooldown/val/loss"] for step, scalars in branch.scalars
              if "cooldown/val/loss" in scalars}
    assert scored == {2: finals[-1]}
    assert_alike(branched, run(data, steps=8, eval_every=8), "the run a branch left")

    past, ending = RecordingTracker(), scheduled_records(30, 60)
    branched = run(ending, tracker=past, eval_every=1,
                   cooldowns=Cooldowns(at=(1,), length=12, shape="linear"))
    assert not any("cooldown/val/loss" in scalars for _, scalars in past.scalars)
    assert_alike(branched, run(ending, eval_every=1), "the run a branch past the end left")


RECORDS, SEED = 4096, 7


def stitched_data(batch: int) -> Loader:
    """The order `indexed_data` compiles, read straight off plain Grain at `batch` records a step, behind a
    position that counts records and so carries on at another batch."""
    def train(partition: DataPartition) -> GlobalStream:
        def open_at(offset: int, _: frozenset[str]):
            order = pygrain.MapDataset.source(Indexed(1, RECORDS)).seed(SEED).shuffle(SEED).repeat(None)
            mine = order[offset + partition.index::partition.count]
            return Lowered(mine.to_iter_dataset(pygrain.ReadOptions(1, 8)).batch(partition.rows(batch)), {})

        order = {"records": RECORDS, "reshuffled from seed": SEED}
        return GlobalStream(open_at, batch, Plan("global", Manifest({}), order), READ)

    return Loader(train=train, val=None, records=RECORDS, batch=batch)


def test_a_ramped_run_lands_where_the_fixed_batch_runs_stitched_together_land(tmp_path):
    """Three stages of a ramp against three runs at those batches, each carrying on where the last left the
    data (a saved position is a record count over an order the batch does not enter): one update a step, and
    the same parameters, killed inside the second stage and resumed too. The log reports the records an
    interval read over its wall time, summed a step."""
    ramp, final = Ramp(start=8, increment=8, samples=64), 24
    data, tracker = ramped(indexed_data(RECORDS, final, SEED), ramp), RecordingTracker()
    assert [each.batch for each in ramp.stages(final)] == [8, 16, 24]
    whole = trainer_of(Regression(), tmp_path / "ramped", tracker=tracker).fit(data, steps=9, log_every=6,
                                                                              checkpoint_every=5)
    for steps, batch in ((4, 8), (6, 16), (9, 24)):
        stitched = trainer_of(Regression(), tmp_path / "stitched").fit(stitched_data(batch), steps=steps,
                                                                      log_every=100, checkpoint_every=None)
    assert int(whole.step) == int(whole.updates) == int(stitched.step) == 9
    assert_alike(whole, stitched, "the runs stitched together")
    resumed = trainer_of(Regression(), kept_until(tmp_path / "ramped", "resumed")).fit(data, steps=9,
                                                                                      log_every=100)
    assert_alike(whole, resumed, "the ramp resumed inside its second stage")
    scalars = next(held_scalars for step, held_scalars in tracker.scalars
                   if step == 6 and "train/samples_per_sec" in held_scalars)
    assert scalars["train/samples_per_sec"] == pytest.approx(
        (4 * 8 + 2 * 16) / (scalars["train/step_time_ms"] * 6 / 1000), rel=1e-6)


@pytest.mark.parametrize("objective", [Pooled, Composite], ids=["pooled", "replayed"])
def test_a_ramp_stage_begins_where_an_update_does_and_an_update_pools_one_stage(objective, tmp_path):
    """The stage of sixteen, due inside an update of two steps, begins at the next: four steps land where
    batches of the updates' records land, whether the window pools its statistics or replays its batches, its
    slots the new stage's from there. A resume where the stage of a replayed window begins replaces the slots
    its checkpoint held; a window part filled with another batch is refused."""
    samples, batches = (24, (16, 16)) if objective is Pooled else (16, (16, 32))
    ramp = Ramp(start=8, increment=8, samples=samples)
    assert ramp.stages(16, window=2) == (Stage(8, 0), Stage(16, 32 if objective is Pooled else 16))
    data = ramped(indexed_data(RECORDS, 16, SEED), ramp)
    state = trainer_of(objective(), accumulation=2).fit(data, steps=4, log_every=100)
    for steps, batch in enumerate(batches, 1):
        stitched = trainer_of(objective(), tmp_path / "stitched").fit(stitched_data(batch), steps=steps,
                                                                     log_every=100, checkpoint_every=None)
    assert int(state.step) == 4 and int(state.updates) == int(stitched.updates) == 2
    assert_alike(state, stitched, "batches of each update's records", tolerance=1e-6)
    if objective is Pooled:
        assert ramp.steps_for(64, 16, window=2) == 6
        return
    staged = trainer_of(objective(), tmp_path / "ramp", accumulation=2).fit(data, steps=2, log_every=100)
    assert staged.accumulation is not None and jax.tree.leaves(staged.accumulation.batches)[0].shape[1] == 8
    resumed = trainer_of(objective(), tmp_path / "ramp", accumulation=2).fit(data, steps=4, log_every=100)
    assert_alike(state, resumed, "resumed where the stage of sixteen begins")
    part_filled = trainer_of(objective(), accumulation=2).fit(indexed_data(256, 32), steps=1, log_every=100)
    with pytest.raises(ValueError):
        trainer_of(objective(), accumulation=2).fit(data, steps=4, log_every=100, state=part_filled)


@pytest.mark.parametrize("route", ["resident", "host", "host-frozen", "resumed"])
def test_a_window_a_rejection_emptied_still_closes_where_a_ramp_stage_begins(route, tmp_path):
    """A rejected step drops what its window held, and the window still closes where it would have, so the
    ramp's stages begin where updates end (`Accumulation.spanned`): rejecting step 0 of two eight-record
    steps, then sixteen, two to an update, step 1 alone commits the first update and steps 2 and 3 the
    second, the variables on the devices or the host, and in a run resumed at the stage's start."""
    data = ramped(indexed_data(RECORDS, 16, SEED), Ramp(start=8, increment=8, samples=16))
    with positioned(data.train, DataPartition(window=2)) as stream:
        rejected = int(next(stream)["id"][0])

    def trainer() -> Trainer:
        return trainer_of(Rejecting(rejected, frozen=route == "host-frozen"),
                          tmp_path / "run" if route == "resumed" else None, accumulation=2,
                          host=("variables",) if route.startswith("host") else (),
                          advanced={"dynamic_scale": True})

    if route == "resumed":
        trainer().fit(data, steps=2, log_every=100, checkpoint_every=2)
    state = trainer().fit(data, steps=4, log_every=100)
    assert (int(state.step), int(state.microstep), int(state.updates)) == (4, 3, 2)


def test_a_resumed_runs_step_compiled_ahead_reads_the_batch_its_resume_reads(tmp_path):
    """The batch a resumed run's first step is compiled ahead over (`first_step_batch`) is the one its resume
    reads, its stream cut as fit cuts it: a ramp of eight, sixteen, then twenty-four, two steps to an update,
    drops the stage of sixteen no update begins (row 3917)."""
    data = ramped(indexed_data(RECORDS, 24, SEED), Ramp(start=8, increment=8, samples=16))
    with positioned(data.train, DataPartition(window=2)) as stream:
        read = taken(stream, 3)
    assert [len(batch) for batch in read] == [8, 8, 24]
    trainer_of(Pooled(), tmp_path, accumulation=2).fit(data, steps=2, log_every=100, checkpoint_every=2)
    batch = first_step_batch(trainer_of(Pooled(), tmp_path, accumulation=2), data, steps=6)
    assert np.asarray(batch["id"]).tolist() == read[2]


@pytest.mark.mesh
def test_invalid_ramp_and_fixed_batch_shapes_are_refused_before_training():
    for size, start, mesh, micro, failure in (
        (12, 4, MeshSpec(), 1, ValueError), (24, 8, MeshSpec(stage=2), 6, ValueError),
        (8, None, MeshSpec(fsdp=2, stage=2), 4, LayoutRefused), (6, None, MeshSpec(), 1, ValueError),
    ):
        trainer = trainer_of(Regression(), mesh=mesh, microbatches=micro)
        data = indexed_data(256, size)
        with pytest.raises(failure):
            trainer.fit(data if start is None else ramped(data, Ramp(start, start, 16)), steps=2,
                        log_every=100)
        assert start is not None or trainer.executable is None
