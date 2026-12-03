"""The chain surface: stores carry the verbs, mix reads members of every kind, holdout splits by identity."""

import collections
import dataclasses
import hashlib
import itertools
import json
from dataclasses import dataclass

import grain.python as grain
import numpy as np
import pytest
from data_support import Questioned, WideDraw
from sampling_gate import assert_draws_as_declared

from dew.data import (
    Dataset,
    Files,
    Loading,
    Memory,
    Phase,
    Steps,
    Tokens,
    concat,
    from_grain,
    from_hf,
    from_iter,
    mix,
    phases,
    text,
)
from dew.data.cache import Cache
from dew.data.compile import compile, iterate
from dew.data.dataset import DataPartition, GlobalStream
from dew.data.pipeline import Configured, ObjectiveData, Pipeline, Rejected
from dew.data.plan import Manifest

READ = Loading(workers=0, threads=1, read_buffer=2, worker_buffer=1)


def rows(origin: str, count: int = 64) -> list[dict]:
    return [{"origin": origin, "i": index} for index in range(count)]


def test_a_mix_reads_memory_grain_and_files_members_at_their_shares(tmp_path):
    """Three kinds of store in one mix, each its own share of every step."""
    path = tmp_path / "tickets.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows("files")))
    memory, counter = Memory(rows("memory")), from_grain(grain.MapDataset.source(rows("grain")), "counter")
    members = [memory.shuffle(1).repeat(), counter.shuffle(2).repeat(), Files(path.as_uri()).named("tickets")
               .shuffle(3).repeat()]
    assert all(isinstance(member, Dataset) for member in (memory, counter, *members))
    data = compile(mix(members, weights=[0.5, 0.25, 0.25]).batch(8), read="indexed", provision=True,
                   loading=READ)
    stream = data.train(DataPartition())
    try:
        origins = np.concatenate([batch["origin"] for batch in itertools.islice(stream, 32)])
    finally:
        stream.close()
    # A mix places each member's records at its exact share of every prefix of the order, 2:1:1 here.
    counts = {origin: int(np.sum(origins == origin)) for origin in ("memory", "grain", "files")}
    assert counts == {"memory": 128, "grain": 64, "files": 64}


@pytest.fixture
def grain_rows():
    return grain.MapDataset.source(rows("filtered", 16))


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("partition", [DataPartition(), DataPartition(1, 2)])
def test_filtered_grain_roots_refuse_global_record_count_batches(grain_rows, mixed, partition):
    filtered = grain_rows.filter(lambda row: row["i"] % 3 != 0)
    member = from_grain(filtered.shuffle(1), "filtered@1").repeat()
    chain = mix([member, member]) if mixed else member
    data = compile(chain.batch(4), read="indexed", loading=READ)
    assert data.plan is not None and data.plan.lowering == "global"
    reader = data.train(partition)
    assert isinstance(reader, GlobalStream)
    try:
        with pytest.raises(ValueError):
            list(itertools.islice(reader, 8))
    finally:
        reader.close()


@pytest.mark.parametrize("mixed", [False, True])
def test_filtered_memory_roots_compact_before_global_counts_and_share_cuts(grain_rows, mixed):
    filtered = grain_rows.filter(lambda row: row["i"] % 3 != 0)
    member = Memory(filtered, identity="filtered@1").repeat()
    chain = mix([member, member]) if mixed else member
    data = compile(chain.batch(4), read="indexed", loading=READ)
    whole, resumed = data.train(DataPartition()), data.train(DataPartition())
    assert isinstance(whole, GlobalStream) and isinstance(resumed, GlobalStream)
    shares = [data.train(DataPartition(index, 2)) for index in range(2)]
    try:
        first = next(whole)["i"]
        saved = whole.get_state()
        expected = next(whole)["i"]
        resumed.set_state(saved)
        np.testing.assert_array_equal(next(resumed)["i"], expected)
        interleaved = np.stack([next(reader)["i"] for reader in shares], axis=-1).reshape(-1)
        np.testing.assert_array_equal(interleaved, first)
        assert np.all(first % 3 != 0) and np.all(expected % 3 != 0)
    finally:
        for reader in (whole, resumed, *shares):
            assert isinstance(reader, GlobalStream)
            reader.close()


HOLDOUT_SHARES = (0.85, 0.05, 0.1)
"""The 3-way holdout's requested shares: train, validation and test."""

HOLDOUT_SEEDS = 64
"""The holdout-shares site's declared corpora, each of HOLDOUT_RECORDS records (the sampling gate's)."""

HOLDOUT_RECORDS = 500
"""The records of each drawn corpus the holdout's shares are counted over."""


def test_a_holdouts_parts_take_their_shares_as_a_fair_draw_would():
    """Over drawn corpora (their identities a seed's own), a 3-way holdout's parts take their requested
    shares as a fair draw would (the sampling gate): a record's identity hashes it into its part as a
    uniform draw would, so no part is favoured."""

    def counts(seed):
        corpus = Memory(rows(f"s{seed}", HOLDOUT_RECORDS))
        parts = corpus.holdout(val=HOLDOUT_SHARES[1], test=HOLDOUT_SHARES[2])
        return np.asarray([sum(1 for _ in iterate(part, read="memory", loading=READ)) for part in parts])

    assert_draws_as_declared(counts, HOLDOUT_SHARES, "holdout shares", seeds=HOLDOUT_SEEDS)


def test_holdout_puts_each_record_in_one_part_by_its_identity_the_same_in_every_read():
    """A 3-way holdout: the parts are disjoint and together every record, the same whether the store
    is read whole or streamed, with the steps replayed on each (their shares,
    `test_a_holdouts_parts_take_their_shares_as_a_fair_draw_would`)."""
    corpus = Memory(rows("a", 400)).map(lambda row: {**row, "seen": True})
    train, val, test = corpus.holdout(val=0.05, test=0.1)

    def keys(part, read):
        return {(row["origin"], int(row["i"])) for row in iterate(part, read=read, loading=READ)
                if row["seen"]}

    parts = [keys(part, "memory") for part in (train, val, test)]
    assert [keys(part, "streamed") for part in (train, val, test)] == parts
    assert sum(map(len, parts)) == len(set().union(*parts)) == 400
    # With a key, a document's other versions land in its part: the split follows "i" alone.
    revised = Memory([{**row, "origin": "a2"} for row in rows("a", 400)])
    revised = revised.map(lambda row: {**row, "seen": True})
    by_key = [{i for _, i in keys(part, "memory")} for part in corpus.holdout(0.1, key="i")]
    assert by_key == [{i for _, i in keys(part, "memory")} for part in revised.holdout(0.1, key="i")]
    first, held = Memory(rows("c", 10)).holdout(records=3)
    assert [int(row["i"]) for row in iterate(held, read="memory")] == [0, 1, 2]
    assert [int(row["i"]) for row in iterate(first, read="memory")] == list(range(3, 10))


@dataclasses.dataclass(frozen=True)
class SplitMemory(Memory):
    """Records in memory with named splits of their own beside them, as a Hub repository holds."""

    splits: tuple[tuple[str, tuple], ...] = ()

    def with_split(self, name: str) -> Memory:
        return Memory(dict(self.splits)[name], identity=f"{self.identity}:{name}")


def test_holdout_returns_each_of_the_named_splits_a_store_holds_after_its_own():
    """`holdout(split=("validation", "test"))` returns the store's default records, then each
    named split in order, with the steps replayed on each."""
    store = SplitMemory(rows("train", 3), identity="splits", splits=(
        ("validation", tuple(rows("validation", 2))), ("test", tuple(rows("test", 1)))))
    parts = store.map(lambda row: {**row, "seen": True}).holdout(split=("validation", "test"))
    assert [[(row["origin"], int(row["i"])) for row in iterate(part, read="memory") if row["seen"]]
            for part in parts] == [[("train", 0), ("train", 1), ("train", 2)],
                                   [("validation", 0), ("validation", 1)], [("test", 0)]]
    assert len(store.holdout(split="test")) == 2
    with pytest.raises(ValueError):
        store.holdout(split=("test", "test"))


@pytest.mark.parametrize("read", ["memory", "streamed"])
@pytest.mark.parametrize("key", [None, "identity"])
@pytest.mark.parametrize("nested", ["mapping", "arrays", "object_array"])
def test_holdout_ignores_mapping_order_at_every_depth(read, key, nested):
    original = []
    reordered = []
    for index in range(64):
        first = {"z": np.arange(3, dtype=np.int32), "a": index}
        second = {"a": index, "z": np.arange(3, dtype=np.int32)}
        if nested == "arrays":
            first, second = [first, b"document"], [second, b"document"]
        elif nested == "object_array":
            first, second = np.asarray([first], dtype=object), np.asarray([second], dtype=object)
        original.append({"identity": first, "id": index})
        reordered.append({"id": index, "identity": second})

    def parts(documents):
        return [{int(row["id"]) for row in iterate(part, read=read, loading=READ)}
                for part in Memory(documents).holdout(0.5, key=key)]

    first, second = parts(original), parts(reordered)
    assert first[0].isdisjoint(first[1])
    assert first[0] | first[1] == set(range(64))
    assert first == second


def test_canonical_holdout_moves_unsorted_splits_but_keeps_sorted_and_scalar_hashes():
    from dew.data.sources.codec import encode

    original = [{"z": index, "a": {"z": "document", "a": index}} for index in range(200)]
    ordered = [{"a": {"a": index, "z": "document"}, "z": index} for index in range(200)]

    def legacy(documents, key=None):
        return {row["z"] for row in documents
                if int.from_bytes(hashlib.sha256(encode(row if key is None else row[key])).digest()[:8],
                                  "big") < 2**63}

    def held(documents, key=None):
        _, validation = Memory(documents).holdout(0.5, key=key)
        return {int(row["z"]) for row in iterate(validation, read="memory", loading=READ)}

    assert held(original) == held(ordered) == legacy(ordered)
    assert held(original) != legacy(original)
    assert held(original, "z") == legacy(original, "z")


def add_draw(row, rng):
    draw = np.int64(rng.integers(1, 2**16))
    return {**row, "value": row["value"] + draw, "draw": draw}


def double(row):
    return {**row, "value": 2 * row["value"]}


@dataclass(frozen=True)
class Draw(grain.RandomMapTransform):
    def random_map(self, row, rng):
        return add_draw(row, rng)


def draw_step(metadata):
    return Draw()


@dataclass(frozen=True)
class ObjectiveDraw(grain.RandomMapTransform):
    def random_map(self, row, rng):
        return {**row, "objective_input": row["value"], "objective_draw": rng.integers(1, 2**16)}


def objective_draw(metadata):
    return ObjectiveDraw()


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
@pytest.mark.parametrize("preparation", ["empty", "random", "configured", "configured_user"])
def test_objective_preparation_keeps_the_written_order_of_random_mixture_steps(read, preparation):
    """Objective work reads the rows each child's random map and later map made."""
    sources = [Memory([{**row, "value": row["i"]} for row in rows(origin, 16)]) for origin in ("a", "b")]
    members = [(source.map(Configured(draw_step, needs=(), scope="run", random=True))
                if preparation == "configured_user" else source.random_map(add_draw)).map(double)
               for source in sources]
    chain = mix(members).batch(8)
    steps = ()
    if preparation == "random":
        steps = (ObjectiveDraw(),)
    elif preparation == "configured":
        steps = (Configured(objective_draw, needs=(), scope="run", random=True),)
    expected = compile(chain, read=read, loading=READ, seed=37).train(DataPartition())
    trained = compile(chain, objective=ObjectiveData(train=steps), read=read,
                      loading=READ, seed=37).train(DataPartition())
    try:
        batches = list(itertools.islice(trained, 4))
        reference = list(itertools.islice(expected, 4))
        assert len(batches) == len(reference) == 4
        for batch, written in zip(batches, reference, strict=True):
            for field in ("i", "value", "draw"):
                np.testing.assert_array_equal(batch[field], written[field])
            np.testing.assert_array_equal(batch["value"], 2 * (batch["i"] + batch["draw"]))
            if steps:
                np.testing.assert_array_equal(batch["objective_input"], batch["value"])
    finally:
        expected.close()
        trained.close()


@dataclass(frozen=True)
class FetchLike:
    """Unsealed payloads, dropping unavailable rows as a network fetch does."""

    volatile = True
    rejects = True
    identity = "fetch-like@1"

    def __call__(self, row):
        return (Rejected("unavailable") if row["i"] % 3 == 0 else
                {**row, "payload": np.full(4, row["i"], dtype=np.uint8)})


class CutThirds:
    """Refuses every third row under the cut that refused it, three tokens of its text, as a budget
    refuses a row it cut until it no longer fits; the rows it was called on (`calls`)."""

    rejects = True
    identity = "cut-thirds@1"

    def __init__(self):
        self.calls: list[int] = []

    def __call__(self, row):
        self.calls.append(row["i"])
        return Rejected("third", cut={"text": 3}) if row["i"] % 3 == 0 else row


@dataclass(frozen=True)
class ConfigureFetch:
    identity = "fetch-like-factory@1"

    def __call__(self, metadata):
        return FetchLike()


def fetched_generation(chain, directory):
    """The fetch outcomes of `chain`, sealed as the generation of its prefix: the keyed
    manifest publication records, filled once through the cache."""
    from dew.data.analysis import _cache_manifest
    from dew.data.compile import _prepared

    (prepared,) = _prepared((chain,), "indexed", provision=False)
    source = prepared.source
    cache = Cache((directory / "fetched").as_uri())
    fetch = FetchLike()
    manifest = _cache_manifest(source, prepared.stages, "indexed")
    stored = cache.mapped(grain.MapDataset.source(source.records("indexed")), manifest,
                          transform=lambda index, row: (fetch(row),))
    try:
        for index in range(len(stored)):
            stored[index]
        stored.finish()
    finally:
        stored.close()
    return cache.publish(manifest, source)


@pytest.mark.parametrize("configured", [False, True])
def test_eager_fetch_keeps_a_memory_plan_volatile_until_its_generation_is_sealed(tmp_path, configured):
    """An eager fetch still needs one reader per share; a sealed generation does not."""
    source = Memory(rows("fetched", 16))
    chain = (source.map(Configured(ConfigureFetch(), needs=())) if configured
             else source.filter_map(FetchLike()))
    data = compile(chain.batch(2), read="memory", loading=READ)
    assert data.plan.volatile
    assert data.records == 10
    reader = data.train(DataPartition())
    try:
        batch = next(reader)
        np.testing.assert_array_equal(batch["i"], [1, 2])
        np.testing.assert_array_equal(batch["payload"], np.repeat(batch["i"][:, None], 4, axis=1))
    finally:
        reader.close()
    with pytest.raises(ValueError):
        data.train(DataPartition(readers=2))
    generation = fetched_generation(chain, tmp_path)
    sealed = compile(chain.cache(generation).batch(2), read="memory", loading=READ)
    assert not sealed.plan.volatile
    readers = [sealed.train(DataPartition(readers=2, reader=index)) for index in range(2)]
    try:
        first, second = (next(reader) for reader in readers)
        for field in ("i", "payload"):
            np.testing.assert_array_equal(first[field], second[field])
    finally:
        for reader in readers:
            reader.close()


@pytest.mark.parametrize(("selection", "read"), [("fraction", "memory"), ("fraction", "streamed"),
                                               ("records", "memory"), ("records", "indexed")])
def test_a_sealed_generation_keeps_its_holdout_selection_in_training_and_validation(tmp_path,
                                                                                 selection, read):
    """A holdout of a chain whose steps a published generation stands for splits the store's inputs,
    as it does uncached, and reads the generation's rows of the inputs each part keeps: the first
    five inputs held out are the accepted ones among them, not the generation's first five rows."""
    source = Memory(rows("fetched", 64))
    generation = fetched_generation(source.filter_map(FetchLike()), tmp_path)
    cached = source.filter_map(FetchLike()).cache(generation)
    train, held = cached.holdout(0.25, key="i") if selection == "fraction" else cached.holdout(records=5)
    data = compile(train.batch(2), validation=held.batch(2, drop_remainder=False), read=read, loading=READ)
    accepted = {index for index in range(64) if index % 3}
    parts = [{int(row["i"]) for row in iterate(part, read=read, loading=READ)} for part in (train, held)]
    assert all(parts)
    assert parts[0].isdisjoint(parts[1])
    assert parts[0] | parts[1] == accepted
    if selection == "records":
        assert parts[1] == {index for index in range(5) if index % 3}
    training, validation = data.train(DataPartition()), data.val(DataPartition())
    try:
        trained = {int(index) for batch in itertools.islice(training, len(accepted)) for index in batch["i"]}
        scored = {int(index) for batch in validation for index in batch["i"]}
        assert [trained, scored] == parts
    finally:
        training.close()
        validation.close()


def drop_thirds(row: dict) -> dict:
    """Drop every third row, as a fetch drops a dead url."""
    from dew.data import Rejected

    return Rejected("third") if row["i"] % 3 == 0 else row


def test_dropped_records_are_the_same_whole_sharded_and_resumed():
    """A mix whose members drop records drops the same ones however it is read: one reader and two
    shares each see only the kept records, and over an epoch all of them; a resumed reader continues
    exactly where it stopped, its drop counts part of the saved position."""
    members = [Memory(rows(origin, 30)).shuffle(index).repeat().filter_map(drop_thirds)
               for index, origin in enumerate(("a", "b"))]
    data = compile(mix(members).batch(8), read="indexed", loading=READ)
    kept = {(origin, i) for origin in ("a", "b") for i in range(30) if i % 3}

    def keys(batch):
        return set(zip(batch["origin"], batch["i"].tolist(), strict=True))

    whole = data.train(DataPartition())
    halves = [data.train(DataPartition(index, 2)) for index in range(2)]
    try:
        seen = set().union(*(keys(next(whole)) for _ in range(10)))
        shared = set().union(*(keys(next(half)) for half in halves for _ in range(10)))
        assert seen == shared == kept
        state = whole.get_state()
        rest = [keys(next(whole)) for _ in range(3)]
        share_state = halves[1].get_state()
        share_rest = [keys(next(halves[1])) for _ in range(3)]
    finally:
        for reader in (whole, *halves):
            reader.close()
    for partition, saved, expected in ((DataPartition(), state, rest),
                                       (DataPartition(1, 2), share_state, share_rest)):
        resumed = data.train(partition)
        try:
            resumed.set_state(saved)
            assert [keys(next(resumed)) for _ in range(3)] == expected
        finally:
            resumed.close()
    assert b'"third"' in state


def tokenized_in_batches(columns: dict[str, list]) -> dict[str, list]:
    """A preprocessing batch: one call for several records, as a batched tokenizer runs, which
    keeps the even ones."""
    kept = [i for i in columns["i"] if i % 2 == 0]
    return {"i": kept, "doubled": [2 * i for i in kept]}


def test_a_batched_step_runs_on_groups_and_the_chain_goes_on_by_record_through_a_resume():
    """A step over groups of five records, which returns fewer, then the training batch: each kept
    record once, the batched work done, and a resumed reader continues exactly. A batched map must
    keep its row count."""
    with pytest.raises(ValueError):
        next(compile(Memory(rows("a", 10)).map(tokenized_in_batches, batched=True, batch_size=5).batch(2),
                     read="memory", loading=READ).train(DataPartition()))
    chain = (Memory(rows("a", 30)).shuffle(4).repeat()
             .flat_map(tokenized_in_batches, batched=True, batch_size=5).batch(5))
    data = compile(chain, read="indexed", loading=READ)
    reader = data.train(DataPartition())
    try:
        first = [next(reader) for _ in range(3)]
        state = reader.get_state()
        rest = [next(reader)["i"].tolist() for _ in range(3)]
    finally:
        reader.close()
    assert sorted(np.concatenate([batch["i"] for batch in first]).tolist()) == list(range(0, 30, 2))
    assert all(np.array_equal(batch["doubled"], 2 * batch["i"]) for batch in first)
    resumed = data.train(DataPartition())
    try:
        resumed.set_state(state)
        assert [next(resumed)["i"].tolist() for _ in range(3)] == rest
    finally:
        resumed.close()
    # The same step over groups of another size reads other records: that position is not its.
    regrouped = (Memory(rows("a", 30)).shuffle(4).repeat()
                 .flat_map(tokenized_in_batches, batched=True, batch_size=10).batch(5))
    other = compile(regrouped, read="indexed", loading=READ).train(DataPartition())
    try:
        with pytest.raises(ValueError):
            other.set_state(state)
    finally:
        other.close()


def test_stats_counts_a_fresh_pass_and_mix_weighs_tokens():
    """stats reads a fresh reader and reports its drops by reason; a mix by tokens gives each member
    its share of target tokens, not of records."""
    counts = Memory(rows("a", 40)).filter_map(drop_thirds).stats(10)
    assert any(key.endswith("/third") and value > 0 for key, value in counts.items())
    short = Memory([{"text": np.arange(3, dtype=np.int32), "origin": "short"} for _ in range(64)])
    long = Memory([{"text": np.arange(9, dtype=np.int32), "origin": "long"} for _ in range(64)])
    mixed = mix([short.shuffle(0).repeat(), long.shuffle(1).repeat()], by="tokens")
    data = compile(mixed.select_columns("origin").batch(8), read="indexed", loading=READ)
    reader = data.train(DataPartition())
    try:
        origins = np.concatenate([next(reader)["origin"] for _ in range(40)])
    finally:
        reader.close()
    # Three-token records carry two targets, nine-token records eight. The member furthest below its
    # share of the targets goes next, ties to the first: one short record, then a long one and four
    # short ones in turn, so 1 + 63 * 4 + 3 of the 320 records are short.
    assert int(np.sum(origins == "short")) == 256


class Countdown:
    """A resumable iterator, as a streaming library keeps its own position."""

    def __init__(self, start: int = 0):
        self.next = start

    def __iter__(self):
        return self

    def __next__(self):
        if self.next >= 40:
            raise StopIteration
        self.next += 1
        return {"i": self.next - 1, "origin": "iter"}


def test_an_iterator_resumes_through_its_own_state_or_by_replaying():
    """A stateful iterator resumes through state= and load_state=, and one without them by
    replaying the records it already gave; both continue exactly where they stopped."""
    # The state is a NumPy array, as a library's own state often holds, through the JSON checkpoint.
    for source in (from_iter(Countdown, identity="countdown", state=lambda it: np.array([it.next]),
                             load_state=lambda it, saved: setattr(it, "next", int(saved[0]))),
                   from_iter(Countdown, identity="replayed", replay=True)):
        reader = compile(source.repeat().batch(4), read="streamed", loading=READ).train(DataPartition())
        try:
            first = [next(reader)["i"].tolist() for _ in range(3)]
            state = reader.get_state()
            rest = [next(reader)["i"].tolist() for _ in range(3)]
        finally:
            reader.close()
        assert [i for batch in first for i in batch] == list(range(12))
        resumed = compile(source.repeat().batch(4), read="streamed", loading=READ).train(DataPartition())
        try:
            resumed.set_state(state)
            assert [next(resumed)["i"].tolist() for _ in range(3)] == rest
        finally:
            resumed.close()


def test_a_replayed_stream_checks_the_model_inputs_its_batch_holds():
    """A replayed stream (`replayed`) is guarded at its position by a digest of the batch there,
    which reads a Dew dataclass's fields as the codec does: a stream whose model inputs there
    changed, and nothing else, is refused, and one that replays them resumes after them."""
    from dew.data.dataset import Replayed
    from dew.nn.inputs import ModelInputs

    def opened(offset):
        def batches():
            return iter([{"inputs": ModelInputs(tokens=np.arange(4, dtype=np.int32) + offset + index,
                                                conditioning={"mask": np.ones(4, bool)})}
                         for index in range(3)])
        return batches

    stopped = Replayed(opened(0))
    next(stopped), next(stopped)
    saved = stopped.get_state()
    with pytest.raises(ValueError):
        Replayed(opened(10)).set_state(saved)
    resumed = Replayed(opened(0))
    resumed.set_state(saved)
    np.testing.assert_array_equal(next(resumed)["inputs"].tokens, np.arange(4) + 2)


FIRST, SECOND = float("nan"), float("nan")
"""Two keys of one repr that a mapping holds apart."""


@pytest.mark.parametrize(("saved", "replayed", "same"), [
    ({1: np.zeros(2)}, {"1": np.zeros(2)}, False),
    ({FIRST: 1, SECOND: 2}, {FIRST: 5, SECOND: 2}, False),
    ({"phase": 1 + 2j}, {"phase": 9 + 8j}, False),
    ({"pixels": np.arange(6.).reshape(2, 3)},
     {"pixels": np.asfortranarray(np.arange(6.).reshape(2, 3))}, True),
], ids=["key-type", "same-repr-keys", "complex", "storage-order"])
def test_a_replayed_stream_reads_its_batch_by_content(saved, replayed, same):
    """A replayed stream's digest reads what its batch holds: a mapping's every key as itself, a
    complex scalar by value and an array by its elements, in whichever order it is stored. A
    stream whose batch changed at the saved position is refused; one that holds the same content
    resumes."""
    from dew.data.dataset import Replayed

    stopped = Replayed(lambda: iter([saved, saved]))
    next(stopped)
    state = stopped.get_state()
    resumed = Replayed(lambda: iter([replayed, replayed]))
    if same:
        resumed.set_state(state)
        assert next(resumed).keys() == replayed.keys()
    else:
        with pytest.raises(ValueError):
            resumed.set_state(state)


def test_an_iterator_without_a_position_or_a_declared_replay_does_not_resume():
    """A stateless iterator that declares no replay reads and reports how far
    it read, but refuses to resume, where one that declares either resumes
    (`test_an_iterator_resumes_through_its_own_state_or_by_replaying`)."""
    source = from_iter(Countdown, identity="undeclared")
    reader = compile(source.repeat().batch(4), read="streamed", loading=READ).train(DataPartition())
    try:
        next(reader)
        state = reader.get_state()
    finally:
        reader.close()
    resumed = compile(source.repeat().batch(4), read="streamed", loading=READ).train(DataPartition())
    try:
        with pytest.raises(ValueError):
            resumed.set_state(state)
            next(resumed)
    finally:
        resumed.close()


def test_an_iterator_resuming_through_its_state_cannot_also_declare_a_replay():
    from_iter(Countdown, identity="stateful", state=lambda it: 0, load_state=lambda it, saved: None)
    from_iter(Countdown, identity="replayed", replay=True)
    with pytest.raises(ValueError):
        from_iter(Countdown, identity="both", state=lambda it: 0, load_state=lambda it, saved: None,
                  replay=True)


def test_a_hugging_face_stream_resumes_exactly_and_its_own_shuffle_is_refused():
    """An IterableDataset reads as one stream and resumes from its own state_dict, each
    opening at its own position; a stream that shuffles through Hugging Face's buffer, whose
    rows that state leaves out, is refused, also under a later map, and so is one with no name
    to tell it from another stream."""
    import datasets

    stream = datasets.IterableDataset.from_generator(lambda: ({"i": i} for i in range(40)))
    source = from_hf(stream, identity="counting@1")
    reader = compile(source.repeat().batch(4), read="streamed", loading=READ).train(DataPartition())
    try:
        first = [next(reader)["i"].tolist() for _ in range(3)]
        state = reader.get_state()
        rest = [next(reader)["i"].tolist() for _ in range(3)]
    finally:
        reader.close()
    assert [i for batch in first for i in batch] == list(range(12))
    resumed = compile(source.repeat().batch(4), read="streamed", loading=READ).train(DataPartition())
    try:
        resumed.set_state(state)
        assert [next(resumed)["i"].tolist() for _ in range(3)] == rest
    finally:
        resumed.close()
    assert [row["i"] for row in source] == list(range(40))
    with pytest.raises(ValueError):
        from_hf(stream.shuffle(seed=0, buffer_size=8).map(lambda row: row), identity="shuffled@1")
    with pytest.raises(ValueError):
        from_hf(stream)


def hf_rows(shards: list[int]):
    """The records of a Hugging Face stream, written across several shards."""
    for shard in shards:
        yield from ({"i": 12 * shard + index} for index in range(12))


def hf_file_rows(shards: list[str]):
    """A Hugging Face stream over JSONL files that can go offline."""
    for shard in shards:
        with open(shard) as source:
            yield from map(json.loads, source)


@pytest.mark.parametrize("shard_count", [1, 3, 4])
@pytest.mark.parametrize("workers", [0, 2], ids=["workers0", "workers2"])
def test_hugging_face_stream_shares_are_disjoint_and_resume_exactly(shard_count, workers):
    """Physical shards and undersharded streams cover every record once across two shares,
    with independent openings and exact per-share resumes, also through real workers."""
    import datasets

    stream = datasets.IterableDataset.from_generator(hf_rows, gen_kwargs={"shards": list(range(shard_count))})
    source = from_hf(stream, identity=f"sharded-{shard_count}@1")
    chain = (source.map(lambda row: {**row, "twice": 2 * row["i"]}, identity="twice@1")
             .interleave(2).repeat(1).batch(2))
    data = compile(chain, read="streamed", loading=dataclasses.replace(READ, workers=workers))
    shares = []
    for index in range(2):
        partition = DataPartition(index, 2)
        reader = data.train(partition)
        try:
            first = [next(reader) for _ in range(3)]
            state = reader.get_state()
            rest = list(reader)
        finally:
            reader.close()
        batches = [*first, *rest]
        assert all(np.array_equal(batch["twice"], 2 * batch["i"]) for batch in batches)
        shares.append([int(value) for batch in batches for value in batch["i"]])
        resumed = data.train(partition)
        try:
            resumed.set_state(state)
            actual = list(resumed)
            assert len(actual) == len(rest)
            assert all(np.array_equal(left[field], right[field])
                       for left, right in zip(actual, rest, strict=True) for field in ("i", "twice"))
        finally:
            resumed.close()
        other = data.train(DataPartition(1 - index, 2))
        try:
            with pytest.raises(ValueError):
                other.set_state(state)
        finally:
            other.close()
    assert set(shares[0]).isdisjoint(shares[1])
    assert sorted([*shares[0], *shares[1]]) == list(range(12 * shard_count))
    whole = [row["i"] for row in iterate(source._chain(), read="streamed", loading=READ)]
    assert whole == list(range(12 * shard_count))


@pytest.mark.parametrize("shares", [1, 2])
def test_a_hugging_face_stream_cache_publishes_only_its_store_shards(tmp_path, shares):
    """A native-shard fill publishes; a row-wise node split refuses without reopening the store."""
    import datasets

    from dew.data.cache import Cache
    from dew.data.shards import streamed

    path = tmp_path / "records.jsonl"
    path.write_text("".join(json.dumps({"i": index}) + "\n" for index in range(12)))
    stream = datasets.IterableDataset.from_generator(hf_file_rows, gen_kwargs={"shards": [str(path)]})
    source = from_hf(stream, identity="cached-counting@1")
    cache, key = Cache((tmp_path / "cache").as_uri()), Manifest(source.fingerprint())
    manifest = source.manifest()
    cached = dataclasses.replace(manifest, reader=cache.streamed(manifest.reader, key))
    actual = []
    for index in range(shares):
        reader = iter(streamed(cached, partition=DataPartition(index, shares), loading=READ))
        try:
            actual.extend(row["i"] for row in reader)
        finally:
            reader.close()
    assert sorted(actual) == list(range(12))
    if shares > 1:
        path.rename(tmp_path / "offline.jsonl")
        with pytest.raises(ValueError):
            cache.publish(key, source)
        assert cache.generation(key) is None
    else:
        generation = cache.publish(key, source)
        assert [generation[index]["i"] for index in range(len(generation))] == list(range(12))


@pytest.mark.parametrize("form", ["NFKC", "NFC"])
def test_text_normalize_reads_composed_and_compatibility_characters_alike(form):
    """text.Normalized puts a record's text into one Unicode form, so a decomposed accent reads as
    its composed letter and, under NFKC, a ligature and a full-width digit as their plain ones;
    the record's other fields pass through."""
    records = [{"text": "cafe\u0301 \ufb01ne \uff11", "id": 7}, {"text": b"plain", "id": 8}]
    normalized = list(Memory(records).map(text.Normalized(form)))
    assert [row["text"] for row in normalized] == [
        "caf\u00e9 fine 1" if form == "NFKC" else "caf\u00e9 \ufb01ne \uff11", "plain"]
    assert [int(row["id"]) for row in normalized] == [7, 8]


def test_chunks_cut_long_documents_keeping_every_target():
    pieces = list(Memory([{"text": np.arange(10)}]).flat_map(text.Chunks(4, overlap=1)))
    assert [piece["text"].tolist() for piece in pieces] == [[0, 1, 2, 3], [3, 4, 5, 6], [6, 7, 8, 9]]


def test_a_mix_counts_each_corpus_under_a_name_of_its_own(tmp_path):
    """Two unnamed stores share a file name and a third is named as one of theirs would be
    numbered: each corpus keeps its own counts, the two numbered past the name the third holds."""
    for part in ("first", "second"):
        (tmp_path / part).mkdir()
        (tmp_path / part / "train.jsonl").write_text("".join(f'{{"id": {index}}}\n' for index in range(8)))
    corpora = [Files(str(tmp_path / part / "train.jsonl")) for part in ("first", "second")]
    named = Memory([{"id": index} for index in range(8)]).named("train-1")
    counts = mix([*corpora, named]).stats(records=6)
    assert {name for name in counts if name.startswith("data/rows/")} == {
        "data/rows/train-1", "data/rows/train-2", "data/rows/train-3"}
    assert sum(counts[f"data/rows/train-{place}"] for place in (1, 2, 3)) == 6


class ThirdQuestionRefused:
    """An objective's step after `Questioned` that refuses each record's third question's row."""

    identity = "third-question-refused@1"
    rejects = True

    def __call__(self, row):
        return Rejected("third question") if int(row["question"]) == 2 else row


def _same(row):
    return row


def _kept_rows(rows):
    """A Grain step of a mixture's own that keeps every row."""
    return rows.map(_same)


def _members_asked(read: str, *, native: bool = False) -> Dataset:
    """Two corpora named left and right, 12 records each (ids 1 to 12 and 101 to 112), mixed alike (a
    stream's mix shuffled), each record's `id % 3 + 1` questions refused at the third (`Questioned`,
    `ThirdQuestionRefused`) after the mix, as `read` reads them; behind a Grain step of the mixture's own
    that keeps every row (`native`)."""
    corpora = [Memory([{"id": np.int32(start + index)} for index in range(12)], shard_rows=4).named(name)
               for name, start in (("left", 1), ("right", 101))]
    chain = mix(corpora)
    if native:
        chain = chain.grain(_kept_rows, identity="kept@1")
    return (chain.shuffle(seed=5, window=8) if read == "streamed" else chain).batch(2)


def _member_counts(batches, statistics) -> dict[str, tuple[int, int, int, int]]:
    """Each member's examples read, the rows its counters say it delivered and refused, and the examples
    whose last row was refused, by the ids of the rows its batches delivered: every record delivers its
    first question, so the records read are the ids delivered, those of three questions refused at the
    third."""
    seen = {int(identity) for batch in batches for identity in np.asarray(batch["id"])}
    counts = {}
    for name, members in (("left", range(1, 13)), ("right", range(101, 113))):
        read = {identity for identity in members if identity in seen}
        refused = sum(identity % 3 == 2 for identity in read)
        counts[name] = (len(read), statistics.get(f"data/rows/{name}", 0),
                        statistics.get(f"data/rejected/{name}/third question", 0), refused)
    return counts


@pytest.mark.parametrize("native", [False, True])
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("read", ["indexed", "streamed"])
def test_a_bounded_mixture_counts_each_members_examples_where_its_rows_are_delivered(read, workers, native):
    """A mixture of two named corpora read bounded to 18 of their records, behind a Grain step of its own
    or not, through an objective's questions and a step after the mix that refuses each record's third
    question: each member's rows (data/rows) are its own source examples whose last rows were delivered by
    each batch, and its rejections the third questions refused of its own records, under its name, so its
    rows and the examples it counts refused are the records it read; no refusal is the mixture's (row
    3312)."""
    objective = ObjectiveData(train=(Questioned(), ThirdQuestionRefused()))
    data = compile(_members_asked(read, native=native), objective=objective, read=read,
                   loading=dataclasses.replace(READ, workers=workers), examples=18)
    stream = data.train(DataPartition())
    batches = []
    try:
        for batch in stream:
            batches.append(batch)
            # By each batch, no member is counted a record whose last row is not yet delivered.
            for name, (_, rows, _, _) in _member_counts(batches, data.statistics()).items():
                assert rows <= _completed(batches, name), name
        statistics = data.statistics()
    finally:
        stream.close()
    counts = _member_counts(batches, statistics)
    for name, (examples, rows, rejected, refused) in counts.items():
        assert (rows, rejected) == (examples - refused, refused), name
    assert sum(examples for examples, *_ in counts.values()) == 18
    assert not [name for name in statistics if name.startswith("data/rejected/mixture")]


def _completed(batches, name: str) -> int:
    """The records of member `name` whose every question the batches delivered, none refused: each record
    of `id % 3 + 1` questions, the third of three refused."""
    delivered = collections.Counter(int(identity) for batch in batches
                                    for identity in np.asarray(batch["id"]))
    members = range(1, 13) if name == "left" else range(101, 113)
    return sum(identity % 3 != 2 and delivered[identity] == identity % 3 + 1 for identity in members)


def test_a_bounded_mixtures_member_counts_resume_as_the_uninterrupted_read_counts_them():
    """The read of `test_a_bounded_mixture_counts_each_members_examples_where_its_rows_are_delivered`,
    streamed, its position saved after three batches: restored, it delivers the batches the uninterrupted
    read does after them and ends with its members' counts (row 3312)."""
    objective = ObjectiveData(train=(Questioned(), ThirdQuestionRefused()))

    def read():
        return compile(_members_asked("streamed"), objective=objective, read="streamed", loading=READ,
                       examples=18)

    whole = read()
    stream = whole.train(DataPartition())
    batches = [next(stream) for _ in range(3)]
    state = stream.get_state()
    after = list(stream)
    stream.close()
    expected = whole.statistics()
    resumed = read()
    restored = resumed.train(DataPartition())
    restored.set_state(state)
    again = list(restored)
    restored.close()
    assert [np.asarray(batch["id"]).tolist() for batch in again] == [
        np.asarray(batch["id"]).tolist() for batch in after]
    statistics = resumed.statistics()
    assert {name: value for name, value in statistics.items() if name.startswith("data/r")} == {
        name: value for name, value in expected.items() if name.startswith("data/r")}
    assert _member_counts([*batches, *after], expected) == _member_counts([*batches, *again], statistics)


def _asked(read: str, *, shuffled: bool = True) -> Dataset:
    """12 records, ids 1 to 12, each with `id % 3 + 1` pairs of tokens, as `read` reads them: in one
    order or each share its own, shuffled where `shuffled`."""
    ids = np.arange(1, 13, dtype=np.int32)
    tokens = [np.arange(2 * (int(record) % 3 + 1), dtype=np.int32) for record in ids]
    chain = Memory([{"id": record, "tokens": held} for record, held in zip(ids, tokens, strict=True)],
                   shard_rows=4).named("asked")
    if not shuffled:
        return chain
    return chain.shuffle(seed=3, window=12) if read == "streamed" else chain.shuffle(seed=3)


@pytest.mark.parametrize("expansion", ["questions", "chunks"])
@pytest.mark.parametrize("workers", [0, 2])
@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_a_corpus_counts_the_source_examples_an_objective_makes_its_rows_of(read, workers, expansion):
    """A training read bounded to its 12 records, in one order or each share its own, read alone or by
    loading workers, through an objective's step that makes 24 rows of them, a question's each
    (`Questioned`) or a chunk of two tokens each (`text.Chunks`), and one that refuses 4 of those
    (`ThirdQuestionRefused`) where it asks: the corpus's rows (data/rows) are the source examples whose last
    rows it delivered, each once (`CONSUMED`), the 12 or, where the 4 whose last row is refused are counted
    refused (`REFUSED`), the 8 left, and not the rows it delivers; its rejections are the rows refused
    after it, so the examples it counts as rows or refused are the 12 it read (row 1944)."""
    steps = ((Questioned(), ThirdQuestionRefused()) if expansion == "questions"
             else (text.Chunks(2, fields=("tokens",)),))
    data = compile(_asked(read).batch(2), objective=ObjectiveData(train=steps), read=read,
                   loading=dataclasses.replace(READ, workers=workers), examples=12)
    stream = data.train(DataPartition())
    try:
        rows = sum(len(batch["id"]) for batch in stream)
        counts = data.statistics()
    finally:
        stream.close()
    if expansion == "questions":
        assert rows == 24 - 4 == 20
        assert (counts["data/rows/asked"], counts["data/rejected/asked/third question"]) == (8, 4)
    else:
        assert rows == 24
        assert counts["data/rows/asked"] == 12


def wide_draw(metadata):
    return WideDraw()


def questioned(metadata):
    return Questioned()


@pytest.mark.parametrize("then", ["draw", "configured draw", "configured expansion"])
@pytest.mark.parametrize("workers", [0, 2])
def test_a_memory_read_that_makes_its_rows_as_it_holds_them_counts_its_source_examples(workers, then):
    """A memory read of the 12 records, in their order and unbounded, read alone or by loading workers,
    whose objective makes 24 rows of them (`Questioned`), then draws (`WideDraw`, written, or configured
    for the run, which a memory read binds between two passes that each hold the corpus) or makes rows of
    those rows in turn (a `Questioned` configured for the run), and refuses rows of the third question
    (`ThirdQuestionRefused`): it makes the rows as it holds the corpus, before the reader opens, which
    reads them on, and the corpus's rows (data/rows) are its 12 source examples, as many as it held,
    however many rows the reader has read (row 1944)."""
    step = {"draw": WideDraw(), "configured draw": Configured(wide_draw, needs=(), scope="run", random=True),
            "configured expansion": Configured(questioned, needs=(), scope="run", expands=True)}[then]
    data = compile(_asked("memory", shuffled=False).batch(2), read="memory",
                   loading=dataclasses.replace(READ, workers=workers),
                   objective=ObjectiveData(train=(Questioned(), step, ThirdQuestionRefused())))
    stream = data.train(DataPartition())
    try:
        for read in (3, 12):
            for _ in range(read):
                next(stream)
            assert data.statistics()["data/rows/asked"] == 12
    finally:
        stream.close()


@pytest.mark.parametrize("read", ["indexed", "streamed"])
def test_a_mixtures_grain_step_drops_rows_it_rejects_and_counts_them(read):
    """A Grain step after a mix that rejects rows (`Rejected`) has them dropped before the batch
    and counted under the mixture, beside its corpora's own counts."""
    from dew.data.pipeline import Rejected

    def odd_rejected(rows):
        return rows.map(lambda row: Rejected("odd") if int(row["i"]) % 2 else row)

    mixed = mix([Memory(rows("a", 8)).named("a"), Memory(rows("b", 8)).named("b")])
    chain = mixed.grain(odd_rejected, identity="odd-rejected@1").batch(2)
    data = compile(chain, read=read, loading=READ)
    stream = data.train(DataPartition())
    try:
        batches = [next(stream) for _ in range(3)]
    finally:
        stream.close()
    assert all(int(value) % 2 == 0 for batch in batches for value in batch["i"])
    assert data.statistics()["data/rejected/mixture/odd"] > 0


@dataclasses.dataclass(frozen=True)
class Tagged:
    """Marks a record as read from the second corpus."""

    def __call__(self, row):
        return {**row, "tagged": True}


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_stats_reports_the_records_a_second_tokens_and_padding_of_packed_rows(read):
    """Token documents of differing lengths packed into rows of 16: stats reports the tokens
    the rows hold, all the documents' (one of them id 0, a token like any other), the share of
    the rows' places that pad them, and the records it read a second; rows with no token ids
    report none of those two."""
    lengths = [5, 7, 3, 9, 11, 2, 6, 8]
    documents = Memory([{"text": np.arange(length, dtype=np.int32)} for length in lengths]).named("docs")
    counts = documents.pack(16).read(read).loading(READ).stats(records=100)
    packed = counts["data/rows/docs"]
    assert counts["data/tokens"] == sum(lengths)
    assert counts["data/padding"] == (16 * packed - sum(lengths)) / (16 * packed)
    assert 0 < counts["data/records_per_second"] < float("inf")
    plain = Memory(rows("a", 4)).named("plain").read(read).loading(READ).stats(records=4)
    assert "data/tokens" not in plain and "data/padding" not in plain
    # Rows stored packed, their documents and validity beside them: a place of segment 0 or
    # marked invalid pads its row.
    stored = Memory({"text": [np.arange(9, dtype=np.int32)] * 2,
                     "text_segment_ids": [np.asarray([1, 1, 1, 2, 2, 2, 2, 2, 0], np.int32)] * 2,
                     "text_attention_mask": [np.asarray([1] * 8 + [0], bool),
                                             np.asarray([1] * 7 + [0, 0], bool)]}).named("stored")
    held = stored.read(read).loading(READ).stats(records=2)
    assert held["data/tokens"] == 8 + 7
    assert held["data/padding"] == (1 + 2) / 18


@dataclasses.dataclass(frozen=True)
class Twice:
    """Each record of a group twice, as columns."""

    def __call__(self, columns):
        return {name: [value for value in values for _ in range(2)] for name, values in columns.items()}


@dataclasses.dataclass(frozen=True)
class Keep:
    """Keeps every record, though it may drop one."""

    rejects = True

    def __call__(self, row):
        return row


def test_show_leaves_a_reader_where_it_was():
    """`show` of a chain, a preset's expanded steps and a verb that drops or expands records among them,
    reads its first records from a reader of its own: a reader open beside it reads on as one never shown
    would (18:00 audit, row 4644: what it prints is for a person, not a contract)."""
    from dew.data import presets

    pictures = Memory([{"image": np.full((8, 8, 3), index, np.uint8), "label": index % 2}
                       for index in range(6)])
    chain = pictures.pipe(presets.images, 4, batch=2, augment=True).loading(READ)
    data = compile(chain, read="indexed", loading=READ)
    reader, untouched = data.train(DataPartition()), data.train(DataPartition())
    try:
        next(reader)
        chain.show(count=1)
        Memory(rows("a", 4)).named("a").flat_map(Twice(), batched=True, batch_size=2).filter_map(
            Keep()).loading(READ).show(count=1)
        rest, expected = next(reader), (next(untouched), next(untouched))[1]
        for name in expected:
            np.testing.assert_array_equal(np.asarray(rest[name]), np.asarray(expected[name]))
    finally:
        reader.close()
        untouched.close()


def test_a_runs_truncated_share_is_of_the_rows_it_delivered():
    """A memory read runs a corpus's steps before its repeat and reads the rest as it goes: every
    row it delivers was cut short after the repeat, so its truncated share is one, whatever the
    rows the memory read held before, and the cut's record counts the row and the three tokens it
    removed of the field it cut."""
    from dew.data.steps.text import LengthPolicy

    rows = Memory([{"text": np.arange(5, dtype=np.int32)} for _ in range(4)])
    chain = (rows.repeat(1).map(LengthPolicy(2)).filter(lambda row: True, identity="all@1")
             .take(1).batch(1))
    data = compile(chain, read="memory", loading=Loading(workers=0, threads=1, read_buffer=1))
    stream = data.train(DataPartition())
    try:
        assert np.asarray(next(stream)["text"]).tolist() == [[0, 1]]
    finally:
        stream.close()
    counts = data.statistics()
    assert counts["data/rows/memory"] == 1
    assert counts["data/truncated/memory"] == 1.0
    assert counts["data/cut/memory/text"] == counts["data/cut_examples/memory/text"] == 1
    assert counts["data/cut_removed/memory/text"] == 3


@pytest.mark.parametrize(("read", "cached"), [("memory", False), ("memory", True), ("indexed", False),
                                            ("streamed", False)])
def test_a_refused_records_cut_counts_beside_its_refusal_in_every_read(tmp_path, read, cached):
    """A record a step refuses keeps the cut that refused it (`Rejected.cut`), which every read counts
    beside the refusal (`data/cut_refused`): a memory read, which counts its rows anew as it holds them,
    its step run or, through a cache, filled and then read back without running it; and an indexed or
    streamed read, whose filter counts its refusals within the reader's counts. The delivered rows' cuts
    count none of it."""
    steps = [CutThirds() for _ in range(2 if cached else 1)]
    for step in steps:
        chain = Memory(rows("sample", 6)).named("sample").filter_map(step)
        data = compile((chain.cache(str(tmp_path / "cache")) if cached else chain).batch(1), read=read,
                       loading=READ)
        stream = data.train(DataPartition())
        try:
            for _ in range(4):
                next(stream)
        finally:
            stream.close()
        counts = data.statistics()
        assert counts["data/rejected/sample/third"] >= 2
        assert counts["data/cut_refused/sample/text"] == 3 * counts["data/rejected/sample/third"]
        delivered = ("data/cut/", "data/cut_examples/", "data/cut_removed/")
        assert not any(name.startswith(delivered) for name in counts)
    if cached:
        # The second read took the refusals and their cuts from the cache its first filled.
        assert steps[-1].calls == []


def test_successive_cuts_of_a_record_compose_in_its_record():
    """Two cuts of one field, a text of 9 tokens cut to 6 and then to 2, record the 7 tokens they removed
    of one row, not the last cut's 4; a cut of another field stands beside them, its own row counted, and
    the loader's counters read the composed record."""
    from dew.data.steps.text import LengthPolicy

    rows = Memory([{"text": np.arange(9, dtype=np.int32), "label": np.arange(5, dtype=np.int32)}])
    chain = (rows.map(LengthPolicy(6)).map(LengthPolicy(2)).map(LengthPolicy(3, field="label"))
             .batch(1))
    data = compile(chain, read="memory", loading=Loading(workers=0, threads=1, read_buffer=1))
    stream = data.train(DataPartition())
    try:
        next(stream)
    finally:
        stream.close()
    counts = data.statistics()
    assert counts["data/cut/memory/text"] == 1 and counts["data/cut_removed/memory/text"] == 7
    assert counts["data/cut/memory/label"] == 1 and counts["data/cut_removed/memory/label"] == 2


def test_a_rendered_prompt_kept_to_its_length_counts_the_start_it_removed():
    """A prompt longer than its length, kept by its end (`long="truncate"`), records the cut: its row
    cut short, one row and the tokens of its start removed, as every length policy does."""
    from dew.data.prompts import LENGTH_KEY
    from dew.data.steps.chat import RenderPrompt

    prompt = {"prompt": "a prompt of many bytes"}
    rendered = RenderPrompt("byte", max_prompt_len=8, long="truncate").map(prompt)
    whole = RenderPrompt("byte", max_prompt_len=64).map(prompt)
    removed = int(whole[LENGTH_KEY]) - 8
    assert removed > 0 and rendered["_dew_truncated"] and rendered["_dew_cut"] == {"prompt": (1, removed)}
    assert "_dew_cut" not in whole


def test_a_character_filter_and_caption_dropout_keep_and_empty_their_records():
    """A filter of texts of at least five characters keeps those, and text.Dropped empties a kept record's
    caption by the record's own draw: none at p=0, every one at p=1, and at any p the same captions on
    every pass."""
    records = [{"text": "x" * size, "caption": f"a photo {size}", "id": size} for size in range(12)]

    def captions(p):
        chain = (Memory(records).filter(lambda row: len(str(row["text"])) >= 5, reason="too_short")
                 .random_map(text.Dropped(p=p)))
        return {int(row["id"]): str(row["caption"]) for row in chain}

    assert captions(0.0) == {size: f"a photo {size}" for size in range(5, 12)}
    assert captions(1.0) == dict.fromkeys(range(5, 12), "")
    halved = captions(0.5)
    assert halved == captions(0.5)
    assert all(caption in ("", f"a photo {size}") for size, caption in halved.items())


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_diagnostic_records_unstack_nested_numeric_and_object_fields(read):
    records = [{"id": index, "nested": {"x": np.arange(3) + index,
                                        "deep": {"even": index % 2 == 0}},
                "objects": np.array(["label", {"turns": ["question", "answer"]}], dtype=object),
                "caption": f"record {index}"} for index in range(3)]
    chain = Memory(records).read(read).loading(READ)
    actual = list(chain)
    assert len(actual) == len(records)
    for row, original in zip(actual, records, strict=True):
        assert row["id"] == original["id"]
        assert row["caption"] == original["caption"]
        np.testing.assert_array_equal(row["nested"]["x"], original["nested"]["x"])
        assert row["nested"]["deep"] == original["nested"]["deep"]
        np.testing.assert_array_equal(row["objects"], original["objects"])


@pytest.mark.parametrize("read", [None, "memory", "indexed", "streamed"])
def test_stats_bounds_preprocessing_and_counts_only_the_inspected_records(read):
    processed = []

    def prepare(row):
        processed.append(row["i"])
        return {**row, "twice": 2 * row["i"]}

    chain = Memory(rows("a", 40)).named("sample").read(read)
    counts = chain.map(prepare, identity="stats-prepare@1").filter_map(drop_thirds).stats(10)
    assert counts["data/rows/sample"] == 10
    assert counts["data/rows/sample"] + counts["data/rejected/sample/third"] == 15
    assert counts["data/rejected/sample/third"] == 5
    assert processed == list(range(15))


@pytest.mark.parametrize("records", [0, 100])
def test_stats_stops_at_a_finite_sources_end(records):
    processed = []

    def prepare(row):
        processed.append(row["i"])
        return row

    chain = Memory(rows("a", 7)).named("sample")
    counts = chain.map(prepare, identity="stats-finite@1").filter_map(drop_thirds).stats(records)
    expected = 0 if records == 0 else 7
    assert processed == list(range(expected))
    assert counts.get("data/rows/sample", 0) + counts.get("data/rejected/sample/third", 0) == expected
    assert counts.get("data/rows/sample", 0) == (0 if records == 0 else 4)


@pytest.mark.parametrize("read", [None, "memory", "indexed", "streamed"])
def test_stats_counts_one_to_one_chains_lazily(read):
    processed = []

    def prepare(row):
        processed.append(row["i"])
        return {**row, "twice": 2 * row["i"]}

    chain = Memory(rows("a", 7)).named("sample").read(read)
    counts = chain.map(prepare, identity="stats-one-to-one@1").stats(3)
    assert counts["data/rows/sample"] == 3
    assert processed == [0, 1, 2]


def expand_record(row):
    if row["i"] % 3:
        yield {**row, "piece": 0}
        yield {**row, "piece": 1}


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_flat_map_reads_plain_record_functions_through_iteration_and_resume(read):
    chain = Memory(rows("a", 7)).flat_map(expand_record, identity="expand-record@1")
    chain = chain.read(read).loading(READ)
    expected = [(index, piece) for index in range(7) if index % 3 for piece in range(2)]
    assert [(int(row["i"]), int(row["piece"])) for row in chain] == expected
    data = compile(chain.repeat(1).batch(2), loading=READ)
    reader = data.train(DataPartition())
    try:
        first = next(reader)
        saved = reader.get_state()
        rest = list(reader)
    finally:
        reader.close()
    assert list(zip(first["i"].tolist(), first["piece"].tolist(), strict=True)) == expected[:2]
    resumed = data.train(DataPartition())
    try:
        resumed.set_state(saved)
        actual = list(resumed)
    finally:
        resumed.close()
    assert len(actual) == len(rest)
    for left, right in zip(actual, rest, strict=True):
        for name in ("i", "piece"):
            np.testing.assert_array_equal(left[name], right[name])


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_finite_diagnostics_draw_after_rejection_and_shuffle_as_training_does(read):
    chain = Memory([{**row, "value": row["i"]} for row in rows("a", 7)])
    chain = chain.shuffle(13, **({"window": 3} if read == "streamed" else {}))
    chain = chain.filter_map(drop_thirds).random_map(add_draw)
    chain = chain.read(read).loading(READ)
    actual = list(chain)
    reader = compile(chain.repeat(1).batch(1, drop_remainder=False), loading=READ).train(DataPartition())
    try:
        reference = list(reader)
    finally:
        reader.close()
    assert len(actual) == len(reference) == 4
    for row, batch in zip(actual, reference, strict=True):
        for name in ("i", "draw", "value"):
            np.testing.assert_array_equal(row[name], batch[name][0])
        assert row["value"] == row["i"] + row["draw"]


def keep_heads(row, rng) -> dict | Rejected:
    """The row with its draw, or `Rejected("tails")` when the draw lands below a half."""
    draw = rng.random()
    return {**row, "draw": np.float64(draw)} if draw >= 0.5 else Rejected("tails")


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_a_random_step_that_drops_records_draws_alike_on_every_read_and_counts_its_drops(read):
    """A plain `fn(record, rng)` that may reject goes through random_filter_map: each read keeps
    the records training keeps, with training's draws, and counts the rest under the step's
    reason, where a random step that drops once had a verb only as a Grain transform."""
    chain = Memory(rows("a", 24)).named("coins").random_filter_map(keep_heads)
    chain = chain.read(read).loading(READ)
    kept = [(int(row["i"]), float(row["draw"])) for row in chain]
    reader = compile(chain.repeat(1).batch(1, drop_remainder=False), loading=READ).train(DataPartition())
    try:
        trained = [(int(batch["i"][0]), float(batch["draw"][0])) for batch in reader]
    finally:
        reader.close()
    assert kept == trained
    assert 0 < len(kept) < 24 and all(draw >= 0.5 for _, draw in kept)
    assert chain.stats(records=24)["data/rejected/coins/tails"] == 24 - len(kept)


def may_drop(row, rng) -> dict | Rejected:
    """Draws as `keep_heads` does and keeps every record, though it says it may drop one."""
    return {**row, "draw": np.float64(rng.random())}


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_a_random_step_that_may_drop_draws_as_one_that_cannot(read):
    """A draw is keyed by the record's place in the run's order: a random step that may reject
    draws what random_map draws, in training's endless reader and in an inspection alike, where
    the share a dropping step reads once sat between the step and its seed and moved its draws."""

    def draws(kind: str) -> tuple[list[float], list[float]]:
        chain = getattr(Memory(rows("a", 8)), kind)(may_drop)
        reader = compile(chain.batch(1), read=read, loading=READ).train(DataPartition())
        try:
            trained = [float(batch["draw"][0]) for batch in itertools.islice(reader, 8)]
        finally:
            reader.close()
        inspected = iter(chain.read(read).loading(READ))
        return trained, [float(row["draw"]) for row in inspected]

    expected, inspected = draws("random_map")
    assert inspected == expected
    assert draws("random_filter_map") == (expected, expected)


class Coin(grain.RandomMapTransform):
    """Keeps a record, with its draw, on heads; it says it drops records."""

    rejects = True

    def random_map(self, element, rng) -> dict | Rejected:
        return keep_heads(element, rng)


def test_an_objective_s_random_step_that_drops_records_runs_in_its_training_branch():
    """An objective's training step that draws and may reject runs as random_filter_map does,
    where it once reached filter_map, which now refuses a step that draws."""
    records = Memory(rows("a", 24)).repeat(1).batch(1, drop_remainder=False)
    data = compile(records, read="memory", loading=READ, objective=ObjectiveData(train=(Coin(),)))
    reader = data.train(DataPartition())
    try:
        draws = [float(batch["draw"][0]) for batch in reader]
    finally:
        reader.close()
    assert 0 < len(draws) < 24 and all(draw >= 0.5 for draw in draws)


def test_filter_map_refuses_a_step_that_draws():
    """A Grain RandomMapTransform draws from a generator, so filter_map, whose steps read the
    record alone, refuses it rather than call it without one."""
    from dew.data import video

    with pytest.raises(TypeError):
        Memory(rows("a", 2)).filter_map(video.PickClip(1.0))


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_an_augmented_image_preset_can_be_inspected_without_repeating(read):
    from dew.data import presets
    from dew.data.compile import fitted

    records = [{"image": np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3) + index,
                "id": index} for index in range(4)]
    chain = Memory(records).read(read).pipe(presets.images, 4, batch=2, augment=True)
    chain = chain.loading(READ)
    inspected = list(chain)
    data, _ = fitted(chain, None, objective=ObjectiveData())
    reader = data.train(DataPartition())
    try:
        training = [next(reader) for _ in range(2)]
    finally:
        reader.close()
    assert len(inspected) == 2
    for actual, batch in zip(inspected, training, strict=True):
        expected = batch
        for step in data.device:
            expected = step(expected)
        np.testing.assert_array_equal(actual["id"], expected["id"])
        np.testing.assert_array_equal(actual["image"], expected["image"])


@pytest.mark.parametrize("consumer", ["iterate", "training"])
def test_host_maps_refuse_undeclared_rejections_before_the_next_stage(consumer):
    seen = []

    def reject(batch):
        return Rejected("bad_batch")

    def following(batch):
        seen.append(batch)
        return batch

    chain = Memory(rows("a", 4)).read("indexed").repeat(1).batch(2).map(reject, following)
    chain = chain.loading(READ)
    reader = (iter(chain) if consumer == "iterate"
              else compile(chain, loading=READ).train(DataPartition()))
    try:
        with pytest.raises(ValueError):
            next(reader)
    finally:
        reader.close()
    assert seen == []


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_column_verbs_preserve_simultaneous_renames_and_selection(read):
    records = [{"a": index, "b": 10 + index, "unused": -index} for index in range(3)]
    chain = (Memory(records).read(read).rename_columns({"a": "b", "b": "a"})
             .remove_columns("unused", "absent").select_columns("b", "a"))
    chain = chain.loading(READ)
    actual = list(chain)
    assert [{name: int(value) for name, value in row.items()} for row in actual] == [
        {"b": index, "a": 10 + index} for index in range(3)]


def _stamped(facts):
    """A step that writes the row count its facts state into each record."""
    count = facts["rows"]
    return lambda row: {**row, "rows": np.int32(count)}


@pytest.mark.parametrize("sizes", [(1, 2, 3), (3, 1, 2), (1, 2, 1)])
def test_a_fact_two_corpora_state_differently_reaches_no_run_step_whatever_another_states(sizes):
    """A run-scoped step reads only facts every corpus shares: corpora of 1, 2 and 3 records
    share no row count, in any order, as two of them do not, and a third that agrees with
    the first does not make the count shared again."""
    members = [Memory([{"x": np.int32(index)}] * size, identity=f"corpus {index}")
               for index, size in enumerate(sizes)]
    with pytest.raises(ValueError):
        compile(mix(members).map(Configured(_stamped, needs=("rows",), scope="run")).batch(1),
                read="indexed", loading=Loading(workers=0))


class _Dropping(grain.MapTransform):
    """Keeps even ids; says it drops the rest."""

    rejects = True

    def map(self, element):
        from dew.data.pipeline import Rejected

        return element if int(element["id"]) % 2 == 0 else Rejected("odd")


class _Doubled:
    """Each record twice."""

    def flat_map(self, element):
        return [element, element]


class _Noised(grain.RandomMapTransform):
    """Adds a draw from the record's generator."""

    def random_map(self, element, rng):
        return {**element, "noise": int(rng.integers(0, 1000))}


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_an_objectives_configured_step_over_a_mixture_binds_to_each_corpus_own_facts(read):
    """An objective's configured step that neither draws nor expands runs on each corpus before the
    mixture, bound to the facts that corpus states: corpora of 2 and 3 records, which share no row
    count, each stamp their own."""
    members = [Memory([{"size": np.int32(size)}] * size, identity=f"corpus {size}") for size in (2, 3)]
    objective = ObjectiveData(train=(Configured(_stamped, needs=("rows",)),))
    loader = compile(mix(members).batch(1), objective=objective, read=read, loading=READ)
    stream = loader.train(DataPartition())
    try:
        batches = list(itertools.islice(stream, 10))
    finally:
        stream.close()
    assert len(batches) == 10 and {int(batch["size"][0]) for batch in batches} == {2, 3}
    for batch in batches:
        np.testing.assert_array_equal(batch["rows"], batch["size"])


def test_a_configured_step_states_whether_it_expands_and_binding_to_another_is_refused():
    """As a configured step states that it draws, it states that it expands a record into several
    (`Configured.expands`): one stated so reads each record as its expansion makes it, and one that
    binds to an expansion unstated, or states one and binds to a map, is refused before it reads."""
    rows = Pipeline(Memory([{"id": np.int32(index)} for index in range(4)]))
    doubled = compile(rows.map(Configured(lambda facts: _Doubled(), needs=(), expands=True)).batch(8),
                      read="memory", loading=READ).train(DataPartition())
    try:
        assert sorted(next(doubled)["id"].tolist()) == [0, 0, 1, 1, 2, 2, 3, 3]
    finally:
        doubled.close()
    for configured in (Configured(lambda facts: _Doubled(), needs=()),
                       Configured(lambda facts: (lambda row: row), needs=(), expands=True)):
        with pytest.raises(ValueError):
            compile(rows.map(configured).batch(2), read="memory", loading=READ)


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_an_objectives_record_steps_read_as_the_verbs_that_name_what_they_are(read):
    """An objective's record steps, a dropping one, an expanding one and a drawing one, train on what
    the verbs for what they are, `filter_map`, `flat_map` and `random_map`, written where the objective
    reads the records, make of them: before their batch, a pass of 8 kept and doubled in 4 batches."""
    from dew.data.pipeline import ObjectiveData, Pipeline

    rows = Pipeline(Memory([{"id": index} for index in range(16)]))
    steps = (_Dropping(), _Doubled(), _Noised())
    written = rows.filter_map(steps[0]).flat_map(steps[1]).random_map(steps[2]).batch(4)
    expected = compile(written, read=read, loading=READ, seed=5).train(DataPartition())
    trained = compile(rows.batch(4), objective=ObjectiveData(train=steps), read=read, loading=READ,
                      seed=5).train(DataPartition())
    try:
        for batch, reference in zip(itertools.islice(trained, 4), itertools.islice(expected, 4), strict=True):
            for field in ("id", "noise"):
                np.testing.assert_array_equal(batch[field], reference[field])
    finally:
        expected.close()
        trained.close()


def test_the_defaults_a_verb_and_its_stage_take_are_the_same_value():
    """A verb written without its settings and the stage it makes written without them are one:
    the same stage, so the same plan."""
    from dew.data.pipeline import Interleave, Pack, Pipeline, Prefetch, Windows, Workers

    rows = Pipeline(Memory([{"text": np.arange(4)}]))
    assert rows.interleave().stages[-1] == Interleave()
    assert rows.pack(8).stages[-1] == Pack(8)
    assert rows.windows(8).stages[-1] == Windows(8)
    assert rows.prefetch().stages[-1] == Prefetch()
    assert rows.workers(2).stages[-1] == Workers(2)


@dataclass(frozen=True)
class Scaled(grain.MapTransform):
    """A step of one dataset's own: each record's `i` times `factor`."""

    factor: int
    identity = "scaled@1"

    def map(self, row):
        return {**row, "i": row["i"] * self.factor}


def _odd(row) -> bool:
    return row["i"] % 2 == 1


def _any(row) -> bool:
    return row["i"] >= 0


class Counted(Memory):
    """Records whose store states how many it holds without reading them."""

    def stated(self):
        return {"rows": len(self.records("indexed")), "language": "en"}


def joined() -> Pipeline:
    """Three datasets joined, each with steps of its own: four rows scaled by ten, the odd two of four read
    twice over, and the first three rows of an endless repeat of two."""
    return concat([Memory(rows("a", 4)).named("a").map(Scaled(10)),
                   Memory(rows("b", 4)).named("b").filter(_odd, identity="odd@1").repeat(2),
                   Memory(rows("c", 2)).named("c").repeat().take(3)])


JOINED = [("a", 0), ("a", 10), ("a", 20), ("a", 30), ("b", 1), ("b", 3), ("b", 1), ("b", 3),
          ("c", 0), ("c", 1), ("c", 0)]
"""`joined`'s rows, each its origin and `i`, in the order one pass reads them."""


def _pairs(batches) -> list[tuple[str, int]]:
    """Each row of `batches`, its origin and `i`."""
    return [(str(origin), int(i)) for batch in batches
            for origin, i in zip(batch["origin"], batch["i"], strict=True)]


def _trained(chain: Pipeline, read: str, steps: int, partition: DataPartition | None = None):
    """The rows the first `steps` steps of a training read of `chain` hold, one reader's or a share's."""
    reader = compile(chain, read=read, loading=READ).train(partition or DataPartition())
    try:
        return _pairs(itertools.islice(reader, steps))
    finally:
        reader.close()


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_a_concat_reads_each_dataset_through_its_own_steps_one_after_another(read):
    """Datasets with steps of their own, joined: each is read to its end as its own steps make it (a map, a
    filter under a counted repeat, a bound on an endless repeat), then the next, by every read, and a
    training read then reads the join again, never one member again on its own (the member bounded on an
    endless repeat reads its next three rows by index and the same three as a stream, as that chain does
    on its own); a pass for publication reads members that repeat nothing the same way."""
    twice = _trained(joined().batch(1), read, 2 * len(JOINED))
    first, second = twice[:len(JOINED)], twice[len(JOINED):]
    assert first == JOINED
    assert [origin for origin, _ in second] == [origin for origin, _ in JOINED]
    assert [pair for pair in second if pair[0] != "c"] == [pair for pair in JOINED if pair[0] != "c"]
    once = concat([Memory(rows("a", 3)).named("a").map(Scaled(10)),
                   Memory(rows("b", 4)).named("b").filter(_odd, identity="odd@1")])
    passed = [(str(row["origin"]), int(row["i"])) for row in iterate(once, read=read, loading=READ)]
    assert passed == [("a", 0), ("a", 10), ("a", 20), ("b", 1), ("b", 3)]


@pytest.mark.parametrize("cut", ["one order", "per share"])
def test_two_shares_of_a_concat_read_each_pass_of_the_join_between_them(cut):
    """Two shares of a training read of a concatenation: each reads its part of the first member, then of
    the second, and between them every row of the join once a pass, the pass after it alike; in one order
    cut at its batch, and cut per share, each member's rows cut where a step that may drop rows reads them."""
    first = Memory(rows("a", 4)).named("a").map(Scaled(10))
    first = first.filter(_any, identity="any@1") if cut == "per share" else first
    chain = concat([first, Memory(rows("b", 6)).named("b").map(Scaled(100))]).batch(2)
    every = sorted([("a", 10 * index) for index in range(4)] + [("b", 100 * index) for index in range(6)])
    shares = [_trained(chain, "indexed", 10, DataPartition(index, 2)) for index in range(2)]
    for start in (0, 5):
        passes = [share[start:start + 5] for share in shares]
        assert sorted(passes[0] + passes[1]) == every
        origins = [[origin for origin, _ in held] for held in passes]
        assert origins == [sorted(held) for held in origins]


def test_a_concat_member_ends_and_holds_no_batch_of_its_own():
    """A member of a concatenation ends, so the member after it is read: one that repeats without end is
    read to the bound written on it, and refused without one; a member batched on its own is refused."""
    first, second = Memory(rows("a", 4)).named("a"), Memory(rows("b", 2)).named("b").map(Scaled(10))
    bounded = concat([first.repeat().take(6), second]).batch(1)
    assert _trained(bounded, "indexed", 8) == [("a", 0), ("a", 1), ("a", 2), ("a", 3), ("a", 0), ("a", 1),
                                              ("b", 0), ("b", 10)]
    for refused in (concat([first.repeat(), second]), concat([first.batch(2), second])):
        with pytest.raises(ValueError):
            compile(refused.batch(2), read="indexed", loading=READ)


@pytest.mark.parametrize(("read", "dropping"), [("indexed", False), ("indexed", True), ("streamed", False)])
@pytest.mark.parametrize("saved_after", [2, 5])
def test_a_concat_resumes_inside_a_member_and_past_it(read, dropping, saved_after):
    """A training read of a concatenation saved inside its first member, or inside its second, reads on
    from there as the read that was not stopped does: by index in one order, by index beside a member
    that drops rows (read in turn as streams), and streamed."""
    first, second = Memory(rows("a", 4)).named("a").map(Scaled(10)), Memory(rows("b", 6)).named("b")
    second = second.filter(_odd, identity="odd@1") if dropping else second.map(Scaled(100))
    once = [("a", 10 * index) for index in range(4)] + (
        [("b", index) for index in (1, 3, 5)] if dropping else [("b", 100 * index) for index in range(6)])
    data = compile(concat([first, second]).batch(1), read=read, loading=READ)
    reader, resumed = data.train(DataPartition()), data.train(DataPartition())
    try:
        assert _pairs(itertools.islice(reader, saved_after)) == once[:saved_after]
        saved = reader.get_state()
        expected = _pairs(itertools.islice(reader, 8))
        resumed.set_state(saved)
        assert _pairs(itertools.islice(resumed, 8)) == expected == (once * 3)[saved_after:saved_after + 8]
    finally:
        reader.close()
        resumed.close()


def test_a_later_phase_reads_a_concat_on_from_inside_the_member_the_last_stopped_in():
    """Two phases of one concatenation, the first ending inside its first member: the second reads the
    join on from there (the rest of that member, the next member, then the join again), as one read of
    the concatenation does."""
    chain = concat([Memory(rows("a", 6)).named("a").map(Scaled(10)),
                    Memory(rows("b", 4)).named("b").map(Scaled(100))]).named("joined")
    phased = phases(Phase(chain, Steps(2)), Phase(chain))
    assert _trained(phased.batch(2), "memory", 8) == _trained(chain.batch(2), "memory", 8)


def test_a_schedules_next_stage_reads_a_concat_on_from_inside_the_member_its_last_ended_in():
    """Two stages of one concatenation on the token clock, the first ended by the run inside its first
    member: the second reads the join on from there, as one read of the concatenation does."""
    from dew.data import phases
    from dew.data.dataset import PhasedStream

    def tokens(origin: str, count: int) -> list[dict]:
        return [{**row, "text": np.full(3, 3, np.int32)} for row in rows(origin, count)]

    chain = concat([Memory(tokens("a", 6)).named("a").map(Scaled(10)),
                    Memory(tokens("b", 4)).named("b").map(Scaled(100))]).named("joined").repeat()
    loader = compile(phases(Phase(chain, Tokens(1000000000.0)), Phase(chain)).batch(2), read="memory",
                     loading=READ)
    stream, resumed = loader.train(DataPartition()), loader.train(DataPartition())
    assert isinstance(stream, PhasedStream) and isinstance(resumed, PhasedStream)
    try:
        head = _pairs(itertools.islice(stream, 2))
        resumed.set_state(stream.ending(stream.get_state()))
        assert head + _pairs(itertools.islice(resumed, 6)) == _trained(chain.batch(2), "memory", 8)
    finally:
        stream.close()
        resumed.close()


def test_a_mix_and_a_concat_inside_a_concat_are_each_read_once_a_pass():
    """A member of a concatenation is read once through, whatever it holds: a mix of datasets that repeat
    nothing ends where its first member does and a concatenation inside it at its last member's end, each
    time the join reads them; streamed, where a training read would else read each again at its root."""
    mixed = mix([Memory(rows("a", 4)).named("a"), Memory(rows("b", 4)).named("b").map(Scaled(10))])
    nested = concat([Memory(rows("c", 2)).named("c").map(Scaled(100)), Memory(rows("d", 2)).named("d")])
    twice = _trained(concat([mixed, nested]).batch(1), "streamed", 24)
    drawn = twice.index(("c", 0))
    once = twice[:drawn + 4]
    for origin, scale in (("a", 1), ("b", 10)):
        held = [pair for pair in once[:drawn] if pair[0] == origin]
        assert held and held == [(origin, scale * index) for index in range(len(held))]
    assert len(once[:drawn]) == len([pair for pair in once if pair[0] in "ab"])
    assert once[drawn:] == [("c", 0), ("c", 100), ("d", 0), ("d", 1)]
    again = twice[len(once):2 * len(once)]
    assert len(again) == len(once) and [origin for origin, _ in again] == [origin for origin, _ in once]


def test_a_concat_states_its_datasets_facts_with_their_counts_added():
    """A concatenation states what its datasets state alike and the sum of the rows each states; a count
    one of them leaves unstated is none of the join's."""
    counted = [Counted(rows("a", 4)).map(Scaled(10)), Counted(rows("b", 6)).map(Scaled(100))]
    facts = concat(counted).facts()
    assert (facts["rows"], facts["language"]) == (10, "en")
    assert "rows" not in concat([counted[0], Memory(rows("c", 2)).map(Scaled(2))]).facts()


def test_a_nested_records_numbers_stack_beside_its_opaque_messages():
    """A nested record whose mapping holds an opaque message list beside numbers and strings batches field by
    field: the messages a list of each record's, the numbers and strings stacked with a batch axis (row
    9054: the opaque list kept the whole mapping a list of records)."""
    from dew.data.dataset import record_batch

    rows = [{"meta": {"id": np.int32(index), "lang": "en", "messages": [{"role": "user", "content": "hi"}]},
             "x": np.float32(index)} for index in range(3)]
    batch = record_batch(rows)
    assert batch["meta"]["id"].tolist() == [0, 1, 2] and batch["meta"]["lang"].tolist() == ["en"] * 3
    assert batch["meta"]["messages"] == [row["meta"]["messages"] for row in rows]


def test_a_token_holdouts_spans_are_resolved_by_one_scan_of_its_order():
    """A token holdout's spans are resolved once, by one scan of the order before it, which the plan's
    fingerprint and the reader's split share: a document the trained branch takes none of is mapped once,
    by that scan (row 9011: the plan and each reader scanned it, three maps of it)."""
    mapped: collections.Counter[int] = collections.Counter()

    @dataclass(frozen=True)
    class Counted:
        def __call__(self, row):
            mapped[int(row["text"][0])] += 1
            return row

    documents = [{"text": np.arange(100 * index, 100 * index + size, dtype=np.int32)}
                 for index, size in enumerate((5, 3, 8, 2, 6, 4, 7, 1))]
    counted = Pipeline(Memory(documents)).map(Counted(), identity="counted@1")
    train, _ = counted.shuffle(0).holdout(tokens=0.25)
    loader = compile(train.batch(1), read="indexed", loading=Loading(workers=0))
    stream = loader.train(DataPartition())
    try:
        rows = [next(stream) for _ in range(loader.records)]
        stream.get_state()
        assert loader.plan is not None and loader.plan.record()
    finally:
        stream.close()
    read = {int(row["text"][0][0]) // 100 * 100 for row in rows}
    held = [start for start in range(0, 800, 100) if start not in read]
    assert held and all(mapped[start] == 1 for start in held), (mapped, read)


def drop_lasts_of_threes(row: dict) -> dict:
    """Drop the last row of every three, so no share of the rows read rejects more than a third."""
    from dew.data import Rejected

    return Rejected("third") if row["i"] % 3 == 2 else row


@pytest.mark.parametrize("read", ["memory", "streamed"])
def test_a_reads_rejection_warning_is_its_loadings_warn_over(read, caplog):
    """A read warns of a corpus that rejects more of its records than its loading's `warn_over` (1% by
    default), a memory read's preparation as a streamed read's counter does, and not of one a higher
    `warn_over` allows (row 9057: the share was fixed at 1%, and a memory read warned of none)."""
    def warned(warn_over: float) -> bool:
        caplog.clear()
        loading = dataclasses.replace(READ, warn_over=warn_over)
        chain = Memory(rows("a", 30)).named("sample").filter_map(drop_lasts_of_threes).repeat().batch(2)
        stream = compile(chain, read=read, loading=loading).train(DataPartition())
        try:
            for _ in range(8):
                next(stream)
        finally:
            stream.close()
        return any(record.name == "dew.data.mixing" and record.levelname == "WARNING"
                   for record in caplog.records)

    assert warned(0.01) and not warned(0.5)


@dataclass(frozen=True)
class Pids:
    """A step that notes, in `path`, the process each record is mapped in."""

    path: str

    def __call__(self, row):
        import os

        with open(self.path, "a") as noted:
            noted.write(f"{os.getpid()}\n")
        return row


def test_stats_reads_with_the_loading_its_chain_states(tmp_path):
    """`stats` over a chain that states its loading reads as it states (worker processes here), and over one
    that states none reads serially, in this process (row 9058: a stated loading was read serially too)."""
    import os

    def mapped_in(chain) -> set[int]:
        noted = tmp_path / f"pids-{len(list(tmp_path.iterdir()))}"
        counts = chain.map(Pids(str(noted)), identity="pids@1").stats(4)
        assert counts["data/rows/sample"] == 4
        return {int(line) for line in noted.read_text().split()}

    plain = Memory(rows("a", 16)).named("sample").read("indexed")
    assert mapped_in(plain) == {os.getpid()}
    assert os.getpid() not in mapped_in(plain.loading(Loading(workers=2)))


def group_firsts(columns: dict[str, list]) -> dict[str, list]:
    """A batched step that keeps its rows, each row given its group's first `i`: what it makes of a row
    depends on the group it is read in."""
    return {"group": [columns["i"][0]] * len(columns["i"])}


@pytest.mark.parametrize("read", ["indexed", "memory"])
def test_a_batched_map_that_keeps_its_rows_groups_the_order_whatever_reads_it(read):
    """A batched map that keeps its rows groups the order's own consecutive records, so its rows are the
    same read by one share or by two, each share's rows a part of the one read's, and the read stays a
    global order (row 9007: grouped after the share cut, each share grouped its own records, and the read
    was cut per share)."""
    chain = Memory(rows("a", 24)).map(group_firsts, batched=True, batch_size=4).batch(2)

    def read_by(partition: DataPartition) -> list[tuple[int, int]]:
        data = compile(chain, read=read, loading=READ)
        assert data.plan is not None and data.plan.lowering == "global"
        reader = data.train(partition)
        try:
            # An epoch's twelve steps, each share's part of each step's two rows.
            batches = [next(reader) for _ in range(24 // 2)]
        finally:
            reader.close()
        ids = [int(i) for batch in batches for i in np.asarray(batch["i"]).ravel()]
        groups = [int(group) for batch in batches for group in np.asarray(batch["group"]).ravel()]
        assert len(ids) == len(groups) == 24 // partition.count, (len(ids), np.shape(batches[0]["i"]))
        return list(zip(ids, groups, strict=True))

    whole = read_by(DataPartition())
    grouped = whole == [(index, index // 4 * 4) for index in range(24)]
    assert grouped, (len(whole), [pair for pair in whole if pair[1] != pair[0] // 4 * 4][:4])
    shares = sorted(read_by(DataPartition(0, 2)) + read_by(DataPartition(1, 2)))
    alike = shares == whole
    assert alike, (len(shares), [pair for pair in shares if pair not in whole][:4])


@pytest.mark.parametrize("workers", [1, 2])
def test_a_batched_map_that_keeps_its_rows_reads_alike_through_a_worker_process(workers):
    """A batched map that keeps its rows, read by an indexed read through worker processes (Grain's
    `mp_prefetch`, which pickles the dataset graph to them): each worker makes and holds its own groups,
    two workers each a group's rows of their own batches, so the rows are the in-process read's (row 10781:
    the groups' lock and cached futures failed to pickle before the first batch)."""
    chain = Memory(rows("a", 24)).map(group_firsts, batched=True, batch_size=4).batch(2)

    def read_with(loading: Loading) -> list[tuple[int, int]]:
        reader = compile(chain, read="indexed", loading=loading).train(DataPartition())
        try:
            batches = [next(reader) for _ in range(24 // 2)]
        finally:
            reader.close()
        return [(int(i), int(group)) for batch in batches
                for i, group in zip(np.asarray(batch["i"]).ravel(), np.asarray(batch["group"]).ravel(),
                                    strict=True)]

    assert read_with(Loading(workers=workers, threads=1, read_buffer=1)) == read_with(READ)


GROUPS_MADE: list[int] = []
"""Each group a `counted_group_firsts` step made, by its first `i`."""


def counted_group_firsts(columns: dict[str, list]) -> dict[str, list]:
    """`group_firsts`, noting each group it makes (`GROUPS_MADE`)."""
    GROUPS_MADE.append(int(columns["i"][0]))
    return group_firsts(columns)


@pytest.mark.parametrize("threads", [0, 16])
def test_a_batched_map_that_keeps_its_rows_makes_each_group_once_however_its_rows_are_read(threads):
    """A batched map that keeps its rows makes each of its groups once, read by one thread or by many
    sharing its groups, every row its own group's (row 9711: one slot every read thread wrote, so a row
    could read another group's). Followed by a shuffle it reads as a stream, a window shuffling it, and a
    global shuffle is refused as after any step that does not keep its rows one for one, where each
    shuffled read made a row's whole group again."""
    def read(chain) -> list[tuple[int, int]]:
        GROUPS_MADE.clear()
        data = compile(chain, read="indexed", loading=dataclasses.replace(READ, threads=threads))
        reader = data.train(DataPartition())
        try:
            batches = [next(reader) for _ in range(24 // 2)]
        finally:
            reader.close()
        return [(int(i), int(group)) for batch in batches
                for i, group in zip(np.asarray(batch["i"]).ravel(), np.asarray(batch["group"]).ravel(),
                                    strict=True)]

    grouped = Memory(rows("a", 24)).map(counted_group_firsts, batched=True, batch_size=4)
    ordered = read(grouped.batch(2))
    assert ordered == [(index, index // 4 * 4) for index in range(24)]
    assert sorted(GROUPS_MADE) == list(range(0, 24, 4)), GROUPS_MADE
    shuffled = read(grouped.shuffle(seed=1, window=8).batch(2))
    assert sorted(shuffled) == ordered and sorted(GROUPS_MADE) == list(range(0, 24, 4)), GROUPS_MADE
    # Refused as the chain compiles, before any reader opens (train 1109's review, F1), and so is a memory
    # read's whose eager pass a random step ends before the map, which leaves it to the reader; a memory read
    # that runs the map over the source's own records shuffles its rows whole.
    with pytest.raises(ValueError):
        compile(grouped.shuffle(seed=1).batch(2), read="indexed", loading=READ)
    drawn = (Memory([{**row, "value": 0} for row in rows("a", 24)]).random_map(add_draw)
             .map(group_firsts, batched=True, batch_size=4))
    with pytest.raises(ValueError):
        compile(drawn.shuffle(seed=1).batch(2), read="memory", loading=READ)
    compile(grouped.shuffle(seed=1).batch(2), read="memory", loading=READ)


@pytest.mark.parametrize(("read", "window"), [("indexed", 8), ("memory", 8), ("memory", None)])
def test_a_batched_map_that_keeps_its_rows_groups_alike_at_any_share_count_under_a_shuffle(read, window):
    """A batched map that keeps its rows, a shuffle after it (in a window, or global over a memory read),
    makes the same rows read by one share or by two: each share's rows are a part of the one read's, every
    row its own group's (row 9784: the shuffle made the read per share, each share grouping its own strided
    records, and a global one was refused)."""
    chain = Memory(rows("a", 24)).map(group_firsts, batched=True, batch_size=4).shuffle(seed=1, window=window)

    def read_by(partition: DataPartition) -> list[tuple[int, int]]:
        data = compile(chain.batch(2), read=read, loading=READ)
        reader = data.train(partition)
        try:
            batches = [next(reader) for _ in range(24 // 2)]
        finally:
            reader.close()
        return [(int(i), int(group)) for batch in batches
                for i, group in zip(np.asarray(batch["i"]).ravel(), np.asarray(batch["group"]).ravel(),
                                    strict=True)]

    whole = read_by(DataPartition())
    assert sorted(whole) == [(index, index // 4 * 4) for index in range(24)], whole
    shares = read_by(DataPartition(0, 2)) + read_by(DataPartition(1, 2))
    assert sorted(shares) == sorted(whole), shares
