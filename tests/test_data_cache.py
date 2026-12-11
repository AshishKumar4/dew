"""Artifact coverage, crash boundaries, duplicate records and bounded admission."""

import contextlib
import json
from dataclasses import dataclass, field
from uuid import uuid4

import grain.python as grain
import pytest
from data_support import Keeps

from dew.data.cache import Cache
from dew.data.plan import Environment, Manifest, StepIdentity
from dew.data.sources import Memory
from dew.data.storage import Store


def _key(source: object = "memory", *, revision: str = "test", clean: bool = True,
         exact: bool = True) -> Manifest:
    """A dependency manifest of fixed fields, keying a cache of `source`'s rows at `revision`: a
    dirty checkout's (`clean=False`), or one whose step has no stable identity (`exact=False`)."""
    steps = () if exact else (StepIdentity("tests.unstable", "<lambda>", exact=False),)
    return Manifest({"store": source}, steps, environment=Environment(revision=revision, clean=clean))


def _cache(**kwargs):
    return Cache(f"memory://artifact-{uuid4().hex}", **kwargs)


def _filled_one_record():
    """A source of one record, and a cache whose fill of its row finished, not yet published."""
    source = Memory([{"id": 0}])
    cache, key = _cache(), _key()
    rows = cache.mapped(grain.MapDataset.source(source.records("indexed")), key)
    rows[0]
    rows.finish()
    rows.close()
    return source, cache, key


def test_corrupt_shard_never_reaches_current():
    source, cache, key = _filled_one_record()
    fs, path = Store(cache.url + "/" + key.key + "/shards").resolve()
    shard = fs.find(path)[0]
    intact = fs.cat_file(shard)
    fs.pipe_file(shard, b"corrupt")
    with pytest.raises(OSError):
        cache.publish(key, source)
    assert cache.generation(key) is None
    fs.pipe_file(shard, intact)
    assert cache.publish(key, source)[0] == {"id": 0}


def test_corrupt_committed_index_is_an_error_without_fallback():
    source, cache, key = _filled_one_record()
    generation = cache.publish(key, source)
    manifest = json.loads(Store(generation.url + "/manifest.json").read())
    page = Store(generation.url + "/" + next(iter(manifest["pages"].values()))["path"])
    intact = page.read()
    page.write(b"wrong index")
    with pytest.raises(OSError):
        generation.outputs(0)
    page.write(intact)
    assert list(cache.generation(key).outputs(0)) == [{"id": 0}]


def tagged(pipeline):
    """`pipeline`'s records, each tagged ten times its id by a step a cache keys."""
    return pipeline.map(lambda row: {**row, "tag": row["id"] * 10}, identity="tag@1")


def tagged_ids(pipeline) -> list[tuple[int, int]]:
    """Each record's id and tag as an indexed read of `pipeline` gives them."""
    from dew.data.compile import iterate

    return [(int(row["id"]), int(row["tag"])) for row in iterate(pipeline, read="indexed")]


def test_a_generation_of_one_holdout_part_reads_as_that_part():
    """A generation published from a holdout part holds that part's rows, so it reads in place of
    that part whole, and the other part, whose rows it does not hold, is refused it; one published
    from the store the parts select from serves both, each the rows of the inputs it keeps."""
    from dew.data.compile import iterate, publish
    from dew.data.pipeline import Pipeline

    source = Memory([{"id": index} for index in range(12)])
    train, held = Pipeline(source).holdout(records=5)
    part = publish(tagged(train), _cache(), read="indexed")
    assert tagged_ids(tagged(train).cache(part)) == tagged_ids(tagged(train))
    assert tagged_ids(tagged(train)) == [(index, index * 10) for index in range(5, 12)]
    with pytest.raises(ValueError):
        iterate(tagged(held).cache(part), read="indexed")
    store = publish(tagged(Pipeline(source)), _cache(), read="indexed")
    served = [tagged_ids(tagged(branch).cache(store)) for branch in (train, held)]
    assert served == [tagged_ids(tagged(train)), tagged_ids(tagged(held))]


def test_a_generation_of_a_held_out_part_reads_under_the_holdouts_taken_from_that_part():
    """A generation published from a training part stands in for it under a second holdout taken
    from that part: the second holdout picks from the generation's rows as from the part's."""
    from dew.data.compile import publish
    from dew.data.pipeline import Pipeline

    source = Memory([{"id": index} for index in range(12)])
    part, _ = Pipeline(source).holdout(records=2)
    generation = publish(tagged(part), _cache(), read="indexed")
    for cached, uncached in zip(tagged(part).cache(generation).holdout(records=1),
                                tagged(part).holdout(records=1), strict=True):
        assert tagged_ids(cached) == tagged_ids(uncached)


@dataclass(frozen=True)
class Offset:
    """A deterministic step that notes each row it runs on, so a run shows whether its cache ran it."""

    offset: int
    calls: list = field(default_factory=list, compare=False, repr=False)
    identity = "offset@1"

    def __call__(self, row):
        self.calls.append(int(row["id"]))
        return {**row, "value": int(row["id"]) + self.offset}


def share(data, index: int, count: int, steps: int, state=None):
    """The ids of `steps` batches share `index` of `count` reads of `data`, from `state` where given,
    and where it stops."""
    from dew.data.dataset import DataPartition

    with contextlib.closing(data.train(DataPartition(index=index, count=count))) as reader:
        if state is not None:
            reader.set_state(state)
        return _ids(next(reader) for _ in range(steps)), reader.get_state()


def first_batches(chain, read, loading):
    """The ids of the first four batches of three a read of `chain`, repeated, gives."""
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition

    reader = compile(chain.repeat().batch(3), read=read, loading=loading).train(DataPartition())
    try:
        return _ids(next(reader) for _ in range(4))
    finally:
        reader.close()


def _ids(batches):
    return [[(int(row), int(value)) for row, value in zip(batch["id"], batch["value"], strict=True)]
            for batch in batches]


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_published_generation_after_a_shuffle_reads_as_the_steps_it_stands_for(tmp_path, read):
    """A generation published from a step that keeps one row for each input stands in for that
    step after a shuffle, read as the shuffled step's rows; one published from a step that drops
    rows holds no row for each input, so a shuffle before it is refused, naming the cache that
    reads it by input."""
    from dew.data.compile import publish
    from dew.data.dataset import Loading
    from dew.data.pipeline import Pipeline

    loading = Loading(workers=0, threads=1, read_buffer=1)
    source = Memory([{"id": index} for index in range(12)])

    generation = publish(Pipeline(source).map(Offset(10)), Cache(str(tmp_path / "one")), read="indexed",
                         loading=loading)
    expected = first_batches(Pipeline(source).shuffle(3).map(Offset(10)), read, loading)
    cached = Pipeline(source).shuffle(3).map(Offset(10)).cache(generation)
    assert first_batches(cached, read, loading) == expected
    kept = Pipeline(source).map(Offset(10)).filter_map(Keeps(5), identity="keeps@1")
    dropped = publish(kept, Cache(str(tmp_path / "kept")), read="indexed", loading=loading)
    with pytest.raises(ValueError):
        first_batches(Pipeline(source).shuffle(3).map(Offset(10)).filter_map(Keeps(5), identity="keeps@1")
                .cache(dropped), read, loading)


@dataclass(frozen=True)
class KeepsBy:
    """A configured step that binds to `step`, which drops records."""

    step: Keeps
    identity = "keeps-by@1"

    def __call__(self, metadata):
        return self.step


@dataclass(frozen=True)
class OffsetBy:
    """A configured step that binds to `step`, keeping every record."""

    step: Offset
    identity = "offset-by@1"

    def __call__(self, metadata):
        return self.step


@pytest.mark.parametrize("read", ["memory", "indexed"])
def test_a_generation_of_a_configured_step_after_a_shuffle_reads_as_the_steps_it_stands_for(tmp_path, read):
    """A generation published from a configured step that states it keeps every record stands in for
    it after a shuffle, read as the uncached chain's rows; one that binds to a step dropping records
    against its statement is refused."""
    from dew.data.compile import publish
    from dew.data.dataset import Loading
    from dew.data.pipeline import Configured, Pipeline

    loading = Loading(workers=0, threads=1, read_buffer=1)
    source = Memory([{"id": index} for index in range(12)])

    def stepped(chain):
        return chain.map(Configured(OffsetBy(Offset(10)), needs=(), one_to_one=True))

    generation = publish(stepped(Pipeline(source)), Cache(str(tmp_path / "one")), read=read, loading=loading)
    expected = first_batches(stepped(Pipeline(source).shuffle(3)), read, loading)
    assert first_batches(stepped(Pipeline(source).shuffle(3)).cache(generation), read, loading) == expected
    with pytest.raises(ValueError):
        first_batches(Pipeline(source).map(Configured(KeepsBy(Keeps(5)), needs=(), one_to_one=True)), read,
                      loading)


def test_a_stream_into_a_root_with_room_for_one_shard_seals_it_and_writes_no_more(tmp_path, caplog):
    """A stream's optional fill into a root that evicts nothing and holds one of its four shards (a shard
    here is one 128 KiB block) seals that shard's writer, is refused the next, says so once and writes
    nothing after it, its records read as computed (row 4296)."""
    import logging
    from uuid import uuid4

    source = Memory([{"id": index} for index in range(4)], shard_rows=1)
    cache = Cache(str(tmp_path), keep_local_bytes=250_000, shard_bytes=1, optional=True, evicts=False)
    manifest = source.manifest()
    reader = cache.streamed(manifest.reader, _key(f"one-shard-{uuid4().hex}"), source=source)
    with caplog.at_level(logging.WARNING, logger="dew.data.cache"):
        rows = [row for shard in manifest.shards for row in reader(shard)]
    assert rows == [{"id": index} for index in range(4)]
    assert len(list(tmp_path.rglob("segments/*/seal.json"))) == 1
    assert len(list(tmp_path.rglob("shards/*/*.array_record"))) == 1
    assert len([record for record in caplog.records if record.levelno >= logging.WARNING]) == 1


