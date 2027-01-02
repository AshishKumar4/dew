"""Artifact coverage, crash boundaries, duplicate records and bounded admission."""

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


@dataclass(frozen=True)
class Offset:
    """A deterministic step that notes each row it runs on, so a run shows whether its cache ran it."""

    offset: int
    calls: list = field(default_factory=list, compare=False, repr=False)
    identity = "offset@1"

    def __call__(self, row):
        self.calls.append(int(row["id"]))
        return {**row, "value": int(row["id"]) + self.offset}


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


@dataclass(frozen=True)
class Bind:
    """A configured step, with its cardinality determined by the transform it binds."""

    step: Offset | Keeps
    identity = "bind@1"

    def __call__(self, metadata):
        return self.step


def test_a_published_generation_after_a_shuffle_reads_as_the_steps_it_stands_for(tmp_path):
    from dew.data.compile import publish
    from dew.data.dataset import Loading
    from dew.data.pipeline import Configured, Pipeline

    loading = Loading(workers=0, threads=1, read_buffer=1)
    base = Pipeline(Memory([{"id": index} for index in range(12)]))
    shuffled = base.shuffle(3)
    plain = Offset(10)
    bound = Configured(Bind(plain), needs=(), one_to_one=True)
    def dropping(chain):
        return chain.map(plain).filter_map(Keeps(5), identity="keeps@1")

    direct = publish(base.map(plain), Cache(str(tmp_path / "one")), read="indexed", loading=loading)
    dropped = publish(dropping(base), Cache(str(tmp_path / "kept")), read="indexed", loading=loading)
    for read in ("memory", "indexed"):
        prepared = publish(base.map(bound), Cache(str(tmp_path / read)), read=read, loading=loading)
        for step, generation in ((plain, direct), (bound, prepared)):
            rows = shuffled.map(step)
            assert first_batches(rows.cache(generation), read, loading) == first_batches(rows, read, loading)
        with pytest.raises(ValueError):
            first_batches(dropping(shuffled).cache(dropped), read, loading)
        with pytest.raises(ValueError):
            first_batches(base.map(Configured(Bind(Keeps(5)), needs=(), one_to_one=True)), read, loading)


@dataclass(frozen=True)
class Split:
    """A step that makes `outputs` rows of each."""

    outputs: int
    identity = "split@1"

    def __call__(self, row):
        return [{"id": row["id"], "value": index} for index in range(self.outputs)]


def test_a_generations_row_index_grows_with_its_rows_alone(tmp_path):
    """Each row a generation holds names its input and its place among that input's outputs, so the index of
    inputs that make many rows each is as long as its rows are, its rows read back in order; and the order a
    saved position names stays the digest of each row with its input's whole completion, as an index that held
    it whole stated it."""
    import hashlib

    from dew.data.compile import publish
    from dew.data.dataset import Loading
    from dew.data.pipeline import Pipeline

    loading = Loading(workers=0, threads=1, read_buffer=1)
    sizes, named = {}, {}
    for outputs in (8, 64):
        chain = Pipeline(Memory([{"id": index} for index in range(4)])).flat_map(Split(outputs))
        generation = publish(chain, Cache(str(tmp_path / str(outputs))), read="indexed", loading=loading)
        rows = [generation[index] for index in range(len(generation))]
        assert [(row["id"], row["value"]) for row in rows] == [
            (index, value) for index in range(4) for value in range(outputs)]
        (page,) = generation.manifest["row_pages"]
        sizes[outputs] = page["bytes"] / len(generation)
        held = {row: entry for each in generation.manifest["pages"].values()
                for row, entry in json.loads(Store(generation.url + "/" + each["path"]).read()).items()}
        unstated = {"length": None, "valid_targets": None, "rule": None}
        whole = [{**held[json.dumps(index)], "output": value, **unstated}
                 for index in range(4) for value in range(outputs)]
        encoded = json.dumps(whole, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
        named[outputs] = page.get("accepted"), hashlib.sha256(encoded).hexdigest()
    assert sizes[64] < 2 * sizes[8], sizes
    assert all(stated == digest for stated, digest in named.values()), named
