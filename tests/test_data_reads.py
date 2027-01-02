"""What a data chain reads where two of its parts could each have decided it: the field a token mix weighs,
the read a validation chain takes, the draws a phase hands the next, a step that ends by `StopIteration`,
and the files, disk and zones a read or a command holds to."""

import itertools
import json
import shutil
import subprocess
import sys
import types
from uuid import uuid4

import numpy as np
import pytest
from resumed_support import positioned

from dew.data import Files, Loading, Memory, Phase, Steps, images, phases
from dew.data.compile import compile
from dew.data.pipeline import Pipeline, mix
from dew.data.sources.iterator import from_iter
from dew.data.steps.text import CountTargets

READ = Loading(workers=0, threads=1, read_buffer=8, worker_buffer=1)


def batches(loader, count: int | None = None, part: str = "train") -> list[dict]:
    with positioned(getattr(loader, part)) as stream:
        return list(itertools.islice(stream, count))


def member(tag: int, text: int, answer: int) -> Pipeline:
    """Rows of `text` and `answer` tokens, each row's targets counted from its text."""
    rows = [{"who": tag, "text": np.arange(text, dtype=np.int32), "answer": np.arange(answer, dtype=np.int32)}
            for _ in range(8)]
    return Pipeline(Memory(rows), name=f"member-{tag}").filter_map(CountTargets()).repeat()


@pytest.mark.parametrize("read", ["memory", "indexed", "streamed"])
def test_a_token_mix_weighs_its_members_by_the_field_it_names(read):
    """Two members at equal shares of their answers' tokens, one of 2 answer targets a row and one of 8: the
    first is drawn four times as often, though each row's count is carried from its text, 8 targets and 2,
    the second's text dropped by a map since. A position of that mix resumes no mix weighing the text."""
    from dew.data.plan import PlanChanged

    def chain(field: str) -> Pipeline:
        dropped = member(1, 3, 9).map(lambda row: {name: row[name] for name in row if name != "text"})
        return mix([member(0, 9, 3), dropped], by="tokens", field=field).batch(1)

    loader = compile(chain("answer"), read=read, loading=READ)
    with positioned(loader.train) as stream:
        drawn = [int(batch["who"][0]) for batch in itertools.islice(stream, 100)]
        saved = stream.get_state()
    assert abs(drawn.count(0) - 80) <= 2, drawn
    text = compile(chain("text"), read=read, loading=READ)
    with pytest.raises(PlanChanged), positioned(text.train, state=saved):
        pass


def test_a_validation_chain_reads_by_its_own_read_batch_and_loading():
    """A run trained from memory, as its records prefer, validates over records only a stream gives, in the
    batch and with the loading their chain states, which leaves the training's read as it prefers; one that
    states no batch is read in the run's, every record of it, a run of phases batched apart's its first
    phase's."""
    train = Memory([{"id": index} for index in range(8)]).repeat().batch(4)
    held = from_iter(lambda: iter([{"id": 100 + index} for index in range(5)]), identity="held", replay=True)
    loader = compile(train, validation=held.read("streamed").loading(READ).batch(2))
    assert loader.reading is not None and loader.reading.read == "memory"
    assert loader.val.build.read == "streamed" and loader.val.build.loading.read_buffer == READ.read_buffer
    assert [int(batch["id"][0]) for batch in batches(loader, part="val")][:2] == [100, 102]
    unbatched = compile(train, validation=held.read("streamed"), loading=READ)
    seen = [int(value) for batch in batches(unbatched, part="val") for value in np.ravel(batch["id"])]
    assert set(seen) == {100, 101, 102, 103, 104}
    phased = batches(compile(phases(Phase(train, Steps(2)), Phase(train)), validation=held.read("streamed"),
                             loading=READ), part="val")
    assert {len(batch["id"]) for batch in phased} == {4}
    assert {int(value) for batch in phased for value in np.ravel(batch["id"])} == {100, 101, 102, 103, 104}


def test_a_batch_step_that_rebuilds_its_batch_keeps_the_draws_a_later_phase_continues_from():
    """Two phases streaming one corpus, their batches rebuilt by a host step that returns its own fields: the
    second phase reads on where the first ended, no record read twice."""
    rows = [{"id": index, "left": index} for index in range(40)]
    corpus = Pipeline(Memory(rows, shard_rows=40), name="one")
    shared = corpus.filter(lambda row: row["id"] % 10 != 9)
    chain = phases(Phase(mix([shared.repeat()]), Steps(3)), Phase(mix([shared.repeat()]))).batch(
        4).map(lambda batch: {"id": batch["id"]})
    read = [int(value) for batch in batches(compile(chain, read="streamed", loading=READ), 8)
            for value in batch["id"]]
    assert read == [index for index in range(40) if index % 10 != 9][:32]


@pytest.mark.parametrize("read", ["indexed", "streamed"])
@pytest.mark.parametrize("grouped", [False, True], ids=["record", "batched"])
def test_a_steps_stop_iteration_fails_the_read_it_does_not_end(read, grouped):
    """A data step that raises `StopIteration` at a record, as a bare `next()` in it does, fails the read,
    which ended there as if its data had run out."""
    def made(row):
        if np.max(row["id"]) >= 5:
            next(iter(()))
        return row

    rows = Pipeline(Memory([{"id": index} for index in range(16)], shard_rows=16))
    chain = (rows.map(made, batched=True, batch_size=2) if grouped else rows.map(made)).batch(2)
    with pytest.raises(RuntimeError):
        batches(compile(chain, read=read, loading=READ))


def test_a_batched_step_that_makes_its_own_rows_ends_the_source_positions():
    """A batched step that returns rows of its own count leaves none the position of a source record, so an
    indexed map after it is refused, as after a pack."""
    rows = Pipeline(Memory([{"id": index} for index in range(8)]))
    chain = rows.flat_map(lambda columns: {"id": np.repeat(columns["id"], 2)}, batched=True, batch_size=4)
    with pytest.raises(ValueError):
        compile(chain.map_with_index(lambda index, row: {**row, "at": index}).batch(2), read="indexed",
                loading=READ)


IN_MAIN = """import os

from dew.data.compile import compile
from dew.data.dataset import DataPartition, Loading
from dew.data.pipeline import Pipeline
from dew.data.sources import Memory

offset = 10


def step(row):
    return {"id": row["id"] + offset, "pid": os.getpid()}


chain = Pipeline(Memory([{"id": index} for index in range(4)])).map(step, pool="processes").batch(2)
reader = compile(chain, read="streamed", loading=Loading(workers=0)).train(DataPartition())
try:
    batches = [next(reader) for _ in range(2)]
finally:
    reader.close()
print(*(int(value) for batch in batches for value in batch["id"]))
print(all(int(pid) != os.getpid() for batch in batches for pid in batch["pid"]))
"""


def test_a_step_a_notebook_defines_runs_on_processes():
    """A step defined in a `__main__` no process started afresh can import (`python -c`, a notebook's cell)
    runs on processes, handed to them by value with what it reads, as a loading worker's read is. It was
    refused as it was declared."""
    ran = subprocess.run([sys.executable, "-c", IN_MAIN], capture_output=True, text=True, check=False,
                         timeout=300)
    assert ran.returncode == 0, ran.stderr[-3000:]
    assert ran.stdout.split() == ["10", "11", "12", "13", "True"]


def test_a_fetch_runs_on_its_threads_or_on_processes_and_is_refused_both():
    rows = Pipeline(Memory([{"url": "http://localhost/0"}]))
    with pytest.raises(ValueError):
        rows.filter_map(images.fetch(to="bytes", threads=4), pool="processes")
    rows.filter_map(images.fetch(to="bytes", threads=4))


def shards(url: str | tuple[str, ...], **options) -> Files:
    """The record shards at `url`, in the format `Files` reads by index off any store."""
    return Files(url, format="array_record", **options)


FORMAT = shards("memory://shards").format
"""Their format's name, which their files' suffix and their writer carry."""


def remote(tmp_path, count: int, name: str = "remote") -> tuple[str, list[str]]:
    """A directory of `count` record shards in a store their reader cannot open (memory://), shard `at`'s
    records `<name>-part-<at>:<index>`, four of them."""
    from dew.data.sources import records
    from dew.data.storage import Store

    root, suffix = f"memory://{name}-{uuid4().hex}", FORMAT
    write = getattr(records, f"write_{suffix}")
    urls = []
    for at in range(count):
        local = tmp_path / f"{name}-part-{at}.{suffix}"
        write(local, (f"{local.stem}:{index}".encode() for index in range(4)))
        urls.append(f"{root}/part-{at}.{suffix}")
        Store(urls[-1]).write(local.read_bytes())
    return root, urls


def test_a_lone_remote_shard_is_read_by_index_and_a_directory_of_them_once_provisioned(tmp_path):
    """One record shard in a store its reader cannot open is read by index off the copy its records are read
    from, no preparation asked; a directory of several is prepared first, and a glob or a list of them, which
    no preparation can write a manifest for, offers none."""
    root, urls = remote(tmp_path, 2)
    lone = shards(urls[0])
    assert lone.supports("indexed")
    rows = lone.records("indexed")
    assert [rows[index] for index in range(len(rows))] == [f"remote-part-0:{at}".encode() for at in range(4)]
    for several in (shards(f"{root}/*.{FORMAT}"), shards(tuple(urls))):
        assert not several.supports("indexed") and not several.can_provision("indexed")
    directory = shards(root)
    assert not directory.supports("indexed") and directory.can_provision("indexed")
    assert directory.provision().supports("indexed")


def test_a_full_mirror_takes_back_any_sources_idle_shard(tmp_path):
    """Sources of lone remote shards read by index, unprovisioned, through a mirror with room for one: two of
    one shard, then a third of another: each read takes the room of the shard the others hold idle, every one
    of them letting it go, where it was refused while each source's own reader held it open."""
    from dew.data.dataset import closed

    (_, (first,)), (_, (third,)) = remote(tmp_path, 1, "first"), remote(tmp_path, 1, "third")
    largest = max(path.stat().st_size for path in tmp_path.glob(f"*.{FORMAT}"))
    options = {"dewcache": {"cache_storage": str(tmp_path / "mirror"), "max_bytes": largest}}
    sources = [shards(url, storage_options=options).records("indexed") for url in (first, first, third)]
    try:
        for _ in range(2):
            for name, source in zip(("first", "first", "third"), sources, strict=True):
                assert source[1] == f"{name}-part-0:1".encode()
    finally:
        for source in sources:
            closed(source)


def test_a_small_disks_cache_keeps_an_eighth_of_it_free(tmp_path, monkeypatch):
    """A local cache on a 4 GiB disk with 1 GiB free takes what leaves an eighth of the disk, and refuses what
    would not; it refused every byte, 2 GiB of any disk being kept."""
    from dew.data.retention import LocalRetention

    disk = types.SimpleNamespace(total=4 * 2**30, used=3 * 2**30, free=2**30)
    monkeypatch.setattr(shutil, "disk_usage", lambda path: disk)
    kept = LocalRetention(tmp_path, 2**40)
    with kept.reserve(tmp_path / "half", 2**29):
        pass
    with pytest.raises(OSError), kept.reserve(tmp_path / "more", 2**29 + 1):
        pass


def test_the_data_commands_read_a_local_json_dataset_and_a_chains_record(tmp_path):
    """`dew data` reads a local `.json` file of rows as the store it is, an array of them or JSON lines (rows
    whose columns name a `source` and a `version` among them), and a chain's record as the chain; a record
    missing its version is refused, never read as rows."""
    from dew._cli.main import chain_of
    from dew.data import records

    rows = tmp_path / "rows.json"
    rows.write_text(json.dumps([{"id": index} for index in range(3)]))
    read = batches(compile(chain_of(str(rows), "train").batch(1), read="memory", loading=READ), 3)
    assert [int(batch["id"][0]) for batch in read] == [0, 1, 2]
    lines = tmp_path / "lines.json"
    lines.write_text("\n".join(json.dumps({"id": index, "source": "web", "version": 2})
                               for index in range(3)))
    read = batches(compile(chain_of(str(lines), "train").batch(1), read="memory", loading=READ), 3)
    assert [int(batch["id"][0]) for batch in read] == [0, 1, 2]
    written = records.encode(Files(str(rows)).batch(1))
    assert isinstance(written, dict), written
    (tmp_path / "chain.json").write_text(json.dumps(written))
    assert chain_of(str(tmp_path / "chain.json"), "train").batched
    (tmp_path / "damaged.json").write_text(json.dumps({key: value for key, value in written.items()
                                                       if key != "version"}))
    with pytest.raises(ValueError):
        chain_of(str(tmp_path / "damaged.json"), "train")


def test_a_tpu_is_looked_for_in_the_configured_zones_alone(tmp_path, monkeypatch):
    """A TPU last found in a zone the config no longer names is looked for in those it does, by a dry run
    too; the cache orders them, apart for each project, and deleting the TPU forgets its project's entry."""
    from dew._cli import config, tpu
    from dew._cli.gcloud import Tpu

    monkeypatch.setattr(config, "zone_cache_path", lambda: tmp_path / "zones.json")
    asked = []

    def nodes(zone):
        asked.append(zone)
        return [types.SimpleNamespace(name="one")]

    live = types.SimpleNamespace(dry_run=False, nodes=nodes)
    dry = types.SimpleNamespace(dry_run=True)
    old = config.TpuConfig(project="first", zones=("old-a",))
    assert tpu._zone(live, old, "one", None) == "old-a"
    now = config.TpuConfig(project="first", zones=("new-a", "new-b"))
    assert tpu._zone(dry, now, "one", None) == "new-a"
    assert tpu._zone(live, now, "one", None) == "new-a" and asked == ["old-a", "new-a"]
    config.cache_zone("first/one", "new-b")
    other = config.TpuConfig(project="second", zones=now.zones)
    assert tpu._zone(dry, now, "one", None) == "new-b" and tpu._zone(dry, other, "one", None) == "new-a"
    gone = types.SimpleNamespace(dry_run=False, nodes=lambda zone, timeout=None: [
        types.SimpleNamespace(name="one", queued_resource=None)], argv=lambda *args: list(args),
        run=lambda argv, capture=True: types.SimpleNamespace(returncode=0))
    forgotten = []
    assert tpu.deleted(now, gone, Tpu(gone, "one", "new-b"), forgotten.append) == 0
    assert config.cached_zone("first/one") is None and forgotten == ["one"]


def test_a_batch_splits_its_tokens_over_the_sequence_axis_and_no_rows_table():
    """On a mesh with a sequence axis, a row's documents stay whole on every device its tokens lie on, a
    preference pair splits its halves' tokens past the halves, and a field of a pair's shape that is none of
    its tokens splits as any other."""
    import jax

    from dew.batch import DOCUMENTS_FIELD
    from dew.distributed.batches import batch_shardings
    from dew.training import MeshSpec

    mesh = MeshSpec(sequence=2).build()
    shapes = {"text": (8, 16), DOCUMENTS_FIELD: (8, 4, 2), "input_ids": (8, 2, 16), "other": (8, 2, 16)}
    placed = batch_shardings(mesh, {name: jax.ShapeDtypeStruct(shape, np.int32)
                                    for name, shape in shapes.items()})
    split = {name: [axis for axis, size in enumerate(shape)
                    if axis and placed[name].shard_shape(shape)[axis] != size]
             for name, shape in shapes.items()}
    assert split == {"text": [1], DOCUMENTS_FIELD: [], "input_ids": [2], "other": [1]}
