"""Conditional publication, transport bounds and URL credentials."""

import contextlib
import functools
import json
import os
import subprocess
import sys
import threading
import types
from pathlib import Path
from uuid import uuid4

import pytest
from storage_support import moto_bucket

from dew.data.sources import Files
from dew.data.storage import PreconditionFailed, Store


@pytest.fixture(params=["memory", "file", "s3"])
def store(request, tmp_path):
    if request.param == "memory":
        yield Store(f"memory://storage-{uuid4().hex}/value")
    elif request.param == "file":
        yield Store(str(tmp_path / "value"))
    else:
        with moto_bucket("storage-test") as (bucket, options):
            yield Store(f"s3://{bucket}/value", options)


def test_compare_and_swap_rejects_stale_and_duplicate_publication(store):
    first = store.put_if_absent(b"first")
    assert store.get_versioned().data == b"first"
    assert store.get_versioned().version == first
    with pytest.raises(PreconditionFailed):
        store.put_if_absent(b"other")
    second = store.put_if_match(b"second", first)
    with pytest.raises(PreconditionFailed):
        store.put_if_match(b"stale", first)
    assert second != first
    assert store.get_versioned().data == b"second"


def test_gcs_generation_preconditions_are_sent_to_the_json_api(tmp_path):
    """A Store over gcsfs's JSON API sends a write's generation precondition, and reads the generation
    it names, at a gs:// URL and at a storage profile's whose base is gcsfs's other name, gcs:// (the
    review of row 5556's head: a profile states its own name and its base's, and read by the protocol it
    states, it was refused conditional writes). The client is a process of its own whose gcsfs is imported
    with its zonal and hierarchical-namespace transport off (GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT=false, which
    gcsfs reads at its import): that transport discovers a bucket's layout over gRPC before it reads, which
    this HTTP fake does not serve."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, unquote, urlsplit

    versions = {}
    lock = threading.Lock()

    def metadata(key):
        generation, payload = versions[key][-1]
        return {
            "bucket": "bucket",
            "name": key,
            "size": str(len(payload)),
            "generation": str(generation),
            "updated": "2026-01-01T00:00:00.000Z",
        }

    class GCS(BaseHTTPRequestHandler):
        def log_message(self, *args):
            return

        def reply(self, status, payload):
            self.send_response(status)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def do_POST(self):
            query = parse_qs(urlsplit(self.path).query)
            key = query["name"][0]
            payload = self.rfile.read(int(self.headers["Content-Length"]))
            with lock:
                expected = str(versions[key][-1][0]) if key in versions else "0"
                if query.get("ifGenerationMatch") != [expected]:
                    self.reply(412, b'{"error":{"code":412,"message":"precondition failed"}}')
                    return
                versions.setdefault(key, []).append((int(expected) + 1, payload))
                self.reply(200, json.dumps(metadata(key)).encode())

        def do_GET(self):
            url = urlsplit(self.path)
            query = parse_qs(url.query)
            key = unquote(url.path.split("/o/", 1)[1]) if "/o/" in url.path else None
            with lock:
                if key is None:
                    prefix = query.get("prefix", [""])[0]
                    payload = json.dumps(
                        {"items": [metadata(name) for name in versions if name.startswith(prefix)]}
                    ).encode()
                elif key not in versions:
                    self.reply(404, b"missing")
                    return
                elif query.get("alt") == ["media"]:
                    wanted = int(query.get("generation", [versions[key][-1][0]])[0])
                    payload = next(payload for generation, payload in versions[key] if generation == wanted)
                else:
                    payload = json.dumps(metadata(key)).encode()
                self.reply(200, payload)

    with ThreadingHTTPServer(("127.0.0.1", 0), GCS) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        endpoint = f"http://127.0.0.1:{server.server_port}"
        profiles = tmp_path / "storage.toml"
        profiles.write_text(f'[lake]\nbase = "gcs"\ntoken = "anon"\nendpoint_url = "{endpoint}"\n')
        try:
            client = subprocess.run([sys.executable, "-c", """
import sys
import gcsfs
from dew.data.storage import PreconditionFailed, Store

for url, options in (("gs://bucket/value", {"token": "anon", "endpoint_url": sys.argv[1]}),
                     ("lake://bucket/profiled", {})):
    store = Store(url, options)
    assert isinstance(store.resolve()[0], gcsfs.core.GCSFileSystem), url
    first = store.put_if_absent(b"first")
    assert store.get_versioned().data == b"first"
    try:
        store.put_if_absent(b"duplicate")
    except PreconditionFailed:
        pass
    else:
        raise AssertionError(f"a second put_if_absent at {url} was not refused")
    second = store.put_if_match(b"second", first)
    try:
        store.put_if_match(b"stale", first)
    except PreconditionFailed:
        pass
    else:
        raise AssertionError(f"a put_if_match at {url} on a stale generation was not refused")
    assert store.get_versioned().version == second
    assert store.read() == b"second"
""", endpoint], capture_output=True, text=True,
                env={**os.environ, "GCSFS_EXPERIMENTAL_ZB_HNS_SUPPORT": "false",
                     "DEW_STORAGE_CONFIG": str(profiles)})
        finally:
            server.shutdown()
            thread.join()
    assert client.returncode == 0, client.stderr
    for key in ("value", "profiled"):
        assert [payload for _, payload in versions[key]] == [b"first", b"second"], key


def _observe(row, *, directory):
    from dew.data.storage import Mirrored

    (directory / f"{os.getpid()}.json").write_text(json.dumps(Mirrored().metrics()))
    return row


COUNTED = ("data/mirror/hits", "data/mirror/misses", "data/mirror/downloaded_bytes")
"""The mirror counters a run's statistics hold to the processes' own, each counted exactly."""


def _mirrored_store(tmp_path):
    """Forty records in twenty ArrayRecord shards, read through a fresh Dew mirror, each row's process's
    counters observed by `_observe` in `tmp_path / "observed"`."""
    import numpy as np

    from dew.data import Memory
    from dew.data.pipeline import Pipeline
    from dew.data.sinks import export

    root = tmp_path / "records"
    export(Memory([{"id": np.int64(index)} for index in range(40)]), str(root), format="array_record",
           rows_per_shard=2)
    # An ArrayRecord shard's physical size is far past its two small records: room for every reader's pin.
    source = Files(f"dewcache::file://{root}", storage_options={
        "dewcache": {"cache_storage": str(tmp_path / "mirror"), "max_bytes": 64 << 20}})
    return Pipeline(source).map(functools.partial(_observe, directory=tmp_path / "observed"))


def _workers_counters(observed) -> dict[str, float]:
    """The mirror counters every loading worker last observed, summed over the workers."""
    summed = dict.fromkeys(COUNTED, 0.0)
    for path in observed.glob("*.json"):
        if path.stem != str(os.getpid()):
            counters = json.loads(path.read_text())
            for name in COUNTED:
                summed[name] += counters.get(name, 0.0)
    return summed


@pytest.mark.parametrize(("workers", "read", "elastic"), [
    (2, "streamed", False), (2, "indexed", True), ("auto", "indexed", False), ("auto", "streamed", True),
    ("auto", "streamed", False)])
def test_a_runs_mirror_metrics_count_its_loading_workers_reads(tmp_path, workers, read, elastic):
    """A store read through Dew's mirror by loading workers, per share or elastically: each worker opens its
    shards through its own process's mirror, and the run's statistics count each of those opens and their
    bytes beside the reading process's own (row 4339), each worker's counters carried by the position it
    hands the reader. Automatic loading reads in workers over a run long enough to pay for them, which
    the read states (`steps`), on a host of more than one CPU (`Loading.resolved`; sized here for four,
    a CI task's quota of one leaving a worker no parallelism, so the process reads), but a stream cut per
    share, which it reads in the process: its batches would be its workers' count's
    (`dew.data.lowering._Build.in_order`)."""
    import dataclasses

    from dew.data import Loading
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition, Host
    from dew.data.storage import Mirrored

    (tmp_path / "observed").mkdir()
    since = Mirrored.now()
    chain = _mirrored_store(tmp_path).repeat(1).batch(1)
    loader = compile(chain.elastic() if elastic else chain, read=read, steps=10**9,
                     loading=Loading(workers=workers, max_workers=2, threads=1, read_buffer=1,
                                     worker_buffer=1, cache=False,
                                     host=dataclasses.replace(Host.current(), cpus=4)))
    with contextlib.closing(loader.train(DataPartition())) as reader:
        assert len(list(reader)) == 40
        statistics = dict(loader.statistics())
    workers_did = _workers_counters(tmp_path / "observed")
    in_workers = not (workers == "auto" and read == "streamed" and not elastic)
    assert (workers_did["data/mirror/misses"] > 0) == in_workers
    own = since.metrics()
    assert {name: statistics[name] for name in COUNTED} == {name: own.get(name, 0.0) + workers_did[name]
                                                            for name in COUNTED}


@pytest.mark.parametrize("read", ["indexed", "streamed"])
def test_an_exports_records_are_read_in_the_codec_its_manifest_names(tmp_path, read):
    """A sharded export is read as its manifest says its records are written: Dew's rows decoded, and one in
    a codec this Dew has no reader for refused, never handed on as the bytes it holds."""
    import hashlib

    import numpy as np

    from dew.data import Loading, Memory
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition
    from dew.data.sinks import export
    from dew.data.sources import TokenFiles
    from dew.data.storage import EXPORT_MANIFEST

    root = tmp_path / "records"
    committed = export(Memory([{"id": np.int64(index), "text": np.arange(2)} for index in range(4)]),
                       str(root), format="array_record", length_field="text")
    assert len(TokenFiles(str(root)).tokens) == 8
    assert Files(str(root)).committed == TokenFiles(str(root)).committed == committed

    def rows():
        loader = compile(Files(str(root)).repeat().batch(4), read=read, loading=Loading(workers=0))
        return sorted(np.asarray(next(loader.train(DataPartition()))["id"]).tolist())

    assert rows() == [0, 1, 2, 3]
    manifest = json.loads((root / EXPORT_MANIFEST).read_text())
    for codec in (manifest["codec"] + 1, "zstd"):
        stated = json.dumps({**manifest, "codec": codec}, sort_keys=True, separators=(",", ":")).encode()
        (root / EXPORT_MANIFEST).write_bytes(stated)
        (root / "_SUCCESS").write_text(hashlib.sha256(stated).hexdigest())
        with pytest.raises(ValueError):
            rows()
        with pytest.raises(ValueError):
            _ = TokenFiles(str(root)).tokens


def test_a_native_writers_record_shards_read_back_as_the_payloads_it_wrote(tmp_path):
    """An export through a writer of its own that writes record shards, whose files the manifest lists with
    no row count: every record reads back, by index and into memory, as the payload written."""
    from dew.data import Memory
    from dew.data.sinks import export
    from dew.data.sources.records import write_array_record

    def write(rows, directory, filesystem):
        for number, batch in enumerate(rows):
            write_array_record(Path(directory) / f"part-{number}",
                               [row["text"].encode() for row in batch.to_pylist()])

    shards = types.SimpleNamespace(format="array_record", write=write)
    words = ["one", "two", "three", "four", "five"]
    export(Memory([{"text": word} for word in words]), str(tmp_path / "out"), format=shards,
           rows_per_shard=2)
    source = Files(str(tmp_path / "out"))
    indexed = source.records("indexed")
    assert [indexed[at] for at in range(len(indexed))] == [word.encode() for word in words]
    assert list(source.records("memory")) == [word.encode() for word in words]
