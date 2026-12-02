"""Conditional publication, transport bounds and URL credentials."""

import hashlib
import json
import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import fsspec
import pytest
from fsspec.implementations.local import LocalFileSystem
from storage_support import moto_bucket

from dew.data.sources import Files
from dew.data.storage import BoundedFileCache, PreconditionFailed, Store, Versioned, _profile


@pytest.fixture(params=["memory", "file", "s3"])
def store(request, tmp_path):
    if request.param == "memory":
        yield Store(f"memory://storage-{uuid4().hex}/value")
    elif request.param == "file":
        yield Store(str(tmp_path / "value"))
    else:
        with moto_bucket("storage-test") as (bucket, options):
            yield Store(f"s3://{bucket}/value", options)


def test_a_versioned_s3_read_is_the_filesystems_own_request():
    """An S3 store's versioned read sends what its filesystem's options add to every request: an
    object written under a customer-provided key (SSE-C) is read with that key, and an object that
    is absent raises FileNotFoundError."""
    import base64
    import hashlib
    import os

    secret = os.urandom(32)
    sealed = {"SSECustomerAlgorithm": "AES256", "SSECustomerKey": base64.b64encode(secret).decode(),
              "SSECustomerKeyMD5": base64.b64encode(hashlib.md5(secret).digest()).decode()}
    with moto_bucket("sealed", s3_additional_kwargs=sealed) as (bucket, options):
        fs = fsspec.filesystem("s3", **options)
        fs.pipe(f"{bucket}/value", b"payload")
        # The read's own parameters, as botocore builds the request from them.
        sent = []
        fs.s3.meta.events.register("before-parameter-build.s3.GetObject",
                                   lambda params, **kwargs: sent.append(dict(params)))
        assert Store(f"s3://{bucket}/value", options).get_versioned().data == b"payload"
        assert sent and all(sent[-1].get(name) == value for name, value in sealed.items())
        with pytest.raises(FileNotFoundError):
            Store(f"s3://{bucket}/absent", options).get_versioned()


def test_a_conditional_s3_write_is_the_filesystems_own_request():
    """An S3 store's conditional writes send what its filesystem's options add to every request, as its
    reads do: a write under a customer-provided key (SSE-C) puts the object with that key, which a read
    of it then needs; a write whose condition fails raises PreconditionFailed, the stored object as it
    was."""
    import base64
    import hashlib

    secret = os.urandom(32)
    sealed = {"SSECustomerAlgorithm": "AES256", "SSECustomerKey": base64.b64encode(secret).decode(),
              "SSECustomerKeyMD5": base64.b64encode(hashlib.md5(secret).digest()).decode()}
    with moto_bucket("sealed-put", s3_additional_kwargs=sealed) as (bucket, options):
        fs = fsspec.filesystem("s3", **options)
        sent = []
        fs.s3.meta.events.register("before-parameter-build.s3.PutObject",
                                   lambda params, **kwargs: sent.append(dict(params)))
        store = Store(f"s3://{bucket}/value", options)
        first = store.put_if_absent(b"first")
        assert sent and all(sent[-1].get(name) == value for name, value in sealed.items())
        with pytest.raises(PreconditionFailed):
            store.put_if_absent(b"again")
        second = store.put_if_match(b"second", first)
        with pytest.raises(PreconditionFailed):
            store.put_if_match(b"stale", first)
        read = store.get_versioned()
        assert (read.data, read.version) == (b"second", second)


@pytest.mark.parametrize("publish", ["write", "put_if_absent"])
def test_a_local_publication_has_a_plain_writes_mode_and_a_failed_one_leaves_nothing(tmp_path, monkeypatch,
                                                                                       publish):
    """A local write, plain or conditional, publishes by one rename (dew._files.write_atomically): the file
    has the mode a plain write gives under the umask, not a temporary file's private one, and a write
    that fails leaves no temporary beside its target."""
    target = tmp_path / "value"
    previous = os.umask(0o022)
    try:
        getattr(Store(str(target)), publish)(b"first")
    finally:
        os.umask(previous)
    assert oct(target.stat().st_mode & 0o777) == oct(0o644)

    full = OSError("disk full")

    def interrupted(fd):
        raise full

    monkeypatch.setattr(os, "fsync", interrupted)
    before = {path.name for path in tmp_path.iterdir()}
    with pytest.raises(OSError) as raised:
        getattr(Store(str(tmp_path / "other")), publish)(b"second")
    assert raised.value is full
    assert {path.name for path in tmp_path.iterdir()} - before <= {"other.cas.lock"}, "only a CAS lock"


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


def test_an_immutable_put_accepts_its_own_retry_and_refuses_other_bytes(store):
    version = store.put_immutable(b"payload")
    assert store.put_immutable(b"payload") == version == store.get_versioned().version
    with pytest.raises(ValueError):
        store.put_immutable(b"different")
    assert store.read() == b"payload"


def test_a_filesystem_of_its_own_supplies_conditional_writes():
    """A third-party filesystem plugs into Store through put_conditional and
    imports nothing of Dew: a plain FileExistsError is a failed precondition,
    and its ukey names the versions put_if_match compares."""
    from fsspec.implementations.memory import MemoryFileSystem

    class Conditional(MemoryFileSystem):
        protocol = "conditional"

        @classmethod
        def _strip_protocol(cls, path):
            return super()._strip_protocol(path.replace("conditional://", "memory://", 1))

        def ukey(self, path):
            return hashlib.sha256(self.cat_file(path)).hexdigest()

        def put_conditional(self, path, payload, version):
            if (self.ukey(path) if self.exists(path) else None) != version:
                raise FileExistsError(path)
            self.pipe_file(path, payload)
            return self.ukey(path)

    fsspec.register_implementation("conditional", Conditional, clobber=True)
    store = Store(f"conditional://storage-{uuid4().hex}/value")
    first = store.put_if_absent(b"first")
    assert store.get_versioned() == Versioned(b"first", first)
    with pytest.raises(PreconditionFailed):
        store.put_if_absent(b"other")
    second = store.put_if_match(b"second", first)
    with pytest.raises(PreconditionFailed):
        store.put_if_match(b"stale", first)
    assert store.get_versioned() == Versioned(b"second", second)
    assert store.put_immutable(b"second") == second


def test_an_immutable_put_reads_again_only_an_upload_that_reads_back_otherwise():
    """`put_immutable`'s retries are for an object it created that reads back with other bytes, which no
    transport checks: it is read again, and returns once a read verifies, or raises an OSError after its
    retries. A failed transfer raises at once, since the transport has retried it already."""
    from fsspec.implementations.memory import MemoryFileSystem

    calls = {"writes": 0, "reads": 0}

    class Flaky(MemoryFileSystem):
        protocol = "flaky"
        garbled = 1
        refused = False

        @classmethod
        def _strip_protocol(cls, path):
            return super()._strip_protocol(path.replace("flaky://", "memory://", 1))

        def ukey(self, path):
            return hashlib.sha256(super().cat_file(path)).hexdigest()

        def cat_file(self, path, *args, **kwargs):
            calls["reads"] += 1
            payload = super().cat_file(path, *args, **kwargs)
            # The first `garbled` reads return other bytes, as a store that has yet to settle would.
            return payload[::-1] if calls["reads"] <= type(self).garbled else payload

        def put_conditional(self, path, payload, version):
            calls["writes"] += 1
            if type(self).refused:
                raise ConnectionError("the transfer failed after the transport's own retries")
            if (self.ukey(path) if self.exists(path) else None) != version:
                raise FileExistsError(path)
            self.pipe_file(path, payload)
            return self.ukey(path)

    fsspec.register_implementation("flaky", Flaky, clobber=True)
    store = Store(f"flaky://storage-{uuid4().hex}/value")
    assert store.put_immutable(b"payload", retries=2) == store.get_versioned().version
    assert (calls["writes"], calls["reads"]) == (1, 3)
    calls.update(writes=0, reads=0)
    Flaky.garbled = 9
    with pytest.raises(OSError):
        Store(f"flaky://storage-{uuid4().hex}/value").put_immutable(b"payload", retries=2)
    assert (calls["writes"], calls["reads"]) == (1, 3)
    calls.update(writes=0, reads=0)
    Flaky.refused = True
    with pytest.raises(ConnectionError):
        Store(f"flaky://storage-{uuid4().hex}/value").put_immutable(b"payload", retries=5)
    assert (calls["writes"], calls["reads"]) == (1, 0)


def test_an_immutable_put_to_a_store_that_reads_its_writes_back_at_once_refuses_other_bytes_at_once():
    """A store that states a write is read back at once (`READ_AFTER_WRITE`: this process's memory here, S3
    and GCS as their makers state it) holds what it took: an object it reads back otherwise was written
    otherwise, refused on its first read whatever the retries."""
    from fsspec.implementations.memory import MemoryFileSystem

    reads = []

    class Garbling(MemoryFileSystem):
        protocol = ("garbling", "memory")

        @classmethod
        def _strip_protocol(cls, path):
            return super()._strip_protocol(path.replace("garbling://", "memory://", 1))

        def cat_file(self, path, *args, **kwargs):
            reads.append(path)
            return super().cat_file(path, *args, **kwargs)[::-1]

    fsspec.register_implementation("garbling", Garbling, clobber=True)
    with pytest.raises(OSError):
        Store(f"garbling://storage-{uuid4().hex}/value").put_immutable(b"payload", retries=5)
    assert len(reads) == 1


def test_a_gcs_read_whose_store_goes_silent_fails_rather_than_waiting():
    """A GCS store that takes a connection and never answers fails the transfer once it has been idle
    `IDLE_SECONDS`, as an S3 transfer does by botocore's own bound, where gcsfs bounds none: a close that
    waits out its transfers (`dew.data.cache`) ends when its store is gone."""
    import socket

    import aiohttp

    silent = socket.socket()
    silent.bind(("127.0.0.1", 0))
    silent.listen()
    taken = []
    threading.Thread(target=lambda: taken.append(silent.accept()), daemon=True).start()
    # Idle a second, where a store's own bound is `IDLE_SECONDS`.
    store = Store(f"gs://silent-{uuid4().hex}/object",
                  {"endpoint_url": f"http://127.0.0.1:{silent.getsockname()[1]}", "token": "anon"},
                  idle_seconds=1)
    try:
        with pytest.raises((OSError, TimeoutError, aiohttp.ClientError)):
            store.read()
        assert taken
    finally:
        silent.close()


def test_two_finalizers_publish_only_one_snapshot(store):
    start = threading.Barrier(2)

    def publish(data):
        start.wait()
        try:
            store.put_if_absent(data)
            return data
        except PreconditionFailed as error:
            return error

    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(publish, [b"a", b"b"]))
    assert sum(isinstance(result, PreconditionFailed) for result in results) == 1
    assert store.read() == next(result for result in results if isinstance(result, bytes))


_COMMIT_OF = """
import json, sys
from huggingface_hub import HfFileSystem
from dew.data.storage import _hub_commit
print(json.dumps(_hub_commit(HfFileSystem(endpoint=sys.argv[1]), "owner/data@main/rows.json")))
"""
"""A process's pin of a loopback Hub's file, its filesystem's endpoint the Hub's (`_hub_commit`)."""


def test_a_hub_objects_commit_is_asked_of_its_filesystems_own_endpoint(tmp_path):
    """A Hub object's commit is asked of the endpoint its filesystem reads (a private Hub's, a mirror's),
    not the process's default Hub, here one that answers nothing: a loopback Hub's repo pins to its own
    commit (row 14125: asked of the default Hub, it failed or named another repository's commit)."""
    from local_hub import LocalHub, hub_environment

    (tmp_path / "rows.json").write_text("[]")
    with LocalHub({"owner/data": {"rows.json": tmp_path / "rows.json"}}) as hub:
        # The default Hub a closed port: only the filesystem's own endpoint answers.
        env = {**hub_environment(None, tmp_path), "HF_ENDPOINT": "http://127.0.0.1:9"}
        done = subprocess.run([sys.executable, "-c", _COMMIT_OF, hub.endpoint], env=env, capture_output=True,
                              text=True, check=False, timeout=120)
        commit = hub.commit("owner/data")
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout) == [commit, f"models/owner/data@{commit}/rows.json"]


def test_a_store_is_described_while_a_providers_module_is_still_importing(tmp_path, monkeypatch):
    """A local store asked whether it is S3's while another thread imports s3fs, its module listed but its
    filesystem not yet bound (CPython lists a module as it starts executing), is not, and is described (the
    review of row 5556's head: the class read off the module that had not bound it raised)."""
    import types

    from dew.data.storage import is_filesystem

    monkeypatch.setitem(sys.modules, "s3fs", types.ModuleType("s3fs"))
    store = Store(str(tmp_path / "value"))
    assert not is_filesystem(store.resolve()[0], "s3")
    assert store.describe()

def test_named_profile_resolves_secrets_lazily(monkeypatch):
    _profile("credentialtest", "memory", {"credential": "env:DEW_TEST_MISSING_SECRET"})
    monkeypatch.delenv("DEW_TEST_MISSING_SECRET", raising=False)
    with pytest.raises(ValueError):
        Store("credentialtest://bucket/key").resolve()
    monkeypatch.setenv("DEW_TEST_MISSING_SECRET", "secret-value")
    fs, path = Store("credentialtest://bucket/key").resolve()
    fs.pipe_file(path, b"present")
    assert fs.cat_file(path) == b"present"


def test_a_profile_over_this_hosts_disk_exports_provisions_and_reads_as_the_disk_does(tmp_path):
    """A storage profile whose base is this host's disk, by either of its names, is that disk: an
    export to it commits there, and its ArrayRecord shards, a line file's offset index and a Parquet
    file read there by their own readers."""
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq

    from dew.data.sinks import export
    from dew.data.sources import Memory

    rows = [{"id": np.int64(index)} for index in range(5)]
    for base in ("file", "local"):
        name = f"disk{base}"
        _profile(name, base, {})
        root = tmp_path / base
        root.mkdir()
        export(Memory(rows), f"{name}://{root}/records", format="array_record", rows_per_shard=2)
        records = Files(f"{name}://{root}/records").records("indexed")
        assert [int(records[index]["id"]) for index in range(len(records))] == list(range(5))
        (root / "rows.jsonl").write_text("".join(json.dumps({"id": index}) + "\n" for index in range(5)))
        lines = Files(f"{name}://{root}/rows.jsonl")
        lines.provision()
        assert [lines.records("indexed")[index]["id"] for index in (4, 0)] == [4, 0]
        pq.write_table(pa.table({"id": list(range(5))}), root / "rows.parquet")
        table = Files(f"{name}://{root}/rows.parquet").records("memory")
        assert [int(table[index]["id"]) for index in range(5)] == list(range(5))


def test_local_content_versions_are_shared_and_refreshed_after_writes(tmp_path, monkeypatch):
    """Independent readers share one complete checksum per local file version."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    path = tmp_path / "corpus.txt"
    payload = b"a" * (192 * 1024)
    path.write_bytes(payload)
    opened = []
    open_file = LocalFileSystem.open

    def count(self, filename, *args, **kwargs):
        if Path(filename).resolve() == path:
            opened.append(filename)
        return open_file(self, filename, *args, **kwargs)

    monkeypatch.setattr(LocalFileSystem, "open", count)

    def version(filename):
        return Files(str(filename), format="text").fingerprint()["files"][0]["version"]

    with ThreadPoolExecutor(4) as readers:
        versions = list(readers.map(version, [path] * 4))
    assert versions == [hashlib.sha256(payload).hexdigest()] * 4
    alias = tmp_path / "alias.txt"
    alias.symlink_to(path)
    assert version(alias) == versions[0]
    assert len(opened) == 1
    reopened = subprocess.run([sys.executable, "-c", """
import os
import sys
from fsspec.implementations.local import LocalFileSystem
from dew.data.storage import content_version

class CachedOnly(LocalFileSystem):
    def _open(self, *args, **kwargs):
        raise RuntimeError("a persisted content version reread its source")

filename = sys.argv[1]
print(content_version(CachedOnly(), filename, os.stat(filename).st_size))
""", str(path)], capture_output=True, text=True, check=True)
    assert reopened.stdout.strip() == versions[0]
    with path.open("r+b") as file:
        file.seek(len(payload) // 2)
        file.write(b"b")
    changed = version(path)
    assert changed != versions[0]
    assert len(opened) == 2
    metadata = path.stat()
    replacement = tmp_path / "replacement.txt"
    replacement.write_bytes(b"c" * len(payload))
    os.utime(replacement, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))
    replacement.replace(path)
    assert version(path) != changed
    assert len(opened) == 3


def test_processes_sharing_the_cache_version_their_files_at_once(tmp_path, monkeypatch):
    """Four processes sharing Dew's cache version 64 local files at once, each in its own order:
    each file's version is recorded alone, so every process reads every file's checksum, none
    waiting on another file's record. It reads them as they come, a check of what concurrent
    versioning returns; the load under which a shared store failed is not reproduced here."""
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    paths = []
    for index in range(64):
        path = tmp_path / f"{index:02d}.txt"
        path.write_bytes(bytes([index]) * (16 * 1024 + index))
        paths.append(str(path))
    script = """
import os
import random
import sys
from fsspec.implementations.local import LocalFileSystem
from dew.data.storage import content_version

paths = sys.argv[2:]
random.Random(int(sys.argv[1])).shuffle(paths)
for path in paths:
    print(path, content_version(LocalFileSystem(), path, os.stat(path).st_size))
"""
    readers = [subprocess.Popen([sys.executable, "-c", script, str(seed), *paths], stdout=subprocess.PIPE,
                                text=True, env={**os.environ, "XDG_CACHE_HOME": str(tmp_path / "cache")})
               for seed in range(4)]
    expected = {path: hashlib.sha256(Path(path).read_bytes()).hexdigest() for path in paths}
    for reader in readers:
        out, _ = reader.communicate()
        assert reader.returncode == 0
        assert dict(line.split() for line in out.splitlines()) == expected


def test_cache_keeps_active_file_pinned_and_evicts_lru(tmp_path):
    remote = fsspec.filesystem("memory")
    root = f"cache-{uuid4().hex}"
    for name in ("a", "b", "c"):
        remote.pipe_file(f"{root}/{name}", name.encode() * 4)
    cache = BoundedFileCache(fs=remote, cache_storage=str(tmp_path), max_bytes=8)
    active = cache.open(f"{root}/a", "rb")
    with cache.open(f"{root}/b", "rb") as file:
        assert file.read() == b"bbbb"
    with cache.open(f"{root}/c", "rb") as file:
        assert file.read() == b"cccc"
    assert active.read() == b"aaaa"
    assert cache._check_file(f"{root}/a")
    assert not cache._check_file(f"{root}/b")
    assert cache._check_file(f"{root}/c")
    active.close()
    assert (
        sum(
            path.stat().st_size
            for path in tmp_path.iterdir()
            if path.name not in ("cache", ".dew-lock") and not path.name.endswith(".pin")
        )
        <= 8
    )


def test_oversized_file_bypasses_transport_cache(tmp_path):
    remote = fsspec.filesystem("memory")
    path = f"cache-{uuid4().hex}/large"
    remote.pipe_file(path, b"abcdefgh")
    cache = BoundedFileCache(fs=remote, cache_storage=str(tmp_path), max_bytes=4)
    with cache.open(path, "rb") as file:
        assert file.read() == b"abcdefgh"
    assert not cache._check_file(path)


def test_concurrent_misses_download_once(tmp_path, monkeypatch):
    remote = fsspec.filesystem("memory")
    path = f"cache-{uuid4().hex}/one"
    remote.pipe_file(path, b"content")
    cache = BoundedFileCache(fs=remote, cache_storage=str(tmp_path), max_bytes=1024)
    download = remote.get_file
    calls = []

    def count(*args, **kwargs):
        calls.append(args[0])
        return download(*args, **kwargs)

    monkeypatch.setattr(remote, "get_file", count)

    def read(_):
        with cache.open(path, "rb") as file:
            return file.read()

    with ThreadPoolExecutor(4) as pool:
        assert list(pool.map(read, range(4))) == [b"content"] * 4
    assert len(calls) == 1


def test_distinct_transport_misses_download_concurrently_within_the_shared_budget(tmp_path, monkeypatch):
    remote = fsspec.filesystem("memory")
    prefix = f"parallel-cache-{uuid4().hex}"
    paths = [prefix + "/a", prefix + "/b"]
    for path in paths:
        remote.pipe_file(path, path.encode())
    waiting = threading.Barrier(2)
    download = remote.get_file

    def synchronize(*args, **kwargs):
        waiting.wait(timeout=5)
        return download(*args, **kwargs)

    monkeypatch.setattr(remote, "get_file", synchronize)
    cache = BoundedFileCache(fs=remote, cache_storage=str(tmp_path), max_bytes=1024)

    def read(path):
        with cache.open(path, "rb") as file:
            return file.read()

    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(read, paths)) == [path.encode() for path in paths]
    assert cache.metrics()["downloaded_bytes"] == sum(len(path) for path in paths)


@pytest.mark.parametrize("outer", ["simplecache", "simplecache://"])
def test_a_chained_url_keeps_each_protocols_options_under_dews_mirror(tmp_path, outer):
    """A chained store (`simplecache::file://...`, its outer link bare or spelled as a URL) read through Dew's
    mirror keeps each link's options as fsspec reads a chain's: the inner filesystem its own, as an
    unchained store's are its own."""
    from dew.data.storage import backing

    target = tmp_path / "nested" / "object"
    mirror = {"cache_storage": str(tmp_path / "mirror"), "max_bytes": 1 << 20}
    chained = Store(f"{outer}::file://{target}", {"file": {"auto_mkdir": True}, "dewcache": mirror}).cached()
    assert backing(chained.resolve()[0]).auto_mkdir
    plain = Store(f"file://{target}",
                  {"auto_mkdir": True, "dewcache": {**mirror, "cache_storage": str(tmp_path / "plain")}})
    assert backing(plain.cached().resolve()[0]).auto_mkdir


def test_url_chain_reads_and_writes_memory(tmp_path):
    store = Store(
        f"dewcache::memory://chain-{uuid4().hex}/object",
        {"dewcache": {"cache_storage": str(tmp_path), "max_bytes": 1024}},
    )
    store.put_if_absent(b"through the chain")
    assert store.read() == b"through the chain"
    old = store.get_versioned()
    store.put_if_match(b"changed", old.version)
    assert store.read() == b"changed"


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


@pytest.mark.network
def test_real_r2_conditional_publication_and_bounded_read(tmp_path):
    root = os.environ["DEW_DATA_TEST_URL"]  # a writable remote smoke prefix
    store = Store(root.rstrip("/") + "/CURRENT")
    first = ('{"generation":"' + uuid4().hex + '"}').encode()
    try:
        previous = store.get_versioned()
    except FileNotFoundError:
        store.put_if_absent(first)
    else:
        store.put_if_match(first, previous.version)
    with pytest.raises(PreconditionFailed):
        store.put_if_absent(b'{"generation":"two"}')
    cached = Store(
        "dewcache::" + store.url, {"dewcache": {"cache_storage": str(tmp_path), "max_bytes": 1024}}
    )
    assert cached.read() == first
    fs, path = store.resolve()
    assert fs.cat_file(path, start=0, end=8) == first[:8]
    fs.rm(path)
    assert not fs.exists(path)


@pytest.mark.parametrize("opened", ["memory", "local"])
def test_an_open_files_size_and_digest_are_its_bytes_whatever_store_opened_it(opened, tmp_path):
    """The size and digest of a file read from its start (`object_info`) are its bytes', an in-memory
    store's file, whose digest reads its buffer and leaves its position, as a local one's."""
    import fsspec

    from dew.data.storage import object_info

    payload = bytes(range(256)) * 9
    path = f"memory://object-info-{uuid4().hex}/data" if opened == "memory" else str(tmp_path / "data")
    fsspec.filesystem("memory" if opened == "memory" else "file").pipe_file(path, payload)
    with fsspec.open(path, "rb") as handle:
        assert object_info(handle) == object_info(payload)


class _Observed:
    """Each process's mirror counters as it last read a row, written to `directory` by its process id: a
    loading worker's, which the reading process cannot see itself."""

    def __init__(self, directory):
        self.directory = str(directory)

    def __call__(self, row):
        from dew.data.storage import Mirrored

        # A loading worker is a process of its own: its mirrors' counters since it began are its reads'.
        Path(self.directory, f"{os.getpid()}.json").write_text(json.dumps(Mirrored().metrics()))
        return row


COUNTED = ("data/mirror/hits", "data/mirror/misses", "data/mirror/downloaded_bytes")
"""The mirror counters a run's statistics hold to the processes' own, each counted exactly."""


def _mirrored_store(tmp_path):
    """Forty records in twenty ArrayRecord shards, read through a fresh Dew mirror, each row's process's
    counters observed (`_Observed`) in `tmp_path / "observed"`."""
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
    return Pipeline(source).map(_Observed(tmp_path / "observed"))


def _workers_counters(observed) -> dict[str, float]:
    """The mirror counters every loading worker last observed, summed over the workers."""
    summed = dict.fromkeys(COUNTED, 0.0)
    for path in observed.glob("*.json"):
        if path.stem != str(os.getpid()):
            for name in COUNTED:
                summed[name] += json.loads(path.read_text()).get(name, 0.0)
    return summed


@pytest.mark.parametrize("elastic", [False, True])
@pytest.mark.parametrize("read", ["streamed", "indexed"])
@pytest.mark.parametrize("workers", [2, "auto"])
def test_a_runs_mirror_metrics_count_its_loading_workers_reads(tmp_path, workers, read, elastic):
    """A store read through Dew's mirror by loading workers, per share or elastically: each worker opens its
    shards through its own process's mirror, and the run's statistics count each of those opens and their
    bytes beside the reading process's own (row 4339), each worker's counters carried by the position it
    hands the reader. Automatic loading reads in workers over a run long enough to pay for them, which
    the read states (`steps`), but a stream cut per share, which it reads in the process: its batches would
    be its workers' count's (`dew.data.lowering._Build.in_order`)."""
    from dew.data import Loading
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition
    from dew.data.storage import Mirrored

    (tmp_path / "observed").mkdir()
    since = Mirrored.now()
    chain = _mirrored_store(tmp_path).repeat(1).batch(1)
    loader = compile(chain.elastic() if elastic else chain, read=read, steps=10**9,
                     loading=Loading(workers=workers, max_workers=2, threads=1, read_buffer=1,
                                     worker_buffer=1, cache=False))
    reader = loader.train(DataPartition())
    try:
        assert len(list(reader)) == 40
        statistics = dict(loader.statistics())
    finally:
        reader.close()
    workers_did = _workers_counters(tmp_path / "observed")
    in_workers = not (workers == "auto" and read == "streamed" and not elastic)
    assert (workers_did["data/mirror/misses"] > 0) == in_workers
    own = since.metrics()
    assert {name: statistics[name] for name in COUNTED} == {name: own.get(name, 0.0) + workers_did[name]
                                                            for name in COUNTED}


def test_a_run_counts_its_own_mirror_reads_never_an_earlier_readers_of_its_process(tmp_path):
    """A run whose reads go through no mirror logs no mirror counters, though a reader before it in its
    process read through one (rows 5220, 5221: such a run logged that reader's hits and misses as its
    own)."""
    from dew.data import Loading, Memory
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition

    earlier = Store(f"dewcache::memory://earlier-{uuid4().hex}/object",
                    {"dewcache": {"cache_storage": str(tmp_path / "earlier"), "max_bytes": 1024}})
    earlier.put_if_absent(b"read before the run")
    assert earlier.read() == b"read before the run"
    # One pass: a training read of a chain that states no repeat reads it endlessly.
    loader = compile(Memory([{"id": index} for index in range(8)]).repeat(1).batch(2),
                     loading=Loading(workers=0))
    reader = loader.train(DataPartition())
    try:
        assert len(list(reader)) == 4
        statistics = dict(loader.statistics())
    finally:
        reader.close()
    assert not any(name.startswith("data/mirror/") for name in statistics)


def test_a_memory_read_counts_the_mirror_reads_its_compile_made(tmp_path):
    """A memory read downloads its corpus through the mirror as its compile measures and holds it, before
    any reader is built: its run counts those reads, its own, and nothing an earlier reader of its process
    read (rows 5220, 5258)."""
    from dew.data import Loading
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition
    from dew.data.storage import Mirrored

    (tmp_path / "observed").mkdir()
    earlier = Store(f"dewcache::memory://earlier-{uuid4().hex}/object",
                    {"dewcache": {"cache_storage": str(tmp_path / "earlier"), "max_bytes": 1024}})
    earlier.put_if_absent(b"read before the run")
    assert earlier.read() == b"read before the run"
    since = Mirrored.now()
    loader = compile(_mirrored_store(tmp_path).repeat(1).batch(1), read="memory",
                     loading=Loading(workers=0, cache=False))
    compiled = since.metrics()
    reader = loader.train(DataPartition())
    try:
        assert len(list(reader)) == 40
        statistics = dict(loader.statistics())
    finally:
        reader.close()
    assert compiled["data/mirror/misses"] > 0
    assert {name: statistics[name] for name in COUNTED} == {name: since.metrics().get(name, 0.0)
                                                            for name in COUNTED}


def test_a_reader_restored_mid_read_counts_its_own_workers_mirror_reads_alone(tmp_path):
    """A read restored from a position saved mid-read counts what its own workers' mirrors do, not what
    the saving read's workers did, which the position carries (row 4339)."""
    from dew.data import Loading
    from dew.data.compile import compile
    from dew.data.dataset import DataPartition
    from dew.data.storage import Mirrored

    (tmp_path / "observed").mkdir()
    chain = _mirrored_store(tmp_path).repeat(1).batch(1)
    loading = Loading(workers=2, threads=1, read_buffer=1, worker_buffer=1, cache=False)
    # The observing step names no identity, so the read resumes where it left off without proving it.
    first = compile(chain, read="streamed", loading=loading, resume="relaxed").train(DataPartition())
    try:
        # One row left, which one worker reads: the other is spent, and Grain keeps the position the
        # restore handed it.
        for _ in range(39):
            next(first)
        saved = first.get_state()
    finally:
        first.close()
    for path in (tmp_path / "observed").glob("*.json"):
        path.unlink()
    since = Mirrored.now()
    loader = compile(chain, read="streamed", loading=loading, resume="relaxed")
    reader = loader.train(DataPartition())
    try:
        reader.set_state(saved)
        assert len(list(reader)) == 1
        statistics = dict(loader.statistics())
    finally:
        reader.close()
    own, workers_did = since.metrics(), _workers_counters(tmp_path / "observed")
    assert {name: statistics[name] for name in COUNTED} == {name: own.get(name, 0.0) + workers_did[name]
                                                            for name in COUNTED}
