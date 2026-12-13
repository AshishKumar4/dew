"""Read-mode capabilities, range splits, partition discovery and shard resume."""

import http.server
import importlib
import importlib.machinery
import math
import pickle
import sys
import threading
from pathlib import Path

import numpy as np
import pytest

from dew.data.dataset import Loading
from dew.data.sources import Memory


@pytest.mark.parametrize("trickled", ["headers", "body"])
def test_a_fetch_from_a_server_that_trickles_its_response_ends_at_its_timeout(trickled):
    """A server that sends its headers or its body a byte every tenth of a second holds a fetch
    no longer than its timeout: the attempt is dropped as transient while the server still has bytes
    to send, where it once read on byte by byte, each byte inside the socket's timeout, to the
    response's end, and not before its timeout (row 1947: the end is the timeout's, read off the
    response, not a wall-clock bound)."""
    import time

    from dew.data.pipeline import Rejected
    from dew.data.sources.urls import Fetch

    total, sent = 60, []

    class Trickle(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            if trickled == "headers":
                self.wfile.write(b"HTTP/1.1 200 OK\r\nX-Slow: ")
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(total))
                self.end_headers()
            for _ in range(total):
                self.wfile.write(b"x")
                self.wfile.flush()
                sent.append(1)
                time.sleep(0.1)

        def log_message(self, *arguments):
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Trickle)
    serving = threading.Thread(target=server.serve_forever, daemon=True)
    serving.start()
    try:
        began = time.monotonic_ns()
        fetched = Fetch(timeout=1.0)({"url": f"http://127.0.0.1:{server.server_port}/"})
        waited, sent_by_then = time.monotonic_ns() - began, len(sent)
    finally:
        server.shutdown()
        server.server_close()
    assert isinstance(fetched, Rejected) and not fetched.permanent
    # A byte every tenth of a second: a fetch held to its one-second timeout leaves the server about ten
    # sent, and twice that at most, not the sixty of a response read to its end (row 2447), and ends at
    # its deadline, set after `began`, not before it (asyncio runs a timer up to its clock's resolution
    # early; row 2091).
    assert sent_by_then <= 2 * 10
    assert waited >= 1_000_000_000 - math.ceil(time.get_clock_info("monotonic").resolution * 1_000_000_000)


def test_cli_exports_the_chain_of_the_file_it_names_and_no_other(tmp_path, monkeypatch):
    """Two files of one name in two directories each export their own chain, and a file named as a
    module the process holds elsewhere (the standard library's `json`), or as a package's module
    (`email.utils`), is refused, not read as it, and leaves the process as it was: its directory off the
    path, so no later import, a loading worker's included, reads it in the module's place."""
    from dew._cli.main import main
    from dew.data.sources import source

    # The exports accepted put their directories first on the path, as a run of the CLI does; the test's
    # alone.
    monkeypatch.setattr(sys, "path", [*sys.path])
    for corpus in ("first", "second"):
        (tmp_path / corpus).mkdir()
        (tmp_path / corpus / "corpus.py").write_text(
            f"from dew.data import Memory\ndata = Memory([{{'text': '{corpus}'}}])\n")
        exported = tmp_path / f"{corpus}-out"
        assert main(["data", "export", str(tmp_path / corpus / "corpus.py"), str(exported)]) == 0
        assert source(str(exported)).records("indexed")[0] == {"text": corpus}
    for named in ("json.py", "email.utils.py"):
        (tmp_path / named).write_text("from dew.data import Memory\ndata = Memory([{'text': 'mine'}])\n")
        with pytest.raises(ValueError):
            main(["data", "export", str(tmp_path / named), str(tmp_path / f"{named}-out")])
    assert str(tmp_path.resolve()) not in sys.path
    # The path's own search, as a fresh worker's import of the module makes it.
    assert importlib.machinery.PathFinder.find_spec("json").origin != str((tmp_path / "json.py").resolve())


def _indexed_source(kind: str, root: Path):
    """A source of `kind` that streams its indexed records, and the shards (id, location, start,
    stop, rows) its manifest names: the ids a cache keys rows by and a saved position counts into,
    which name no directory a local store's fingerprint leaves out."""
    from token_support import write_token_corpus

    from dew.data.pipeline import Pack, Pipeline
    from dew.data.sources import TFDS, TokenFiles

    if kind == "memory":
        return Memory([{"id": index} for index in range(7)], shard_rows=3), [
            ("records:0", "memory", 0, 3, 3), ("records:3", "memory", 3, 6, 3),
            ("records:6", "memory", 6, 7, 1)]
    if kind == "tfds":
        import tensorflow_datasets as tfds

        path = str(Path(__file__).parent / "fixtures" / "tfds" / "dew_images" / "1.0.0")
        return TFDS("dew_images", path=path, split="all", shard_rows=8,
                    decoders={"image": tfds.decode.SkipDecoding()}), [
            ("records:0", path, 0, 8, 8), ("records:8", path, 8, 16, 8), ("records:16", path, 16, 20, 4)]
    if kind == "generation":
        from dew.data.cache import Cache
        from dew.data.compile import publish

        generation = publish(Pipeline(Memory([{"id": index} for index in range(4100)])),
                             Cache(str(root / "cache")), read="indexed",
                             loading=Loading(workers=0, threads=1, read_buffer=0))
        url = generation.url
        return generation.source(), [("records:0", url, 0, 4096, 4096), ("records:4096", url, 4096, 4100, 4)]
    if kind == "planned":
        from dew.data.packing import PackedSource

        documents = [np.arange(3, dtype=np.int32) + index for index in range(1030)]
        held = Memory({"text": documents, "length": [3] * 1030}, identity="documents")
        return PackedSource.planned(held, Pack(4, bins=1)), [
            ("records:0", "memory:documents", 0, 1024, 1024),
            ("records:1024", "memory:documents", 1024, 1030, 6)]
    corpus = write_token_corpus(root, np.tile(np.array([5, 255], np.uint16), 1030), eos_id=255)
    tokens = TokenFiles(corpus.train).provision()
    if kind == "tokens":
        return tokens, [("records:0", corpus.train, 0, 1024, 1024),
                        ("records:1024", corpus.train, 1024, 1030, 6)]
    from dew.data.steps.windows import WindowSource

    windows = WindowSource(tokens, tokens.tokens, 4, 1)
    described = f"{tokens.describe()} causal windows=4,stride=1"
    return windows, [("records:0", described, 0, 1024, 1024), ("records:1024", described, 1024, 2048, 1024),
                     ("records:2048", described, 2048, 2056, 8)]


@pytest.mark.parametrize("kind", ["memory", "tfds", "tokens", "windows", "generation", "planned"])
def test_an_indexed_source_streams_as_bounded_shards_of_its_records(tmp_path, kind):
    """A source read by index streams as consecutive shards of its records, each named by its first
    record, wherever the source is; a shard reads that slice of the indexed records, and the
    manifest pickles, reader and all, for Grain's worker processes."""
    source, expected = _indexed_source(kind, tmp_path)
    manifest = source.manifest()
    named = [(shard.id, shard.uri, shard.start, shard.stop, shard.rows) for shard in manifest.shards]
    assert named == expected
    reopened = pickle.loads(pickle.dumps(manifest))
    records = source.records("indexed")
    streamed = (row for shard in reopened.shards for row in reopened.reader(shard))
    for i, row in zip(range(len(records)), streamed, strict=True):
        other = records[i]
        assert row.keys() == other.keys()
        for name, value in row.items():
            assert np.array_equal(value, other[name]), (i, name)




def test_a_plans_windows_are_laid_into_one_set_of_windows():
    """Documents laid into the windows a plan placed them in (`placed_windows`): each window holds its
    documents in the order given, its segment ids numbering them from 1, as first-fit packing of each
    window's documents alone lays them, and every window is a view of one set allocated once for as many
    windows as the plan fills, not a full pack's set a window (row 15897: a decision pass held one full set
    of `Pack.bins` windows a window until collation)."""
    from dew.data.packing import first_fit_windows, placed_windows
    from dew.data.pipeline import Pack

    pack = Pack(8, bins=16)
    documents = [{"text": np.arange(1, 1 + size, dtype=np.int32)} for size in (3, 4, 2, 5)]
    windows = [0, 0, 1, 1]
    laid = placed_windows(documents, windows, pack)
    alone = [first_fit_windows([documents[index] for index in (0, 1)], pack),
             first_fit_windows([documents[index] for index in (2, 3)], pack)]
    assert [held for _, held in laid] == [(0, 1), (2, 3)]
    for (window, _), [(own, _)] in zip(laid, alone, strict=True):
        assert window.keys() == own.keys()
        for name in window:
            np.testing.assert_array_equal(window[name], own[name])
    base = laid[0][0]["text"].base
    assert base is not None and base.shape[0] == 2 and laid[1][0]["text"].base is base, base


def test_a_read_its_source_cannot_take_is_refused_asking_its_source_once(monkeypatch):
    """A read a source cannot take, with no preparer asked to provision it, is refused naming the source, its
    support asked once (`_capabilities`): nothing could have changed it since (a missing remote index is not
    walked twice before the refusal)."""
    from dew.data import from_iter
    from dew.data.compile import compile
    from dew.data.sources.iterator import Iterated

    asked = []
    supports = Iterated.supports
    monkeypatch.setattr(Iterated, "supports", lambda self, read: asked.append(read) or supports(self, read))
    rows = from_iter(lambda: iter([{"x": np.zeros(2, np.float32)}] * 4), identity="rows").batch(2)
    with pytest.raises(ValueError, match="read='indexed' is unavailable"):
        compile(rows, read="indexed")
    assert asked.count("indexed") == 1, asked
