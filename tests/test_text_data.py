"""Text data for language models: tokenizers, token stores, and the presets that lay their tokens out
in windows (`presets.token_windows`) or pack their documents (`presets.lm`).

ByteTokenizer and the token sources are pure numpy; the HF tokenizer tests only
run when a cached copy of the hub is reachable, matching the repo's policy
that no test needs the network.
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest
from resumed_support import resumed_pass

from dew.data import ByteTokenizer, Loading, Memory, presets
from dew.data.compile import compile, held
from dew.data.dataset import DataPartition
from dew.data.pipeline import Dataset
from dew.data.sources.tokens import TokenFiles

REPO_ROOT = Path(__file__).resolve().parents[1]

LOADING = Loading(workers=0, threads=1, read_buffer=1, worker_buffer=1)


def _laid(rows: Dataset, seq_len: int, batch: int, *, stride: int | None = None, pack: str | None = None,
          bins: int = 8) -> Dataset:
    """A token store's tokens cut into windows of `seq_len` inputs `stride` apart, or its documents
    packed into rows of `seq_len` inputs (`pack`, `bins` rows open at once), in batches of `batch`."""
    if pack is None:
        return rows.pipe(presets.token_windows, seq_len=seq_len, batch=batch, stride=stride)
    return rows.pipe(presets.lm, None, seq_len=seq_len, batch=batch, pack=pack, bins=bins)


def _store(store: str | TokenFiles) -> TokenFiles:
    return store if isinstance(store, TokenFiles) else TokenFiles(str(store))


def _trained(store, seq_len, batch, *, stride=None, pack=None, bins=8, seed=0, read="memory",
             loading=LOADING):
    """A token store as a run trains on it: its windows shuffled by `seed` and repeated, or its
    documents packed in the store's order and the rows they make shuffled and repeated."""
    stored = _store(store)
    if pack is None:
        chain = _laid(stored.shuffle(seed).repeat(), seq_len, batch, stride=stride)
    else:
        rows = stored.pipe(presets.lm, None, seq_len=seq_len, batch=None, pack=pack, bins=bins)
        chain = rows.shuffle(seed).repeat().batch(batch)
    return compile(chain, read=read, loading=loading, seed=seed)


def _validated(store, seq_len, batch, *, pack=None, bins=8, read="memory", loading=LOADING):
    """A token store read once to validate on, in its order, laid out (`_laid`): its windows
    `seq_len` apart, or its documents packed."""
    chain = _laid(_store(store), seq_len, batch, pack=pack, bins=bins).read(read).loading(loading)
    return held(chain)(DataPartition())


# ---------------------------------------------------------------------------------
# Produced token stores

def _exported(text: str) -> np.ndarray:
    """`text`'s byte tokens as `dew data export` writes them, a line a document, each ended by the tokenizer's
    EOS (`--eos`, the default)."""
    tokenizer = ByteTokenizer()
    return np.concatenate([np.append(tokenizer.encode(line), tokenizer.eos_id)
                           for line in text.splitlines(keepends=True)])


def _export_cli(input_path, destination):
    """`dew data export` of a run file whose chain reads `input_path` as text, a line a document,
    whatever its name, into `destination` as byte tokens."""

    chain = destination.parent / "corpus_chain.py"
    chain.write_text(f"from dew.data import Files\n\ndata = Files({str(input_path)!r}, format='text')\n")
    return subprocess.run([sys.executable, "-m", "dew._cli.main", "data", "export", str(chain),
                           str(destination), "--format", "array_record", "--tokenizer", "byte",
                           "--read", "memory"], cwd=destination.parent,
                          capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(REPO_ROOT / "src"), "JAX_PLATFORMS": "cpu"},
                          check=False)


@pytest.mark.parametrize("missing", [False, True])
def test_data_export_leaves_every_file_it_did_not_create(tmp_path, missing):
    destination = tmp_path / "out"
    destination.mkdir()
    sentinel = destination / "all.bin"
    sentinel.write_bytes(b"unrelated bytes \x00\xff" * 64)
    before = sentinel.read_bytes()
    raw = tmp_path / "corpus.txt"
    raw.write_text("one line\nanother line\n" * 20, encoding="utf-8")
    source = tmp_path / "missing.txt" if missing else raw
    result = _export_cli(source, destination)
    assert (result.returncode == 0) == (not missing), result.stderr[-2000:]
    assert sentinel.read_bytes() == before
    if not missing:
        np.testing.assert_array_equal(TokenFiles(str(destination)).tokens[:], _exported(raw.read_text()))


# ---------------------------------------------------------------------------------
# Packed documents
# ---------------------------------------------------------------------------------

def test_packed_rows_fill_windows_with_whole_documents(tmp_path):
    from dew.data.sinks import export

    seq_len = 8  # windows of 9 ids
    # 4, 6 and 5 ids once each eos is counted: first fit puts 4 + 5 in one
    # window and 6 in the next.
    # Empty producer records can span a whole shard. They consume no
    # segment number and cannot shift later documents to an adjacent row.
    documents = ([], [10, 11, 12, 0], [], [], [20, 21, 22, 23, 24, 0], [30, 31, 32, 33, 0], [])
    url = str(tmp_path / "tokens")
    records = [{"text": np.asarray(ids, np.int32)} for ids in documents]
    export(Memory(records), url, format="array_record", length_field="text", rows_per_shard=2,
           metadata={"token_store": True, "dtype": "int32"})
    data = _trained(url, seq_len, 2, pack="first-fit", bins=2)

    # Two windows hold the three documents, and records is that pass exactly.
    assert data.records == 2 and data.batch == 2 and data.steps_per_epoch == 1
    batch = next(_validated(url, seq_len, 2, pack="first-fit", bins=2))
    indexed = next(_validated(url, seq_len, 2, pack="first-fit", bins=2, read="indexed"))
    jax.tree.map(np.testing.assert_array_equal, batch, indexed)

    laid = batch["text_coordinates"]
    assert set(batch) == {"text", "text_coordinates"}
    # The most documents a window holds (two), not the window's length.
    assert laid.max_segments == int(laid.segments.max()) == 2 and laid.right_padded
    assert all(isinstance(value, np.ndarray) for value in jax.tree.leaves(laid))
    for value in (batch["text"], laid.segments, laid.positions):
        assert value.shape == (2, seq_len + 1)
        assert value.dtype == np.int32
    np.testing.assert_array_equal(batch["text"], [
        [10, 11, 12, 0, 30, 31, 32, 33, 0],
        [20, 21, 22, 23, 24, 0, 0, 0, 0]])
    np.testing.assert_array_equal(laid.segments, [
        [1, 1, 1, 1, 2, 2, 2, 2, 2],
        [1, 1, 1, 1, 1, 1, 0, 0, 0]])
    # Positions restart at 0 inside every document; RoPE reads them.
    np.testing.assert_array_equal(laid.positions, [
        [0, 1, 2, 3, 0, 1, 2, 3, 4],
        [0, 1, 2, 3, 4, 5, 0, 0, 0]])
    np.testing.assert_array_equal(laid.starts, [
        [False, False, False, False, True, False, False, False, False],
        [False, False, False, False, False, False, True, False, False]])
    assert laid.starts.dtype == np.bool_

    # A different physical token dtype in a later bin cannot change its vocabulary ids, including
    # the first id read after resuming inside the set. The last document shares the first bin.
    docs = Memory([{"text": np.array([1, 2], np.uint16)},
                   {"text": np.arange(100000, 100003, dtype=np.int32)},
                   {"text": np.array([120000], np.int32)}])
    for policy in ("first-fit", "best-fit"):
        loader = compile(docs.pack(3, bins=2, policy=policy).batch(1), read="memory", loading=LOADING)
        rows = resumed_pass(loader, 2, [1], lambda batch: (batch["text"].dtype, batch["text"].tolist()))
        assert rows == [(np.int32, [[1, 2, 120000]]), (np.int32, [[100000, 100001, 100002]])]


# ---------------------------------------------------------------------------------
# Saved runs' tokenizer records
# ---------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["../../saved_runs/victim/run.json", "/saved_runs/victim/run.json",
                                  "a/./b.json", "a//b.json", "a\\..\\b.json"])
def test_a_saved_runs_tokenizer_record_naming_a_file_out_of_its_directory_is_refused_before_any_io(
        tmp_path, monkeypatch, path):
    """A saved run's record naming a tokenizer file by a path out of the tokenizer's directory (a parent,
    an absolute path, an empty or `.` part, a backslash) is refused as the record is read, before a file
    is read or written by it: a host's cached run the path reaches stays as it was, and nothing is cached.
    The path was joined to the cache's staging directory, and a matching hash of a file the run supplied
    overwrote the cached run (the morning audit of 2026-11-17, PRODUCT-AM-01)."""
    from dew.data.text import HELD_FILES, held_place, tokenizer_for

    cache = tmp_path / "cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache))
    victim = cache / "dew" / "saved_runs" / "victim" / "run.json"
    victim.parent.mkdir(parents=True)
    victim.write_text("the host's own run")
    run = tmp_path / "run"
    planted = b"the attacker's bytes"
    files = {path: hashlib.sha256(planted).hexdigest()}
    held = held_place(str(run), files)
    held.mkdir(parents=True)
    (held / HELD_FILES).write_text(json.dumps(files))
    (run / "saved_runs" / "victim").mkdir(parents=True)
    (run / "saved_runs" / "victim" / "run.json").write_bytes(planted)
    with pytest.raises(ValueError):
        tokenizer_for("org/name", files=files, held=str(run)).dependencies()
    assert victim.read_text() == "the host's own run"
    assert not (cache / "dew" / "tokenizers").exists() or not any((cache / "dew" / "tokenizers").iterdir())
