"""Text data for language models: tokenizers, token stores, and the presets that lay their tokens out
in windows (`presets.token_windows`) or pack their documents (`presets.lm`).

ByteTokenizer and the token sources are pure numpy; the HF tokenizer tests only
run when a cached copy of the hub is reachable, matching the repo's policy
that no test needs the network.
"""

import hashlib
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import jax
import numpy as np
import pytest
from resumed_support import resumed_pass
from token_support import write_token_corpus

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


def _documents_corpus(directory, documents, eos_id=0):
    """A corpus whose training and validation stores both hold `documents`, each closed by
    `eos_id`, and its token stream."""
    stream = np.concatenate([np.asarray([*document, eos_id], np.int64) for document in documents])
    return write_token_corpus(directory, stream, stream, eos_id=eos_id), stream


# ---------------------------------------------------------------------------------
# The windows of a token stream
# ---------------------------------------------------------------------------------

DECODED: list[str] = []
"""The reads a `DecodeCounted` store was asked for its records by."""


class DecodeCounted(TokenFiles):
    """A token store that notes each read its records are asked for (`DECODED`)."""

    def records(self, read):
        DECODED.append(read)
        return super().records(read)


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


def test_an_input_inside_the_export_directory_is_read_and_left_alone(tmp_path):
    destination = tmp_path / "out"
    destination.mkdir()
    inside = destination / "all.bin"
    text = "a corpus whose file name happens to be all.bin\n" * 30
    inside.write_text(text, encoding="utf-8")
    result = _export_cli(inside, destination)
    assert result.returncode == 0, result.stderr[-2000:]
    assert inside.read_text(encoding="utf-8") == text
    np.testing.assert_array_equal(TokenFiles(str(destination)).tokens[:], _exported(text))


# ---------------------------------------------------------------------------------
# Packed documents
# ---------------------------------------------------------------------------------

def test_packed_rows_fill_windows_with_whole_documents(tmp_path):
    seq_len = 8  # windows of 9 ids
    # 4, 6 and 5 ids once each eos is counted: first fit puts 4 + 5 in one
    # window and 6 in the next.
    corpus, _ = _documents_corpus(tmp_path, [[10, 11, 12], [20, 21, 22, 23, 24], [30, 31, 32, 33]])
    data = _trained(corpus.train, seq_len, 2, pack="first-fit", bins=2)

    # Two windows hold the three documents, and records is that pass exactly.
    assert data.records == 2 and data.batch == 2 and data.steps_per_epoch == 1
    batch = next(_validated(corpus.val, seq_len, 2, pack="first-fit", bins=2))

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


@pytest.mark.parametrize("width, rows", [(4, 1), (2, 2)], ids=["one-window", "stacked-windows"])
def test_mixed_integer_tokens_keep_their_table_bounds_when_packed(width, rows):
    from dew.inputs import Field, OutsideTable
    from dew.nn.blocks import TokenTable

    field = Field("text", (width,), table=TokenTable(256, frozenset({-1}), media=False))

    def packed(documents, policy, read):
        source = Memory([{"text": doc} for doc in documents])
        chain = source.pack(width, bins=rows, policy=policy).repeat(1).batch(rows)
        return resumed_pass(compile(chain, read=read, loading=LOADING), 1, (), lambda b: b)[0]

    for policy, read in (("first-fit", "memory"), ("best-fit", "streamed")):
        for unsigned, signed, outside in (([1, 2], [3, 256], 256), ([1, 2], [-1, 256], 256),
                                          ([1, 2**63 + 7], [3, 4], 2**63 + 7)):
            batch = packed((np.array(unsigned, np.uint64), np.array(signed, np.int32)), policy, read)["text"]
            with pytest.raises(OutsideTable) as refused:
                field.bounded(batch)
            assert refused.value.token == outside
            assert batch.ravel().tolist() == unsigned + signed
        with pytest.raises(OverflowError):
            packed((np.array([1, 2**63 + 7], np.uint64), np.array([-1, 4], np.int32)), policy, read)

        # Empty documents still take segment numbers, but their empty float arrays carry no token dtype.
        documents = [[], [1, 256], []] if rows == 1 else [[], [1, 256], [], [7, 8], []]
        batch = packed(documents, policy, read)
        with pytest.raises(OutsideTable) as refused:
            field.bounded(batch["text"])
        assert refused.value.token == 256
        assert batch["text"].tolist() == ([[1, 256, 0, 0]] if rows == 1 else [[1, 256], [7, 8]])
        coordinates = batch["text_coordinates"]
        assert coordinates.segments.tolist() == ([[2, 2, 0, 0]] if rows == 1 else [[2, 2], [1, 1]])
        assert coordinates.positions.tolist() == ([[0, 1, 0, 0]] if rows == 1 else [[0, 1], [0, 1]])
        if rows == 2:
            # Causal windows concatenate documents before stacking rows; an empty document also
            # has no values to widen an unfinished stream carry or a held token column.
            source = Memory([{"text": doc} for doc in ([], [1], [], [2, 3, 256], [])])
            loader = compile(source.windows(1, stride=2).repeat(1).batch(rows), read=read, loading=LOADING)
            tokens, = resumed_pass(loader, 1, (), lambda b: b["text"])
            with pytest.raises(OutsideTable) as refused:
                field.bounded(tokens)
            assert refused.value.token == 256 and tokens.tolist() == [[1, 2], [3, 256]]


# ---------------------------------------------------------------------------------
# Stream termination on the token paths
# ---------------------------------------------------------------------------------

# A validation pass that never ends scores the same windows again and again;
# the tests carrying this reason are the contract a validation stream meets.
# ---------------------------------------------------------------------------------
# Packed windows under adversity: the mask the backbone builds, the loss it counts
# ---------------------------------------------------------------------------------

# Documents are closed by this id and padding is 0, so a row's documents can be
# read back off the ids alone, without asking the segment ids the test is there
# to check.
PACK_EOS = 1


# ---------------------------------------------------------------------------------
# Worker counts and restarts on the token paths
# ---------------------------------------------------------------------------------

# ---------------------------------------------------------------------------------
# One corpus, three stores
# ---------------------------------------------------------------------------------

CORPUS = np.concatenate([np.asarray([*document, PACK_EOS], np.int64) for document in
                         ([10, 11, 12], [20, 21], [30, 31, 32, 33, 34], [40], [50, 51])])


def _pieces(tokens, sizes):
    """`tokens` cut into consecutive pieces of `sizes`, the last taking the rest."""
    edges = np.cumsum([0, *sizes])
    return [*(tokens[start:stop] for start, stop in itertools.pairwise(edges)), tokens[edges[-1]:]]


@pytest.fixture
def stores(tmp_path):
    """The same corpus in three committed token stores: its records its documents, cut into
    pieces of other lengths, or those pieces under a field of their own.

    The pieces are deliberately unequal, so a window that crosses a record
    boundary has to be joined out of two of them; identical windows then say
    the stream view is the stream, not the chunking.
    """
    from dew.data.sinks import export

    def exported(name, sizes, field):
        rows = [{field: piece.astype(np.int32)} for piece in _pieces(CORPUS, sizes)]
        stated = {"token_store": True, "tokenizer": "byte", "vocab_size": 256, "dtype": "int32",
                  "eos_id": PACK_EOS}
        export(Memory(rows), str(tmp_path / name), format="array_record", length_field=field, metadata=stated)
        return TokenFiles(str(tmp_path / name), field=field)

    documents = write_token_corpus(tmp_path / "documents", CORPUS, eos_id=PACK_EOS)
    return {"documents": TokenFiles(documents.train),
            "records": exported("records", [4, 3], "text"),
            "packed_records": exported("packed_records", [2, 9], "ids")}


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


