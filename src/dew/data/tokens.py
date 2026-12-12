"""Document chunk tables, packed windows, a row's shares of its room and the common helpers of token rows;
the window placements packs plan by are `dew.data.placement`'s."""

from __future__ import annotations

from collections.abc import Hashable, Mapping, Sequence
from typing import overload

import grain.python as pygrain
import numpy as np

from dew.batch import Batch


def share_tokens(lengths: Sequence[int], room: int, *, caps: Sequence[int | None] | None = None,
                 whole: Sequence[bool] | None = None) -> list[int]:
    """How many of its own tokens each segment of a row keeps of the row's `room`: the one allocation
    segments that share a row read, as a decision row's copies of its state do.

    A segment kept whole (`whole`) takes all of its `lengths`, past the room too, which the row's own
    check then judges. The others share what that leaves, never below zero, each wanting its length
    up to its cap (`caps`, None for none). Where their wants exceed it, the share is max-min within one
    token: in a stable ascending order of want, each takes the least of its want and an equal split of
    what is left, floored, so a floor's remainder goes to the later segments in that order ([10, 10]
    into 7 keeps [3, 4], [100, 10, 10] into 4 keeps [2, 1, 1]). No share is below zero, the cut ones
    sum to at most what they share, and none of it is left while a segment wants more."""
    count = len(lengths)
    caps = [None] * count if caps is None else list(caps)
    whole = [False] * count if whole is None else list(whole)
    if len(caps) != count or len(whole) != count:
        raise ValueError(f"a cap and a whole flag for each of {count} segments, got {len(caps)} and "
                         f"{len(whole)}")
    cut = [at for at in range(count) if not whole[at]]
    wants = {at: lengths[at] if (cap := caps[at]) is None else min(cap, lengths[at]) for at in cut}
    left = max(0, room - sum(length for length, kept in zip(lengths, whole, strict=True) if kept))
    if sum(wants.values()) <= left:
        return [lengths[at] if whole[at] else wants[at] for at in range(count)]
    shares = [lengths[at] if whole[at] else 0 for at in range(count)]
    remaining = len(cut)
    for at in sorted(cut, key=lambda at: wants[at]):
        shares[at] = min(wants[at], left // remaining)
        left -= shares[at]
        remaining -= 1
    return shares


def chunk_table(lengths, chunk_len: int, overlap: int) -> tuple[np.ndarray, np.ndarray]:
    """The document each chunk is cut from and where in it the chunk starts, both int64 and one
    entry per chunk, for documents of `lengths` cut into pieces of at most `chunk_len` tokens, each
    starting `chunk_len - overlap` after the last (`dew.data.text.Chunks`).

    A window holds nothing longer than itself, so a document that outgrows it is cut first, and
    each chunk becomes its own segment of the window, which keeps attention inside the chunk and
    RoPE running from the chunk's own 0. A document of `chunk_len` tokens or fewer is one chunk; a
    document of no tokens is no chunks."""
    lengths = np.asarray(lengths, np.int64)
    stride = chunk_len - overlap
    counts = np.where(lengths > 0, -(-np.maximum(lengths - overlap, 1) // stride), 0)
    documents = np.repeat(np.arange(len(counts), dtype=np.int64), counts)
    first = np.repeat(np.cumsum(counts) - counts, counts)
    return documents, (np.arange(len(documents), dtype=np.int64) - first) * stride


def chunk_lengths(lengths, chunk_len: int, overlap: int) -> np.ndarray:
    """The token count of each chunk `chunk_table` cuts documents of `lengths` into."""
    documents, starts = chunk_table(lengths, chunk_len, overlap)
    return np.minimum(chunk_len, np.asarray(lengths, np.int64)[documents] - starts)


def _dtype(value) -> np.dtype:
    """The dtype grain's packer lays a field in: its array's, or int64 for a Python int."""
    return np.dtype(np.int64) if isinstance(value, int) else np.asarray(value).dtype


def entries(value) -> int:
    """How many entries of a window a document's field takes: its length, or one for a scalar, as
    grain's packer counts it (`PackedBatch._get_element_lengths_flat`)."""
    return 1 if np.ndim(value) == 0 else len(value)


def column_dtype(values: Sequence) -> np.dtype:
    """A dtype for a nonempty column, keeping integers integral. Only a signed/uint64 mix can
    lack a common integer dtype; its actual endpoints decide which 64-bit type holds it. Empty
    fields contribute no values to promote unless the entire column is empty."""
    arrays = (value if hasattr(value, "dtype") else np.asarray(value) for value in values)
    types = {a.dtype for a in arrays if a.size} or {np.asarray(value).dtype for value in values}
    if len(types) == 1:
        return types.pop()
    dtype = np.result_type(*types)
    if dtype.kind != "f" or any(kind.kind not in "biu" for kind in types):
        return dtype
    held = [np.asarray(value) for value in values]
    if all(a.dtype.kind != "u" or a.dtype.itemsize < 8 or int(a.max(initial=0)) <= 2**63 - 1 for a in held):
        return np.dtype(np.int64)
    if all(a.dtype.kind != "i" or int(a.min(initial=0)) >= 0 for a in held):
        return np.dtype(np.uint64)
    raise OverflowError("a field holds both negative integers and unsigned integers above int64's range")


def concatenate_columns(values: Sequence) -> np.ndarray:
    return np.concatenate(values, dtype=column_dtype(values), casting="unsafe")


class PackedWindows:
    """`bins` windows documents are laid into end to end, as grain's packer lays them
    (`grain/_src/python/dataset/transformations/packing_packed_batch.py`, `PackedBatch`): each
    field in a zero-padded window of its own length (`lengths`), allocated at the dtype and trailing
    shape `template`, the first document of the set, holds (a token's row of an aligned auxiliary
    field), and each document copied in as it is added, so nothing it reads from is held.

    `<field>_segment_ids` says which document of the window each entry came from, counted from 1,
    and 0 for the padding at the end, and `<field>_positions` the entry's place inside its
    document, for each of the `paired` fields: the first token field, whose pair describes every
    token field, as documents are cut the same way in each, and each field along an axis of its
    own, as grain writes one for each field it does not take for a meta feature. A block-diagonal
    mask and per-document RoPE read the token pair."""

    def __init__(self, template: Batch, lengths: Mapping[str, int], paired: Sequence[str], bins: int):
        # Each bin starts as a view into the common allocation; a widened bin replaces only its view.
        self.values = {key: list(np.zeros((bins, lengths[key], *np.shape(template[key])[1:]),
                                          _dtype(template[key]))) for key in lengths}
        self.segment_ids = {key: np.zeros((bins, lengths[key]), np.int32) for key in paired}
        self.positions = {key: np.zeros((bins, lengths[key]), np.int32) for key in paired}
        self.filled = {key: [0] * bins for key in lengths}
        self.held = [0] * bins

    def add(self, window: int, document: Batch) -> None:
        """`document` laid after what window `window` holds."""
        self.held[window] += 1
        for key, values in self.values.items():
            value = document[key]
            count = entries(value)
            if not count:
                continue  # The document took its segment number; this field has nothing to write.
            dtype = _dtype(value)
            row = values[window]
            start = self.filled[key][window]
            if dtype != row.dtype or (not start and np.shape(value)[1:] != row.shape[1:]):
                # A bin starts with its own document's representation. If a later document needs a
                # wider field, widen only this bin, never truncate an id to the first bin's dtype.
                dtype = column_dtype((row[:start], value)) if start else dtype
                if dtype != row.dtype or not start:
                    shaped = np.zeros((len(row), *np.shape(value)[1:]), dtype)
                    if start:
                        shaped[:start] = row[:start]
                    values[window] = row = shaped
            end = self.filled[key][window] = start + count
            row[start:end] = value
            if key in self.segment_ids:
                self.segment_ids[key][window, start:end] = self.held[window]
                self.positions[key][window, start:end] = np.arange(end - start, dtype=np.int32)

    def windows(self) -> list[Batch]:
        """Every window that holds a document, in order: the first ones, since an empty window takes
        any document a window has room for."""
        return [{**{key: values[window] for key, values in self.values.items()},
                 **{f"{key}_{part}": laid[key][window] for key in self.segment_ids
                    for part, laid in (("segment_ids", self.segment_ids), ("positions", self.positions))}}
                for window in range(sum(held > 0 for held in self.held))]


def packed_window(chunks: Sequence[Batch], window: int) -> Batch:
    """`chunks`, each holding the same per-token fields, laid end to end in a
    zero-padded window of `window` tokens as grain's packer lays them
    (`PackedWindows`), with one pair of segment ids and positions named after
    the first field.

    It is grain's assembly, not grain's own packer, whose public form lays a twelve-chunk window in
    3.6 ms on armada's CPUs where this takes 35 us, and an indexed read assembles a window a read
    (rows 1873, 1064).
    """
    laid = PackedWindows(chunks[0], dict.fromkeys(chunks[0], window), (next(iter(chunks[0])),), 1)
    for chunk in chunks:
        laid.add(0, chunk)
    (packed,) = laid.windows()
    return packed


class _WrappingDataset(pygrain.MapDataset[Batch]):
    """A dataset read by index, whose index wraps into its own length.

    grain's slice is the sharding and windowing API (`ds[shard::count]`), and
    an index past the end wraps, so `repeat` is a length change. Both are
    answered here and a subclass reads one record through `record`.
    """

    def record(self, index: int) -> Batch:
        """The record at `index`, which is inside this dataset's length."""
        raise NotImplementedError

    @overload
    def __getitem__(self, index: slice) -> pygrain.MapDataset[Batch]: ...

    @overload
    def __getitem__(self, index: int) -> Batch: ...

    def __getitem__(self, index: int | slice) -> Batch | pygrain.MapDataset[Batch]:
        if isinstance(index, slice):
            return self.slice(index)
        return self.record(index % len(self))


def common_prefix(first: Sequence[Hashable], second: Sequence[Hashable]) -> int:
    """How many leading entries `first` and `second` share."""
    count = 0
    for mine, theirs in zip(first, second, strict=False):
        if mine != theirs:
            break
        count += 1
    return count
