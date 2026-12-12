"""Overlapping causal windows, with the boundary target retained.

Grain's concat-and-split packer has disjoint windows. Causal LM windows
share their boundary token so every target is predicted exactly once.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence
from typing import ClassVar, Protocol

import grain.python as grain
import numpy as np

from dew._records import boolean, finite, integer, json_value, listed, record, text
from dew.batch import Batch
from dew.data.pipeline import ACCOUNTS, CONSUMED, DOCUMENT, Documents, Windows
from dew.data.sources.base import Read, Rows, ShardManifest, Stated, View, _indexed_manifest
from dew.data.sources.tokens import TokenFiles
from dew.data.steps.generic import aligned


class TokenSpan(Protocol):
    def __len__(self) -> int: ...
    def __getitem__(self, span: slice) -> np.ndarray: ...


@dataclasses.dataclass(frozen=True)
class IndexedWindows:
    """Complete causal windows of aligned fields backed by contiguous token spans."""

    tokens: Mapping[str, TokenSpan | np.ndarray]
    length: int
    stride: int
    dtype: str | None = None

    @classmethod
    def from_records(cls, rows: Sequence[Batch], windows: Windows) -> IndexedWindows:
        held = [aligned(row, windows.fields) for row in rows]
        tokens = {
            name: np.concatenate([row[name] for row in held]) if held else np.zeros(0, np.int32)
            for name in windows.fields
        }
        return cls(tokens, windows.seq_len, windows.stride or windows.seq_len)

    @property
    def size(self) -> int:
        return len(next(iter(self.tokens.values())))

    def __len__(self) -> int:
        return max(0, (self.size - self.length - 1) // self.stride + 1)

    def __getitem__(self, index: int) -> Batch:
        if not 0 <= index < len(self):
            raise IndexError(index)
        start = index * self.stride
        return {name: np.asarray(tokens[start : start + self.length + 1], dtype=self.dtype)
                for name, tokens in self.tokens.items()}


@dataclasses.dataclass(frozen=True)
class WindowSource(View[TokenFiles]):
    """Causal windows of `length` tokens, `stride` apart, over a token store's tokens."""

    rows: ClassVar[Rows] = "derived"
    source: TokenFiles
    tokens: TokenSpan
    length: int
    stride: int

    def describe(self) -> str:
        return f"{self.source.describe()} causal windows={self.length},stride={self.stride}"

    @property
    def max_length(self) -> int:
        """The inputs each window holds, which a token budget divides into rows
        (`dew.data.pipeline.TokenGeometry`)."""
        return self.length

    def fingerprint(self) -> Mapping[str, object]:
        return {**self.source.fingerprint(), "window": self.length, "stride": self.stride}

    def can_provision(self, read: Read) -> bool:
        return self.source.can_provision(read)

    def provision(self) -> WindowSource:
        """Provision the token store, whose length index these windows need
        to read it by span."""
        self.source.provision()
        return self

    def records(self, read: Read) -> IndexedWindows:
        """The windows by index, whatever the read: a memory read holds them as the indexed spans do, with no
        decode of the store's documents beside them (row 9055: it decoded every document and dropped them)."""
        del read
        return IndexedWindows({"text": self.tokens}, self.length, self.stride, "int32")

    def _own(self) -> Mapping[str, Callable[[], Stated]]:
        return {"rows": lambda: len(self.records("indexed")),
                "valid_targets": lambda: len(self.records("indexed")) * self.length,
                "zero_target_windows": lambda: 0}

    def lengths(self) -> np.ndarray | None:
        return None

    def manifest(self) -> ShardManifest:
        return _indexed_manifest(self, self.describe(), 1024)


_READ_AS = {"b": boolean, "i": integer, "u": integer, "f": finite}
"""How a saved carry's tokens read, by their dtype's kind: an aligned field holds a stream's per-token
values of any of these, a mask, ids, a weight (`Windows.fields`)."""


def _carried(saved: Mapping[str, object], name: str) -> np.ndarray:
    """A field's carry as `_WindowIterator.get_state` saved it, its tokens read as its dtype holds them
    (A22: a floating weight's carry was read as integers and refused)."""
    dtype = np.dtype(text(saved["dtype"], name))
    read = _READ_AS.get(dtype.kind)
    if read is None:
        raise ValueError(f"saved causal window carry {name!r} holds {dtype}, which no aligned field holds")
    return np.asarray(listed(saved["tokens"], name, read=read, what=f"a list of {dtype}"), dtype=dtype)


class _WindowIterator(grain.DatasetIterator[Batch]):
    def __init__(self, parent: grain.DatasetIterator[Batch], windows: Windows, documents: Documents | None):
        super().__init__(parent)
        self._read, self._windows, self._documents = parent, windows, documents
        self._held: Batch = {name: np.zeros(0, np.int32) for name in windows.fields}
        self._skip = 0
        # The leading held tokens whose counts of examples a window already took (`ACCOUNTS`).
        self._credited = 0

    def __next__(self) -> Batch:
        stride = self._windows.stride or self._windows.seq_len
        # Windows that overlap credit each token to the last of them that holds it, so a counted read
        # reads on until it knows whether another window follows this one.
        overlapping = CONSUMED in self._held and stride < self._windows.seq_len + 1
        ahead = 2 if overlapping else 1
        while True:
            windows = IndexedWindows(
                {name: value[self._skip :] for name, value in self._held.items()},
                self._windows.seq_len,
                stride,
            )
            if len(windows) >= ahead:
                break
            try:
                row = aligned(next(self._read), self._windows.fields)
            except StopIteration:
                if not len(windows):
                    raise
                break
            # A field's carry takes its rows' dtype: the empty one it starts from is no row's.
            self._held = {
                name: np.concatenate([self._held[name], row[name]]) if len(self._held[name])
                else np.asarray(row[name])
                for name in self._windows.fields
            }
        emitted = windows[0]
        # The window holds its view's first `length + 1` tokens, its inputs and their targets.
        end, kept = self._skip + windows.length + 1, self._skip + windows.stride
        if CONSUMED in self._held:
            # Each token's counts go to the last window that holds it, where windows overlap (a stride
            # short of a window), so its example counts once every window holding a piece of it is read;
            # else to the window that holds it, the tokens a stride skips going to the window after them.
            # A token past every window the stream makes is consumed by none.
            # Nothing before the tokens already credited is credited again, a position saved where each
            # token went to the first window holding it among them.
            upto = max(self._credited, kept if overlapping and len(windows) > 1 else end)
            emitted = {**emitted, **{name: int(np.sum(self._held[name][self._credited : upto]))
                                     for name in ACCOUNTS if name in self._held}}
            if DOCUMENT in self._held:
                # A mixture's documents (`DOCUMENT`): those the window holds, and those whose last tokens
                # it is credited, as it is their counts, which end in it.
                ids = self._held[DOCUMENT]
                credited = ids[self._credited : upto]
                emitted[DOCUMENT] = np.concatenate([np.abs(emitted[DOCUMENT]), credited[credited < 0]])
            self._credited = max(0, upto - kept)
        self._held = {name: value[kept:] for name, value in self._held.items()}
        self._skip = max(0, windows.stride - windows.size)
        return emitted

    def get_state(self) -> Mapping[str, object]:
        # A mixture's documents its held tokens are of, which no read before it holds again.
        documents = {} if self._documents is None else {"documents": self._documents.saved(
            np.abs(self._held.get(DOCUMENT, np.zeros(0, np.int64))).tolist())}
        return {
            "parent": self._read.get_state(),
            "skip": self._skip,
            "credited": self._credited,
            "held": {
                name: {"dtype": value.dtype.str, "tokens": value.tolist()}
                for name, value in self._held.items()
            },
            **documents,
        }

    def set_state(self, state: Mapping[str, object]) -> None:
        self._read.set_state(record(state["parent"], "window parent"))
        held = record(state["held"], "window carry")
        self._held = {name: _carried(record(tokens, name), name) for name, tokens in held.items()}
        if self._documents is not None:
            self._documents.restore(json_value(state["documents"], "held documents"))
        skip = state["skip"]
        if not isinstance(skip, int) or skip < 0:
            raise ValueError("saved causal window skip is invalid")
        self._skip = skip
        self._credited = integer(state["credited"], "saved causal window credit")

    def close(self) -> None:
        self._read.close()


class CausalWindows(grain.IterDataset[Batch]):
    """Windows over a stream of documents; a mixture's (`documents`) say, by id, which documents each holds
    and which end in it (`DOCUMENT`)."""

    def __init__(self, parent: grain.IterDataset[Batch], windows: Windows,
                 documents: Documents | None = None):
        super().__init__(parent)
        self._records, self._windows, self._documents = parent, windows, documents

    def __iter__(self) -> grain.DatasetIterator[Batch]:
        return _WindowIterator(iter(self._records), self._windows, self._documents)
