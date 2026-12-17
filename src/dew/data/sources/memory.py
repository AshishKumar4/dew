"""Sources whose records are already resident in the caller's memory."""

from __future__ import annotations

import sys
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol, runtime_checkable

import numpy as np

from dew._records import spelled_now
from dew.batch import Batch
from dew.data.compilation import once
from dew.data.dataset import Records
from dew.data.pipeline import Dataset

from .base import Read, ShardManifest, Source, View, _indexed_manifest, source_record
from .codec import fingerprint


@once
def snapshot_frames(source: Source) -> Source:
    """Freeze caller-owned frames for a run that will reopen its original chains (phase changes).
    Other stores keep their original declaration and provisioning order."""
    from .concatenate import Concatenate

    if isinstance(source, Memory) and isinstance(source.values, DataFrame):
        return source._frame_snapshot()
    if isinstance(source, View) and source.rows in ("selected", "described"):
        child = snapshot_frames(source.source)
        return source if child is source.source else source._over_source(child)
    if isinstance(source, Concatenate):
        members = tuple(map(snapshot_frames, source.sources))
        if any(child is not old for child, old in zip(members, source.sources, strict=True)):
            return replace(source, sources=members)
    return source


class _Interchanged(Protocol):
    """A table as the dataframe interchange protocol hands it over."""

    def num_columns(self) -> int: ...


@runtime_checkable
class DataFrame(Protocol):
    """A table that hands itself over through the dataframe interchange protocol: a pandas or
    polars DataFrame, or an Arrow table."""

    def __dataframe__(self) -> _Interchanged: ...


class SparkFrame(Protocol):
    def toArrow(self) -> DataFrame: ...


@runtime_checkable
class _ArrowStream(Protocol):
    """A table that hands itself to Arrow as a stream of record batches: an Arrow or polars table."""

    def __arrow_c_stream__(self, requested_schema: None = None, /) -> Hashable: ...


def _table_records(table: DataFrame) -> list[Batch]:
    """A table's rows as records of its columns, through Arrow, which keeps lists, bytes, nested
    records and nulls as `Memory(records)` holds them: a pandas DataFrame by its own converter, its
    index none of them; a table that streams itself to Arrow as it does; any other through the
    interchange protocol."""
    import pyarrow as pa

    pandas = sys.modules.get("pandas")
    if pandas is not None and isinstance(table, pandas.DataFrame):
        arrow = pa.Table.from_pandas(table, preserve_index=False)
    elif isinstance(table, _ArrowStream):
        arrow = pa.table(table)
    else:
        from pyarrow.interchange import from_dataframe

        arrow = from_dataframe(table, allow_copy=True)
    rows = arrow.to_pylist()
    for row in rows[:1]:
        source_record(row)
    return rows


@dataclass(frozen=True)
class _Columns:
    values: Mapping[str, Sequence]

    def __post_init__(self) -> None:
        lengths = {name: len(column) for name, column in self.values.items()}
        if len(set(lengths.values())) > 1:
            raise ValueError(f"memory columns have different row counts: {lengths}")

    def __len__(self) -> int:
        return len(next(iter(self.values.values()))) if self.values else 0

    def __getitem__(self, index: int) -> Batch:
        return {name: values[index] for name, values in self.values.items()}


@dataclass(frozen=True)
class Memory(Dataset):
    """Records, column arrays, or a DataFrame or Arrow table (`DataFrame`), with immutable
    positional IDs. A table's rows become records of its columns, its index none of them."""

    values: Records | Sequence[Batch] | Mapping[str, Sequence] | DataFrame
    identity: str | None = None
    shard_rows: int = 1024

    def __post_init__(self) -> None:
        if self.shard_rows < 1:
            raise ValueError("memory shard_rows must be positive")

    @classmethod
    def from_spark(cls, frame: SparkFrame) -> Memory:
        """Gather a small pyspark 4.0+ frame through its Arrow handoff."""
        return cls(frame.toArrow())

    def label(self) -> str:
        return self.identity or "memory"

    def describe(self) -> str:
        return f"memory:{self.identity or self.fingerprint()['sha256']}"

    def fingerprint(self) -> Mapping[str, object]:
        """Hash the current contents once per compilation, not once per mutable source, and once per way a
        write spells the classes it holds (`dew._records.spelled_now`)."""
        return self._fingerprinted(spelled_now())

    @once
    def _fingerprinted(self, now: bool) -> Mapping[str, object]:
        rows = self.records("indexed")
        return {
            "store": "memory",
            "identity": self.identity,
            "rows": len(rows),
            "shard_rows": self.shard_rows,
            "sha256": fingerprint(rows[index] for index in range(len(rows))),
        }

    def supports(self, read: Read) -> bool:
        return True

    def records(self, read: Read) -> Records:
        return self._held()

    @once
    def _held(self) -> Records:
        """Its records: the rows given, the rows of columns or a table's rows, read once."""
        if isinstance(self.values, DataFrame):
            return _table_records(self.values)
        if isinstance(self.values, Mapping):
            return _Columns(self.values)
        return self.values

    def consumed(self, read: Read) -> Memory:
        # A dataframe hands over a row snapshot. Every shard of this compiled read must see that one,
        # even if the caller subsequently edits the frame and starts a second run.
        return self._frame_snapshot() if isinstance(self.values, DataFrame) else self

    @once
    def _frame_snapshot(self) -> Memory:
        return replace(self, values=self._held())

    def manifest(self) -> ShardManifest:
        return _indexed_manifest(self.consumed("streamed"), "memory", self.shard_rows)

    @once
    def metadata(self) -> Mapping[str, object]:
        from dew.data.steps.text import count_rules

        records = self.records("indexed")
        return {"rows": len(records), "count_rules": count_rules(records[i] for i in range(len(records)))}

    def lengths(self) -> np.ndarray | None:
        if isinstance(self.values, Mapping) and "length" in self.values:
            return np.asarray(self.values["length"], dtype=np.int64)
        return None
