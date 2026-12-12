"""Data handed to `fit` as it is (`Handed`): a Grain dataset's elements or arrays whole, each a batch the
run steps on (`native`), and the loader a run reads it through (`native_loader`)."""

from __future__ import annotations

import json

from collections.abc import Iterator, Mapping

import grain.python as pygrain
import numpy as np

from dew._records import integer
from dew.batch import Batch
from dew.data.concurrent import absl_flags_parsed
from dew.data.dataset import Closeable, DataPartition, Ends, Forwarding, Loader, Reader, rows_of, take_batch
from dew.data.readers import Replayed

type Handed = pygrain.MapDataset | pygrain.IterDataset | Mapping[str, np.ndarray]
"""Data handed to `fit` as it is, which a run steps on as given (`native`): a Grain dataset's
elements, or arrays whole."""


class _Whole:
    """The same batch every step, the arrays a run was handed whole; its position the steps read. It
    never runs out (`Identified.ends`), and names what it reads as a stream Dew names no further does:
    by its type (`stream_identity`)."""

    ends: Ends = "never"

    def __init__(self, batch: Batch):
        self.batch, self.read = batch, 0

    def identity(self) -> str:
        return type(self).__name__

    def __iter__(self):
        return self

    def __next__(self) -> Batch:
        self.read += 1
        return self.batch

    def get_state(self) -> bytes:
        return str(self.read).encode()

    def set_state(self, state: bytes) -> None:
        self.read = int(state)


def _held(batch: Batch, partition: DataPartition, width: int) -> Batch:
    """Fill to the widest global batch seen, rounded up to a whole number of local row shards."""
    shards = partition.count * partition.row_multiple
    return partition.filled(batch, -(-width // shards) * partition.row_multiple)


class _Shared(Forwarding):
    """Read a native stream's share. A held pass remembers its widest batch, including across restore;
    training keeps the provider's position unchanged."""

    def __init__(self, batches: pygrain.DatasetIterator | _Whole | Replayed, partition: DataPartition, *,
                 held: bool, endless: bool = False):
        self._source, self.partition, self.held, self._endless = batches, partition, held, endless
        self._nominal = 0

    @property
    def ends(self) -> Ends:
        return "never" if self._endless else super().ends

    def __iter__(self):
        return self

    def __next__(self) -> Batch:
        batch = next(self._source)
        if not self.held:
            return batch if self.partition.count == 1 else take_batch(batch, self.partition.cut())
        rows = rows_of(batch)
        self._nominal = max(self._nominal, rows)
        return _held(batch, self.partition, self._nominal if rows else 0)

    def get_state(self):
        state = self._source.get_state()
        # Checkpoint positions are bytes or mappings. A tagged JSON sequence cannot be a Grain mapping.
        return json.dumps(["dew.validation", self._nominal, state]).encode() if self.held else state

    def set_state(self, state) -> None:
        width = 0
        if self.held and isinstance(state, bytes):
            state = json.loads(state)  # A legacy checkpoint encodes only the provider mapping.
        match state:
            case ["dew.validation", saved, provider] if self.held:
                width = integer(saved, "validation batch width")
                if width < 0:
                    raise ValueError(f"a saved validation batch width cannot be negative: {width}")
                state = provider
        self._source.set_state(state)
        self._nominal = width


def native(handed: Handed, *, training: bool) -> Reader:
    """A reader of the data handed to `fit` as it is, each element a batch the run steps on, never
    batched again: a Grain dataset's elements (batched by Grain, `MapDataset.batch`), a map dataset's
    read endlessly where it trains, or a mapping of arrays read whole, every step the same batch (a
    full-batch run; a run of minibatches states them, `Memory(arrays).batch(size)`)."""
    if isinstance(handed, Mapping):
        batch = {name: np.asarray(column) for name, column in handed.items()}
        if training:
            return lambda partition: _Shared(_Whole(batch), partition, held=False)
        width = rows_of(batch)
        return lambda partition: iter([_held(batch, partition, width)])
    # The caller's dataset may start Grain's worker processes of its own (`mp_prefetch`), which read Abseil's
    # flags as they start (row 15509).
    absl_flags_parsed()
    repeated = training and isinstance(handed, pygrain.MapDataset)
    stream: pygrain.IterDataset = (
        (handed.repeat() if training else handed).to_iter_dataset() if isinstance(handed, pygrain.MapDataset)
        else handed)
    return lambda partition: _Shared(iter(stream), partition, held=not training, endless=repeated)


def native_loader(handed: Handed) -> Loader:
    """The data handed to `fit` as it is (`native`) as the loader the run reads, its global batch
    its first element's rows. A Grain iterable is read once for that element: its run's first stream
    gives it again and reads on (`Replayed`), as the batch contract asks (training.md; row 6663)."""
    if isinstance(handed, pygrain.IterDataset):
        # Its workers of its own, where it starts any (`mp_prefetch`), read Abseil's flags (row 15509).
        absl_flags_parsed()
        probe = iter(handed)
        try:
            before = probe.get_state()
            first = next(probe)
            batch = rows_of(_present(first))
        except BaseException:
            if isinstance(probe, Closeable):
                probe.close()
            raise
        replayed = [Replayed(probe, first, before)]

        def train(partition: DataPartition) -> Iterator[Batch]:
            return _Shared(replayed.pop() if replayed else iter(handed), partition, held=False)

        return Loader(train=train, val=None, records=None, batch=batch)
    first = handed[0] if isinstance(handed, pygrain.MapDataset) else {
        name: np.asarray(column) for name, column in handed.items()}
    batch = rows_of(_present(first))
    records = len(handed) * batch if isinstance(handed, pygrain.MapDataset) else batch
    return Loader(train=native(handed, training=True), val=None, records=records, batch=batch)


def _present(first):
    """`first`, a dataset's first element, refused where it is missing."""
    if first is None:
        raise ValueError("a Grain dataset handed to fit gives its batches, and its first is missing (None)")
    return first
