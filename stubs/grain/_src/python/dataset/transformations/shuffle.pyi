"""Grain's shuffle of a whole dataset, whose place of an index `dew.data.shards._Shuffled` answers once a
process."""

from grain.python import MapDataset

class ShuffleMapDataset[T](MapDataset[T]):
    _parent: MapDataset[T]
    _seed: int
    def __init__(self, parent: MapDataset[T], *, seed: int | None = ...) -> None: ...
    def _shuffled_index(self, index: int) -> int: ...
