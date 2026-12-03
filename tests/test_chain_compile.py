"""Execution overrides, independent held readers and independently cycling corpora."""

import dataclasses

import grain.python as grain
import numpy as np

from dew.data import Loading

READ = Loading(workers=0, threads=1, read_buffer=2, worker_buffer=1)


@dataclasses.dataclass(frozen=True)
class Tokens(grain.MapTransform):
    """Rows of `max_length` tokens (`TokenGeometry`), `length` of them real."""

    max_length: int = 16

    def map(self, row):
        return {**row, "tokens": np.full(self.max_length, row["id"], np.int32),
                "valid": np.arange(self.max_length) < row["length"]}


@dataclasses.dataclass(frozen=True)
class Counted:
    """An objective's evaluation batch step, as a diffusion objective's caption encoding is one: each
    batch's rows counted into a column, which only a step after the batch sees whole."""

    def __call__(self, batch):
        return {**batch, "rows": np.full(len(batch["id"]), len(batch["id"]), np.int32)}


def held_rows():
    return iter([{"id": np.int32(index)} for index in range(5)])


def held_tokens():
    return iter([{"text": np.array([1, 2, 3, 4, index % 4 + 1], np.int32)} for index in range(17)])


