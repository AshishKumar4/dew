"""A run's rows, held in banks a pipeline's stages split, stacked as another run's stages read them
(`laid_by_stage`): each row that a stage reads and already holds taken where it lies, and each it does not
sent to it from the stage that does, alone. A distillation's teacher shares its student's frozen layers so,
where the two models' stages hold different ones (`dew.objectives.distillation`): read a row at a time
(`sharding.leading_row`), each went to every stage at every forward of the teacher (row 21052)."""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import NamedSharding, PartitionSpec
from typing_extensions import TypeIs

from dew.mesh import STAGE_AXIS, mesh_axes, spec_partitions
from dew.nn.backbones.layer_names import StoredRow
from dew.nn.host_memory import fetched, fetched_at, on_host
from dew.nn.sharding import drop_leading, explicit_placement, typed_mesh

type _Taken = tuple[int, tuple[int, ...]] | None
"""A row as the stage that holds it finds it: its bank among the arrays read, and its index in that stage's
share of it, empty for an array that is the row; None where the stage hands none on."""


class _Handed(NamedTuple):
    """The rows each stage hands the stage `distance` after it, around the axis: its own, where that is 0."""

    distance: int
    senders: tuple[int, ...]
    rows: tuple[tuple[_Taken, ...], ...]
    """A row a stage, for each of as many as any hands on."""


class _Laid(NamedTuple):
    """How the stages come by the rows they read (`_laid`)."""

    handed: tuple[_Handed, ...]
    places: tuple[tuple[int, ...], ...]
    """Where each of a stage's rows lies among those handed to it, `handed` in order, by stage."""


@functools.cache
def _laid(held: tuple[tuple[int | None, int, tuple[int, ...]], ...], stages: int) -> _Laid:
    """How each of `stages` comes by its share of the rows `held`, in the order they are read: each the stage
    that holds it (None: every one), its bank and its index in that stage's share."""
    share = len(held) // stages
    handed: dict[int, list[list[_Taken]]] = {}
    found: list[tuple[int, int]] = []
    for number, (stage, bank, index) in enumerate(held):
        reader = number // share
        distance = 0 if stage is None else (reader - stage) % stages
        rows = handed.setdefault(distance, [[] for _ in range(stages)])[(reader - distance) % stages]
        found.append((distance, len(rows)))
        rows.append((bank, index))
    starts, count = {}, 0
    for distance in sorted(handed):
        starts[distance], count = count, count + max(map(len, handed[distance]))
    places = [starts[distance] + at for distance, at in found]
    return _Laid(
        tuple(_Handed(distance, tuple(at for at, rows in enumerate(handed[distance]) if rows),
                      tuple(itertools.zip_longest(*handed[distance]))) for distance in sorted(handed)),
        tuple(tuple(places[at * share:(at + 1) * share]) for at in range(stages)))


@dataclasses.dataclass(frozen=True)
class _Share:
    """One stage's share of the arrays its rows are read from, within a map over the stages."""

    arrays: tuple[jax.Array, ...]
    hosted: tuple[bool, ...]
    stage: jax.Array
    dtype: np.dtype
    """The rows' common one, as stacking them takes it."""
    placed: PartitionSpec | None
    """How the axes left to the map's outside place a row, None where no type says."""

    def row(self, taken: tuple[_Taken, ...]) -> jax.Array:
        """The row this stage hands on of `taken`, one a stage, in device memory: whatever a stage that hands
        none on has there, but a row in host memory, which its sender alone fetches."""
        sent = [row for row in taken if row is not None]
        numbers = sorted({number for number, _ in sent})
        if len(numbers) == 1:
            return self._read(numbers[0], taken)
        which = np.asarray([0 if row is None else numbers.index(row[0]) for row in taken], np.int32)
        return jax.lax.switch(jnp.asarray(which)[self.stage],
                              [functools.partial(self._read, number, taken) for number in numbers])

    def _read(self, number: int, taken: tuple[_Taken, ...]) -> jax.Array:
        array = self.arrays[number]
        indices = {at: row[1] for at, row in enumerate(taken) if row is not None and row[0] == number}
        some = next(iter(indices.values()))
        table = np.asarray([indices.get(at, some) for at in range(len(taken))], np.int32)
        index = tuple(jnp.asarray(table)[self.stage]) if some else ()
        if not self.hosted[number]:
            row = (array if not index else array[index] if self.placed is None else
                   array.at[index].get(out_sharding=self._on()))
            return self._lying(row.astype(self.dtype))

        def fetch() -> jax.Array:
            row = fetched_at(array, index, tuple(range(len(index)))) if index else fetched(array)
            return self._lying(row.astype(self.dtype))

        if len(indices) == len(taken):
            return fetch()
        shape = jax.eval_shape(fetch)
        return jax.lax.cond(jnp.asarray([at in indices for at in range(len(taken))])[self.stage], fetch,
                            lambda: jnp.zeros(shape.shape, shape.dtype, out_sharding=shape.sharding))

    def _on(self, *leading: None) -> NamedSharding:
        assert self.placed is not None
        return NamedSharding(jax.sharding.get_abstract_mesh(), PartitionSpec(
            *leading, *spec_partitions(self.placed)))

    def _lying(self, row: jax.Array) -> jax.Array:
        return row if self.placed is None else jax.sharding.reshard(row, self._on())

    def stacked(self, laid: _Laid) -> jax.Array:
        """This stage's rows in the order it reads them, each that another holds sent to it (`_Laid`)."""
        stages, parts = len(laid.places), []
        for handed in laid.handed:
            part = jnp.stack([self.row(taken) for taken in handed.rows])
            parts.append(part if not handed.distance else jax.lax.ppermute(part, STAGE_AXIS, [
                (sender, (sender + handed.distance) % stages) for sender in handed.senders]))
        rows = parts[0] if len(parts) == 1 else jnp.concatenate(parts)
        if all(places == tuple(range(rows.shape[0])) for places in laid.places):
            return rows
        places = jnp.asarray(laid.places)[self.stage]
        return rows[places] if self.placed is None else rows.at[places].get(out_sharding=self._on(None))


def laid_by_stage(rows: Sequence, shape: tuple[int, ...]) -> jax.Array | None:
    """`rows`, a run's in its order (arrays, or rows of banks: `StoredRow`), stacked over the leading `shape`,
    its first axis a pipeline's stages, each stage's rows on that stage alone. A row of a bank stacked by
    stage too that another stage holds than reads it is sent to that one, all that go the same distance around
    the stages in one `ppermute`. None where no bank is stacked so over the stage axis in context, whose rows
    the caller stacks where they lie."""
    stages = shape[0]
    stacked = [row.by_stage and _split_by_stage(row.bank) if _as_held(row) else False for row in rows]
    first = next((row.bank for row, by_stage in zip(rows, stacked, strict=True) if by_stage), None)
    if first is None or len(rows) != math.prod(shape) or first.shape[0] != stages:
        return None
    arrays: list[jax.Array] = []
    held: list[tuple[int | None, int, tuple[int, ...]]] = []
    for row, by_stage in zip(rows, stacked, strict=True):
        array, index = (row.bank, row.index) if _as_held(row) else (jnp.asarray(row), ())
        number = next((at for at, known in enumerate(arrays) if known is array), len(arrays))
        if number == len(arrays):
            arrays.append(array)
        # A stage's share of a bank its stages split is one place along its first axis.
        stage, place = (row.index[0], (0, *row.index[1:])) if by_stage else (None, index)
        held.append((stage, number, place))
    laid, hosted = _laid(tuple(held), stages), tuple(map(on_host, arrays))
    split = {number for stage, number, _ in held if stage is not None}
    dtype = np.dtype(jnp.result_type(*(row.dtype for row in rows)))
    with typed_mesh(first):
        mesh, placed = jax.sharding.get_abstract_mesh(), explicit_placement(jax.typeof(first))
        if mesh.shape.get(STAGE_AXIS, 1) != stages or STAGE_AXIS in mesh.manual_axes:
            return None
        spec = None if placed is None else drop_leading(placed, first.ndim - len(rows[0].shape)).spec

        def local(*shares: jax.Array) -> jax.Array:
            own = _Share(shares, hosted, jax.lax.axis_index(STAGE_AXIS), dtype, spec).stacked(laid)
            return own.reshape((1, *shape[1:], *own.shape[1:]))

        return jax.shard_map(
            local, mesh=mesh, axis_names={STAGE_AXIS}, check_vma=False,
            in_specs=tuple(PartitionSpec(STAGE_AXIS) if at in split else PartitionSpec()
                           for at in range(len(arrays))),
            out_specs=PartitionSpec(STAGE_AXIS))(*arrays)


def _as_held(row) -> TypeIs[StoredRow]:
    """Whether `row` is a row of a bank of arrays, whole as the bank holds it."""
    return (isinstance(row, StoredRow) and isinstance(row.bank, jax.Array)
            and row.shape == tuple(row.bank.shape[len(row.index):]))


def _split_by_stage(bank: jax.Array) -> bool:
    """Whether the stages hold `bank`, which its store stacks over them (`StoredRow.by_stage`), apart: as its
    type says over an Explicit stage axis, its own or the context's, where shapes alone may be placed
    nowhere; as its store places it over an Auto one, which no type says."""
    placed = explicit_placement(jax.typeof(bank))
    if placed is None:
        return STAGE_AXIS not in jax.sharding.get_abstract_mesh().explicit_axes
    return (STAGE_AXIS not in placed.mesh.explicit_axes
            or STAGE_AXIS in mesh_axes(spec_partitions(placed.spec, 1)[0]))
