"""The layout and stores of a chunk's forward or backward memory checkpoint, and a walk step's one store
group."""
from __future__ import annotations

import functools
from typing import TYPE_CHECKING, NamedTuple

from jax.experimental import pallas as pl

from dew.nn.kernels.templates.stores import StagedWriter

if TYPE_CHECKING:
    from dew.nn.kernels.templates import mosaic
    from dew.nn.kernels.templates.recurrence.mainloop import Call


class Staged(NamedTuple):
    """A part of a walk step's store group (`step_stored`): its `parts` (register arrays or
    `StagedWriter`s), the `views` each is copied to and the landing `tiles` each is written into, a part's
    own."""

    parts: list
    views: list
    tiles: list


def memory_tiles(call: Call) -> tuple[str, ...]:
    """A walk's memory's landing tiles' names, a part each (`Call.memories`), each holding its key slices'
    rows one after another: `(memory_0, ...)`, which its landing allocates (`memory_landing`) and its stores
    take (`memory_parts`)."""
    return call.memories.tiles("memory")


def memory_landing(call: Call, bv: int) -> dict:
    """A walk's memory's landing tiles, `[width, bv]` each, its key block's rows (`memory_tiles`)."""
    return call.memories.landings("memory", call.width, bv)


def memory_parts(call: Call, ref, state, row, column, bv: int, lands: dict) -> Staged:
    """A walk's memory, its key slices `state` (`[block, bv]` each, its key block's, whose rows of the
    memories follow one another from `row`, `states._memory_row`), as the memories' parts (`Call.memories`)
    at `row` and `column` of `ref`: each part's slices written into their rows of its own landing tile
    (`memory_landing`), with no barrier between them, the store group's own ordering them all
    (`step_stored`). The parts are formed as the first is written, past the store's wait, so no register
    holds them before it (the reverse walk's store follows its values' gradient's products)."""
    memories, block, family = call.memories, call.block, call.family

    @functools.cache
    def pieces() -> list:
        return [memories.pieces(value) for value in state]

    def write(smem, p):
        for i, sliced in enumerate(pieces()):
            family.stage_output(sliced[p], smem.at[pl.ds(i * block, block)], ordered=True)

    return Staged([StagedWriter(functools.partial(write, p=p), ordered=True) for p in range(memories.parts)],
                  list(memories.views(ref, row, block * len(state), column, bv)),
                  [lands[name] for name in memory_tiles(call)])


def step_stored(family: mosaic.Family, *groups: Staged) -> None:
    """A walk step's stores, every part of `groups` (the memory a chunk enters or leaves, `memory_parts`; the
    values it corrects, `mainloop.Operand.staged`) through a landing tile of its own: one wait for the step
    before's copies to read their tiles (none left in flight, the tiles the same), one barrier, every
    part's writes, one fence and barrier past them and the copies issued together, one store group left in
    flight as the next step's work overlaps it (`Family.stored` through a tuple of tiles); `sequence_walk`
    waits it out after the last step. A store a part, each its own wait, barrier, fence and copy, a B300's
    states walk synced its warps four times a chunk for its memory and corrected values, the reverse walk
    as often for its memory's and the values' gradients."""
    family.stored([part for group in groups for part in group.parts],
                  [view for group in groups for view in group.views],
                  smem=tuple(tile for group in groups for tile in group.tiles), wait=False, pending=0)
