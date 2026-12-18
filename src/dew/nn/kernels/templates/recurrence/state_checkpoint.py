"""The layout and stores of a chunk's forward or backward memory checkpoint."""
from __future__ import annotations

from typing import TYPE_CHECKING

from jax.experimental import pallas as pl

from dew.nn.kernels.templates.stores import StagedWriter

if TYPE_CHECKING:
    from dew.nn.kernels.templates.recurrence.mainloop import Call


def memory_tiles(call: Call) -> tuple[str, ...]:
    """A walk's memory's landing tiles' names, a part each (`Call.memories`), each holding its key slices'
    rows one after another: `(memory_0, ...)`, which its landing allocates (`memory_landing`), its stores take
    (`memory_stored`) and its pending stores count (`memory_stores`)."""
    return tuple(f'memory_{p}' for p in range(call.memories.parts))


def memory_landing(call: Call, bv: int) -> dict:
    """A walk's memory's landing tiles, `[width, bv]` each, its key block's rows (`memory_tiles`)."""
    return {name: call.memories.landing(call.width, bv) for name in memory_tiles(call)}


def memory_stores(call: Call) -> int:
    """The stores a walk's step makes of its memory (`memory_stored`, `walk_stores`): a landing tile each
    (`memory_tiles`)."""
    return len(memory_tiles(call))


def memory_stored(call: Call, ref, state, row, column, bv: int, lands: dict, pending: int) -> None:
    """A walk's memory, its key slices `state` (`[block, bv]` each, its key block's, whose rows of the
    memories follow one another from `row`, `states._memory_row`), stored as the memories' parts
    (`Call.memories`) at `row` and `column` of `ref`: each part's slices written into their rows of its own
    landing tile (`memory_landing`) and copied out at once after its own wait for at most `pending` stores
    in flight (`walk_stores`), left in flight,
    where the walk's stores overlap the next step's work (the states walk waiting each out stalled on them on
    an H100). A store a key slice, each its own wait, fence and copy, a B300's states walk synced its warps
    twelve times a chunk for its three stores, of twenty."""
    memories, block, family = call.memories, call.block, call.family
    pieces = [memories.pieces(value) for value in state]
    views = memories.views(ref, row, block * len(state), column, bv)
    for p, (view, name) in enumerate(zip(views, memory_tiles(call), strict=True)):
        def write(smem, p=p):
            # Each slice its own rows of the tile: no barrier between them, the store's own ordering them all.
            for i, sliced in enumerate(pieces):
                family.stage_output(sliced[p], smem.at[pl.ds(i * block, block)], ordered=True)

        family.stored([StagedWriter(write, ordered=True)], [view], smem=lands[name], wait=False,
                      pending=pending)
