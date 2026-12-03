"""The layout and stores of a chunk's forward or backward memory checkpoint."""
from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from dew.nn.kernels.templates.recurrence.mainloop import Call


def memory_tiles(call: Call) -> tuple[tuple[str, ...], ...]:
    """A walk's memory's landing tiles' names in the order its step stores them, each key slice's a part
    each (`Call.memories`): `((memory0_0, ...), (memory1_0, ...), ...)`, which its landing allocates
    (`memory_landing`), its stores take (`memory_stored`) and its pending stores count (`memory_stores`)."""
    return tuple(tuple(f'memory{i}_{p}' for p in range(call.memories.parts))
                 for i in range(call.width // call.block))


def memory_landing(call: Call, bv: int) -> dict:
    """A walk's memory's landing tiles, `[block, bv]` each (`memory_tiles`)."""
    return {name: call.memories.landing(call.block, bv) for names in memory_tiles(call) for name in names}


def memory_stores(call: Call) -> int:
    """The stores a walk's step makes of its memory (`memory_stored`, `walk_stores`): a landing tile each
    (`memory_tiles`)."""
    return sum(len(names) for names in memory_tiles(call))


def memory_stored(call: Call, ref, value, i: int, row, column, bv: int, lands: dict,
                  before: Callable) -> None:
    """Key slice `i` of a walk's memory, `value` `[block, bv]`, stored as the memories' parts
    (`Call.memories`) at `row` and `column` of `ref`, each part through its own landing tile
    (`memory_landing`) and left in flight after `before()` (`walk_stores`), a store of its own: through one
    tile, a part's copy out waited for every store in flight before the next part was written there
    (`stores.stored`), where the walk's stores overlap the next step's work (the states walk waiting each out
    took 9.5% of its samples on an H100, SE-sass-h100-be7214123)."""
    memories = call.memories
    views = memories.views(ref, row, call.block, column, bv)
    for piece, view, name in zip(memories.pieces(value), views, memory_tiles(call)[i], strict=True):
        before()
        call.family.stored([piece], [view], smem=lands[name], wait=False)
