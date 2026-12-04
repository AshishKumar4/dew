"""A grouped call's tile table (`row_tiles.grouped_table`): each group's row tiles from its first row, in its
one-tile form (every routed row in one tile: a decode step's) and its packed form, read as `gmm` reads them
(`row_tiles.GroupInfo.create`), none reading past its operands' allocation, and windowed within them where
its loads read nothing past them; and a kernel gradient's steps from each group's own first row
(`row_tiles.group_blocks`)."""

from collections import Counter

import jax.numpy as jnp
import pytest

from dew.nn.kernels.templates.gemm import row_tiles

TABLE_CASES = [([120, 8], 64, None), ([3, 200, 1, 0, 57], 128, None), ([0, 0, 13], 256, None),
               ([64, 64], 64, None), ([7] * 9, 128, None), ([0, 1, 0, 0, 1, 1, 0, 5], 64, None),
               ([5, 0, 6], 64, 3), ([5, 0, 6, 40], 32, 2), ([1] * 8, 8, None)]
"""Group sizes, a row tile and a stack's first matrix: decode steps' (every row in one tile: the table's
one-tile form) and prefills' (its packed form), groups empty, unaligned, and filling whole tiles."""


def _table_tiles(sizes, row_tile, first, within=None):
    """The tiles a grouped call's table gives (`row_tiles.grouped_table`), each slot read as `gmm` reads it
    (`row_tiles.GroupInfo.create`, each window within the `within` rows its operand holds where given): its
    slots, and each tile that walks its group's rows `(group, first row, first and past-last row walked,
    matrix)`, as often as the table's slots walk it."""
    rows = -(-sum(sizes) // row_tiles.TMA_ROWS) * row_tiles.TMA_ROWS
    table = row_tiles.grouped_table(jnp.asarray(sizes, jnp.int32), rows, row_tile,
                                    None if first is None else jnp.int32(first))
    held = None if within is None else within(rows)
    infos = [row_tiles.GroupInfo.create(table, row_tile, slot, rows=held) for slot in range(table.shape[0])]
    walked = Counter((int(info.group_id), int(info.block_start), int(info.actual_start), int(info.actual_end),
                      int(info.matrix)) for info in infos if int(info.actual_size) > 0)
    return rows, table.shape[0], infos, walked


@pytest.mark.parametrize("sizes, row_tile, first", TABLE_CASES)
def test_no_row_tile_reads_past_its_operands_allocation(sizes, row_tile, first):
    """Every row tile `gmm`'s schedule takes (`row_tiles.grouped_table`, a group's tiles from its first row)
    reads within the rows its operands are allocated to (`row_tiles.row_extent`): its first row plus the
    tile's rows, unpredicated on an A100, stay inside the extent (row 1866 K3: groups [120, 8] at 64-row
    tiles read rows 120 to 183 of a 128-row lhs); an empty slot's too, whose finish reads its side rows from
    its origin (an empty unrouted tail's at row 0: the head review of afa1aedcd8)."""
    rows, _, infos, _ = _table_tiles(sizes, row_tile, first)
    reads = max(int(info.block_start) + row_tile for info in infos)
    assert reads <= row_tiles.row_extent(rows, row_tile)
    if sizes == [120, 8]:
        assert reads > -(-rows // row_tile) * row_tile  # past the row-tile padding that held before


