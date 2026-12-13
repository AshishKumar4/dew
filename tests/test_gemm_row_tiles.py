"""`row_tiles.grouped_table`, one-tile (a decode step's) and packed, read as `gmm` reads it
(`row_tiles.GroupInfo.create`); `row_tiles.group_blocks`, stepping from each group's own first row."""

from collections import Counter

import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels.templates.gemm import row_tiles

TABLE_CASES = [([120, 8], 64, None), ([3, 200, 1, 0, 57], 128, None), ([0, 0, 13], 256, None),
               ([64, 64], 64, None), ([7] * 9, 128, None), ([0, 1, 0, 0, 1, 1, 0, 5], 64, None),
               ([5, 0, 6], 64, 3), ([5, 0, 6, 40], 32, 2), ([1] * 8, 8, None)]
"""Group sizes, a row tile and a stack's first matrix: decode steps' (every row in one tile: the table's
one-tile form) and prefills' (its packed form), groups empty, unaligned, and filling whole tiles."""


def _table_tiles(sizes, row_tile, first, within=None):
    """Slots of `row_tiles.grouped_table`, each read as `gmm` reads it (`row_tiles.GroupInfo.create`),
    and each tile walking rows, `(group, first row, first and past-last walked, matrix)`, per slot."""
    rows = -(-sum(sizes) // row_tiles.TMA_ROWS) * row_tiles.TMA_ROWS
    table = row_tiles.grouped_table(jnp.asarray(sizes, jnp.int32), rows, row_tile,
                                    None if first is None else jnp.int32(first))
    held = None if within is None else within(rows)
    infos = [row_tiles.GroupInfo.create(table, row_tile, slot, rows=held) for slot in range(table.shape[0])]
    walked = Counter((int(info.group_id), int(info.block_start), int(info.actual_start), int(info.actual_end),
                      int(info.matrix)) for info in infos if int(info.actual_size) > 0)
    return rows, table.shape[0], infos, walked


@pytest.mark.parametrize("sizes, row_tile, first", TABLE_CASES)
def test_a_table_of_sizes_known_as_it_traces_is_the_traced_ones_made_on_the_host(sizes, row_tile, first):
    """`row_tiles.grouped_table` of NumPy sizes (a batched product's, known as the call traces) is NumPy's
    own (`row_tiles.static`), entry for entry the table traced sizes make, one-tile and packed."""
    rows = -(-sum(sizes) // row_tiles.TMA_ROWS) * row_tiles.TMA_ROWS
    held = None if first is None else np.asarray(first, np.int32)
    host = row_tiles.grouped_table(np.asarray(sizes, np.int32), rows, row_tile, held)
    traced = row_tiles.grouped_table(jnp.asarray(sizes, jnp.int32), rows, row_tile,
                                     None if first is None else jnp.int32(first))
    assert isinstance(host, np.ndarray) and host.dtype == np.int32
    np.testing.assert_array_equal(host, np.asarray(traced))


@pytest.mark.parametrize("sizes, row_tile, first", TABLE_CASES)
def test_no_row_tile_reads_past_its_operands_allocation(sizes, row_tile, first):
    """`gmm`'s `row_tiles.grouped_table` tiles from a group's first row, unpredicated on an A100, within
    `row_tiles.row_extent` (row 1866 K3: groups [120, 8] at 64-row tiles read rows 120 to 183 of a
    128-row lhs); an empty slot's finish reads side rows from its origin (an unrouted tail's at row 0)."""
    rows, _, infos, _ = _table_tiles(sizes, row_tile, first)
    reads = max(int(info.block_start) + row_tile for info in infos)
    assert reads <= row_tiles.row_extent(rows, row_tile)
    if sizes == [120, 8]:
        assert reads > -(-rows // row_tile) * row_tile  # past the row-tile padding that held before


