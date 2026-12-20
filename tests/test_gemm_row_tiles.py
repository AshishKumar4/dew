"""`row_tiles.grouped_table`, one-tile (a decode step's) and packed, read as `gmm` reads it
(`row_tiles.GroupInfo.create`); `row_tiles.group_blocks`, stepping from each group's own first row."""

from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.extend import core as jcore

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


@pytest.mark.parametrize("sizes, row_tile, first", [*TABLE_CASES, ([1279, 1280, 1281, 0], 256, None)])
def test_a_calls_census_is_the_tiles_and_matrices_its_table_walks_its_routed_groups_by(sizes, row_tile,
                                                                                       first):
    """`row_tiles.census`, the one count a launch's price and statement take of its stated groups' work
    (rows 17884, 17903), is its table's as `gmm` walks it: its routed groups' tiles and the matrices they
    read, one-tile and packed, groups empty and starting off a tile's 8-row unit alike (a group of 1280 rows
    from row 1279 its tiles from row 1272: six of 256 rows, not five), a stack's layer's wherever its first
    matrix lies."""
    rows, _, _, walked = _table_tiles(sizes, row_tile, first)
    routed = {entry: count for entry, count in walked.items() if entry[0] < len(sizes)}
    census = row_tiles.census(np.asarray(sizes, np.int32), rows, row_tile, row_tiles.TMA_ROWS, len(sizes),
                              row_tile, first)
    assert census is not None, sizes
    assert (census.tiles, census.matrices) == (sum(routed.values()), len({entry[4] for entry in routed})), (
        census, walked)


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




def test_sparse_decode_reads_only_the_experts_owning_rows_and_the_unrouted_tail():
    counts = np.zeros(256, np.int32)
    counts[[1, 79, 255]] = [2, 1, 4]
    rows, slots, _, walked = _table_tiles(counts.tolist(), 64, first=256)
    assert slots == rows + 1
    assert walked == Counter([(1, 0, 0, 2, 257), (79, 0, 2, 3, 335),
                               (255, 0, 3, 7, 511), (256, 0, 7, 8, 511)])


def _shapes(jaxpr) -> set[tuple[int, ...]]:
    """The shapes of every value `jaxpr` and the programs within it make."""
    found = set()
    for eqn in jaxpr.eqns:
        found |= {tuple(getattr(var.aval, "shape", ())) for var in eqn.outvars}
        for param in eqn.params.values():
            for inner in param if isinstance(param, (tuple, list)) else (param,):
                if isinstance(inner, jcore.ClosedJaxpr):
                    found |= _shapes(inner.jaxpr)
                elif isinstance(inner, jcore.Jaxpr):
                    found |= _shapes(inner)
    return found


def test_a_traced_table_searches_its_groups_rather_than_holding_each_tile_by_each_group():
    """`row_tiles.grouped_table` of traced sizes (a routed layer's 256 experts over 65536 rows) finds each
    slot's group by a search of the groups' last slots: no value of its program holds every tile by every
    group (`[tiles, 5, groups]`, which a 256-expert layer's tables built each launch)."""
    groups, rows, row_tile = 256, 65536, 128

    def table(sizes):
        return row_tiles.grouped_table(sizes, rows, row_tile, None)

    sizes = jax.ShapeDtypeStruct((groups,), jnp.int32)
    tiles = jax.eval_shape(table, sizes).shape[0]
    program = jax.make_jaxpr(table)(sizes)
    held = {shape for shape in _shapes(program.jaxpr) if tiles in shape and groups + 1 in shape}
    assert not held, held
