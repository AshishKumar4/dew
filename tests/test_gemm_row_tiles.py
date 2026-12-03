"""A grouped call's tile table (`row_tiles.grouped_table`): each group's row tiles from its first row, in its
one-tile form (every routed row in one tile: a decode step's) and its packed form, read as `gmm` reads them
(`row_tiles.GroupInfo.create`), none reading past its operands' allocation, and windowed within them where
its loads read nothing past them; and a kernel gradient's steps from each group's own first row
(`row_tiles.group_blocks`)."""

from collections import Counter

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from kernel_compile import lowered_for

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.gemm import row_tiles

TABLE_CASES = [([120, 8], 64, None), ([3, 200, 1, 0, 57], 128, None), ([0, 0, 13], 256, None),
               ([64, 64], 64, None), ([7] * 9, 128, None), ([0, 1, 0, 0, 1, 1, 0, 5], 64, None),
               ([5, 0, 6], 64, 3), ([5, 0, 6, 40], 32, 2), ([1] * 8, 8, None)]
"""Group sizes, a row tile and a stack's first matrix: decode steps' (every row in one tile: the table's
one-tile form) and prefills' (its packed form), groups empty, unaligned, and filling whole tiles."""


@COMPILES_ON_CPU
def test_the_native_gradient_step_witness_follows_the_unaligned_groups_promotions():
    """Group 4 starts at row 200. Its second 64-row promotion on Hopper begins at 264, not 256.
    Two terms of 3/8 ULP on opposite sides of 264 individually round away from a 2^16 accumulator;
    putting them in one partial changes their IEEE sum by one ULP."""
    import test_native_certificates as cert

    from dew.nn.kernels import grouped_matmul

    sizes = jnp.asarray(cert.SIZES, jnp.int32)
    def gradient(x, dy, *, interpret_on_cpu=False):
        return gemm.gemm_t(x, dy, sizes, precision='highest', out_dtype=jnp.float32,
                           interpret_on_cpu=interpret_on_cpu)

    x = np.zeros((cert.ROWS, cert.DEPTH), dtype=jnp.bfloat16)
    x[:200, 0] = 1  # All other nonempty groups count every member of their actual steps.
    x[200, 0] = 2**16
    dy = jnp.ones((cert.ROWS, cert.WIDTH), jnp.bfloat16)
    x[[256, 264], 0] = 3 * 2**-10
    with generation.assumed('sm90'), generation.chosen(grouped_matmul='mosaic'):
        geometry = cert.depth_step(grouped_matmul.MosaicTgmm, gradient, x, dy)
        steps = cert.steps_of(cert.SIZES, *geometry)
        run = jax.jit(lambda rows, dy: gradient(rows, dy, interpret_on_cpu=True))
        states = cert.states_of(lambda rows: np.asarray(run(rows, dy)[:, :1, :1]).copy(), x, steps)
    # Independent promoted walk of the retained six-group shape. Every (unmasked) row is in exactly
    # one interval. For this draw the partial is known exactly apart from its one sub-ULP term.
    stops = ((), (64, 70), (71,), (128, 192, 200), (264, 300), ())
    start = 0
    for group, ends in enumerate(stops):
        acc = np.float32(0)
        for j, end in enumerate(ends, start=1):
            partial = np.float32(np.sum(x[start:end, 0], dtype=np.float64))
            acc = np.float32(acc + partial)
            assert states[j][group, 0, 0] == acc, (group, j)
            start = end
    products = cert.stepped_products(x[:, :1], np.ones((cert.ROWS, 1), np.float64))
    assert cert.everywhere(cert.witnessed(states, steps, products))
    last = len(stops[4])
    states[last][4, 0, 0] = np.nextafter(np.float32(2**16), np.float32(np.inf))
    assert not cert.witnessed(states, steps, products)[4][-1].item()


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


@COMPILES_ON_CPU
def test_decode_tile_metadata_needs_no_group_by_field_by_group_workspace():
    """Each of 128 expert slots and the unrouted tail needs only five int32 fields, not five separate
    prefix reductions. The actual GH200 resident decode stored 330,240 bytes before its final reduction."""
    groups = 128
    def table(sizes, first):
        return row_tiles.grouped_table(sizes, 8, 64, first)
    args = (jax.ShapeDtypeStruct((groups,), jnp.int32), jax.ShapeDtypeStruct((), jnp.int32))
    compiled = lowered_for(table, args, 'sm90').compile()
    mem = compiled.memory_analysis()
    assert mem.temp_size_in_bytes <= mem.output_size_in_bytes, mem

    # Execute the same function on CPU. Capture empty slots exactly, not just the nonempty walks.
    for sizes in (np.zeros(groups, np.int32), np.eye(1, groups, groups-1, dtype=np.int32)[0] * 8,
                  np.bincount([0, 0, 2, 2, 2, 75, 96], minlength=groups).astype(np.int32)):
        want = np.zeros((groups + 1, 5), np.int32)
        start, first = 0, 11
        for slot, count in enumerate(sizes):
            if count:
                want[slot] = slot, start, start, start+count, first+slot
            start += count
        want[groups] = groups, start, start, 8, first+groups-1
        np.testing.assert_array_equal(jax.jit(table)(sizes, np.int32(first)), want)


@pytest.mark.parametrize("sizes, row_tile, first", TABLE_CASES)
def test_a_window_held_within_its_rows_walks_each_groups_rows_as_ever(sizes, row_tile, first):
    """Read for an operand whose loads read nothing past it (cp.async's, a TPU core's: `mosaic_gpu.windowed`),
    every tile's window of rows ends within the rows (a tile's at least, an operand shorter than one
    extended to it), each group's rows walked and stored by the same tiles at the same matrices as unwindowed,
    only a last tile's window moved back over rows it stores none of: so no operand is copied a tile's rows
    longer (row 14309: an A100's 8-group 4096 x 2048 x 768 forward copied its 16 MiB of rows)."""
    def held(rows):
        # The rows an operand holds whose loads read nothing past it: a tile's at least.
        return max(rows, row_tile)

    rows, _, infos, walked = _table_tiles(sizes, row_tile, first, held)
    assert max(int(info.block_start) + row_tile for info in infos) <= held(rows)
    assert all(int(info.block_start) <= int(info.actual_start) and
               int(info.actual_end) <= int(info.block_start) + row_tile for info in infos)

    def stored(tiles):
        return Counter({(group, start, end, matrix): count
                        for (group, _, start, end, matrix), count in tiles.items()})

    assert stored(walked) == stored(_table_tiles(sizes, row_tile, first)[3])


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


@COMPILES_ON_CPU
def test_an_a100s_grouped_forward_reads_its_rows_where_they_lie():
    """An A100's 8-group 4096 x 2048 x 768 forward on the template, whose cp.async loads read nothing past an
    operand, holds no copy of its 16 MiB of rows beside them: its program's temporary bytes stay under a
    sixteenth of the rows' (they had been copied 56 rows longer, the 6 MiB its measured peak held past
    Triton's: row 14309, M-FS-103)."""
    rows, depth, width, groups = 4096, 2048, 768, 8

    def run(x, w, sizes):
        with generation.chosen(grouped_matmul="mosaic"):
            return gemm.gemm(x, w, sizes, transpose_rhs=False, out_dtype=jnp.bfloat16)

    args = (jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16),
            jax.ShapeDtypeStruct((groups, depth, width), jnp.bfloat16),
            jax.ShapeDtypeStruct((groups,), jnp.int32))
    with generation.routes() as taken:
        compiled = lowered_for(run, args, "sm80").compile()
    assert {f"{route.choice}:{route.kernel}" for route in taken} == {"grouped_matmul:mosaic"}, taken
    assert compiled.memory_analysis().temp_size_in_bytes < rows * depth * 2 // 16


