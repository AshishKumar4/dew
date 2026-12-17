"""A step-scaled walk's scales (`mosaic_gpu.gmm`'s and `tgmm`'s `step_scales`: DeepSeek-V3's blockwise FP8,
row 4518): their streams, their layout as a walk reads them, whether a tile takes them, and a step's exact
partial scaled by them (`scaled_step`); on a family whose persist promotes each window, its epilogue's own
loads of them (`ScaleLoads`, `loads_of`) and its scaling of each window (`persisted`, row 17541)."""

import dataclasses
import functools
import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu

from dew.nn.kernels.templates import mosaic, swizzling
from dew.nn.kernels.templates.gemm import rows_extended, rows_padded
from dew.nn.kernels.templates.gemm.pricing import step_seconds, tile_columns
from dew.nn.kernels.templates.gemm.row_tiles import TMA_ROWS
from dew.nn.kernels.templates.gemm.tiling import Tiles
from dew.nn.kernels.templates.product import SCALE_DEPTH


def blocks(block_m: int, block_n: int) -> dict:
    """A step-scaled call's scale streams (`gmm`'s and `tgmm`'s `step_scales`): a step's row of its
    rows' scales at the tile's rows and of its columns' at the tile's columns (a row of the matrix's coarser
    ones holding the tile's, `column_scales`), unswizzled (`SWIZZLES`)."""
    return {'row_scales': ((1, block_m), jnp.float32), 'column_scales': ((1, block_n), jnp.float32)}


SWIZZLES = {'row_scales': swizzling.UNSWIZZLED, 'column_scales': swizzling.UNSWIZZLED}
"""The scale streams' swizzles (`blocks`): rows of fp32 a step, read a row at a time."""

def windowed(family: mosaic.Family) -> bool:
    """Whether a step-scaled launch's epilogue loads and applies its scales (`persisted`): on a family whose
    persist promotes each exactly summed window itself (`mosaic.Family.sums_in_persist`, tcgen05's), no step
    of whose walk holds a partial; else each step's are streamed beside its ring (`blocks`) and its walk
    scales each step's partial (`scaled_step`)."""
    return family.sums_in_persist


@dataclasses.dataclass(frozen=True)
class ScaleLoads:
    """A windowed launch's (`windowed`) loads of its scales, the one plan its allocations stage
    (`window_buffers`) and its epilogue issues (`persisted`): a tile's `steps` windows, `windows` a load, its
    last load the rest (`last`), into `slots` buffers by turns."""

    steps: int
    windows: int

    @property
    def loads(self) -> int:
        """The loads a tile's windows take."""
        return -(-self.steps // self.windows)

    @property
    def last(self) -> int:
        """The windows its last load holds: `windows`, or the fewer its steps leave."""
        return self.steps - (self.loads - 1) * self.windows

    @property
    def slots(self) -> int:
        """Its buffers: two, the next load in flight beside the one its epilogue reads; one where a single
        load holds every window."""
        return min(2, self.loads)


def loads_of(tiles: Tiles, family: mosaic.Family, steps: int, target) -> ScaleLoads:
    """A windowed launch's scale loads (`ScaleLoads`) at `tiles` over `steps` windows on `target`: the fewest
    windows a load (the least shared memory) whose copy lands within the products of as many windows
    (`pricing.step_seconds`, FP8's), which the load before it holds, so the epilogue never waits on a load it
    issued at its previous load's first window: issued once its threads meet (`mosaic.synced`, the target's
    `barrier_seconds`), at the target's measured fixed seconds and seconds a byte (`copy_latency`), a
    consumer's rows' and its tile's columns' fp32 scales a window. Every window in one load where a window's
    products take no longer than its own scales' copy, none of a load's latency covered by more of them.
    Its windows past one a load taken where the shared memory its launch's ring leaves at its depth holds
    them (`within`, `grouped_quantized.MosaicStepScaledGmm._scale_loads`)."""
    fixed, per_byte = target.copy_latency or (0.0, 0.0)
    issued = fixed + (target.barrier_seconds or 0.0)
    window = step_seconds(tiles, target, (1, 1), issued=jnp.float8_e4m3fn) or 0.0
    slack = window - 4 * (tiles.share + tile_columns(tiles, family)) * per_byte
    covering = 1 if not issued else steps if slack <= 0 else math.ceil(issued / slack)
    return ScaleLoads(steps, max(1, min(steps, covering)))


def within(loads: ScaleLoads, spare: int, tiles: Tiles, columns: int) -> ScaleLoads:
    """`loads` at the most windows a load, no more than its own, whose buffers (`window_buffers`: each
    consumer's slots of its windows' rows' and `columns`' fp32 scales) take at most `spare` bytes past those
    of one window a load: the shared memory a launch's ring leaves at its depth beside its every allocation
    (`grouped_quantized.MosaicStepScaledGmm._scale_loads`), so no plan of more windows takes a stage of it;
    one window a load where none past it fits."""
    def taken(windows: int) -> int:
        held = dataclasses.replace(loads, windows=windows)
        return held.slots * windows * tiles.warpgroups * 4 * (tiles.share + columns)

    # One window a load where even it overflows the block: the planner refuses that depth.
    return dataclasses.replace(loads, windows=max((windows for windows in range(1, loads.windows + 1)
                                                   if taken(windows) - taken(1) <= spare), default=1))


def window_buffers(family: mosaic.Family, tiles: Tiles, columns: int, loads: ScaleLoads) -> list:
    """A windowed launch's (`windowed`) epilogue buffers of its scales as `loads` plans them: each consumer's
    `slots` loads of `windows` steps' rows of its rows' scales and of its tile's `columns`' (`blocks`' rows),
    unswizzled, and each load's completions, each consumer's `slots` of each."""
    shapes = ((tiles.share,), (columns,))
    return [*(family.staged_memory((tiles.warpgroups, loads.slots, loads.windows, *shape), jnp.float32,
                                   swizzling.UNSWIZZLED) for shape in shapes),
            *(family.load_barriers(loads.slots * tiles.warpgroups) for _ in shapes)]


def windowed_rows(step_scales: tuple | None, loads: ScaleLoads | None) -> tuple | None:
    """A kernel gradient's step scales as its epilogue loads them (`persisted`'s `placed`): each past its last
    step padded by a load less one, so a group's last load, whole, reads rows of its own array."""
    if step_scales is None or loads is None or loads.windows == 1:
        return step_scales
    return tuple(jnp.pad(scales, ((0, loads.windows - 1), (0, 0))) for scales in step_scales)


def walked(step_scales: tuple | None, n: int, block_n: int, extent: int) -> tuple:
    """A blockwise-scaled call's `step_scales` as its walk reads them: its rows' scales padded and
    extended as the rows (`mosaic_gpu._walked_rows`), its columns' a tile's (`column_scales`), and the
    columns a scale of a tile (`per`, 1 without them)."""
    if step_scales is None:
        return None, 1
    columns, per = column_scales(step_scales[1], n, block_n)
    return (rows_extended(rows_padded(step_scales[0], 1, TMA_ROWS), 1, extent), columns), per


def takes(step_scales: tuple, tiles: Tiles, depth: int, width: int, *, exact_sums: bool,
                       plain: bool) -> bool:
    """Whether `gmm` takes `step_scales` at `tiles` (`scaled_step`): an exactly summed product of no
    prologue, pair, packed matrix, transposed rows or split (an epilogue reads its sums), a step 128 deep, a
    row scale each step, and a column scale each column or each multiple of the tile's width."""
    rows, columns = step_scales
    per = width // columns.shape[-1] if columns.shape[-1] and width % columns.shape[-1] == 0 else 0
    return (exact_sums and plain and tiles.splits == 1 and tiles.block_k == SCALE_DEPTH
            and rows.shape[0] * SCALE_DEPTH == depth
            and (per == 1 or (per > 0 and per % tiles.block_n == 0)))


def apart(refs: list, scaled: bool) -> tuple:
    """A step-scaled kernel's two scale references, which lead its side operands' (`tgmm`'s
    `step_scales`), and the rest; None and all of them where it has no step scales."""
    return (tuple(refs[:2]), refs[2:]) if scaled else (None, refs)


def column_scales(scales: jax.Array, width: int, block_n: int) -> tuple[jax.Array, int]:
    """A step-scaled `gmm`'s column scales (`[groups, depth / 128, width / per]`) as its stream reads
    them (`blocks`), and the columns `per` a scale covers: as they are where each covers a column;
    else each step's row of them padded to whole `block_n`s, a block of which holds a tile's scale
    (`column_block`)."""
    per = width // scales.shape[-1]
    if per == 1:
        return scales, per
    return jnp.pad(scales, ((0, 0), (0, 0), (0, -scales.shape[-1] % block_n))), per


def column_block(column_tile, block_n: int, per: int) -> tuple:
    """The block of a step's column scales `column_tile`'s stream reads (`column_scales`'), and where
    in it the tile's own scale lies: its columns' block, at its first, where a scale covers a column; else
    the block holding the tile's one scale, `per` columns (whole tiles of them) a scale."""
    if per == 1:
        return column_tile, 0
    scale = column_tile * block_n // per
    return scale // block_n, scale % block_n


def scaling(scaled: bool, per: int, block_n: int, column_tile, mine_rows) -> Callable | None:
    """A step-scaled `gmm` tile's `scaled_step` for a consumer's share of the rows (`mine_rows`), its
    matrix's column scales a scale every `per` columns (`column_block`), or a `tgmm` tile's for its depth
    rows, a scale a column; none where the call has no step scales."""
    if not scaled:
        return None
    return functools.partial(scaled_step, per=per, offset=column_block(column_tile, block_n, per)[1],
                             mine_rows=mine_rows)


def scaled_step(index, slots, *, per: int, offset, mine_rows) -> Callable:
    """A step-scaled walk's scaling of a step's exact partial (`gmm`'s and `tgmm`'s `step_scales`,
    `mosaic.Issuer.summed_apart`'s `scale(start, columns, partial)`): times this consumer's rows' scales
    (`row_scales`) and the tile's columns' (`column_scales`: one a column, or the tile's block's at `offset`,
    `per` columns a scale), in `precision.scaled_partial`'s order, as XLA's arm scales (two scales near 2^64
    overflow multiplied first though the scaled partial is finite: rows 13257, 13274). `index` the step's."""
    del index
    rows = slots['row_scales'].at[0, mine_rows][...]
    column_scales = slots['column_scales']
    if per == 1:
        return _times(rows, lambda start, columns: column_scales.at[0, pl.ds(start, columns)][...][None, :])
    # A weight block's one scale beside the rows' vector, each broadcast over the partial's entries.
    block = column_scales[0, offset]
    return _times(rows, lambda start, columns: block)


def _times(rows: jax.Array, columns: Callable) -> Callable:
    """The scaling `(start, columns, partial) -> partial` of a step's exact partial (or a chunk of its columns
    from `start`) by its rows' scales (`rows`, a vector) and its columns' (`columns(start, columns)`, a row
    of them or a weight block's one), in `precision.scaled_partial`'s order (`scaled_step`)."""
    from dew.nn.precision import scaled_partial

    return lambda start, count, partial: scaled_partial(partial, rows[:, None], columns(start, count))


def persisted(family: mosaic.Family, buffers: list, gmems: tuple, loads: ScaleLoads | None, *, tiles: Tiles,
              per: int = 1, interpret: bool, placed: Callable | None = None) -> dict:
    """A windowed launch's persist argument (`windowed`; `mosaic_sm100.Tcgen05Rings.persist`'s `scaled`),
    none where it plans no `loads` (`loads_of`, the plan its `buffers` hold: `window_buffers`): each tile's
    windows, a window a 128-deep step, each scaled as `scaled_step` scales a step (`_times`) by its step's
    rows' and columns' scales of the tile. A `gmm` tile's (`gmems` as `walked` leaves them; a tile its group,
    first row and column tile first, as `mosaic_gpu._gmm_scheduled` gives it) walks every step, its loads
    `loads.windows` at a time, its last load the rest. With `placed`, a kernel gradient's tile's scales
    (`placed(gmems, index, tile)`: its rows' and its columns', a step a row, and its group's first step), its
    windows its group's steps from there: every load whole, its scales past their last step padded by a load
    (`windowed_rows`). Its epilogue loads them into its buffers by turns: a tile's first as the epilogue
    starts it, then at each load's first window the next into the other buffer, once every thread is past
    its reads of that buffer's last (`mosaic.synced`), and its own awaited."""
    if loads is None:
        return {}
    rows_smem, columns_smem, rows_barriers, columns_barriers = buffers
    row_scales, column_scales = gmems
    each = loads.windows

    def scaled(index, tile, windows):
        if placed is None:
            group, row_start, column_tile = tile[:3]
            block, offset = column_block(column_tile, tiles.block_n, per)
            rows = row_scales.at[:, pl.ds(row_start + tiles.share_row(index), tiles.share)]
            columns = column_scales.at[group.matrix, :, pl.ds(block * tiles.block_n, tiles.block_n)]
            first, count = 0, loads.loads
        else:
            (rows, columns, first), offset = placed(gmems, index, tile), 0
            count = lax.div(windows + each - 1, each)

        def held(load):
            # The barriers' and the buffers' slot of a load, by turns.
            slot = lax.rem(load, loads.slots)
            return loads.slots * index + slot, rows_smem.at[index, slot], columns_smem.at[index, slot]

        def copies(load, extent):
            barrier, rows_held, columns_held = held(load)
            span, rows_of = pl.ds(first + load * each, extent), pl.ds(0, extent)
            return [(rows.at[span], rows_held.at[rows_of], rows_barriers.at[barrier]),
                    (columns.at[span], columns_held.at[rows_of], columns_barriers.at[barrier])]

        def loaded(load, issued):
            if placed is not None or loads.last == each:
                family.loading(copies(load, each), issued=issued)
                return
            # A load of `each` windows, or the last's rest: each its own copies' extent.
            family.loading(copies(load, each), issued=issued & (load + 1 < loads.loads))
            family.loading(copies(load, loads.last), issued=issued & (load + 1 == loads.loads))

        mosaic.synced(interpret)
        loaded(0, issued=True)

        def window(at):
            load, row = lax.div(at, each), lax.rem(at, each)

            @pl.when(row == 0)
            def _():
                if loads.loads > 1:
                    mosaic.synced(interpret)
                    loaded(load + 1, issued=load + 1 < count)
                barrier, _, _ = held(load)
                plgpu.barrier_wait(rows_barriers.at[barrier])
                plgpu.barrier_wait(columns_barriers.at[barrier])

            _, rows_held, columns_held = held(load)
            scales = family.rows_of(rows_held.at[row])
            if per == 1:
                return _times(scales, lambda start, count: family.columns_of(
                    columns_held.at[row, pl.ds(start, count)])[None, :])
            block_scale = columns_held[row, offset]
            return _times(scales, lambda start, count: block_scale)

        return window

    return {'scaled': scaled}
