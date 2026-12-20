"""Dew: a grouped kernel gradient's group boundaries (`mosaic_tgmm.tgmm`): where a group's steps start
(`step_origin`), the rows each step reads, whole steps from its first (`stepped_rows`), and the neighbouring
groups' rows its first and last steps hold zeroed (`zero_neighbours_of`), by its consumers in column shares
(`zeroed_atoms`, `zeroing_columns`) or by its family's rewriting role (`stage_rewrite`)."""

import functools
import math
from collections.abc import Callable

import jax
from jax import lax, numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.kernels import launches
from dew.nn.kernels.templates import copies, mosaic, stores, swizzling


def step_origin(family: mosaic.Family, unit: int, block_k: int, *, whole: bool, sides: tuple = (),
                sides_axes: tuple = ()) -> int:
    """The rows a kernel gradient group's first step starts at a multiple of (`row_tiles.group_blocks`), its
    steps whole from there: its first row's own `unit` (`row_tiles.row_unit`: a TMA copy's 8) where its
    family's loads read zeros past an operand (`Family.bounded_loads`), so a step holds fewer than that of the
    group before it, its last step alone running past its end, and a multiple of 16 bytes of each side operand
    with rows (`sides`, by `sides_axes`), whose copies' first element starts there (a uint8 vector's 16 rows:
    8 put its copy at byte 8); a whole step elsewhere (the block grid),
    whose loads past the operand's whole steps would read past its rows, where those multiples divide no step,
    and in a call stepping `whole` (a rows-contiguous one, whose groups are whole steps; one whose step scales
    are a step's rows each). A tensor core takes a step's depth in whole swizzled groups (Mosaic's wgmma and
    tcgen05: 64 bf16 rows), so no product skips a group's rows within a step: on a GH200, DeepSeek-V3's
    up-projection kernel gradient (256 groups, 131072 x 7168 by 2048, 64-row steps) at a routing of CV 0.6
    issued more tensor work than uniform, two block-aligned steps a group boundary each walked whole (row
    3614), half of which a step from the group's first row takes back."""
    if whole or not family.bounded_loads:
        return block_k
    origin = math.lcm(unit, *(
        copies.ROW_BYTES // math.gcd(copies.ROW_BYTES, jnp.dtype(side.dtype).itemsize)
        for side, side_axes in zip(sides, sides_axes, strict=True) if 'rows' in side_axes))
    return origin if block_k % origin == 0 else block_k


def stepped_rows(first, step, block_k: int, origin: int):
    """The rows of a walk's `step` from its first step's first row `first` (a multiple of `origin`), whole
    steps of `block_k` on: an element slice of them (`axes.blocked`'s), its start a multiple of `origin` by
    its own arithmetic (`first`'s quotient by it times it), which a lowering's divisibility analysis reads
    where no stated assumption reaches it (Mosaic GPU's lane lowering drops `pl.multiple_of`): a 4-bit
    operand's copy needs its minor-most start proven even, as a grouped NVFP4 kernel gradient's rows, each
    group's first row a table's, are."""
    quotient = first // origin if isinstance(first, int) else lax.div(first, jnp.int32(origin))
    return pl.ds(pl.multiple_of(quotient * origin + step * block_k, origin), block_k)


def zeroed_atoms(family: mosaic.Family, dtype, block_n: int, consumers: int) -> tuple[int, int]:
    """The columns a consumer zeroes of the cotangent's stage at a time (`zeroing_columns`) and how many such
    atoms each consumer zeroes: as many each as the stage's pieces divide among them (`zeroed_pieces`: a
    160-column stage's 64, 64 and 32), the last's share short where they do not divide evenly."""
    atom = zeroing_columns(family, dtype)
    return atom, -(-len(zeroed_pieces(family, dtype, block_n)) // consumers)


def zeroed_pieces(family: mosaic.Family, dtype, columns: int) -> list[tuple[int, int]]:
    """A `columns`-wide stage's pieces its consumers or its rewriting role zero at a time, each its first
    column and its columns: `zeroing_columns` each, the last clipped to what is left (`stores.column_spans`:
    a 160-column stage's 64, 64 and 32, row 18022)."""
    return stores.column_spans(columns, zeroing_columns(family, dtype))


def zeroing_columns(family: mosaic.Family, dtype) -> int:
    """The columns of a stage a consumer zeroes at a time (`zero_neighbours_of`), so its registers hold a few
    whatever the tile's width: a swizzled row, never narrower than its family's column unit (a TPU core's
    slice of a VMEM block is whole lanes, 128 columns)."""
    return max(family.column_unit(dtype), swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES))


def stage_rewrite(rewrites: bool, family: mosaic.Family, starts_gmem, ends_gmem, block_k: int,
                  prologue: Callable | None = None) -> dict:
    """A kernel gradient's persist argument where its family rewrites its stage (`rewrites`): each step's
    rows stage through its `prologue` (`prologue(tile, index, slots)`, `mosaic_tgmm._role_prologue`) where
    given, then its neighbouring groups' rows zeroed, by the family's own role (`_rewritten_stage`); none
    elsewhere."""
    if not rewrites:
        return {}
    return {'prepared': functools.partial(_rewritten_stage, family, starts_gmem, ends_gmem, block_k,
                                          prologue)}


def _rewritten_stage(family: mosaic.Family, starts_gmem, ends_gmem, block_k: int, prologue, tile, index,
                     slots) -> None:
    """A step's rows stage through its `prologue` where given, then its neighbouring groups' rows zeroed in
    both stages, whole (`zero_neighbours_of`), by its family's rewriting role (`mosaic.Family.persist`'s
    `prepared`), in the layouts it reads them in (`rewriting`): its tile's group, steps, program's first step
    and group's first step's first row its schedule's (`mosaic_tgmm._tgmm_scheduled`)."""
    if prologue is not None:
        prologue(tile, index, slots)
    g_i, _, _, steps, start, _, _, head = tile
    shares = [(stage.at[:, pl.ds(first, columns)], None) for stage in (slots['ring_0'], slots['ring_1'])
              for first, columns in zeroed_pieces(family, stage.dtype, stage.shape[1])]
    zero_neighbours_of(family.rewriting, shares, index + start, (head, starts_gmem[g_i], ends_gmem[g_i]),
                       steps, block_k, aligned_skip=True)


def written_back(family: mosaic.Issuer, ref, value: jax.Array) -> None:
    """A stage's tile read in its family's accumulator layout (`Issuer.tile_of`) written back in place, as
    the family writes a tile of that layout (`Issuer.written`): mma.sync's at one row warp takes no
    optimized transfer into a 128-byte swizzled fp32 stage (an A100's TF32 kernel gradient at a 16-row step
    found no layout), so its writes are unoptimized; interpreted, the ref's own assignment."""
    if launches.interpreting():
        ref[...] = value.astype(ref.dtype)
        return
    family.written(ref, value)


def zero_neighbours_of(family: mosaic.Issuer, refs: list, step, bounds: tuple, steps, block_k: int, *,
                       aligned_skip: bool = False, slab: Callable | None = None):
    """In a group's first and last steps, zero each of `refs` (`[block_k, columns]` stages, each one swizzled
    row wide, so one holds a thread's few registers whatever the tile's width; each with whether it is held,
    None where always) on the rows a neighbouring group holds, by selection; whether `step` is either.
    `bounds` are its first step's first row (`step_origin`'s multiple) and the group's first and
    past-last rows; stated ones whose rows fill the steps whole zero nothing (False). With `aligned_skip` (a
    one-consumer tile), a step the group starts or ends at its edge holds no neighbour's rows and is left as
    loaded: GPT-OSS-120B's 256-row groups at 64-row steps zeroed two of their four, slower than skipping
    them. Two consumers zero as before: their zeroing is where they meet, and skipping it at aligned edges
    ran slower on DeepSeek-V3's and Kimi Linear's kernel gradients, for a reason not established. With
    `slab` (the rows of a ref's dtype its layout's tile holds, `row_tiles.row_unit`: a core holding its
    values in scratch memory, Mosaic TPU's VMEM), each ref is zeroed a slab of those rows at a time over the
    slabs the neighbour's rows reach, so its rows' indices, mask and selection are a slab's: selected whole,
    a TPU's 512 x 512 x 1024 grouped kernel gradient held them past its statement (row 14327)."""
    first_row, start, end = bounds
    first, last = step == 0, step == steps - 1
    # The group's first row in its first step, and its last row in its last.
    lead, tail = start - first_row, end - 1 - first_row - (steps - 1) * block_k
    if isinstance(lead, int) and isinstance(tail, int) and lead == 0 and tail == block_k - 1:
        return False  # stated bounds filling the steps whole (a dense call's): no neighbour's rows
    if aligned_skip:
        first = first & (lead != 0)
        last = last & (tail != block_k - 1)

    def selected(ref, kept, at: jax.Array | int = 0) -> None:
        values = family.tile_of(ref)
        rows = family.iota((values.shape[0], values.shape[1]), 0) + at
        written_back(family, ref, jnp.where(kept(rows), values, jnp.zeros_like(values)))

    def zero(kept, reached: tuple):
        # `reached`: the first and past-last rows the neighbour holds, which a slab's walk covers.
        for ref, held in refs:
            def zeroed(ref=ref):
                if slab is None:
                    selected(ref, kept)
                    return
                unit = slab(ref.dtype)

                def one(index, carry):
                    at = pl.multiple_of(index * unit, unit)
                    selected(ref.at[pl.ds(at, unit)], kept, at)
                    return carry

                lax.fori_loop(reached[0] // unit, -(-reached[1] // unit), one, 0)

            if held is None:
                zeroed()
            else:
                pl.when(held)(zeroed)

    pl.when(first)(lambda: zero(lambda rows: rows >= lead, (0, lead)))
    pl.when(last)(lambda: zero(lambda rows: rows <= tail, (tail + 1, block_k)))
    return first | last
