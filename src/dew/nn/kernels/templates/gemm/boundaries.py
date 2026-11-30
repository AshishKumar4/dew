"""Dew: a grouped kernel gradient's group boundaries (`mosaic_gpu.tgmm`): the rows each step of a group's walk
reads, whole steps from its first step's row (`stepped_rows`, at `mosaic_gpu.step_origin`'s multiple), and the
neighbouring groups' rows its first and last steps hold zeroed (`zero_neighbours_of`), by its consumers in
column shares (`zeroed_atoms`, `zeroing_columns`) or by its family's rewriting role (`stage_rewrite`)."""

import functools

from jax import numpy as jnp
from jax.experimental import pallas as pl

from dew.nn.kernels.templates import mosaic, swizzling


def stepped_rows(first, step, block_k: int, origin: int):
    """The rows of a walk's `step` from its first step's first row `first` (a multiple of `origin`), whole
    steps of `block_k` on: an element slice of them (`axes.blocked`'s), its start stated a multiple of
    `origin` for its copies."""
    return pl.ds(pl.multiple_of(first + step * block_k, origin), block_k)


def zeroed_atoms(family: mosaic.Family, dtype, block_n: int, consumers: int) -> tuple[int, int]:
    """The columns a consumer zeroes of the cotangent's stage at a time (`zeroing_columns`) and how many such
    atoms each consumer zeroes: as many each as the stage's divide among them, the last's share short where
    they do not divide evenly."""
    atom = zeroing_columns(family, dtype)
    return atom, -(-(block_n // atom) // consumers)


def zeroing_columns(family: mosaic.Family, dtype) -> int:
    """The columns of a stage a consumer zeroes at a time (`zero_neighbours_of`), so its registers hold a few
    whatever the tile's width: a swizzled row, never narrower than its family's column unit (a TPU core's
    slice of a VMEM block is whole lanes, 128 columns)."""
    return max(family.column_unit(dtype), swizzling.swizzle_columns(dtype, swizzling.SWIZZLE_BYTES))


def stage_rewrite(rewrites: bool, family: mosaic.Family, starts_gmem, ends_gmem, block_k: int) -> dict:
    """A kernel gradient's persist argument where its family rewrites its stage (`rewrites`): each step's
    neighbouring groups' rows zeroed by the family's own role (`_rewritten_stage`); none elsewhere."""
    if not rewrites:
        return {}
    return {'prepared': functools.partial(_rewritten_stage, family, starts_gmem, ends_gmem, block_k)}


def _rewritten_stage(family: mosaic.Family, starts_gmem, ends_gmem, block_k: int, tile, index, slots) -> None:
    """A step's neighbouring groups' rows zeroed in both stages, whole (`zero_neighbours_of`), by its family's
    rewriting role (`mosaic.Family.persist`'s `prepared`), in the layouts it reads them in (`rewriting`):
    its tile's group, steps, program's first step and group's first step's first row its schedule's
    (`mosaic_gpu._tgmm_scheduled`)."""
    g_i, _, _, steps, start, _, _, head = tile
    widths = [(stage, zeroing_columns(family, stage.dtype)) for stage in (slots['ring_0'], slots['ring_1'])]
    shares = [(stage.at[:, pl.ds(column, width)], None) for stage, width in widths
              for column in range(0, stage.shape[1], width)]
    zero_neighbours_of(family.rewriting, shares, index + start, (head, starts_gmem[g_i], ends_gmem[g_i]),
                       steps, block_k, aligned_skip=True)


def zero_neighbours_of(family: mosaic.Issuer, refs: list, step, bounds: tuple, steps, block_k: int, *,
                       aligned_skip: bool = False):
    """In a group's first and last steps, zero each of `refs` (`[block_k, columns]` stages, each one swizzled
    row wide, so one holds a thread's few registers whatever the tile's width; each with whether it is held,
    None where always) on the rows a neighbouring group holds, by selection; whether `step` is either.
    `bounds` are its first step's first row (`mosaic_gpu.step_origin`'s multiple) and the group's first and
    past-last rows. With `aligned_skip` (a one-consumer tile), a step the group starts or ends at its edge
    holds no neighbour's rows and is left as loaded: GPT-OSS-120B's 256-row groups at 64-row steps zeroed
    two of their four (3.18 ms against 2.52, DBG2295-BAND1). Two consumers zero as before: their zeroing is
    where they meet, and skipping it at aligned edges ran slower on DeepSeek-V3's and Kimi Linear's kernel
    gradients (DBG2295-FACTOR1), for a reason not established."""
    first_row, start, end = bounds
    first, last = step == 0, step == steps - 1
    # The group's first row in its first step, and its last row in its last.
    lead, tail = start - first_row, end - 1 - first_row - (steps - 1) * block_k
    if aligned_skip:
        first = first & (lead != 0)
        last = last & (tail != block_k - 1)

    def zero(kept):
        for ref, held in refs:
            def zeroed(ref=ref):
                values = family.tile_of(ref)
                rows = family.iota((values.shape[0], values.shape[1]), 0)
                ref[...] = jnp.where(kept(rows), values, jnp.zeros_like(values))

            if held is None:
                zeroed()
            else:
                pl.when(held)(zeroed)

    pl.when(first)(lambda: zero(lambda rows: rows >= lead))
    pl.when(last)(lambda: zero(lambda rows: rows <= tail))
    return first | last
