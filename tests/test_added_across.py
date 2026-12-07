"""Two consumers' parts of one tile summed and added into global memory, the adds split between them
(`mosaic_sm80.CpAsync.added_across`): interpreted to its values, compiled for an A100, and refused where a
consumer's rows are no whole step of its reread."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from kernel_compile import lowered_for

from dew.nn.kernels.templates import mosaic_sm80, swizzling

INTERPRETED = plgpu.InterpretGPUParams()


def _added_across(pre, *, interpret, staged: int | None = None):
    """`pre` plus two consumers' parts of one tile of its shape, the first's every element 1, the second's 2,
    summed and added into it split between them (`CpAsync.added_across`), on mma.sync's family at two warps
    of rows (a 32-row accumulator), through a staging `staged` columns wide where given (else the tile's),
    a chunk at a time. Each consumer first copies its own rows of `pre`, the rows it adds into."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16), m_warps=2)
    shape = pre.shape
    share = shape[0] // 2

    def body(pre_ref, out_ref):
        wg = lax.axis_index("wg")
        for consumer in range(2):
            rows = pl.ds(consumer * share, share)

            def copied(rows=rows) -> None:
                out_ref.at[rows][...] = pre_ref.at[rows][...]

            pl.when(wg == consumer)(copied)
        value = jnp.full(shape, (wg + 1).astype(jnp.float32))
        if not interpret:
            value = plgpu.layout_cast(value, family.layout)

        def adds(**scratch) -> None:
            family.added_across(value, out_ref, scratch, wg, 2, interpret)

        staging = family.added_across_allocations((shape[0], staged or shape[1]), 2, bool(interpret))
        swizzling.run_scoped(adds, **staging, collective_axes="wg")

    return plgpu.kernel(body, out_type=jax.ShapeDtypeStruct(shape, jnp.float32), grid=(1,),
                        grid_names=("sm",), num_threads=2, thread_name="wg",
                        compiler_params=plgpu.CompilerParams(), interpret=interpret)(pre)


STAGED = [((32, 64), None), ((32, 48), 32)]
"""Tiles two consumers add across and their stagings' widths: the tile's own, and a staging narrower than the
tile, two chunks, its last 16 columns."""


@INTERPRETS
@pytest.mark.parametrize(("shape", "staged"), STAGED, ids=["whole", "chunked"])
def test_two_consumers_add_their_summed_parts_each_its_own_rows(shape, staged):
    """Interpreted: two consumers' parts of a tile summed and added into one already holding values, each
    adding its own 16 rows of the sum, through their staging a chunk of its columns at a time where it is
    narrower (the last chunk's columns clipped, as its place is): every element its value plus both parts,
    once."""
    assert mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16), m_warps=2).adds_across((shape[0], staged or shape[1]), 2)
    pre = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
    got = _added_across(jnp.asarray(pre), interpret=INTERPRETED, staged=staged)
    np.testing.assert_array_equal(np.asarray(got), pre + 3)


@pytest.mark.parametrize(("shape", "staged"), STAGED, ids=["whole", "chunked"])
def test_two_consumers_adds_across_compile_for_an_a100(shape, staged):
    """Two consumers' parts of a tile added across them compile natively for an A100, whole or a chunk of its
    columns at a time: each consumer's share of the rows reread a warp's 4 rows of 8 floats from its tiled
    staging."""
    pre = jax.ShapeDtypeStruct(shape, jnp.float32)
    lowered_for(functools.partial(_added_across, interpret=False, staged=staged), (pre,), "sm80").compile()


@pytest.mark.parametrize("staged", [(48, 64), (32, 24)], ids=["rows", "columns"])
def test_consumers_add_across_no_staging_their_rows_or_accumulators_slices_split(staged):
    """Two consumers add across a tile only where each one's rows are whole 16s (a warpgroup's step of the
    reread's layout) and their staging's columns whole slices of the accumulator (`sliced_columns`:
    mma.sync's 16-column atoms at two row warps), refused as the staging is allocated: 48 rows, 24 each, and
    24 columns, which would cut a chunk of the value inside an atom; the attention launches' choice of these
    adds (`CpAsync.adds_across`) declines them too."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16), m_warps=2)
    assert not family.adds_across(staged, 2)
    with pytest.raises(ValueError):
        family.added_across_allocations(staged, 2, interpret=False)


def _added(pre, *, interpret):
    """`pre` plus a tile of ones of its shape on mma.sync's family at two warps of rows, added into it
    (`CpAsync.added`) through the family's own staging for its adds (`CpAsync.added_staging`, the one the
    attention launches allocate too)."""
    family = mosaic_sm80.Mma(jnp.dtype(jnp.bfloat16), m_warps=2)

    def body(pre_ref, out_ref):
        out_ref[...] = pre_ref[...]
        value = jnp.ones(pre.shape, jnp.float32)
        if not interpret:
            value = plgpu.layout_cast(value, family.layout)

        def adds(smem) -> None:
            family.added(value, out_ref, bool(interpret), smem=smem)

        swizzling.run_scoped(adds, family.added_staging(pre.shape))

    return plgpu.kernel(body, out_type=jax.ShapeDtypeStruct(pre.shape, jnp.float32), grid=(1,),
                        grid_names=("sm",), compiler_params=plgpu.CompilerParams(), interpret=interpret)(pre)


@INTERPRETS
def test_a_tiles_adds_through_its_familys_staging_add_each_element_once():
    """Interpreted: a tile's adds into one already holding values through the sm80 family's own staging for
    them, every element its value plus one, and the same kernel compiled for an A100."""
    pre = np.arange(32 * 64, dtype=np.float32).reshape(32, 64)
    np.testing.assert_array_equal(np.asarray(_added(jnp.asarray(pre), interpret=INTERPRETED)), pre + 1)
    lowered_for(functools.partial(_added, interpret=False), (jax.ShapeDtypeStruct(pre.shape, jnp.float32),),
                "sm80").compile()
