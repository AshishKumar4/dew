"""A dense GEMM launch's tile against the waves its walk fills: where its derived tile, balanced for a full
wave, leaves multiprocessors idle, the launch prices the smaller tiles that fill them by their walk
(`grouped_matmul._Mosaic._filling`, `pricing.SplitWalk`)."""

import functools

import jax
import jax.numpy as jnp
import pytest

from dew.nn.kernels import generation, grouped_matmul
from dew.nn.kernels.templates import report
from dew.nn.kernels.templates.gemm import pricing, tiling

pytestmark = pytest.mark.kernel


def test_a_call_whose_offers_are_refused_in_turn_runs_each_at_the_width_its_own_tile_takes():
    """A dense product of a width no tile divides (a tiny decoder's head input gradient, 128 x 32 x 96 into
    fp32) on an H100, each tile its derivation offers refused in turn as certification refuses one (a C7514
    serialization or a spill), keeps offering tiles while any holds it: each offer legal for the call, run at
    the width its own tile takes (`_ran`: its last column tile partial where that tile runs one, the width
    padded to its whole tiles elsewhere), so a 128-column tile stepped to after the narrower ones the padded
    call derives is refused pads the width and runs, where the launch had kept the width the padded call's
    64-column tile ran partial and refused it, the call Exhausted (theme 37's compile-ahead red)."""
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    launch = grouped_matmul.MosaicGmm()
    ba = launch.bind(bf16((128, 32)), bf16((1, 96, 32)), jax.ShapeDtypeStruct((1,), jnp.int32),
                     out_dtype="float32", trans_rhs=True, interpret=False, dense=True)
    widths = set()
    with generation.assumed("sm90"), report.refusals():
        target = generation.gpu_target()
        offered = []
        while (tile := launch.remaining(ba)) is not None and tile not in offered:
            offered.append(tile)
            assert launch.legal(ba, tile, target), tile
            width = launch._ran(ba, tile, target)[0].arguments["kernel"].shape[1]
            columns = pricing.tile_columns(tile, pricing.family_of(tile, jnp.bfloat16, target))
            # The call's 96 columns where the tile runs its last one partial, else whole tiles of it.
            assert width in (96, -(-96 // columns) * columns) and columns <= width, (tile, width)
            widths.add(width)
            report.refuse_launch(launch, ba, tile, {launch.KERNEL})
    assert 96 in widths and any(width > 96 for width in widths), (offered, widths)


SPLIT = tiling.Tiles(128, 256, 64, 4, 4, warpgroups=2, splits=2, family="wgmma")
"""The 128 x 256 tile Qwen3.5-4B's 2048 x 2560 x 1024 forward took on a GH200 before theme 38, its depth
split in two over the wave (M-NG-82u: 1.44x XLA's dot)."""


