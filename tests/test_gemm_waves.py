"""A dense GEMM launch's tile against the waves its walk fills: where its derived tile, balanced for a full
wave, leaves multiprocessors idle, the launch prices the smaller tiles that fill them by their walk
(`grouped_matmul._Mosaic._filling`, `pricing.SplitWalk`)."""

import functools

import jax
import jax.numpy as jnp
import pytest

from dew.nn.kernels import generation, grouped_matmul
from dew.nn.kernels.templates import report
from dew.nn.kernels.templates.gemm import pricing
from dew.nn.kernels.templates.gemm.hooks import NO_HOOKS, Hooks

pytestmark = pytest.mark.kernel


@pytest.mark.parametrize(("role", "extents"), [
    ("forward", (2048, 2560, 1024)), ("converted forward", (2048, 2560, 1024)),
    ("forward", (4096, 1024, 256)), ("kernel gradient", (4096, 1024, 256))])
def test_a_dense_walk_leaving_multiprocessors_idle_prices_legal_tiles_that_load_them_less(role, extents):
    """A dense product whose derived tile, balanced for a full wave, leaves an H100's multiprocessors idle
    (M-AL-7c's narrow and K-wide products: Qwen3.5-4B's 2048 x 2560 x 1024 at 0.48 of a wave, 1.71x XLA's
    dot, a hybrid LM's 4096 x 1024 x 256 at 0.24, 2.18x; `pricing.SplitWalk.idles`) prices smaller tiles
    beside it (`_filling`), a fused epilogue's and a kernel gradient's alike, each legal and loading its
    busiest multiprocessor with fewer products than the derived tile; an A100's, whose mma.sync products
    complete one at a time, none (M-FS-36). Which one runs faster is the GPU's to measure (M-NG-82)."""
    rows, depth, width = extents
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    one = jax.ShapeDtypeStruct((1,), jnp.int32)
    for name, found in (("sm90", True), ("sm80", False)):
        with generation.assumed(name):
            target = generation.gpu_target()
            if role == "kernel gradient":
                launch = grouped_matmul.MosaicTgmm()
                ba = launch.bind(bf16((rows, depth)), bf16((rows, width)), one, out_dtype="float32",
                                 interpret=False, dense=True)
                derived = launch._split_tile(ba, target)

                def completed(admits, launch=launch, ba=ba, target=target):
                    return launch._split_tile(ba, target, admits)
            else:
                launch = grouped_matmul.MosaicGmm()
                hooks = (Hooks(epilogue=lambda acc: acc.astype(jnp.bfloat16)) if role == "converted forward"
                         else NO_HOOKS)
                ba = launch.bind(bf16((rows, depth)), bf16((1, depth, width)), one, out_dtype="bfloat16",
                                 trans_rhs=False, interpret=False, dense=True, hooks=hooks)
                derived = launch._decode_split(ba, launch._derived(ba, target), target)

                def completed(admits, launch=launch, ba=ba, target=target):
                    return launch._decode_split(ba, launch._derived(ba, target, admits), target)
            assert derived is not None
            smaller = launch._filling(ba, target, derived, completed)
            assert bool(smaller) == found, (name, derived, smaller)
            for tile in smaller:
                assert launch.legal(ba, tile, target), tile
                assert launch._busiest(ba, tile, target)[0] < launch._busiest(ba, derived, target)[0], tile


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
