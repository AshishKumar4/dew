"""A dense GEMM launch's tile against the waves its walk fills: where its derived tile, balanced for a full
wave, leaves multiprocessors idle, the launch prices the smaller tiles that fill them by their walk
(`grouped_matmul._Mosaic._filling`, `pricing.SplitWalk`)."""

import functools

import jax
import jax.numpy as jnp
import pytest

from dew.nn.kernels import generation, grouped_matmul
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
