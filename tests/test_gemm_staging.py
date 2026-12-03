"""A GEMM tile's stated output staging (`tiling.Tiles.staging`, row 5634): the chunks and buffers a launch
stages its output in, admitted where they hold the issuer's atoms and whole TMA stores in the output's
dtypes, narrowed with a chained replay, refused by the launches that stage at their family's own."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import generation, grouped_matmul
from dew.nn.kernels.templates.gemm import quantized, tiling
from dew.nn.kernels.templates.gemm.hooks import Hooks


@pytest.mark.parametrize(("rows", "taken"), [(136, False), (128, True), (127, True)])
def test_a_pinned_one_column_chunk_of_a_transposed_output_is_refused_where_a_share_runs_past_the_rows(
        rows, taken):
    """A dense product storing its fp32 block maxima transposed beside its bf16 tile (`Form(32, transposed)`:
    one stored column a 32-column block), pinned at 32-column chunks on an H100 (one stored column each, a
    contiguous run a 64-row share), is refused at its candidate over 136 rows, whose last share would run its
    rows into the next column, before its route is chosen; over 128 rows every share ends at the rows' end
    and the pin is taken, as over 127, which the launch allocates as 128 (`row_tiles.output_rows`; row
    14312: refused only at its lowering before)."""
    launch = grouped_matmul.MosaicGmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    hooks = Hooks(epilogue=lambda acc: (acc.astype(jnp.bfloat16), acc),
                  out_dtypes=(jnp.bfloat16, jnp.float32),
                  out_forms=(None, quantized.Form(32, transposed=True)))
    ba = launch.bind(bf16((rows, 256)), bf16((1, 256, 128)), jax.ShapeDtypeStruct((1,), jnp.int32),
                     out_dtype="bfloat16", trans_rhs=False, interpret=False, dense=True, hooks=hooks)
    tile = tiling.Tiles(128, 128, 64, 4, 1, warpgroups=2, family="wgmma", staging=(32, 2))
    with generation.assumed("sm90"):
        assert launch.candidate(ba, tile, generation.gpu_target()) == taken


def test_a_gmms_epilogue_side_tile_is_copied_before_its_walk_and_its_value_is_the_sides():
    """An H100's `gmm` whose epilogue adds a side operand copies each tile's side tile before its walk
    (`Family.loading`, from `issue`) and awaits it in its epilogue: the side's copy precedes the walk's
    first product in the kernel's program, read in program order (each equation, then the programs within
    it), its latency under the walk (M-NG-48d: a GH200's gated down dX spent 65% of its samples awaiting side
    tiles loaded after its walk); interpreted, its value the product plus the side."""
    from jax.extend import core as jcore

    from dew.nn.kernels.templates.gemm import mosaic_gpu

    def ordered(jaxpr):
        for eqn in jaxpr.eqns:
            yield eqn
            for value in eqn.params.values():
                for each in value if isinstance(value, (tuple, list)) else (value,):
                    if isinstance(each, (jcore.Jaxpr, jcore.ClosedJaxpr)):
                        yield from ordered(getattr(each, "jaxpr", each))

    # Small integers: every product and sum exact, so the value is the product plus the side to the bit.
    rng = np.random.default_rng(14443)
    x = jnp.asarray(rng.integers(-2, 3, size=(256, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.integers(-2, 3, size=(1, 128, 192)), jnp.bfloat16)
    side = jnp.asarray(rng.integers(-4, 5, size=(256, 192)), jnp.float32)
    tile = tiling.Tiles(128, 64, 64, 2, 1, warpgroups=1, family="wgmma")

    def added(x, w, side):
        return mosaic_gpu.gmm(x, w, jnp.asarray([256], jnp.int32), tiles=tile, transpose_rhs=False,
                              out_dtype=jnp.float32, multiprocessors=2, dense=True, interpret=True,
                              epilogue=lambda acc, s: acc + s, epilogue_operands=(side,),
                              epilogue_axes=(("rows", "columns"),))

    with generation.assumed("sm90"):
        program = jax.make_jaxpr(added)(x, w, side)
        # An operand's shape, a ref's (the side in global memory) or an array's.
        names = [(eqn.primitive.name, getattr(eqn.invars[0].aval, "shape", None) if eqn.invars else None)
                 for eqn in ordered(program.jaxpr)]
        copied = [at for at, (name, shape) in enumerate(names)
                  if name == "copy_gmem_to_smem" and shape == side.shape]
        # The walk's products: an interpreted wgmma bundle's a dot, a compiled one's a wgmma.
        products = [at for at, (name, _) in enumerate(names) if name in ("wgmma", "dot_general")]
        assert copied and products and copied[0] < products[0], (copied[:3], products[:3])
        got = added(x, w, side)
    want = jnp.dot(x.astype(jnp.float32), w[0].astype(jnp.float32)) + side
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
