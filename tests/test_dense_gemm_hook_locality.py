"""A dense tiled hook sees the logical product, including when its feature axis spans many tiles."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import gemm, generation, grouped_matmul, tuning
from dew.nn.kernels.templates.gemm.tiling import Tiles
from dew.nn.kernels.templates.hooks import Hook


@pytest.mark.parametrize("route", ["mosaic", "triton"])
def test_a_split_feature_reduction_sees_every_column(route):
    # Every output column is distinct, and the row maximum lies in the final column tile.
    x = jnp.ones((192, 64), jnp.bfloat16)
    w = jnp.zeros((64, 384), jnp.bfloat16).at[0].set(jnp.arange(384, dtype=jnp.float32))

    def run(x, w):
        def centred(acc):
            return acc - acc.max(axis=1, keepdims=True)

        return gemm.gemm(x, w, None, out_dtype=jnp.float32, epilogue=Hook(centred), interpret_on_cpu=True)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul=route):
        got = jax.jit(run)(x, w)
    truth = np.asarray(w[0], np.float32)
    np.testing.assert_array_equal(got, np.broadcast_to(truth - truth.max(), got.shape))


def _centred(x, w):
    return gemm.gemm(x, w, None, out_dtype=jnp.float32, interpret_on_cpu=True,
                     epilogue=Hook(lambda acc: acc - acc.max(axis=1, keepdims=True)))


def test_a_covered_feature_reduction_stays_in_the_dense_launch():
    x = jnp.ones((128, 64), jnp.bfloat16)
    w = jnp.zeros((64, 128), jnp.bfloat16).at[0].set(jnp.arange(128, dtype=jnp.float32))
    tile = Tiles(64, 128, 64, 2, 1, warpgroups=1, family="wgmma")


    with (
        generation.assumed("sm90"),
        generation.chosen(grouped_matmul="mosaic"),
        tuning.pinned({grouped_matmul.MosaicGmm: tile}),
        generation.routes() as routes,
    ):
        got = jax.jit(_centred)(x, w)
    truth = np.asarray(w[0], np.float32)
    np.testing.assert_array_equal(got, np.broadcast_to(truth - truth.max(), got.shape))
    assert any(r.choice == "grouped_matmul" and r.kernel == "mosaic" for r in routes), routes


def test_a_block_quantizers_cross_row_activation_uses_the_whole_projection():
    from dew.nn.kernels.templates.gemm import quantized

    rows, depth, width = 256, 128, 384
    codes = jnp.broadcast_to((1 + jnp.arange(rows) % 3)[:, None], (rows, depth)).astype(jnp.float8_e4m3fn)
    matrix = jnp.ones((1, width, depth), jnp.float8_e4m3fn)
    rs, cs = jnp.ones((1, rows), jnp.float32), jnp.ones((1, 1, 3), jnp.float32)

    def run(x, w, scales=cs):
        hook = quantized.blockwise_fp8_epilogue(lambda values: values - values[:1], jnp.bfloat16)
        return gemm.blockwise_fp8_finished(
            x,
            w,
            jnp.asarray([rows], jnp.int32),
            rs,
            scales,
            epilogue=Hook(hook),
            out_dtypes=(jnp.bfloat16, jnp.uint8, jnp.float32),
            out_forms=(None, None, (128, True)),
            dense=True,
            interpret_on_cpu=True,
        )

    with generation.assumed("sm90"), generation.chosen(blockwise_fp8="xla"):
        expected = jax.jit(run)(codes, matrix)
    with (
        generation.assumed("sm90"),
        generation.chosen(blockwise_fp8="mosaic"),
        generation.routes() as routes,
    ):
        actual = jax.jit(run)(codes, matrix)
    for a, b in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(a, b)
    assert any(r.choice == "blockwise_fp8" and r.kernel == "xla" for r in routes), routes
    # Width 384 / six scales = 64 columns per scale. No tile is planned for this unsupported
    # scale granularity, independently of the activation's nonlocality. Do not hide the refusal.
    from dew.nn.kernels.selection import KernelRefused
    with generation.assumed('sm90'), generation.chosen(blockwise_fp8='mosaic'), pytest.raises(KernelRefused):
        jax.jit(run)(codes, matrix, jnp.ones((1,1,6),jnp.float32))


def test_a_covered_reduction_and_its_split_backward_match_the_whole_step():
    # A single winning column per row makes the max derivative unambiguous. The same hook belongs
    # to its forward on one tile and to full-array differentiation where its backward cannot fuse.
    x = (jnp.arange(128 * 64).reshape(128, 64) % 3 + 1).astype(jnp.bfloat16)
    w = jnp.broadcast_to(jnp.arange(128, dtype=jnp.bfloat16), (64, 128))

    def bare(a, b):
        y = a.astype(jnp.float32) @ b.astype(jnp.float32)
        return y - y.max(axis=1, keepdims=True)


    dy = jnp.arange(128)[None, :] % 3 - 1
    dy = jnp.broadcast_to(dy, (128, 128)).astype(jnp.float32)
    expected, back = jax.vjp(bare, x, w)
    want = back(dy)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        value, pull = jax.vjp(_centred, x, w)
        gradients = pull(dy)
    np.testing.assert_array_equal(value, expected)
    for a, b in zip(gradients, want, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize('reduce_bias',[False, True],ids=['broadcast','reduced broadcast'])
def test_an_invariant_column_bias_has_the_issued_rows_but_its_own_values(reduce_bias):
    from dew.nn.kernels.templates.hooks import Side

    x = jnp.ones((128,64), jnp.bfloat16)
    w = jnp.broadcast_to(jnp.arange(128,dtype=x.dtype), (64,128))
    b = jnp.arange(128,dtype=jnp.float32)
    tile = Tiles(64,128,64,2,1,warpgroups=1,family='wgmma')
    def biased(acc, columns):
        repeated = jnp.broadcast_to(columns, acc.shape)
        bias = repeated.sum(axis=1, keepdims=True) if reduce_bias else repeated
        return acc - acc.max(axis=1, keepdims=True) + bias
    def run(x,w,b):
        return gemm.gemm(x,w,None,epilogue=Hook(biased,(Side(b,('columns',)),)),out_dtype=jnp.float32,
                         interpret_on_cpu=True)
    with (generation.assumed('sm90'), generation.chosen(grouped_matmul='mosaic'),
          tuning.pinned({grouped_matmul.MosaicGmm:tile}),generation.routes() as routes):
        out=jax.jit(run)(x,w,b)
    plain=np.asarray(x,np.float32) @ np.asarray(w,np.float32)
    shift = np.asarray(b).sum() if reduce_bias else np.asarray(b)[None,:]
    np.testing.assert_array_equal(out,plain-plain.max(1,keepdims=True)+shift)
    assert any(r.choice=='grouped_matmul' and r.kernel=='mosaic' for r in routes),routes


def test_padding_the_depth_does_not_extend_the_domain_of_a_dense_prologue():
    x = jnp.broadcast_to(jnp.arange(63,dtype=jnp.bfloat16), (128,63))
    w = jnp.ones((63,128),dtype=x.dtype)
    def normalized(a):
        return a-a.mean(axis=1,keepdims=True)
    def run(a,b):
        return gemm.gemm(a,b,None,prologue=Hook(normalized),out_dtype=jnp.float32,interpret_on_cpu=True)
    with generation.assumed('sm90'),generation.chosen(grouped_matmul='mosaic'):
        got=jax.jit(run)(x,w)
    plain=normalized(x).astype(jnp.float32) @ w.astype(jnp.float32)
    np.testing.assert_array_equal(got,plain)
