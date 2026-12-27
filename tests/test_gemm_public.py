"""The GEMM family's value guarantees held through its public entries (`dew.nn.kernels.gemm`), on Rime's
route and on XLA's (`generation.chosen(grouped_matmul=...)`): what each product, kernel gradient and format
computes, whatever launch a route takes. Small integers keep every product and sum exact, each case
bitwise. Off a GPU a call Rime admits runs XLA's portable product (`xla_products.dispatched`), its launch
traced for the planner alone: these flows hold Rime's admission of each call and the entry's meaning there,
and Rime's composites' own values are their witnesses' (tests/test_rime_composites.py)."""

import contextlib
import functools
import itertools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from test_rime_composites import NATIVE_RIME

from dew.nn.kernels import gemm, generation

ROUTES = (pytest.param("rime", marks=NATIVE_RIME), "xla")
"""The routes each flow names: Rime's where the active JAX build lowers its composites (a named Rime refuses
a call it cannot run), and XLA's everywhere."""
DEFAULT = jax.lax.Precision.DEFAULT
"""The products' precision, whatever the run's: Rime's tensor cores sum at it, and small integers keep its
sums exact."""


def _routed(route: str) -> contextlib.ExitStack:
    """A product on `route`, Rime's on a B300 it compiles for (`generation.assumed`), whose composites a CPU
    runs as their decompositions: the planner's verdict and the meaning, not the kernel."""
    stack = contextlib.ExitStack()
    if route == "rime":
        stack.enter_context(generation.assumed("sm103"))
    stack.enter_context(generation.chosen(grouped_matmul=route))
    return stack


def _integers(seed: int, *shape: int) -> jax.Array:
    return jnp.asarray(np.random.default_rng(seed).integers(-2, 3, shape), jnp.bfloat16)


def _grouped(rows: np.ndarray, matrices: np.ndarray, sizes) -> np.ndarray:
    """Each group's rows times its matrix, in float64."""
    starts = np.concatenate([[0], np.cumsum(sizes)])
    return np.concatenate([rows[a:b] @ matrices[g] for g, (a, b) in enumerate(itertools.pairwise(starts))])


def _kernel_gradients(rows: np.ndarray, cotangent: np.ndarray, sizes) -> np.ndarray:
    """Each group's rows transposed times its cotangent, in float64."""
    starts = np.concatenate([[0], np.cumsum(sizes)])
    return np.stack([rows[a:b].T @ cotangent[a:b] for a, b in itertools.pairwise(starts)])


CASES = {
    "uneven groups": (513, 511),
    "an empty group between": (300, 0, 212),
    "one group": (512,),
}
"""The groups a call's rows split into: uneven ones (row 18022's 513 and 511), one empty between two (a group
of no rows writes no output and a zero kernel gradient), and the whole as one."""


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("case", CASES)
def test_a_grouped_product_and_its_kernel_gradient_are_each_groups_own(route, case):
    """A grouped product (`gemm.gemm`) of 128-deep rows into 160 columns, and its kernel gradient
    (`gemm.gemm_t`) into 320, over `CASES[case]`'s groups: each group's rows times its matrix, and each
    group's rows transposed times its cotangent, bitwise."""
    sizes = CASES[case]
    rows, cotangent = _integers(1, sum(sizes), 128), _integers(2, sum(sizes), 320)
    matrices = _integers(3, len(sizes), 128, 160)
    group_sizes = jnp.asarray(sizes, jnp.int32)
    with _routed(route), generation.routes() as found:
        product = gemm.gemm(rows, matrices, group_sizes, out_dtype=jnp.float32, precision=DEFAULT)
        kernel = gemm.gemm_t(rows, cotangent, group_sizes, out_dtype=jnp.float32, precision=DEFAULT)
    # Both calls on the route named, Rime's admitting each: a refused kernel gradient fell back to XLA's under
    # a call naming Rime, which this pins; where a refusal of a named route raises, the call raises first.
    assert {(each.choice, each.kernel) for each in found} == {("grouped_matmul", route)}, found
    wide = [np.asarray(each, np.float64) for each in (rows, matrices, cotangent)]
    np.testing.assert_array_equal(np.asarray(product), _grouped(wide[0], wide[1], sizes))
    np.testing.assert_array_equal(np.asarray(kernel), _kernel_gradients(wide[0], wide[2], sizes))


# Rime's GEMMs take no pair of products yet (`_rime_unfit`), refused rather than dropped: XLA's carries it.
@pytest.mark.parametrize("route", ["xla"])
def test_a_paired_product_and_its_input_gradient_are_each_matrixs_own(route):
    """A product of one set of rows by two matrices side by side (`paired`, a gated MLP's gate and up): each
    output its own matrix's product, and the rows' gradient the sum of both cotangents' products, bitwise."""
    sizes = (200, 56)
    rows = _integers(4, sum(sizes), 64)
    first, second = _integers(5, len(sizes), 64, 96), _integers(6, len(sizes), 64, 96)
    cotangents = _integers(7, sum(sizes), 96), _integers(8, sum(sizes), 96)
    group_sizes = jnp.asarray(sizes, jnp.int32)

    def products(rows):
        return gemm.gemm(rows, first, group_sizes, paired=second, out_dtype=jnp.float32,
                         out_dtypes=(jnp.float32, jnp.float32), precision=DEFAULT)

    with _routed(route):
        outputs, pull = jax.vjp(products, rows)
        (gradient,) = pull(tuple(c.astype(jnp.float32) for c in cotangents))
    wide = np.asarray(rows, np.float64)
    for output, matrix in zip(outputs, (first, second), strict=True):
        np.testing.assert_array_equal(np.asarray(output),
                                      _grouped(wide, np.asarray(matrix, np.float64), sizes))
    want = sum(_grouped(np.asarray(c, np.float64), np.swapaxes(np.asarray(m, np.float64), 1, 2), sizes)
               for c, m in zip(cotangents, (first, second), strict=True))
    np.testing.assert_array_equal(np.asarray(gradient, np.float64), want)


@pytest.mark.parametrize("route", ROUTES)
def test_a_gathered_product_reads_the_rows_its_table_names(route):
    """A product whose rows a table gathers (`gather`, a mixture's tokens in its experts' order): each group
    multiplies the rows the table names, as the gathered rows' plain product, bitwise."""
    sizes = (40, 24)
    tokens = _integers(9, 32, 64)
    table = jnp.asarray(np.random.default_rng(10).integers(0, 32, sum(sizes)), jnp.int32)
    matrices = _integers(11, len(sizes), 64, 48)
    with _routed(route):
        product = gemm.gemm(tokens, matrices, jnp.asarray(sizes, jnp.int32), gather=table,
                            out_dtype=jnp.float32, precision=DEFAULT)
    gathered = np.asarray(tokens, np.float64)[np.asarray(table)]
    np.testing.assert_array_equal(np.asarray(product),
                                  _grouped(gathered, np.asarray(matrices, np.float64), sizes))



def shaped_bias(acc, bias):
    """A bias epilogue that branches on its side's shape: `acc + bias` of one row, else `acc + 2 bias`."""
    return acc + bias.astype(acc.dtype) if bias.shape[0] == 1 else acc + 2 * bias.astype(acc.dtype)


# Rime's element programs say no epilogue broadcast over its outputs yet, refused rather than dropped.
@pytest.mark.parametrize("route", ["xla"])
def test_a_mapped_products_bias_epilogue_keeps_its_hooks_signature(route):
    """A dense product's bias riding its epilogue as a `[1, width]` side (axes `(None, 'columns')`) under a
    map over a batch of calls, its hook branching on its side's shape: the product and both gradients the
    plain sum's, bitwise, the hook reading its side as one call's (row 15221: folded to a groups' side, it
    read another shape)."""
    from dew.nn.kernels.hooks import Hook, Side

    rows, matrix = _integers(31, 3, 64, 128), _integers(32, 128, 64)
    bias = _integers(33, 3, 1, 64).astype(jnp.float32)
    cotangent = _integers(34, 3, 64, 64).astype(jnp.float32)

    def hooked(rows, bias):
        return gemm.gemm(rows, matrix, epilogue=Hook(shaped_bias, (Side(bias, (None, "columns")),)),
                         out_dtype=jnp.float32, precision=DEFAULT)

    def plain(rows, bias):
        return jnp.dot(rows.astype(jnp.float32), matrix.astype(jnp.float32)) + bias

    with _routed(route), jax.numpy_rank_promotion("raise"):
        got, pull = jax.vjp(jax.vmap(hooked), rows, bias)
        gradients = pull(cotangent)
    want, pull_want = jax.vjp(jax.vmap(plain), rows, bias)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    for ours, theirs in zip(gradients, pull_want(cotangent), strict=True):
        np.testing.assert_array_equal(np.asarray(ours, np.float32), np.asarray(theirs, np.float32))



@pytest.mark.parametrize("depth", [96, 0], ids=["a depth", "no depth"])
def test_a_gram_is_its_plain_product_and_symmetric(depth):
    """A Gram (`symmetric.symmetric_gram`, Muon's symmetric product) of 48 rows: its rows' product with their
    transpose, bitwise and so symmetric; of no depth, zeros, which a launch of no steps would leave
    unwritten."""
    from dew.nn.kernels.symmetric import symmetric_gram

    rows = _integers(35, 48, depth)
    gram = np.asarray(symmetric_gram(rows, out_dtype=jnp.float32), np.float64)
    wide = np.asarray(rows, np.float64)
    np.testing.assert_array_equal(gram, wide @ wide.T)



def _normed(x, mean_square, weight):
    """An RMS norm's apply as a prologue: rows scaled by their inverse root, depth by the weight."""
    return (x.astype(jnp.float32) * jax.lax.rsqrt(mean_square)[:, None] * weight[None, :]).astype(x.dtype)


def normed_draw(rows: int, depth: int, width: int, seed: int) -> tuple[jax.Array, ...]:
    """Bf16 rows of `depth`, their mean squares, a depth weight and a bf16 cotangent of `width` columns."""
    rng = np.random.default_rng(seed)
    return (jnp.asarray(rng.normal(size=(rows, depth)), jnp.bfloat16),
            jnp.asarray(rng.uniform(0.5, 2.0, size=(rows,)), jnp.float32),
            jnp.asarray(rng.normal(size=(depth,)), jnp.float32),
            jnp.asarray(rng.normal(size=(rows, width)), jnp.bfloat16))


def normed_plain(sizes_of: tuple[int, ...], x, mean_square, weight, cotangent, wide=jnp.float32) -> jax.Array:
    """Each group's normed rows, rounded to their dtype as a prologue leaves them, transposed times its
    cotangent, in `wide`."""
    formed = (x.astype(wide) * jax.lax.rsqrt(mean_square.astype(wide))[:, None]
              * weight.astype(wide)[None, :]).astype(x.dtype).astype(wide)
    return jnp.stack([formed[end - size:end].T @ cotangent[end - size:end].astype(wide)
                      for size, end in zip(sizes_of, np.cumsum(sizes_of), strict=True)])


@pytest.mark.parametrize("route", ROUTES)
@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
def test_a_kernel_gradient_of_normed_rows_is_the_normed_rows_own(route, grouped):
    """A kernel gradient (`gemm.gemm_t`) of rows an RMS norm's apply forms as its prologue (a `[rows]` mean
    square, a `[depth]` weight), dense and over groups some of which are empty: on par with the normed rows'
    own product (check 1, against float64), on XLA's route whichever route the call names."""
    from reference_error import assert_as_exact

    from dew.nn.kernels.hooks import Hook, Side

    sizes_of = (0, 70, 1, 129, 56, 0) if grouped else (256,)
    sizes = jnp.asarray(sizes_of, jnp.int32) if grouped else None
    rows, depth, width = sum(sizes_of), 128, 128

    def ours(x, mean_square, weight, cotangent):
        prologue = Hook(_normed, (Side(mean_square, ("rows",)), Side(weight, ("depth",))))
        with _routed(route), generation.routes() as found:
            gradient = gemm.gemm_t(x, cotangent, sizes, prologue=prologue, out_dtype=jnp.float32,
                                   precision=DEFAULT)
        # Rime's GEMMs take no prologue on a kernel gradient yet: a call naming Rime hands off to XLA's,
        # the name kept on its route, which this pins until Rime admits it (then its route is Rime's).
        admitted = {(each.kernel, each.forced) for each in found if each.choice == "grouped_matmul"}
        assert admitted == {("xla", route)}, found
        return gradient

    plain = functools.partial(normed_plain, sizes_of)
    assert_as_exact(jax.jit(ours), jax.jit(plain), functools.partial(normed_draw, rows, depth, width),
                    f"a normed kernel gradient, {route}", seeds=8,
                    truth_fn=functools.partial(plain, wide=jnp.float64))


def test_eager_dense_general_xla_decides_grouped_admission_without_transposing_or_allocating():
    """Batched `DenseGeneral` with `grouped_matmul='xla'` decides admission from abstract shapes alone,
    emitting no dead transpose, reshape, or int32 group-count allocation before falling back to XLA."""
    from collections.abc import Mapping

    from jax.core import ShapedArray

    from dew.nn.dense import DenseGeneral

    rng = np.random.default_rng(20616)
    x = jnp.asarray(rng.normal(size=(4, 16, 64)), jnp.bfloat16)
    layer = DenseGeneral(features=(32,), axis=-1, batch_dims=(0,), use_bias=False, dtype=jnp.bfloat16)
    variables = layer.init(jax.random.key(20616), x)

    def call(inp):
        return layer.apply(variables, inp)

    with generation.assumed("sm100"), generation.chosen(grouped_matmul="xla"):
        traced = jax.make_jaxpr(call)(x)
        eager = call(x)

    prims = [eqn.primitive.name for eqn in traced.jaxpr.eqns]
    assert "transpose" not in prims, prims
    assert all(not isinstance(out.aval, ShapedArray) or out.aval.dtype != jnp.int32
               for eqn in traced.jaxpr.eqns for out in eqn.outvars), prims
    params = variables["params"]
    assert isinstance(params, Mapping)
    raw_kernel = params["kernel"]
    assert isinstance(raw_kernel, jax.Array)
    kernel = raw_kernel.astype(jnp.bfloat16)
    ref = jax.lax.dot_general(x, kernel, (((2,), (1,)), ((0,), (0,))),
                              preferred_element_type=jnp.float32).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(eager, np.float32), np.asarray(ref, np.float32))

