"""`gemm.gemm` under `jax.vmap`: batch dimensions folded into one launch's groups, singleton-group
sides and named kernel kept, an unfolded call's named kernel lowered."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU
from jax.experimental.pallas import fuser

from dew.nn.kernels import fused_gemm, gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side


def _bias_hooked(w, epilogue, x, bias):
    """`x @ w` in float32, `epilogue` adding a `[1, width]` bias side, the template interpreted on a CPU."""
    return gemm.gemm(x, w, epilogue=Hook(epilogue, (Side(bias, (None, "columns")),)), out_dtype=jnp.float32,
                     interpret_on_cpu=True)


def _shaped_bias(acc, b):
    """A bias epilogue branching on its side's shape: `acc + b` for a `[1, width]` side, `acc + 2 b` else."""
    return acc + b.astype(acc.dtype) if b.shape[0] == 1 else acc + 2 * b.astype(acc.dtype)


def test_a_vmapped_dense_products_bias_epilogue_keeps_its_hooks_signature():
    """A Dense layer's bias riding the epilogue as a mapped `[1, width]` side (axes `(None, 'columns')`),
    its hook branching on its side's shape (row 15221: folded to a groups' side it read another shape)."""
    draw = np.random.default_rng(31)
    x = jnp.asarray(draw.integers(-3, 4, (3, 64, 128)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (128, 64)), jnp.bfloat16)
    bias = jnp.asarray(draw.integers(-3, 4, (3, 1, 64)), jnp.float32)
    dy = jnp.asarray(draw.integers(-3, 4, (3, 64, 64)), jnp.float32)

    hooked = functools.partial(_bias_hooked, w, _shaped_bias)

    def plain(x, bias):
        return jnp.dot(x.astype(jnp.float32), w.astype(jnp.float32)) + bias

    # The template's launch interpreted as a Hopper's, a call a batch element, under strict rank promotion.
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), \
            jax.numpy_rank_promotion("raise"):
        got, pull = jax.vjp(jax.vmap(hooked), x, bias)
        grads = pull(dy)
    want, pull_want = jax.vjp(jax.vmap(plain), x, bias)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    for g_, w_ in zip(grads, pull_want(dy), strict=True):
        np.testing.assert_array_equal(np.asarray(g_, np.float32), np.asarray(w_, np.float32))


def _rows_shaped(acc, b):
    """An epilogue branching on its accumulator's rows: `acc + b` at 64 rows, `acc + 2 b` at any other."""
    return acc + b if acc.shape[0] == 64 else acc + 2 * b


@COMPILES_ON_CPU
@pytest.mark.parametrize("extent_dependent", [False, True])
def test_a_mapped_widening_keeps_the_prior_sum_in_the_last_launch(extent_dependent):
    from kernel_compile import lowered_for

    from dew.nn.kernels.lowered import kernel_launches

    def run(x, w):
        finish = Hook(lambda acc: acc * acc.shape[0]) if extent_dependent else Hook()
        return gemm.gemm(x, w, compute=jnp.float32, out_dtype=jnp.float32,
                         precision=jax.lax.Precision.HIGHEST, epilogue=finish,
                         stages=(generation.Choice.GEMM_PROLOGUE,))

    rows = jax.ShapeDtypeStruct((2, 128, 256), jnp.bfloat16)
    weights = jax.ShapeDtypeStruct((2, 256, 128), jnp.float32)
    with generation.chosen(gemm_prologue="fused"):
        calls = kernel_launches(lowered_for(jax.vmap(run), (rows, weights), "sm90"))
    # The prior follows the batch rows. Only an extent-dependent final
    # consumer needs separate launches for the two original batches.
    def reads_prior(rows):
        prior = ((rows, 128), "f32")
        return sum(n for c, n in calls if prior in c.signature[0] and prior in c.signature[1])

    assert reads_prior(256) == (1 if extent_dependent else 2)
    assert reads_prior(128) == (2 if extent_dependent else 0)


def test_a_vmap_over_rows_and_one_over_a_bias_call_the_hook_at_its_own_rows():
    """`_rows_shaped`'s epilogue branching on its accumulator's rows (row 15226: the outer map
    folded the batch's rows into 128 and took the other branch)."""
    draw = np.random.default_rng(41)
    x = jnp.asarray(draw.integers(-3, 4, (2, 64, 128)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (128, 64)), jnp.bfloat16)
    bias = jnp.asarray(draw.integers(-3, 4, (3, 1, 64)), jnp.float32)

    hooked = functools.partial(_bias_hooked, w, _rows_shaped)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        nested = jax.vmap(jax.vmap(hooked, in_axes=(None, 0)), in_axes=(0, None))(x, bias)
        each = jnp.stack([jnp.stack([hooked(x[i], bias[j]) for j in range(3)]) for i in range(2)])
    np.testing.assert_array_equal(np.asarray(nested), np.asarray(each))


@jax.custom_vjp
def _reverse_only(acc):
    """An identity epilogue that defines reverse mode alone: its pullback `acc * dy`, no forward mode."""
    return acc


_reverse_only.defvjp(lambda acc: (acc, acc), lambda acc, dy: (acc * dy,))


@pytest.mark.parametrize(("route", "fused"), [("xla", False), ("mosaic", True)], ids=["portable", "fused"])
def test_a_vmapped_products_reverse_only_epilogue_takes_its_own_pullback(route, fused):
    """`Hook` and `fuser.fuse` epilogues, `_reverse_only` a custom_vjp identity: the batch traced
    its forward derivative for its output's type and refused the hook (row 15230)."""
    rng = np.random.default_rng(15230)
    x = jnp.asarray(rng.integers(-2, 3, size=(3, 128, 64)), jnp.float32)
    w = jnp.asarray(rng.integers(-2, 3, size=(64, 128)), jnp.float32)

    def one(rows):
        if fused:
            return _reverse_only(fused_gemm.product(rows, w, out_dtype=jnp.float32, interpret_on_cpu=True))
        return gemm.gemm(rows, w, epilogue=Hook(_reverse_only), out_dtype=jnp.float32, interpret_on_cpu=True)

    mapped = jax.vmap(fuser.fuse(one) if fused else one)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul=route):
        got = jax.grad(lambda x: jnp.sum(mapped(x)))(x)
    weights = np.asarray(w, np.float64)
    want = np.asarray(x, np.float64) @ weights @ weights.T
    np.testing.assert_array_equal(np.asarray(got, np.float64), want)
