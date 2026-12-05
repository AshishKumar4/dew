"""A GEMM over vmapped operands (`gemm.gemm` under `jax.vmap`): its batch dimensions folded into one
launch's groups, its singleton-group sides and named kernel kept, and an unfolded call's named kernel
lowered."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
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
    """A batch of dense products with a mapped `[1, width]` bias side (axes `(None, 'columns')`, a Dense
    layer's bias riding the epilogue), its hook branching on its side's shape: unfolded, the hook called at
    its own signature, so values and every gradient are exactly the batch's own over small integers (row
    15221: folded to a groups' side it read another shape)."""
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


def test_a_vmap_over_rows_and_one_over_a_bias_call_the_hook_at_its_own_rows():
    """A product vmapped over its bias inside and over its rows outside, its epilogue branching on its
    accumulator's rows, the template named, interpreted as a Hopper's: each result its unmapped call's, the
    hook called at the call's own 64 rows alone (row 15226: the outer map folded the batch's rows into 128 and
    took the other branch)."""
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
    """A batch of dense products whose epilogue defines reverse mode alone (a custom_vjp identity, its
    pullback `acc * dy`), the gradient of their sum: each row's `(x w) w^T`, exactly (small integers), on
    XLA's route and fused into the template's epilogue (`fuser.fuse`), where the batch traced its forward
    derivative for its output's type and refused the hook (row 15230)."""
    rng = np.random.default_rng(15230)
    x = jnp.asarray(rng.integers(-2, 3, size=(3, 128, 64)), jnp.float32)
    w = jnp.asarray(rng.integers(-2, 3, size=(64, 128)), jnp.float32)

    def one(rows):
        if fused:
            return _reverse_only(fused_gemm.fusible_gemm(rows, w, interpret_on_cpu=True))
        return gemm.gemm(rows, w, epilogue=Hook(_reverse_only), out_dtype=jnp.float32, interpret_on_cpu=True)

    mapped = jax.vmap(fuser.fuse(one) if fused else one)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul=route):
        got = jax.grad(lambda x: jnp.sum(mapped(x)))(x)
    weights = np.asarray(w, np.float64)
    want = np.asarray(x, np.float64) @ weights @ weights.T
    np.testing.assert_array_equal(np.asarray(got, np.float64), want)
