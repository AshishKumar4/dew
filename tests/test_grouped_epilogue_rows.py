"""The visible grouped epilogue's domain is every logical output row, including the unrouted tail."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side


@pytest.mark.parametrize("route", ["mosaic", "triton"])
@pytest.mark.parametrize(
    "operand", ["accumulator", "expanded group side", "shared side", "unrouted tail"]
)
def test_a_grouped_epilogue_and_its_pullback_see_the_whole_product(route, operand):
    # Group 1 starts within the first row tile; the 73rd row is outside both groups, not padding in
    # a compiler tile. Its product is zero but the epilogue and its side's derivative still exist.
    m = 73 if operand == "unrouted tail" else 72
    x = (1 + jnp.arange(m)[:, None] % 3 + jnp.arange(64)[None, :] % 3).astype(jnp.bfloat16)
    weights = jnp.stack([jnp.eye(64, dtype=x.dtype), 2 * jnp.eye(64, dtype=x.dtype)])
    sizes = jnp.array([7, 65], jnp.int32)
    shared = jnp.arange(64, dtype=jnp.float32) % 4 + 1
    factor = jnp.stack([shared, shared + 3]) if operand == "expanded group side" else shared

    def finish(v, s):
        if operand == "accumulator":
            return v + v[:1] + s
        if operand == "expanded group side":
            return v * s[:1]
        if operand == "shared side":
            return v + v[-1:] * s
        return v + s

    axes = ("groups", "columns") if operand == "expanded group side" else ("columns",)

    def routed(a, b, side):
        return gemm.gemm(
            a,
            b,
            sizes,
            out_dtype=jnp.float32,
            epilogue=Hook(finish, (Side(side, axes),)),
            interpret_on_cpu=True,
        )

    def reference(a, b, side):
        acc = jnp.concatenate(
            [
                a[:7].astype(jnp.float32) @ b[0].astype(jnp.float32),
                a[7:72].astype(jnp.float32) @ b[1].astype(jnp.float32),
                jnp.zeros((m - 72, 64), jnp.float32),
            ]
        )
        s = side
        if operand == "expanded group side":
            s = side[(jnp.arange(m) >= 7).astype(jnp.int32)]
        return finish(acc, s)

    cot = jnp.zeros((m, 64), jnp.float32).at[-1].set((jnp.arange(64) % 3) - 1)
    want, grad = jax.vjp(reference, x, weights, factor)
    with generation.assumed("sm90"), generation.chosen(grouped_matmul=route):
        out, back = jax.vjp(routed, x, weights, factor)
        gradients = back(cot)
    np.testing.assert_array_equal(out, want)
    for o, w in zip(gradients, grad(cot), strict=True):
        np.testing.assert_array_equal(o, w)


@pytest.mark.parametrize("route", ["mosaic", "triton"])
def test_a_proven_shape_dependent_epilogue_remains_in_its_grouped_kernel(route):
    x = jnp.ones((72, 64), jnp.bfloat16)
    w = jnp.stack([jnp.eye(64, dtype=x.dtype)] * 2)

    def epilogue(a, s):
        return a + s if a.shape == (72, 64) else a - s

    def run(a, b, s):
        return gemm.gemm(
            a,
            b,
            jnp.array([7, 65]),
            epilogue=Hook(epilogue, (Side(s, ("groups", "columns")),)),
            out_dtype=jnp.float32,
            interpret_on_cpu=True,
        )

    side = jnp.stack([jnp.ones(64), jnp.full((64,), 5.0)])
    with (
        generation.assumed("sm90"),
        generation.chosen(grouped_matmul=route),
        generation.routes() as routes,
    ):
        y = jax.jit(run)(x, w, side)
    np.testing.assert_array_equal(y, 1 + np.asarray(side)[(np.arange(72) >= 7).astype(np.int32)])
    assert any(r.choice == "grouped_matmul" and r.kernel == route for r in routes), routes
