"""The visible grouped epilogue's domain is every logical output row, including the unrouted tail."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side


@pytest.mark.parametrize("target", ["sm90", "sm80"])
@pytest.mark.parametrize("route", ["mosaic", "triton"])
@pytest.mark.parametrize(
    "operand", ["accumulator", "expanded group side", "shared side", "unrouted tail", "tail reads first"]
)
def test_a_grouped_epilogue_and_its_pullback_see_the_whole_product(target, route, operand):
    # Group 1 starts within the first row tile; the 73rd row is outside both groups, not padding in
    # a compiler tile. Its product is zero but the epilogue and its side's derivative still exist. On an
    # A100 too, whose launches plan an epilogue's reduction scratch on a tile: a whole-output epilogue is
    # handed off before any such plan traces it (row 15319).
    m = 73 if operand in ("unrouted tail", "tail reads first") else 72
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
        if operand == "tail reads first":
            return v + v[:1] * s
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
    with generation.assumed(target), generation.chosen(grouped_matmul=route):
        out, back = jax.vjp(routed, x, weights, factor)
        gradients = back(cot)
    np.testing.assert_array_equal(out, want)
    for o, w in zip(gradients, grad(cot), strict=True):
        np.testing.assert_array_equal(o, w)


def test_two_hooks_of_one_call_shape_derive_apart():
    """Two grouped calls of the same operands, their epilogues `a + 1` and `2 a`: each launch's derivation
    reads its own restricted epilogue (`report.derivation_inputs`' identity), never one shared by their
    shapes (row 15311: an unbound hook's key shared a derivation, its scratch or tile the first hook's)."""
    from dew.nn.kernels import grouped_matmul
    from dew.nn.kernels.templates import report

    x = jnp.ones((128, 128), jnp.bfloat16)
    w = jnp.ones((2, 128, 64), x.dtype)
    sizes = jnp.array([64, 64])

    def identity_of(hook):
        def run(x, w):
            return gemm.gemm(x, w, sizes, epilogue=Hook(hook), out_dtype=jnp.float32, interpret_on_cpu=True)

        with grouped_matmul.weighed() as calls:
            jax.jit(run)(x, w)
        call, name = calls[0]
        op, bound = call.bound[name]
        return report.derivation_inputs(op, bound, call.target)[0]

    with generation.assumed('sm90'), generation.chosen(grouped_matmul='mosaic'):
        added, doubled = identity_of(lambda a: a + 1), identity_of(lambda a: 2 * a)
    assert added != doubled
