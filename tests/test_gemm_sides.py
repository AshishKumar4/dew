"""The GEMM template's side operands by group (`axes.GROUPS`, kernel-templates.md Appendix C row 10): a
bias of each group's own on the epilogue, and a scale of each group's own on the prologue, read at each
tile's group in the template's streams, their outputs and gradients held to check 1; and sides along the
depth, the rows and the columns of a product of no rows (row 7610)."""


import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import generations
from reference_error import assert_as_exact
from test_gemm_template import DEPTH, ROUTED, ROWS, SEEDS, SIZES, WIDTH, _draw, biased_row

from dew.nn.kernels import gemm, generation
from dew.nn.kernels.templates.hooks import Hook, Side


@pytest.mark.parametrize("generation_name", generations("sm80", "sm90"))
def test_a_per_group_side_operand_and_its_gradient_hold_check_1(generation_name):
    """A bias of each group's own, `[G, N]` on the axes `('groups', 'columns')` (an expert's,
    kernel-templates.md §3, Appendix C row 10): the template's output and its gradient through the bias, a
    sum over each group's rows, on par with the program that adds each row its group's bias over the draws
    (check 1), truth in float64, where the side operand's groups axis was refused (row 3642)."""
    sizes = jnp.asarray(SIZES)

    def draw(seed):
        x, w, *_ = _draw(seed)
        rng = np.random.default_rng(seed + 3000)
        return x, w, jnp.asarray(rng.normal(size=(len(SIZES), WIDTH)), jnp.float32)

    def dew(x, w, b):
        def loss(b):
            # The groups axis reaches the hook as rows: each row's tile of its group's bias.
            out = gemm.gemm(x, w, sizes, epilogue=Hook(biased_row, (Side(b, ("groups", "columns")),)),
                            out_dtype=jnp.float32,
                                interpret_on_cpu=True)
            return jnp.sum(out[:ROUTED] ** 2), out
        (_, out), grad = jax.value_and_grad(loss, has_aux=True)(b)
        return out[:ROUTED], grad

    def plain(x, w, b, wide=jnp.float32):
        def loss(b):
            # The matrix in the rows' dtype, as the template multiplies it.
            matrix = w.astype(x.dtype).astype(wide)
            product = jax.lax.ragged_dot(x.astype(wide), matrix, sizes, preferred_element_type=wide)
            out = product + jnp.repeat(b.astype(wide), sizes, axis=0, total_repeat_length=ROWS)
            return jnp.sum(out[:ROUTED] ** 2), out
        (_, out), grad = jax.value_and_grad(loss, has_aux=True)(b)
        return out[:ROUTED], grad

    with generation.assumed(generation_name):
        assert_as_exact(jax.jit(dew), jax.jit(plain), draw, "a per-group bias", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64))


@jax.custom_jvp
def _doubled(b):
    return 2 * b


@jax.custom_jvp
def _tripled(acc):
    return 3 * acc


def _row_and_depth_scaled(x, r, g):
    return x * r[:, None] * g[None, :]


def test_an_amperes_prologue_reads_its_16_bit_side_vectors_whole():
    """A prologue of bf16 side vectors, one over its rows and one over its depth, on an A100's template: its
    launch lowers (row 15309: a bf16 depth vector's slice read from global memory took no whole 32-byte
    sector), and interpreted its value is XLA's exactly over small integers, the side read at fp32 and
    rounded back to its own dtype before the prologue sees it."""
    from kernel_compile import lowered_for

    draw = np.random.default_rng(71)
    x = jnp.asarray(draw.integers(-3, 4, (128, 128)), jnp.bfloat16)
    w = jnp.asarray(draw.integers(-3, 4, (128, 128)), jnp.bfloat16)
    r = jnp.asarray(draw.integers(-2, 3, (128,)), jnp.bfloat16)
    g = jnp.asarray(draw.integers(-2, 3, (128,)), jnp.bfloat16)

    def product(x, w, r, g):
        prologue = Hook(_row_and_depth_scaled, (Side(r, ('rows',)), Side(g, ('depth',))))
        return gemm.gemm(x, w, prologue=prologue, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.chosen(grouped_matmul="mosaic"):
        lowered_for(product, (x, w, r, g), "sm80")
    with generation.assumed("sm80"), generation.chosen(grouped_matmul="xla"):
        expected = jax.jit(product)(x, w, r, g)
    with generation.assumed("sm80"), generation.chosen(grouped_matmul="mosaic"):
        actual = jax.jit(product)(x, w, r, g)
    np.testing.assert_array_equal(np.asarray(actual), np.asarray(expected))


@pytest.mark.parametrize(("kernel", "x64", "capable"), [("cutlass", False, False), ("mosaic", False, True),
                                                        ("mosaic", True, False)],
                         ids=["cutlass", "template", "template under x64"])
def test_epilogue_capable_answers_for_the_epilogue_a_call_hands_it(kernel, x64, capable):
    """`gemm.epilogue_capable` of a real epilogue, a bfloat16 bias's `[1, N]` fp32 side
    (`projections.bias_epilogue`), on abstract operands: CUTLASS named takes no epilogue, the template named
    takes it, and the template named where x64 is enabled refuses the product itself, which answers False
    rather than raising; each reporting nothing."""
    from dew.nn.kernels.projections import bias_epilogue

    rows = jax.ShapeDtypeStruct((ROWS, DEPTH), jnp.bfloat16)
    matrix = jax.ShapeDtypeStruct((DEPTH, WIDTH), jnp.bfloat16)
    hook = bias_epilogue(jnp.zeros((WIDTH,), jnp.bfloat16), WIDTH, jnp.bfloat16)
    with (jax.enable_x64(new_val=x64), generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel),
          generation.routes() as found):
        assert gemm.epilogue_capable(rows, matrix, out_dtype=jnp.bfloat16, epilogue=hook) is capable
    assert not found
