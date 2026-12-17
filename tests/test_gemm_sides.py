"""The GEMM template's per-group side operands (`axes.GROUPS`, kernel-templates.md Appendix C row 10):
epilogue bias and prologue scale read at each tile's group; sides of a zero-row product (row 7610)."""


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
    """`Side` on `('groups', 'columns')`, an expert's bias (kernel-templates.md §3, Appendix C row 10),
    its gradient a sum over each group's rows; the side operand's groups axis was refused (row 3642)."""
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


@_doubled.defjvp
def _doubled_jvp(primals, tangents):
    (b,), (db,) = primals, tangents
    return 2 * b, 2 * db


@jax.custom_jvp
def _tripled(acc):
    return 3 * acc


@_tripled.defjvp
def _tripled_jvp(primals, tangents):
    (acc,), (d_acc,) = primals, tangents
    return 3 * acc, 3 * d_acc


def _row_and_depth_scaled(x, r, g):
    return x * r[:, None] * g[None, :]


def test_an_amperes_prologue_reads_its_16_bit_side_vectors_whole():
    """`gemm.gemm`'s prologue `Side` (row 15309: a bf16 depth vector's slice from global memory took no
    whole 32-byte sector); each side read at fp32, rounded to its own dtype before the prologue sees it."""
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
    """`gemm.epilogue_capable` over `projections.bias_epilogue`'s `[1, N]` fp32 side: CUTLASS takes none,
    the template takes it, and the template under x64 refuses the product itself: False, not a raise."""
    from dew.nn.kernels.projections import bias_epilogue

    rows = jax.ShapeDtypeStruct((ROWS, DEPTH), jnp.bfloat16)
    matrix = jax.ShapeDtypeStruct((DEPTH, WIDTH), jnp.bfloat16)
    hook = bias_epilogue(jnp.zeros((WIDTH,), jnp.bfloat16), WIDTH, jnp.bfloat16)
    with (jax.enable_x64(new_val=x64), generation.assumed("sm90"), generation.chosen(grouped_matmul=kernel),
          generation.routes() as found):
        assert gemm.epilogue_capable(rows, matrix, out_dtype=jnp.bfloat16, epilogue=hook) is capable
    assert not found


SIDE_EPILOGUES = {
    "summed over its rows": (lambda acc, b: acc + b.sum(axis=0), 2.0),
    "branching on its shape": (lambda acc, b: acc + b if b.shape[0] == 1 else acc + 2 * b, 2.0),
    "of a custom derivative": (lambda acc, b: acc + _doubled(b), 4.0),
}
"""Epilogues of a `[1, width]` side: spread to every row, its sum took every row's copy (row 15193),
a re-call with it spread to every row took the other shape branch (row 15207); a staged replay of
`jax.custom_jvp` bound its equations without their parameters (row 15222)."""


@pytest.mark.parametrize("epilogue", SIDE_EPILOGUES)
def test_a_side_an_epilogue_reads_keeps_its_own_gradient(epilogue):
    """`SIDE_EPILOGUES`: the reverse pass differentiates the program its forward ran, by JAX at the
    hook's own signature, the side never given it at another shape; each column's cotangents read once."""
    read, expected = SIDE_EPILOGUES[epilogue]
    x = jnp.ones((2, 8), jnp.float32)
    w = jnp.ones((8, 4), jnp.float32)
    bias = jnp.zeros((1, 4), jnp.float32)

    def hooked(bias):
        return gemm.gemm(x, w, epilogue=Hook(read, (Side(bias, (None, 'columns')),)), out_dtype=jnp.float32)

    (got,) = jax.vjp(hooked, bias)[1](jnp.ones((2, 4), jnp.float32))
    np.testing.assert_array_equal(np.asarray(got), np.full((1, 4), expected, np.float32))


def test_an_epilogue_of_a_custom_derivative_on_its_accumulator_differentiates_both_paths():
    """`jax.custom_jvp` (`_tripled`) on the epilogue's accumulator: the rows' and matrix's gradients
    through the accumulator's path, the side's through its own (row 15227)."""
    draw = np.random.default_rng(43)
    x = jnp.asarray(draw.integers(-3, 4, (64, 32)), jnp.float32)
    w = jnp.asarray(draw.integers(-3, 4, (32, 16)), jnp.float32)
    bias = jnp.asarray(draw.integers(-3, 4, (1, 16)), jnp.float32)
    dy = jnp.asarray(draw.integers(-3, 4, (64, 16)), jnp.float32)

    def hooked(x, w, bias):
        epilogue = Hook(lambda acc, b: _tripled(acc) + b, (Side(bias, (None, 'columns')),))
        return gemm.gemm(x, w, epilogue=epilogue, out_dtype=jnp.float32)

    def plain(x, w, bias):
        return 3 * (x @ w) + bias

    got = jax.vjp(hooked, x, w, bias)[1](dy)
    want = jax.vjp(plain, x, w, bias)[1](dy)
    for each, expected in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(each), np.asarray(expected))


@pytest.mark.parametrize(("width", "saved"), [(2048, False), (128, False), (2048, True)])
def test_a_hoppers_hyper_connection_read_runs_one_launch_reading_each_stream_where_it_lies(width, saved):
    """A four-stream hyper-connection's read (`test_gemm_tcgen05._streams_read`, row 16710) lowered for an
    H100: one Mosaic GPU launch, its epilogue reading each stream's tile beside the gates' runs split where
    their registers lie (`wide.split`), each tile's copy at an origin stated a multiple of its width
    (`axes.run_columns`), where Mosaic's layout inference found no layout for a copy of unknown alignment
    and the read ran XLA's program, its gates' `[rows, 4 * width]` product written and read back; at a
    4B's width and at one tile's; its rounded product saved beside its read too (`saved`, a gated site's,
    `wide.Narrowed.saved`)."""
    from kernel_compile import lowered_for
    from test_gemm_tcgen05 import _streams_read

    from dew.nn.kernels.lowered import kernel_calls

    product, shapes = _streams_read(rows=4096, width=width, saved=saved)
    with generation.assumed("sm90"):
        lowered = lowered_for(product, shapes, "sm90")
    assert [call.kind for call in kernel_calls(lowered, unrun=True)] == ["mosaic_gpu"]


@pytest.mark.parametrize("grouped", [False, True], ids=["dense", "grouped"])
def test_a_products_hooked_pullback_forms_its_rows_cotangents_consumers_in_its_input_gradient(monkeypatch,
                                                                                             grouped):
    """A product's bound launch states its pullback hooked (`Realization.hooked`), as the algebra pass calls
    it where its rows' cotangent's consumers are entrywise (another contribution added, a row scaled): their
    outputs formed as its input gradient's epilogue (`hooks.RowsCotangent`, an sm90 launch interpreted), its
    sides laid by the cotangent's dimensions they span (a tile, a value a row), the cotangent it hands them
    its own rounded to the rows' dtype, the product's within its fp32 sums' reassociation, the pullback's
    other results bitwise its own; a side spanning no dimensions of the cotangent in order refused
    (`KernelRefused`), the consumers left to run as written."""
    from dew.nn.kernels import selection

    bf16, f32 = jnp.bfloat16, jnp.float32
    keys = jax.random.split(jax.random.key(16062), 5)
    rows, depth, width = 256, 128, 192
    x, other = (jax.random.normal(key, (rows, depth), bf16) for key in keys[:2])
    shape = (2, depth, width) if grouped else (depth, width)
    w = (jax.random.normal(keys[2], shape) / depth ** 0.5).astype(bf16)
    dy = jax.random.normal(keys[3], (rows, width), bf16)
    scale = jax.random.normal(keys[4], (rows,), f32)
    sizes = np.array([128, 128], np.int32) if grouped else None
    bound, calls = gemm.bind, []

    def binding(statement, realization):
        made = bound(statement, realization)

        def call(*operands):
            calls.append((realization, operands))
            return made(*operands)
        return call

    monkeypatch.setattr(gemm, "bind", binding)
    with generation.assumed("sm90"):
        gemm.gemm(x, w, sizes, out_dtype=bf16, interpret_on_cpu=True)
        ((realization, operands),) = calls
        _, saved = realization.forward(*operands)
        pulled = realization.pulled(saved, operands, dy, (0, 1))

        def consumers(dx, other, scale):
            return ((dx.astype(f32) + other.astype(f32) * scale[:, None]).astype(bf16),)

        (fused,), rest = realization.hooked(saved, operands, dy, (0, 1), stored_as=("bfloat16",),
                                            hook=Hook(consumers, (Side(other, (0, 1)), Side(scale, (0,)))))
        with pytest.raises(selection.KernelRefused):
            realization.hooked(saved, operands, dy, (0, 1), stored_as=("bfloat16",),
                               hook=Hook(consumers, (Side(other.T, (1, 0)), Side(scale, (0,)))))
    (want,) = consumers(pulled[0], other, scale)
    # One bf16 ulp of the consumers' sum where the input gradient's fp32 sums reassociate.
    assert np.all(np.abs(np.asarray(fused, np.float64) - np.asarray(want, np.float64))
                  <= np.abs(np.asarray(want, np.float64)) * 2.0 ** -7 + 2.0 ** -20), np.asarray(fused - want)
    for got, own in zip(rest, pulled[1:], strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(own))
