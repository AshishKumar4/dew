"""`mosaic_gpu.partial_runs` on TMA families (rows of whole 16 bytes, row 5299): loads past the call
zero-filled, stores dropped; elsewhere zero-padded to tiles (`grouped_matmul._Mosaic._aligned`)."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np
from generation_support import COMPILES_ON_CPU

from dew.nn.kernels import gemm, generation

WIDTHS = [(96, 100), (200, 72)]
"""Depths and widths no tile of any family divides: on a TMA family 96 x 100's depth runs partial and its
width padded (a 100-wide bf16 row is 200 bytes), 200 x 72's both partial (rows of 400 and 144 bytes)."""


def unaligned_widths_run_on_the_template(widths: list, *, interpret: bool) -> None:
    """Shapes and row groups no tile divides, one group empty, entries -1, 0, 1 so every sum is exact;
    TMA tails partial (`mosaic_gpu.partial_runs`), else padded (`grouped_matmul._Mosaic._aligned`)."""
    from reference_error import ahead_arm

    calls, inputs = {}, []
    for depth, width in widths:
        each, operands = _unaligned_calls(depth, width, interpret=interpret)
        calls.update({name: (call, len(inputs), expected) for name, (call, expected) in each.items()})
        inputs.append(operands)

    def products(*flat):
        return tuple(call(*flat[3 * at:3 * at + 3]) for call, at, _ in calls.values())

    label = "unaligned widths " + ", ".join(f"{depth}x{width}" for depth, width in widths)
    with generation.chosen(grouped_matmul="mosaic"), generation.routes() as routes:
        got = ahead_arm(jax.jit(products), label)(*(array for operands in inputs for array in operands))
    launched = [route.kernel for route in routes if route.choice == "grouped_matmul"]
    assert len(launched) >= len(calls) and set(launched) == {"mosaic"}, launched
    for (name, (_, _, expected)), value in zip(calls.items(), got, strict=True):
        np.testing.assert_array_equal(np.asarray(value, np.float32), expected, err_msg=name)


def _unaligned_calls(depth: int, width: int, *, interpret: bool) -> tuple[dict, tuple]:
    """`unaligned_widths_run_on_the_template`'s calls at a depth and width, each with numpy's product,
    and the operands: NumPy's, as a site's draws are (a GPU tier's prepare computes on no device)."""
    sizes = [70, 0, 129, 57]
    starts = np.cumsum([0, *sizes])
    rng = np.random.default_rng(4)
    x, w, dy = (rng.integers(-1, 2, shape).astype(jnp.bfloat16)
                for shape in ((sum(sizes), depth), (len(sizes), depth, width), (sum(sizes), width)))
    group_sizes = np.asarray(sizes, np.int32)
    options = {"out_dtype": jnp.float32, "precision": "default", "interpret_on_cpu": interpret}

    def grouped(lhs, matrices):
        return np.concatenate([np.asarray(lhs[a:b], np.float32) @ np.asarray(matrices[g], np.float32)
                               for g, (a, b) in enumerate(itertools.pairwise(starts))])

    shape = f"{depth}x{width}"
    return {
        f"{shape} grouped forward": (lambda x, w, dy: gemm.gemm(x, w, group_sizes, **options), grouped(x, w)),
        f"{shape} grouped input gradient": (
            lambda x, w, dy: gemm.gemm(dy, w, group_sizes, transpose_rhs=True, **options),
            grouped(dy, np.swapaxes(w, 1, 2))),
        f"{shape} grouped kernel gradient": (lambda x, w, dy: gemm.gemm_t(x, dy, group_sizes, **options),
                                             np.stack([np.asarray(x[a:b], np.float32).T
                                                       @ np.asarray(dy[a:b], np.float32)
                                                       for a, b in itertools.pairwise(starts)])),
        f"{shape} dense forward": (lambda x, w, dy: gemm.gemm(x, w[0], None, **options),
                                   np.asarray(x, np.float32) @ np.asarray(w[0], np.float32)),
    }, (x, w, dy)


@COMPILES_ON_CPU
def test_a_dense_forward_of_a_depth_no_step_divides_compiles_at_a_narrow_matrix_block_for_an_h100():
    """`mosaic_gpu.partial_runs`: a dense forward 200 deep, which no 64-deep step divides, at a one-warpgroup
    64 x 32 tile, whose 32-column matrix block stages at 64 bytes and the rows' block with it (one swizzle
    for both), a step two of their tiles deep: padded, it compiles for an H100, where its last step's partial
    copy failed to lower ("a multiple of its tiling 32, but got 200")."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import grouped_matmul, tuning
    from dew.nn.kernels.templates.gemm import tiling

    calls, operands = _unaligned_calls(200, 72, interpret=False)
    call, _ = calls["200x72 dense forward"]
    shapes = tuple(jax.ShapeDtypeStruct(operand.shape, operand.dtype) for operand in operands)
    tile = tiling.Tiles(64, 32, 64, 4, 4, warpgroups=1, family="wgmma")
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          tuning.pinned({grouped_matmul.MosaicGmm: tile})):
        lowered_for(call, shapes, "sm90").compile()
