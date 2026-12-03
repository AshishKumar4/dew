"""The GEMM template on widths and depths no tile divides: on a TMA family, a product whose operands' rows
are whole 16 bytes runs its last step and column tile partial (`mosaic_gpu.partial_runs`, row 5299), its
loads past the call zero-filled and its stores past it dropped; elsewhere the call runs padded with zeros to
whole tiles of its family and its outputs sliced back (`grouped_matmul._Mosaic._aligned`), as Triton's
masked tiles ran it."""

import itertools

import jax
import jax.numpy as jnp
import numpy as np

from dew.nn.kernels import gemm, generation

WIDTHS = [(96, 100), (200, 72)]
"""Depths and widths no tile of any family divides: on a TMA family 96 x 100's depth runs partial and its
width padded (a 100-wide bf16 row is 200 bytes), 200 x 72's both partial (rows of 400 and 144 bytes)."""


def unaligned_widths_run_on_the_template(widths: list, *, interpret: bool) -> None:
    """At each of `widths`' depth and width, which no tile of the family divides, a grouped forward, its input
    gradient and its kernel gradient, and a dense forward, all one program (traced and compiled once, bible
    §8, in a tier's prepare: `ahead_arm`), the template's launch named (`'mosaic'`): over integers from -1 to
    1, every product and sum exact, bitwise numpy's, groups of rows no tile divides and one empty; on a GPU
    itself too (tests/test_gpu_gemm.py's cell), where a TMA family runs a product's last step and column
    tile partial (`mosaic_gpu.partial_runs`), its loads past the call zero-filled, interpreted padded to
    whole tiles (`grouped_matmul._Mosaic._aligned`), as the kernel gradient is everywhere."""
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
    """`unaligned_widths_run_on_the_template`'s calls at a depth and a width, each a function of its
    operands with numpy's product, and those operands: NumPy's, as a site's draws are (a GPU tier's prepare
    computes on no device)."""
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


