"""The dense GEMM's routes and resources as its receipts and its reference's state them: each GPU
generation's declared cells derived from the receipts that timed its products (`grouped_cells`,
`grouped_matmul.DECLARED`), and a split launch's fp32 partials within the workspace the reference's
library holds (`GpuTarget.reference_workspace`, row 12850)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import pytest

from dew.nn.kernels import gemm, generation, grouped_cells, grouped_matmul, selection


def residuals(form: tuple) -> int:
    """The fp32 sides a receipt's epilogue adds to the product's sums (`grouped_cells.EPILOGUED`)."""
    return sum(1 for primitive, *_ in form if primitive == "add")

def consumed(tile, *sides):
    """M-AL-7's epilogues (`grouped_cells.CONVERTED`, `ADDED`): each side added to a product's fp32 sums in
    turn, then their convert to bf16."""
    for side in sides:
        tile = tile + side
    return tile.astype(jnp.bfloat16)


def _dense_case(generation_name: str, made: grouped_cells.Made, matrix: tuple[int, int], rows: int,
                dtype=jnp.bfloat16, stored=None, precision=None) -> grouped_matmul.GroupedCase:
    """The `GroupedCase` of a dense product of `dtype` operands on `generation_name` making `made` of `matrix`
    `[in, out]` over `rows` tokens into `stored` (the receipts' own output dtype, `grouped_cells.STORED`,
    where None), its product declared at `precision` (the configured one where None)."""
    from dew.nn.kernels.templates.product import declared

    width_in, width_out = matrix
    stored = jnp.dtype(grouped_cells.STORED[made] if stored is None else stored)
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=dtype)
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
    product = declared(dtype, precision, outputs=(stored,))
    with generation.assumed(generation_name):
        if made == grouped_cells.Made.KERNEL_GRADIENT:
            call = grouped_matmul.tgmm_call(shaped((rows, width_in)), shaped((rows, width_out)), sizes,
                                            out_dtype=stored, interpret=False, dense=True)
        else:
            transposed = made == grouped_cells.Made.INPUT_GRADIENT
            tokens = shaped((rows, width_out if transposed else width_in))
            call = grouped_matmul.gmm_call(tokens, shaped((1, width_in, width_out)), sizes, out_dtype=stored,
                                           trans_rhs=transposed, interpret=False, dense=True)
        return grouped_matmul.grouped_case(*call, product=product, whole=True)


def _route(case: grouped_matmul.GroupedCase) -> str:
    """The kernel the grouped selector runs `case` on, as its target's process would."""
    with generation.assumed(case.call.target.generation):
        return selection.select(grouped_matmul.GROUPED, case).kernel


@pytest.mark.parametrize("board", grouped_cells.SCOREBOARDS, ids=lambda board: board.evidence.split()[0])
def test_a_scoreboards_products_run_the_template_where_at_parity_and_its_kind_elsewhere(board):
    """A dense kind runs the template whole only where every product any receipt timed of it is at parity in
    time and temporaries and its step holds no more (kernel-templates.md §1; bible §6, 2026-11-24); a kind
    with a product lagging keeps XLA's dot, its products at parity the template's over their timed rows,
    its lagging ones and every product it did not time XLA's (`grouped_cells.Scoreboard`)."""
    untimed = (3 * 1024 + 64, 8 * 1024 + 64)
    for made, projections in board.times.items():
        lags = any(timing.winner == "xla" for timing in grouped_cells.timings()
                   if (timing.generation, timing.made) == (board.generation, made))
        kind = "xla" if lags else board.winner(made)
        assert _route(_dense_case(board.generation, made, untimed, board.rows)) == kind, made
        for name in projections:
            route = _route(_dense_case(board.generation, made, grouped_cells.PROJECTIONS[name], board.rows))
            expected = "mosaic" if kind == "mosaic" or board.at_parity(made, name) else "xla"
            assert route == expected, (made, name)


def test_a_pinned_split_runs_only_where_its_partials_fit_the_workspace():
    """A pinned two-way split runs where its fp32 partials, as its launch declares them, fit the 4 MiB an
    A100's cuBLAS GEMM's workspace is (`GpuTarget.reference_workspace`, row 12850), and is refused
    (`tuning.Unpinnable`) where one thing grows them past it: a 1985-wide product, launched 2016 wide, of
    248 rows (3.8 MiB) or 264 (4.1 MiB)."""
    from dew.nn.kernels import tuning

    launch = grouped_matmul.MosaicGmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)

    def shapes(rows):
        return bf16((rows, 1024)), bf16((1024, 1985))

    def run(x, w):
        return gemm.gemm(x, w, None, out_dtype=jnp.bfloat16)

    with generation.assumed("sm80"):
        target = generation.gpu_target()
        x, w = shapes(248)
        ba = launch.bind(x, bf16((1, *w.shape)), jax.ShapeDtypeStruct((1,), jnp.int32), out_dtype="bfloat16",
                         trans_rhs=False, interpret=False, dense=True)
        tile = dataclasses.replace(launch.derived(ba, target), splits=2)
        with generation.chosen(grouped_matmul="mosaic"):
            with tuning.pinned({grouped_matmul.MosaicGmm: tile}), tuning.seen() as launches:
                jax.jit(run).trace(*shapes(248))
            assert tile in {observed.config for observed in launches
                            if isinstance(observed.op, grouped_matmul.MosaicGmm)}
            with tuning.pinned({grouped_matmul.MosaicGmm: tile}), pytest.raises(tuning.Unpinnable):
                jax.jit(run).trace(*shapes(264))


RECEIPTS = {f"{matrix[0]}x{matrix[1]} at {timed.fewest}": (timed, matrix)
            for timed in grouped_cells.EPILOGUED for matrix in sorted(timed.matrices)}
"""Each product M-AL-7 timed with its epilogue fused (`grouped_cells.EPILOGUED`), its receipt and matrix."""
