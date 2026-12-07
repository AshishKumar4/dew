"""The dense GEMM's routes and resources as its receipts and its reference's state them: each GPU
generation's declared cells derived from the receipts that timed its products (`grouped_cells`,
`grouped_matmul.DECLARED`), and a split launch's fp32 partials within the workspace the reference's
library holds (`GpuTarget.reference_workspace`, row 12850)."""

import functools

import jax
import jax.numpy as jnp
import pytest

from dew.nn.kernels import generation, grouped_cells, grouped_matmul, selection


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
                dtype=jnp.bfloat16, stored=None, precision=jax.lax.Precision.DEFAULT,
                epilogue=None) -> grouped_matmul.GroupedCase:
    """The `GroupedCase` of a dense product of `dtype` operands on `generation_name` making `made` of `matrix`
    `[in, out]` over `rows` tokens into `stored` (the receipts' own output dtype, `grouped_cells.STORED`,
    where None), its product declared at `precision` (the default, whatever the suite configures, where not
    given), its call asking each step's sums apart where that product is promoted (as `gemm._gemm_call`
    passes it), a forward's or an input gradient's output written through an `epilogue` stating those
    consumers (`grouped_cells.CONVERTED`, `ADDED`), each fp32 side it adds the product's own extents, where
    given."""
    from dew.nn.kernels.templates.product import declared

    width_in, width_out = matrix
    stored = jnp.dtype(grouped_cells.STORED[made] if stored is None else stored)
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=dtype)
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
    product = declared(dtype, precision, outputs=(stored,))
    with generation.assumed(generation_name):
        if made == grouped_cells.Made.KERNEL_GRADIENT:
            call = grouped_matmul.tgmm_call(shaped((rows, width_in)), shaped((rows, width_out)), sizes,
                                            out_dtype=stored, interpret=False, dense=True,
                                            promoted=product.promoted)
        else:
            transposed = made == grouped_cells.Made.INPUT_GRADIENT
            tokens = shaped((rows, width_out if transposed else width_in))
            stated = {}
            if epilogue is not None:
                from dew.nn.kernels.templates.gemm.hooks import Hooks, StatedEpilogue

                width = width_in if transposed else width_out
                sides = (jax.ShapeDtypeStruct((rows, width), jnp.float32),) * residuals(epilogue)
                stated = {"epilogue_operands": sides,
                          "hooks": Hooks(epilogue=StatedEpilogue(consumed, epilogue),
                                         epilogue_axes=(("rows", "columns"),) * len(sides))}
            call = grouped_matmul.gmm_call(tokens, shaped((1, width_in, width_out)), sizes, out_dtype=stored,
                                           trans_rhs=transposed, interpret=False, dense=True,
                                           promoted=product.promoted, **stated)
        return grouped_matmul.grouped_case(*call, product=product, whole=True)


def _route(case: grouped_matmul.GroupedCase) -> str:
    """The kernel the grouped selector runs `case` on, as its target's process would."""
    with generation.assumed(case.call.target.generation):
        return selection.select(grouped_matmul.GROUPED, case).kernel


@pytest.mark.parametrize("board", grouped_cells.SCOREBOARDS, ids=lambda board: board.evidence.split()[0])
def test_a_scoreboards_products_run_the_template_where_at_parity_and_its_kind_elsewhere(board):
    """A dense kind runs the template whole only where every product any receipt timed of it is at parity in
    time and temporaries and its step holds no more (kernel-templates.md §1); a kind
    with a product lagging keeps XLA's dot, its products at parity the template's over their timed rows,
    its lagging ones and every product it did not time XLA's (`grouped_cells.Scoreboard`); a held kind
    (`grouped_cells.HELD_KINDS`) its scoreboard's route whatever lags."""
    untimed = (3 * 1024 + 64, 8 * 1024 + 64)
    for made, projections in board.times.items():
        held = (board.generation, made) in grouped_cells.HELD_KINDS
        lags = not held and any(timing.winner == "xla" for timing in grouped_cells.timings()
                                if (timing.generation, timing.made) == (board.generation, made))
        kind = "xla" if lags else board.winner(made)
        assert _route(_dense_case(board.generation, made, untimed, board.rows)) == kind, made
        for name in projections:
            route = _route(_dense_case(board.generation, made, grouped_cells.PROJECTIONS[name], board.rows))
            expected = "mosaic" if kind == "mosaic" or board.at_parity(made, name) else "xla"
            assert route == expected, (made, name)


def test_a_gh200s_4b_input_gradients_run_cublas_where_the_template_ran_behind_it():
    """Qwen3.5-4B's input gradients on a GH200 at 12,288 tokens, which GEMM-15736-gh200-walked timed the
    template 1.046-1.100x behind nvjet cuBLAS at (`grouped_cells.FOUR_B_GH200`): each runs XLA's dot, its
    receipt's own cell, its matrix over its 12,288 rows, the query's forward among them. The input gradients'
    kind is held (`HELD_KINDS`, row 15799), so the same products at rows no receipt timed keep the template,
    the forward's kind XLA's as before; the up's at 24,576 tokens, where M-EM-36 timed the template ahead
    (0.943x, `FOUR_B_CELLS`), still the template's."""
    gradient, forward = grouped_cells.Made.INPUT_GRADIENT, grouped_cells.Made.FORWARD
    for made, matrix in ((gradient, (2560, 9216)), (gradient, (9216, 2560)), (gradient, (2560, 8192)),
                         (gradient, (2560, 4096)), (gradient, (4096, 2560)), (gradient, (2560, 10240)),
                         (forward, (2560, 10240))):
        timed = _dense_case("sm90", made, matrix, 12288)
        assert (timed.kind.matrix, timed.kind.span) == (matrix, (12288, 12288)), (made, matrix)
        assert _route(timed) == "xla", (made, matrix)
        untimed = _dense_case("sm90", made, matrix, 6144)
        kind = "mosaic" if made is gradient else "xla"
        assert untimed.kind.matrix is None and _route(untimed) == kind, (made, matrix)
    at_parity = _dense_case("sm90", gradient, (2560, 9216), 24576)
    assert at_parity.kind.span == (24576, 24576) and _route(at_parity) == "mosaic"


RECEIPTS = {f"{matrix[0]}x{matrix[1]} at {timed.fewest}": (timed, matrix)
            for timed in grouped_cells.EPILOGUED for matrix in sorted(timed.matrices)}
"""Each product M-AL-7 timed with its epilogue fused (`grouped_cells.EPILOGUED`), its receipt and matrix."""


def test_an_epilogued_product_runs_its_receipts_winner_or_else_its_bare_products_route():
    """A GH200's epilogued forwards (sm90): each M-AL-7 and AL-EPILOGUED-CELLS timed with its epilogue,
    convert or two fp32 residuals' adds then a convert, the route that won its receipt
    (`grouped_cells.EPILOGUED`, `EPILOGUED_GH200`); each no receipt timed with its epilogue, the route its
    bare product takes, whichever cell gives it: the 4B's 2560 -> 1024 at 24,576 tokens its matrix's (FOUR_B,
    the template), a 4096 -> 2560 at 12,288 its kind's (M-NG-27, XLA), and a B200's 2560 -> 64 at 24,576 its
    matrix's (the B200 grid, XLA) where its kind declares none."""
    forward = grouped_cells.Made.FORWARD
    for name, (timed, matrix) in RECEIPTS.items():
        case = _dense_case("sm90", forward, matrix, timed.fewest, epilogue=timed.epilogue)
        assert (case.kind.epilogued, _route(case)) == (True, "mosaic"), name
    # The 4B's MLP up at 12,288 tokens with its convert fused: the template 0.909x XLA's, whose bare dot its
    # kind's scoreboard has XLA's.
    up = _dense_case("sm90", forward, (2560, 9216), 12288, epilogue=grouped_cells.CONVERTED)
    assert _route(up) == "mosaic", up.cell
    for rows, epilogue, matrix, ratio in grouped_cells.EPILOGUED_GH200:
        case = _dense_case("sm90", forward, matrix, rows, epilogue=epilogue)
        winner = "mosaic" if ratio <= 1 else "xla"
        assert (case.kind.epilogued, _route(case)) == (True, winner), (rows, matrix)
    for generation_name, matrix, rows, route in (("sm90", (2560, 1024), 24576, "mosaic"),
                                                ("sm90", (4096, 2560), 12288, "xla"),
                                                ("sm100", (2560, 64), 24576, "xla")):
        bare = _dense_case(generation_name, forward, matrix, rows)
        untimed = _dense_case(generation_name, forward, matrix, rows, epilogue=grouped_cells.CONVERTED)
        assert (_route(bare), _route(untimed), untimed.kind.epilogued) == (route, route, False), matrix


def test_an_epilogued_receipt_agreeing_with_its_kind_resolves_to_its_kinds_cell():
    """Each epilogued receipt whose winner is its kind's (XLA's, on sm90's dense forwards: the 4B's 2560 -> 64
    converts past 12,288 tokens, its residual adds), elided from the declared cells as its kind's own route:
    its case keyed by that receipt (its matrix and rows, epilogued) resolves to its kind's cell
    (`GroupedCase.cell`), the receipt's winner, never a bare matrix cell's route, whatever its bare product's
    cell holds."""
    forward = grouped_cells.Made.FORWARD
    kind = ("sm90", grouped_cells.Kind(dense=True, made=forward))
    for rows, epilogue, matrix, ratio in grouped_cells.EPILOGUED_GH200:
        if ratio > 1:
            case = _dense_case("sm90", forward, matrix, rows, epilogue=epilogue)
            assert (case.kind.matrix, case.kind.epilogued, case.cell) == (matrix, True, kind), case.kind


def test_a_promoted_products_route_is_its_precisions_not_a_receipts():
    """A bf16 product into fp32 whose call asks each step's partial added apart (promoted,
    `templates.product.promoted`), on a GH200 at a matrix and rows whose kind its scoreboard declares XLA's
    (M-NG-27's dense forward): its cell no declaration holds (`Kind.promoted`), so the template runs it
    where it takes the call, XLA's dot summing as the tensor cores do; the same product unpromoted keeps its
    declared XLA (row 15757)."""
    forward, highest = grouped_cells.Made.FORWARD, jax.lax.Precision.HIGHEST
    for matrix, rows in (((9216, 2560), 24576), ((4096, 2560), 12288)):
        plain = _dense_case("sm90", forward, matrix, rows, stored=jnp.float32)
        promoted = _dense_case("sm90", forward, matrix, rows, stored=jnp.float32, precision=highest)
        assert (_route(plain), _route(promoted)) == ("xla", "mosaic"), matrix
        assert promoted.kind.promoted and promoted.cell not in grouped_matmul.DECLARED, promoted.cell
