"""Per-GPU dense GEMM routes from their timing receipts (`grouped_cells`, `grouped_matmul.DECLARED`);
a split launch's fp32 partials within `GpuTarget.reference_workspace` (row 12850)."""

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import fused_gemm, generation, grouped_cells, grouped_matmul, selection
from dew.nn.kernels.templates.gemm.hooks import (
    Hooks,
    StatedEpilogue,
    StatedPrologue,
    given_hook,
    prologue_form,
)


def consumed(tile, *sides):
    """The timed epilogues (`grouped_cells.CONVERTED`, `ADDED`): each side added to a product's fp32 sums in
    turn, then their convert to bf16."""
    for side in sides:
        tile = tile + side
    return tile.astype(jnp.bfloat16)


def _dense_case(generation_name: str, made: grouped_cells.Made, matrix: tuple[int, int], rows: int,
                dtype=jnp.bfloat16, stored=None, precision=jax.lax.Precision.DEFAULT,
                epilogue=None, prologue: str | None = None, groups: int = 1) -> grouped_matmul.GroupedCase:
    """The `GroupedCase` of `made` on `generation_name`, `matrix` read as `[in, out]`;
    `stored` defaulting to `grouped_cells.STORED[made]`; a `prologue` displaces a receipt's `epilogue`."""
    from dew.nn.kernels.templates.product import declared

    width_in, width_out = matrix
    stored = jnp.dtype(grouped_cells.STORED[made] if stored is None else stored)
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=dtype)
    sizes = jax.ShapeDtypeStruct((groups,), jnp.int32)
    product = declared(dtype, precision, outputs=(stored,))
    with generation.assumed(generation_name):
        if made == grouped_cells.Made.KERNEL_GRADIENT:
            formed = _formed(rows, width_in, prologue)
            call = grouped_matmul.tgmm_call(shaped((rows, width_in)), shaped((rows, width_out)), sizes,
                                            out_dtype=stored, interpret=False, dense=True,
                                            promoted=product.promoted, **formed)
        else:
            transposed = made == grouped_cells.Made.INPUT_GRADIENT
            tokens = shaped((rows, width_out if transposed else width_in))
            stated = {}
            if epilogue is not None:
                width = width_in if transposed else width_out
                sides = (jax.ShapeDtypeStruct((rows, width), jnp.float32),) * len(epilogue.sides)
                stated = {"epilogue_operands": sides,
                          "hooks": Hooks(epilogue=StatedEpilogue(consumed, epilogue.form),
                                         epilogue_axes=(("rows", "columns"),) * len(sides))}
            if prologue is not None:
                stated = _formed(rows, width_in, prologue)
            call = grouped_matmul.gmm_call(tokens, shaped((groups, width_in, width_out)), sizes,
                                           out_dtype=stored, trans_rhs=transposed, interpret=False,
                                           dense=groups == 1, promoted=product.promoted, **stated)
        return grouped_matmul.grouped_case(*call, product=product, whole=True)


def _norm_applied(x, inverse, weight):
    """An RMS norm's apply to a tile of bf16 rows: widened, times each row's inverse root, times its
    weight."""
    return (x.astype(jnp.float32) * inverse[:, None] * weight.astype(jnp.float32)[None, :]).astype(x.dtype)


def _biased(x, scale, bias):
    """A prologue reading a norm's sides that is no norm's apply: each row's scale, then a depth's bias."""
    return (x.astype(jnp.float32) * scale[:, None] + bias.astype(jnp.float32)[None, :]).astype(x.dtype)


def _formed(rows: int, depth: int, prologue: str | None) -> dict:
    """A call's prologue options: an RMS norm's apply (`"normed"`) or a row's scale and depth's bias
    (`"biased"`), each stating its program (`hooks.prologue_form`), or an unstated shift (`"shifted"`)."""
    if prologue is None:
        return {}
    if prologue == "shifted":
        return {"hooks": Hooks(prologue=_shifted)}
    fn = {"normed": _norm_applied, "biased": _biased}[prologue]
    sides = (jax.ShapeDtypeStruct((rows,), jnp.float32), jax.ShapeDtypeStruct((depth,), jnp.bfloat16))
    axes = (("rows",), ("depth",))
    tile = jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16)
    form = prologue_form(jax.make_jaxpr(fn)(tile, *sides).jaxpr, axes)
    return {"prologue_operands": sides, "hooks": Hooks(prologue=StatedPrologue(fn, form), prologue_axes=axes)}


def _shifted(x):
    """A prologue that is no norm: the rows plus one."""
    return x + 1


def _route(case: grouped_matmul.GroupedCase) -> str:
    """The kernel the grouped selector runs `case` on, as its target's process would."""
    with generation.assumed(case.call.target.generation):
        return selection.select(grouped_matmul.GROUPED, case).kernel


@pytest.mark.parametrize("board", grouped_cells.SCOREBOARDS, ids=lambda board: board.evidence.split()[0])
def test_a_scoreboards_products_run_the_template_where_at_parity_and_its_kind_elsewhere(board):
    """`grouped_cells.Scoreboard`: parity in time and temporaries, its step holding no more
    (kernel-templates.md §1); a kind's route its products' as a whole (`Scoreboard.winner`), a lagging
    product a cell of its own."""
    untimed = (3 * 1024 + 64, 8 * 1024 + 64)
    for made, projections in board.times.items():
        # Its kind the template's where its products' medians over XLA's are within 5% as a whole.
        ratios = [template[1] / reference[1] for template, reference, _ in projections.values()]
        kind = "mosaic" if math.prod(ratios) ** (1 / len(ratios)) <= 1.05 else "xla"
        assert _route(_dense_case(board.generation, made, untimed, board.rows)) == kind, made
        for name in projections:
            route = _route(_dense_case(board.generation, made, grouped_cells.PROJECTIONS[name], board.rows))
            expected = "mosaic" if board.at_parity(made, name) else "xla"
            assert route == expected, (made, name)
    # A grouped forward timed against CUTLASS's at its experts: the template's cell at parity, its kind's
    # CUTLASS past it and at twice the experts over the same matrix and rows.
    timed = grouped_cells.CUTLASS_A100_TIMED if board.generation == "sm80" else {}
    for matrix, (rows, groups, ratio) in timed.items():
        case = _dense_case("sm80", grouped_cells.Made.FORWARD, matrix, rows, groups=groups)
        won = grouped_matmul.MOSAIC if grouped_cells.Measured(ratio).at_parity() else grouped_matmul.CUTLASS
        assert grouped_matmul.DECLARED[case.cell][0] is won, (matrix, case.cell)
        more = _dense_case("sm80", grouped_cells.Made.FORWARD, matrix, rows, groups=2 * groups)
        assert grouped_matmul.DECLARED[more.cell][0] is grouped_matmul.CUTLASS, (matrix, more.cell)


def test_a_gh200s_dense_products_run_the_route_that_won_them_at_todays_cublas():
    """`grouped_cells.GH200_DENSE`, the template within parity (`Measured`, `generation.PARITY`); untimed
    rows the template's (no blanket kind on XLA's dot), a 2560 -> 1024 one timed apart keeping its route."""
    for made, matrices in grouped_cells.GH200_DENSE.items():
        for matrix, timed in matrices.items():
            for rows, ratio in timed.items():
                case = _dense_case("sm90", made, matrix, rows)
                assert (case.kind.matrix, case.kind.span) == (matrix, (rows, rows)), (made, matrix, rows)
                assert _route(case) == ("mosaic" if ratio <= 1.05 else "xla"), (made, matrix, rows)
                stated = grouped_cells.timed_ratio("sm90", made, matrix, rows, dtype="bfloat16",
                                                   stored=grouped_cells.STORED[made])
                assert stated == (rows, ratio), (made, matrix, rows)
            untimed = _dense_case("sm90", made, matrix, 6144)
            assert untimed.kind.matrix is None and _route(untimed) == "mosaic", (made, matrix)
    kept = _dense_case("sm90", grouped_cells.Made.INPUT_GRADIENT, (2560, 1024), 24576)
    assert kept.kind.span == (24576, 24576) and _route(kept) == "mosaic"


def test_a_gh200s_normed_projections_run_the_norm_apart_at_todays_cublas():
    """`grouped_cells.GH200_NORMED`: the template's prologue norm trailed norm then XLA's dot (row 15859);
    a prologue reading a norm's sides yet stating no norm's apply is no formed cell (rows 15864, 15869)."""
    for timed in grouped_cells.GH200_NORMED:
        for matrix in sorted(timed.matrices):
            case = _dense_case("sm90", grouped_cells.Made.FORWARD, matrix, timed.most, prologue="normed")
            assert case.kind.formed and _route(case) == "xla", (matrix, timed.most)
    interior = _dense_case("sm90", grouped_cells.Made.KERNEL_GRADIENT, (4096, 6144), 8192, prologue="normed")
    bare = _dense_case("sm90", grouped_cells.Made.KERNEL_GRADIENT, (4096, 6144), 8192)
    assert not interior.kind.formed and _route(interior) == _route(bare)
    for made in (grouped_cells.Made.FORWARD, grouped_cells.Made.KERNEL_GRADIENT):
        bare = _dense_case("sm90", made, (2560, 2 * 9216), 12288)
        for other in ("biased", "shifted"):
            case = _dense_case("sm90", made, (2560, 2 * 9216), 12288, prologue=other)
            assert not case.kind.formed and _route(case) == _route(bare), (made, other)
    (a100, _, _), = grouped_cells.NORMED
    matrix = sorted(a100.matrices)[0]
    normed = _dense_case("sm80", grouped_cells.Made.FORWARD, matrix, a100.most, prologue="normed")
    assert normed.kind.formed and _route(normed) == "mosaic"


@pytest.mark.parametrize(("producer", "normed"), [("normed", True), ("biased", False)])
def test_a_fused_products_prologue_states_a_norms_apply_only_where_its_producer_is_one(producer, normed):
    """`fused_gemm.fused` under `grouped_matmul.weighed`; `grouped_cells.NORM_APPLIES` the programs formed
    receipts hold for; the other producer reads the same values but adds the depth's (row 15869)."""
    from dew.nn import norms

    def produced(x, weight):
        if producer == "normed":
            return norms.rms_normalized(x, weight, 1e-6, jnp.bfloat16, scale_offset=False,
                                        scale_after_cast=False, fp32_statistics=True, implementation="xla")
        wide = x.astype(jnp.float32)
        inverse = jax.lax.rsqrt(jnp.mean(wide * wide, axis=-1, keepdims=True) + 1e-6)
        return (wide * inverse + weight.astype(jnp.float32)).astype(jnp.bfloat16)

    def region(x, weight, matrix):
        return fused_gemm.product(produced(x, weight), matrix, out_dtype=jnp.bfloat16)

    rows, (width_in, width_out) = 4096, (2560, 10240)
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    with (generation.assumed("sm80"), generation.chosen(grouped_matmul="mosaic", gemm_prologue="fused"),
          grouped_matmul.weighed() as weighed):
        jax.eval_shape(lambda *a: fused_gemm.fused(region, *a), shaped((rows, width_in)), shaped((width_in,)),
                       shaped((width_in, width_out)))
    # Each implementation's binding of a weighed call; a template's own may wrap the prologue for its
    # launch (`locality.bind`), the call's statement the one its options carry.
    given = [given_hook(bound.arguments["hooks"].prologue)
             for call, _ in weighed for _, bound in call.bound.values()]
    forms = {each.form for each in given if isinstance(each, StatedPrologue)}
    applies = {each.form for each in grouped_cells.NORM_APPLIES}
    assert forms and all((form in applies) == normed for form in forms), forms


RECEIPTS = {f"{matrix[0]}x{matrix[1]} at {timed.fewest}": (timed, matrix)
            for timed in grouped_cells.EPILOGUED for matrix in sorted(timed.matrices)}
"""Each product timed with its epilogue fused (`grouped_cells.EPILOGUED`), its receipt and matrix."""


def test_an_epilogued_product_runs_its_receipts_winner_or_else_its_bare_products_route():
    """GH200 receipts (`grouped_cells.EPILOGUED`, `EPILOGUED_GH200`) timed with the epilogue fused;
    otherwise the bare product's cell: FOUR_B (template), GH200_DENSE or the B200 grid (XLA)."""
    forward = grouped_cells.Made.FORWARD
    for name, (timed, matrix) in RECEIPTS.items():
        case = _dense_case("sm90", forward, matrix, timed.fewest, epilogue=timed.epilogue)
        assert (case.kind.epilogued, _route(case)) == (True, "mosaic"), name
    # The 4B's MLP up at 12,288 tokens with its convert fused: the template 0.909x XLA's, recognized as the
    # epilogued product its receipt timed.
    up = _dense_case("sm90", forward, (2560, 9216), 12288, epilogue=grouped_cells.CONVERTED)
    assert up.kind.epilogued and _route(up) == "mosaic", up.cell
    for rows, epilogue, matrix, ratio in grouped_cells.EPILOGUED_GH200:
        case = _dense_case("sm90", forward, matrix, rows, epilogue=epilogue)
        winner = "mosaic" if ratio <= 1.05 else "xla"
        assert (case.kind.epilogued, _route(case)) == (True, winner), (rows, matrix)
    # The 4B's MLP up with GELU's tanh form before its convert (row 15741): the template's where timed.
    for rows, epilogue, matrix in grouped_cells.EPILOGUED_FORMS_GH200:
        case = _dense_case("sm90", forward, matrix, rows, epilogue=epilogue)
        assert (case.kind.epilogued, _route(case)) == (True, "mosaic"), (rows, matrix)
    for generation_name, matrix, rows, route in (("sm90", (2560, 1024), 24576, "mosaic"),
                                                ("sm90", (4096, 2560), 12288, "xla"),
                                                ("sm100", (2560, 64), 24576, "xla")):
        bare = _dense_case(generation_name, forward, matrix, rows)
        untimed = _dense_case(generation_name, forward, matrix, rows, epilogue=grouped_cells.CONVERTED)
        assert (_route(bare), _route(untimed), untimed.kind.epilogued) == (route, route, False), matrix


def _gelu_tanh(power: int):
    """GELU's tanh form of the sums with its cube's exponent `power` (a receipt timed the cube)."""
    def activation(acc):
        cdf = 0.5 * (1.0 + jnp.tanh(np.sqrt(2 / np.pi).astype(acc.dtype) * (acc + 0.044715 * acc ** power)))
        return acc * cdf
    return activation


def _activations():
    """Entrywise functions of an up projection's fp32 sums before bf16, and whether a GH200 receipt timed
    it fused faster (`grouped_cells.EPILOGUED_FORMS_GH200`); no receipt's fifth-power GELU; SiLU behind."""
    from dew.nn import activations, precision

    return {"gelu tanh": (_gelu_tanh(3), True), "gelu at a fifth power": (_gelu_tanh(5), False),
            "relu squared": (lambda acc: jnp.square(jnp.maximum(acc, 0.0)), True),
            "dew's relu2": (activations.relu2, True), "logistic": (precision.logistic_value, True),
            "dew's logistic": (activations.logistic, True),
            "silu": (activations.silu, False)}


@pytest.mark.parametrize("name", ["gelu tanh", "gelu at a fifth power", "relu squared", "dew's relu2",
                                  "logistic", "dew's logistic", "silu"])
def test_a_fused_ups_entrywise_epilogue_runs_the_template_where_its_receipt_timed_it(name):
    """`fused_gemm.fused`: epilogues a receipt declared (`grouped_cells.GELU_TANH`, `RELU_SQUARED`,
    `LOGISTIC`, row 15741), caller's or Dew's; another exponent or one that ran behind: the bare route."""
    activation, fused = _activations()[name]

    def region(x, matrix):
        return activation(fused_gemm.product(x, matrix, out_dtype=jnp.float32)).astype(jnp.bfloat16)

    # 24,576 rows, whose bare product is XLA's (1.076x), so a receipt's fused cell and the bare route differ.
    rows, _, (width_in, width_out) = next(form for form in grouped_cells.EPILOGUED_FORMS_GH200
                                          if form[0] == 24576)
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    with (generation.assumed("sm90"), generation.chosen(gemm_epilogue="fused"),
          grouped_matmul.weighed() as weighed):
        jax.eval_shape(lambda *a: fused_gemm.fused(region, *a), shaped((rows, width_in)),
                       shaped((width_in, width_out)))
    stated = [given_hook(bound.arguments["hooks"].epilogue) for call, _ in weighed
              for _, bound in call.bound.values()]
    routes = {launch for call, launch in weighed
              if any(isinstance(given_hook(bound.arguments["hooks"].epilogue), StatedEpilogue)
                     for _, bound in call.bound.values())}
    bare = _route(_dense_case("sm90", grouped_cells.Made.FORWARD, (width_in, width_out), rows))
    assert routes == ({grouped_matmul.MosaicGmm.name} if fused else {bare}), (routes, stated)


def test_a_receipts_hook_states_its_own_form_whatever_scope_first_asks():
    """`grouped_cells.Prologue`, `Epilogue`: the form the receipts' own settings give, its norm the
    portable arithmetic, no kernel's."""
    from dew.algebra import program

    with program.passes(on=False), generation.chosen(rms_norm="pallas"), generation.routes() as routes:
        prologues = {grouped_cells.Prologue(each.producer, each.values).form
                     for each in grouped_cells.NORM_APPLIES}
        epilogues = {grouped_cells.Epilogue(each.consumer).form
                     for _, each, _ in grouped_cells.EPILOGUED_FORMS_GH200}
    assert prologues == {each.form for each in grouped_cells.NORM_APPLIES}
    assert epilogues == {each.form for _, each, _ in grouped_cells.EPILOGUED_FORMS_GH200}
    assert not list(routes), list(routes)


def test_a_promoted_products_route_is_its_precisions_not_a_receipts(monkeypatch):
    """`templates.product.promoted`: XLA's dot sums as the tensor cores do, not each partial apart, so
    no declaration holds `Kind.promoted` cells; unpromoted, a reference kind's XLA (an A10's, `BEHIND`;
    row 15757)."""
    forward, highest = grouped_cells.Made.FORWARD, jax.lax.Precision.HIGHEST
    for matrix, rows in (((9216, 2560), 24576), ((4096, 2560), 12288)):
        plain = _dense_case("sm86", forward, matrix, rows, stored=jnp.float32)
        promoted = _dense_case("sm86", forward, matrix, rows, stored=jnp.float32, precision=highest)
        assert (_route(plain), _route(promoted)) == ("xla", "mosaic"), matrix
        assert promoted.kind.promoted and promoted.cell not in grouped_matmul.DECLARED, promoted.cell
    # An A100's, an H100's and a B300's fp32 product of one group XLA's, of eight the template's
    # (`FP32_ALONE`).
    for gpu in ("sm80", "sm90", "sm103"):
        assert [_route(_dense_case(gpu, forward, (2560, 4096), 12288, jnp.float32, stored=jnp.float32,
                                   groups=groups)) for groups in (1, 8)] == ["xla", "mosaic"], gpu
    _check_narrow_kernel_gradient_pricing(monkeypatch)
    from dew.nn.kernels import gemm, tuning

    def modes(hook):
        with tuning.seen() as launches:
            operands = (jax.ShapeDtypeStruct((512, n), jnp.bfloat16) for n in (128, 192))
            jax.eval_shape(lambda x, dy: gemm.gemm_t(x, dy, None, precision=highest,
                                                      out_dtype=jnp.float32, epilogue=hook), *operands)
        return [each.arguments.arguments["exact_sums"] for each in launches
                if isinstance(each.op, grouped_matmul.MosaicTgmm)]

    def rounded(acc):
        return acc.astype(jnp.bfloat16)

    def widened(acc):
        return rounded(acc).astype(jnp.float32)

    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"):
        assert modes(rounded) == modes(widened) == modes(jax.jit(widened)) == [False]
        assert modes(lambda acc: acc + widened(acc)) == modes(None) == [True]


def _check_narrow_kernel_gradient_pricing(monkeypatch) -> None:
    """Check forced kernel selection and the stored types and work of the narrow gradients."""
    from test_tuning_store import _timed

    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates.product import declared

    dw = grouped_cells.Made.KERNEL_GRADIENT
    for matrix, stored in (((4, 8192), jnp.bfloat16), ((8192, 4), jnp.float32)):
        case = _dense_case("sm103", dw, matrix, 32768, jnp.bfloat16, stored=stored)
        with generation.assumed("sm103"), generation.chosen(grouped_matmul="mosaic"):
            assert selection.decided(grouped_matmul.GROUPED, case).kernel == "mosaic"
        op, bound = case.call.bound[grouped_matmul.MosaicGmm.name]
        with generation.assumed("sm103"):
            tile = op.taken(bound)
            assert tile is not None
            with tuning.pinned({type(op): tile}):
                assert selection.decided(grouped_matmul.GROUPED, case).kernel == "mosaic"
            keyed = op.keyed(bound)
            cache = op.get_autotuning_cache()
            with tuning.reading(), monkeypatch.context() as picks:
                picks.delitem(cache, keyed.autotuning_cache_key, raising=False)
                assert selection.decided(grouped_matmul.GROUPED, case).kernel == "xla"
                # A measured choice wins even where the derived launch loses.
                picked = next(config for config in keyed.autotuning_configs
                              if op.pinnable(bound, op.completed(bound, config)))
                picks.setitem(cache, keyed.autotuning_cache_key, tuning.Timings({picked: _timed(1.)}))
                assert selection.decided(grouped_matmul.GROUPED, case).kernel == "mosaic"
                assert op.taken(bound) == op.completed(bound, picked)
    # Full-region pricing checks via `_padded_region` + `fused_gemm.priced`:
    # (1) A rank-1 BF16 projection forces `gemm_xla.direct_dtype` to FP32 + `stored_through` convert, while
    #     width=2 takes direct BF16 with no trailing convert consumer.
    # (2) A BF16-rounded epilogue stored into an FP32 master gradient traces `stored_through`'s final FP32
    #     conversion (not only the raw epilogue) and raises XLA's priced region above a bare FP32 dot.
    from jax.core import ShapedArray

    from dew.nn.kernels import fused_gemm

    bf16, f32 = jnp.bfloat16, jnp.float32
    with generation.assumed("sm103"):
        sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
        prod_bf16 = declared(bf16, jax.lax.Precision.DEFAULT, outputs=(jnp.dtype(bf16),))
        prod_f32 = declared(bf16, jax.lax.Precision.DEFAULT, outputs=(jnp.dtype(f32),))
        rank1_bare = grouped_matmul.tgmm_call(
            jax.ShapeDtypeStruct((256, 2560), bf16), jax.ShapeDtypeStruct((256, 1), bf16), sizes,
            out_dtype=bf16, interpret=False, dense=True, promoted=prod_bf16.promoted)
        rank2_bare = grouped_matmul.tgmm_call(
            jax.ShapeDtypeStruct((256, 2560), bf16), jax.ShapeDtypeStruct((256, 2), bf16), sizes,
            out_dtype=bf16, interpret=False, dense=True, promoted=prod_bf16.promoted)
        rank1_built = grouped_matmul._padded_region(
            grouped_matmul.grouped_case(*rank1_bare, product=prod_bf16, whole=True))
        rank2_built = grouped_matmul._padded_region(
            grouped_matmul.grouped_case(*rank2_bare, product=prod_bf16, whole=True))
        assert rank1_built is not None and rank1_built[0].result == f32
        assert rank1_built[0].consumers is not None
        assert rank2_built is not None and rank2_built[0].result == bf16
        assert rank2_built[0].consumers is None

        bare_measured = grouped_matmul.tgmm_call(
            jax.ShapeDtypeStruct((32768, 8192), bf16), jax.ShapeDtypeStruct((32768, 4), bf16), sizes,
            out_dtype=f32, interpret=False, dense=True, promoted=prod_f32.promoted)
        rounded_to_f32 = grouped_matmul.tgmm_call(
            jax.ShapeDtypeStruct((32768, 8192), bf16), jax.ShapeDtypeStruct((32768, 4), bf16), sizes,
            out_dtype=f32, interpret=False, dense=True, promoted=prod_f32.promoted,
            hooks=Hooks(epilogue=lambda acc: acc.astype(bf16)))
        bare_built = grouped_matmul._padded_region(
            grouped_matmul.grouped_case(*bare_measured, product=prod_f32, whole=True))
        rounded_built = grouped_matmul._padded_region(
            grouped_matmul.grouped_case(*rounded_to_f32, product=prod_f32, whole=True))
        assert bare_built is not None and rounded_built is not None
        assert rounded_built[0].consumers is not None
        out_aval = rounded_built[0].consumers.outvars[0].aval
        assert isinstance(out_aval, ShapedArray) and out_aval.dtype == f32
        _, bare_xla, _ = fused_gemm.priced(bare_built[0], generation.gpu_target())
        _, rounded_xla, _ = fused_gemm.priced(rounded_built[0], generation.gpu_target())
        assert bare_xla is not None and rounded_xla is not None and rounded_xla > bare_xla
    _check_narrow_dw_lowerings()


def test_a_dense_projection_with_a_short_injection_has_no_padded_activation():
    """A low-rank projection and a four-column injection share a matrix.
    No projection or gradient needs the padded copy when the direct dot wins."""
    from kernel_compile import lowered_for

    from dew.nn.kernels import gemm

    def train(x, matrix, dy):
        y, pull = jax.vjp(lambda a, b: gemm.gemm(a, b, out_dtype=a.dtype), x, matrix)
        return y, pull(dy)

    args = tuple(jax.ShapeDtypeStruct(s, jnp.bfloat16)
                 for s in ((32768, 8192), (8192, 324), (32768, 324)))
    with jax.default_matmul_precision("tensorfloat32"):
        compiled = lowered_for(train, args, "sm103").compile()
    # A single padded copy of the smallest operand already exceeds this.
    assert compiled.memory_analysis().temp_size_in_bytes < args[1].size * args[1].dtype.itemsize


def test_a_narrow_gradient_compares_the_workspace_of_the_configured_split():
    from kernel_compile import compiling_for

    import dew
    from dew.nn.kernels import gemm, options
    from dew.nn.kernels.lowered import kernel_launches

    def gradient(x, dy):
        return gemm.gemm_t(x, dy, None, out_dtype=jnp.float32)

    mesh = jax.sharding.Mesh(generation.compile_only_gpus("sm103", 1), ("data",))
    with compiling_for("sm103", mesh), jax.default_matmul_precision("default"):
        for rows, depth, width, split, triton, winner in (
                (12288, 16, 8192, 1, True, "xla"), (12288, 16, 8192, 1, False, "mosaic"),
                (32768, 8192, 4, 256, False, "xla"),
                (32768, 8192, 4, 256, True, "mosaic")):
            args = tuple(jax.ShapeDtypeStruct((rows, n), jnp.bfloat16) for n in (depth, width))
            flags = {"xla_gpu_experimental_force_split_k": split, "xla_gpu_enable_triton_gemm": triton}

            with options.compiled_with(flags):
                program = dew.jit(gradient)
            lowered = program.lower(*args)
            launches = sum(count for call, count in kernel_launches(lowered)
                           if call.name.startswith("dew_tgmm"))
            assert launches == (1 if winner == "mosaic" else 0)
            auto = lowered.compile().memory_analysis()
            other = "mosaic" if winner == "xla" else "xla"
            with generation.chosen(grouped_matmul=other):
                forced = program.lower(*args).compile().memory_analysis()
            assert auto.temp_size_in_bytes < forced.temp_size_in_bytes


def _check_narrow_dw_lowerings() -> None:
    """Verify compiled `sm103` `dew.jit` lowerings avoid padded `dew_tgmm` on measured `(8192, 4)`
    `_matrix_hooked` and `(4, 8192)` `xla_dots` narrow `dW` calls while keeping `dew_tgmm` on aligned `dW`."""
    from kernel_compile import compiling_for

    import dew
    from dew.nn.kernels import gemm
    from dew.nn.kernels.generation import compile_only_gpus
    from dew.nn.kernels.lowered import kernel_calls
    from dew.nn.kernels.templates import refusals
    from dew.nn.kernels.templates.hooks import Hook, Side

    bf16, f32 = jnp.bfloat16, jnp.float32

    def narrow_inject_loss(x, w_f32, dy):
        out = gemm.gemm(x, w_f32.astype(bf16), out_dtype=bf16)
        return jnp.sum(out.astype(f32) * dy.astype(f32))

    def narrow_transposed_dw(dy, x):
        return jax.lax.dot_general(dy, x, (((0,), (0,)), ((), ())),
                                   preferred_element_type=f32).astype(bf16)

    def aligned_dw(x, dy):
        return jax.lax.dot_general(x, dy, (((0,), (0,)), ((), ())), preferred_element_type=f32)

    b300 = jax.sharding.Mesh(compile_only_gpus("sm103", 1), ("data",))
    with jax.default_matmul_precision("default"), compiling_for("sm103", b300), refusals.scope():
        with generation.routes() as hooked_routes:
            hooked_low = dew.jit(jax.grad(narrow_inject_loss, argnums=1)).trace(
                jax.ShapeDtypeStruct((32768, 8192), bf16),
                jax.ShapeDtypeStruct((8192, 4), f32),
                jax.ShapeDtypeStruct((32768, 4), bf16),
            ).lower()
        hooked_calls = [call.name.split("__")[0] for call in kernel_calls(hooked_low, unrun=True)]
        assert "dew_tgmm" not in hooked_calls, (hooked_calls, list(hooked_routes))

        trans_low = dew.jit(narrow_transposed_dw).trace(
            jax.ShapeDtypeStruct((32768, 4), bf16),
            jax.ShapeDtypeStruct((32768, 8192), bf16),
        ).lower()
        trans_calls = [call.name.split("__")[0] for call in kernel_calls(trans_low, unrun=True)]
        assert "dew_tgmm" not in trans_calls, trans_calls

        wide_low = dew.jit(aligned_dw).trace(
            jax.ShapeDtypeStruct((24576, 2560), bf16),
            jax.ShapeDtypeStruct((24576, 9216), bf16),
        ).lower()
        wide_calls = [call.name.split("__")[0] for call in kernel_calls(wide_low, unrun=True)]
        assert "dew_tgmm" in wide_calls, wide_calls

        # Other row counts, store dtypes and widths exercise the same padded walk.
        # Even a four-column result can otherwise materialize nine 64-column partials.
        for rows, k, n, stored in ((8192, 8, 8192, f32), (12288, 8192, 16, bf16),
                                   (32768, 8192, 4, bf16), (32768, 4, 8192, f32),
                                   (32768, 32, 8192, bf16)):
            args = (jax.ShapeDtypeStruct((rows, k), bf16), jax.ShapeDtypeStruct((rows, n), bf16))
            gradient = functools.partial(gemm.gemm_t, group_sizes=None, out_dtype=stored)
            with generation.routes() as routes:
                lowered = jax.jit(gradient).trace(*args).lower()
            assert [r.kernel for r in routes if r.choice == "grouped_matmul"] == ["xla"], routes
            assert not list(kernel_calls(lowered, unrun=True))
            if stored == f32:
                selected = lowered.compile().memory_analysis()
                with generation.chosen(grouped_matmul="mosaic"):
                    padded = jax.jit(gradient).trace(*args).lower().compile().memory_analysis()
                assert selected.temp_size_in_bytes < padded.temp_size_in_bytes

        # Reversing the orientation can leave the template unsplit. The unpadded
        # dot's split reduction then holds more memory than the padded launch.
        # A vector reduction can also materialize all its products in fp32.
        for rows, depth, width, stored in ((12288, 16, 8192, bf16), (12288, 16, 8192, f32),
                                           (2048, 1, 4096, bf16)):
            inputs = tuple(jax.ShapeDtypeStruct((rows, n), bf16) for n in (depth, width))
            gradient = functools.partial(gemm.gemm_t, group_sizes=None, out_dtype=stored)
            with generation.chosen(grouped_matmul="mosaic"):
                padded = jax.jit(gradient).trace(*inputs).lower().compile().memory_analysis()
            selected = jax.jit(gradient).trace(*inputs).lower().compile().memory_analysis()
            assert selected.output_size_in_bytes == padded.output_size_in_bytes
            assert selected.temp_size_in_bytes <= padded.temp_size_in_bytes

        # A valid sided epilogue hook at the measured (8192, 4) FP32 shape stays on Mosaic through public
        # `gemm.gemm_t` without tripping side-free receipt tracing.
        def sided_dw(x, dy, side):
            return gemm.gemm_t(
                x, dy, None, out_dtype=f32,
                epilogue=Hook(lambda acc, s: acc + s, (Side(side, ("rows", "columns")),)))

        with generation.routes() as sided_routes:
            jax.eval_shape(
                sided_dw,
                jax.ShapeDtypeStruct((32768, 8192), bf16),
                jax.ShapeDtypeStruct((32768, 4), bf16),
                jax.ShapeDtypeStruct((8192, 4), f32),
            )
        assert any(r.choice == "grouped_matmul" and r.kernel == "mosaic" for r in sided_routes), (
            list(sided_routes))

        # A legal side-free `ColumnLocal(unit=512, rows_local=True)` epilogue at (4, 8192) BF16 must not be
        # traced on a 256-column dummy tile during receipt matching (row 18012).
        _check_narrow_dw_epilogue_guards(bf16)

    # A multi-output side-free raw forward epilogue at an existing forward receipt cell (sm90 DiT-B) must
    # not be probed as a single-array TGMM consumer before route selection (row 18012).
    h100 = jax.sharding.Mesh(compile_only_gpus("sm90", 1), ("data",))
    with jax.default_matmul_precision("default"), compiling_for("sm90", h100), refusals.scope():
        def multi_out_fwd(x, w):
            return gemm.gemm(
                x, w, None, out_dtype=bf16, out_dtypes=(bf16, bf16),
                epilogue=Hook(lambda acc: (acc.astype(bf16), (acc * 0.5).astype(bf16)), ()))

        with generation.routes() as multi_routes:
            jax.eval_shape(
                multi_out_fwd,
                jax.ShapeDtypeStruct((8192, 768), bf16),
                jax.ShapeDtypeStruct((768, 3072), bf16),
            )
        assert any(r.choice == "grouped_matmul" for r in multi_routes), list(multi_routes)


def _check_narrow_dw_epilogue_guards(bf16) -> None:
    """Verify `ColumnLocal(unit=512, rows_local=True)` at `(4, 8192)` BF16 is traced at legal geometry
    (row 18012) and explicit `chosen(grouped_matmul='xla')` skips raw narrow-receipt epilogue tracing
    (row 18040)."""
    from dew.nn.kernels import gemm
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal
    from dew.nn.kernels.templates.hooks import Hook

    def unit512_hook(acc):
        assert acc.shape[-1] % 512 == 0, acc.shape
        return (acc.reshape(acc.shape[0], -1, 512) * 0.5).reshape(acc.shape).astype(bf16)

    def unit512_dw(dy, x):
        return gemm.gemm_t(
            dy, x, None, out_dtype=bf16,
            epilogue=Hook(ColumnLocal(unit512_hook, unit=512, rows_local=True), ()))

    with generation.routes() as unit512_routes:
        jax.eval_shape(
            unit512_dw,
            jax.ShapeDtypeStruct((32768, 4), bf16),
            jax.ShapeDtypeStruct((32768, 8192), bf16),
        )
    assert any(r.choice == "grouped_matmul" for r in unit512_routes), list(unit512_routes)

    def whole(acc):
        # The two halves meet only on the complete result. A probe of one
        # candidate tile cannot reshape it to this consumer's two halves.
        a, b = jnp.split(acc.reshape(4, 8192), 2, axis=-1)
        return jnp.concatenate((a + b, a - b), axis=-1)

    with generation.chosen(grouped_matmul="xla"):
        got = jax.eval_shape(
            lambda x, dy: gemm.gemm_t(x, dy, None, out_dtype=bf16, epilogue=Hook(whole, ())),
            jax.ShapeDtypeStruct((32768, 4), bf16), jax.ShapeDtypeStruct((32768, 8192), bf16))
    assert got.shape == (1, 4, 8192) and got.dtype == bf16
