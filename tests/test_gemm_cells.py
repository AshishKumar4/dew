"""The dense GEMM's routes and resources as its receipts and its reference's state them: each GPU
generation's declared cells derived from the receipts that timed its products (`grouped_cells`,
`grouped_matmul.DECLARED`), and a split launch's fp32 partials within the workspace the reference's
library holds (`GpuTarget.reference_workspace`, row 12850)."""

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import generation, grouped_cells, grouped_matmul, selection


def consumed(tile, *sides):
    """The timed epilogues (`grouped_cells.CONVERTED`, `ADDED`): each side added to a product's fp32 sums in
    turn, then their convert to bf16."""
    for side in sides:
        tile = tile + side
    return tile.astype(jnp.bfloat16)


def _dense_case(generation_name: str, made: grouped_cells.Made, matrix: tuple[int, int], rows: int,
                dtype=jnp.bfloat16, stored=None, precision=jax.lax.Precision.DEFAULT,
                epilogue=None, prologue: str | None = None) -> grouped_matmul.GroupedCase:
    """The `GroupedCase` of a dense product of `dtype` operands on `generation_name` making `made` of `matrix`
    `[in, out]` over `rows` tokens into `stored` (the receipts' own output dtype, `grouped_cells.STORED`,
    where None), its product declared at `precision` (the default, whatever the suite configures, where not
    given), its call asking each step's sums apart where that product is promoted (as `gemm._gemm_call`
    passes it), a forward's or an input gradient's output written through a receipt's `epilogue`
    (`grouped_cells.Epilogue`: `CONVERTED`, `ADDED`), stating what it computes, each fp32 side it adds the
    product's own extents, where given; its rows formed in its prologue by `prologue` where given
    (`_formed`)."""
    from dew.nn.kernels.templates.product import declared

    width_in, width_out = matrix
    stored = jnp.dtype(grouped_cells.STORED[made] if stored is None else stored)
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=dtype)
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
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
                from dew.nn.kernels.templates.gemm.hooks import Hooks, StatedEpilogue

                width = width_in if transposed else width_out
                sides = (jax.ShapeDtypeStruct((rows, width), jnp.float32),) * len(epilogue.sides)
                stated = {"epilogue_operands": sides,
                          "hooks": Hooks(epilogue=StatedEpilogue(consumed, epilogue.form),
                                         epilogue_axes=(("rows", "columns"),) * len(sides))}
            if prologue is not None:
                stated = _formed(rows, width_in, prologue)
            call = grouped_matmul.gmm_call(tokens, shaped((1, width_in, width_out)), sizes, out_dtype=stored,
                                           trans_rhs=transposed, interpret=False, dense=True,
                                           promoted=product.promoted, **stated)
        return grouped_matmul.grouped_case(*call, product=product, whole=True)


def _norm_applied(x, inverse, weight):
    """An RMS norm's apply to a tile of bf16 rows: widened, times each row's inverse root, times its
    weight."""
    return (x.astype(jnp.float32) * inverse[:, None] * weight.astype(jnp.float32)[None, :]).astype(x.dtype)


def _biased(x, scale, bias):
    """A prologue reading a norm's sides that is no norm's apply: each row's scale, then a depth's bias."""
    return (x.astype(jnp.float32) * scale[:, None] + bias.astype(jnp.float32)[None, :]).astype(x.dtype)


def _formed(rows: int, depth: int, prologue: str | None) -> dict:
    """A call's prologue options: an RMS norm's apply (`"normed"`) or a row's scale and a depth's bias
    (`"biased"`) over `rows` x `depth` bf16 rows, each stating its program (`hooks.prologue_form`, as
    `fused_gemm` states its stage) with an fp32 value of each row's and a bf16 one of each depth's its sides,
    or a shift stating none and reading none (`"shifted"`), or none (`None`)."""
    from dew.nn.kernels.templates.gemm.hooks import Hooks, StatedPrologue, prologue_form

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
    """A dense kind runs the template whole only where every product any receipt timed of it is at parity in
    time and temporaries and its step holds no more (kernel-templates.md §1); a kind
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
            expected = "mosaic" if board.at_parity(made, name) else "xla"
            assert route == expected, (made, name)


def test_a_gh200s_dense_products_run_the_route_that_won_them_at_todays_cublas():
    """Each GH200 dense product re-timed at today's cuBLAS (`grouped_cells.GH200_DENSE`) is its receipt's own
    cell, its matrix over its rows, and runs the route its receipts hold: XLA's dot where the template ran
    behind past parity, the template where it was at parity or faster (its ratio within `generation.PARITY`),
    the ratio it states its own (`grouped_cells.timed_ratio`). At rows no receipt timed, its forwards, input
    gradients (since row 15799) and kernel gradients are XLA's (`GH200_KINDS`); a cell no re-timing replaced
    keeps its route (a 2560 -> 1024 input gradient timed apart at other rows, the template's), flagged by
    `stale` rather than dropped."""
    for made, matrices in grouped_cells.GH200_DENSE.items():
        for matrix, timed in matrices.items():
            for rows, ratio in timed.items():
                case = _dense_case("sm90", made, matrix, rows)
                assert (case.kind.matrix, case.kind.span) == (matrix, (rows, rows)), (made, matrix, rows)
                won = ratio <= generation.PARITY
                assert _route(case) == ("mosaic" if won else "xla"), (made, matrix, rows)
                stated = grouped_cells.timed_ratio("sm90", made, matrix, rows, dtype="bfloat16",
                                                   stored=grouped_cells.STORED[made])
                assert stated == (rows, ratio), (made, matrix, rows)
            untimed = _dense_case("sm90", made, matrix, 6144)
            kind = "xla" if made in grouped_cells.GH200_KINDS else "mosaic"
            assert untimed.kind.matrix is None and _route(untimed) == kind, (made, matrix)
    kept = _dense_case("sm90", grouped_cells.Made.INPUT_GRADIENT, (2560, 1024), 24576)
    assert kept.kind.span == (24576, 24576) and _route(kept) == "mosaic"
    # Qwen3.5-4B's up and qkv input gradients at 12,288 rows, at parity at their 256 x 160 tile (row 15790).
    for matrix in ((2560, 9216), (2560, 8192)):
        case = _dense_case("sm90", grouped_cells.Made.INPUT_GRADIENT, matrix, 12288)
        assert _route(case) == "mosaic", matrix
    untimed = _dense_case("sm90", grouped_cells.Made.INPUT_GRADIENT, (2560, 9216), 6144)
    assert untimed.kind.matrix is None and _route(untimed) == "xla"


def test_a_gh200s_normed_projections_run_the_norm_apart_at_todays_cublas():
    """The GH200's normed projections re-timed at today's cuBLAS (`grouped_cells.GH200_NORMED`), whose norm in
    the template's prologue ran behind the norm then XLA's dot, run XLA's dot at the rows timed (row 15859);
    rows between them none timed formed, so no formed cell recognizes them and a 4096 -> 6144 kernel gradient
    at 8,192 takes its bare receipt's route (the template's); an A100's (`NORMED`) keep the template. A
    prologue whose stated program is no norm's apply, though it reads a norm's sides (a row's scale and a
    depth's bias), or one stating none (a shift), is no formed cell (rows 15864, 15869)."""
    for timed in grouped_cells.GH200_NORMED:
        for matrix in sorted(timed.matrices):
            case = _dense_case("sm90", grouped_cells.Made.FORWARD, matrix, timed.most, prologue="normed")
            assert case.kind.formed and _route(case) == "xla", (matrix, timed.most)
    interior = _dense_case("sm90", grouped_cells.Made.KERNEL_GRADIENT, (4096, 6144), 8192, prologue="normed")
    assert not interior.kind.formed and _route(interior) == "mosaic"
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
    """A product whose left operand a producer forms, fused into its prologue (`fused_gemm.fused`), on an
    A100 whose dense forwards the template runs: the prologue its dispatcher weighs (`grouped_matmul.weighed`,
    the call as `grouped_case` reads it) states a norm's apply (one of `grouped_cells.NORM_APPLIES`, the
    programs the formed receipts hold for) where the producer is an RMS norm, and another program where it
    reads the same row and depth values but adds the depth's (row 15869)."""
    from dew.nn import norms
    from dew.nn.kernels import fused_gemm
    from dew.nn.kernels.templates.gemm.hooks import StatedPrologue, given_hook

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


def test_a_gh200s_template_cells_an_older_cublas_won_follow_their_retimed_receipts():
    """The GH200 cells receipts at an older cuBLAS gave the template at their rows (a 2560 -> 9216 forward,
    a 9216 -> 2560 input and kernel gradient) run XLA's dot where today's cuBLAS beat the template there
    (`GH200_DENSE`)."""
    for made, matrix in ((grouped_cells.Made.FORWARD, (2560, 9216)),
                         (grouped_cells.Made.INPUT_GRADIENT, (9216, 2560)),
                         (grouped_cells.Made.KERNEL_GRADIENT, (9216, 2560))):
        assert _route(_dense_case("sm90", made, matrix, 24576)) == "xla", (made, matrix)


def test_a_cell_timed_against_another_build_than_the_running_one_is_flagged():
    """`stale` flags each GPU receipt whose reference ran another build than the one given, or recorded
    none, and none timed against it: at the GH200's re-timed build every sm90 cell no build stamped and none
    of `GH200_DENSE`'s; at a later cuBLAS, those too."""
    build = grouped_cells.GH200_BUILD
    rebuilt = [timing for timing in grouped_cells.timings() if timing.reference == build]
    flagged = grouped_cells.stale(build)
    assert rebuilt and not set(rebuilt) & set(flagged)
    assert any(timing.reference is None and timing.generation == "sm90" for timing in flagged)
    assert set(rebuilt) <= set(grouped_cells.stale(build._replace(cublas=build.cublas + 1)))


@pytest.mark.parametrize("raised", [RuntimeError, SystemError])
def test_the_stale_cell_report_is_untested_where_no_cublas_version_reads(raised, monkeypatch):
    """tools/stale_cells.py on a host whose JAX enumerates a GPU but whose CUDA plugin's cuBLAS version
    reader raises (its library unloadable, the plugin's constraints check skipped; the native binding's
    status error or its untranslated SystemError): untested (exit 2), not raised; on a host with no GPU,
    untested before any plugin is asked."""
    from tool_support import load

    report = load("stale_cells")
    gpu = type("Gpu", (), {"platform": "gpu", "device_kind": "NVIDIA GH200 480GB",
                           "compute_capability": "9.0"})

    def unreadable():
        raise raised("cuBLAS version unavailable")

    monkeypatch.setattr(report.jax, "devices", lambda: [gpu()])
    monkeypatch.setattr(report.grouped_cells, "installed", unreadable)
    assert report.main() == 2

    def asked():
        raise AssertionError("a host with no GPU asked its CUDA plugin for cuBLAS")

    monkeypatch.setattr(report.jax, "devices", list)
    monkeypatch.setattr(report.grouped_cells, "installed", asked)
    assert report.main() == 2


def test_the_stale_cell_report_names_a_timings_own_matrix_and_a_launch_togethers_matrices(monkeypatch):
    """tools/stale_cells.py's flagged cells (`flagged`) on a GH200 at the build its dense cells were
    re-timed at, a receipt's cohort of two matrices mixed: its fresh timing (re-timed at the build) is no
    stale cell, its stale one names its own matrix and launch form, not the cohort's (row 15925), and a launch
    of products together names its matrices."""
    from tool_support import load

    report = load("stale_cells")
    build, made, won = grouped_cells.GH200_BUILD, grouped_cells.Made, grouped_cells.TEMPLATE
    cohort = grouped_cells.Timed(frozenset({(2560, 9216), (2560, 1024)}), 12288, 12288)
    fresh = grouped_cells.Timing("sm90", made.FORWARD, (2560, 9216), cohort, won, "receipts", reference=build)
    stale = grouped_cells.Timing("sm90", made.FORWARD, (2560, 1024), cohort, won, "receipts", epilogued=True)
    joined = grouped_cells.Timed(frozenset({(2560, 8192), (2560, 1024)}), 2048, 2048)
    together = grouped_cells.Together("sm90", made.INPUT_GRADIENT, joined, won, "receipts")
    monkeypatch.setattr(report.grouped_cells, "timings", lambda: (fresh, stale))
    monkeypatch.setattr(report.grouped_cells, "TOGETHER", (together,))
    assert report.flagged(build, "sm90") == [
        ("forward", "epilogued", (2560, 1024), (12288, 12288), None),
        ("input_gradient", "together", ((2560, 1024), (2560, 8192)), (2048, 2048), None)]


def test_the_stale_cell_report_counts_the_other_gemm_products_cells(monkeypatch):
    """tools/stale_cells.py on a GH200 at the build its dense cells were re-timed at, its dense receipts
    aside: the NVFP4 and blockwise FP8 cells its receipts declare, which record no build, are stale (exit 1),
    not a generation no receipt timed (row 15858)."""
    from tool_support import load

    report = load("stale_cells")
    gpu = type("Gpu", (), {"platform": "gpu", "device_kind": "NVIDIA GH200 480GB",
                           "compute_capability": "9.0"})
    monkeypatch.setattr(report.jax, "devices", lambda: [gpu()])
    monkeypatch.setattr(report.grouped_cells, "installed", lambda: grouped_cells.GH200_BUILD)
    monkeypatch.setattr(report.generation, "device_generation", lambda: "sm90")
    monkeypatch.setattr(report.grouped_cells, "timings", tuple)
    monkeypatch.setattr(report.grouped_cells, "TOGETHER", ())
    assert report.main() == 1


RECEIPTS = {f"{matrix[0]}x{matrix[1]} at {timed.fewest}": (timed, matrix)
            for timed in grouped_cells.EPILOGUED for matrix in sorted(timed.matrices)}
"""Each product timed with its epilogue fused (`grouped_cells.EPILOGUED`), its receipt and matrix."""


def test_an_epilogued_product_runs_its_receipts_winner_or_else_its_bare_products_route():
    """A GH200's epilogued forwards (sm90): each timed with its epilogue,
    convert or two fp32 residuals' adds then a convert, the route that won its receipt
    (`grouped_cells.EPILOGUED`, `EPILOGUED_GH200`); each no receipt timed with its epilogue, the route its
    bare product takes, whichever cell gives it: the 4B's 2560 -> 1024 at 24,576 tokens its matrix's (FOUR_B,
    the template), a 4096 -> 2560 at 12,288 its matrix's (GH200_DENSE, XLA), and a B200's 2560 -> 64 at
    24,576 its matrix's (the B200 grid, XLA) where its kind declares none."""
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
    # The 4B's MLP up with GELU's tanh form before its convert (row 15741): the template's at each count
    # timed, its bare product XLA's.
    for rows, epilogue, matrix in grouped_cells.EPILOGUED_FORMS_GH200:
        case = _dense_case("sm90", forward, matrix, rows, epilogue=epilogue)
        assert (case.kind.epilogued, _route(case)) == (True, "mosaic"), (rows, matrix)
        assert _route(_dense_case("sm90", forward, matrix, rows)) == "xla", (rows, matrix)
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
    """Each entrywise function of an up projection's fp32 sums before its bf16 convert, and whether a GH200
    receipt timed it fused faster (`grouped_cells.EPILOGUED_FORMS_GH200`): GELU's tanh form, ReLU squared and
    Dew's logistic's arithmetic (`precision.logistic_value`) as the receipts wrote them, ReLU squared and the
    logistic as Dew's activations compute them too (`activations.relu2`, `activations.logistic`, its span
    joining the epilogue as its arithmetic); no receipt's GELU at a fifth power, its exponent alone apart, or
    SiLU, which ran behind."""
    from dew.nn import activations, precision

    return {"gelu tanh": (_gelu_tanh(3), True), "gelu at a fifth power": (_gelu_tanh(5), False),
            "relu squared": (lambda acc: jnp.square(jnp.maximum(acc, 0.0)), True),
            "dew's relu2": (activations.relu2, True), "logistic": (precision.logistic_value, True),
            "dew's logistic": (activations.logistic, True),
            "silu": (activations.silu, False)}


@pytest.mark.parametrize("name", ["gelu tanh", "gelu at a fifth power", "relu squared", "dew's relu2",
                                  "logistic", "dew's logistic", "silu"])
def test_a_fused_ups_entrywise_epilogue_runs_the_template_where_its_receipt_timed_it(name):
    """Qwen3.5-4B's MLP up on a GH200 at 12,288 rows, an entrywise function then a bf16 convert written after
    its product (`fused_gemm.fused`): where the epilogue the fused call states is one a receipt declared
    (`grouped_cells.GELU_TANH`, `RELU_SQUARED`, `LOGISTIC`, row 15741), whether the caller wrote it or Dew's
    activations compute it, the launch its dispatcher weighs is the template's; any other, another exponent
    or a function that ran behind, runs its bare product's route, XLA's."""
    from dew.nn.kernels import fused_gemm
    from dew.nn.kernels.templates.gemm.hooks import StatedEpilogue, given_hook

    activation, fused = _activations()[name]

    def region(x, matrix):
        return activation(fused_gemm.product(x, matrix, out_dtype=jnp.float32)).astype(jnp.bfloat16)

    rows, _, (width_in, width_out) = grouped_cells.EPILOGUED_FORMS_GH200[0]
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
    assert routes == ({grouped_matmul.MosaicGmm.name} if fused else {"xla"}), (routes, stated)


def test_a_receipts_hook_states_its_own_form_whatever_scope_first_asks():
    """A receipt's prologue and epilogue (`grouped_cells.Prologue`, `Epilogue`) first stated within a scope of
    the caller's own (the algebra pass off, a norm kernel named, routes collected): each states the form the
    receipts' own settings give, as the cells' declarations do, selecting and reporting no route (its norm
    the portable arithmetic, no kernel's)."""
    from dew.algebra import program

    with program.passes(on=False), generation.chosen(rms_norm="pallas"), generation.routes() as routes:
        prologues = {grouped_cells.Prologue(each.producer, each.values).form
                     for each in grouped_cells.NORM_APPLIES}
        epilogues = {grouped_cells.Epilogue(each.consumer).form
                     for _, each, _ in grouped_cells.EPILOGUED_FORMS_GH200}
    assert prologues == {each.form for each in grouped_cells.NORM_APPLIES}
    assert epilogues == {each.form for _, each, _ in grouped_cells.EPILOGUED_FORMS_GH200}
    assert not list(routes), list(routes)


def test_a_promoted_products_route_is_its_precisions_not_a_receipts():
    """A bf16 product into fp32 whose call asks each step's partial added apart (promoted,
    `templates.product.promoted`), on a GH200 at a matrix and rows whose cells declare XLA's (FOUR_B_CELLS',
    GH200_DENSE's): its cell no declaration holds (`Kind.promoted`), so the template runs it
    where it takes the call, XLA's dot summing as the tensor cores do; the same product unpromoted keeps its
    declared XLA (row 15757)."""
    forward, highest = grouped_cells.Made.FORWARD, jax.lax.Precision.HIGHEST
    for matrix, rows in (((9216, 2560), 24576), ((4096, 2560), 12288)):
        plain = _dense_case("sm90", forward, matrix, rows, stored=jnp.float32)
        promoted = _dense_case("sm90", forward, matrix, rows, stored=jnp.float32, precision=highest)
        assert (_route(plain), _route(promoted)) == ("xla", "mosaic"), matrix
        assert promoted.kind.promoted and promoted.cell not in grouped_matmul.DECLARED, promoted.cell
