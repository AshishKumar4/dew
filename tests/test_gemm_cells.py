"""The dense GEMM's routes and resources as its receipts and its reference's state them: each GPU
generation's declared cells derived from the receipts that timed its products (`grouped_cells`,
`grouped_matmul.DECLARED`), and a split launch's fp32 partials within the workspace the reference's
library holds (`GpuTarget.reference_workspace`, row 12850)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dew.nn.kernels import gemm, generation, grouped_cells, grouped_matmul, selection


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


def test_a_timed_product_is_recognized_over_its_receipts_rows_and_arithmetic_alone():
    """A receipt is evidence for the products it timed alone (`grouped_cells.Timed`, row 6794): each product a
    receipt timed (`grouped_cells.timings`) is recognized as its matrix over that receipt's rows
    (`Kind.span`) in the arithmetic and output dtype it timed, and not past those rows (a fine-tune's 2,048
    took the 4B key's cell and its launches made the step's products 1.75 ms slower) nor in another
    arithmetic (a float32 call's TF32 kernel) or output dtype (another staging and memory)."""
    for timing in grouped_cells.timings():
        if timing.formed or timing.epilogued:
            continue
        rows = timing.timed.fewest
        assert _dense_case(timing.generation, timing.made, timing.matrix, rows).kind.span == timing.timed.span
        others = grouped_cells.MEASURED[timing.generation, timing.made, False, False]
        stored = jnp.dtype(grouped_cells.STORED[timing.made]).name
        if not any(timed.holds(timing.matrix, rows - 1, timing.timed.dtype, stored) for timed in others):
            assert _dense_case(timing.generation, timing.made, timing.matrix, rows - 1).kind.matrix is None
        wide = _dense_case(timing.generation, timing.made, timing.matrix, rows, dtype=jnp.float32,
                           stored=jnp.float32)
        assert wide.kind.matrix is None, timing
        if timing.timed.stored is not None:
            other = "bfloat16" if timing.timed.stored == "float32" else "float32"
            assert _dense_case(timing.generation, timing.made, timing.matrix, rows,
                               stored=other).kind.matrix is None, timing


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


def test_a_tpu_v5es_timed_products_take_their_receipts_winner_and_every_other_the_template():
    """A TPU v5e's receipt timed Qwen3.5-4B's up, down and key products at 8,192 tokens (row 10152): each
    takes its receipt's winner (`grouped_cells.timings`), and a product it did not time, of another matrix or
    of those over other rows, the template where it takes the call: no kind-wide route stands in for products
    no receipt timed (kernel-templates.md §7; train 1536's review F3)."""
    routes = {grouped_cells.TEMPLATE: "mosaic", grouped_cells.REFERENCE: "xla"}
    for timing in (each for each in grouped_cells.timings() if each.generation == "v5e"):
        rows = timing.timed.fewest
        assert _route(_dense_case("v5e", timing.made, timing.matrix, rows)) == routes[timing.winner], timing
        for untimed in (_dense_case("v5e", timing.made, timing.matrix, rows // 2),
                        _dense_case("v5e", timing.made, (4096, 4096), rows)):
            assert untimed.cell not in grouped_matmul.DECLARED, (timing, untimed.cell)
    assert _route(_dense_case("v5e", grouped_cells.Made.FORWARD, (4096, 4096), 8192)) == "mosaic"


def test_a_generation_no_receipt_timed_runs_the_template():
    """A generation no receipt timed (a B300) runs the template at every dense kind, whatever its
    instruction family's other generations measured (the B200's lagging 4B cells are the B200's)."""
    for made in grouped_cells.Made:
        if made != grouped_cells.Made.EXACT_KERNEL_GRADIENT:
            assert _route(_dense_case("sm103", made, (2560, 9216), 24576)) == "mosaic", made


@pytest.mark.parametrize("generation_name", ["sm80", "sm90", "sm100"])
def test_an_fp32_products_tf32_template_launch_rounds_its_operands(generation_name):
    """A dense fp32 input gradient at the default precision (TF32 products, `product.declared`) of a 4B
    projection: the template's launch derives a tile on a family that rounds each fp32 operand to TF32 to
    nearest first (`Family.rounds_tf32`: mma.sync's), as XLA's TF32 product does, on an A100 its own issuer
    and on an H100 and a B200 their mma.sync bundle, never warpgroup MMA or tcgen05, which read it unrounded
    (row 13735: a GH200's fp32 SSD flow's train gradients 3.0 times XLA's error on warpgroup MMA)."""
    from dew.nn.kernels.templates.gemm import pricing

    case = _dense_case(generation_name, grouped_cells.Made.INPUT_GRADIENT, (2560, 9216), 4096,
                       dtype=jnp.float32, stored=jnp.float32, precision=jax.lax.Precision.DEFAULT)
    assert case.product.refusal is None, case.product
    launch, ba = case.call.bound[grouped_matmul.MosaicGmm.name]
    with generation.assumed(generation_name):
        derived = launch.derived(ba, case.call.target)
    assert derived is not None, generation_name
    family = pricing.family_of(derived, jnp.float32, case.call.target)
    assert family.takes_tf32 and family.rounds_tf32, (derived, family.name)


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


@pytest.mark.parametrize(("operands", "rate"), [("float8_e4m3fn", "eight"), ("bfloat16", "tensor")])
def test_a_steps_products_are_priced_at_the_rate_its_mma_issues(operands, rate):
    """A step's products are priced at the tensor rate of the dtype its MMA issues (`pricing.step_seconds`'s
    `issued`): an 8-bit float's on an H100, which doubles the 16-bit rate, so a cooperative 128 x 256 FP8 step
    within its products' time takes half a bf16 step's; a bf16 one, the 16-bit rate (row 13008)."""
    from dew.nn.kernels.templates import cost
    from dew.nn.kernels.templates.gemm import pricing, tiling

    h100 = generation.gpu_target("sm90")
    tiles = tiling.Tiles(128, 256, 64, 4, 8, warpgroups=2, family="wgmma")
    size = jnp.dtype(operands).itemsize
    step = pricing.step_seconds(tiles, h100, (size, size), issued=jnp.dtype(operands))
    rates = cost.rates(h100, device=False)
    assert step == 2 * 128 * 256 * 64 / {"eight": rates.eight, "tensor": rates.tensor}[rate]


@pytest.mark.parametrize(("out_dtype", "admitted"), [("float32", True), ("bfloat16", False)])
def test_a_balanced_tails_partials_are_budgeted_by_the_output_it_stores(out_dtype, admitted):
    """A Hopper kernel gradient's balanced tail (a model fixture: 256 multiprocessors, its bandwidth past
    any tile's need, so its cap alone decides): 8192 x 1280 at 128 x 256 x 64 tiles in cluster pairs, 160
    tiles over a wave of 128, its 32-tile tail's fp32 partials 40 MiB, past cuBLAS's 32 MiB workspace,
    admitted beside an fp32 output stored as 40 MiB and refused beside a bf16 one of 20 MiB
    (`pricing.within_budget` of the output as its launch stores it); the tile legal either way."""
    from dew.nn.kernels.templates.gemm import tiling

    tgmm = grouped_matmul.MosaicTgmm()
    tile = tiling.Tiles(128, 256, 64, 3, 4, warpgroups=2, cluster=2, family="wgmma")
    with generation.assumed("sm90"):
        target = dataclasses.replace(generation.gpu_target(), multiprocessors=256, measured={},
                                     memory_bandwidth=100e12)
        ba = tgmm.bind(jax.ShapeDtypeStruct((8192, 8192), jnp.bfloat16),
                       jax.ShapeDtypeStruct((8192, 1280), jnp.bfloat16), jnp.asarray([8192], jnp.int32),
                       out_dtype=out_dtype, interpret=False, dense=True)
        assert tgmm.legal(ba, tile, target)
        assert bool(tgmm.balanced(ba, tile, target)) == admitted


def test_two_accumulators_do_not_let_an_output_store_precede_its_products():
    """A short, wide dense projection is store-bound. Its first tile has to complete before the
    epilogue can use the output bandwidth. An early, even empty group of a routed weight gradient
    does not have the dense call's fill dependency, despite the same estimated steps per tile."""
    from dew.nn.kernels.templates.gemm import tiling

    target = generation.gpu_target("sm100")
    paired = tiling.Tiles(128, 128, 64, 6, 8, warpgroups=1, cluster=2, family="tcgen05.pair")
    single = tiling.Tiles(128, 128, 64, 3, 8, warpgroups=1, family="tcgen05")
    spec = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    op = grouped_matmul.MosaicTgmm()
    with generation.assumed(target):
        def priced(tile, rows, width, groups, *, dense):
            args = (spec((rows, width)), spec((rows, 4096)), jax.ShapeDtypeStruct((groups,), jnp.int32))
            bound = op.bind(*args, out_dtype="float32", interpret=False, dense=dense)
            assert op.legal(bound, tile, target)
            return op._priced(bound, tile, target)

        dense = priced(paired, 256, 4096, 1, dense=True)
        routed = priced(single, 512, 2048, 2, dense=False)
    # Equal-sized outputs and four estimated MMA steps. Only the dense case must run all four
    # before any store. Neither one pays for a whole extra wave of product or operand traffic.
    assert dense is not None and routed is not None
    assert dense.steps == routed.steps == 4
    first_and_stores = (dense.steps + dense.stored) * dense.step_seconds
    assert dense.seconds(1) == first_and_stores
    # The memory-bound routed walk retains its operand+epilogue price without a mean-depth fill.
    programs = routed.busiest(1) // routed.steps
    reads = programs * (routed.operand_bytes / routed.output) * routed.multiprocessors / routed.bandwidth
    assert routed.seconds(1) == (reads / routed.step_seconds + routed.stored) * routed.step_seconds


def test_a_two_turn_walk_stores_its_tiles_under_the_next_tiles_products():
    """A B200's tcgen05 walk, whose tiles take two accumulator turns (`Tcgen05Rings.turns`: a tile's epilogue
    stores it while the next tile's products fill the other turn), priced against the same walk at one turn
    (its products, then its stores): over several waves unsplit, no longer and no shorter than either,
    and shorter where its products outlast its reads and stores (its stores under them, its last wave's
    drained after, row 14189); one wave, store-heavy, and a split (its partials summed after its walk), at
    the one turn's price."""
    import dataclasses

    from dew.nn.kernels.templates.gemm import pricing, tiling

    b200 = generation.gpu_target("sm100")
    tiles = tiling.Tiles(128, 128, 64, 6, 1, warpgroups=1, family="tcgen05")

    def walk_of(rows: int, extent: int, stored: int) -> "pricing.SplitWalk":
        family = pricing.family_of(tiles, jnp.bfloat16, b200)
        walk = pricing.gmm_walk(tiles, family, rows=extent, called=extent, width=extent, depth=rows,
                                groups=None).priced(
            operand_bytes=rows * extent * 4, held=extent, width=extent, stored=stored,
            uniform_depth=True, itemsizes=(2, 2),
            multiprocessors=b200.multiprocessors,
            step_seconds=pricing.step_seconds(tiles, b200, (2, 2), issued=jnp.bfloat16),
            bandwidth=b200.memory_rate, launch_seconds=b200.launch_seconds, target=b200)
        assert walk is not None and walk.turns == 2
        return walk

    deep = walk_of(16384, 8192, 2)
    one_turn = dataclasses.replace(deep, turns=1)
    assert deep.output > deep.wave
    assert max(deep.walk(1), deep.stored) * deep.step_seconds <= deep.seconds(1) < one_turn.seconds(1)
    for walk, splits in ((walk_of(64, 1024, 4), 1), (deep, 2)):
        assert walk.seconds(splits) == dataclasses.replace(walk, turns=1).seconds(splits), splits
    assert walk_of(64, 1024, 4).output <= walk_of(64, 1024, 4).wave


RECEIPTS = {f"{matrix[0]}x{matrix[1]} at {timed.fewest}": (timed, matrix)
            for timed in grouped_cells.EPILOGUED for matrix in sorted(timed.matrices)}
"""Each product M-AL-7 timed with its epilogue fused (`grouped_cells.EPILOGUED`), its receipt and matrix."""


def residuals(form: tuple) -> int:
    """The fp32 sides a receipt's epilogue adds to the product's sums (`grouped_cells.EPILOGUED`)."""
    return sum(1 for primitive, *_ in form if primitive == "add")


def consumed(tile, *sides):
    """M-AL-7's epilogues (`grouped_cells.CONVERTED`, `ADDED`): each side added to a product's fp32 sums in
    turn, then their convert to bf16."""
    for side in sides:
        tile = tile + side
    return tile.astype(jnp.bfloat16)


def _epilogued_case(matrix: tuple[int, int], rows: int, epilogue, sides: int, stored=jnp.bfloat16,
                    paired: bool = False, compute=jnp.bfloat16) -> grouped_matmul.GroupedCase:
    """The `GroupedCase` of an H100's dense forward of bf16 operands, `matrix` `[in, out]` over `rows` tokens
    through `epilogue` reading `sides` fp32 arrays of the product's extents, into `stored`, a pair's second
    matrix beside it where `paired`, its product declared in `compute` (an fp32 product's bf16 parts' probe,
    `gemm_route._parts_launched`, where fp32)."""
    from dew.nn.kernels.templates.gemm.hooks import Hooks
    from dew.nn.kernels.templates.product import declared

    width_in, width_out = matrix
    shaped = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    kernel = shaped((1, width_in, width_out))
    with generation.assumed("sm90"):
        sizes = jax.ShapeDtypeStruct((1,), jnp.int32)
        held = (jax.ShapeDtypeStruct((rows, width_out), jnp.float32),) * sides
        hooks = Hooks(epilogue=epilogue, epilogue_axes=(("rows", "columns"),) * sides)
        call = grouped_matmul.gmm_call(shaped((rows, width_in)), kernel, sizes, (), held,
                                       paired=kernel if paired else None, out_dtype=stored, trans_rhs=False,
                                       interpret=False, dense=True, hooks=hooks)
        product = declared(compute, None, outputs=(jnp.dtype(stored),))
        return grouped_matmul.grouped_case(*call, product=product, whole=True)


@pytest.mark.parametrize(('timed', 'matrix'), RECEIPTS.values(), ids=RECEIPTS)
def test_the_algebra_pass_takes_a_measured_epilogued_product(timed, matrix):
    """At the measured GH200 cells, the default algebra pass takes the fused launch from a plain JAX dot
    and its consumers, with no forced route or hand-written fused product."""
    from dew import algebra

    rows = timed.fewest
    depth, width = matrix

    def projection(x, w, *sides):
        acc = jax.lax.dot_general(x, w, (((1,), (0,)), ((), ())), preferred_element_type=jnp.float32)
        return consumed(acc, *sides)

    lhs = jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16)
    rhs = jax.ShapeDtypeStruct((depth, width), jnp.bfloat16)
    sides = (jax.ShapeDtypeStruct((rows, width), jnp.float32),) * residuals(timed.epilogue or ())
    with generation.assumed('sm90'), generation.routes() as found:
        algebra.rewritten_program(jax.make_jaxpr(projection)(lhs, rhs, *sides))
    routes = {(route.choice, route.kernel) for route in found}
    assert {('grouped_matmul', 'mosaic'), ('gemm_epilogue', 'fused')} <= routes, found


@pytest.mark.parametrize(("timed", "matrix"), RECEIPTS.values(), ids=RECEIPTS)
def test_an_epilogued_cell_holds_the_epilogue_its_receipt_timed_as_its_hook_states_it(timed, matrix):
    """A dense forward's launch through an epilogue (`grouped_cells.EPILOGUED`, M-AL-7) is the template's cell
    where its epilogue states it computes what its receipt timed (`hooks.StatedEpilogue`, fused_gemm's), into
    its one bf16 output, one bf16 product's, over the rows timed; and its matrix's cell, XLA's, where the same
    convert states nothing (a direct hook is never traced to read it), states other consumers, the output is
    fp32, the product is a pair's, or the call is an fp32 product's bf16 parts' probe."""
    from dew.nn.kernels.templates.gemm.hooks import StatedEpilogue

    form = timed.epilogue or ()
    count, sides = timed.fewest, residuals(form)
    stated = StatedEpilogue(consumed, form)
    case = _epilogued_case(matrix, count, stated, sides)
    assert case.kind.epilogued and case.kind.matrix == matrix and _route(case) == "mosaic"
    other = StatedEpilogue(consumed, (("tanh", (("acc",),), "float32"), *form))
    for unmatched in (_epilogued_case(matrix, count, consumed, sides),
                      _epilogued_case(matrix, count, other, sides),
                      _epilogued_case(matrix, count, stated, sides, stored=jnp.float32),
                      _epilogued_case(matrix, count, stated, sides, paired=True),
                      _epilogued_case(matrix, count, stated, sides, compute=jnp.float32)):
        assert not unmatched.kind.epilogued and _route(unmatched) == "xla", unmatched.kind


@pytest.mark.parametrize(("timed", "matrix"), RECEIPTS.values(), ids=RECEIPTS)
def test_a_receipts_epilogue_is_the_form_its_program_states_and_a_named_one_another(timed, matrix):
    """The epilogue a receipt timed (`grouped_cells.EPILOGUED`) is the form `hooks.consumer_form` states of
    the consumer program `fused_gemm` rewrites for it (`_rewritten_consumer`: its sides, then the product's
    fp32 sums), written inline or through a call of its own (a jitted helper, run in the program as the
    kernel's body runs it), the value it returns among it; the same consumer naming its fp32 product
    (`checkpoint_name`, which `fused_gemm._named` lifts to a second output the launch writes: the product
    itself) states another form, which takes no receipt's cell (train 1526's review F1: its equations alone
    matched `CONVERTED`)."""
    from jax.ad_checkpoint import checkpoint_name

    from dew.nn.kernels import fused_gemm
    from dew.nn.kernels.templates.gemm.hooks import StatedEpilogue, consumer_form

    rows, width = timed.fewest, matrix[1]
    sides = residuals(timed.epilogue or ())
    held = [jnp.full((rows, width), 0.5 + place, jnp.float32) for place in range(sides)]
    acc = jnp.linspace(-3.0, 3.0, rows * width, dtype=jnp.float32).reshape(rows, width)

    def stated(consumer) -> tuple:
        return consumer_form(fused_gemm._rewritten_consumer(consumer, held, acc)[2], sides)

    def inline(values, acc):
        return consumed(acc, *values)

    def called(values, acc):
        return jax.jit(consumed)(acc, *values)

    def named(values, acc):
        return consumed(checkpoint_name(acc, "acc"), *values)

    assert stated(inline) == stated(called) == timed.epilogue
    lifted, names = fused_gemm._named(named, held, acc)
    outputs, kept = lifted(held, acc)
    assert names == ("acc",)
    np.testing.assert_array_equal(np.asarray(kept[0]), np.asarray(acc))
    np.testing.assert_array_equal(np.asarray(outputs, np.float32), np.asarray(inline(held, acc), np.float32))
    form = stated(lifted)
    assert form != timed.epilogue
    assert not _epilogued_case(matrix, rows, StatedEpilogue(consumed, form), sides).kind.epilogued
