"""`hooks.Parted`: a prologue over rows of column ranges side by side (a model's streams `[..., streams,
depth]` laid `[rows, streams * depth]`, summed into one projection), each range read where it lies by the
template's launches, held to check 1 against XLA's program of the streams split and summed."""
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import KernelCase
from generation_support import INTERPRETS, lowers
from kernel_compile import compile_mosaic_kernels, lowered_for, mosaic_failures
from reference_error import assert_as_exact

from dew.nn.kernels import gemm, generation, grouped_matmul, tuning
from dew.nn.kernels.templates.gemm import Gather
from dew.nn.kernels.templates.gemm.hooks import Hooks, Parted, held_tiles
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.kernels.templates.product import declared
from dew.nn.programs import held_bytes

pytestmark = pytest.mark.kernel

SIZES = (0, 70, 1, 129, 56, 0)
ROWS, DEPTH, WIDTH = sum(SIZES), 128, 128
SEEDS = 8


def _wide(x):
    return x.astype(jnp.promote_types(x.dtype, jnp.float32))


def stream_sum(*streams):
    """The streams' sum, formed at least in fp32 and rounded once to their dtype."""
    return functools.reduce(jnp.add, map(_wide, streams)).astype(streams[0].dtype)


def weighted_sum(*operands):
    """The streams (`operands`' first half) each scaled by its row weights (`[rows]`, the second half), summed
    at least in fp32 and rounded once to their dtype: a hyper-connection's streams read into a layer."""
    streams, weights = operands[:len(operands) // 2], operands[len(operands) // 2:]
    terms = (_wide(each) * weight[:, None] for each, weight in zip(streams, weights, strict=True))
    return functools.reduce(jnp.add, terms).astype(streams[0].dtype)


def _parted(x, w, weights: tuple, sizes, parts: int, **options):
    """`gemm.gemm` of `x`'s `parts` column ranges summed (weighted by `weights`, a `[rows]` vector each, where
    given) by `w`."""
    prologue = Hook(Parted(weighted_sum if weights else stream_sum, parts),
                    tuple(Side(weight, ("rows",)) for weight in weights))
    return gemm.gemm(x, w, sizes, prologue=prologue, out_dtype=x.dtype, **options)


def _summed_product(x, w, *weights, sizes, parts: int, wide):
    """The streams of `x` split, scaled, summed and rounded to `x`'s dtype, then multiplied in `wide`."""
    streams = [each.astype(wide) for each in jnp.split(x, parts, axis=-1)]
    terms = streams if not weights else [each * weight.astype(wide)[:, None]
                                         for each, weight in zip(streams, weights, strict=True)]
    rows = functools.reduce(jnp.add, terms).astype(x.dtype).astype(wide)
    out = jnp.dot(rows, w.astype(wide)) if sizes is None else jax.lax.ragged_dot(rows, w.astype(wide), sizes)
    return out.astype(x.dtype)


def _draw(parts: int, weighted: bool, matrix: tuple | None = None):
    """A seed's rows of `parts` ranges, a matrix of shape `matrix` where given, a `[rows]` weight a range
    where `weighted`, and a cotangent `[rows, WIDTH]`."""
    def draw(seed):
        rng = np.random.default_rng(seed)
        weights = tuple(jnp.asarray(rng.uniform(0.5, 1.5, size=(ROWS,)), jnp.float32)
                        for _ in range(parts if weighted else 0))
        matrices = () if matrix is None else (
            jnp.asarray(rng.normal(size=matrix) / np.sqrt(parts * DEPTH), jnp.bfloat16),)
        return (jnp.asarray(rng.normal(size=(ROWS, parts * DEPTH)), jnp.bfloat16), *matrices, *weights,
                jnp.asarray(rng.normal(size=(ROWS, WIDTH)), jnp.bfloat16))

    return draw


def _held_with_gradients(parts: int, sizes, kernel: str | None, *, weighted: bool = False):
    """`gemm.gemm` of rows of `parts` ranges summed, its value and gradients, on `kernel`'s launches
    (interpreted; None: whichever the selector takes), held to check 1 against the streams split, summed and
    multiplied; the ranged launches it took, each launch's kind and ranges."""
    matrix = (len(SIZES), DEPTH, WIDTH) if sizes is not None else (DEPTH, WIDTH)

    def dew(x, w, *rest):
        *weights, cotangent = rest

        def product(x, w, *weights):
            return _parted(x, w, weights, sizes, parts, interpret_on_cpu=True)

        with generation.chosen(**({} if kernel is None else {"grouped_matmul": kernel})):
            y, pull = jax.vjp(product, x, w, *weights)
            return (y, *pull(cotangent))

    def plain(x, w, *rest, wide=jnp.float32):
        *weights, cotangent = rest
        product = functools.partial(_summed_product, sizes=sizes, parts=parts, wide=wide)
        y, pull = jax.vjp(product, x, w, *weights)
        return (y, *pull(cotangent))

    draw = _draw(parts, weighted, matrix)
    with generation.assumed("sm90"):
        with tuning.seen() as launched:
            jax.eval_shape(dew, *draw(0))
        assert_as_exact(dew, jax.jit(plain), draw, f"{parts} ranges on {kernel}", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64))
    return _ranged(launched)


def _ranged(launched, *, gathered: bool = False) -> set:
    """Each launch with a prologue among `launched` (`tuning.seen`'s), of rows a table gathers where
    `gathered`: its kind and its rows' ranges."""
    return {(type(each.op), each.arguments.arguments["hooks"].ranges) for each in launched
            if each.arguments.arguments["hooks"].prologue is not None
            and (not gathered or each.arguments.arguments.get("gather") is not None)}


@INTERPRETS
@pytest.mark.parametrize("kernel", ["mosaic", "xla"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize(("parts", "weighted"), [(1, False), (4, False), (4, True), (8, False)])
def test_a_parted_products_value_and_gradients_hold_check_1(kernel, grouped, parts, weighted):
    """A product of rows `[rows, parts * depth]` whose prologue sums its `parts` column ranges (weighted by a
    row vector each, or not), dense and grouped, its value and every gradient (the rows', the matrix's, each
    weight's) on an sm90's launches interpreted and on XLA's program, on par with the streams split, summed
    and multiplied (check 1) against float64. On the launches its forward reads every range where it lies,
    one launch of `parts` ranges (`Hooks.ranges`; one range the prologue's plain launch), and any launch
    of its prologue (its kernel gradient's, where it forms its rows) reads them so too."""
    sizes = jnp.asarray(SIZES, jnp.int32) if grouped else None
    ranged = _held_with_gradients(parts, sizes, kernel, weighted=weighted)
    if kernel == "mosaic":
        assert (grouped_matmul.MosaicGmm, parts) in ranged and {each for _, each in ranged} == {parts}, ranged
    else:
        assert not ranged, ranged


@INTERPRETS
def test_sixteen_streams_summed_into_a_product_hold_check_1():
    """No cap on the ranges: sixteen streams summed into a dense product, on whichever route an sm90's
    selector takes, its value and gradients on par with the streams split and summed (check 1)."""
    _held_with_gradients(16, None, None)


@INTERPRETS
@pytest.mark.parametrize("gpu", ["sm90", "sm100"])
@pytest.mark.parametrize("kernel", ["mosaic", "xla"])
@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize(("parts", "weighted"), [(1, False), (4, True)])
def test_a_parted_kernel_gradient_holds_check_1(gpu, kernel, grouped, parts, weighted):
    """`gemm.gemm_t` of rows `[rows, parts * depth]` whose prologue sums its ranges (weighted or not) by a
    cotangent, dense and grouped, on an sm90's and an sm100's launches interpreted (the consumers' prologue,
    and tcgen05's rewriting role's, `mosaic_tgmm._role_prologue`) and on XLA's program, on par with each
    group's summed rows transposed times its cotangent (check 1) against float64; on the launches one
    kernel gradient of `parts` ranges, each read where it lies."""
    sizes = jnp.asarray(SIZES, jnp.int32) if grouped else None
    draw = _draw(parts, weighted)

    def dew(x, *rest):
        *weights, cotangent = rest
        prologue = Hook(Parted(weighted_sum if weights else stream_sum, parts),
                        tuple(Side(weight, ("rows",)) for weight in weights))
        with generation.chosen(grouped_matmul=kernel):
            return gemm.gemm_t(x, cotangent, sizes, prologue=prologue, out_dtype=jnp.float32,
                               interpret_on_cpu=True)

    def plain(x, *rest, wide=jnp.float32):
        *weights, cotangent = rest
        streams = [each.astype(wide) for each in jnp.split(x, parts, axis=-1)]
        terms = streams if not weights else [each * weight.astype(wide)[:, None]
                                             for each, weight in zip(streams, weights, strict=True)]
        rows = functools.reduce(jnp.add, terms).astype(x.dtype).astype(wide)
        ends = np.cumsum(SIZES if grouped else (ROWS,))
        return jnp.stack([rows[end - size:end].T @ cotangent[end - size:end].astype(wide)
                          for size, end in zip(SIZES if grouped else (ROWS,), ends, strict=True)])

    with generation.assumed(gpu):
        with tuning.seen() as launched:
            jax.eval_shape(dew, *draw(0))
        expected = {(grouped_matmul.MosaicTgmm, parts)} if kernel == "mosaic" else set()
        assert _ranged(launched) == expected, (_ranged(launched), expected)
        assert_as_exact(dew, jax.jit(plain), draw, f"a kernel gradient of {parts} ranges on {kernel}",
                        seeds=SEEDS, truth_fn=functools.partial(plain, wide=jnp.float64))


@INTERPRETS
@pytest.mark.parametrize("kernel", ["mosaic", "xla"])
def test_a_parted_kernel_gradient_stored_through_an_epilogue_of_its_extent_holds_check_1(kernel):
    """`gemm.gemm_t` of four ranges summed whose epilogue reads its output's extent (each sum over the
    gradient's depth, one range's: `sums / sums.shape[-2]`), on an sm90's launch interpreted and on XLA's
    program, on par with the plain gradient so divided (check 1): the launch binds its epilogue at one
    range's depth, not the rows' four."""
    parts = 4
    draw = _draw(parts, weighted=False)

    def dew(x, cotangent):
        with generation.chosen(grouped_matmul=kernel):
            return gemm.gemm_t(x, cotangent, None, prologue=Hook(Parted(stream_sum, parts), ()),
                               out_dtype=jnp.float32, epilogue=lambda sums: sums / sums.shape[-2],
                               interpret_on_cpu=True)

    def plain(x, cotangent, wide=jnp.float32):
        rows = functools.reduce(jnp.add, [each.astype(wide) for each in jnp.split(x, parts, axis=-1)])
        return (rows.astype(x.dtype).astype(wide).T @ cotangent.astype(wide) / DEPTH)[None]

    with generation.assumed("sm90"):
        with tuning.seen() as launched:
            jax.eval_shape(dew, *draw(0))
        expected = {(grouped_matmul.MosaicTgmm, parts)} if kernel == "mosaic" else set()
        assert _ranged(launched) == expected, (_ranged(launched), expected)
        assert_as_exact(dew, jax.jit(plain), draw, f"a divided kernel gradient on {kernel}", seeds=SEEDS,
                        truth_fn=functools.partial(plain, wide=jnp.float64))


def test_eight_ranges_summed_each_read_at_its_first_use_hold_three_tiles():
    """`hooks.held_tiles`, `programs.held_bytes` of a prologue's tiles with its side tiles read at their first
    use (`delayed`): eight ranges summed hold three tiles at once (the sum so far, the next range and its
    widened value), where read from the start all eight are held beside the first one widened; a prologue
    returning a side tile as it is (one range of two) holds that one, loaded as its output is read."""
    tiles = (jax.ShapeDtypeStruct((64, 128), jnp.bfloat16),) * 8
    jaxpr = jax.make_jaxpr(stream_sum)(*tiles).jaxpr

    def tiled(var):
        return int(var.aval.shape == tiles[0].shape)

    late = held_bytes(jaxpr, jaxpr.eqns, delayed=jaxpr.invars[1:], weight=tiled)
    assert (held_tiles(stream_sum, tiles), late, held_bytes(jaxpr, jaxpr.eqns, weight=tiled)) == (3, 3, 9)
    assert held_tiles(lambda first, side: side, tiles[:2]) == 1


GATHERED = {"one bank": (8, (8,), True), "ragged banks": (200, SIZES, False)}
"""Each gathered parted product's tokens, its banks' rows (their sum the rows gathered) and whether its
table is a permutation (else drawn with repeats, some tokens read twice)."""


@INTERPRETS
@pytest.mark.parametrize("kernel", ["mosaic", "xla"])
@pytest.mark.parametrize("gpu", ["sm90", "sm100"])
@pytest.mark.parametrize("shape", list(GATHERED))
def test_a_parted_product_of_gathered_rows_holds_check_1(shape, gpu, kernel):
    """`gemm.gemm` of a parted prologue over rows a table gathers (row 17035): an expert projection over a
    token stream's four ranges summed, each gathered row its token's in every range. Value and every
    gradient (the tokens', the banks') on par with the tokens gathered, their ranges summed and multiplied
    (check 1) against float64, on an sm90's and an sm100's launches interpreted and on XLA's program: 8 rows
    of 4 by 128 a permutation gathers into one bank's 8 (`[1, 128, 256]`), and 256 rows of 200 tokens into
    ragged banks, some tokens read twice; the forward's launch reading each range where its table says
    (`mosaic_gpu.GatheredRange`), no operand formed apart."""
    tokens, banks, permuted = GATHERED[shape]
    sizes, width = jnp.asarray(banks, jnp.int32), 256 if len(banks) == 1 else WIDTH
    rows = sum(banks)

    def draw(seed):
        rng = np.random.default_rng([seed, 17035])
        table = rng.permutation(rows) if permuted else rng.integers(0, tokens, rows)
        return (jnp.asarray(rng.normal(size=(tokens, 4 * DEPTH)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(len(banks), DEPTH, width)) / np.sqrt(4 * DEPTH), jnp.bfloat16),
                jnp.asarray(table, jnp.int32), jnp.asarray(rng.normal(size=(rows, width)), jnp.bfloat16))

    def dew(x, w, table, cotangent):
        def product(x, w):
            return gemm.gemm(x, w, sizes, gather=table, prologue=Hook(Parted(stream_sum, 4), ()),
                             out_dtype=x.dtype, interpret_on_cpu=True)

        with generation.chosen(grouped_matmul=kernel):
            y, pull = jax.vjp(product, x, w)
            return (y, *pull(cotangent))

    def plain(x, w, table, cotangent, wide=jnp.float32):
        y, pull = jax.vjp(lambda x, w: _summed_product(x[table], w, sizes=sizes, parts=4, wide=wide), x, w)
        return (y, *pull(cotangent))

    with generation.assumed(gpu):
        with tuning.seen() as launched:
            jax.eval_shape(dew, *draw(0))
        assert ((grouped_matmul.MosaicGmm, 4) in _ranged(launched, gathered=True)) == (kernel == "mosaic")
        assert_as_exact(dew, jax.jit(plain), draw, f"a parted product of gathered rows: {shape} on {kernel}",
                        seeds=SEEDS, truth_fn=functools.partial(plain, wide=jnp.float64))


@pytest.mark.parametrize("gradient", [False, True])
def test_a_parted_products_case_is_its_formed_rows_products(gradient):
    """The grouped selector reads a product (or kernel gradient) of rows in four column ranges as the one
    of the rows its prologue forms: its case's rows, depth and width, and its cell (the receipts it is
    keyed by), those of the same call of one range's rows, so a parted call takes its formed product's
    route."""
    rows, parts, depth, width = 4096, 4, 640, 1024
    x = jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16)
    sizes = jax.ShapeDtypeStruct((1,), jnp.int32)

    def case(ranges):
        tokens = jax.ShapeDtypeStruct((rows, ranges * depth), jnp.bfloat16)
        hooks = Hooks(stream_sum, (("rows", "depth"),) * (ranges - 1), ranges=ranges)
        if gradient:
            call = grouped_matmul.tgmm_call(tokens, jax.ShapeDtypeStruct((rows, width), jnp.bfloat16), sizes,
                                            (tokens,) * (ranges - 1), out_dtype=jnp.float32, hooks=hooks,
                                            interpret=False, dense=True)
        else:
            call = grouped_matmul.gmm_call(tokens, jax.ShapeDtypeStruct((1, depth, width), jnp.bfloat16),
                                           sizes, (tokens,) * (ranges - 1), out_dtype=jnp.bfloat16,
                                           trans_rhs=False, hooks=hooks, interpret=False, dense=True)
        product = declared(x.dtype, None, outputs=(jnp.dtype(jnp.float32 if gradient else jnp.bfloat16),),
                           operands=(x.dtype, x.dtype))
        return grouped_matmul.grouped_case(*call, product=product, whole=True)

    with generation.assumed("sm90"):
        parted, alone = case(parts), case(1)
    assert (parted.extents, parted.cell) == (alone.extents, alone.cell), (parted, alone)


def test_a_parted_products_price_reads_every_range():
    """The planner prices a launch of rows in column ranges (`Hooks.ranges`) as reading every range: an
    sm90's dense product of 8192 rows of four 2048-wide ranges by 128 columns (its rows' reads its time)
    weighs over twice the product of one range's rows at the same tile, so its tile is derived for the
    bytes it moves, not for a quarter of them."""
    rows, streams, depth, width = 8192, 4, 2048, 128
    launch = grouped_matmul.MosaicGmm()

    def bound(ranges):
        x = jax.ShapeDtypeStruct((rows, ranges * depth), jnp.bfloat16)
        return launch.bind(x, jax.ShapeDtypeStruct((1, depth, width), jnp.bfloat16),
                           jax.ShapeDtypeStruct((1,), jnp.int32), (x,) * (ranges - 1), out_dtype="bfloat16",
                           trans_rhs=False, interpret=False, dense=True,
                           hooks=Hooks(stream_sum, (("rows", "depth"),) * (ranges - 1), ranges=ranges))

    with generation.assumed("sm90"):
        target = generation.gpu_target()
        parted, alone = bound(streams), bound(1)
        tile = launch.derived(parted, target)
        seconds = [launch._walk_seconds(each, tile, target) for each in (alone, parted)]
    assert seconds[1] > 2 * seconds[0], (tile, seconds)


def _step_case(rows: int, streams: int, depth: int, width: int) -> KernelCase:
    """A training step of a projection of `streams` weighted streams of `depth` summed (`weighted_sum`):
    its value and every gradient."""
    def step(x, w, weights, cotangent):
        def product(x, w, weights):
            return _parted(x, w, tuple(weights), None, streams)

        y, pull = jax.vjp(product, x, w, weights)
        return (y, *pull(cotangent))

    operands = (jax.ShapeDtypeStruct((rows, streams * depth), jnp.bfloat16),
                jax.ShapeDtypeStruct((depth, width), jnp.bfloat16),
                jax.ShapeDtypeStruct((streams, rows), jnp.float32),
                jax.ShapeDtypeStruct((rows, width), jnp.bfloat16))
    return KernelCase(f"{streams} streams {rows}x{depth}x{width}", lambda: (step, operands))


def _kernel_gradient_case(rows: int, streams: int, depth: int, width: int) -> KernelCase:
    """A kernel gradient (`gemm.gemm_t`) of `streams` streams of `depth` summed, by a `width`-wide
    cotangent."""
    def gradient(x, cotangent):
        return gemm.gemm_t(x, cotangent, None, prologue=Hook(Parted(stream_sum, streams), ()),
                           out_dtype=jnp.float32)

    operands = (jax.ShapeDtypeStruct((rows, streams * depth), jnp.bfloat16),
                jax.ShapeDtypeStruct((rows, width), jnp.bfloat16))
    return KernelCase(f"{streams} streams' kernel gradient {rows}x{depth}x{width}",
                      lambda: (gradient, operands))


def _gathered_case(tokens: int, slots: int, depth: int, width: int, groups: int, *,
                   gradient: bool = False) -> KernelCase:
    """An expert projection (`gemm.gemm`, or its kernel gradient `gemm.gemm_t` where `gradient`) of `tokens`
    tokens' four streams of `depth` summed, each token at `slots` rows of a sort's order of them
    (`Gather(order, slots, in_range=True)`, `Combined.rows`'), into `groups` banks of `width`."""
    rows = tokens * slots
    prologue = Hook(Parted(stream_sum, 4), ())

    def projected(x, other, order, sizes):
        gather = Gather(order, slots, in_range=True)
        if gradient:
            return gemm.gemm_t(x, other, sizes, prologue=prologue, gather=(gather, None),
                               out_dtype=jnp.float32)
        return gemm.gemm(x, other, sizes, gather=gather, prologue=prologue, out_dtype=x.dtype)

    other = (rows, width) if gradient else (groups, depth, width)
    operands = (jax.ShapeDtypeStruct((tokens, 4 * depth), jnp.bfloat16),
                jax.ShapeDtypeStruct(other, jnp.bfloat16), jax.ShapeDtypeStruct((rows,), jnp.int32),
                jax.ShapeDtypeStruct((groups,), jnp.int32))
    kind = "kernel gradient" if gradient else "projection"
    return KernelCase(f"gathered streams' {kind} {tokens}x{slots}x{depth}x{width}",
                      lambda: (projected, operands))


@pytest.mark.parametrize("name", [pytest.param(gpu, marks=lowers(gpu)) for gpu in ("sm90", "sm100", "sm103")])
def test_gathered_rows_ranges_launches_lower_reading_each_range_where_its_table_says(name):
    """An expert projection of 4096 tokens' four streams of 1024 summed, each token at eight rows of a sort's
    order (`Combined.rows`), into eight banks of 1024, and its kernel gradient by a 128-wide cotangent,
    compiled for a compile-only `name`: no compile refuses either (a spill, `report.refused`: a producer
    gathering the rows and their three further ranges, `allocations.gathered_streams`), each reading every
    range where its table says (`mosaic_gpu.GatheredRange`), no operand formed apart, nor the tokens copied
    to the routed rows' extent (eight times theirs) for their further ranges' reads."""
    from jax.extend.mlir import ir

    def shapes(operation):
        # Every value the operation and its regions' operations make, by its tensor's shape.
        yield from (tuple(ir.RankedTensorType(result.type).shape) for result in operation.results
                    if ir.RankedTensorType.isinstance(result.type))
        for region in operation.regions:
            for block in region.blocks:
                for inner in block.operations:
                    yield from shapes(inner.operation)

    cases = [_gathered_case(4096, 8, 1024, 1024, 8), _gathered_case(4096, 8, 1024, 128, 8, gradient=True)]
    with generation.assumed(name), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as compiled:
        records = compile_mosaic_kernels(cases, name)
        # The program the GPU runs: its launch's operands, never the portable branch's gathered rows.
        made = set(shapes(lowered_for(*cases[0].call(), name).compiler_ir().operation))
    assert not (failed := mosaic_failures(records)), "\n".join(failed)
    ranged = _ranged(compiled, gathered=True)
    assert ranged == {(grouped_matmul.MosaicGmm, 4), (grouped_matmul.MosaicTgmm, 4)}, ranged
    assert (4096 * 8, 4 * 1024) not in made, made


@pytest.mark.parametrize(("name", "cases", "expected"), [
    pytest.param("sm90", (_step_case(8192, 4, 1024, 1024), _kernel_gradient_case(8192, 4, 1024, 128),
                          _step_case(8192, 8, 512, 1024)),
                 {grouped_matmul.MosaicGmm, grouped_matmul.MosaicTgmm}, marks=lowers("sm90")),
    pytest.param("sm100", (_step_case(8192, 4, 1024, 1024), _kernel_gradient_case(8192, 4, 1024, 128)),
                 {grouped_matmul.MosaicGmm, grouped_matmul.MosaicTgmm}, marks=lowers("sm100")),
    pytest.param("sm103", (_kernel_gradient_case(8192, 4, 1024, 128),), {grouped_matmul.MosaicTgmm},
                 marks=lowers("sm103"))])
def test_a_parted_projections_launches_lower_reading_each_range_where_it_lies(name, cases, expected):
    """A step of a projection of four weighted streams of 1024 summed (8192 rows, 1024 columns), and a kernel
    gradient of four streams by 128 columns (on sm90 a step of eight streams of 512 too, each range's tile
    read at its first use, `hooks.lazily_called`), compiled for a compile-only `name`: no compile refuses a
    launch of ranges (a spill, `report.refused`), the forward's and the kernel gradient's each reading its
    ranges where they lie (on sm100 and sm103 the kernel gradient's prologue its rewriting role's,
    `mosaic_tgmm._role_prologue`)."""
    with generation.assumed(name), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as compiled:
        records = compile_mosaic_kernels(list(cases), name)
    assert not (failed := mosaic_failures(records)), "\n".join(failed)
    ranged = {type(each.op) for each in compiled if each.arguments.arguments["hooks"].ranges > 1}
    assert ranged == expected, (ranged, expected)
