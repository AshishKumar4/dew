"""The GEMM template's gathered rows (row 1376): a mixture of experts' sort fused into the rows' loads
(`mosaic_gpu.gmm`'s `gather`), a kernel gradient's operands read so (`mosaic_tgmm.tgmm`'s)."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from fla_gdn_support import KernelCase
from gathered_walks import gathered_kernel
from generation_support import COMPILES_ON_CPU, INTERPRETS, cublas_compiled, lowers
from kernel_compile import compile_mosaic_kernels, mosaic_failures
from map_judge import marked_seeds
from reference_error import assert_as_exact

from dew.nn.kernels import formats, gemm, generation, grouped_matmul, tuning
from dew.nn.kernels.templates import product, refusals, rings
from dew.nn.kernels.templates.gemm import Gather, mosaic_gpu, mosaic_tgmm, pricing, row_tiles, tiling
from dew.nn.kernels.templates.hooks import Hook, Side

SEEDS = 8
"""The gathered product's check-1 seeds, the template's grouped products' count."""

SIGNED_ENTRIES = np.asarray([-1, -200, 199, 230], np.int32)
"""Table entries of 200 tokens a gather reads as `lhs[gather]` reads them (`mosaic_gpu._row_table`): the last
token from the end, the first, the last, and past the last (clipped)."""


def a_gathered_product_is_on_par(interpret: bool = False, *, paired: bool = False, scattered: bool = False,
                                 pinned: bool = True, cublas: bool = False):
    """`gmm`'s `gather` through `grouped_matmul.MosaicGmm`, held to the selector's route without it;
    `cublas`, the default form also held to cuBLAS on the same inputs (row 5491)."""
    tiles = tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family='wgmma')
    # NumPy's, formed on no device: a GPU tier's prepare computes on none (its default a compile-only GPU's).
    sizes, depth = np.asarray([70, 0, 129, 51], np.int32), 128
    # A pair summed apart (into fp32 above the default precision) carries four accumulators, which the
    # cooperative 128 x 128 tile's threads spill (the compile gate's "paired forward exact fp32" on a
    # GH200): a pin of it is refused, and its 128 x 64 holds them.
    apart = paired and product.declared(jnp.bfloat16, None, outputs=(jnp.float32,)).promoted
    refused, tiles = (tiles, dataclasses.replace(tiles, block_n=64)) if apart else (None, tiles)

    def draw(seed):
        rng = np.random.default_rng(seed)
        tokens = rng.normal(size=(200, depth)).astype(jnp.bfloat16)
        table = rng.permutation(np.concatenate([np.arange(150), rng.integers(0, 200, 102),
                                                SIGNED_ENTRIES])).astype(np.int32)
        matrices = (rng.normal(size=(2, 4, depth, 256)) / np.sqrt(depth)).astype(jnp.bfloat16)
        slots = rng.permutation(256).astype(np.int32)
        return tokens, table, matrices, slots

    def through(kernel, pin=tiles if pinned else None):
        def run(tokens, table, matrices, slots):
            # The call through Dew's selector (`grouped_matmul` chosen `kernel`): the template's at the pinned
            # tile, or XLA's ragged dot of the gathered rows as they are (bf16 products summed into fp32), its
            # rows stored at their slots; the float64 truth XLA's over the gate's widened draws.
            wide = jnp.promote_types(tokens.dtype, jnp.float32)
            pins = {} if pin is None else {grouped_matmul.MosaicGmm: pin}
            with generation.chosen(grouped_matmul=kernel), tuning.pinned(pins):
                outs = gemm.gemm(tokens, matrices[0], sizes, out_dtype=wide,
                                 out_dtypes=(wide,) * 2 if paired else None,
                                 paired=matrices[1] if paired else None, gather=table,
                                 scatter=slots if scattered else None, interpret_on_cpu=interpret)
            return jnp.stack(outs) if paired else outs
        return run

    def by_cublas(tokens, table, matrices, slots):
        # cuBLAS's GEMM of each group's gathered rows by its matrix into fp32 (XLA's dot, its Triton GEMMs
        # off: `generation_support.cublas_compiled`; on a Hopper XLA calls it through cuBLASLt,
        # `__cublas$lt$matmul`), the groups' rows and the unrouted rows' zeros placed as the product places
        # them, its rows stored at their slots: no arithmetic past the library's.
        rows = tokens[table]
        firsts = np.concatenate([[0], np.cumsum(np.asarray(sizes))])

        def product(matrices):
            parts = [jnp.dot(rows[first:last], matrix, preferred_element_type=jnp.float32)
                     for first, last, matrix in zip(firsts[:-1], firsts[1:], matrices, strict=True)]
            out = jnp.concatenate([*parts, jnp.zeros((rows.shape[0] - firsts[-1], 256), jnp.float32)])
            return jnp.zeros_like(out).at[slots].set(out) if scattered else out

        return jnp.stack([product(matrices[0]), product(matrices[1])]) if paired else product(matrices[0])

    library = ({'library_fn': cublas_compiled(by_cublas, "__cublas$lt$matmul"), 'library_row': 5491,
                'library_leaves': ("",)} if cublas else {})
    if refused is not None and pinned:
        with pytest.raises(tuning.Unpinnable):
            jax.eval_shape(through("mosaic", refused), *draw(0))
    # One site a variant: a store of compiled truths holds one site a label.
    variant = " ".join(name for name, on in (("paired", paired), ("scattered", scattered), ("pinned", pinned),
                                             ("cublas", cublas)) if on)
    with tuning.seen() as launches:
        assert_as_exact(jax.jit(through("mosaic")), jax.jit(through("xla")), draw,
                        f"a gathered grouped product: {variant or 'derived'}", seeds=SEEDS,
                        truth_fn=through("xla"), **library)
    taken = [observed.config for observed in launches if type(observed.op) is grouped_matmul.MosaicGmm]
    assert taken and all(config == tiles for config in taken) if pinned else taken, taken


def _strided_gathers(tokens, table, plain, at: int | None = None):
    """`plain @ tokens[table[:, 0]]` via `gathered_walks.gathered_kernel`, column zero of stride two;
    else flat from `at`, past int32 in `test_a_gathered_rings_steps_past_int32s_reach_lower_for_cuda`"""
    (height, width), rows = STRIDED_BLOCK, plain.shape[0]

    def views(operands, tile):
        del tile
        x_gmem, table_gmem, w_gmem, _ = operands

        def entries(step):
            return (rings.Rows(table_gmem.at[:, 0], step * height, (0,), 1) if at is None
                    else rings.Rows(table_gmem, at, (0,), 1))

        return {"x": (x_gmem, entries), "w": (w_gmem, lambda step: (0, step))}

    blocks = {"x": ((height, width), jnp.bfloat16), "w": ((rows, height), jnp.bfloat16)}
    kernel = gathered_kernel(blocks, ("x",), (plain.shape[1] // height,), views, (rows, width), stages=2,
                             out=jax.ShapeDtypeStruct((rows, width), jnp.float32), stored=True,
                             name="strided_gathers")
    return kernel(tokens, table, plain)


STRIDED_BLOCK = (64, 64)
"""`_strided_gathers`' gathered step: 64 rows, a tcgen05 product's least depth (eight 8-row tiles over the
issuing warpgroup's load warps)."""


def a_gathered_ring_reads_a_strided_tables_entries() -> None:
    """`_strided_gathers` on Blackwell, the only GPU where its load warps run: column zero at stride two
    gathers each step's own token's rows."""
    (height, width), steps, rows = STRIDED_BLOCK, 2, 128
    table = np.concatenate([np.tile([0, 1], (height, 1)), np.tile([1, 0], (height, 1))]).astype(np.int32)

    def gathered(tokens, plain):
        return _strided_gathers(tokens, jnp.asarray(table, jnp.int32), plain)

    def first(tokens, plain):
        return jnp.dot(plain, tokens[jnp.asarray(table[:, 0], jnp.int32)], preferred_element_type=jnp.float32)

    def draw(seed):
        rng = np.random.default_rng([seed, 9])
        return (rng.normal(size=(2, width)).astype(jnp.bfloat16),
                rng.normal(size=(rows, steps * height)).astype(jnp.bfloat16))

    with generation.assumed("sm100"):
        assert_as_exact(gathered, jax.jit(first), draw, "a gathered ring over a strided table", seeds=SEEDS,
                        truth_fn=lambda tokens, plain: plain @ tokens[jnp.asarray(table[:, 0], jnp.int32)])


KERNEL_GRADIENT_TILES = {"sm90": tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family='wgmma'),
                         "sm100": tiling.Tiles(128, 128, 64, 4, 1, family='tcgen05')}
"""A gathered kernel gradient's tile on each family whose producer gathers its rings' rows: Hopper's
producer warpgroup's cp.async gathers and Blackwell's load warp's TMA four-row gathers (row 1376)."""


def a_gathered_kernel_gradient_is_its_gathered_rows_gradient(interpret=False, splits: int = 1,
                                                            tiles: tiling.Tiles | None = None) -> tuple:
    """`mosaic_tgmm.tgmm`'s `gather` (row 1376), the tokens a mixture of experts' slots read and a
    scattered product's cotangent at its slots; integers, every sum exact. Its tokens, cotangent, table."""
    from reference_error import ahead_arm

    tiles = dataclasses.replace(tiles or KERNEL_GRADIENT_TILES["sm90"], splits=splits)
    sizes = np.asarray([70, 0, 129, 51], np.int32)
    # NumPy's, as a site's draws are: a GPU tier's prepare computes on no device.
    rng = np.random.default_rng(11)
    tokens = rng.integers(-3, 4, size=(200, 256)).astype(jnp.bfloat16)
    table = rng.permutation(np.concatenate([np.arange(150), rng.integers(0, 200, 107)])).astype(np.int32)
    cotangent = rng.integers(-3, 4, size=(257, 128)).astype(jnp.bfloat16)
    slots = rng.permutation(257).astype(np.int32)
    gradient = functools.partial(mosaic_tgmm.tgmm, group_sizes=sizes, tiles=tiles, out_dtype=jnp.float32,
                                 multiprocessors=4 if interpret else 132, interpret=interpret)

    def gathered(rows, columns, *tables):
        return gradient(rows, columns, gather=(*tables, None)[:2])

    # Each program compiled in a tier's prepare (`ahead_arm`), one a label.
    for name, tables, rows, columns in (("tokens", (table,), tokens[table], cotangent),
                                        ("both", (table, slots), tokens[table], cotangent[slots])):
        label = f"a gathered kernel gradient of {name}: {splits} splits"
        found = ahead_arm(jax.jit(gathered), label)(tokens, cotangent, *tables)
        expected = ahead_arm(jax.jit(gradient), f"{label}, gathered first")(rows, columns)
        np.testing.assert_array_equal(np.asarray(found), np.asarray(expected))
    return tokens, cotangent, table


def a_blackwells_gathered_product_is_its_gathered_rows_product(interpret_on_cpu: bool = False):
    """`gathered.Committed`: tcgen05's load warp's TMA four-row gathers (row 1376); gradient tables on
    `gathered.Ring` (row 4852), mma.sync's rings whose loading consumer gathers each step's rows."""

    rng = np.random.default_rng(13)
    tokens = jnp.asarray(rng.integers(-1, 2, size=(200, 256)), jnp.bfloat16)
    matrices = jnp.asarray(rng.integers(-1, 2, size=(3, 256, 256)), jnp.bfloat16)
    table = jnp.asarray(rng.permutation(np.concatenate([rng.integers(0, 200, 380), SIGNED_ENTRIES])),
                        jnp.int32)
    slots = jnp.asarray(rng.permutation(384), jnp.int32)
    cotangent = jnp.asarray(rng.integers(-1, 2, size=(384, 256)), jnp.bfloat16)
    sizes = jnp.asarray([128, 0, 200], jnp.int32)
    options = {"out_dtype": jnp.bfloat16, "precision": "default", "interpret_on_cpu": interpret_on_cpu}
    # The template's launch named, its product at tcgen05's tile (`tuning.pinned`, a pin its legality checks).
    tile = tiling.Tiles(128, 128, 64, 4, 1, family='tcgen05')
    with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: tile}):
        got = jax.jit(lambda: gemm.gemm(tokens, matrices, sizes, gather=table, scatter=slots, **options))()
        apart = jax.jit(lambda: gemm.gemm(tokens[table], matrices, sizes, **options))()
    np.testing.assert_array_equal(np.asarray(got), np.asarray(jnp.zeros_like(apart).at[slots].set(apart)))
    gradient = {**options, "out_dtype": jnp.float32}
    with generation.chosen(grouped_matmul="mosaic"):
        got = jax.jit(lambda: gemm.gemm_t(tokens, cotangent, sizes, gather=(table, slots), **gradient))()
    expected = jax.jit(lambda: gemm.gemm_t(tokens[table], cotangent[slots], sizes, **gradient))()
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


@pytest.mark.parametrize("format_", ["mxfp8", "nvfp4"])
def test_a_blackwells_gathered_block_scaled_product_gathers_its_scales_by_its_table(format_):
    """`mxfp8_product`'s and `nvfp4_block_product`'s `gather` (row 4851): codes read where they lie by
    tcgen05's gather; rows whose quantization wrote their scales in the products' tiles (`tiled`) gathered
    alike, their scales read in rows, on the template and on XLA's route."""

    choice, form, product = {"mxfp8": ("mxfp8", formats.MxFp8, gemm.mxfp8_product),
                             "nvfp4": ("nvfp4_block", formats.NvFp4Block, gemm.nvfp4_block_product)}[format_]
    rng = np.random.default_rng(17)
    tokens = form.quantized(jnp.asarray(rng.normal(size=(300, 256)), jnp.float32))
    matrices = form.quantized(jnp.asarray(rng.normal(size=(4, 128, 256)), jnp.float32))
    blocks = jnp.asarray([1, 0, 2, 1], jnp.int32)
    table = jnp.asarray(rng.integers(0, 300, 512), jnp.int32)
    gathered = dataclasses.replace(tokens, codes=tokens.codes[table], scales=tokens.scales[table])
    named = generation.chosen(**{choice: "mosaic"})
    with generation.assumed("sm100"), named, generation.routes() as routes:
        got = jax.jit(lambda: product(tokens, matrices, blocks, out_dtype=jnp.float32, interpret_on_cpu=True,
                                      gather=table))()
        expected = jax.jit(lambda: product(gathered, matrices, blocks, out_dtype=jnp.float32,
                                           interpret_on_cpu=True))()
    assert {route.kernel for route in routes if route.choice == choice} == {"mosaic"}, routes
    np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))
    held = form.quantized(jnp.asarray(rng.normal(size=(384, 256)), jnp.float32), tiled=True)
    picks = jnp.asarray(rng.integers(0, 384, 512), jnp.int32)
    in_rows = formats.scales_in_rows(held.scales, formats.scale_extents(held))
    picked = dataclasses.replace(held, codes=held.codes[picks], scales=in_rows[picks], tiled=False)

    def planned(lhs, table):
        layouts = (formats.Laid.of(v.codes, v.codes.dtype, transpose=False) for v in (lhs, matrices))
        plan = gemm.scaled_plan(*layouts, blocks, interpret=True, dtypes=(jnp.float32,), whole=True,
                                gather=table)
        return plan(lhs, matrices)[0]

    for kernel in ("mosaic", "xla"):
        with generation.assumed("sm100"), generation.chosen(**{choice: kernel}):
            got, expected = (jax.jit(lambda lhs, table: product(lhs, matrices, blocks, out_dtype=jnp.float32,
                                                                interpret_on_cpu=True, gather=table))(*each)
                             for each in ((held, picks), (picked, None)))
            np.testing.assert_array_equal(np.asarray(jax.jit(planned)(held, picks)), np.asarray(expected))
        np.testing.assert_array_equal(np.asarray(got), np.asarray(expected))


@COMPILES_ON_CPU
@lowers("sm103")
def test_a_gathered_nvfp4_expert_bank_reads_whole_bytes_at_every_depth_step():
    """The TMA gather must prove an even column after broadcasting each step across the warp."""
    from kernel_compile import lowered_for

    def project(x, w, blocks, picks):
        rows, bank = (formats.NvFp4Block.quantized(v, tiled=True) for v in (x, w))
        return gemm.nvfp4_block_product(rows, bank, blocks, out_dtype=x.dtype, gather=picks)

    inputs = (jax.ShapeDtypeStruct((8192, 2048), jnp.bfloat16),
              jax.ShapeDtypeStruct((256, 512, 2048), jnp.bfloat16),
              jax.ShapeDtypeStruct((256,), jnp.int32), jax.ShapeDtypeStruct((65536,), jnp.int32))
    with generation.chosen(nvfp4_block="mosaic"):
        lowered_for(project, inputs, "sm103").compile()


def _walked(name: str, tiles: tiling.Tiles):
    """`mosaic_gpu._walked_rows` of 200 tokens of 128 at `tiles` on `name`'s family."""
    tokens = jnp.zeros((200, 128), jnp.bfloat16)
    family = pricing.family_of(tiles, tokens.dtype, generation.gpu_target(name))
    return functools.partial(mosaic_gpu._walked_rows, tokens, scatter=None, tiles=tiles, transpose_lhs=False,
                             dense=False, bounded=True, family=family, dtype=tokens.dtype)


def test_a_gathered_products_table_is_as_given_where_its_load_warps_bound_its_entries():
    """`mosaic_gpu._row_table`, the table a gathered product's producer reads. On Blackwell's load warps
    (`mosaic.Transport.bounds_entries`: a step's entries read within it, one past it at its last,
    `rings.Rows.window`), a table stated in range (`Gather.in_range`) as given, its slots' quotients the
    load warps', any other's rows normalized, neither extended but where it holds fewer entries than a
    tile's rows. A producer indexing plain loads at its entries (Hopper's cp.async: read past a table, which
    no TMA bounds, a GH200 faulted, CUDA_ERROR_ILLEGAL_ADDRESS), and an interpreted launch, whose slices
    clamp rather than read past, read it extended to every tile its schedule walks (`row_tiles.row_extent`),
    the rows formed of a compiled one's."""
    order = jnp.arange(256 * 8, dtype=jnp.int32)[::8]
    blackwell = _walked("sm100", tiling.Tiles(128, 128, 64, 4, 1, family='tcgen05'))
    for gather, slots in ((Gather(order, 8, in_range=True), 8), (order // 8, 1)):
        _, read, _, m, extent, _ = blackwell(gather, interpret=False)
        assert (read.table.shape[0], read.slots, m < extent) == (256, slots, True)
    _, read, _, _, _, _ = blackwell(order[:8] // 8, interpret=False)
    assert read.table.shape[0] == 128
    hopper = _walked("sm90", tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family='wgmma'))
    for interpret, slots in ((False, 1), (True, 8)):
        _, read, _, m, extent, _ = hopper(Gather(order, 8, in_range=True), interpret=interpret)
        assert (read.table.shape[0], read.slots) == (extent, slots) and extent > m


SLOT_SIZES = (70, 0, 129, 57)
"""A mixture of experts' groups of its 64 tokens' 4 slots each (`_sorted_slots`): ragged, one empty."""


def _sorted_slots(seed):
    """64 tokens, 4 experts' matrices, a router's sorted slots (`order`, a permutation of the tokens' 4
    slots each) and the product's cotangent, every value an integer: each product and sum exact."""
    rng = np.random.default_rng([seed, 17])
    return (jnp.asarray(rng.integers(-2, 3, size=(64, 128)), jnp.bfloat16),
            jnp.asarray(rng.integers(-2, 3, size=(4, 128, 128)), jnp.bfloat16),
            jnp.asarray(rng.permutation(256), jnp.int32),
            jnp.asarray(rng.integers(-2, 3, size=(256, 128)), jnp.float32))


def _slots_product(gather):
    """A gathered product's value and its tokens' and matrices' gradients, its rows the tokens at
    `gather(order)`."""
    def run(tokens, matrices, order, cotangent):
        def product(tokens, matrices):
            return gemm.gemm(tokens, matrices, jnp.asarray(SLOT_SIZES, jnp.int32), gather=gather(order),
                             out_dtype=jnp.float32, interpret_on_cpu=True)

        value, pull = jax.vjp(product, tokens, matrices)
        return (value, *pull(cotangent))

    return run


@INTERPRETS
@pytest.mark.parametrize("in_range", [True, False], ids=["in range", "normalized"])
@pytest.mark.parametrize("gpu", ["sm90", "sm100"])
def test_a_sorts_order_gathered_as_its_tokens_is_their_tables_product(gpu, in_range):
    """`Gather(order, slots=4)`: a mixture of experts' sorted slots read as their tokens (each entry's
    quotient by the top-k), on an sm90's and an sm100's launches interpreted (the producer's
    `rings.Rows.slots` where stated in range, its rows normalized in XLA where not), value and gradients
    bitwise the same call's gathering its tokens' table `order // 4`."""
    with generation.assumed(gpu), generation.chosen(grouped_matmul="mosaic"):
        for seed in range(2):
            operands = _sorted_slots(seed)
            got = jax.jit(_slots_product(lambda order: Gather(order, 4, in_range=in_range)))(*operands)
            expected = jax.jit(_slots_product(lambda order: order // 4))(*operands)
            for mine, theirs in zip(got, expected, strict=True):
                np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))


def _table_formations(lowered, entries: int) -> list:
    """A lowered program's operations making an int32 vector of `entries` or more (a gather table's): a
    table formed between its sort and its launch (a quotient, a normalization, an extension)."""
    from dew.nn.kernels import lowered as lowered_ops

    def formed(operation):
        made = lowered_ops.typed(operation.results)
        return operation.name if any(len(shape) == 1 and shape[0] >= entries and kind == "i32"
                                     for shape, kind in made) else None

    return lowered_ops.read_operations(lowered, formed)


def _sorted_slots_step(gather) -> KernelCase:
    """A step of a mixture of experts' up projection over its 4096 tokens' 8 sorted slots each, 8 experts of
    4096 slots (1024 deep, 512 wide): its rows the tokens at `gather(order)`, its value and gradients."""
    def step(tokens, matrices, order, cotangent):
        def product(tokens, matrices):
            return gemm.gemm(tokens, matrices, jnp.full((8,), 4096, jnp.int32), gather=gather(order),
                             out_dtype=jnp.bfloat16)

        value, pull = jax.vjp(product, tokens, matrices)
        return (value, *pull(cotangent))

    operands = (jax.ShapeDtypeStruct((4096, 1024), jnp.bfloat16),
                jax.ShapeDtypeStruct((8, 1024, 512), jnp.bfloat16),
                jax.ShapeDtypeStruct((32768,), jnp.int32), jax.ShapeDtypeStruct((32768, 512), jnp.bfloat16))
    return KernelCase("8 sorted slots' gathered step", lambda: (step, operands))


@pytest.mark.parametrize("name", [pytest.param("sm100", marks=lowers("sm100")),
                                  pytest.param("sm103", marks=lowers("sm103"))])
def test_a_launch_reads_a_sorts_order_as_its_tokens_with_no_table_formed(name):
    """A gathered step over a router's sorted slots (`Gather(order, slots=8, in_range=True)`), compiled for a
    compile-only Blackwell `name`: its forward's launch reads the order as the sort left it, no int32 table
    of its entries formed between (the same step gathering `order // 8` forms one), and no compile of its
    launches refuses (a spill, `refusals.refused`: each load warp bounding and dividing its entries)."""
    in_range = _sorted_slots_step(lambda order: Gather(order, 8, in_range=True))
    operands = in_range.call()[1][:3]

    def forward(gather):
        return jax.jit(lambda tokens, matrices, order: gemm.gemm(
            tokens, matrices, jnp.full((8,), 4096, jnp.int32), gather=gather(order), out_dtype=jnp.bfloat16))

    with (generation.assumed(name), jax.default_device(generation.compile_only_gpus(name)[0]),
          generation.chosen(grouped_matmul="mosaic")):
        formations = [_table_formations(forward(gather).lower(*operands), 32768)
                      for gather in (lambda order: Gather(order, 8, in_range=True), lambda order: order // 8)]
        records = compile_mosaic_kernels([in_range], name)
    assert formations[0] == [] and formations[1], formations
    assert not (failed := mosaic_failures(records)), "\n".join(failed)


_LAYER_SIZES = (70, 0, 129, 57)
"""The gathered stacked layer's groups (`_gathered_layer`): ragged, one empty."""


def _normed(x, inv_rms, weight):
    return x * inv_rms[:, None] * weight[None, :]


def _swiglu(gate, up):
    return jax.nn.silu(gate) * up


def _gathered_layer(tokens, sizes, table, inv_rms, weight, gate_w, up_w, **options):
    """The second stacked layer's gate|up over `tokens`' rows at `table`, normed by their inverse RMS and the
    norm's weight in the prologue and SwiGLU in the epilogue (`gemm.gemm`, row 5391)."""
    return gemm.gemm(tokens, gate_w, sizes, paired=up_w, layer=jnp.int32(1), gather=table,
                     prologue=Hook(_normed, (Side(inv_rms, ("rows",)), Side(weight, ("depth",)))),
                     epilogue=Hook(_swiglu),
                     out_dtype=jnp.bfloat16, **options)


@pytest.mark.check1_shards(seeds=8, per_task=4)
@pytest.mark.parametrize("gpu", ["sm90", "sm100"])
def test_gathered_prologued_paired_stacked_layer_runs_fused(gpu: str, request):
    """`#5391` (scanned MoE gate|up over a normalized/scaled token stream), check 1 forward + VJP.
    Draws in map tasks of 4: with the compile in one test, sm100 ran past the group target (row 12639)."""
    sizes = jnp.asarray(_LAYER_SIZES, jnp.int32)
    rows = sum(_LAYER_SIZES)

    def draw(seed):
        rng = np.random.default_rng(5391 + seed)
        table = jnp.asarray(rng.integers(0, 192, rows), jnp.int32)
        return (jnp.asarray(rng.normal(size=(192, 128)) / 8, jnp.bfloat16), table,
                jnp.asarray(rng.uniform(0.5, 1.5, size=(rows,)), jnp.float32),
                jnp.asarray(rng.uniform(0.7, 1.3, size=(128,)), jnp.bfloat16),
                jnp.asarray(rng.normal(size=(2, 4, 128, 256)) / 16, jnp.bfloat16),
                jnp.asarray(rng.normal(size=(2, 4, 128, 256)) / 16, jnp.bfloat16),
                jnp.asarray(rng.normal(size=(rows, 256)) / 8, jnp.bfloat16))

    def run_dew(tokens, table, inv_rms, weight, gate_w, up_w, cotangent):
        def fn(t, r, w, gw, uw):
            return _gathered_layer(t, sizes, table, r, w, gw, uw, interpret_on_cpu=True)

        with generation.assumed(gpu):
            out, pull = jax.vjp(fn, tokens, inv_rms, weight, gate_w, up_w)
            return out, *pull(cotangent)

    def run_plain(tokens, table, inv_rms, weight, gate_w, up_w, cotangent, *, wide=jnp.float32):
        def fn(t, r, w, gw, uw):
            x = _normed(t[table].astype(wide), r.astype(wide), w.astype(wide)).astype(
                wide if wide == jnp.float64 else t.dtype).astype(wide)
            grp = jnp.repeat(jnp.arange(4), sizes, total_repeat_length=rows)
            g = jnp.einsum("rk,rkn->rn", x, gw[1].astype(wide)[grp])
            u = jnp.einsum("rk,rkn->rn", x, uw[1].astype(wide)[grp])
            out = _swiglu(g, u)
            return out if wide == jnp.float64 else out.astype(jnp.bfloat16)
        out, pull = jax.vjp(fn, tokens, inv_rms, weight, gate_w, up_w)
        return out, *pull(cotangent.astype(out.dtype))

    t0, tbl0, r0, w0, gw0, uw0, _ = draw(0)
    # Its route read from a trace (`generation.routes`), no program compiled beside the checked ones.
    with generation.assumed(gpu), generation.chosen(grouped_matmul="mosaic"), generation.routes() as seen:
        jax.make_jaxpr(functools.partial(_gathered_layer, interpret_on_cpu=True))(t0, sizes, tbl0, r0, w0,
                                                                                  gw0, uw0)
    assert any(r.kernel == "mosaic" for r in seen), seen
    assert_as_exact(jax.jit(run_dew), jax.jit(run_plain), draw, "gathered+prologue+paired+layer",
                    seeds=marked_seeds(request), truth_fn=functools.partial(run_plain, wide=jnp.float64))


def _gathered_pair(epilogue: Hook, depth: int):
    """A gathered gated pair's forward launch on an H100 and its bound call: 512 tokens read through a
    table as 1024 rows of two groups, by two `[depth, 512]` matrices, through `epilogue` into three bf16
    outputs."""
    bf16 = jnp.bfloat16
    sizes = jnp.asarray([512, 512], jnp.int32)
    table = jnp.arange(1024, dtype=jnp.int32) % 512

    def paired(tokens, first, second):
        return gemm.gemm(tokens, first, sizes, compute=bf16, out_dtype=bf16, out_dtypes=(bf16,) * 3,
                         paired=second, gather=table, epilogue=epilogue)

    shapes = (jax.ShapeDtypeStruct((512, depth), bf16), jax.ShapeDtypeStruct((2, depth, 512), bf16),
              jax.ShapeDtypeStruct((2, depth, 512), bf16))
    with generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches:
        jax.make_jaxpr(paired)(*shapes)
    [call] = [observed for observed in launches if observed.arguments.arguments.get("paired") is not None
              and not observed.arguments.arguments.get("trans_rhs")]
    ba = call.arguments
    op = ba.op
    assert isinstance(op, grouped_matmul.MosaicGmm), op
    return op, ba, call.config


@pytest.mark.parametrize("depth", [512, 511], ids=["whole", "padded"])
def test_a_refused_gathered_tile_leaves_its_launch_a_config_it_takes(depth):
    """`op.remaining` past a tile refused for spilling and its first `producers.rungs`, where its ladder
    settles on a rung the launch does not take, at a depth tiles divide and one they pad (row 12972:
    the refused tile offered again, its offer refused, the call Exhausted)."""
    from dew.nn.activations import gated_hook, rounded_gated
    from dew.nn.kernels.templates.gemm import producers

    op, ba, _ = _gathered_pair(Hook(rounded_gated(gated_hook("swiglu"), jnp.bfloat16)), depth)
    with generation.assumed("sm90"), refusals.scope():
        target = generation.gpu_target()
        tile = op.derived(ba, target)
        identity = refusals._identity(op, ba, target)
        refusals.refuse([(identity, tile, frozenset({op.KERNEL}))])
        rungs = list(producers.rungs(op, ba, tile, target))[:3]
        assert rungs, "a gathered tile's producer steps"
        refusals.refuse([(identity, rung, frozenset({op.KERNEL})) for rung in rungs])
        refused = [tile, *rungs]
        offered = op.remaining(ba)
        assert offered is not None and offered not in refused and op.legal(ba, offered, target), offered


def test_a_gathered_products_tile_is_derived_at_the_rows_it_walks_on_no_cluster():
    """A gathered product's tile derived at the rows it walks, its table's (`walked_rows`), as the product of
    those rows ungathered is, but on no cluster: each program reads its own rows where they lie, so a pair
    multicasts nothing to them and steps in lockstep for nothing (an H100's routed gate and up ran 14%
    slower at 128 x 64 on a pair, their input gradient 6-9% at 128 x 256). Routed rows averaging 1024 a
    group of 32 tokens' each: derived at the tokens', a group held fewer rows than a consumer's. (Its plain
    product may take three consumers on the consumer-fed layout, which runs on no pair either.)"""
    bf16 = jnp.bfloat16
    groups, routed, tokens, depth, width = 8, 8192, 256, 512, 512
    sizes = jnp.full((groups,), routed // groups, jnp.int32)

    def derived(rows: int, gather):
        def product(x, w):
            return gemm.gemm(x, w, sizes, compute=bf16, out_dtype=bf16, gather=gather)

        shapes = (jax.ShapeDtypeStruct((rows, depth), bf16),
                  jax.ShapeDtypeStruct((groups, depth, width), bf16))
        with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
              tuning.seen() as launches):
            jax.make_jaxpr(product)(*shapes)
            [ba] = [observed.arguments for observed in launches
                    if isinstance(observed.arguments.op, grouped_matmul.MosaicGmm)]
            op = ba.op
            assert isinstance(op, grouped_matmul.MosaicGmm), op
            tile = op.derived(ba, generation.gpu_target())
        assert tile is not None
        return tile.block_m, tile.block_n, tile.warpgroups, tile.cluster

    gathered, plain = derived(tokens, jnp.arange(routed, dtype=jnp.int32) % tokens), derived(routed, None)
    # A cooperative tile, as the plain product's: derived at the tokens', a group of 32 rows, one consumer's.
    assert gathered[2] > 1 and plain[2] > 1 and gathered[3] == 1, (gathered, plain)


@COMPILES_ON_CPU
@lowers("sm103")
def test_a_b300s_gathered_gate_and_up_take_their_pairs_half_swizzle_tile():
    """A 256-expert MoE layer's gathered gate and up (top-8 of 32768 tokens, 2048 -> 512, its SwiGLU in their
    epilogue) on a B300: at the pair's 64 columns the epilogue held both accumulators' whole read-outs past
    255 registers, so its derivation took the pair's half-swizzle width, 32 columns (`derivation.
    _derived_columns`' `halved`); its epilogue now reads both out as narrow as the hook's live set asks
    (`grouped_mosaic._Mosaic._read_out`, its staging 32 columns a chunk), so the pair's 64 columns hold, each
    CTA gathering half the rows, and its derivation takes them. Its groups' sizes are its router's, traced,
    as a training step's are: groups whose sizes the call states as whole tiles of the pair's rows store as a
    dense call's (`row_tiles.whole_tiles`), so the pair's 64 columns hold there, read out in chunks (row
    17199). Each tile's kernel compiles within the B300's resources as its model plans it, each CTA gathering
    its own rows by the pair's partitioned four-row gathers (`cta_group::2`, JAX 0.12.2.post28)."""
    from test_kernel_configs import _compile_tiles

    from dew.nn import activations

    bf16, experts, depth, width, tokens = jnp.bfloat16, 256, 2048, 512, 32768
    stated = np.full((experts,), 8 * tokens // experts, np.int32)
    hook = activations.gated_hook("swiglu", None)

    def fused(x, gate, up, table, sizes):
        return gemm.gemm(x, gate, sizes, compute=bf16, out_dtype=bf16, out_dtypes=(bf16,) * 3, paired=up,
                         gather=table, epilogue=Hook(activations.rounded_gated(hook, bf16)),
                         named=("gate", "up", None))

    stack = jax.ShapeDtypeStruct((experts, depth, width), bf16)
    table = jax.ShapeDtypeStruct((8 * tokens,), jnp.int32)
    shapes = (jax.ShapeDtypeStruct((tokens, depth), bf16), stack, stack, table)
    launched = {}
    for label, sizes in (("routed", jax.ShapeDtypeStruct((experts,), jnp.int32)), ("stated", None)):
        with generation.assumed("sm103"), tuning.seen() as launches:
            if sizes is None:
                jax.eval_shape(functools.partial(fused, sizes=stated), *shapes)
            else:
                jax.eval_shape(fused, *shapes, sizes)
        [launch] = {each.config: each for each in launches
                    if isinstance(each.op, grouped_matmul.MosaicGmm)}.values()
        assert isinstance(launch.config, tiling.Tiles), launch.config
        launched[label] = launch
    routed, whole = launched["routed"].config, launched["stated"].config
    assert (routed.family, routed.cluster, routed.block_n) == ("tcgen05.pair", 2, 64), routed
    assert routed.staging is not None and routed.staging[0] < routed.block_n, routed
    assert (whole.family, whole.cluster) == ("tcgen05.pair", 2) and whole.staging is not None, whole
    for label, launch in launched.items():
        _compile_tiles("sm103", launch.op, launch.arguments,
                       [(f"gathered gate and up on a pair, {label} sizes", launch.config)])


@COMPILES_ON_CPU
@lowers("sm100")
def test_a_b200s_scattered_down_projection_takes_its_pairs_tile_each_cta_storing_its_rows():
    """A grouped down projection whose rows land at a permutation's slots (`scatter`) on a B200 takes its
    pair's tile: each CTA stores its own rows from its row start through the permutation
    (`stores.staged_rows`' scattered arm, `mosaic_gpu._gmm_scheduled`'s row start), no collective among
    them, so no refusal holds it on one CTA; the launch compiles within its resources at that tile. Its
    planner had derived the pair's tile, which its launch refused as it built."""
    from test_kernel_configs import _compile_tiles

    bf16, experts, depth, width, rows = jnp.bfloat16, 8, 512, 2048, 8192
    sizes = jnp.full((experts,), rows // experts, jnp.int32)

    def down(x, w, slots):
        return gemm.gemm(x, w, sizes, out_dtype=bf16, scatter=slots)

    shapes = (jax.ShapeDtypeStruct((rows, depth), bf16), jax.ShapeDtypeStruct((experts, depth, width), bf16),
              jax.ShapeDtypeStruct((rows,), jnp.int32))
    with generation.assumed("sm100"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches:
        jax.eval_shape(down, *shapes)
    mosaic_launches = [each for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm)]
    [tile] = {each.config for each in mosaic_launches}
    assert isinstance(tile, tiling.Tiles) and (tile.family, tile.cluster) == ("tcgen05.pair", 2), tile
    launch = mosaic_launches[0]
    _compile_tiles("sm100", launch.op, launch.arguments, [("scattered down projection on a pair", tile)])


@pytest.mark.parametrize("uneven", [False, True], ids=["even groups", "uneven groups"])
@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_a_scattered_down_projections_derived_tile_walks_below_the_pairs(generation_name, uneven):
    """A grouped down projection whose rows land at a permutation's slots (`scatter`), 128 experts of 320
    rows on average (2048 to 2048), on a B200 and a B300: its derivation ranks the pair's tile against one
    CTA's by their walks (`_walk_seconds`), as a gathered call's does, its tile's walk below the pair's (an
    expert's 320 rows two of the pair's 256-row tiles, three of one CTA's 128), its groups even or not (row
    17349: it took the pair's, unpriced)."""
    bf16, experts, depth, width = jnp.bfloat16, 128, 2048, 2048
    rows = experts * 320
    counts = (np.random.default_rng(17349).multinomial(rows, np.full(experts, 1 / experts)) if uneven
              else np.full(experts, rows // experts))
    sizes = jnp.asarray(counts, jnp.int32)

    def down(x, w, slots):
        return gemm.gemm(x, w, sizes, out_dtype=bf16, scatter=slots)

    shapes = (jax.ShapeDtypeStruct((rows, depth), bf16), jax.ShapeDtypeStruct((experts, depth, width), bf16),
              jax.ShapeDtypeStruct((rows,), jnp.int32))
    with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
          tuning.seen() as launches):
        target = generation.gpu_target()
        jax.eval_shape(down, *shapes)
        [launch] = [each for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm)]
        tile, op = launch.config, launch.op
        assert isinstance(tile, tiling.Tiles) and isinstance(op, grouped_matmul.MosaicGmm), launch
        pair = tiling.Tiles(128, 128, 64, 6, tile.grid_block_n, cluster=2, family="tcgen05.pair")
        walks = {each: op._walk_seconds(launch.arguments, each, target) for each in (tile, pair)}
    assert walks[tile] < walks[pair], walks


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_a_scattered_down_projections_stated_skewed_groups_price_their_own_tiles(generation_name):
    """A scattered down projection (2048 to 2048) whose group sizes the call states (known on the host) is
    priced by the tiles its table routes them (`row_tiles.census`) and the matrices of its routed
    groups alone, where both priced the call's rows split evenly over every group (row 17884): 128 experts'
    40960 rows even (320 each) and skewed onto 32 full experts of 1280, the rest empty, price apart; one
    row moved from the first full expert to the last starts each group after the first a row before a
    multiple of 1280, so its table's tiles start 8 rows before it, and its routed tiles are its table's (191
    of the pair's 256 rows to the aligned call's 160); and 8192 rows in 32 groups of 256 read the same
    operand bytes in a 128-expert bank as in a 32-expert one."""
    bf16, depth, width, row_tile = jnp.bfloat16, 2048, 2048, 256
    full, empty = np.full(32, 1280, np.int32), np.zeros(96, np.int32)
    moved = full.copy()
    moved[[0, -1]] += np.asarray([-1, 1], np.int32)
    cells = {"even": np.full(128, 320, np.int32), "skewed": np.concatenate([full, empty]),
             "moved": np.concatenate([moved, empty]),
             "few of many": np.concatenate([np.full(32, 256, np.int32), empty]),
             "few of few": np.full(32, 256, np.int32)}
    pair = tiling.Tiles(128, 128, 64, 6, 4, cluster=2, family="tcgen05.pair")
    seconds, priced = {}, {}
    for name, counts in cells.items():
        def down(x, w, slots, counts=counts):
            return gemm.gemm(x, w, counts, out_dtype=bf16, scatter=slots)

        rows = int(counts.sum())
        shapes = (jax.ShapeDtypeStruct((rows, depth), bf16),
                  jax.ShapeDtypeStruct((counts.shape[0], depth, width), bf16),
                  jax.ShapeDtypeStruct((rows,), jnp.int32))
        with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
              tuning.seen() as launches):
            target = generation.gpu_target()
            jax.eval_shape(down, *shapes)
            [launch] = [each for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm)]
            op = launch.op
            assert isinstance(op, grouped_matmul.MosaicGmm), launch
            seconds[name] = op._walk_seconds(launch.arguments, pair, target)
            priced[name] = op._priced(launch.arguments, pair, target)
    assert seconds["skewed"] != seconds["even"], seconds

    def table_tiles(counts) -> int:
        group, _, start, end, _ = row_tiles.grouped_table(counts, int(counts.sum()), row_tile, None).T
        return int(np.count_nonzero((group < counts.shape[0]) & (end > start)))

    walks = {name: walk for name, walk in priced.items() if walk is not None}
    assert set(walks) == set(cells), priced
    tiles = {name: table_tiles(cells[name]) for name in ("moved", "skewed")}
    assert walks["moved"].output * tiles["skewed"] == walks["skewed"].output * tiles["moved"], (walks, tiles)
    assert walks["few of many"].operand_bytes == walks["few of few"].operand_bytes, walks


@pytest.mark.parametrize(("generation_name", "tile"), [
    ("sm90", tiling.Tiles(64, 128, 64, 4, 1, family="wgmma")),
    ("sm103", tiling.Tiles(128, 128, 64, 4, 1, family="tcgen05"))])
def test_a_decode_steps_price_reads_each_groups_live_rows_at_its_own_rung(generation_name, tile):
    """A decode step's grouped calls over four experts, their tiles reading their group's live rows alone
    (`mosaic_gpu.reads_live_rows`) at the least rung holding them (8-row tiles doubling to the block's), as
    its census states them (`row_tiles.Census.rows_read`) and its launch loads them (row 18004): 64 rows in
    groups of 1, 1, 1 and 61 read 8, 8, 8 and 64 of them, 24 rows more than four even groups' 16 each,
    where its price read every group at the rung of their mean, 16, alike; 256 rows in groups of 1, 0, 185
    and 0 read 8 and three whole rungs' 192 of the 185 rows, 200, its two routed matrices whole, where its
    price split them over the two groups, 186; and a pair's joined rows (`gmm`'s `joined`, its paired
    matrix beside) read each tile's whole window beside, where its price read them at the rows' rungs; and
    640 rows in groups of 127, 129, 256 and 128, more than their tiles read live, read whole windows a
    group's tiles laid from its first row (six 128-row windows, eleven 64-row ones), where its price split
    them over the groups, 640 (row 18023); its stores its launch's 186 rows padded to 192, as 192 rows'
    are."""
    bf16, depth, width = jnp.bfloat16, 512, 512
    bank = jax.ShapeDtypeStruct((4, depth, width), bf16)
    priced = {}
    for name, counts, rows in (("ragged", [1, 1, 1, 61], 64), ("even", [16] * 4, 64),
                               ("few of many", [1, 0, 185, 0], 186), ("padded", [1, 0, 185, 0], 192),
                               ("whole", [127, 129, 256, 128], 640)):
        sizes = np.asarray(counts, np.int32)
        op, call, _, target = _grouped_launch(
            lambda x, w, sizes=sizes: gemm.gemm(x, w, sizes, out_dtype=bf16),
            (jax.ShapeDtypeStruct((rows, depth), bf16), bank), generation_name)
        with generation.assumed(generation_name):
            priced[name] = op._priced(call, tile, target)
            if name == "few of many":
                scattered = type(call)(call.op, {**call.arguments,
                                                  "scatter": jax.ShapeDtypeStruct((rows,), jnp.int32)})
                priced["scattered"] = op._priced(scattered, tile, target)
            if name == "ragged":
                paired = type(call)(call.op, {**call.arguments, "paired": call.arguments["kernel"]})
                joined = type(call)(call.op, {**paired.arguments, "joined": call.arguments["tokens"]})
                priced["paired"], priced["joined"] = (op._priced(each, tile, target)
                                                      for each in (paired, joined))
    assert all(walk is not None for walk in priced.values()), priced
    assert priced["ragged"].operand_bytes - priced["even"].operand_bytes == 24 * depth * 2, priced
    assert priced["few of many"].operand_bytes == depth * (200 * 2 + 2 * width * 2), priced
    # Its outputs stored at its launch's rows padded to whole 8s alike, whatever its reads' shape.
    assert priced["few of many"].stored == priced["padded"].stored, priced
    scattered = priced["scattered"]
    assert round(scattered.stored * scattered.bandwidth * scattered.step_seconds) == 186 * width * 2
    windows = {64: 11 * 64, 128: 6 * 128}[tile.block_m]
    assert priced["whole"].operand_bytes == depth * (windows * 2 + 4 * width * 2), priced
    assert priced["joined"].operand_bytes - priced["paired"].operand_bytes == 4 * tile.block_m * depth * 2, (
        priced)


def _grouped_launch(fn, shapes: tuple, generation_name: str) -> tuple:
    """The Mosaic GPU launch `fn` makes of `shapes` on `generation_name`'s GPU, traced alone: its op, its call
    and the tile it derives, and its target."""
    with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
          tuning.seen() as launches):
        target = generation.gpu_target()
        jax.eval_shape(fn, *shapes)
    [launch] = [each for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm)]
    assert isinstance(launch.config, tiling.Tiles), launch
    return launch.op, launch.arguments, launch.config, target


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_a_staged_calls_unrouted_rows_are_stored_and_finished_and_never_read(generation_name):
    """A grouped call whose stated groups (32 experts of 256 rows in a 128-expert bank) route 8192 rows of a
    16384-row staging buffer: its price reads the routed rows alone, as a call of those 8192 rows does, and
    stores every row (its unrouted ones' tiles too, `row_tiles.Census.unrouted`), where it read all 16384
    (row 17902); and a call routing none of its rows still stores and finishes them, priced, where it was
    priced none."""
    bf16, depth, width = jnp.bfloat16, 2048, 2048
    counts = np.concatenate([np.full(32, 256, np.int32), np.zeros(96, np.int32)])
    calls = {name: _grouped_launch(
        lambda x, w: gemm.gemm(x, w, counts, out_dtype=bf16),
        (jax.ShapeDtypeStruct((rows, depth), bf16), jax.ShapeDtypeStruct((128, depth, width), bf16)),
        generation_name) for name, rows in (("staged", 16384), ("routed", 8192))}
    # Each priced at the staged call's tile.
    op, staged_call, tile, target = calls["staged"]
    none = type(staged_call)(staged_call.op, {**staged_call.arguments, "sizes": np.zeros(128, np.int32)})
    priced = {name: op._priced(call, tile, target) for name, (_, call, _, _) in calls.items()}
    priced["none"], seconds = op._priced(none, tile, target), op._walk_seconds(none, tile, target)
    staged, routed, unrouted = priced["staged"], priced["routed"], priced["none"]
    assert staged is not None and routed is not None, priced
    assert staged.operand_bytes == routed.operand_bytes and staged.output == routed.output, priced
    assert staged.stores > routed.stores and staged.stored > routed.stored, priced
    assert unrouted is not None and unrouted.output == 0 and unrouted.stores == staged.stores, priced
    assert 0 < seconds < np.inf, seconds


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_a_launchs_statement_of_its_stated_groups_counts_the_matrices_and_tiles_its_planner_prices(
        generation_name):
    """A scattered down projection of 32 experts' 8192 rows (2048 to 2048) states its work as its planner
    prices it (`row_tiles.census`, `mosaic_gpu._walk`): in a 128-expert bank its launches' work as
    their emission counts it (`emission.work_of`) reads the 32 routed experts' matrices alone and
    walks their tiles alone, as in a 32-expert bank but for its table's slots, where it stated all 128
    matrices and every group's most tiles (row 17903); both at the pair's one tile, unsplit."""
    bf16, depth, width = jnp.bfloat16, 2048, 2048
    pair = tiling.Tiles(128, 128, 64, 6, 4, cluster=2, family="tcgen05.pair")
    estimates = {}
    for experts in (128, 32):
        counts = np.concatenate([np.full(32, 256, np.int32), np.zeros(experts - 32, np.int32)])

        def down(x, w, slots, counts=counts):
            return gemm.gemm(x, w, counts, out_dtype=bf16, scatter=slots)

        bank = jax.ShapeDtypeStruct((experts, depth, width), bf16)
        shapes = (jax.ShapeDtypeStruct((8192, depth), bf16), bank,
                  jax.ShapeDtypeStruct((8192,), jnp.int32))
        estimates[experts] = _stated_work(down, shapes, generation_name, pair)
    (many_flops, many_bytes), (few_flops, few_bytes) = estimates[128], estimates[32]
    assert many_flops == few_flops, estimates
    assert 0 <= many_bytes - few_bytes < depth * width * 2, estimates

    def gradient(x, dy):
        return gemm.gemm_t(x, dy, np.asarray([256, 0, 512], np.int32), out_dtype=bf16)

    # Extra capacity changes neither the walk nor the memory touched by dW.
    def cost(rows):
        operands = tuple(jax.ShapeDtypeStruct((rows, n), bf16) for n in (depth, width))
        return _stated_work(gradient, operands, generation_name)

    assert cost(768) == cost(1024)

    # One 104-row group at 64 rows a step. The indirect operand
    # issues two complete gathers, the direct copy stops at row 104.
    tile = tiling.Tiles(128, 128, 64, 4, 1, family="tcgen05")
    op = grouped_matmul.MosaicTgmm()
    table = jax.ShapeDtypeStruct((104,), jnp.int32)
    with generation.assumed(generation_name):
        for left, right in ((table, None), (None, table), (table, table)):
            lhs = jax.ShapeDtypeStruct((104 if left is None else 52, 256), bf16)
            rhs = jax.ShapeDtypeStruct((104 if right is None else 52, 512), bf16)
            ba = op.bind(lhs, rhs, np.asarray([104, 0], np.int32), (), (left, right),
                         interpret=False, out_dtype="bfloat16")
            walk = op._priced(ba, tile, generation.gpu_target())
            read = 256 * (104 if left is None else 128) + 512 * (104 if right is None else 128)
            assert walk is not None and walk.operand_bytes == read * 2

        # Each group occupies one CTA. The first reads 200 rows across its
        # two steps. The second reads just eight. Both commit, even a third
        # group without a product, which needs no tensor memory load.
        tile = dataclasses.replace(tile, block_k=128, stages=2)
        x = jax.ShapeDtypeStruct((200, 128), bf16)
        ba = op.bind(x, x, np.asarray([192, 8, 0], np.int32), interpret=False, out_dtype="bfloat16")
        walk = op._priced(ba, tile, generation.gpu_target())
        assert walk is not None
        _, stream = walk._walked(1)
        assert round(stream * walk.step_seconds * walk.bandwidth / walk.multiprocessors) == 200 * 256 * 2
        # Isolate the waits: one SM, three commits of one step, two loads of two.
        serial = dataclasses.replace(walk, wave=1, multiprocessors=1, loaded=3., tmem=2.)
        assert serial.finished() == 7.


def _stated_work(fn, shapes: tuple, generation_name: str, pin: tiling.Tiles | None = None) -> tuple:
    """The flops and device bytes `fn`'s launches state on `generation_name`'s GPU as their emission counts
    them (`emission.work_of`; a launch its costing counts none of states no walk, `emission.launched_of`),
    its grouped products Mosaic's, at `pin` where given."""
    from dew.nn import programs
    from dew.nn.kernels.templates import emission

    pinned = {} if pin is None else {grouped_matmul.MosaicGmm: pin}
    with (generation.assumed(generation_name), generation.chosen(grouped_matmul="mosaic"),
          tuning.pinned(pinned)):
        traced = jax.make_jaxpr(fn)(*shapes)
    kernels = [each for each in programs.equations(traced.jaxpr) if each.primitive in programs.NATIVE_KERNELS]
    works = [work for each in kernels if (work := emission.work_of(each)) is not None]
    assert works, traced
    return sum(work.flops for work in works), sum(work.device_bytes for work in works)


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_a_stacks_layer_at_a_traced_index_is_priced_and_stated_by_its_stated_groups_census(generation_name):
    """A stack's layer (two layers of a 128-expert bank, 1024 to 1024) read at a traced index, its 32 routed
    experts' sizes stated: its planner prices and its launch states its groups' census as one layer's bank
    of its own does (`row_tiles.census`, whatever its table: its first matrix an offset its counts don't
    read), its routed experts' tiles and matrices alone, where a traced first matrix left its price the
    call's rows split over every group and its statement every group's most tiles and every matrix of the
    stack (row 17903's review)."""
    bf16, depth, width = jnp.bfloat16, 1024, 1024
    counts = np.concatenate([np.full(32, 256, np.int32), np.zeros(96, np.int32)])
    pair = tiling.Tiles(128, 128, 64, 4, 4, cluster=2, family="tcgen05.pair")
    rows = jax.ShapeDtypeStruct((8192, depth), bf16)
    calls = {"layer": (lambda x, w, layer: gemm.gemm(x, w, counts, out_dtype=bf16, layer=layer),
                       (rows, jax.ShapeDtypeStruct((2, 128, depth, width), bf16),
                        jax.ShapeDtypeStruct((), jnp.int32))),
             "bank": (lambda x, w: gemm.gemm(x, w, counts, out_dtype=bf16),
                      (rows, jax.ShapeDtypeStruct((128, depth, width), bf16)))}
    priced, stated = {}, {}
    for name, (called, operands) in calls.items():
        stated[name] = _stated_work(called, operands, generation_name, pair)
        op, call, _, target = _grouped_launch(called, operands, generation_name)
        walk = op._priced(call, pair, target)
        priced[name] = (walk.output, walk.stores, walk.operand_bytes)
    assert priced["layer"] == priced["bank"], priced
    # Its statement's flops and bytes its bank's, but for the layer's index the launch reads: none of the
    # stack's other matrices.
    (layer_flops, layer_bytes), (bank_flops, bank_bytes) = stated["layer"], stated["bank"]
    assert layer_flops == bank_flops and 0 <= layer_bytes - bank_bytes < depth * width * 2, stated


def test_a_hopper_tiles_idle_consumers_issue_no_products_in_its_statement():
    """A Hopper grouped product at a 128-row tile of two consumers (64 rows each), 32 routed experts of 256
    rows in a 128-expert bank (1024 to 1024): its launch states exactly its routed rows' products, each
    share of its routed tiles holding a routed row (`row_tiles.Census.shares`, `mosaic_gpu._idle`), where
    every group's boundary's share counted (255 a column tile against its 128 walked, row 17903's review)."""
    bf16, depth, width = jnp.bfloat16, 1024, 1024
    counts = np.concatenate([np.full(32, 256, np.int32), np.zeros(96, np.int32)])
    tile = tiling.Tiles(128, 128, 64, 2, 1, warpgroups=2, family="wgmma")
    shapes = (jax.ShapeDtypeStruct((8192, depth), bf16), jax.ShapeDtypeStruct((128, depth, width), bf16))
    flops, _ = _stated_work(lambda x, w: gemm.gemm(x, w, counts, out_dtype=bf16), shapes, "sm90", tile)
    assert flops == 2 * 8192 * depth * width, flops


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_a_grouped_products_price_stores_the_unrouted_tile_its_padded_table_lays(generation_name):
    """A grouped product of 8193 rows, every one routed (31 experts of 256 and one of 257, 1024 to 1024):
    its launch walks its rows padded to whole 8-row units (`row_tiles.output_rows`), its table's last group
    the 7 rows past its routed ones, one tile stored and finished; its price stores that tile too
    (`row_tiles.census` over its launch's rows), where it counted the call's 8193 rows and none past them
    (row 17902's review)."""
    bf16, depth, width = jnp.bfloat16, 1024, 1024
    counts = np.concatenate([np.full(31, 256, np.int32), [257]]).astype(np.int32)
    shapes = (jax.ShapeDtypeStruct((8193, depth), bf16), jax.ShapeDtypeStruct((32, depth, width), bf16))
    op, call, tile, target = _grouped_launch(lambda x, w: gemm.gemm(x, w, counts, out_dtype=bf16), shapes,
                                             generation_name)
    walk = op._priced(call, tile, target)
    family = pricing.family_of(tile, bf16, target)
    rows = row_tiles.output_rows(8193, tile, family, bf16)
    group, _, start, end, _ = row_tiles.grouped_table(counts, rows, pricing.tile_rows(tile, family), None).T
    laid = end > start
    routed, unrouted = (int(np.count_nonzero(laid & (group < 32))),
                        int(np.count_nonzero(laid & (group >= 32))))
    assert rows > 8193 and unrouted > 0, (rows, unrouted)
    assert walk is not None and walk.stores * routed == walk.output * (routed + unrouted), (walk, routed)


def test_an_amperes_shifted_last_windows_issue_every_share_holding_their_groups_rows():
    """An A100's grouped product of 136 rows in groups of 68, 56 and 12 (64 to 64) at a 128-row tile of two
    consumers, 64 rows each: its loads may not read past its rows (cp.async's, `mosaic_gpu.windowed`), so
    its second and third groups' tiles read their window shifted back within them (`row_tiles.windows`),
    where both consumers hold rows of the second and the second consumer the third's: its launch states the
    five shares that issue products as its schedule places them, where its census read the windows before
    the shift and counted four (row 17903's review)."""
    bf16, depth, width = jnp.bfloat16, 64, 64
    counts = np.asarray([68, 56, 12], np.int32)
    tile = tiling.Tiles(128, 64, 64, 3, 1, warpgroups=2, family="mma.sync")
    shapes = (jax.ShapeDtypeStruct((136, depth), bf16), jax.ShapeDtypeStruct((3, depth, width), bf16))
    flops, _ = _stated_work(lambda x, w: gemm.gemm(x, w, counts, out_dtype=bf16), shapes, "sm80", tile)
    assert flops == 2 * 5 * 64 * depth * width, flops


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_a_scattered_products_statement_reads_the_rows_its_loads_reach(generation_name):
    """A scattered grouped product (64 to 64) of 128 rows' slots at one CTA's 128-row tile states the rows its
    loads reach: a decode step's two groups of 3 rows read their live rows' least rung alone
    (`mosaic_gpu.reads_live_rows`, 8 rows), 120 fewer than groups of 64 and 64 read, its other rows
    unrouted (stored, multiplying nothing). Their statements apart by those rows' bytes alone, where the
    census read every tile's window whole (row 17903's review)."""
    bf16, depth, width, rows = jnp.bfloat16, 64, 64, 128
    tile = tiling.Tiles(128, 64, 64, 2, 1, family="tcgen05")
    shapes = (jax.ShapeDtypeStruct((rows, depth), bf16), jax.ShapeDtypeStruct((2, depth, width), bf16),
              jax.ShapeDtypeStruct((rows,), jnp.int32))
    stated = {}
    for counts in ((64, 64), (3, 3)):
        sizes = np.asarray(counts, np.int32)

        def down(x, w, slots, sizes=sizes):
            return gemm.gemm(x, w, sizes, out_dtype=bf16, scatter=slots)

        stated[counts] = _stated_work(down, shapes, generation_name, tile)[1]
    assert stated[(64, 64)] - stated[(3, 3)] == 120 * depth * 2, stated


@pytest.mark.parametrize("joined", [False, True], ids=["its rows", "its rows and joined rows"])
def test_a_pairs_last_routed_tile_states_its_whole_window_read(joined):
    """A B200 pair's grouped product (256-row tiles, 1024 to 1024) in a 16384-row buffer, 32 experts of a
    128-expert bank routing 31 x 256 + 129 rows, states the rows of its operands it reads as one routing
    32 x 256 does: its last routed tile reads its whole window, 127 rows past its routed ones
    (`row_tiles.Census.reached`), its rows' and a joined call's joined rows' alike (`gmm`'s `joined`, its
    paired matrix beside), where it took those rows unread and its joined rows all read (row 17903's
    review)."""
    bf16, depth, width = jnp.bfloat16, 1024, 1024
    # One accumulator turn: a joined pair's two accumulators fill the pair's tensor memory at one.
    pair = tiling.Tiles(128, 128, 64, 2, 4, cluster=2, family="tcgen05.pair", turns=1)
    stated = {}
    for name, last in (("short", 129), ("whole", 256)):
        counts = np.concatenate([np.full(31, 256), [last], np.zeros(96)]).astype(np.int32)

        def launched(x, w, *joins, counts=counts):
            paired, rows = joins if joined else (None, None)
            return mosaic_gpu.gmm(x, w, counts, tiles=pair, transpose_rhs=False, out_dtype=bf16,
                                  multiprocessors=148, dense=False, paired=paired, joined=rows)

        bank, buffer = (jax.ShapeDtypeStruct((128, depth, width), bf16),
                        jax.ShapeDtypeStruct((16384, depth), bf16))
        stated[name] = _stated_work(launched, (buffer, bank, *((bank, buffer) if joined else ())), "sm100")
    assert stated["short"][1] == stated["whole"][1], stated


@pytest.mark.parametrize("generation_name", ["sm100", "sm103"])
def test_a_gathered_paired_gate_and_ups_price_reads_both_banks_and_its_rows_once(generation_name):
    """A gathered gate and up (`paired` through their SwiGLU, as a MoE layer's: 64 experts of a 256-expert
    bank, 7168 to 2048) streams both banks' matrices and the rows they multiply once
    (`mosaic_gpu.streamed_products`): its price's operand bytes past its gate alone's by its up bank's
    routed matrices, under twice them, where they were the gate's alone (row 17904)."""
    bf16, experts, hidden, inter = jnp.bfloat16, 256, 7168, 2048
    counts = np.concatenate([np.full(64, 32, np.int32), np.zeros(experts - 64, np.int32)])
    order = jnp.asarray(np.arange(2048), jnp.int32)
    bank = jax.ShapeDtypeStruct((experts, hidden, inter), bf16)

    def gate(x, gate, up):
        del up
        return gemm.gemm(x, gate, counts, out_dtype=bf16, gather=Gather(order, 8, in_range=True))

    shapes = (jax.ShapeDtypeStruct((256, hidden), bf16), bank, bank)
    op, call, tile, target = _grouped_launch(_gated_gate_up(counts, order), shapes, generation_name)
    alone_op, alone, _, _ = _grouped_launch(gate, shapes, generation_name)
    paired, single = op._priced(call, tile, target), alone_op._priced(alone, tile, target)
    assert paired is not None and single is not None, (paired, single)
    assert single.operand_bytes < paired.operand_bytes < 2 * single.operand_bytes, (paired, single)


def _gated_gate_up(sizes, order):
    """A MoE layer's gathered gate and up (`paired`, SwiGLU in their epilogue, bf16): each expert's `sizes`
    rows its tokens' eight rows at `order`."""
    from dew.nn import activations

    bf16 = jnp.bfloat16
    hook = Hook(activations.rounded_gated(activations.gated_hook("swiglu", None), bf16))

    def gate_up(x, gate, up):
        return gemm.gemm(x, gate, sizes, compute=bf16, out_dtype=bf16, out_dtypes=(bf16,) * 3, paired=up,
                         gather=Gather(order, 8, in_range=True), epilogue=hook, named=("gate", "up", None))

    return gate_up


def _moe_decode(tokens: int) -> tuple:
    """A 256-expert top-8 MoE layer's decode step of `tokens` tokens (7168 features, 2048 an expert's
    hidden width): its gathered gate and up (SwiGLU in their epilogue) and its scattered down projection,
    each a function and its abstract operands, the experts' sizes of eight rows a token spread over them."""
    bf16, experts, hidden, inter = jnp.bfloat16, 256, 7168, 2048
    rows = 8 * tokens
    slots = np.arange(rows) * 37 % experts
    sizes = jnp.asarray(np.bincount(slots, minlength=experts), jnp.int32)
    order = jnp.asarray(np.argsort(slots, kind="stable"), jnp.int32)
    gate_up = _gated_gate_up(sizes, order)

    def down(h, w):
        return gemm.gemm(h, w, sizes, compute=bf16, out_dtype=bf16, scatter=order)

    stack = jax.ShapeDtypeStruct((experts, hidden, inter), bf16)
    return ((gate_up, (jax.ShapeDtypeStruct((tokens, hidden), bf16), stack, stack)),
            (down, (jax.ShapeDtypeStruct((rows, inter), bf16),
                    jax.ShapeDtypeStruct((experts, inter, hidden), bf16))))


@COMPILES_ON_CPU
@pytest.mark.parametrize("name", [pytest.param("sm90", marks=lowers("sm90")),
                                  pytest.param("sm100", marks=lowers("sm100")),
                                  pytest.param("sm103", marks=lowers("sm103"))])
@pytest.mark.parametrize("tokens", [32, 64])
def test_a_moe_decodes_gate_up_and_down_read_their_groups_live_rows(name, tokens):
    """Rows 17329 and 17495: a 256-expert top-8 MoE decode step of 32 or 64 tokens (`_moe_decode`: one or two
    rows an expert) on an H100, a B200 and a B300: its gathered gate and up and its scattered down projection
    each take a tile whose kernel (`mosaic_gpu._gmm_scheduled`) loads a group's live rows alone
    (`_kernel_loads`): a plain stream's at the least of its rungs holding them (`rings.Live`,
    `rings.live_rungs`: whole 8-row tiles doubling to the block's), a copy a rung, and a gathered stream's
    gather bounded by their count (`rings.Rows.live`, `gathered.Gathers`' `bounded`: its count an operand),
    where the same tile, unsplit, over twice as many rows as its groups' tiles hold (past `groups *
    block_m`: `mosaic_gpu.reads_live_rows`), loads each tile whole, as every tile read its rows, mostly
    other experts', over each column tile; each compiles within the part's resources as its model plans
    it."""
    from test_kernel_configs import _compile_tiles

    for at, (fn, shapes) in enumerate(_moe_decode(tokens)):
        with generation.assumed(name), generation.chosen(grouped_matmul="mosaic"):
            with tuning.seen() as launches:
                jax.eval_shape(fn, *shapes)
            [launch] = [each for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm)]
            tile = launch.config
            assert isinstance(tile, tiling.Tiles), tile
            filled, filled_shapes = _moe_decode(2 * 256 * tile.block_m // 8)[at]
            with tuning.pinned({grouped_matmul.MosaicGmm: dataclasses.replace(tile, splits=1)}):
                decode, whole = (_kernel_loads(jax.make_jaxpr(each)(*operands).jaxpr)
                                 for each, operands in ((fn, shapes), (filled, filled_shapes)))
        assert decode > whole, (fn.__name__, tile, decode, whole)
        _compile_tiles(name, launch.op, launch.arguments, [(f"{fn.__name__} of {tokens} tokens", tile)])


def _kernel_loads(jaxpr) -> int:
    """The copies into shared memory (`copy_gmem_to_smem`) `jaxpr`'s programs issue and the operands their
    inline Mosaic GPU loads take (`inline_mgpu`: a gather's, a bounded one's count of rows among them), at
    any depth: a kernel's, a branch's, a loop's."""
    from jax.extend import core as jcore

    return (sum((eqn.primitive.name == "copy_gmem_to_smem")
                + (len(eqn.invars) if eqn.primitive.name == "inline_mgpu" else 0) for eqn in jaxpr.eqns)
            + sum(map(_kernel_loads, jcore.subjaxprs(jaxpr))))


@COMPILES_ON_CPU
@lowers("sm100")
def test_a_b200s_gathered_decode_of_tokens_eight_rows_do_not_divide_compiles():
    """Row 17374: a decode step's 63 tokens, top-8 of 16 experts (three empty), read through their table by a
    B200's gathered tcgen05 launch. TMA's four-row gathers address the tokens by the source's own extents
    (the kernel argument's descriptor, untiled), which hold any count of rows; the copy's 8-row tiling of
    the source only checks a view of it, rounded down, where it refused the 63 rows 8 does not divide. Its
    kernel compiles within the B200's resources."""
    from test_kernel_configs import _compile_tiles

    bf16, experts, depth, width, tokens = jnp.bfloat16, 16, 512, 512, 63
    sizes = jnp.asarray(np.bincount(np.arange(8 * tokens) % 13, minlength=experts), jnp.int32)
    table = jnp.arange(8 * tokens, dtype=jnp.int32) % tokens

    def product(x, w):
        return gemm.gemm(x, w, sizes, compute=bf16, out_dtype=bf16, gather=table)

    shapes = (jax.ShapeDtypeStruct((tokens, depth), bf16),
              jax.ShapeDtypeStruct((experts, depth, width), bf16))
    with generation.assumed("sm100"), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches:
        jax.make_jaxpr(product)(*shapes)
    mosaic_launches = [each for each in launches if isinstance(each.op, grouped_matmul.MosaicGmm)]
    [tile] = {each.config for each in mosaic_launches}
    assert isinstance(tile, tiling.Tiles) and tile.family.startswith("tcgen05"), tile
    launch = mosaic_launches[0]
    held = launch.arguments.arguments["tokens"].shape
    assert held[0] == tokens, held
    _compile_tiles("sm100", launch.op, launch.arguments, [("gathered decode of 63 tokens", tile)])


def test_a_spilled_gathered_tiles_first_rung_leaves_its_consumers_their_model(tmp_path):
    """`producers.rungs` of a gathered warpgroup MMA tile a compile refused at its producer's least, its
    consumers' model past the program's entry share (a fused gated paired launch at 128 x 128, its pair read
    a chunk of columns at a time, `ColumnLocal`): its first rung the producer's cap leaving the consumers
    their model's registers (`resources.stated_producer`), which the launch takes (`legal`), so a compile
    holding it keeps the tile. Its top first, the consumers' entry share below their model, an H100's every
    rung spilled to 128 and the one that held, at 120, was past the model's, the call stepped down."""
    import contextlib

    from dew.nn.activations import gated_hook, rounded_gated
    from dew.nn.kernels import verdict_store
    from dew.nn.kernels.templates import report, resources
    from dew.nn.kernels.templates.gemm import producers
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    gated = ColumnLocal(rounded_gated(gated_hook("swiglu"), jnp.bfloat16), rows_local=True)
    op, ba, _ = _gathered_pair(Hook(gated), 2048)
    with generation.assumed("sm90"), refusals.scope():
        target = generation.gpu_target()
        derived = op.derived(ba, target)
        assert derived is not None
        tile = dataclasses.replace(derived, block_n=128, stages=3, grid_block_n=4,
                                   producers=resources.Producers())
        needed = op.registers(ba, tile, target)
        assert needed > resources.entry_registers(3), needed
        refusals.refuse([(refusals._identity(op, ba, target), tile, frozenset({op.KERNEL}))])
        first = next(producers.rungs(op, ba, tile, target))
        assert op.legal(ba, first, target), (needed, first.producers)

    # Reject the first offer during this trace. The price must follow the launch to the accepted rung.
    class FirstSpill:
        compiling = staticmethod(contextlib.nullcontext)
        refused = False

        def __call__(self, kernels):
            if not self.refused:
                self.refused = True
                return {key: (module, dataclasses.replace(binary, spilled=64))
                        for key, (module, binary) in kernels.items()}
            return kernels

    judge = FirstSpill()
    with (refusals.scope(), verdict_store.verdicts_kept_in(str(tmp_path)),
          refusals.certifying(generation.compile_only_gpus("sm90")[0]),
          report.judging("first spill", judge), grouped_matmul.weighed_facts() as billed):
        _, _, actual = _gathered_pair(Hook(gated), 2048)
    assert judge.refused and derived != actual == billed[-1].mosaic


def _gathered_launch(name: str) -> tuple[grouped_matmul.MosaicGmm, object]:
    """A gathered product's launch on generation `name` and its bound call: 512 tokens read through a table
    as 1024 rows of two groups, by `[512, 512]` matrices, into bf16."""
    bf16 = jnp.bfloat16
    sizes = jnp.asarray([512, 512], jnp.int32)
    table = jnp.arange(1024, dtype=jnp.int32) % 512

    def product(tokens, matrices):
        return gemm.gemm(tokens, matrices, sizes, compute=bf16, out_dtype=bf16, gather=table)

    shapes = (jax.ShapeDtypeStruct((512, 512), bf16), jax.ShapeDtypeStruct((2, 512, 512), bf16))
    with generation.assumed(name), generation.chosen(grouped_matmul="mosaic"), tuning.seen() as launches:
        jax.make_jaxpr(product)(*shapes)
    [ba] = [observed.arguments for observed in launches
            if isinstance(observed.arguments.op, grouped_matmul.MosaicGmm)]
    return ba.op, ba


def test_a_b200_gathered_tile_entering_its_roles_at_the_raise_ceiling_walks_no_producer_ladder():
    """Row 17326: a B200's gathered tcgen05 tile of one consumer, one program a multiprocessor, whose every
    role enters past the raise ceiling (`resources.role_moves`: its products issued by a warp of their own,
    no register moves): its producer starts at no cap (`producers.started`) and a compile refusing it
    spilling walks no setmaxnreg rung (`producers.rungs`), each of which compiled the same program again."""
    from dew.nn.kernels.templates import resources
    from dew.nn.kernels.templates.gemm import producers

    op, ba = _gathered_launch("sm100")
    with generation.assumed("sm100"), refusals.scope():
        target = generation.gpu_target()
        tile = tiling.Tiles(128, 128, 64, 4, 1, family="tcgen05")
        family = pricing.family_of(tile, jnp.bfloat16, target)
        assert resources.entry_registers(family.warpgroups(1)) >= resources.raise_ceiling()
        assert producers.started(op, ba, tile, target).producers.of(op.KERNEL) is None
        refusals.refuse([(refusals._identity(op, ba, target), tile, frozenset({op.KERNEL}))])
        assert not list(producers.rungs(op, ba, tile, target))


@pytest.mark.parametrize("start", ["unstated", "stated-152", "stated-model"])
def test_an_h100_gathered_tiles_producer_ladder_steps_only_to_rungs_a_refused_budget_does_not_hold(start):
    """Rows 17326, 17348, 17364: an H100's gathered pair tile of two consumers a compile refused spilling, its
    producer unstated, at a cap (152, its consumers' 176), or at the cap its consumers' model leaves it (a
    fused gated pair read a chunk at a time, `ColumnLocal`, whose ladder jumps from that cap to its top):
    no rung its ladder steps to gives its producer and its consumers no more registers than a budget the
    walk took or was refused at, the refused tile's own among them (`resources.raised_registers`, the
    setmaxnreg step of a producer each other step of theirs, `producers.rungs`)."""
    from dew.nn.activations import gated_hook, rounded_gated
    from dew.nn.kernels.templates import resources
    from dew.nn.kernels.templates.gemm import producers
    from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

    gated = rounded_gated(gated_hook("swiglu"), jnp.bfloat16)
    modelled = start == "stated-model"
    op, ba, _ = _gathered_pair(Hook(ColumnLocal(gated, rows_local=True) if modelled else gated),
                               2048 if modelled else 512)
    with generation.assumed("sm90"), refusals.scope():
        target = generation.gpu_target()
        derived = op.derived(ba, target)
        assert derived is not None
        tile = dataclasses.replace(derived, warpgroups=2, producers=resources.Producers(),
                                   **({"block_n": 128, "stages": 3, "grid_block_n": 4} if modelled else {}))
        identity = refusals._identity(op, ba, target)
        if start != "unstated":
            refusals.refuse([(identity, tile, frozenset({op.KERNEL}))])
            cap = 152 if start == "stated-152" else next(producers.rungs(op, ba, tile, target)).producers.of(
                op.KERNEL)
            tile = dataclasses.replace(tile, producers=resources.Producers().held({op.KERNEL: cap}))
        refusals.refuse([(identity, tile, frozenset({op.KERNEL}))])
        family = pricing.family_of(tile, jnp.bfloat16, target)
        raised = tile.warpgroups + mosaic_gpu.rewriters(family, op.rewritten(ba, family))
        caps = [*([] if start == "unstated" else [tile.producers.of(op.KERNEL)]),
                *(rung.producers.of(op.KERNEL) for rung in producers.rungs(op, ba, tile, target))]
        budgets = [(cap, resources.raised_registers(raised, tile.programs, producer=cap)) for cap in caps]
    dominated = [(at, budget) for at, budget in enumerate(budgets)
                 if any(budget[0] <= cap and budget[1] <= raised for cap, raised in budgets[:at])]
    assert len(budgets) > 3 and not dominated, (budgets, dominated)


def test_a_gathered_kernel_gradient_keeps_its_cluster_and_walks_a_column_tile_a_band():
    """A kernel gradient whose tokens are gathered (`gemm_t`'s `gather`, a routed gate and up's) reads its
    gathered rows as its steps, both programs of a pair alike, so it keeps its multicast pair (on an H100 at
    64 experts one alone ran 40% slower) and walks one column tile a band down every row tile (at 256
    experts 1978 us against 2615 at its two-tile band; at 64 and 128 within 1.3%)."""
    bf16 = jnp.bfloat16
    groups, routed, tokens, depth, width = 64, 49152, 12288, 4096, 1024
    sizes = jnp.full((groups,), routed // groups, jnp.int32)
    table = jnp.arange(routed, dtype=jnp.int32) % tokens

    def gradient(x, cotangent):
        return gemm.gemm_t(x, cotangent, sizes, out_dtype=bf16, gather=(table, None))

    shapes = (jax.ShapeDtypeStruct((tokens, depth), bf16), jax.ShapeDtypeStruct((routed, width), bf16))
    with (generation.assumed("sm90"), generation.chosen(grouped_matmul="mosaic"),
          tuning.seen() as launches):
        jax.make_jaxpr(gradient)(*shapes)
        [ba] = [observed.arguments for observed in launches
                if isinstance(observed.arguments.op, grouped_matmul.MosaicTgmm)]
        op = ba.op
        assert isinstance(op, grouped_matmul.MosaicTgmm), op
        tile = op.derived(ba, generation.gpu_target())
    assert tile is not None and (tile.cluster, tile.grid_block_n) == (2, 1), tile


@COMPILES_ON_CPU
def test_a_gathered_down_gradient_reads_the_two_halves_of_its_cotangent():
    from kernel_compile import compiling_for

    from dew.nn.kernels.templates import assembled

    def gradient(hidden, dy, sizes, order):
        slots = Gather(order, slots=2, in_range=True)
        return gemm.gemm_t(hidden, dy, sizes, out_dtype=hidden.dtype, gather=(None, slots),
                           interpret_on_cpu=True)

    spec = jax.ShapeDtypeStruct
    args = (spec((512, 32), jnp.bfloat16), spec((256, 64), jnp.bfloat16),
            spec((4,), jnp.int32), spec((512,), jnp.int32))
    mesh = jax.sharding.Mesh(generation.compile_only_gpus("sm100", 1), ("data",))
    with compiling_for("sm100", mesh), generation.chosen(grouped_matmul="mosaic"):
        executable = jax.jit(gradient).trace(*args).lower().compile()
    kernel, = [b for b in assembled.binaries(executable, spills=True) if b.kernel == "dew_tgmm"]
    assert not kernel.spills

    rng = np.random.default_rng(1376)
    x, dy = (jnp.asarray(rng.integers(-2, 3, size=a.shape), a.dtype) for a in args[:2])
    order = jnp.asarray(rng.permutation(512), jnp.int32)
    sizes = jnp.array([127, 0, 68, 317], jnp.int32)
    with generation.assumed("sm100", interpreted=True), generation.chosen(grouped_matmul="mosaic"):
        actual = jax.jit(gradient)(x, dy, sizes, order)
    with generation.chosen(grouped_matmul="xla"):
        expected = gemm.gemm_t(x, dy[order // 2], sizes, out_dtype=x.dtype)
    np.testing.assert_array_equal(actual, expected)


def _routed(rows, matrix, *, routes=2, **options):
    """`rows`' first token read by `routes` routes of one group of a gathered projection by `matrix`."""
    return gemm.gemm(rows, matrix, jnp.asarray([routes], jnp.int32),
                     gather=jnp.zeros((routes,), jnp.int32), **options)


def test_a_gathered_calls_tangent_is_its_typed_programs():
    """`_routed` (rows 13588, 15757): prologue run at the forward's compute dtype, an fp32 master rounded
    to bf16 as the forward multiplies it; row and matrix terms rounded once (apart they cancel to 0)."""
    row = jnp.zeros((1, 64), jnp.bfloat16).at[0, 0].set(1.0)
    unit = jnp.zeros((1, 64, 64), jnp.bfloat16).at[0, 0, 0].set(1.0)
    along = jnp.zeros_like(row).at[0, 0].set(1.0)

    def typed(x):
        return x * (2 if x.dtype == jnp.bfloat16 else 3)

    _, moved = jax.jvp(lambda rows: _routed(rows, unit, prologue=Hook(typed), compute=jnp.bfloat16,
                                            out_dtype=jnp.float32), (row,), (along,))
    assert float(moved[0, 0]) == 2.0

    master = jnp.zeros((1, 64, 64), jnp.float32).at[0, 0, 0].set(1.0 + 2.0 ** -9)
    _, moved = jax.jvp(lambda rows: _routed(rows, master, compute=jnp.bfloat16, out_dtype=jnp.float32),
                       (row,), (along,))
    assert float(moved[0, 0]) == 1.0

    both = row.at[0, 1].set(1.0)
    column = jnp.zeros_like(unit).at[0, 0, 0].set(1.0).at[0, 1, 0].set(2.0 ** -9)
    _, moved = jax.jvp(lambda rows, matrix: _routed(rows, matrix, compute=jnp.bfloat16,
                                                    out_dtype=jnp.bfloat16),
                       (both, unit), (-along, column))
    assert float(moved[0, 0]) == 2.0 ** -9

    def signed(acc):
        return acc, acc > 0

    out, moved = jax.jvp(lambda rows: _routed(rows, unit, epilogue=Hook(signed), compute=jnp.bfloat16,
                                              out_dtypes=(jnp.float32, jnp.bool_), out_dtype=jnp.float32),
                         (row,), (along,))
    assert (float(moved[0][0, 0]), moved[1].dtype, bool(out[1][0, 0])) == (1.0, jax.dtypes.float0, True)




@lowers("sm90")
def test_an_fp32_expert_mlps_gate_and_up_apart_read_their_rows_where_they_lie():
    """An fp32 expert MLP's gate and up (128 experts of 2048 to 768, top-8 of a decode step's one token, bf16
    parameters, fp32 compute) on an H100: their exact fp32 products form their bf16 parts in the launch,
    which forms no pair's, so the pair runs apart (`grouped_matmul.APART`); each product reads the routed
    rows where they lie through its table, no rows gathered for both first (row 14177)."""
    from dew.nn import moe

    module = moe.ExpertMLP(num_experts=128, hidden_features=768, out_features=2048, dtype=jnp.float32)
    shapes = (jax.ShapeDtypeStruct((1, 2048), jnp.float32), jax.ShapeDtypeStruct((1, 8), jnp.float32),
              jax.ShapeDtypeStruct((1, 8), jnp.int32))
    params = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, jnp.bfloat16),
                          jax.eval_shape(module.init, jax.random.key(0), *shapes))
    with generation.assumed("sm90"), tuning.seen() as seen:
        jax.eval_shape(module.apply, params, *shapes)
    projections = [each.arguments.arguments for each in seen if isinstance(each.op, grouped_matmul.MosaicGmm)
                   and each.arguments.arguments['kernel'].shape[-1] == 768]
    assert len(projections) == 2 and all(call.get('paired') is None for call in projections), projections
    assert all(jax.tree.leaves(call.get('gather')) for call in projections), projections
