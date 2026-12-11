"""`gemm.nvfp4_product` (row 3621): E2M1 codes and E4M3 block scales decoded exactly (`NvFp4.decoded`,
in the staged order), the deferred factor applied to the fp32 accumulator before the one rounding."""

import dataclasses
import faulthandler
import functools

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS, lowers
from jax.sharding import Mesh
from low_precision_support import grouped_truth, nvfp4, routed
from reference_error import assert_fp32_reduction_bound

from dew.algebra import bits
from dew.nn import fake_quant
from dew.nn.kernels import formats, gemm, generation, grouped_quantized, tuning
from dew.nn.kernels.templates.gemm import mosaic_gpu, quantized, tiling
from dew.nn.kernels.templates.hooks import Hook, Side


def test_an_nvfp4_matrix_holds_its_codes_and_the_staged_order_reads_back():
    """`formats.NvFp4.quantized` against `bits.nvfp4_quantized`: words K-major in `formats.staged_rows`
    order (within each 128 depths, word w holds depths w + 16j); `NvFp4.codes` reads back in depth order."""
    x = jnp.asarray(np.random.default_rng(5).standard_normal((256, 64)), jnp.float32)
    matrix = formats.NvFp4.quantized(x)
    words, scales, scale = bits.nvfp4_quantized(x)
    natural = bits.nvfp4_decoded(words, jnp.full(scales.shape, bits.NVFP4_OWED, jnp.float8_e4m3fn))
    np.testing.assert_array_equal(np.asarray(matrix.codes()), np.asarray(natural, np.float32))
    np.testing.assert_array_equal(np.asarray(matrix.scales.T, np.float32), np.asarray(scales, np.float32))
    assert float(matrix.scale) == float(scale)
    assert matrix.words.shape == (64, 256 // 8)
    assert not np.array_equal(np.asarray(matrix.words.T), np.asarray(words))
    order = formats.staged_rows(256)
    assert sorted(order) == list(range(256)) and order[8 * 3 + 5] == 16 * 5 + 3 and order[128] == 128


def test_an_nvfp4_product_is_its_decoded_products_times_the_deferred_factor():
    """`gemm.nvfp4_product` on XLA's route (a CPU's); its operands small integers and powers of two,
    hence exact against the float64 product."""
    matrix, values = nvfp4(0, 256, 192, scale=0.25)
    rows = jnp.asarray(np.random.default_rng(1).integers(-3, 4, size=(64, 256)), jnp.bfloat16)
    got = jax.jit(lambda x, m: gemm.nvfp4_product(x, m, out_dtype=jnp.float32))(rows, matrix)
    owed = jnp.float32(bits.NVFP4_OWED) * jnp.asarray(matrix.scale, jnp.float32)
    written = jnp.dot(rows, matrix.decoded(), preferred_element_type=jnp.float32) * owed
    np.testing.assert_array_equal(np.asarray(got), np.asarray(written))
    np.testing.assert_array_equal(np.asarray(got, np.float64), np.asarray(rows, np.float64) @ values)


@INTERPRETS
@pytest.mark.parametrize("generation_name", ["sm80", "sm90"])
def test_an_nvfp4_product_through_the_template_is_exact(generation_name):
    """`gemm.nvfp4_product`; the rows' gradient through the decoded matrix on the route its selector
    picks (the cotangent fp32 beside a bfloat16 matrix)."""
    matrix, values = nvfp4(2, 256, 256, scale=0.25)
    rows = jnp.asarray(np.random.default_rng(3).integers(-3, 4, size=(128, 256)), jnp.bfloat16)
    cotangent = jnp.asarray(np.random.default_rng(4).integers(-2, 3, size=(128, 256)), jnp.float32)

    def product(x):
        return gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed(generation_name):
        with generation.chosen(grouped_matmul="mosaic"), generation.routes() as routes:
            got = jax.jit(product)(rows)
        # One compiled program, not the reverse pass's operations each compiled and run apart.
        (gradient,) = jax.jit(lambda x: jax.vjp(product, x)[1](cotangent))(rows)
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}
    np.testing.assert_array_equal(np.asarray(got, np.float64), np.asarray(rows, np.float64) @ values)
    # The rows' gradient is exact in fp32 (small integers times powers of two) and rounds once to bfloat16.
    expected = jnp.asarray(np.asarray(cotangent, np.float64) @ values.T, jnp.float32).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(gradient, np.float32), np.asarray(expected, np.float32))


@pytest.mark.parametrize("family, gathered", [("mma.sync", False), ("wgmma", False), ("wgmma", True)],
                         ids=["mma.sync", "wgmma", "wgmma gathered"])
def test_the_mainloops_nvfp4_stage_decode_lowers_for_cuda(family, gathered):
    """`mosaic_gpu.gmm` with `scales`; on Hopper, gathered rows and the decoded buffer under one transform
    (row 14111: its 16-column stores held it to a narrower swizzle, which layout inference could not
    assign beside the rows', on a GH200 and in this lowering alike)."""
    words = jax.ShapeDtypeStruct((1, 128, 512 // 8), jnp.uint32)
    scales = jax.ShapeDtypeStruct((1, 128, 512 // 16), jnp.float8_e4m3fn)
    rows = jax.ShapeDtypeStruct((60 if gathered else 256, 512), jnp.bfloat16)
    table = jax.ShapeDtypeStruct((256,), jnp.int32)
    name = "sm90" if family == "wgmma" else "sm80"
    tiles = tiling.Tiles(64, 64, 256, 2 if not gathered else 3, 1, family=family)

    def packed(rows, words, scales, table):
        return mosaic_gpu.gmm(rows, words, jnp.asarray([256], jnp.int32), tiles=tiles, transpose_rhs=True,
                              out_dtype=jnp.float32, multiprocessors=4, dense=not gathered, scales=scales,
                              gather=table if gathered else None)

    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), name)
    with generation.assumed(name), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(packed).trace(rows, words, scales, table).lower(lowering_platforms=("cuda",))


def test_the_mainloops_nvfp4_rows_decode_lowers_for_hopper():
    """`mosaic_gpu.gmm` with `packed_rows`: words and scales streamed at the row tile, each stage
    decoded in registers in the warpgroup MMA's fragment layout as the products' register operand."""
    words = jax.ShapeDtypeStruct((256, 512 // 8), jnp.uint32)
    scales = jax.ShapeDtypeStruct((256, 512 // 16), jnp.float8_e4m3fn)
    rows = jax.ShapeDtypeStruct((1, 16, 512), jnp.bfloat16)
    tiles = tiling.Tiles(128, 16, 256, 2, 1, warpgroups=2, family="wgmma")

    def swapped(words, rows, scales):
        return mosaic_gpu.gmm(words, rows, jnp.asarray([256], jnp.int32), tiles=tiles, transpose_rhs=True,
                              out_dtype=jnp.float32, multiprocessors=4, dense=True, scales=scales,
                              packed_rows=True)

    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        jax.jit(swapped).trace(words, rows, scales).lower(lowering_platforms=("cuda",))


@INTERPRETS
@pytest.mark.parametrize("generation_name", ["sm80", "sm90"])
def test_an_nvfp4_products_packed_kernel_is_its_decoded_product(generation_name):
    """`gemm.nvfp4_product` under `generation.chosen(nvfp4='packed')`: the template's mainloop decoding
    each stage in place (row 3621); integer rows keep every product and sum exact in fp32."""
    matrix, values = nvfp4(8, 512, 128, scale=0.25)
    rows = jnp.asarray(np.random.default_rng(9).integers(-3, 4, size=(96, 512)), jnp.float32)
    cotangent = jnp.asarray(np.random.default_rng(10).integers(-2, 3, size=(96, 128)), jnp.float32)

    def product(x):
        return gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32, interpret_on_cpu=True)

    got, want = (routed(product, rows, cotangent=cotangent, gpu=generation_name, choice="nvfp4",
                        kernel=kernel) for kernel in ("packed", "xla"))
    for got_leaf, want_leaf in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(got_leaf), np.asarray(want_leaf))
    np.testing.assert_array_equal(np.asarray(got[0], np.float64), grouped_truth(rows, values))


SPANS = ((5, 70), (130, 161))
"""Output columns read apart (row 15047): spans cutting the formats' 64-column tiles, 96 columns in all, no
whole tile of them."""


@pytest.mark.parametrize("columned", [False, True], ids=["a-scale-a-matrix", "a-scale-a-column"])
@pytest.mark.parametrize("kernel", ["packed", "xla"])
def test_an_nvfp4_matrixs_columns_multiply_as_its_products_columns(kernel, columned):
    """`NvFp4.columns` over `SPANS` cutting tiles, the narrower matrix padded to whole tiles and trimmed
    by the packed kernel; small integer rows keep every sum exact; each route the one asked (row 15047)."""
    matrix, _ = nvfp4(31, 512, 192, scale=0.25)
    if columned:
        matrix = dataclasses.replace(matrix, scale=jnp.exp2(jnp.arange(192) % 7 - 3.0).astype(jnp.float32))
    rows = jnp.asarray(np.random.default_rng(32).integers(-3, 4, size=(40, 512)), jnp.float32)

    def product(matrix):
        return np.asarray(routed(lambda x: gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32,
                                                              interpret_on_cpu=True),
                                 rows, gpu="sm90", choice="nvfp4", kernel=kernel)[0])

    kept = matrix.columns(SPANS)
    assert kept.shape == (512, 96) and kept.columned == columned
    whole = product(matrix)
    sliced = np.concatenate([whole[:, start:end] for start, end in SPANS], -1)
    np.testing.assert_array_equal(product(kept).view(np.uint32), sliced.view(np.uint32))


def test_an_nvfp4_products_packed_kernel_on_a_cpu_uninterpreted_is_its_decoded_product():
    """`gemm.nvfp4_product`: its launch's branch is CUDA's alone (`gemm._dispatched`); lowered for the
    CPU, the launch raised "Only interpret mode is supported on CPU backend" (row 8492: a packed
    product's per-shard cell)."""
    matrix, values = nvfp4(8, 512, 128, scale=0.25)
    rows = jnp.asarray(np.random.default_rng(11).integers(-3, 4, size=(96, 512)), jnp.float32)
    got, _ = routed(lambda x: gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32), rows, gpu="sm90",
                    choice="nvfp4", kernel="packed")
    np.testing.assert_array_equal(np.asarray(got, np.float64), grouped_truth(rows, values))


@INTERPRETS
def test_a_decode_sized_nvfp4_product_swapped_is_its_decoded_product():
    """`gemm.nvfp4_product`, swapped tile: the matrix decoded in registers into the warpgroup MMA's left
    operand, rows padded to 64 columns, read transposed (row 5387); every product and sum fp32-exact."""
    matrix, values = nvfp4(13, 1024, 256, scale=0.25)
    rows = jnp.asarray(np.random.default_rng(14).integers(-3, 4, size=(13, 1024)), jnp.float32)
    swapped = tiling.Tiles(128, 64, 256, 3, 1, warpgroups=2, family="wgmma.fed", swapped=True)
    launch = grouped_quantized.MosaicPackedGmm()

    def product(x, kernel):
        with generation.chosen(nvfp4=kernel):
            return gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed("sm90"):
        with tuning.seen() as launches:
            product(rows, "packed")
        assert all(launch.legal(observed.arguments, observed.config, generation.gpu_target())
                   for observed in launches
                   if isinstance(observed.op, grouped_quantized.MosaicPackedGmm)), launches
        with tuning.pinned({grouped_quantized.MosaicPackedGmm: swapped}):
            got = product(rows, "packed")
        want = product(rows, "xla")
    np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
    np.testing.assert_array_equal(np.asarray(got, np.float64), grouped_truth(rows, values))


def nvfp4_bank(seed: int, groups: int, depth: int, width: int) -> tuple[formats.NvFp4, np.ndarray]:
    """A bank of `groups` NVFP4 matrices (`nvfp4`'s each, its own tensor scale, row 4516) as one
    `formats.NvFp4` (`[groups, depth, width]`), and its values."""
    matrices = [nvfp4(seed + group, depth, width, scale=2.0 ** -group) for group in range(groups)]
    codes = jnp.stack([matrix.codes() for matrix, _ in matrices])
    scales = jnp.stack([matrix.scales.T for matrix, _ in matrices])
    bank = formats.NvFp4.of(codes, scales,
                            jnp.asarray([2.0 ** -group for group in range(groups)], jnp.float32))
    return bank, np.stack([values for _, values in matrices])


def a_gathered_packed_nvfp4_bank_is_its_values_product():
    """`gemm.gemm`'s `gather` (a mixture of experts' tokens read where they lie) on Hopper's packed NVFP4
    route, the mainloop decoding each stage in place (row 14111: the launch failed Mosaic's layout
    inference on a GH200). Run by tests/test_gpu_gemm.py's cells."""
    bank, values = nvfp4_bank(14, 4, 512, 128)
    rng = np.random.default_rng(15)
    tokens = jnp.asarray(rng.integers(-3, 4, size=(60, 512)), jnp.bfloat16)
    table = jnp.asarray(rng.integers(0, 60, 136), jnp.int32)
    sizes = np.asarray([40, 0, 72, 24])

    def product(route):
        with generation.chosen(nvfp4=route):
            return np.asarray(jax.jit(lambda x: gemm.gemm(x, bank, jnp.asarray(sizes, jnp.int32),
                                                          out_dtype=jnp.float32, gather=table))(tokens))

    truth = grouped_truth(np.asarray(tokens)[np.asarray(table)], values, sizes)
    packed, decoded = product("packed"), product("xla")
    np.testing.assert_array_equal(decoded, truth.astype(np.float32))
    np.testing.assert_array_equal(packed, decoded)


BANK_CELLS = [("sm80", "packed", (40, 0, 72, 24)), ("sm80", "xla", (0, 0, 0, 0)),
              ("sm90", "packed", (0, 0, 0, 0)), ("sm90", "xla", (40, 0, 72, 24))]
"""Each GPU on each route, at ragged or empty groups by turns: every pair of a GPU, a route and the groups
meets in some cell (a covering of their pairs), 4 cells where their product took 8."""


@pytest.mark.parametrize(("generation_name", "kernel", "sizes"), BANK_CELLS,
                         ids=[f"{g}-{k}-{'empty' if not any(z) else 'ragged'}" for g, k, z in BANK_CELLS])
def test_an_nvfp4_banks_grouped_product_is_its_values_product(generation_name, kernel, sizes):
    """`gemm.nvfp4_product` (row 4516: each expert its own tensor scale); integer rows keep fp32 exact.
    One group empty, rows past the groups; the packed walk, once suspected of hanging there, walks."""
    faulthandler.dump_traceback_later(240, exit=True)
    bank, values = nvfp4_bank(11, 4, 512, 128)
    sizes = np.asarray(sizes)
    count = 140 if sizes.sum() else 0
    rows = jnp.asarray(np.random.default_rng(12).integers(-3, 4, size=(count, 512)), jnp.float32)
    got, _ = routed(lambda x: gemm.nvfp4_product(x, bank, jnp.asarray(sizes, jnp.int32),
                                                 out_dtype=jnp.float32, interpret_on_cpu=True),
                    rows, gpu=generation_name, choice="nvfp4", kernel=kernel)
    faulthandler.cancel_dump_traceback_later()
    np.testing.assert_array_equal(np.asarray(got, np.float64), grouped_truth(rows, values, sizes))


@pytest.mark.parametrize("grouped", [False, True], ids=["matrix", "bank"])
@pytest.mark.parametrize("kernel", ["packed", "xla"])
def test_nvfp4_members_side_by_side_are_their_products_apart(kernel, grouped):
    """`NvFp4.columned`: gate and up projections with their own tensor scales fused into one matrix
    (row 13743: a ModelOpt source's fused experts); integer rows, dyadic values: exact in fp32."""
    experts = 3 if grouped else 1
    drawn = [nvfp4_bank(21 + member, experts, 512, 128) for member in range(2)]
    # Each member's own tensor scales, five binades apart from the other's.
    members = [dataclasses.replace(bank, scale=jnp.asarray(bank.scale) * 2.0 ** (5 * member))
               for member, (bank, _) in enumerate(drawn)]
    values = np.concatenate([held * 2.0 ** (5 * member) for member, (_, held) in enumerate(drawn)], axis=-1)
    fused = formats.NvFp4(jnp.concatenate([bank.words for bank in members], axis=-2),
                          jnp.concatenate([bank.scales for bank in members], axis=-2),
                          jnp.concatenate([jnp.repeat(jnp.asarray(bank.scale)[..., None], 128, axis=-1)
                                           for bank in members], axis=-1))
    assert fused.columned and fused.checked() is fused
    if not grouped:
        fused, values = jax.tree.map(lambda leaf: leaf[0], fused), values[0]
    counts = (40, 0, 56) if grouped else (96,)
    sizes = jnp.asarray(counts, jnp.int32) if grouped else None
    rows = jnp.asarray(np.random.default_rng(13743).integers(-3, 4, size=(96, 512)), jnp.float32)
    inner = {} if kernel == "packed" else {"grouped_matmul": "xla"}
    got, _ = routed(lambda x: gemm.nvfp4_product(x, fused, sizes, out_dtype=jnp.float32,
                                                 interpret_on_cpu=True),
                    rows, gpu="sm90", choice="nvfp4", kernel=kernel, **inner)
    np.testing.assert_array_equal(np.asarray(got, np.float64),
                                  grouped_truth(rows, values, counts if grouped else None))
    with pytest.raises(ValueError):
        dataclasses.replace(fused, scale=jnp.ones((7,), jnp.float32)).checked()


def test_a_columned_nvfp4_linear_binds_as_a_dense_kernel():
    """`quantized_loads.with_banks` binds `NvFp4.columned` (row 13743) by its matrix's rank, not its
    scale's; a packed matrix of another rank is refused by name."""
    from dew.interop.quantized_loads import with_banks
    from dew.interop.streaming import WeightLayout
    from dew.quantization import QUANTIZATION

    bank, _ = nvfp4_bank(31, 1, 512, 128)
    dense = jax.tree.map(lambda leaf: leaf[0], dataclasses.replace(
        bank, scale=jnp.repeat(jnp.asarray(bank.scale)[:, None], 128, axis=-1)))
    assert dense.columned and dense.shape == (512, 128)
    layout = WeightLayout("proj.weight", (("params", "proj", "kernel"),), (128, 512), transpose=(1, 0))
    variables = {"params": {"proj": {"kernel": jnp.zeros((512, 128), jnp.bfloat16)}}}
    bound = with_banks(variables, (layout,), {"proj.weight": dense})
    assert bound[QUANTIZATION]["proj"]["kernel"] is dense and "proj" not in bound["params"]
    # A stack of banks (rank 4) under an identity layout of its shape, which binds a bank as it stands: the
    # rank alone refuses it.
    stacked = jax.tree.map(lambda leaf: jnp.stack([leaf, leaf]), bank)
    whole = WeightLayout("experts.weight", (("params", "experts"),), stacked.shape)
    with pytest.raises(ValueError):
        with_banks({"params": {"experts": jnp.zeros(stacked.shape, jnp.bfloat16)}}, (whole,),
                   {"experts.weight": stacked})


@pytest.mark.parametrize("columned", [False, True], ids=["scale a matrix", "scale a column"])
def test_an_nvfp4_bank_of_no_experts_multiplies_no_rows(columned):
    """`factored`'s `groups`, each row taking its group's scale where there is none (the factor
    reshaped to `[0, -1]` raised)."""
    scale = jnp.zeros((0, 128) if columned else (0,), jnp.float32)
    bank = formats.NvFp4(jnp.zeros((0, 128, 64), jnp.uint32), jnp.zeros((0, 128, 32), jnp.float8_e4m3fn),
                         scale)
    assert bank.checked().columned == columned
    rows = jnp.zeros((0, 512), jnp.float32)
    with generation.chosen(nvfp4="xla"):
        out, pull = jax.vjp(lambda rows: gemm.nvfp4_product(rows, bank, jnp.zeros((0,), jnp.int32),
                                                            out_dtype=jnp.float32), rows)
        (grad,) = pull(jnp.zeros((0, 128), jnp.float32))
    assert out.shape == (0, 128) and grad.shape == (0, 512)


@pytest.mark.parametrize("grouped", [False, True], ids=["matrix", "bank"])
@pytest.mark.parametrize("kernel", ["packed", "xla"])
def test_an_nvfp4_column_scale_of_2_122_keeps_its_product_and_gradient_finite(kernel, grouped):
    """`NvFp4.columned` (row 13743): the decode's owed 2^8 folded into the scale (2^130) was infinite."""
    from dew.quantization import packed_values

    experts, depth, width = (2 if grouped else 1), 256, 64
    large = (np.arange(width)[None] + np.arange(experts)[:, None]) % 2 == 0
    scale = np.where(large, 2.0 ** 122, 2.0 ** 100).astype(np.float32)
    matrix = formats.NvFp4.of(jnp.full((experts, depth, width), 0.5, jnp.float32),
                              jnp.full((experts, depth // 16, width), 0.25, jnp.float8_e4m3fn),
                              jnp.asarray(scale))
    if not grouped:
        matrix = jax.tree.map(lambda leaf: leaf[0], matrix)
    values = np.asarray(packed_values(matrix), np.float64).reshape(experts, depth, width)
    assert set(np.unique(values)) == {2.0 ** 97, 2.0 ** 119}
    counts = (40, 24) if grouped else (64,)
    sizes = jnp.asarray(counts, jnp.int32) if grouped else None
    rng = np.random.default_rng(14032)
    rows = jnp.asarray(rng.integers(-1, 2, size=(64, depth)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-1, 2, size=(64, width)), jnp.float32)
    inner = {} if kernel == "packed" else {"grouped_matmul": "xla"}
    out, grad = routed(lambda rows: gemm.nvfp4_product(rows, matrix, sizes, out_dtype=jnp.float32,
                                                       interpret_on_cpu=True),
                       rows, cotangent=cotangent, gpu="sm90", choice="nvfp4", kernel=kernel, **inner)
    transposed = np.swapaxes(values, -1, -2)
    gradient = grouped_truth(cotangent, transposed, counts)
    magnitudes = grouped_truth(np.abs(np.asarray(cotangent)), transposed, counts)
    np.testing.assert_array_equal(np.asarray(out, np.float64), grouped_truth(rows, values, counts))
    assert np.all(np.isfinite(np.asarray(grad)))
    assert_fp32_reduction_bound(grad, gradient, magnitudes, width)


@pytest.mark.parametrize(("kernel", "gathered"), [("packed", False), ("packed", True), ("xla", True)])
def test_a_stack_of_nvfp4_banks_is_read_at_its_layer_as_that_layers_bank(kernel, gathered):
    """`gemm.nvfp4_product` on a scanned packed load's stack (row 4861): `mosaic_gpu.gmm`'s `first` reading
    the layer's experts in place, else decoded; `gathered`: a scanned MoE layer's gather (row 5391)."""
    banks = [nvfp4_bank(20 + 4 * layer, 4, 256, 128)[0] for layer in range(3)]
    stack = jax.tree.map(lambda *fields: jnp.stack(fields), *banks)
    sizes = jnp.asarray([40, 0, 56, 24], jnp.int32)
    rows = jnp.asarray(np.random.default_rng(21).integers(-3, 4, size=(128, 256)), jnp.float32)
    cotangent = jnp.asarray(np.random.default_rng(22).integers(-3, 4, size=(128, 128)), jnp.float32)
    table = jnp.asarray(np.random.default_rng(23).integers(0, 100, 128), jnp.int32) if gathered else None

    def product(rows, matrix, layer=None):
        return gemm.nvfp4_product(rows, matrix, sizes, table, layer=layer, out_dtype=jnp.float32,
                                  interpret_on_cpu=True)

    def pulled(rows, matrix, layer=None):
        out, pull = jax.vjp(lambda x: product(x, matrix, layer), rows)
        return out, pull(cotangent)[0]

    with generation.assumed("sm90"), generation.chosen(nvfp4=kernel), generation.routes() as routes:
        # One program for the stack at a traced layer and one for a bank, each run at every layer: three eager
        # traces of the interpreted kernel a layer ran past a group's target (row 12471's file).
        stacked = jax.jit(lambda layer: pulled(rows, stack, layer))
        alone = jax.jit(lambda bank: pulled(rows, bank))
        for layer, bank in enumerate(banks):
            got, want = stacked(jnp.asarray(layer)), alone(bank)
            for got_leaf, want_leaf in zip(got, want, strict=True):
                assert np.asarray(got_leaf).tobytes() == np.asarray(want_leaf).tobytes(), layer
    assert {route.kernel for route in routes if route.choice == "nvfp4"} == {kernel}, routes


def test_an_nvfp4_bank_packs_its_nibbles_on_the_host_as_its_values():
    """`formats.NvFp4.of` taking uint8 nibbles (row 4516: a checkpoint's E2M1 codes, never floats)."""
    rng = np.random.default_rng(13)
    nibbles = rng.integers(0, 16, size=(2, 256, 64)).astype(np.uint8)
    scales = np.exp2(rng.integers(-3, 4, size=(2, 16, 64))).astype(jnp.float8_e4m3fn)
    scale = np.asarray([0.5, 0.25], np.float32)
    host = formats.NvFp4.of(nibbles, scales, scale)
    assert all(isinstance(field, np.ndarray) for field in (host.words, host.scales, host.scale))
    values = fake_quant.E2M1[nibbles]
    device = formats.NvFp4.of(jnp.asarray(values, jnp.float32), jnp.asarray(scales), jnp.asarray(scale))
    np.testing.assert_array_equal(host.words, np.asarray(device.words))


@pytest.mark.parametrize("kernel", ["packed", "xla"])
def test_gemm_takes_an_nvfp4_bank_as_its_matrix(kernel):
    """`gemm.gemm` (row 4516: moe's projection seam, no branch of its own): bias epilogue on the fp32
    sums before the one rounding; under `kernel` the packed kernel's producer gathers the rows."""
    faulthandler.dump_traceback_later(240, exit=True)
    bank, values = nvfp4_bank(14, 4, 512, 128)
    rng = np.random.default_rng(15)
    tokens = jnp.asarray(rng.integers(-3, 4, size=(60, 512)), jnp.float32)
    table = jnp.asarray(rng.integers(0, 60, 136), jnp.int32)
    slots = jnp.asarray(rng.permutation(136), jnp.int32)
    sizes = np.asarray([40, 0, 72, 24])
    bias = jnp.asarray(rng.integers(-2, 3, size=(4, 128)), jnp.float32)

    def plus(acc, b):
        return acc + b

    with generation.assumed("sm90"), generation.chosen(nvfp4=kernel):
        got = gemm.gemm(tokens, bank, jnp.asarray(sizes, jnp.int32), out_dtype=jnp.float32, gather=table,
                        scatter=slots, epilogue=Hook(plus, (Side(bias, ("groups", "columns")),)),
                        interpret_on_cpu=True)
        with pytest.raises(ValueError):
            gemm.gemm(tokens, bank, jnp.asarray(sizes, jnp.int32), out_dtype=jnp.float32,
                      prologue=Hook(lambda x: x))
    faulthandler.cancel_dump_traceback_later()
    truth = (grouped_truth(np.asarray(tokens)[np.asarray(table)], values, sizes)
             + np.repeat(np.asarray(bias, np.float64), sizes, axis=0))
    placed = np.zeros_like(truth)
    placed[np.asarray(slots)] = truth
    np.testing.assert_array_equal(np.asarray(got, np.float64), placed)


def test_an_nvfp4_products_input_gradient_keeps_its_cotangents_precision():
    """`gemm.nvfp4_product`: a cotangent narrowed to bfloat16 first rounds -511/512 to -1, summing to 0."""
    matrix = formats.NvFp4.quantized(jnp.ones((256, 128), jnp.float32))
    rows = jnp.zeros((8, 256), jnp.float32)
    cotangent = jnp.zeros((8, 128), jnp.float32).at[:, 0].set(1.0).at[:, 1].set(-511 / 512)
    _, d_rows = routed(lambda x: gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32, interpret_on_cpu=True),
                       rows, cotangent=cotangent, gpu="sm90", choice="nvfp4", kernel="packed")
    np.testing.assert_array_equal(np.asarray(d_rows), np.full((8, 256), 1 / 512, np.float32))


@jax.tree_util.register_dataclass
@dataclasses.dataclass(frozen=True)
class _EarlierBank:
    """An NVFP4 bank as an earlier Dew registered it (`formats.NvFp4` before row 13700): its digest `form` a
    leaf after its words, scales and scale, the layout its checkpoints hold."""

    words: jax.Array
    scales: jax.Array
    scale: jax.Array
    form: jax.Array


def test_a_bank_carries_its_forms_version_and_a_load_refuses_another(tmp_path):
    """`formats.NvFp4`'s form version, `formats.FORM` (the encoder's digest, `bits.BitForm.version`;
    algebra.md 7.4, row 6101), held beside its words (`formats.stored`), checked by `formats.restored`."""
    from dew.checkpoints import Checkpoints

    bank, _ = nvfp4_bank(3, 2, 256, 128)
    assert bank.form == formats.FORM
    stacked = jax.tree.map(lambda *layers: jnp.stack(layers), bank, bank)
    assert stacked.layer(jnp.int32(1)).form == formats.FORM
    reordered = formats.form_version(bits.NVFP4_BFLOAT16_FORM.version,
                                     formats.staged_rows(formats.NVFP4_STAGE)[::-1])
    assert reordered != formats.FORM
    with pytest.raises(ValueError):
        dataclasses.replace(bank, form=reordered).checked()
    other = dataclasses.replace(bank, form=bytes(8))
    with pytest.raises(ValueError):
        other.checked()
    def template(of):
        where = jax.sharding.make_single_device_sharding(jax.devices()[0])
        return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=where), of)

    for name, written, refused in (("same", bank, False), ("other", other, True)):
        checkpoints = Checkpoints(str(tmp_path / name))
        checkpoints.save(1, {"bank": written})
        checkpoints.wait()
        if refused:
            with pytest.raises(ValueError):
                Checkpoints(str(tmp_path / name)).restore(template({"bank": bank}))
        else:
            restored = Checkpoints(str(tmp_path / name)).restore(template({"bank": bank}))[0]["bank"]
            np.testing.assert_array_equal(np.asarray(restored.words), np.asarray(written.words))
    # A checkpoint an earlier Dew wrote, its digest a leaf of its bank (`_EarlierBank`, the layout it
    # registered), a stacked bank's a row a layer, layer-sharded across two devices where there are two:
    # restored into this Dew's stacked bank where every row is this Dew's form, refused where its second
    # layer's row is another encoder's (row 8958's collective check of the rows each process holds).
    digest = np.frombuffer(formats.FORM, np.uint8)
    devices = jax.devices()[:2] if len(jax.devices()) >= 2 else jax.devices()[:1]
    by_layer = jax.sharding.NamedSharding(jax.sharding.Mesh(np.array(devices), ("layers",)),
                                          jax.sharding.PartitionSpec("layers"))
    for name, second, refused in (("earlier", digest, False), ("earlier-mixed", np.zeros(8, np.uint8), True)):
        earlier = _EarlierBank(*(jax.device_put(np.asarray(field), by_layer)
                                 for field in (stacked.words, stacked.scales, stacked.scale)),
                               jax.device_put(np.stack([digest, second]), by_layer))
        checkpoints = Checkpoints(str(tmp_path / name))
        checkpoints.save(1, {"bank": earlier})
        checkpoints.wait()
        wanted = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=by_layer),
                              {"bank": stacked})
        if refused:
            with pytest.raises(ValueError):
                Checkpoints(str(tmp_path / name)).restore(wanted)
        else:
            restored = Checkpoints(str(tmp_path / name)).restore(wanted)[0]["bank"]
            assert isinstance(restored, formats.NvFp4) and restored.form == formats.FORM
            np.testing.assert_array_equal(np.asarray(restored.scales), np.asarray(stacked.scales))


@pytest.mark.parametrize("group_sizes", [None, (8, 8)], ids=["matrix", "expert bank"])
def test_an_nvfp4_product_over_operands_a_mesh_splits_decodes_its_matrix(group_sizes):
    """An NVFP4 product at the H100's 16-row decode cell (`grouped_cells.NVFP4_CELLS`), a matrix's or an
    expert bank's, takes its packed launch over whole operands and decodes its matrix where a mesh XLA places
    splits them (an automatic axis of two, `sharding.automatic_axes`), as every GEMM selector's launch reads
    one device's operands whole (row 11642: a Linear forced XLA by hand beside it, and an expert bank's
    product took the packed launch under such a mesh)."""
    from jax.sharding import AbstractMesh, AxisType

    if group_sizes is None:
        matrix, sizes = nvfp4(0, 512, 128, scale=0.25)[0], None
    else:
        rng = np.random.default_rng(1)
        codes = rng.integers(0, 16, size=(len(group_sizes), 512, 128)).astype(np.uint8)
        powers = rng.integers(-3, 4, size=(len(group_sizes), 32, 128))
        scales = np.exp2(powers).astype(ml_dtypes.float8_e4m3fn)
        matrix = formats.NvFp4.of(codes, scales, np.full(len(group_sizes), 0.25, np.float32))
        sizes = jnp.asarray(group_sizes, jnp.int32)
    rows = jax.ShapeDtypeStruct((16, 512), jnp.bfloat16)

    def taken(mesh):
        with (generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh),
              generation.routes() as routes):
            jax.eval_shape(lambda x: gemm.nvfp4_product(x, matrix, sizes, out_dtype=jnp.float32), rows)
        return {route.kernel for route in routes if route.choice == "nvfp4"}

    whole = AbstractMesh((1,), ("data",), axis_types=(AxisType.Auto,))
    split = AbstractMesh((2,), ("data",), axis_types=(AxisType.Auto,))
    assert taken(whole) == {"packed"}
    assert taken(split) == {"xla"}


def the_quantize_epilogue_encodes_as_bits_encoded(minifloat: bits.Minifloat, interpret_on_cpu: bool = False
                                                   ) -> None:
    """`bits.encode_form` in the epilogue; `(codes, scale)` as in `NvFp4Block` (rows 8547, 12037, 12160).
    Interpreted, `BitForm.traced`; on a GPU, its PTX inline (`inline_forms.registers`, row 14105)."""
    rng = np.random.default_rng(17)
    lhs = jnp.asarray(rng.integers(-3, 4, size=(128, 128)), jnp.bfloat16)
    rhs = jnp.asarray(rng.integers(-3, 4, size=(128, 128)), jnp.bfloat16)
    acc = jnp.dot(lhs, rhs, preferred_element_type=jnp.float32)
    words = jax.lax.bitcast_convert_type(acc, jnp.uint32)
    expected_u8 = bits.encoded(words, minifloat).astype(jnp.uint8)
    with generation.chosen(grouped_matmul="mosaic"), generation.routes() as routes:
        got, scale = quantized.gemm_quantized(lhs, rhs, minifloat=minifloat,
                                              interpret_on_cpu=interpret_on_cpu)
        got_s, scale_s = quantized.gemm_quantized(lhs, rhs, minifloat=minifloat, tensor_scale=2.0,
                                                  interpret_on_cpu=interpret_on_cpu)
    assert ("grouped_matmul", "mosaic") in {(route.choice, route.kernel) for route in routes}
    out_dtype = quantized.minifloat_dtype(minifloat)
    assert isinstance(got, jax.Array) and got.dtype == out_dtype and float(scale) == 1.0
    got_u8 = jax.lax.bitcast_convert_type(got, jnp.uint8)
    np.testing.assert_array_equal(np.asarray(got_u8), np.asarray(expected_u8))
    assert isinstance(got_s, jax.Array) and got_s.dtype == out_dtype and float(scale_s) == 2.0
    scaled_u8 = bits.encoded(jax.lax.bitcast_convert_type(acc / jnp.float32(2.0), jnp.uint32),
                             minifloat).astype(jnp.uint8)
    np.testing.assert_array_equal(np.asarray(jax.lax.bitcast_convert_type(got_s, jnp.uint8)),
                                  np.asarray(scaled_u8))


@INTERPRETS
@pytest.mark.parametrize("minifloat", [bits.E4M3, bits.E5M2], ids=["e4m3", "e5m2"])
def test_gemm_quantize_epilogue_matches_bits_encoded(minifloat):
    """The quantize epilogue's encode, interpreted on an H100's template, is `bits.encoded`
    (`the_quantize_epilogue_encodes_as_bits_encoded`; its compiled PTX is tests/test_gpu_gemm.py's)."""
    with generation.assumed("sm90"):
        the_quantize_epilogue_encodes_as_bits_encoded(minifloat, interpret_on_cpu=True)


@lowers("sm90")
def test_gemm_quantize_epilogue_lowers_inline_ptx():
    """`quantized.gemm_quantized`'s epilogue via `bits.encode_form`'s inline PTX (rows 8547, 12037);
    an A100's, compiled through ptxas, is `test_a_quantize_epilogue_compiles_for_an_a100`'s."""
    gpu = "sm90"
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    w = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), gpu)
    with (generation.assumed(gpu), jax.sharding.use_abstract_mesh(mesh),
          generation.chosen(grouped_matmul="mosaic")):
        jax.jit(lambda a, b: quantized.gemm_quantized(a, b, minifloat=bits.E4M3)).trace(x, w).lower(
            lowering_platforms=("cuda",))
        jax.jit(lambda a, b: quantized.gemm_quantized(a, b, minifloat=formats.MxFp8)).trace(x, w).lower(
            lowering_platforms=("cuda",))


@COMPILES_ON_CPU
@pytest.mark.parametrize("minifloat", [bits.E4M3, bits.E5M2, formats.MxFp8], ids=["e4m3", "e5m2", "mxfp8"])
def test_a_quantize_epilogue_compiles_for_an_a100(minifloat):
    """`quantized.gemm_quantized`: codes and scales cross the launch as bytes, viewed as float8 past it;
    stored as float8, the kernel died compiling (SIGSEGV in `GpuModuleToAssemblyPass`, row 14235)."""
    from kernel_compile import lowered_for

    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    with generation.chosen(grouped_matmul="mosaic"):
        product = functools.partial(quantized.gemm_quantized, minifloat=minifloat)
        lowered_for(product, (x, x), "sm80").compile()


def _columned_case(rows: int, *, grouped: bool):
    """Rows of a call and an NVFP4 matrix (or a bank of two experts with its group sizes) whose tensor scale
    is one a column (`NvFp4.columned`)."""
    rng = np.random.default_rng(13743)
    experts = (2,) if grouped else ()
    matrix = formats.NvFp4.of(jnp.asarray(rng.integers(-2, 3, (*experts, 512, 128)), jnp.float32),
                              jnp.ones((*experts, 32, 128), jnp.float8_e4m3fn),
                              jnp.asarray(np.exp2(rng.integers(-4, 4, (*experts, 128))), jnp.float32))
    sizes = jnp.asarray([rows // 2, rows - rows // 2], jnp.int32) if grouped else None
    return jax.ShapeDtypeStruct((rows, 512), jnp.bfloat16), matrix, sizes


def a_packed_nvfp4_prefills_finish_is_its_products_finished_apart():
    """`gemm._packed_finish`, the scale and the owed 2^8 in the epilogue; apart, XLA's decoded product
    and `factored`'s finish after it. On a GPU, run by tests/test_gpu_gemm.py's cells."""
    rng = np.random.default_rng(13743)
    codes = rng.integers(-2, 3, (2, 256, 128)).astype(np.float32) / 2
    scales = np.tile(np.asarray([1.0, 0.25, 8.0], np.float32), 43)[:128]
    scale = np.stack([scales, np.roll(scales, 1)])
    bank = formats.NvFp4.of(jnp.asarray(codes), jnp.ones((2, 16, 128), jnp.float8_e4m3fn), jnp.asarray(scale))
    rows = rng.integers(-1, 2, (256, 256)).astype(np.float32)
    sizes = jnp.asarray([128, 128], jnp.int32)

    def product(route):
        with generation.chosen(nvfp4=route), tuning.seen() as launched:
            out = np.asarray(jax.jit(lambda x: gemm.nvfp4_product(x, bank, sizes, out_dtype=jnp.float32))(
                jnp.asarray(rows, jnp.bfloat16)))
        return out, _packed_epilogues(launched)

    truth = np.concatenate([rows[group * 128:(group + 1) * 128].astype(np.float64) @ codes[group]
                            * scale[group].astype(np.float64) for group in range(2)]).astype(np.float32)
    (finished, hooked), (apart, _) = product("packed"), product("xla")
    # The packed call's launch took the finish in its epilogue (else the finish was XLA's).
    assert hooked and all(epilogue is not None for epilogue in hooked), hooked
    assert np.isfinite(truth).all()
    np.testing.assert_array_equal(apart.view(np.uint32), truth.view(np.uint32))
    np.testing.assert_array_equal(finished.view(np.uint32), apart.view(np.uint32))


def _packed_epilogues(launched) -> list:
    """The epilogue of each packed NVFP4 launch a trace took (`tuning.seen`)."""
    return [observed.keyed.arguments["hooks"].epilogue for observed in launched
            if isinstance(observed.op, grouped_quantized.MosaicPackedGmm)]


@pytest.mark.parametrize("grouped", [False, True], ids=["matrix", "bank"])
def test_a_packed_nvfp4_call_finishes_its_scale_in_its_launch_where_it_varies_by_group(grouped):
    """`gemm._packed_finish` (row 13743), with the decode's owed 2^8; a matrix's one scale left to XLA's
    output conversion, which the epilogue's finish only slowed on a GH200."""

    def epilogues(rows, *, interpret):
        spec, matrix, sizes = _columned_case(rows, grouped=grouped)
        with generation.assumed("sm90"), generation.chosen(nvfp4="packed"), tuning.seen() as launched:
            jax.eval_shape(lambda x: gemm.nvfp4_product(x, matrix, sizes, out_dtype=jnp.float32,
                                                        interpret_on_cpu=interpret), spec)
        found = _packed_epilogues(launched)
        assert found, rows
        return found

    assert all((epilogue is not None) == grouped for epilogue in epilogues(256, interpret=False))
    assert all(epilogue is None for epilogue in epilogues(256, interpret=True))
    # A decode's rows (the receipts' decode cells, `NVFP4_DECODE_ROWS`) keep the factor after the launch.
    assert all(epilogue is None for epilogue in epilogues(16, interpret=False))


@pytest.mark.parametrize("interpret", [False, True], ids=["native", "interpretation asked on a GPU"])
def test_a_packed_nvfp4_pin_its_finish_cannot_take_keeps_the_plain_launch(interpret):
    """`gemm._packed_finish`: the optional finish bound as its native launch is (row 13743), where the
    finish's pin, refused as a spill refuses it, would have raised; the factor is XLA's after it."""
    from dew.nn.kernels.templates import report

    spec, matrix, sizes = _columned_case(256, grouped=True)
    launch = grouped_quantized.MosaicPackedGmm()
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")

    def packed(pins):
        with generation.chosen(nvfp4="packed"), tuning.pinned(pins), tuning.seen() as launched:
            jax.jit(lambda x: gemm.nvfp4_product(x, matrix, sizes, out_dtype=jnp.float32,
                                                 interpret_on_cpu=interpret)).trace(spec)
        return [(observed.config, observed.arguments) for observed in launched.held()
                if isinstance(observed.arguments.op, grouped_quantized.MosaicPackedGmm)]

    with report.refusals(), generation.assumed("sm90"), jax.sharding.use_abstract_mesh(mesh):
        target = generation.gpu_target()
        [(config, hooked)] = [(config, ba) for config, ba in packed({})
                              if ba.arguments["hooks"].epilogue is not None]
        assert not hooked.arguments["interpret"]
        plain = launch.bind(**{name: value for name, value in hooked.arguments.items()
                               if name not in ("hooks", "epilogue_operands")})
        assert launch.pinnable(plain, launch.completed(plain, config))
        report.refuse_launch(launch, hooked, launch.completed(hooked, config), {launch.KERNEL})
        assert launch.derived(hooked, target) not in (None, config)
        after = packed({grouped_quantized.MosaicPackedGmm: config})
    assert after and all(ba.arguments["hooks"].epilogue is None for _, ba in after), after
    assert all(taken == launch.completed(plain, config) for taken, _ in after), after


@pytest.mark.parametrize("gpu", [pytest.param("sm80", marks=lowers("sm80")),
                                 pytest.param("sm90", marks=lowers("sm90"))])
def test_a_packed_nvfp4_prefill_finishing_its_scale_lowers_for_cuda(gpu):
    """`gemm.nvfp4_product`, the tensor scale one a column of each of a bank's two experts, taken by the
    launch's epilogue as a side each tile reads where it lands (row 13743)."""
    spec, matrix, sizes = _columned_case(256, grouped=True)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), gpu)
    with (generation.assumed(gpu), jax.sharding.use_abstract_mesh(mesh), generation.chosen(nvfp4="packed"),
          tuning.seen() as launched):
        traced = jax.jit(lambda x: gemm.nvfp4_product(x, matrix, sizes, out_dtype=jnp.float32)).trace(spec)
        finished = _packed_epilogues(launched)
        assert finished and all(epilogue is not None for epilogue in finished), finished
        traced.lower(lowering_platforms=("cuda",))


def test_packed_rows_supported_reads_bundle_fragment_name():
    """`packed.rows_supported` checks `family.name` prefix in `bits.NVFP4_BFLOAT16.fragments` (row 12038)."""
    from dew.nn.kernels.templates import bundles
    from dew.nn.kernels.templates.gemm import packed

    sm90_bundles = bundles.groups("sm90", jnp.bfloat16, stated=True)[0]
    assert all(packed.rows_supported(family) for family in sm90_bundles)
    assert not packed.rows_supported(bundles.of("sm80", jnp.bfloat16))


def test_a_hooks_admission_traces_its_epilogue_in_its_issuing_bundles_layout():
    """`hooks.hook_lowers`: `quantized.epilogue_register_layout`, which an encoding epilogue lowers by,
    holds the bundle's layout while the hook traces (row 12038; the bundle resolved once)."""
    from dew.nn.kernels.templates import bundles
    from dew.nn.kernels.templates.gemm import hooks, quantized

    seen = {}

    def recording(name):
        def hook(acc):
            seen[name] = quantized.epilogue_register_layout()
            return acc

        return hook

    tile = jax.ShapeDtypeStruct((128, 128), jnp.bfloat16)
    for name in ("sm90", "sm80", "v5e"):
        assert hooks.hook_lowers(recording(name), (tile,), generation.gpu_target(name))
    assert seen == {"sm90": bundles.groups("sm90", jnp.bfloat16, stated=True)[0][0].layout,
                    "sm80": bundles.of("sm80", jnp.bfloat16).layout, "v5e": None}

def test_e8m0_bit_form_is_exact():
    """`E8M0_SCALE_FORM` is exact on every byte under high-byte noise, and `MxFp8.decoded` handles subnormal
    `0x00` and `0xFF` NaN across fp32 and fp64 (row 9040)."""
    # Exhaustive check of branchless E8M0_SCALE_FORM across all 256 bytes and high-byte noise.
    all_bytes = np.arange(256, dtype=np.uint32)
    exp_normal = np.ldexp(np.ones(254, dtype=np.float32), np.arange(1, 255) - 127)
    for high in (0, 0xAB00, 0xFFFF00, 0x12345600):
        val_np = np.asarray(bits.e8m0_decoded(jnp.asarray(all_bytes | high, jnp.uint32)))
        assert val_np[0] == np.float32(2.0 ** -127)
        assert np.isnan(val_np[255])
        np.testing.assert_array_equal(val_np[1:255], exp_normal)
    # MxFp8.decoded preserves 0x00 (2^-127) without FTZ flush on normal outputs (4 * 2^-127 = 2^-125 in fp32
    # and fp64; 1 * 2^-127 in fp64) and 0xFF (NaN).
    raw_codes = jnp.full((1, 64), 4.0, jnp.float8_e4m3fn)
    e8m0_scales = jnp.asarray([[0, 255]], jnp.uint8)
    mx = formats.MxFp8(raw_codes, e8m0_scales)
    dec32 = np.asarray(mx.decoded(jnp.float32))
    np.testing.assert_array_equal(dec32[0, :32], np.full((32,), np.float32(4.0 * 2.0 ** -127)))
    assert np.all(np.isnan(dec32[0, 32:]))
    with jax.enable_x64():
        dec64 = np.asarray(mx.decoded(jnp.float64))
        np.testing.assert_array_equal(dec64[0, :32], np.full((32,), np.float64(4.0 * 2.0 ** -127)))
        assert np.all(np.isnan(dec64[0, 32:]))
        mx_one = formats.MxFp8(jnp.ones((1, 64), jnp.float8_e4m3fn), e8m0_scales)
        np.testing.assert_array_equal(np.asarray(mx_one.decoded(jnp.float64))[0, :32],
                                      np.full((32,), np.float64(2.0 ** -127)))

@pytest.mark.parametrize("gpu", [pytest.param("sm80", marks=lowers("sm80")),
                                 pytest.param("sm90", marks=lowers("sm90"))])
def test_gemm_quantized_nvfp4_block_matches_bits_nvfp4_coded_and_lowers(gpu: str):
    """`quantized.gemm_quantized`, matching `formats.NvFp4Block.quantized` and `formats.MxFp8.quantized`;
    lowering through Mosaic GPU on sm80/sm90 (rows 8547, 12037)."""
    rng = np.random.default_rng(8547)
    x = jnp.asarray(rng.standard_normal((64, 64)) / np.sqrt(64), jnp.bfloat16)
    w = jnp.asarray(rng.standard_normal((64, 64)) / np.sqrt(64), jnp.bfloat16)
    acc = jax.lax.dot(x, w, preferred_element_type=jnp.float32)
    ref_nv = formats.NvFp4Block.quantized(acc)
    got_nv = jax.jit(lambda a, b, s: quantized.gemm_quantized(
        a, b, minifloat=formats.NvFp4Block, tensor_scale=s))(x, w, ref_nv.scale)
    assert isinstance(got_nv, formats.NvFp4Block)
    np.testing.assert_array_equal(np.asarray(got_nv.codes), np.asarray(ref_nv.codes))
    np.testing.assert_array_equal(np.asarray(got_nv.scales), np.asarray(ref_nv.scales))
    np.testing.assert_array_equal(np.asarray(got_nv.scale), np.asarray(ref_nv.scale))
    np.testing.assert_array_equal(np.asarray(got_nv.decoded()), np.asarray(ref_nv.decoded()))

    ref_mx = formats.MxFp8.quantized(acc)
    got_mx = jax.jit(lambda a, b: quantized.gemm_quantized(a, b, minifloat=formats.MxFp8))(x, w)
    assert isinstance(got_mx, formats.MxFp8)
    np.testing.assert_array_equal(np.asarray(got_mx.codes), np.asarray(ref_mx.codes))
    np.testing.assert_array_equal(np.asarray(got_mx.scales), np.asarray(ref_mx.scales))
    np.testing.assert_array_equal(np.asarray(got_mx.decoded()), np.asarray(ref_mx.decoded()))
    with pytest.raises(ValueError):
        quantized.gemm_quantized(x, jnp.ones((64, 33), jnp.bfloat16), minifloat=formats.MxFp8)
    with pytest.raises(ValueError):
        quantized.gemm_quantized(x, jnp.ones((64, 24), jnp.bfloat16), minifloat=formats.NvFp4Block)
    x_s = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    w_s = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    s_s = jax.ShapeDtypeStruct((), jnp.float32)
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), gpu)
    with (generation.assumed(gpu), jax.sharding.use_abstract_mesh(mesh),
          generation.chosen(grouped_matmul="mosaic")):
        jax.jit(lambda a, b, s: quantized.gemm_quantized(a, b, minifloat=bits.E2M1, tensor_scale=s)).trace(
            x_s, w_s, s_s).lower(lowering_platforms=("cuda",))


def test_ternary_weights_checkpoint_restore_verifies_form_and_scale(tmp_path):
    """`formats.restored` checks a stored or supplied bank's scale shape as a read one's (row 12161);
    another encoder's form version refused as an NVFP4 bank's is (`a_bank_carries_its_forms_version`)."""
    from dew.checkpoints import Checkpoints

    where = jax.sharding.make_single_device_sharding(jax.devices()[0])

    def template(of):
        return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=where), of)

    good = formats.TernaryWeights.of(np.ones((256, 64), np.float32), scale=2.0)
    ok_ckpt = Checkpoints(str(tmp_path / "ok"))
    ok_ckpt.save(1, {"w": good})
    ok_ckpt.wait()
    # Beside it, a concrete bank the checkpoint holds none of: kept as supplied, as any concrete leaf is.
    supplied = formats.TernaryWeights.of(np.full((256, 64), -1.0, np.float32), scale=0.5)
    held = Checkpoints(str(tmp_path / "ok")).restore({**template({"w": good}), "supplied": supplied})[0]
    restored = held["w"]
    np.testing.assert_array_equal(np.asarray(restored.words), np.asarray(good.words))
    np.testing.assert_array_equal(np.asarray(restored.scale), np.asarray(good.scale))
    assert isinstance(held["supplied"], formats.TernaryWeights), held["supplied"]
    np.testing.assert_array_equal(np.asarray(held["supplied"].words), np.asarray(supplied.words))
    bad_scale = dataclasses.replace(good, scale=jnp.ones((3,), jnp.float32))
    with pytest.raises(ValueError):
        Checkpoints(str(tmp_path / "ok")).restore({**template({"w": good}), "supplied": bad_scale})
    bad_ckpt = Checkpoints(str(tmp_path / "scale"))
    bad_ckpt.save(1, {"w": bad_scale})
    bad_ckpt.wait()
    with pytest.raises(ValueError):
        Checkpoints(str(tmp_path / "scale")).restore(template({"w": bad_scale}))


@pytest.mark.parametrize("depth, devices", [(768, 3), (256, 4)],
                         ids=["whole groups a device", "groups cut by the devices"])
@pytest.mark.mesh(devices=4)
def test_a_depth_split_nvfp4_projection_decodes_and_pulls_back_on_an_explicit_mesh(depth, devices):
    """`gemm.nvfp4_product` and `formats.NvFp4.decoded` under a depth split of whole groups a device
    and of half a group: the unsplit matrix's results (row 14097)."""
    from jax.sharding import AxisType, PartitionSpec

    from dew.nn.kernels.templates import product
    from dew.quantization import packed_values

    rng = np.random.default_rng(14097)
    codes = jnp.asarray(rng.integers(-2, 3, (depth, 128)), jnp.float32)
    blocks = depth // product.NVFP4.depth
    matrix = formats.NvFp4.of(codes, jnp.ones((blocks, 128), jnp.float8_e4m3fn), jnp.float32(2.0 ** -8))
    values = np.asarray(packed_values(matrix), np.float64)
    rows = rng.integers(-3, 4, (8, depth)).astype(np.float32)
    cotangent = rng.integers(-3, 4, (8, 128)).astype(np.float32)
    mesh = jax.make_mesh((devices,), ("tensor",), axis_types=(AxisType.Explicit,),
                         devices=jax.devices()[:devices])

    @jax.jit
    def run(x, matrix, cotangent):
        out, pull = jax.vjp(lambda x: gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32), x)
        return (matrix.decoded(), jax.reshard(packed_values(matrix), PartitionSpec()),
                jax.reshard(out, PartitionSpec()), jax.reshard(pull(cotangent)[0], PartitionSpec()))

    with jax.set_mesh(mesh):
        deep = PartitionSpec(None, "tensor")
        placed = formats.NvFp4(jax.device_put(matrix.words, deep), jax.device_put(matrix.scales, deep),
                               jax.device_put(matrix.scale, PartitionSpec()))
        decoded, found, out, grad = run(jax.device_put(rows, deep), placed,
                                        jax.device_put(cotangent, PartitionSpec()))
    assert jax.typeof(decoded).sharding.spec[0] == "tensor"
    np.testing.assert_array_equal(np.asarray(decoded, np.float64), np.asarray(matrix.decoded(), np.float64))
    np.testing.assert_array_equal(np.asarray(found, np.float64), values)
    np.testing.assert_array_equal(np.asarray(out, np.float64), rows.astype(np.float64) @ values)
    np.testing.assert_array_equal(np.asarray(grad, np.float64), cotangent.astype(np.float64) @ values.T)


def test_a_staged_order_no_transposition_states_is_refused_its_portable_decode():
    """`formats._unstaging`, transposing each group's words and codes: refused at the depth it decodes,
    not decoded wrong; an exchange the first two groups' strides cannot show (row 14097)."""
    from dew.nn.kernels.templates.gemm import packed

    def exchanged(group, word, code):
        depth = packed.nvfp4_staged_depth(group, word, code)
        moved = (group == 2) & (code == 0) & (word < 2)
        return np.where(moved, depth + 1 - 2 * word, depth)

    with pytest.raises(ValueError):
        formats._unstaging(768, packed.NVFP4_GROUP, bits.E2M1.width, exchanged, "NVFP4")


def _small_integer_projection(seed: int) -> tuple:
    """An NVFP4 matrix whose values are its codes, those values in float64 (`packed_values`), rows and
    their output's cotangent: small integers each, every product and sum of them exact."""
    from dew.quantization import packed_values

    rng = np.random.default_rng(seed)
    codes = jnp.asarray(rng.integers(-2, 3, (512, 128)), jnp.float32)
    matrix = formats.NvFp4.of(codes, jnp.ones((32, 128), jnp.float8_e4m3fn), jnp.float32(2.0 ** -8))
    rows = rng.integers(-3, 4, (8, 512)).astype(np.float32)
    cotangent = rng.integers(-3, 4, (8, 128)).astype(np.float32)
    return matrix, np.asarray(packed_values(matrix), np.float64), rows, cotangent


@pytest.mark.parametrize("split", ["columns", "bank columns", "bank experts"])
@pytest.mark.mesh(devices=2)
def test_an_nvfp4_product_split_on_an_explicit_mesh_is_its_values_product(split):
    """`xla_products.xla_dot` via `sharding.contracted_alike` (row 12225): the input gradient contracts
    columns both operands split, JAX told where it lands; `NvFp4.columned` (row 13743: a ModelOpt fused
    gate and up) split by `NvFp4.leaf_axes`, `factored`'s `groups`; `axes.at_rows` raising split repeats"""
    from jax.sharding import AxisType, PartitionSpec

    from dew.quantization import packed_values

    rng = np.random.default_rng(14033)
    whole, columns = PartitionSpec(), PartitionSpec(None, "tensor")
    if split == "columns":
        matrix = formats.NvFp4.of(jnp.asarray(rng.integers(-2, 3, (512, 128)), jnp.float32),
                                  jnp.ones((32, 128), jnp.float8_e4m3fn), jnp.float32(2.0 ** -8))
        counts, dtype, axis = None, jnp.float32, "tensor"
        specs, cotangent_spec = (PartitionSpec("tensor", None),) * 2 + (whole,), columns
    else:
        depth, counts = (512, (40, 24)) if split == "bank columns" else (256, (1, 1))
        matrix = formats.NvFp4.of(jnp.asarray(rng.integers(-2, 3, (2, depth, 128)), jnp.float32),
                                  jnp.ones((2, depth // 16, 128), jnp.float8_e4m3fn),
                                  jnp.asarray(np.exp2(rng.integers(-10, -6, (2, 128))), jnp.float32))
        dtype, axis = jnp.bfloat16, "tensor" if split == "bank columns" else "expert"
        specs = (columns if axis == "tensor" else PartitionSpec("expert"),) * 3
        cotangent_spec = columns if axis == "tensor" else whole
    values = np.asarray(packed_values(matrix), np.float64)
    count = 8 if counts is None else sum(counts)
    rows = rng.integers(-3, 4, (count, values.shape[-2])).astype(np.float32)
    cotangent = rng.integers(-3, 4, (count, 128)).astype(np.float32)
    sizes = None if counts is None else jnp.asarray(counts, jnp.int32)

    @jax.jit
    def pulled(x, matrix, sizes, cotangent):
        out, pull = jax.vjp(lambda x: gemm.nvfp4_product(x, matrix, sizes, out_dtype=jnp.float32), x)
        return jax.reshard(out, whole), pull(cotangent)[0]

    with jax.set_mesh(jax.make_mesh((2,), (axis,), axis_types=(AxisType.Explicit,))):
        placed = formats.NvFp4(*(jax.device_put(field, spec) for field, spec in
                                 zip((matrix.words, matrix.scales, matrix.scale), specs, strict=True)))
        out, grad = pulled(jax.device_put(jnp.asarray(rows, dtype), whole), placed,
                           None if sizes is None else jax.device_put(sizes, whole),
                           jax.device_put(cotangent, cotangent_spec))
    transposed = np.swapaxes(values, -1, -2)
    np.testing.assert_array_equal(np.asarray(out, np.float64), grouped_truth(rows, values, counts))
    rounded = jnp.asarray(grouped_truth(cotangent, transposed, counts), jnp.float32).astype(dtype)
    np.testing.assert_array_equal(np.asarray(grad, np.float32), np.asarray(rounded, np.float32))


def _read_at_rows(side, sizes, cotangent) -> tuple:
    """A group side read at the cotangent's rows (`axes.at_rows`), its sum against the cotangent beside the
    rows: a value and its gradient's witness."""
    from dew.nn.kernels.templates import axes

    rows = axes.at_rows(side, (axes.GROUPS, "columns"), sizes, cotangent.shape[0])
    return jnp.sum(rows * cotangent), rows


@pytest.mark.mesh(devices=2)
def test_a_replicated_group_side_read_at_rows_its_split_group_sizes_count_is_its_repeat():
    """`axes.at_rows`, jitted outside the mesh's context: the split sizes repeated the side by each
    device's half, which raised."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(14371)
    side = jnp.asarray(rng.integers(-3, 4, (4, 128)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, (4, 128)), jnp.float32)

    def read(side, sizes):
        return _read_at_rows(side, sizes, cotangent)

    sizes = jnp.ones((4,), jnp.int32)
    mesh = jax.make_mesh((2,), ("expert",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    split = jax.device_put(sizes, NamedSharding(mesh, PartitionSpec("expert")))
    whole = jax.device_put(side, NamedSharding(mesh, PartitionSpec()))
    (_, rows), grad = jax.jit(jax.value_and_grad(read, has_aux=True))(whole, split)
    (_, plain_rows), plain_grad = jax.value_and_grad(read, has_aux=True)(side, sizes)
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(plain_rows))
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain_grad))


@pytest.mark.mesh(devices=4)
def test_a_group_side_read_at_its_rows_across_an_explicit_groups_split_is_its_repeat():
    """`axes.at_rows`: a row past the groups reads the last group's value.
    The repeat along a split axis raised."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    rng = np.random.default_rng(14092)
    side = jnp.asarray(rng.integers(-3, 4, (2, 128)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, (10, 128)), jnp.float32)
    sizes = jnp.asarray([3, 5], jnp.int32)

    def read(side):
        return _read_at_rows(side, sizes, cotangent)

    mesh = jax.make_mesh((2, 2), ("expert", "tensor"), axis_types=(AxisType.Explicit,) * 2,
                         devices=jax.devices()[:4])
    split = jax.device_put(side, NamedSharding(mesh, PartitionSpec("expert", "tensor")))
    (_, rows), grad = jax.jit(jax.value_and_grad(read, has_aux=True))(split)
    (_, plain_rows), plain_grad = jax.value_and_grad(read, has_aux=True)(side)
    assert rows.sharding.spec == PartitionSpec(None, "tensor"), rows.sharding
    assert grad.sharding.spec == PartitionSpec("expert", "tensor"), grad.sharding
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(plain_rows))
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain_grad))


@pytest.mark.mesh(devices=2)
def test_an_nvfp4_pullback_over_a_matrix_split_by_its_columns_alone_runs_outside_its_mesh():
    """`gemm.nvfp4_product`'s pullback, the mesh carried only by the matrix's Explicit-axis type:
    its rows' gradient the product written plainly over its values (`packed_values`)."""
    from jax.sharding import AxisType, NamedSharding, PartitionSpec

    matrix, values, rows, cotangent = _small_integer_projection(14263)
    mesh = jax.make_mesh((2,), ("tensor",), axis_types=(AxisType.Explicit,), devices=jax.devices()[:2])
    split = NamedSharding(mesh, PartitionSpec("tensor"))
    placed = formats.NvFp4(jax.device_put(matrix.words, split), jax.device_put(matrix.scales, split),
                           matrix.scale)

    def pulled(x, matrix, cotangent):
        _, pull = jax.vjp(lambda x: gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32), x)
        return pull(cotangent)[0]

    grad = jax.jit(pulled)(rows, placed, cotangent)
    np.testing.assert_array_equal(np.asarray(grad, np.float64), cotangent.astype(np.float64) @ values.T)


@pytest.mark.mesh(devices=2)
def test_an_nvfp4_products_gathered_gradient_in_a_checked_map_is_the_tokens_sum():
    """`gemm.nvfp4_product` under `check_vma`: the invariant tokens' gradient sums each device's routes
    into their tokens and across the devices (row 1464)."""
    rng = np.random.default_rng(14641)
    codes = jnp.asarray(rng.integers(-2, 3, (2, 512, 128)), jnp.float32)
    bank = formats.NvFp4.of(codes, jnp.ones((2, 32, 128), jnp.float8_e4m3fn),
                            jnp.asarray([2.0 ** -8, 2.0 ** -7], jnp.float32))
    decoded = jnp.asarray(bank.decoded(), jnp.float32)
    tokens = jnp.asarray(rng.integers(-3, 4, (4, 512)), jnp.float32)
    tables = jnp.asarray([0, 1, 2, 3, 3, 2, 1, 0], jnp.int32)
    sizes = jnp.asarray([2, 2], jnp.int32)
    weights = jnp.asarray(rng.integers(-2, 3, (8, 128)), jnp.float32)
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:2]), ("data",))
    data, whole = jax.sharding.PartitionSpec("data"), jax.sharding.PartitionSpec()

    def packed(x, table, w):
        return jnp.sum(gemm.nvfp4_product(x, bank, sizes, table, out_dtype=jnp.float32) * w)

    def plain(x, table, w):
        experts = jnp.repeat(jnp.arange(2), sizes, total_repeat_length=table.shape[0])
        rows = x[table].astype(jnp.bfloat16).astype(jnp.float32)
        factor = jnp.float32(bits.NVFP4_OWED) * bank.scale[experts][:, None]
        return jnp.sum(jnp.einsum('rd,rdw->rw', rows, decoded[experts]) * factor * w)

    def gradient(product):
        def each_device(x, table, w):
            return jax.grad(product)(x, table, w)

        return jax.jit(jax.shard_map(each_device, mesh=mesh, in_specs=(whole, data, data), out_specs=whole,
                                     check_vma=True))(tokens, tables, weights)

    np.testing.assert_array_equal(np.asarray(gradient(packed)), np.asarray(gradient(plain)))


def test_an_nvfp4_operand_at_a_given_tensor_scale_is_the_rule_at_that_scale():
    """`NvFp4Block.quantized(x, tensor_scale)`, a delayed-scaling recipe's operand (row 12721).
    4 an exact power of two through every quotient; below `x`'s scale it clips as delayed scaling does."""
    from dew.nn.kernels.projections import delayed_tensor_scale

    x = jnp.asarray(np.random.default_rng(12721).normal(size=(64, 128)), jnp.float32)
    own = formats.NvFp4Block.quantized(x)
    at_own = formats.NvFp4Block.quantized(x, own.scale)
    quartered = formats.NvFp4Block.quantized(x / 4, own.scale)
    at_four = formats.NvFp4Block.quantized(x, 4 * own.scale)
    for got, want in ((at_own, own), (at_four, quartered)):
        np.testing.assert_array_equal(np.asarray(got.codes).view(np.uint8),
                                      np.asarray(want.codes).view(np.uint8))
        np.testing.assert_array_equal(np.asarray(got.scales).view(np.uint8),
                                      np.asarray(want.scales).view(np.uint8))
    assert float(at_four.scale) == 4 * float(own.scale)
    clipped = formats.NvFp4Block.quantized(x, own.scale / 64)
    assert float(np.max(np.asarray(clipped.scales, np.float32))) == 448.0
    assert float(np.max(np.abs(np.asarray(clipped.codes, np.float32)))) == 6.0
    history = jnp.asarray([0.5, float(jnp.max(jnp.abs(x))), 2.0], jnp.float32)
    assert float(delayed_tensor_scale(history)) == float(bits.nvfp4_tensor_scale(jnp.max(history)))
    with pytest.raises(ValueError):  # one scale for the tensor, never one a row
        formats.NvFp4Block.quantized(x, jnp.full((64,), own.scale))


def test_an_nvfp4_projection_at_its_rows_own_tensor_scale_is_the_current_recipes_bitwise():
    """`projections.nvfp4_projection` given its rows' own tensor scale (the delayed recipe's at a history
    of this step alone, row 12721): its value and both gradients bit for bit the current recipe's."""
    from dew.nn.kernels import projections

    rng = np.random.default_rng(12722)
    x = jnp.asarray(rng.normal(size=(128, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(1, 128, 64)) / 8, jnp.bfloat16)
    blocks = jnp.asarray([1], jnp.int32)
    scale = bits.nvfp4_tensor_scale(projections.nvfp4_amax(x))

    def run(given):
        def projected(x, w):
            out = projections.nvfp4_projection(x, w, blocks, out_dtype=jnp.bfloat16, tensor_scale=given)
            return jnp.sum(out.astype(jnp.float32)), out
        (_, out), grads = jax.value_and_grad(projected, argnums=(0, 1), has_aux=True)(x, w)
        return out, *grads

    for got, want in zip(run(scale), run(None), strict=True):
        np.testing.assert_array_equal(np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16))


def test_a_delayed_nvfp4_recipe_takes_its_rows_tensor_scale_and_only_it_does():
    """`LowPrecision.tensor_scaling`, delayed and opt-in (row 12721); a layer's product taking the scale
    it is given is `a_delayed_layers_product_takes_each_call_its_own_tensor_scale`'s."""
    from dew.nn.kernels import projections
    from dew.nn.numerics import DTYPE_PRESETS, NVFP4, LowPrecision, Numerics, projection_role

    with pytest.raises(ValueError):
        LowPrecision(recipe="mxfp8", tensor_scaling="delayed")
    rng = np.random.default_rng(12723)
    x = jnp.asarray(rng.normal(size=(100, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(128, 64)) / 8, jnp.bfloat16)
    scale = jnp.float32(0.25)
    delayed = Numerics(DTYPE_PRESETS["bf16-mixed"],
                       low_precision=LowPrecision(recipe="nvfp4", tensor_scaling="delayed"))
    current = NVFP4
    with generation.run_precision(delayed), projection_role("mlp"):
        with pytest.raises(ValueError):
            projections.recipe_projection(x, w, out_dtype=jnp.bfloat16)
        got = projections.recipe_projection(x, w, out_dtype=jnp.bfloat16, tensor_scale=scale)
    laid = jnp.pad(x, ((0, 28), (0, 0)))
    want = projections.nvfp4_projection(laid, w[None], jnp.asarray([1], jnp.int32), out_dtype=jnp.bfloat16,
                                        tensor_scale=scale)[:100]
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16))
    with generation.run_precision(current), projection_role("mlp"), pytest.raises(ValueError):
        projections.recipe_projection(x, w, out_dtype=jnp.bfloat16, tensor_scale=scale)


def test_a_delayed_layers_product_takes_each_call_its_own_tensor_scale():
    """`recipe_general` and a `Dense`'s `dot_general` under delayed NVFP4 scaling take the rows' tensor
    scale as an operand (row 12721)."""
    from dew.nn.kernels import projections
    from dew.nn.numerics import DTYPE_PRESETS, LowPrecision, Numerics, projection_role

    rng = np.random.default_rng(12725)
    x = jnp.asarray(rng.normal(size=(128, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(128, 64)) / 8, jnp.bfloat16)
    numbers = (((1,), (0,)), ((), ()))
    scales = jnp.asarray([0.25, 2.0 ** -12], jnp.float32)
    blocks = jnp.asarray([1], jnp.int32)

    def summed(product):
        def total(x, w):
            out = product(x, w)
            return jnp.sum(out.astype(jnp.float32)), out
        return total

    def apart(scale):
        projected = summed(lambda x, w: projections.nvfp4_projection(
            x, w[None], blocks, out_dtype=jnp.bfloat16, tensor_scale=scale))
        (_, out), grads = jax.value_and_grad(projected, argnums=(0, 1), has_aux=True)(x, w)
        return out, grads

    def same(got, want):
        np.testing.assert_array_equal(np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16))

    wants = [apart(scale) for scale in scales]
    # The two scales quantize the rows apart: a program reusing the first scale's would differ.
    assert not np.array_equal(np.asarray(wants[0][0]), np.asarray(wants[1][0]))
    delayed = Numerics(DTYPE_PRESETS["bf16-mixed"],
                       low_precision=LowPrecision(recipe="nvfp4", tensor_scaling="delayed"))
    with generation.run_precision(delayed), projection_role("mlp"):
        general = jax.jit(lambda x, w, s: projections.recipe_general(x, w, numbers, jnp.bfloat16,
                                                                     tensor_scale=s))
        layered = jax.jit(lambda x, w, s: projections.dot_general(jax.lax.dot_general)(
            x, w, numbers, preferred_element_type=jnp.bfloat16, tensor_scale=s))
        for scale, (want, _) in zip(scales, wants, strict=True):
            same(general(x, w, scale), want)
            same(layered(x, w, scale), want)

        def stepped(x, w):
            def step(total, scale):
                product = summed(lambda x, w: projections.recipe_general(x, w, numbers, jnp.bfloat16,
                                                                         tensor_scale=scale))
                each, out = jax.checkpoint(product)(x, w)
                return total + each, out
            return jax.lax.scan(step, jnp.float32(0), scales)

        (_, outs), grads = jax.jit(jax.value_and_grad(stepped, argnums=(0, 1), has_aux=True))(x, w)
    for step, (want, _) in enumerate(wants):
        same(outs[step], want)
    for got, first, second in zip(grads, wants[0][1], wants[1][1], strict=True):
        same(got, first + second)


def test_a_delayed_scale_is_its_records_largest_finite_magnitude():
    """`nvfp4_amax` and `delayed_tensor_scale` (row 12721), reducing finite values alone from zero."""
    from dew.nn.kernels import projections

    amax, scale = jax.jit(projections.nvfp4_amax), jax.jit(projections.delayed_tensor_scale)
    rule = jax.jit(bits.nvfp4_tensor_scale)
    for history, want in (((), 1.0), ((np.nan, np.inf, 3.0), rule(jnp.float32(3.0)))):
        assert float(scale(jnp.asarray(history, jnp.float32))) == float(want)
    assert float(amax(jnp.asarray([[np.nan, -5.0], [np.inf, 2.0]], jnp.float32))) == 5.0
    assert float(amax(jnp.zeros((0, 4), jnp.bfloat16))) == 0.0


@pytest.mark.parametrize("history", [0, 1.5, True])
def test_an_amax_history_is_a_whole_number_of_steps(history):
    """`LowPrecision.amax_history` (row 12721) refuses a history of no steps, one not an integer and a
    bool."""
    from dew.nn.numerics import LowPrecision

    with pytest.raises(ValueError):
        LowPrecision(recipe="nvfp4", tensor_scaling="delayed", amax_history=history)


@pytest.mark.parametrize("generation_name", ["sm80", "sm90"])
def test_a_grouped_nvfp4_product_of_no_depth_is_zero(generation_name):
    """`gemm.nvfp4_product`, its launch priced by its format's bytes a value (row 5387: for a bank of no
    values, a byte count divided by its size raised before its route was chosen)."""
    matrix = formats.NvFp4.of(np.zeros((1, 0, 64), np.float32), np.zeros((1, 0, 64), ml_dtypes.float8_e4m3fn),
                              np.ones((1,), np.float32))
    with generation.assumed(generation_name):
        out = gemm.nvfp4_product(jnp.zeros((8, 0), jnp.float32), matrix, jnp.asarray([8], jnp.int32),
                                 out_dtype=jnp.float32, interpret_on_cpu=True)
    np.testing.assert_array_equal(np.asarray(out), np.zeros((8, 64), np.float32))


def test_a_packed_steps_price_counts_its_decodes_integer_pipes():
    """`pricing.step_seconds`, the form's work in its `Decoded` (row 14106): decodes on one pipe add, not
    overlap, each pipe's work summed before the busiest is read (64x64x256: 384 clocks, not 192)."""
    from dew.nn.kernels.templates import cost
    from dew.nn.kernels.templates.gemm import pricing

    # The forms the packed launch itself prices a decode call's step by (`_operand_bytes`,
    # not built by hand beside it), of an 8-token call through it.
    spec, matrix, _ = _columned_case(8, grouped=False)
    launch = grouped_quantized.MosaicPackedGmm()
    with generation.assumed("sm90"), generation.chosen(nvfp4="packed"), tuning.seen() as launched:
        jax.jit(lambda x: gemm.nvfp4_product(x, matrix, None, out_dtype=jnp.float32,
                                             interpret_on_cpu=True)).trace(spec)
    taken = [(observed.config, observed.arguments) for observed in launched.held()
             if isinstance(observed.arguments.op, grouped_quantized.MosaicPackedGmm)]
    assert taken, "the call took no packed launch"
    # The tile the planner took for it and the operand whose stage its consumers decode there.
    (tile, bound), h100 = taken[0], generation.gpu_target("sm90")
    itemsizes, forms = launch._operand_bytes(bound, tile)
    [(slot, form)] = [(slot, each) for slot, each in enumerate(forms) if each is not None]
    assert form.work is not None

    def held(work):
        each = list(forms)
        each[slot] = form._replace(work=work)
        return tuple(each)

    def priced(work):
        return pricing.step_seconds(tile, h100, itemsizes, held(work), issued=jnp.bfloat16)

    rates = cost.rates(h100, device=False)
    assert priced(form.work) == priced(None)
    # A decode of sixty-four times its work outlasts the shared bytes, and the step is priced at it.
    heavy = cost.repeated(form.work, 64)
    decoding = pricing.decode_seconds(tile, held(heavy), rates)
    assert decoding > priced(None) and priced(heavy) == decoding
    square = tiling.Tiles(64, 64, 256, 2, 1, family="wgmma")
    one = pricing.Decoded(2, 1, form.work)
    # The square tile's two operands alike, each decode's seconds the other's; doubled exactly.
    left, right = (pricing.decode_seconds(square, forms, rates) for forms in ((one, None), (None, one)))
    assert left == right and pricing.decode_seconds(square, (one, one), rates) == 2 * left
