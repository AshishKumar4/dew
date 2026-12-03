"""The GEMM template's product of an NVFP4 matrix (`gemm.nvfp4_product`, row 3621): its weights' E2M1 codes
and E4M3 block scales decoded exactly (`NvFp4.decoded`, its codes in the staged order a stage decodes), the
deferred factor applied to the fp32 accumulator before the one rounding."""


import jax
import jax.numpy as jnp
import numpy as np
import pytest
from generation_support import INTERPRETS
from low_precision_support import nvfp4

from dew.algebra import bits
from dew.nn import fake_quant
from dew.nn.kernels import formats, gemm, generation, grouped_launch, grouped_quantized, tuning
from dew.nn.kernels.templates.gemm import mosaic_gpu, quantized, tiling
from dew.nn.kernels.templates.hooks import Hook, Side


def test_an_nvfp4_matrix_holds_its_codes_and_the_staged_order_reads_back():
    """A matrix quantized from fp32 (`formats.NvFp4.quantized`) holds `bits.nvfp4_quantized`'s codes and
    scales: its codes read back in the depths' own order (`NvFp4.codes`) are the quantizer's natural words'
    codes, its scales the quantizer's; and its words are K-major, in the staged order (`formats.staged_rows`,
    within each 128 depths word w holding depths w + 16j), not the natural one's."""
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
    """XLA's route (a CPU's): the rows rounded to bfloat16 times the decoded matrix, summed in fp32, times
    `bits.NVFP4_OWED` and the tensor's scale, then rounded once: bitwise the program written out, and, its
    operands small integers and powers of two, exactly the float64 product of the matrix's values."""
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
    """The template's launch interpreted on each family, the template named for the product: the same exact
    product; and the rows' gradient through the decoded matrix, the weights frozen, on the route its selector
    picks (the cotangent fp32 beside a bfloat16 matrix)."""
    matrix, values = nvfp4(2, 256, 256, scale=0.25)
    rows = jnp.asarray(np.random.default_rng(3).integers(-3, 4, size=(128, 256)), jnp.bfloat16)
    cotangent = jnp.asarray(np.random.default_rng(4).integers(-2, 3, size=(128, 256)), jnp.float32)

    def product(x):
        return gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed(generation_name):
        with generation.chosen(grouped_matmul="mosaic"), generation.routes() as routes:
            got = jax.jit(product)(rows)
        _, pull = jax.vjp(product, rows)
        (gradient,) = pull(cotangent)
    assert {route.kernel for route in routes if route.choice == "grouped_matmul"} == {"mosaic"}
    np.testing.assert_array_equal(np.asarray(got, np.float64), np.asarray(rows, np.float64) @ values)
    # The rows' gradient is exact in fp32 (small integers times powers of two) and rounds once to bfloat16.
    expected = jnp.asarray(np.asarray(cotangent, np.float64) @ values.T, jnp.float32).astype(jnp.bfloat16)
    np.testing.assert_array_equal(np.asarray(gradient, np.float32), np.asarray(expected, np.float32))


@INTERPRETS
@pytest.mark.parametrize("family", ["mma.sync", "wgmma"])
def test_the_mainloop_decodes_an_nvfp4_stage_in_place(family):
    """`mosaic_gpu.gmm` of an NVFP4 matrix's words and scales (`scales`, row 3621's step hook) decodes each
    256-deep stage into bfloat16 in the consumer's own buffer before its products: the rows times the
    decoded values, bitwise `NvFp4.decoded`'s product (small integer rows, every product and sum exact),
    two column tiles and two steps, interpreted on each family; a 128-deep step is refused."""
    matrix, _ = nvfp4(6, 512, 128, scale=0.25)
    rows = jnp.asarray(np.random.default_rng(7).integers(-3, 4, size=(136, 512)), jnp.bfloat16)
    expected = np.asarray(rows, np.float64) @ np.asarray(matrix.decoded(), np.float64)
    tiles = tiling.Tiles(64, 64, 256, 2, 1, family=family)

    def packed(step_tiles):
        return mosaic_gpu.gmm(rows, matrix.words[None], jnp.asarray([136], jnp.int32), tiles=step_tiles,
                              transpose_rhs=True, out_dtype=jnp.float32, multiprocessors=4,
                              interpret=grouped_launch.INTERPRETED, dense=True, scales=matrix.scales[None])

    with generation.assumed("sm90" if family == "wgmma" else "sm80"):
        np.testing.assert_array_equal(np.asarray(packed(tiles), np.float64), expected)
        with pytest.raises(ValueError):
            packed(dataclasses.replace(tiles, block_k=128))


@INTERPRETS
def test_the_mainloop_decodes_an_nvfp4_matrixs_rows_into_its_products_left_operand():
    """`mosaic_gpu.gmm` of an NVFP4 matrix as its rows (`packed_rows`: a decode-sized product swapped, row
    5387) decodes each 256-deep stage of the matrix in registers into the warpgroup MMA's left operand and
    multiplies the call's rows read transposed: the decoded matrix's transpose times the rows', bitwise
    (small integer rows, every product and sum exact), two consumers' row tiles and two steps, interpreted
    on warpgroup MMA; mma.sync, whose register operand's fragment is not the decode's, is refused."""
    matrix, _ = nvfp4(11, 512, 256, scale=0.25)
    rows = jnp.asarray(np.random.default_rng(12).integers(-3, 4, size=(16, 512)), jnp.bfloat16)
    expected = np.asarray(matrix.decoded(), np.float64).T @ np.asarray(rows, np.float64).T

    def swapped(family):
        return mosaic_gpu.gmm(matrix.words, rows[None], jnp.asarray([256], jnp.int32),
                              tiles=tiling.Tiles(128, 16, 256, 2, 1, warpgroups=2, family=family),
                              transpose_rhs=True, out_dtype=jnp.float32, multiprocessors=4,
                              interpret=grouped_launch.INTERPRETED, dense=True, scales=matrix.scales,
                              packed_rows=True)

    with generation.assumed("sm90"):
        np.testing.assert_array_equal(np.asarray(swapped("wgmma"), np.float64), expected)
    with generation.assumed("sm80"), pytest.raises(ValueError):
        swapped("mma.sync")


@pytest.mark.parametrize("family, gathered", [("mma.sync", False), ("wgmma", False), ("wgmma", True)],
                         ids=["mma.sync", "wgmma", "wgmma gathered"])
def test_the_mainloops_nvfp4_stage_decode_lowers_for_cuda(family, gathered):
    """The packed matrix's kernel (`mosaic_gpu.gmm` with `scales`) lowers for CUDA on the CPU on each
    family: its words' and scales' streams, the stage decode in the warpgroup MMA's fragment layout and its
    buffers; and on Hopper with its rows gathered by a table (a mixture of experts' tokens, the producer's
    128-byte-swizzled ring), whose decoded buffer the products read beside the rows under one transform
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
    """The swapped packed kernel (`mosaic_gpu.gmm` with `packed_rows`) lowers for CUDA on the CPU on warpgroup
    MMA: its rows' words and scales streamed at the row tile, each stage decoded in registers in the
    warpgroup MMA's fragment layout and taken as the products' register operand."""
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
    """`gemm.nvfp4_product` with its packed kernel named (`generation.chosen(nvfp4='packed')`: the template's
    mainloop decoding each stage in place, row 3621) gives the decoded product's value and rows' gradient
    bitwise, its route reporting the packed kernel: small integer rows, every product and sum exact in
    fp32."""
    matrix, values = nvfp4(8, 512, 128, scale=0.25)
    rows = jnp.asarray(np.random.default_rng(9).integers(-3, 4, size=(96, 512)), jnp.float32)
    cotangent = jnp.asarray(np.random.default_rng(10).integers(-2, 3, size=(96, 128)), jnp.float32)

    def product(x, kernel):
        with generation.chosen(nvfp4=kernel):
            return gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32, interpret_on_cpu=True)

    with generation.assumed(generation_name):
        with generation.routes() as routes:
            got, pull = jax.vjp(lambda x: product(x, "packed"), rows)
        assert {route.kernel for route in routes if route.choice == "nvfp4"} == {"packed"}, routes
        want, pull_xla = jax.vjp(lambda x: product(x, "xla"), rows)
        np.testing.assert_array_equal(np.asarray(got), np.asarray(want))
        np.testing.assert_array_equal(np.asarray(pull(cotangent)[0]), np.asarray(pull_xla(cotangent)[0]))
    np.testing.assert_array_equal(np.asarray(got, np.float64), np.asarray(rows, np.float64) @ values)


SPANS = ((5, 70), (130, 161))
"""Output columns read apart (row 15047): spans cutting the formats' 64-column tiles, 96 columns in all, no
whole tile of them."""


@pytest.mark.parametrize("columned", [False, True], ids=["a-scale-a-matrix", "a-scale-a-column"])
@pytest.mark.parametrize("kernel", ["packed", "xla"])
def test_an_nvfp4_matrixs_columns_multiply_as_its_products_columns(kernel, columned):
    """An NVFP4 matrix's output columns in spans that cut its tiles (`SPANS`, `NvFp4.columns`), its tensor
    scale one a matrix or one a column, multiplied through `kernel` on an H100 (the packed kernel interpreted,
    its narrower matrix padded to whole tiles and trimmed) are those columns of its whole product, bit for bit
    (small integer rows: every sum exact), each product's route the one asked (row 15047)."""
    matrix, _ = nvfp4(31, 512, 192, scale=0.25)
    if columned:
        matrix = dataclasses.replace(matrix, scale=jnp.exp2(jnp.arange(192) % 7 - 3.0).astype(jnp.float32))
    rows = jnp.asarray(np.random.default_rng(32).integers(-3, 4, size=(40, 512)), jnp.float32)

    def product(matrix):
        with generation.assumed("sm90"), generation.chosen(nvfp4=kernel), generation.routes() as routes:
            got = gemm.nvfp4_product(rows, matrix, out_dtype=jnp.float32, interpret_on_cpu=True)
        assert {route.kernel for route in routes if route.choice == "nvfp4"} == {kernel}, routes
        return np.asarray(got)

    kept = matrix.columns(SPANS)
    assert kept.shape == (512, 96) and kept.columned == columned
    whole = product(matrix)
    sliced = np.concatenate([whole[:, start:end] for start, end in SPANS], -1)
    np.testing.assert_array_equal(product(kept).view(np.uint32), sliced.view(np.uint32))


def test_an_nvfp4_products_packed_kernel_on_a_cpu_uninterpreted_is_its_decoded_product():
    """`gemm.nvfp4_product` with its packed kernel named for an assumed H100 and not interpreted, in a CPU
    process: its launch's branch is CUDA's alone (`gemm._dispatched`), the CPU's the decoded product, exact
    here (small integer rows), where the launch lowered for the CPU raised "Only interpret mode is supported
    on CPU backend" (row 8492: a packed product's per-shard cell)."""
    matrix, values = nvfp4(8, 512, 128, scale=0.25)
    rows = jnp.asarray(np.random.default_rng(11).integers(-3, 4, size=(96, 512)), jnp.float32)
    with generation.assumed("sm90"), generation.chosen(nvfp4="packed"), generation.routes() as routes:
        got = jax.jit(lambda x: gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32))(rows)
    assert {route.kernel for route in routes if route.choice == "nvfp4"} == {"packed"}, routes
    np.testing.assert_array_equal(np.asarray(got, np.float64), np.asarray(rows, np.float64) @ values)


@INTERPRETS
def test_a_decode_sized_nvfp4_product_swapped_is_its_decoded_product():
    """`gemm.nvfp4_product` at a decode step's 13 rows on an H100, its packed kernel named, derives a tile
    the launch holds legal, and at a swapped tile (pinned: the matrix decoded in registers into the
    warpgroup MMA's left operand, the rows padded to the tile's 64 columns and read transposed, row 5387)
    gives the decoded product's value bitwise over four stages: small integer rows, every product and sum
    exact in fp32."""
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
    np.testing.assert_array_equal(np.asarray(got, np.float64), np.asarray(rows, np.float64) @ values)
    np.testing.assert_array_equal(np.asarray(got, np.float64), np.asarray(rows, np.float64) @ values)


def nvfp4_bank(seed: int, groups: int, depth: int, width: int) -> tuple[formats.NvFp4, np.ndarray]:
    """A bank of `groups` NVFP4 matrices (`nvfp4`'s each, its own tensor scale, row 4516) as one
    `formats.NvFp4` (`[groups, depth, width]`), and its values."""
    matrices = [nvfp4(seed + group, depth, width, scale=2.0 ** -group) for group in range(groups)]
    codes = jnp.stack([matrix.codes() for matrix, _ in matrices])
    scales = jnp.stack([matrix.scales.T for matrix, _ in matrices])
    bank = formats.NvFp4.of(codes, scales,
                            jnp.asarray([2.0 ** -group for group in range(groups)], jnp.float32))
    return bank, np.stack([values for _, values in matrices])


@pytest.mark.parametrize("columned", [False, True], ids=["scale a matrix", "scale a column"])
def test_an_nvfp4_bank_of_no_experts_multiplies_no_rows(columned):
    """A bank of no experts (`[0, depth, width]`), its tensor scales `[0]` or one a column `[0, width]`
    (`NvFp4.columned`): its product of no rows is `[0, width]` and pulls back an empty gradient, each row
    taking its group's scale where there is none (`factored`'s `groups`; train 1403's review: the factor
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


def test_packed_rows_supported_reads_bundle_fragment_name():
    """`packed.rows_supported` checks `family.name` prefix in `bits.NVFP4_BFLOAT16.fragments` (row 12038)."""
    from dew.nn.kernels.templates import bundles
    from dew.nn.kernels.templates.gemm import packed

    sm90_bundles = bundles.groups("sm90", jnp.bfloat16, stated=True)[0]
    assert all(packed.rows_supported(family) for family in sm90_bundles)
    assert not packed.rows_supported(bundles.of("sm80", jnp.bfloat16))


def _cancelling():
    """Codes +1 and -1 at input 0 (the cancellation the rescue tests share), unit block scales, and one
    token at input 0."""
    return (jnp.zeros((512, 128), jnp.float32).at[0, 0].set(1.0).at[0, 1].set(-1.0),
            jnp.ones((32, 128), jnp.float8_e4m3fn), jnp.zeros((1, 512), jnp.float32).at[0, 0].set(1.0))


@INTERPRETS
def test_an_nvfp4_products_input_gradient_cancels_past_fp32s_largest():
    """An NVFP4 product's input gradient where each cotangent times the matrix's factor (2**8 owed times a
    tensor scale of 2**110) passes fp32's largest, against codes +1 and -1 that cancel: 0, not inf - inf;
    a cotangent of 3 * 2**126 at a factor of 3 (a tensor scale of 3/256) against a +1 code of block scale
    one, 2**-8 decoded: 9 * 2**118, its product with the factor's significand moved, not overflowed (row
    1464's transpose, `factored`)."""
    codes, scales, _ = _cancelling()
    x = jnp.zeros((4, 512), jnp.float32).at[:, 0].set(1.0)
    matrix = formats.NvFp4.of(codes, scales, jnp.float32(2.0 ** 110))
    _, pull = jax.vjp(lambda rows: gemm.nvfp4_product(rows, matrix, out_dtype=jnp.float32), x)
    (d_x,) = pull(jnp.zeros((4, 128), jnp.float32).at[:2, :2].set(2.0 ** 20))
    np.testing.assert_array_equal(np.asarray(d_x), np.zeros((4, 512), np.float32))

    single = formats.NvFp4.of(jnp.zeros((512, 128), jnp.float32).at[0, 0].set(1.0), scales,
                              jnp.float32(3.0 / 256.0))
    _, pull = jax.vjp(lambda rows: gemm.nvfp4_product(rows, single, out_dtype=jnp.float32), x)
    (d_x,) = pull(jnp.zeros((4, 128), jnp.float32).at[0, 0].set(3.0 * 2.0 ** 126))
    want = np.zeros((4, 512), np.float32)
    want[0, 0] = 9.0 * 2.0 ** 118
    np.testing.assert_array_equal(np.asarray(d_x), want)
