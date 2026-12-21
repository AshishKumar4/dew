"""`gemm.nvfp4_product` (row 3621): E2M1 codes and E4M3 block scales decoded exactly (`NvFp4.decoded`,
in the staged order), the deferred factor applied to the fp32 accumulator before the one rounding. Rows of
small integers keep every product and sum a route makes exact, so a product is held to its values' float64
product (`_held`)."""

import dataclasses
import faulthandler
import functools
import itertools

import jax
import jax.numpy as jnp
import ml_dtypes
import numpy as np
import pytest
from generation_support import COMPILES_ON_CPU, INTERPRETS, lowers
from jax.sharding import AbstractMesh, AxisType, NamedSharding, PartitionSpec
from kernel_compile import lowered_for
from low_precision_support import grouped_truth, nvfp4, routed
from reference_error import as_given, assert_as_exact, dew_path, with_gradients

from dew._rime import facts as cost
from dew.algebra import bits
from dew.checkpoints import Checkpoints
from dew.nn import fake_quant
from dew.nn.kernels import formats, gemm, generation, grouped_quantized, mx_quantize, projections, tuning
from dew.nn.kernels.templates import axes, bundles, refusals
from dew.nn.kernels.templates.gemm import hooks, mosaic_gpu, packed, pricing, quantized, tiling
from dew.nn.kernels.templates.hooks import Hook, Side
from dew.nn.numerics import DTYPE_PRESETS, FP8, NVFP4, LowPrecision, Numerics, projection_role
from dew.nn.precision import twice_scaled
from dew.quantization import QUANTIZATION, packed_values


def _ints(seed: int, *shape: int, low: int = -3, high: int = 4, dtype=jnp.float32) -> jax.Array:
    """Small integers of `shape` in `dtype`, seed `seed`'s: every product and sum of them exact."""
    return jnp.asarray(np.random.default_rng(seed).integers(low, high, size=shape), dtype)


def _held(matrix, values, rows, *, sizes=None, cotangent=None, gpu: str | None = "sm90", choice="nvfp4",
          kernel="packed", **chosen):
    """`gemm.nvfp4_product` of `rows` by `matrix` (its groups `sizes`, else one matrix) on `choice`'s `kernel`
    for `gpu` (None: the process's own), held to its `values`' float64 product; given a `cotangent`, the rows'
    gradient to that product's transpose rounded once to bfloat16, the rows' dtype within the product."""
    grouped = None if sizes is None else jnp.asarray(sizes, jnp.int32)
    # Interpreted as the GPU assumed, where one is; a CPU's own route where none is.
    out, gradient = routed(lambda x: gemm.nvfp4_product(x, matrix, grouped, out_dtype=jnp.float32,
                                                        interpret_on_cpu=gpu is not None),
                           rows, cotangent=cotangent, gpu=gpu, choice=choice, kernel=kernel, **chosen)
    counts = None if sizes is None else np.asarray(sizes)
    np.testing.assert_array_equal(np.asarray(out, np.float64), grouped_truth(rows, values, counts))
    if cotangent is not None:
        transposed = grouped_truth(cotangent, np.swapaxes(values, -1, -2), counts)
        want = jnp.asarray(transposed, jnp.float32).astype(jnp.bfloat16)
        np.testing.assert_array_equal(np.asarray(gradient, np.float32), np.asarray(want, np.float32))


def nvfp4_bank(seed: int, groups: int, depth: int, width: int) -> tuple[formats.NvFp4, np.ndarray]:
    """A bank of `groups` NVFP4 matrices (`nvfp4`'s each, its own tensor scale, row 4516) as one
    `formats.NvFp4` (`[groups, depth, width]`), and its values."""
    matrices = [nvfp4(seed + group, depth, width, scale=2.0 ** -group) for group in range(groups)]
    codes = jnp.stack([matrix.codes() for matrix, _ in matrices])
    scales = jnp.stack([matrix.block_scales.T for matrix, _ in matrices])
    bank = formats.NvFp4.of(codes, scales,
                            jnp.asarray([2.0 ** -group for group in range(groups)], jnp.float32))
    return bank, np.stack([values for _, values in matrices])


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


ROUTES = [(None, "nvfp4", "xla", jnp.bfloat16), ("sm80", "grouped_matmul", "mosaic", jnp.bfloat16),
          ("sm90", "grouped_matmul", "mosaic", jnp.bfloat16), ("sm80", "nvfp4", "packed", jnp.float32),
          ("sm90", "nvfp4", "packed", jnp.float32)]
"""A matrix's routes: XLA's decoded product (a CPU's), the decoded matrix through the template on an A100
and an H100, and the packed kernel there."""


@pytest.mark.parametrize(("gpu", "choice", "kernel", "dtype"), ROUTES,
                         ids=[f"{gpu or 'cpu'}-{kernel}" for gpu, _, kernel, _ in ROUTES])
def test_an_nvfp4_product_and_its_rows_gradient_are_its_values_on_each_route(gpu, choice, kernel, dtype):
    """`gemm.nvfp4_product` and the rows' gradient (an fp32 cotangent beside the matrix's codes), each
    one compiled program on its route; the packed kernel decodes each stage in place (row 3621).
    Uninterpreted on a CPU, the packed launch's branch CUDA's alone (`gemm._dispatched`), the product is
    XLA's: the launch had raised "Only interpret mode is supported on CPU backend" (row 8492)."""
    matrix, values = nvfp4(8, 512, 128, scale=0.25)
    rows, cotangent = _ints(9, 96, 512, dtype=dtype), _ints(10, 96, 128, low=-2, high=3)
    decoded = {"nvfp4": "xla"} if choice == "grouped_matmul" else {}
    _held(matrix, values, rows, cotangent=cotangent, gpu=gpu, choice=choice, kernel=kernel, **decoded)
    if kernel == "packed":
        out, _ = routed(lambda x: gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32), rows, gpu=gpu,
                        choice="nvfp4", kernel="packed")
        np.testing.assert_array_equal(np.asarray(out, np.float64), grouped_truth(rows, values))


BANK_CELLS = [("sm80", "packed", (40, 0, 72, 24)), ("sm80", "xla", (0, 0, 0, 0)),
              ("sm90", "packed", (0, 0, 0, 0)), ("sm90", "xla", (40, 0, 72, 24))]
"""Each GPU on each route, at ragged or empty groups by turns: every pair of a GPU, a route and the groups
meets in some cell (a covering of their pairs), 4 cells where their product took 8."""


@pytest.mark.parametrize(("generation_name", "kernel", "sizes"), BANK_CELLS,
                         ids=[f"{g}-{k}-{'empty' if not any(z) else 'ragged'}" for g, k, z in BANK_CELLS])
def test_an_nvfp4_banks_grouped_product_is_its_values_product(generation_name, kernel, sizes):
    """`gemm.nvfp4_product` (row 4516: each expert its own tensor scale), one group empty, rows past the
    groups; the packed walk, once suspected of hanging there, walks."""
    faulthandler.dump_traceback_later(240, exit=True)
    bank, values = nvfp4_bank(11, 4, 512, 128)
    _held(bank, values, _ints(12, 140 if sum(sizes) else 0, 512), sizes=sizes, gpu=generation_name,
          kernel=kernel)
    faulthandler.cancel_dump_traceback_later()


@pytest.mark.parametrize("kernel", ["packed", "xla"])
@pytest.mark.parametrize("grouped", [False, True])
def test_an_nvfp4_matrix_of_no_whole_stages_multiplies_as_its_values(kernel, grouped):
    """`NvFp4.of` holds a depth of no whole stages (here a stage and a block, 272; gpt-oss's 2880) to the
    next in zero codes under zero scales, its own its `depth` (`shape`, `codes`): its product and the rows'
    gradient, packed (its rows held to its words' depth) or decoded, a matrix's or a bank's, are its
    values'. Such a matrix was refused (`formats.unstaged`), a load decoding it dense."""
    matrix, values = nvfp4_bank(13, 2, 272, 128) if grouped else nvfp4(13, 272, 128, scale=0.5)
    assert matrix.shape[-2:] == (272, 128) and matrix.codes().shape[-2:] == (272, 128), matrix.shape
    sizes = (40, 56) if grouped else None
    rows, cotangent = _ints(14, 96, 272), _ints(15, 96, 128, low=-2, high=3)
    _held(matrix, values, rows, sizes=sizes, cotangent=cotangent, gpu="sm90", kernel=kernel)


def test_an_nvfp4_products_input_gradient_keeps_its_cotangents_precision():
    """`gemm.nvfp4_product`: a cotangent narrowed to bfloat16 first rounds -511/512 to -1, summing to 0."""
    matrix = formats.NvFp4.quantized(jnp.ones((256, 128), jnp.float32))
    cotangent = jnp.zeros((8, 128), jnp.float32).at[:, 0].set(1.0).at[:, 1].set(-511 / 512)
    _held(matrix, np.ones((256, 128)), jnp.zeros((8, 256), jnp.float32), cotangent=cotangent)


SPANS = ((5, 70), (130, 161))
"""Output columns read apart (row 15047): spans cutting the formats' 64-column tiles, 96 columns in all, no
whole tile of them."""


@pytest.mark.parametrize("columned", [False, True], ids=["a-scale-a-matrix", "a-scale-a-column"])
@pytest.mark.parametrize("kernel", ["packed", "xla"])
def test_an_nvfp4_matrixs_columns_multiply_as_its_products_columns(kernel, columned):
    """`NvFp4.columns` over `SPANS` cutting tiles: those columns' values, and their product theirs, the
    narrower matrix padded to whole tiles and trimmed by the packed kernel (row 15047)."""
    matrix, _ = nvfp4(31, 512, 192, scale=0.25)
    if columned:
        matrix = dataclasses.replace(matrix, scale=jnp.exp2(jnp.arange(192) % 7 - 3.0).astype(jnp.float32))
    kept = matrix.columns(SPANS)
    assert kept.shape == (512, 96) and kept.columned == columned
    whole = np.asarray(packed_values(matrix), np.float64)
    values = np.concatenate([whole[:, start:end] for start, end in SPANS], -1)
    np.testing.assert_array_equal(np.asarray(packed_values(kept), np.float64), values)
    _held(kept, values, _ints(32, 40, 512), kernel=kernel)


@INTERPRETS
def test_an_nvfp4_block_products_tensor_scales_are_its_launchs_epilogue():
    """An NVFP4 block product on a B200 (`gemm.nvfp4_block_product`, interpreted over two groups' rows):
    both tensor scales applied and its output rounded to bf16 in the launch's epilogue
    (`gemm.nvfp4_block_finished`), the launch storing bf16 and no fp32 sums for XLA to scale and read back;
    bitwise its decoded operands' product scaled in XLA. Each sixteen values' block holds six times a
    power of two, its other values E2M1's, so every sum is exact and only the scales and the rounding are
    its own."""
    rng = np.random.default_rng(16572)

    def operand(rows):
        values = rng.choice([-6.0, -3.0, -1.5, 0.0, 1.5, 3.0, 6.0], (rows, 256))
        values[:, ::16] = 6.0
        return values * np.exp2(rng.integers(-1, 2, (rows, 16)).repeat(16, axis=1))

    lhs = formats.NvFp4Block.quantized(jnp.asarray(operand(256), jnp.float32), jnp.float32(0.75))
    matrices = formats.NvFp4Block.quantized(jnp.asarray(operand(512).reshape(2, 256, 256), jnp.float32),
                                            jnp.float32(1.25))
    blocks = jnp.asarray([1, 1], jnp.int32)

    def product(kernel):
        with generation.assumed("sm100"), generation.chosen(nvfp4_block=kernel), tuning.seen() as seen:
            out = jax.jit(lambda lhs, matrices: gemm.nvfp4_block_product(
                lhs, matrices, blocks, out_dtype=jnp.bfloat16, interpret_on_cpu=True))(lhs, matrices)
        return np.asarray(out), [each.arguments.arguments["out_dtype"] for each in seen
                                 if isinstance(each.op, grouped_quantized.MosaicMxGmm)]

    (native, stored), (decoded, _) = product("mosaic"), product("xla")
    assert stored and set(stored) == {"bfloat16"}, stored
    np.testing.assert_array_equal(native.view(np.uint16), decoded.view(np.uint16))
    # The product as it was written apart: the decoded operands' sums, then both tensor scales in XLA.
    summed = jax.lax.ragged_dot(lhs.decoded(jnp.bfloat16), jnp.swapaxes(matrices.decoded(jnp.bfloat16), 1, 2),
                                jnp.asarray([128, 128], jnp.int32), preferred_element_type=jnp.float32)
    apart = np.asarray(twice_scaled(summed, lhs.scale, matrices.scale).astype(jnp.bfloat16))
    np.testing.assert_array_equal(native.view(np.uint16), apart.view(np.uint16))

    def bound(x, bank, floor=None):
        finish = None if floor is None else Hook(jnp.maximum, (Side(floor, ("rows", "columns")),))
        plan = gemm.scaled_plan(x, bank, blocks, interpret=False, dtypes=(jnp.float32,), epilogue=finish)
        return plan()[0]

    value = twice_scaled(summed, lhs.scale, matrices.scale)
    with generation.chosen(nvfp4_block="xla", mxfp8="xla"):
        np.testing.assert_array_equal(jax.jit(bound)(lhs, matrices), value)
        # A pointwise floor exercises every side entry without fusing an add into the last scale.
        np.testing.assert_array_equal(jax.jit(bound)(lhs, matrices, -value), jnp.abs(value))

    def gradient(kernel):
        x = lhs.decoded(jnp.bfloat16)
        dy = matrices.decoded(jnp.bfloat16)[0]
        w = matrices.decoded(jnp.bfloat16)
        with generation.assumed("sm100"), generation.chosen(nvfp4_block=kernel):
            def project(w):
                return projections.nvfp4_projection(x, w, blocks, out_dtype=x.dtype, tensor_scale=lhs.scale,
                                                    interpret_on_cpu=True)
            return jax.vjp(project, w)[1](dy)[0]

    np.testing.assert_array_equal(np.asarray(gradient("mosaic")), np.asarray(gradient("xla")))

    # Distinct tensor scales meet inside a tile. Both sides of the boundary
    # must round exactly as two independent projections do.
    x = lhs.decoded(jnp.bfloat16)
    left, right = jnp.split(matrices.decoded(jnp.bfloat16), (96,), axis=-1)
    right = right * jnp.bfloat16(8)

    def project(x, w, spans=None):
        return projections.nvfp4_projection(x, w, blocks, out_dtype=x.dtype, spans=spans,
                                            interpret_on_cpu=True)

    def apart(x, w):
        return jnp.concatenate([project(x, part) for part in jnp.split(w, (96,), axis=-1)], axis=-1)

    # The two cotangents have different tensor scales, in the opposite order
    # to their weight scales. They share one contraction over the tokens.
    dy = x.at[:, :96].multiply(jnp.bfloat16(32))
    inputs = (x, jnp.concatenate([left, right], axis=-1), dy)
    with generation.assumed("sm100"), generation.chosen(nvfp4_block="xla"):
        reference = jax.jit(with_gradients(apart))(*inputs)
    with generation.assumed("sm100"), generation.chosen(nvfp4_block="mosaic"):
        joined = jax.jit(with_gradients(functools.partial(project, spans=(96, 160))))(*inputs)
    for got, wanted in zip(joined, reference, strict=True):
        np.testing.assert_array_equal(np.asarray(got), np.asarray(wanted))


@INTERPRETS
def test_a_decode_sized_nvfp4_product_swapped_is_its_decoded_product():
    """`gemm.nvfp4_product`, swapped tile: the matrix decoded in registers into the warpgroup MMA's left
    operand, rows padded to 64 columns, read transposed (row 5387); the tile the call derives legal."""
    matrix, values = nvfp4(13, 1024, 256, scale=0.25)
    rows = _ints(14, 13, 1024)
    swapped = tiling.Tiles(128, 64, 256, 3, 1, warpgroups=2, family="wgmma.fed", swapped=True)
    launch = grouped_quantized.MosaicPackedGmm()
    with generation.assumed("sm90"), generation.chosen(nvfp4="packed"), tuning.seen() as launches:
        jax.eval_shape(lambda x: gemm.nvfp4_product(x, matrix, out_dtype=jnp.float32), rows)
        assert all(launch.legal(observed.arguments, observed.config, generation.gpu_target())
                   for observed in launches if isinstance(observed.op, grouped_quantized.MosaicPackedGmm))
    with tuning.pinned({grouped_quantized.MosaicPackedGmm: swapped}):
        _held(matrix, values, rows)


@pytest.mark.parametrize("grouped", [False, True], ids=["matrix", "bank"])
@pytest.mark.parametrize("kernel", ["packed", "xla"])
def test_nvfp4_members_side_by_side_are_their_products_apart(kernel, grouped):
    """`NvFp4.columned`: gate and up projections with their own tensor scales fused into one matrix
    (row 13743: a ModelOpt source's fused experts); a scale of neither form is refused."""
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
    inner = {} if kernel == "packed" else {"grouped_matmul": "xla"}
    _held(fused, values, _ints(13743, 96, 512), sizes=(40, 0, 56) if grouped else None, kernel=kernel,
          **inner)
    with pytest.raises(ValueError):
        dataclasses.replace(fused, scale=jnp.ones((7,), jnp.float32)).checked()


def a_gathered_packed_nvfp4_bank_is_its_values_product():
    """`gemm.gemm`'s `gather` (a mixture of experts' tokens read where they lie) on Hopper's packed NVFP4
    route, the mainloop decoding each stage in place (row 14111: the launch failed Mosaic's layout
    inference on a GH200). Run by tests/test_gpu_gemm.py's cells."""
    bank, values = nvfp4_bank(14, 4, 512, 128)
    rng = np.random.default_rng(15)
    tokens = jnp.asarray(rng.integers(-3, 4, size=(60, 512)), jnp.bfloat16)
    table = jnp.asarray(rng.integers(0, 60, 136), jnp.int32)
    sizes = np.asarray([40, 0, 72, 24])
    with generation.chosen(nvfp4="packed"):
        got = jax.jit(lambda x: gemm.gemm(x, bank, jnp.asarray(sizes, jnp.int32), out_dtype=jnp.float32,
                                          gather=table))(tokens)
    truth = grouped_truth(np.asarray(tokens)[np.asarray(table)], values, sizes)
    np.testing.assert_array_equal(np.asarray(got), truth.astype(np.float32))


@pytest.mark.parametrize("kernel", ["packed", "xla"])
def test_gemm_takes_an_nvfp4_bank_as_its_matrix(kernel):
    """`gemm.gemm` (row 4516: moe's projection seam, no branch of its own): bias epilogue on the fp32
    sums before the one rounding; under `kernel` the packed kernel's producer gathers the rows; a prologue
    it cannot take refused."""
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


def test_a_packed_products_formed_rows_take_their_prologues_derivative_at_the_compute_dtype():
    """`gemm.gemm` of a packed matrix over a formed prologue's rows (`applied`, row 16680), its fp32 rows
    computed in bfloat16: the rows' and the side's gradients are the prologue's at the rows rounded to the
    compute dtype, as a product of the rows its prologue forms there (`gemm_xla.xla_mainloop`'s), bit for
    bit."""
    matrix, _ = nvfp4(16680, 256, 128, scale=0.5)
    rng = np.random.default_rng(16680)
    x, side = (jnp.asarray(rng.standard_normal((64, 256)), jnp.float32) for _ in range(2))

    def prologue(rows, side):
        return jax.nn.silu(rows) * side

    def formed(x, side):
        return prologue(x.astype(jnp.bfloat16), side).astype(jnp.bfloat16)

    def packed(x, side):
        out = gemm.gemm(x, matrix, compute=jnp.bfloat16, out_dtype=jnp.float32,
                        prologue=Hook(prologue, (Side(side, ("rows", "depth")),)),
                        applied=jax.lax.stop_gradient(formed(x, side)))
        return jnp.sum(out * out)

    def reference(x, side):
        out = gemm.nvfp4_product(formed(x, side), matrix, out_dtype=jnp.float32)
        return jnp.sum(out * out)

    got, want = (jax.grad(fn, argnums=(0, 1))(x, side) for fn in (packed, reference))
    for mine, theirs in zip(got, want, strict=True):
        np.testing.assert_array_equal(np.asarray(mine), np.asarray(theirs))


@INTERPRETS
def _grouped_wide(rows, stacks, sizes):
    """`rows` by each group's matrix of `stacks` over its rows (`sizes` counting them), as JAX differentiates
    them: a grouped product's float64 truth."""
    return jnp.concatenate([rows[first:last] @ stacks[group] for group, (first, last) in enumerate(
        itertools.pairwise(np.cumsum([0, *np.asarray(sizes)])))])


def test_a_gated_experts_combine_over_an_nvfp4_down_bank_sums_its_routes_after_their_initial():
    """Row 16680: a grouped gated expert MLP over an NVFP4 down bank whose rows a combine weighs and sums into
    their tokens after an initial addend (`Combined`: a mixture's routes onto its shared experts' output).
    Fused, its down projection takes no combine in its packed call: its rows are summed after it as an
    unfused down projection's are (`moe._combined_with`), on the routed sums' launch where its selector takes
    it (`routed.ROUTED`, its launch named here), never as the portable gather of the routed rows; apart, the
    same. Each arm's output and its gradients of the rows, gate, up and initial hold check 1 beside the
    other, from float64 truth over the bank's values: the initial its sum's first term in both."""
    from dew.nn import moe
    from dew.nn.kernels.combined import Combined

    tokens, top_k = 34, 4
    bank, values = nvfp4_bank(16680, 4, 256, 128)
    sizes = jnp.asarray([40, 24, 48, 24], jnp.int32)
    rng = np.random.default_rng(16680)
    order = jnp.asarray(rng.permutation(tokens * top_k), jnp.int32)
    table = jnp.argsort(order).astype(jnp.int32).reshape(tokens, top_k)
    weights = jnp.asarray(rng.uniform(0.1, 1.0, (tokens, top_k)), jnp.float32)
    combined = functools.partial(Combined, order, table, weights, weights.ravel()[order])

    def draw(seed):
        rng = np.random.default_rng([16681, seed])
        return (jnp.asarray(rng.normal(size=(tokens * top_k, 128)), jnp.bfloat16),
                *(jnp.asarray(rng.normal(size=(4, 128, 256)) / 8, jnp.bfloat16) for _ in range(2)),
                *(jnp.asarray(rng.normal(size=(tokens, 128)), jnp.bfloat16) for _ in range(2)))

    def gated(x, gate, up, initial):
        return moe.gated_experts(x, gate, up, bank, sizes, jnp.bfloat16, "auto", None, "swiglu", None,
                                 scatter=combined(initial))

    def arm(kernel):
        def run(*operands):
            grouped = "mosaic" if kernel == "fused" else "xla"
            with (generation.chosen(gated_mlp=kernel, grouped_matmul=grouped, routed_sum="pallas"),
                  generation.routes() as routes):
                out = with_gradients(gated)(*operands)
            choices = (generation.Choice.GATED_MLP, generation.Choice.ROUTED_SUM)
            taken = {(route.choice, route.kernel) for route in routes if route.choice in choices}
            assert taken == set(zip(choices, (kernel, "pallas"), strict=True)), taken
            return out
        return run

    def truth(x, gate, up, initial):
        x, gate, up = (operand.astype(jnp.float64) for operand in (x, gate, up))
        hidden = moe.gated_product("swiglu")(*moe.swiglu_clamped(
            _grouped_wide(x, gate, sizes), _grouped_wide(x, up, sizes), None))
        rows = _grouped_wide(hidden, jnp.asarray(values, jnp.float64), sizes)
        routes = jnp.einsum("tk,tkw->tw", weights.astype(jnp.float64), rows[table])
        return initial.astype(jnp.float64) + routes

    with generation.assumed("sm90", interpreted=True):
        for first, second in (("fused", "apart"), ("apart", "fused")):
            assert_as_exact(as_given(arm(first)), dew_path(arm(second)), draw,
                            f"gated experts' combine over an NVFP4 down bank, {first}", seeds=8,
                            truth_fn=with_gradients(truth))


def test_a_gated_experts_step_over_an_nvfp4_down_bank_runs_fused_under_a_recipe_its_bank_never_takes():
    """Row 16680: a grouped gated expert MLP over a frozen NVFP4 down bank under a run's blockwise FP8 recipe
    for its experts (128-wide blocks), its gate and up 192 deep, so whole blocks of none: the pair runs plain
    and the down bank its own NVFP4 product, which no recipe takes (`moe._recipe_takes_experts`, as
    `expert_projection` multiplies a packed bank), so the fused route takes the step, its down projection the
    packed product of the pair's formed rows. Its 256 x 128 bank holds whole blocks, which the recipe's
    shape test alone had read as the recipe's, refusing the fused route."""
    from dew.nn import moe

    groups, depth, hidden, width, rows = 4, 192, 256, 128, 512
    bank, _ = nvfp4_bank(16680, groups, hidden, width)
    sizes = jnp.full((groups,), rows // groups, jnp.int32)

    def gated(x, gate, up):
        return moe.gated_experts(x, gate, up, bank, sizes, jnp.bfloat16, "auto", None, "swiglu", None)

    stack = jax.ShapeDtypeStruct((groups, depth, hidden), jnp.bfloat16)
    recipe = Numerics(DTYPE_PRESETS["bf16-mixed"],
                      low_precision=LowPrecision(recipe="blockwise_fp8", roles=("experts",)))
    with (generation.assumed("sm100"), generation.run_precision(recipe), generation.routes() as routes,
          generation.chosen(gated_mlp="fused", grouped_matmul="mosaic")):
        jax.eval_shape(gated, jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16), stack, stack)
    taken = {route.kernel for route in routes if route.choice == generation.Choice.GATED_MLP}
    assert taken == {"fused"}, routes


def test_a_gated_experts_step_over_an_nvfp4_down_bank_runs_fused_as_exact_as_apart():
    """Row 16680: a grouped gated expert MLP of bf16 gate and up stacks over an NVFP4 down bank runs fused on
    an H100's routes (interpreted here): the pair one launch, its epilogue forming the gated product, and
    the down projection the packed product of those formed rows (`gemm.gemm`'s formed rows), the rows' and
    the pair's gradients the gated product's pullback, the bank frozen. Its output and its gradients of the
    rows, gate and up hold check 1 beside the projections apart (the gated product in XLA, the packed
    product of it), from float64 truth over the bank's values."""
    from dew.nn import moe

    bank, values = nvfp4_bank(16680, 4, 256, 128)
    sizes = jnp.asarray([40, 24, 48, 24], jnp.int32)

    def draw(seed):
        rng = np.random.default_rng([16680, seed])
        return (jnp.asarray(rng.normal(size=(136, 128)), jnp.bfloat16),
                *(jnp.asarray(rng.normal(size=(4, 128, 256)) / 8, jnp.bfloat16) for _ in range(2)),
                jnp.asarray(rng.normal(size=(136, 128)), jnp.bfloat16))

    def gated(x, gate, up):
        return moe.gated_experts(x, gate, up, bank, sizes, jnp.bfloat16, "auto", None, "swiglu", None)

    def fused(*operands):
        with (generation.chosen(gated_mlp="fused", grouped_matmul="mosaic"),
              generation.routes() as routes):
            out = with_gradients(gated)(*operands)
        assert {route.kernel for route in routes if route.choice == generation.Choice.GATED_MLP} == {"fused"}
        assert any(route.choice == generation.Choice.NVFP4 for route in routes), routes
        return out

    def apart(*operands):
        with generation.chosen(gated_mlp="apart", grouped_matmul="xla"):
            return with_gradients(gated)(*operands)

    def truth(x, gate, up):
        x, gate, up = (operand.astype(jnp.float64) for operand in (x, gate, up))
        hidden = moe.gated_product("swiglu")(*moe.swiglu_clamped(
            _grouped_wide(x, gate, sizes), _grouped_wide(x, up, sizes), None))
        return _grouped_wide(hidden, jnp.asarray(values, jnp.float64), sizes)

    with generation.assumed("sm90", interpreted=True):
        assert_as_exact(as_given(fused), dew_path(apart), draw, "gated experts over an NVFP4 down bank",
                        seeds=8, truth_fn=with_gradients(truth))


@pytest.mark.parametrize(("kernel", "gathered", "held"), [
    ("packed", False, 4), ("packed", True, 4), ("xla", True, 4), ("packed", False, 1), ("xla", False, 1),
    ("packed", False, 3), ("xla", False, 3)])
def test_a_stack_of_nvfp4_banks_is_read_at_its_layer_as_that_layers_bank(kernel, gathered, held):
    """`gemm.nvfp4_product` on a scanned packed load's stack (row 4861): `mosaic_gpu.gmm`'s `first` reading
    the layer's experts in place, else decoded; `gathered`: a scanned MoE layer's gather (row 5391). Of a
    layer `held` matrices its two groups read, 96 of its 128 rows routed (row 17892), its unrouted rows none
    of it: one they share, that layer's matrix's call (the packed launch read the next layer's for its second
    group, XLA's product was handed two groups of its one); three, its first two's call (each layer's three
    strode in place, XLA's product handed all three for two groups)."""
    banks = [nvfp4_bank(20 + 4 * layer, held, 256, 128)[0] for layer in range(3)]
    stack = jax.tree.map(lambda *fields: jnp.stack(fields), *banks)
    sizes = jnp.asarray([40, 0, 56, 24] if held == 4 else [40, 56], jnp.int32)
    rows, cotangent = _ints(21, 128, 256), _ints(22, 128, 128)
    table = jnp.asarray(np.random.default_rng(23).integers(0, 100, 128), jnp.int32) if gathered else None

    def pulled(rows, matrix, layer=None):
        out, pull = jax.vjp(lambda x: gemm.nvfp4_product(x, matrix, sizes, table, layer=layer,
                                                         out_dtype=jnp.float32, interpret_on_cpu=True), rows)
        return out, pull(cotangent)[0]

    with generation.assumed("sm90"), generation.chosen(nvfp4=kernel), generation.routes() as routes:
        # One program for the stack at a traced layer and one for a bank, each run at every layer: three eager
        # traces of the interpreted kernel a layer ran past a group's target (row 12471's file).
        stacked = jax.jit(lambda layer: pulled(rows, stack, layer))
        alone = jax.jit(lambda bank: pulled(rows, bank))
        for layer, bank in enumerate(banks):
            read = bank if held != 3 else jax.tree.map(lambda leaf: leaf[:2], bank)
            got, want = stacked(jnp.asarray(layer)), alone(read)
            for got_leaf, want_leaf in zip(got, want, strict=True):
                assert np.asarray(got_leaf).tobytes() == np.asarray(want_leaf).tobytes(), layer
            if held != 4:
                assert np.any(np.asarray(got[0])[:96]) and not np.any(np.asarray(got[0])[96:]), layer
    assert {route.kernel for route in routes if route.choice == "nvfp4"} == {kernel}, routes


@pytest.mark.parametrize("columned", [False, True], ids=["scale a matrix", "scale a column"])
def test_an_nvfp4_bank_of_no_experts_multiplies_no_rows(columned):
    """`factored`'s `groups`, each row taking its group's scale where there is none (the factor
    reshaped to `[0, -1]` raised)."""
    scale = jnp.zeros((0, 128) if columned else (0,), jnp.float32)
    bank = formats.NvFp4(jnp.zeros((0, 128, 64), jnp.uint32), jnp.zeros((0, 128, 32), jnp.float8_e4m3fn),
                         scale)
    assert bank.checked().columned == columned
    with generation.chosen(nvfp4="xla"):
        out, pull = jax.vjp(lambda rows: gemm.nvfp4_product(rows, bank, jnp.zeros((0,), jnp.int32),
                                                            out_dtype=jnp.float32), jnp.zeros((0, 512)))
        (grad,) = pull(jnp.zeros((0, 128), jnp.float32))
    assert out.shape == (0, 128) and grad.shape == (0, 512)


def test_a_columned_nvfp4_linear_binds_as_a_dense_kernel():
    """`quantized_loads.with_banks` binds `NvFp4.columned` (row 13743) by its matrix's rank, not its
    scale's; a packed matrix of another rank is refused by name."""
    from dew.interop.quantized_loads import with_banks
    from dew.interop.streaming import WeightLayout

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


def _packed_launches(matrix, spec, sizes, pins=None, *, interpret: bool = True) -> list:
    """The packed NVFP4 launches (their configs and bound calls) a trace of `matrix`'s product over `spec` on
    an H100 took (`tuning.seen`), pinned as `pins` pin them."""
    with (generation.assumed("sm90"), generation.chosen(nvfp4="packed"), tuning.pinned(pins or {}),
          tuning.seen() as launched):
        jax.eval_shape(lambda x: gemm.nvfp4_product(x, matrix, sizes, out_dtype=jnp.float32,
                                                    interpret_on_cpu=interpret), spec)
    return [(observed.config, observed.arguments) for observed in launched
            if isinstance(observed.arguments.op, grouped_quantized.MosaicPackedGmm)]


def _finished(launches) -> list:
    """Whether each packed launch took the call's finish in its epilogue (`gemm._packed_finish`)."""
    return [ba.arguments["hooks"].epilogue is not None for _, ba in launches]


def a_packed_nvfp4_prefills_finish_is_its_products_finished_apart():
    """`gemm._packed_finish`, the scale and the owed 2^8 in the epilogue: the decoded product times each
    column's scale, rounded once. On a GPU, run by tests/test_gpu_gemm.py's cells."""
    rng = np.random.default_rng(13743)
    codes = rng.integers(-2, 3, (2, 256, 128)).astype(np.float32) / 2
    scales = np.tile(np.asarray([1.0, 0.25, 8.0], np.float32), 43)[:128]
    scale = np.stack([scales, np.roll(scales, 1)])
    bank = formats.NvFp4.of(jnp.asarray(codes), jnp.ones((2, 16, 128), jnp.float8_e4m3fn), jnp.asarray(scale))
    rows = rng.integers(-1, 2, (256, 256)).astype(np.float32)
    sizes = jnp.asarray([128, 128], jnp.int32)
    with generation.chosen(nvfp4="packed"), tuning.seen() as launched:
        out = np.asarray(jax.jit(lambda x: gemm.nvfp4_product(x, bank, sizes, out_dtype=jnp.float32))(
            jnp.asarray(rows, jnp.bfloat16)))
    finished = [observed.keyed.arguments["hooks"].epilogue for observed in launched
                if isinstance(observed.op, grouped_quantized.MosaicPackedGmm)]
    # The packed call's launch took the finish in its epilogue (else the finish was XLA's).
    assert finished and all(epilogue is not None for epilogue in finished), finished
    truth = np.concatenate([rows[group * 128:(group + 1) * 128].astype(np.float64) @ codes[group]
                            * scale[group].astype(np.float64) for group in range(2)]).astype(np.float32)
    np.testing.assert_array_equal(out.view(np.uint32), truth.view(np.uint32))


def test_a_packed_nvfp4_call_finishes_its_scale_in_its_launch_where_it_varies_by_group():
    """`gemm._packed_finish` (row 13743), with the decode's owed 2^8: a bank's scale a column of each expert
    in the launch; a matrix's one scale left to XLA's output conversion, which the epilogue's finish only
    slowed on a GH200; an interpreted launch's, and a decode's rows' (the receipts' decode cells,
    `NVFP4_DECODE_ROWS`), after it."""
    for rows, grouped, interpret, taken in ((256, True, False, True), (256, False, False, False),
                                            (256, True, True, False), (16, True, False, False)):
        spec, matrix, sizes = _columned_case(rows, grouped=grouped)
        launches = _packed_launches(matrix, spec, sizes, interpret=interpret)
        assert launches and all(finished == taken for finished in _finished(launches)), (rows, grouped)


@pytest.mark.parametrize("interpret", [False, True], ids=["native", "interpretation asked on a GPU"])
def test_a_packed_nvfp4_pin_its_finish_cannot_take_keeps_the_plain_launch(interpret):
    """`gemm._packed_finish`: the optional finish bound as its native launch is (row 13743), where the
    finish's pin, refused as a spill refuses it, would have raised; the factor is XLA's after it."""
    spec, matrix, sizes = _columned_case(256, grouped=True)
    launch = grouped_quantized.MosaicPackedGmm()
    mesh = generation.gpu_mesh(jax.sharding.Mesh(np.array(jax.devices()[:1]), ("data",)), "sm90")
    with refusals.scope(), jax.sharding.use_abstract_mesh(mesh):
        [(config, hooked)] = [(config, ba) for config, ba in _packed_launches(matrix, spec, sizes,
                                                                             interpret=interpret)
                              if ba.arguments["hooks"].epilogue is not None]
        assert not hooked.arguments["interpret"]
        plain = launch.bind(**{name: value for name, value in hooked.arguments.items()
                               if name not in ("hooks", "epilogue_operands")})
        with generation.assumed("sm90"):
            assert launch.pinnable(plain, launch.completed(plain, config))
            refusals.refuse_launch(launch, hooked, launch.completed(hooked, config), {launch.KERNEL})
            assert launch.derived(hooked, generation.gpu_target()) not in (None, config)
        after = _packed_launches(matrix, spec, sizes, {grouped_quantized.MosaicPackedGmm: config},
                                 interpret=interpret)
    assert after and not any(_finished(after)), after
    assert all(taken == launch.completed(plain, config) for taken, _ in after), after


def test_a_packed_steps_price_counts_its_decodes_integer_pipes():
    """`pricing.step_seconds`, the form's work in its `Decoded` (row 14106): decodes on one pipe add, not
    overlap, each pipe's work summed before the busiest is read (64x64x256: 384 clocks, not 192)."""
    # The forms the packed launch itself prices a decode call's step by (`_operand_bytes`, not built by
    # hand beside it): the tile the planner took for an 8-token call and the operand its consumers decode.
    spec, matrix, _ = _columned_case(8, grouped=False)
    launches = _packed_launches(matrix, spec, None)
    assert launches, "the call took no packed launch"
    (tile, bound), h100 = launches[0], generation.gpu_target("sm90")
    itemsizes, forms = grouped_quantized.MosaicPackedGmm()._operand_bytes(bound, tile)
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


@pytest.mark.parametrize("family, decoded", [("mma.sync", "stage"), ("wgmma", "stage"), ("wgmma", "gathered"),
                                             ("wgmma", "rows")])
def test_the_mainloops_nvfp4_decode_lowers_for_cuda(family, decoded):
    """`mosaic_gpu.gmm` with `scales`; on Hopper, gathered rows and the decoded buffer under one transform
    (row 14111: its 16-column stores held it to a swizzle layout inference could not assign beside the
    rows'); `packed_rows` (`rows`): each stage decoded in registers as the warpgroup MMA's operand."""
    packed_rows, gathered = decoded == "rows", decoded == "gathered"
    words = jax.ShapeDtypeStruct((256, 64) if packed_rows else (1, 128, 64), jnp.uint32)
    scales = jax.ShapeDtypeStruct((*words.shape[:-1], 32), jnp.float8_e4m3fn)
    rows = jax.ShapeDtypeStruct((1, 16, 512) if packed_rows else (60 if gathered else 256, 512), jnp.bfloat16)
    table = jax.ShapeDtypeStruct((256,), jnp.int32)
    tiles = (tiling.Tiles(128, 16, 256, 2, 1, warpgroups=2, family=family) if packed_rows
             else tiling.Tiles(64, 64, 256, 3 if gathered else 2, 1, family=family))

    def decoding(rows, words, scales, table):
        lhs, rhs = (words, rows) if packed_rows else (rows, words)
        return mosaic_gpu.gmm(lhs, rhs, jnp.asarray([256], jnp.int32), tiles=tiles, transpose_rhs=True,
                              out_dtype=jnp.float32, multiprocessors=4, dense=not gathered, scales=scales,
                              gather=table if gathered else None, packed_rows=packed_rows)

    lowered_for(decoding, (rows, words, scales, table), "sm90" if family == "wgmma" else "sm80")


@COMPILES_ON_CPU
@pytest.mark.parametrize(("preset", "rows", "widths"), [(NVFP4, 385, (96, 160)), (FP8, 4096, (256, 256))],
                         ids=["independent tensor scales", "blockwise scales"])
def test_grouped_projection_training_moves_only_live_rows_and_scales_its_columns_in_the_launch(
        preset, rows, widths):
    from dew.nn.kernels.lowered import kernel_launches
    from dew.telemetry import hlo

    def step(x, weights, sizes, dy):
        def joined(x, weights):
            return projections.recipe_joined(x, weights, sizes, out_dtype=x.dtype)

        values, pull = jax.vjp(joined, x, weights)
        return values, pull(dy)

    groups, depth = 4, 512
    sizes = jax.ShapeDtypeStruct((groups,), jnp.int32)
    x = jax.ShapeDtypeStruct((rows, depth), jnp.bfloat16)
    weights = tuple(x.update(shape=(groups, depth, width)) for width in widths)
    dy = tuple(x.update(shape=(rows, width)) for width in widths)
    with generation.run_precision(preset), projection_role("experts"):
        lowered = lowered_for(step, (x, weights, sizes, dy), "sm103")
        compiled = lowered.compile()
        module, = hlo.compiled_modules(compiled)
    # A lossless layout and its inverse need no scatter of activations or
    # their cotangents, including the unassigned tail of the routed rows.
    assert not [op.name for op in hlo.instructions(module) if op.opcode in ("scatter", "copy")
                and len(op.proto.shape.dimensions) == 2 and op.proto.shape.dimensions[-1] == depth]
    calls = kernel_launches(lowered)
    products = [out for call, _ in calls if call.name.startswith("dew_gmm")
                for out in call.signature[1]
                if len(out[0]) == 2 and out[0][1] == sum(widths) and out[0][0] >= rows]
    assert products and {dtype for _, dtype in products} == {"bf16"}, products
    gradients = [(out, count) for call, count in calls if call.name.startswith("dew_tgmm")
                 for out in call.signature[1]]
    assert gradients == [(((groups, depth, sum(widths)), "bf16"), 1)]
    if preset is FP8:
        # One staged BF16 copy and one E4M3 encoding per operand and its
        # cotangent suffice. Widening the routed rows before reducing their
        # block maxima holds both full matrices in FP32 at the peak.
        elements = x.size + sum(v.size for v in (*weights, *dy))
        assert compiled.memory_analysis().temp_size_in_bytes <= 2 * elements * (x.dtype.itemsize + 1)


def test_a_grouped_nvfp4_kernel_gradient_lowers_for_a_b200():
    """`gemm.block_scaled_gradient` of NVFP4 operands over several groups (an expert projection's kernel
    gradient under the NVFP4 recipe) lowered for a compile-only sm100: each group's first row is a table's,
    and its 4-bit rows' copies start where their arithmetic proves them even (`boundaries.stepped_rows`)."""
    rows, depth, width, groups = 1024, 256, 256, 4

    def gradient(x, matrix, cotangent):
        with generation.chosen(nvfp4_block="mosaic"):
            blocks = jnp.asarray([rows // groups // 128] * groups, jnp.int32)
            raw = gemm.block_scaled_gradient(formats.NvFp4Block.quantized(x, transpose=True),
                                              formats.NvFp4Block.quantized(cotangent, transpose=True),
                                              blocks, gemm.NVFP4_BLOCK_OP)
            trained, = jax.vjp(lambda w: projections.nvfp4_projection(
                x, w, blocks, out_dtype=x.dtype), matrix)[1](cotangent)
            return raw, trained

    from dew.nn.kernels.lowered import kernel_calls

    shapes = ((rows, depth), (groups, depth, width), (rows, width))
    lowered = lowered_for(gradient, tuple(jax.ShapeDtypeStruct(s, jnp.bfloat16) for s in shapes), "sm100")
    stores = [dtype for call in kernel_calls(lowered, unrun=True)
              for shape, dtype in call.signature[1] if shape == (groups, depth, width)]
    assert sorted(stores) == ["bf16", "f32"], stores


@pytest.mark.parametrize("gpu", [pytest.param("sm80", marks=lowers("sm80")),
                                 pytest.param("sm90", marks=lowers("sm90"))])
def test_a_packed_nvfp4_prefill_finishing_its_scale_lowers_for_cuda(gpu):
    """`gemm.nvfp4_product`, the tensor scale one a column of each of a bank's two experts, taken by the
    launch's epilogue as a side each tile reads where it lands (row 13743)."""
    spec, matrix, sizes = _columned_case(256, grouped=True)
    with generation.chosen(nvfp4="packed"), tuning.seen() as launched:
        lowered_for(lambda x: gemm.nvfp4_product(x, matrix, sizes, out_dtype=jnp.float32), (spec,), gpu)
    finished = _finished((None, observed.arguments) for observed in launched
                         if isinstance(observed.arguments.op, grouped_quantized.MosaicPackedGmm))
    assert finished and all(finished), finished


def the_quantize_epilogue_encodes_as_bits_encoded(minifloat: bits.Minifloat, interpret_on_cpu: bool = False
                                                   ) -> None:
    """`bits.encode_form` in the epilogue; `(codes, scale)` as in `NvFp4Block` (rows 8547, 12037, 12160).
    Interpreted, `BitForm.traced`; on a GPU, its PTX inline (`inline_forms.registers`, row 14105)."""
    lhs, rhs = _ints(17, 128, 128, dtype=jnp.bfloat16), _ints(18, 128, 128, dtype=jnp.bfloat16)
    acc = jnp.dot(lhs, rhs, preferred_element_type=jnp.float32)
    out_dtype = quantized.minifloat_dtype(minifloat)
    with generation.chosen(grouped_matmul="mosaic"), generation.routes() as routes:
        for scale in (None, 2.0):
            got, held = quantized.gemm_quantized(lhs, rhs, minifloat=minifloat, tensor_scale=scale,
                                                 interpret_on_cpu=interpret_on_cpu)
            encoded = bits.encoded(jax.lax.bitcast_convert_type(acc / jnp.float32(scale or 1.0), jnp.uint32),
                                   minifloat).astype(jnp.uint8)
            assert isinstance(got, jax.Array) and got.dtype == out_dtype and float(held) == (scale or 1.0)
            np.testing.assert_array_equal(np.asarray(jax.lax.bitcast_convert_type(got, jnp.uint8)),
                                          np.asarray(encoded))
    assert ("grouped_matmul", "mosaic") in {(route.choice, route.kernel) for route in routes}


@INTERPRETS
@pytest.mark.parametrize("minifloat", [bits.E4M3, bits.E5M2], ids=["e4m3", "e5m2"])
def test_gemm_quantize_epilogue_matches_bits_encoded(minifloat):
    """The quantize epilogue's encode, interpreted on an H100's template, is `bits.encoded`
    (`the_quantize_epilogue_encodes_as_bits_encoded`; its compiled PTX is tests/test_gpu_gemm.py's)."""
    with generation.assumed("sm90"):
        the_quantize_epilogue_encodes_as_bits_encoded(minifloat, interpret_on_cpu=True)


def test_a_quantized_products_blocks_are_their_formats_quantized():
    """Compare the fused and standalone encodings and reject incomplete blocks."""
    rng = np.random.default_rng(8547)
    x, w = jnp.asarray(rng.standard_normal((2, 64, 64)) / 8, jnp.bfloat16)
    acc = jax.lax.dot(x, w, preferred_element_type=jnp.float32)
    reference = formats.NvFp4Block.quantized(acc)
    nvfp4_block = jax.jit(lambda a, b, s: quantized.gemm_quantized(
        a, b, minifloat=formats.NvFp4Block, tensor_scale=s))(x, w, reference.scale)
    mxfp8 = jax.jit(lambda a, b: quantized.gemm_quantized(a, b, minifloat=formats.MxFp8))(x, w)
    for got, want in ((nvfp4_block, reference), (mxfp8, formats.MxFp8.quantized(acc))):
        jax.tree.map(np.testing.assert_array_equal, got, want)
        np.testing.assert_array_equal(got.decoded(), want.decoded())
    for minifloat, width in ((formats.MxFp8, 33), (formats.NvFp4Block, 24)):
        with pytest.raises(ValueError):
            quantized.gemm_quantized(x, jnp.ones((64, width), jnp.bfloat16), minifloat=minifloat)


EPILOGUE_LOWERINGS = {"sm90-e4m3": ("sm90", bits.E4M3), "sm90-mxfp8": ("sm90", formats.MxFp8),
                      "sm80-e2m1": ("sm80", bits.E2M1), "sm90-e2m1": ("sm90", bits.E2M1)}
"""A quantize epilogue's forms and the GPUs whose inline PTX each lowers for (`bits.encode_form`'s,
rows 8547 and 12037): an H100's FP8 and MXFP8, and NVFP4's E2M1 at its tensor scale on both."""


@pytest.mark.parametrize(("gpu", "minifloat"), [pytest.param(*cell, marks=lowers(cell[0]), id=name)
                                               for name, cell in EPILOGUE_LOWERINGS.items()])
def test_a_quantize_epilogue_lowers_its_inline_ptx(gpu, minifloat):
    """`quantized.gemm_quantized`'s epilogue lowered through Mosaic GPU for `gpu`; an A100's FP8 and MXFP8,
    compiled through ptxas, are `test_a_quantize_epilogue_compiles_for_an_a100`'s."""
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    scales = (jax.ShapeDtypeStruct((), jnp.float32),) if minifloat is bits.E2M1 else ()
    with generation.chosen(grouped_matmul="mosaic"):
        lowered_for(lambda a, b, *scale: quantized.gemm_quantized(a, b, minifloat=minifloat,
                                                                  tensor_scale=scale[0] if scale else None),
                    (x, x, *scales), gpu)


@COMPILES_ON_CPU
@pytest.mark.parametrize("minifloat", [bits.E4M3, bits.E5M2, formats.MxFp8], ids=["e4m3", "e5m2", "mxfp8"])
def test_a_quantize_epilogue_compiles_for_an_a100(minifloat):
    """`quantized.gemm_quantized`: codes and scales cross the launch as bytes, viewed as float8 past it;
    stored as float8, the kernel died compiling (SIGSEGV in `GpuModuleToAssemblyPass`, row 14235)."""
    x = jax.ShapeDtypeStruct((256, 256), jnp.bfloat16)
    with generation.chosen(grouped_matmul="mosaic"):
        product = functools.partial(quantized.gemm_quantized, minifloat=minifloat)
        lowered_for(product, (x, x), "sm80").compile()


def test_a_hooks_admission_traces_its_epilogue_in_its_issuing_bundles_layout():
    """`hooks.hook_lowers`: `quantized.epilogue_register_layout`, which an encoding epilogue lowers by,
    holds the bundle's layout while the hook traces (row 12038; the bundle resolved once)."""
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
    e8m0_scales = jnp.asarray([[0, 255]], jnp.uint8)
    mx = formats.MxFp8(jnp.full((1, 64), 4.0, jnp.float8_e4m3fn), e8m0_scales)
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


def test_a_staged_order_no_transposition_states_is_refused_its_portable_decode():
    """`formats._unstaging`, transposing each group's words and codes: refused at the depth it decodes,
    not decoded wrong; an exchange the first two groups' strides cannot show (row 14097)."""
    def exchanged(group, word, code):
        depth = packed.nvfp4_staged_depth(group, word, code)
        moved = (group == 2) & (code == 0) & (word < 2)
        return np.where(moved, depth + 1 - 2 * word, depth)

    with pytest.raises(ValueError):
        formats._unstaging(768, packed.NVFP4_GROUP, bits.E2M1.width, exchanged, "NVFP4")


def _template(tree):
    """`tree`'s leaves as the shapes a restore reads them at, on this host's device."""
    where = jax.sharding.make_single_device_sharding(jax.devices()[0])
    return jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=where), tree)


def _restore(path, template):
    """`template` restored from the checkpoint at `path` (`Checkpoints.restore`)."""
    return Checkpoints(str(path)).restore(template)[0]


def _saved(path, tree) -> None:
    """`tree` written as step 1 of a checkpoint at `path`."""
    checkpoints = Checkpoints(str(path))
    checkpoints.save(1, tree)
    checkpoints.wait()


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
    bank, _ = nvfp4_bank(3, 2, 256, 128)
    assert bank.form == formats.FORM
    stacked = jax.tree.map(lambda *layers: jnp.stack(layers), bank, bank)
    assert stacked.layer(jnp.int32(1)).form == formats.FORM
    reordered = formats.form_version(bits.NVFP4_BFLOAT16_FORM.version,
                                     formats.staged_rows(formats.NVFP4_STAGE)[::-1])
    assert reordered != formats.FORM
    other = dataclasses.replace(bank, form=bytes(8))
    for refused in (dataclasses.replace(bank, form=reordered), other):
        with pytest.raises(ValueError):
            refused.checked()
    _saved(tmp_path / "same", {"bank": bank})
    restored = _restore(tmp_path / "same", _template({"bank": bank}))["bank"]
    np.testing.assert_array_equal(np.asarray(restored.words), np.asarray(bank.words))
    _saved(tmp_path / "other", {"bank": other})
    with pytest.raises(ValueError):
        _restore(tmp_path / "other", _template({"bank": bank}))
    # A checkpoint an earlier Dew wrote, its digest a leaf of its bank (`_EarlierBank`, the layout it
    # registered), a stacked bank's a row a layer, layer-sharded across two devices where there are two:
    # restored into this Dew's stacked bank where every row is this Dew's form, refused where its second
    # layer's row is another encoder's (row 8958's collective check of the rows each process holds).
    digest = np.frombuffer(formats.FORM, np.uint8)
    devices = jax.devices()[:2] if len(jax.devices()) >= 2 else jax.devices()[:1]
    by_layer = NamedSharding(jax.sharding.Mesh(np.array(devices), ("layers",)), PartitionSpec("layers"))
    wanted = jax.tree.map(lambda leaf: jax.ShapeDtypeStruct(leaf.shape, leaf.dtype, sharding=by_layer),
                          {"bank": stacked})
    for name, second, refused in (("earlier", digest, False), ("earlier-mixed", np.zeros(8, np.uint8), True)):
        _saved(tmp_path / name, {"bank": _EarlierBank(
            *(jax.device_put(np.asarray(field), by_layer) for field in (stacked.words, stacked.scales,
                                                                        stacked.scale)),
            jax.device_put(np.stack([digest, second]), by_layer))})
        if refused:
            with pytest.raises(ValueError):
                _restore(tmp_path / name, wanted)
        else:
            restored = _restore(tmp_path / name, wanted)["bank"]
            assert isinstance(restored, formats.NvFp4) and restored.form == formats.FORM
            np.testing.assert_array_equal(np.asarray(restored.scales), np.asarray(stacked.scales))


def test_ternary_weights_checkpoint_restore_verifies_form_and_scale(tmp_path):
    """`formats.restored` checks a stored or supplied bank's scale shape as a read one's (row 12161);
    beside it, a concrete bank the checkpoint holds none of kept as supplied, as any concrete leaf is."""
    good = formats.TernaryWeights.of(np.ones((256, 64), np.float32), scale=2.0)
    _saved(tmp_path / "ok", {"w": good})
    supplied = formats.TernaryWeights.of(np.full((256, 64), -1.0, np.float32), scale=0.5)
    held = _restore(tmp_path / "ok", {**_template({"w": good}), "supplied": supplied})
    for got, want in ((held["w"], good), (held["supplied"], supplied)):
        assert isinstance(got, formats.TernaryWeights), got
        np.testing.assert_array_equal(np.asarray(got.words), np.asarray(want.words))
        np.testing.assert_array_equal(np.asarray(got.scale), np.asarray(want.scale))
    bad_scale = dataclasses.replace(good, scale=jnp.ones((3,), jnp.float32))
    with pytest.raises(ValueError):
        _restore(tmp_path / "ok", {**_template({"w": good}), "supplied": bad_scale})
    _saved(tmp_path / "scale", {"w": bad_scale})
    with pytest.raises(ValueError):
        _restore(tmp_path / "scale", _template({"w": bad_scale}))


@pytest.mark.parametrize("group_sizes", [None, (8, 8)], ids=["matrix", "expert bank"])
def test_an_nvfp4_product_over_operands_a_mesh_splits_decodes_its_matrix(group_sizes):
    """An NVFP4 product at the H100's 16-row decode cell (`grouped_cells.NVFP4_CELLS`), a matrix's or an
    expert bank's, takes its packed launch over whole operands and decodes its matrix where a mesh XLA places
    splits them (an automatic axis of two, `sharding.automatic_axes`), as every GEMM selector's launch reads
    one device's operands whole (row 11642: a Linear forced XLA by hand beside it, and an expert bank's
    product took the packed launch under such a mesh)."""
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



def _small_integer_projection(seed: int, depth: int = 512) -> tuple:
    """An NVFP4 matrix `[depth, 128]` whose values are its codes, those values in float64 (`packed_values`),
    rows and their output's cotangent: small integers each, every product and sum of them exact."""
    rng = np.random.default_rng(seed)
    codes = jnp.asarray(rng.integers(-2, 3, (depth, 128)), jnp.float32)
    matrix = formats.NvFp4.of(codes, jnp.ones((depth // 16, 128), jnp.float8_e4m3fn), jnp.float32(2.0 ** -8))
    rows = rng.integers(-3, 4, (8, depth)).astype(np.float32)
    cotangent = rng.integers(-3, 4, (8, 128)).astype(np.float32)
    return matrix, np.asarray(packed_values(matrix), np.float64), rows, cotangent


@pytest.mark.parametrize("depth, devices", [(768, 3), (256, 4), (272, 2)],
                         ids=["whole groups a device", "groups cut by the devices", "no whole stages"])
@pytest.mark.mesh(devices=4)
def test_a_depth_split_nvfp4_projection_decodes_and_pulls_back_on_an_explicit_mesh(depth, devices):
    """`gemm.nvfp4_product` and `formats.NvFp4.decoded` under a depth split of whole groups a device, of half
    a group, and of a depth of no whole stages (272, its words 512 deep, its own 17 blocks no whole number a
    device: decoded at its words' depth, then its own): the unsplit matrix's results (row 14097)."""
    matrix, values, rows, cotangent = _small_integer_projection(14097, depth)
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
                               jax.device_put(matrix.scale, PartitionSpec()), depth=matrix.depth)
        decoded, found, out, grad = run(jax.device_put(rows, deep), placed,
                                        jax.device_put(cotangent, PartitionSpec()))
    assert jax.typeof(decoded).sharding.spec[0] == "tensor"
    np.testing.assert_array_equal(np.asarray(decoded, np.float64), np.asarray(matrix.decoded(), np.float64))
    np.testing.assert_array_equal(np.asarray(found, np.float64), values)
    np.testing.assert_array_equal(np.asarray(out, np.float64), rows.astype(np.float64) @ values)
    np.testing.assert_array_equal(np.asarray(grad, np.float64), cotangent.astype(np.float64) @ values.T)


@pytest.mark.parametrize("split", ["columns", "bank columns", "bank experts"])
@pytest.mark.mesh(devices=2)
def test_an_nvfp4_product_split_on_an_explicit_mesh_is_its_values_product(split):
    """`xla_products.xla_dot` via `sharding.contracted_alike` (row 12225): the input gradient contracts
    columns both operands split, JAX told where it lands; `NvFp4.columned` (row 13743: a ModelOpt fused
    gate and up) split by `NvFp4.leaf_axes`, `factored`'s `groups`; `axes.at_rows` raising split repeats"""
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
    rows = axes.at_rows(side, (axes.GROUPS, "columns"), sizes, cotangent.shape[0])
    return jnp.sum(rows * cotangent), rows


def _read_repeated(side, sizes, cotangent) -> tuple:
    """`_read_at_rows` through `jnp.repeat`, whose rows `axes.at_rows` reads."""
    rows = jnp.repeat(side, sizes, axis=0, total_repeat_length=cotangent.shape[0])
    return jnp.sum(rows * cotangent), rows


AT_ROWS_SIZES = (((0, 3, 5), 8), ((3, 0, 5), 10), ((3, 5, 0), 8), ((3, 5, 0, 0), 12), ((0, 0, 8), 8))
"""Group sizes and the rows `axes.at_rows` reads a side at: an empty group leading, inside and trailing
(one, two), the rows the groups' total and past it."""


@pytest.mark.parametrize(("sizes", "rows"), AT_ROWS_SIZES)
def test_a_group_side_read_at_its_rows_is_its_repeat_its_take_in_bounds_and_its_rows_stated(sizes, rows):
    """`axes.at_rows` is `jnp.repeat`'s rows, value and gradient, at every empty group and rows past the
    groups' total; its take, in bounds, selects no fill over its rows, and states them (`output_dims`'
    "rows"), which the step's live buffers read as the rows of the call it serves (`STATED_ROWS`), a GPT-OSS
    expert bias's, whose generated table carries none."""
    from live_buffers_support import descended, module_bytes

    from dew.telemetry import hlo
    from dew.training.live_buffers import STATED_ROWS

    rng = np.random.default_rng(16950)
    side = jnp.asarray(rng.integers(-3, 4, (len(sizes), 128)), jnp.float32)
    cotangent = jnp.asarray(rng.integers(-3, 4, (rows, 128)), jnp.float32)
    counts = jnp.asarray(sizes, jnp.int32)

    def read(side, cotangent, reader=_read_at_rows):
        return jax.value_and_grad(reader, has_aux=True)(side, counts, cotangent)

    (_, got), grad = jax.jit(read)(side, cotangent)
    (_, repeated), repeated_grad = jax.jit(functools.partial(read, reader=_read_repeated))(side, cotangent)
    np.testing.assert_array_equal(np.asarray(got), np.asarray(repeated))
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(repeated_grad))
    text = jax.jit(read).lower(side, cotangent).as_text(dialect="hlo")
    ops = list(hlo.instructions(module_bytes(text)))
    selected = [tuple(op.proto.shape.dimensions) for op in ops if op.opcode == "select"]
    assert (rows, 128) not in selected, selected
    taken = [descended(text)[op.name] for op in ops if op.opcode == "gather"]
    assert taken == [(frozenset({STATED_ROWS}), frozenset({(0, 1)}))], taken


@pytest.mark.mesh(devices=2)
def test_a_replicated_group_side_read_at_rows_its_split_group_sizes_count_is_its_repeat():
    """`axes.at_rows`, jitted outside the mesh's context: the split sizes repeated the side by each
    device's half, which raised."""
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
    """`axes.at_rows`: a row past the groups reads the last group's value, `jnp.repeat`'s rows. The repeat
    along a split axis raised."""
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
    (_, plain_rows), plain_grad = jax.value_and_grad(_read_repeated, has_aux=True)(side, sizes, cotangent)
    assert rows.sharding.spec == PartitionSpec(None, "tensor"), rows.sharding
    assert grad.sharding.spec == PartitionSpec("expert", "tensor"), grad.sharding
    np.testing.assert_array_equal(np.asarray(rows), np.asarray(plain_rows))
    np.testing.assert_array_equal(np.asarray(grad), np.asarray(plain_grad))


@pytest.mark.mesh(devices=2)
def test_an_nvfp4_pullback_over_a_matrix_split_by_its_columns_alone_runs_outside_its_mesh():
    """`gemm.nvfp4_product`'s pullback, the mesh carried only by the matrix's Explicit-axis type:
    its rows' gradient the product written plainly over its values (`packed_values`)."""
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
    """`formats.NvFp4Block.quantized` at a supplied tensor scale: in the accurate forms each block's least
    E4M3 scale at or above its peak over six and the exact quotients' E2M1 rounding; in the fast forms (the
    default) Transformer Engine's arithmetic (`bits.nvfp4_fast_scaled`), here numpy's and ml_dtypes' IEEE
    operations, on each scale's endpoint 6v, its neighbours and both signs of every code tie."""
    from dew.nn.numerics import ACCURATE

    quantize = formats.NvFp4Block.quantized
    # Each scale's exact endpoint and its two neighbours, with both signs of every code tie.
    table = np.arange(1, 127, dtype=np.uint8).view(jnp.float8_e4m3fn).astype(np.float32)
    peak = 6 * table
    limits = np.stack([np.nextafter(peak, 0), peak, np.nextafter(peak, np.inf)])
    ties = np.array([0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], np.float32)
    rows = np.broadcast_to(table[:, None] * np.r_[ties, -ties], (*limits.shape, 16)).copy()
    rows[..., 0] = limits
    with generation.run_precision(ACCURATE):
        got = jax.jit(lambda x: quantize(x, jnp.float32(1), transpose=True))(rows.swapaxes(-1, -2))
    scales = table[np.searchsorted(table, limits / 6).clip(max=len(table) - 1)]
    codes = np.clip(rows / scales[..., None], -6, 6).astype(jnp.float4_e2m1fn)
    np.testing.assert_array_equal(np.asarray(got.scales, np.float32)[..., 0], scales)
    np.testing.assert_array_equal(np.asarray(got.codes).view(np.uint8), codes.view(np.uint8))
    for tensor in (np.float32(1), np.float32(0.3)):
        got = jax.jit(lambda x, t: quantize(x, t, transpose=True))(rows.swapaxes(-1, -2), tensor)
        held = np.float32(1) / tensor
        each = np.clip(np.abs(rows).max(axis=-1) * (held * np.float32(1 / 6)), 0, 448).astype(
            jnp.float8_e4m3fn).astype(np.float32)
        inverse = (held / np.where(each > 0, each, 1))[..., None]
        codes = np.clip(np.where(each[..., None] > 0, rows * inverse, 0), -6, 6).astype(jnp.float4_e2m1fn)
        np.testing.assert_array_equal(np.asarray(got.scales, np.float32)[..., 0], each)
        np.testing.assert_array_equal(np.asarray(got.codes).view(np.uint8), codes.view(np.uint8))
    x = jnp.asarray(np.random.default_rng(12721).normal(size=(64, 128)), jnp.float32)
    own = quantize(x)
    at_four = quantize(x, 4 * own.scale)
    for got, want in ((quantize(x, own.scale), own), (at_four, quantize(x / 4, own.scale))):
        for a, b in ((got.codes, want.codes), (got.scales, want.scales)):
            np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))
    np.testing.assert_array_equal(at_four.scale, 4 * own.scale)
    clipped = quantize(x, own.scale / 64)
    assert float(np.max(np.asarray(clipped.scales, np.float32))) == 448.0
    assert float(np.max(np.abs(np.asarray(clipped.codes, np.float32)))) == 6.0
    with pytest.raises(ValueError):
        quantize(x, jnp.full((64,), own.scale))
    # The same rule in one launch, interpreted (its division the software rule's), and its dispatch.
    an_nvfp4_launch_writes_its_quantizers_bytes(interpret=True)
    # A bound on each matrix's live rows (`live`): the rows past it quantized as zeros, in the launch and in
    # XLA's arithmetic alike, whichever way the blocks lie, a tensor scale of its own the live rows' alone.
    from dew.nn.kernels import nvfp4_quantize

    for transpose, live in ((True, 32), (False, 40)):
        zeroed = jnp.where((jnp.arange(64) < live)[:, None], x, 0)
        for scale in (own.scale, None):
            want, bounded = quantize(zeroed, scale, transpose=transpose), quantize(
                x, scale, transpose=transpose, live=jnp.int32(live))
            launched = formats.NvFp4Block.packed(*nvfp4_quantize.launch(
                x, want.scale, transpose=transpose, interpret=True, live=jnp.int32(live)), want.scale)
            for got in (bounded, launched):
                for a, b in ((got.codes, want.codes), (got.scales, want.scales)):
                    np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))
    with generation.assumed("sm90"), generation.chosen(nvfp4_quantize="pallas"), generation.routes() as found:
        jax.eval_shape(lambda x: quantize(x, own.scale), x)
    assert [(each.choice, each.kernel) for each in found] == [("nvfp4_quantize", "pallas")], found
    # Unnamed, the launch wherever the products it feeds run block-scaled (`mx_quantize.takes_launch`).
    for gpu in ("sm90", "sm100"):
        with generation.assumed(gpu), generation.routes() as found:
            jax.eval_shape(lambda x: quantize(x, own.scale), x)
        assert [(each.choice, each.kernel) for each in found] == [
            ("nvfp4_quantize", "pallas" if mx_quantize.takes_launch(gpu) else "xla")], (gpu, found)
    # The scale is still the whole-tensor reduction, including its derivative. The packed codes
    # and tiled scales are constants for differentiation.
    def peak(x):
        return quantize(x, live=jnp.int32(40), slices=(0, 0, 1)).scale

    with generation.chosen(nvfp4_quantize="xla"):
        expected = jax.jit(jax.grad(peak))(x)
    with generation.assumed("sm103"), generation.routes() as routes:
        observed = jax.jit(jax.grad(peak))(x)
    assert any(r.choice == "nvfp4_quantize" and r.kernel == "pallas" for r in routes)
    assert np.count_nonzero(np.asarray(expected)) == 1
    np.testing.assert_array_equal(observed, expected)


def an_nvfp4_launch_writes_its_quantizers_bytes(*, interpret: bool) -> None:
    """`nvfp4_quantize.launch` against `NvFp4Block.quantized`'s XLA bytes in the accurate forms and in the
    fast ones (Transformer Engine's arithmetic, `bits.nvfp4_fast_scaled`: compiled on Blackwell, its codes
    PTX's `cvt.rn.satfinite.e2m1x2.f32`'s), in both orientations, at a supplied tensor scale of one, three
    and a subnormal: each E4M3 scale's endpoint 6v and its neighbours, both signs of every code tie, blocks of
    signed zeros, a NaN, infinities and a peak in subnormal words 1 to 3."""
    from dew.nn.kernels import nvfp4_quantize
    from dew.nn.numerics import ACCURATE

    table = np.arange(1, 127, dtype=np.uint8).view(jnp.float8_e4m3fn).astype(np.float32)
    limits = np.stack([np.nextafter(6 * table, 0), 6 * table, np.nextafter(6 * table, np.inf)])
    ties = np.array([0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5], np.float32)
    rows = np.broadcast_to(table[:, None] * np.r_[ties, -ties], (*limits.shape, 16)).copy()
    rows[..., 0] = limits
    special = np.zeros((5, 16), np.float32)
    special[0, :2] = (-0.0, 0.0)
    special[1, :3] = (np.nan, 1.0, -2.0)
    special[2, :3] = (np.inf, -np.inf, 1.0)
    special[3, :3] = np.array([1, 2, 3], np.uint32).view(np.float32)
    special[4] = -0.0
    blocks = np.concatenate([rows.reshape(-1, 16), special])
    x = jnp.asarray(np.concatenate([blocks, np.zeros((-len(blocks) % 16, 16), np.float32)]))
    for forms, scale in itertools.product((ACCURATE, Numerics()), (np.float32(1), np.float32(3),
                                                                     np.float32(2.0 ** -130))):
        for source, transpose in ((x, False), (x.T, True)):
            with generation.run_precision(forms):
                with generation.chosen(nvfp4_quantize="xla"):
                    want = formats.NvFp4Block.quantized(source, scale, transpose=transpose)
                codes, scales = nvfp4_quantize.launch(source, scale, transpose=transpose, interpret=interpret)
            got = formats.NvFp4Block.packed(codes, scales, scale)
            for a, b in ((got.codes, want.codes), (got.scales, want.scales)):
                np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))

    source = jnp.asarray(np.random.default_rng(17606).normal(size=(128, 256)), jnp.float32)
    for forms, transpose in itertools.product((ACCURATE, Numerics()), (False, True)):
        order = (0, 1, 0) if transpose else (0, 0, 1)
        options = {"transpose": transpose, "live": jnp.int32(109), "tiled": True, "slices": order}
        with generation.run_precision(forms):
            with generation.chosen(nvfp4_quantize="xla"):
                want = formats.NvFp4Block.quantized(source, **options)
            codes, scales = nvfp4_quantize.launch(source, want.scale, interpret=interpret, **options)
        got = formats.NvFp4Block.packed(codes, scales, want.scale, tiled=True)
        for a, b in ((got.codes, want.codes), (got.scales, want.scales)):
            np.testing.assert_array_equal(np.asarray(a).view(np.uint8), np.asarray(b).view(np.uint8))


@COMPILES_ON_CPU
def test_a_b200s_nvfp4_quantize_launch_rounds_its_codes_a_pair_an_instruction():
    """The fast forms' quantize launch compiled for a B200 rounds its E2M1 codes by PTX's
    `cvt.rn.satfinite.e2m1x2.f32` a pair (`nvfp4_quantize._paired`), blocked along either axis: its inline
    PTX assembles for sm_100a."""
    from dew.nn.kernels import nvfp4_quantize
    from dew.nn.kernels.templates import assembled

    source = jax.ShapeDtypeStruct((256, 512), jnp.bfloat16)
    for transpose, order in itertools.product((False, True), ((), (0, 0, 1))):
        step = functools.partial(nvfp4_quantize.launch, tensor=np.float32(0.5), transpose=transpose,
                                 slices=order, tiled=True, interpret=False)
        executable = lowered_for(step, (source,), "sm100").compile()
        [launch] = assembled.binaries(executable, named=("nvfp4_quantize",))
        assert not launch.frame and not launch.spills


@COMPILES_ON_CPU
@pytest.mark.parametrize("sliced", [False, True])
def test_nvfp4_scales_follow_the_product_that_reads_them(sliced):
    """A split bank leaves both operands' scales in rows. The whole product reads tensor-core tiles."""
    from dew.nn import derivative_kinds, programs

    devices = generation.compile_only_gpus("sm103", 2)
    mesh = jax.sharding.Mesh(np.asarray(devices), ("tensor",), axis_types=(AxisType.Explicit,))

    whole = PartitionSpec()

    def spec(shape, placement=whole, dtype=jnp.bfloat16):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, placement))

    step = functools.partial(projections.nvfp4_projection, out_dtype=jnp.bfloat16, sliced=sliced)
    for split in (True, False):
        columns = PartitionSpec(None, "tensor" if split else None)
        operands = spec((1024, 512)), spec((512, 1024), columns), spec((1,), dtype=jnp.int32)
        with jax.default_device(devices[0]), generation.assumed("sm103"), generation.routes() as routes:
            graph = jax.make_jaxpr(step)(*operands)
        [kernel] = [r.kernel for r in routes if r.choice == generation.Choice.NVFP4_BLOCK]
        layouts = [kind.tiled for eq in programs.equations(graph.jaxpr)
                   if isinstance(kind := eq.params.get("kind"), derivative_kinds.Quantized)]
        assert (kernel, layouts) == (("xla", [False, False]) if split else ("mosaic", [True, True]))


def _projected(x, w, scale, cotangent=None):
    project = functools.partial(projections.nvfp4_projection, group_blocks=jnp.array([1], jnp.int32),
                                out_dtype=x.dtype, tensor_scale=scale)
    if cotangent is not None:
        out, pull = jax.vjp(lambda rows: project(rows, w), x)
        return out, pull(cotangent)[0]
    out, pull = jax.vjp(lambda a, b: project(a, b if b.ndim == 3 else b[None]), x, w)
    return out, pull(jnp.ones_like(out))


def _same(got, want):
    np.testing.assert_array_equal(np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16))


def test_an_nvfp4_projection_at_its_rows_own_tensor_scale_is_the_current_recipes_bitwise():
    rng = np.random.default_rng(12722)
    x = jnp.asarray(rng.normal(size=(128, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(1, 128, 64)) / 8, jnp.bfloat16)
    scale = bits.nvfp4_tensor_scale(projections.nvfp4_amax(x))
    jax.tree.map(_same, _projected(x, w, scale), _projected(x, w, None))
    with jax.enable_x64(new_val=True), jax.numpy_dtype_promotion("strict"):  # the one-group dW's row mask
        jax.eval_shape(_projected, x.astype(jnp.float32), w.astype(jnp.float32), None)


def test_an_nvfp4_projection_preserves_a_normal_product_across_extreme_tensor_scales():
    """A single term in the forward and input gradient needs the larger scale first."""
    tiny = np.finfo(np.float32).tiny
    rows, kernel = np.zeros((2, 128, 128), np.float32)
    rows[0, 0], rows[1, 1] = tiny, 2720 * tiny
    kernel[0, 0], kernel[16, 16] = 2.0 ** 90, 2688 * 2.0 ** 100

    def decoded(x, scale=None):
        blocks = formats.NvFp4Block.quantized(x, scale)
        return np.asarray(blocks.decoded(), np.float64) * float(blocks.scale)

    target = decoded(kernel.T).T
    gradient = (decoded(rows) @ target.T).astype(np.float32)
    applied = jax.jit(_projected)
    for given in (np.float32((1 + 2.0 ** -9) * tiny), None):
        expected = (decoded(rows, given) @ target).astype(np.float32)
        for _ in range(2):
            value, back = applied(rows, kernel, given, rows)
            np.testing.assert_array_equal(value, expected)
            np.testing.assert_array_equal(back, gradient)


def test_a_delayed_nvfp4_recipe_takes_its_rows_tensor_scale_and_only_it_does():
    with pytest.raises(ValueError):
        LowPrecision(recipe="mxfp8", tensor_scaling="delayed")
    rng = np.random.default_rng(12723)
    x = jnp.asarray(rng.normal(size=(100, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(128, 64)) / 8, jnp.bfloat16)
    scale = jnp.float32(0.25)
    with generation.run_precision(_delayed()), projection_role("mlp"):
        with pytest.raises(ValueError):
            projections.recipe_projection(x, w, out_dtype=jnp.bfloat16)
        got = projections.recipe_projection(x, w, out_dtype=jnp.bfloat16, tensor_scale=scale)
    laid = jnp.pad(x, ((0, 28), (0, 0)))
    want = projections.nvfp4_projection(laid, w[None], jnp.asarray([1], jnp.int32), out_dtype=jnp.bfloat16,
                                        tensor_scale=scale)[:100]
    _same(got, want)
    with generation.run_precision(NVFP4), projection_role("mlp"), pytest.raises(ValueError):
        projections.recipe_projection(x, w, out_dtype=jnp.bfloat16, tensor_scale=scale)


def _delayed():
    return Numerics(DTYPE_PRESETS["bf16-mixed"], low_precision=LowPrecision(
        recipe="nvfp4", tensor_scaling="delayed"))


def test_a_delayed_layers_product_takes_each_call_its_own_tensor_scale():
    rng = np.random.default_rng(12725)
    x = jnp.asarray(rng.normal(size=(128, 128)), jnp.bfloat16)
    w = jnp.asarray(rng.normal(size=(128, 64)) / 8, jnp.bfloat16)
    numbers = (((1,), (0,)), ((), ()))
    scales = jnp.asarray([0.25, 2.0 ** -12], jnp.float32)
    wants = [_projected(x, w, scale) for scale in scales]
    assert not np.array_equal(np.asarray(wants[0][0]), np.asarray(wants[1][0]))

    def general(x, w, scale):
        return projections.recipe_general(x, w, numbers, jnp.bfloat16, tensor_scale=scale)

    def stepped(x, w):
        def step(total, scale):
            out = jax.checkpoint(general)(x, w, scale)
            return total + jnp.sum(out.astype(jnp.float32)), out
        return jax.lax.scan(step, jnp.float32(0), scales)

    with generation.run_precision(_delayed()), projection_role("mlp"):
        run = jax.jit(general)
        layered = jax.jit(lambda x, w, s: projections.dot_general(jax.lax.dot_general)(
            x, w, numbers, preferred_element_type=jnp.bfloat16, tensor_scale=s))
        for scale, (want, _) in zip(scales, wants, strict=True):
            _same(run(x, w, scale), want)
            _same(layered(x, w, scale), want)
        (_, outs), grads = jax.jit(jax.value_and_grad(stepped, argnums=(0, 1), has_aux=True))(x, w)
    _same(outs, jnp.stack([out for out, _ in wants]))
    jax.tree.map(_same, grads, jax.tree.map(jnp.add, wants[0][1], wants[1][1]))


def test_a_delayed_scale_is_its_records_largest_finite_magnitude():
    """`nvfp4_amax` and `delayed_tensor_scale` (row 12721), reducing finite values alone from zero."""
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
    with pytest.raises(ValueError):
        LowPrecision(recipe="nvfp4", tensor_scaling="delayed", amax_history=history)

