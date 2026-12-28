"""Native GEMM kernels and their GPU correctness matrices."""

import functools

import gemm_matrix
import jax
import jax.numpy as jnp
import kernel_matrix
import numpy as np
import pytest
import test_contracts_gemm as contracts_gemm
import test_declared_cells_memory as declared_cells_memory
import test_gemm_blockwise as gemm_blockwise
import test_gemm_nvfp4 as gemm_nvfp4
import test_gemm_nvfp4_chain as gemm_nvfp4_chain
from arm_store import ShapedAlike
from gpu_flow import Cell, by_turn, covering, in_parts, parted, run_cells
from reference_error import ahead_arm, assert_as_exact

from dew.nn.kernels import gemm, generation

pytestmark = pytest.mark.gpu(reason="compiled GEMM kernels")


def an_xla_fallbacks_dense_bf16_product_holds_check_1_against_xlas_own_dot():
    """`gemm_xla.direct_dtype`: the template's XLA fallback stores bf16 directly (row 12898).
    XLA's dot is Dense's, the reference's bf16 product; rows cancel below a bf16 ulp of their terms."""
    @ShapedAlike
    def draw(seed):
        rng = np.random.default_rng(12898 + seed)
        x = rng.normal(size=(512, 1024))
        w = rng.normal(size=(1024, 768)) / np.sqrt(1024)
        x[:, 512:] = -x[:, :512] * (1 + 2.0 ** -9)  # each row's second half nearly cancels its first
        w[512:] = w[:512]
        return x.astype(jnp.bfloat16), w.astype(jnp.bfloat16)

    def dew_fn(x, w):
        with generation.chosen(grouped_matmul="xla"):
            return gemm.gemm(x, w, None, out_dtype=jnp.bfloat16)

    def plain(x, w, *, wide=None, out=jnp.bfloat16):
        return jax.lax.dot(x.astype(wide or x.dtype), w.astype(wide or w.dtype),
                           preferred_element_type=wide).astype(out)

    assert_as_exact(jax.jit(dew_fn), jax.jit(plain), draw, "xla fallback dense bf16 512x1024x768", seeds=8,
                    truth_fn=functools.partial(plain, wide=jnp.float64, out=jnp.float64))


def _scale_edge_cells() -> tuple[Cell, ...]:
    """The blockwise FP8 template's finiteness witnesses at large scales (rows 13257, 13291) and its receipt
    cells, each an exact value its run reads through the template's route."""
    return (
        Cell("a blockwise FP8 product at large finite scales is finite",
             gemm_blockwise.a_blockwise_fp8_product_at_large_finite_scales_is_finite, "sm90",
             at_run=EXACT_OVERFLOW, native={"launch": "blockwise fp8 gmm", "pass": "step scaling"}),
        *(Cell(f"an E5M2 blockwise {name} at fp32's largest is finite ({edge})",
               functools.partial(witness, edge), "sm90", at_run=EXACT_OVERFLOW,
               native={"launch": launch, "pass": f"e5m2 step scaling, {edge}"})
          for name, witness, launch in (
              ("kernel gradient", gemm_blockwise.an_e5m2_blockwise_kernel_gradient_at_fp32s_largest_is_finite,
               "blockwise fp8 tgmm"),)
          for edge in gemm_blockwise.E5M2_EDGES),
        Cell("fake_quant's E4M3 codes convert as their rounding does",
             gemm_blockwise.fp8_codes_convert_as_the_rounding_does, "sm90", at_run=EXACT_CODES,
             native={"launch": "fp8 codes", "pass": "convert"}),
        Cell("a gathered packed NVFP4 bank is its values' product",
             gemm_nvfp4.a_gathered_packed_nvfp4_bank_is_its_values_product, "sm90", at_run=EXACT_OVERFLOW,
             native={"launch": "nvfp4 packed", "pass": "gathered rows"}),
    )


def _chain_cells() -> list[Cell]:
    """Compare the fused value and gradients with the projections apart on each recipe's GPU."""
    at_run = "bitwise output and gradient comparisons need the compiled chain and separate projections to run"
    return covering([
        *(Cell(f"a blockwise GELU chain on {chip} holds Check 1 with exact gradients: {rows} rows",
               functools.partial(gemm_blockwise.a_blockwise_chain_is_its_two_projections_apart, rows,
                                 interpret=False, chip=chip), chip,
               native={"launch": "blockwise fp8 chain", "epilogue": "codes and scales",
                       "rows": "whole row tiles" if rows == 256 else "a partial last share"})
          for chip, rows in (("sm90", 256), ("sm90", 384), ("sm100", 384))),
        *(Cell(f"a {recipe} chain is its projections apart: {'gated' if gated else 'ungated'}",
               functools.partial(gemm_nvfp4_chain.a_block_scaled_chain_is_its_projections_apart, recipe,
                                 gated, interpret=False),
               "sm100", at_run=at_run, native={"launch": f"{recipe} chain", "epilogue": "codes and scales",
                                               "activation": "swiglu" if gated else "gelu"})
          for recipe in ("mxfp8", "nvfp4", "blockwise_fp8") for gated in (False, True)),
    ])


def _encode_cells() -> tuple[Cell, ...]:
    """The quantize epilogue's FP8 encodes: `bits.encode_form`'s PTX inline (`inline_forms.registers`),
    which the interpreter runs as the form's evaluation instead (algebra.md §7.3, row 14105)."""
    return (
        Cell("an NVFP4 launch writes its quantizer's bytes, div.rn.f32 holding them",
             gemm_nvfp4.an_nvfp4_launch_writes_its_quantizers_bytes,
             "sm100", at_run=EXACT_CODES, native={"launch": "nvfp4 quantize", "division": "div.rn.f32"}),)


def _syrk_and_tail_cells():
    return [
        # The family's cells as its own grid states them, each pinned to its GPU (`gpu_flow.cells_of`).
        Cell("an XLA fallback's dense bf16 product holds check 1 against XLA's own dot",
             an_xla_fallbacks_dense_bf16_product_holds_check_1_against_xlas_own_dot, "sm90",
             fault=CUBLAS_BF16, native={"launch": "xla fallback", "pass": "forward"}),
        *(Cell(f"an XLA fallback's {product} tangent sums its terms before rounding",
               functools.partial(TANGENT_SUMS, product),
               "sm90", fault=CUBLAS_BF16, at_run=EXACT_TANGENT,
               native={"launch": "xla fallback", "pass": f"{product} tangent"})
          for product in ("gemm", "gemm_t")),
    ]


TANGENT_SUMS = declared_cells_memory.a_dense_bf16_products_tangent_sums_its_terms_before_rounding
"""The tangent's cancellation check (tests/test_declared_cells_memory.py), run on CUDA's fallback."""

EXACT_TANGENT = "an exact value its run compiles and reads, no check-1 site for a prepare to compile ahead"
"""Why the fallback's tangent cells use `Cell.at_run`: a compile-only prepare's program has no device
to run on (an sm90 prepare's: 'Executable' object has no attribute 'local_devices')."""

EXACT_OVERFLOW = "an exact finite value its run compiles and reads, no check-1 site for a prepare to compile"
"""Why the blockwise FP8 overflow witness runs at its run (`Cell.at_run`): it asserts one exact value of a
native launch, which a compile-only prepare's device cannot run (row 13257)."""


EXACT_CODES = "exact codes its run compiles and reads, no check-1 site for a prepare to compile ahead"
"""Why the encode cells run their programs at run (`Cell.at_run`): each asserts every code bit for bit, a
native launch's, which a compile-only prepare's device cannot run."""

CUBLAS_BF16 = "cuBLASLt's dense bf16 product stored in bf16, which no CPU dot computes"
"""Why the XLA fallback's direct bf16 product stays on the GPU."""


KERNEL_PARTS = 6
"""The kernels flow's parts (`by_turn`): six, so each part's prepare, its native tail and fallback cells
among them, stays within a prepare group's bound beside the join matrix's (rows 12759, 13037)."""

CHAIN_PARTS = 4
"""The GEMM chains flow's parts (`by_turn`), keeping Blackwell block-scaled chain cells balanced across
emulated GPU shards."""

JOIN_PARTS = 2
"""The join matrix's parts (`in_parts_on_its_gpus`), so each part's prepare stays within a prepare group's
bound."""

GEMM_PARTS = 3
"""The GEMM matrix's parts (`in_parts_on_its_gpus`), so each part's cells, their first lifts on an emulated
GPU among them, end within a part's bound."""


def _kernel_cells() -> list[Cell]:
    """The GEMM kernels flow's cells (`gpu_flow.covering`): each kept for a GPU-only fault by name, the fewest
    others covering native axes, the rest the CPU's, interpreted and compile-gated."""
    return covering([
        *_scale_edge_cells(), *_encode_cells(),
        Cell("the blockwise FP8 kernel gradient is on par",
             gemm_blockwise.a_blockwise_kernel_gradient_is_on_par, "sm90", fault="red on the sm90 tier"),
        Cell("the blockwise FP8 kernel gradient's portable arm sums exactly",
             gemm_blockwise.a_blockwise_kernel_gradients_portable_arm_sums_exactly,
             native={"launch": "blockwise portable", "pass": "gradient"}),
        *(Cell(f"the NVFP4 product's packed kernel holds every order: {name}",
               functools.partial(contracts_gemm.test_an_nvfp4_products_kernels_hold_every_order, "packed"),
               name, fault="the NVFP4 packed decode compiled (its traced form, row 3733)",
               native={"launch": "nvfp4 packed"})
          for name in ("sm90", "sm80")),
        *_syrk_and_tail_cells(),
        *(Cell(f"a projection's stored squares are on par: {name} {dtype}",
               functools.partial(gemm_matrix.a_projections_stored_squares_are_on_par, name, dtype), name,
               native={"launch": "stored squares", "dtype": dtype})
          for name, dtype in gemm_matrix.SQUARED),
    ])


@in_parts(*by_turn(KERNEL_PARTS, _kernel_cells), "sm80", "sm90", "sm100", beside=True)
def test_the_gemm_kernels_run_on_this_gpu(part):
    """The GEMM kernels flow (`_kernel_cells`), a part of it each (`KERNEL_PARTS`): its unpinned cells on an
    A100, an H100, a B200 and any GPU, each pinned one on its own."""
    run_cells(parted(_kernel_cells(), part, KERNEL_PARTS))


@in_parts(*by_turn(CHAIN_PARTS, _chain_cells), "sm90", "sm100")
def test_the_gemm_chains_run_on_this_gpu(part):
    """The GEMM chain flow (`_chain_cells`), split across `CHAIN_PARTS` parts so Blackwell block-scaled chain
    checks stay balanced on emulated GPU tiers."""
    run_cells(parted(_chain_cells(), part, CHAIN_PARTS))


@pytest.mark.generations("sm100")
def test_the_blockwise_fp8_recipe_holds_on_blackwell():
    """The blockwise FP8 recipe on Blackwell's block-scaled products holds check 1 in its own GPU cell."""
    run_cells((Cell("the blockwise FP8 recipe on Blackwell's block-scaled products holds check 1",
                    gemm_blockwise.a_blockwise_recipe_on_blackwell_holds_check_1, "sm100",
                    native={"launch": "blockwise fp8 mx", "pass": "training step"}),))


@kernel_matrix.in_parts_on_its_gpus("gemm", GEMM_PARTS)
def test_the_gemm_matrix_holds_on_this_gpu(part):
    """GEMM's check-1 matrix (`gemm_matrix`): Rime's launches' training step on par with the reference
    path's, XLA's ragged dot, every cell on its own GPU, a part of them each (`GEMM_PARTS`)."""
    run_cells(parted(kernel_matrix.cells_on("gemm", "gpu"), part, GEMM_PARTS))


@kernel_matrix.on_its_gpus("nvfp4")
def test_the_nvfp4_matrix_holds_on_this_gpu():
    """The NVFP4 product's check-1 matrix (`nvfp4_matrix`): its training step, the matrix decoded
    in the launch on par with decoded once a call, every cell on its own GPU."""
    run_cells(kernel_matrix.cells_on("nvfp4", "gpu"))


@kernel_matrix.on_its_gpus("prologue_pullback")
def test_the_prologue_pullback_matrix_holds_on_this_gpu():
    """The prologue pullback's check-1 matrix run natively (`prologue_pullback_matrix`), every cell on its own
    GPU: a gated product's pullback through its down projection's prologue on the rows' launch
    on par with XLA's fusion of the same VJP, which only this run checks natively."""
    run_cells(kernel_matrix.cells_on("prologue_pullback", "gpu"))


@kernel_matrix.on_its_gpus("mxfp8")
def test_the_mx_matrix_holds_on_this_gpu():
    """The MXFP8 and NVFP4 block-scaled products' check-1 matrix (`mx_matrix`) against the decoded
    operands' product in XLA: Blackwell's block-scaled MMA and scale loads, and the launch's fp32 sums
    through an epilogue in XLA (`rime_sums`), every cell on its own GPU."""
    run_cells(kernel_matrix.cells_on("mxfp8", "gpu"))


@kernel_matrix.in_parts_on_its_gpus("join", JOIN_PARTS)
def test_the_join_matrix_holds_on_this_gpu(part):
    """The join's check-1 matrix (`join_matrix`): two projections joined, or q, k, v side by side,
    on par with them apart, every cell on its own GPU, a part of them each (`JOIN_PARTS`)."""
    run_cells(parted(kernel_matrix.cells_on("join", "gpu"), part, JOIN_PARTS))


@kernel_matrix.on_its_gpus("blockwise_fp8")
def test_the_blockwise_matrix_holds_on_this_gpu():
    """The blockwise FP8 product's check-1 matrix (`blockwise_matrix`): the step-scaled walk on
    par with the scaled blocks summed in XLA, every cell on its own GPU."""
    run_cells(kernel_matrix.cells_on("blockwise_fp8", "gpu"))


@kernel_matrix.on_its_gpus("low_rank")
def test_the_low_rank_matrix_holds_on_this_gpu():
    """The low-rank adapter's check-1 matrix (`low_rank_matrix`): a LoRA-adapted projection's
    training step, its base product and update fused on par with them apart, every cell on its own GPU."""
    run_cells(kernel_matrix.cells_on("low_rank", "gpu"))


@kernel_matrix.on_its_gpus("linear_ce")
def test_the_linear_ce_matrix_holds_on_this_gpu():
    """The fused linear cross-entropy's check-1 matrix (`linear_ce_matrix`), every cell on its own
    GPU."""
    run_cells(kernel_matrix.cells_on("linear_ce", "gpu"))


@pytest.mark.mesh(devices=2)
@pytest.mark.generations("sm80", "sm90", "sm100")
def test_a_vocabulary_split_linear_ce_loss_holds_on_two_gpus():
    """Two-way FSDP vocabulary-split fused linear cross-entropy on Rime on par with chunked XLA."""
    import linear_ce_matrix

    linear_ce_matrix.a_vocabulary_split_linear_ce_loss_is_on_par()


def test_an_adapted_products_factor_gradients_hold_fp32_under_a_bf16_preset():
    """`low_rank._kept`, against the preset a GPU's dot takes: bf16 rounds `1 + 2**-20` to 1 (row 12394).
    NumPy operands, gradient an arm (`ahead_arm`), so a GPU tier part's prepare compiles it (row 12663)."""
    from dew.nn.kernels.low_rank import low_rank

    rows = np.zeros((8, 16), np.float32)
    rows[0, 0] = 1.0 + 2.0 ** -20
    kernel, a = np.zeros((16, 8), np.float32), np.zeros((16, 4), np.float32)
    b, dy = np.zeros((4, 8), np.float32), np.zeros((8, 8), np.float32)
    b[0, 0] = dy[0, 0] = 1.0

    def factor_gradient(rows, kernel, a, b, dy):
        _, pull = jax.vjp(lambda a_: low_rank(rows, kernel, a_, b, 1.0, out_dtype=jnp.float32,
                                              precision=jax.lax.DotAlgorithmPreset.BF16_BF16_F32), a)
        return pull(dy)[0]

    d_a = ahead_arm(jax.jit(factor_gradient), "an adapted product's factor gradient under a bf16 preset")(
        rows, kernel, a, b, dy)
    want = np.zeros((16, 4), np.float32)
    want[0, 0] = 1.0 + 2.0 ** -20
    np.testing.assert_array_equal(np.asarray(d_a), want)


def test_an_adapted_products_backward_keeps_a_narrow_presets_fp32_products_wide():
    """`_kept`, under F16_F16_F32 as a GPU's dot takes it: not narrowed back to fp16's inf (row 1304).
    NumPy operands, an arm per gradient (`ahead_arm`): a GPU tier's prepare compiles them (row 12664)."""
    from dew.nn.kernels.low_rank import low_rank

    preset = jax.lax.DotAlgorithmPreset.F16_F16_F32
    x = np.zeros((8, 16), np.float16)
    # Every arm computed before any is checked: a GPU tier's prepare computes nothing, so a check between
    # them stops it before the next arm (row 12871).
    gradients = []
    for kernel_entry, a_entry, scale, out_dtype, cotangent in (
            (2.0 ** -10, 0.0, 1.0, np.float32, 2.0 ** 16), (0.0, 2.0 ** -10, 2.0 ** 16, np.float16, 1.0)):
        kernel = np.full((16, 8), kernel_entry, np.float16)
        a = np.full((16, 4), a_entry, np.float16)
        b = np.zeros((4, 8), np.float16)
        b[:, 0] = 1.0 if scale > 1 else 0.0
        dy = np.zeros((8, 8), out_dtype)
        dy[0, 0] = cotangent

        def rows_gradient(rows, kernel, a, b, dy, scale=scale, out_dtype=out_dtype):
            _, pull = jax.vjp(lambda rows: low_rank(rows, kernel, a, b, scale, out_dtype=out_dtype,
                                                    precision=preset), rows)
            return pull(dy)[0]

        label = f"an adapted product's rows gradient into {np.dtype(out_dtype)}"
        gradients.append((scale, out_dtype, ahead_arm(jax.jit(rows_gradient), label)(x, kernel, a, b, dy)))
    for scale, out_dtype, d_x in gradients:
        # Every feature of the cotangent's row 64 (or 256 through the scale), every other row zero: exact.
        want = np.zeros((8, 16), np.float32)
        want[0] = 64.0 * (4.0 if scale > 1 else 1.0)
        np.testing.assert_array_equal(np.asarray(d_x, np.float32), want, err_msg=str(out_dtype))
