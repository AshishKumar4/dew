"""The GEMM template, the Mosaic toolkit and the kernel matrices on GPUs (no unit tests there), in one
process (`gpu_flow`): row 4474, row 4346, row 14105, rows 12721, 12743, rows 8547, 15029, row 1376."""

import functools

import jax
import jax.numpy as jnp
import kernel_matrix
import numpy as np
import pytest
import syrk_matrix
import test_contracts_gemm as contracts_gemm
import test_declared_cells_memory as declared_cells_memory
import test_fed_walks as fed_walks
import test_gemm_blockwise as gemm_blockwise
import test_gemm_gather as gemm_gather
import test_gemm_nvfp4 as gemm_nvfp4
import test_gemm_nvfp4_chain as gemm_nvfp4_chain
import test_gemm_paired as gemm_paired
import test_gemm_tcgen05 as gemm_tcgen05
import test_gemm_template as gemm_template
import test_gemm_widths as gemm_widths
import test_grouped_gemm as grouped_gemm
import test_mosaic_rows as mosaic_rows
import test_mosaic_toolkit as mosaic_toolkit
import test_warpgroup_scan as warpgroup_scan
from arm_store import ShapedAlike
from gpu_flow import Cell, cells_of, covering, in_parts, parted, run_cells
from jax.experimental.pallas import fuser
from kernel_compile import gate_generations
from reference_error import ahead_arm, assert_as_exact
from test_gemm_template import rms_norm as template_rms_norm

from dew.algebra import bits
from dew.nn.kernels import fused_gemm, gemm, generation, grouped_matmul, tuning
from dew.nn.kernels.templates.gemm import converted, tiling
from dew.nn.norms import rms_normalized

pytestmark = pytest.mark.gpu(reason="the GEMM template's and the Mosaic toolkit's kernels, compiled")


def _fused_projection_training():
    """Fused and reference update steps and their draw; the input cotangent exercises both RMS norm paths.
    Reference: the plain program main's GEMM tests take (`test_gemm_template`), outside the template."""
    rows, depth, width = 256, 256, 256
    sizes = (0, 100, 150)
    groups = np.asarray(sizes, np.int32)

    def native(x, params):
        normalized = rms_normalized(x, params["norm"], 1e-6, x.dtype, scale_offset=False,
                                    scale_after_cast=False, fp32_statistics=True, implementation="xla")
        projected = fused_gemm.product(normalized, params["weight"].astype(x.dtype), groups,
                                        out_dtype=jnp.float32)
        return jax.nn.silu(projected + params["bias"]) + x[:, :width].astype(jnp.float32)

    def reference(x, params):
        work = jnp.promote_types(x.dtype, jnp.float32)
        normalized = template_rms_norm(x, params["norm"])
        matrices = params["weight"].astype(x.dtype).astype(work)
        # Rows past the routed ones take no expert: ragged_dot leaves them zero.
        projected = jax.lax.ragged_dot(normalized.astype(work), matrices, groups, preferred_element_type=work)
        return jax.nn.silu(projected + params["bias"]) + x.astype(work)[:, :width]

    def step(forward):
        def update(x, params, targets):
            def loss(x, params):
                values = forward(x, params)
                return jnp.mean(jnp.square(values - targets)), values

            (value, outputs), (dx, gradients) = jax.value_and_grad(
                loss, argnums=(0, 1), has_aux=True)(x, params)
            updated = jax.tree.map(lambda p, g: p - 0.25 * g, params, gradients)
            after = forward(x, updated)
            return value, outputs, dx, gradients, updated, jnp.mean(jnp.square(after - targets))
        return update

    def draw(seed):
        # NumPy's, as a site's draws are: a GPU tier's prepare computes on no device (rows 8505, 8506).
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(rows, depth)).astype(jnp.bfloat16)
        x[:2] = 0
        # Master weights begin at representable operand values; the update itself stays in fp32.
        weight = (rng.normal(size=(len(sizes), depth, width)) / np.sqrt(depth)).astype(jnp.bfloat16)
        params = {"weight": weight.astype(np.float32),
                  "norm": rng.uniform(0.8, 1.2, depth).astype(np.float32),
                  "bias": (rng.normal(size=width) * 0.1).astype(np.float32)}
        return x, params, rng.normal(size=(rows, width)).astype(np.float32)

    return step(fuser.fuse(native)), step(reference), draw


def a_fused_projection_trains_its_producer_and_epilogue():
    native, reference, draw = _fused_projection_training()
    with generation.chosen(gemm_prologue="fused", gemm_epilogue="fused"):
        assert_as_exact(jax.jit(native), jax.jit(reference), draw,
                        "fused projection producer and epilogue update", seeds=8, truth_fn=reference)


def _bf16_normal(rng: np.random.Generator, shape: tuple[int, ...], scale: float = 1.0) -> np.ndarray:
    """Production-width bf16 normal draw, taken in float32: a float64 draw and its rounding took a quarter
    of a GPU tier part's prepare at the Qwen3.5-4B outlier's extents (its sampled frames)."""
    return (rng.standard_normal(shape, dtype=np.float32) * np.float32(scale)).astype(jnp.bfloat16)


def native_hopper_cluster2_balanced_tail_holds_check_1():
    """`Tail` verified nonempty at the Qwen3.5-4B q dX outlier shape (row 10151); its first partials a
    slot a tail tile (`tail.slots`)."""
    _cluster2_tail_holds_check_1(2048, 8192, 2560, transpose_rhs=False, seed=10151, rows_scale=8192 ** -0.5,
                                 label="hopper cluster=2 balanced tail 2048x8192x2560")


def native_hopper_cluster2_multiwave_input_gradient_tail_holds_check_1():
    """`pricing._split_alike` at Qwen3.5-4B's MLP gate width: 480 tiles of 128 x 256 over the GPU's pairs,
    its last wave split alike by its own wave count (row 15736)."""
    _cluster2_tail_holds_check_1(12288, 9216, 2560, transpose_rhs=True, seed=15736, rows_scale=1.0,
                                 label="hopper cluster=2 multi-wave tail 12288x9216x2560")


def _cluster2_tail_holds_check_1(rows: int, depth: int, width: int, *, transpose_rhs: bool, seed: int,
                                 rows_scale: float, label: str) -> None:
    """`grouped_matmul.MosaicGmm`'s Hopper `cluster=2` tail, as exact as XLA's against float64 truth."""
    tile = tiling.Tiles(128, 256, 64, 4, 8, warpgroups=2, cluster=2, family="wgmma")
    launch = grouped_matmul.MosaicGmm()
    bf16 = functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    matrix = (width, depth) if transpose_rhs else (depth, width)
    ba = launch.bind(bf16((rows, depth)), bf16((1, *matrix)), jax.ShapeDtypeStruct((1,), jnp.int32),
                     out_dtype="bfloat16", trans_rhs=transpose_rhs, interpret=False, dense=True)
    target = generation.gpu_target()
    assert launch.legal(ba, tile, target) and launch._tail(ba, tile, target)[1] is not None

    @ShapedAlike
    def draw(seed_offset):
        rng = np.random.default_rng(seed + seed_offset)
        return _bf16_normal(rng, (rows, depth), rows_scale), _bf16_normal(rng, matrix, depth ** -0.5)

    def dew_fn(x, w):
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicGmm: tile}):
            return gemm.gemm(x, w, transpose_rhs=transpose_rhs, out_dtype=jnp.bfloat16)

    def plain(x, w, *, wide=jnp.float32, out=jnp.bfloat16):
        w = w.astype(wide)
        product = jax.lax.dot(x.astype(wide), w.T if transpose_rhs else w, preferred_element_type=wide)
        return product.astype(out)

    assert_as_exact(jax.jit(dew_fn), jax.jit(plain), draw, label, seeds=8,
                    truth_fn=functools.partial(plain, wide=jnp.float64, out=jnp.float64))


def native_hopper_cluster2_balanced_tail_kernel_gradient_holds_check_1():
    """Qwen3.5-4B q outlier, 80 tiles on 66 GH200 pairs: tail first partials a slot a tile (`tail.slots`).
    bf16, as a bf16 model's weights take it: fp32 sums exactly, its tail refused (`BALANCED_TAILS`)."""
    tile = tiling.Tiles(128, 256, 64, 4, 8, warpgroups=2, cluster=2, family="wgmma")
    launch, bf16 = grouped_matmul.MosaicTgmm(), functools.partial(jax.ShapeDtypeStruct, dtype=jnp.bfloat16)
    ba = launch.bind(bf16((8192, 2560)), bf16((8192, 2048)), jax.ShapeDtypeStruct((1,), jnp.int32),
                     out_dtype="bfloat16", interpret=False, dense=True, exact_sums=False)
    target = generation.gpu_target()
    assert launch.legal(ba, tile, target) and launch.balanced(ba, tile, target)

    @ShapedAlike
    def draw(seed):
        rng = np.random.default_rng(29 + seed)
        return _bf16_normal(rng, (8192, 2560), 8192 ** -0.5), _bf16_normal(rng, (8192, 2048))

    def dew_fn(x, dy):
        with generation.chosen(grouped_matmul="mosaic"), tuning.pinned({grouped_matmul.MosaicTgmm: tile}):
            return gemm.gemm_t(x, dy, None, out_dtype=jnp.bfloat16)[0]

    def plain(x, dy, *, wide=jnp.float32, out=jnp.bfloat16):
        return jnp.dot(x.T.astype(wide), dy.astype(wide)).astype(out)

    assert_as_exact(jax.jit(dew_fn), jax.jit(plain), draw, "hopper cluster=2 balanced tail dW 2560x8192x2048",
                    seeds=8, truth_fn=functools.partial(plain, wide=jnp.float64, out=jnp.float64))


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


def _converted_product(name, dtype, orientation, tile):
    """Convert FP8 codes in each stage and compare both orientations against the widened product."""
    def draw(seed):
        rng = np.random.default_rng(seed)
        return (rng.normal(size=(8 if tile.swapped else 72, 200)).astype(dtype),
                rng.normal(size=(136, 200)).astype(dtype))

    def product(kernel, lhs, rhs):
        with generation.chosen(grouped_matmul=kernel):
            return gemm.fp8_codes_product(lhs, rhs, out_dtype=jnp.float32)

    def truth(lhs, rhs):
        return jnp.asarray(lhs, jnp.float64) @ jnp.asarray(rhs, jnp.float64).T

    with generation.routes() as routes, tuning.pinned({converted.MosaicConvertedGmm: tile}):
        assert_as_exact(jax.jit(functools.partial(product, "mosaic")),
                        jax.jit(functools.partial(product, "xla")), draw,
                        f"fp8 codes product {name} {orientation}", seeds=8, truth_fn=truth)
    assert ("grouped_matmul", "mosaic") in {(route.choice, route.kernel) for route in routes}


def _converted_cells() -> tuple[Cell, ...]:
    """The converting FP8 codes product's check 1 on an A100, each format's (row 8548): its first native
    run qualifies the accuracy its receipt's timing rests on."""
    formats = {"e4m3": jnp.float8_e4m3fn, "e5m2": jnp.float8_e5m2}
    orientations = {
        "unswapped": tiling.Tiles(64, 64, 64, 4, 2, family="mma.sync", programs=2),
        "swapped": tiling.Tiles(64, 32, 64, 4, 1, family="mma.sync", programs=2, swapped=True),
    }
    return tuple(Cell(f"an fp8 codes product through the converting template is on par ({name}, {form})",
                      functools.partial(_converted_product, name, dtype, form, tile), "sm80", mosaic=True,
                      native={"launch": "converted fp8 gmm", "format": name, "orientation": form})
                 for name, dtype in formats.items() for form, tile in orientations.items())


def _scale_edge_cells() -> tuple[Cell, ...]:
    """The blockwise FP8 template's finiteness witnesses at large scales (rows 13257, 13291) and its receipt
    cells, each an exact value its run reads through the template's route."""
    return (
        Cell("a blockwise FP8 product at large finite scales is finite",
             gemm_blockwise.a_blockwise_fp8_product_at_large_finite_scales_is_finite, "sm90",
             at_run=EXACT_OVERFLOW, native={"launch": "blockwise fp8 gmm", "pass": "step scaling"}),
        *(Cell(f"a blockwise FP8 receipt cell holds check 1 unnamed ({name})",
               functools.partial(gemm_blockwise.a_receipt_cells_blockwise_product_holds_check_1_unnamed,
                                 name),
               "sm90", mosaic=True, native={"launch": "blockwise fp8 gmm", "pass": f"receipt cell, {name}"})
          for name in gemm_blockwise.RECEIPT_CELLS),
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
             gemm_nvfp4.a_gathered_packed_nvfp4_bank_is_its_values_product, "sm90", mosaic=True,
             at_run=EXACT_OVERFLOW, native={"launch": "nvfp4 packed", "pass": "gathered rows"}),
        Cell("a packed NVFP4 prefill's finish is its products finished apart",
             gemm_nvfp4.a_packed_nvfp4_prefills_finish_is_its_products_finished_apart, "sm90",
             at_run=EXACT_OVERFLOW, native={"launch": "nvfp4 packed", "pass": "native finish"}),
    )


def _chain_cells() -> tuple[Cell, ...]:
    """Compare the fused value and gradients with the projections apart on each recipe's GPU."""
    at_run = "bitwise output and gradient comparisons need the compiled chain and separate projections to run"
    return (
        *(Cell(f"the pair's grouped {recipe} gradient holds check 1 with an empty group",
               functools.partial(gemm_tcgen05.paired_block_gradient_holds_check_1, recipe), "sm100",
               native={"launch": "tcgen05 tcgen05.pair", "format": recipe, "pass": "grouped gradient"})
          for recipe in ("mxfp8", "nvfp4", "nvfp4_sliced")),
        *(Cell(f"a blockwise GELU chain on {chip} holds Check 1 with exact gradients: {rows} rows",
               functools.partial(gemm_blockwise.a_blockwise_chain_is_its_two_projections_apart, rows,
                                 interpret=False, chip=chip), chip,
               native={"launch": "blockwise fp8 chain", "epilogue": "codes and scales",
                       "rows": "whole row tiles" if rows == 256 else "a partial last share"})
          for chip, rows in (("sm90", 256), ("sm90", 384), ("sm100", 384))),
        Cell("the blockwise FP8 recipe on Blackwell's block-scaled products holds check 1",
             gemm_blockwise.a_blockwise_recipe_on_blackwell_holds_check_1, "sm100",
             native={"launch": "blockwise fp8 mx", "pass": "training step"}),
        *(Cell(f"a quantizing epilogue rounds before subtraction on {gpu}",
               functools.partial(gemm_blockwise.a_quantizing_epilogue_rounds_before_subtraction, gpu), gpu,
               at_run=EXACT_CODES, fault="the compiled epilogue can contract its activation's multiply-add")
          for gpu in ("sm90", "sm100")),
        *(Cell(f"a {recipe} chain is its projections apart: {'gated' if gated else 'ungated'}",
               functools.partial(gemm_nvfp4_chain.a_block_scaled_chain_is_its_projections_apart, recipe,
                                 gated, interpret=False),
               "sm100", at_run=at_run, native={"launch": f"{recipe} chain", "epilogue": "codes and scales",
                                               "activation": "swiglu" if gated else "gelu"})
          for recipe in ("mxfp8", "nvfp4", "blockwise_fp8") for gated in (False, True)),
    )


def _encode_cells() -> tuple[Cell, ...]:
    """The quantize epilogue's FP8 encodes: `bits.encode_form`'s PTX inline (`inline_forms.registers`),
    which the interpreter runs as the form's evaluation instead (algebra.md §7.3, row 14105)."""
    return (
        *(Cell(f"the quantize epilogue's {name} encode is bits.encoded's on {gpu}",
               functools.partial(gemm_nvfp4.the_quantize_epilogue_encodes_as_bits_encoded, minifloat), gpu,
               mosaic=gpu == "sm80", fault=INLINE_ENCODE, at_run=EXACT_CODES)
          for gpu in ("sm90", "sm80") for name, minifloat in (("E4M3", bits.E4M3), ("E5M2", bits.E5M2))),
        Cell("an NVFP4 launch writes its quantizer's bytes, div.rn.f32 holding them",
             functools.partial(gemm_nvfp4.an_nvfp4_launch_writes_its_quantizers_bytes, interpret=False),
             "sm90", at_run=EXACT_CODES, native={"launch": "nvfp4 quantize", "division": "div.rn.f32"}))


def _syrk_and_tail_cells():
    return [
        # The family's cells as its own grid states them, each pinned to its GPU (`gpu_flow.cells_of`).
        *cells_of(syrk_matrix.a_symmetric_product_is_on_par,
                  native=lambda case: {"launch": "syrk", "form": case[1]},
                  fault=lambda case: ("native SYRK upper-triangle mirror store (row 11941)"
                                      if case[1] == "gram" else None)),
        Cell("an XLA fallback's dense bf16 product holds check 1 against XLA's own dot",
             an_xla_fallbacks_dense_bf16_product_holds_check_1_against_xlas_own_dot, "sm90",
             fault=CUBLAS_BF16, native={"launch": "xla fallback", "pass": "forward"}),
        *(Cell(f"an XLA fallback's {product} tangent sums its terms before rounding",
               functools.partial(TANGENT_SUMS, product),
               "sm90", fault=CUBLAS_BF16, at_run=EXACT_TANGENT,
               native={"launch": "xla fallback", "pass": f"{product} tangent"})
          for product in ("gemm", "gemm_t")),
        Cell("native Hopper cluster=2 balanced tail holds check 1",
             native_hopper_cluster2_balanced_tail_holds_check_1, "sm90", fault=BALANCED_TAIL,
             native={"launch": "cluster2 tail", "pass": "forward"}),
        Cell("native Hopper cluster=2 multi-wave input gradient's tail holds check 1",
             native_hopper_cluster2_multiwave_input_gradient_tail_holds_check_1, "sm90", fault=BALANCED_TAIL,
             native={"launch": "cluster2 tail", "pass": "input gradient"}),
        Cell("native Hopper cluster=2 balanced tail's kernel gradient holds check 1",
             native_hopper_cluster2_balanced_tail_kernel_gradient_holds_check_1, "sm90", fault=BALANCED_TAIL,
             native={"launch": "cluster2 tail", "pass": "kernel gradient"}),
    ]


PARTIAL_TILE = "a TMA copy of a partial tile, which reads zeros and clips stores where the interpreter pads"
"""Why a width no tile divides stays on the GPU."""

RING = "a ring's asynchronous slots, which the interpreter walks in one order"
"""Why the toolkit's rings stay on the GPU."""

SHARED = "a collective cp.async pipeline's meets, which the interpreter takes as no-ops (row 5272)"

MMA_SYNC = "mma.sync's products, which the interpreter sums by a dot (`mosaic_sm80.MmaIssuer.products`)"

CONVERTED = ("a quantized stage's conversion in registers (its cvt, its packed int8 assembly), which the "
             "interpreter computes in fp32 (row 8549)")
"""Why two mma.sync consumers' shared walk stays on an A100 (row 12652)."""

CLUSTER = "a cluster's multicast of a shared block, which the interpreter loads whole in each program"
"""Why a pair of multiprocessors' cooperative tile stays on the GPU."""

TANGENT_SUMS = declared_cells_memory.a_dense_bf16_products_tangent_sums_its_terms_before_rounding
"""The tangent's cancellation check (tests/test_declared_cells_memory.py), run on CUDA's fallback."""

EXACT_TANGENT = "an exact value its run compiles and reads, no check-1 site for a prepare to compile ahead"
"""Why the fallback's tangent cells use `Cell.at_run`: a compile-only prepare's program has no device
to run on (an sm90 prepare's: 'Executable' object has no attribute 'local_devices')."""

EXACT_OVERFLOW = "an exact finite value its run compiles and reads, no check-1 site for a prepare to compile"
"""Why the blockwise FP8 overflow witness runs at its run (`Cell.at_run`): it asserts one exact value of a
native launch, which a compile-only prepare's device cannot run (row 13257)."""

INLINE_ENCODE = "an encode's PTX inline in a compiled epilogue, which the interpreter runs as its evaluation"
"""Why the quantize epilogue's encode cells stay on the GPU (`_encode_cells`, row 14105)."""

EXACT_CODES = "exact codes its run compiles and reads, no check-1 site for a prepare to compile ahead"
"""Why the encode cells run their programs at run (`Cell.at_run`): each asserts every code bit for bit, a
native launch's, which a compile-only prepare's device cannot run."""

CUBLAS_BF16 = "cuBLASLt's dense bf16 product stored in bf16, which no CPU dot computes"
"""Why the XLA fallback's direct bf16 product stays on the GPU."""

SPLIT_FRAGMENTS = ("a row's sums over blocks splitting its accumulator's fragments, read from the slices "
                   "they touch, which the interpreter sums over its columns")
"""A summed output's blocks of no whole fragments (`quantized.block_spans`), a register layout's own."""

BALANCED_TAIL = "a balanced tail's partials fixed up across programs, which the interpreter runs in one order"
"""Why a dense kernel gradient's balanced tail stays on the GPU."""

A100_BALANCED_TAILS = ((320, 192, 1408, (64, 128, 64, 3, 2)), (320, 384, 704, (128, 64, 64, 3, 4)))
"""`MosaicTgmm.balanced`: dense bf16 kernel gradients on one-consumer mma.sync tiles whose tail
an 8-multiprocessor A100 balances at two programs each; 128 x 128 holds no merge (280 registers)."""


def _toolkit_cells() -> list[Cell]:
    """The toolkit's rings and walks on the GPUs whose waits the interpreter takes as no-ops;
    and the products and conversions the interpreter computes by a dot and in fp32."""
    return [
        *(Cell(f"a ring streams tiles of their own trip counts: {consumers} consumers",
               functools.partial(mosaic_toolkit.a_ring_streams_tiles_of_their_own_trip_counts_on_an_h100,
                                 consumers), "sm90", fault=RING)
          for consumers in (1, 2)),
        *(Cell(f"two consumers take their tiles in turn: {case}",
               functools.partial(mosaic_toolkit.two_consumers_take_their_tiles_in_turn_on_an_h100, case),
               "sm90", fault="ping-pong's turns on named barriers, a hang or a tile taken out of turn")
          for case in mosaic_toolkit.TURNED),
        Cell("two consumers exchange a block on named barriers",
             mosaic_toolkit.two_consumers_exchange_a_block_on_an_h100, "sm90",
             fault="an exchange's named barriers, a hang or a share read across steps"),
        *(Cell(f"a row reduced over a CTA pair maps both halves by the whole row's total: {name}",
               mosaic_rows.a_row_reduced_over_a_pair_maps_both_halves_by_the_whole_rows_total, name,
               mosaic=True, at_run=EXACT_TANGENT,
               fault="a pair's exchange through distributed shared memory: a hang, a half mapped by its sum")
          for name in ("sm90", "sm100")),
        Cell("a claimed dense product stores each tile its programs claim",
             gemm_tcgen05.a_claimed_dense_product_stores_each_tile_its_programs_claim_on_a_b200, "sm100",
             mosaic=True, at_run=EXACT_TANGENT,
             fault="a claim from the cluster launch control: a tile skipped, stored twice, a hang"),
        *(Cell(f"every warpgroup read lands its products: {path}",
               functools.partial(mosaic_toolkit.every_warpgroup_read_lands_its_products_on_an_h100, path),
               "sm90", fault="ptxas's fold of a read path's sign op (row 4346)")
          for path in mosaic_toolkit.READS),
        *(Cell(f"consumers feeding their own ring split a step: {consumers} consumers from {lo}",
               functools.partial(fed_walks.consumers_feeding_their_own_ring_split_a_step_on_an_h100,
                                 consumers, lo), "sm90", fault=RING)
          for consumers, lo in ((1, 0), (2, 0), (2, 3))),
        *(Cell(f"consumers sharing one cp.async pipeline: {consumers} consumers{', split' * split}",
               functools.partial(fed_walks.consumers_sharing_one_pipeline_on_an_a100, consumers, split),
               # Its cp.async copies, which Mosaic GPU lowers for the process's own device and refuses on a
               # GPU copying by TMA (`lowers_as`; an sm90 prepare's).
               "sm80", mosaic=True, fault=SHARED)
          for consumers, split in ((1, False), (2, False), (2, True))),
        *(Cell(f"an accumulator feeds the next product: {rows} rows, {m_warps} warps",
               functools.partial(mosaic_toolkit.an_accumulator_feeds_the_next_product_on_a_gpu, rows,
                                 m_warps),
               "sm80", fault=MMA_SYNC)
          for rows, m_warps in mosaic_toolkit.CHAINED),
        *(Cell(f"mma.sync products within a row bound: {m_warps} warps",
               functools.partial(mosaic_toolkit.mma_sync_products_within_a_row_bound_on_a_gpu, m_warps),
               "sm80", fault=MMA_SYNC)
          for m_warps in mosaic_toolkit.BOUND_WARPS),
        *(Cell(f"a quantized stage converts natively: {name}, {jnp.dtype(dtype).name}, scaled {scaled}",
               functools.partial(mosaic_toolkit.a_quantized_stage_converts_natively, name, dtype, scaled),
               name, fault=CONVERTED)
          for name in gate_generations() for dtype in mosaic_toolkit.QUANTIZED for scaled in (True, False)),
    ]


KERNEL_PARTS = 6
"""The kernels flow's parts (`in_parts`): six, so each part's prepare, its native tail and fallback cells
among them, stays within a prepare group's bound beside the join matrix's (rows 12759, 13037)."""

JOIN_PARTS = 2
"""The join matrix's parts (`in_parts`), so each part's prepare stays within a prepare group's bound."""


@in_parts(KERNEL_PARTS)
def test_the_gemm_kernels_run_on_this_gpu(part):
    """`gpu_flow.covering`: each kept for a GPU-only fault by name, the fewest others covering native axes,
    the rest the CPU's, interpreted and compile-gated; failures raised together; `_toolkit_cells` apart."""
    run_cells(parted(covering([
        Cell("a fused projection trains its producer and epilogue",
             a_fused_projection_trains_its_producer_and_epilogue, "sm90",
             native={"launch": "fused prologue and epilogue", "pass": "training"}),
        *_cutlass_cells(),
        *(Cell(f"the template sums 16-bit products into fp32 as exactly as XLA: depth {depth}",
               functools.partial(grouped_gemm.the_template_sums_16_bit_products_into_fp32_as_exactly_as_xla,
                                 depth),
               # Its depth native: the tensor cores' own fp32 sums over the contraction, the claim.
               native={"launch": "grouped", "pass": "forward", "dtype": "16-bit", "depth": str(depth)})
          for depth in (128, 512)),
        Cell("the template takes a gpt-oss width as exactly as XLA",
             grouped_gemm.the_template_takes_a_gpt_oss_width_as_exactly_as_xla, fault=PARTIAL_TILE),
        Cell("the template runs widths no tile divides",
             functools.partial(gemm_widths.unaligned_widths_run_on_the_template, gemm_widths.WIDTHS,
                               interpret=False), fault=PARTIAL_TILE),
        *(Cell(f"a dense product's row sums over 24-column blocks hold check 1 on {name}",
               functools.partial(gemm_template.a_dense_products_row_sums_hold_check_1, "mosaic", 24, name),
               name, fault=SPLIT_FRAGMENTS) for name in ("sm90", "sm100")),
        *(Cell(f"a pair's cooperative tile holds check 1 with its hooks: {case}",
               functools.partial(gemm_template.a_cooperative_tile_holds_check_1_with_its_hooks, case,
                                 gemm_template.PAIRED), "sm90", fault=CLUSTER)
          for case in ("scaled", "row scaled")),
        *(Cell(f"a dense kernel gradient's balanced tail holds check 1: {rows}x{depth}x{width} into "
               f"{jnp.dtype(dtype).name}",
               functools.partial(gemm_template.a_dense_kernel_gradients_balanced_tail_holds_check_1, rows,
                                 depth, width, dtype), "sm90", fault=BALANCED_TAIL)
          for rows, depth, width, dtype in gemm_template.BALANCED_TAILS),
        *(Cell(f"an A100's dense kernel gradient's balanced tail holds check 1: {rows}x{depth}x{width}",
               functools.partial(gemm_template.a_dense_kernel_gradients_balanced_tail_holds_check_1, rows,
                                 depth, width, jnp.bfloat16, "sm80",
                                 tiling.Tiles(*tile, warpgroups=1, cluster=1, family="mma.sync", programs=2)),
               # An A100's cp.async pipelines, which a GPU copying by TMA lowers as another kernel and refuses
               # (`lowers_as`; main's GH200 tier, rows 13127, 13129, 13130).
               "sm80", mosaic=True, fault=BALANCED_TAIL)
          for rows, depth, width, tile in A100_BALANCED_TAILS),
        *(Cell(f"a chained input gradient holds check 1: {case}",
               functools.partial(gemm_paired.a_chained_input_gradient_holds_check_1, case), name,
               native={"launch": "chained", "generation": name, "case": case})
          for name in ("sm90", "sm100") for case in gemm_paired.CHAINED_CASES),
        *(Cell("a chained input gradient's overflowing sum is walked again",
               gemm_paired.a_chained_input_gradient_is_as_finite_as_its_products_sum, name,
               native={"launch": "chained", "generation": name, "case": "overflow"})
          for name in ("sm90", "sm100")),
        *_scale_edge_cells(), *_encode_cells(),
        *_converted_cells(),
        Cell("the blockwise FP8 kernel gradient is on par",
             gemm_blockwise.a_blockwise_kernel_gradient_is_on_par, "sm90", fault="red on the sm90 tier"),
        Cell("the blockwise FP8 kernel gradient's portable arm sums exactly",
             gemm_blockwise.a_blockwise_kernel_gradients_portable_arm_sums_exactly,
             native={"launch": "blockwise portable", "pass": "gradient"}),
        *(Cell(f"a gathered grouped product is on par{': paired and scattered' if paired else ''}",
               functools.partial(gemm_gather.a_gathered_product_is_on_par, paired=paired, scattered=paired),
               "sm90", fault="red on the sm90 tier")
          for paired in (False, True)),
        *(Cell(f"a gathered kernel gradient is its gathered rows' gradient: {splits} splits",
               functools.partial(gemm_gather.a_gathered_kernel_gradient_is_its_gathered_rows_gradient,
                                 splits=splits), "sm90",
               fault="a cross-CTA partial combine, whose order the interpreter fixes" if splits > 1 else None,
               native={"launch": "gathered", "pass": "gradient"})
          for splits in (1, 2)),
        Cell("a Blackwell's gathered product is its gathered rows' product",
             gemm_gather.a_blackwells_gathered_product_is_its_gathered_rows_product, "sm100",
             native={"launch": "gathered", "pass": "forward"}),
        Cell("a Blackwell's gathered ring reads a strided table's entries",
             gemm_gather.a_gathered_ring_reads_a_strided_tables_entries, "sm100",
             native={"launch": "gathered", "pass": "strided table"}),
        *(Cell(f"CUTLASS runs a mapped projection as exactly as XLA where chosen: "
               f"{'shared' if shared else 'mapped'} matrices",
               functools.partial(grouped_gemm.cutlass_runs_a_mapped_projection_as_exactly_as_xla_where_chosen,
                                 shared), native={"launch": "cutlass", "groups": "mapped",
                                                  "matrices": "shared" if shared else "mapped"})
          for shared in (False, True)),
        *_toolkit_cells(),
        Cell("the shared GEMM mainloop runs on Blackwell's tcgen05",
             gemm_tcgen05.the_shared_mainloop_runs_exactly_on_blackwell, "sm100",
             native={"launch": "tcgen05 mainloop"}),
        *(Cell(f"tcgen05's epilogues hold check 1: {case} at {tiles.family} {tiles.block_n}x{tiles.stages}"
               f"{', one turn' * (tiles.turns == 1)}",
               functools.partial(gemm_tcgen05.tcgen05s_epilogues_hold_check_1_on_blackwell, case, tiles),
               "sm100", native={"launch": f"tcgen05 {tiles.family}", "epilogue": case,
                                "turns": str(gemm_tcgen05.held_turns(tiles))})
          for tiles in (*gemm_tcgen05.TILES, gemm_tcgen05.ONE_TURN, gemm_tcgen05.PAIRED)
          for case in gemm_tcgen05.EPILOGUES),
        *(Cell(f"a pair's dense kernel gradient holds check 1 into {name}, k_major={k_major}",
               functools.partial(gemm_tcgen05.pairs_dense_kernel_gradient_holds_check_1_on_blackwell, dtype,
                                 k_major),
               "sm100", native={"launch": "tcgen05 tcgen05.pair", "kernel gradient": name,
                                "k_major": k_major})
          for name, dtype in (("float32", jnp.float32), ("bfloat16", jnp.bfloat16))
          for k_major in (False, True)),
        *(Cell(f"the pair's MXFP8 product holds check 1 against its decoded operands at {name}",
               functools.partial(gemm_tcgen05.mxfp8_pair_holds_check_1_on_blackwell, tile), "sm100",
               fault="the pair's collective scale copies, its rows' scales split and its matrix's "
                     "replicated, a slot of two tiles of rows sliced whole",
               native={"launch": "tcgen05 tcgen05.pair", "format": "mxfp8", "tile": name})
          for name, tile in gemm_tcgen05.MX_PAIRS.items()),
        *_chain_cells(),
        *(Cell(f"a pair's partial extents hold check 1: {rows}x{depth}x{width}{' transposed' * transposed}",
               functools.partial(gemm_tcgen05.a_pairs_partial_extents_hold_check_1_on_blackwell, rows, depth,
                                 width, transposed), "sm100", native={"launch": "tcgen05 pair partial"})
          for rows, depth, width, transposed in gemm_tcgen05.PARTIALS),
        *(Cell(f"the NVFP4 product's packed kernel holds every order: {name}",
               functools.partial(contracts_gemm.test_an_nvfp4_products_kernels_hold_every_order, "packed"),
               name, fault="the NVFP4 packed decode compiled (its traced form, row 3733)",
               native={"launch": "nvfp4 packed"})
          for name in ("sm90", "sm80")),
        *_syrk_and_tail_cells(),
        *(Cell(f"the warpgroup scan walks the recurrence: {positions} positions"
               f"{' reversed' if reverse else ''}{' exclusive' if exclusive else ''}",
               functools.partial(warpgroup_scan.the_scan_walks_the_recurrence_on_this_gpu, positions, reverse,
                                 exclusive),
               native={"launch": "warpgroup scan", "reverse": str(reverse), "exclusive": str(exclusive)})
          for positions in warpgroup_scan.POSITIONS for reverse in (False, True)
          for exclusive in (False, True)),
    ]), part, KERNEL_PARTS))


def _cutlass_cells() -> tuple:
    """The GPU flow's CUTLASS cells, CUTLASS's launches against XLA's; stack and prologue at ragged alone:
    every sizing takes the same stack slice (row 4074) and prologue, whose sizings plain cells cover."""
    return tuple(
        Cell(f"CUTLASS runs the projection as exactly as XLA where chosen: {sizes}"
             + (", a stack's layer" if stacked else "") + (", its rows scaled" if prologued else ""),
             functools.partial(grouped_gemm.cutlass_runs_the_projection_as_exactly_as_xla_where_chosen,
                               sizes, stacked, prologued),
             fault=("CUTLASS's launches, which no CPU runs"
                    if sizes == "ragged" and not (stacked or prologued) else None),
             native={"launch": "cutlass", "groups": sizes, "stacked": stacked, "prologued": prologued})
        for sizes in grouped_gemm.SIZES if any(grouped_gemm.SIZES[sizes])
        for stacked, prologued in ((False, False), (True, False), (False, True))
        if sizes == "ragged" or not (stacked or prologued))


def test_the_gemm_matrix_holds_on_this_gpu():
    """GEMM's check-1 matrix: template route's training step vs the reference path, XLA's ragged dot.
    Cells with a GPU-only red seeded, each on its own GPU; rest on CPU."""
    run_cells(kernel_matrix.seeded_cells("gemm"))


def test_the_fused_gemm_matrix_holds_on_this_gpu():
    """Check-1 matrix: producer and consumers fused into the template's stages
    vs XLA's; a GPU-only red seeded per case, each cell on its own GPU, other pairs the CPU's."""
    run_cells(kernel_matrix.seeded_cells("fused_gemm"))


def test_the_nvfp4_matrix_holds_on_this_gpu():
    """Seeded cells: check-1 training step, matrix decoded in mainloop vs once a call;
    a GPU-only red seeded at each case, each cell on its own GPU; the other pairs are the CPU's."""
    run_cells(kernel_matrix.seeded_cells("nvfp4"))


@pytest.mark.generations("sm80", "sm90")
def test_the_prologue_pullback_matrix_holds_on_this_gpu():
    """The prologue pullback's check-1 matrix run natively (`prologue_pullback_matrix`), each cell of this
    GPU's generation: a gated product's pullback through its down projection's prologue on the rows' launch
    on par with XLA's fusion of the same VJP, which only this run checks natively."""
    run_cells(cells_of(kernel_matrix.check("prologue_pullback")))


def test_the_mx_matrix_holds_on_this_gpu():
    """Check-1 matrix: the template's MXFP8 and NVFP4 products against decoded operands' product in XLA;
    Blackwell's block-scaled MMA and scale loads, which no interpreter runs, though no red seeded them."""
    run_cells(covering(cells_of(
        kernel_matrix.check("mxfp8"),
        native=lambda case: dict(zip(("format", "out_dtype"), (case[1], case[4]), strict=True)))))


@in_parts(JOIN_PARTS)
def test_the_join_matrix_holds_on_this_gpu(part):
    """tests/join_matrix.py check-1: two projections joined, or q, k, v side by side, matching them apart.
    Hopper's side-by-side forward and chained input gradient use warpgroup MMA, only interpreted on CPU: a
    covering of each GPU's joins, their activations and dtypes, the bias and gate hooks the CPU's."""
    run_cells(parted(covering(cells_of(
        kernel_matrix.check("join"),
        native=lambda case: {"join": case[1], "activation": case[2], "dtype": case[5]})), part, JOIN_PARTS))


def test_the_blockwise_matrix_holds_on_this_gpu():
    """Seeded cells, check 1: the template's step-scaled walk against the scaled blocks
    summed in XLA, seeded where only the GPU went red, each cell on its own GPU; other pairs the CPU's."""
    run_cells(kernel_matrix.seeded_cells("blockwise_fp8"))


def test_the_low_rank_matrix_holds_on_this_gpu():
    """Seeded cells check-1: a LoRA-adapted projection's training step, base product and
    update fused vs apart; seeded GPU-only red per case, each cell on its own GPU; other pairs on CPU."""
    run_cells(kernel_matrix.seeded_cells("low_rank"))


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
