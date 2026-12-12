"""GPU-only attention flows (`gpu_flow`): fused library routes, Mosaic template H100/B200 covering cells,
seeded kernel/decode matrices, and GPU-specific numerical regression checks."""

import dataclasses
import functools

import attention_inplace_operands as inplace
import jax
import jax.numpy as jnp
import kernel_matrix
import pytest
import test_algebra_recognize as recognize_tests
import test_attention_masked_rows as masked_rows
import test_attention_mosaic as mosaic
import test_attention_route as route
import test_decode_attention as decode
import test_kernels as kernels
import test_local_attention as local
import test_merged
from generation_support import here
from gpu_flow import BF16_PRODUCTS, Cell, cells_of, covering, in_parts, parted, run_cells, when
from reference_error import assert_as_exact

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels.generation import bf16_dot_runs

pytestmark = pytest.mark.gpu(reason="each route's GPU kernel: Triton, Mosaic, flash and the band")

EXACT_NAN_ROWS = "exact NaN rows its run compiles and reads, no check-1 site for a prepare to compile ahead"
FORWARD_MODE_ORDERS = "retained jits traced outside and inside forward mode in turn, in each order"
UNEVEN_WALKS = ("cross-causal-lengths-starts", "causal-chunk")
ROW_WALK = "lengths-starts"
TRANSCENDENTAL = "softcap"
FUSED_PARTS = 2
MOSAIC_PARTS = 8


def _dtype(dtype) -> str:
    return jnp.dtype(dtype).name


def test_the_fused_attention_routes_run_on_this_gpu(without_deterministic_ops):
    """Fused GPU attention routes (Flash cache documents, windowed bf16 band, cuDNN recognizer cells)."""
    run_cells([
        *(Cell(f"flash reads a cache call's documents as exactly as jax.nn reads its mask: window {window}",
               functools.partial(
                   decode.flash_reads_a_cache_calls_documents_as_exactly_as_jax_nn_reads_its_mask,
                                 without_deterministic_ops, window))
          for window in (None, 4)),
        Cell("packed windowed bf16 attention runs its band on par",
             when(bf16_dot_runs(), BF16_PRODUCTS, functools.partial(
                 local.packed_windowed_bf16_attention_runs_its_band_on_par, without_deterministic_ops))),
        Cell("a plain program's row of no mass is left off cuDNN",
             when(bf16_dot_runs(), BF16_PRODUCTS,
                  recognize_tests.a_plain_programs_row_of_no_mass_is_left_off_cudnn),
             at_run=EXACT_NAN_ROWS),
        Cell("a plain program's forward-mode attention on cuDNN is on par",
             when(bf16_dot_runs(), BF16_PRODUCTS,
                  recognize_tests.a_plain_programs_forward_mode_attention_on_cudnn_is_on_par),
             at_run=FORWARD_MODE_ORDERS),
    ])


def mosaic_cells() -> list[Cell]:
    """Mosaic template GPU cells (`gpu_flow.covering`); new cells append at end to preserve part indices."""
    forward = {"pass": "forward", "launch": "forward"}
    return [
        *cells_of(mosaic.the_natural_forward_is_on_par_on_an_h100, "sm90",
                  native=lambda call, dtype: {**forward, "dtype": _dtype(dtype), "logits": "natural"}),
        *cells_of(mosaic.the_forward_is_on_par_over_every_call_form_on_an_h100, "sm90",
                  native=lambda form: {**forward, "dtype": "bfloat16", "logits": "fold"},
                  fault=lambda form: ("uneven walks" if form in UNEVEN_WALKS
                                      else "row walk" if form == ROW_WALK else None)),
        *cells_of(mosaic.the_forward_is_on_par_at_head_widths_on_an_h100, "sm90",
                  native=lambda width, value_width: {**forward, "dtype": "bfloat16", "logits": "fold"}),
        *cells_of(mosaic.the_forward_is_on_par_under_every_hook_on_an_h100, "sm90",
                  native=lambda hooks, dtype, natural: {**forward, "dtype": _dtype(dtype),
                                                        "logits": "natural" if natural else "fold"},
                  fault=lambda hooks, dtype, natural: (
                      "approximate tanh" if hooks == TRANSCENDENTAL and _dtype(dtype) == "bfloat16"
                      and not natural else None)),
        *cells_of(mosaic.the_backward_is_on_par_at_head_widths_on_an_h100, "sm90",
                  native=lambda width, value_width: {"pass": "backward", "launch": "default",
                                                     "dtype": "bfloat16", "logits": "fold"}),
        *cells_of(mosaic.the_backward_is_on_par_over_every_call_form_on_an_h100, "sm90",
                  native=lambda case, form: {"pass": "backward", "launch": form, "dtype": "bfloat16",
                                             "logits": "natural" if form == "accurate" else "fold"},
                  fault=lambda case, form: (
                      "uneven walks" if case in UNEVEN_WALKS
                      else "row walk" if case == ROW_WALK and form == "default" else None)),
        *cells_of(mosaic.the_backward_is_on_par_under_every_score_hook_on_an_h100, "sm90",
                  native=lambda hooks, form: {"pass": "backward", "launch": form, "dtype": "bfloat16",
                                              "logits": "natural" if form == "accurate" else "fold"},
                  fault=lambda hooks, form: "approximate tanh" if hooks == TRANSCENDENTAL else None),
        *cells_of(mosaic.a_call_over_runs_is_on_par_on_an_h100, "sm90",
                  native=lambda case, form: {"pass": "forward" if form == "forward" else "backward",
                                             "launch": form, "dtype": "bfloat16",
                                             "logits": "natural" if form == "accurate" else "fold"}),
        *cells_of(mosaic.a_causal_backward_of_more_keys_than_queries_is_on_par_on_an_h100, "sm90",
                  native=lambda: {"pass": "backward", "launch": "default", "dtype": "bfloat16",
                                  "logits": "fold"}),
        *cells_of(route.an_fp16_call_on_an_h100_is_on_par, "sm90",
                  native=lambda case: {"pass": "backward", "launch": "route", "dtype": "float16",
                                       "logits": "fold", "hooks": case}),
        *cells_of(route.a_long_sequence_is_on_par_with_the_reference_path,
                  native=lambda length, dtype: {"pass": "backward", "launch": "route", "dtype": _dtype(dtype),
                                                "logits": "fold", "length": str(length)}),
        *cells_of(inplace.a_routes_one_launch_backward_is_on_par_on_an_h100, "sm90",
                  fault=lambda name, causal: "red at 475913063 (its float64 truth's float32 product)"),
        *cells_of(inplace.a_span_calls_one_launch_is_on_par_on_an_h100, "sm90",
                  fault=lambda name: "row 3171's packed windowed call, its dK and dV wrong and unrepeatable "
                                     "on an H100 before row 3180"),
        *cells_of(mosaic.the_forward_runs_back_to_back_at_128_key_tiles_on_a_b200, "sm100",
                  fault=lambda: "row 5671's wedge: a consumer's tensor-core barrier committed again before "
                                "a lagging warp saw its phase"),
        *(dataclasses.replace(cell, mosaic=True)
          for cell in cells_of(_mma_sync_fused_32x32_backward_is_on_par_on_an_a100, "sm80",
                               fault=lambda: "row 5272 / 11964: 32x32 mma.sync fused backward native "
                                             "qualification at width 128")),
        *cells_of(_flash_inference_forward_is_on_par_on_an_a100, "sm80",
                  fault=lambda: "rows 13288 / 13319: FlashAttention-2's forward, flash_inference's "
                                "undifferentiated arm, native at the A100 cell's shape"),
        *(cell for generation_name in ("sm80", "sm86", "sm89", "sm120")
          for cell in cells_of(_an_inference_forward_256_wide_walks_once_on_par, generation_name,
                               fault=lambda: "rows 14113 / 6216: the inference forward 256 wide in one "
                                             "launch over every value column, native")),
        *(cell for generation_name in ("sm86", "sm89", "sm120")
          for cell in cells_of(_a_backward_256_wide_of_one_stage_on_par, generation_name,
                               fault=lambda: "row 14113: the backward 256 wide at one stage on a 99 KB "
                                             "block, native")),
        *cells_of(_a_documents_shared_keys_producer_backward_is_on_par_on_an_h100, "sm90",
                  fault=lambda: "row 15735: shared-keys dedicated-producer backward with split-score "
                                "overlap over fully visible and mixed packed-document tiles, native"),
    ]


def _mma_sync_fused_32x32_backward_is_on_par_on_an_a100():
    from dew.nn.kernels.templates import attention_mosaic

    pin = attention_mosaic.BackwardTiles(32, 32, 2, 1, fused=True, family="mma.sync")
    mosaic._check_backward("causal", (1, 128, 4, 2), (("sm80", pin),), interpret=False)


def _an_inference_forward_256_wide_walks_once_on_par():
    mosaic._check_forward("causal", jnp.bfloat16, (1, 512, 4, 2), natural=False, interpret=False, width=256,
                          value_width=256)


def _a_backward_256_wide_of_one_stage_on_par():
    mosaic._check_backward("causal", (1, 512, 4, 2), ((here(), None),), width=256, interpret=False)


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def _a_gated_call_256_wide_whole_on_par_on_a_b200(backward):
    from dew.nn.kernels.templates import attention as template, attention_route

    spans = template.spans(1024, 1024, 1, causal=True)
    shape = (1, 1024, 4, 1)
    if not backward:
        mosaic._check_spans("causal", spans, shape, interpret=False, gate=True, width=256)
        return
    draw = mosaic._drawn(shape, jnp.bfloat16, width=256, gate=True)
    assert_as_exact(jax.jit(mosaic.gated_step(attention_route.attend, spans)),
                    jax.jit(mosaic.gated_step(template.reference, spans)), draw,
                    "gated width-256 output and pullback", seeds=mosaic.SEEDS)


def _a_documents_shared_keys_producer_backward_is_on_par_on_an_h100():
    from attention_matrix import operands
    from reference_error import assert_as_exact

    from dew.nn.kernels import tuning
    from dew.nn.kernels.templates import attention_mosaic

    width = 256
    step, keep = inplace._spanned(width, "template")
    config = attention_mosaic.BackwardTiles(64, 64, 2, 2, fused=True, family="wgmma", shared_keys=True)

    def ours(*step_operands):
        with tuning.pinned({attention_mosaic.MosaicBackward: config}):
            return step(*step_operands)

    assert_as_exact(jax.jit(ours), jax.jit(inplace._spanned(width, "reference")[0]),
                    operands(width, inplace.HEADS, 2, jnp.bfloat16),
                    "documents shared-keys producer backward", seeds=inplace.SEEDS,
                    terms=inplace._terms(keep, output=True))


def _flash_inference_forward_is_on_par_on_an_a100():
    import tier_wire
    from attention_matrix import SEEDS
    from attention_oracle import exact_attention, kept, traced_attention_terms
    from reference_error import equations

    rows, length, heads, kv_heads, width, block = 2, 4096, 32, 8, 128, 512
    keep = kept(length, length, causal=True)

    def by_query_blocks(per_block):
        def whole(query, key, value):
            def one(start):
                return per_block(jax.lax.dynamic_slice_in_dim(query, start, block, axis=1), key, value,
                                 jax.lax.dynamic_slice_in_dim(keep, start, block, axis=2))

            blocks = jax.lax.map(one, jnp.arange(0, length, block))
            return jnp.moveaxis(blocks, 0, 1).reshape(rows, length, *blocks.shape[3:])

        return whole

    def attended(implementation):
        return lambda q, k, v: scaled_dot_product_attention(
            q, k, v, causal=True, implementation=implementation)

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        return (jax.random.normal(streams[0], (rows, length, heads, width), jnp.bfloat16),
                *(jax.random.normal(stream, (rows, length, kv_heads, width), jnp.bfloat16)
                  for stream in streams[1:]))

    def terms(query, key, value):
        return by_query_blocks(lambda q, k, v, kept_keys: traced_attention_terms(
            q, k, v, jnp.zeros_like(q), kept_keys)[0])(query, key, value)

    if not tier_wire.preparing():
        shapes = jax.eval_shape(lambda: draw(0))
        launched = {str(eq.params.get("target_name")) for eq in equations(
            jax.make_jaxpr(attended("flash_inference"))(*shapes).jaxpr) if eq.primitive.name == "ffi_call"}
        assert any("flash" in name for name in launched), launched
    assert_as_exact(jax.jit(attended("flash_inference")), jax.jit(attended("reference")), draw,
                    "flash_inference's forward on an A100 at 2 x 4096", seeds=SEEDS, terms=terms,
                    truth_fn=by_query_blocks(
                        lambda q, k, v, kept_keys: exact_attention(q, k, v, keep=kept_keys)))


KERNEL_CELLS = (
    kernels.flash_through_dews_attention_refuses_rows_it_would_misread,
    kernels.a_fused_kernel_takes_forward_mode_through_the_reference,
    kernels.cudnn_trains_odd_lengths_and_agrees_with_xla,
    kernels.cudnn_runs_a_calls_packed_documents_on_par,
    kernels.triton_trains_and_agrees_with_xla,
    kernels.triton_trains_at_large_logits_on_par_with_xla,
    kernels.triton_at_saturated_large_logits_is_finite_where_xla_is,
    kernels.a_mapped_flash_call_is_each_rows_own,
    kernels.a_fold_holds_the_kernels_grid_and_its_offsets,
    kernels.packed_sequences_attend_within_themselves_as_far_from_float64_as_one_at_a_time,
    kernels.queries_packed_against_keys_of_their_own_lengths_attend_their_own_documents,
    kernels.fused_kernels_are_as_exact_as_the_xla_kernel_from_float64,
    kernels.flash_with_a_window_and_sinks_is_as_exact_as_the_xla_kernel_from_float64,
    kernels.a_window_over_more_keys_than_queries_keeps_the_keys_each_row_centres,
    kernels.packed_rows_on_flash_are_as_exact_as_the_document_mask_from_float64,
    kernels.queries_reading_another_sequences_documents_on_flash_are_as_exact_as_the_document_mask,
    kernels.queries_over_a_context_of_no_tokens_read_nothing_on_flash,
    kernels.cudnn_takes_key_lengths_and_agrees_with_xla,
    kernels.single_query_cudnn_decode_matches_float64_attention_and_gradients,
    kernels.a_kernels_requirements_are_what_the_kernel_takes_on_this_gpu,
)
LIBRARY_AXES = ("implementation", "kernel", "causal", "sunk", "window", "sinks", "as_mask", "call", "case")


def library_cells(check, **fixtures) -> list[Cell]:
    return cells_of(check, native=lambda **given: {"check": check.__name__, **{
        name: repr(value) for name, value in given.items() if name in LIBRARY_AXES}}, **fixtures)


@in_parts(FUSED_PARTS)
def test_the_fused_kernels_hold_on_this_gpu(without_deterministic_ops, part):
    """Fused library kernels and masked-rows GPU cells."""
    run_cells(parted(covering([
        *(cell for check in KERNEL_CELLS
          for cell in library_cells(check, without_deterministic_ops=without_deterministic_ops)
          for cell in [dataclasses.replace(cell, run=when(bf16_dot_runs(), BF16_PRODUCTS, cell.run))]),
        *library_cells(masked_rows.a_row_that_sees_no_key_reads_nothing_on_the_fused_gpu_kernels,
                       without_deterministic_ops=without_deterministic_ops),
    ]), part, FUSED_PARTS))


@pytest.mark.usefixtures("without_deterministic_ops")
def test_the_attention_matrix_holds_on_this_gpu():
    run_cells(kernel_matrix.seeded_cells("attention"))


def test_the_decode_matrix_holds_on_this_gpu():
    run_cells(kernel_matrix.seeded_cells("decode"))


@pytest.mark.usefixtures("without_deterministic_ops")
@in_parts(MOSAIC_PARTS)
def test_the_mosaic_template_holds_on_an_h100(part):
    run_cells(parted(covering(mosaic_cells()), part, MOSAIC_PARTS))


def _blackwell_15423(backward) -> str:
    del backward
    return ("row 15423: the gated forward 256 wide in one launch over every "
            "value column on tcgen05's chunks, native")


B200_CELLS = cells_of(_a_gated_call_256_wide_whole_on_par_on_a_b200, "sm100", fault=_blackwell_15423)
B300_CELLS = cells_of(_a_gated_call_256_wide_whole_on_par_on_a_b200, "sm103", fault=_blackwell_15423)


@pytest.mark.usefixtures("without_deterministic_ops")
@pytest.mark.parametrize("cell", B200_CELLS, ids=lambda cell: cell.label.rsplit(": ", 1)[-1])
def test_the_mosaic_template_holds_on_a_b200(cell):
    run_cells([cell])


@pytest.mark.usefixtures("without_deterministic_ops")
@pytest.mark.parametrize("cell", B300_CELLS, ids=lambda cell: cell.label.rsplit(": ", 1)[-1])
def test_the_mosaic_template_holds_on_a_b300(cell):
    run_cells([cell])


def test_a_finished_split_merge_preserves_subnormal_initial_mass_on_this_gpu():
    test_merged.test_a_finished_split_merge_preserves_subnormal_initial_mass()


def test_accurate_mosaic_backward_preserves_subnormal_reciprocal_on_this_gpu():
    """Accurate two-launch Mosaic backward preserves subnormal `2^-127` reciprocal across hoist boundary."""
    import numpy as np
    from reference_error import FEWEST_SEEDS, as_given

    from dew.nn.kernels.templates import attention as template, attention_mosaic

    if not bf16_dot_runs():
        pytest.skip("Mosaic bf16 backward requires sm80 or later")
    rows, length, heads, width, scale = 1, 64, 1, 64, 1.0 / 8.0

    def draw(_seed: int):
        q = np.zeros((rows, length, heads, width), jnp.bfloat16)
        q[:, :, :, 0] = 1.0
        k = np.zeros((rows, length, heads, width), jnp.bfloat16)
        v = np.zeros((rows, length, heads, width), jnp.bfloat16)
        v[:, 1, :, 0], v[:, 2, :, 0] = 2.0 ** 100, -(2.0 ** 100)
        do = np.zeros((rows, length, heads, width), jnp.bfloat16)
        do[:, :, :, 0] = 1.0
        return (q, k, v, do, np.zeros((rows, heads, length), np.float32),
                np.full((rows, heads, length), 2.0 ** 127, np.float32),
                np.zeros((rows, heads, length, width), np.float32))

    def ours(q, k, v, do, m, total, acc):
        spans = template.spans(length, length, rows, causal=False)
        hooks = template.Hooks(initial=template.Initial(m, total, acc))
        residuals = attention_mosaic.forward(q, k, v, spans, hooks, scale=scale,
                                             residuals=template.Kept.SPLIT, interpret=False)[1:]
        return attention_mosaic.backward(q, k, v, spans, hooks, do, scale=scale, residuals=residuals,
                                         accurate=True, interpret=False).key

    def reference(*_args):
        expected = np.zeros((rows, length, heads, width), np.float64)
        expected[:, 1, :, 0], expected[:, 2, :, 0] = 2.0 ** -24, -(2.0 ** -24)
        return expected

    assert_as_exact(jax.jit(ours), as_given(reference), draw,
                    "accurate Mosaic backward preserves subnormal reciprocal across hoist boundary",
                    seeds=FEWEST_SEEDS)
