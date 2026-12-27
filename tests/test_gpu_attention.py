"""GPU-only attention flows (`gpu_flow`): fused library routes, FlashAttention's A100 forward, the attention
kernels', sparse attention's, decode's and mixed reads' matrices, and GPU-specific numerical regression
checks."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
import kernel_matrix
import pytest
import test_attention_masked_rows as masked_rows
import test_decode_attention as decode
import test_kernels as kernels
import test_local_attention as local
from gpu_flow import BF16_PRODUCTS, Cell, by_turn, cells_of, covering, in_parts, parted, run_cells, when
from reference_error import assert_as_exact

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels.generation import bf16_dot_runs

pytestmark = pytest.mark.gpu(reason="each route's GPU kernel: Triton, flash, cuDNN and the band")

FUSED_PARTS = 2
MATRIX_PARTS = 4
"""Keep each Hopper FlashAttention compilation in a separate process, including split forwards."""

FLASH_SEEDS = 8


@pytest.mark.generations("sm80", beside=True)
def test_the_fused_attention_routes_run_on_this_gpu(without_deterministic_ops):
    """Fused GPU attention routes (Flash cache documents, windowed bf16 band, FlashAttention-2 on an A100)."""
    run_cells([
        *(Cell(f"flash reads a cache call's documents as exactly as jax.nn reads its mask: window {window}",
               functools.partial(
                   decode.flash_reads_a_cache_calls_documents_as_exactly_as_jax_nn_reads_its_mask,
                                 without_deterministic_ops, window))
          for window in (None, 4)),
        Cell("packed windowed bf16 attention runs its band on par",
             when(bf16_dot_runs, BF16_PRODUCTS, functools.partial(
                 local.packed_windowed_bf16_attention_runs_its_band_on_par, without_deterministic_ops))),
        *cells_of(_flash_inference_forward_is_on_par_on_an_a100, "sm80",
                  fault=lambda: "rows 13288 / 13319: FlashAttention-2's forward, flash_inference's "
                                "undifferentiated arm, native at the A100 cell's shape"),
    ])


def _flash_inference_forward_is_on_par_on_an_a100():
    import tier_wire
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
                    "flash_inference's forward on an A100 at 2 x 4096", seeds=FLASH_SEEDS, terms=terms,
                    truth_fn=by_query_blocks(
                        lambda q, k, v, kept_keys: exact_attention(q, k, v, keep=kept_keys)))


@pytest.mark.generations("sm90", "sm100", "sm103")
def test_gated_attention_keeps_wide_head_gradients_on_par():
    from test_contracts_attention import assert_gated_attention

    run_cells([Cell("bf16 gated attention, 256 columns", functools.partial(assert_gated_attention, 256))])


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
LIBRARY_AXES = ("implementation", "kernel", "width", "head_dim", "causal", "sunk", "window", "sinks",
                "as_mask", "call", "case")


def library_cells(check, **fixtures) -> list[Cell]:
    return cells_of(check, native=lambda **given: {"check": check.__name__, **{
        name: repr(value) for name, value in given.items() if name in LIBRARY_AXES}}, **fixtures)


def _fused_cells(without_deterministic_ops=None) -> list[Cell]:
    """Fused library kernels and masked-rows GPU cells (`gpu_flow.covering`), the library kernels' where a
    bf16 dot runs (`bf16_dot_runs`), each taking the deterministic-ops fixture the test holds."""
    return covering([
        *(cell for check in KERNEL_CELLS
          for cell in library_cells(check, without_deterministic_ops=without_deterministic_ops)
          for cell in [dataclasses.replace(cell, run=when(bf16_dot_runs, BF16_PRODUCTS, cell.run))]),
        *library_cells(masked_rows.a_row_that_sees_no_key_reads_nothing_on_the_fused_gpu_kernels,
                       without_deterministic_ops=without_deterministic_ops),
    ])


@in_parts(*by_turn(FUSED_PARTS, _fused_cells))
def test_the_fused_kernels_hold_on_this_gpu(without_deterministic_ops, part):
    """Fused library kernels and masked-rows GPU cells (`_fused_cells`), a part of them each."""
    run_cells(parted(_fused_cells(without_deterministic_ops), part, FUSED_PARTS))


@kernel_matrix.in_parts_on_its_gpus("attention_kernels", MATRIX_PARTS)
def test_the_attention_kernels_matrix_holds_on_this_gpu(part):
    """The attention kernels' check-1 matrix (`attention_kernels_matrix`): each kernel's training step on
    par with XLA's attention from float64 truth, every cell on its own GPU."""
    run_cells(parted(kernel_matrix.cells_on("attention_kernels", "gpu"), part, MATRIX_PARTS))


@kernel_matrix.on_its_gpus("sparse_attention")
def test_the_sparse_attention_matrix_holds_on_this_gpu():
    """Sparse attention's check-1 matrix (`sparse_attention_matrix`), every cell on its own GPU."""
    run_cells(kernel_matrix.cells_on("sparse_attention", "gpu"))


@kernel_matrix.on_its_gpus("decode")
def test_the_decode_matrix_holds_on_this_gpu():
    """The decode step's check-1 matrix (`decode_matrix`), every cell on its own GPU; its TPU cells
    the TPU tier's (`TPU_FLOWS`)."""
    run_cells(kernel_matrix.cells_on("decode", "gpu"))


@kernel_matrix.on_its_gpus("mixed_sources")
def test_the_mixed_sources_matrix_holds_on_this_gpu():
    """The mixed read's check-1 matrix run natively (`mixed_sources_matrix`), each cell of this GPU's
    generation: an anchored read's departure and a mixture's, forward and backward, on Rime's launch on par
    with XLA's arithmetic from float64 truth. The mixed read's selector gives a GPU's reads the launch, which
    only this run checks natively (row 20339)."""
    run_cells(kernel_matrix.cells_on("mixed_sources", "gpu"))


