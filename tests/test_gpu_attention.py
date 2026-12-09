"""Attention on the GPU (G14: no unit tests on GPUs): each attention route whose kernel
runs on a GPU alone and no model flow reaches (tests/test_gpu_flows.py, row 5461's covering set), run in one
process (`gpu_flow`), each cell its own file's property; a route's shapes and hooks past these are the CPU's,
interpreted and through the compile gate:

- Its kernels' cells, the stability families', the decode kernels' and the paged decode's, in a file of their
  own (tests/test_gpu_attention_kernels.py), its parts' prepares each a group.
- Fused routes, without XLA's deterministic ops, which Dew refuses them under: flash reads a cache call's
  documents as exactly as jax.nn reads its mask (test_decode_attention), and packed windowed bf16
  attention runs its band on par (test_local_attention); cuDNN and the Triton kernel train, flash and the
  others take packed and odd-length calls, sinks, windows and empty contexts on par with XLA from float64,
  and each kernel's requirements are what it takes on this GPU (test_kernels); a row that sees no key
  reads nothing on the fused kernels (test_attention_masked_rows). Flash's plain training step is the
  dense flow's, a user's.
- Parallax's power scaling exact at fp32's subnormal boundary on a backend that keeps subnormals
  (test_attention_parallax).
- The Mosaic template on an H100, each test its own cells: its forward and backward over every call form,
  head width and hook it declares, its natural forward, a call over runs, a chunked prefill's backward, its
  one launch backward and a span call's (test_attention_mosaic, attention_inplace_operands); an fp16 call
  through the route, and a long sequence on par with the reference path (test_attention_route). Its causal
  forward and backward at a flow's widths are the flows'.
- The check-1 matrices of attention, its kernels and decode (tests/kernel_matrix.py), each at the cases a
  red found on a GPU (`kernel_matrix.seeded_cells`); their other pairs are the CPU's, interpreted.
"""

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
from gpu_flow import BF16_PRODUCTS, Cell, cells_of, covering, in_parts, parted, run_cells, when
from reference_error import assert_as_exact

from dew.nn.attention import scaled_dot_product_attention
from dew.nn.kernels.generation import bf16_dot_runs

pytestmark = pytest.mark.gpu(reason="each route's GPU kernel: Triton, Mosaic, flash and the band")

def test_the_fused_attention_routes_run_on_this_gpu(without_deterministic_ops):
    """Every fused route's cell above on this GPU, without XLA's deterministic ops
    (`without_deterministic_ops`); the band on a bf16 GPU, sm80 or later."""
    run_cells([
        *(Cell(f"flash reads a cache call's documents as exactly as jax.nn reads its mask: window {window}",
               functools.partial(decode.flash_reads_a_cache_calls_documents_as_exactly_as_jax_nn_reads_its_mask,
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


EXACT_NAN_ROWS = "exact NaN rows its run compiles and reads, no check-1 site for a prepare to compile ahead"
"""Why the recognizer's cuDNN cell runs its programs at run (`Cell.at_run`): it asserts which rows are NaN,
bitwise, where a compile-only prepare's device runs nothing (row 14116)."""


FORWARD_MODE_ORDERS = "retained jits traced outside and inside forward mode in turn, in each order"
"""Why the recognizer's forward-mode cell runs its programs at run (`Cell.at_run`): its retained jits trace
again as the mode moves, in each order, which a compile-only prepare's one compile of each program misses."""


UNEVEN_WALKS = ("cross-causal-lengths-starts", "causal-chunk")
"""The call forms whose programs in one launch walk very different key-tile counts, none among them: an
mbarrier phase or a ring slot a producer and its consumers disagree on shows on a GPU alone, whose roles run
asynchronously, where the interpreter runs them in sequence. Key lengths and starts (a row's walk cut short
and offset, some rows walking none) are cross-causal-lengths-starts' mechanisms beside its own; a chunk's
walks are causal-chunk's alone."""

ROW_WALK = "lengths-starts"
"""The call form whose spans are one interval a row (`templates.attention._by_row`, `KeySpans.per_span`: key
lengths and starts alone, no causality or documents), each program forming its tiles' bounds from its rows'
positions with no block map (`_Program.reach`): kept for that walk by name, its forward and its backward in
the default form (row 15804)."""

TRANSCENDENTAL = "softcap"
"""The score hook whose transcendental (tanh) a GPU computes on its approximate instruction (MUFU), which the
interpreter computes exactly."""


def _dtype(dtype) -> str:
    return jnp.dtype(dtype).name


def mosaic_cells() -> list[Cell]:
    """The Mosaic template's H100 checks, each with its native axes (`Cell.native`: the pass and the
    backward's launch form, the dtype, fold or natural logits) and the GPU-only faults it is kept for by
    name (`Cell.fault`): a walk uneven across one launch's programs (`UNEVEN_WALKS`), spans one interval a
    row (`ROW_WALK`), the softcap's
    approximate tanh (`TRANSCENDENTAL`), the one-launch backward's red at 475913063 and row 3171's span calls.
    A long sequence's length is native: its D, refinement and denominator are sums its mainloop runs in
    sequence over the key tiles, a ratio that grows with the length. Its causal forward,
    training forward and backward at a flow's widths are the model flows' (row 5461); the covering of the
    rest runs here (`gpu_flow.covering`), every other cell interpreted on the CPU and through the compile
    gate."""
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
        # A native cp.async program: retain it on sm80, not where the device lowers copies as TMA.
        *(dataclasses.replace(cell, mosaic=True)
          for cell in cells_of(_mma_sync_fused_32x32_backward_is_on_par_on_an_a100, "sm80",
                               fault=lambda: "row 5272 / 11964: 32x32 mma.sync fused backward native "
                                             "qualification at width 128")),
        *cells_of(_flash_inference_forward_is_on_par_on_an_a100, "sm80",
                  fault=lambda: "rows 13288 / 13319: FlashAttention-2's forward, flash_inference's "
                                "undifferentiated arm, native at the A100 cell's shape"),
        # New cells go last (`parted`: a cell's part is its place's).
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
    """Rows 5272, 11964: native `interpret=False` check-1 qualification of 32x32 `mma.sync` fused backward
    at width 128 on sm80."""
    from dew.nn.kernels.templates import attention_mosaic

    pin = attention_mosaic.BackwardTiles(32, 32, 2, 1, fused=True, family="mma.sync")
    mosaic._check_backward("causal", (1, 128, 4, 2), width=128, form=None, config=pin, interpret=False)


def _an_inference_forward_256_wide_walks_once_on_par():
    """Rows 14113, 6216: native check 1 of the bf16 causal inference forward 256 wide at its derived config,
    one launch over every value column on mma.sync (`Issuer.fed_columns`, the epilogue's settle over its
    quotient), on par with the reference path from float64."""
    mosaic._check_forward("causal", jnp.bfloat16, (1, 512, 4, 2), natural=False, interpret=False, width=256,
                          value_width=256)


def _a_backward_256_wide_of_one_stage_on_par():
    """Row 14113: native check 1 of the fast causal backward 256 wide on a 99 KB block's GPU at its derived
    config, one stage (`MosaicBackward.candidates`), each step's slot loaded once the step before released
    it, on par with the reference path from float64."""
    mosaic._check_backward("causal", (1, 512, 4, 2), width=256, form=None, interpret=False)


@pytest.mark.parametrize("backward", [False, True], ids=["forward", "backward"])
def _a_gated_call_256_wide_whole_on_par_on_a_b200(backward):
    """Row 15423: native check 1 of a causal call 256 wide under a sigmoid output gate, four query heads over
    one, at its derived config on a B200: the forward one launch over every value column on tcgen05's chunks,
    its gate in its epilogue, and the backward of that training forward, each on par with the reference path
    from float64."""
    from dew.nn.kernels.templates import attention as template

    mosaic._check_spans("causal", template.spans(1024, 1024, 1, causal=True), (1, 1024, 4, 1),
                        interpret=False, backward=backward, gate=True, width=256)


def _a_documents_shared_keys_producer_backward_is_on_par_on_an_h100():
    """Row 15735: native float64 check-1 parity for shared-keys dedicated-producer (`wgmma`) backward with
    split-score overlap over packed causal windowed documents covering both fully visible and mixed tiles."""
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
    """Rows 13288, 13319: 'flash_inference' undifferentiated at the A100 bf16 cell's shape (2 x 4096, 32
    query heads over 8, width 128, causal), native: it launches FlashAttention-2's forward, and its output is
    on par with the reference path's from float64 (check 1). Its training, the template's, is the kernel
    matrix's cell (attention_kernels_matrix)."""
    import tier_wire
    from attention_matrix import SEEDS
    from attention_oracle import exact_attention, kept, traced_attention_terms
    from reference_error import equations

    rows, length, heads, kv_heads, width = 2, 4096, 32, 8, 128
    keep = kept(length, length, causal=True)
    # The float64 truth and terms a block of queries at a time: each query's output and terms its own keys'
    # alone, so a block's are the call's rows, where the whole call's float64 logits and weights, 8 GiB
    # each, took 16 GiB at once and ran a GH200 out of memory (row 12508).
    block = 512

    def by_query_blocks(per_block):
        def whole(query, key, value):
            starts = jnp.arange(0, length, block)

            def one(start):
                taken = jax.lax.dynamic_slice_in_dim(query, start, block, axis=1)
                return per_block(taken, key, value, jax.lax.dynamic_slice_in_dim(keep, start, block, axis=2))

            blocks = jax.lax.map(one, starts)
            return jnp.moveaxis(blocks, 0, 1).reshape(rows, length, *blocks.shape[3:])
        return whole


    def attended(implementation):
        return lambda query, key, value: scaled_dot_product_attention(query, key, value, causal=True,
                                                                      implementation=implementation)

    def draw(seed: int):
        streams = jax.random.split(jax.random.key(seed), 3)
        return (jax.random.normal(streams[0], (rows, length, heads, width), jnp.bfloat16),
                *(jax.random.normal(stream, (rows, length, kv_heads, width), jnp.bfloat16)
                  for stream in streams[1:]))

    def terms(query, key, value):
        # A program (`traced_attention_terms`), which a GPU tier's prepare compiles ahead.
        return by_query_blocks(lambda query, key, value, kept_keys: traced_attention_terms(
            query, key, value, jnp.zeros_like(query), kept_keys)[0])(query, key, value)

    if not tier_wire.preparing():
        # The call's launch, traced at the draw's shapes alone, in the GPU's run: a prepare's compile-only
        # device runs no draw, and its arms' refusals are `assert_as_exact`'s to defer (row 13352).
        shapes = jax.eval_shape(lambda: draw(0))
        launched = {str(equation.params.get("target_name")) for equation in equations(
            jax.make_jaxpr(attended("flash_inference"))(*shapes).jaxpr)
            if equation.primitive.name == "ffi_call"}
        assert any("flash" in name for name in launched), launched
    assert_as_exact(jax.jit(attended("flash_inference")), jax.jit(attended("reference")), draw,
                    "flash_inference's forward on an A100 at 2 x 4096", seeds=SEEDS, terms=terms,
                    truth_fn=by_query_blocks(lambda query, key, value, kept_keys: exact_attention(
                        query, key, value, keep=kept_keys)))


KERNEL_CELLS = (kernels.flash_through_dews_attention_refuses_rows_it_would_misread,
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
                kernels.a_kernels_requirements_are_what_the_kernel_takes_on_this_gpu)
"""test_kernels' fused and Triton kernels on a GPU of cuDNN's bf16 floor (sm80) or later; its mesh cell
is the two-GPU flow's (tests/test_gpu_mesh_attention.py)."""

LIBRARY_AXES = ("implementation", "kernel", "causal", "sunk", "window", "sinks", "as_mask", "call", "case")
"""A library kernel's native axes, the parameters of its checks a GPU alone shows: a library's
kernel (FlashAttention's, cuDNN's, tokamax's Triton) has no CPU form, so the kernel and every axis of how it
takes Dew's call (its mask, packing, offsets, window and sinks, and the call a requirement names) enter its
class's covering, beside each check itself; its shapes do not."""


def library_cells(check, **fixtures) -> list[Cell]:
    """`check`'s cells (`gpu_flow.cells_of`), each with its native axes: the check and its parameters a GPU
    alone shows (`LIBRARY_AXES`)."""
    return cells_of(check, native=lambda **given: {"check": check.__name__, **{
        name: repr(value) for name, value in given.items() if name in LIBRARY_AXES}}, **fixtures)


FUSED_PARTS = 2
"""The fused kernels' flow's parts (`in_parts`): 155 s whole on a GH200 (MAINGPU-709ddea7a)."""


@in_parts(FUSED_PARTS)
def test_the_fused_kernels_hold_on_this_gpu(without_deterministic_ops, part):
    """The test_kernels and masked-rows cells above a GPU runs (`gpu_flow.covering` over each library
    kernel's native axes, `library_cells`), without XLA's deterministic ops, each one's failure kept and all
    raised together, a part's share of them."""
    run_cells(parted(covering([
        *(cell for check in KERNEL_CELLS
          for cell in library_cells(check, without_deterministic_ops=without_deterministic_ops)
          for cell in [dataclasses.replace(cell, run=when(bf16_dot_runs(), BF16_PRODUCTS, cell.run))]),
        *library_cells(masked_rows.a_row_that_sees_no_key_reads_nothing_on_the_fused_gpu_kernels,
                       without_deterministic_ops=without_deterministic_ops),
    ]), part, FUSED_PARTS))


@pytest.mark.usefixtures("without_deterministic_ops")
def test_the_attention_matrix_holds_on_this_gpu():
    """Attention's check-1 matrix (tests/kernel_matrix.py): the route's training step on par with the
    reference path at each case a GPU-only red seeded (`kernel_matrix.seeded_cells`), each cell on its own
    GPU, its other pairs the CPU's, without XLA's deterministic ops (a deterministic run never derives the
    one launch its cells pin)."""
    run_cells(kernel_matrix.seeded_cells("attention"))


def test_the_decode_matrix_holds_on_this_gpu():
    """Decode's check-1 matrix (tests/kernel_matrix.py): a serving step's decode, dense and paged, on par with
    the reference path at each case a GPU-only red seeded (`kernel_matrix.seeded_cells`), each cell on its own
    GPU, its other pairs the CPU's, under the lane's deterministic ops."""
    run_cells(kernel_matrix.seeded_cells("decode"))


MOSAIC_PARTS = 8
"""The Mosaic flow's parts (`in_parts`): past the 3600 s deadline whole on a GH200 (MAINGPU-df3e6ac66), its
cells' kernels' compiles most of it."""


@pytest.mark.usefixtures("without_deterministic_ops")
@in_parts(MOSAIC_PARTS)
def test_the_mosaic_template_holds_on_an_h100(part):
    """The Mosaic template's cells on an H100 (`mosaic_cells`) a GPU runs (`gpu_flow.covering`: each cell
    kept for a GPU-only fault by name, and the fewest others covering its native axes), each one's failure
    kept and all raised together, a part's share of them, without XLA's
    deterministic ops: the fused backward forms its cells pin add dQ atomically, which a deterministic run
    never derives (`MosaicBackward.derived`), so held to a bitwise repeat there (check 1's
    `_repeat_promised`) they failed as unpaired draws (row 3171)."""
    run_cells(parted(covering(mosaic_cells()), part, MOSAIC_PARTS))


B200_CELLS = cells_of(_a_gated_call_256_wide_whole_on_par_on_a_b200, "sm100",
                      fault=lambda backward: "row 15423: the gated forward 256 wide in one launch over every "
                                             "value column on tcgen05's chunks, native")
"""The Mosaic template's B200 cells a flow of their own holds, each its own node: a B200 window, real or
emulated, runs the one it names, where the H100 flow's parts deal theirs by turn."""


@pytest.mark.usefixtures("without_deterministic_ops")
@pytest.mark.parametrize("cell", B200_CELLS, ids=lambda cell: cell.label.rsplit(": ", 1)[-1])
def test_the_mosaic_template_holds_on_a_b200(cell):
    """A B200 cell of the Mosaic template (`B200_CELLS`), without XLA's deterministic ops, as the H100
    flow's cells run."""
    run_cells([cell])


def test_a_finished_split_merge_preserves_subnormal_initial_mass_on_this_gpu():
    """Row 10819: the Pallas `merged_finished` kernel on GPU preserves subnormal initial mass (`2^-127`)
    as `1.0` and truly empty rows as `0.0`."""
    test_merged.test_a_finished_split_merge_preserves_subnormal_initial_mass()


def test_accurate_mosaic_backward_preserves_subnormal_reciprocal_on_this_gpu():
    """An accurate resumed-state two-launch Mosaic backward whose total is `2^127` preserves its subnormal
    reciprocal `2^-127` across the XLA-to-Mosaic hoist boundary (`_prepared_rows`), retaining the normal
    +-2^-24 key gradients on opposite +-2^100 values instead of flushing them to zero."""
    import numpy as np
    from reference_error import FEWEST_SEEDS, as_given

    from dew.nn.kernels.templates import attention as template, attention_mosaic

    if not bf16_dot_runs():
        pytest.skip("Mosaic bf16 backward requires sm80 or later")
    rows, length, heads, width = 1, 64, 1, 64
    scale = 1.0 / 8.0

    def draw(_seed: int):
        q = np.zeros((rows, length, heads, width), jnp.bfloat16)
        q[:, :, :, 0] = 1.0
        k = np.zeros((rows, length, heads, width), jnp.bfloat16)
        v = np.zeros((rows, length, heads, width), jnp.bfloat16)
        v[:, 1, :, 0] = 2.0 ** 100
        v[:, 2, :, 0] = -(2.0 ** 100)
        do = np.zeros((rows, length, heads, width), jnp.bfloat16)
        do[:, :, :, 0] = 1.0
        m = np.zeros((rows, heads, length), np.float32)
        total = np.full((rows, heads, length), 2.0 ** 127, np.float32)
        acc = np.zeros((rows, heads, length, width), np.float32)
        return q, k, v, do, m, total, acc

    def ours(q, k, v, do, m, total, acc):
        spans = template.spans(length, length, rows, causal=False)
        hooks = template.Hooks(initial=template.Initial(m, total, acc))
        residuals = attention_mosaic.forward(q, k, v, spans, hooks, scale=scale,
                                             residuals=template.Kept.SPLIT, interpret=False)[1:]
        grads = attention_mosaic.backward(q, k, v, spans, hooks, do, scale=scale, residuals=residuals,
                                          accurate=True, interpret=False)
        return grads.key

    def reference(q, k, v, do, m, total, acc):
        del q, k, v, do, m, total, acc
        expected = np.zeros((rows, length, heads, width), np.float64)
        expected[:, 1, :, 0] = 2.0 ** -24
        expected[:, 2, :, 0] = -(2.0 ** -24)
        return expected

    assert_as_exact(jax.jit(ours), as_given(reference), draw,
                    "accurate Mosaic backward preserves subnormal reciprocal across hoist boundary",
                    seeds=FEWEST_SEEDS)



