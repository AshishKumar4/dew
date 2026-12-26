"""The kernel families' check-1 matrices.

Each family declares its axes (`AXES`) and one matrix cell function (`CELLS`): a route-level training flow,
the forward and its backward in one program as a user calls them, held to check 1 with the float64 terms,
its launch form pinned. Its cells cover every pair of axis values the family's route serves
(docs/design/testing.md's covering scenarios): what it serves is read from the route's own analyses
(`supported`, the cell module's), never a second list. A cell is pinned to its case's GPU or TPU and runs
in its family's flow there alone (`FLOWS`, `TPU_FLOWS`), which runs every cell its devices do (`cells_on`):
no test collects a cell function, and no CPU interprets a GPU's launches (Rime's run on a GPU alone). A
family whose cases pin no device runs on the CPU, in the matrices' own tests, which hold each family's
cells to its supported pairs (`covered`). Nothing here needs a GPU.
"""

import functools
import importlib
import itertools
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence

import generation_support
import gpu_flow
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import Mesh

from dew.nn.kernels import generation, targets

AXES: dict[str, dict[str, tuple[str, ...]]] = {
    "attention_kernels": {
        "generation": ("sm90", "sm80", "v5e"),
        "kernel": ("flash", "triton", "cudnn", "rime", "flash_inference", "cudnn_inference", "tpu"),
        "width": ("64", "128", "256"),
        "heads": ("mha", "gqa-8-2"),
        "mask": ("causal", "full", "documents"),
        "dtype": ("bfloat16", "float16", "float32"),
    },
    "sparse_attention": {
        "generation": ("sm90", "sm80"),
        "dtype": ("bfloat16", "float16"),
    },
    "decode": {
        "generation": ("sm90", "sm80", "v5e"),
        "layout": ("dense", "paged"),
        "heads": ("gqa-16-8", "mha-8"),
        "hook": ("plain", "sinks", "softcap"),
        "dtype": ("bfloat16", "float16", "float32"),
        "width": ("64", "128"),
        "kernel": ("cudnn", "rime", "tpu"),
    },
    "gemm": {
        "generation": ("sm90", "sm80"),
        "kernel": ("rime",),
        "form": ("dense", "grouped"),
        "matrix": ("n-major", "k-major", "window", "ternary"),
        "hook": ("plain", "bias", "row-scale", "paired"),
        "dtype": ("bfloat16", "float16"),
    },
    "fused_gemm": {
        "generation": ("sm90", "sm80"),
        "stage": ("epilogue", "prologue", "both"),
        "consumer": ("bias-cast", "silu-residual"),
        "dtype": ("bfloat16", "float16"),
    },
    "blockwise_fp8": {
        "generation": ("sm90",),
        "columns": ("128", "1"),
        "groups": ("1", "4"),
        "out_dtype": ("float32", "bfloat16"),
        "epilogue": ("none", "whole-sums"),
    },
    "mxfp8": {
        "generation": ("sm100", "sm103"),
        "format": ("mxfp8", "nvfp4"),
        "width": ("128", "256"),
        "groups": ("1", "4"),
        "out_dtype": ("float32", "bfloat16"),
        "epilogue": ("none", "whole-sums"),
    },
    "linear_ce": {
        "generation": ("sm90", "sm80"),
        "bias": ("none", "bias"),
    },
    "sinkhorn": {
        "generation": ("sm90", "sm80"),
        "dtype": ("float32", "bfloat16"),
        "size": ("4", "5"),
    },
    "memory_blend": {
        "generation": ("sm90", "sm80"),
        "dtype": ("bfloat16", "float32"),
        "width": ("64", "2048"),
    },
    "mixed_sources": {
        "generation": ("sm90", "sm80"),
        "dtype": ("bfloat16", "float32"),
        "kind": ("anchored", "mixture"),
    },
    "nvfp4": {
        "generation": ("sm90", "sm80"),
        "width": ("128", "256"),
        "depth": ("256", "512"),
        "out_dtype": ("float32", "bfloat16"),
    },
    "low_rank": {
        "generation": ("sm90", "sm80"),
        "rank": ("8", "16"),
        "bias": ("none", "bias"),
        "dtype": ("bfloat16", "float16", "float32"),
    },
    "join": {
        "generation": ("sm90", "sm80"),
        "join": ("gate_up", "delta_gates", "qkv"),
        "activation": ("swiglu", "geglu", "none"),
        "bias": ("none", "bias"),
        "gate": ("plain", "scaled"),
        "dtype": ("bfloat16", "float16", "float32"),
    },
    "gated_mlp": {
        "generation": ("sm90", "sm100"),
        "activation": ("swiglu", "geglu"),
        "limit": ("none", "clamped"),
        "dtype": ("bfloat16", "float16"),
        "kernel": ("fused", "wide"),
    },
    "recurrence": {
        "generation": ("sm90", "sm80"),
        "form": ("gated delta net", "kimi delta attention", "write gate", "rated scan"),
        "kernel": ("mosaic_gpu", "xla", "fla", "pallas"),
        "dtype": ("bfloat16", "float32"),
        "documents": ("one", "packed"),
    },
    "recurrence_tpu": {
        "generation": ("v6e", "v5e"),
        "form": ("gated delta net", "kimi delta attention", "rated scan"),
        "kernel": ("tpu", "mosaic_gpu"),
        "dtype": ("bfloat16", "float32"),
        "documents": ("one", "packed"),
    },
    "short_conv": {
        "generation": ("sm90", "sm80"),
        "model": ("0.8b", "9b"),
        "dtype": ("bfloat16", "float32"),
        "documents": ("one", "packed"),
    },
    "channel_walk": {
        "generation": ("sm90", "sm80"),
        "op": ("diagonal_scan", "wkv4"),
        "dtype": ("bfloat16", "float32"),
        "documents": ("one", "packed"),
    },
    "selective_scan": {
        "generation": ("sm90", "sm80"),
        "case": ("bf16", "fp32", "decays-near-one", "decays-near-zero", "saturated-steps", "documents",
                 "long"),
    },
    "delta_decode": {
        "generation": ("sm90", "sm80"),
        "layer": ("gated delta net", "kimi delta attention", "mamba2"),
        "kernel": ("fused", "step"),
        "state": ("float32", "bfloat16"),
    },
    "norm_swiglu": {
        "generation": ("sm90", "sm80"),
        "op": ("rms_norm", "swiglu", "gated_read"),
        "form": ("plain", "stream", "gated", "collapsed", "apart", "packed", "contiguous"),
        "dtype": ("bfloat16", "float16", "float32"),
        "width": ("narrow", "ragged", "wide", "beyond"),
    },
    "narrow_copies": {
        "generation": ("sm90", "sm80"),
        "dtype": ("bfloat16", "float16"),
        "form": ("plain", "scanned"),
        "window": ("one", "accumulated", "split"),
    },
    "router": {
        "generation": ("sm90", "sm80"),
        "experts": ("60", "128", "512", "8192"),
        "top_k": ("2", "8"),
        "weights": ("normalized", "scored"),
    },
    "routed_sum": {
        "generation": ("sm90", "sm80"),
        "site": ("routes", "combine"),
        "dtype": ("bfloat16", "float32"),
        "top_k": ("2", "8"),
    },
    "prologue_pullback": {
        "generation": ("sm90", "sm80"),
        "activation": ("swiglu", "geglu"),
        "dtype": ("bfloat16", "float32"),
    },
    "memory": {
        "memory": ("ttt_linear", "titans_linear"),
        "rows": ("whole", "padded"),
    },
}
"""Each family's axes and their values. Decode's (the choices `decode` and `paged_decode`): the GPU; a dense
cache's step or a paged pool's; 16 query heads over 8 key heads, or 8 over 8; no hook, attention sinks, or a
softcap; the operands' dtype; the head width. GEMM's: the GPU or TPU; the grouped matmul's kernel; a dense
product or one over three groups (one of them empty); the matrix stored N-major (`[depth, width]`) or K-major
(`transpose_rhs`, `[width, depth]`); no hook, a bias (a group's under a grouped call), a scale a row, or a
paired gate and up product under SwiGLU; the operands' dtype. The fused GEMM's (the choices `gemm_epilogue`
and `gemm_prologue`): the GPU; the stage a region fuses, its consumers into the epilogue, its producer (an RMS
norm) into the prologue (its consumers after the product in XLA), or both; the consumers, a bias then a cast,
or a SiLU of twice the product plus a residual; the operands' dtype. The joined projections' (the choices
`gate_up`, `delta_gates` and `qkv`): the GPU; a gated MLP's gate and up projections joined, a gated delta
net's b and a, or an attention layer's query, key and value side by side; the MLP's activation, SwiGLU or
GeGLU (`none` for the delta net and the attention layer, which have no gated product); projections with no
bias or one; a gate times its multiplier or not (`plain` for the delta net and the attention layer); the
operands' dtype. The fused gated MLP's (the choice `gated_mlp`): the GPU; its gated product, SwiGLU or GeGLU;
its projections unclamped or clamped (`swiglu_limit`); the operands' dtype. The adapted product's (the choice
`low_rank`): the GPU; the adapter's rank; a projection with no bias
or one; the operands' dtype. The blockwise-scaled FP8 product's (the choice `blockwise_fp8`): the GPU (an
H100's FP8 tensor cores); the columns a column scale covers (a weight block's 128, or one); the groups;
the output's dtype; its epilogue, none or one reading the whole sums that Rime's element programs do not say
(the launch's fp32 sums through it in XLA, the kernel `rime_sums`). The block-scaled product's (the choices
`mxfp8` and `nvfp4_block`): the GPU (a B200's or a B300's block-scaled tensor cores); the block format
(MXFP8's E4M3 under E8M0 every 32, NVFP4's E2M1 under E4M3 every 16); the matrix's width; the groups; the
output's dtype; its epilogue, as the blockwise product's. The fused linear cross-entropy's (the choice
`linear_ce`): the GPU; an LM head with no bias or one. The NVFP4
product's (the choice `nvfp4`): the GPU; the matrix's width and depth; the output's dtype. The
recurrence's (the choices `gated_delta_rule` and `ssd`): the GPU; the form
(tests/recurrence_matrix.py's `FORMS`); the kernel under test (the template and the portable math, its
plain-JAX mainloop, each held to its form's port; each port held to the portable math); the operands' dtype;
one sequence or packed documents; on the TPU tier (`recurrence_tpu`) the TPU, the rated scan on its TPU
kernel and the gated delta rule's forms on the template, its TPU core's bundle (row 16012). The short conv's:
the GPU; a gated delta net's training shapes (Qwen3.5-0.8B's or 9B's); the operands'
dtype; whole rows or packed documents. The selective scan's: the GPU; the recorded mamba_ssm case
(tests/selective_support.py's `SEEDED_CASES`). The recurrent decode's: the GPU; the layer (a gated delta net,
Kimi delta attention, Mamba-2); the fused step or the step alone; the dtype its recurrent state is held in.
The row kernels cover RMS normalization, SwiGLU and the gated stream read. The norm can take a plain,
residual or gated input. SwiGLU takes separate or packed projections. The read takes four adjacent streams.
The cases vary GPU, operand dtype and feature width, narrower than a
warp, ragged, a whole row of a program, or past the norm's register tile (4096 and 16384 features: the norm
refuses the last). The narrow copies' (the choice `narrow_copies`): the GPU; the dtype the decoder computes
in; its layers plain or scanned; one microbatch an update, two accumulated, or one batch read in two parts.
The MoE router's (the choice `router`): the GPU; its experts (Qwen1.5-MoE's 60, padded to a warpgroup's 128,
Qwen3-MoE's 128, Qwen3-Next's 512); the experts a token chooses; their weights renormalized over the chosen or
as scored. The MoE routed sums' (the choice `routed_sum`): the GPU; the routes' gather, whose reverse sums a
token's routes, or their weighed combine; the rows' dtype; the experts a token chooses.
The prologue pullback's (the choice `prologue_pullback`): the GPU; the gated product its down projection's
prologue forms; its rows' dtype.
The in-context memories' (the choice `memory_form`): TTT-Linear's or Titans' linear memory; whole rows of one
document or rows padded left and right of it (no GPU: its form is XLA's arithmetic, its cells the CPU's)."""

SEEDED: dict[str, tuple[tuple[int, tuple[str, ...]], ...]] = {
    "decode": (
        (5268, ("sm90", "dense", "mha-8", "plain", "float32", "64", "rime")),
        (5404, ("sm80", "dense", "gqa-16-8", "softcap", "float32", "128", "rime")),
    ),
    "fused_gemm": (
        (5416, ("sm90", "both", "silu-residual", "bfloat16")),
    ),
    "low_rank": (
        (5407, ("sm80", "8", "bias", "float32")),
        (5418, ("sm90", "8", "none", "bfloat16")),
    ),
    "nvfp4": (
        (5408, ("sm80", "128", "256", "bfloat16")),
        (5419, ("sm90", "128", "256", "float32")),
    ),
    "blockwise_fp8": (
        (5415, ("sm90", "128", "1", "float32", "none")),
    ),
    "recurrence": (
        (5330, ("sm90", "gated delta net", "mosaic_gpu", "bfloat16", "one")),
        (5330, ("sm90", "rated scan", "pallas", "bfloat16", "packed")),
        (5409, ("sm80", "gated delta net", "fla", "bfloat16", "packed")),
        (5409, ("sm80", "rated scan", "pallas", "bfloat16", "one")),
        (5409, ("sm80", "rated scan", "mosaic_gpu", "bfloat16", "one")),
    ),
    "short_conv": (
        (5411, ("sm80", "0.8b", "bfloat16", "packed")),
        (5441, ("sm90", "0.8b", "bfloat16", "one")),
        (5441, ("sm90", "0.8b", "float32", "one")),
        (5441, ("sm90", "9b", "bfloat16", "one")),
        (5441, ("sm80", "9b", "float32", "one")),
    ),
}
"""Each family's cases a ledger row names, by the row, its axis values in `AXES`' order: its cells take them
whatever the covering takes besides (`covering`), so the row's own case proves it closed."""

CELLS: dict[str, tuple[str, str]] = {
    "attention_kernels": ("attention_kernels_matrix", "a_kernels_training_step_is_on_par"),
    "sparse_attention": ("sparse_attention_matrix", "a_sparse_attention_step_is_on_par"),
    "decode": ("decode_matrix", "a_decode_step_is_on_par"),
    "gemm": ("gemm_matrix", "a_gemm_training_step_is_on_par"),
    "fused_gemm": ("fused_gemm_matrix", "a_fused_gemm_training_step_is_on_par"),
    "join": ("join_matrix", "a_joined_layers_training_step_is_on_par"),
    "gated_mlp": ("gated_mlp_matrix", "a_fused_mlps_training_step_is_on_par"),
    "low_rank": ("low_rank_matrix", "an_adapted_projections_training_step_is_on_par"),
    "nvfp4": ("nvfp4_matrix", "an_nvfp4_products_training_step_is_on_par"),
    "blockwise_fp8": ("blockwise_matrix", "a_blockwise_fp8_product_is_on_par"),
    "mxfp8": ("mx_matrix", "an_mxfp8_product_is_on_par"),
    "linear_ce": ("linear_ce_matrix", "a_linear_ce_loss_is_on_par"),
    "sinkhorn": ("sinkhorn_matrix", "a_sinkhorn_normalized_softmax_is_on_par"),
    "memory_blend": ("memory_blend_matrix", "a_memory_blend_is_on_par"),
    "mixed_sources": ("mixed_sources_matrix", "a_mixed_read_is_on_par"),
    "recurrence": ("recurrence_matrix", "a_recurrences_training_step_is_on_par"),
    "recurrence_tpu": ("recurrence_matrix", "a_recurrences_training_step_on_a_tpu_is_on_par"),
    "short_conv": ("short_conv_matrix", "a_short_convs_training_step_is_on_par"),
    "selective_scan": ("selective_matrix", "a_selective_scan_is_as_exact_as_mamba_ssm"),
    "channel_walk": ("walk_matrix", "a_channel_walks_training_step_is_on_par"),
    "delta_decode": ("delta_decode_matrix", "a_decode_token_is_on_par"),
    "norm_swiglu": ("norm_swiglu_matrix", "a_fused_entrys_training_step_is_on_par"),
    "narrow_copies": ("narrow_copies_matrix", "a_narrow_copy_training_run_is_on_par"),
    "router": ("router_matrix", "a_routers_choice_is_on_par"),
    "routed_sum": ("routed_sum_matrix", "a_routed_sum_is_on_par"),
    "prologue_pullback": ("prologue_pullback_matrix", "a_prologue_pullback_is_on_par"),
    "memory": ("memory_matrix", "a_memorys_training_step_is_on_par"),
}
"""Each family's matrix cell function, by its module and name (`gpu_flow.cell`)."""


def cells_on(family: str, place: str) -> list:
    """`family`'s matrix cells `place` runs (`"gpu"`, `"tpu"` or `"cpu"`), each pinned to its case's device
    (`gpu_flow.cells_of`): those pinned to a GPU's generation, to a TPU's, or to none. Its flow there runs
    them all (`FLOWS`, `TPU_FLOWS`), the one place they run."""
    return [cell for cell in gpu_flow.cells_of(check(family)) if _place(cell.generation) == place]


def _place(generation: str | None) -> str:
    """Where a cell pinned to `generation` runs: the CPU where it is pinned to none, a GPU where its
    generation states a CUDA capability, else a TPU."""
    if generation is None:
        return "cpu"
    return "gpu" if targets.capability(generation) is not None else "tpu"


def on_its_gpus(family: str):
    """The mark of `family`'s GPU flow: the generations its cells are pinned to (`cells_on`), none where it
    holds none, which no GPU tier selects (tools/armada/pins.py's `gpus`)."""
    return _pinned_to(cells_on(family, "gpu"))


def in_parts_on_its_gpus(family: str, count: int):
    """`family`'s GPU flow in `count` parts (`gpu_flow.in_parts`), each marked with the generations of the
    cells it holds (`gpu_flow.parted` of `cells_on`), as `on_its_gpus` marks a whole flow: a tier runs a part
    on a generation's GPU only where it holds cells of that generation, and a part holding none on no GPU."""
    cells = cells_on(family, "gpu")
    return gpu_flow.in_parts(count, marked=lambda part: _pinned_to(gpu_flow.parted(cells, part, count)))


def _pinned_to(cells: Iterable) -> pytest.MarkDecorator:
    """The `generations` mark of the GPUs `cells` are pinned to."""
    return pytest.mark.generations(*sorted({cell.generation for cell in cells}))


FLOWS: dict[str, str] = {
    "attention_kernels": "tests/test_gpu_attention.py::test_the_attention_kernels_matrix_holds_on_this_gpu",
    "sparse_attention": "tests/test_gpu_attention.py::test_the_sparse_attention_matrix_holds_on_this_gpu",
    "decode": "tests/test_gpu_attention.py::test_the_decode_matrix_holds_on_this_gpu",
    "mixed_sources": "tests/test_gpu_attention.py::test_the_mixed_sources_matrix_holds_on_this_gpu",
    "gemm": "tests/test_gpu_gemm.py::test_the_gemm_matrix_holds_on_this_gpu",
    "fused_gemm": "tests/test_gpu_gemm.py::test_the_fused_gemm_matrix_holds_on_this_gpu",
    "join": "tests/test_gpu_gemm.py::test_the_join_matrix_holds_on_this_gpu",
    "low_rank": "tests/test_gpu_gemm.py::test_the_low_rank_matrix_holds_on_this_gpu",
    "nvfp4": "tests/test_gpu_gemm.py::test_the_nvfp4_matrix_holds_on_this_gpu",
    "blockwise_fp8": "tests/test_gpu_gemm.py::test_the_blockwise_matrix_holds_on_this_gpu",
    "mxfp8": "tests/test_gpu_gemm.py::test_the_mx_matrix_holds_on_this_gpu",
    "linear_ce": "tests/test_gpu_gemm.py::test_the_linear_ce_matrix_holds_on_this_gpu",
    "prologue_pullback": "tests/test_gpu_gemm.py::test_the_prologue_pullback_matrix_holds_on_this_gpu",
    "gated_mlp": "tests/test_gpu_gated_mlp.py::test_the_gated_mlp_matrix_holds_on_this_gpu",
    "recurrence": "tests/test_gpu_recurrence.py::test_the_recurrence_matrix_holds_on_this_gpu",
    "short_conv": "tests/test_gpu_recurrence.py::test_the_short_conv_matrix_holds_on_this_gpu",
    "selective_scan": "tests/test_gpu_recurrence.py::test_the_selective_scan_matrix_holds_on_this_gpu",
    "channel_walk": "tests/test_gpu_recurrence.py::test_the_channel_walk_matrix_holds_on_this_gpu",
    "delta_decode": "tests/test_gpu_recurrence.py::test_the_delta_decode_matrix_holds_on_this_gpu",
    "norm_swiglu": "tests/test_gpu_numerics.py::test_the_norm_swiglu_matrix_holds_on_this_gpu",
    "sinkhorn": "tests/test_gpu_numerics.py::test_the_sinkhorn_matrix_holds_on_this_gpu",
    "memory_blend": "tests/test_gpu_numerics.py::test_the_memory_blend_matrix_holds_on_this_gpu",
    "narrow_copies": "tests/test_gpu_training.py::test_the_narrow_copies_matrix_holds_on_this_gpu",
    "router": "tests/test_gpu_models.py::test_the_router_matrix_holds_on_this_gpu",
    "routed_sum": "tests/test_gpu_models.py::test_the_routed_sum_matrix_holds_on_this_gpu",
}
"""Each family's GPU flow, by pytest node id: every cell of its matrix a GPU runs (`cells_on`), each on its
own GPU."""

TPU_FLOWS: dict[str, str] = {
    "attention_kernels":
        "tests/test_attention_splash.py::test_the_attention_kernels_matrix_holds_on_this_tpu",
    "decode": "tests/test_attention_splash.py::test_the_decode_matrix_holds_on_this_tpu",
    "recurrence_tpu": "tests/test_ssd_kernel.py::test_the_recurrence_matrix_holds_on_this_tpu",
}
"""Each family's TPU flow on the TPU tier (`-m tpu`), by pytest node id."""


def ops() -> dict[str, list]:
    """Every kernel op Dew's dispatches serve (`selection.Op`), by its choice (`tools/kernel_choices.ops`,
    which writes `dew.kernels.Kernels` from them)."""
    from tools import kernel_choices

    return kernel_choices.ops()


def head_shapes(case: dict[str, str], heads: dict[str, tuple[int, int]]) -> tuple:
    """An attention family's case's query heads and key heads (by its `heads` axis, `heads`' table), head
    width and dtype, as its cells draw them."""
    query_heads, kv_heads = heads[case["heads"]]
    return query_heads, kv_heads, int(case["width"]), jnp.dtype(case["dtype"])


def check(family: str):
    """`family`'s matrix cell function (`CELLS`)."""
    module, name = CELLS[family]
    return getattr(importlib.import_module(module), name)


def combinations(axes: Mapping[str, Sequence]) -> list[dict]:
    """Every combination of `axes`' values (each axis's values by its name), in their order: a family's are
    `combinations(AXES[family])`."""
    return [dict(zip(axes, values, strict=True)) for values in itertools.product(*axes.values())]


@functools.cache
def supported(family: str, combination: tuple[tuple[str, str], ...]) -> bool:
    """Whether `family`'s route serves `combination` (its axis-value pairs), read from the route's own
    analyses by the family's cell module (`supported` there)."""
    return importlib.import_module(CELLS[family][0]).supported(dict(combination))


def served(family: str, combination: tuple[tuple[str, str], ...]) -> bool:
    """Whether `family`'s route serves `combination` as a run takes it (a declared cell's check): its cell
    module's `served` where its launches' forms are certification's, else the
    route's own analyses (`supported`)."""
    module = importlib.import_module(CELLS[family][0])
    return module.served(dict(combination)) if hasattr(module, "served") else supported(family, combination)


def supported_pairs(
        family: str, *,
        already: Collection[tuple[tuple[str, str], tuple[str, str]]] = (),
) -> set[tuple[tuple[str, str], tuple[str, str]]]:
    """Every pair of axis values (each an axis and its value) that some combination the route serves holds.
    A combination whose pairs are all held already adds none whatever its route does, so it is not asked
    (`supported` traces a step): the set is the same, each pair asked of the combinations until one serves
    it. Pairs already in `already` (e.g. a family's declared cells, row 11649) seed the seen set so
    combinations adding no uncovered pair skip tracing."""
    pairs = set(already)
    for combination in combinations(AXES[family]):
        holds = gpu_flow.held(combination, values=False)
        if not holds <= pairs and supported(family, tuple(combination.items())):
            pairs |= holds
    return pairs


def matrix_cell(family: str, cases: Sequence[tuple[str, ...]], *, ids: Callable = "-".join,
                pinned: bool = True) -> Callable:
    """Marks a cell function `family`'s matrix cells (`gpu_flow.cell`) over `cases`, each its axis values in
    `AXES`' order, taken as `case` and covering the combination it names, its id `ids` of it; each pinned to
    its generation's own device (`generation_support.pinned`) unless not `pinned` (a family the CPU runs)."""
    params = [pytest.param(case, marks=generation_support.pinned(case[0])) if pinned else case
              for case in cases]

    def covers(case: tuple[str, ...]) -> dict[str, str]:
        return dict(zip(AXES[family], case, strict=True))

    def marked(check: Callable) -> Callable:
        return gpu_flow.cell(family, covers=covers)(pytest.mark.parametrize("case", params, ids=ids)(check))

    return marked


def traced_routes(name: str, traced: Callable, *shapes, **chosen: str) -> list:
    """The routes (`generation.routes`) of `traced` traced at `shapes` (`jax.eval_shape`) as the GPU
    generation `name` within an abstract mesh of one of its devices, the choices `chosen` names: a cell
    module's read of the kernel its route takes (`supported`)."""
    mesh = generation.gpu_mesh(Mesh(np.array(jax.devices()[:1]), ("data",)), name)
    with (generation.assumed(name), jax.sharding.use_abstract_mesh(mesh), generation.chosen(**chosen),
          generation.routes() as routes):
        jax.eval_shape(traced, *shapes)
    return routes


def ran_alone(routes, ran: tuple[str, str], choices: Collection[str], kept: Collection[str] = ("xla",)):
    """Asserts a cell's recorded `routes` (`generation.routes`) ran `ran`, its choice and kernel, and every
    choice outside `choices` on a kernel of `kept`."""
    recorded = {(found.choice, found.kernel) for found in routes}
    unnamed = sorted(pair for pair in recorded if pair[0] not in choices and pair[1] not in kept)
    assert ran in recorded and not unnamed, (sorted(recorded), unnamed)


def covered(family: str) -> list[tuple[str, dict[str, str]]]:
    """Each registered cell of `family` by its label beside the combination it covers (`gpu_flow.covered`)."""
    return gpu_flow.covered(check(family))


def covering(family: str) -> list[tuple[str, ...]]:
    """Combinations the route serves in which every supported pair occurs (`pairwise`), each as its values in
    `AXES`' order, the family's seeded cases (`SEEDED`) first. A family's cell module takes these as its
    cases, regenerated where its axes or its route's support change (tests/test_kernel_matrix.py fails until
    they are)."""
    served = [combination for combination in combinations(AXES[family])
              if supported(family, tuple(combination.items()))]
    seeded = [dict(zip(AXES[family], case, strict=True)) for _, case in SEEDED.get(family, ())]
    return [tuple(combination.values()) for combination in pairwise(served, seeded)]


def product_covering(axes: Mapping[str, Sequence], *, pairs: bool = True) -> list[tuple]:
    """A test's cases over the product of `axes` (each a parameter's values by its name), as
    `pytest.mark.parametrize` takes them: the fewest holding every pair of two parameters' values (or, where
    not `pairs`, every value of each), chosen greedily in the product's order (`gpu_flow.greedy`), so a sweep
    of axes no case reads together runs its pairs, not its product. Values are compared by position, so any
    value (a dict, a dtype) serves."""
    indexed = combinations({name: range(len(values)) for name, values in axes.items()})
    left = {item for combination in indexed for item in gpu_flow.held(combination)
            if pairs or len(item) == 1}
    chosen = gpu_flow.greedy(indexed, left)
    return [tuple(values[indexed[index][name]] for name, values in axes.items()) for index in chosen]


def product_params(axes: Mapping[str, Sequence], *, pairs: bool = True) -> list:
    """`product_covering`'s cases as `pytest.param`s for the argument names `axes`' keys join (a key naming
    several, comma-separated, takes a tuple or a `pytest.param` of as many values a case), each case's marks
    its values' and its id theirs joined: `pytest.mark.parametrize(",".join(axes), product_params(axes))`."""
    def parts(name: str, value) -> tuple[tuple, tuple, str]:
        if isinstance(value, type(pytest.param(None))):
            return tuple(value.values), tuple(value.marks), value.id or "-".join(map(_named, value.values))
        spread = tuple(value) if "," in name else (value,)
        return spread, (), "-".join(map(_named, spread))

    params = []
    for case in product_covering(axes, pairs=pairs):
        found = [parts(name, value) for name, value in zip(axes, case, strict=True)]
        params.append(pytest.param(*(value for values, _, _ in found for value in values),
                                   marks=[mark for _, marks, _ in found for mark in marks],
                                   id="-".join(label for _, _, label in found)))
    return params


def _named(value) -> str:
    """A case value's part of its id: a dtype's or function's name, else its text."""
    return getattr(value, "__name__", None) or str(value)


def pairwise(served: list[dict], seeded: list[dict],
             cost: Callable[[dict], float] | None = None) -> list[dict]:
    """Combinations of `served` (each an axis's value by its name) in which every pair of axis values some
    served combination holds occurs: `seeded` first, then the fewest others holding the pairs left, chosen
    as `gpu_flow.greedy` chooses (by `cost` where given)."""
    def pairs(group: list[dict]) -> set:
        return set().union(*(gpu_flow.held(combination, values=False) for combination in group))

    left = pairs(served) - pairs(seeded)
    return [*seeded, *(served[index] for index in gpu_flow.greedy(served, left, values=False, cost=cost))]
