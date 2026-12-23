"""The grouped matmul's kernel launches, which the GEMM template (`kernels.gemm`) runs and
differentiates (`dew.nn.moe.expert_projection` through it); XLA's portable products are
`kernels.xla_products`.

Three products, in MaxText's megablox shape: the forward `gmm`, the input gradient `gmm` against the
transposed kernel, and the kernel gradient `tgmm`. Each is a template launch (`templates.base`) with
its implementations taken per call in a fixed order among those that run it: the template's Pallas Mosaic
kernels (`templates.gemm.mosaic_gpu`, route 'mosaic') on their instruction family's bundle, a GPU's or a
TPU core's (`templates.mosaic_tpu.MXU`), and CUTLASS's grouped GEMMs (`kernels/cutlass`, the dew-cutlass
wheel) where it is installed, a vendored kernel that runs on its declared cells (`DECLARED`) and by name
(`generation.chosen`); a call neither takes is XLA's (`jax.lax.ragged_dot`). The grouped
selector (`GROUPED`) reads which products they compute exactly (the product's declaration,
`templates.product.declared`) and which launch takes a call. They run only for their target's
lowering, CUDA's or a TPU's (`xla_products._on_platform`), chosen where the call lowers
(`jax.lax.platform_dependent`), so a CPU computation on a GPU host lowers to `jax.lax.ragged_dot`; an
explicit request interprets them on the CPU, as the CPU suite checks them.

Each launch's config is the one it derives for the GPU from facts, the same on every run; nothing ranks
configs.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import math
from collections.abc import Callable, Iterator
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from dew import _cache
from dew._rime import composites as _rime_composites, rows_dispatch
from dew._rime.op_work import eight

from . import generation, selection, targets, tuning
from .generation import INHERENT
from .grouped_cells import (
    BEHIND,
    CUTLASS_FORWARD,
    MEASURED,
    NARROW_TGMM_CELLS,
    REFERENCE,
    SCOREBOARDS,
    TEMPLATE,
    TOGETHER,
    Kind,
    Made,
    Timed,
    timings,
)
from .grouped_cutlass import CutlassGmm, CutlassTgmm
from .grouped_launch import _GroupedLaunch, tgmm_gather, walked_rows
from .grouped_mosaic import MosaicGmm, _Mosaic
from .grouped_mosaic_tgmm import MosaicTgmm
from .templates import base
from .templates.gemm import tiling
from .templates.gemm.hooks import NO_HOOKS, Hooks, StatedEpilogue, StatedPrologue, given_hook
from .templates.product import Product


def stage_choice(choice: generation.Choice) -> str | None:
    """An explicit portable product takes its producer and consumer with it."""
    if selection.forced(generation.Choice.GROUPED_MATMUL) == 'xla':
        return 'xla'
    return selection.forced(choice)


def required(stages: tuple[generation.Choice, ...]) -> tuple[generation.Choice, ...]:
    """Stages the selected tile must execute, including a widening read with no callback."""
    return tuple(stage for stage in stages if stage_choice(stage) == 'fused')


@dataclasses.dataclass(frozen=True)
class GroupedCase:
    """A grouped product as the grouped selector reads it (`GROUPED`): whether the kernels run on its target
    (`placed`: a GPU of sm80 on, or a TPU; the template's dispatch runs in the branch its platform places),
    whether they see its operands whole (`whole`: no automatic mesh axis splits them,
    `dew.nn.sharding.automatic_axes`), the `product` it declares, its `extents`, its launches bound to it
    (`call`) and the `kind` of call it is (`Kind`, as `gmm_call` and `tgmm_call` state it), which with the
    device's generation is its cell (`DECLARED`)."""

    placed: bool
    whole: bool
    product: Product
    call: base.Call
    kind: Kind
    extents: tuple[int, int, int]
    """Its product's rows, depth and width (`_extents_of`): a kernel gradient's rows the ones it sums over,
    a product's those it walks (`_rows_of`)."""

    @functools.cached_property
    def taken_whole(self) -> bool:
        """Whether a Mosaic GPU family bundle takes the call whole, paired and tabled as it is
        (`_Mosaic._families` of its bound launch), its families searched once a case."""
        bound = self.call.bound.get(MosaicGmm.name)
        if bound is None:
            return False
        op, ba = bound
        return isinstance(op, _Mosaic) and bool(op._families(ba, self.call.target))
    paired: bool = False
    """Whether it is several products in one launch (`_compound`): a pair's (`gmm_call`'s `paired`), matrices
    side by side (`beside`) or products chained (`chained`), which Mosaic GPU's launch alone takes."""
    groups: int = 1
    """Its group sizes' count (`gmm_call`'s and `tgmm_call`'s third argument), a dense call's one."""
    required: tuple[generation.Choice, ...] = ()
    derived: bool = False
    """Whether a reverse pass asks for the product (`gemm`'s input gradients, every kernel gradient): a role
    its dispatch carries, which a primal's product of the same orientation does not (`_rime_direction`)."""
    """The same stage requirements used to bind and select the launch."""
    stated: tuple = dataclasses.field(kw_only=True, compare=False, repr=False)
    """The arguments and options its call was bound from (`gmm_call`'s, `tgmm_call`'s), which its launch
    takes as stated where the route hands its epilogue off (`_output_launch`): the one statement of the call
    its bindings and its launch read (`case_launch`)."""

    @property
    def gathered(self) -> bool:
        """Whether its rows are gathered from the tokens by a table (`gmm_call`'s `gather`)."""
        return self.kind.gathered

    @property
    def scattered(self) -> bool:
        """Whether its rows land where a table says (`gmm_call`'s `scatter`)."""
        return self.kind.scattered

    def tiled_hooks(self, name: str) -> bool:
        """Whether the launch of this name can run both complete hook programs on its grouped rows."""
        bound = self.call.bound.get(name)
        if bound is None:
            return True
        op, ba = bound
        if not isinstance(op, _GroupedLaunch):
            return True  # a launch no grouped template makes binds no hook of its own
        if not op.tiled_hooks(ba):
            return False
        from .templates.gemm.locality import dense_needs
        if self.kind.dense and dense_needs(ba.arguments['hooks']):
            tile = op.pinned(ba)
            if tile is None:
                return self.call.eligible(name)
            # A pin the hook's span refuses hands the call off; one refused for another reason is the
            # pin's own refusal (`tuning.taken` raises it).
            return op.legal(ba, tile, self.call.target) or op.dense_hook_geometry(ba, tile, self.call.target)
        return True

    @property
    def cell(self) -> tuple[str | None, Kind]:
        """Its cell among `DECLARED`: its target's generation, whose receipts alone time it (one instruction
        family's generations part in speed against their references, `grouped_cells`), and its kind; a
        product a receipt timed whose matrix holds no cell of its own (its winner its kind's route) its
        kind's."""
        name = self.call.target.generation
        if self.kind.matrix is None or (name, self.kind) in DECLARED:
            return name, self.kind
        return name, self.kind._replace(matrix=None, span=None, formed=False, epilogued=False, groups=None)


_Need = selection.Requirement[GroupedCase]
"""A requirement of a `GroupedCase`."""

SUPPORTS = (
    _Need('capability', lambda case: case.placed, "the kernels need a GPU of sm80 or later", row=INHERENT),
    _Need('placement', lambda case: case.whole,
          "a mesh axis splits the operands, or a shard_map that checks varying axes holds them, and the "
          "kernels see whole arrays", row='ledger 1306'),
    _Need('product', lambda case: case.product.refusal is None, lambda case: case.product.refusal or '',
          row='ledger 1295'),
    _Need('step_sums', lambda case: not (case.product.promoted and targets.tpu(case.call.target)),
          lambda case: f"{case.call.target.generation}'s MXUs add within a step, which no measurement states "
                       "IEEE", row=INHERENT),
    _Need('extents', lambda case: 0 not in case.extents, "the call has no rows, depth or width",
          row=INHERENT),
)
"""What every launch needs of a grouped product: a process that runs it, whole operands, a product the
kernels compute exactly on the target (its declaration's refusal, the target's tensor rate for its
dtype, no step-by-step sums on a TPU, whose launches do not add them apart), and some extent on each axis
(a product of no rows, depth or width has no tile to launch: XLA's program, its sum of nothing)."""


def _launch_kernel(name: str, *measured: _Need) -> selection.Kernel[GroupedCase]:
    """`GROUPED`'s kernel for the launches implementation `name` runs: `SUPPORTS`, then its own
    eligibility for the call (`Template.eligible`), then what the targets measured of it (`measured`, which
    a call naming it overrides)."""
    return selection.Kernel(name, (*SUPPORTS, _Need(
        'locality', lambda case: case.tiled_hooks(name),
        "the grouped hook needs rows or columns outside the launch fragment; run its whole program",
        row='ledger 13734', kind='handoff'), _Need(
        'pair', lambda case: not case.paired or _mosaic_takes(name, case),
        lambda case: f"the {name} launches take no paired product on {case.call.target.generation}, whose "
                     "two products then run apart", row='ledger 2100', kind='handoff'), _Need(
        'tables', lambda case: not (case.gathered or case.scattered) or _mosaic_takes(name, case),
        lambda case: f"the {name} launches read and write no rows through a table on "
                     f"{case.call.target.generation}", row='ledger 1376', kind='handoff'), _Need(
        # Paired or tabled calls no bundle of `name` takes hand on (`pair`, `tables`) before `launch`.
        'launch', lambda case: (((case.paired or case.gathered or case.scattered)
                                 and not _mosaic_takes(name, case)) or case.call.eligible(name)),
        lambda case: f"the {name} launches take no call of these dtypes, widths, side operands or hooks on "
                     f"{case.call.target.generation}", row='ledger 1295'), *measured))


DECLARED_ONLY = _Need('declared', lambda case: DECLARED.get(case.cell, (None,))[0] is CUTLASS,
                      "CUTLASS's launches run on the cells where they measured faster than the template "
                      "(`DECLARED`), and where a call names them",
                      row='measured: the fastest measured route (kernel-templates.md §7)', kind='measured')
"""Keeps CUTLASS off non-declared cells (kernel-templates.md §7)."""

FP32_ALONE = frozenset({'sm80', 'sm90', 'sm103'})
"""The generations whose fp32 product of one group (or dense rows) the launches measured behind XLA's: a
B300's, whose tcgen05 bundle reads fp32 operands unrounded, so the call runs on its mma.sync bundle, an
A100's, whose products are mma.sync's TF32 alike, each behind XLA's product over 12288 rows at Qwen3.5-4B's
MLP shapes, and an H100's, whose fp32 launches derive its mma.sync bundle too, near half XLA's speed over
8192 rows at Qwen3.5-4B's and gpt-oss's widths and behind it at narrow ones; over eight groups ahead of XLA's
ragged dot on all three, so they keep them."""

FP32_MEASURED = _Need('fp32', lambda case: not (
    case.call.target.generation in FP32_ALONE and case.product.compute == jnp.dtype(jnp.float32)
    and not case.product.promoted and (case.kind.dense or case.groups == 1)),
    lambda case: f"{case.call.target.generation}'s launches run an fp32 product on mma.sync, measured behind "
                 "XLA's over one group", row='measured: the fastest measured route (kernel-templates.md §7)',
    kind='measured')
"""Keeps the launches off the fp32 product of one group of the generations that measured it behind XLA's
(`FP32_ALONE`), which XLA's takes."""

def _side_free_dense(case: GroupedCase):
    """A single dense projection or one of its gradients on local operands."""
    if (not case.whole or not case.kind.dense or case.kind.fp8 or case.kind.scattered
            or case.kind.promoted or case.kind.gathered or case.paired
            or case.kind.made is Made.EXACT_KERNEL_GRADIENT):
        return None
    target = case.call.target
    if targets.tpu(target) or not target.memory_rate or not target.multiprocessors:
        return None
    bound = case.call.bound.get(MosaicGmm.name)
    if bound is None:
        return None
    op, ba = bound
    if not isinstance(op, (MosaicTgmm, MosaicGmm)) or op._scaled:
        return None
    hooks = ba.arguments['hooks']
    if (hooks.prologue is not None or ba.arguments.get('beside') or ba.arguments.get('exact_sums')
            or ba.arguments.get('epilogue_operands') or (not op.STAGED_ROWS and hooks.epilogue is not None)):
        return None
    return op, ba, target, target.memory_rate


def _split_k() -> int | None:
    """OpenXLA's split count for this compile, zero for its cost model.
    None denotes the library path without the Triton GEMM pipeline."""
    from .options import DISABLED_PASSES, compiler_setting

    triton = compiler_setting("xla_gpu_enable_triton_gemm")
    if triton is not None and str(triton).lower() in ("false", "0"):
        return None
    disabled = str(compiler_setting(DISABLED_PASSES) or "").split(",")
    enabled = compiler_setting("xla_enable_hlo_passes_only")
    if "splitk-rewriter" in disabled or (enabled and "splitk-rewriter" not in str(enabled).split(",")):
        return 1
    return int(compiler_setting("xla_gpu_experimental_force_split_k") or 0)


def _xla_gradient_scratch(rows: int, depth: int, width: int, result_bytes: int, processors: int, split: int
                          ) -> tuple[int, int]:
    """Partial and padded operand bytes for a dense Blackwell BF16 gradient.

    OpenXLA's SplitKRewriter (`xla/backends/gpu/hlo/transforms/splitk_rewriter.cc`,
    `EstimateGemmCostAfterSplitK` and `ChooseSplitK`) weighs 128-square tiles, with
    proportionally more resident tiles on a narrow axis. Its Blackwell coefficients
    below choose the partition count only. Dew prices the resulting traffic at the
    device's bandwidth. Each partition starts on a 16-byte boundary.
    """
    tile = 128
    area = min(depth, tile) * min(width, tile)
    tiles = (-(-depth // tile)) * (-(-width // tile))
    waves = tiles * area / (processors * tile * tile)
    source_row = (depth + width) * jnp.dtype(jnp.bfloat16).itemsize
    accumulator = depth * width * jnp.dtype(jnp.float32).itemsize

    def padded(parts):
        unit = parts * (16 // jnp.dtype(jnp.bfloat16).itemsize)
        aligned = -(-rows // unit) * unit
        return aligned * source_row if aligned != rows else 0

    if split:
        return (0, 0) if split == 1 else (split * accumulator, padded(split))
    compute = 100.0 * 2 * area
    read = source_row * rows
    launch = 1.21563e8
    best = max(compute * rows * max(1, waves), (read + result_bytes) * 0.0848863)
    picked = (0, 0)
    # Once the reduction alone costs as much as the best walk, every larger
    # power of two loses regardless of its wave count or alignment.
    split = 2
    while True:
        partial = split * accumulator
        merge = launch + (partial + result_bytes) * 189.711
        if merge >= best:
            break
        walk = max(compute * (-(-rows // split)) * max(1, waves * split),
                   (read + partial) * 0.0848863)
        aligned = padded(split)
        padding = 2 * launch + read * 189.711 if aligned else 0
        if (cost := walk + merge + padding) < best:
            best = cost
            picked = partial, aligned
        split *= 2
    return picked


def _padded_region(case: GroupedCase, *, checked=None):
    """Price actual padded inputs, stores and slices against the direct dot and
    its split workspace. All three products use the same logical M, K, N order."""
    checked = _side_free_dense(case) if checked is None else checked
    if checked is None:
        return None
    op, ba, target, memory_rate = checked
    hooks = ba.arguments['hooks']
    families = op._families(ba, target)
    if not families:
        return None
    extents, whole = op._whole_extents(ba, families[0])
    # The launch resolves pins and opt-in tuning picks. A quote based on a
    # different, derived tile must not preempt that choice.
    if whole == extents or op.chosen(ba) is not None:
        return None
    tile = op.eligible_tile(ba, target)
    if tile is None:
        return None
    # A swapped walk aligns in the exchanged orientation. Read the actual launch's
    # abstract operands, then account for their padding in the caller's order.
    ran, _ = op._ran(ba, tile, target)
    whole_depth, contraction, whole_width = op._generated_extents(ran)
    depth, rows, width = case.extents
    if contraction is None:
        rows, depth = depth, rows
    whole_rows = rows if contraction is None else contraction
    if tile.swapped:
        whole_depth, whole_width = whole_width, whole_depth
    if (whole_depth, whole_rows, whole_width) == (depth, rows, width):
        return None
    walk = op._priced(ba, tile, target)
    if walk is None:
        return None
    from dew.nn.precision import at_least_fp32

    from . import fused_gemm, gemm_xla
    from .templates import copies
    from .templates.gemm import pricing
    from .templates.gemm.hooks import hook_forms

    tokens = ba.arguments['tokens']
    rhs = ba.arguments['cotangent' if op.STAGED_ROWS else 'kernel']
    tok_sz, cot_sz = jnp.dtype(tokens.dtype).itemsize, jnp.dtype(rhs.dtype).itemsize
    out_dtype = jnp.dtype(ba.arguments['out_dtype'])
    out_sz = out_dtype.itemsize
    epilogue = hooks.epilogue
    wide = at_least_fp32(case.product.compute)
    lhs_axis = 0 if op.STAGED_ROWS else 1
    rhs_axis = 0 if op.STAGED_ROWS else 2 if ba.arguments['trans_rhs'] else 1
    dot_dtype = jnp.dtype(
        gemm_xla.direct_dtype(tokens, lhs_axis, rhs, rhs_axis, out_dtype, case.product.precision, wide)
        if not ba.arguments['interpret'] and epilogue is None else wide)
    dot_bytes = depth * width * dot_dtype.itemsize
    operand_bytes = float(rows * (depth * tok_sz + width * cot_sz))
    dot_hbm_s = (operand_bytes + dot_bytes) / memory_rate
    family = op.launch_family(ba, tile, target)
    step_flops = 2 * tile.block_m * pricing.tile_columns(tile, family) * tile.block_k
    achievable_rate = walk.multiprocessors * step_flops / walk.step_seconds
    # Even a compute-bound projection pays for full materialization when the
    # original row stride is not a legal TMA stride. A bounded final tile
    # on a whole stride can keep the template's ordinary route.
    minor = (tokens.shape[-1], rhs.shape[-1], width)
    unaligned = any(not copies.whole_rows(size, dtype) for size, dtype in zip(
        minor, (tokens.dtype, rhs.dtype, out_dtype), strict=True))
    if not unaligned and (not op.STAGED_ROWS or dot_hbm_s < 2 * rows * depth * width / achievable_rate):
        return None
    split = _split_k()
    partial, aligned = _xla_gradient_scratch(rows, depth, width, dot_bytes, walk.multiprocessors,
                                             1 if split is None else split)
    if not partial and min(depth, width) == 1:
        # A vector dot can instead lower to a multiply followed by a reduction
        # (`gemm_xla.direct_dtype`). Bound the live products between the two.
        partial = rows * dot_bytes
    merged = epilogue is not None or dot_dtype != out_dtype
    passes = []
    staged = 0
    for original, padded, size in ((rows * depth, whole_rows * whole_depth, tok_sz),
                                   (rows * width, whole_rows * whole_width, cot_sz)):
        if original != padded:
            staged += padded * size
            passes.append(float((original + padded) * size))
    original, padded = depth * width, whole_depth * whole_width
    if tile.splits > 1:
        # The forward and the weight gradient can share a padded input.
        # Replacing a split must fit in the partials' own storage even
        # when that input remains live for the forward projection.
        staged = padded * tile.splits * jnp.dtype(jnp.float32).itemsize
    elif original != padded or tile.swapped:
        staged += padded * out_sz
        if not tile.swapped:
            passes.append(float((original + padded) * out_sz))
    xla_walk = None
    if partial:
        # XLA stores fp32 partials and reads them for the reduction. A trailing
        # conversion or hook shares that reduction and its output store.
        extra = partial + aligned - (dot_bytes if merged else 0)
        launches = 1 + int(not merged) + 2 * bool(aligned)
        xla_walk = dot_hbm_s + 2 * extra / memory_rate + launches * (target.launch_seconds or 0.0)
    if merged:
        consumers = jax.make_jaxpr(
            lambda sums: gemm_xla.stored_through(epilogue, sums[None], out_dtype)[0]
        )(jax.ShapeDtypeStruct((depth, width), dot_dtype)).jaxpr
    else:
        consumers = None
    region = fused_gemm.Region(
        rows=depth, depth=rows, width=width, operands=case.product.compute, result=dot_dtype,
        precision=case.product.precision, operand_bytes=operand_bytes, consumers=consumers,
        captured_bytes=0.0, output_bytes=float(depth * width * out_sz), forms=hook_forms(family),
        launches=(walk.seconds(tile.splits), xla_walk), extra_passes=tuple(passes))
    temporary = partial + aligned if partial else dot_bytes if merged else 0
    # XLA's CublasLtBackend::GetDefaultConfig reserves 4 MiB alongside the
    # result until autotuning chooses an algorithm with a known workspace.
    library = 4 << 20 if split is None else 0
    return region, temporary + library <= staged


def _vector(case: GroupedCase) -> bool:
    """An ordinary matrix or equal groups of rows (`batched_gemm`'s fold
    of per-example matrices). A group may span several warp tiles. One row
    reads its matrix with its depth contiguous where it lies so."""
    from .templates.gemm import row_tiles

    binding = case.call.bound.get(MosaicGmm.name)
    if binding is None or not _drawn(case):
        return False
    args = binding[1].arguments
    hooks, sizes = args['hooks'], args['sizes']
    groups = args['kernel'].shape[0]
    uniform = case.kind.dense or (row_tiles.static(sizes) and groups == case.groups
                                   and bool((sizes * groups == case.extents[0]).all()))
    return (uniform and not case.paired and not case.gathered and not case.scattered
            and (not args['trans_rhs'] or case.extents[0] == 1)
            and args.get('first') is None and not case.kind.promoted and not targets.tpu(case.call.target)
            and hooks.epilogue is None and hooks.prologue is None and not hooks.out_dtypes
            and args['tokens'].dtype == args['kernel'].dtype and args['tokens'].dtype in (
                jnp.float16, jnp.bfloat16) and jnp.dtype(args['out_dtype']) in (
                    jnp.float16, jnp.bfloat16, jnp.float32))


def _drawn(case: GroupedCase) -> bool:
    """A product of rows by a matrix, no derivative's: a forward, or a draw's (`_cache.EXPERT_WIRE`, where
    no derivative is taken) reading its matrix transposed where it lies depth-contiguous, whose walk the
    call's kind states as an input gradient's."""
    return case.kind.made is Made.FORWARD or (
        bool(_cache.EXPERT_WIRE.value) and case.kind.made is Made.INPUT_GRADIENT)


def under_a_tile(rows: int) -> bool:
    """Whether a product's `rows` fill less than one tile of a GPU launch's walk (a decode step's few), which
    would pad them, a launch of its own, and multiply rows no token holds; none where a caller names the
    kernel of its grouped products."""
    from .templates.mosaic_sm80 import MmaIssuer

    return (generation.backend() == "gpu" and rows < MmaIssuer.rows
            and selection.forced(generation.Choice.GROUPED_MATMUL) in (None, "xla"))


def _decode_dot(case: GroupedCase) -> bool:
    """A draw's rows that fit one warp's matrix tile: its local rows as the executed product holds them, a
    prompt's or a verified block's past them keeping their own tiles and epilogues."""
    from .templates.mosaic_sm80 import MmaIssuer

    target = case.call.target
    if (not _cache.EXPERT_WIRE.value or not case.kind.dense or not _drawn(case) or case.kind.fp8
            or case.kind.promoted or not case.whole or case.product.refusal
            or case.product.compute not in (jnp.float16, jnp.bfloat16) or case.extents[0] > MmaIssuer.rows):
        return False
    binding = case.call.bound.get(MosaicGmm.name)
    if binding is None:
        return False
    op, ba = binding
    if not isinstance(op, MosaicGmm) or op._scaled or op.chosen(ba) is not None:
        return False
    if ba.arguments['trans_rhs']:
        return not case.required
    if not target.tmem_columns:
        return False
    if ba.arguments.get("joined") is not None or ba.arguments.get("chained"):
        return False
    heights = (family.rows for family in op._families(ba, target) if family.gathers_four_rows)
    return MmaIssuer.rows < min(heights, default=0)


def _rime_gemv(case: GroupedCase) -> bool:
    """A draw's decode rows (`_decode_dot`) by one plain matrix lying depth-contiguous (`trans_rhs`, a
    server's `readers_layout`), no hook on either side: Rime's decode GEMV (`rime.splitk_gemv`) reads
    the matrix where it lies, every width unpadded, one launch, where XLA's program merges sibling products
    by copying their matrices side by side."""
    if not _decode_dot(case) or case.paired:
        return False
    args = case.call.bound[MosaicGmm.name][1].arguments
    hooks = args['hooks']
    return (args['trans_rhs'] and hooks.epilogue is None and hooks.prologue is None and not hooks.out_dtypes
            and args['tokens'].dtype == args['kernel'].dtype)


def _rime_product(case: GroupedCase) -> bool:
    """A product `_rime_launch` hands Rime's GEMMs, before Rime's own planner judges it (`_rime_plan`): where
    `_rime_unfit` finds nothing it carries that Rime's launch does not take."""
    return _rime_unfit(case) is None


def _rime_unfit(case: GroupedCase) -> str | None:
    """What `case` carries that Rime's launch does not take, None where nothing: on a GPU, every operand
    whole, no pair, FP8 scales or promoted sum, no tile a caller pinned for the template's launch
    (`tuning.pinned`), hooks its programs say (a kernel gradient's none, one over a Parted prologue's
    ranges none), no epilogue over grouped rows its groups may not all cover (its rows past them hold the
    epilogue of a zero sum, which Rime writes as zeros), and no side matrices, joined rows or chained
    products. Its dtypes, its matrix's orientation (`b_layout`) and its groups' rows, routed or not, are the
    planner's to judge. A kernel gradient is `rime.grouped_tgmm`'s, its rows'
    groups summed apart (a dense one's one group, `[1, K, N]` as the template's), the cotangent's rows
    gathered where a table reads them (`gathered_steps`)."""
    gradient = case.kind.made is Made.KERNEL_GRADIENT
    if not case.placed or targets.tpu(case.call.target):
        return "no CUDA GPU of sm80 or later runs the call"
    if not case.whole:
        return "a mesh axis splits the operands"
    if case.product.refusal is not None:
        return case.product.refusal
    if case.paired:
        return "a pair of products in one call"
    if case.kind.fp8:
        return "FP8 scales"
    if case.kind.promoted:
        return "fp32 sums asked above the default precision (a promoted product's exact sums)"
    if gradient and case.scattered:
        return "a kernel gradient of scattered rows"
    binding = case.call.bound.get(MosaicGmm.name)
    if binding is not None and binding[0].pinned(binding[1]) is not None:
        return "a tile a caller pinned for the template's launch"
    programs = _rime_programs(case)
    if isinstance(programs, str):
        return f"a hook Rime's element programs do not say: {programs}"
    _, prologue = programs
    args, options = case.stated
    hooks = options['hooks']
    if prologue is None and any(args[3]):
        return "prologue operands without a prologue hook"
    if hooks.ranges > 1:
        return f"a prologue over {hooks.ranges} column ranges of its rows side by side (a Parted prologue)"
    # A kernel gradient's call is `(tokens, cotangent, sizes, prologue operands)` (`tgmm_call`); a product's
    # its side matrices beside, then a bank's first matrix, gathered rows and scattered rows where it has
    # them, and no pair, joined rows, matrices beside or chained products (`gmm_call`).
    if gradient:
        tables = args[4] if len(args) > 4 else None
        if len(args) > 5 or (tables is not None and tables[0] is not None):
            return "a kernel gradient whose tokens' rows a table gathers, or that carries more"
        return None
    optional = args[5:]
    banked = len(optional) > 1 and optional[1] is not None
    if hooks.epilogue is None and any(args[4]):
        return "epilogue operands without an epilogue hook"
    if len(optional) > 4 or (optional and optional[0] is not None):
        return f"matrices beside the product, or joined or chained products ({len(optional)} more operands)"
    if case.kind.dense and (banked or case.gathered or case.scattered):
        return "a dense product of a bank's matrix, or gathered or scattered rows"
    if hooks.epilogue is not None and not case.kind.dense and not _groups_cover_rows(case):
        # Its epilogue is that of a zero sum on rows past its groups (a capacity's dropped rows), which Rime's
        # grouped GEMM writes as zeros.
        return "an epilogue over grouped rows its groups may not all cover"
    return None


def _groups_cover_rows(case: GroupedCase) -> bool:
    """Whether `case`'s groups, their sizes known on the host, hold every row its product walks."""
    sizes = case.stated[0][2]
    return isinstance(sizes, np.ndarray) and int(sizes.sum()) == case.extents[0]

def _rime_epilogue(case: GroupedCase) -> str | None:
    """`case`'s epilogue hook as Rime's element program (`dew._rime.hooks.program`: its accumulators the
    lanes, its side operands the call's epilogue operands over the output's rows and columns, its outputs the
    call's), or None where it has none; `hooks.Untranslatable` where Rime's programs do not say it (a
    broadcast or formed output, a kernel gradient's, or an operation they lack), so a call never runs without
    its hook."""
    from dew._rime import hooks as rime_hooks

    args, options = case.stated
    hooks = options['hooks']
    if hooks.epilogue is None:
        return None
    if hooks.epilogue_broadcast or hooks.out_forms is not None or case.kind.made is Made.KERNEL_GRADIENT:
        raise rime_hooks.Untranslatable(
            "an epilogue broadcast over its outputs, storing formed outputs, or a kernel gradient's")
    sides = [(jnp.dtype(side.dtype), axes) for side, axes in zip(args[4], hooks.epilogue_axes, strict=True)]
    return rime_hooks.program(hooks.epilogue, hooks.accumulators, sides, ('rows', 'columns'), jnp.float32,
                              hooks.out_dtypes or (options['out_dtype'],))


def _rime_prologue(case: GroupedCase) -> str | None:
    """`case`'s prologue hook as Rime's element program on its rows (`prologue_a`: each element of A widened,
    its side operands the call's prologue operands over its rows and depth, its one output the element the
    product multiplies), or None where it has none; `hooks.Untranslatable` where Rime's programs do not say
    it."""
    from dew._rime import hooks as rime_hooks

    args, options = case.stated
    hooks = options['hooks']
    if hooks.prologue is None:
        return None
    if hooks.prologue_broadcast or case.kind.made is Made.KERNEL_GRADIENT:
        raise rime_hooks.Untranslatable("a prologue broadcast over its rows, or a kernel gradient's")
    tokens = args[0]
    sides = [(jnp.dtype(side.dtype), axes) for side, axes in zip(args[3], hooks.prologue_axes, strict=True)]
    return rime_hooks.program(hooks.prologue, 1, sides, ('rows', 'depth'), jnp.dtype(tokens.dtype),
                              (jnp.dtype(tokens.dtype),))


def _rime_programs(case: GroupedCase) -> tuple[str | None, str | None] | str:
    """`case`'s epilogue and prologue programs (`_rime_epilogue`, `_rime_prologue`), or the reason Rime's
    programs do not say one of them, which its refusal states (`RIME`)."""
    from dew._rime import hooks as rime_hooks

    try:
        return _rime_epilogue(case), _rime_prologue(case)
    except rime_hooks.Untranslatable as untranslatable:
        return str(untranslatable)


def _rime_refusal(case: GroupedCase) -> str:
    """Why none of Rime's GEMMs takes `case` (`RIME`): what it carries that Rime's launch does not take
    (`_rime_unfit`), else its planner's verdict on the launch the call makes at its operands."""
    unfit = _rime_unfit(case)
    if unfit is not None:
        return f"Rime's GEMMs do not take {unfit}"
    if (sm := rows_dispatch.target_sm()) is None:
        return "no target names Rime's GPU"
    plan = (_rime_composites.grouped_tgmm if case.kind.made is Made.KERNEL_GRADIENT
            else _rime_composites.gemm if case.kind.dense else _rime_composites.grouped_gmm)
    launch, operands = _rime_launch(case, plan)
    with _rime_composites.planned(sm) as verdicts:
        jax.eval_shape(launch, *operands)
    reasons = [f"{name}: {reason}" for name, reason in verdicts if reason is not None]
    return "Rime's own planner declines the launch the call makes: " + ("; ".join(reasons) or "no composite")


def _rime_plan(case: GroupedCase) -> Callable | None:
    """`case`'s one Rime launch, or None where none of Rime's GEMMs takes it: the decode GEMV
    (`_rime_gemv`), or the GEMM `_rime_launch` makes of it (`_rime_product`) where Rime's own planner takes
    that launch at its operands (`composites.planned`, as XLA's pass plans it); the one answer the Rime
    selector's needs, its preference and its launch read (row 19505)."""
    if _rime_gemv(case):
        return _rime_composites.splitk_gemv
    if not _rime_product(case) or (sm := rows_dispatch.target_sm()) is None:
        return None
    plan = (_rime_composites.grouped_tgmm if case.kind.made is Made.KERNEL_GRADIENT
            else _rime_composites.gemm if case.kind.dense else _rime_composites.grouped_gmm)
    launch, operands = _rime_launch(case, plan)
    with _rime_composites.planned(sm) as verdicts:
        jax.eval_shape(launch, *operands)
    return plan if verdicts and all(reason is None for _, reason in verdicts) else None


def _rime_launch(case: GroupedCase, plan: Callable) -> tuple[Callable, tuple]:
    """`plan`'s launch at `case`'s operands, `(launch, operands)`: a function of the call's array operands
    (abstract ones where a planner traces it, `jax.eval_shape(launch, *operands)`), so nothing is computed
    outside the trace that calls it. Its matrix where it lies (`[N, K]` read transposed, `trans_rhs`, else
    `[K, N]`: `b_layout`), a grouped GEMM's groups at their sizes' running offsets (`[G, N, K]` or `[G, K, N]`
    matrices, or a bank's from its `first`), its rows gathered where the call reads them (`gather_mode`) and
    scattered where it lands them (`scatter`); a kernel gradient's each group's rows of `tokens` transposed
    times its rows of the cotangent (`[G, K, N]`), those at its table's rows where it has one
    (`gathered_steps`); every other's at its one matrix."""
    args, options = case.stated
    tokens, other = args[:2]
    out_dtype = jnp.dtype(options['out_dtype'])
    if plan is _rime_composites.splitk_gemv:
        return (lambda tokens, other: plan(tokens, other[0], output_dtype=out_dtype)), (tokens, other)
    # Its hooks as programs, their sides the call's epilogue then prologue operands after the product's own.
    programs = _rime_programs(case)
    if isinstance(programs, str):
        raise ValueError(f"a launch of a call whose hook Rime's programs do not say: {programs}")
    hook, prologue_a = programs
    epilogue_sides = tuple(args[4]) if hook is not None else ()
    sides = (*epilogue_sides, *(tuple(args[3]) if prologue_a is not None else ()))
    several = bool(options['hooks'].out_dtypes)

    def as_stated(made):
        # A call stating its outputs' dtypes takes their tuple, one or more.
        return (made,) if several and not isinstance(made, tuple) else made

    if plan is _rime_composites.gemm:
        b_layout = 'nk' if options['trans_rhs'] else 'kn'

        def dense(tokens, other, sides):
            return as_stated(plan(tokens, other[0], *sides, output_dtype=out_dtype, b_layout=b_layout,
                                  hook=hook, prologue_a=prologue_a))

        return dense, (tokens, other, sides)

    def offsets_of(sizes):
        return jnp.concatenate([jnp.zeros((1,), jnp.int32), jnp.cumsum(jnp.asarray(sizes, jnp.int32))])

    if plan is _rime_composites.grouped_tgmm:
        tables = args[4] if len(args) > 4 else None
        steps = None if tables is None else tables[1]

        def gradient(tokens, cotangent, sizes, steps):
            if steps is None:
                return plan(tokens, cotangent, offsets_of(sizes), output_dtype=out_dtype)
            return plan(tokens, cotangent, offsets_of(sizes), jnp.asarray(steps, jnp.int32),
                        gather_mode='gathered_steps', output_dtype=out_dtype)

        return gradient, (tokens, other, args[2], steps)
    first, gather, scatter = (*args[6:9], None, None, None)[:3]
    b_layout = 'nk' if options['trans_rhs'] else 'kn'

    def grouped(tokens, other, sizes, gather, sides, first, scatter):
        gathered = () if gather is None else (jnp.asarray(gather, jnp.int32),)
        return as_stated(plan(tokens, other, offsets_of(sizes), *gathered, *sides, output_dtype=out_dtype,
                              b_layout=b_layout, gather_mode='gathered_rows' if gathered else 'none',
                              first=first, scatter=scatter, hook=hook, prologue_a=prologue_a))

    return grouped, (tokens, other, args[2], gather, sides, first, scatter)


def _rime_direction(case: GroupedCase) -> bool:
    """A primal's product, or a derivative's Rime's GEMMs take (`_rime_plan`): a reverse pass's other
    products (`GroupedCase.derived`, its dispatch's role: a laid forward's input gradient, reading its matrix
    the other way, and every kernel gradient) are the ordinary products' where a call names Rime, as a
    vector's transpose is (`_drawn`); a primal's product Rime does not take still refuses."""
    return not case.derived or _rime_plan(case) is not None


def product_cases(rows: jax.ShapeDtypeStruct, matrix: jax.ShapeDtypeStruct, out_dtype, product: Product,
                  whole: bool, laid: bool) -> tuple[GroupedCase, GroupedCase, GroupedCase]:
    """A layer's product of `rows` (`[rows, depth]`) by `matrix` (`[depth, width]`, a bank
    `[groups, depth, width]`) as its launches read it: its forward, its input gradient and its kernel
    gradient, the matrix transposed where it lies depth-contiguous (`laid`, `projections.presented`) and the
    input gradient reading it the other way; a dense one as `gemm` runs it, never a stack of one group (row
    9707)."""
    width = matrix.shape[-1]
    abstract = functools.partial(jax.ShapeDtypeStruct, dtype=rows.dtype)
    dense = matrix.ndim == 2
    held = matrix.shape if matrix.ndim == 3 else (1, *matrix.shape)
    matrices = abstract((*held[:-2], held[-1], held[-2]) if laid else held)
    sizes = jax.ShapeDtypeStruct((matrices.shape[0],), jnp.int32)
    calls = (gmm_call(rows, matrices, sizes, out_dtype=out_dtype, trans_rhs=laid, interpret=False,
                      promoted=product.promoted, dense=dense),
             gmm_call(abstract((rows.shape[0], width)), matrices, sizes, out_dtype=rows.dtype,
                      trans_rhs=not laid, interpret=False, promoted=product.promoted, dense=dense),
             tgmm_call(rows, abstract((rows.shape[0], width)), sizes, out_dtype=matrix.dtype, interpret=False,
                       promoted=product.promoted, dense=dense))
    forward, gradient, kernel = (grouped_case(*call, product=product, whole=whole) for call in calls)
    return forward, gradient, kernel


def read_route(rows, matrix, out_dtype, precision, *, laid: bool, whole: bool = True) -> str | None:
    """The kernel a layer's product of `rows` (`[rows, depth]`) by `matrix` (`[depth, width]`, a bank
    `[groups, depth, width]`) routes to with the matrix lying depth-contiguous or as stored (`laid`), seen
    `whole` or split by a mesh's axes; None where the kernel a block names refuses it so (row 19336)."""
    from .templates.product import declared

    product = declared(rows.dtype, precision, outputs=(out_dtype,), operands=(rows.dtype, matrix.dtype))
    forward, _, _ = product_cases(rows, matrix, jnp.dtype(out_dtype), product, whole, laid)
    if selection.named_refusal(GROUPED, forward) is not None:
        return None
    return selection.decided(GROUPED, forward).kernel


def _preferred_grouped(case: GroupedCase) -> str | None:
    """Compare the selected padded walk with the unpadded dot for dense projections and gradients.
    Receipts qualify the hardware and arithmetic. The current operands determine the cost. Raw
    hooks are traced only on automatic selection and only at their actual matrix shape."""
    if _decode_dot(case):
        # A matrix presented with its depth contiguous (`projections.presented`, its program's product
        # naming that view) is reduced along that depth by XLA's product (cuBLASLt): Rime's decode GEMV
        # (`_rime_gemv`) reads the matrix once a row, 2x to 36x behind cuBLASLt at 1 to 16 rows on a B300,
        # so it runs only where a call names it, until it shares each matrix load across its rows.
        if case.call.bound[MosaicGmm.name][1].arguments['trans_rhs']:
            return XLA.name
        if case.paired:
            return APART.name
        if _vector(case):
            return VECTOR.name
    # Rime's GEMMs take a plain product where a call names them (`RIME`); the template's launch stays the
    # default until its family's scoreboard shows Rime's GEMM on par with it, and an unfused GEMM never
    # preempts the template's fused epilogue.
    checked = _side_free_dense(case)
    if checked is None:
        return None
    _, ba, target, _ = checked
    hooks = ba.arguments['hooks']
    has_epilogue = hooks.epilogue is not None
    arithmetic = jnp.dtype(ba.arguments['tokens'].dtype).name
    stored = jnp.dtype(ba.arguments['out_dtype']).name
    matching = tuple(receipt for chip, receipt in NARROW_TGMM_CELLS
                     if chip == target.generation and (receipt.epilogue is not None) == has_epilogue
                     and receipt.arithmetic(arithmetic, stored, case.groups))
    if not matching:
        return None
    forms = tuple(r.epilogue.form for r in matching if r.epilogue is not None)
    stated = given_hook(hooks.epilogue)
    if isinstance(stated, StatedEpilogue) and stated.consumers not in forms:
        return None
    built = _padded_region(case, checked=checked)
    if built is None:
        return None
    from dew.nn import programs

    from . import fused_gemm
    from .templates.gemm.hooks import consumer_form

    region, fits = built
    if not fits:
        return None
    if has_epilogue and not isinstance(stated, StatedEpilogue) and region.consumers is not None:
        form = consumer_form(programs.flattened(region.consumers)[0], 0)
        if form not in forms:
            return None
    mosaic_region_s, xla_region_s, _ = fused_gemm.priced(region, target)
    if mosaic_region_s is None or xla_region_s is None:
        return None
    return XLA.name if mosaic_region_s > xla_region_s * generation.PARITY else None


IMPLEMENTATIONS = ((MosaicGmm(), MosaicTgmm()), (CutlassGmm(), CutlassTgmm()))
"""Grouped implementations in `GROUPED` order: `(gmm, tgmm)` pairs."""

_GMMS = tuple(product for product, _ in IMPLEMENTATIONS)
_TGMMS = tuple(gradient for _, gradient in IMPLEMENTATIONS)


def _mosaic_takes(name: str, case: GroupedCase) -> bool:
    """Whether `name` (Mosaic GPU) has a family bundle taking `case` whole (paired and/or tabled): asked once
    a case (`GroupedCase.taken_whole`), whichever of its kernel's requirements asks."""
    return name == MosaicGmm.name and case.taken_whole


class Apart:
    """`launched`'s sentinel for products no launch takes whole with their epilogue (`gemm._apart`): a pair's,
    or one whose epilogue no fragment of its output computes (`_output_launch`)."""

    name = 'apart'


APART = Apart()

MOSAIC = _launch_kernel(MosaicGmm.name, FP32_MEASURED)
CUTLASS = _launch_kernel(CutlassGmm.name, DECLARED_ONLY)
"""CUTLASS's launches, on their declared cells alone (`DECLARED_ONLY`)."""
XLA = selection.Kernel[GroupedCase]('xla', (), generic=True)
VECTOR = selection.Kernel[GroupedCase]('vector', (
    _Need('direction', _drawn,
          "a vector's transpose and kernel gradient use the ordinary derivative products",
          row=INHERENT, kind='handoff'),
    *SUPPORTS,
    _Need('vector', _vector, "a vector product needs plain 16-bit matrices and uniform rows", row=INHERENT),
), generic=True)

RIME = selection.Kernel[GroupedCase]('rime', (
    _Need('rime_runtime', lambda _: _rime_composites.rime_composites_supported(),
          "the active JAX build does not support Rime composites across vmap/checkify", row=INHERENT),
    _Need('direction', _rime_direction,
          "a derivative Rime's GEMMs do not take (an input gradient reading its matrix the other way, a "
          "kernel gradient) uses the ordinary derivative products", row=INHERENT, kind='handoff'),
    *SUPPORTS,
    _Need('rime', lambda case: _rime_plan(case) is not None, lambda case: _rime_refusal(case), row=INHERENT),
), generic=True)
"""Rime's GEMMs (`dew._rime.composites`, `_rime_plan`) where the active JAX lowers its composites
(`rime_composites_supported`, as every Rime selector reads it): a draw's decode GEMV (`rime.splitk_gemv`),
a product of a matrix lying depth-contiguous (`rime.gemm`), read where it lies, its width unpadded; a
kernel gradient none of them until Rime's `rime.grouped_tgmm` writes every split's (`_rime_product`)."""

PRODUCTS_APART = selection.Kernel[GroupedCase](
    APART.name, (_Need('single', lambda case: case.paired, "the call is one product", row=INHERENT),),
    generic=True)
"""A paired call's or products' in one launch: each product its own call (`APART`), the launches that take
each its own."""


def _declared() -> dict[tuple[str | None, Kind], tuple[selection.Kernel[GroupedCase], str]]:
    """`DECLARED`, from the receipts that hold its cells (`grouped_cells`): each scoreboard's kinds
    (`SCOREBOARDS`), the template's where the products its receipt timed of that kind are at parity as a
    whole (`Scoreboard.winner`, their geometric mean within `generation.PARITY`), a lagging product a cell
    of its own, not its kind's route; the A10's, L4's and TPU v5e's (`BEHIND`), the A100's and A10's
    grouped forwards (`CUTLASS_FORWARD`), products in one launch timed apart (`TOGETHER`), and every product
    a receipt timed (`grouped_cells.timings`, the one record its recognition reads too: the A100's grouped
    forwards among them, the GH200's dense products) where its winner is not its kind's route."""
    cells: dict[tuple[str | None, Kind], tuple[selection.Kernel[GroupedCase], str]] = {}
    timed = timings()
    for board in SCOREBOARDS:
        for made in board.times:
            if board.winner(made) == REFERENCE:
                cells[board.generation, Kind(dense=True, made=made)] = (XLA, board.why(made))
    for name, receipt in BEHIND.items():
        for made in (Made.FORWARD, Made.INPUT_GRADIENT, Made.KERNEL_GRADIENT):
            cells[name, Kind(dense=True, made=made)] = (XLA, receipt)
    for name, receipt in CUTLASS_FORWARD.items():
        cells[name, Kind(dense=False, made=Made.FORWARD)] = (CUTLASS, receipt)
    for receipt in TOGETHER:
        for matrix in receipt.timed.matrices:
            cells[receipt.generation, Kind(dense=True, made=receipt.made, together=True, matrix=matrix,
                                           span=receipt.timed.span, groups=receipt.timed.groups)] = (
                {MOSAIC.name: MOSAIC, APART.name: PRODUCTS_APART}[receipt.winner], receipt.evidence)
    for timing in timed:
        kind = cells.get((timing.generation, Kind(dense=timing.dense, made=timing.made)), (MOSAIC,))[0]
        route = MOSAIC if timing.winner == TEMPLATE else XLA if timing.dense else CUTLASS
        if route is not kind:
            cells[timing.generation, Kind(dense=timing.dense, made=timing.made, matrix=timing.matrix,
                                          formed=timing.formed, epilogued=timing.epilogued,
                                          span=timing.timed.span, groups=timing.timed.groups)] = (
                route, timing.evidence)
    return cells


DECLARED = _declared()
"""The grouped GEMM's declared cells (`selection.Op.declared`), where a route measured faster than the
template's default on a generation, each with its receipt (the fastest route
remains until the template catches up; the template replaces a reference
route at parity): (device generation, kind of call) to (that route's kernel, the
receipt). A kind takes the template where the products a receipt timed of it are at parity as a whole
(`grouped_cells.Scoreboard.winner`: their geometric mean within `generation.PARITY`, kernel-templates.md §1),
and a generation no receipt timed takes the template; on a kind XLA keeps, a product
of a matrix a receipt timed (`MEASURED`) at parity over its rows is the template's, a cell of its own, and
any other its kind's (`GroupedCase.cell`). The list shrinks as the template climbs.
A cell's route holds no more of a step's memory than the template's: each product's reverse mode returns
its rows' cotangent only with its kernel gradient formed (`derivatives.with_gradients_formed`, row 6027),
whichever route forms it (tests/test_declared_cells_memory.py). Nothing is ranked at runtime. A
call the template cannot run (its legality) takes the next route in `GROUPED`'s order, which is no cell of
this list."""

GROUPED: selection.Op[GroupedCase] = selection.Op(generation.Choice.GROUPED_MATMUL, (
    MOSAIC, CUTLASS, PRODUCTS_APART, XLA, VECTOR, RIME), preferred=_preferred_grouped, declared=DECLARED)
"""The grouped selector, in a fixed order, the template first: Mosaic GPU's launch
where it takes the call, the TPU's launch on a TPU, else XLA's program, but a
declared cell runs its old route (`DECLARED`); CUTLASS's launches on their declared cells and by name
alone (`DECLARED_ONLY`). Every implementation shares the template's signature, so each binds the call's
own arguments, `_GMMS`' for a product, `_TGMMS`' for a kernel gradient."""


@tuning.one_call
def grouped_case(launches, arguments, options, *, product: Product, whole: bool,
                 stages: tuple[generation.Choice, ...] = (), derived: bool = False) -> GroupedCase:
    """The `GroupedCase` of `launches` called with `arguments` and `options` (`gmm_call`, `tgmm_call`),
    its kind of call as they state it: a kernel gradient (exactly summed or not) from `tgmm_call`'s
    launches, an input gradient or a forward from `gmm_call`'s, dense or grouped; and whether the kernels
    run on its target (`placed`): a TPU's, or a CUDA GPU's from compute capability 8.0
    (`generation.BF16_GPU`, JAX's bound for its Pallas lowerings: a T4 fails to compile them), never a
    CPU's (a CPU process interprets a GPU's only as the GPU it states, `generation.assumed`)."""
    needed = required(stages)
    if launches is _TGMMS:
        if generation.Choice.GEMM_EPILOGUE in needed:
            options = dict(options, hooks=dataclasses.replace(options['hooks'], store_required=True))
        made = Made.EXACT_KERNEL_GRADIENT if options['exact_sums'] else Made.KERNEL_GRADIENT
    else:
        made = Made.INPUT_GRADIENT if options['trans_rhs'] else Made.FORWARD
    # An FP8 call's cells are its own: `DECLARED`'s receipts timed 16-bit products, and XLA's dot of FP8
    # operands sums narrower than the FP8 contract holds (row 1625), so the template takes them by default.
    fp8 = any(eight(argument.dtype) for argument in arguments[:2])
    # A gathered call's cells are its own: no old route reads gathered rows, nor did a receipt time one. A
    # kernel gradient's tables (`tgmm_call`'s) are its fifth argument, a product's (`gmm_call`'s) its eighth.
    tabled = 4 if launches is _TGMMS else 7
    gathered = len(arguments) > tabled and arguments[tabled] is not None
    scattered = launches is not _TGMMS and len(arguments) > 8 and arguments[8] is not None
    call = base.call(launches, *arguments, **options)
    matrix = _matrix_of(launches, arguments, options)
    extents = _extents_of(launches, arguments, options)
    rows = extents[0]
    # Its groups (`gmm_call`'s and `tgmm_call`'s group sizes, their third argument), a receipt's experts.
    groups = arguments[2].shape[0]
    # A left operand a prologue forms (a norm's, fused by the algebra's recognition) is a cell of its own
    # where a receipt timed it formed, and an output an epilogue writes where one timed it so; elsewhere it
    # is its matrix's cell as any call's (the 4B's normed projections keep the template FOUR_B's receipts
    # measured).
    name = call.target.generation

    arithmetic = jnp.dtype(arguments[0].dtype).name
    stored = jnp.dtype(options['out_dtype']).name

    def timed(*, prologue: tuple | None = None, epilogue: tuple | None = None) -> Timed | None:
        """The receipt timing this product's matrix over its rows in its arithmetic and output dtype, its rows
        formed by a prologue computing `prologue` or as given, through an epilogue computing `epilogue` or
        none, None where none did."""
        return None if matrix is None else next(
            (timed for timed in MEASURED.get((name, made, bool(options['dense']), prologue is not None,
                                              epilogue is not None), ())
             if timed.holds(matrix, rows, arithmetic, stored, epilogue, prologue, groups)), None)

    hooks = options['hooks']
    # A left operand a prologue forms as a receipt timed it formed (`Timed.prologues`), as the prologue states
    # what it computes (`hooks.given_hook`): any other prologue's call its bare product's cell.
    applied = given_hook(hooks.prologue)
    formed_by = timed(prologue=applied.form) if isinstance(applied, StatedPrologue) else None
    # Products side by side, paired or chained are one launch's, a cell of their own, keyed by their joined
    # matrix where a receipt timed it (`TOGETHER`), whatever their first matrix's.
    compound = _compound(call)
    together = _together(compound, matrix if options['dense'] else None)
    # An epilogue a receipt timed on one product's rows as given (`EPILOGUED`), as the epilogue states it
    # (`hooks.given_hook`), the product's own bf16 arithmetic (not an fp32 product's parts' probe): a
    # formed call's, a pair's and several products' no cell of theirs. Raw narrow-TGMM epilogues are matched
    # lazily in `_preferred_grouped` only when automatic selection asks for them (row 18040).
    consumers = given_hook(hooks.epilogue)
    epilogued_by = (timed(epilogue=consumers.consumers) if isinstance(consumers, StatedEpilogue)
                    and hooks.prologue is None
                    and compound is None and product.compute == jnp.dtype(jnp.bfloat16) else None)
    if together is not None:
        # Of the arithmetic the receipt timed: its operands' dtype too (an fp16
        # chain inherited the bf16 win).
        found = next((receipt.timed for receipt in TOGETHER if receipt.timed.holds(together, rows, arithmetic)
                      and (receipt.generation, receipt.made) == (name, made)), None)
        matrix_of = together if found is not None else None
    else:
        found = next((each for each in (formed_by, epilogued_by) if each is not None), None) or timed()
        matrix_of = matrix if found is not None else None
    # A promoted call's sums are its precision's (`Kind.promoted`): no receipt's route decides it.
    promoted = options['exact_sums'] is True
    kind = Kind(bool(options['dense']), made, fp8=fp8, gathered=gathered, scattered=scattered,
                matrix=None if promoted else matrix_of, formed=formed_by is not None,
                epilogued=epilogued_by is not None, together=together is not None,
                span=None if found is None or promoted else found.span, promoted=promoted,
                groups=None if found is None or promoted else found.groups)
    cuda = targets.capability(call.target.generation)
    floor = cuda is not None and cuda[0] * 10 + cuda[1] >= generation.BF16_GPU
    placed = targets.tpu(call.target) or floor
    # A pair, matrices side by side or chained products: Mosaic GPU's launch alone takes them
    # (`_mosaic_takes`).
    return GroupedCase(placed, whole, product, call, kind, extents, paired=compound is not None,
                       groups=groups, stated=(arguments, options), required=needed,
                       derived=derived or launches is _TGMMS)


def _compound(call) -> tuple[str, tuple] | None:
    """Where `call` is several products in one launch, its form and its further products, as its launches
    bind them: `beside`, matrices side by side; `chained`, `(rows, matrix)` products over joined depths;
    `paired`, a pair's second matrix (`gmm_call`'s), alone; else None. Read once a case, for its cell
    (`_together`) and its launches (`GroupedCase.paired`)."""
    for _, bound in call.bound.values():
        for form in ('beside', 'chained'):
            if others := bound.arguments.get(form):
                return form, tuple(others)
        if (paired := bound.arguments.get('paired')) is not None:
            return 'paired', (paired,)
    return None


def _together(compound: tuple[str, tuple] | None, matrix: tuple[int, int] | None) -> tuple | None:
    """Where a call is products side by side or chained (`compound`, `_compound`'s), their geometry as a
    receipt keys it (`TOGETHER`): the launch's form (`beside`, matrices side by side; `chained`, products over
    joined depths), the first's `matrix`'s shared extent (`_matrix_of`: `[in, out]`; 0 where it is no dense
    product's) and each product's own width in the launch's order, the replay's widths reading them so (a sum
    of widths aliased two products and three); else None (a pair's is one
    product's cell)."""
    if compound is None or compound[0] == 'paired':
        return None
    form, others = compound
    depth, width = matrix or (0, 0)
    matrices = others if form == 'beside' else tuple(each for _, each in others)
    return form, depth, (width, *(each.shape[-1] for each in matrices))


def _matrix_of(launches, arguments, options) -> tuple[int, int]:
    """A product's matrix as it lies (`Kind.matrix`), a grouped one's each group's: a forward's kernel
    `[groups, in, out]`, its input gradient's the same matrix read transposed, its kernel gradient's output
    (its rows' depth, `_depth_of`, by its cotangent's width), one tuple for a projection's three products."""
    if launches is _TGMMS:
        return _depth_of(arguments, options), arguments[1].shape[1]
    return tuple(arguments[1].shape[1:])


def _depth_of(arguments, options) -> int:
    """A call's rows' depth as its products read it: its tokens' width, one range's of rows in column ranges
    (`Hooks.ranges`: a parted prologue's operand, each range read where it lies)."""
    return arguments[0].shape[1] // options['hooks'].ranges


def _extents_of(launches, arguments, options) -> tuple[int, int, int]:
    """A call's product's rows, depth and width (`GroupedCase.extents`): a product's walked rows
    (`_rows_of`), its tokens' depth and its matrix's width; a kernel gradient's summed rows, its tokens'
    and its cotangent's columns."""
    rows = _rows_of(launches, arguments)
    if launches is _TGMMS:
        return rows, _depth_of(arguments, options), arguments[1].shape[1]
    kernel = arguments[1]
    return rows, _depth_of(arguments, options), kernel.shape[1 if options['trans_rhs'] else 2]


def _rows_of(launches, arguments) -> int:
    """The rows a call's product walks (`grouped_launch.walked_rows`), a kernel gradient's where `launches`
    are `_TGMMS`."""
    gather = 4 if launches is _TGMMS else 7
    return walked_rows(arguments[0], arguments[gather] if len(arguments) > gather else None,
                       gradient=launches is _TGMMS)


def _output_launch(call, route, arguments, options
                   ) -> tuple[generation.Route, Callable | selection.Kernel[GroupedCase] | Apart]:
    """Public grouped epilogues enter here, and any whose binding hands its epilogue off (`_hands_off`),
    after the normal capability and pin decisions. An epilogue no fragment of the output computes runs
    after the launch's products, on their whole outputs (`APART`).
    Use the chosen binding's prepared epilogue, restricted; the restricted launch reads its own exact pin
    (none is matched on the unbound epilogue, row 15303). All prologue arguments and route previews are
    intact."""
    from .templates.gemm.locality import epilogue_restriction

    implementation, ba = call.bound[route.kernel]
    checked = epilogue_restriction(ba)
    if checked is None:
        if implementation.pinned(ba) is not None:
            implementation.taken(ba)
        why = selection.Refusal('epilogue domain', 'the epilogue needs the whole grouped output',
                                'ledger 13734', 'handoff')
        # The products still the launches' (`APART`: each through the launches that take it, unfused, the
        # epilogue after them on their whole fp32 outputs in XLA, `gemm._apart`); a joined or chained call's
        # summed products XLA's whole program alone forms.
        if ba.arguments.get('joined') is not None or ba.arguments.get('chained'):
            return dataclasses.replace(route, kernel='xla', refusal=why), XLA
        return dataclasses.replace(route, kernel=APART.name, refusal=why), APART
    # Both emitters already store the epilogue of a zero accumulator past the groups. The bound call runs as
    # bound where its epilogue is the restriction already (`_bound_launch`).
    if checked is ba.arguments['hooks'].epilogue:
        return route, _bound_launch(implementation, ba)
    # A restriction restores the squeezed side dimensions itself (`locality.RowProgram`); the restricted
    # launch reads its own exact pin, keyed by the program it emits (row 15303).
    hooks = dataclasses.replace(options['hooks'], epilogue=checked, epilogue_broadcast=())
    rebound = implementation.bind(*arguments, **{**options, 'hooks': hooks})
    return route, _bound_launch(implementation, rebound)


def _bound_launch(implementation, ba) -> Callable:
    """The launch running `implementation` on its binding `ba` as bound, its hooks prepared once and its
    launch observed (`KernelOp.run_bound`), where calling the op binds and prepares them again; an op a
    gradient's trace runs pulled (`KernelOp.moded`) binds the call as its own."""
    op = implementation.moded()
    if op is not implementation:
        ba = op.bind(*ba.args, **ba.kwargs)
    collected, bare = _cache.KERNEL_WEIGHED.value, _cache.KERNEL_BARE.value
    resolved = None
    if op.name == MosaicGmm.name and (collected is not None or bare is not None):
        resolved = op.resolve_bound(ba)
        fact = _weighed(op.name, op, ba, resolved[0])
        for block in (collected, bare):
            if block is not None:
                block.facts.append(fact)
    return functools.partial(tuning.one_call(op.run_bound), ba, resolved=resolved)


def _hands_off(call) -> bool:
    """Whether `call`'s template binding hands its epilogue off whole (`Hooks.handed`: no fragment of its
    output computes it, `locality.bound`), which only `_output_launch` runs, after the launch's unfused
    products (`APART`): the launch itself would store the bare product against the epilogue's outputs (an
    sm103 MoE step's grouped call, one accumulator against two outputs, failed its trace)."""
    _, ba = call.bound[MosaicGmm.name]
    return ba.arguments['hooks'].handed is not None


def launched(launches, arguments, options, *, product: Product, whole: bool,
             selected: generation.Route | None = None, visible_epilogue: bool = False,
             stages: tuple[generation.Choice, ...] = (), derived: bool = False):
    """The launch of `launches` that runs the call (`arguments`, `options`) as `GROUPED` selects it
    (`case_launch`, its case bound here)."""
    case = grouped_case(launches, arguments, options, product=product, whole=whole, stages=stages,
                        derived=derived)
    return case_launch(case, selected=selected, visible_epilogue=visible_epilogue)


def case_launch(case: GroupedCase, *, selected: generation.Route | None = None,
                visible_epilogue: bool = False):
    """The launch that runs the call bound as `case` (`grouped_case`, a caller's one binding of it:
    `gemm_route.kernel_gradients_beside`'s, whose route and admission read it too; its arguments and
    options as stated, `GroupedCase.stated`) as `GROUPED` selects it, ready to call, `APART` where a paired
    call runs apart or its epilogue after its products, `XLA` where the hook needs the complete call with
    its original row tables, or None where the usual transport retry or XLA program takes it: on the call's
    target, a CPU process's own (whose kernels run nowhere, so XLA's program takes every call and a kernel
    `generation.chosen` names raises) or the GPU it states (`generation.assumed`). Every branch insists on
    a named kernel. `selected`, the route a caller's own selection of this call found unreported (a reverse
    pass's one launch for several products, `gemm_route._one_launch`): taken and reported as it is, the
    call selected once (row 8735)."""
    selected = _chosen(case, selected=selected)
    finish = None
    if selected.kernel == MosaicGmm.name and (visible_epilogue or _hands_off(case.call)):
        selected, finish = _output_launch(case.call, selected, *case.stated)
    route = generation.published(selected)
    if route.kernel != MosaicGmm.name:
        empty = Weighed(route.kernel, None, None)
        if (collected := _cache.KERNEL_WEIGHED.value) is not None:
            collected.facts.append(empty)
        if (bare := _cache.KERNEL_BARE.value) is not None:
            # This arm runs no Mosaic launch. Its unhooked binding still gives a residency baseline.
            if (binding := case.call.bound.get(MosaicGmm.name)) is not None:
                template, ba = binding
                empty = _weighed(route.kernel, template, ba, template.derived(ba, generation.gpu_target()))
            bare.facts.append(empty)
    if (bound := _cache.KERNEL_BOUND.value) is not None:
        bound.found.append((case.call, route.kernel))
    if finish is not None:
        return finish
    if route.kernel == APART.name:
        return APART
    if route.kernel == VECTOR.name:
        from .templates.gemm import routed_vectors

        args, options = case.stated
        transposed = options['trans_rhs']
        return functools.partial(routed_vectors.dense, args[0],
                                 jnp.swapaxes(args[1], -1, -2) if transposed else args[1],
                                 dtype=options['out_dtype'], contiguous=transposed)
    if route.kernel == RIME.name:
        # The selector chose Rime's GEMMs only where its plan takes the call (the `rime` need).
        plan = _rime_plan(case)
        assert plan is not None
        launch, operands = _rime_launch(case, plan)
        return functools.partial(launch, *operands)
    if route.kernel == 'xla':
        # A hook no tiled launch takes runs on the complete call, its original row tables kept (row 13734).
        untiled = MosaicGmm.name in case.call.bound and not case.tiled_hooks(MosaicGmm.name)
        return XLA if untiled else None
    return _bound_launch(*case.call.bound[route.kernel])


def _chosen(case: GroupedCase, *, selected: generation.Route | None) -> generation.Route:
    """`case_launch`'s route for `case`, decided unreported (`selection.decided`): a caller's route as it
    found it unless it names a launch its operands' placement refuses (`GroupedCase.whole`; a preview of
    their shapes alone, row 13724) or whose hooks no tile runs, the call then selected again as it lies."""
    stage = next(iter(case.required), None)
    if selected is None or (not case.whole and selected.kernel not in ('xla', APART.name)) or (
            selected.kernel in case.call.bound and not case.tiled_hooks(selected.kernel)):
        if stage is None:
            return selection.decided(GROUPED, case)
        try:
            selected = selection.decided(GROUPED, case, preference=(MOSAIC.name, XLA.name))
        except selection.KernelRefused as error:
            # A smaller region can still honor the stage. Preserve the
            # backend's causes while the planner considers those variants.
            raise selection.KernelRefused(stage, 'fused', error.first, iter(error.refusals[1:])) from error
    if stage is None or selected.forced == XLA.name or generation.draws():
        return selected
    # CUTLASS forms its inputs before the FFI call. A handed-off
    # Mosaic epilogue likewise runs after the product.
    if selected.kernel == MOSAIC.name:
        if generation.Choice.GEMM_EPILOGUE not in case.required or not _hands_off(case.call):
            return selected
        stage = generation.Choice.GEMM_EPILOGUE
    reason = selected.refusal or selection.Refusal(
        'stage', f"{selected.kernel} cannot run {stage} inside this product", row=INHERENT)
    raise selection.KernelRefused(stage, 'fused', reason, iter(()))


def takes_launch(case: GroupedCase, *, selected: generation.Route | None = None) -> bool:
    """Whether `case_launch` runs the call bound as `case` on a template's own launch, its epilogue in it
    (never apart, XLA's program or an epilogue handed off whole), decided as `case_launch` decides it but
    unreported: nothing published, weighed or bound, so a caller's admission before it runs (a hooked
    call's, `gemm_route.kernel_gradients_beside`) counts no launch the call never makes."""
    chosen = _chosen(case, selected=selected)
    handed = chosen.kernel == MosaicGmm.name and _hands_off(case.call)
    return chosen.kernel in case.call.bound and not handed


class Weighed(NamedTuple):
    """A call a weighing collected (`weighed_facts`) as a pass weighing a region reads it
    (`fused_gemm.hooked_resident`, `fused_gemm.special_forms`): the launch it selected (a template's name,
    'xla' or `APART`'s), the tile its Mosaic launch takes (a bare product's residency baseline where it
    runs elsewhere) and its tokens' dtype. Data alone, taken
    while the call is bound: no binding, hook or closure of the trace that made it, so a held trace keeps it
    as it is (`_cache.collecting`)."""

    kernel: str
    mosaic: tiling.Tiles | None
    tokens: jnp.dtype | None
    seconds: float | None = None
    """The selected launch's walk, quoted while its binding still holds the operands and hooks."""


class _Weighed:
    """The calls a weighing block collected as data (`facts`, `Weighed`), a held trace's too; hashed by
    identity, as `dew._cache.KERNEL_WEIGHED` keys on it."""

    def __init__(self) -> None:
        self.facts: list[Weighed] = []


class _Bound:
    """The calls a `weighed` block's traces bound (`found`); hashed by identity, as `dew._cache.KERNEL_BOUND`
    keys on it, so the block traces afresh."""

    def __init__(self) -> None:
        self.found: list[tuple[base.Call, str]] = []


def _weighed(kernel, template, ba, tile) -> Weighed:
    """Price the selected binding, including its restricted hook and certified tile."""
    target = generation.gpu_target()
    dtype = jnp.dtype(ba.arguments["tokens"].dtype)
    seconds = (template._walk_seconds(ba, tile, target)
               if kernel == MosaicGmm.name and tile is not None and isinstance(template, MosaicGmm)
               and not targets.tpu(target) else None)
    return Weighed(kernel, tile, dtype, None if seconds is None or math.isinf(seconds) else seconds)


_cache.collecting(_cache.KERNEL_WEIGHED, "facts")
_cache.collecting(_cache.KERNEL_BARE, "facts")


@contextlib.contextmanager
def weighed_facts() -> Iterator[list[Weighed]]:
    """Each call traced in the block that `launched` selects for, in order, as data (`Weighed`), a held
    trace's too (`_cache.collect_again`): what a pass weighing a region reads of the launches it would make
    (`fused_gemm.analysis`), whether or not they are built. A fresh collection JAX keys its traces on
    (`dew._cache.KERNEL_WEIGHED`), so a product traced before traces, and is weighed, again: under JAX
    0.12.1.post8 a fusion pass's bare product, cached from its first trace, weighed nothing, its residency
    left unjudged (test_algebra_fusion's neighbour costing a program)."""
    collected = _Weighed()
    with _cache.KERNEL_WEIGHED(collected):
        yield collected.facts


@contextlib.contextmanager
def bare_facts() -> Iterator[list[Weighed]]:
    """Each call traced in the block that `launched` selects for, in order, its Mosaic binding's tile whatever
    launch it selects (`Weighed`, `_weighed`'s `bare`), a held trace's too: the bare product a hooked launch's
    residency is judged against (`fused_gemm.hooked_resident`), on the same bundle whichever launch the bare
    call takes (`dew._cache.KERNEL_BARE`)."""
    collected = _Weighed()
    with _cache.KERNEL_BARE(collected):
        yield collected.facts


@contextlib.contextmanager
def weighed() -> Iterator[list[tuple[base.Call, str]]]:
    """Each call traced in the block that `launched` selects for, in order, as its templates' bindings
    (`base.Call`) and the launch it selected (a template's name, 'xla' or `APART`'s), whether or not they are
    built: a collection JAX keys every trace on by its identity (`dew._cache.KERNEL_BOUND`), a held one's too,
    so the block traces each afresh and reads its own trace's calls."""
    # The collection a cached trace's key keeps past the block holds none of its calls' operands.
    with _cache.bound_into(_Bound()) as found:
        yield found


def gmm_call(tokens, kernel, sizes, prologue_operands: tuple = (), epilogue_operands: tuple = (),
             paired: jax.Array | jax.ShapeDtypeStruct | None = None, first: jax.Array | None = None,
             gather: jax.Array | None = None, scatter: jax.Array | None = None,
             joined: jax.Array | None = None, beside: tuple = (), chained: tuple = (), *, out_dtype,
             trans_rhs: bool, hooks: Hooks = NO_HOOKS, interpret: bool, promoted: bool = False,
             dense: bool = False) -> tuple:
    """The launches, arguments and options of each group's rows of `tokens` times its matrix of `kernel`, both
    of one dtype, with the template's hooks (`gemm.gemm`). `promoted`, the declared product's
    (`templates.product.Product`), adds each depth step's partial apart (`exact_sums`), which an unpromoted
    fp32 output leaves to its launch (`_summed`); `dense`, one group of every row (a dense product);
    `paired`, a second matrix of `kernel`'s shape multiplied by the same
    rows (Mosaic GPU's launch alone takes it); `first`, an int32 scalar, the matrix of `kernel`, a stack of
    more matrices than `sizes` has groups, that the first group reads, group `g` reading `first + g` where it
    lies (a banked layer's experts, `gemm.gemm`'s `layer`); `gather`, int32 `[rows]`, the rows of `tokens` the
    product's rows are, in order (a mixture of experts' tokens read where they lie, row 1376); `scatter`,
    int32 `[rows]` a permutation, the output row each product row lands at (its slots written in token order);
    Mosaic GPU's launch alone takes either; `joined`, rows of `tokens`' shape that `paired` multiplies into
    the one product (`mosaic_gpu.gmm`'s `joined`: a paired product's input gradient, row 6783); `beside`,
    matrices of `kernel`'s groups and depth side by side with it, each its own output (Mosaic GPU's launch
    alone takes them: `mosaic_gpu.gmm`'s `beside`, row 6794); `chained`, further `(rows, matrix)` products
    summed with it over their contractions joined end to end (Mosaic GPU's launch alone: `mosaic_gpu.gmm`'s
    `chained`, a multi-matrix input gradient, row 8282)."""
    optional = (paired, first, gather, scatter, joined, tuple(beside) or None,
                tuple(map(tuple, chained)) if chained else None)
    last = max((place for place, value in enumerate(optional) if value is not None), default=-1)
    arguments = (tokens, kernel, sizes, tuple(prologue_operands), tuple(epilogue_operands),
                 *optional[:last + 1])
    options = {'out_dtype': jnp.dtype(out_dtype).name, 'trans_rhs': trans_rhs, 'hooks': hooks,
               'interpret': interpret, 'exact_sums': _summed(promoted, tokens, out_dtype), 'dense': dense}
    return _GMMS, arguments, options


def _summed(promoted: bool, tokens, out_dtype) -> bool | None:
    """A call's `exact_sums`: True where its product is promoted; None, the launch's own choice
    (`grouped_launch._GroupedLaunch.sums_exactly`), where it is not and its 16-bit products' sums are an fp32
    output's, which no 16-bit output's one rounding hides (row 15359); else False."""
    if promoted:
        return True
    if jnp.dtype(tokens.dtype).itemsize == 2 and jnp.dtype(out_dtype) == jnp.float32:
        return None
    return False


def tgmm_call(tokens, cotangent, sizes, prologue_operands: tuple = (), gather: tuple | None = None, *,
              out_dtype, hooks: Hooks = NO_HOOKS, interpret: bool, promoted: bool = False,
              dense: bool = False, beside: tuple = (), summed_as=None,
              epilogue_operands: tuple = ()) -> tuple:
    """The launches, arguments and options of each group's rows of `tokens` transposed times its rows of
    `cotangent`, both of one dtype, with the template's prologue
    (`gemm.gemm_t`); `promoted` and `dense` as `gmm_call`'s; `gather`, a table for either operand
    (`(tokens_table, cotangent_table)`, int32 `[rows]` or None), that operand's rows at its entries
    (`gmm_call`'s `gather`: a mixture of experts' tokens and a scattered product's cotangent, read where
    they lie), Mosaic GPU's launch's alone; an empty pair of them none (`tgmm_gather`), so the call routes,
    keys and binds as one with none; `beside`, further cotangents of the same rows and dtype side by side
    with `cotangent`, each one's gradient an output of the one launch (`mosaic_tgmm.tgmm`'s `beside`: a gated
    MLP's gate and up kernel gradients reading the rows once), Mosaic GPU's launch's alone; `summed_as`, the
    dtype its sums are stored as where an epilogue rounds them before `out_dtype` (`gemm.gemm_t`'s), which
    its exact sums follow (`_summed`); `epilogue_operands`, its epilogue's side operands (`hooks`' axes over
    the gradient's `groups`, depth `rows` and width `columns`), Mosaic GPU's launch's alone."""
    gather = tgmm_gather(gather)
    # Positional as the launch binds them: each past the last one given, the ones before it given as none.
    later = (*((tuple(beside),) if beside or epilogue_operands else ()),
            *((tuple(epilogue_operands),) if epilogue_operands else ()))
    arguments = (tokens, cotangent, sizes, tuple(prologue_operands),
                 *(() if gather is None and not later else (gather,)), *later)
    options = {'out_dtype': jnp.dtype(out_dtype).name, 'hooks': hooks, 'interpret': interpret,
               'exact_sums': _summed(promoted, tokens, summed_as or out_dtype), 'dense': dense}
    return _TGMMS, arguments, options
