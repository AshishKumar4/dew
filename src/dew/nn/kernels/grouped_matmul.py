"""The grouped matmul's routes, in MaxText's megablox shape: each group's rows of tokens times its matrix
(`gmm_call`: the forward, and the input gradient reading the matrix transposed) and each group's rows
transposed times its rows of the cotangent (`tgmm_call`: the kernel gradient), which `kernels.gemm` runs and
differentiates (`dew.nn.moe.expert_projection` through it). The grouped selector (`GROUPED`) runs a call on
Rime's GEMMs (`dew._rime.composites`: `rime.gemm`, `rime.grouped_gmm`, `rime.grouped_tgmm`, and the decode
`rime.splitk_gemv` where a call names it) wherever Rime's own planner takes the launch at its operands, a
paired call's products apart (`APART`), and every other call on XLA's program (`kernels.xla_products`:
`jax.lax.ragged_dot`, a dense dot). A bf16 `rime.gemm` that no fusion joins, on an A100, an A10, a B200 or a
B300, Rime leaves to XLA as it compiles, unless the call names Rime. The product's declaration
(`product.declared`) states which products they compute exactly."""

from __future__ import annotations

import contextlib
import dataclasses
import functools
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp

from dew import _cache
from dew._rime import rows_dispatch
from dew._rime.composites import common as rime_common, gemm as rime_gemm
from dew._rime.hooks import Program
from dew._rime.op_work import eight
from dew.nn.kernels.product import Product

from . import gemm_xla, generation, selection, targets
from ._gemm.hooks import NO_HOOKS, Hooks
from .generation import INHERENT
from .grouped_cells import Kind, Made
from .grouped_rows import Gather, gather_rows, group_offsets

PORTABLE_STAGE = selection.Refusal(
    'stage', "an explicit portable product (grouped_matmul='xla') runs no stage in a launch", row=INHERENT)
"""Why a stage named fused is refused beside a product named portable (`names_portable`), never rewritten."""


def names_portable() -> bool:
    """Whether the call names the portable product (`grouped_matmul='xla'`), which takes its consumers with
    it."""
    return selection.forced(generation.Choice.GROUPED_MATMUL) == 'xla'


def required(stages: tuple[generation.Choice, ...]) -> tuple[generation.Choice, ...]:
    """Stages the selected launch must execute, including a widening read with no callback: those the call
    names fused."""
    named = tuple(stage for stage in stages if selection.forced(stage) == 'fused')
    if named and names_portable():
        raise selection.KernelRefused(named[0], 'fused', PORTABLE_STAGE)
    return named


class RimeLaunch(NamedTuple):
    """The exact launch the planner priced and the arguments the dispatcher gives it."""

    launch: Callable
    operands: tuple
    quote: rime_common.Quote

    @classmethod
    def planned(cls, sm: str, launch: Callable, operands: tuple) -> RimeLaunch:
        """Keep the price with the exact callable and operands that earned it, probing unplaced types."""
        probed = jax.tree.map(rime_common.unplaced, operands)
        return cls(launch, operands, rime_common.quote(sm, launch, launch, *probed))


type HookPrograms = tuple[Program | None, Program | None] | str


@dataclasses.dataclass(frozen=True)
class GroupedCase:
    """A grouped product as the grouped selector reads it (`GROUPED`): whether a GPU kernel runs on its target
    (`placed`: a CUDA GPU of sm80 on), whether it sees its operands whole (`whole`: no automatic mesh axis
    splits them, `dew.nn.sharding.automatic_axes`), the `product` it declares, its `target`, the `kind` of
    call it is (`Kind`, as `gmm_call` and `tgmm_call` state it) and its `extents`."""

    placed: bool
    whole: bool
    product: Product
    target: targets.GpuTarget
    kind: Kind
    extents: tuple[int, int, int]
    """Its product's rows, depth and width: a kernel gradient's rows the ones it sums over, a
    product's those it walks (`walked_rows`)."""
    paired: bool = False
    """Whether it is several products in one launch: a pair's (`gmm_call`'s `paired`) or matrices side by side
    (`beside`), which run apart (`APART`)."""
    groups: int = 1
    """Its group sizes' count (`gmm_call`'s and `tgmm_call`'s third argument), a dense call's one."""
    required: tuple[generation.Choice, ...] = ()
    """The stages its launch must run (`required`)."""
    derived: bool = False
    """Whether a reverse pass asks for the product (`gemm`'s input gradients and kernel gradients, a stated
    reverse's `gemm_t`): a role its dispatch carries, which a primal's product of the same orientation or kind
    does not, a transposed product a caller asks for of its own (`gemm_t`'s `derived`) among them
    (`_rime_direction`)."""
    explicit: bool = False
    """Whether the call or a reused `Route.forced` explicitly named Rime's GEMMs (`explicit=true` on
    `rime.gemm`, keeping plain BF16 products on Rime where auto defers to XLA)."""
    bound: HookPrograms | None = dataclasses.field(default=None, kw_only=True, compare=False, repr=False)
    """A row shard's hooks translated over the whole product before the split."""
    stated: tuple[ProductArguments | GradientArguments, dict] = dataclasses.field(
        kw_only=True, compare=False, repr=False)
    """The arguments and options its call was made of (`gmm_call`'s, `tgmm_call`'s), the one statement of the
    call its route and its launch read (`case_launch`)."""

    @functools.cached_property
    def rime(self) -> RimeLaunch | selection.Refusal:
        """Its one Rime launch, or the refusal of Rime's GEMMs (`_rime_admitted`), asked once."""
        return _rime_admitted(self)

    @functools.cached_property
    def programs(self) -> HookPrograms:
        """Its hooks as Rime's element programs, or the reason Rime's programs do not say one of them
        (`_rime_programs`), asked once."""
        return _rime_programs(self) if self.bound is None else self.bound

    @property
    def gathered(self) -> bool:
        """Whether its rows are gathered from the tokens by a table (`gmm_call`'s `gather`)."""
        return self.kind.gathered

    @property
    def scattered(self) -> bool:
        """Whether its rows land where a table says (`gmm_call`'s `scatter`)."""
        return self.kind.scattered


_Need = selection.Requirement[GroupedCase]
"""A requirement of a `GroupedCase`."""

DECLARATION = _Need('declaration', lambda case: case.explicit or not case.product.declared_alone,
                    lambda case: f"{case.product.refusal}: the portable product computes the declaration",
                    row='ledger 1295', kind='handoff')
"""A declaration the call states for the kernels, whatever its role: one they refuse for the declaration
alone (`Product.declared_alone`) a hand-off to the portable product where no call names them, asked before
a derivative's hand-off (`RIME`) so an unnamed call says that, and a named one's refusal raised
(`SUPPORTS`' 'product')."""

SUPPORTS = (
    _Need('capability', lambda case: case.placed, "the kernels need a CUDA GPU of sm80 or later",
          row=INHERENT),
    _Need('placement', lambda case: case.whole,
          "a mesh axis splits the operands, or a shard_map that checks varying axes holds them, and the "
          "kernels see whole arrays", row='ledger 1306'),
    _Need('product', lambda case: case.product.refusal is None, lambda case: case.product.refusal or '',
          row='ledger 1295'),
    _Need('extents', lambda case: 0 not in case.extents, "the call has no rows, depth or width",
          row=INHERENT),
)
"""What every launch needs of a grouped product: a GPU that runs it, whole operands, a product the kernels
compute exactly on the target (its declaration's refusal, a named call's raised), and some extent on each
axis (a product of no rows, depth or width is XLA's program, its sum of nothing)."""


def _drawn(case: GroupedCase) -> bool:
    """A product of rows by a matrix, no derivative's: a forward, or a draw's (`_cache.EXPERT_WIRE`, where no
    derivative is taken) reading its matrix transposed where it lies depth-contiguous, whose walk the call's
    kind states as an input gradient's."""
    return case.kind.made is Made.FORWARD or (
        bool(_cache.EXPERT_WIRE.value) and case.kind.made is Made.INPUT_GRADIENT)


def _is_gradient(case: GroupedCase) -> bool:
    """Whether `case` is any kernel-gradient call (`KERNEL_GRADIENT` or `EXACT_KERNEL_GRADIENT`)."""
    return case.kind.made in (Made.KERNEL_GRADIENT, Made.EXACT_KERNEL_GRADIENT)


def _rime_gemv_candidate(case: GroupedCase) -> bool:
    """Whether `case` is structurally eligible for Rime's multi-row decode GEMV (`rime.splitk_gemv`): a
    plain dense 16-bit draw reading a depth-contiguous matrix (`trans_rhs`) with no hooks."""
    if (case.paired or not bool(_cache.EXPERT_WIRE.value) or not case.kind.dense or not _drawn(case)
            or case.kind.fp8 or case.kind.promoted or not case.whole or case.product.refusal
            or case.product.compute not in (jnp.float16, jnp.bfloat16) or case.required):
        return False
    args, options = case.stated
    hooks = options['hooks']
    return (options['trans_rhs'] and hooks.epilogue is None and hooks.prologue is None
            and not hooks.out_dtypes and args.tokens.dtype == args.other.dtype)


def _two_part(case: GroupedCase) -> bool:
    """Whether `case` is a two-part gated pair (`gmm_call`'s `paired`, no `beside` matrices), which Rime's
    `b_parts=2` dense and grouped GEMMs execute in one kernel with a two-lane element program."""
    args, _ = case.stated
    if not isinstance(args, ProductArguments):
        return False
    return (args.paired is not None and not args.beside and args.paired.shape == args.kernel.shape
            and args.paired.dtype == args.kernel.dtype)


def _needs_routed_prologue_a(gathered: bool, prologue_a: str | None) -> bool:
    """Whether a gathered grouped GEMM's translated A-prologue reads row coordinates or row-addressed sides,
    requiring `routed_prologue_a=True` so Rime indexes routed slots `[0, M_out)` rather than source rows."""
    from dew._rime import hooks as rime_hooks

    return gathered and prologue_a is not None and rime_hooks.reads_rows(prologue_a)


def _rime_unfit(case: GroupedCase) -> str | None:
    """What `case` carries that Rime's launch does not take, None where nothing: on a GPU, every operand
    whole, no beside matrices (two-part gated pairs run via `b_parts=2`), no FP8 scales or promoted sum,
    hooks its programs say (a kernel gradient's none, one over a Parted prologue's ranges none). Its dtypes,
    its matrix's orientation (`b_layout`) and its groups' rows, routed or not, are the planner's to judge. A
    kernel gradient is `rime.grouped_tgmm`'s, its rows' groups summed apart (a dense one's one group,
    `[1, K, N]`), each operand's rows a table gathers gathered before it (`_rime_launch`)."""
    gradient = _is_gradient(case)
    if not case.placed or targets.tpu(case.target):
        return "no CUDA GPU of sm80 or later runs the call"
    if not case.whole:
        return "a mesh axis splits the operands"
    if case.product.refusal is not None:
        return case.product.refusal
    if case.paired and not _two_part(case):
        return "matrices side by side in one call"
    if case.kind.fp8:
        return "FP8 scales"
    if case.kind.promoted:
        return "fp32 sums asked above the default precision (a promoted product's exact sums)"
    if gradient and case.scattered:
        return "a kernel gradient of scattered rows"
    if isinstance(case.programs, str):
        return f"a hook Rime's element programs do not say: {case.programs}"
    _, prologue = case.programs
    args, options = case.stated
    hooks = options['hooks']
    if prologue is None and any(args.prologue_operands):
        return "prologue operands without a prologue hook"
    if hooks.ranges > 1:
        return f"a prologue over {hooks.ranges} column ranges of its rows side by side (a Parted prologue)"
    if hooks.epilogue is None and any(args.epilogue_operands):
        return "epilogue operands without an epilogue hook"
    if isinstance(args, GradientArguments):
        return "a kernel gradient of cotangents side by side" if args.beside else None
    if case.kind.dense and (args.first is not None or case.gathered or case.scattered):
        return "a dense product of a bank's matrix, or gathered or scattered rows"
    if (_needs_routed_prologue_a(case.gathered, None if prologue is None else prologue.text)
            and not rime_gemm.ROUTED_PROLOGUE_A):
        return "a row-addressed routed prologue on gathered rows without Rime routed_prologue_a support"
    return None


def _rime_epilogue(case: GroupedCase) -> Program | None:
    """`case`'s epilogue hook as Rime's element program (`dew._rime.hooks.program`: its accumulators the
    lanes, its side operands the call's epilogue operands over the output's rows and columns, its outputs the
    call's), or None where it has none; `hooks.Untranslatable` where Rime's programs do not say it (a
    broadcast or unsupported formed output, or an operation they lack), so a call never runs without its
    hook."""
    from dew._rime import hooks as rime_hooks

    _, options = case.stated
    two_part = _two_part(case)
    if options['hooks'].epilogue is None and not two_part:
        return None
    if _is_gradient(case):
        if options['hooks'].out_dtypes and len(options['hooks'].out_dtypes) > 1:
            raise rime_hooks.Untranslatable("a kernel gradient's multi-output epilogue")
        _, depth, width = case.extents
        hooks = dataclasses.replace(options['hooks'], group_tiles=True)
        return epilogue_program(hooks, _epilogue_operands(case), options['out_dtype'], (depth, width))
    if case.paired and not two_part:
        raise rime_hooks.Untranslatable("an epilogue of several products' accumulators")
    rows, _, width = case.extents
    if two_part and options['hooks'].epilogue is None:
        out_dt = jnp.dtype(options['out_dtype'])
        stated = options['hooks'].out_dtypes
        out_dtypes = tuple(jnp.dtype(dt) for dt in stated) if stated else (out_dt, out_dt)
        return rime_hooks.program(lambda gate, up: (gate, up), 2, (), ('rows', 'columns'), jnp.float32,
                                  out_dtypes, tile=(rows, width))
    return epilogue_program(options['hooks'], _epilogue_operands(case), options['out_dtype'], (rows, width),
                            lanes=2 if two_part else None)


def _epilogue_operands(case: GroupedCase) -> tuple:
    """`case`'s epilogue side operands as its call states them (`ProductArguments`, `GradientArguments`)."""
    args, _ = case.stated
    return tuple(args.epilogue_operands)


def epilogue_program(hooks: Hooks, sides: tuple, out_dtype, shape: tuple[int, int], *,
                     lanes: int | None = None) -> Program | None:
    """`hooks`' epilogue as Rime's element program on a product's fp32 sums (`dew._rime.hooks.program`: its
    accumulators the lanes, its side operands `sides` over the output's rows and columns, its outputs
    `hooks.out_dtypes`, else one in `out_dtype`, summed outputs via `output_summed`). `hooks.Untranslatable`
    where Rime's programs do not say it."""
    from dew._rime import hooks as rime_hooks
    from dew.nn.kernels._gemm import quantized
    from dew.nn.kernels._gemm.locality import LogicalProgram

    if hooks.epilogue is None:
        return None
    if isinstance(hooks.epilogue, LogicalProgram):
        if hooks.out_forms is not None or (hooks.out_dtypes and len(hooks.out_dtypes) != 1):
            raise rime_hooks.Untranslatable("a logical epilogue with formed or multi-output store")
        return rime_hooks.Program(hooks.epilogue.text, hooks.epilogue.read)
    out_dtypes = hooks.out_dtypes or (out_dtype,)
    out_spans: tuple[int | None, ...] | None = None
    if hooks.out_forms is not None:
        spans: list[int | None] = []
        for form in quantized.forms_of(hooks.out_forms, out_dtypes):
            if form is None:
                spans.append(None)
            elif form.summed and shape[1] % form.divisor == 0:
                spans.append(int(form.divisor))
            else:
                raise rime_hooks.Untranslatable("an epilogue storing formed outputs")
        out_spans = tuple(spans)
    inputs = _side_tiles(hooks, 'epilogue', sides, shape)
    return rime_hooks.program(hooks.epilogue, hooks.accumulators if lanes is None else lanes, inputs,
                              ('rows', 'columns'), jnp.float32, out_dtypes, tile=shape,
                              out_spans=out_spans)


def _rime_prologue(case: GroupedCase) -> Program | None:
    """`case`'s prologue hook as Rime's element program on its rows (`prologue_a`: each element of A widened,
    its side operands the call's prologue operands over its rows and depth, its one output the element the
    product multiplies), or None where it has none; `hooks.Untranslatable` where Rime's programs do not say
    it."""
    from dew._rime import hooks as rime_hooks
    from dew.nn.kernels.axes import blocks_of

    args, options = case.stated
    hooks = options['hooks']
    if hooks.prologue is None:
        return None
    if _is_gradient(case):
        raise rime_hooks.Untranslatable("a kernel gradient's prologue")
    depth = args.tokens.shape[1]
    if any(side.shape[at] * span != depth
           for side, axes in zip(args.prologue_operands, hooks.prologue_axes, strict=True)
           for at, axis in enumerate(axes) if (span := blocks_of(axis)) is not None):
        raise rime_hooks.Untranslatable(f"a side in blocks of the depth whose blocks do not tile its {depth}")
    dtype = jnp.dtype(args.tokens.dtype)
    shape = case.extents[:2]
    sides = _side_tiles(hooks, 'prologue', args.prologue_operands, shape)
    return rime_hooks.program(hooks.prologue, 1, sides, ('rows', 'depth'), dtype, (dtype,), tile=shape)


def _side_tiles(hooks: Hooks, name: str, sides: tuple, shape: tuple[int, int]) -> list:
    """Give the hook the same shapes its portable implementation reads. Grouped sides are read
    once per row and each depth scale spans its block. Broadcast dimensions stay singleton until
    the hook itself broadcasts them. The program records how to index the original side storage."""
    from dew._rime import hooks as rime_hooks
    from dew.nn.kernels._gemm import sides as hook_sides
    from dew.nn.kernels.axes import blocks_of

    if not hooks.sides_in_order:
        raise rime_hooks.Untranslatable("a side whose axes lie out of the launch's order")
    stored = getattr(hooks, name + '_axes')
    if hooks.group_tiles and name == 'epilogue':
        out = []
        for side, axes in zip(sides, stored, strict=True):
            desc = hook_sides.gradient_side(axes)
            out.append((desc.tile_struct(shape, jnp.dtype(side.dtype)), desc.backing_axes))
        return out
    rows, across = shape
    extents = {'rows': rows, 'groups': rows, 'depth' if name == 'prologue' else 'columns': across,
               **{axis: across for axes in stored for axis in axes if blocks_of(axis) is not None}}
    tiles = hooks.side_tiles(name, extents, [jnp.dtype(side.dtype) for side in sides])
    return list(zip(tiles, stored, strict=True))


def _rime_programs(case: GroupedCase) -> HookPrograms:
    """`case`'s epilogue and prologue programs (`_rime_epilogue`, `_rime_prologue`), or the reason Rime's
    programs do not say one of them, which its refusal states under its own code (`RIME`'s 'program')."""
    from dew._rime import hooks as rime_hooks

    try:
        return _rime_epilogue(case), _rime_prologue(case)
    except rime_hooks.Untranslatable as untranslatable:
        return str(untranslatable)


def _rime_admitted(case: GroupedCase) -> RimeLaunch | selection.Refusal:
    """Ask the target for the stated GEMM and, on decode, its eligible GEMV.
    Keep the cheapest admitted launch for both selection and dispatch.
    """
    if (unfit := _rime_unfit(case)) is not None:
        return selection.Refusal('rime', f"Rime's GEMMs do not take {unfit}", INHERENT)
    plan = (rime_gemm.grouped_tgmm if _is_gradient(case)
            else rime_gemm.gemm if case.kind.dense else rime_gemm.grouped_gmm)
    taken: list[RimeLaunch] = []

    def declined(sm: str) -> str | None:
        best = RimeLaunch.planned(sm, *_rime_launch(case, plan, sm))
        if _rime_gemv_candidate(case):
            gemv = _rime_gemv(case, sm)
            if gemv.quote.beats(best.quote):
                best = gemv
        taken.append(best)
        return best.quote.reason

    refused = rows_dispatch.plan_refused(declined, "GEMM")
    return taken[0] if refused is None else refused


def _rime_gemv(case: GroupedCase, sm: str) -> RimeLaunch:
    """Compare the unsplit GEMV with the proposed split and its actual merge launch."""
    args, options = case.stated
    out_dtype = jnp.dtype(options['out_dtype'])
    operands = (args.tokens, args.other)

    def direct(tokens, other):
        return rime_gemm.splitk_gemv(tokens, other[0], output_dtype=out_dtype)

    single = RimeLaunch.planned(sm, direct, operands)
    if single.quote.reason is not None:
        return single
    parts = rime_gemm.gemv_parts(sm, args.tokens, case.extents[2], out_dtype)
    if parts == 1:
        return single

    def split(tokens, other):
        sums = rime_gemm.splitk_gemv(tokens, other[0], output_dtype=out_dtype, requested_splits=parts)
        return rime_gemm.splitk_gemv_merge(sums, io_dtype=tokens.dtype, output_dtype=out_dtype)

    paired = RimeLaunch.planned(sm, split, operands)
    return paired if paired.quote.beats(single.quote) else single


def gather_for_tgmm(op: jax.Array, tbl, *, after: jax.Array | None = None) -> jax.Array | None:
    """Gather 2D `op` along an in-range `Gather` table via `routed.gather_sum` (`rime.gather_row`,
    `routes=1`) when `routed_kernel` selects Rime and grouped matmuls are not forced portable; else None.
    When `after` (a backward cotangent) is given, ties `op` to `after` via `optimization_barrier` so XLA
    cannot hoist the 8x-wider gathered tensor into the forward pass and pin it across layers."""
    from dew.nn.kernels import routed

    if names_portable() or not (isinstance(tbl, Gather) and tbl.in_range):
        return None
    rows = jnp.asarray(gather_rows(tbl), jnp.int32)
    if op.ndim == 2 and op.shape[0] > 0 and op.shape[1] > 0 and rows.ndim == 1 and rows.shape[0] > 0:
        table = rows[:, None]
        if routed.routed_kernel(op, table) == 'rime':
            if after is not None:
                op, _ = jax.lax.optimization_barrier((op, after))
            return routed.gather_sum(op, table)
    return None


def k_parts_eligible() -> bool:
    """Whether the current target, Rime schema (`K_PARTS`), and `grouped_matmul` choice allow `k_parts=2`."""
    return (rime_gemm.K_PARTS and rows_dispatch.target_sm() is not None
            and selection.forced(generation.Choice.GROUPED_MATMUL) in (None, RIME.name))


def k_parted_plan(a0, w0, a1, w1, group_sizes, *, out_dtype, first=None,
                  precision=None, summed_as: tuple = ()) -> RimeLaunch | None:
    """Plan `a0 @ w0^T + a1 @ w1^T` as one Blackwell TMA `rime.grouped_gmm(..., k_parts=2)` launch when the
    loaded Rime schema declares `k_parts` and Rime's planner admits it; else None."""
    from dew.nn.kernels.product import declared
    from dew.nn.sharding import launched_whole

    if not k_parts_eligible():
        return None
    sm = rows_dispatch.target_sm()
    assert sm is not None
    if (a0.ndim != 2 or a1.shape != a0.shape or w0.ndim != 3 or w1.shape != w0.shape
            or a0.dtype != a1.dtype or w0.dtype != w1.dtype or a0.dtype != w0.dtype
            or w0.shape[2] != a0.shape[1] or a0.shape[1] == 0
            or (first is None and w0.shape[0] == 1 and group_sizes.shape[0] > 1)):
        return None
    if not launched_whole(a0, w0, a1, w1, group_sizes, *(() if first is None else (first,))):
        return None
    product = declared(a0.dtype, precision, outputs=summed_as or (out_dtype,),
                       operands=(a0.dtype, w0.dtype))
    if product.refusal is not None or product.promoted:
        return None

    def launch(a0_in, w0_in, a1_in, w1_in, sizes_in, first_in):
        return rime_gemm.grouped_gmm(
            a0_in, w0_in, group_offsets(sizes_in), a1=a1_in, w1=w1_in,
            b_layout="nk", output_dtype=out_dtype, first=first_in)

    planned = RimeLaunch.planned(sm, launch, (a0, w0, a1, w1, group_sizes, first))
    return planned if planned.quote.reason is None else None


def _rime_launch(case: GroupedCase, plan: Callable, sm: str) -> tuple[Callable, tuple]:
    """`plan`'s launch at `case`'s operands for the target `sm`, `(launch, operands)`: a function of the
    call's array operands (abstract ones where a planner traces it, `jax.eval_shape(launch, *operands)`),
    so nothing is computed outside the trace that calls it. Its matrix where it lies (`[N, K]` read
    transposed, `trans_rhs`, else `[K, N]`: `b_layout`), a grouped GEMM's groups at their sizes' running
    offsets (`[G, N, K]` or `[G, K, N]` matrices, or a bank's from its `first`), its rows gathered where
    the call reads them (`gather_mode`) and scattered where it lands them (`scatter`); a kernel gradient's
    each group's rows of `tokens` transposed times its rows of the cotangent (`[G, K, N]`), each operand's
    rows at its table's entries where it has one, its FP32 sums where Rime's plan at `sm` splits a narrow
    output's into parts (`composites.gemm.tgmm_parts`); every other's at its one matrix."""
    args, options = case.stated
    tokens, other = args.tokens, args.other
    out_dtype = jnp.dtype(options['out_dtype'])
    # Its hooks as programs, their sides the call's epilogue then prologue operands after the product's own.
    if isinstance(case.programs, str):
        raise ValueError(f"a launch of a call whose hook Rime's programs do not say: {case.programs}")
    epilogue, prologue = case.programs
    hooks = options['hooks']
    two_part = _two_part(case)
    paired = args.paired if two_part and isinstance(args, ProductArguments) else None
    ep_mode = "swiglu" if two_part else "plain"
    hook = epilogue.text if epilogue is not None else None
    prologue_a = prologue.text if prologue is not None else None
    sides = (*(epilogue.operands(_epilogue_operands(case), hooks.epilogue_axes)
               if epilogue and hooks.epilogue is not None else ()),
             *(prologue.operands(args.prologue_operands, hooks.prologue_axes) if prologue else ()))
    several = bool(hooks.out_dtypes) or (two_part and hooks.epilogue is None)

    def as_stated(made):
        # A call stating its outputs' dtypes takes their tuple, one or more.
        return (made,) if several and not isinstance(made, tuple) else made

    if plan is rime_gemm.gemm:
        b_layout = 'nk' if options['trans_rhs'] else 'kn'
        explicit = case.explicit

        def dense(tokens, other, paired_b, sides):
            return as_stated(plan(tokens, other[0], *sides,
                                  b1=None if paired_b is None else paired_b[0],
                                  epilogue=ep_mode, output_dtype=out_dtype, b_layout=b_layout,
                                  hook=hook, prologue_a=prologue_a, explicit=explicit))

        return dense, (tokens, other, paired, sides)

    if plan is rime_gemm.grouped_tgmm:
        assert isinstance(args, GradientArguments)
        tables = args.gather or (None, None)
        # Rime's kernel gradient loads rows that lie as they are by TMA, and rows a table gathers through its
        # staging threads' transpose of both operands, whose B300 rate is a small fraction of its tensor
        # cores' (row 20063): each operand's rows a table gathers are gathered before the launch, which takes
        # both as they lie (`_rime_gathered`: Rime's `routed.gather_sum` where it takes them, else XLA's).
        rows, steps = jax.eval_shape(gemm_xla.gathered, (tokens, other), tables)
        # A bf16 or f16 gradient whose FP32 sums Rime's plan splits into parts takes them as FP32, which Rime
        # adds up alone, and rounds them once after (`tgmm_parts`). An epilogue program runs on whole sums
        # (`splits=1`), so it stores `out_dtype` directly.
        narrow = hook is None and jnp.dtype(out_dtype) in (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
        summed = narrow and rime_gemm.tgmm_parts(sm, rows, steps, args.sizes.shape[0],
                                                       gather_mode='none') > 1

        def _rime_gathered(operands: tuple, tbls: tuple) -> tuple:
            out = []
            for pos, (op, tbl) in enumerate(zip(operands, tbls, strict=True)):
                if tbl is None:
                    out.append(op)
                elif (fast := gather_for_tgmm(
                        op, tbl, after=operands[1] if pos == 0 else None)) is not None:
                    out.append(fast)
                else:
                    out.append(gemm_xla.gathered((op,), (tbl,))[0])
            return tuple(out)

        whole = case.kind.dense

        def gradient(tokens, cotangent, sizes, tables, ep_sides):
            made = plan(*_rime_gathered((tokens, cotangent), tables), group_offsets(sizes), *ep_sides,
                        output_dtype=jnp.float32 if summed else out_dtype, hook=hook, whole=whole)
            return as_stated(made.astype(out_dtype))

        return gradient, (tokens, other, args.sizes, tables, sides)
    assert isinstance(args, ProductArguments)
    first, gather, scatter = args.first, args.gather, args.scatter
    b_layout = 'nk' if options['trans_rhs'] else 'kn'

    def grouped(tokens, other, paired_w, sizes, gather, sides, first, scatter):
        # A permutation the launch stores each row at; rows summed into their tokens (`combined.Combined`) are
        # summed after `gemm`'s value (`combined.through`), its launch given none.
        gathered = () if gather is None else (jnp.asarray(gather_rows(gather), jnp.int32),)
        made = plan(tokens, other, group_offsets(sizes), *gathered, *sides, w1=paired_w, epilogue=ep_mode,
                    output_dtype=out_dtype, b_layout=b_layout,
                    gather_mode='gathered_rows' if gathered else 'none', first=first, scatter=scatter,
                    hook=hook, prologue_a=prologue_a,
                    routed_prologue_a=_needs_routed_prologue_a(bool(gathered), prologue_a))
        return as_stated(made)

    return grouped, (tokens, other, paired, args.sizes, gather, sides, first, scatter)


def _rime_direction(case: GroupedCase) -> bool:
    """A primal's product, or a derivative's Rime's GEMMs take (`GroupedCase.rime`): a reverse pass's other
    products (`GroupedCase.derived`, its dispatch's role) are the ordinary products' where a call names Rime,
    as a vector's transpose is (`_drawn`), whatever Rime refuses it for (its target, its operands' split,
    its product); a primal's product Rime does not take still refuses, a transposed product asked for of its
    own among them (`gemm_t`'s `derived`). Asked after `DECLARATION` alone (`RIME`), so an unnamed call's
    declaration hands it to the portable product as that, whatever its role."""
    return not case.derived or isinstance(case.rime, RimeLaunch)


def product_cases(rows: jax.ShapeDtypeStruct, matrix: jax.ShapeDtypeStruct, out_dtype, product: Product,
                  whole: bool) -> tuple[GroupedCase, GroupedCase, GroupedCase]:
    """A layer's product of `rows` (`[rows, depth]`) by `matrix` (`[depth, width]`, a bank
    `[groups, depth, width]`) as its launches read it: its forward, its input gradient, which reads the matrix
    the other way, and its kernel gradient; a dense one as `gemm` runs it, never a stack of one group (row
    9707)."""
    width = matrix.shape[-1]
    abstract = functools.partial(jax.ShapeDtypeStruct, dtype=rows.dtype)
    dense = matrix.ndim == 2
    held = matrix.shape if matrix.ndim == 3 else (1, *matrix.shape)
    matrices = abstract(held)
    sizes = jax.ShapeDtypeStruct((matrices.shape[0],), jnp.int32)
    # Each gradient a reverse pass's, as `gemm`'s reverse asks for it (`GroupedCase.derived`).
    calls = (gmm_call(rows, matrices, sizes, out_dtype=out_dtype, trans_rhs=False, interpret=False,
                      promoted=product.promoted, dense=dense),
             gmm_call(abstract((rows.shape[0], width)), matrices, sizes, out_dtype=rows.dtype,
                      trans_rhs=True, interpret=False, promoted=product.promoted, dense=dense),
             tgmm_call(rows, abstract((rows.shape[0], width)), sizes, out_dtype=matrix.dtype, interpret=False,
                       promoted=product.promoted, dense=dense))
    forward, gradient, kernel = (grouped_case(*call, product=product, whole=whole, derived=derived)
                                 for call, derived in zip(calls, (False, True, True), strict=True))
    return forward, gradient, kernel


def batched_launched(lhs: jax.Array | jax.ShapeDtypeStruct, rhs: jax.Array | jax.ShapeDtypeStruct, *,
                     out_dtype, trans_rhs: bool,
                     product: Product, whole: bool, interpret: bool) -> Callable | None:
    """Native `rime.batched_gemm` launch for plain 3D `[B, M, K] @ [B, N, K]^T` products
    (`_gemm.batched`), or None when the call should fold through `grouped_gmm` or XLA instead."""
    if (interpret or generation.draws() or not trans_rhs or not whole
            or product.refusal is not None or product.promoted):
        return None
    if selection.forced(generation.Choice.GROUPED_MATMUL) not in (None, RIME.name):
        return None
    out_dt = jnp.dtype(out_dtype)

    def launch(a: jax.Array, b: jax.Array) -> jax.Array:
        return rime_gemm.batched_gemm(a, b, output_dtype=out_dt)

    a_abs = jax.ShapeDtypeStruct(lhs.shape, lhs.dtype)
    b_abs = jax.ShapeDtypeStruct(rhs.shape, rhs.dtype)
    refused = rows_dispatch.plan_refused(
        lambda sm: rime_common.verdict(sm, launch, launch, a_abs, b_abs), "GEMM")
    return launch if refused is None else None


def _preferred_grouped(case: GroupedCase) -> str:
    """Matrices side by side run apart (`APART`); every other call — including two-part gated pairs
    (`b_parts=2`) and decode rows — prefers Rime's GEMMs (`RIME`), falling back to `APART` (for pairs) or
    XLA's program when Rime refuses it."""
    if case.paired and not _two_part(case):
        return APART.name
    return RIME.name


class Apart:
    """`launched`'s sentinel for products no launch takes whole: a pair's or matrices side by side
    (`gemm._apart`), each through the launch that takes it."""

    name = 'apart'


APART = Apart()

XLA = selection.Kernel[GroupedCase]('xla', (), generic=True, portable=True)

RIME = selection.Kernel[GroupedCase]('rime', (
    DECLARATION,
    _Need('direction', _rime_direction,
          "a derivative Rime's GEMMs do not take (an input gradient reading its matrix the other way, a "
          "kernel gradient) uses the ordinary derivative products", row=INHERENT, kind='handoff'),
    *SUPPORTS,
    _Need('program', lambda case: not isinstance(case.programs, str),
          lambda case: f"a hook Rime's element programs do not say: {case.programs}", row='ledger 19967'),
    selection.analysed('rime', lambda case: None if isinstance(case.rime, RimeLaunch) else case.rime,
                       INHERENT),
), generic=True, rime=True)
"""Rime's GEMMs (`dew._rime.composites`, `GroupedCase.rime`) where its hooks are Rime's element programs
(`GroupedCase.programs`, a hook they do not say refused under its own code, row 19967) and Rime's own
planner takes the launch."""

PRODUCTS_APART = selection.Kernel[GroupedCase](
    APART.name, (_Need('single', lambda case: case.paired, "the call is one product", row=INHERENT,
                       kind='handoff'),),
    generic=True, portable=True)
"""A paired call's or products' in one launch: each product its own call (`APART`), the launches that take
each its own. A call of one product (each of a pair's taken apart, and their derivatives' products) hands
the name on to the launches that take it, whatever named its products apart."""

GROUPED: selection.Op[GroupedCase] = selection.Op(generation.Choice.GROUPED_MATMUL, (
    PRODUCTS_APART, RIME, XLA), preferred=_preferred_grouped)
"""The grouped selector, in a fixed order: products in one launch apart, Rime's GEMMs where Rime's planner
takes the call, else XLA's program."""


class ProductArguments(NamedTuple):
    """A product's arguments as `gmm_call` states them (`GroupedCase.stated`), each by its name: its rows
    `tokens`, each group's matrix of `kernel` at `sizes`, its hooks' prologue and epilogue operands, and, None
    where it has none, a `paired` second matrix, a bank's `first` matrix, its rows' `gather` and `scatter`
    tables and matrices `beside` its own. The one view of them its admission, its work and its launch read."""

    tokens: jax.Array | jax.ShapeDtypeStruct
    kernel: jax.Array | jax.ShapeDtypeStruct
    sizes: jax.Array | jax.ShapeDtypeStruct
    prologue_operands: tuple = ()
    epilogue_operands: tuple = ()
    paired: jax.Array | jax.ShapeDtypeStruct | None = None
    first: jax.Array | None = None
    gather: jax.Array | None = None
    scatter: jax.Array | None = None
    beside: tuple | None = None

    @property
    def other(self) -> jax.Array | jax.ShapeDtypeStruct:
        """The operand the rows multiply: its matrices."""
        return self.kernel


class GradientArguments(NamedTuple):
    """A kernel gradient's arguments as `tgmm_call` states them (`GroupedCase.stated`), each by its name: its
    rows `tokens` and `cotangent` at `sizes`, its prologue operands, its tables (`gather`, a pair, None where
    neither operand has one, `tgmm_gather`), further cotangents `beside` its own and its epilogue operands."""

    tokens: jax.Array | jax.ShapeDtypeStruct
    cotangent: jax.Array | jax.ShapeDtypeStruct
    sizes: jax.Array | jax.ShapeDtypeStruct
    prologue_operands: tuple = ()
    gather: tuple | None = None
    beside: tuple = ()
    epilogue_operands: tuple = ()

    @property
    def other(self) -> jax.Array | jax.ShapeDtypeStruct:
        """The operand the rows multiply: the cotangent."""
        return self.cotangent


_GMMS = ('gmm',)
"""`gmm_call`'s launches: a product of rows by each group's matrix."""
_TGMMS = ('tgmm',)
"""`tgmm_call`'s launches: each group's rows transposed times its cotangent's."""


def walked_rows(tokens, gather, *, gradient: bool) -> int:
    """The rows a grouped call's product walks: its `tokens`', or its `gather` table's where it gathers its
    tokens; a kernel gradient's (`gradient`) its tokens' table (`gather`'s first), else its cotangent's, the
    tokens then whole."""
    if gradient:
        return next((table for table in gather or () if table is not None), tokens).shape[0]
    return (tokens if gather is None else gather).shape[0]


def tgmm_gather(gather: tuple | None) -> tuple | None:
    """A kernel gradient's `gather` as every reader of its call takes it: its pair of tables, or None where it
    has no table for either operand, an empty pair of them gathering no rows (row 15607)."""
    if gather is None:
        return None
    if len(gather) != 2:
        raise ValueError(f"a kernel gradient's gather is a table or None for each of its two operands, not "
                         f"{len(gather)} of them")
    return None if all(table is None for table in gather) else tuple(gather)


def grouped_case(launches, arguments: ProductArguments | GradientArguments, options, *, product: Product,
                 whole: bool, stages: tuple[generation.Choice, ...] = (), derived: bool = False,
                 explicit: bool | None = None) -> GroupedCase:
    """The `GroupedCase` of `launches` called with `arguments` and `options` (`gmm_call`, `tgmm_call`), its
    kind of call as they state it: a kernel gradient (exactly summed or not) from `tgmm_call`'s, an input
    gradient or a forward from `gmm_call`'s, dense or grouped, a reverse pass's where `derived` whatever its
    kind (`GroupedCase.derived`); and whether a GPU kernel runs on its target
    (`placed`: a CUDA GPU's from compute capability 8.0, never a CPU's, which interprets a GPU's only as the
    GPU it states, `generation.assumed`)."""
    gradient = launches is _TGMMS
    if gradient:
        made = Made.EXACT_KERNEL_GRADIENT if options['exact_sums'] else Made.KERNEL_GRADIENT
    else:
        made = Made.INPUT_GRADIENT if options['trans_rhs'] else Made.FORWARD
    fp8 = any(eight(argument.dtype) for argument in (arguments.tokens, arguments.other))
    gathered = arguments.gather is not None
    scattered = isinstance(arguments, ProductArguments) and arguments.scatter is not None
    # A pair or matrices side by side (`gmm_call`'s further operands, a gradient's further cotangents) run
    # apart.
    paired = (bool(arguments.beside) if isinstance(arguments, GradientArguments)
              else arguments.paired is not None or arguments.beside is not None)
    rows = walked_rows(arguments.tokens, arguments.gather, gradient=gradient)
    depth = arguments.tokens.shape[1] // options['hooks'].ranges
    width = (arguments.other.shape[1] if gradient
             else arguments.other.shape[1 if options['trans_rhs'] else 2])
    target = generation.gpu_target()
    cuda = targets.capability(target.generation)
    placed = cuda is not None and cuda[0] * 10 + cuda[1] >= generation.BF16_GPU
    kind = Kind(bool(options['dense']), made, fp8=fp8, gathered=gathered, scattered=scattered,
                promoted=options['exact_sums'] is True)
    named = selection.forced(generation.Choice.GROUPED_MATMUL) == RIME.name if explicit is None else explicit
    return GroupedCase(placed, whole, product, target, kind, (rows, depth, width), paired=paired,
                       groups=arguments.sizes.shape[0], stated=(arguments, options),
                       required=required(stages), derived=derived, explicit=named)


def route_scope(selected: generation.Route | None):
    """Bind a reused route's forced product choice so stage admission, selection, and XLA passthrough
    emission honor `selected.forced` identically to `generation.chosen`."""
    if selected is None or selected.forced is None:
        return contextlib.nullcontext()
    return generation.chosen(grouped_matmul=selected.forced)


def _with_selected_pin(case: GroupedCase, selected: generation.Route | None) -> GroupedCase:
    """Carry a reused `Route.forced` explicit flag onto `case` without rewriting stage requirements."""
    if selected is None or selected.forced is None:
        return case
    explicit = selected.forced == RIME.name
    return dataclasses.replace(case, explicit=explicit) if case.explicit != explicit else case


def row_programs(case: GroupedCase, rows: int, *,
                 selected: generation.Route | None = None) -> HookPrograms | None:
    """Translate hooks on the logical product, then plan each shard at its own row count.
    Both the probe and the launch run the same program. A named kernel's refusal carries
    the reason for the shard, where the launch would actually run."""
    with route_scope(selected):
        case = _with_selected_pin(case, selected)
        with _cache.trial():
            logical = dataclasses.replace(case, extents=(rows, *case.extents[1:]))
            local = dataclasses.replace(case, bound=logical.programs)
            return local.programs if _chosen(local, selected=selected).kernel == RIME.name else None


def launched(launches, arguments, options, *, product: Product, whole: bool,
             selected: generation.Route | None = None, stages: tuple[generation.Choice, ...] = (),
             derived: bool = False, bound: HookPrograms | None = None):
    """The launch of `launches` that runs the call (`arguments`, `options`) as `GROUPED` selects it
    (`case_launch`, its case made here)."""
    with route_scope(selected):
        case = grouped_case(launches, arguments, options, product=product, whole=whole, stages=stages,
                            derived=derived)
        return case_launch(case if bound is None else dataclasses.replace(case, bound=bound),
                           selected=selected)


def case_launch(case: GroupedCase, *, selected: generation.Route | None = None):
    """The launch that runs the call as `case` states it, as `GROUPED` selects it, ready to call: Rime's GEMM
    where it takes the call, `APART` where a paired call's products run apart, or None where XLA's program
    takes it. `selected`, the route a caller's own selection of this call found unreported (a reverse pass's
    one launch for several products), taken and reported as it is, the call selected once (row 8735)."""
    with route_scope(selected):
        case = _with_selected_pin(case, selected)
        route = generation.published(_chosen(case, selected=selected))
        if route.kernel == APART.name:
            return APART
        if route.kernel == RIME.name:
            # The selector chose Rime's GEMMs only where its plan takes the call (the `rime` need).
            admitted = case.rime
            assert isinstance(admitted, RimeLaunch), admitted
            return functools.partial(admitted.launch, *admitted.operands)
        return None


def _chosen(case: GroupedCase, *, selected: generation.Route | None) -> generation.Route:
    """`case_launch`'s route for `case`, decided unreported (`selection.decided`): a caller's route as it
    found it unless it names Rime's GEMMs where they refuse this call (`RIME`: its placement, its product
    under this context's facts, a region's route decided under another's), the call then selected again; a
    stage the call's launch must run (`required`) refused where XLA's program or its products apart take
    it."""
    case = _with_selected_pin(case, selected)
    if selected is None or (selected.kernel == RIME.name and RIME.refused(case) is not None):
        selected = selection.decided(GROUPED, case, named=None if selected is None else selected.forced)
    stage = next(iter(case.required), None)
    if stage is None or selected.kernel == RIME.name or generation.draws():
        return selected
    reason = selected.refusal or selection.Refusal(
        'stage', f"{selected.kernel} cannot run {stage} inside this product", row=INHERENT)
    raise selection.KernelRefused(stage, 'fused', reason)


def gmm_call(tokens, kernel, sizes, prologue_operands: tuple = (), epilogue_operands: tuple = (),
             paired: jax.Array | jax.ShapeDtypeStruct | None = None, first: jax.Array | None = None,
             gather: jax.Array | None = None, scatter: jax.Array | None = None, beside: tuple = (), *,
             out_dtype, trans_rhs: bool, hooks: Hooks = NO_HOOKS, interpret: bool, promoted: bool = False,
             dense: bool = False) -> tuple:
    """The launches, arguments and options of each group's rows of `tokens` times its matrix of `kernel`, both
    of one dtype, with its hooks (`gemm.gemm`). `promoted`, the declared product's
    (`product.Product`), adds each depth step's partial apart (`exact_sums`), which an unpromoted
    fp32 output leaves to its launch (`_summed`); `dense`, one group of every row (a dense product);
    `paired`, a second matrix of `kernel`'s shape multiplied by the same rows; `first`, an int32 scalar, the
    matrix of `kernel`, a stack of more matrices than `sizes` has groups, that the first group reads, group
    `g` reading `first + g` where it lies (a banked layer's experts, `gemm.gemm`'s `layer`); `gather`, int32
    `[rows]`, the rows of `tokens` the product's rows are, in order (a mixture of experts' tokens read where
    they lie, row 1376); `scatter`, int32 `[rows]` a permutation, the output row each product row lands at
    (its slots written in token order); `beside`, matrices of `kernel`'s groups and depth side by side with
    it, each its own output (row 6794), which its products apart take."""
    arguments = ProductArguments(tokens, kernel, sizes, tuple(prologue_operands), tuple(epilogue_operands),
                                 paired, first, gather, scatter, tuple(beside) or None)
    options = {'out_dtype': jnp.dtype(out_dtype).name, 'trans_rhs': trans_rhs, 'hooks': hooks,
               'interpret': interpret, 'exact_sums': _summed(promoted, tokens, out_dtype), 'dense': dense}
    return _GMMS, arguments, options


def _summed(promoted: bool, tokens, out_dtype) -> bool | None:
    """A call's `exact_sums`: True where its product is promoted; None, the launch's own choice, where it is
    not and its 16-bit products' sums are an fp32 output's, which no 16-bit output's one rounding hides (row
    15359); else False."""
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
    they lie); an empty pair of them none (`tgmm_gather`), so the call routes, keys and binds as one with
    none; `beside`, further cotangents of the same rows and dtype side by side with `cotangent`, each one's
    gradient an output of the one launch (a gated MLP's gate and up kernel gradients reading the rows once);
    `summed_as`, the dtype its sums are stored as where an epilogue rounds them before `out_dtype`
    (`gemm.gemm_t`'s), which its exact sums follow (`_summed`); `epilogue_operands`, its epilogue's side
    operands (`hooks`' axes over the gradient's `groups`, depth `rows` and width `columns`)."""
    arguments = GradientArguments(tokens, cotangent, sizes, tuple(prologue_operands), tgmm_gather(gather),
                                  tuple(beside), tuple(epilogue_operands))
    options = {'out_dtype': jnp.dtype(out_dtype).name, 'hooks': hooks, 'interpret': interpret,
               'exact_sums': _summed(promoted, tokens, summed_as or out_dtype), 'dense': dense}
    return _TGMMS, arguments, options
