"""Dew: an entrywise prologue's pullback as a launch of its own (`gemm._prologue_cotangents`): the multiplied
operand's cotangent pulled back through the prologue to its rows and side operands, Rime's row map of the
pullback's element program (`rime.row_map`), where no product's epilogue carries it
(`gemm_route.prologue_pulled` refused: a pair's registers). Its arithmetic the fused epilogue's
(`hooks.PulledPrologue`), so the two forms of the pullback agree; a grouped call's unrouted rows zeros, as
there."""

import dataclasses
import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp

from dew._rime import hooks, rows_dispatch
from dew._rime.composites import common as rime_common
from dew.nn import programs
from dew.nn.kernels import generation
from dew.nn.kernels._gemm.hooks import PulledPrologue
from dew.nn.kernels.generation import INHERENT
from dew.nn.kernels.grouped_rows import routed_rows
from dew.nn.kernels.selection import Kernel, Op, Requirement, select
from dew.nn.sharding import (
    explicit_spec,
    launched_whole,
    manual_map,
    rows_on_mesh,
    shard_shapes,
    spec_partitions,
)


@dataclasses.dataclass(frozen=True)
class PulledCase:
    """A prologue's pullback as its selector reads it (`PULLED`): whether its launch reads its operands whole
    or a shard of each its own (`mapped`: whole, or split alike by one Explicit placement, `_shared_spec`),
    each operand's storage dtype (an 8-bit row's beside a bf16 cotangent promoting to none), the pullback's
    element program (`program`: `hooks.PulledPrologue` traced at the call's operands, `plan`; where none of
    Rime's states it, why, a pullback reading other rows' or columns' entries among them; None where its
    operands lie apart, untraced), the launch's
    operands (`operands`: those the program reads, `read` of the cotangent, the operands or `packed`'s parts
    and the row mask, each shard's own where a map runs it) and its outputs' layout (`outputs`: a packed
    projection's parts side by side, `rime.row_map`'s)."""

    mapped: bool
    dtypes: frozenset
    program: str | hooks.Untranslatable | None
    operands: tuple[jax.ShapeDtypeStruct, ...]
    read: tuple[bool, ...]
    outputs: str | None
    aliases: str | None


PULLED_DTYPES = frozenset(jnp.dtype(dtype) for dtype in (jnp.bfloat16, jnp.float16, jnp.float32))
"""The rows the launch reads."""


def _declined(case: PulledCase, sm: str) -> str | None:
    """Why Rime's planner declines the pullback's row map at its operands on `sm`
    (`rime_common.Launch.declined`); one that states no program makes no launch."""
    from dew._rime.composites import rows as rime_rows

    if not isinstance(case.program, str):
        return "the pullback states no element program"
    return rime_common.launch(rime_rows.row_map, *case.operands, program=case.program,
                              outputs=case.outputs, aliases=case.aliases).declined(sm)


PULLED: Op[PulledCase] = Op(generation.Choice.PROLOGUE_PULLBACK, (
    rows_dispatch.rime_kernel((
        Requirement('placement', lambda case: case.mapped,
                    "no Explicit axis places the rows, which an automatic one may split, or the operands lie "
                    "apart", row=INHERENT),
        Requirement('dtype', lambda case: case.dtypes <= PULLED_DTYPES,
                    lambda case: f"the launch reads bf16, fp16 or fp32 operands, not "
                                 f"{sorted(map(str, case.dtypes - PULLED_DTYPES))}", row=INHERENT),
        Requirement('program', lambda case: not isinstance(case.program, hooks.Untranslatable),
                    lambda case: f"the pullback is none of Rime's element programs: {case.program}",
                    row=INHERENT)),
        _declined, "pullback row map"),
    Kernel('xla', (), generic=True, portable=True)))
"""The pullback's selector: Rime's row map, each element's cotangents from its own entries, read and written
once (a B200's XLA fusion of a SwiGLU's pullback ran at a third of the part's bandwidth: 605 us of a 973 us
MoE down projection's input gradient); XLA's fusion of the same VJP where a call names it, or where the
launch cannot run it, which a call naming the launch is refused (`selection.KernelRefused`, row 17309)."""


def launched(meaning, dtype, d_operand: jax.Array, lhs: jax.Array, sides: tuple, group_sizes, *,
             packed: jax.Array | None = None) -> tuple | None:
    """`lhs`'s and the side operands' cotangents from the multiplied operand's `d_operand` through the
    prologue's `meaning` rounded to `dtype` (every operand `[rows, depth]`), from Rime's row map where its
    selector takes it (`PULLED`): each in its operand's dtype, a grouped call's unrouted rows (past
    `group_sizes`' sum) zeros; None where XLA's pullback runs. With `packed`, the operands are adjacent
    column ranges of one projection, read and written in that layout (its cotangent one `[rows, parts *
    depth]` output, in place of it). The selector still sees their individual logical shapes."""
    from dew._rime.composites import rows as rime_rows

    floating = (d_operand, lhs, *sides)
    case, spec = plan(meaning, dtype, floating, group_sizes, packed)
    if select(PULLED, case).kernel != 'rime':
        return None
    parts = 1 + len(sides)
    laid = (d_operand, *((lhs, *sides) if packed is None else (packed,)),
            *(() if group_sizes is None else (_row_mask(group_sizes, lhs.shape[0]),)))
    operands = tuple(each for each, read in zip(laid, case.read, strict=True) if read)
    launch = functools.partial(rime_rows.row_map, program=case.program, outputs=case.outputs,
                               aliases=case.aliases)
    if spec is None:
        return launch(*operands)
    outputs = (spec,) * (1 if packed is not None else parts)
    return manual_map(launch, _specs(spec, operands), outputs)(*operands)


def plan(meaning, dtype, floating, group_sizes, packed: jax.Array | None = None) -> tuple:
    """The selector case and the launch's placement: the pullback's element program over the cotangent, each
    operand (all parts of `packed` as one `hooks.Parts` side where given, aliased in place to output 0) and a
    grouped call's row mask (`_row_mask`, a byte a row), read as `PulledPrologue` reads them, traced at the
    call's own operands (`programs.typed`: their shapes, placements and the axes a map's body varies them
    over), so a value the pullback derives from them (its rows' count, its mesh's extent) is the whole call's
    in every element's program."""
    whole = launched_whole(*floating, *(() if group_sizes is None else (group_sizes,)))
    spec = None if whole else _shared_spec(floating)
    parts = len(floating) - 1
    hook = PulledPrologue(meaning, jnp.dtype(dtype), prior=False, grouped=group_sizes is not None,
                          emit_operand=False)
    typed = [programs.typed(each.aval, weak=True) for each in floating]
    masks = [] if group_sizes is None else [programs.typed(_row_mask_type(group_sizes, floating[0].shape[0]))]
    traced_fn: Callable
    if packed is None:
        traced_fn = hook
        sides: list[tuple[hooks.SideTile, hooks.Placing]] = [
            (typed[0], ("rows", "columns")),
            *((each, ("rows", "columns")) for each in typed[1:]),
            *((mask, ("rows",)) for mask in masks),
        ]
        laid = (*floating, *masks)
        out_dtypes = [each.dtype for each in floating[1:]]
        outputs_attr = None
    else:
        def _packed_hook(d_op, packed_parts, *rest):
            return hook(d_op, *packed_parts, *rest)
        traced_fn = _packed_hook
        sides = [
            (typed[0], ("rows", "columns")),
            (tuple(typed[1:]), hooks.Parts(parts)),
            *((mask, ("rows",)) for mask in masks),
        ]
        laid = (floating[0], packed, *masks)
        out_dtypes = [packed.dtype] * parts
        outputs_attr = f"parted:{parts}" if parts > 1 else None
    # Traced where a launch would run it: operands a map places apart trace no common program.
    built = _program(traced_fn, sides, out_dtypes) if whole or spec is not None else None
    program = built.text if isinstance(built, hooks.Program) else built
    read = built.read if isinstance(built, hooks.Program) else (True,) * len(sides)
    kept = [each for each, taken in zip(laid, read, strict=True) if taken]
    # As the launch takes them: each shard's own where a map runs it.
    operands = (tuple(jax.ShapeDtypeStruct(each.shape, each.dtype) for each in kept) if spec is None
                else shard_shapes(kept, _specs(spec, kept)))
    aliases = f"0:{int(read[0])}" if packed is not None and read[1] else None
    return PulledCase(whole or spec is not None, frozenset(jnp.dtype(each.dtype) for each in floating),
                      program, operands, read, outputs_attr, aliases), spec


def _row_mask(group_sizes, rows: int) -> jax.Array:
    """Whether each of `rows` rows is a routed one (`routed_rows`), a byte a row as the row map reads it: its
    kernel's ABI holds no boolean buffer (Rime's plan check refuses a PRED one)."""
    return routed_rows(group_sizes, rows).astype(jnp.uint8)


def _row_mask_type(group_sizes, rows: int):
    """The row mask's type (`_row_mask`, traced alone: placed and varying as `group_sizes` are), its value
    made by none."""
    [typed] = jax.make_jaxpr(functools.partial(_row_mask, rows=rows))(group_sizes).out_avals
    return typed


def _program(hook, sides: list[tuple[hooks.SideTile, hooks.Placing]],
             out_dtypes: list) -> hooks.Program | hooks.Untranslatable:
    """The pullback's element program (`hooks.program`, no lanes, every operand a side); where none of
    Rime's states it, why (its selector's refusal)."""
    try:
        return hooks.program(hook, 0, sides, ("rows", "columns"), jnp.float32, out_dtypes)
    except hooks.Untranslatable as untranslatable:
        return untranslatable


def _specs(spec: jax.sharding.PartitionSpec, operands) -> tuple[jax.sharding.PartitionSpec, ...]:
    """Each of the launch's `operands` as a map places it: a `[rows, depth]` operand by `spec`, the row mask
    along the rows alone."""
    return tuple(spec if each.ndim == 2 else jax.sharding.PartitionSpec(spec[0]) for each in operands)


def _shared_spec(operands) -> jax.sharding.PartitionSpec | None:
    """The one placement the pullback's `[rows, depth]` operands share, which an entrywise map's shards each
    take of every operand alike (`sharding.manual_map`, replicated over every axis it leaves unnamed): their
    rows on the axes a call's rows lie on (`sharding.rows_on_mesh`: their type's Explicit axes and the Auto
    ones the residual stream's layout lays rows by, a run's Auto data axis among them), their depth as their
    type splits it (`sharding.explicit_spec`); None where they lie apart, or where no axis splits them."""
    def placed(operand) -> jax.sharding.PartitionSpec:
        explicit = explicit_spec(operand)
        depth = None if explicit is None else spec_partitions(explicit.spec)[1]
        return jax.sharding.PartitionSpec(*rows_on_mesh(operand), depth)

    specs = {placed(each) for each in operands}
    (only,) = specs if len(specs) == 1 else (None,)
    return None if only is None or all(entry is None for entry in only) else only
