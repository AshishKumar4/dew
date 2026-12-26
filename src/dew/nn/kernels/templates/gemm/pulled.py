"""Dew: an entrywise prologue's pullback as a launch of its own (`gemm._prologue_cotangents`): the multiplied
operand's cotangent pulled back through the prologue to its rows and side operands, each program a tile of
its rows' columns (`rows.pointwise`), where no product's epilogue carries it (`gemm_route.prologue_pulled`
refused: a pair's registers). Its arithmetic the fused epilogue's (`hooks.PulledPrologue`), so the
two forms of the pullback agree; a grouped call's unrouted rows zeros, as there."""

import dataclasses
import functools

import jax
import jax.numpy as jnp
from jax.core import ShapedArray

from dew.nn.kernels import generation, tuning
from dew.nn.kernels.generation import INHERENT
from dew.nn.kernels.grouped_rows import routed_rows
from dew.nn.kernels.selection import Kernel, Op, Requirement, select
from dew.nn.kernels.templates.gemm.hooks import PulledPrologue
from dew.nn.kernels.templates.gemm.locality import RowProgram
from dew.nn.sharding import explicit_spec, launched_whole, manual_map, rows_on_mesh, spec_partitions


@dataclasses.dataclass(frozen=True)
class PulledCase:
    """A prologue's pullback as its selector reads it (`PULLED`): whether the target is a CUDA GPU of sm80
    or later, which the rows' launches lower for (an interpreted check's assumed one among them), whether its
    launch reads its operands whole or a shard of each its own (`mapped`: whole, or split alike by one
    Explicit placement, `_shared_spec`), each operand's storage dtype (an 8-bit row's beside a bf16
    cotangent promoting to none), and the pullback's whole program (`program`: `hooks.PulledPrologue` traced
    at the operands' shapes, `locality.RowProgram`), which the launch runs restricted to each of its tiles,
    so a constant of the operands' shapes stays the whole call's: each entry's own where it restricts to one
    (`RowProgram.cell`, proven of the traced program, along the rows and the columns), traced only where the
    launch's other requirements hold (an XLA pin's or another target's call traces none)."""

    placed: bool
    mapped: bool
    dtypes: frozenset
    program: RowProgram[PulledPrologue]


PULLED_DTYPES = frozenset(jnp.dtype(dtype) for dtype in (jnp.bfloat16, jnp.float16, jnp.float32))
"""The rows the launch reads (`rows.pointwise`'s)."""

PULLED: Op[PulledCase] = Op(generation.Choice.PROLOGUE_PULLBACK, (
    Kernel('pallas', (
        Requirement('capability', lambda case: case.placed,
                    "the rows' launches need a CUDA GPU of sm80 or later", row=INHERENT),
        Requirement('placement', lambda case: case.mapped,
                    "no Explicit axis places the rows, which an automatic one may split, or the operands lie "
                    "apart", row=INHERENT),
        Requirement('dtype', lambda case: case.dtypes <= PULLED_DTYPES,
                    lambda case: f"the launch reads bf16, fp16 or fp32 operands, not "
                                 f"{sorted(map(str, case.dtypes - PULLED_DTYPES))}", row=INHERENT),
        Requirement('locality', lambda case: case.program.cell is not None,
                    "the pullback reads other rows' or columns' entries, which a launch's tiles do not hold",
                    row=INHERENT))),
    Kernel('xla', (), generic=True, portable=True)))
"""The pullback's selector: the rows' launch, each element's cotangents from its own tiles, read and written
once (a B200's XLA fusion of a SwiGLU's pullback ran at a third of the part's bandwidth: 605 us of a 973 us
MoE down projection's input gradient); XLA's fusion of the same VJP where a call names it, or where the
launch cannot run it, which a call naming the launch is refused (`selection.KernelRefused`, row 17309)."""


def launched(meaning, dtype, d_operand: jax.Array, lhs: jax.Array, sides: tuple, group_sizes, *,
             interpret_on_cpu: bool = False, packed: jax.Array | None = None) -> tuple | None:
    """`lhs`'s and the side operands' cotangents from the multiplied operand's `d_operand` through the
    prologue's `meaning` rounded to `dtype` (every operand `[rows, depth]`), from the rows' launch where its
    selector takes it (`PULLED`): each in its operand's dtype, a grouped call's unrouted rows (past
    `group_sizes`' sum) zeros; None where XLA's pullback runs. Interpreted where the platform its code is
    chosen for is no GPU's (`generation.backend`: an interpreted assumption's placed CPU, not a step traced
    for an assumed GPU on a CPU, which lowers it for that GPU) or where its call asks `interpret_on_cpu` and
    the context places it on a CPU
    (`xla_products.interpreted`), as the call's own launches are. With `packed`, the
    operands are adjacent column ranges of one projection, read and written in
    that layout. The selector still sees their individual logical shapes."""
    from dew.nn.kernels import xla_products
    from dew.nn.kernels.templates import rows

    floating = (d_operand, lhs, *sides)
    case, spec = plan(meaning, dtype, floating, group_sizes)
    if select(PULLED, case).kernel != 'pallas':
        return None
    active = () if group_sizes is None else (_row_mask(group_sizes, lhs.shape[0]),)
    parts = (1 + len(sides),) if packed is not None else (1,) * (1 + len(sides))
    if packed is not None:
        floating = d_operand, packed

    def launch(*operands):
        return _pulled(*operands, transform=case.program,
                       parts=(1, *parts) + (rows.Scalars(1),) * len(active), output_parts=parts,
                       dtypes=tuple(each.dtype for each in floating[1:]),
                       aliases=((1, 0),) if packed is not None else (),
                       interpret=generation.backend() != 'gpu' or xla_products.interpreted(interpret_on_cpu))

    if spec is None:
        return launch(*floating, *active)
    # Each shard its own rows' elements, the row mask split along their rows alone, each cotangent placed
    # as its operand is.
    rows_only = jax.sharding.PartitionSpec(spec[0], None)
    return manual_map(launch, (spec,) * len(floating) + (rows_only,) * len(active),
                      (spec,) * len(parts))(*floating, *active)


def plan(meaning, dtype, floating, group_sizes):
    """The selector case and placement for both the emitted launch and its region quote.
    The row mask has the variance of the group sizes. Only a running kernel needs its value."""
    from dew.algebra import forms

    cuda = generation.capability(generation.device_generation())
    whole = launched_whole(*floating, *(() if group_sizes is None else (group_sizes,)))
    spec = None if whole else _shared_spec(floating)
    grouped = group_sizes is not None
    masks = (_row_mask_type(group_sizes, floating[0].shape[0]),) if grouped else ()
    program = RowProgram(PulledPrologue(meaning, jnp.dtype(dtype), prior=False, grouped=grouped,
                                        emit_operand=False),
                         tuple(jax.ShapeDtypeStruct(each.shape, each.dtype) for each in (*floating, *masks)),
                         ((0, 1),) * len(floating) + ((0, None),) * len(masks), 1,
                         tuple(forms.typed(each, weak=True) for each in (*floating, *masks)))
    return PulledCase(cuda is not None and cuda >= (8, 0), whole or spec is not None,
                      frozenset(jnp.dtype(each.dtype) for each in floating), program), spec


@tuning.lowered_once(('transform', 'parts', 'output_parts', 'dtypes', 'aliases', 'interpret'))
def _pulled(*operands, transform: RowProgram, parts: tuple, output_parts: tuple, dtypes: tuple,
            aliases: tuple, interpret: bool) -> tuple:
    """The pullback's rows launch (`rows.pointwise`) of `transform` (the pullback's whole program, each tile
    its restriction, a key as a launch's hook is), lowered once a form (`tuning.lowered_once`), as the
    pointwise SwiGLU's launches are (`norm_swiglu._pointwise`): a model's same-shape layers one launch, its
    kernel named and held (row 17311). Triton's masked launch, whose lowering broadcasts the hook's scalars
    and a row's mask across its tile (Mosaic GPU's warpgroups take no implicit broadcast: the pullback of a
    SwiGLU's refused there)."""
    from dew.nn.kernels.templates import rows

    return rows.pointwise(operands, transform, name="prologue_pullback", parts=parts,
                          output_parts=output_parts, dtypes=dtypes, interpret=interpret, mosaic=False,
                          aliases=aliases)


def _row_mask(group_sizes, rows: int) -> jax.Array:
    """A grouped call's row mask, a value a row: 1 where a row is routed (`routed_rows`), else 0."""
    return routed_rows(group_sizes, rows).astype(jnp.int32)[:, None]


def _row_mask_type(group_sizes, rows: int) -> ShapedArray:
    """`_row_mask`'s type, of its program traced alone (placed and varying as `group_sizes` are), its value
    made by none."""
    [typed] = jax.make_jaxpr(functools.partial(_row_mask, rows=rows))(group_sizes).out_avals
    assert isinstance(typed, ShapedArray), typed
    return typed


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
