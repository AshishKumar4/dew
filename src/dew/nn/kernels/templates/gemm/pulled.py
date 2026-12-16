"""Dew: an entrywise prologue's pullback as a launch of its own (`gemm._prologue_cotangents`): the multiplied
operand's cotangent pulled back through the prologue to its rows and side operands, each program a tile of
its rows' columns (`rows.pointwise`), where no product's epilogue carries it (`gemm._prologue_pulled`
refused: a pair's registers). Its arithmetic the fused epilogue's (`hooks.PulledPrologue`), so the
two forms of the pullback agree; a grouped call's unrouted rows zeros, as there."""

import dataclasses

import jax
import jax.numpy as jnp

from dew.nn.kernels import generation, tuning
from dew.nn.kernels.generation import INHERENT
from dew.nn.kernels.selection import Kernel, Op, Requirement, select
from dew.nn.kernels.templates.gemm import launched_whole, routed_rows
from dew.nn.kernels.templates.gemm.hooks import PulledPrologue
from dew.nn.kernels.templates.gemm.locality import entrywise_pullback
from dew.nn.sharding import automatic_axes, explicit_spec, on_shards


@dataclasses.dataclass(frozen=True)
class PulledCase:
    """A prologue's pullback as its selector reads it (`PULLED`): whether the target is a CUDA GPU of sm80
    or later, which the rows' launches lower for (an interpreted check's assumed one among them), whether its
    launch reads its operands whole or a shard of each its own (`mapped`: whole, or split alike by one
    Explicit placement, `_shared_spec`), each operand's storage dtype (an 8-bit row's beside a bf16
    cotangent promoting to none), and whether its actual pullback is each entry's own (`entrywise`,
    `locality.entrywise_pullback`), which a launch's tiles alone hold."""

    placed: bool
    mapped: bool
    dtypes: frozenset
    entrywise: bool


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
        Requirement('locality', lambda case: case.entrywise,
                    "the pullback reads other rows' or columns' entries, which a launch's tiles do not hold",
                    row=INHERENT))),
    Kernel('xla', (), generic=True)))
"""The pullback's selector: the rows' launch, each element's cotangents from its own tiles, read and written
once (a B200's XLA fusion of a SwiGLU's pullback ran at a third of the part's bandwidth: 605 us of a 973 us
MoE down projection's input gradient); XLA's fusion of the same VJP where a call names it, or where the
launch cannot run it, which a call naming the launch is refused (`selection.KernelRefused`, row 17309)."""


def launched(meaning, dtype, d_operand: jax.Array, lhs: jax.Array, sides: tuple, group_sizes) -> tuple | None:
    """`lhs`'s and the side operands' cotangents from the multiplied operand's `d_operand` through the
    prologue's `meaning` rounded to `dtype` (every operand `[rows, depth]`), from the rows' launch where its
    selector takes it (`PULLED`): each in its operand's dtype, a grouped call's unrouted rows (past
    `group_sizes`' sum) zeros; None where XLA's pullback runs."""
    from dew.nn.kernels import routed
    from dew.nn.kernels.templates import rows

    cuda = generation.capability(generation.device_generation())
    floating = (d_operand, lhs, *sides)
    whole = launched_whole(*floating, *(() if group_sizes is None else (group_sizes,)))
    spec = None if whole else _shared_spec(floating)
    case = PulledCase(cuda is not None and cuda >= (8, 0), whole or spec is not None,
                      frozenset(jnp.dtype(each.dtype) for each in floating),
                      entrywise_pullback(meaning, lhs, sides, dtype))
    if select(PULLED, case).kernel != 'pallas':
        return None
    grouped = group_sizes is not None
    # The fused epilogue's arithmetic, a grouped call's unrouted rows zeros by its row mask (a value a row).
    transform = PulledPrologue(meaning, jnp.dtype(dtype), prior=False, grouped=grouped, emit_operand=False)
    active = (routed_rows(group_sizes, lhs.shape[0]).astype(jnp.int32),) if grouped else ()

    def launch(*operands):
        # A row's mask a value a row (`rows.Scalars`), spread along its row by the launch.
        operands = (*operands[:len(floating)], *(each[:, None] for each in operands[len(floating):]))
        return _pulled(*operands, transform=transform,
                       parts=(1,) * len(floating) + (rows.Scalars(1),) * len(active),
                       output_parts=(1,) * (1 + len(sides)),
                       dtypes=tuple(each.dtype for each in floating[1:]), interpret=routed.interpreted())

    if spec is None:
        return launch(*floating, *active)
    # Each shard its own rows' elements, the row mask split with them (`sharding.on_shards`), each
    # cotangent placed as its operand is.
    return on_shards(launch, spec, (*floating, *active))


@tuning.lowered_once(('transform', 'parts', 'output_parts', 'dtypes', 'interpret'))
def _pulled(*operands, transform: PulledPrologue, parts: tuple, output_parts: tuple, dtypes: tuple,
            interpret: bool) -> tuple:
    """The pullback's rows launch (`rows.pointwise`) of `transform` (a `hooks.PulledPrologue`, a key as a
    launch's hook is), lowered once a form (`tuning.lowered_once`), as the pointwise SwiGLU's launches are
    (`norm_swiglu._pointwise`): a model's same-shape layers one launch, its kernel named and held (row
    17311). Triton's masked launch, whose lowering broadcasts the hook's scalars and a row's mask across its
    tile (Mosaic GPU's warpgroups take no implicit broadcast: the pullback of a SwiGLU's refused there)."""
    from dew.nn.kernels.templates import rows

    return rows.pointwise(operands, transform, name="prologue_pullback", parts=parts,
                          output_parts=output_parts, dtypes=dtypes, interpret=interpret, mosaic=False)


def _shared_spec(operands) -> jax.sharding.PartitionSpec | None:
    """The one Explicit placement the pullback's `[rows, depth]` operands share (`sharding.explicit_spec`),
    which an entrywise map's shards each take of every operand alike, replicated over every axis it leaves
    unnamed (`sharding.manual_map`, an Auto axis beside it among them); None where they lie apart (one
    split, another whole or split otherwise), or where it splits nothing while an Auto axis may split them,
    the partitioner's placement, which no type states."""
    placed = {explicit_spec(each) for each in operands}
    (only,) = placed if len(placed) == 1 else (None,)
    if only is None or (only.is_fully_replicated and automatic_axes()):
        return None
    return only.spec
