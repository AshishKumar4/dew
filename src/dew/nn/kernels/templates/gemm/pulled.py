"""Dew: an entrywise prologue's pullback as a launch of its own (`gemm._prologue_cotangents`): the multiplied
operand's cotangent pulled back through the prologue to its rows and side operands, each program a tile of
its rows' columns (`rows.pointwise`), where no product's epilogue carries it (`gemm._prologue_pulled`
refused: a pair's registers). Its arithmetic the fused epilogue's (`hooks.PulledPrologue`), so the
two forms of the pullback agree; a grouped call's unrouted rows zeros, as there."""

import dataclasses

import jax
import jax.numpy as jnp

from dew.nn.kernels import generation
from dew.nn.kernels.generation import INHERENT
from dew.nn.kernels.selection import Kernel, Op, Requirement, select
from dew.nn.kernels.templates.gemm import launched_whole, routed_rows
from dew.nn.kernels.templates.gemm.hooks import PulledPrologue


@dataclasses.dataclass(frozen=True)
class PulledCase:
    """A prologue's pullback as its selector reads it (`PULLED`): whether the target is a CUDA GPU of sm80
    or later, which the rows' launches lower for (an interpreted check's assumed one among them), whether a
    launch reads its operands whole (`whole`: no mesh axis splits them), and the dtype its operands promote
    to."""

    placed: bool
    whole: bool
    dtype: jnp.dtype


PULLED_DTYPES = frozenset(jnp.dtype(dtype) for dtype in (jnp.bfloat16, jnp.float16, jnp.float32))
"""The rows the launch reads (`rows.pointwise`'s)."""

PULLED: Op[PulledCase] = Op(generation.Choice.PROLOGUE_PULLBACK, (
    Kernel('pallas', (
        Requirement('capability', lambda case: case.placed,
                    "the rows' launches need a CUDA GPU of sm80 or later", row=INHERENT),
        Requirement('placement', lambda case: case.whole,
                    "a mesh axis splits the rows, which a launch reads whole", row=INHERENT, kind='handoff'),
        Requirement('dtype', lambda case: case.dtype in PULLED_DTYPES,
                    lambda case: f"the launch reads bf16, fp16 or fp32 rows, not {case.dtype}", row=INHERENT,
                    kind='handoff'))),
    Kernel('xla', (), generic=True)))
"""The pullback's selector: the rows' launch, each element's cotangents from its own tiles, read and written
once (a B200's XLA fusion of a SwiGLU's pullback ran at a third of the part's bandwidth: 605 us of a 973 us
MoE down projection's input gradient); XLA's fusion of the same VJP where a call names it."""


@dataclasses.dataclass(frozen=True)
class _Masked:
    """The launch's arithmetic on a tile (`rows.pointwise`'s transform): the operand's cotangent and the
    prologue's rows and sides pulled back (`PulledPrologue`, no grouped mask), each output zero on a row
    `active` (a value a row, last) marks unrouted where `grouped`."""

    pulled: PulledPrologue
    grouped: bool

    def __call__(self, acc, *tiles):
        if not self.grouped:
            return self.pulled(acc, *tiles)
        *tiles, active = tiles
        return tuple(jnp.where(active != 0, each, 0) for each in self.pulled(acc, *tiles))


def launched(meaning, dtype, d_operand: jax.Array, lhs: jax.Array, sides: tuple, group_sizes) -> tuple | None:
    """`lhs`'s and the side operands' cotangents from the multiplied operand's `d_operand` through the
    prologue's `meaning` rounded to `dtype` (every operand `[rows, depth]`), from the rows' launch where its
    selector takes it (`PULLED`): each in its operand's dtype, a grouped call's unrouted rows (past
    `group_sizes`' sum) zeros; None where XLA's pullback runs."""
    from dew.nn.kernels import routed
    from dew.nn.kernels.templates import rows

    cuda = generation.capability(generation.device_generation())
    floating = (d_operand, lhs, *sides)
    case = PulledCase(cuda is not None and cuda >= (8, 0),
                      launched_whole(*floating, *(() if group_sizes is None else (group_sizes,))),
                      jnp.result_type(*floating))
    if select(PULLED, case).kernel != 'pallas':
        return None
    grouped = group_sizes is not None
    pulled = PulledPrologue(meaning, jnp.dtype(dtype), prior=False, grouped=False, emit_operand=False)
    transform = _Masked(pulled, grouped)
    active = (routed_rows(group_sizes, lhs.shape[0]).astype(jnp.int32)[:, None],) if grouped else ()
    # Triton's masked launch, whose lowering broadcasts the hook's scalars and a row's mask across its tile
    # (Mosaic GPU's warpgroups take no implicit broadcast: the pullback of a SwiGLU's refused there).
    return rows.pointwise((*floating, *active), transform, name="prologue_pullback",
                          parts=(1,) * len(floating) + (rows.Scalars(1),) * len(active),
                          output_parts=(1,) * (1 + len(sides)),
                          dtypes=tuple(each.dtype for each in floating[1:]), interpret=routed.interpreted(),
                          mosaic=False)
