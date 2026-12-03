"""The selector's evaluation of a kernel's requirements (`dew.nn.kernels.selection`): in their order, up to
the first that refuses, so no requirement runs on a call an earlier one ruled out; a forced kernel's report
names the rest only as it is asked for."""

import dataclasses

from dew.nn.kernels import generation
from dew.nn.kernels.selection import Kernel, Op, Refusal, Requirement


@dataclasses.dataclass(frozen=True)
class Call:
    rows: int


class Unplanned(AssertionError):
    """`planned` asked to plan a call it has no plan for: run past the requirement that refused it."""


def planned(call: Call) -> Refusal | None:
    """A requirement that plans the call its predecessor admits: a call of more than four rows, which the
    'rows' requirement refuses, has no plan (the GEMM's split derivation past `rows`)."""
    if call.rows > 4:
        raise Unplanned(f"planned a call of {call.rows} rows, which 'rows' refused")
    return None


ROWS = Requirement[Call]('rows', lambda call: call.rows <= 4, "more than four rows", row='INHERENT')
WIDE = Requirement[Call]('wide', lambda call: False, "never wide", row='INHERENT')


def op(*supports: Requirement[Call]) -> Op[Call]:
    return Op(generation.Choice.RMS_NORM, (Kernel('template', supports), Kernel('xla', (), generic=True)))


