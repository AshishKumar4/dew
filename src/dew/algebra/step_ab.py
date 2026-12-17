"""Product regions a whole step's A/B decides (`fusion._takes`): where a measured cell gives a region's
launch XLA's dot, but its matrix's nearest receipt times the template close enough behind it that the region
fused still weighs the cheaper (`candidate`), the template takes it while it runs at most `BEHIND` behind,
its launch named the template's (`named_launch`); further behind, the region stays XLA's, listed for that
A/B among a step's routes (`listed`)."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

from dew.nn.kernels import generation
from dew.nn.programs import dtype_of, shape_of

if TYPE_CHECKING:
    from dew.algebra.fusion import Index, Region

BEHIND = 1.15
"""How far behind XLA's dot a template's product may run on its own, its receipt's ratio, and still take a
region its fused price at that ratio wins (`fusion._takes`; kernel-templates.md §6: a template behind its
reference past parity takes the default where its fused region's price beats the reference's region, up to
about 15% behind, the whole step's A/B confirming it)."""


@dataclasses.dataclass(frozen=True)
class Candidate:
    """A region a whole step's A/B decides (`fusion.RegionDecision.candidate`): the template's ratio to XLA's
    dot its matrix's nearest receipt timed (`grouped_cells.timed_ratio`, of its operands' and stored dtypes:
    an estimate for this call, timed at `timed_rows`, no measurement of its own cell), and the region's
    prices in seconds, fused at that ratio and its product and epilogue apart."""

    ratio: float
    timed_rows: int
    fused: float
    apart: float


def candidate(index: Index, region: Region, found, rows: int | None = None) -> Candidate | None:
    """Whether `region`, its epilogue the kernel's and its residency kept with it, is a whole step's A/B to
    decide (`fusion.RegionDecision.candidate`): its product's launch XLA's by a measured cell (a forward's or
    an input gradient's, `grouped_matmul.DECLARED`) whose matrix a receipt timed as a bare product of its
    operands' dtype storing what the region stores (`grouped_cells.timed_ratio`, the timed rows nearest its
    own: an estimate for this call; a dot summing into fp32 whose epilogue casts it to bf16 stores bf16, as a
    bf16-out receipt's product does, its sum in fp32 too), and the region fused at that ratio `r` the cheaper
    (`found.fused_seconds * r < found.unfused_seconds`: the product and its epilogue apart). Its receipt read
    at the `rows` its launch runs where given (a device's own, where the region runs on each's,
    `fusion.LaidRows.local`), as its prices weigh it."""
    from dew.nn.kernels import grouped_cells

    launch, fused, apart = found.launch, found.fused_seconds, found.unfused_seconds
    refusal = None if launch is None else launch.refusal
    if (launch is None or refusal is None or refusal.code != "measured" or launch.forced is not None
            or not found.resident or region.form.grouped or region.form.transpose_lhs or fused is None
            or apart is None):
        return None
    product = index.jaxpr.eqns[region.product]
    lhs, matrix = product.invars[:2]
    written = {dtype_of(var) for var in region.outputs}
    operands = dtype_of(lhs)
    stored = written.pop() if len(written) == 1 else dtype_of(product.outvars[0])
    if operands is None or stored is None:
        return None
    made = grouped_cells.Made.INPUT_GRADIENT if region.form.transpose_rhs else grouped_cells.Made.FORWARD
    shape = shape_of(matrix)
    rows = math.prod(shape_of(lhs)[:-1]) if rows is None else rows
    timed = grouped_cells.timed_ratio(launch.target, made, (shape[0], shape[1]), rows,
                                      dtype=str(operands), stored=str(stored))
    if timed is None or fused * timed[1] >= apart:
        return None
    return Candidate(timed[1], timed[0], fused * timed[1], apart)


def listed(candidate: Candidate) -> None:
    """The route a region not fused reports where it is a whole step's A/B candidate
    (`fusion.RegionDecision.candidate`): its epilogue XLA's beside the fused launch it prefers, refused for
    that A/B with its receipt's ratio and both prices, so the step's routes list it (`generation.routes`)."""
    from dew.nn.kernels.selection import Refusal

    generation.route(generation.Choice.GEMM_EPILOGUE, kernel="xla", preferred="fused", refusal=Refusal(
        "step_ab", f"estimated from its matrix's nearest receipt ({candidate.timed_rows} rows: the template "
        f"{candidate.ratio:.3f}x XLA's dot), fused {candidate.fused * 1e6:.1f} us against "
        f"{candidate.apart * 1e6:.1f} us apart: a whole step's A/B to decide",
        row="kernel-templates.md §6: a template behind its reference past parity", kind="measured"))


def named_launch(call: Callable, launch) -> Callable:
    """`call` with its product's launch the kernel `launch` (a `generation.Route`) prefers, named as an A/B's
    arm names it (`generation.chosen`), where a measured cell gave it XLA's."""
    def named(*inputs):
        with generation.chosen(**{str(launch.choice): launch.preferred}):
            return call(*inputs)

    return named
