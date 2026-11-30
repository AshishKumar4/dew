"""A launch's work by emission (row 5895): its kernel body's jaxpr, each equation priced in Dew's units
(`cost.Work`) as each of a program's warpgroups runs it, its roles' branches resolved by its warpgroup's index
(`handoffs.Schedule.run`'s conditionals and switch on `lax.axis_index`), an equation its lowering drops (a
pure one nothing reads, `_emitted_equations`) none. A loop of trips its jaxpr states (`scan`) counts each
trip as it runs, where it stands. The outermost loop whose trips its data decides (`while`) and that runs its
walk's steps (`derivatives.WalkStep` marks, `mosaic.stepped`) counts one step of its walk
(`Emitted.stepped`), a trip's work over the steps the trip runs, which the launch's statement of its walk's
steps multiplies; any other such loop its body once. A tensor-core product counts its logical operands'
shapes (its refs' transforms applied), by its operands' precision; an exponential, a conversion and each
other operation of the CUDA cores its output's elements; a copy between memories its bytes, in device memory
and in shared memory. A primitive no rule here prices raises (`Unpriced`): the count states every
instruction a kernel emits."""

import collections
import concurrent.futures
import contextvars
import dataclasses
import functools
import itertools
import math
import operator
import threading
import weakref
from collections.abc import Callable, Hashable, Mapping, Sequence
from types import MappingProxyType
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import ad_util, core as jax_core, pjit
from jax._src.lax import control_flow
from jax._src.pallas import mpmd, pallas_call, primitives as pallas
from jax._src.pallas.mosaic import primitives as tpu
from jax._src.pallas.mosaic_gpu import core as gpu_core, primitives as gpu
from jax._src.pallas.triton import core as triton_core
from jax._src.state import indexing, primitives as state, types as state_types
from jax.experimental import pallas as pl
from jax.experimental.mosaic.gpu import fragmented_array as fragments
from jax.experimental.mosaic.gpu.launch_context import CopyPartition

from dew.nn import derivatives, division, programs
from dew.nn.kernels import generation, launches, multiprocessor
from dew.nn.kernels.templates import inline_work, provenance, report, resources
from dew.nn.kernels.templates.cost import (
    ISSUED_UNITS,
    Chain,
    Stated,
    Work,
    by_buffer,
    followed,
    issued as issue_slots,
    most,
    multiplied,
    repeated,
    stored,
)
from dew.nn.kernels.templates.emitted import Choice, Emitted, Ending, Role, mean
from dew.nn.kernels.templates.product import product_mode


class Unpriced(ValueError):
    """A primitive in a kernel's body no rule of `emitted` prices."""


def priced(jaxpr: jax_core.Jaxpr, forms: Mapping | None) -> bool:
    """Whether `emitted` prices every operation of `jaxpr`, a hook's as its launch's body runs it, its
    special functions in the launch's `forms` (`forms_of` its family's compiler parameters): what admits a
    hook to a launch whose cost its body's count states (`hooks.lowers`), so no launch admits an operation its
    count then refuses (the review of Train 1517: an epilogue's `tan`) or leaves unpriced (Train 1520's
    review, F4: an fp32 `sin` a GEMM's accurate forms state none of, which no forms counted as an
    exponential)."""
    try:
        counted = emitted(jaxpr, 1, None, forms=forms)
    except Unpriced:
        return False
    held = (counted.fixed, counted.tiled, counted.ends, counted.only,
            *(step for step in counted.stepped if step is not None))
    return not any(work.unpriced_operations for work in held)


def emitted(body: jax_core.Jaxpr, warpgroups: int, axis: str | None, *, device: Sequence[int] = (),
            forms: Mapping | None = None, issued: float = 1.0,
            cluster: Mapping[str, int] = MappingProxyType({}),
            segments: tuple[float, ...] | None = None) -> Emitted:
    """`body`, a kernel's jaxpr (its `mpmd_map`'s or its `pallas_call`'s), as each of a program's
    `warpgroups` warpgroups along `axis` runs it (`Emitted`; a program of one, no axis, a TPU's or an
    mma.sync family's). Its operands at the indices `device` are refs in device memory, each read and write
    of them its bytes' device traffic (a Triton launch's blocks, which its loads and stores move: the decode
    merge's, `merged._channel_block`). Its special functions in `forms` where given (a Mosaic GPU kernel's,
    `forms_of`), else one MUFU an element each (`operation_work`). A wait on a barrier no landing of its own
    answers waits for what another warpgroup or an earlier trip of a loop lands on it (a producer's copies, a
    pipelined walk's next step's, `_Arrivals`), its roles counted again where a first count found any (row
    4123). The work a consumer's share issues only where it meets its group's rows (`derivatives.Issued`)
    counts at `issued`, the share of its steps whose share does (`Stated.issued`'s, `_Counting.cond`). A
    program of a `cluster` (its CTAs along each of its axes, a core map's) counts each CTA's warpgroups at
    its place in the cluster, its roles the cluster's (`Emitted.ctas`): what one CTA alone issues (a pair's
    leader's products) counted once, what each issues (its rows' finish) each's (row 14275). A walking
    warpgroup's loops step at the `segments` of its walk's steps it states (`Stated.segments`, an equal run of
    its loops a segment), their mean where None; segments its loops do not divide into are refused
    (`ValueError`)."""
    values = [_DEVICE if at in device else _barrier(var) or _buffer(var, at)
              for at, var in enumerate(body.invars)]
    kernel = forms in _KERNEL_FORMS.values()
    architecture = generation.lowering_architecture() if kernel else None
    shared = _Shared(forms, _Arrivals(), layouts(body) if kernel else {}, issued, cluster,
                     congruent=provenance.congruences(body) if kernel else {},
                     indexed=provenance.indexed(body, _ELEMENTWISE) if kernel else frozenset(),
                     control=None if architecture is None else architecture.control)
    # Each warpgroup's place: its CTA's index along each cluster axis, its own along `axis`.
    places: list[dict[Hashable, int]] = [
        {**dict(zip(cluster, cta, strict=True)), **({} if axis is None else {axis: index})}
        for cta in itertools.product(*map(range, cluster.values())) for index in range(warpgroups)]

    def counted() -> list[Role]:
        roles = []
        for place in places:
            counting = _Counting(place, shared)
            counting.run(body, values)
            roles.append(Role(counting.held(), tuple(counting.walks), counting.tiled, tuple(counting.endings),
                              counting.peak, streamed=counting.streamed))
        return roles

    roles = counted()
    if segments is not None and any(role.walks and len(role.walks) % len(segments) for role in roles):
        raise ValueError(f"a launch states {len(segments)} segments of its walk where its warpgroups walk "
                         f"{sorted({len(role.walks) for role in roles if role.walks})} loops")
    return Emitted(tuple(counted() if shared.arrivals.collected() else roles), frozenset(shared.touched),
                   math.prod(cluster.values()), segments)


_DEVICE = object()
"""A ref in device memory, as `emitted`'s walk holds it (`_Counting.equation` prices its reads and writes)."""


@dataclasses.dataclass(frozen=True)
class _Barrier:
    """A barrier array a kernel allocates (an operand of its own or its scope's, `run_scoped`), as every
    warpgroup's count holds it: one allocation however each role's branch names it, so what one warpgroup
    lands on it another's wait reads (`_Arrivals`)."""

    allocated: jax_core.Var


@dataclasses.dataclass(frozen=True)
class _Buffer:
    """A buffer a launch takes or makes as the count holds its kernel body's ref to it: its place `at` among
    the body's inputs, so an access of it names it (`Emitted.touched`) and a copy reading it counts its reads
    as its own (`Work.device_reads`)."""

    at: int


def _buffer(var: jax_core.Var, at: int) -> _Buffer | None:
    """`var` at `at` as a count holds it where it is a ref of data (`_Buffer`): a GPU's in its device memory,
    a TPU core's in its HBM or its scalar memory, as its call places it; None for any other (a semaphore's, a
    barrier's, a value)."""
    inner = var.aval.inner_aval if isinstance(var.aval, state_types.AbstractRef) else None
    held = isinstance(inner, jax_core.ShapedArray) and not jnp.issubdtype(inner.dtype, jax.dtypes.extended)
    return _Buffer(at) if held else None


def _barrier(var: jax_core.Var) -> _Barrier | None:
    """`var` as a count holds it where it is a barrier array (`_Barrier`: a ref of a barrier type), None for
    any other operand."""
    aval = var.aval
    inner = aval.inner_aval if isinstance(aval, state_types.AbstractRef) else None
    if isinstance(inner, jax_core.ShapedArray) and isinstance(
            inner.dtype, gpu_core.BarrierType | gpu_core.ClusterBarrierType):
        return _Barrier(var)
    return None


class _Arrivals:
    """What a loop's trips land on each barrier a kernel allocates (`_Barrier`) that their count never waits
    on: a producer warpgroup's copies, a pipelined walk's next step's, collected as a count of the kernel's
    roles runs (`left`); and read as the next count prices a wait no landing of its own answers
    (`arriving`): its paths, each one no other outlasts (`Work.__add__`). What lands outside a loop's trip
    arrives for none, its wait a round trip as before: a program's one load onto a barrier of one slot held a
    walk's whole path to one stage, and a scan's trips, counted in one count, chained their copies into one
    arrival (M-FS-65, this head's first form re-read on its own code: a gated delta net's states launch
    priced at 1.34 of its time, KDA's weighted at 3.69)."""

    def __init__(self):
        self.landed: dict[_Barrier, tuple[Chain, ...]] = {}
        self.arrived: dict[_Barrier, tuple[Chain, ...]] = {}

    def left(self, landing: Mapping) -> None:
        """Collect what a loop's trip left unwaited (`landing`)."""
        for barrier, chain in landing.items():
            if isinstance(barrier, _Barrier):
                held = Work(chains=self.landed.get(barrier, ()))
                self.landed[barrier] = (held + Work(chains=(chain,))).chains

    def collected(self) -> bool:
        """Take what the count left as what arrives on each barrier; whether anything does."""
        self.arrived = dict(self.landed)
        return bool(self.arrived)

    def arriving(self, barrier) -> tuple[Chain, ...]:
        """The paths that arrive on `barrier`, none where the count took none."""
        return self.arrived.get(barrier, ())


@dataclasses.dataclass(frozen=True)
class _Shared:
    """What every count of one body shares (`emitted`, each warpgroup's and each region's within it): its
    special functions' forms (`forms_of`), what lands on its barriers (`_Arrivals`), its values' register
    layouts (`layouts`) and its integers' residues (`congruent`), the share of a walk's steps whose
    consumer's share issues its products (`Stated.issued`'s, `_Counting.cond`), each expanded equation's
    expansion as first traced (`_Counting.expanded`), the buffers its accesses take (`Emitted.touched`),
    and the cluster its program is (each axis's CTAs, `emitted`'s: a multicast load's sharers,
    `_multicast`)."""

    forms: Mapping | None
    arrivals: _Arrivals
    laid: Mapping
    issued: float = 1.0
    cluster: Mapping[str, int] = MappingProxyType({})
    congruent: Mapping = MappingProxyType({})
    """Its integer scalars' residues (`congruences`): a store's origin within a sector (`_view`)."""
    indexed: frozenset = frozenset()
    """Its arrays its threads' places and constants alone decide (`provenance.indexed`): no registers'
    array (`_words`)."""
    control: multiprocessor.Control | None = None
    """Its control primitives' instructions a warp as its kernel's architecture lowers them
    (`Architecture.control`, `_Counting.controlled`); None where unmeasured, or for no Mosaic GPU kernel."""
    expansions: dict[int, tuple] = dataclasses.field(default_factory=dict)
    touched: set[int] = dataclasses.field(default_factory=set)


_ISSUED = object()
"""Whether a consumer's share issues its products, as a count holds the predicate (`derivatives.Issued`'s
mark, `mosaic.Issuer.issued_unless`) and the branch index a conditional on it converts it to: the
conditional's arms each taken at their share of the walk's steps (`_Counting.cond`)."""


_OPERATIONS = frozenset({
    lax.abs_p, lax.add_p, lax.and_p, lax.ceil_p, lax.clamp_p, lax.div_p, lax.eq_p, lax.floor_p, lax.ge_p,
    lax.gt_p, lax.le_p, lax.lt_p, lax.max_p, lax.min_p, lax.mul_p, lax.ne_p, lax.neg_p, lax.not_p, lax.or_p,
    lax.rem_p, lax.select_n_p, lax.shift_left_p, lax.shift_right_logical_p, lax.shift_right_arithmetic_p,
    lax.sign_p, lax.sub_p, lax.xor_p, lax.integer_pow_p, lax.square_p, lax.round_p,
    lax.one_minus_square_p, ad_util.add_jaxvals_p, lax.clz_p, lax.is_finite_p, lax.erf_p, lax.expm1_p,
    lax.nextafter_p, division.correctly_rounded_divide_p})
"""Elementwise operations of the CUDA cores, one an output element (a cotangent's sum, `add_any`, among
them; a leading-zero count, `clz`, an integer instruction the finish's exponent reads a subnormal's by,
`dew.nn.float_bits.binade_of`). A finiteness test is a magnitude's comparison (XLA's elemental emitter: fabs
and an fcmp), an erf XLA's own rational polynomial (xla/codegen/intrinsic/erf.cc: FMAs and a divide), and an
expm1 CUDA's expm1f, whose fp32 SASS issues FMAs alone, no MUFU (sm80, probe FS-LIBM2: ten FFMAs and three
FADDs, where an expf issues a MUFU.EX2); a float's neighbour (`nextafter`) an integer step of its bits; a
correctly rounded fp32 division (`precision.correctly_rounded_divide`) PTX's `div.rn.f32`, a division's."""

_REDUCTIONS = frozenset({lax.reduce_max_p, lax.reduce_min_p, lax.reduce_sum_p, lax.reduce_prod_p,
                         lax.reduce_and_p, lax.reduce_or_p, lax.reduce_xor_p})
"""Reductions of one operation an input element: an extreme, a sum or a product, and the bitwise and, or and
xor (a mask's all, any and parity), so a producer's row value of any of them is priced (a fused region's
prologue sides, `fused_gemm._split`). An extreme's index (argmax, argmin) carries its index beside each
step's value, a compare and two selects as lowered: no rule here, its count its lowering's when a kernel
reaches one."""

APPROXIMATED = frozenset({lax.exp_p, lax.exp2_p, lax.log_p, lax.log2_p, lax.log1p_p, lax.tanh_p,
                          lax.logistic_p, lax.sin_p, lax.cos_p, lax.sqrt_p, lax.rsqrt_p, lax.pow_p})
"""The operations Mosaic GPU computes in the hardware's approximate forms under `approx_math`
(`mosaic.compiler_params`; its lowering's exp, exp2, log, log2, tanh, sin, cos, sqrt and rsqrt; jax's
logistic, log1p and pow lower through them)."""

SPECIAL_FUNCTIONS = APPROXIMATED
"""The special-function units' operations, one an output element, the one rule Dew counts them by: those
Mosaic GPU lowers to the hardware's approximate forms, or through them (`APPROXIMATED`), square roots among
them. An fp32 sqrt and rsqrt issue one MUFU each an element on sm80, sm90 and sm100 alike, beside two FMULs
and an FSETP scaling a subnormal: Mosaic GPU's `sqrt.approx.f32` a MUFU.SQRT and `rsqrt.approx.f32` a
MUFU.RSQ, and XLA's `sqrt.rn.f32` a MUFU.RSQ refined on the FMA pipe (ptxas 13.0's SASS, probes FS-SQRT2 and
FS-SQRT4, 2026-11-16), as an exp's MUFU.EX2 is one beside its scaling FMUL."""

_ELEMENTWISE = _OPERATIONS | SPECIAL_FUNCTIONS | {lax.convert_element_type_p, lax.select_n_p,
                                                   lax.integer_pow_p}
"""The operations whose output an array's one layout its operands' holds (`provenance.layouts`)."""

MOSAIC_DIVISION = Work(exponentials=1, operations=7)
"""An fp32 division in a Mosaic GPU kernel, an element: `div.full.f32`, with or without `approx_math`, its
MUFU.RCP beside five FMULs and two FSETPs (sm90's SASS, FS-DIV-SASS1 and FS-DIV-SASS5)."""

POLYNOMIAL_FORMS: Mapping = {
    lax.erf_p: Work(exponentials=1, operations=21, integer_operations=2),
    lax.atan2_p: MOSAIC_DIVISION + Work(exponentials=1, operations=30, integer_operations=3)}
"""The polynomials a Mosaic GPU kernel issues an element for an fp32 erf and atan2 (fp32 alone: an fp64 one
lowers to libdevice's `__nv_erf`, `__nv_atan2`) whatever `approx_math`
(math.erf's and math.atan2's lowering, from the PTX of a warpgroup kernel of one fp32 tile on sm90,
FS-ERF-FORMS1): an erf one ex2.approx beside 21 fp32 instructions (seven FMAs, nine selects, a multiply, a
subtraction, an absolute value, a negation and a compare) and two integer ones; an atan2 of two operands a
reciprocal's MUFU and an fp32 division (`MOSAIC_DIVISION`) beside 30 fp32 instructions and three integer
ones. Both forms tables of a kernel hold them (row 12426)."""

APPROXIMATE_FORMS: Mapping = {
    lax.exp_p: Work(exponentials=1, operations=1), lax.exp2_p: Work(exponentials=1),
    lax.log_p: Work(exponentials=1, operations=1), lax.log2_p: Work(exponentials=1),
    lax.tanh_p: Work(exponentials=1), lax.sin_p: Work(exponentials=1), lax.cos_p: Work(exponentials=1),
    lax.sqrt_p: Work(exponentials=1, operations=3), lax.rsqrt_p: Work(exponentials=1, operations=3),
    lax.logistic_p: Work(exponentials=2, operations=3), lax.div_p: MOSAIC_DIVISION, **POLYNOMIAL_FORMS}
"""Each special function's issue an element in a Mosaic GPU kernel compiled with `approx_math` (attention's):
the hardware's approximate form, one MUFU (an exp's and a log's beside the multiply scaling it to base 2; a
logistic's two, its exp and its reciprocal, beside a negation, a multiply and an add), counted from the PTX
of a warpgroup kernel of one fp32 tile on sm90 and sm100 alike (FS-APPROX-FORMS3, row 10824); a square root's
and its reciprocal's MUFU beside two FMULs and an FSETP scaling a subnormal, in their SASS (FS-SQRT2,
FS-SQRT4); an fp32 division its one form (`MOSAIC_DIVISION`). log1p and pow have none: Mosaic GPU lowers
neither."""

ACCURATE_FORMS: Mapping = {
    lax.exp_p: Work(exponentials=1, operations=7, conversions=1, integer_operations=1),
    lax.exp2_p: Work(exponentials=1),
    lax.log_p: Work(operations=21, conversions=1, integer_operations=4),
    lax.log2_p: Work(operations=23, conversions=1, integer_operations=4),
    lax.tanh_p: Work(exponentials=2, operations=13, integer_operations=3),
    lax.logistic_p: Work(exponentials=2, operations=9, conversions=1, integer_operations=1),
    lax.sqrt_p: Work(exponentials=1, operations=3), lax.rsqrt_p: Work(exponentials=1, operations=3),
    lax.div_p: MOSAIC_DIVISION, **POLYNOMIAL_FORMS}
"""Each special function's issue an element in a Mosaic GPU kernel compiled without `approx_math` (every
GEMM launch's), from the same PTX (FS-APPROX-FORMS3, sm90 and sm100): an exp the MUFU beside seven fp32
instructions (its range reduction's four FMAs, an add, a negation and a multiply), a saturating convert and a
shift; a logistic the exp's beside an add, a negation and its reciprocal's MUFU; a tanh two MUFU (an exp and
a reciprocal) beside thirteen fp32 instructions and three integer ones; a log and a log2 no MUFU at all, a
polynomial of 21 and 23 fp32 instructions (its FMAs, selects and compares) beside four integer ones and a
convert; exp2, sqrt and rsqrt their approximate forms. A sin's and a cos's accurate form branches to a slow
reduction for large arguments, which a static count misstates: unpriced, with log1p and pow, which Mosaic
GPU lowers in neither form. An fp32 division its one form (`MOSAIC_DIVISION`)."""

_F32, _BF16, _F16, _E4M3, _S32 = (np.dtype(jnp.float32), np.dtype(jnp.bfloat16), np.dtype(jnp.float16),
                                   np.dtype(jnp.float8_e4m3fn), np.dtype(jnp.int32))
CONVERSION_FORMS: Mapping = {
    (_F32, _BF16): Work(conversions=0.5), (_F32, _F16): Work(conversions=0.5),
    (_F32, _E4M3): Work(conversions=0.5),
    (_BF16, _F32): Work(integer_operations=1), (_F16, _F32): Work(operations=1),
    (_E4M3, _F32): Work(conversions=0.5, operations=1), (_F32, _S32): Work(conversions=1, operations=2),
    (_S32, _F32): Work(conversions=1), (_BF16, _F16): Work(integer_operations=1, conversions=0.5)}
"""An element type conversion's issue an element in a Mosaic GPU kernel, by its source's and its target's
exact dtypes, from sm90's SASS of a kernel of one
(FS-CONV-SASS1): a narrowing to a 16- or 8-bit float one F2FP a packed pair (`cvt.rn.bf16x2.f32`,
`cvt.rn.f16x2.f32`, `cvt.rn.satfinite.e4m3x2.f32`); a bf16 widened by its bits, a PRMT and an IMAD.U32 a
pair; an fp16 by an HADD2.F32 an element; an e4m3 unpacked to fp16 pairs (F2FP.UNPACK_B) and widened alike;
an fp32 to an int32 an F2I beside its saturating clamp's two FMNMX; an int32 to an fp32 an I2FP; a bf16 to
an fp16 through fp32. One to its own dtype nothing, anywhere (FS-CONV-SASS2); any other pair a
conversion an element, unmeasured."""

_KERNEL_FORMS: Mapping = {"approximate": APPROXIMATE_FORMS, "accurate": ACCURATE_FORMS}
"""A Mosaic GPU kernel's two forms tables by name, which a kernel's forms are by equality (a copy of one
alike), so a price cached by name (`_software_division`) reads the same table."""

IEEE_DIVISION = Work(exponentials=1, operations=6)
"""An fp32 division as PTX's `div.rn.f32` lowers on sm90, an element: on its common path a MUFU.RCP beside
five FFMAs and an FCHK, its slow path, a subnormal's or an extreme's, a call a count takes as not run (the
SASS of a hand-written kernel of one, FS-DIV-SASS5). XLA's own fp32 division is it (M-FS-77: plain LLVM
`fdiv`, PTX `div.rn.f32`)."""

XLA_FORMS: Mapping = {
    lax.exp_p: Work(exponentials=1, operations=6, integer_operations=1),
    lax.exp2_p: Work(exponentials=1, operations=7, integer_operations=1),
    lax.log_p: Work(operations=19, conversions=1, integer_operations=4),
    lax.log2_p: Work(operations=20, conversions=1, integer_operations=4),
    lax.log1p_p: Work(operations=19, conversions=1, integer_operations=6),
    lax.sqrt_p: Work(exponentials=1, operations=3), lax.rsqrt_p: Work(exponentials=1, operations=3)}
"""Each fp32 special function's issue an element in XLA's own fusions (a program's, `forms` None), from their
SASS for an H100 and an A100 alike (ptxas 13.0 of the PTX a compile-only client dumps, M-FS-78): an exp and
an exp2 libdevice's MUFU.EX2 beside its range reduction's six or seven fp32 instructions and a shift; a log,
a log2 and a log1p no MUFU at all, a polynomial of 19 or 20 fp32 instructions (its FFMAs, multiplies, selects
and compares) beside an I2F and four or six integer ones; a sqrt and an rsqrt a MUFU.RSQ beside two FMULs
and an FSETP. A tanh, a logistic, a sin, a cos and a pow branch to slow paths or call a division's, which a
static count misstates: one exponential an element, as before any was measured."""

TRITON_FORMS: Mapping = {**{function: Work(exponentials=1) for function in APPROXIMATED},
                         division.correctly_rounded_divide_p: IEEE_DIVISION}
"""A Pallas Triton kernel's forms (`forms_of`): each special function one exponential an element, as a
kernel of no measured forms; a correctly rounded fp32 division its native `div.rn.f32`
(`division.triton_lowerings`, `IEEE_DIVISION`; row 12886)."""
_FORMS_BY_KIND: Mapping = {**_KERNEL_FORMS, "triton": TRITON_FORMS}
"""Each kernel forms table by its kind (`forms_of`'s), the name a count's key reads it by (`_count_key`)."""


_FREE = frozenset({
    lax.axis_index_p, gpu.barrier_arrive_p, gpu.barrier_wait_p, lax.bitcast_convert_type_p,
    lax.broadcast_in_dim_p, gpu.commit_smem_p, gpu.commit_tmem_p, gpu.fresh_axis_index_p,
    gpu.griddepcontrol_launch_dependents_p, gpu.griddepcontrol_wait_p, lax.iota_p, gpu_core.layout_cast_p,
    lax.optimization_barrier_p, gpu.set_max_registers_p, lax.slice_p, lax.squeeze_p, lax.reshape_p,
    lax.transpose_p, gpu.tcgen05_commit_arrive_p, gpu.wgmma_wait_p, gpu.wait_smem_to_gmem_p,
    gpu.wait_load_tmem_p, gpu.wgmma_accumulator_deref_p, gpu.wgmma_accumulator_store_p, gpu.load_p,
    gpu.store_p, state.swap_p, gpu.async_load_tmem_p, gpu.async_store_tmem_p, state.get_p,
    pallas.program_id_p, tpu.dma_wait_p, gpu.wait_gmem_to_smem_p, pjit.reshard_p, lax.gather_p,
    lax.dynamic_slice_p, lax.dynamic_update_slice_p, lax.concatenate_p, lax.pad_p, lax.rev_p, lax.split_p,
    lax.stack_p, lax.tile_p, lax.unstack_p, gpu.commit_group_p, ad_util.stop_gradient_p, jax_core.pvary_p,
    jax_core.reduced_vary_cast_p, pallas.get_global_p, gpu.async_prefetch_p})
"""What moves no data between memories and computes nothing a unit's rate prices: synchronization, layouts,
a value's type cast along manual mesh axes (to vary, or from reduced: no value changes), a global
allocation's ref (`pl.get_global`: its semaphores' and flags' uses count where they move data), a prefetch
into the L2 (the copies after it read the bytes it warms and count them, the device traffic it moves early
the launch's statement's, `Stated`),
indices, a value's elements rearranged among a role's registers (a gather's, a slice's, a concatenation's;
every layout move the Pallas fuser tiles: a dynamic slice and its update, whose index arithmetic is scalar,
which nothing counts, a split, a stack, a tile and an unstack, so a fused prologue's stage holds no
operation the counter cannot price, `fused_gemm._split`), its reads and writes between its registers and
its scoped refs, which its products' operands and its copies count, and a stopped gradient, its operand."""

_PRODUCTS = frozenset({gpu.wgmma_ref_p, gpu.tcgen05_mma_p})
"""Tensor-core products whose operands' shapes their transforms state (`_product`)."""

_COPIES = frozenset({gpu.copy_gmem_to_smem_p, gpu.copy_smem_to_gmem_p})
"""Copies between device and shared memory (`_copied`)."""

_ALIASES = frozenset({pjit.reshard_p, jax_core.pvary_p, jax_core.reduced_vary_cast_p,
                      lax.optimization_barrier_p})
"""What hands back its operands' own registers, each output its operand's (a type cast along manual mesh axes,
a reshard of a manual value, a barrier that orders and keeps its values): a live set holds one array for
both (`_Counting.run`; row 14187: a forward's scores and their reshard read as two 64-register arrays)."""

_CONTROLS = frozenset({gpu.barrier_wait_p, gpu.barrier_arrive_p, gpu.barrier_arrive_and_wait_p,
                       gpu.wgmma_wait_p, gpu.wgmma_accumulator_deref_p, gpu.wgmma_accumulator_store_p,
                       gpu.commit_smem_p})
"""Synchronization that moves and computes nothing whose lowering issues instructions its architecture states
(`Control`, `_Counting.controlled`): its waits, arrivals, product waits and accumulator reads and stores, and
fences of shared memory."""

_TO_TENSOR_MEMORY = frozenset({gpu.async_copy_smem_to_tmem_p, gpu.async_copy_scales_to_tmem_p})
"""Copies from shared into tensor memory, a block-scaled product's scales among them
(`_smem_to_tmem_bytes`)."""

def _surely(value) -> bool:
    """Whether a predicate the count holds as `value` is known true here (`programs.integral_scalar`)."""
    return programs.integral_scalar(value) and bool(value)


def _known(bound) -> int | None:
    """A range's bound as the count holds it, where it holds it concretely (`programs.integral_scalar`): its
    integer; None for any other (a `_Same`, a trip's place, an unknown)."""
    return int(bound) if programs.integral_scalar(bound) else None


def _runs(start, stop) -> bool:
    """Whether a range from `start` to `stop`, as the count holds them, takes a trip: both known, apart."""
    lo, hi = _known(start), _known(stop)
    return lo is not None and hi is not None and hi > lo


def _unread(work: Work) -> Work:
    """`work` with no copies' reads counted (`Work.device_reads`): a trip's that no bound every trip makes
    holds (`_Counting.loop`)."""
    return dataclasses.replace(work, device_reads=())


def _folded(equation, operands: list) -> list:
    """`equation` over its concrete integer and boolean scalar operands, each admitted at its atom's dtype
    (`programs.admitted`), as its primitive computes it on the GPU (`programs.scalar_folded`): a width's wrap,
    a quotient's truncation and a remainder's sign the program's own; unknown where it computes none, a
    quotient or remainder by zero or of the least integer by -1 among them, which the GPU leaves undefined
    (LLVM's `sdiv` and `srem`, which Mosaic GPU's integer division lowers to), and where Mosaic GPU types it
    otherwise than XLA (`_typed_alike`)."""
    if not _typed_alike(equation):
        return [None]
    if equation.primitive in (lax.div_p, lax.rem_p) and _undefined(*operands):
        return [None]
    if equation.primitive in _SHIFTS and not 0 <= int(operands[1]) < jnp.iinfo(operands[0].dtype).bits:
        # Poison where Mosaic GPU computes it (MLIR's `shli`, `shrsi`, `shrui`), XLA's saturating fold apart.
        return [None]
    (out,) = equation.outvars
    return [programs.scalar_folded(equation.primitive, operands, equation.params, out.aval.dtype)]


_SHIFTS = frozenset({lax.shift_left_p, lax.shift_right_logical_p, lax.shift_right_arithmetic_p})
"""The shifts, which Mosaic GPU lowers to MLIR's own (`shli`, `shrsi`, `shrui`): poison by an amount past the
operand's width (base review bb25f261d F1)."""


def _typed_alike(equation) -> bool:
    """Whether `equation`'s operands hold one type and it states no output dtype apart from it: where Mosaic
    GPU's lowerings compute it as XLA does. Mosaic GPU types any other by rules of its own (Lane at its first
    operand's type whatever dtype it states, a weak literal materialized at its partner's), which the fold
    declines rather than restates (base reviews 117cc9088 F2 and 7e470364e F1-F3)."""
    types = {np.dtype(atom.aval.dtype) for atom in equation.invars}
    stated = equation.params.get("out_dtype")
    return len(types) <= 1 and (stated is None or {np.dtype(stated)} == types)


def _undefined(dividend: np.generic | np.ndarray, divisor: np.generic | np.ndarray) -> bool:
    """Whether an integer quotient or remainder is undefined where a Mosaic GPU kernel computes it, its
    division lowered to MLIR's `divsi` and `remsi` (LLVM's `sdiv` and `srem`) or `divui` and `remui`: by
    zero, or a signed least integer by -1. The host's XLA guards both and defines them
    (`programs.scalar_folded` folds them its way), so a kernel's fold refuses them here."""
    if divisor == 0:
        return True
    return divisor == -1 and dividend == jnp.iinfo(dividend.dtype).min


_TRANSFORMS = ("acc_transforms_tree", "a_transforms_tree", "b_transforms_tree", "barrier_transforms_tree",
               "a_scale_transforms_tree", "b_scale_transforms_tree", "a_sparse_metadata_transforms_tree")
"""A product's operands' transforms, in the order its trailing operands hold their leaves."""

_EIGHT_BIT = frozenset({jnp.dtype(jnp.float8_e4m3fn), jnp.dtype(jnp.float8_e5m2)})


def _elements(aval) -> int:
    return math.prod(getattr(aval, "shape", ()))


def _bytes(aval) -> int:
    return _elements(aval) * jnp.dtype(aval.dtype).itemsize


def _words(variable, laid: Mapping, threads: int, indexed: frozenset = frozenset()) -> int:
    """The 32-bit registers a thread of `threads` holds `variable` in: a warpgroup accumulator's fp32 share;
    an array its threads' places and constants alone decide (`indexed`) one, each register's value a
    constant beside its lane's term; a predicate array a bit an element; an array's vector registers at its
    layout (`laid`), each its vector's words, else its elements spread over the threads; a scalar's its
    words; a ref in memory, a barrier or a token none."""
    aval = variable.aval
    if variable in indexed:
        return 1
    if isinstance(aval, gpu_core.WGMMAAbstractAccumulatorRef):
        return math.ceil(math.prod(aval.shape) * jnp.dtype(aval.dtype).itemsize / (4 * threads))
    if not isinstance(aval, jax_core.ShapedArray) or jnp.issubdtype(aval.dtype, jax.dtypes.extended):
        return 0
    itemsize = jnp.dtype(aval.dtype).itemsize
    if not aval.shape:
        return max(1, itemsize // 4)
    if aval.dtype == jnp.bool_:
        return math.ceil(math.prod(aval.shape) / (32 * threads))
    layout = laid.get(variable)
    # A layout its shape does not take (a 16-row decode tile read as WGMMA's 64-row one) is not the one its
    # lowering infers: its elements spread over the threads, below.
    shape = tuple(aval.shape)
    if isinstance(layout, fragments.TiledLayout | fragments.WGStridedFragLayout) and _lays(layout, shape):
        vectors = math.prod(layout.registers_shape(shape))
        length = layout.vector_length if isinstance(layout, fragments.TiledLayout) else layout.vec_size
        return vectors * math.ceil(length * itemsize / 4)
    if isinstance(layout, fragments.WGSplatFragLayout):
        return max(1, itemsize // 4)
    return math.ceil(math.prod(aval.shape) * itemsize / (4 * threads))


def _lays(layout: fragments.TiledLayout | fragments.WGStridedFragLayout, shape: tuple[int, ...]) -> bool:
    """Whether `layout` lays out an array of `shape` in registers: a tiled layout whose first tile divides its
    trailing dimensions (`Tiling.tile_shape`'s rule), a strided one of that shape."""
    if isinstance(layout, fragments.WGStridedFragLayout):
        return tuple(layout.shape) == shape
    first = layout.tiling.tiles[0]
    return len(shape) >= len(first) and all(dim % tile == 0 for dim, tile in zip(shape[-len(first):], first,
                                                                                  strict=True))


def _in_place(equation, dying: set, words: Callable, laid: Mapping) -> int:
    """The registers `equation`'s outputs take of operands it reads for the last time (`dying`), which its
    lowering writes in place: an element-wise operation's output an operand's of its shape, a register at a
    time as Mosaic GPU's fragmented arrays compute it (each register read before its own is written, so a
    chain of them holds one array, row 14187: a forward's scaled logits and their centred copy, 128
    registers a thread each at 64 x 256, read as both held); an mma.sync product's its accumulator's (row
    14187: an sm80 d128 forward's scores product read beside its accumulator); a layout cast's where its
    operand already holds the layout (`laid`: `to_layout` returns its fragments; a relayout, a
    transposition's shuffles, holds both while it moves them); a warpgroup accumulator's read its ref's own
    registers (`wgmma_accumulator_deref`: the fragments its products wrote, handed back)."""
    primitive = equation.primitive
    last = [atom for atom in equation.invars if isinstance(atom, jax_core.Var) and atom in dying]
    if primitive is gpu.wgmma_accumulator_deref_p:
        return sum(map(words, last))
    if primitive is gpu.mma_p:
        # An mma.sync product's sum written over its accumulator (`D = A B + C`, its first operand), where
        # it reads that accumulator last.
        accumulator = equation.invars[0]
        return words(accumulator) if accumulator in last else 0
    if primitive is gpu_core.layout_cast_p:
        # A cast to the layout its operand already holds is the operand (`to_layout` returns its fragments);
        # a relayout (a transposition's shuffles) holds both while it moves them.
        (operand,), (output,) = equation.invars, equation.outvars
        layout = laid.get(output)
        same = layout is not None and isinstance(operand, jax_core.Var) and laid.get(operand) == layout
        return words(operand) if same and operand in last else 0
    if primitive not in _ELEMENTWISE or len(equation.outvars) != 1:
        return 0
    shape = getattr(equation.outvars[0].aval, "shape", ())
    if not shape:
        return 0
    reused = max((words(atom) for atom in last if getattr(atom.aval, "shape", ()) == shape), default=0)
    return min(reused, words(equation.outvars[0]))


class _View(NamedTuple):
    """A view of a device buffer as a store into it lays out its elements: its `shape` and element
    `strides`, and the byte offsets within an L2 sector its origin may take (`origins`)."""

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    origins: frozenset[int]


def _view(ref: state_types.AbstractRef, transforms, residue: Callable) -> _View | None:
    """The view `transforms` (their leaves atoms) take of a device buffer `ref` (its own shape row-major, a
    kernel's operand): each index a slice keeps its axis (its size, its stride the buffer's times its step)
    and a scalar drops it; its origin each index's start times its stride, whose residues each start's
    (`residue`: an atom's `(offset, step)`, `congruences`) give its byte offsets within a sector. None for
    any other transform (a gather's array index, a reshape, a bitcast), whose lanes' places no rule here
    reads."""
    inner = ref.inner_aval
    assert isinstance(inner, jax_core.ShapedArray), inner
    shape = tuple(inner.shape)
    strides = tuple(math.prod(shape[axis + 1:]) for axis in range(len(shape)))
    offset, step = 0, 0
    for transform in transforms or ():
        if not isinstance(transform, indexing.NDIndexer) or transform.int_indexer_shape:
            return None
        kept = []
        for index, stride in zip(transform.indices, strides, strict=True):
            start = index.start if isinstance(index, pl.Slice) else index
            held = (int(start), 0) if isinstance(start, int | np.integer) else residue(start)
            if held is None:
                held = (0, 1)
            offset, step = offset + held[0] * stride, math.gcd(step, held[1] * stride)
            if isinstance(index, pl.Slice):
                kept.append((index.size, stride * index.stride))
        shape, strides = tuple(size for size, _ in kept), tuple(each for _, each in kept)
    itemsize = jnp.dtype(inner.dtype).itemsize
    sector = inline_work.SECTOR
    unit = math.gcd(step * itemsize, sector) or sector
    origins = frozenset((offset * itemsize + unit * k) % sector for k in range(sector // unit))
    return _View(shape, strides, origins)


def _tensor(dtype, flops: float) -> Work:
    """A product's `flops` in the tensor cores' mode its operands' `dtype` takes."""
    dtype = jnp.dtype(dtype)
    if dtype in _EIGHT_BIT:
        return Work(fp8_flops=flops)
    if dtype == jnp.float32:
        return Work(tf32_flops=flops)
    return Work(flops=flops)


def _unreffed(aval) -> jax_core.ShapedArray:
    """A ref's value's aval (`AbstractRef.inner_aval`), a value's its own: an array's, shaped."""
    found = aval.inner_aval if isinstance(aval, state_types.AbstractRef) else aval
    if not isinstance(found, jax_core.ShapedArray):
        raise Unpriced(f"a product or copy of no array: {found}")
    return found


def _transformed(aval, tree, leaves: Sequence) -> jax_core.ShapedArray:
    """A ref's aval through its transforms (`tree` of `leaves`), applied in order by JAX's own walk of a
    transform sequence (`state_types.transform_type`, Mosaic GPU's)."""
    shaped = _unreffed(aval)
    if tree is None:
        return shaped
    return _unreffed(state_types.transform_type(jax.tree.unflatten(tree, leaves), shaped))


def _logical(aval, tree, leaves: Sequence) -> tuple[int, ...]:
    """A ref's shape as a product reads it: its aval through its transforms (`_transformed`)."""
    return tuple(_transformed(aval, tree, leaves).shape)


def _product(equation) -> Work:
    """A tensor-core product's work, `2 m n k` in its operands' mode (`_shape`), and a warpgroup product's
    instructions (`wgmma`: 64 rows, at most 256 columns and 32 bytes of its depth each, PTX ISA's
    `wgmma.mma_async` shapes), each of its warpgroup's warps issuing each (`Work.control`: M-NA-41's executed
    SASS, 16 HGMMAs a warp a step of a 64 by 128 tile at width 128, as counted); a `tcgen05.mma`'s, one
    thread's, unmeasured."""
    m, n, k = _shape(equation)
    dtype = equation.invars[1].aval.dtype
    work = _tensor(dtype, 2 * m * n * k)
    if equation.primitive is not gpu.wgmma_ref_p:
        return work
    instructions = -(-m // 64) * -(-n // 256) * -(-k * jnp.dtype(dtype).itemsize // 32)
    return dataclasses.replace(work, control=instructions * resources.THREADS)


def _columns(equation) -> float:
    """A product's columns as a waited one's latency counts them (`cost.Chain.columns`): its `n` columns, each
    a step of 128 bytes of its depth (a 16-bit operand 64 deep)."""
    _, n, k = _shape(equation)
    return n * k * jnp.dtype(equation.invars[1].aval.dtype).itemsize / 128


def _shape(equation) -> tuple[int, int, int]:
    """A tensor-core product's `m, n, k`: its accumulator `[m, n]` and its left operand `[m, k]` as their
    transforms read them (the trailing `*_transforms_tree` leaves of its operands, `_transforms`)."""
    trees, split = _transforms(equation)
    avals = [variable.aval for variable in equation.invars]

    def leaves(name: str) -> list:
        return [atom.aval for atom in split.get(name, ())]

    m, n = _logical(avals[0], trees.get("acc_transforms_tree"), leaves("acc_transforms_tree"))[-2:]
    k = _logical(avals[1], trees.get("a_transforms_tree"), leaves("a_transforms_tree"))[-1]
    return m, n, k


def _transforms(equation) -> tuple[dict, dict]:
    """A tensor-core product's operands' transforms: each `*_transforms_tree` by its name, and its leaves (the
    equation's trailing operands, in `_TRANSFORMS`' order) by the same name."""
    names = sorted(name for name in equation.params if name.endswith("_transforms_tree"))
    trees = {name: equation.params[name] for name in names}
    held = sum(tree.num_leaves for tree in trees.values() if tree is not None)
    leaves = equation.invars[len(equation.invars) - held:]
    split, at = {}, 0
    order = [name for name in _TRANSFORMS if name in trees]
    if set(order) != set(names):
        raise Unpriced(f"{equation.primitive} names transforms {names} no rule reads")
    for name in order:
        count = 0 if trees[name] is None else trees[name].num_leaves
        split[name], at = leaves[at:at + count], at + count
    return trees, split


def _called(equation, control: multiprocessor.Control, picked: Callable[[Sequence], bool]) -> float:
    """A warpgroup product's call's instructions a warp past its own (`Control.product`) and its tensor
    instructions (`_product`): each operand it reads from shared memory (a ref; a register operand none) its
    step to each of the call's further instructions (`Control.advance`) and, where a ring's slot a walk's
    counter picks holds it (`picked` of its transforms' leaves), its descriptor formed (`Control.descriptor`;
    one a walk holds whole is formed once, outside its loop); a call 256 columns wide its assembler's no-ops
    (`Control.wide`)."""
    _, n, k = _shape(equation)
    _, split = _transforms(equation)
    dtype = equation.invars[1].aval.dtype
    instructions = -(-n // 256) * -(-k * jnp.dtype(dtype).itemsize // 32)
    issued = control.wide * -(-n // 256) if n >= 256 else 0.0
    operands = ((equation.invars[1], "a_transforms_tree"), (equation.invars[2], "b_transforms_tree"))
    for operand, name in operands:
        if isinstance(operand.aval, state_types.AbstractRef):
            issued += (instructions - 1) * control.advance
            issued += control.descriptor if picked(split.get(name, ())) else 0.0
    return issued


def _ring_depth(barrier: jax_core.Var) -> int:
    """The stages of the ring a copy lands in: the barriers of the array it arrives on (`barrier`, one a slot
    of a ring's), whose S - 1 slots ahead hide what of its copy a step outlasts; one where it arrives on a
    barrier of its own, a copy waited whole (`Chain.whole_copies`). Priced with none, every waited copy a ring
    hid read as waited whole (row 4123)."""
    return max(1, math.prod(getattr(barrier.aval, "shape", ()) or (1,)))


def _slot(leaves: Sequence) -> tuple:
    """The slot of a barrier array a copy lands on or a wait reads, as its transforms' leaves name it (each
    primitive's own, its predicate or phase none of them): each a literal's value (a captured 0-d array's as
    the number it holds) or the variable it reads, so a copy and a wait on one slot name it alike, a step's
    own slot (`i % S`) and the one it prefetches (`(i + 1) % S`) apart, each computed once."""
    return tuple(_literal(leaf.val) if isinstance(leaf, jax_core.Literal) else leaf for leaf in leaves)


def _literal(value) -> Hashable:
    """A literal index as a slot names it: the number a 0-d one holds (a captured NumPy scalar array, which
    hashes as none), an array's numbers in order."""
    held = np.asarray(value)
    return held.item() if held.ndim == 0 else tuple(held.ravel().tolist())


def _copied(equation) -> int:
    """A copy's bytes between memories: its shared-memory side's, as its transforms slice it (a ring's slot,
    a tile's rows), the operands after its source and destination its barrier (`has_barrier`), then its
    source's and its destination's transforms' leaves."""
    params, avals = equation.params, [variable.aval for variable in equation.invars]
    at = 2 + bool(params.get("has_barrier"))
    sources = params["src_transforms_treedef"].num_leaves
    leaves = {"src": avals[at:at + sources],
              "dst": avals[at + sources:at + sources + params["dst_transforms_treedef"].num_leaves]}
    side = "dst" if equation.primitive is gpu.copy_gmem_to_smem_p else "src"
    shaped = _transformed(avals[0 if side == "src" else 1], params[f"{side}_transforms_treedef"],
                          leaves[side])
    return resources.stored_bytes(shaped.shape, shaped.dtype)


def _multicast(equation, cluster: Mapping[str, int]) -> int:
    """The CTAs a copy into shared memory is multicast among: a collective load not partitioned (a ring's
    `multicast`, or one its leader tracks replicated), each CTA along its `collective_axes` loading its share
    of the block into every one's shared memory, as Mosaic GPU's launch context splits it
    (`LaunchContext._prepare_tma`), along the axes a count's `cluster` holds; 1 for any other copy (a
    partitioned one's destination each CTA's own part; the review of K01-88: a replicated one is
    multicast)."""
    params = equation.params
    if (equation.primitive is not gpu.copy_gmem_to_smem_p
            or isinstance(params.get("leader_tracked"), CopyPartition.PARTITIONED)):
        return 1
    axes = params.get("collective_axes") or ()
    return math.prod(cluster.get(axis, 1) for axis in ((axes,) if isinstance(axes, str) else axes))


def _smem_to_tmem_bytes(equation) -> int:
    """A copy into tensor memory's shared-memory read bytes (`_TO_TENSOR_MEMORY`): its SMEM source's, as its
    transforms slice it (`smem_tree` leaves after `(smem_ref, tmem_ref)`, rows 9106, 9476)."""
    params, avals = equation.params, [variable.aval for variable in equation.invars]
    smem_tree = params["smem_tree"]
    shaped = _transformed(avals[0], smem_tree, avals[2:2 + smem_tree.num_leaves])
    return resources.stored_bytes(shaped.shape, shaped.dtype)


@dataclasses.dataclass
class _Loop:
    """A loop being counted (`_Counting.loop`): its body's work a trip, and the walk steps a trip runs (its
    marks, `derivatives.WalkStep`, along the branches its warpgroup takes)."""

    work: Work = dataclasses.field(default_factory=Work)
    marks: float = 0
    tiles: float = 0
    streams: float = 0


@dataclasses.dataclass(frozen=True)
class _Same:
    """A value the count holds by the atom that gives it where its value is unknown (a loop's range's bound
    read inside its body), so a guard comparing a step's place with it is read (`_Place`)."""

    atom: object


type _Bound = int | np.integer | _Same
"""A range's bound as the count holds it: its concrete value, else the atom that gives it (`_Same`)."""


@dataclasses.dataclass(frozen=True)
class _Place:
    """A data-decided loop's trip counter (a `fori_loop`'s) as one of its trips holds it, `plus` past it: its
    first trip (`at` "first"), its last ("last"), one between ("steady") or the one trip of a range of one
    ("only": its first and its last), at its `parity`; `start` and `stop` its range's bounds as the count
    holds them. A step's guard on its place (`index == lo`,
    `index + 1 < hi`: a walk's first step opening its own slots, every step but the last reading the next's,
    `rings.Slots`) and on its parity (`index % 2`: the accumulator of two a step issues ahead into) read
    concretely at each."""

    at: str
    start: _Bound
    stop: _Bound
    parity: int
    plus: int = 0
    consulted: set[str] = dataclasses.field(default_factory=set, compare=False, repr=False)
    """What a trip's count read of it: "at" where a guard read which trip it is, "parity" where its
    remainder by two; every place of one trip (`plus` past it) records into one."""

    def compared(self, primitive, other) -> bool | int | None:
        """`self <primitive> other` where the place decides it: equal to its range's start at its first
        trip alone, one past it short of its range's stop at every trip but its last, its remainder by two
        its parity; None otherwise."""
        if primitive is lax.eq_p and self.plus == 0 and other == self.start:
            self.consulted.add("at")
            return self.at in ("first", "only")
        if primitive is lax.lt_p and self.plus == 1 and other == self.stop:
            self.consulted.add("at")
            return self.at not in ("last", "only")
        if primitive is lax.rem_p and other == 2:
            self.consulted.add("parity")
            return (self.parity + self.plus) % 2
        return None


_PLACES = ("steady", "first", "last")
"""The trips a data-decided loop's guards on its place tell apart (`_Place`) whose work a walk counts, its
steady trip first, each counted at the parities it may take and their mean taken (`_parities`)."""

_ENDS = ("first", "last", "only")
"""The trips of a data-decided loop past its steady one (`_Place`): its first, its last, and the one trip of a
range of one, each of whose accesses touch (`Emitted.touched`) and whose reads bound every trip's
(`by_buffer`'s least)."""


def _parities(at: str, start: _Bound, stop: _Bound) -> tuple[int, ...]:
    """The parities a trip `at` of a range from `start` to `stop` may take (`_Place.parity`, its index's): a
    first trip's its start's, a last trip's its stop's less one, a range of one's either, where the count
    holds that bound; either where it holds none (the review of K01-88: an odd first trip of a range from 0
    read a buffer no run reads)."""
    lo, hi = {"first": (_known(start), None), "last": (None, _known(stop)),
              "only": (_known(start), _known(stop))}[at]
    index = lo if lo is not None else None if hi is None else hi - 1
    return (index % 2,) if index is not None else (0, 1)


def _takes(at: str, start: _Bound, stop: _Bound) -> bool:
    """Whether a range from `start` to `stop` may take a trip `at` (`_ENDS`): a first and a last one where it
    may run two trips or more, its one where it may run one; any where the count holds no bound."""
    lo, hi = _known(start), _known(stop)
    if lo is None or hi is None:
        return True
    return hi - lo == 1 if at == "only" else hi - lo >= 2


def _rewalked(ending: Ending | Choice, walk: Callable[[int], int | None]) -> Ending | Choice:
    """`ending` (a conditional's arms' `Choice`, each of theirs) at the walk `walk` names for its own index
    among its count's walks (`Ending.walk`), one of every step of the walk where it names none."""
    if isinstance(ending, Choice):
        arms = tuple(tuple(_rewalked(each, walk) for each in arm) for arm in ending.arms)
        return ending._replace(arms=arms)
    return ending._replace(walk=None if ending.walk is None else walk(ending.walk))


def _walked_at(walk: int | None, at: int) -> int | None:
    """A warp's walk's index among its warpgroup's, whichever of its own (`at`) an ending names."""
    del at
    return walk


def _unwalked(at: int) -> None:
    """No walk's index: a conditional's arms whose loops align with none of the others', their ends every
    step's."""
    del at


def _past(work: Work, base: Work) -> Work:
    """`work`'s units past `base`'s, its paths none (a walk's ends' corrections, `Role.ends`)."""
    return dataclasses.replace(work + repeated(base, -1), chains=())


class _Counting:
    """A walk of a jaxpr as a warpgroup at `places` runs it (its concrete index along each axis it holds
    one on: its own along its warpgroups' axis, its CTA's along a cluster's, its warp's among its
    warpgroup's where it is one's, `warps`): its work outside its walks (`fixed`) and a step of each walk
    (`walks`), each scalar its indices' arithmetic decides held concretely; within `loops` loops where it
    starts (a conditional's branch, `cond`); what every count of its body shares `shared`'s (`_Shared`)."""

    def __init__(self, places: Mapping[Hashable, int], shared: _Shared, *, loops: int = 0,
                 lanes: int | None = None, hoisted: dict[tuple, Work] | None = None, sites: Sequence = (),
                 guaranteed: bool = True, issuing: bool | None = None, around: int = 0):
        self.places, self.shared = places, shared
        # The registers a thread holds around the equation being counted: its enclosing bodies' values live
        # at it, its operands among them, held through the bodies it runs (`run`); the most it held at once
        # (`peak`); and how many of the next body's last inputs it allocates (`allocated`, a scope's refs),
        # the only inputs a body counts as its own.
        self.around, self.peak, self.allocated = around, around, 0
        # The inputs its next run is handed to free (`run`'s `handed`): a call's operands it reads last;
        # a scope's where they are its body's constants (`scoped`).
        self.handing: tuple[tuple[int, ...], ...] = ()
        self.handed_constants: tuple[tuple[int, ...], ...] = ()
        # Whether its consumer's share issues its products, where an arm of a conditional on it holds it
        # (`cond`, `_ISSUED`): a predicate of the same share within the arm its known value (`marked`).
        self.issuing = issuing
        # Whether every path its data may take runs it: none within an arm of a conditional its data decides,
        # whose copies' reads count none (`Work.device_reads`, a bound on a launch's rereads).
        self.guaranteed = guaranteed
        # Static work inside a loop, by its site: computed once outside every loop, as the compiler hoists
        # it, whichever trip or arm of whichever trial reaches it (`hoist`, row 12767), so every count within
        # that loop shares it; a conditional's arm outside every loop hoists into its own, its arm's (the
        # review of lane/toolkit 55ba7911d). A site is its call path, the equations being counted within
        # (`sites`) and its own, so a cached body's two calls are two sites.
        self.hoisted = {} if hoisted is None else hoisted
        self.sites = list(sites)
        # The warp of its warpgroup whose 32 lanes run its body where a warp mesh's role runs it
        # (`plgpu.warp_map`), None where its warpgroup's 128 do.
        self.lanes = lanes
        # Whether its target's assembler fuses a multiply into the add that alone reads it (`fused`): a
        # CUDA multiprocessor's ptxas; a TPU's VPU runs them as two operations.
        self.fuses = generation.gpu_target().architecture.multiprocessor is not None
        self.fixed = Work()
        self.walks: list[Work] = []
        self.tiled = Work()
        # Its stream's step's work (`Role.streamed`), a producer's.
        self.streamed = Work()
        # Its walks' loops' end trips' work past steady ones' and how their trips follow from their steps
        # (`Role.endings`).
        self.endings: list[Ending | Choice] = []
        self.loops = [_Loop() for _ in range(loops)]
        # The variables the program's constants alone decide (`run`, `_static`), and the provenance of the
        # last body's outputs it ran.
        self.static: set[jax_core.Var] = set()
        self.returned: list[bool] | None = None
        # The products it issued and has not waited on (each one's columns, `_columns`), and what lands on
        # each barrier it will wait on: products committed to it, copies arriving on it (`waited`), by the
        # barrier's allocation where the count holds it (`_Barrier`).
        self.issued: list[float] = []
        self.landing: dict[_Barrier | jax_core.Var, Chain] = {}
        # The slots of each barrier its copies landed on, as their transforms name them (`_slot`): a wait on
        # one of them waits for a copy it issued at once, which no stage of the ring hides (row 12369).
        self.slots: dict[_Barrier | jax_core.Var, set[tuple]] = {}

    def add(self, work: Work) -> None:
        # The warpgroup's work in its order: its paths followed one by the next (`_then`).
        if self.loops:
            self.loops[-1].work = _then(self.loops[-1].work, work)
        else:
            self.fixed = _then(self.fixed, work)

    def waited(self, equation, values: list) -> None:
        """A wait the warpgroup's path runs through: products drained (`wgmma_wait`, the oldest past the `n`
        it lets fly), a barrier's phase (its committed products, its copies; else what another warpgroup or
        an earlier trip lands on it, `_Arrivals`; else another warpgroup's arrival, a round trip); what lands
        on a barrier recorded as it is committed or copied to it, by its allocation (`_Barrier`, `values`'s).
        A product waited a trip after it issued (a pipelined walk's) waits no path here: its trip's work hid
        it."""

        def barrier(at: int):
            return values[at] if isinstance(values[at], _Barrier) else equation.invars[at]

        primitive = equation.primitive
        if primitive in _PRODUCTS:
            self.issued.append(_columns(equation))
        elif primitive is gpu.wgmma_wait_p:
            drained = self.issued[:max(0, len(self.issued) - equation.params["n"])]
            self.issued = self.issued[len(drained):]
            if drained:
                self.add(Work(chains=(Chain(products=len(drained), columns=sum(drained)),)))
        elif primitive is gpu.tcgen05_commit_arrive_p:
            committed = Chain(products=len(self.issued), columns=sum(self.issued))
            self.landing[barrier(0)] = self.landing.get(barrier(0), Chain()).then(committed)
            self.issued = []
        elif primitive is gpu.copy_gmem_to_smem_p and equation.params.get("has_barrier"):
            depth, size = _ring_depth(equation.invars[2]), _copied(equation)
            copied = (Chain(copies=1, copy_bytes=size, stages=depth) if depth > 1
                      else Chain(whole_copies=1, whole_copy_bytes=size))
            self.landing[barrier(2)] = self.landing.get(barrier(2), Chain()).then(copied)
            params = equation.params
            start = (3 + params["src_transforms_treedef"].num_leaves
                     + params["dst_transforms_treedef"].num_leaves)
            named = _slot(equation.invars[start:start + params["barrier_transforms_treedef"].num_leaves])
            self.slots.setdefault(barrier(2), set()).add(named)
        elif primitive is gpu.barrier_arrive_and_wait_p:
            # A named hardware barrier's rendezvous (`plgpu.CtaBarrier`): every arriving warpgroup's work
            # before it, one barrier in the chain.
            self.add(Work(chains=(Chain(barriers=1),)))
        elif primitive is gpu.barrier_wait_p:
            landed = self.landing.pop(barrier(0), None)
            waited = _slot(equation.invars[1:1 + equation.params["transforms_treedef"].num_leaves])
            if landed is not None and waited in self.slots.pop(barrier(0), set()):
                # Waited on the slot it was just copied into: no turn of the ring between, nothing hidden.
                landed = landed.whole()
            arrived = () if landed is not None else self.shared.arrivals.arriving(barrier(0))
            self.add(Work(chains=(landed,) if landed is not None else arrived or (Chain(barriers=1),)))

    def run(self, jaxpr: jax_core.Jaxpr, values: list, constants: Sequence = (),
            static: Sequence[bool] = (), constant_static: Sequence[bool] = ()) -> list:
        """Count `jaxpr` given its inputs' concrete `values` (None where unknown) and which of them are
        `static` (none where not given), and its constants' (`constvars`) where its caller binds them (a
        scoped body's, `run_scoped`'s operands, `constant_static` theirs); its outputs' concrete values, and
        which of them are static (`returned`). A value is static where the program's own constants alone
        decide it (`_static`), whatever the count holds of it: a trip's place the count holds concretely is
        none (`_Place`)."""
        held = dict(zip(jaxpr.invars, values, strict=True))
        if constants:
            held.update(zip(jaxpr.constvars, constants, strict=True))
        # Each variable's provenance rewritten as it is bound, so a jaxpr run again (a call's, shared by its
        # callers) holds none of an earlier run's.
        for variables, flags in ((jaxpr.invars, static), (jaxpr.constvars, constant_static)):
            for at, variable in enumerate(variables):
                (self.static.add if at < len(flags) and flags[at] else self.static.discard)(variable)

        def read(atom):
            if isinstance(atom, jax_core.Literal):
                # A literal's value is a host array (`literals.TypedNdArray`), a scalar's of no dimension,
                # held at its own dtype as the program computes with it.
                return np.asarray(atom.val)[()] if np.ndim(atom.val) == 0 else atom.val
            return held.get(atom)

        # The equations the lowering emits (`_emitted_equations`), and how often a later one of them or the
        # jaxpr's outputs read each variable: a swap's old value is live where read, and a multiply an add
        # alone reads fuses with it (`fused`).
        equations = _emitted_equations(jaxpr)
        live = collections.Counter(atom for atoms in (*(equation.invars for equation in equations),
                                                      jaxpr.outvars)
                                   for atom in atoms if isinstance(atom, jax_core.Var))
        # Each value whose registers another's are (`root`: an alias's output its operand's, `_ALIASES`; a
        # reduction repeating an earlier one's outputs the earlier one's, as the lowering's CSE merges them,
        # `_computes`), resolved before any lifetime is read, so a value lives to the last reader of any name
        # it goes by and is released once.
        # Its inputs its caller's operands, held there through it (`around`), but the refs it allocates and
        # those its caller hands it (`owned`), one value where the caller hands one value at several names.
        allocated, self.allocated = self.allocated, 0
        own, root = self.owned(jaxpr, allocated)
        # The repeated reductions the lowering merges, which read nothing of their own.
        merged = _rooted(equations, root)

        def owner(atom):
            return root.get(atom, atom)

        # Each value's last reader (the outputs' after every equation), and the registers a thread holds its
        # live values in: its inputs (a loop trip's constants to the end) and constants it reads, each
        # equation's outputs from it to their last reader.
        last = {owner(atom): at for at, equation in enumerate(equations) if at not in merged
                for atom in equation.invars if isinstance(atom, jax_core.Var)}
        last.update((owner(atom), len(equations)) for atom in jaxpr.outvars if isinstance(atom, jax_core.Var))
        words = functools.partial(_words, laid=self.shared.laid, threads=self.threads,
                                  indexed=self.shared.indexed)
        around = self.around
        # The values it holds itself (its own refs, its equations' outputs, the inputs its caller hands it,
        # `owned`): its other inputs are its caller's, held there, which no reading of them here frees.
        kept = {variable for variable in own if variable in last}
        holding = sum(map(words, kept))
        self.peak = max(self.peak, around + holding)
        products: set = set()
        # Each reduction's outputs by what it computes (`_computes`): one repeating it computes nothing, as
        # the lowering's CSE merges it (Mosaic GPU's `canonicalize,cse`).
        computed: dict = {}
        for at, equation in enumerate(equations):
            computes = _computes(equation)
            if computes is not None and (first := computed.get(computes)) is not None:
                held.update(zip(equation.outvars, (held.get(variable) for variable in first), strict=True))
                for variable, original in zip(equation.outvars, first, strict=True):
                    (self.static.add if original in self.static else self.static.discard)(variable)
                continue
            if computes is not None:
                computed[computes] = equation.outvars
            values = [read(atom) for atom in equation.invars]
            given = [isinstance(atom, jax_core.Literal) or atom in self.static for atom in equation.invars]
            self.returned = None
            self.sites.append(id(equation))
            # Everything live here, its operands among them, held around a body it runs.
            operands = {atom for atom in equation.invars if isinstance(atom, jax_core.Var)}
            dying = {owner(atom) for atom in operands if last.get(owner(atom)) == at} & kept
            self.handing, handed_words = self.handed(equation, dying, owner, words)
            self.around = around + holding - handed_words
            try:
                outputs = self.moved(equation, values, live) or self.equation(equation, values, given)
            finally:
                self.sites.pop()
                self.around, self.handing, self.handed_constants = around, (), ()
            # Its outputs but aliases' and a store's old value no equation reads, whose load the lowering
            # drops (a ref's `swap`: row 14187, every store read as a tile beside the one it stores).
            made = sum(words(variable) for variable in equation.outvars
                       if not isinstance(variable, jax_core.DropVar) and variable not in root
                       and (equation.primitive is not state.swap_p or variable in last))
            # Its outputs in the registers of operands it reads for the last time where its lowering writes
            # them in place (`_in_place`).
            self.peak = max(self.peak, around + holding + made - handed_words
                            - _in_place(equation, {atom for atom in operands if owner(atom) in dying}, words,
                                        self.shared.laid))
            made_here = {variable for variable in equation.outvars
                         if last.get(variable, -1) > at and variable not in root}
            holding += sum(map(words, made_here)) - sum(map(words, dying))
            kept = (kept | made_here) - dying
            held.update(zip(equation.outvars, outputs, strict=True))
            # A body it ran here states its outputs' provenance (a call's, a scope's, a branch's); else the
            # operation's own (`_static`).
            fixed = (self.returned if self.returned is not None and len(self.returned) == len(outputs)
                     else [_static(equation, given)] * len(outputs))
            for variable, known in zip(equation.outvars, fixed, strict=True):
                (self.static.add if known else self.static.discard)(variable)
            self.fused(equation, outputs, live, products)
        self.returned = [isinstance(atom, jax_core.Literal) or atom in self.static for atom in jaxpr.outvars]
        return [read(atom) for atom in jaxpr.outvars]

    def fused(self, equation, outputs: list, live: collections.Counter, products: set) -> None:
        """A floating multiply the count issued (its value unknown, not of the program's constants) whose
        output one equation alone reads (`live`) is kept in `products`; an add or a subtract the count issued
        reading one of its own shape, an element each, fuses with it into one instruction an element (the
        assembler's FFMA, ptxas's --fmad, its default): its operations, just counted, become adds fused
        (`Work.fused_multiply_adds`) in the same count, however many of its operands are products. A scalar
        product added to a row's every element is one multiply for many adds, none fused (the review of
        lane/toolkit 5cbbe66c586). A target whose assembler fuses none (a TPU's, `fuses`) counts both."""
        primitive = equation.primitive
        if not self.fuses or primitive not in (lax.mul_p, lax.add_p, lax.sub_p):
            return
        (output,) = equation.outvars
        if (not jnp.issubdtype(output.aval.dtype, jnp.floating) or outputs[0] is not None
                or output in self.static):
            return
        if primitive is lax.mul_p:
            if live[output] == 1:
                products.add(output)
        elif any(isinstance(atom, jax_core.Var) and atom in products
                 and getattr(atom.aval, "shape", ()) == getattr(output.aval, "shape", ())
                 for atom in equation.invars):
            added = _elements(output.aval)
            self.add(Work(operations=-added, fused_multiply_adds=added))

    def computed(self, equation) -> Work:
        """An arithmetic equation's work (`operation_work`), a reduction's beside it its exchange across the
        lanes its operand's layout spreads it over where its provenance names that layout (`_butterfly`)."""
        layout = self.shared.laid.get(equation.invars[0]) if equation.primitive in _REDUCTIONS else None
        if isinstance(layout, fragments.TiledLayout):
            reduced = _laid_reduction(layout, equation.invars[0].aval, equation.params["axes"], self.threads,
                                      equation.primitive, generation.lowering_capability())
            if reduced is not None:
                return reduced
        return operation_work(equation.primitive, [variable.aval for variable in equation.invars],
                              [variable.aval for variable in equation.outvars], equation.params,
                              forms=self.shared.forms)

    def moved(self, equation, values: list, live: collections.Counter) -> list | None:
        """A read or write of a ref in device memory (`emitted`'s `device`) counted as the bytes it moves,
        its outputs unknown; None for any other equation. A read and a swap read the old value where it is
        `live` (a later equation or the jaxpr's outputs read it: a swap a load and a store, as Triton lowers
        it), a swap a store alone where it is dropped."""
        primitive = equation.primitive
        if primitive not in (state.get_p, state.swap_p) or not values or values[0] is not _DEVICE:
            return None
        old = equation.outvars[0]
        read = _bytes(old.aval) if old in live else 0
        written = _bytes(equation.invars[1].aval) if primitive is state.swap_p else 0
        self.add(Work(device_bytes=read + written))
        return [None] * len(equation.outvars)

    def held_values(self, equation, values: list) -> list | None:
        """The outputs of an equation whose values the count holds (each one, else None for any other): a
        warpgroup's or a warp's index (`place`), a share's predicate as the index its conditional branches
        on (`_ISSUED`), a fold of known scalars (`_folded`, a conversion's work counted), a trip's place
        (`_placed`), a platform's branch, a divisibility hint's operand, and a known choice among known
        values."""
        primitive, params = equation.primitive, equation.params
        if primitive is lax.axis_index_p:
            return [self.place(params["axis_name"])]
        if primitive is lax.convert_element_type_p and values[0] is _ISSUED:
            return [_ISSUED]
        if primitive is lax.convert_element_type_p and equation.invars[0].aval.dtype == params["new_dtype"]:
            # Its own dtype (a weak type made strong, which computes nothing): its operand's place or bound
            # as it holds it, so a guard reading a weak counter (`index + 1 < trips`, jnp's promotion against
            # a strong stop) is read at the trip's place (Train 1527's review, K-F3: undecided, both arms).
            operand = values[0]
            if isinstance(operand, _Place | _Same):
                return [operand]
        if (primitive in programs.SCALAR_FOLDED and values and (operands := programs.admitted(
                values, [atom.aval.dtype for atom in equation.invars])) is not None):
            if primitive is lax.convert_element_type_p:
                self.add(operation_work(primitive, [atom.aval for atom in equation.invars],
                                        [atom.aval for atom in equation.outvars], params,
                                        forms=self.shared.forms))
            return _folded(equation, operands)
        if (placed := _placed(primitive, values)) is not None:
            return [placed]
        if primitive is control_flow.platform_index_p:
            # The platform a program lowers for, its compile's choice: the priced target's, so a platform's
            # branch (`lax.platform_dependent`) counts as its own runs.
            return [_platform_branch(params["platforms"])]
        if primitive is pallas.multiple_of_p:
            # A divisibility hint: its operand's value, nothing computed.
            return [values[0]]
        if (primitive is lax.select_n_p and programs.integral_scalar(values[0])
                and all(value is not None for value in values[1:])):
            return [values[1 + int(values[0])]]
        return None

    def equation(self, equation, values: list, given: list[bool]) -> list:
        primitive, params = equation.primitive, equation.params
        unknown = [None] * len(equation.outvars)
        self.waited(equation, values)
        if (held := self.held_values(equation, values)) is not None:
            return held
        if _static(equation, given):
            # Of the program's constants alone: hoisted out of every loop it lies in, computed once (`hoist`),
            # else where its path runs it. A call of them runs on, its body's folds the values a later guard
            # reads.
            if primitive in _ARITHMETIC:
                self.hoist(operation_work(primitive, [variable.aval for variable in equation.invars],
                                          [variable.aval for variable in equation.outvars], params,
                                          forms=self.shared.forms))
            return unknown
        if primitive in _ARITHMETIC:
            self.add(self.computed(equation))
        elif primitive in _PRODUCTS:
            self.add(_product(equation) + self.controlled(equation))
        elif primitive is gpu.mma_p:
            acc, lhs = equation.invars[0].aval, equation.invars[1].aval
            self.add(_tensor(lhs.dtype, 2 * acc.shape[0] * acc.shape[1] * lhs.shape[1]))
        elif primitive in _COPIES:
            self.add(self.copy(equation, values) + self.controlled(equation))
        elif primitive in _TO_TENSOR_MEMORY:
            self.add(Work(shared_bytes=_smem_to_tmem_bytes(equation)))
        elif primitive is tpu.dma_start_p:
            # A TPU core's copy between HBM and VMEM: its destination's bytes as its transforms read it.
            copied = _bytes(params["tree"].unflatten([variable.aval for variable in equation.invars])[1])
            self.add(Work(device_bytes=copied, shared_bytes=copied))
        elif primitive is gpu.atomic_store_p:
            self.add(self.atomic(equation, values))
        elif primitive is lax.dot_general_p:
            # A TPU core's product on its MXU: `2 m n k`, its output's elements over its contracted ones,
            # one pass in its operands' mode. Not `product_mode`'s passes: Mosaic TPU lowers a body's product
            # at the default precision with no contract precision, its own default, HIGH as `bf16x3` and
            # HIGHEST as `fp32` (jax/_src/pallas/mosaic/lowering.py, `_dot_general_lowering_rule`, at the
            # pin), and the passes its default and its fp32 take are unmeasured, where XLA states its own
            # (`TPU_PASSES`).
            (contracted, _), _ = params["dimension_numbers"]
            lhs = equation.invars[0].aval
            self.add(_tensor(lhs.dtype, 2 * _elements(equation.outvars[0].aval)
                             * math.prod(lhs.shape[dimension] for dimension in contracted)))
        elif primitive is gpu.inline_mgpu_p:
            self.add(_inlined(params, equation.invars, values, self.lanes, self.residue))
        elif primitive is lax.cond_p:
            return self.cond(params["branches"], values, given)
        elif (region := _REGIONS.get(primitive)) is not None:
            return region(self, equation, values, given) or unknown
        elif primitive is derivatives.marked_call_p and isinstance(params["kind"], _MARKS):
            return self.marked(params, values, given)
        elif (expanded := self.expanded(equation)) is not None:
            return self.expansion(*expanded, values, given)
        elif primitive in _CONTROLS:
            self.add(self.controlled(equation))
        elif primitive not in _FREE:
            raise Unpriced(f"no rule prices {primitive} in a kernel's body")
        # An access of the launch's buffers (each of its own operations above, a region's run within it): a
        # copy's either way, a load's, a store's, a ref's read or swap, an atomic update's, a TPU copy's.
        self.shared.touched.update(value.at for value in values if isinstance(value, _Buffer))
        return unknown

    def controlled(self, equation) -> Work:
        """A control primitive's instructions as its kernel's architecture lowers them (`Control`,
        `_Shared.control`), every warp of the role issuing them (`Work.control`): a barrier wait's, its
        ring slot's turn beside it where a walk's counter picks the slot (`picked`); an arrival's; a
        warpgroup product's wait's or its accumulator's read's; a call's (`_called`) or its accumulator's
        store's; a TMA copy's, a load's or a store's; a fence of shared memory's writes. None where the
        architecture states no lowering, or for another primitive."""
        control, primitive = self.shared.control, equation.primitive
        if control is None:
            return Work()
        if primitive is gpu.barrier_wait_p:
            issued = control.wait + (control.turn if self.picked(equation.invars[1:]) else 0.0)
        elif primitive in (gpu.barrier_arrive_p, gpu.barrier_arrive_and_wait_p):
            issued = control.arrival
        elif primitive in (gpu.wgmma_wait_p, gpu.wgmma_accumulator_deref_p):
            issued = control.retire
        elif primitive is gpu.wgmma_accumulator_store_p:
            issued = control.product
        elif primitive is gpu.wgmma_ref_p:
            issued = control.product + _called(equation, control, self.picked)
        elif primitive in _COPIES:
            issued = control.copy
        elif primitive is gpu.commit_smem_p:
            issued = control.commit
        else:
            return Work()
        return Work(control=issued * self.threads)

    @property
    def threads(self) -> int:
        """The threads of its role: a warp's lanes in a warp's body (`lanes`), else a warpgroup's."""
        return inline_work.WARP if self.lanes is not None else resources.THREADS

    def picked(self, atoms: Sequence) -> bool:
        """Whether `atoms`, a ref's transforms' leaves, pick its place by a value the program does not hold
        constant (`static`): a ring's slot a walk's counter turns."""
        return any(isinstance(atom, jax_core.Var) and atom not in self.static for atom in atoms)

    def atomic(self, equation, values: list) -> Work:
        """An atomic update (an add into a sum other programs or roles add to): into shared memory
        (`red.shared::cta`) its value's bytes, shared ones; into device memory what Mosaic GPU's store of it
        emits there (`inline_work.atomic_store_work`: its reductions' L2 requests by their width, its bytes,
        its instructions), its value in the layout its provenance names (`layouts`), stored into its
        destination's view (`_view`) at each byte offset within a sector its origin may take, the most
        requests of them where they count apart (a bound). Unpriced where no provenance names the value's
        layout, the view is no strided slice of its buffer (a gather's), or the store emits what no rule
        counts."""
        params = equation.params
        ref, transforms, value = params["args_tree"].unflatten([atom.aval for atom in equation.invars])
        if not isinstance(ref, state_types.AbstractRef):
            raise Unpriced(f"an atomic update of a {value.str_short()} into no ref: {ref}")
        if ref.memory_space == gpu_core.SMEM:
            return Work(shared_bytes=_bytes(value))
        _, atoms, _ = params["args_tree"].unflatten(list(zip(equation.invars, values, strict=True)))
        layout = self.shared.laid.get(equation.invars[-1])
        view = _view(ref, atoms, self.residue)
        if layout is None or view is None:
            raise Unpriced(f"an atomic update of a {value.str_short()} into a view {transforms} of a "
                           f"{ref.str_short()} the count lays no lane of")
        try:
            each = [inline_work.atomic_store_work(layout, value.shape, value.dtype, view.shape,
                                                  view.strides, origin, params["atomic_type"],
                                                  optimized=params["optimized"], warp=self.lanes)
                    for origin in sorted(view.origins)]
            counts = set(each)
        except inline_work.Uncounted as error:
            raise Unpriced(f"an atomic update of a {value.str_short()} emits what no rule counts: {error}") \
                from error
        # Its origins' counts alike, or the most of them: which origins its programs' starts take, and how
        # often, its residues do not say (a bound).
        return counts.pop() if len(counts) == 1 else max(each, key=lambda work: (
            work.global_reductions + work.pair_reductions + work.quad_reductions))

    def residue(self, held) -> tuple[int, int] | None:
        """An index's residues (`congruences`), `held` its atom and the value the count holds of it: the
        value where held, else its provenance's."""
        atom, value = held
        # A value the count holds concretely: an integer, not a placeholder of its own (a trip's `_Place`).
        if isinstance(value, int | np.integer) or (isinstance(value, np.ndarray) and value.ndim == 0
                                                   and np.issubdtype(value.dtype, np.integer)):
            return int(value), 0
        return self.shared.congruent.get(atom) if isinstance(atom, jax_core.Var) else None

    def copy(self, equation, values: list) -> Work:
        """A copy between device and shared memory: its bytes each memory's (`_copied`), and those it reads
        into shared memory where every path its data may take reads them, as its source's
        (`Work.device_reads`): a copy its own predicate guards reads where the predicate holds, surely where
        it is known true."""
        skipped = programs.integral_scalar(values[-1]) and not values[-1]
        if equation.params.get("has_user_predicate") and skipped:
            # A copy its predicate is known to skip moves nothing (the review of K01-90: a disabled TMA
            # reduction priced).
            return Work()
        copied = _copied(equation)
        # A load a cluster's CTAs multicast its share of to each other (`_multicast`) moves its share alone.
        moved = copied / _multicast(equation, self.shared.cluster)
        surely = not equation.params.get("has_user_predicate") or _surely(values[-1])
        # A read counts only from a buffer the count names, its own whole the bytes its rereads pass.
        named = isinstance(values[0], _Buffer)
        reads = equation.primitive is gpu.copy_gmem_to_smem_p and self.guaranteed and surely and named
        # A store reducing into its destination (a TMA reduction) takes L2's reduction input whole sectors
        # at a time (`Work.bulk_reductions`, row 14290).
        reduced = copied if equation.params.get("reduction_op") is not None else 0.0
        return Work(device_bytes=moved, shared_bytes=copied, bulk_reductions=reduced,
                    device_reads=(0.0,) * values[0].at + (moved,) if reads else ())

    def marked(self, params, values: list, given: list[bool]) -> list:
        """A marked span a count reads by its kind: a rare span's verdict as its common value, False
        (`derivatives.Rare`), a walk's step counted by its loop and run (`derivatives.WalkStep`), a tile's
        visit likewise (`derivatives.TileVisit`), and whether a consumer's share issues its products as that
        predicate (`derivatives.Issued`, `_ISSUED`), its own arithmetic counted where it runs."""
        if isinstance(params["kind"], derivatives.Rare):
            return [np.False_]
        if isinstance(params["kind"], derivatives.Issued):
            # Its value where the count holds it (a share its warpgroup's index decides), or the arm it lies
            # in states it; else the predicate its launch states the share of.
            (known,) = self.run(params["call_jaxpr"], values, static=given)
            if programs.integral_scalar(known):
                return [known]
            self.returned = None
            return [_ISSUED if self.issuing is None else np.bool_(self.issuing)]
        if isinstance(params["kind"], derivatives.TileVisit):
            if self.loops:
                self.loops[-1].tiles += 1
        elif isinstance(params["kind"], derivatives.Streamed):
            if self.loops:
                self.loops[-1].streams += 1
        elif self.loops:
            self.loops[-1].marks += 1
        return self.run(params["call_jaxpr"], values, static=given)

    def place(self, name) -> int | None:
        """The concrete index along axis `name` (or a tuple of it alone) where the count holds one
        (`places`); None along any other."""
        held = name[0] if isinstance(name, tuple) and len(name) == 1 else name
        return self.places.get(held) if not isinstance(held, tuple) else None

    def scoped(self, equation, values: list, given: list[bool]) -> list:
        """A scope (`run_scoped`): its operands the refs its body closes over, its constants where it holds
        them so, else its leading inputs; the rest of its inputs the refs it allocates."""
        body = equation.params["jaxpr"]
        if values and len(body.constvars) == len(values):
            self.allocated = len(body.invars)
            # Its operands its constants: those its caller hands it (`handed`) are its constants to free.
            self.handed_constants, self.handing = self.handing, ()
            return self.run(body, list(map(_barrier, body.invars)), values, (), given)
        allocated = body.invars[len(values):]
        self.allocated = len(allocated)
        return self.run(body, [*values, *map(_barrier, allocated)], static=given)

    def loop(self, equation, values: list, given: list[bool]) -> None:
        """A loop whose trips its data decides (a while's): the outermost such loop that runs walk steps
        (`derivatives.WalkStep` marks along the branches its warpgroup takes) a walk, its steady trip's work
        over its marks one step of it (`walks`), which the launch's statement of its steps multiplies; any
        other its trip counted once where it stands, its marks its enclosing loop's. A walk over a range (a
        `fori_loop`'s, `_ranged`) whose steps guard on their place (`_Place`) is counted at its steady trip,
        its first and last trips' difference from it once where it stands."""
        params = equation.params
        held = [value if value is not None else _Same(atom) for atom, value in zip(equation.invars, values,
                                                                                   strict=True)]
        body, consts = params["body_jaxpr"], held[params["cond_nconsts"]:][:params["body_nconsts"]]
        carry = len(body.invars) - len(consts)
        # Its constants keep their provenance in every trip; a carried value is none past the first.
        static = [*given[params["cond_nconsts"]:][:params["body_nconsts"]], *([False] * carry)]
        ranged = _ranged(params, held)
        consulted: set[str] = set()
        # Its carry its own registers every trip (`handed`): at the body's carry inputs.
        handing = tuple(tuple(at - params["cond_nconsts"] for at in group) for group in self.handing)
        self.handing = ()

        def trip(at: str, parity: int, *, landing: bool = True) -> "_Counting":
            # A carried value is unknown past the first trip, but a range's counter and stop (`_ranged`); what
            # it lands on its barriers left for the next count's waits where its work counts (`landing`).
            inputs = [*consts, *([None] * carry)]
            if ranged is not None:
                counter, start, stop, bound = ranged
                inputs[len(consts) + counter] = _Place(at, start, stop, parity, consulted=consulted)
                inputs[len(consts) + bound] = stop
            trial = _Counting(self.places, self.shared, loops=len(self.loops) + 1, lanes=self.lanes,
                              hoisted=self.hoisted, sites=self.sites, guaranteed=self.guaranteed,
                              issuing=self.issuing, around=self.around)
            trial.handing = handing
            trial.run(body, inputs, static=static)
            if (control := self.shared.control) is not None:
                # Its back edge, a trip's branch (`Control.trip`).
                trial.add(Work(control=control.trip * trial.threads))
            self.peak = max(self.peak, trial.peak)
            if landing:
                self.shared.arrivals.left(trial.landing)
            return trial

        # Its condition's accesses (a condition reading a buffer, `Emitted.touched`), its work none of a
        # trip's counted.
        _Counting(self.places, self.shared, lanes=self.lanes, sites=self.sites,
                  issuing=self.issuing).run(params["cond_jaxpr"],
                                            [*held[:params["cond_nconsts"]], *([None] * carry)])
        # A trip whose count read nothing of its place (`_Place.consulted`) is every trip: its count holds the
        # same values and shared state (layouts fixed before the count, a landing kept once), so one at
        # another place or parity retraces it to the bit; where it read its parity alone, so does one at the
        # other trips' places.
        steady = trip("steady", 0)
        odd = trip("steady", 1) if "parity" in consulted else steady
        marked = steady.loops[-1].marks > 0 or steady.loops[-1].tiles > 0 or steady.loops[-1].streams > 0
        # The first and last trips of a walk each take their own work in place of a steady one's, where a
        # guard read which trip it is (`corrected`, their landings left for the next count's waits).
        corrected = ranged is not None and steady.loops[-1].marks > 0 and not self.loops
        # Each end's trips (`_ENDS`: its first, its last and its one, each at the parities it may take), where
        # a guard read which trip it is: their accesses touch, which no count of its work takes (a buffer its
        # first trip alone reads: the review of k01-86; its odd last trip alone: Train 1527's review, K-F3).
        ends = {at: [trip(at, parity, landing=corrected and at != "only")
                     for parity in _parities(at, *ranged[1:3])]
                for at in _ENDS if "at" in consulted and ranged is not None and _takes(at, *ranged[1:3])}
        # Its reads a bound every run makes (`Work.device_reads`): each buffer's least over every trip it may
        # take, its place's and parity's as they decide (one trip may be every place at once); none where it
        # may never run (a loop no walk marks counts its one trip where it stands, which may run none where
        # its data decides its trips). A walk nested in a trip that read its place reads none (the review of
        # K01-88: every read of a trip that read its place had counted none).
        # Each trip's reads over the steps it marks (or the tiles it visits), as `ended` divides the steady
        # trip's by its own, so a trip marking more steps bounds a step at its share (the review of K01-88); a
        # trip marking none bounds none.
        runs = marked or (ranged is not None and _runs(*ranged[1:3]))
        unit = next((name for name in ("marks", "tiles", "streams") if getattr(steady.loops[-1], name)), None)

        def units(trial: "_Counting") -> float:
            return 1 if unit is None else getattr(trial.loops[-1], unit)

        reads = ()
        if runs:
            trials = [each for each in (steady, odd, *(each for taken in ends.values() for each in taken))
                      if units(each) > 0]
            least = by_buffer(min, *(tuple(read / units(each) for read in each.loops[-1].work.device_reads)
                                     for each in trials))
            reads = tuple(units(steady) * read for read in least)
        self.fixed = self.fixed + steady.fixed
        self.walks.extend(_unread(walk) if consulted or not runs else walk for walk in steady.walks)
        work = dataclasses.replace(mean([steady.loops[-1].work, odd.loops[-1].work]), device_reads=reads)
        found = _Loop(work, steady.loops[-1].marks, steady.loops[-1].tiles, steady.loops[-1].streams)
        self.ended(found, walks=True)
        if corrected:
            # Each end's trip in place of a steady one's, apart from the work outside its walks: a program's
            # walk of two trips or more takes its first and last trips' (`ends`), one of one its one trip's
            # (`only`), as many as its program walks (`Emitted.ended`), its trips following from its steps by
            # the steps each trip marks (`Ending.trips`: a drain trip marking none; the review of K01-90);
            # their paths its work's (`fixed`), as they always were. An end's reads none past every trip's
            # bound: each trip's counted at the least.
            def marks_at(at: str) -> float:
                taken = ends.get(at)
                return (sum(each.loops[-1].marks for each in taken) / len(taken) if taken
                        else steady.loops[-1].marks)

            per = steady.loops[-1].marks
            corrections = {}
            for at in (*_PLACES[1:], "only"):
                taken = mean([each.loops[-1].work for each in ends[at]]) if ends.get(at) else found.work
                corrections[at] = _unread(taken) + repeated(_unread(found.work), -1)
            both = corrections["first"] + corrections["last"]
            self.fixed = self.fixed + Work(chains=both.chains)
            trips = (marks_at("first") + marks_at("last") - 2 * per, per)
            self.joined(_past(both, Work()), _past(corrections["only"], Work()), trips, len(self.walks) - 1)

    def joined(self, ends: Work, only: Work, trips: tuple[float, float] | None, walk: int | None) -> None:
        """A walk's loop's end trips (`Ending`) its trips' mapping `trips` holds, the loop it ends at `walk`
        among the count's walks (None, every step of the walk); none where it holds no mapping."""
        if trips is not None:
            self.endings.append(Ending(ends, only, trips, walk))

    def warps(self, equation, values: list, given: list[bool]) -> None:
        """A warpgroup's warps each running its role (`plgpu.warp_map`'s `mpmd_map`: tcgen05's load and
        product warps): each warp's body counted with its warp's index concrete, so its role's branch is the
        one it takes; the warpgroup's work theirs together, a step of its walk each warp's step summed, and
        the steps its warps take together its enclosing loop's (the most any warp marks). The barriers its
        body takes are allocations every warp's count holds alike (`_Barrier`)."""
        del given
        (mesh,), (inner,) = equation.params["meshes"], equation.params["jaxprs"]
        ((name, count),) = mesh.shape.items()
        steps, marks, tiles, streams = [], 0.0, 0.0, 0.0
        # Its body's refs the ones it captures (a device buffer its copies read, `_Buffer`), its barriers
        # each warp's alike.
        captured = values if len(values) == len(inner.invars) else [None] * len(inner.invars)
        barriers = [held if held is not None else _barrier(var)
                    for var, held in zip(inner.invars, captured, strict=True)]
        for warp in range(count):
            # Each warp's static work its own (its instructions), its sites marked by its warp.
            counted = _Counting({**self.places, name: warp}, self.shared, loops=len(self.loops),
                                lanes=warp if isinstance(mesh, gpu_core.WarpMesh) else self.lanes,
                                hoisted=self.hoisted, sites=[*self.sites, (name, warp)],
                                guaranteed=self.guaranteed, issuing=self.issuing, around=self.around)
            counted.run(inner, barriers)
            self.peak = max(self.peak, counted.peak)
            if self.loops:
                self.shared.arrivals.left(counted.landing)
            self.fixed = self.fixed + counted.fixed
            self.tiled = self.tiled + counted.tiled
            self.streamed = self.streamed + counted.streamed
            # Its warps' loops' ends its walk's, every warp's (summed as its step is).
            walk = functools.partial(_walked_at, len(self.walks) if counted.walks else None)
            self.endings.extend(_rewalked(ending, walk) for ending in counted.endings)
            if counted.walks:
                steps.append(mean(counted.walks))
            if self.loops:
                self.loops[-1].work = self.loops[-1].work + counted.loops[-1].work
                marks = max(marks, counted.loops[-1].marks)
                tiles = max(tiles, counted.loops[-1].tiles)
                streams = max(streams, counted.loops[-1].streams)
        if steps:
            self.walks.append(sum(steps, Work()))
        if self.loops:
            self.loops[-1].marks += marks
            self.loops[-1].tiles += tiles
            self.loops[-1].streams += streams

    def scanned(self, equation, values: list, given: list[bool]) -> list:
        """A loop of the trips its jaxpr states (a scan's), each trip counted as it runs, its carry's
        concrete values carried to the next (a walk's step index, so a step's guard on it takes its
        branch): its work where it stands, its marks its enclosing loop's; its outputs' concrete carry."""
        params = equation.params
        body, length = params["jaxpr"], params["length"]
        consts, carried, xs = map(list, params["ft_in"].update(values).unpack())
        # Its constants keep their provenance; its carry, which the count holds concretely trip by trip, has
        # none.
        static = [*given[:len(consts)], *([False] * (len(carried) + len(xs)))]
        self.loops.append(_Loop())
        # Its carry its own registers every trip (`handed`).
        handing = self.handing
        for _ in range(length):
            self.handing = handing
            carried = self.run(body, [*consts, *carried, *([None] * len(xs))], static=static)[:len(carried)]
        if (control := self.shared.control) is not None and not provenance.unrolled(params):
            # Its back edges, a trip's branch each of its rolled trips (`Control.trip`): `unroll` trips a
            # rolled one, none where it unrolls whole.
            rolled = -(-length // max(int(params["unroll"]), 1))
            self.loops[-1].work = self.loops[-1].work + Work(control=control.trip * rolled * self.threads)
        self.ended(self.loops.pop(), walks=False)
        return [*carried, *([None] * (len(body.outvars) - len(carried)))]

    def ended(self, found: _Loop, *, walks: bool) -> None:
        """A loop counted (`found`): its work and marks its enclosing loop's, else a walk where it `walks`
        steps, a tile's where it visits tiles, a stream's step where it streams, else the program's own
        work."""
        if self.loops:
            self.loops[-1].work = self.loops[-1].work + found.work
            self.loops[-1].marks += found.marks
            self.loops[-1].tiles += found.tiles
            self.loops[-1].streams += found.streams
        elif walks and found.marks:
            self.walks.append(repeated(found.work, 1 / found.marks))
        elif walks and found.tiles:
            self.tiled = self.tiled + repeated(found.work, 1 / found.tiles)
        elif walks and found.streams:
            self.streamed = self.streamed + repeated(found.work, 1 / found.streams)
        else:
            self.fixed = self.fixed + found.work

    def held(self) -> Work:
        """Its work outside its walks and what it hoisted out of its loops (`hoisted`), together."""
        total = self.fixed
        for work in self.hoisted.values():
            total = total + work
        return total

    def expanded(self, equation) -> tuple[jax_core.Jaxpr, Sequence, Sequence[int] | None] | None:
        """`equation`'s expansion (`_expanded`), traced once for the count: a loop's trips and trials visit
        one, so its equations' sites (`hoist`) are one across them (the review of lane/toolkit 55ba7911d). The
        equation is held beside it, so its identity names it for the count's length."""
        expansions = self.shared.expansions
        if id(equation) not in expansions:
            expansions[id(equation)] = (equation, _expanded(equation))
        return expansions[id(equation)][1]

    def owned(self, jaxpr: jax_core.Jaxpr, allocated: int) -> tuple[list, dict]:
        """A body's inputs it holds itself (`run`'s): the refs its scope allocates (its last `allocated`
        inputs) and those its caller hands it to free (`handing`, taken here, `handed`), and each handed
        input its caller handed as one value under another name, by that name (a call's `f(x, x)`: one
        value, live to the last reading of either, `run`'s `root`)."""
        handed, self.handing = self.handing, ()
        constants, self.handed_constants = self.handed_constants, ()
        names = [*((jaxpr.invars[at] for at in group) for group in handed),
                 *((jaxpr.constvars[at] for at in group) for group in constants)]
        root: dict = {}
        own = list(jaxpr.invars[len(jaxpr.invars) - allocated:] if allocated else [])
        for group in map(list, names):
            own.append(group[0])
            root.update((name, group[0]) for name in group[1:])
        return own, root

    def handed(self, equation, dying: set, owner: Callable, words: Callable) -> tuple[tuple, int]:
        """The operands an equation whose body runs in its caller's registers reads for the last time
        (`dying`, by their owners), its body's to free, each dying at its last reading inside, out of what
        its caller holds around it (row 14187): a call's (`expanded`), a scope's leading inputs
        (`run_scoped`), a loop's initial carry (`while`, `scan`), whose registers its carry takes; their
        positions (`handing`) and their registers a thread. None for another equation."""
        scope = equation.primitive is pallas.run_scoped_p
        carries = _carried(equation)
        if self.expanded(equation) is None and not scope and carries is None:
            return (), 0
        # Each dying owner handed once, at its first position: an operand and its alias (`x` and a barrier
        # of it) are one value's registers, which the body holds once (the review of K01-97).
        positions: dict = collections.defaultdict(list)
        for position, atom in enumerate(equation.invars):
            if isinstance(atom, jax_core.Var):
                positions[owner(atom)].append(position)
        if carries is not None:
            # A loop's carry its own registers every trip, each slot its body's; its caller frees an initial
            # carry it reads last that is no constant of the loop too (a constant every trip reads).
            freed = [held for held, at in positions.items()
                     if held in dying and all(position in carries for position in at)]
            return tuple((at,) for at in carries), sum(map(words, freed))
        # Each dying owner handed once, at all its names: an operand and its alias (`x` and a barrier of it)
        # are one value's registers, which the body holds once, live to the last reading of either (the
        # reviews of K01-97 and K01-99).
        groups = tuple(tuple(at) for held, at in positions.items() if held in dying)
        return groups, sum(words(owner(equation.invars[group[0]])) for group in groups)

    def expansion(self, inner: jax_core.Jaxpr, constants: Sequence, taken: Sequence[int] | None, values: list,
                  given: list[bool]) -> list:
        """An equation's expansion (`expanded`) run over the operands it `taken` (each where None), its
        constants its trace's own, the operands its caller hands it to free its inputs' (`handing`)."""
        if taken is not None:
            values, given = [values[at] for at in taken], [given[at] for at in taken]
            self.handing = tuple(group for group in (tuple(taken.index(at) for at in group if at in taken)
                                                     for group in self.handing) if group)
        return self.run(inner, values, constants, given, [True] * len(constants))

    def hoist(self, work: Work) -> None:
        """Static work (of the program's constants alone) at the equation being counted: inside a loop, its
        site's once (`hoisted`, the compiler's hoisting out of every loop, whatever trip or arm reaches it
        and however often); outside every loop, its path's own, beside the rest of its work (under a
        conditional's arms' envelope, a call's at each call)."""
        if not self.loops:
            self.fixed = _then(self.fixed, work)
        else:
            self.hoisted.setdefault(tuple(self.sites), work)

    def cond(self, branches, values: list, given: list[bool]) -> list:
        """A conditional: its branch where its index is concrete (a role's, by its warpgroup), else every
        branch's envelope, unit by unit (the most of each any branch issues, as the custom call's FLOP count
        takes a conditional), its steps' marks likewise; the walks its branches hold their loops one by one
        where every branch walks as many, else one walk, a step of it the most of each unit any branch's walks
        take a step (their mean, `_mean`). A conditional on
        whether a consumer's share issues its products (`_ISSUED`) takes its arms at their shares of the
        walk's steps instead (`_shared`: row 14227, a share past its group's rows issuing none)."""
        index, operands = values[0], values[1:]
        if programs.integral_scalar(index):
            taken = self.run(branches[int(index)], operands, static=given[1:])
            if not given[0]:
                # Its selector a value of a trip or a thread: which branch runs varies, so its outputs do.
                self.returned = None
            return taken
        trials = []
        for arm, branch in enumerate(branches):
            # Inside a loop its arms' hoisted work leaves the loop with every trip's (shared); outside every
            # loop an arm's stays in the arm (its own), under the arms' envelope with the arm's other work.
            # An arm of a share's issue holds whether it issues (the idle arm first).
            trial = _Counting(self.places, self.shared, loops=len(self.loops), lanes=self.lanes,
                              hoisted=self.hoisted if self.loops else {}, sites=self.sites, guaranteed=False,
                              issuing=bool(arm) if index is _ISSUED else self.issuing, around=self.around)
            trial.run(branch, operands, static=given[1:])
            self.peak = max(self.peak, trial.peak)
            if self.loops:
                self.shared.arrivals.left(trial.landing)
            trials.append(trial)
        taken = most if index is not _ISSUED else functools.partial(_shared, issued=self.shared.issued)
        walked = {len(trial.walks) for trial in trials}
        count = walked.pop() if len(walked) == 1 else 0
        aligned = bool(count) and all(ending.walk is not None for trial in trials for ending in trial.endings)
        if self.loops:
            self.fixed = self.fixed + taken([trial.fixed for trial in trials])
        else:
            # Outside every loop the arms' work outside their walks enveloped (`taken`), and their walks' ends
            # each arm's apart beside its own work (`Choice`), priced at its own loops' shares and trips and
            # combined as the arms are (the reviews of K01-90 and K01-95: one arm's work with another's ends,
            # two arms' ends added).
            held = [trial.held() for trial in trials]
            self.fixed = self.fixed + taken(held)
            if any(trial.endings for trial in trials):
                walk = functools.partial(operator.add, len(self.walks)) if aligned else _unwalked
                arms = tuple(tuple(_rewalked(ending, walk) for ending in trial.endings) for trial in trials)
                issued = self.shared.issued
                self.endings.append(Choice(arms, tuple(held),
                                           None if index is not _ISSUED else (1 - issued, issued)))
        # Arms walking as many loops each their walk loop by loop, a segment each where their launch states
        # its walk's segments (Train 1536's review, F4: two arms of two marked loops each folded to one walk,
        # which their two segments then refused); else their loops' mean, one walk.
        if aligned:
            self.walks.extend(taken([trial.walks[at] for trial in trials]) for at in range(count))
        elif any(trial.walks for trial in trials):
            self.walks.append(taken([mean(trial.walks) if trial.walks else Work() for trial in trials]))
        self.tiled = self.tiled + taken([trial.tiled for trial in trials])
        self.streamed = self.streamed + taken([trial.streamed for trial in trials])
        if self.loops:
            self.loops[-1].work = self.loops[-1].work + taken([trial.loops[-1].work for trial in trials])
            self.loops[-1].marks += max(trial.loops[-1].marks for trial in trials)
            self.loops[-1].tiles += max(trial.loops[-1].tiles for trial in trials)
            self.loops[-1].streams += max(trial.loops[-1].streams for trial in trials)
        return [None] * len(branches[0].outvars)


def _inlined(params: Mapping, invars: Sequence, values: Sequence, warp: int | None,
             residue: Callable) -> Work:
    """An inlined Mosaic GPU body's work: what the code it emits issues (`inline_work.body_work`), its
    arguments its operands' leading ones, their refs' transforms' leaves after them, its scalars' values
    where the count holds them; a device buffer's view its strides (`_view`), unknown where no rule reads
    its transforms."""
    leading = params["pytree_args"].num_leaves
    # Each ref argument viewed as its body takes it: its view's transforms (a slot's index, a tile's
    # untiling) applied, as the lowering applies them (`_inline_mgpu_flat_transformed_args`).
    tree = params["pytree_ref_transforms"]
    viewed = tree.unflatten([variable.aval for variable in invars[leading:]])
    atoms = tree.unflatten(list(zip(invars[leading:], values[leading:], strict=True)))
    avals, views = [], []
    for variable, transforms, held in zip(invars[:leading], viewed, atoms, strict=True):
        avals.append(functools.reduce(lambda aval, transform: transform.transform_type(aval),
                                      transforms or (), variable.aval))
        # A device buffer of words (a semaphore's are an extended dtype's, no view's).
        aval, device = variable.aval, False
        shared = (gpu_core.SMEM, gpu_core.TMEM)
        if isinstance(aval, state_types.AbstractRef) and aval.memory_space not in shared:
            inner = aval.inner_aval
            device = isinstance(inner, jax_core.ShapedArray) and not jnp.issubdtype(inner.dtype,
                                                                                    jax.dtypes.extended)
        view = _view(variable.aval, held, residue) if device else None
        views.append(None if not device else () if view is None else view.strides)
    try:
        return inline_work.body_work(params["mgpu_fn"], avals, params["flat_arg_types"], values[:leading],
                                     warp, tuple(views))
    except inline_work.Uncounted as error:
        raise Unpriced(f"an inlined Mosaic GPU body ({params['mgpu_fn']}) emits what no rule counts: "
                       f"{error}") from error


def _ranged(params, values: list) -> tuple[int, _Bound, _Bound, int] | None:
    """A while loop over a range (`fori_loop`'s: its condition `counter < stop` of two carried integers, the
    stop carried through unchanged): its counter's place in its carry, its range's start and stop as the count
    holds them (`_Bound`), and its stop's place; None for any other loop (one over booleans among them, which
    no range is: the review of K01-91)."""
    condition = params["cond_jaxpr"]
    if len(condition.eqns) != 1 or condition.eqns[0].primitive is not lax.lt_p:
        return None
    carry = condition.invars[params["cond_nconsts"]:]
    counter, stop = condition.eqns[0].invars
    if counter not in carry or stop not in carry or not jnp.issubdtype(counter.aval.dtype, jnp.integer):
        return None
    carried = values[params["cond_nconsts"] + params["body_nconsts"]:]
    return carry.index(counter), carried[carry.index(counter)], carried[carry.index(stop)], carry.index(stop)


def _placed(primitive, values: list):
    """A step's place read where `primitive` reads it (`_Place`): one past it (`counter + 1`), or a guard
    its place decides; None where it reads none."""
    if len(values) != 2 or not any(isinstance(value, _Place) for value in values):
        return None
    place, other = values if isinstance(values[0], _Place) else values[::-1]
    if not (programs.integral_scalar(other) or isinstance(other, _Same)):
        return None
    if primitive is lax.add_p and other == 1:
        return dataclasses.replace(place, plus=place.plus + 1)
    return place.compared(primitive, other) if place is values[0] else None


_MARKS = (derivatives.Rare, derivatives.WalkStep, derivatives.Streamed, derivatives.TileVisit,
          derivatives.Issued)
"""The marked spans a count reads by their kind (`_Counting.marked`)."""

_REGIONS = {pallas.run_scoped_p: _Counting.scoped, lax.while_p: _Counting.loop, lax.scan_p: _Counting.scanned,
            mpmd.mpmd_map_p: _Counting.warps}
"""The regions a kernel's body counts within it, each by its method: its outputs' concrete values, or none
where it leaves them unknown."""


def _rooted(equations: Sequence, root: dict) -> set[int]:
    """`root` (each value by the value whose registers it is, `_Counting.run`'s) taking `equations`' aliases'
    outputs (`_ALIASES`: each its operand's) and the outputs of a reduction repeating an earlier one's (the
    earlier's, as the lowering's CSE merges them, `_computes`); the positions of those repeats, which read
    nothing of their own."""
    first_computed: dict = {}
    merged: set[int] = set()
    for at, equation in enumerate(equations):
        if equation.primitive in _ALIASES:
            for variable, operand in zip(equation.outvars, equation.invars, strict=False):
                if isinstance(operand, jax_core.Var) and not isinstance(variable, jax_core.DropVar):
                    root[variable] = root.get(operand, operand)
        computes = _computes(equation)
        first = None if computes is None else first_computed.setdefault(computes, equation.outvars)
        if first is not None and first is not equation.outvars:
            merged.add(at)
            root.update((variable, root.get(original, original))
                        for variable, original in zip(equation.outvars, first, strict=True))
    return merged


def _carried(equation) -> range | None:
    """A loop's operands its carry starts from (`while`'s after its condition's and body's constants;
    `scan`'s after its constants, before its scanned inputs), None for another equation."""
    params = equation.params
    if equation.primitive is lax.while_p:
        return range(params["cond_nconsts"] + params["body_nconsts"], len(equation.invars))
    if equation.primitive is lax.scan_p:
        consts, carried, _ = params["ft_in"].update(range(len(equation.invars))).unpack()
        return range(len(consts), len(consts) + len(carried))
    return None


def _expanded(equation) -> tuple[jax_core.Jaxpr, Sequence, Sequence[int] | None] | None:
    """The program an equation runs as it lowers, where it is one of JAX's primitives' own, its constants,
    and the equation's operands it takes, in order (None: each): a call's (`programs.called`); a high-level
    operation's expansion as JAX lowers it (`programs.high_expansion`: a declared tangent's, a contraction
    whose transpose it states), its literal operands its own values, the others taken; the construct's own
    operation's value (the algebra's law, `scaled.primitive`, as a kernel's lowering runs it: the decode
    merge's, `merged`). None for any other."""
    # The law's module read here: `dew.algebra` reads this module's counts as it is imported (`cost`).
    from dew.algebra import scaled

    if (inner := programs.called(equation)) is not None:
        return inner, (), None
    if (expansion := programs.high_expansion(equation)) is not None:
        operands = equation.invars
        literals = [at for at, operand in enumerate(operands) if isinstance(operand, jax_core.Literal)]
        taken = [at for at in range(len(operands)) if at not in literals] if literals else None
        return expansion, expansion.consts, taken
    if (made := scaled.MADE.get(equation.primitive)) is None:
        return None
    traced = jax.make_jaxpr(functools.partial(made[0], **equation.params))(*(v.aval for v in equation.invars))
    return traced.jaxpr, traced.consts, None


def _platform_branch(platforms) -> int:
    """The branch of a `lax.platform_dependent` whose platforms (`platform_index`'s `platforms`, a branch's
    names, or None for its default) hold the platform the call lowers for (`generation.lowering_platform`),
    as JAX keeps it (`programs.platform_branch`); unpriced where its facts do not name one."""
    if (name := generation.lowering_platform()) is None:
        raise Unpriced(f"a platform choice among {platforms} on a GPU whose platform its facts do not name")
    if not any(names is None or name in names for names in platforms):
        raise Unpriced(f"no branch of a platform choice among {platforms} runs on {name}")
    return programs.platform_branch(platforms, name)


@functools.lru_cache(maxsize=64)
def _software_division(operands: tuple, target: generation.GpuTarget, forms: str | None) -> Work:
    """A correctly rounded division's software form (`division.software_divide`, XLA's and Mosaic
    GPU's lowering) over operands of `(shape, dtype)` `operands`, traced for `target` (its platform's
    arithmetic chosen as its program's is) and counted as a kernel's body is, through its protected and
    marked calls, with a Mosaic GPU kernel's `forms` (by name) or none (row 12886); once an operand set."""
    with generation.assumed(target):
        traced = jax.make_jaxpr(division.software_divide)(
            *(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in operands))
        counted = emitted(traced.jaxpr, 1, None, forms=_KERNEL_FORMS.get(forms or "")).roles[0]
    return counted.fixed + sum(counted.walks, Work())


def layouts(jaxpr) -> dict:
    """Each array value of a Mosaic GPU kernel's body whose register layout its provenance names
    (`provenance.layouts`), its elementwise operations and reductions the count's."""
    return provenance.layouts(jaxpr, _ELEMENTWISE, _REDUCTIONS)


_REDUCTION_PARAMS = ("axes", "accumulator_ilp", "out_sharding")
"""The parameters a reduction binds (its lowering's: `accumulator_ilp` its grouping), its merge key's."""


def _computes(equation) -> tuple | None:
    """What a reduction of a variable computes, a key two reductions of one body computing the same share:
    its primitive, its operand (the variable itself) and each parameter it binds; None for any other
    equation, or a reduction binding one beyond `_REDUCTION_PARAMS`. Only reductions merge here: a repeated
    product's readers decide its fusion (`_Counting.fused`), which a merge would have to rewrite."""
    if (equation.primitive not in _REDUCTIONS or not isinstance(equation.invars[0], jax_core.Var)
            or not set(equation.params) <= set(_REDUCTION_PARAMS)):
        return None
    return (equation.primitive, equation.invars[0],
            *(equation.params.get(name) for name in _REDUCTION_PARAMS))


def _redux(primitive, dtype, capability: tuple[int, int] | None) -> bool:
    """Whether Mosaic GPU lowers a reduction across all of a warp's lanes by `redux.sync`, no shuffle
    (`FragmentedArray.reduce`'s `redux_op`): a 32-bit integer's sum, maximum or minimum, and an fp32 maximum
    or minimum where the kernel lowers for compute `capability` 10.x (a datacenter Blackwell's, which alone
    has the float form, `generation.lowering_capability`; a Hopper's shuffles five rounds)."""
    if np.dtype(dtype).itemsize == 4 and np.issubdtype(dtype, np.integer):
        return primitive in (lax.reduce_sum_p, lax.reduce_max_p, lax.reduce_min_p)
    blackwell = capability is not None and capability[0] == 10
    return blackwell and np.dtype(dtype) == np.float32 and primitive in (lax.reduce_max_p, lax.reduce_min_p)


def _laid_reduction(layout: fragments.TiledLayout, value, axes: Sequence[int], threads: int,
                    primitive, capability: tuple[int, int] | None) -> Work | None:
    """A reduction of `value`, laid out as `layout`, along `axes`, as Mosaic GPU lowers it
    (`FragmentedArray.reduce`): each thread combines the values its registers hold of each output it keeps
    (a replicated layout's copies each thread's own), then
    exchanges them across the lanes the layout spreads `axes` over, log2 of them rounds of a shuffle of each
    32-bit word and a combine of each value, on each of the role's `threads`; None where the layout states
    no such lowering here (a scalar's, an axis no tile holds, an exchange across warps, one across all of a
    warp's lanes `redux.sync` may take, `_redux`). The attention
    forward's walk issues 12 SHFL a thread a step for its three row reductions of a WGMMA (sm90) or mma.sync
    (sm80) tile, two rows a thread and two rounds each (FS-REDSHFL4)."""
    shape = tuple(value.shape)
    untiled = len(shape) - len(layout.base_tile_shape)
    kept = tuple(size for axis, size in enumerate(shape) if axis not in axes)
    if not kept or any(axis < untiled for axis in axes):
        return None
    reduced = layout.reduce(tuple(axis - untiled for axis in axes))

    def spread(dims) -> int:
        return math.prod(dim.times for dim in dims if isinstance(dim, fragments.Replicated))

    if spread(reduced.warp_dims) > spread(layout.warp_dims):
        return None
    # As the lowering decides: every lane dimension one the reduction collapses (`all_lanes`).
    every_lane = all(isinstance(target, fragments.Replicated) and not isinstance(source, fragments.Replicated)
                     for source, target in zip(layout.lane_dims, reduced.lane_dims, strict=True))
    if every_lane and _redux(primitive, value.dtype, capability):
        return None
    rounds = int(math.log2(spread(reduced.lane_dims) // spread(layout.lane_dims)))
    # A thread's values in and out as its registers hold them (a replicated layout's every copy's).
    given = math.prod(layout.registers_shape(shape)) * layout.vector_length
    kept_values = math.prod(reduced.registers_shape(kept)) * reduced.vector_length
    words = math.prod(reduced.registers_shape(kept)) * math.ceil(
        reduced.vector_length * np.dtype(value.dtype).itemsize / 4)
    return Work(operations=(given - kept_values + rounds * kept_values) * threads,
                shuffles=rounds * words * threads)


def _fp32_on_cuda(outputs: Sequence, target: generation.GpuTarget | None, fp32: bool | None = None) -> bool:
    """Whether an operation of results `outputs` is an fp32 one on a CUDA multiprocessor (`target`, else the
    process's own), whose forms Dew measured (a division's, XLA's special functions'): `_fp32`, on a CUDA
    target."""
    held = target or generation.gpu_target()
    return held.architecture.multiprocessor is not None and _fp32(outputs, fp32)


def _fp32(outputs: Sequence, fp32: bool | None = None) -> bool:
    """Whether an operation of results `outputs` is an fp32 one: by `fp32` where a caller states it (the
    algebra's evidence, whose terms hold no dtype), else by its results' dtypes; fp64's and narrower floats'
    unmeasured. A kernel's own forms are a CUDA kernel's whatever process counts them."""
    return all(aval.dtype == jnp.float32 for aval in outputs) if fp32 is None else fp32



def _operated(primitive, inputs: Sequence, outputs: Sequence) -> Work:
    """An elementwise operation's work, one an output element, a clamp's two (a maximum and a minimum: no
    instruction bounds a value on both sides, and every lowering, XLA's, Mosaic GPU's and Triton's, issues
    both): on the integer units where its operands are integers or predicates (logic, shifts, integer
    arithmetic and comparisons: the ALU's LOP3, SHF, IADD3, ISETP and PLOP3, `Work.integer_operations`; a
    multiply the FMA pipe's IMAD, `Work.integer_multiply_adds`, as a bit form's are, `bits.BitForm.work`),
    else on the fp32 lanes. Its last operand's type is its operands' (a select's arms', its predicate
    first)."""
    count = sum(_elements(aval) for aval in outputs) * (2 if primitive is lax.clamp_p else 1)
    dtype = jnp.dtype(inputs[-1].dtype)
    if not (jnp.issubdtype(dtype, jnp.integer) or dtype == jnp.bool_):
        return Work(operations=count)
    if primitive is lax.mul_p:
        return Work(integer_multiply_adds=count)
    return Work(integer_operations=count)


_ARITHMETIC = _OPERATIONS | _REDUCTIONS | SPECIAL_FUNCTIONS | {lax.convert_element_type_p, lax.atan2_p}
"""The primitives a kernel body's count prices by `operation_work`: its elementwise arithmetic, a product
apart (`_Counting.equation`'s, a TPU core's)."""

_PURE = _ARITHMETIC | frozenset({lax.broadcast_in_dim_p, lax.reshape_p, lax.squeeze_p, lax.transpose_p,
                                 lax.bitcast_convert_type_p, gpu_core.layout_cast_p, lax.slice_p,
                                 lax.concatenate_p, lax.rev_p, pallas.multiple_of_p})
"""What computes its outputs of its operands' values alone, nothing read of memory nor of a thread's place:
elementwise arithmetic and a value's elements rearranged, which of static operands is static (`_static`)."""

_EMITTED: "weakref.WeakKeyDictionary[jax_core.Jaxpr, tuple]" = weakref.WeakKeyDictionary()
"""Each counted jaxpr's equations its lowering emits (`_emitted_equations`), found once: a body runs once a
warpgroup and a loop's body once a trial."""


def _emitted_equations(jaxpr: jax_core.Jaxpr) -> tuple:
    """`jaxpr`'s equations but those its lowering drops: a pure one (`_PURE`, of no effect) whose outputs no
    equation it emits reads, nor `jaxpr`'s outputs, transitively, as MLIR's canonicalization and LLVM's
    dead-code elimination drop it (row 14308: a forward's unmasked step formed its queries' and keys' index
    tiles no mask read and a multiply of its logits no one read, which also kept the multiply the exponent
    reads from fusing with its subtraction; M-NA-41's executed SASS holds none of them)."""
    if (found := _EMITTED.get(jaxpr)) is not None:
        return found
    read = {atom for atom in jaxpr.outvars if isinstance(atom, jax_core.Var)}
    kept = []
    for equation in reversed(jaxpr.eqns):
        if (equation.primitive in _PURE and not equation.effects and equation.outvars
                and read.isdisjoint(equation.outvars)):
            continue
        kept.append(equation)
        read.update(atom for atom in equation.invars if isinstance(atom, jax_core.Var))
    found = _EMITTED[jaxpr] = tuple(reversed(kept))
    return found


def _static(equation, given: Sequence[bool]) -> bool:
    """Whether `equation`'s outputs are of the program's constants alone: an iota's (a tile's row and column
    indices), and what a pure operation (`_PURE`) computes of static operands (`given`: literals, and values
    so computed), the masks a tile's indices make among them; a call's, a scope's or a branch's outputs are
    as the body the count runs states them (`_Counting.run`). The GPU's
    compile folds such a value or computes it once outside every loop, so it issues nothing a step: the
    recurrence solve's masks, priced at 6.1M integer operations a GH200 program (FS-4123-INT3, its launch
    integer-bound), compile to about a thousand integer instructions a thread a walk's trip, its moves and
    conversions among them (FS-SOLVE-SASS2), their floor division and its truncating form to one binary
    (M-JS-258, row 4123). A value the count holds concretely of a thread's place or a trip's (a warpgroup's
    index, a step's parity, a scan's carry) is none of them."""
    if equation.primitive in (lax.iota_p, control_flow.platform_index_p):
        # An iota's, and the platform its program's compile chooses for (`_platform_branch`).
        return True
    return equation.primitive in _PURE and bool(given) and all(given)


def operation_work(primitive, inputs: Sequence, outputs: Sequence, params: Mapping,
                   target: generation.GpuTarget | None = None, *, forms: Mapping | None = None,
                   fp32: bool | None = None) -> Work:
    """What one equation of `primitive` computes over operands and results of the avals `inputs` and
    `outputs` (each its shape and dtype), with `params`, on `target` (the process's own, or the one it
    assumes, where None: `generation.gpu_target`): the one rule the counter prices a kernel body's
    elementwise arithmetic by (`emitted`) and the algebra a term (`dew.algebra.cost.work`). An elementwise
    operation's work (`_operated`); a reduction's one operation an input element; a special function's
    exponentials and a conversion's conversions, one an output element; a product's `2 m n k`, its output's
    elements over its contracted ones, in the mode and passes XLA multiplies it in on `target`
    (`product.product_mode`: on a TPU, an fp32 product's bfloat16 passes); what moves and computes nothing
    nothing (`_FREE`: a layout change, a barrier); any other primitive's output elements unpriced
    (`Work.unpriced_operations`). With `forms` (a kernel's: `APPROXIMATE_FORMS`, `ACCURATE_FORMS`), a special
    function issues its form an output element, one with none unpriced; without, an fp32 one on a CUDA
    target XLA's own (`XLA_FORMS`, M-FS-78), any other one exponential an element. An fp32 division on a
    CUDA target issues its kernel's form (`MOSAIC_DIVISION`), XLA's own `div.rn.f32`'s (`IEEE_DIVISION`,
    M-FS-77); other widths' and a TPU's, unmeasured, an operation an element. A correctly rounded one issues
    its native form where a kernel's forms state one (a Triton kernel's, `TRITON_FORMS`), else the software
    division it lowers to (XLA's and Mosaic GPU's, `division.software_divide`), counted as a
    kernel's body is, through its calls (row 12886). An integer power issues its repeated squaring's
    multiplies, a negative one beside the division of one by them (row 12948). A kernel's fp32 erf and atan2
    issue the polynomials its forms state (`POLYNOMIAL_FORMS`); another's erf one operation and atan2
    unpriced, unmeasured (an fp64 one lowers to libdevice's own). Whether an operation is fp32 its results'
    dtypes say, or `fp32` where a caller states it (the algebra's terms hold no dtype)."""
    if primitive is division.correctly_rounded_divide_p:
        if (native := (forms or {}).get(primitive)) is not None:
            return repeated(native, sum(_elements(aval) for aval in outputs))
        kind = next((name for name, table in _KERNEL_FORMS.items() if forms == table), None)
        return _software_division(tuple((tuple(aval.shape), np.dtype(aval.dtype)) for aval in inputs),
                                  target or generation.gpu_target(), kind)
    if primitive is lax.div_p and _fp32_on_cuda(outputs, target, fp32) and (
            (form := IEEE_DIVISION if forms is None else forms.get(primitive)) is not None):
        return repeated(form, sum(_elements(aval) for aval in outputs))
    if primitive is lax.integer_pow_p:
        # Repeated squaring's multiplies, as jax lowers it, and a negative power's reciprocal of them.
        power = abs(params["y"])
        squared = _operated(lax.mul_p, inputs, outputs)
        squarings = repeated(squared, max(power.bit_length() + power.bit_count() - 2, 0))
        return squarings if params["y"] >= 0 else squarings + operation_work(
            lax.div_p, [*inputs, *inputs], outputs, {}, target, forms=forms, fp32=fp32)
    if (primitive in POLYNOMIAL_FORMS and (form := (forms or {}).get(primitive)) is not None
            and _fp32(outputs, fp32)):
        return repeated(form, sum(_elements(aval) for aval in outputs))
    if primitive in _OPERATIONS:
        return _operated(primitive, inputs, outputs)
    if primitive in _REDUCTIONS:
        return Work(operations=_elements(inputs[0]))
    if primitive in SPECIAL_FUNCTIONS:
        elements = sum(_elements(aval) for aval in outputs)
        if forms is None:
            measured = XLA_FORMS.get(primitive) if _fp32_on_cuda(outputs, target, fp32) else None
            return Work(exponentials=elements) if measured is None else repeated(measured, elements)
        form = forms.get(primitive)
        return Work(unpriced_operations=elements) if form is None else repeated(form, elements)
    if primitive is lax.convert_element_type_p:
        elements = sum(_elements(aval) for aval in outputs)
        # Its target the dtype it names (`new_dtype`), which the algebra's terms, every value priced at fp32
        # (`cost.VALUE`), state where their avals do not.
        source, made = np.dtype(inputs[0].dtype), np.dtype(params.get("new_dtype") or outputs[0].dtype)
        if source == made:
            # Its own dtype (a weak type made strong): no instruction (FS-CONV-SASS2's fp32 to fp32).
            return Work()
        if forms in _KERNEL_FORMS.values():
            form = CONVERSION_FORMS.get((source, made))
            if form is not None:
                return repeated(form, elements)
        return Work(conversions=elements)
    if primitive is lax.dot_general_p:
        (contracted, _), _ = params["dimension_numbers"]
        lhs, rhs = inputs[:2]
        field, passes = product_mode(params.get("precision"), lhs.dtype, rhs.dtype,
                                     target or generation.gpu_target())
        flops = 2 * _elements(outputs[0]) * math.prod(lhs.shape[dimension] for dimension in contracted)
        return multiplied(field, flops * passes)
    if primitive in _FREE:
        return Work()
    return Work(unpriced_operations=sum(_elements(aval) for aval in outputs))


def _then(first: Work, then: Work) -> Work:
    """`first`'s work followed by `then`'s on one warpgroup: their units' sum, their paths followed
    (`cost.followed`)."""
    return dataclasses.replace(first + then, chains=followed(first.chains, then.chains))


def _shared(arms: Sequence[Work], issued: float) -> Work:
    """A conditional's arms on whether a consumer's share issues its products (`_ISSUED`: the idle arm, the
    issuing one), each at its share of the walk's steps, `issued` the issuing one's (`Stated.issued`): their
    work's mean over the steps; their span and paths the most of either's, as a program whose every share
    issues walks them (`most`)."""
    idle, issuing = arms
    envelope = most(arms)
    mean = repeated(idle, 1 - issued) + repeated(issuing, issued)
    return dataclasses.replace(mean, span=envelope.span, chains=envelope.chains)


def built_with(cost: pl.CostEstimate | Stated | None) -> pl.CostEstimate | None:
    """The estimate a launch of `cost` is built with: its own, or none where its emission counts it
    (`costed`)."""
    return None if isinstance(cost, Stated) else cost


def costed(launch: Callable, cost: pl.CostEstimate | Stated | None) -> Callable:
    """`launch` (a family's, `mosaic.Family.kernel`, built `built_with` its `cost`), its kernel's cost (its
    `pallas_call`'s `cost_estimate`, which XLA and Dew's FLOP count read) counted from its emission where
    the launch states its walk (`Stated`): traced once, its kernel's estimate filled (`_filled`), then bound
    as traced. Any other cost is the launch's own."""
    if not isinstance(cost, Stated):
        return launch

    @functools.wraps(launch)
    def counted(*operands):
        traced, shape = jax.make_jaxpr(launch, return_shape=True)(*operands)
        filled = _filled(traced, cost)
        return jax.tree.unflatten(jax.tree.structure(shape),
                                  jax_core.eval_jaxpr(filled, filled.consts, *jax.tree.leaves(operands)))

    return counted


def _filled(jaxpr: jax_core.Jaxpr, stated: Stated) -> jax_core.Jaxpr:
    """`jaxpr` with its kernel's estimate counted (`_estimate`), the calls holding it (a custom batching
    rule's, `plgpu.kernel`'s) rewritten around it."""
    def rewritten(equation):
        if equation.primitive in (mpmd.mpmd_map_p, pallas_call.pallas_call_p):
            launched = _LAUNCHED[_body(equation)] = _counted_once(equation, stated)
            work = launched.work
            return equation.replace(params={**equation.params, "cost_estimate": _estimate(work)})
        return equation.replace(params={name: _filled(value, stated) if isinstance(value, jax_core.Jaxpr)
                                        else value for name, value in equation.params.items()})

    return jaxpr.replace(eqns=[rewritten(equation) for equation in jaxpr.eqns])


def _counted_once(kernel, stated: Stated) -> "Launched":
    """A kernel equation's count (`_launched`), once a process for what it reads (`_count_key`): every later
    trace of the same kernel (a planner's candidates, a step traced again past a refusal or for its compile)
    reads it (`_COUNTED`), a trace counting it meanwhile on another thread (a replay's) waited for rather than
    counted again; a count within a count (an emitter tracing a launch) counted on its own, waiting on none,
    so no thread waits on the count it is taking. A kernel `_count_key` cannot key counted afresh."""
    forms, buffers = _effective_forms(kernel), _buffers(kernel)
    key = _count_key(kernel, stated, forms, buffers)
    if key is None or _COUNTING_HERE.get():
        return _launched(kernel, stated, forms, buffers)
    with _COUNTING:
        if (found := _COUNTED.get(key)) is not None:
            _COUNTED.move_to_end(key)
            return found
        counting = _IN_FLIGHT.get(key)
        if owned := counting is None:
            counting = _IN_FLIGHT[key] = concurrent.futures.Future()
    if not owned:
        # Another trace's count of it, or none where that count raised: then its own, which raises alike.
        found = counting.result()
        return _launched(kernel, stated, forms, buffers) if found is None else found
    settled: Launched | None = None
    token = _COUNTING_HERE.set(True)
    try:
        return (settled := _launched(kernel, stated, forms, buffers))
    finally:
        _COUNTING_HERE.reset(token)
        with _COUNTING:
            del _IN_FLIGHT[key]
            if settled is not None:
                _COUNTED[key] = settled
                while len(_COUNTED) > _COUNTED_MOST:
                    _COUNTED.popitem(last=False)
        counting.set_result(settled)


def _count_key(kernel, stated: Stated, forms: Mapping | None, buffers: Mapping) -> Hashable | None:
    """What a kernel equation's count reads (`_launched`): its kernel by the name `report.named` gave it in
    this process (`report.named_here`: its launch's identity, the config its emission reads and its form,
    the one name a kernel's module goes by, which the lowering cache and Mosaic's compile key it by too and
    `report.kernel_bodies` refuses two bodies of), the launch's buffers its operands view (`_buffers`, whole
    and aliased), its grid, cluster, threads and their axis, its special functions' forms
    (`_effective_forms`),
    the platform, the architecture and the target it counts for (`generation.lowering_platform`,
    `lowering_capability`, `gpu_target`, `interpreted_target`), whether it interprets, and its launch's
    statement; None for a kernel no launch named here (a body's structure, which would name every kernel, is
    an object no fresh trace shares: keyed on it, a delta-scanned plan's 182 counts all missed and took 27 s
    more) or a statement holding a traced value."""
    if kernel.primitive is mpmd.mpmd_map_p:
        (mesh,) = kernel.params["meshes"]
        name, threads = mesh.kernel_name, (mesh.num_threads, mesh.thread_name)
    else:
        name, threads = kernel.params["name"], None
    if not isinstance(name, str) or not report.named_here(name):
        return None
    if any(isinstance(leaf, jax_core.Tracer) for leaf in jax.tree.leaves(dataclasses.astuple(stated))):
        # A statement a trace holds (a ragged walk's steps) is its trace's own.
        return None
    return (name, kernel.primitive.name, tuple(var.aval for var in _body(kernel).invars),
            tuple(buffers.items()), _grid(kernel), tuple(_cluster(kernel).items()), threads,
            next((kind for kind, table in _FORMS_BY_KIND.items() if forms is table), None),
            generation.lowering_platform(), generation.lowering_capability(),
            generation.gpu_target().generation, generation.interpreted_target().generation,
            launches.interpreting(), stated)


def _effective_forms(kernel) -> Mapping | None:
    """The special functions' forms a kernel's count reads (`forms_of` its compiler parameters): a Mosaic GPU
    kernel stating no compiler parameters its defaults' (accurate forms)."""
    forms = forms_of(kernel.params["compiler_params"])
    if forms is None and kernel.primitive is mpmd.mpmd_map_p and isinstance(
            kernel.params["meshes"][0], gpu_core.Mesh | gpu_core.WarpMesh):
        return ACCURATE_FORMS
    return forms


def launch_programs(kernel) -> int:
    """The programs launched by `kernel` (`mpmd_map` or `pallas_call`), each a multiprocessor's: its grid's
    product, a core map's each cluster's CTAs (`_cluster`; its grid's clusters, as Mosaic GPU launches them,
    the CUDA grid its grid times its cluster)."""
    return math.prod(_grid(kernel)) * math.prod(_cluster(kernel).values())


def _grid(kernel) -> tuple[int, ...]:
    """A kernel equation's grid: a core map's (its clusters), a `pallas_call`'s."""
    if kernel.primitive is mpmd.mpmd_map_p:
        (mesh,) = kernel.params["meshes"]
        return tuple(mesh.grid)
    return tuple(kernel.params["grid_mapping"].grid)


def _cluster(kernel) -> dict[str, int]:
    """A kernel equation's cluster, its CTAs along each of its axes by name (a core map's); none for a
    `pallas_call`."""
    if kernel.primitive is not mpmd.mpmd_map_p:
        return {}
    (mesh,) = kernel.params["meshes"]
    return dict(zip(mesh.cluster_names, mesh.cluster, strict=True))


def _buffers(kernel) -> dict[int, tuple[int, jax_core.AbstractValue]]:
    """Each input of a kernel equation's body that is a buffer of the launch's, by its place: the buffer it
    is (its place, an output's aliased to an input its input's, `input_output_aliases`) and its whole aval. A
    core map's every input whole (`plgpu.kernel` allocates its scratch in its body); a pallas_call's index
    operands, then its blocks' arrays whole (`BlockMapping.array_aval`: a program's block is a view of its
    array), its scratch none (the review of k01-86: a blocked call's views priced its blocks)."""
    body = _body(kernel)
    if kernel.primitive is mpmd.mpmd_map_p:
        return {at: (at, var.aval) for at, var in enumerate(body.invars)}
    mapping = kernel.params["grid_mapping"]
    index = mapping.num_index_operands
    aliased = {index + mapping.num_inputs + output: given
               for given, output in kernel.params["input_output_aliases"]}
    held = {at: (at, body.invars[at].aval) for at in range(index)}
    for at, block in enumerate(mapping.block_mappings, start=index):
        held[at] = (aliased.get(at, at), block.array_aval)
    return held


def launch_work(kernel, stated: Stated) -> Work:
    """A kernel equation's work from its body's emission, a launch's: each unit's, a step's `stated.steps`
    times and the rest each program's (`Emitted.issued`), the work under a consumer's share's issue at the
    share of the steps that issue (`Stated.issued`), its compulsory bytes its device's (those it states,
    else each buffer it touches once) and the bytes its copies read past each buffer's whole its L2's
    (`Work.l2_bytes`), its span the steps its longest program walks (`Stated.longest`, else their mean), and
    one kernel. Its cost estimate's (`_estimate`)
    and a step's price (`work_of`, `attention_decode.priced_step`) alike."""
    return _counted_once(kernel, stated)[0]


def _launched(kernel, stated: Stated, forms: Mapping | None, buffers: Mapping) -> "Launched":
    """`launch_work`'s work, and the warps a program's issue spreads over (`warps_of`), its special functions'
    `forms` (`_effective_forms`) and the launch's `buffers` its body views (`_buffers`)."""
    body = _body(kernel)
    # The share of its walk's steps whose consumer's share issues its products, each where it states none.
    share = 1.0 if stated.issued is None or not stated.steps else stated.issued / stated.steps
    if kernel.primitive is mpmd.mpmd_map_p:
        (mesh,) = kernel.params["meshes"]
        counted = emitted(body, mesh.num_threads or 1, mesh.thread_name, forms=forms, issued=share,
                          cluster=_cluster(kernel), segments=stated.segments)
    else:
        counted = emitted(body, 1, None, forms=forms, issued=share, segments=stated.segments)
    # Its programs as its count's: a cluster's CTAs one program of the count (`Emitted.ctas`), each CTA a
    # multiprocessor's program (`launch_programs`).
    programs = math.prod(_grid(kernel))

    def issued(field: str) -> float:
        return counted.issued(lambda work: getattr(work, field), stated.steps, programs, stated.tiles)

    # The steps on its critical path: its longest program's walk where it states one, else their mean, a
    # CTA's.
    walked = stated.steps / (programs * counted.ctas) if stated.longest is None else stated.longest
    # Its buffers its body touches, each once, an output aliased to an input the input's.
    touched = {buffers[at][0]: buffers[at][1] for at in counted.touched if at in buffers}
    # Its compulsory bytes: those it states (a buffer it reads a part of, a laid recurrence's), else each
    # buffer its body touches whole, once (audit C3, row 14238: a backward stating its arrays left the row
    # statistics its body reads unpriced).
    compulsory = stored(*touched.values()) if stated.bytes_accessed is None else stated.bytes_accessed
    # Its copies' reads of each buffer past the buffer's whole, read again from the L2 (row 14180: a tile's
    # repeated reads of an operand other programs read): at most its rereads, a first read no reread (an
    # operand's, an output's read back) nor a store or a reduction, and one buffer's rereads hiding no other's
    # reads (row 14209; Train 1520's review, F3: a buffer read in part, or in tiles no statement counts). Its
    # tiles' reads where it states the tiles its programs visit, none where not: a program may visit none.
    reads: dict[int, float] = collections.defaultdict(float)
    for at in counted.touched & buffers.keys():
        reads[buffers[at][0]] += counted.read(at, stated.steps, programs, stated.tiles or 0)
    rereads = sum(max(0.0, read - stored(touched[buffer])) for buffer, read in reads.items())
    # The tiles on its critical path: its programs' mean share, one where it states none.
    visited = 1 if stated.tiles is None else stated.tiles / programs
    # Its reads by buffer spent on its L2 bytes, none carried past the launch.
    work = Work(**{unit: issued(unit) for unit in ISSUED_UNITS if unit != "issue_excess"},
                device_bytes=compulsory, l2_bytes=rereads, device_reads=(),
                span=walked, kernels=1, chains=counted.paths(walked, visited))
    # Its walking roles' issue slots, the most one of them issues a step (`Work.issue_excess`).
    issuing = counted.issued(issue_slots, stated.steps, programs, stated.tiles)
    # A Mosaic GPU program's warps: a core map's (`plgpu.kernel`) or a call compiled with Mosaic GPU's
    # parameters (`forms_of`); another backend's unknown.
    mosaic = kernel.primitive is mpmd.mpmd_map_p or forms in _KERNEL_FORMS.values()
    return Launched(dataclasses.replace(work, issue_excess=max(0.0, issue_slots(work) - issuing)),
                    _warps(counted) if mosaic else 0.0, counted.live)


def _warps(counted: Emitted) -> float:
    """The warps a Mosaic GPU program's issue spreads over, from the population its issue slots count
    (`Emitted.issued`: the busiest walking warpgroup's step, the steps they walk together): each warpgroup
    whose step is of the busiest's scale (at least half its issue slots) its four, weighted by its share of
    the busiest's, a step of its walk's where any walks, else outside it. A warpgroup issuing a sliver of
    them (a producer's copies) hides no interval the slots count (the review of lane/toolkit 61dd3c7d2). A
    program is a CTA's: a cluster's warpgroups (`Emitted.ctas`) its CTAs' together."""
    stepped = [step for step in counted.stepped if step is not None]
    slots = ([issue_slots(step) for step in stepped] if stepped
             else [issue_slots(role.fixed + role.tiled) for role in counted.roles])
    busiest = max(slots, default=0.0)
    if busiest <= 0:
        return 0.0
    return 4 * sum(each for each in slots if 2 * each >= busiest) / busiest / counted.ctas


def _estimate(work: Work) -> pl.CostEstimate:
    """A kernel's cost estimate from its launch's work (`launch_work`): its tensor work (every precision's
    FLOPs), its exponentials and the bytes it states, each the nearest whole count (a share's work at a
    fraction of its steps no binary fraction states, `Stated.issued`, a hair under its whole: truncated,
    a unit short, the review of row 14227's GEMM head)."""
    return pl.CostEstimate(flops=round(work.flops + work.tf32_flops + work.fp8_flops),
                           transcendentals=round(work.exponentials), bytes_accessed=round(work.device_bytes))


class Launched(NamedTuple):
    """A costed launch as its emission counted it once: its work (`launch_work`), the warps its programs
    issue over (`_warps`) and its warpgroups' live registers (`live`)."""

    work: Work
    warps: float
    live: tuple[int, ...] = ()
    """Each warpgroup's most registers a thread holds its values in at once (`Emitted.live`)."""


_LAUNCHED: "weakref.WeakKeyDictionary[jax_core.Jaxpr, Launched]" = weakref.WeakKeyDictionary()
"""Each costed launch's count (`Launched`) by its kernel's body, as `_filled` counted it: a program a
launch's lowering cache holds (`tuning.lowered_once`) answers with the body it traced once."""

_COUNTED: "collections.OrderedDict[Hashable, Launched]" = collections.OrderedDict()
"""Each launch-named kernel's count by what it reads (`_count_key`), shared by every trace of the kernel in a
process (`_counted_once`), the least recently read past `_COUNTED_MOST` dropped: a planner tracing a step's
candidates counted their same launches afresh each trace (row 5556: 176 counts took 60 s of a delta-scanned
plan's 868 s and 109 took 59 s of a step-memory case's 213 s, ub9-prof3 at 29c42f3dc)."""
_COUNTED_MOST = 4096
_COUNTING = threading.Lock()
"""`_COUNTED`'s and `_IN_FLIGHT`'s guard: traces on several threads read and fill them."""
_COUNTING_HERE: contextvars.ContextVar[bool] = contextvars.ContextVar("counting_here", default=False)
"""Whether a count is being taken in this context (`_counted_once`): a count within it waits on none."""
_IN_FLIGHT: "dict[Hashable, concurrent.futures.Future]" = {}
"""Each count a trace is taking (`_counted_once`), by its key, the count it settles to (None where it
raised), which another trace of the kernel meanwhile waits for."""


def forms_of(compiler_params) -> Mapping | None:
    """The special functions' forms a kernel compiled with `compiler_params` lowers them to (a kernel
    equation's own, `launch_work`; a launch's family's, `Family.compiled_with`): a Mosaic GPU kernel's
    approximate forms where they ask `approx_math`, its accurate ones elsewhere; a Pallas Triton kernel's its
    own (`TRITON_FORMS`), read from the parameters it binds (a `CompilerParams` instance or a mapping of
    one); None for another backend's (a Mosaic TPU kernel), counted by `operation_work`'s one rule."""
    held = compiler_params
    if isinstance(compiler_params, Mapping):
        held = compiler_params.get("mosaic_gpu") or compiler_params.get("triton")
    if isinstance(held, triton_core.CompilerParams):
        return TRITON_FORMS
    if not isinstance(held, gpu_core.CompilerParams):
        return None
    return APPROXIMATE_FORMS if held.approx_math else ACCURATE_FORMS


def _body(kernel) -> jax_core.Jaxpr:
    """A kernel equation's body: its `mpmd_map`'s one jaxpr or its `pallas_call`'s."""
    return kernel.params["jaxprs"][0] if kernel.primitive is mpmd.mpmd_map_p else kernel.params["jaxpr"]


def warps_of(kernel) -> float | None:
    """The warps a kernel equation's programs issue over as its costed launch counted them (`_warps`: a
    Mosaic GPU program's; 0 for another backend's), None where no costed launch counted it."""
    launched = _LAUNCHED.get(_body(kernel))
    return None if launched is None else launched.warps


def resident_of(kernel) -> int:
    """The programs a multiprocessor holds of a kernel equation's launch as its plan compiled it: its Mosaic
    GPU parameters' `min_blocks_per_sm` (`mosaic.compiler_params`' `resident`), one where it states none."""
    params = kernel.params.get("compiler_params")
    held = params.get("mosaic_gpu") if isinstance(params, Mapping) else params
    if not isinstance(held, gpu_core.CompilerParams):
        return 1
    return max(1, held.min_blocks_per_sm)


def held_of(kernel, target: generation.GpuTarget) -> int | None:
    """The programs a multiprocessor of `target` can hold at once of a Mosaic GPU launch as its plan compiled
    it, by its registers, blocks and threads: as many as its register file holds at the most registers its
    compile lets a thread take (its `min_blocks_per_sm` programs' share, at most a thread's 255,
    `resources.thread_share`), at least those, within the blocks and threads a multiprocessor holds
    (`Multiprocessor.resident_blocks`, `resident_threads`); None for another backend's launch. A launch whose
    roles raise their registers (setmaxnreg) takes its residency's share whole (`resources.RAISES_HONORED`),
    so it holds its `min_blocks_per_sm` alone; one of few threads holds more however many registers its
    compile takes (an A100's 128-thread forward, two at 255 registers a thread). It reads no shared memory,
    which a caller's plan bounds (`resident_at`)."""
    if kernel.primitive is not mpmd.mpmd_map_p:
        return None
    (mesh,) = kernel.params["meshes"]
    threads = (mesh.num_threads or 1) * resources.THREADS
    floor = resident_of(kernel)
    with generation.as_target(target):
        held = resources.facts()
        registers = held.registers // (resources.thread_share(threads, floor) * threads)
        return max(floor, min(registers, held.resident_blocks, held.resident_threads // threads))


def resident_at(kernel, planned: int, target: generation.GpuTarget) -> int:
    """The programs a multiprocessor of `target` runs at once of a kernel equation's launch its plan holds
    `planned` of: at most those its compile can hold (`held_of`), where it compiled for fewer (no
    attention launch states its plan's residency, row 14308: an H100's d64 forward at 64 x 64, planned at
    two, compiled 107 to 168 registers a thread over 384 threads, one); `planned` for another backend's."""
    held = held_of(kernel, target)
    return planned if held is None else max(1, min(planned, held))


def launched_kernels(jaxpr: jax_core.Jaxpr) -> list[tuple[jax_core.JaxprEqn, Launched]] | None:
    """A traced program's native launches in sequence, through the calls it makes (`_expanded`), each with
    its costed launch (`Launched`: its work and warps as its emission counted them): the one discovery a
    planner prices a program's launches by (attention's `price_config`s, each by `cost.launch_seconds`).
    None where any launch's work its emission does not count, or a launch lies under a loop or a branch,
    whose trips or taken arm no sequence states (the review of lane/toolkit 61dd3c7d2): its price unknown,
    never 0."""
    found = []
    for equation in jaxpr.eqns:
        if equation.primitive in programs.NATIVE_KERNELS:
            if (launched := _LAUNCHED.get(_body(equation))) is None:
                return None
            found.append((equation, launched))
        elif (expanded := _expanded(equation)) is not None:
            if (called := launched_kernels(expanded[0])) is None:
                return None
            found += called
        elif any(inner.primitive in programs.NATIVE_KERNELS for inner in programs.equations(jaxpr.replace(
                eqns=[equation]))):
            return None
    return found


def work_of(kernel) -> Work | None:
    """A kernel equation's work as its costed launch counted it (`launch_work`), None where no costed launch
    counted it (a launch whose cost its emission does not count, `costed`)."""
    launched = _LAUNCHED.get(_body(kernel))
    return None if launched is None else launched.work
