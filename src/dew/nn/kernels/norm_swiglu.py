"""Row RMSNorm, its residual seam, its gated form and a hyper-connection's collapsed read before it, with
their selectors and bindings, whose launches are Rime's (`rime.row_norm_fwd`, `rime.row_norm_bwd`,
`rime.mhc_collapsed_norm`); and the selectors and bindings of SwiGLU, the softmax Sinkhorn and a cross-pass
memory's blend, whose launches are Rime's too (`rime.swiglu`, `rime.sinkhorn`, `rime.mhc_stream_mix`).

The norm's launches follow linkedin/Liger-Kernel's ops/rms_norm.py and ops/fused_add_rms_norm.py: save only a
row's mean square and accumulate weight gradients per program. The gated norm is Qwen3-Next's output norm
(fla's FusedRMSNormGated computes the same function). The norm owns a pre-norm block's seam
(`stream_rms_norm`): its forward reads the stream and the branch once and writes their sum beside the norm,
and its reverse adds the stream's own cotangent to the norm's in the one pass; XLA had fused the stream's
gradient into its own reverse fusion apart from the norm's (a Qwen3.5-0.8B full fine-tune's, bf16, an A100).

A packed projection's `[..., 2, H]` output takes Rime's SwiGLU launch in its layout (`packed_swiglu`), which
reads both halves and writes their gradient where the projection put them, so a joined gate and up GEMM costs
no copy.

Dew's portable rounded_to also rounds cotangents. These fused VJPs instead use Liger's numerical contract:
fp32 intermediate gradients and one cast at each gradient output, the stream's cotangent included. Forwards
retain the model's cast sites, including cast-before-scale RMSNorm and SiLU rounded before the up product, and
the seam's sum rounds as the block's own add does. RMSNorm's weight gradient reads that forward's rounded
activation; SwiGLU's backward recomputes SiLU in fp32, as Liger does.
"""
import dataclasses
import functools
import math
from collections.abc import Callable
from typing import ClassVar, NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray
from jax.custom_derivatives import SymbolicZero
from jax.experimental import pallas as pl
from jax.extend import core

from dew._rime import rows_dispatch as _rime_rows
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.derivatives import LogicalShape, Realization, Statement, bind, with_gradients_formed
from dew.nn.kernels import launches

from .. import programs
from ..precision import EXACT_FLOAT32, rms_weighted, rounded_to
from ..sharding import (
    automatic_axes,
    excess_axes,
    explicit_spec,
    manual_map,
    on_shards,
    reduced_by,
    spec_partitions,
    summed_to,
    typed_mesh,
    widened_whole,
)
from . import generation, tuning
from .generation import INHERENT, Choice
from .row_maps import shard_spec, whole_rows
from .selection import Kernel, Op, Requirement, select
from .templates import layout

DTYPES = (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))


def _selected[C](op: Op[C], case: C, implementation: str) -> str:
    """The kernel `op` runs for `case`, reported as the target's route (`selection.select`): the one a
    per-call `implementation` names, as the call's preference, a refused one handing the call to XLA
    with its refusal; for 'auto', the one `chosen` names, else the target's preference."""
    named(op, implementation)
    preference = {'auto': (), 'xla': ('xla',)}.get(implementation, (implementation, 'xla'))
    return select(op, case, preference=preference).kernel


def named(op: Op, implementation: str) -> str:
    """`implementation`, refused unless it names one of `op`'s own kernels or 'auto': a SwiGLU's kernels are
    Rime's and XLA's, a norm's Pallas's too (its collapsed read's, `FUSED_NORM`)."""
    names = ('auto', *(kernel.name for kernel in op.kernels))
    if implementation not in names:
        raise ValueError(f"implementation must be one of {names}, got {implementation!r}")
    return implementation


def _within_fp32(dtype) -> bool:
    """Whether a dtype's accuracy is no finer than fp32's, which the kernels compute in; a dtype that
    is no float falls to the `dtype` requirement."""
    return not jnp.issubdtype(dtype, jnp.floating) or jnp.finfo(dtype).bits <= 32


class _Typed(Protocol):
    """A case that names every dtype its call reads and writes."""

    @property
    def dtypes(self) -> tuple[np.dtype, ...]: ...


def _dtype_requirements[C: _Typed](name: str, case_type: type[C]) -> tuple[Requirement[C], ...]:
    """What the norm and SwiGLU kernels need of every dtype a call of `case_type` reads and writes (its
    `dtypes`): none wider than fp32, whose accuracy the kernels compute at, and none but fp32, bf16 and
    fp16, the floats they compute (widening each load to fp32 and rounding each store)."""
    return (
        Requirement[C]('precision', lambda case: all(_within_fp32(dtype) for dtype in case.dtypes),
                    lambda case: f"{name} reads or writes {', '.join(map(str, case.dtypes))}; the kernel "
                                 "computes in fp32, which a wider dtype's accuracy needs more than",
                    row=INHERENT),
        Requirement[C]('dtype', lambda case: all(dtype in DTYPES for dtype in case.dtypes),
                    lambda case: f"{name} reads or writes {', '.join(map(str, case.dtypes))}; the kernel "
                                 "computes float32, bfloat16 and float16 alone", row=INHERENT),
    )


def rows_placed(operands, spec: jax.sharding.PartitionSpec | None) -> bool:
    """Whether the kernel can run on its `operands`' shards: on a split mesh `spec` places them (`shard_spec`
    or `_packed_specs`), each map's shard its whole rows however the mesh splits them (`whole_rows`). Its mesh
    the context's, else the one its first operand's type places it on (`sharding.typed_mesh`), as its launch
    maps it (row 17924)."""
    with typed_mesh(operands[0]):
        return not automatic_axes() or spec is not None


def _packed_specs(axes, gate_up) -> tuple[jax.sharding.PartitionSpec, jax.sharding.PartitionSpec] | None:
    """`(in_spec, out_spec)` for `packed_swiglu` (`[..., 2, H]` -> `[..., H]`) on a split mesh from
    `gate_up`'s explicit sharding or logical `axes` (`shard_spec`), each dimension's Explicit axes and the
    Auto ones `axes` name together as an unpacked SwiGLU's are (`whole_rows` of no whole dimension: a
    logical spec naming its features' Auto axis alone gathered the batch its type splits, row 17935), each
    its `reduced` axes (`sharding.reduced_by`, row 17929), or None if unplaced, rank < 2, or an Explicit
    axis splits the pair axis `-2` (row 822): a caller of the kernel's own whose pair a mesh axis splits,
    as the gated product makes it whole before either product reads it (`dew.nn.sharding.whole_along`, row
    12224). Logical axes never split the pair: `packed_axes` names none there."""
    if gate_up.ndim < 2:
        return None
    placed = explicit_spec(gate_up)
    if placed is not None and spec_partitions(placed.spec, gate_up.ndim)[-2] is not None:
        return None
    spec = shard_spec(_parted_axes(axes), gate_up)
    if spec is None:
        return None
    entries = spec_partitions(spec, gate_up.ndim)
    place = functools.partial(jax.sharding.PartitionSpec, reduced=reduced_by(gate_up))
    return place(*entries), place(*entries[:-2], entries[-1])


def _per_shard[T](local: Callable[..., T], axes, operands, replicated, whole: int = 0, kept: int | None = None
                  ) -> T:
    """`local(*operands)` as it runs: whole where no mesh axis splits, else on each shard (`on_shards`) of
    whole rows, the first operand's last `whole` dimensions whole on every device (`whole_rows`), the others
    placed as its rows and those marked `replicated` (a norm's weight) whole on every shard, widened
    (`sharding.widened_whole`), so the weight's gradient sums over the shards before it is rounded to its own
    dtype. Every
    output takes the first operand's place, an Explicit one's as it was given; with `kept`, each keeps only
    the last `kept` of the first's whole dimensions (a collapsed read's features of its streams'). Its map on
    the context's mesh, else on the one its first operand's type places it on (`sharding.typed_mesh`, row
    17924); its rows and outputs `reduced` as its rows' types all are, on the map and placed back alike
    (`sharding.reduced_by`, rows 17929 and 17979), its public dispatch taking partial sums
    (`sharding.sums_first`)."""
    with typed_mesh(operands[0]):
        if not automatic_axes():
            return local(*operands)
        first, entries, placed = whole_rows(operands[0], axes, whole)
        kept = whole if kept is None else kept
        weights = {index for index, replicated in enumerate(replicated) if replicated}
        reduced = reduced_by(*(operand for index, operand in enumerate(operands) if index not in weights))

        def kept_spec(dims: int) -> jax.sharding.PartitionSpec:
            return jax.sharding.PartitionSpec(*entries, *(None,) * dims, reduced=reduced)

        outputs = on_shards(local, kept_spec(whole),
                            tuple(widened_whole(operand) if index in weights else operand
                                  for index, operand in enumerate((first, *operands[1:]))), weights,
                            out_specs=kept_spec(kept))
        if placed is None:
            return outputs
        given = spec_partitions(placed.spec, first.ndim)

        def back(dims: int) -> jax.sharding.NamedSharding:
            return jax.sharding.NamedSharding(placed.mesh, jax.sharding.PartitionSpec(
                *given[:first.ndim - whole], *given[first.ndim - dims:], reduced=reduced))

        return jax.tree.map(lambda each: jax.sharding.reshard(each, back(kept)), outputs)


def _norm_whole(x, scale, inject) -> int:
    """The last dimensions of a norm's rows `x` each shard holds whole (`_per_shard`'s `whole`): its
    features; a periodic weight's rows too, each period of rows whole on a shard, its residues the weight's
    rows; an injected branch's groups, each shard's branch a row of its whole groups."""
    return 2 if inject is not None else 1 if scale is None else max(1, scale.ndim)


@dataclasses.dataclass(frozen=True)
class NormCase:
    """A norm call as the norm selector reads it (`NORM`): the `dtypes` it reads and writes (its input,
    its output, its weight's and its gate's where it has them) and whether it is `empty` (no rows or no
    feature axis); whether its weight is a vector over the features (`scale_fits`), a
    residual branch is the input's shape and adds in its dtype (`branch_fits`) and a gate its shape
    (`gate_fits`), and its operands' mesh placement fits (`placed`); whether its statistics are fp32's, a
    gated norm's `activation` (None for a plain one), and the launch Rime's planner is asked for
    (`rime_desc`: its dtypes, form, activation after it and supplied total; None for one it takes no rows
    of); every gated form (`GATED_FORMS`) the kernels take alike."""
    dtypes: tuple[np.dtype, ...]
    empty: bool
    scale_fits: bool
    branch_fits: bool
    gate_fits: bool
    placed: bool
    fp32_statistics: bool
    activation: str | None
    rime_desc: _rime_rows.RowNormDesc | None = None
    collapsed: bool = False
    """Whether its rows are a hyper-connection's streams it reads collapsed (`collapsed_rms_norm`)."""
    activated: bool = False
    """Whether an activation the Pallas collapsed launch does not apply follows a collapsed read's norm (none
    `elementwise`)."""
    untranslated: str | None = None
    """Why Rime's element programs state no program of the activation after the norm
    (`rows_dispatch.epilogue_programs`), the whole norm then XLA's; None where they state one, or it has
    none."""

    @property
    def received(self) -> bool:
        """Whether the fused norm is default for bf16/fp16 rows (`NORM`)."""
        return jnp.dtype(self.dtypes[0]) in RECEIVED


GATED_FORMS = ('gate after', 'gate after, rounded', 'gate first', 'gate first, rounded')
"""A gated norm's forms (`dew.nn.norms.OutputNorm`): its gate after the weighted norm
(Qwen3-Next's) or before the norm (Mamba-2's), its weight wide or after the normalized rows round to the
output's dtype."""


def norm_case(x, scale, dtype, axes, *, branch=None, gate=None, epilogue=None, fp32_statistics=True,
              activation=None, inject=None, supplied_total: bool = False, form: str = 'gate after',
              weight_offset: bool = False, after_cast: bool = False, inverse_rounded: bool = False,
              weight_first: bool = False) -> NormCase:
    """Build `NormCase` for a plain, stream, injected, collapsed, or gated RMSNorm call."""
    return NormCase(
        dtypes=tuple(jnp.dtype(dtype_of) for dtype_of in (x.dtype, dtype, *(
            operand.dtype for operand in (scale, gate) if operand is not None))),
        empty=not x.shape or x.size == 0,
        scale_fits=scale is None or scale.shape == x.shape[-1:] or (scale.ndim == 2 and x.ndim >= 2
                                                                    and scale.shape == x.shape[-2:]),
        # A branch no wider than the stream: its sum the stream's dtype, as an fp32 residual stream and a
        # bf16 block output's (`residual_in_fp32`) is.
        branch_fits=branch is None or (_branch_fits(x, branch, inject) and jnp.result_type(
            x, branch, *(() if inject is None else (inject,))) == x.dtype),
        gate_fits=gate is None or gate.shape == x.shape,
        # Any placement a map runs on whole rows (`_per_shard`, `_norm_whole`).
        placed=rows_placed((x, scale, branch, gate, inject), shard_spec(axes, x)),
        fp32_statistics=fp32_statistics, activation=activation,
        collapsed=branch is None and inject is not None,
        activated=(branch is None and inject is not None and epilogue is not None
                   and not elementwise(epilogue, x.shape)),
        untranslated=None if epilogue is None else _rime_rows.epilogue_programs(epilogue).untranslated,
        rime_desc=_rime_rows.norm_rime_desc(
            x, scale, dtype, branch, gate, epilogue, inject, activation=activation,
            gate_first=form.startswith('gate first'), rounded=form.endswith('rounded'),
            weight_offset=weight_offset, after_cast=after_cast, inverse_rounded=inverse_rounded,
            weight_first=weight_first, has_total=supplied_total))


def _branch_fits(x, branch, inject) -> bool:
    """Whether `branch` joins `x`'s rows as the kernel reads it: of `x`'s shape, or, injected, a row of each
    of its groups of rows (`[..., groups, features]` beside a `[..., features]` branch and `[..., groups]`
    injection)."""
    if inject is None:
        return branch.shape == x.shape
    return x.ndim >= 2 and branch.shape == (*x.shape[:-2], x.shape[-1]) and inject.shape == x.shape[:-1]


NORM_SUPPORTS: tuple[Requirement[NormCase], ...] = (
    Requirement('statistics', lambda case: case.fp32_statistics,
                "input-dtype statistics round each reduction step; the kernel reduces in fp32",
                row=INHERENT),
    Requirement('gate_activation', lambda case: case.activation in (None, 'silu', 'sigmoid'),
                lambda case: f"the gated kernel gates by silu or sigmoid, not {case.activation!r}",
                row=INHERENT),
    *_dtype_requirements('RMSNorm', NormCase),
    Requirement('empty', lambda case: not case.empty, "RMSNorm needs nonempty rows with a feature axis",
                row=INHERENT),
    Requirement('scale', lambda case: case.scale_fits,
                "the kernel takes a vector scale over the features, or one a row of each period of rows "
                "(`[groups, features]` over rows laid `[..., groups, features]`), not another broadcast",
                row=INHERENT),
    Requirement('branch', lambda case: case.branch_fits,
                "a residual branch must match the normalized input's shape, or an injected one a row of its "
                "groups, and add in its dtype",
                row=INHERENT),
    Requirement('gate', lambda case: case.gate_fits, "a gate must match the normalized input's shape",
                row=INHERENT),
    Requirement('placement', lambda case: case.placed,
                "a mesh splits RMSNorm's operands by automatic axes the caller does not name (no placement "
                "states its rows)", row=INHERENT),
)
"""The fused norms' requirements: a plain, stream and gated RMSNorm over fp32, bf16 or fp16 rows, with fp32
statistics, a vector weight, and operands placed as the launch reads them."""

RECEIVED = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
"""The dtypes whose rows the fused norm and SiLU product measured faster than XLA's fusions of the same math,
or on par, on every generation timed (a small model's rows in bf16 and fp16 on an A100 and an H100, forward
and reverse; a 4B step's in bf16 on a B200). A generation no receipt timed takes the same rule (a default
route lands on the receipts held; only a speed claim waits on its own)."""


RIME_NORM = _rime_rows.rime_kernel(
    (*NORM_SUPPORTS,
     Requirement('program', lambda case: case.untranslated is None,
                 lambda case: f"Rime's element programs state no program of the activation after the norm, "
                              f"so the norm runs with it in XLA: {case.untranslated}", row='ledger 19967')),
    _rime_rows.plan_norm_case,
    "rime.row_norm's planner declines these rows: their dtypes, form or supplied total")

FUSED_NORM = Kernel[NormCase]('pallas', (
    *NORM_SUPPORTS,
    Requirement('collapsed', lambda case: case.collapsed,
                "the Pallas launch takes a hyper-connection's collapsed read alone, which Rime's declines "
                "while its weight's or output's dtype is not the streams' or an activation follows it; a "
                "call naming it on any other norm (a record saved when it launched them all) is the next "
                "kernel's", row='20144', kind='handoff'),
    Requirement('capability', lambda case: generation.cuda_at_least(8, 0),
                "the norm's kernels need a CUDA GPU of sm80 or later", row=INHERENT),
    Requirement('activation', lambda case: not case.activated,
                "the norm is followed by an activation that is not elementwise or that Pallas's Triton "
                "lowering does not take (`elementwise`), which the kernel cannot apply", row=INHERENT)))

NORM: Op[NormCase] = Op(
    Choice.RMS_NORM, (RIME_NORM, FUSED_NORM, Kernel('xla', (), generic=True, portable=True)),
    lambda case: ('xla' if not case.received or _rime_rows.target_sm() is None
                  else FUSED_NORM.name if case.collapsed
                  and not _rime_rows.rime_planned(case, _rime_rows.plan_norm_case)
                  else RIME_NORM.name))
"""The norm selector: Rime's launches on a GPU for bf16 and fp16 rows (`RECEIVED`), a collapsed read Rime's
declines Pallas's (`FUSED_NORM`), else XLA's arithmetic; a GPU's call a launch declines XLA's with that
refusal on its route."""


def rms_kernel(implementation: str, x, scale, dtype, fp32_statistics: bool, *, branch=None, axes=None,
               epilogue=None, inject=None, supplied_total: bool = False, weight_offset: bool = False,
               after_cast: bool = False, inverse_rounded: bool = False, weight_first: bool = False) -> str:
    """Resolve RMSNorm (`rime`, `pallas` for a collapsed read, or `xla`) without changing its arithmetic."""
    case = norm_case(x, scale, dtype, axes, branch=branch, epilogue=epilogue,
                     fp32_statistics=fp32_statistics, inject=inject, supplied_total=supplied_total,
                     weight_offset=weight_offset, after_cast=after_cast,
                     inverse_rounded=inverse_rounded, weight_first=weight_first)
    return _selected(NORM, case, implementation)


def consumes_supplied_total(implementation: str, x, scale, dtype, fp32_statistics: bool = True) -> bool:
    """Whether the norm's resolved kernel consumes a GEMM-supplied sum of squares without refusing pins:
    Rime's launch reading it (`has_total`), its first pass skipped."""
    explicit = generation.kernel_named(Choice.RMS_NORM)
    if (implementation if explicit is None else explicit) not in ('auto', RIME_NORM.name):
        return False
    return (rms_kernel(implementation, x, scale, dtype, fp32_statistics, supplied_total=True)
            == RIME_NORM.name)


def collapsed_rms_kernel(implementation: str, streams, pre, scale, dtype, fp32_statistics: bool, *, axes=None,
                         epilogue=None, weight_offset: bool = False, after_cast: bool = False,
                         weight_first: bool = False) -> str:
    """Resolve a hyper-connection's read and its norm (`collapsed_rms_norm`) through `NORM`."""
    return rms_kernel(implementation, streams, scale, dtype, fp32_statistics, axes=_parted_axes(axes),
                      epilogue=epilogue, inject=pre, weight_offset=weight_offset,
                      after_cast=after_cast, weight_first=weight_first)


def gated_rms_kernel(implementation: str, x, gate, scale, dtype, activation: str, *, axes=None,
                     form: str = 'gate after') -> str:
    """Resolve the gated RMSNorm (`gated_rms_norm`), of any form (`GATED_FORMS`), through `NORM`."""
    return _selected(NORM, norm_case(x, scale, dtype, axes, gate=gate, activation=activation, form=form),
                     implementation)


@dataclasses.dataclass(frozen=True)
class SwigluCase:
    """A SiLU product as the SwiGLU selector reads it (`SWIGLU`): its operands' `dtypes`, whether they share a
    shape the kernel reads (`shape_fits`) and whether their mesh placement fits (`placed`)."""
    dtypes: tuple[np.dtype, ...]
    shape_fits: bool
    placed: bool
    packed: bool = False


SWIGLU_SUPPORTS: tuple[Requirement[SwigluCase], ...] = (
    *_dtype_requirements('SwiGLU', SwigluCase),
    Requirement('shape', lambda case: case.shape_fits,
                "SwiGLU needs nonempty equal shapes, not broadcasting, or a packed [..., 2, H] gate and up",
                row=INHERENT),
    Requirement('placement', lambda case: case.placed,
                "a mesh splits SwiGLU's operands by automatic axes the caller does not name", row=INHERENT),
)
"""The fused SiLU products' requirements: fp32, bf16 or fp16 operands of one shape (mixed ones apart, their
product promoted), apart or packed, placed as the kernel reads them (`plan_swiglu_case`)."""


RIME_SWIGLU = _rime_rows.rime_kernel(
    SWIGLU_SUPPORTS, _rime_rows.plan_swiglu_case,
    "rime.swiglu's native planner admits no launch of these gate and up dtypes")

SWIGLU: Op[SwigluCase] = Op(
    Choice.SWIGLU, (RIME_SWIGLU, Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if _rime_rows.target_sm() is not None else 'xla')
"""The SwiGLU selector: Rime's launch (`rime.swiglu`) on a GPU, else XLA's product; a GPU's call Rime's launch
refuses (its planner's refusal, or a jaxlib lowering no Rime composite) XLA's with that refusal on its
route."""


def swiglu_kernel(implementation: str, gate, up, *, axes=None) -> str:
    """Resolve the SiLU product (`rime` or `xla`)."""
    dts = (jnp.dtype(gate.dtype), jnp.dtype(up.dtype))
    case = SwigluCase(dtypes=dts,
                      shape_fits=gate.shape == up.shape and bool(gate.shape) and gate.size > 0,
                      placed=rows_placed((gate, up), shard_spec(axes, gate)),
                      packed=False)
    return _selected(SWIGLU, case, implementation)


def packed_swiglu_kernel(implementation: str, gate_up, *, axes=None) -> str:
    """Resolve packed `[..., 2, H]` SwiGLU through `SWIGLU`."""
    return _packed_choice(implementation, gate_up, _packed_specs(axes, gate_up))


def _packed_choice(implementation, gate_up, specs) -> str:
    dt = jnp.dtype(gate_up.dtype)
    case = SwigluCase(dtypes=(dt,),
                      shape_fits=gate_up.ndim >= 2 and gate_up.shape[-2] == 2 and gate_up.size > 0,
                      placed=rows_placed((gate_up,), None if specs is None else specs[0]),
                      packed=True)
    return _selected(SWIGLU, case, implementation)


def _typed(backward, parameters: int = 0):
    """`backward(saved, operands, cotangents)` with each operand's cotangent of the operand's varying type and
    dtype: summed over each manual axis it varies over and its operand does not (a weight replicated in a
    checked `shard_map`, whose shards' partial gradients its varying cast's transpose sums:
    `sharding.varied_alike`), then rounded to the operand's dtype (summed widened over the shards); the
    inputs' cotangents returned only with the last `parameters` operands' gradients formed (a norm's weight,
    `derivatives.with_gradients_formed`), each as its device forms it: a gradient no shards sum rounded to its
    stored dtype, a per-shard partial before its sum, so an input's cotangent waits on no cross-device sum, as
    a projection's per-shard reverse mode ties its own."""
    def typed(saved, operands, cotangents):
        gradients = backward(saved, operands, cotangents)
        local = tuple(gradient if gradient is None or operand is None or excess_axes(gradient, operand)
                      else gradient.astype(jax.typeof(operand).dtype)
                      for gradient, operand in zip(gradients, operands, strict=True))
        if parameters:
            inputs, formed = with_gradients_formed(local[:-parameters], local[-parameters:])
            local = (*inputs, *formed)
        return tuple(gradient if gradient is None or operand is None
                     else summed_to(gradient, operand).astype(jax.typeof(operand).dtype)
                     for gradient, operand in zip(local, operands, strict=True))
    return typed


def _realized(forward, backward) -> Realization:
    """A fused kernel's launch as the binder takes it (`derivatives.Realization`): its value and what its
    reverse reads saved (`forward(*operands)`), its first-order reverse mode the kernel's own
    (`backward(saved, operands, cotangents)`, `_typed`'s: one cotangent an operand, None for a None operand)
    at the operands' leaves a reverse pass differentiates (`live`), every higher order XLA's of the call's
    meaning. Its value is its primal too, where no derivative is taken: the span declared with its statement
    (`derivatives.bound_span`) a reader takes for the meaning (`norm_stage`: a product's prologue)."""
    def pulled(saved, operands, cotangents, live):
        leaves = [gradient for gradient, operand in zip(backward(saved, operands, cotangents), operands,
                                                        strict=True) if operand is not None]
        return tuple(leaves[index] for index in live)

    def value(*operands):
        return forward(*operands)[0]

    return Realization(value, launch=True, forward=forward, pulled=pulled, primal=value)


class _Norm(NamedTuple):
    """One fused norm's static arithmetic: its weight read in its original `stored` dtype (a sharded call's
    widened before the map so its transpose sums its partials before rounding), any offset added in it. The
    activation gates only a norm called with a gate."""
    epsilon: float
    dtype: str
    offset: bool
    stored: str
    after_cast: bool
    activation: str
    inverse_rounded: bool = False
    weight_first: bool = False
    """The weight folded into the inverse before the rows (`precision.rms_weighted`'s, Flax's association):
    the forward's one multiply's order, which the reverse repeats where an epilogue reads the product."""
    epilogue: Callable[[jax.Array], jax.Array] | None = None
    """An activation after the norm, on its fp32 result before the one cast (`RMSNorm.activation`, row 821;
    Rime's element program of it, `rows_dispatch.epilogue_programs`); None for none."""
    gate_first: bool = False
    """A gated norm's gate before the norm (`norms.OutputNorm.gate_first`, Mamba-2's): the rows normalized
    the gated ones."""
    rounded: bool = False
    kernel: str = 'rime'
    """The launch a collapsed norm takes (`NORM`'s `rime` or `pallas`); every other norm's is Rime's."""


# The collapsed norm's Pallas launches (a hyper-connection's read and its norm), which take the reads Rime's
# `mhc_collapsed_norm` declines (row 20144: its weight's and output's dtypes, an activation after it), until
# Rime's launch reads them; every other norm is Rime's.

ROW_ELEMENTS = 2048
"""The heuristic forward's and reverse's register tile, in elements a program holds of a step's rows."""
ROW_BLOCKS = 12
"""The heuristic reverse's row blocks a program walks at least, so the two fp32
partial rows it writes stay a small share of what it reads."""


def _neighbours[C: (RowsConfig, ReverseConfig)](config: C, **steps: tuple[int, int]) -> tuple[C, ...]:
    """`config` first, then each field of `steps` halved and doubled alone, within its `(least, most)`:
    a launch's variants (`tuning.KernelOp.variants`), the configs an opt-in tuning run times beside it."""
    found = [config]
    for name, (least, most) in steps.items():
        value = getattr(config, name)
        if value is None:
            continue  # a field its launch derives (a reverse's one wave): no count to step from
        found += [dataclasses.replace(config, **{name: other}) for other in (value // 2, value * 2)
                  if least <= other <= most]
    return tuple(dict.fromkeys(found))


WARPS = (1, tuning.MOST_WARPS)
"""The warps a program's variants range over: at least one, at most eight."""


ROW_SHARE = 40
"""The most of a row's elements each thread of an ungated norm's one-row program holds on its masked launch
(`_row_warps`): on an H100, 2560-wide bf16 rows ran fastest forward and reverse at two warps, forty elements a
thread, and 4096-wide ones at eight, where two, sixty-four a thread, ran a third slower in reverse; the row
engine's warpgroup walk at four ran slower than both at 2560 and 4096, a plain norm's and a stream's seam's
alike (the seam's training step 0.287 to 0.231 ms at 2560 wide, against QuACK's prenorm 0.307)."""


def _row_warps(width: int, target=None) -> int:
    """An ungated norm's one-row program's warps when `rows.whole_programs` admits a warpgroup walk: on
    Blackwell (`tcgen05`), take the 4-warp Mosaic GPU direct walk (deriving tile/staging/wave from hardware
    resources in `rows.reduce_rows` at any eligible width, row 17769); on earlier GPUs (H100 `sm90`), keep
    the masked Triton schedule (2 warps up to 2560, 8 warps above)."""
    if target is not None and "tcgen05" in target.architecture.issuers:
        return 4
    least = 2
    return least if width <= ROW_SHARE * least * 32 else WARPS[1]


def _resident(programs: int, warps: int, period: int, target) -> int:
    """A one-row reverse's programs a residue of its `period`-row weight (`ReverseConfig.programs`, which
    `rows.reduce_rows` launches `period` times over) on the masked launch: at most `programs`, and at most
    the residue's share of the programs the target's multiprocessors hold, two each and eight warps between
    them at least (QuACK's persistent grid takes two a multiprocessor up to 4096 wide). Each program clears,
    writes and sums a whole fp32 partial row of the weight's gradient: at 1024 programs over 12288 bf16
    rows, a sixth of the bytes the rows move. On an H100, two programs of eight warps a multiprocessor and
    four of two ran the reverse and its partials' sum fastest at every width from 2048 to 8192, bf16 and f32
    outputs and a stream's seam alike, 4-10% below 1024 programs; one a multiprocessor ran a third slower.
    `programs` where the target counts no multiprocessors."""
    if not target.multiprocessors:
        return programs
    return min(programs, max(1, target.multiprocessors * max(2, 8 // warps) // period))


def _row_block(width: int) -> int:
    """The heuristic's rows a program holds: at most sixteen, the tile at most
    `ROW_ELEMENTS` elements except when a single row is wider. A 4096-wide
    norm takes one row rather than spilling copies of every backward
    intermediate."""
    return min(16, max(1, ROW_ELEMENTS // pl.next_power_of_2(width)))


@dataclasses.dataclass(frozen=True)
class RowsConfig:
    """The forward's rows a program normalizes at once, and its warps."""
    rows: int
    warps: int


@dataclasses.dataclass(frozen=True)
class ReverseConfig:
    """The reverse's rows a step, its programs and their warps: rows and
    programs first, which order the weight gradient's sums. `programs` None is the row engine's one wave
    (`rows._wave`: the programs its device holds at once), a stated count launched as stated."""
    rows: int
    programs: int | None
    warps: int


def _round(x, dtype, interpret: bool):
    """Triton's explicit narrowing casts survive widening, unlike XLA's
    excess-precision casts. Interpretation uses Dew's explicit rounding."""
    return rounded_to(x, dtype) if interpret else x.astype(dtype).astype(x.dtype)


def elementwise(function, shape: tuple[int, ...]) -> bool:
    """Whether `function`, applied to an fp32 array of the call's logical `shape`, maps each element alone, as
    the kernels' rows apply it to a tile of a row's columns padded past its width (`_forward_rows`'s
    epilogue, row 821), read off its graph traced at that shape (`_Logical`): every equation, nested ones
    too, reads and writes only that shape or scalars, each one entrywise (`templates.layout.entrywise`: what
    JAX states of its operation, or a scalar's broadcast) or a call or a conditional over programs so
    (`programs.called`, `programs.branches`), none a custom reverse derivative, each one Pallas's Triton
    lowering takes (an exact gelu's erfc it takes none of), and every array it closes over a scalar. A
    value it derives from the shape (`y / y.shape[-1]`) is a literal of the logical shape in that graph,
    which the tile then reads. A callable that does not trace on an array (TypeError,
    ValueError) is none."""
    try:
        closed = _traced(function, tuple(shape))
    except (TypeError, ValueError):
        return False
    lowered = launches.triton_rules()

    def mapped(jaxpr: core.Jaxpr) -> bool:
        # An array it closes over, at any depth, is read by position: a scalar alone is every element's (a
        # Jaxpr carries its own constants on JAX 0.12).
        if any(np.ndim(const) != 0 for const in jaxpr.consts):
            return False
        for equation in jaxpr.eqns:
            avals = [variable.aval for variable in (*equation.invars, *equation.outvars)]
            # A custom reverse derivative has no forward one to state the tile's (`Realization.tile`).
            if (equation.primitive is core.primitives.custom_vjp_call_p
                    or any(not isinstance(aval, ShapedArray) or aval.shape not in (tuple(shape), ())
                           for aval in avals)):
                return False
            # A call's program mapped too (a declared tangent's primal and its marked span among them, Dew's
            # one logistic's): Pallas lowers a call as its body, a marked span by Dew's JAX build's
            # call-primitive lowering (`eval_jaxpr`'s rule for every call primitive, Triton's among them),
            # which its rules table does not list. A conditional the lowering takes, each branch mapped;
            # any other operation entrywise and one the lowering takes.
            called = programs.called(equation)
            if called is not None:
                if not mapped(called):
                    return False
            elif equation.primitive not in lowered:
                return False
            elif equation.primitive is jax.lax.cond_p:
                if not all(mapped(each) for each in programs.branches(equation)):
                    return False
            elif not layout.entrywise(equation):
                return False
        return True

    outs = closed.out_avals
    return (len(outs) == 1 and isinstance(outs[0], ShapedArray) and outs[0].shape == tuple(shape)
            and mapped(closed))


@functools.lru_cache(maxsize=256)
def _traced(function, shape: tuple[int, ...]) -> core.Jaxpr:
    """`function`'s graph at an fp32 input of the call's logical `shape`, once a function and shape."""
    return jax.make_jaxpr(function)(jax.ShapeDtypeStruct(shape, jnp.float32))


@dataclasses.dataclass(frozen=True)
class _Logical:
    """An `elementwise` activation as the kernels apply it: traced once at the call's logical `shape` and
    evaluated on a tile of any shape (`Realization.tile`). Each shape a parameter states that is the logical
    one (a scalar broadcast to it) is the tile's, and every value the activation derived from the shape a
    literal of the logical one, so `y / y.shape[-1]` divides a padded tile's row by the row's width; its
    derivatives its own at every order, derived at the logical shape and evaluated on the tile alike. Keyed
    by the activation and the shape, as a launch's static arguments are."""
    function: Callable[[jax.Array], jax.Array]
    shape: tuple[int, ...]

    def __call__(self, y: jax.Array) -> jax.Array:
        return bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=self.function),
                    Realization(self.function, kind=KernelGlue(), tile=LogicalShape(self.shape)))(y)


@functools.lru_cache(maxsize=256)
def _warpgroup_lowers(epilogue, reverse: bool, interpret: bool) -> bool:
    """Whether a norm launch's `epilogue` (the launch's prepared hook of a `_Logical` activation), or with
    `reverse` its derivative taken forward as the reverse launch takes it (`_reverse_terms`), lowers on the
    target's Mosaic GPU warpgroups (`templates.hooks.lowers` at the activation's logical shape: the
    interpreted target's where `interpret`, else the GPU's). Where not, the launch's whole tiles take
    Triton's masked launch too (`rows.reduce_rows`' `mosaic`), whose rules `elementwise` admitted it by (an
    ELU's `expm1`, which Triton lowers and Mosaic GPU does not)."""
    from dew.nn.kernels.templates import hooks

    if epilogue is None:
        return True
    logical = epilogue.source
    target = generation.interpreted_target() if interpret else generation.gpu_target()
    function = ((lambda y: jax.jvp(logical.function, (y,), (jnp.ones_like(y),))[1]) if reverse
                else logical.function)
    return hooks.lowers(function, (jax.ShapeDtypeStruct(logical.shape, jnp.float32),), target, None)


def _col(value, target):
    """A scalar a row, already spread across its lanes on a grouped warp."""
    return value if value.ndim == target.ndim else value[:, None]


@tuning.lowered_once(('row_block', 'warps', 'epsilon', 'dtype', 'offset', 'stored', 'after_cast',
                      'weight_first', 'epilogue', 'interpret'))
def _forward_rows(x, scale, collapse, *, row_block: int, warps: int, epsilon: float, dtype, offset: bool,
                  stored, after_cast: bool, weight_first: bool, epilogue, interpret: bool) -> tuple:
    """The collapsed norm's forward over `x`, a row's `parts` streams side by side (`[rows, parts * width]`),
    as one row reduction (`rows.reduce_rows`): their sum at `collapse`'s weights (`[rows, parts]`) in fp32
    rounded to the streams' dtype (`_collapsed`), each row's sum of its squares, then the normed read, the
    read and each row's mean square with epsilon, whose inverse root the norm multiplies by. Lowered once a
    configuration (`tuning.lowered_once`), so a model's same-shape layers call one launch."""
    from dew.nn.kernels.templates import rows

    parts = collapse.shape[1]
    width, out, streams_dtype = x.shape[1] // parts, jnp.dtype(dtype), x.dtype

    def terms(streams, weights, *, weight, statistic, mask):
        del statistic, mask
        read = _collapsed(streams, weights, streams_dtype, interpret)
        return jnp.square(read), (read, weight)

    def finish(carry, total):
        read, weight = carry
        mean = total * (1.0 / width)
        inverse = jax.lax.rsqrt(mean + epsilon)
        if weight is not None:
            weight = _offset(weight, offset, stored, interpret)
        rounding = (functools.partial(_round, dtype=out, interpret=interpret)
                    if after_cast and weight is not None else None)
        y = rms_weighted(read, _col(inverse, read), weight=weight, rounded=rounding,
                         weight_first=weight_first)
        if epilogue is not None:
            # The activation after the norm, on its fp32 result before the one cast (`RMSNorm.activation`).
            y = epilogue(y)
        return (y, read), mean + epsilon

    return rows.reduce_rows(
        (x, collapse), terms, finish, name="rms_norm_forward", dtypes=(out, streams_dtype),
        interpret=interpret, weight=scale, grouped=True, row_block=row_block, warps=warps,
        mosaic=_warpgroup_lowers(epilogue, reverse=False, interpret=interpret), parts=parts,
        parted=("rows", "values"))


def _collapsed(streams: tuple, weights: tuple, dtype, interpret: bool):
    """A row's streams (`streams`, a tile a stream) summed at their `weights` (a value a row a stream) in
    fp32, from the first, rounded once to `dtype`: `hyper_connections.collapse_by`'s read, in its order."""
    total = weights[0] * streams[0]
    for stream, weight in zip(streams[1:], weights[1:], strict=True):
        total = total + weight * stream
    return _round(total, dtype, interpret)


def _offset(weight, offset: bool, stored, interpret: bool):
    """A weight row read in fp32 as the norm multiplies by it: the offset added in the stored weight's dtype
    (a bf16 weight's too) where the model offsets it."""
    return _round(weight + 1.0, stored, interpret) if offset else weight


def _reverse_terms(x, dy, mean_square, weight, mask, *, narrow, after_cast: bool, weight_first: bool,
                   epilogue, weighted: bool, interpret: bool):
    """A tile of rows' reverse terms before any row reduction: the inverse root the forward multiplied by,
    the normalized rows (rounded to `narrow` where `after_cast`) and the cotangent past the epilogue."""
    inverse = jax.lax.rsqrt(mean_square)
    mul = _col(inverse, x)
    normalized = x * mul
    if after_cast:
        normalized = _round(normalized, narrow, interpret)
    if epilogue is not None:
        product = rms_weighted(x, mul, weight=weight if weighted else None,
                               rounded=functools.partial(_round, dtype=narrow, interpret=interpret)
                               if after_cast and weighted else None, weight_first=weight_first)
        # Its derivative forward (an `elementwise` activation's slope at each entry, times the cotangent):
        # a reverse launch traces inside its step's own backward pass, where a nested pullback does not.
        dy = dy * jax.jvp(epilogue, (product,), (jnp.ones_like(product),))[1]
        # A lane past the row's width read zeros, at which an activation's derivative may be no number
        # (zero times an infinite slope): its cotangent is zero, so no reduction reads it.
        dy = jnp.where(mask, dy, 0.0)
    return inverse, normalized, dy


def _input_cotangent(m, x, inverse, mean_square, reduced, width: int):
    """The input's cotangent of a tile of rows from their whole rows' `reduced` (`_reverse_rows`' sum): the
    direct product and the reduction's share, as XLA's square VJP keeps them apart, the reduction of the
    normalized rows over the mean square's own slope (ledger 2692: near fp32's largest the slope
    underflows)."""
    correction = reduced * (-0.5 / mean_square) * (1.0 / width)
    return m * _col(inverse, x) + (2.0 * x) * _col(correction, x)


@tuning.lowered_once(('row_block', 'programs', 'warps', 'offset', 'stored', 'after_cast', 'weight_first',
                      'epilogue', 'interpret'))
def _reverse_rows(x, scale, mean_square, dy, ds, collapse, *, row_block: int, programs: int, warps: int,
                  offset: bool, stored, after_cast: bool, weight_first: bool, epilogue,
                  interpret: bool) -> tuple:
    """The collapsed norm's reverse over its streams `x` (`[rows, parts * width]`) as one row reduction
    (`rows.reduce_rows`, at the forward's mean squares): each row's reduction for the read's cotangent, the
    read's own `ds` added in fp32, then the streams' cotangents (each its weight times the read's, a tile a
    stream), each weight's (`[rows, parts]`, fp32: its stream times the read's summed along the row) and
    each program's partial sums of the norm's weight's. Lowered once a configuration, as the forward."""
    from dew.nn.kernels.templates import rows

    parts = collapse.shape[1]
    width, narrow, streams_dtype = x.shape[1] // parts, dy.dtype, x.dtype
    reverse = functools.partial(_reverse_terms, narrow=narrow, after_cast=after_cast,
                                weight_first=weight_first, epilogue=epilogue, weighted=scale is not None,
                                interpret=interpret)

    def terms(streams, dy, ds, weights, *, weight, statistic, mask):
        read = _collapsed(streams, weights, streams_dtype, interpret)
        weight = (jnp.ones(read.shape[-1:], jnp.float32) if weight is None
                  else _offset(weight, offset, stored, interpret))
        inverse, normalized, dy = reverse(read, dy, statistic, weight, mask)
        m = dy * weight
        return m * (read * _col(inverse, read)), (read, ds, statistic, inverse, normalized, m, dy, streams,
                                                   weights)

    def finish(carry, total):
        read, ds, mean_square, inverse, normalized, m, dy, streams, weights = carry
        dx = _input_cotangent(m, read, inverse, mean_square, total, width)
        if ds is not None:
            # The read's own cotangent joins in fp32, one rounding for the sum.
            dx = dx + ds
        # The read's rounding passes its cotangent on unchanged: each stream's is its weight times the read's,
        # a tile a stream; each weight's, its stream times the read's summed along the row.
        dstreams = tuple(weight * dx for weight in weights)
        return (dstreams,), dy * normalized, tuple(stream * dx for stream in streams)

    dstreams, dweights, partial = rows.reduce_rows(
        (x, dy, ds, collapse), terms, finish, name="rms_norm_backward", dtypes=(rows.Parted(streams_dtype),),
        interpret=interpret, weight=scale, statistics=mean_square, row_block=row_block, warps=warps,
        programs=programs, grouped=True,
        mosaic=_warpgroup_lowers(epilogue, reverse=True, interpret=interpret),
        along=(rows.Along(jnp.float32, parts),), parts=parts, parted=("rows", None, None, "values"))
    return dstreams, dweights, partial


@dataclasses.dataclass(frozen=True)
class _Relieved(tuning.Relieved[RowsConfig | ReverseConfig]):
    """A norm launch stepping past its refusals (`tuning.Relieved`): twice the warps up to `WARPS`' most,
    then half the rows down to one."""

    calibration_family: ClassVar[str | None] = "rows"

    def relief(self, ba, config: RowsConfig | ReverseConfig) -> tuple[RowsConfig | ReverseConfig, ...]:
        del ba
        return tuning.relieved(config, ("warps", tuning.twice, WARPS[1]), ("rows", tuning.halved, 1))


def _rows_variants(config: RowsConfig, width: int) -> tuple[RowsConfig, ...]:
    """A forward row launch's variants of `config` over rows `width` wide: a program's rows within twice the
    heuristic's register tile, at each of `WARPS`."""
    rows = max(1, 2 * ROW_ELEMENTS // pl.next_power_of_2(width))
    return _neighbours(config, rows=(1, rows), warps=WARPS)


def _row_width(ba) -> int:
    """A norm launch's row width: its input's, or with `collapse` one of the streams side by side it reads
    (`[rows, parts * width]`)."""
    collapse = ba.arguments.get('collapse')
    return ba.arguments['x'].shape[1] // (1 if collapse is None else collapse.shape[1])


def _norm_walk(ba, *, reverse: bool):
    """Choose the same row layout in both directions: a collapsed norm's parts need the full row engine,
    a whole row a program where its walk takes one."""
    from dew.nn.kernels.templates import rows

    args = ba.arguments
    x, scale, interpret = args['x'], args['scale'], args['interpret']
    width, size = _row_width(ba), x.shape[0]
    target = generation.interpreted_target() if interpret else generation.gpu_target()
    period = scale.shape[0] if scale is not None and scale.ndim == 2 else 1
    lowers = rows.warpgroups(target, mosaic=True) and _warpgroup_lowers(
        args.get('epilogue'), reverse, interpret)
    block = _row_block(width)
    whole = rows.whole_programs(target, size, width, period, 1, mosaic=lowers)
    if whole is not None and (block == 1 or "tcgen05" in target.architecture.issuers):
        return 1, True, period, target
    return block, False, period, target

@dataclasses.dataclass(frozen=True)
class RmsForward(_Relieved):
    """The collapsed norm's forward launch over `[rows, parts * width]` (`_forward_rows`): the normed read,
    the read and each row's mean square with epsilon, whose inverse root the norm multiplies by."""

    config_cls: ClassVar[type[RowsConfig]] = RowsConfig

    ROWS: ClassVar[tuple[str, ...]] = ('x', 'collapse')

    HOOKS: ClassVar[tuple[str, ...]] = ('epilogue',)

    def traced(self, name: str, value) -> str | None:
        return _traced_epilogue(value)

    def _fwd(self, x: jax.Array, scale: jax.Array | None, collapse: jax.Array, *, epsilon: float, dtype: str,
             offset: bool, stored: str, after_cast: bool, interpret: bool, weight_first: bool,
             config: RowsConfig, epilogue=None, return_residuals: bool = False):
        return _forward_rows(
            x, scale, collapse, row_block=config.rows, warps=config.warps, epsilon=epsilon, dtype=dtype,
            offset=offset, stored=jnp.dtype(stored), after_cast=after_cast, weight_first=weight_first,
            epilogue=epilogue, interpret=interpret), None

    def _get_heuristics_config(self, ba) -> RowsConfig:
        block, direct, _, target = _norm_walk(ba, reverse=False)
        return RowsConfig(block, _row_warps(_row_width(ba), target) if direct and block == 1 else 4)

    def variants(self, ba) -> tuple[RowsConfig, ...]:
        return _rows_variants(ba.heuristics_config, _row_width(ba))


@dataclasses.dataclass(frozen=True)
class RmsBackward(_Relieved):
    """The collapsed norm's reverse launch (`_reverse_rows`): the streams' cotangents with the read's own
    `ds` joined, each stream weight's, and each program's partial sums of the norm's weight's."""

    config_cls: ClassVar[type[ReverseConfig]] = ReverseConfig

    ROWS: ClassVar[tuple[str, ...]] = ('x', 'mean_square', 'dy', 'ds', 'collapse')

    HOOKS: ClassVar[tuple[str, ...]] = ('epilogue',)

    def traced(self, name: str, value) -> str | None:
        return _traced_epilogue(value)

    def _fwd(self, x: jax.Array, scale: jax.Array | None, mean_square: jax.Array, dy: jax.Array,
             ds: jax.Array | None, collapse: jax.Array, *, offset: bool, stored: str, after_cast: bool,
             interpret: bool, config: ReverseConfig, weight_first: bool = False, epilogue=None,
             return_residuals: bool = False):
        return _reverse_rows(
            x, scale, mean_square, dy, ds, collapse, row_block=config.rows, programs=config.programs,
            warps=config.warps, offset=offset, stored=jnp.dtype(stored), after_cast=after_cast,
            weight_first=weight_first, epilogue=epilogue, interpret=interpret), None

    def _get_heuristics_config(self, ba) -> ReverseConfig:
        rows, width = ba.arguments['x'].shape[0], _row_width(ba)
        block, direct, period, target = _norm_walk(ba, reverse=True)
        programs = max(1, pl.cdiv(rows, period * block * ROW_BLOCKS))
        if direct:
            if block == 1 and (warps := _row_warps(width, target)) != 4:
                return ReverseConfig(1, _resident(programs, warps, period, target), warps)
            return ReverseConfig(block, None, 4)
        # Else Triton's masked launch: four warps a `ROW_ELEMENTS` of the elements its tile holds (a row
        # padded to a power of two, every element of which a thread holds whatever the mask), the nearest
        # power of two, from four up to `WARPS`' most: four spilled a 4096-wide row's reverse on an H100 at
        # 255 registers, eight held it in 165 (row 16057). Its programs those its multiprocessors hold
        # (`_resident`).
        share = 4 * block * pl.next_power_of_2(width) / ROW_ELEMENTS
        warps = min(WARPS[1], 1 << round(math.log2(max(4, share))))
        return ReverseConfig(block, _resident(programs, warps, period, target), warps)

    def variants(self, ba) -> tuple[ReverseConfig, ...]:
        rows = max(1, 2 * ROW_ELEMENTS // pl.next_power_of_2(_row_width(ba)))
        return _neighbours(ba.heuristics_config, rows=(1, rows), programs=(1, ba.arguments['x'].shape[0]),
                           warps=WARPS)


def _traced_epilogue(value) -> str | None:
    """A norm launch's epilogue as its picks key it (`tuning.KernelOp.traced`): what it computes
    (`tuning.program`) at the `[2, 3]` fp32 tile `elementwise` checks it at; a key already as it is."""
    if value is None or isinstance(value, str):
        return value
    return "epilogue:" + tuning.program(value, jax.ShapeDtypeStruct((2, 3), jnp.float32))


_RMS_FORWARD = RmsForward()
_RMS_BACKWARD = RmsBackward()


def _logical(norm: _Norm, shape: tuple[int, ...]) -> _Norm:
    """`norm` with its activation as the kernels apply it at the call's logical `shape` (`_Logical`)."""
    return norm if norm.epilogue is None else norm._replace(epilogue=_Logical(norm.epilogue, tuple(shape)))


def _rms_with_mean_square(x, branch, scale, gate, norm: _Norm, inject=None, total=None):
    """`(stream, y)` and each row's mean square with epsilon, Rime's launch (`rows_dispatch.rime_rms_fwd`):
    each row's sum of squares read from `total` where a projection supplies it."""
    return _rime_rows.rime_rms_fwd(x, branch, scale, gate, inject, norm, total=total)


def _rms_backward_call(stream, scale, gate, mean_square, dy, ds, norm: _Norm, branch=None):
    """The stream's cotangent (the norm's plus `ds`, None for none), the gate's and the weight's, and with an
    injected `branch` (`[..., features]`, a row of each token's groups) each group's injection's (`[...,
    groups]`, fp32), its stream's cotangent times the branch summed along it in the launch; None without.
    Rime's launch (`rows_dispatch.rime_rms_bwd`), or with no norm cotangent the stream's alone."""
    if dy is None:
        zeros = [None if value is None else jnp.zeros_like(value) for value in (gate, scale)]
        dx = jnp.zeros_like(stream) if ds is None else ds
        injected = None if branch is None else jnp.sum(
            dx.astype(jnp.float32) * branch.astype(jnp.float32)[..., None, :], axis=-1)
        return dx, *zeros, injected
    return _rime_rows.rime_rms_bwd(stream, scale, gate, mean_square, dy, ds, norm, branch)


def _collapsed_with_mean_square(streams, pre, scale, norm: _Norm):
    """`(read, y)` and each row's mean square with epsilon: Rime's launch (`rime.mhc_collapsed_norm`), or
    Pallas's (`_forward_rows`) where the selector took it."""
    if norm.kernel == 'rime':
        return _rime_rows.rime_collapsed_fwd(streams, pre, scale, norm)
    *lead, parts, width = streams.shape
    shape = (*lead, width)
    y, read, mean_square = _RMS_FORWARD(
        streams.reshape(-1, parts * width), scale, pre.reshape(-1, parts), epsilon=norm.epsilon,
        dtype=norm.dtype, offset=norm.offset, stored=norm.stored, after_cast=norm.after_cast,
        interpret=not generation.cuda_at_least(8, 0), weight_first=norm.weight_first,
        epilogue=_logical(norm, shape).epilogue)
    return (read.reshape(shape), y.reshape(shape)), mean_square


def _collapsed_backward_call(streams, pre, scale, mean_square, dy, dread, norm: _Norm):
    """The streams' cotangent, `pre`'s (fp32) and the weight's: the read's (the norm's plus `dread`, None for
    none) times each stream's weight, and each stream times it summed along its features, one launch (Rime's
    or Pallas's, as the forward's); with no norm cotangent, the read's alone in XLA."""
    *lead, parts, width = streams.shape
    if dy is None:
        read = jnp.zeros((*lead, width), jnp.float32) if dread is None else dread.astype(jnp.float32)
        dstreams = (pre.astype(jnp.float32)[..., None] * read[..., None, :]).astype(streams.dtype)
        dpre = jnp.sum(streams.astype(jnp.float32) * read[..., None, :], axis=-1)
        return dstreams, dpre, None if scale is None else jnp.zeros_like(scale)
    if norm.kernel == 'rime':
        return _rime_rows.rime_collapsed_bwd(streams, pre, scale, mean_square, dy, dread, norm)
    rows = math.prod(lead)
    dstreams, dpre, partial = _RMS_BACKWARD(
        streams.reshape(rows, parts * width), scale, mean_square, dy.reshape(rows, width),
        None if dread is None else dread.reshape(rows, width), pre.reshape(rows, parts), offset=norm.offset,
        stored=norm.stored, after_cast=norm.after_cast, interpret=not generation.cuda_at_least(8, 0),
        weight_first=norm.weight_first, epilogue=_logical(norm, (*lead, width)).epilogue)
    # The programs' sums summed over programs.
    dscale = None if scale is None else jnp.sum(partial.reshape(-1, *scale.shape), axis=0)
    return dstreams.reshape(streams.shape), dpre.reshape(pre.shape), dscale


def _cotangent(value):
    return None if isinstance(value, SymbolicZero) else value


def _norm(epsilon: float, dtype, offset: bool, after_cast: bool, scale, activation: str = 'silu') -> _Norm:
    stored = jnp.dtype(jnp.float32 if scale is None else scale.dtype).name
    return _Norm(float(epsilon), jnp.dtype(dtype).name, offset, stored, after_cast, activation)


@dataclasses.dataclass(frozen=True)
class _Stored:
    """A fused norm's meaning (its launch's `Statement.meaning`): `portable` given the weight, its `at`th
    operand, in its stored dtype (a sharded call may have widened it before the map so the transpose can sum
    its weight partials before rounding); `gated` where a gate is its second operand, `collapsed` where its
    rows are streams it reads collapsed (`collapsed_rms_norm`). Read as the norm it states by a product's
    prologue (`norm_stage`), a plain or seam's norm alone."""
    portable: Callable
    norm: _Norm
    at: int
    gated: bool = False
    collapsed: bool = False

    def __call__(self, *operands):
        weight = operands[self.at]
        stored = None if weight is None else weight.astype(self.norm.stored)
        return self.portable(*operands[:self.at], stored, *operands[self.at + 1:])


class NormStage(NamedTuple):
    """A fused RMS norm's launch as a product's prologue stage (`norm_stage`): its meaning, XLA's arithmetic
    of the norm, as a closed program over the launch's operands (`program`), the normed rows its `rows`th
    output (a seam's second, after its stream)."""
    program: core.Jaxpr
    rows: int


def norm_stage(equation, shape: tuple[int, ...]) -> NormStage | None:
    """The prologue stage a fused RMS norm's launch is to a product whose rows are `shape` (`[rows, depth]`):
    `equation` its value's span, declared with its statement (`derivative_kinds.KernelGlue.declared`, a
    bound launch's), of a plain norm or a seam's (`rms_norm`, `stream_rms_norm`; no gate) whose rows are
    `shape`'s; its meaning a program a product's prologue splits as a written norm's (`fused_gemm._split`: the
    rows' statistic in XLA, their scaling on each loaded tile), its derivative the launch's own. None for any
    other equation."""
    from dew.nn.derivative_kinds import marked_call_p

    kind = equation.params.get("kind") if equation.primitive is marked_call_p else None
    if not isinstance(kind, KernelGlue) or kind.declared is None or kind.layout is None:
        return None
    layout, meaning = kind.layout, kind.declared.meaning
    if not isinstance(meaning, _Stored) or meaning.gated or meaning.collapsed or len(shape) != 2:
        return None
    rows, given = meaning.at - 1, programs.shape_of(equation.invars[0])
    # Its rows those of the product's, every axis but the features' read as one (a `[batch, tokens, features]`
    # stream's normed into a projection's rows).
    if (len(given) < 2 or (math.prod(given[:-1]), given[-1]) != tuple(shape) or rows >= len(equation.outvars)
            or programs.shape_of(equation.outvars[rows]) != given):
        return None
    operands = [jax.ShapeDtypeStruct(var.aval.shape, var.aval.dtype) for var in equation.invars]
    return NormStage(jax.make_jaxpr(lambda *arrays: layout(meaning, *arrays))(*operands), rows)


def stream_rms_norm(x, branch, scale, epsilon: float, dtype, offset: bool, after_cast: bool, portable, *,
                    inject=None, axes=None, weight_first: bool = False, epilogue=None):
    """The pre-norm seam fused: `(stream, y)`, Rime's launches."""
    if branch is None:
        return x, rms_norm(x, scale, epsilon, dtype, offset, after_cast,
                           lambda x, scale: portable(x, None, scale)[1], axes=axes, weight_first=weight_first,
                           epilogue=epilogue)
    norm = _norm(epsilon, dtype, offset, after_cast, scale)._replace(weight_first=weight_first,
                                                                    epilogue=epilogue)
    operands = (x, branch, scale) if inject is None else (x, branch, inject, scale)

    def forward(x, branch, *rest):
        *injected, scale = rest
        outputs, mean_square = _rms_with_mean_square(x, branch, scale, None, norm,
                                                     inject=injected[0] if injected else None)
        return outputs, (outputs[0], mean_square)

    def backward(saved, operands, cotangents):
        stream, mean_square = saved
        _, branch, *injected, scale = operands
        ds, dy = map(_cotangent, cotangents)
        dstream, _, dscale, dinject = _rms_backward_call(
            stream, scale, None, mean_square, dy, ds, norm, branch=branch if injected else None)
        if not injected:
            # The sum's two addends share its cotangent: one buffer, read by both, a narrower branch's in
            # its own dtype.
            return dstream, dstream.astype(branch.dtype), dscale
        # The write's rounding passes its cotangent on unchanged: the injection's is the streams' times the
        # branch summed over the features, in the norm's reverse launch as it forms the streams' (`branch`),
        # never read back; the branch's the streams' times each group's injection summed over the groups, in
        # fp32 from the streams' cotangent. Each rounded to its operand's dtype once any shards' partials are
        # summed (`_typed`).
        dbranch = jnp.sum(dstream.astype(jnp.float32) * injected[0].astype(jnp.float32)[..., None], axis=-2)
        return dstream, dbranch, dinject, dscale

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order",
                           meaning=_Stored(portable, norm, len(operands) - 1)),
                 _realized(forward, _typed(backward, parameters=1)))
    return _per_shard(local, axes, operands, (False,) * (len(operands) - 1) + (True,),
                      _norm_whole(x, scale, inject))


def collapsed_rms_norm(streams, pre, scale, epsilon: float, dtype, offset: bool, after_cast: bool,
                       portable, *, axes=None, weight_first: bool = False, epilogue=None,
                       kernel: str = 'rime'):
    """A hyper-connection's read and its norm fused: `(read, y)`, via `kernel` (`'rime'` or `'pallas'`)."""
    norm = _norm(epsilon, dtype, offset, after_cast, scale)._replace(weight_first=weight_first,
                                                                    epilogue=epilogue, kernel=kernel)

    def forward(streams, pre, scale):
        outputs, mean_square = _collapsed_with_mean_square(streams, pre, scale, norm)
        return outputs, (mean_square,)

    def backward(saved, operands, cotangents):
        (mean_square,) = saved
        streams, pre, scale = operands
        dread, dy = map(_cotangent, cotangents)
        return _collapsed_backward_call(streams, pre, scale, mean_square, dy, dread, norm)

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order",
                           meaning=_Stored(portable, norm, 2, collapsed=True)),
                 _realized(forward, _typed(backward, parameters=1)))
    return _per_shard(local, _parted_axes(axes), (streams, pre, scale), (False, False, True), 2, kept=1)


def _parted_axes(axes):
    """The logical axes of an operand whose parts lie before its features (a packed projection's pair, a
    hyper-connection's streams) from those of its features' result (`axes`, None for none): its parts' axis
    named by none."""
    return None if not axes else (*axes[:-1], None, axes[-1])


def rms_norm(x, scale, epsilon: float, dtype, offset: bool, after_cast: bool, portable, *, axes=None,
             inverse_rounded: bool = False, weight_first: bool = False, epilogue=None, total=None):
    """The fused RMSNorm alone, Rime's launches: each row's sum of squares read from `total` (`[..., 1]`
    fp32, a projection's epilogue's) where given."""
    norm = _norm(epsilon, dtype, offset, after_cast, scale)._replace(
        inverse_rounded=inverse_rounded, weight_first=weight_first, epilogue=epilogue)
    return _normed(norm, portable, axes, x, None, scale, total=total)


def gated_rms_norm(x, gate, scale, epsilon: float, dtype, activation: str, portable, *, axes=None,
                   form: str = 'gate after'):
    """The gated RMSNorm fused, Rime's launches."""
    if form not in GATED_FORMS:
        raise ValueError(f"a gated norm's form is one of {GATED_FORMS}, not {form!r}")
    norm = _norm(epsilon, dtype, offset=False, after_cast=False, scale=scale, activation=activation)._replace(
        gate_first=form.startswith('gate first'), rounded=form.endswith('rounded'))
    return _normed(norm, portable, axes, x, gate, scale)


def _normed(norm: _Norm, portable, axes, x, gate, scale, *, total=None):
    """`norm`'s launch over `x` (gated by `gate`, None for none) and the weight `scale`, bound by its
    meaning, `portable` over the same operands (`x, scale` or `x, gate, scale`), each map's shard its own
    rows (`_per_shard`): its forward the norm and each row's mean square, its reverse every operand's
    cotangent in one pass."""
    projected = total is not None
    operands = (x, total, scale) if projected else (x, scale) if gate is None else (x, gate, scale)

    # The rules read whether the norm is gated from their own operands' count, closing over no array (a
    # closure's arrays key its bound spans, `derivatives.bind`).
    def forward(*operands):
        x, *side, scale = operands
        gate, total = (None, side[0]) if projected else (side[0] if side else None, None)
        (_, y), mean_square = _rms_with_mean_square(x, None, scale, gate, norm, total=total)
        return y, mean_square

    def backward(mean_square, operands, dy):
        x, *side, scale = operands
        gate = side[0] if side and not projected else None
        dx, dgate, dscale, _ = _rms_backward_call(x, scale, gate, mean_square, dy, None, norm)
        return (dx, dgate, dscale) if side else (dx, dscale)

    def projected_meaning(rows, total, weight):
        return portable(rows, None if weight is None else weight.astype(norm.stored))

    meaning = projected_meaning if projected else _Stored(portable, norm, len(operands) - 1,
                                                         gated=gate is not None)
    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=meaning),
                 _realized(forward, _typed(backward, parameters=1)))
    return _per_shard(local, axes, operands, (False,) * (len(operands) - 1) + (True,),
                      _norm_whole(x, scale, None))


def swiglu(gate, up, portable, *, axes=None, implementation=None):
    """The fused SiLU product, Rime's launch (`rime.swiglu`) of a gate and up (of two dtypes, their
    product promoted and each gradient its operand's), where `implementation` resolves it (`swiglu_kernel`;
    None, the launch itself), else `portable(gate, up)`, its arithmetic in XLA."""
    if implementation is not None and swiglu_kernel(implementation, gate, up, axes=axes) == 'xla':
        return portable(gate, up)

    def rows(value):  # each shard's `[..., H]` as the launch's `[rows, H]`
        return value.reshape(-1, value.shape[-1])

    def forward(gate, up):
        return _rime_rows.rime_swiglu_fwd(rows(gate), rows(up)).reshape(gate.shape), ()

    def backward(saved, operands, dy):
        del saved
        gate, up = operands
        dg, du = _rime_rows.rime_swiglu_bwd(rows(gate), rows(up), rows(dy))
        return dg.reshape(gate.shape), du.reshape(up.shape)

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=portable),
                 _realized(forward, _typed(backward)))
    return _per_shard(local, axes, (gate, up), (False, False))


def packed_swiglu(gate_up, portable, *, axes=None, implementation=None):
    """`swiglu` of one packed projection's `[..., 2, H]` output, read and written in its packed layout."""
    specs = _packed_specs(axes, gate_up)
    if implementation is not None and _packed_choice(implementation, gate_up, specs) == 'xla':
        return portable(gate_up)

    def rows(gate_up):  # each shard's `[..., 2, H]` as the launch's `[rows, 2 * H]`
        return gate_up.reshape(math.prod(gate_up.shape[:-2]), 2 * gate_up.shape[-1])

    def forward(gate_up):
        return _rime_rows.rime_swiglu_fwd(rows(gate_up)).reshape(gate_up.shape[:-2] + gate_up.shape[-1:]), ()

    def backward(saved, operands, dy):
        del saved
        (gate_up,) = operands
        gradient = _rime_rows.rime_swiglu_bwd(rows(gate_up), None, dy.reshape(-1, dy.shape[-1]))
        assert isinstance(gradient, jax.Array)
        return gradient.reshape(gate_up.shape),

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=portable),
                 _realized(forward, _typed(backward)))
    with typed_mesh(gate_up):
        if not automatic_axes():
            return local(gate_up)
        if specs is None:
            raise ValueError("a mesh splits the packed SwiGLU's operands without named logical axes or an "
                             "explicit placement leaving the pair axis whole")
        in_spec, out_spec = specs
        return manual_map(local, (in_spec,), out_spec)(gate_up)


@dataclasses.dataclass(frozen=True)
class SinkhornCase:
    """A softmax normalized by Sinkhorn's alternating sums as its selector reads it (`SINKHORN`): its logits'
    `dtypes`, whether they hold nonempty `size` x `size` matrices (`square`), its alternations (`iters`) and
    whether their mesh placement fits (`placed`)."""
    dtypes: tuple[np.dtype, ...]
    placed: bool
    square: bool = False
    size: int = 0
    iters: int = 0


SINKHORN_SUPPORTS: tuple[Requirement[SinkhornCase], ...] = (
    *_dtype_requirements('Sinkhorn', SinkhornCase),
    Requirement('shape', lambda case: case.square,
                "the Sinkhorn kernel takes nonempty square [..., H, H] matrices", row=INHERENT),
    Requirement('placement', lambda case: case.placed,
                "a mesh splits the Sinkhorn logits by automatic axes the caller does not name", row=INHERENT),
)
RIME_SINKHORN = _rime_rows.rime_kernel(
    SINKHORN_SUPPORTS, _rime_rows.plan_sinkhorn_case,
    lambda case: f"rime.sinkhorn declined [{case.size}, {case.size}] at {case.iters} iters")
SINKHORN: Op[SinkhornCase] = Op(
    Choice.SINKHORN, (RIME_SINKHORN, Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if _rime_rows.target_sm() is not None else 'xla')
"""The Sinkhorn selector: Rime's launch (`rime.sinkhorn`) on a GPU, else XLA's loop; a GPU's call Rime's
launch refuses (its planner's, or a jaxlib lowering no Rime composite) XLA's with that refusal on its
route."""


def sinkhorn_kernel(implementation: str, logits, iters: int, *, axes=None) -> str:
    """Resolve Sinkhorn normalization (`rime` or `xla`)."""
    size = logits.shape[-1] if logits.ndim >= 2 else 0
    case = SinkhornCase(dtypes=(jnp.dtype(logits.dtype),),
                        placed=rows_placed((logits,), shard_spec(axes, logits)),
                        square=logits.shape[-2:] == (size, size) and size > 0 and logits.size > 0,
                        size=size, iters=iters)
    return _selected(SINKHORN, case, implementation)


def softmax_sinkhorn(logits, iters: int, eps: float, portable, *, axes=None):
    """Each row's softmax of `logits` `[..., H, H]` plus `eps`, normalized alternately `iters` times, in one
    Rime launch a pass (`rime.sinkhorn`), `portable(logits)` its arithmetic in XLA."""
    size = logits.shape[-1]

    def forward(logits):
        return _rime_rows.rime_sinkhorn_fwd(logits, size, iters, eps), ()

    def backward(saved, operands, cotangent):
        del saved
        (logits,) = operands
        if (cotangent := _cotangent(cotangent)) is None:
            return jnp.zeros_like(logits),
        return _rime_rows.rime_sinkhorn_bwd(logits, cotangent, size, iters, eps),

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=portable),
                 _realized(forward, _typed(backward)))
    return _per_shard(local, axes, (logits,), (False,), 2)


@dataclasses.dataclass(frozen=True)
class BlendCase:
    """A cross-pass memory's blend as its selector reads it (`MEMORY_BLEND`): the `dtypes` it reads, whether
    its operands are laid as the launch reads them (`shape_fits`), whether their mesh placement fits, and its
    lanes (`size`)."""
    dtypes: tuple[np.dtype, ...]
    shape_fits: bool
    placed: bool
    size: int = 0


BLEND_SUPPORTS: tuple[Requirement[BlendCase], ...] = (
    *_dtype_requirements('the memory blend', BlendCase),
    Requirement('shape', lambda case: case.shape_fits,
                "the memory blend takes nonempty lanes [H, ..., D], a mixing [..., H, H], rates [..., H] and "
                "a total [..., D] over the same rows", row=INHERENT),
    Requirement('placement', lambda case: case.placed,
                "a mesh splits the memory blend's operands by automatic axes the caller does not name",
                row=INHERENT),
)
RIME_BLEND = _rime_rows.rime_kernel(
    BLEND_SUPPORTS, _rime_rows.plan_blend_case,
    "rime.mhc_stream_mix requires its lanes' and total's dtypes admitted by the native planner")
MEMORY_BLEND: Op[BlendCase] = Op(
    Choice.MEMORY_BLEND, (RIME_BLEND, Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if _rime_rows.target_sm() is not None else 'xla')
"""The memory blend selector: Rime's launch (`rime.mhc_stream_mix`) on a GPU, else XLA's arithmetic; a GPU's
call Rime's planner declines XLA's with that refusal on its route."""


def blend_kernel(implementation: str, lanes, mixing, rate, total, *, axes=None) -> str:
    """Resolve cross-pass memory blend (`rime` or `xla`)."""
    size, rows = (lanes.shape[0], lanes.shape[1:-1]) if lanes.ndim >= 2 else (0, ())
    case = BlendCase(dtypes=tuple(jnp.dtype(each.dtype) for each in (lanes, mixing, rate, total)),
                     shape_fits=(size > 0 and lanes.size > 0 and mixing.shape == (*rows, size, size)
                                 and rate.shape == (*rows, size) and total.shape == lanes.shape[1:]),
                     placed=rows_placed((total, mixing, rate), shard_spec(axes, total)),
                     size=size)
    return _selected(MEMORY_BLEND, case, implementation)


def memory_blend(lanes, mixing, rate, total, portable, *, axes=None):
    """Cross-pass memory blend, Rime's launches (`rime.mhc_stream_mix`)."""
    size = lanes.shape[0]

    def forward(lanes, mixing, rate, total):
        return _rime_rows.rime_memory_blend_fwd(lanes, mixing, rate, total), ()

    def backward(saved, operands, cotangent):
        del saved
        lanes, mixing, rate, total = operands
        if (cotangent := _cotangent(cotangent)) is None:
            return tuple(jnp.zeros_like(each) for each in operands)
        width = total.shape[-1]
        flat_lanes = lanes.reshape(size, -1, width)
        flat_mixing, flat_rate = mixing.reshape(-1, size * size), rate.reshape(-1, size)
        flat_total = total.reshape(-1, width)
        flat = cotangent.reshape(flat_lanes.shape)
        dlanes, dtotal = _rime_rows.rime_memory_blend_bwd(
            flat_mixing, flat_rate, flat, size, lanes.dtype, total.dtype)
        # The matrix's and the rates' cotangents, sums over the features in fp32: each lane's cotangent
        # against every lane, and against the total less its mixed lanes, subtracted before the sum (a
        # difference of the two sums cancels).
        wide = functools.partial(jnp.einsum, precision=EXACT_FLOAT32,
                                 preferred_element_type=jnp.float32)
        matrices = flat_mixing.reshape(-1, size, size).astype(jnp.float32)
        dmixing = (1 - flat_rate.astype(jnp.float32))[..., None] * wide('itd,jtd->tij', flat, flat_lanes)
        mixed = wide('tij,jtd->itd', matrices, flat_lanes)
        drate = wide('itd,itd->ti', flat, flat_total.astype(jnp.float32)[None] - mixed)
        return (dlanes.reshape(lanes.shape), dmixing.reshape(mixing.shape), drate.reshape(rate.shape),
                dtotal.reshape(total.shape))

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=portable),
                 _realized(forward, _typed(backward)))
    with typed_mesh(total):
        if not automatic_axes():
            return local(lanes, mixing, rate, total)
        # Each operand placed by the total's rows (`whole_rows`: a split of its features moved onto them),
        # the lanes' own axis and the features whole; the blend placed back as its lanes were given.
        # Every operand a token's own, the map and the blend placed back `reduced` as they all are.
        P = functools.partial(jax.sharding.PartitionSpec, reduced=reduced_by(lanes, mixing, rate, total))
        total, leading, _ = whole_rows(total, axes, 1)
        specs = (P(None, *leading, None), P(*leading, None, None), P(*leading, None), P(*leading, None))
        blended = manual_map(local, specs, specs[0])(lanes, mixing, rate, total)
    placed = explicit_spec(lanes)
    return blended if placed is None else jax.sharding.reshard(blended, jax.sharding.NamedSharding(
        placed.mesh, placed.spec.update(reduced=specs[0].reduced)))
