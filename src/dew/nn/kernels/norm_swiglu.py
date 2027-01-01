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
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero

from dew._rime import rows_dispatch as _rime_rows
from dew._rime.composites import common as rime_common
from dew.mesh import mesh_axes, spec_axes
from dew.nn.derivatives import Realization, Statement, bind, with_gradients_formed

from ..precision import declares_fp32_products, exact_float32
from ..sharding import (
    excess_axes,
    explicit_spec,
    manual_map,
    on_shards,
    reduced_by,
    shard_shapes,
    spec_partitions,
    split_axes,
    summed_to,
    typed_mesh,
    widened_whole,
)
from . import generation
from .generation import INHERENT, Choice
from .row_maps import mesh_anchor, shard_spec, whole_rows, whole_rows_plan
from .selection import Kernel, KernelRefused, Op, Refusal, Requirement, forced, select

DTYPES = (jnp.dtype(jnp.float32), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))


def _routed[C](op: Op[C], case: C, implementation: str) -> generation.Route:
    """The route `op` runs `case` by, reported as the target's (`selection.select`): the kernel a per-call
    `implementation` names, as the call's preference, a refused one handing the call to XLA with its
    refusal; for 'auto', the one `chosen` names, else the target's preference."""
    named(op, implementation)
    preference = {'auto': (), 'xla': ('xla',)}.get(implementation, (implementation, 'xla'))
    return select(op, case, preference=preference)


def _selected[C](op: Op[C], case: C, implementation: str) -> str:
    """The kernel `op` runs for `case` (`_routed`)."""
    return _routed(op, case, implementation).kernel


def named(op: Op, implementation: str) -> str:
    """`implementation`, refused unless it names one of `op`'s own kernels or 'auto': Rime's and XLA's."""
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
    the context's, else the one an Explicit operand's type places it on (`sharding.typed_mesh`, row 17924)."""
    with typed_mesh(mesh_anchor(*operands)):
        return not split_axes(*operands) or spec is not None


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
    with typed_mesh(mesh_anchor(*operands)):
        if not split_axes(*operands):
            return local(*operands)
        peers = tuple((op, 0) for pos, op in enumerate(operands[1:], start=1)
                      if op is not None and not replicated[pos])
        first, entries, placed = whole_rows(operands[0], axes, whole, *operands[1:], peers=peers)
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


def _norm_whole(scale, inject) -> int:
    """The last dimensions of a norm's rows each shard holds whole (`_per_shard`'s `whole`): its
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
    gated norm's `activation` (None for a plain one), and its launches as Rime's planner is asked of them
    (`launch`: its forward and reverse as its dispatch makes them, `_norm_launches`; None where the activation
    after it is no element program of its entry, which Rime's norm cannot run); every gated form
    (`GATED_FORMS`) the kernels take alike."""
    dtypes: tuple[np.dtype, ...]
    empty: bool
    scale_fits: bool
    branch_fits: bool
    gate_fits: bool
    placed: bool
    fp32_statistics: bool
    activation: str | None
    collapsed: bool = False
    """Whether its rows are a hyper-connection's streams it reads collapsed (`collapsed_rms_norm`)."""
    static_epsilon: bool = True
    """Whether epsilon is static or handled dynamically by the launch."""
    _epilogue_info: Callable[[], _rime_rows.Epilogue] | None = dataclasses.field(
        default=None, compare=False, repr=False)
    _make_launch: Callable[[], rime_common.Launch | None] | None = dataclasses.field(
        default=None, compare=False, repr=False)

    @property
    def untranslated(self) -> str | None:
        """Why Rime's element programs state no program of the activation after the norm
        (`rows_dispatch.epilogue_programs`), the whole norm then XLA's; None where they state one, or it has
        none."""
        return None if self._epilogue_info is None else self._epilogue_info().untranslated

    @property
    def launch(self) -> rime_common.Launch | None:
        return None if self._make_launch is None else self._make_launch()


GATED_FORMS = ('gate after', 'gate after, rounded', 'gate first', 'gate first, rounded')
"""A gated norm's forms (`dew.nn.norms.OutputNorm`): its gate after the weighted norm
(Qwen3-Next's) or before the norm (Mamba-2's), its weight wide or after the normalized rows round to the
output's dtype."""


def is_dynamic_epsilon(epsilon) -> bool:
    """Whether `epsilon` is an array/tracer/abstract operand (carried dynamically via supplied total
    without host sync) rather than a Python scalar float (kept as a static launch attribute)."""
    return isinstance(epsilon, jax.Array | np.ndarray | jax.ShapeDtypeStruct)


def norm_case(x, scale, dtype, axes, *, branch=None, gate=None, epilogue=None, fp32_statistics=True,
              activation=None, inject=None, supplied_total: bool = False, form: str = 'gate after',
              weight_offset: bool = False, after_cast: bool = False, inverse_rounded: bool = False,
              weight_first: bool = False, epsilon=None, stream_out: bool = False) -> NormCase:
    """Build `NormCase` for a plain, stream, injected, collapsed, or gated RMSNorm call."""
    dynamic_eps = is_dynamic_epsilon(epsilon)
    dynamic_total = (dynamic_eps and branch is None and inject is None
                     and not (gate is not None and form.startswith('gate first')))
    collapsed = branch is None and inject is not None
    norm_shape = (*x.shape[:-2], x.shape[-1]) if (collapsed and x.ndim >= 2) else x.shape
    epilogue_info = (None if epilogue is None
                     else functools.cache(lambda: _rime_rows.epilogue_programs(epilogue, shape=norm_shape)))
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
        placed=rows_placed((x, scale, branch, gate, inject),
                           shard_spec(axes, x, scale, branch, gate, inject,
                                      peers=tuple((op, 0) for op in (branch, gate, inject)
                                                  if op is not None))),
        fp32_statistics=fp32_statistics, activation=activation,
        collapsed=collapsed,
        static_epsilon=not dynamic_eps or dynamic_total,
        _epilogue_info=epilogue_info,
        _make_launch=functools.cache(lambda: _norm_launch(
            x, scale, dtype, branch, gate, epilogue, inject, activation=activation, form=form,
            weight_offset=weight_offset, after_cast=after_cast, inverse_rounded=inverse_rounded,
            weight_first=weight_first, supplied_total=supplied_total or dynamic_total,
            epilogue_info=None if epilogue_info is None else epilogue_info(), stream_out=stream_out)))


def _norm_launch(x, scale, dtype, branch, gate, epilogue, inject, *, activation, form: str,
                 weight_offset: bool, after_cast: bool, inverse_rounded: bool, weight_first: bool,
                 supplied_total: bool,
                 epilogue_info: _rime_rows.Epilogue | None = None,
                 stream_out: bool = False) -> rime_common.Launch | None:
    """A norm call's launches as Rime's planner is asked of them (`NormCase.launch`, `_norm_launches`), its
    epsilon, an attribute no plan reads, fp32's; None where the activation after it is no element program
    of its entry (`rows_dispatch.norm_rime_desc`)."""
    if _rime_rows.norm_rime_desc(x, scale, branch, gate, epilogue, inject,
                                 epilogue_info=epilogue_info) is None:
        return None
    norm = _norm(float(jnp.finfo(jnp.float32).eps), dtype, weight_offset, after_cast, scale,
                 'silu' if activation is None else activation)._replace(
        inverse_rounded=inverse_rounded, weight_first=weight_first, epilogue=epilogue,
        gate_first=form.startswith('gate first'), rounded=form.endswith('rounded'))
    total = jax.ShapeDtypeStruct((*x.shape[:-1], 1), jnp.float32) if supplied_total else None
    return rime_common.launch(_norm_launches, x, branch, scale, gate, inject, total, norm=norm,
                              stream_out=stream_out)


def _norm_launches(x, branch, scale, gate, inject, total, *, norm: "_Norm", stream_out: bool = False):
    """A norm's launches as its dispatch makes them, forward then reverse, every cotangent given: a
    hyper-connection's collapsed read's (`collapsed_rms_norm`), a seam's (`stream_rms_norm`, an injected
    branch's included) or a plain, projected or gated one's (`_normed`)."""
    if branch is None and inject is not None:
        weights = collapsed_weights(x, inject)
        (read, y), mean_square = _collapsed_with_mean_square(x, weights, scale, norm)
        return _collapsed_backward_call(x, weights, scale, mean_square, y, read, norm)
    (stream, y), mean_square = _rms_with_mean_square(x, branch, scale, gate, norm, inject=inject, total=total)
    ds = stream if (branch is not None or stream_out) else None
    return _rms_backward_call(stream, scale, gate, mean_square, y, ds, norm,
                              branch=None if inject is None else branch)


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

RIME_NORM = _rime_rows.rime_kernel(
    (*NORM_SUPPORTS,
     Requirement[NormCase](
         'epsilon', lambda case: case.static_epsilon,
         "a dynamic epsilon requires an RMSNorm without residual branch, injection, or gate-first",
         row=INHERENT),
     Requirement[NormCase](
         'program', lambda case: case.untranslated is None,
         lambda case: (
             f"Rime's element programs state no program of the activation after the norm, "
             f"so the norm runs with it in XLA: {case.untranslated}"
         ),
         row='ledger 19967')),
    _rime_rows.launch_declined, "row norm")

NORM: Op[NormCase] = Op(
    Choice.RMS_NORM, (RIME_NORM, Kernel('xla', (), generic=True, portable=True)),
    lambda case: RIME_NORM.name if _rime_rows.target_sm() is not None else 'xla')
"""The active GPU planner considers every supported input dtype and both directions."""


def rms_kernel(implementation: str, x, scale, dtype, fp32_statistics: bool, *, branch=None, axes=None,
               epilogue=None, inject=None, supplied_total: bool = False, weight_offset: bool = False,
               after_cast: bool = False, inverse_rounded: bool = False, weight_first: bool = False,
               epsilon=None, stream_out: bool = False) -> str:
    """Resolve RMSNorm (`rime` or `xla`) without changing its arithmetic."""
    case = norm_case(x, scale, dtype, axes, branch=branch, epilogue=epilogue,
                     fp32_statistics=fp32_statistics, inject=inject, supplied_total=supplied_total,
                     weight_offset=weight_offset, after_cast=after_cast,
                     inverse_rounded=inverse_rounded, weight_first=weight_first, epsilon=epsilon,
                     stream_out=stream_out)
    return _selected(NORM, case, implementation)


def supplied_total_refused(implementation: str, x, scale, dtype, fp32_statistics: bool = True, *,
                           dynamic_epsilon: bool = False) -> Refusal | None:
    """Why the norm's resolved kernel reads no sum of squares a GEMM supplies, None where Rime's launch reads
    it (`has_total`), its first pass skipped. Where that launch refuses the norm, whether its call falls back
    to XLA or, `chosen`, raises, the answer is that refusal, its code and row kept: the choice asking is
    another's (`fused_gemm.StoredLaunch`)."""
    unread = Refusal('consumer', "the norm after the projection reads no supplied sum of squares")
    explicit = generation.kernel_named(Choice.RMS_NORM)
    if (implementation if explicit is None else explicit) not in ('auto', RIME_NORM.name):
        return unread
    eps = jax.ShapeDtypeStruct((), jnp.float32) if dynamic_epsilon else None
    case = norm_case(x, scale, dtype, None, fp32_statistics=fp32_statistics, supplied_total=True, epsilon=eps)
    try:
        route = _routed(NORM, case, implementation)
    except KernelRefused as refused:
        found = refused.first
    else:
        if route.kernel == RIME_NORM.name:
            return None
        found = route.refusal
    return unread if found is None else dataclasses.replace(found, detail=f"{unread.detail}: {found.detail}")


def collapsed_rms_kernel(implementation: str, streams, pre, scale, dtype, fp32_statistics: bool, *, axes=None,
                         epilogue=None, weight_offset: bool = False, after_cast: bool = False,
                         weight_first: bool = False, epsilon=None) -> str:
    """Resolve a hyper-connection's read and its norm (`collapsed_rms_norm`) through `NORM`."""
    return rms_kernel(implementation, streams, scale, dtype, fp32_statistics, axes=_parted_axes(axes),
                      epilogue=epilogue, inject=pre, weight_offset=weight_offset,
                      after_cast=after_cast, weight_first=weight_first, epsilon=epsilon)


def gated_rms_kernel(implementation: str, x, gate, scale, dtype, activation: str, *, axes=None,
                     form: str = 'gate after', epsilon=None) -> str:
    """Resolve the gated RMSNorm (`gated_rms_norm`), of any form (`GATED_FORMS`), through `NORM`."""
    return _selected(NORM, norm_case(x, scale, dtype, axes, gate=gate, activation=activation, form=form,
                                     epsilon=epsilon), implementation)


@dataclasses.dataclass(frozen=True)
class SwigluCase:
    """A SiLU product as the SwiGLU selector reads it (`SWIGLU`): its operands' `dtypes`, whether they share a
    shape the kernel reads (`shape_fits`) and whether their mesh placement fits (`placed`), and its launches
    as Rime's planner is asked of them (`launch`, `_swiglu_launches`)."""
    dtypes: tuple[np.dtype, ...]
    shape_fits: bool
    placed: bool
    packed: bool = False
    launch: rime_common.Launch | None = dataclasses.field(default=None, compare=False, repr=False)


SWIGLU_SUPPORTS: tuple[Requirement[SwigluCase], ...] = (
    *_dtype_requirements('SwiGLU', SwigluCase),
    Requirement('shape', lambda case: case.shape_fits,
                "SwiGLU needs nonempty equal shapes, not broadcasting, or a packed [..., 2, H] gate and up",
                row=INHERENT),
    Requirement('placement', lambda case: case.placed,
                "a mesh splits SwiGLU's operands by automatic axes the caller does not name", row=INHERENT),
)
"""The fused SiLU products' requirements: fp32, bf16 or fp16 operands of one shape (mixed ones apart, their
product promoted), apart or packed, placed as the kernel reads them; Rime's planner the rest
(`_swiglu_launches`)."""


def _swiglu_launches(gate, up):
    """A SiLU product's launches as its dispatch makes them over its rows (`swiglu`, `packed_swiglu`: a
    packed `[rows, 2 * H]` pair where `up` is None), forward then reverse."""
    out = _rime_rows.rime_swiglu_fwd(gate, up)
    return _rime_rows.rime_swiglu_bwd(gate, up, out)


RIME_SWIGLU = _rime_rows.rime_kernel(SWIGLU_SUPPORTS, _rime_rows.launch_declined, "SwiGLU")

SWIGLU: Op[SwigluCase] = Op(
    Choice.SWIGLU, (RIME_SWIGLU, Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if _rime_rows.target_sm() is not None else 'xla')
"""The SwiGLU selector: Rime's launch (`rime.swiglu`) on a GPU, else XLA's product; a GPU's call Rime's launch
refuses (its planner's refusal, or a jaxlib lowering no Rime composite) XLA's with that refusal on its
route."""


def swiglu_kernel(implementation: str, gate, up, *, axes=None) -> str:
    """Resolve the SiLU product (`rime` or `xla`)."""
    dts = (jnp.dtype(gate.dtype), jnp.dtype(up.dtype))
    shape_fits = gate.shape == up.shape and bool(gate.shape) and gate.size > 0
    rows = (math.prod(gate.shape[:-1]), gate.shape[-1]) if shape_fits else None
    case = SwigluCase(dtypes=dts, shape_fits=shape_fits,
                      placed=rows_placed((gate, up), shard_spec(axes, gate, up, peers=((up, 0),))),
                      packed=False,
                      launch=None if rows is None else rime_common.launch(
                          _swiglu_launches, *(jax.ShapeDtypeStruct(rows, each) for each in dts)))
    return _selected(SWIGLU, case, implementation)


def _packed_choice(implementation, gate_up, specs) -> str:
    dt = jnp.dtype(gate_up.dtype)
    shape_fits = gate_up.ndim >= 2 and gate_up.shape[-2] == 2 and gate_up.size > 0
    rows = jax.ShapeDtypeStruct((math.prod(gate_up.shape[:-2]), 2 * gate_up.shape[-1]), dt)
    case = SwigluCase(dtypes=(dt,), shape_fits=shape_fits,
                      placed=rows_placed((gate_up,), None if specs is None else specs[0]), packed=True,
                      launch=rime_common.launch(_swiglu_launches, rows, None) if shape_fits else None)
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
    meaning. Its value is its primal too, where no derivative is taken."""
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
    """`(read, y)` and each row's mean square with epsilon: Rime's launch (`rime.mhc_collapsed_norm`)."""
    return _rime_rows.rime_collapsed_fwd(streams, pre, scale, norm)


def _collapsed_backward_call(streams, pre, scale, mean_square, dy, dread, norm: _Norm):
    """The streams' cotangent, `pre`'s (fp32) and the weight's: the read's (the norm's plus `dread`, None for
    none) times each stream's weight, and each stream times it summed along its features, Rime's launch;
    with no norm cotangent, the read's alone in XLA."""
    *lead, _, width = streams.shape
    if dy is None:
        read = jnp.zeros((*lead, width), jnp.float32) if dread is None else dread.astype(jnp.float32)
        dstreams = (pre.astype(jnp.float32)[..., None] * read[..., None, :]).astype(streams.dtype)
        dpre = jnp.sum(streams.astype(jnp.float32) * read[..., None, :], axis=-1)
        return dstreams, dpre, None if scale is None else jnp.zeros_like(scale)
    return _rime_rows.rime_collapsed_bwd(streams, pre, scale, mean_square, dy, dread, norm)


def _cotangent(value):
    return None if isinstance(value, SymbolicZero) else value


def _norm(epsilon: float, dtype, offset: bool, after_cast: bool, scale, activation: str = 'silu') -> _Norm:
    stored = jnp.dtype(jnp.float32 if scale is None else scale.dtype).name
    return _Norm(float(epsilon), jnp.dtype(dtype).name, offset, stored, after_cast, activation)


@dataclasses.dataclass(frozen=True)
class _Stored:
    """A fused norm's meaning (its launch's `Statement.meaning`): `portable` given the weight, its `at`th
    operand, in its stored dtype (a sharded call may have widened it before the map so the transpose can sum
    its weight partials before rounding)."""
    portable: Callable
    norm: _Norm
    at: int

    def __call__(self, *operands):
        weight = operands[self.at]
        stored = None if weight is None else weight.astype(self.norm.stored)
        return self.portable(*operands[:self.at], stored, *operands[self.at + 1:])


@dataclasses.dataclass(frozen=True)
class _PlainSeam:
    """Two-argument `(x, scale)` wrapper around a seam's `(x, None, scale)` portable reference."""

    portable: Callable

    def __call__(self, x, scale):
        return self.portable(x, None, scale)


def stream_rms_norm(x, branch, scale, epsilon: float, dtype, offset: bool, after_cast: bool, portable, *,
                    inject=None, axes=None, weight_first: bool = False, epilogue=None,
                    stream_out: bool = False):
    """The pre-norm seam fused: `(stream, y)`, Rime's launches."""
    if branch is None and not stream_out:
        return x, rms_norm(x, scale, epsilon, dtype, offset, after_cast,
                           lambda x, scale: portable(x, None, scale)[1], axes=axes, weight_first=weight_first,
                           epilogue=epilogue)
    norm = _norm(epsilon, dtype, offset, after_cast, scale)._replace(weight_first=weight_first,
                                                                    epilogue=epilogue)
    if branch is None:
        operands = (x, scale)

        def forward_plain(x, scale):
            outputs, mean_square = _rms_with_mean_square(x, None, scale, None, norm)
            return outputs, (mean_square,)

        def backward_plain(saved, operands, cotangents):
            (mean_square,) = saved
            x, scale = operands
            ds, dy = map(_cotangent, cotangents)
            dx, _, dscale, _ = _rms_backward_call(x, scale, None, mean_square, dy, ds, norm)
            return dx, dscale

        local = bind(Statement("test_the_fused_norms_and_products_hold_every_order",
                               meaning=_Stored(_PlainSeam(portable), norm, 1)),
                     _realized(forward_plain, _typed(backward_plain, parameters=1)))
        return _per_shard(local, axes, operands, (False, True), _norm_whole(scale, None))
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
                      _norm_whole(scale, inject))


def collapsed_weights(streams, pre):
    """The weights a collapsed norm's launch reads (`collapsed_rms_norm`), a stream's a token, as its rows
    lie: `pre` `[..., H]` over `streams` `[..., H, D]`, weights every token shares broadcast over them, as
    `hyper_connections.collapse_by` reads them."""
    return jnp.broadcast_to(pre, streams.shape[:-1])


def collapsed_rms_norm(streams, pre, scale, epsilon: float, dtype, offset: bool, after_cast: bool,
                       portable, *, axes=None, weight_first: bool = False, epilogue=None):
    """A hyper-connection's read and its norm fused: `(read, y)`, Rime's launches."""
    norm = _norm(epsilon, dtype, offset, after_cast, scale)._replace(weight_first=weight_first,
                                                                    epilogue=epilogue)

    def forward(streams, pre, scale):
        outputs, mean_square = _collapsed_with_mean_square(streams, pre, scale, norm)
        return outputs, (mean_square,)

    def backward(saved, operands, cotangents):
        (mean_square,) = saved
        streams, pre, scale = operands
        dread, dy = map(_cotangent, cotangents)
        return _collapsed_backward_call(streams, pre, scale, mean_square, dy, dread, norm)

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order",
                           meaning=_Stored(portable, norm, 2)),
                 _realized(forward, _typed(backward, parameters=1)))
    return _per_shard(local, _parted_axes(axes), (streams, pre, scale), (False, False, True), 2, kept=1)


def _parted_axes(axes):
    """The logical axes of an operand whose parts lie before its features (a packed projection's pair, a
    hyper-connection's streams) from those of its features' result (`axes`, None for none): its parts' axis
    named by none."""
    return None if not axes else (*axes[:-1], None, axes[-1])


def rms_norm(x, scale, epsilon: float | jax.Array, dtype, offset: bool, after_cast: bool, portable, *,
             axes=None, inverse_rounded: bool = False, weight_first: bool = False, epilogue=None,
             total=None):
    """The fused RMSNorm alone, Rime's launches: each row's sum of squares read from `total` (`[..., 1]`
    fp32, a projection's epilogue's) where given; an array/traced `epsilon` is carried dynamically through
    `total` without host sync while keeping Python scalar float `epsilon` static."""
    if is_dynamic_epsilon(epsilon):
        norm = _norm(0.0, dtype, offset, after_cast, scale)._replace(
            inverse_rounded=inverse_rounded, weight_first=weight_first, epilogue=epilogue)
        return _normed(norm, portable, axes, x, None, scale, total=total, dynamic_eps=epsilon)
    norm = _norm(float(epsilon), dtype, offset, after_cast, scale)._replace(
        inverse_rounded=inverse_rounded, weight_first=weight_first, epilogue=epilogue)
    return _normed(norm, portable, axes, x, None, scale, total=total)


def gated_rms_norm(x, gate, scale, epsilon: float | jax.Array, dtype, activation: str, portable, *,
                   axes=None, form: str = 'gate after'):
    """The gated RMSNorm fused, Rime's launches."""
    if form not in GATED_FORMS:
        raise ValueError(f"a gated norm's form is one of {GATED_FORMS}, not {form!r}")
    if is_dynamic_epsilon(epsilon):
        norm = _norm(0.0, dtype, offset=False, after_cast=False, scale=scale, activation=activation)._replace(
            gate_first=form.startswith('gate first'), rounded=form.endswith('rounded'))
        return _normed(norm, portable, axes, x, gate, scale, dynamic_eps=epsilon)
    norm = _norm(float(epsilon), dtype, offset=False, after_cast=False, scale=scale,
                 activation=activation)._replace(
        gate_first=form.startswith('gate first'), rounded=form.endswith('rounded'))
    return _normed(norm, portable, axes, x, gate, scale)


def _normed(norm: _Norm, portable, axes, x, gate, scale, *, total=None, dynamic_eps=None):
    """`norm`'s launch over `x` (gated by `gate`, None for none) and the weight `scale`, bound by its
    meaning, `portable` over the same operands (`x, scale` or `x, gate, scale`), each map's shard its own
    rows (`_per_shard`): its forward the norm and each row's mean square, its reverse every operand's
    cotangent in one pass."""
    projected = total is not None
    gated = gate is not None
    if dynamic_eps is not None:
        eps_whole = dynamic_eps.ndim == 0 or dynamic_eps.size == 1
        eps_op = dynamic_eps if eps_whole else jnp.broadcast_to(dynamic_eps, (*x.shape[:-1], 1))
        operands = ((x, total, eps_op, scale) if projected
                    else (x, gate, eps_op, scale) if gated else (x, eps_op, scale))
        has_side = projected or gated

        def dyn_meaning(*ops):
            rows, *side, eps_val, weight = ops
            stored = None if weight is None else weight.astype(norm.stored)
            if gated:
                return portable(rows, side[0], stored, eps_val)
            return portable(rows, stored, eps_val)

        def dyn_forward(*ops):
            x_in, *side, eps_val, sc = ops
            gate_in = side[0] if (side and not projected) else None
            base_total = (side[0].astype(jnp.float32) if projected
                          else jnp.sum(jnp.square(x_in.astype(jnp.float32)), axis=-1, keepdims=True))
            dyn_total = base_total + float(x_in.shape[-1]) * jnp.asarray(eps_val, jnp.float32)
            (_, y), mean_square = _rms_with_mean_square(x_in, None, sc, gate_in, norm, total=dyn_total)
            return y, mean_square

        def dyn_backward(mean_square, ops, dy):
            x_in, *side, eps_val, sc = ops
            gate_in = side[0] if (side and not projected) else None
            dy = _cotangent(dy)
            dx, dgate, dscale, _ = _rms_backward_call(x_in, sc, gate_in, mean_square, dy, None, norm)
            if dy is None:
                d_eps = jnp.zeros_like(eps_val)
            else:
                _, pull = jax.vjp(lambda e: dyn_meaning(x_in, *side, e, sc), eps_val)
                (d_eps,) = pull(dy.astype(norm.dtype))
            if projected:
                return dx, None, d_eps, dscale
            return (dx, dgate, d_eps, dscale) if has_side else (dx, d_eps, dscale)

        local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=dyn_meaning),
                     _realized(dyn_forward, _typed(dyn_backward, parameters=2 if eps_whole else 1)))
        whole_flags = (False, False, eps_whole, True) if has_side else (False, eps_whole, True)
        return _per_shard(local, axes, operands, whole_flags, _norm_whole(scale, None))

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

    meaning = projected_meaning if projected else _Stored(portable, norm, len(operands) - 1)
    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=meaning),
                 _realized(forward, _typed(backward, parameters=1)))
    return _per_shard(local, axes, operands, (False,) * (len(operands) - 1) + (True,),
                      _norm_whole(scale, None))


def swiglu(gate, up, portable, *, axes=None, implementation=None):
    """The fused SiLU product, Rime's launch (`rime.swiglu`) of a gate and up (of two dtypes, their
    product promoted and each gradient its operand's), where `implementation` resolves it (`swiglu_kernel`;
    None, the launch itself), else `portable(gate, up)`, its arithmetic in XLA."""
    if implementation is not None and swiglu_kernel(implementation, gate, up, axes=axes) == 'xla':
        if implementation == 'xla' or forced(Choice.SWIGLU) == 'xla':
            from dew._rime.composites.common import xla_passthrough

            return xla_passthrough(portable, gate, up)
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
        if implementation == 'xla' or forced(Choice.SWIGLU) == 'xla':
            from dew._rime.composites.common import xla_passthrough

            return xla_passthrough(portable, gate_up)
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
        if not split_axes(gate_up):
            return local(gate_up)
        if specs is None:
            raise ValueError("a mesh splits the packed SwiGLU's operands without named logical axes or an "
                             "explicit placement leaving the pair axis whole")
        in_spec, out_spec = specs
        return manual_map(local, (in_spec,), out_spec)(gate_up)


@dataclasses.dataclass(frozen=True)
class SinkhornCase:
    """A softmax normalized by Sinkhorn's alternating sums as its selector reads it (`SINKHORN`): its logits'
    `dtypes`, whether they hold nonempty `size` x `size` matrices (`square`), its alternations (`iters`),
    whether their mesh placement fits (`placed`), and its launches as Rime's planner is asked of them
    (`launch`, `_sinkhorn_launches`)."""
    dtypes: tuple[np.dtype, ...]
    placed: bool
    square: bool = False
    size: int = 0
    iters: int = 0
    launch: rime_common.Launch | None = dataclasses.field(default=None, compare=False, repr=False)


SINKHORN_SUPPORTS: tuple[Requirement[SinkhornCase], ...] = (
    *_dtype_requirements('Sinkhorn', SinkhornCase),
    Requirement('shape', lambda case: case.square,
                "the Sinkhorn kernel takes nonempty square [..., H, H] matrices", row=INHERENT),
    Requirement('placement', lambda case: case.placed,
                "a mesh splits the Sinkhorn logits by automatic axes the caller does not name", row=INHERENT),
)
def _sinkhorn_launches(logits, *, size: int, iters: int, eps: float):
    """A Sinkhorn normalization's launches as its dispatch makes them (`softmax_sinkhorn`), forward then
    reverse."""
    out = _rime_rows.rime_sinkhorn_fwd(logits, size, iters, eps)
    return _rime_rows.rime_sinkhorn_bwd(logits, out, size, iters, eps)


RIME_SINKHORN = _rime_rows.rime_kernel(SINKHORN_SUPPORTS, _rime_rows.launch_declined, "Sinkhorn")
SINKHORN: Op[SinkhornCase] = Op(
    Choice.SINKHORN, (RIME_SINKHORN, Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if _rime_rows.target_sm() is not None else 'xla')
"""The Sinkhorn selector: Rime's launch (`rime.sinkhorn`) on a GPU, else XLA's loop; a GPU's call Rime's
launch refuses (its planner's, or a jaxlib lowering no Rime composite) XLA's with that refusal on its
route."""


def sinkhorn_kernel(implementation: str, logits, iters: int, eps: float, *, axes=None) -> str:
    """Resolve Sinkhorn normalization (`rime` or `xla`) of `logits` at `iters` alternations and `eps`."""
    size = logits.shape[-1] if logits.ndim >= 2 else 0
    square = logits.shape[-2:] == (size, size) and size > 0 and logits.size > 0
    case = SinkhornCase(dtypes=(jnp.dtype(logits.dtype),),
                        placed=rows_placed((logits,), shard_spec(axes, logits)), square=square,
                        size=size, iters=iters,
                        launch=rime_common.launch(_sinkhorn_launches, logits, size=size, iters=iters,
                                                  eps=float(eps)) if square else None)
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
    its operands are laid as the launch reads them (`shape_fits`), whether their mesh placement fits, its
    lanes (`size`), and its launches as Rime's planner is asked of them (`launch`, `_blend_launches`)."""
    dtypes: tuple[np.dtype, ...]
    shape_fits: bool
    placed: bool
    size: int = 0
    launch: rime_common.Launch | None = dataclasses.field(default=None, compare=False, repr=False)


BLEND_SUPPORTS: tuple[Requirement[BlendCase], ...] = (
    *_dtype_requirements('the memory blend', BlendCase),
    Requirement('shape', lambda case: case.shape_fits,
                "the memory blend takes nonempty lanes [H, ..., D], a mixing [..., H, H], rates [..., H] and "
                "a total [..., D] over the same rows", row=INHERENT),
    Requirement('placement', lambda case: case.placed,
                "a mesh splits the memory blend's operands by automatic axes the caller does not name",
                row=INHERENT),
)
def _blend_launches(lanes, mixing, rate, total):
    """A memory blend's launches as its dispatch makes them (`memory_blend`), forward then reverse."""
    size, width = lanes.shape[0], total.shape[-1]
    out = _rime_rows.rime_memory_blend_fwd(lanes, mixing, rate, total)
    return _rime_rows.rime_memory_blend_bwd(mixing.reshape(-1, size * size), rate.reshape(-1, size),
                                            out.reshape(size, -1, width), size, lanes.dtype, total.dtype)


RIME_BLEND = _rime_rows.rime_kernel(BLEND_SUPPORTS, _rime_rows.launch_declined, "memory blend")
MEMORY_BLEND: Op[BlendCase] = Op(
    Choice.MEMORY_BLEND, (RIME_BLEND, Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if _rime_rows.target_sm() is not None else 'xla')
"""The memory blend selector: Rime's launch (`rime.mhc_stream_mix`) on a GPU, else XLA's arithmetic; a GPU's
call Rime's planner declines XLA's with that refusal on its route."""


class BlendPlan(NamedTuple):
    """Per-shard placement plan priced once in `blend_kernel` and consumed directly by `memory_blend`
    without re-deriving mesh sharding (row 21293)."""

    typed_total: jax.Array | jax.ShapeDtypeStruct
    specs: tuple[jax.sharding.PartitionSpec, ...]
    joint_total: jax.sharding.NamedSharding | None
    feat_split: bool


def _blend_plan(lanes, mixing, rate, total, axes) -> BlendPlan | None:
    """Per-shard `BlendPlan` for `memory_blend` keeping feature shards local (pure metadata, zero reshard
    during selection); `mixing`/`rate` align only on leading token axes."""
    with typed_mesh(mesh_anchor(total, lanes, mixing, rate)):
        if not split_axes(lanes, mixing, rate, total):
            return None
        lead = total.ndim - 1
        peers = ((lanes, 1), (mixing, 0, lead), (rate, 0, lead))
        if shard_spec(axes, total, lanes, mixing, rate, peers=peers) is None:
            return None
        typed_total, parts, joint_total = whole_rows_plan(total, axes, 0, lanes, mixing, rate, peers=peers)
        leading, feat = parts[:-1], parts[-1]
        P = functools.partial(jax.sharding.PartitionSpec, reduced=reduced_by(lanes, mixing, rate, total))
        specs = (P(None, *leading, feat), P(*leading, None, None), P(*leading, None), P(*leading, feat))
        return BlendPlan(typed_total, specs, joint_total, bool(mesh_axes(feat)))


def blend_kernel(implementation: str, lanes, mixing, rate, total, *,
                 axes=None) -> tuple[str, BlendPlan | None]:
    """Resolve cross-pass memory blend (`rime` or `xla`) alongside its priced placement plan (row 21293)."""
    size, rows = (lanes.shape[0], lanes.shape[1:-1]) if lanes.ndim >= 2 else (0, ())
    shape_fits = (size > 0 and lanes.size > 0 and mixing.shape == (*rows, size, size)
                  and rate.shape == (*rows, size) and total.shape == lanes.shape[1:])
    launch = None
    plan: BlendPlan | None = None
    if shape_fits:
        with typed_mesh(mesh_anchor(total, lanes, mixing, rate)):
            split = bool(split_axes(lanes, mixing, rate, total))
            plan = _blend_plan(lanes, mixing, rate, total, axes) if split else None
            placed = not split or plan is not None
            if placed:
                probed = ((lanes, mixing, rate, total) if plan is None
                          else shard_shapes((lanes, mixing, rate, total), plan.specs))
                launch = rime_common.launch(_blend_launches, *probed)
    else:
        placed = True
    case = BlendCase(dtypes=tuple(jnp.dtype(each.dtype) for each in (lanes, mixing, rate, total)),
                     shape_fits=shape_fits, placed=placed, size=size, launch=launch)
    return _selected(MEMORY_BLEND, case, implementation), plan


def streaming_working_bytes() -> int:
    """Per-device widened working-set budget for streaming FP32 row reductions, derived from the active
    target's L2 cache (`GpuTarget.l2_bytes`, else memory fraction) so widened chunks stay cache-resident."""
    target = generation.gpu_target()
    if target.l2_bytes is not None and target.l2_bytes > 0:
        return int(target.l2_bytes)
    if target.memory is not None and target.memory > 0:
        return max(1 << 20, int(target.memory) // 2048)
    return 64 << 20


def streaming_row_chunk(local_rows: int, row_bytes: int, *, chunk_bytes: int | None = None) -> int:
    """Bounded row chunk size for `local_rows` rows of `row_bytes` widened bytes each under `chunk_bytes`
    (`streaming_working_bytes()` by default)."""
    budget = streaming_working_bytes() if chunk_bytes is None else chunk_bytes
    chunk_rows = max(1, budget // max(1, row_bytes))
    return local_rows if local_rows <= chunk_rows else chunk_rows


def _mix_rate_gradients(flat, flat_lanes, flat_mixing, flat_rate, flat_total, size: int, width: int, *,
                        chunk_bytes: int | None = None):
    """Mixing and rate cotangents for `memory_blend` in FP32, contracting `dot_fl = <f, l>` and
    `dot_ft = <f, t>` directly (`drate = dot_ft - sum_j mixing_ij * dot_fl_ij`) so no `[H, T, D]` FP32
    intermediate is materialized; streams over `streaming_row_chunk` only when `declares_fp32_products`
    widens narrow operands or `chunk_bytes` is explicitly supplied."""
    precision = exact_float32(None)
    wide = functools.partial(jnp.einsum, precision=precision, preferred_element_type=jnp.float32)
    matrices = flat_mixing.reshape(-1, size, size).astype(jnp.float32)
    rates_f32 = flat_rate.astype(jnp.float32)
    fp32_inputs = declares_fp32_products(precision)

    def mix_rate_chunk(f_c, l_c, m_c, r_c, t_c):
        # The mixing gradient contracts two narrow operands. An fp32 result alone still lets
        # a GPU sum a bf16 dot in tensor-core order when the run requests fp32 products.
        if fp32_inputs:
            f_c, l_c, t_c = f_c.astype(jnp.float32), l_c.astype(jnp.float32), t_c.astype(jnp.float32)
        dot_fl = wide('itd,jtd->tij', f_c, l_c)
        dot_ft = wide('itd,td->ti', f_c, t_c)
        dmix_c = (1 - r_c)[..., None] * dot_fl
        drate_c = dot_ft - jnp.sum(m_c * dot_fl, axis=-1)
        return dmix_c, drate_c

    rows_n = flat_total.shape[0]
    widens = fp32_inputs and any(jnp.dtype(op.dtype) != jnp.float32 for op in (flat, flat_lanes, flat_total))
    if not widens and chunk_bytes is None:
        return mix_rate_chunk(flat, flat_lanes, matrices, rates_f32, flat_total)
    chunk_rows = streaming_row_chunk(rows_n, size * width * 4, chunk_bytes=chunk_bytes)
    if rows_n <= chunk_rows:
        return mix_rate_chunk(flat, flat_lanes, matrices, rates_f32, flat_total)
    n_full = rows_n // chunk_rows
    full = n_full * chunk_rows

    def step(_, index):
        start = index * chunk_rows
        return (), mix_rate_chunk(
            jax.lax.dynamic_slice_in_dim(flat, start, chunk_rows, axis=1),
            jax.lax.dynamic_slice_in_dim(flat_lanes, start, chunk_rows, axis=1),
            jax.lax.dynamic_slice_in_dim(matrices, start, chunk_rows, axis=0),
            jax.lax.dynamic_slice_in_dim(rates_f32, start, chunk_rows, axis=0),
            jax.lax.dynamic_slice_in_dim(flat_total, start, chunk_rows, axis=0),
        )

    _, (dmix_blk, drate_blk) = jax.lax.scan(step, (), jnp.arange(n_full))
    dmixing = dmix_blk.reshape(full, size, size)
    drate = drate_blk.reshape(full, size)
    if full < rows_n:
        dmix_t, drate_t = mix_rate_chunk(
            flat[:, full:, :], flat_lanes[:, full:, :], matrices[full:],
            rates_f32[full:], flat_total[full:])
        dmixing = jnp.concatenate([dmixing, dmix_t], axis=0)
        drate = jnp.concatenate([drate, drate_t], axis=0)
    return dmixing, drate


def memory_blend(lanes, mixing, rate, total, portable, *, plan: BlendPlan | None):
    """Cross-pass memory blend, Rime's launches (`rime.mhc_stream_mix`), consuming the `BlendPlan` priced by
    `blend_kernel` directly without rebuilding placement (row 21293)."""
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
        dmixing, drate = _mix_rate_gradients(flat, flat_lanes, flat_mixing, flat_rate, flat_total,
                                             size, width)
        return (dlanes.reshape(lanes.shape), dmixing.reshape(mixing.shape), drate.reshape(rate.shape),
                dtotal.reshape(total.shape))

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=portable),
                 _realized(forward, _typed(backward)))
    with typed_mesh(mesh_anchor(total, lanes, mixing, rate)):
        if plan is None:
            return local(lanes, mixing, rate, total)
        typed_total, specs, joint_total, feat_split = plan
        target_total = jax.typeof(typed_total).sharding
        total_in = total if target_total == jax.typeof(total).sharding else jax.sharding.reshard(
            total, target_total)
        mix_in = widened_whole(mixing) if feat_split else mixing
        rate_in = widened_whole(rate) if feat_split else rate
        blended = manual_map(local, specs, specs[0])(lanes, mix_in, rate_in, total_in)
    placed = explicit_spec(lanes)
    anchor = joint_total if joint_total is not None else placed
    if anchor is None:
        return blended
    mesh = anchor.mesh
    joint_parts = ((None,) * total.ndim if joint_total is None
                   else spec_partitions(joint_total.spec, total.ndim))
    lanes_lead = None if placed is None else spec_partitions(placed.spec, lanes.ndim)[0]
    used_joint = spec_axes(jax.sharding.PartitionSpec(*joint_parts))
    stream_axis = None if set(mesh_axes(lanes_lead)) & used_joint else lanes_lead
    target_spec = jax.sharding.PartitionSpec(stream_axis, *joint_parts, reduced=specs[0].reduced)
    return blended if target_spec == specs[0] else jax.sharding.reshard(
        blended, jax.sharding.NamedSharding(mesh, target_spec))


@dataclasses.dataclass(frozen=True)
class StreamMixCase:
    """An mHC residual stream write as its selector reads it (`STREAM_MIX`): the `dtypes` it reads, whether
    its operands fit the launch without narrowing `output`'s promotion (`shape_fits`), whether their mesh
    placement fits (`placed`), its stream count (`size`), and its planned launches (`launch`)."""

    dtypes: tuple[np.dtype, ...]
    shape_fits: bool
    placed: bool
    size: int = 0
    launch: rime_common.Launch | None = dataclasses.field(default=None, compare=False, repr=False)


STREAM_MIX_SUPPORTS: tuple[Requirement[StreamMixCase], ...] = (
    *_dtype_requirements('the stream mix', StreamMixCase),
    Requirement('shape', lambda case: case.shape_fits,
                "the stream mix takes nonempty streams [..., H, D], comb [..., H, H], post [..., H] and "
                "output [..., D] whose result dtype matches streams", row=INHERENT),
    Requirement('placement', lambda case: case.placed,
                "a mesh splits the stream mix's operands by automatic axes the caller does not name",
                row=INHERENT),
)

RIME_STREAM_MIX = _rime_rows.rime_kernel(STREAM_MIX_SUPPORTS, _rime_rows.launch_declined, "stream mix")
STREAM_MIX: Op[StreamMixCase] = Op(
    Choice.STREAM_MIX, (RIME_STREAM_MIX, Kernel('xla', (), generic=True, portable=True)),
    lambda case: 'rime' if _rime_rows.target_sm() is not None else 'xla')
"""The mHC residual stream write selector: Rime's launch (`rime.mhc_stream_mix`, `kind='mhc_residual_mix'`)
on a GPU, else XLA's arithmetic."""


def _stream_mix_launches(streams, comb, post, output):
    """An mHC residual stream mix's launches as its dispatch makes them (`mhc_stream_mix`), forward then
    reverse."""
    size, width = streams.shape[-2], streams.shape[-1]
    out = _rime_rows.rime_mhc_stream_mix_fwd(streams, comb, post, output)
    flat_mix = jnp.swapaxes(comb, -1, -2).reshape(-1, size * size)
    return _rime_rows.rime_mhc_stream_mix_bwd(
        flat_mix, post.reshape(-1, size), out.reshape(-1, size, width), size, streams.dtype, output.dtype)


def _stream_mix_output_peer(output):
    """Abstract `[..., 1, D]` Explicit-sharding peer for `output` `[..., D]` beside `streams` `[..., H, D]`
    so `_joint_explicit` aligns `output`'s feature axis with `streams`'s feature axis even when `H == D`."""
    placed = explicit_spec(output)
    if placed is None:
        return None
    parts = spec_partitions(placed.spec, output.ndim)
    spec = jax.sharding.PartitionSpec(*parts[:-1], None, parts[-1],
                                      reduced=placed.spec.reduced, unreduced=placed.spec.unreduced)
    return jax.ShapeDtypeStruct(
        (*output.shape[:-1], 1, output.shape[-1]), output.dtype,
        sharding=jax.sharding.NamedSharding(placed.mesh, spec))


class StreamMixPlan(NamedTuple):
    """Per-shard placement plan priced once in `stream_mix_kernel` and consumed directly by `mhc_stream_mix`
    without re-deriving mesh sharding (row 21293)."""

    typed: jax.Array | jax.ShapeDtypeStruct
    in_specs: tuple[jax.sharding.PartitionSpec, ...]
    out_spec: jax.sharding.PartitionSpec
    placed: jax.sharding.NamedSharding | None
    feat_split: bool


def _stream_mix_plan(streams, comb, post, output, axes) -> StreamMixPlan | None:
    """Per-shard `StreamMixPlan` for `mhc_stream_mix`, keeping the stream axis `-2` whole while keeping
    feature shards `-1` local across forward and backward; `comb`/`post` align only on leading token axes so
    `H == D` never misreads stream splits as feature splits."""
    with typed_mesh(mesh_anchor(streams, comb, post, output)):
        if not split_axes(streams, comb, post, output):
            return None
        parted = _parted_axes(axes)
        lead = streams.ndim - 2
        peers = ((comb, 0, lead), (post, 0, lead), (_stream_mix_output_peer(output), 0))
        if shard_spec(parted, streams, comb, post, output, peers=peers) is None:
            return None
        typed, kept, placed = whole_rows_plan(streams, parted, 2, comb, post, output, peers=peers,
                                              keep_trailing=1)
        entries, feat = kept[:-1], kept[-1]
        P = functools.partial(jax.sharding.PartitionSpec, reduced=reduced_by(streams, comb, post, output))
        in_specs = (P(*entries, None, feat), P(*entries, None, None), P(*entries, None), P(*entries, feat))
        return StreamMixPlan(typed, in_specs, in_specs[0], placed, bool(mesh_axes(feat)))


def stream_mix_kernel(implementation: str, streams, comb, post, output, *,
                      axes=None) -> tuple[str, StreamMixPlan | None]:
    """Resolve mHC residual stream mix (`rime` or `xla`) alongside its priced placement plan (row 21293):
    declines when `output` promotes past `streams`' dtype so mixed-dtype promotion stays portable."""
    size, rows = (streams.shape[-2], streams.shape[:-2]) if streams.ndim >= 2 else (0, ())
    promotes_to_streams = jnp.result_type(streams.dtype, output.dtype) == jnp.dtype(streams.dtype)
    shape_fits = (size > 0 and streams.size > 0 and promotes_to_streams
                  and comb.shape == (*rows, size, size) and post.shape == (*rows, size)
                  and output.shape == (*rows, streams.shape[-1]))
    launch = None
    plan: StreamMixPlan | None = None
    if shape_fits:
        with typed_mesh(mesh_anchor(streams, comb, post, output)):
            split = bool(split_axes(streams, comb, post, output))
            plan = _stream_mix_plan(streams, comb, post, output, axes) if split else None
            placed = not split or plan is not None
            if placed:
                probed = ((streams, comb, post, output) if plan is None
                          else shard_shapes((streams, comb, post, output), plan.in_specs))
                launch = rime_common.launch(_stream_mix_launches, *probed)
    else:
        placed = True
    case = StreamMixCase(
        dtypes=tuple(jnp.dtype(each.dtype) for each in (streams, comb, post, output)),
        shape_fits=shape_fits, placed=placed, size=size, launch=launch)
    return _selected(STREAM_MIX, case, implementation), plan


def mhc_stream_mix(streams, comb, post, output, portable, *, plan: StreamMixPlan | None):
    """mHC residual stream write (`hyper_connections.mix_streams`), Rime's launches (`rime.mhc_stream_mix`,
    `kind='mhc_residual_mix'`), reading and writing `streams` `[..., H, D]` in place: accumulates `comb^T @
    streams + post * output` in fp32 with one final cast to `streams.dtype` (and fp32 intermediate gradients
    in backward under Liger's contract), qualified against portable arithmetic from float64 truth. Feature
    shards stay local in forward, `dstreams`, and `doutput`; only the small `dcomb`/`dpost` contractions
    reduce across feature shards via `manual_map`'s transpose. Consumes the `StreamMixPlan` priced by
    `stream_mix_kernel` directly without rebuilding placement (row 21293)."""
    size = streams.shape[-2]

    def forward(streams, comb, post, output):
        return _rime_rows.rime_mhc_stream_mix_fwd(streams, comb, post, output), ()

    def backward(saved, operands, cotangent):
        del saved
        streams, comb, post, output = operands
        if (cotangent := _cotangent(cotangent)) is None:
            return tuple(jnp.zeros_like(each) for each in operands)
        width = output.shape[-1]
        flat_streams = streams.reshape(-1, size, width)
        flat_mix = jnp.swapaxes(comb, -1, -2).reshape(-1, size * size)
        flat_post = post.reshape(-1, size)
        flat_output = output.reshape(-1, width)
        flat_cot = cotangent.reshape(-1, size, width)
        dstreams, doutput = _rime_rows.rime_mhc_stream_mix_bwd(
            flat_mix, flat_post, flat_cot, size, streams.dtype, output.dtype)
        precision = exact_float32(None)
        wide = functools.partial(jnp.einsum, precision=precision, preferred_element_type=jnp.float32)
        if declares_fp32_products(precision):
            flat_cot = flat_cot.astype(jnp.float32)
            flat_streams = flat_streams.astype(jnp.float32)
            flat_output = flat_output.astype(jnp.float32)
        dcomb = wide('rjd,rkd->rjk', flat_streams, flat_cot).astype(comb.dtype)
        dpost = wide('rd,rkd->rk', flat_output, flat_cot).astype(post.dtype)
        return (dstreams.reshape(streams.shape), dcomb.reshape(comb.shape), dpost.reshape(post.shape),
                doutput.reshape(output.shape))

    local = bind(Statement("test_the_fused_norms_and_products_hold_every_order", meaning=portable),
                 _realized(forward, _typed(backward)))
    with typed_mesh(mesh_anchor(streams, comb, post, output)):
        if plan is None:
            return local(streams, comb, post, output)
        typed, in_specs, out_spec, placed, feat_split = plan
        target_in = jax.typeof(typed).sharding
        first = streams if target_in == jax.typeof(streams).sharding else jax.sharding.reshard(
            streams, target_in)
        comb_in = widened_whole(comb) if feat_split else comb
        post_in = widened_whole(post) if feat_split else post
        mixed = manual_map(local, in_specs, out_spec)(first, comb_in, post_in, output)
        if placed is None:
            return mixed
        given = spec_partitions(placed.spec, first.ndim)
        target = jax.sharding.NamedSharding(
            placed.mesh, jax.sharding.PartitionSpec(*given, reduced=out_spec.reduced))
        return mixed if target == jax.typeof(mixed).sharding else jax.sharding.reshard(mixed, target)
