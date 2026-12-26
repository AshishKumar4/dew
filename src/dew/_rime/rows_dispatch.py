"""Rime StableHLO composite forward/backward dispatch helpers for Dew row kernels."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable, Sequence
from typing import NamedTuple, NotRequired, Protocol

import jax
import jax.numpy as jnp
import rime as _rime
from jax.typing import DTypeLike
from typing_extensions import TypedDict

from dew._rime import composites
from dew._rime.composites.common import _IO_DTYPE_TAGS
from dew.nn.kernels import generation
from dew.nn.kernels.generation import INHERENT
from dew.nn.kernels.selection import Kernel, Requirement


class RowNormAttrs(TypedDict):
    """The `row_norm` attributes both directions state alike."""
    kind: str
    residual: str
    gate_form: str
    gate_activation: str
    weight_offset: bool
    after_cast: bool
    inverse_rounded: bool
    weight_first: bool
    weight_period: int
    inject_group_size: int


class ForwardNormAttrs(RowNormAttrs):
    """A forward's: whether it reads each row's sum of squares, and the activation's program after it."""
    has_total: bool
    hook: str | None


class BackwardNormAttrs(RowNormAttrs):
    """A reverse's: the activation's slope's program, which multiplies the output's cotangent."""
    epilogue_hook: str | None


class OperandDtypes(TypedDict, total=False):
    """The operands' dtype tags that are not the rows', as Rime's planner takes them."""
    out_dtype: str
    weight_dtype: str
    gate_dtype: str
    branch_dtype: str


class CollapsedNormAttrs(TypedDict):
    """The `mhc_collapsed_norm` attributes of one direction: an activation's program after the norm forward,
    its slope's reverse (`epilogue_hook`)."""
    streams: int
    has_weight: bool
    weight_offset: bool
    after_cast: bool
    weight_first: bool
    inverse_rounded: bool
    epilogue_hook: str | None


@dataclasses.dataclass(frozen=True)
class RowNormDesc:
    """Native Rime row-norm / collapsed-norm descriptor shared by planning and composite emission."""

    io_dtype: str
    residual: str = "none"
    gate_form: str = "none"
    gate_activation: str = "silu"
    has_weight: bool = True
    weight_offset: bool = False
    after_cast: bool = False
    inverse_rounded: bool = False
    weight_first: bool = False
    weight_period: int = 1
    inject_group_size: int = 1
    collapsed_streams: int | None = None
    out_dtype: str | None = None
    """The output's (and its cotangent's) dtype tag where it is not the rows' (`io_dtype`)."""
    weight_dtype: str | None = None
    """The weight's dtype tag where it is not the rows' (an fp32 scale beside bf16 rows)."""
    gate_dtype: str | None = None
    """The gate's dtype tag where it is not the rows'."""
    branch_dtype: str | None = None
    """The residual branch's dtype tag where it is not the rows'."""
    has_total: bool = False
    """Whether the forward reads each row's sum of squares as an operand (a projection's epilogue's), its
    first pass skipped."""
    epilogue: tuple[str, str] | None = None
    """An elementwise activation after the norm (`epilogue_programs`): its program on the fp32 normalized
    rows, which the forward applies before its one cast (its `hook`), and its slope's, which the reverse
    multiplies into the output's cotangent (its `epilogue_hook`); None for none."""

    def forward_attrs(self) -> ForwardNormAttrs:
        """Exact `row_norm_fwd` attributes shared by native planner admission and composite emission."""
        return {**self._shared_attrs(self.residual), "has_total": self.has_total,
                "hook": None if self.epilogue is None else self.epilogue[0]}

    def backward_attrs(self) -> BackwardNormAttrs:
        """Exact `row_norm_bwd` attributes shared by native planner admission and composite emission."""
        return {**self._shared_attrs("injected" if self.residual == "injected" else "none"),
                "epilogue_hook": None if self.epilogue is None else self.epilogue[1]}

    def _shared_attrs(self, residual: str) -> RowNormAttrs:
        return {
            "kind": "rmsnorm",
            "residual": residual,
            "gate_form": self.gate_form,
            "gate_activation": self.gate_activation,
            "weight_offset": self.weight_offset,
            "after_cast": self.after_cast,
            "inverse_rounded": self.inverse_rounded,
            "weight_first": self.weight_first,
            "weight_period": self.weight_period,
            "inject_group_size": self.inject_group_size,
        }

    def operand_dtypes(self) -> OperandDtypes:
        """The operands' dtype tags that are not the rows', as Rime's planner takes them (a composite reads
        them off its operands)."""
        tags: OperandDtypes = {}
        if self.out_dtype is not None:
            tags["out_dtype"] = self.out_dtype
        if self.weight_dtype is not None:
            tags["weight_dtype"] = self.weight_dtype
        if self.gate_dtype is not None:
            tags["gate_dtype"] = self.gate_dtype
        if self.branch_dtype is not None:
            tags["branch_dtype"] = self.branch_dtype
        return tags

    def collapsed_attrs(self, *, backward: bool) -> CollapsedNormAttrs:
        """Exact `mhc_collapsed_norm` attributes shared by native planner admission and emission."""
        assert self.collapsed_streams is not None
        return {
            "streams": self.collapsed_streams,
            "has_weight": self.has_weight,
            "weight_offset": self.weight_offset,
            "after_cast": self.after_cast,
            "weight_first": self.weight_first,
            "inverse_rounded": self.inverse_rounded,
            "epilogue_hook": None if self.epilogue is None else self.epilogue[int(backward)],
        }


class _RimeNormCase(Protocol):
    @property
    def rime_desc(self) -> RowNormDesc | None: ...


class _RimeSwigluCase(Protocol):
    @property
    def dtypes(self) -> Sequence[DTypeLike]: ...
    @property
    def packed(self) -> bool: ...


class _RimeSinkhornCase(Protocol):
    @property
    def dtypes(self) -> Sequence[DTypeLike]: ...
    @property
    def square(self) -> bool: ...
    @property
    def size(self) -> int: ...
    @property
    def iters(self) -> int: ...


class _RimeBlendCase(Protocol):
    @property
    def dtypes(self) -> Sequence[DTypeLike]: ...
    @property
    def size(self) -> int: ...


class _NormSpec(Protocol):
    @property
    def epsilon(self) -> float: ...
    @property
    def dtype(self) -> str: ...
    @property
    def stored(self) -> str: ...
    @property
    def epilogue(self) -> Callable[[jax.Array], jax.Array] | None: ...
    @property
    def offset(self) -> bool: ...
    @property
    def after_cast(self) -> bool: ...
    @property
    def inverse_rounded(self) -> bool: ...
    @property
    def weight_first(self) -> bool: ...
    @property
    def activation(self) -> str: ...
    @property
    def gate_first(self) -> bool: ...
    @property
    def rounded(self) -> bool: ...


def rime_ready() -> bool:
    """Whether `rime.*` composites are supported by the active JAX runtime."""
    return composites.rime_composites_supported()


def target_sm() -> str | None:
    """Native CUDA SM tag (`sm_80`, `sm_90a`, `sm_100a`, ...) for the active lowering target, or None."""
    cap = generation.rime_capability()
    if cap is None or cap < (8, 0):
        return None
    major, minor = cap
    return f"sm_{major}{minor}{'a' if major >= 9 else ''}"


def target_facts() -> tuple[int, int]:
    """The active target's multiprocessors and the shared memory a block of it may opt into, as XLA describes
    the device Rime's lowering plans for (`generation.gpu_target`'s: a real GPU's own, an assumed one's
    stated or canonical); zero where unknown, which Rime reads as its catalog part's. Every plan Dew asks of
    Rime reads them, so its admission, a residual's shape and the launches its lowering emits are planned
    alike."""
    target = generation.gpu_target()
    return target.multiprocessors or 0, target.shared_limit or 0


def io_dtype_tag(dtype: DTypeLike) -> str | None:
    """Map a Dew floating dtype to the native Rime planner IO tag, or None when unsupported."""
    return _IO_DTYPE_TAGS.get(jnp.dtype(dtype))


def accepts[**P, R](fn: Callable[P, R], *args: P.args, **kwargs: P.kwargs) -> bool:
    """Whether native Rime planner/emitter `fn` admits `(args, kwargs)` without a plan/spec error."""
    try:
        fn(*args, **kwargs)
    except ValueError:
        return False
    return True


def accepts_both[R](fn: Callable[..., R], sm: str, io_dtype: str, **kwargs: bool | int | str) -> bool:
    """Whether a native row emitter admits both `backward=False` and `backward=True`."""
    return (
        accepts(fn, sm, io_dtype=io_dtype, backward=False, **kwargs)
        and accepts(fn, sm, io_dtype=io_dtype, backward=True, **kwargs)
    )


@functools.lru_cache(maxsize=512)
def row_norm_planned(sm: str, desc: RowNormDesc) -> bool:
    """Whether Rime's native `row_norm` planner admits both forward and backward for `desc`."""
    return (
        accepts(
            _rime.codegen_emit_row_norm_ptx, sm, io_dtype=desc.io_dtype, backward=False,
            has_weight=desc.has_weight, **desc.forward_attrs(), **desc.operand_dtypes(),
        )
        and accepts(
            _rime.codegen_emit_row_norm_ptx, sm, io_dtype=desc.io_dtype, backward=True,
            has_weight=desc.has_weight, has_stream_cotangent=desc.residual != "none",
            **desc.backward_attrs(), **desc.operand_dtypes(),
        )
    )


@functools.lru_cache(maxsize=512)
def collapsed_norm_planned(sm: str, desc: RowNormDesc) -> bool:
    """Whether Rime's native `mhc_collapsed_norm` planner admits both forward and backward for `desc`: its
    output's and weight's dtypes and an activation after it among what it reads (row 20144)."""
    return all(
        accepts(_rime.codegen_emit_mhc_collapsed_norm_ptx, sm, io_dtype=desc.io_dtype, backward=backward,
                has_read_cotangent=backward, out_dtype=desc.out_dtype, weight_dtype=desc.weight_dtype,
                **desc.collapsed_attrs(backward=backward))
        for backward in (False, True))


@functools.lru_cache(maxsize=256)
def swiglu_planned(sm: str, io_dtype: str, up_dtype: str, packed: bool) -> bool:
    """Whether Rime's native `swiglu` planner admits forward and backward for a gate of `io_dtype` and an up
    of `up_dtype` (the gate's where packed), apart or `packed`."""
    return accepts_both(_rime.codegen_emit_swiglu_ptx, sm, io_dtype, up_dtype=up_dtype, packed=packed)


@functools.lru_cache(maxsize=512)
def sinkhorn_planned(sm: str, io_dtype: str, dim: int, iters: int) -> bool:
    """Whether Rime's native `sinkhorn` planner admits forward and backward for `(dim, iters)`."""
    return accepts_both(_rime.codegen_emit_sinkhorn_ptx, sm, io_dtype, dim=dim, iters=iters)


@functools.lru_cache(maxsize=512)
def memory_blend_planned(sm: str, io_dtype: str, streams: int, branch_dtype: str) -> bool:
    """Whether Rime's native `mhc_stream_mix` planner admits `memory_blend` forward and backward over lanes
    of `io_dtype` beside a total of `branch_dtype`."""
    return accepts_both(_rime.codegen_emit_mhc_stream_mix_ptx, sm, io_dtype, kind="memory_blend",
                        streams=streams, branch_dtype=branch_dtype)


@functools.lru_cache(maxsize=256)
def gated_read_planned(sm: str, io_dtype: str, up_dtype: str, out_dtype: str, ways: int) -> bool:
    """Whether Rime's native `gated_read` planner admits a contiguous read of `ways` streams both ways."""
    return accepts_both(_rime.codegen_emit_gated_read_ptx, sm, io_dtype, ways=ways, up_dtype=up_dtype,
                        out_dtype=out_dtype)


@functools.lru_cache(maxsize=256)
def router_planned(sm: str, top_k: int) -> bool:
    """Whether Rime's native `router` planner admits `top_k` on `sm`."""
    return accepts(_rime.codegen_emit_router_ptx, sm, top_k=top_k)


@functools.lru_cache(maxsize=256)
def top_k_mask_planned(sm: str, top_k: int) -> bool:
    """Whether Rime's native `top_k_mask` planner admits `top_k` of float32 scores beside a keep mask, the
    mask its output, on `sm` (`composites.top_k_mask`, `mask_output`)."""
    return accepts(_rime.codegen_emit_top_k_mask_ptx, sm, top_k, io_dtype="f32", has_keep=True,
                   mask_output=True)


@functools.lru_cache(maxsize=512)
def gather_row_planned(sm: str, io_dtype: str, kind: str, routes: int,
                       has_weights: bool, has_initial: bool, out_dtype: str) -> bool:
    """Whether Rime's native `gather_row` planner admits `(kind, routes, has_weights, has_initial)` over
    rows of `io_dtype` into `out_dtype`."""
    return accepts(
        _rime.codegen_emit_gather_row_ptx, sm, io_dtype=io_dtype, kind=kind,
        routes=routes, has_weights=has_weights, has_initial=has_initial, out_dtype=out_dtype)


@functools.lru_cache(maxsize=512)
def diagonal_planned(sm: str, sm_count: int, batch: int, seq_len: int, channels: int, io_dtype: str,
                     gate_dtype: str, gate_group: int, has_starts: bool) -> bool:
    """Whether Rime's native channel walk admits the diagonal recurrence's forward and backward
    (`rime.diagonal_scan` and `_bwd`) on `sm`'s part of `sm_count` multiprocessors (`target_facts`), a log
    decay serving `gate_group` channels."""
    return all(
        accepts(_rime.codegen_emit_diagonal_scan_ptx, sm, batch, seq_len, channels, io_dtype=io_dtype,
                gate_dtype=gate_dtype, gate_group=gate_group, has_starts=has_starts, backward=backward,
                sm_count=sm_count)
        for backward in (False, True))


@functools.lru_cache(maxsize=512)
def diagonal_span(sm: str, sm_count: int, batch: int, seq_len: int, channels: int, io_dtype: str,
                  gate_dtype: str, gate_group: int, has_starts: bool) -> int:
    """The tokens of a span of Rime's channel walk on `sm`'s part of `sm_count` multiprocessors (its layout's,
    as many spans as fill the device's multiprocessors), at which the forward returns each span's entering
    state: the composites' `span_tokens`."""
    walk = _rime.codegen_emit_diagonal_scan_ptx(sm, batch, seq_len, channels, io_dtype=io_dtype,
                                                gate_dtype=gate_dtype, gate_group=gate_group,
                                                has_starts=has_starts, sm_count=sm_count)
    return int(walk["layout"]["tokens"])


@functools.lru_cache(maxsize=512)
def recurrence_step_planned(sm: str, batch: int, heads: int, key_dim: int, value_dim: int,
                            io_dtype: str, *, decay: str = "per_head", delta_rule: bool = True,
                            has_skip: bool = False) -> bool:
    """Whether Rime's native recurrence planner admits `recurrence_step` on `sm`."""
    return accepts(
        _rime.codegen_plan_recurrence_launch, sm, batch, 1, heads, key_dim, value_dim,
        kind="step", dtype=io_dtype, decay=decay, delta_rule=delta_rule,
        has_skip=has_skip, has_state_in=True, has_state_out=True)


class StagedStepAttrs(TypedDict, closed=True):
    decay: str
    delta_rule: bool
    conv_width: int
    conv_order: str
    key_heads: int
    has_bias: bool
    has_silu: bool
    has_skip: bool
    has_active: bool
    qk_l2norm: bool
    q_scale: float
    has_gated_rmsnorm: bool
    gate_first: bool
    norm_eps: float
    norm_round_in: bool
    stochastic_bf16_state: bool
    accurate: bool
    readout: str
    has_own: bool
    has_write_gate: bool
    last_only: bool
    has_output: bool
    gate_activation: str
    norm_rounded: bool
    gates: str
    write_step: bool
    gate_bound: NotRequired[float]
    gate_limit_lo: NotRequired[float]
    gate_limit_hi: NotRequired[float]


@dataclasses.dataclass(frozen=True)
class StagedStep:
    """`rime.recurrence_step_staged`'s form (`dew.nn.kernels.recurrence._rime_staged_form`): its operands'
    dtype tags (`*_dtype`, a conv's and a gated norm's where it has them) and its attributes, which its
    composite (`attrs`) and its native emitter's admission (`recurrence_step_staged_planned`) read alike.
    `gates` is where its decay and write gate come from: 'given', formed before the launch; 'law', formed in
    it from their pre-activations (in `gate_dtype`) by the gate law (`recurrence.gate_law`: its `gate_bound`,
    the step's `gate_limit_lo` and `gate_limit_hi`, each where that end is closed, and `write_step`, the step
    its write gate); 'rated', a head's rate times the write gate. Its readout, own write's weight, write gate
    without the delta rule and gated norm's activation and rounding are the hooks'; `last_only` writes the
    state and history once, after the last token (a verify's and a commit's), and without `has_output` it
    writes no output (a fold's)."""

    io_dtype: str
    state_dtype: str
    decay: str
    delta_rule: bool
    has_skip: bool
    has_active: bool
    qk_l2norm: bool
    q_scale: float
    stochastic_bf16_state: bool
    accurate: bool
    hist_dtype: str | None = None
    taps_dtype: str | None = None
    cbias_dtype: str | None = None
    conv_width: int = 0
    conv_order: str = "vqk"
    key_heads: int = 0
    has_bias: bool = False
    has_silu: bool = False
    out_weight_dtype: str | None = None
    has_gated_rmsnorm: bool = False
    gate_first: bool = False
    norm_eps: float = 1e-6
    norm_round_in: bool = False
    readout: str = "after"
    has_own: bool = False
    has_write_gate: bool = False
    last_only: bool = False
    """Whether it keeps the state and the history after the call's last token alone, not after each: the form
    whose state its launch may write over the one it reads (`inplace`)."""
    has_output: bool = True
    gate_activation: str = "silu"
    norm_rounded: bool = False
    gates: str = "given"
    gate_bound: float | None = None
    gate_limit_lo: float | None = None
    gate_limit_hi: float | None = None
    write_step: bool = False
    gate_dtype: str | None = None

    def attrs(self) -> StagedStepAttrs:
        """Its composite's attributes: each but its operands' dtype tags, a gate law's bound and limits
        where it has them."""
        attrs: StagedStepAttrs = {
            "decay": self.decay, "delta_rule": self.delta_rule, "conv_width": self.conv_width,
            "conv_order": self.conv_order, "key_heads": self.key_heads, "has_bias": self.has_bias,
            "has_silu": self.has_silu, "has_skip": self.has_skip, "has_active": self.has_active,
            "qk_l2norm": self.qk_l2norm, "q_scale": self.q_scale,
            "has_gated_rmsnorm": self.has_gated_rmsnorm, "gate_first": self.gate_first,
            "norm_eps": self.norm_eps, "norm_round_in": self.norm_round_in,
            "stochastic_bf16_state": self.stochastic_bf16_state, "accurate": self.accurate,
            "readout": self.readout, "has_own": self.has_own, "has_write_gate": self.has_write_gate,
            "last_only": self.last_only, "has_output": self.has_output,
            "gate_activation": self.gate_activation, "norm_rounded": self.norm_rounded,
            "gates": self.gates, "write_step": self.write_step}
        for name in ("gate_bound", "gate_limit_lo", "gate_limit_hi"):
            if (value := getattr(self, name)) is not None:
                attrs[name] = value
        return attrs


@functools.lru_cache(maxsize=512)
def recurrence_step_staged_planned(sm: str, batch: int, tokens: int, heads: int, key_dim: int, value_dim: int,
                                   step: StagedStep) -> bool:
    """Whether Rime's native emitter admits `rime.recurrence_step_staged` of a call's `tokens` on `sm` in its
    form `step`; a history's dtype its tokens' where it has no conv."""
    return accepts(
        _rime.codegen_emit_recurrence_step_staged_ptx, sm, batch, tokens, heads, key_dim, value_dim,
        io_dtype=step.io_dtype, state_dtype=step.state_dtype,
        hist_dtype=step.io_dtype if step.hist_dtype is None else step.hist_dtype, taps_dtype=step.taps_dtype,
        cbias_dtype=step.cbias_dtype, out_weight_dtype=step.out_weight_dtype, gate_dtype=step.gate_dtype,
        **step.attrs())


type _ArrayLike = jax.Array | jax.ShapeDtypeStruct


class Epilogue(NamedTuple):
    """An elementwise activation after a norm as Rime's row norm takes it (`epilogue_programs`): its program
    on the fp32 normalized rows and its slope's, or why Rime's element programs state none (`untranslated`),
    the whole norm then XLA's."""

    programs: tuple[str, str] | None
    untranslated: str | None


@functools.lru_cache(maxsize=256)
def epilogue_programs(fn: Callable[[jax.Array], jax.Array]) -> Epilogue:
    """A norm's elementwise activation as Rime's row norm takes it (`RowNormDesc.epilogue`): its program on
    the fp32 normalized rows and its slope's (`jax.jvp` of it, entrywise); none, and why, where either is none
    of Rime's element programs: it reads something else than its entry (`hooks.Untranslatable`), or its rows'
    shape (`y / y.shape[-1]`), its program at another tile another program."""
    from dew._rime import hooks

    def slope(rows: jax.Array) -> jax.Array:
        return jax.jvp(fn, (rows,), (jnp.ones_like(rows),))[1]

    def made(each: Callable, tile: tuple[int, int]) -> str:
        return hooks.program(each, 1, (), ("rows", "columns"), jnp.float32, (jnp.float32,), tile=tile)

    try:
        programs, elsewhere = ((made(fn, tile), made(slope, tile)) for tile in (hooks.TILE, (5, 7)))
    except hooks.Untranslatable as untranslatable:
        return Epilogue(None, str(untranslatable))
    if programs != elsewhere:
        return Epilogue(None, "it reads its rows' shape, which no one program at every tile states")
    return Epilogue(programs, None)


def norm_rime_desc(x: _ArrayLike, scale: _ArrayLike | None, dtype: DTypeLike,
                   branch: _ArrayLike | None = None, gate: _ArrayLike | None = None,
                   epilogue: Callable[[jax.Array], jax.Array] | None = None,
                   inject: _ArrayLike | None = None, *, activation: str | None = None,
                   gate_first: bool = False, rounded: bool = False, weight_offset: bool = False,
                   after_cast: bool = False, inverse_rounded: bool = False, weight_first: bool = False,
                   has_total: bool = False) -> RowNormDesc | None:
    """Build the shared `RowNormDesc` for planning and emission: the rows', output's, weight's, gate's and
    branch's dtypes each as Rime reads it, the activation after the norm as its programs; None where one of
    them is none Rime's row norm reads (a dtype it takes no rows of, an activation of no element program)."""
    tag = io_dtype_tag(x.dtype)
    present = (op.dtype for op in (scale, gate, branch) if op is not None)
    tags = [io_dtype_tag(each) for each in (dtype, *present)]
    programs = None if epilogue is None else epilogue_programs(epilogue).programs
    if tag is None or None in tags or (epilogue is not None and programs is None):
        return None

    def apart(operand: _ArrayLike | DTypeLike | None) -> str | None:
        if operand is None:
            return None
        found = io_dtype_tag(getattr(operand, "dtype", operand))
        return None if found == tag else found

    collapsed = (x.shape[-2] if x.ndim >= 2 else 0) if (branch is None and inject is not None) else None
    residual = "none" if branch is None else ("injected" if inject is not None else "add")
    period = scale.shape[0] if (scale is not None and scale.ndim == 2) else 1
    igroup = (x.shape[-2] if x.ndim >= 2 else 1) if (branch is not None and inject is not None) else 1
    return RowNormDesc(
        io_dtype=tag,
        residual=residual,
        gate_form=_gate_form(gate is not None, gate_first, rounded),
        gate_activation="silu" if activation is None else activation,
        has_weight=scale is not None,
        weight_offset=weight_offset,
        after_cast=after_cast,
        inverse_rounded=inverse_rounded,
        weight_first=weight_first,
        weight_period=period,
        inject_group_size=igroup,
        collapsed_streams=collapsed,
        out_dtype=apart(dtype),
        weight_dtype=apart(scale),
        gate_dtype=apart(gate),
        branch_dtype=apart(branch),
        has_total=has_total,
        epilogue=programs,
    )


def plan_norm_case(case: _RimeNormCase, sm: str) -> bool:
    """Query Rime's native planner for a `NormCase` using its shared `RowNormDesc`."""
    if case.rime_desc is None:
        return False
    desc = case.rime_desc
    if desc.collapsed_streams is not None:
        return collapsed_norm_planned(sm, desc)
    return row_norm_planned(sm, desc)


def plan_swiglu_case(case: _RimeSwigluCase, sm: str) -> bool:
    """Query Rime's native planner for a `SwigluCase`: its gate's dtype and its up's (a packed case's one)."""
    gate, up = io_dtype_tag(case.dtypes[0]), io_dtype_tag(case.dtypes[-1])
    return gate is not None and up is not None and swiglu_planned(sm, gate, up, case.packed)


def plan_sinkhorn_case(case: _RimeSinkhornCase, sm: str) -> bool:
    """Query Rime's native planner for a `SinkhornCase`."""
    if not case.square or case.iters < 1:
        return False
    tag = io_dtype_tag(case.dtypes[0])
    return tag is not None and sinkhorn_planned(sm, tag, case.size, case.iters)


def plan_blend_case(case: _RimeBlendCase, sm: str) -> bool:
    """Query Rime's native planner for a `BlendCase`."""
    if case.size < 1:
        return False
    lanes, total = io_dtype_tag(case.dtypes[0]), io_dtype_tag(case.dtypes[3])
    return lanes is not None and total is not None and memory_blend_planned(sm, lanes, case.size, total)


def rime_planned[C](case: C, plan: Callable[[C, str], bool]) -> bool:
    """Whether the active target and JAX runtime admit `case` through Rime's native planner."""
    return rime_ready() and (sm := target_sm()) is not None and plan(case, sm)


def rime_kernel[C](supports: tuple[Requirement[C], ...], plan: Callable[[C, str], bool],
                   detail: str | Callable[[C], str], *, skip: tuple[str, ...] = ("capability",),
                   kind: str = "capability") -> Kernel[C]:
    """Build a selector `Kernel('rime', ...)` backed by the active CUDA target and native planner."""
    shared = tuple(req for req in supports if req.code not in skip)
    return Kernel[C](
        "rime",
        (
            *shared,
            Requirement(
                "rime_target",
                lambda _: target_sm() is not None,
                "Rime native kernels require a CUDA sm80+ lowering target",
                row=INHERENT,
            ),
            Requirement(
                "rime_runtime",
                lambda _: rime_ready(),
                "the active JAX build does not support Rime composites across vmap/checkify",
                row=INHERENT,
            ),
            Requirement(
                "rime_plan",
                lambda case: (sm := target_sm()) is not None and plan(case, sm),
                detail,
                row=INHERENT,
                kind=kind,
            ),
        ),
        rime=True,
    )


def _flat_opt(value: jax.Array | None) -> jax.Array | None:
    return None if value is None else value.reshape(-1, value.shape[-1])


def _gate_form(has_gate: bool, gate_first: bool, rounded: bool) -> str:
    if not has_gate:
        return "none"
    if gate_first:
        return "gate_first_rounded" if rounded else "gate_first"
    return "gate_after_rounded" if rounded else "gate_after"


def _norm_desc(x: jax.Array, weight: jax.Array | None, norm: _NormSpec, *, branch: jax.Array | None = None,
               gate: jax.Array | None = None, inject: jax.Array | None = None,
               has_total: bool = False) -> RowNormDesc:
    """The launch's `RowNormDesc` of a norm whose selector took Rime's (`norm_rime_desc` of its operands)."""
    desc = norm_rime_desc(
        x, weight, norm.dtype, branch=branch, gate=gate, epilogue=norm.epilogue, inject=inject,
        activation=norm.activation, gate_first=norm.gate_first, rounded=norm.rounded,
        weight_offset=norm.offset, after_cast=norm.after_cast, inverse_rounded=norm.inverse_rounded,
        weight_first=norm.weight_first, has_total=has_total)
    assert desc is not None
    return desc


def rime_rms_fwd(x: jax.Array, branch: jax.Array | None, scale: jax.Array | None,
                 gate: jax.Array | None, inject: jax.Array | None, norm: _NormSpec, *,
                 total: jax.Array | None = None) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
    """Run RMSNorm / stream RMSNorm / gated RMSNorm forward via `rime.row_norm_fwd`: the weight in its
    stored dtype and the output in the norm's, each row's sum of squares read from `total` where a
    projection supplies it."""
    x_2d = x.reshape(-1, x.shape[-1])
    weight = None if scale is None else scale.astype(norm.stored)
    desc = _norm_desc(x, weight, norm, branch=branch, gate=gate, inject=inject, has_total=total is not None)
    out = composites.row_norm_fwd(
        x_2d, weight=weight, branch=_flat_opt(branch),
        inject=None if inject is None else inject.reshape(-1).astype(jnp.float32), gate=_flat_opt(gate),
        total=None if total is None else total.reshape(-1).astype(jnp.float32), out_dtype=norm.dtype,
        eps=norm.epsilon, accurate=generation.numerics().forms == "accurate",
        **desc.forward_attrs())
    if desc.residual == "none":
        y, msq = out
        return (x, y.reshape(x.shape)), msq
    y, stream, msq = out
    return (stream.reshape(x.shape), y.reshape(x.shape)), msq


def rime_rms_bwd(stream: jax.Array, scale: jax.Array | None, gate: jax.Array | None,
                 mean_square: jax.Array, dy: jax.Array, ds: jax.Array | None, norm: _NormSpec,
                 branch: jax.Array | None = None
                 ) -> tuple[jax.Array, jax.Array | None, jax.Array | None, jax.Array | None]:
    """Run RMSNorm / stream RMSNorm / gated RMSNorm backward via `rime.row_norm_bwd`: the stream's, the
    gate's, the weight's and an injected `branch`'s injection's cotangents."""
    weight = None if scale is None else scale.astype(norm.stored)
    desc = _norm_desc(stream, weight, norm, branch=branch, gate=gate, inject=branch)
    bwd_out = composites.row_norm_bwd(
        stream.reshape(-1, stream.shape[-1]), dy.reshape(-1, dy.shape[-1]).astype(norm.dtype),
        mean_square.astype(jnp.float32), weight=weight, gate=_flat_opt(gate), d_stream=_flat_opt(ds),
        branch=_flat_opt(branch), accurate=generation.numerics().forms == "accurate",
        **desc.backward_attrs())
    cursor = 0
    dx = bwd_out[cursor].reshape(stream.shape)
    cursor += 1
    dgate = None
    if gate is not None:
        dgate = bwd_out[cursor].reshape(gate.shape)
        cursor += 1
    dinject = None
    if branch is not None:
        dinject = bwd_out[cursor].reshape(stream.shape[:-1])
        cursor += 1
    dscale = None if scale is None else jnp.sum(bwd_out[cursor].reshape(-1, *scale.shape), axis=0)
    return dx, dgate, dscale, dinject


def _collapsed_inputs(streams: jax.Array, pre: jax.Array, scale: jax.Array | None, norm: _NormSpec):
    *lead, parts, width = streams.shape
    rows = math.prod(lead)
    x_2d = streams.reshape(rows, parts * width)
    pre_2d = pre.reshape(rows, parts).astype(jnp.float32)
    w_io = None if scale is None else scale.astype(norm.stored)
    desc = _norm_desc(streams, w_io, norm, inject=pre)
    return (*lead, width), rows, width, x_2d, pre_2d, w_io, desc


def rime_collapsed_fwd(streams: jax.Array, pre: jax.Array, scale: jax.Array | None,
                       norm: _NormSpec) -> tuple[tuple[jax.Array, jax.Array], jax.Array]:
    """Run collapsed hyper-connection read + RMSNorm forward via `rime.mhc_collapsed_norm`."""
    shape, _, _, x_2d, pre_2d, w_io, desc = _collapsed_inputs(streams, pre, scale, norm)
    extra = () if w_io is None else (w_io,)
    accurate = generation.numerics().forms == "accurate"
    y, read, msq = composites.mhc_collapsed_norm(
        x_2d, pre_2d, *extra, backward=False, out_dtype=norm.dtype, eps=norm.epsilon, accurate=accurate,
        **desc.collapsed_attrs(backward=False))
    return (read.reshape(shape), y.reshape(shape)), msq


def rime_collapsed_bwd(streams: jax.Array, pre: jax.Array, scale: jax.Array | None,
                       mean_square: jax.Array, dy: jax.Array, dread: jax.Array | None,
                       norm: _NormSpec) -> tuple[jax.Array, jax.Array, jax.Array | None]:
    """Run collapsed hyper-connection read + RMSNorm backward via `rime.mhc_collapsed_norm`."""
    _, rows, width, x_2d, pre_2d, w_io, desc = _collapsed_inputs(streams, pre, scale, norm)
    extra: list[jax.Array] = [dy.reshape(rows, width).astype(norm.dtype), mean_square.astype(jnp.float32)]
    if w_io is not None:
        extra.append(w_io)
    if dread is not None:
        extra.append(dread.reshape(rows, width))
    accurate = generation.numerics().forms == "accurate"
    bwd_out = composites.mhc_collapsed_norm(
        x_2d, pre_2d, *extra, backward=True, has_read_cotangent=dread is not None,
        eps=norm.epsilon, accurate=accurate, **desc.collapsed_attrs(backward=True))
    dstreams = bwd_out[0].reshape(streams.shape)
    dpre = bwd_out[1].reshape(pre.shape)
    dscale = None if scale is None else jnp.sum(bwd_out[2].reshape(-1, *scale.shape), axis=0)
    return dstreams, dpre, dscale


def rime_swiglu_fwd(gate: jax.Array, up: jax.Array | None = None) -> jax.Array:
    """Run SwiGLU forward (apart or packed) via `rime.swiglu`."""
    accurate = generation.numerics().forms == "accurate"
    if up is None:
        y = composites.swiglu(gate, layout="packed", backward=False, accurate=accurate)
    else:
        y = composites.swiglu(gate, up, layout="apart", backward=False, accurate=accurate)
    assert isinstance(y, jax.Array)
    return y


def rime_swiglu_bwd(gate: jax.Array, up: jax.Array | None,
                    dy: jax.Array) -> composites.CompositeOut:
    """Run SwiGLU backward (apart or packed) via `rime.swiglu`."""
    accurate = generation.numerics().forms == "accurate"
    if up is None:
        return composites.swiglu(gate, dy.astype(gate.dtype), layout="packed", backward=True,
                                 accurate=accurate)
    return composites.swiglu(gate, up, dy, layout="apart", backward=True, accurate=accurate)


def rime_sinkhorn_fwd(logits: jax.Array, size: int, iters: int, eps: float) -> jax.Array:
    """Run softmax + Sinkhorn forward via `rime.sinkhorn`."""
    rows = math.prod(logits.shape[:-2])
    accurate = generation.numerics().forms == "accurate"
    out = composites.sinkhorn(
        logits.reshape(rows, size * size), dim=size, iters=iters, backward=False,
        eps=eps, accurate=accurate)
    return out.reshape(logits.shape)


def rime_sinkhorn_bwd(logits: jax.Array, cotangent: jax.Array, size: int, iters: int,
                      eps: float) -> jax.Array:
    """Run softmax + Sinkhorn backward via `rime.sinkhorn`."""
    rows = math.prod(logits.shape[:-2])
    accurate = generation.numerics().forms == "accurate"
    pulled = composites.sinkhorn(
        logits.reshape(rows, size * size), cotangent.astype(logits.dtype).reshape(rows, size * size),
        dim=size, iters=iters, backward=True, eps=eps, accurate=accurate)
    return pulled.reshape(logits.shape)


def rime_memory_blend_fwd(lanes: jax.Array, mixing: jax.Array, rate: jax.Array,
                          total: jax.Array) -> jax.Array:
    """Run cross-pass memory blend forward via `rime.mhc_stream_mix`, its lanes' dtype and its total's
    each their own."""
    size, width = lanes.shape[0], total.shape[-1]
    rows_n = math.prod(total.shape[:-1])
    row_lanes = lanes.reshape(size, rows_n, width).transpose(1, 0, 2).reshape(rows_n, size * width)
    out = composites.mhc_stream_mix(
        row_lanes, mixing.reshape(rows_n, size * size).astype(jnp.float32),
        rate.reshape(rows_n, size).astype(jnp.float32), total.reshape(rows_n, width),
        kind="memory_blend", streams=size, backward=False)
    assert isinstance(out, jax.Array)
    return out.reshape(rows_n, size, width).transpose(1, 0, 2).reshape(lanes.shape)


def rime_memory_blend_bwd(flat_mixing: jax.Array, flat_rate: jax.Array, flat_cot: jax.Array,
                          size: int, dtype, total_dtype) -> tuple[jax.Array, jax.Array]:
    """Run cross-pass memory blend backward `(dlanes, dtotal)` via `rime.mhc_stream_mix`: the lanes'
    cotangent in their `dtype`, the total's in its own (`total_dtype`)."""
    rows_n, width = flat_cot.shape[1], flat_cot.shape[2]
    row_cot = flat_cot.transpose(1, 0, 2).reshape(rows_n, size * width).astype(dtype)
    dlanes_row, dtotal_row = composites.mhc_stream_mix(
        row_cot, flat_mixing.astype(jnp.float32), flat_rate.astype(jnp.float32),
        kind="memory_blend", streams=size, backward=True, branch_dtype=total_dtype)
    dlanes = dlanes_row.reshape(rows_n, size, width).transpose(1, 0, 2)
    return dlanes, dtotal_row.reshape(rows_n, width)
