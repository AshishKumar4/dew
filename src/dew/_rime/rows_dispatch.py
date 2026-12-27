"""Rime StableHLO composite forward/backward dispatch helpers for Dew row kernels."""

from __future__ import annotations

import dataclasses
import functools
import math
from collections.abc import Callable
from typing import NamedTuple, NotRequired, Protocol

import jax
import jax.numpy as jnp
import numpy as np
import rime as _rime
from jax.typing import DTypeLike
from typing_extensions import TypedDict

from dew._rime import composites
from dew._rime.composites.common import _IO_DTYPE_TAGS
from dew.nn.kernels import generation
from dew.nn.kernels.generation import INHERENT
from dew.nn.kernels.selection import Kernel, Refusal, Requirement, analysed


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
    """A norm's attributes as Rime's row norm and collapsed norm composites take them (their dtypes read off
    their operands)."""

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


class _Launched(Protocol):
    @property
    def launch(self) -> composites.Launch | None: ...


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


def target_facts(sm: str | None = None) -> tuple[int, int]:
    """The active target's multiprocessors and the shared memory a block of it may opt into, as XLA describes
    the device Rime's lowering plans for (`generation.gpu_target`'s: a real GPU's own, an assumed one's
    stated or canonical); zero where unknown or where `sm` names another architecture than the active target,
    which Rime reads as `sm`'s catalog part's. Every plan Dew asks of Rime reads them, so its admission, a
    residual's shape and the launches its lowering emits are planned alike."""
    if sm is not None and sm != target_sm():
        return 0, 0
    target = generation.gpu_target()
    return target.multiprocessors or 0, target.shared_limit or 0


def io_dtype_tag(dtype: DTypeLike) -> str | None:
    """Map a Dew floating dtype to the native Rime planner IO tag, or None when unsupported."""
    return _IO_DTYPE_TAGS.get(jnp.dtype(dtype))


@dataclasses.dataclass(frozen=True, kw_only=True)
class ChannelWalk:
    """One shard's diagonal, WKV4 or selective scan. Admission, the forward's checkpoint shape and the
    backward all read the same plan for the device that will execute the scan."""

    sm: str
    multiprocessors: int
    shape: tuple[int, ...]
    io_dtype: str
    gate_dtype: str
    starts: bool
    group: int = 1
    states: int = 0
    rows_dtype: str | None = None
    biased: bool = False
    slots: tuple[int, int] | None = None
    wkv4: bool = False

    def declined(self) -> str | None:
        """The planner's first reason for declining either direction."""
        return _channel_plan(self, backward=False)["reason"] or _channel_plan(self, backward=True)["reason"]

    def span(self) -> int:
        """Number of tokens between the entering states the forward hands to its backward."""
        plan = _channel_plan(self, backward=False)
        if plan["reason"] is not None:
            raise ValueError(plan["reason"])
        return plan["layout"]["turn" if self.wkv4 else "tokens"]

    def reverse_group(self, operand_bytes: int) -> ChannelWalk:
        """Size a reverse launch so its checkpoints and partials fit beside one copy of the token operands.

        Rows are independent. Schedule whole groups, leaving the device enough programs to fill it. Use
        the group's span for both directions so its backward reads exactly the forward's checkpoints.
        """
        rows, length, channels = self.shape
        if sum(_channel_plan(self, backward=True)["scratch"]) <= operand_bytes:
            return self
        # A smaller launch can require more spans per row. Use its actual footprint
        # and grid. Where no whole group fits, take the smallest that fills the device.
        smallest = self
        for size in range(rows // 2, 0, -1):
            if rows % size:
                continue
            group = dataclasses.replace(self, shape=(size, length, channels))
            plan = _channel_plan(group, backward=True)
            layout = plan["layout"]
            if size * layout["blocks"] * layout["spans"] >= self.multiprocessors:
                smallest = group
                if sum(plan["scratch"]) <= operand_bytes:
                    return group
        return smallest


@functools.lru_cache
def _channel_plan(walk: ChannelWalk, *, backward: bool):
    batch, length, channels = walk.shape
    given, held = walk.slots or (0, 0)
    return _rime.codegen_plan_channel_walk(
        walk.sm, batch, length, channels, io_dtype=walk.io_dtype, gate_dtype=walk.gate_dtype,
        gate_group=walk.group, states=walk.states, rows_dtype=walk.rows_dtype, biased=walk.biased,
        has_starts=walk.starts, backward=backward, sm_count=walk.multiprocessors,
        slots_given=given, slots_held=held, wkv4=walk.wkv4)


@functools.lru_cache(maxsize=512)
def recurrence_step_declined(sm: str, batch: int, heads: int, key_dim: int, value_dim: int,
                             io_dtype: str, *, decay: str = "per_head", delta_rule: bool = True,
                             has_skip: bool = False) -> str | None:
    """Why Rime's recurrence planner declines `rime.recurrence_step` on `sm` (its plan's verdict's reason);
    None where it plans it."""
    return _rime.codegen_plan_recurrence_launch(
        sm, batch, 1, heads, key_dim, value_dim, kind="step", dtype=io_dtype, decay=decay,
        delta_rule=delta_rule, has_skip=has_skip, has_state_in=True, has_state_out=True)["reason"]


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
    composite (`attrs`) and its planner's verdict (`recurrence_step_staged_declined`) read alike.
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
def recurrence_step_staged_declined(sm: str, batch: int, tokens: int, heads: int, key_dim: int,
                                    value_dim: int, step: StagedStep) -> str | None:
    """Why Rime's planner declines `rime.recurrence_step_staged` of a call's `tokens` on `sm` in its form
    `step` (`codegen_plan_recurrence_step_staged`'s verdict's reason, planned without emitting it); None
    where it plans it. A history's dtype its tokens' where it has no conv."""
    return _rime.codegen_plan_recurrence_step_staged(
        sm, batch, tokens, heads, key_dim, value_dim,
        io_dtype=step.io_dtype, state_dtype=step.state_dtype,
        hist_dtype=step.io_dtype if step.hist_dtype is None else step.hist_dtype, taps_dtype=step.taps_dtype,
        cbias_dtype=step.cbias_dtype, out_weight_dtype=step.out_weight_dtype, gate_dtype=step.gate_dtype,
        **step.attrs())["reason"]


type _ArrayLike = jax.Array | jax.ShapeDtypeStruct


class Epilogue(NamedTuple):
    """An elementwise activation after a norm as Rime's row norm takes it (`epilogue_programs`): its program
    on the fp32 normalized rows and its slope's, or why Rime's element programs state none (`untranslated`),
    the whole norm then XLA's."""

    programs: tuple[str, str] | None
    untranslated: str | None


class ActivationAnalysis(NamedTuple):
    """Unified real-domain capture analysis of a norm activation (`analyze_activation`): its lifted
    callable and dynamic operands (empty when static), plus its Rime `Epilogue` when requested."""

    fn: Callable
    operands: tuple
    epilogue: Epilogue


def is_dynamic_capture(const) -> bool:
    """Whether a jaxpr constant must be carried as a dynamic operand rather than inspected on host or
    folded into a static Rime element program: tracers, JAX arrays, or non-scalar NumPy arrays."""
    from jax._src import core

    return isinstance(const, core.Tracer | jax.Array) or (isinstance(const, np.ndarray) and const.ndim > 0)


def _epilogue_programs_impl(fn: Callable[[jax.Array], jax.Array], real_shape: tuple[int, ...]) -> Epilogue:
    from dew._rime import hooks

    def slope(rows: jax.Array) -> jax.Array:
        return jax.jvp(fn, (rows,), (jnp.ones_like(rows),))[1]

    def made(each: Callable) -> str:
        return hooks.program(each, 1, (), ("rows", "columns"), jnp.float32, (jnp.float32,),
                             tile=real_shape, allow_captures=False).text

    try:
        programs = (made(fn), made(slope))
    except hooks.Untranslatable as untranslatable:
        return Epilogue(None, str(untranslatable))
    return Epilogue(programs, None)


@functools.lru_cache(maxsize=256)
def _epilogue_programs_cached(fn: Callable[[jax.Array], jax.Array], real_shape: tuple[int, ...],
                              const_key: tuple[tuple[str, object], ...]) -> Epilogue:
    del const_key
    return _epilogue_programs_impl(fn, real_shape)


def _static_const_key(consts: tuple) -> tuple[tuple[tuple[str, object], ...] | None, str | None]:
    key: list[tuple[str, object]] = []
    for const in consts:
        if isinstance(const, np.ndarray | np.generic):
            if not (jnp.issubdtype(const.dtype, jnp.number) or const.dtype == np.bool_):
                return None, f"activation captures a non-numeric constant of {const.dtype}"
            key.append((jnp.dtype(const.dtype).name, const.item()))
        elif isinstance(const, bool | int | float):
            key.append((type(const).__name__, const))
        else:
            return None, f"activation captures unsupported constant of {type(const).__name__}"
    return tuple(key), None


def _lift_traced_activation(fn: Callable, closed, jvp_closed,
                            primal_dyn: tuple, jvp_dyn: tuple) -> tuple[Callable, tuple]:
    """Lift dynamic captures from `(closed, jvp_closed)` into explicit operands, routing to
    `declared_tangent` only when the JVP rule itself captures dynamic values outside `closed.consts`."""
    from jax._src import core
    from jax._src.interpreters import partial_eval as pe

    if not primal_dyn and not jvp_dyn:
        return fn, ()
    closed_ids = {id(c) for c in closed.consts}
    extra_jvp_dyn = any(id(c) not in closed_ids for c in jvp_dyn)
    p_jaxpr = pe.convert_constvars_jaxpr(closed.jaxpr)
    if not extra_jvp_dyn:
        return (lambda z, *consts: core.eval_jaxpr(p_jaxpr, (), *consts, z)[0]), tuple(closed.consts)
    from dew.nn.derivative_kinds import KernelGlue
    from dew.nn.derivatives import contracted, declared_tangent

    j_jaxpr = pe.convert_constvars_jaxpr(jvp_closed.jaxpr)
    n_p = len(closed.consts)

    def _lifted_primal(z, *consts):
        return core.eval_jaxpr(p_jaxpr, (), *consts[:n_p], z)[0]

    def _lifted_tangent(primals, tangents):
        z, *consts = primals
        y_out, dy_out = core.eval_jaxpr(j_jaxpr, (), *consts[n_p:], z, tangents[0])
        if n_p:
            _, dc_out = jax.jvp(lambda *cs: _lifted_primal(z, *cs),
                                tuple(consts[:n_p]), tuple(tangents[1:1 + n_p]))
            dy_out = dy_out + dc_out
        return y_out, dy_out

    lifted = contracted("test_a_declared_derivative_holds_every_order")(
        declared_tangent(KernelGlue(), _lifted_primal, _lifted_tangent))
    return lifted, (*closed.consts, *jvp_closed.consts)


def analyze_activation(fn: Callable[[jax.Array], jax.Array], shape: tuple[int, ...],
                       dtype: DTypeLike = jnp.float32, *,
                       with_epilogue: bool = False) -> ActivationAnalysis:
    """Analyze a norm activation once on its real `(shape, dtype)` domain: lift dynamic captures into
    explicit operands without inspecting device array values, and (when `with_epilogue`) translate static
    fp32 element programs."""
    probe = jax.ShapeDtypeStruct(shape, jnp.dtype(dtype))
    closed = jax.make_jaxpr(fn)(probe)
    jvp_closed = jax.make_jaxpr(lambda z, dz: jax.jvp(fn, (z,), (dz,)))(probe, probe)
    primal_dyn = tuple(c for c in closed.consts if is_dynamic_capture(c))
    jvp_dyn = tuple(c for c in jvp_closed.consts if is_dynamic_capture(c))
    lifted_fn, operands = _lift_traced_activation(fn, closed, jvp_closed, primal_dyn, jvp_dyn)
    if not with_epilogue:
        return ActivationAnalysis(lifted_fn, operands, Epilogue(None, None))
    if primal_dyn or jvp_dyn:
        return ActivationAnalysis(
            lifted_fn, operands,
            Epilogue(None, "activation captures a dynamic, device, or non-scalar array operand, "
                           "which a static element program does not hold"))
    const_key, refusal = _static_const_key((*closed.consts, *jvp_closed.consts))
    if const_key is None:
        return ActivationAnalysis(lifted_fn, operands, Epilogue(None, refusal))
    if type(fn).__hash__ is object.__hash__:
        epilogue = _epilogue_programs_cached(fn, shape, const_key)
    else:
        epilogue = _epilogue_programs_impl(fn, shape)
    return ActivationAnalysis(lifted_fn, operands, epilogue)


def epilogue_programs(fn: Callable[[jax.Array], jax.Array], *,
                      shape: tuple[int, ...] | None = None) -> Epilogue:
    """A norm's elementwise activation as Rime's row norm takes it (`RowNormDesc.epilogue`): its program on
    the fp32 normalized rows and its slope's (`jax.jvp` of it, entrywise), derived on the real domain
    `shape` (or `hooks.TILE` when omitted) without probing fabricated dimensions or inspecting device array
    values; none, and why, where either primal or slope is none of Rime's element programs or captures a
    traced, device, or non-scalar array operand."""
    from dew._rime import hooks

    real_shape = hooks.TILE if shape is None else shape
    return analyze_activation(fn, real_shape, jnp.float32, with_epilogue=True).epilogue


def norm_rime_desc(x: _ArrayLike, scale: _ArrayLike | None, branch: _ArrayLike | None = None,
                   gate: _ArrayLike | None = None, epilogue: Callable[[jax.Array], jax.Array] | None = None,
                   inject: _ArrayLike | None = None, *, activation: str | None = None,
                   gate_first: bool = False, rounded: bool = False, weight_offset: bool = False,
                   after_cast: bool = False, inverse_rounded: bool = False, weight_first: bool = False,
                   has_total: bool = False,
                   epilogue_info: Epilogue | None = None) -> RowNormDesc | None:
    """A norm's `RowNormDesc`, the activation after it as its programs; None where that activation is no
    element program of its entry (`epilogue_programs`), which Rime's row norm cannot run."""
    collapsed = (x.shape[-2] if x.ndim >= 2 else 0) if (branch is None and inject is not None) else None
    norm_shape = (*x.shape[:-2], x.shape[-1]) if (collapsed is not None and x.ndim >= 2) else x.shape
    if epilogue is None:
        programs = None
    else:
        translated = epilogue_programs(epilogue, shape=norm_shape) if epilogue_info is None else epilogue_info
        programs = translated.programs
    if epilogue is not None and programs is None:
        return None
    residual = "none" if branch is None else ("injected" if inject is not None else "add")
    period = scale.shape[0] if (scale is not None and scale.ndim == 2) else 1
    igroup = (x.shape[-2] if x.ndim >= 2 else 1) if (branch is not None and inject is not None) else 1
    return RowNormDesc(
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
        has_total=has_total,
        epilogue=programs,
    )


def launch_declined(case: _Launched, sm: str) -> str | None:
    """Why Rime's planner declines on `sm` the launches `case` states its dispatch makes (its `launch`,
    `composites.Launch.declined`); one that states none makes no launch of Rime's."""
    launched = case.launch
    return "the call makes no launch of Rime's" if launched is None else launched.declined(sm)


def rime_planned[C](case: C, declined: Callable[[C, str], str | None]) -> bool:
    """Whether the active target and JAX runtime run `case` through Rime's launches: a CUDA target, a JAX
    lowering Rime's composites, and its planner taking them (`declined`)."""
    return rime_ready() and (sm := target_sm()) is not None and declined(case, sm) is None


def rime_kernel[C](supports: tuple[Requirement[C], ...], declined: Callable[[C, str], str | None],
                   family: str, *, skip: tuple[str, ...] = ("capability",),
                   kind: str = "capability", name: str = "rime") -> Kernel[C]:
    """A selector's `Kernel(name, ...)`, 'rime' unless an op names two of Rime's launches apart (the decode's
    fused step, `linear.FUSED_DECODE`): the call's own requirements (`supports`, those coded in `skip`
    aside), a CUDA target and a JAX lowering Rime's composites, and Rime's planner taking the call's launches
    on that target (`declined`, why it declines them, None where it takes them: `launch_declined` of the
    launches a case states). A decline is a limit Rime's planner lifts, its refusal Rime's own reason under
    the row tracking the `family`'s plan, so a GPU's claim on the family's route stays while it holds
    (`tests/model_flows.claimed`, row 20260)."""
    shared = tuple(req for req in supports if req.code not in skip)
    return Kernel[C](
        name,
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
            analysed("rime_plan", lambda case: plan_refused(functools.partial(declined, case), family),
                     plan_row(family), kind),
        ),
        rime=True,
    )


def plan_row(family: str) -> str:
    """The row tracking Rime's plan of a `family`'s launches, a decline's (`plan_refused`)."""
    return f"roadmap: Rime's {family} plan"


def plan_refused(declined: Callable[[str], str | None], family: str) -> Refusal | None:
    """The refusal Rime gives a call's launches where it is traced: none where they run; a JAX lowering no
    Rime composite, or a call no CUDA target lowers, refused as such (`INHERENT`); its planner's decline on
    the target (`declined`, why it declines them on an SM, None where it takes them) its own reason under
    the row tracking the `family`'s plan (`plan_row`): a limit Rime's planner lifts, so a GPU's claim on the
    family's route stays while it holds (`tests/model_flows.claimed`, row 20260). The one reading of a
    planner's verdict as a refusal, every Rime kernel's."""
    if not rime_ready():
        return Refusal("rime_runtime", "the active JAX build does not lower Rime composites", INHERENT)
    if (sm := target_sm()) is None:
        return Refusal("rime_target", "no CUDA sm80+ lowering target to plan the launches for", INHERENT)
    reason = declined(sm)
    return None if reason is None else Refusal(
        "rime_plan", f"Rime's planner declines the {family}'s launches on {sm}: {reason}", plan_row(family))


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
        x, weight, branch=branch, gate=gate, epilogue=norm.epilogue, inject=inject,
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
