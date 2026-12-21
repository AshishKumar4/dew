"""Paired forward and reverse rewrite of a hyper-connection's gated read (`hyper_connections._gated_read`,
row 17769): its forward up projection and read become one `wide.Narrowed` launch returning the rounded
up-projection residual in `wide.interleaved` run layout beside the read (no de-interleave transpose, no
saved `logistic(up)` gate or fp32 slope residual), and its reverse runs one `gated_read.read_reverse` launch
over that interleaved residual (fusing an independent autodiff `add_jaxvals_p` cotangent when available
before `d_up`), feeding `d_up` directly into the up projection's backward against the interleaved weight
matrix so only the compact `[rank, ways * width]` weight gradient is de-interleaved.

Unifies flat bodies (single-device, `remat2` backward bodies, Explicit meshes without `mapped_with`) and
paired `shard_map` bodies (`joined.mapped_with` -> `sharding.on_shards` on Auto and Explicit meshes) around
one producer/pullback matcher, one capability/admission check, and one backward splice builder."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from flax.typing import PrecisionLike
from jax._src import ad_util, core as jax_core, shard_map
from jax.extend import core as jcore

from dew.algebra import forms, hooked, setting, shards, statistics, views
from dew.algebra.fusion import (
    FORWARD,
    LOWERED_AS_REWRITTEN,
    Index,
    NarrowedRead,
    _declared_launch,
    _prologue,
    _stated_program,
    dews_logistic,
    narrowed_epilogue,
    narrowed_stage,
    product_form,
)
from dew.nn import derivative_kinds
from dew.nn.kernels import generation, launches
from dew.nn.nested import nested
from dew.nn.programs import equations, live as live_equations, ordered_reshape, shape_of, with_equations


def _reverse_supported() -> bool:
    """Whether the chosen stream read admits a native or interpreted reverse launch."""
    from dew.nn.kernels import gated_read as kernel_gated_read

    if kernel_gated_read.portable_requested():
        return False
    assumed = generation.assumption()
    return (assumed is not None and assumed.interpreted) or kernel_gated_read.native_supported()


def rewritten(jaxpr: jcore.Jaxpr, *, _base: tuple[Hashable, Hashable] | None = None) -> jcore.Jaxpr:
    """`jaxpr` with paired narrowed gated-read forwards and reverses rewritten onto `wide.Narrowed` +
    `dew.nn.kernels.gated_read.read_reverse` where admitted under default fast numerics; `jaxpr` unchanged
    otherwise (including accurate numerics, where traced narrow rounding points stand as written)."""
    del _base
    if (not LOWERED_AS_REWRITTEN.get() or launches.interpreting() is not None
            or setting.accurate() or not _reverse_supported()):
        return jaxpr
    has_smap = any(eq.primitive is shard_map.shard_map_p for eq in jaxpr.eqns)
    has_flat = any(eq.primitive is jax.lax.broadcast_in_dim_p for eq in jaxpr.eqns)
    if not has_smap and not has_flat:
        return jaxpr
    current = _rewrite_shard_maps(jaxpr) if has_smap else jaxpr
    return _rewrite_flat(current) if has_flat else current


class _UpForward(NamedTuple):
    """Plain up-projection producing `up` (`[*rows, ways * width]`, 16-bit)."""

    places: tuple[int, ...]
    gates: jcore.Var
    gates_2d: jcore.Var | None
    w_up: jcore.Var
    up: jcore.Var
    precision: PrecisionLike
    product_eq: jcore.JaxprEqn


class _Producer(NamedTuple):
    """Matched forward producer of `_gated_read(ways, up_proj(gates), normed)`: full (`forward_read` not
    None) when the forward read lives in the body, or rematerialized (`forward_read` None) when DCE removed
    the forward read."""

    up_fwd: _UpForward
    places: tuple[int, ...]
    logistic_place: int
    gate_reshape: int
    ways: int
    width: int
    rows: tuple[int, ...]
    normed: jcore.Var
    normed_s: jcore.Var
    gate_flat: jcore.Var
    gate_s: jcore.Var
    slope: jcore.Var | None
    up_dtype: jnp.dtype
    widened_sum: bool | None = None
    forward_read: NarrowedRead | None = None

    @property
    def out_dtype(self) -> jnp.dtype:
        return self.up_dtype if self.forward_read is None else forms.aval(self.forward_read.final).dtype


class _UpBackward(NamedTuple):
    """Matched up-projection backward consuming `d_up`."""

    kind: str  # "gemm_bwd" or "dots"
    places: tuple[int, ...]
    w_up: jcore.Var | None
    gemm_place: int | None
    w_up_index: int | None
    d_up_index: int | None
    dw_out_index: int | None
    d_gates_place: int | None
    dw_place: int | None
    d_up_reshape: int | None
    d_up_cast: int | None = None
    dw_transposed: bool = False


class _BackwardMatch(NamedTuple):
    """Matched reverse of `_gated_read` and its `up_proj` backward."""

    places: tuple[int, ...]
    d_read: jcore.Var
    d_normed: jcore.Var
    d_normed_s: jcore.Var
    d_up: jcore.Var
    d_normed_flat: bool
    up_bwd: _UpBackward


class _OtherPlan(NamedTuple):
    """Independent autodiff `add_jaxvals_p` cotangent of `d_normed` fused into `read_reverse`."""

    other: jcore.Var
    add_place: int
    add_out: jcore.Var
    alias: jcore.Var


def _literal_float(atom: jcore.Var | jcore.Literal) -> float | None:
    if isinstance(atom, jcore.Literal):
        aval = forms.aval(atom)
        if aval.shape == () and jnp.issubdtype(aval.dtype, jnp.number):
            return float(np.asarray(atom.val).item())
    return None


def _is_scale_by_inv(eq: jcore.JaxprEqn, ways: int) -> bool:
    """Whether `eq` divides by `ways` or multiplies by `1 / ways`."""
    if eq.primitive is jax.lax.div_p:
        divisor = _literal_float(eq.invars[1])
        return divisor is not None and math.isclose(divisor, float(ways), rel_tol=0.0, abs_tol=1e-6)
    if eq.primitive is jax.lax.mul_p:
        for atom in eq.invars:
            factor = _literal_float(atom)
            if factor is not None and math.isclose(factor, 1.0 / ways, rel_tol=1e-6, abs_tol=1e-9):
                return True
    return False


def _has_accurate_logistic(eq: jcore.JaxprEqn) -> bool:
    """Whether `eq` (or any nested `dews_logistic` span inside its call body) was bound under
    `Numerics(forms='accurate')`."""
    from dew.nn.numerics import Numerics

    spans: list[jcore.JaxprEqn] = []
    if (direct := dews_logistic(eq)) is not None:
        spans.append(direct)
    if eq.primitive is derivative_kinds.marked_call_p:
        spans.extend(span for inner in equations(eq.params["call_jaxpr"])
                     if (span := dews_logistic(inner)) is not None)
    for span in spans:
        kind = span.params.get("kind")
        if isinstance(kind, derivative_kinds.Protected):
            for _, value in kind.statics:
                if isinstance(value, Numerics) and value.forms == "accurate":
                    return True
    return False


def _is_logistic_forward(eq: jcore.JaxprEqn) -> tuple[jcore.Var, jcore.Var | None] | None:
    """If `eq` is Dew's fast-numerics logistic (or its VJP forward `Algebra` span), return
    `(gate_flat, optional_slope)`; None if bound under accurate numerics."""
    if _has_accurate_logistic(eq):
        return None
    if dews_logistic(eq) is not None and len(eq.outvars) == 1:
        return eq.outvars[0], None
    if (eq.primitive is not derivative_kinds.marked_call_p
            or not isinstance(eq.params.get("kind"), derivative_kinds.Algebra)
            or len(eq.invars) != 1 or len(eq.outvars) not in (1, 2)):
        return None
    body = eq.params["call_jaxpr"]
    if not body.eqns or dews_logistic(body.eqns[0]) is None:
        return None
    if body.eqns[0].invars[0] is not body.invars[0] or body.outvars[0] is not body.eqns[0].outvars[0]:
        return None
    slope = eq.outvars[1] if len(eq.outvars) == 2 else None
    return eq.outvars[0], slope


def _is_logistic_backward(eq: jcore.JaxprEqn, residuals: set[jcore.Var], d_gate: jcore.Var) -> bool:
    """Whether `eq` is Dew's fast-numerics logistic VJP backward taking `(up_or_slope, d_gate)`."""
    if (eq.primitive is not derivative_kinds.marked_call_p
            or not isinstance(eq.params.get("kind"), derivative_kinds.Algebra)
            or len(eq.invars) != 2 or len(eq.outvars) != 1):
        return False
    a, b = eq.invars
    if not ((a in residuals and b is d_gate) or (b in residuals and a is d_gate)):
        return False
    if _has_accurate_logistic(eq):
        return False
    body = eq.params["call_jaxpr"]
    if any(dews_logistic(inner) is not None for inner in equations(body)):
        return True
    return any(inner.primitive is jax.lax.mul_p for inner in body.eqns)


def _trace_plain_alias(var: jcore.Var, target: jcore.Var, makers: Mapping[jcore.Var, jcore.JaxprEqn],
                       used: set[int], dtype: jnp.dtype, *, allow_unit_axes: bool) -> bool:
    """Verify `var` equals `target` strictly through same-dtype identity casts (and, if `allow_unit_axes`,
    order-preserving unit-axis inserts/squeezes/slices), recording every traversed equation in `used`."""
    cur = var
    while cur is not target:
        eq = makers.get(cur)
        if eq is None or len(eq.invars) != 1 or not isinstance(src := eq.invars[0], jcore.Var):
            return False
        prim = eq.primitive
        if prim is jax.lax.convert_element_type_p:
            if forms.aval(src).dtype != dtype or forms.aval(cur).dtype != dtype:
                return False
        elif not allow_unit_axes:
            return False
        elif prim is jax.lax.broadcast_in_dim_p:
            dims = tuple(eq.params["broadcast_dimensions"])
            if (math.prod(shape_of(src)) != math.prod(shape_of(cur))
                    or dims != tuple(sorted(dims))):
                return False
        elif prim is jax.lax.slice_p:
            strides = eq.params.get("strides")
            if (shape_of(src) != shape_of(cur) or any(s != 0 for s in eq.params["start_indices"])
                    or (strides is not None and any(s != 1 for s in strides))):
                return False
        elif prim is not jax.lax.squeeze_p and not ordered_reshape(eq):
            return False
        used.add(id(eq))
        cur = src
    return True


def _plain_gemm_dot(prog: jcore.Jaxpr, up_dtype: jnp.dtype) -> jcore.JaxprEqn | None:
    """If `prog` is strictly a plain dense forward `dot_general(invars[0], alias(invars[1]))` with optional
    trailing cast to `up_dtype` (no epilogue, prologue, bias, transpose_rhs, or extra ops), return that
    `dot_general` equation; otherwise None."""
    if len(prog.invars) < 2 or len(prog.outvars) != 1 or not isinstance(cur := prog.outvars[0], jcore.Var):
        return None
    live = live_equations(prog.eqns, prog.outvars)
    makers = {eq.outvars[0]: eq for eq in live if len(eq.outvars) == 1}
    used: set[int] = set()
    if (tail := makers.get(cur)) is not None and tail.primitive is jax.lax.convert_element_type_p:
        if forms.aval(tail.outvars[0]).dtype != up_dtype or not isinstance(tail.invars[0], jcore.Var):
            return None
        used.add(id(tail))
        cur = tail.invars[0]
    dot_eq = makers.get(cur)
    if dot_eq is None or product_form(dot_eq) != FORWARD:
        return None
    if not all(isinstance(v, jcore.Var) for v in dot_eq.invars[:2]):
        return None
    lhs_in, rhs_in = dot_eq.invars[0], dot_eq.invars[1]
    assert isinstance(lhs_in, jcore.Var) and isinstance(rhs_in, jcore.Var)
    used.add(id(dot_eq))
    if not _trace_plain_alias(lhs_in, prog.invars[0], makers, used, up_dtype, allow_unit_axes=False):
        return None
    if not _trace_plain_alias(rhs_in, prog.invars[1], makers, used, up_dtype, allow_unit_axes=True):
        return None
    if len(used) != len(live):
        return None
    return dot_eq


def _match_up_forward(index: Index, up: jcore.Var) -> _UpForward | None:
    """Match `up` (`[*rows, ways * width]`, 16-bit) produced by either an unopened plain `gemm` launch or a
    bare `dot_general` (`FORWARD`) with optional narrowing cast."""
    up_dtype = forms.aval(up).dtype
    if not jnp.issubdtype(up_dtype, jnp.floating) or up_dtype.itemsize != 2:
        return None
    jaxpr = index.jaxpr
    p = index.producer.get(up)
    if p is None:
        return None
    # Case 1: unopened plain `gemm` launch (`marked_call[KernelGlue]` -> optional `ordered_reshape`).
    places: list[int] = []
    cur_p, cur_eq = p, jaxpr.eqns[p]
    if ordered_reshape(cur_eq) and isinstance(cur_eq.invars[0], jcore.Var):
        places.append(cur_p)
        prev = index.producer.get(cur_eq.invars[0])
        if prev is None:
            return None
        cur_p, cur_eq = prev, jaxpr.eqns[prev]
    declared = _declared_launch(cur_eq)
    if declared is not None:
        span, operands, _ = declared
        if len(operands) == 3 and len(cur_eq.outvars) == 1 and (stated := _stated_program(span)) is not None:
            dot_eq = _plain_gemm_dot(stated[0], up_dtype)
            if dot_eq is not None and all(isinstance(v, jcore.Var) for v in operands[:2]):
                gates_2d, w_up = operands[0], operands[1]
                assert isinstance(gates_2d, jcore.Var) and isinstance(w_up, jcore.Var)
                if (len(shape_of(gates_2d)) == 2 and len(shape_of(w_up)) == 2
                        and shape_of(w_up)[1] == shape_of(up)[-1]
                        and forms.aval(gates_2d).dtype == forms.aval(w_up).dtype == up_dtype):
                    gates: jcore.Var = gates_2d
                    gp = index.producer.get(gates_2d)
                    if (gp is not None and ordered_reshape(jaxpr.eqns[gp])
                            and isinstance(g_in := jaxpr.eqns[gp].invars[0], jcore.Var)
                            and shape_of(g_in)[:-1] == shape_of(up)[:-1]):
                        gates = g_in
                    places.append(cur_p)
                    return _UpForward(tuple(sorted(places)), gates, gates_2d, w_up, up,
                                      dot_eq.params.get("precision"), dot_eq)
    # Case 2: bare `dot_general` (`FORWARD`), optionally followed by narrowing cast to `up_dtype`.
    places = []
    cur_p, cur_eq = p, jaxpr.eqns[p]
    if cur_eq.primitive is jax.lax.convert_element_type_p and isinstance(cur_eq.invars[0], jcore.Var):
        places.append(cur_p)
        prev = index.producer.get(cur_eq.invars[0])
        if prev is None:
            return None
        cur_p, cur_eq = prev, jaxpr.eqns[prev]
    if product_form(cur_eq) == FORWARD and all(isinstance(v, jcore.Var) for v in cur_eq.invars[:2]):
        dot_lhs, dot_rhs = cur_eq.invars[0], cur_eq.invars[1]
        assert isinstance(dot_lhs, jcore.Var) and isinstance(dot_rhs, jcore.Var)
        if (len(shape_of(dot_rhs)) == 2 and shape_of(dot_rhs)[1] == shape_of(up)[-1]
                and forms.aval(dot_lhs).dtype == forms.aval(dot_rhs).dtype == up_dtype):
            places.append(cur_p)
            return _UpForward(tuple(sorted(places)), dot_lhs, None, dot_rhs, up,
                              cur_eq.params.get("precision"), cur_eq)
    return None


def _match_read_tail(index: Index, gate_s: jcore.Var, ways: int, rows: tuple[int, ...], width: int,
                     up_dtype: jnp.dtype
                     ) -> tuple[jcore.Var, jcore.Var, list[int], int, bool] | None:
    """Match `mul(gate_s, normed_s) -> [cast to f32] -> reduce_sum(axis=-2) -> div(ways) -> [narrow] -> read`,
    leaving any downstream widening cast after a narrow mean outside the forward region."""
    jaxpr = index.jaxpr
    for mul_p in index.readers.get(gate_s, ()):
        mul_eq = jaxpr.eqns[mul_p]
        if mul_eq.primitive is not jax.lax.mul_p or not all(isinstance(v, jcore.Var) for v in mul_eq.invars):
            continue
        a, b = mul_eq.invars
        normed_s = b if a is gate_s else a if b is gate_s else None
        if not isinstance(normed_s, jcore.Var) or forms.aval(normed_s).dtype != up_dtype:
            continue
        if shape_of(normed_s) != (*rows, ways, width):
            continue
        tail_places = [mul_p]
        cur_p = statistics._only_reader(index, mul_eq.outvars[0])
        if cur_p is None:
            continue
        widened_sum = False
        if jaxpr.eqns[cur_p].primitive is jax.lax.convert_element_type_p:
            if forms.aval(jaxpr.eqns[cur_p].outvars[0]).dtype != jnp.float32:
                continue
            widened_sum = True
            tail_places.append(cur_p)
            cur_p = statistics._only_reader(index, jaxpr.eqns[cur_p].outvars[0])
            if cur_p is None:
                continue
        total_eq = jaxpr.eqns[cur_p]
        if (total_eq.primitive is not jax.lax.reduce_sum_p
                or tuple(total_eq.params["axes"]) != (len(rows),)):
            continue
        total_place = cur_p
        tail_places.append(cur_p)
        div_p = statistics._only_reader(index, total_eq.outvars[0])
        if div_p is None or not _is_scale_by_inv(jaxpr.eqns[div_p], ways):
            continue
        tail_places.append(div_p)
        read_var = jaxpr.eqns[div_p].outvars[0]
        if widened_sum:
            cast_p = statistics._only_reader(index, read_var)
            if (cast_p is not None and jaxpr.eqns[cast_p].primitive is jax.lax.convert_element_type_p
                    and forms.aval(jaxpr.eqns[cast_p].outvars[0]).dtype == up_dtype):
                read_var = jaxpr.eqns[cast_p].outvars[0]
                tail_places.append(cast_p)
        normed: jcore.Var = normed_s
        np_place = index.producer.get(normed_s)
        if (np_place is not None and ordered_reshape(jaxpr.eqns[np_place])
                and isinstance(n_in := jaxpr.eqns[np_place].invars[0], jcore.Var)
                and shape_of(n_in) == (*rows, ways * width)):
            normed = n_in
        return normed, normed_s, tail_places, total_place, widened_sum
    return None


def _remat_normed_s(index: Index, gate_s: jcore.Var, gs_shape: tuple[int, ...],
                    up_dtype: jnp.dtype) -> jcore.Var | None:
    """Discover `normed_s` from `mul(gate_s, d_scaled)` and its sibling `mul(d_scaled, normed_s)` when the
    forward read was DCE'd inside `remat2[differentiated=True]`."""
    jaxpr = index.jaxpr
    for mn_p in index.readers.get(gate_s, ()):
        mn_eq = jaxpr.eqns[mn_p]
        if mn_eq.primitive is not jax.lax.mul_p:
            continue
        a, b = mn_eq.invars
        d_scaled = b if a is gate_s else a if b is gate_s else None
        if not isinstance(d_scaled, jcore.Var):
            continue
        for mg_p in index.readers.get(d_scaled, ()):
            if mg_p == mn_p or jaxpr.eqns[mg_p].primitive is not jax.lax.mul_p:
                continue
            x, y = jaxpr.eqns[mg_p].invars
            other = y if x is d_scaled else x if y is d_scaled else None
            if (isinstance(other, jcore.Var) and other is not gate_s
                    and shape_of(other) == gs_shape and forms.aval(other).dtype == up_dtype):
                return other
    return None


def _match_producers(index: Index, *, allow_dce_read: bool = False) -> list[_Producer]:
    """Find every forward `_gated_read` producer (full or, if `allow_dce_read`, DCE'd remat) in `index`."""
    from dew.nn.kernels.templates.gemm import wide

    jaxpr = index.jaxpr
    found: list[_Producer] = []
    for lp, eq in enumerate(jaxpr.eqns):
        if (log_info := _is_logistic_forward(eq)) is None:
            continue
        gflat, slope = log_info
        up_var = eq.invars[0]
        if not isinstance(up_var, jcore.Var):
            continue
        gp = statistics._only_reader(index, gflat)
        if gp is None or not ordered_reshape(jaxpr.eqns[gp]):
            continue
        gate_s = jaxpr.eqns[gp].outvars[0]
        gs_shape = shape_of(gate_s)
        if len(gs_shape) < 3:
            continue
        *rows, ways, width = gs_shape
        if ways not in (2, 4, 8) or width % wide.run_columns(ways):
            continue
        if shape_of(gflat) != (*rows, ways * width):
            continue
        up_fwd = _match_up_forward(index, up_var)
        if up_fwd is None:
            continue
        up_dtype = forms.aval(up_var).dtype
        tail = _match_read_tail(index, gate_s, ways, tuple(rows), width, up_dtype)
        if tail is not None:
            normed, normed_s, tail_places, total_place, widened_sum = tail
            places = tuple(sorted({*up_fwd.places, lp, gp, *tail_places}))
            forward_read = NarrowedRead(
                up_fwd.up, (_logistic_primal_eqn(jaxpr, lp, up_fwd.up, gflat),), jaxpr.eqns[gp],
                tuple(jaxpr.eqns[place] for place in tail_places if place < total_place),
                jaxpr.eqns[total_place],
                tuple(jaxpr.eqns[place] for place in tail_places if place > total_place),
                (normed_s,), ways)
            found.append(_Producer(
                up_fwd=up_fwd, places=places, logistic_place=lp, gate_reshape=gp, ways=ways, width=width,
                rows=tuple(rows), normed=normed, normed_s=normed_s, gate_flat=gflat, gate_s=gate_s,
                slope=slope, up_dtype=up_dtype, widened_sum=widened_sum, forward_read=forward_read))
        elif allow_dce_read:
            normed_s = _remat_normed_s(index, gate_s, gs_shape, up_dtype)
            if normed_s is None:
                continue
            places = tuple(sorted({*up_fwd.places, lp, gp}))
            found.append(_Producer(
                up_fwd=up_fwd, places=places, logistic_place=lp, gate_reshape=gp, ways=ways, width=width,
                rows=tuple(rows), normed=normed_s, normed_s=normed_s, gate_flat=gflat, gate_s=gate_s,
                slope=slope, up_dtype=up_dtype, widened_sum=None))
    return found


def _trace_d_read(index: Index, d_scaled: jcore.Var, ways: int, rows: tuple[int, ...], width: int,
                  up_dtype: jnp.dtype, *, out_dtype: jnp.dtype | None = None,
                  widened_sum: bool | None = None) -> jcore.Var | None:
    """Trace `d_scaled` (`[*rows, ways, width]`) backward through the inverse of the matched forward
    reduce/divide/cast chain to `d_read` (`[*rows, width]`), never stripping a downstream narrowing cast."""
    jaxpr = index.jaxpr
    cur: jcore.Var = d_scaled
    p = index.producer.get(cur)
    cast_after_bcast = False
    if p is not None and jaxpr.eqns[p].primitive is jax.lax.convert_element_type_p:
        c_in = jaxpr.eqns[p].invars[0]
        if not isinstance(c_in, jcore.Var) or forms.aval(c_in).dtype != jnp.float32:
            return None
        cast_after_bcast = True
        cur = c_in
        p = index.producer.get(cur)
    if widened_sum is not None and cast_after_bcast != widened_sum:
        return None
    if p is None or jaxpr.eqns[p].primitive is not jax.lax.broadcast_in_dim_p:
        return None
    bcast = jaxpr.eqns[p]
    b_in = bcast.invars[0]
    if tuple(bcast.params["broadcast_dimensions"]) != (*range(len(rows)), len(rows) + 1):
        return None
    if not isinstance(b_in, jcore.Var):
        return None
    p = index.producer.get(b_in)
    if p is None or not _is_scale_by_inv(jaxpr.eqns[p], ways):
        return None
    src = next((v for v in jaxpr.eqns[p].invars if isinstance(v, jcore.Var)), None)
    if src is None:
        return None
    cur = src
    if cast_after_bcast and out_dtype != jnp.float32:
        p = index.producer.get(cur)
        if (p is not None and jaxpr.eqns[p].primitive is jax.lax.convert_element_type_p
                and isinstance(dr_in := jaxpr.eqns[p].invars[0], jcore.Var)
                and forms.aval(cur).dtype == jnp.float32 and forms.aval(dr_in).dtype == up_dtype):
            cur = dr_in
    if shape_of(cur) != (*rows, width):
        return None
    if out_dtype is not None and forms.aval(cur).dtype != out_dtype:
        return None
    return cur


def _dot_role(eq: jcore.JaxprEqn) -> str | None:
    """Classify a `dot_general` as `"d_gates"` (`ct @ W^T`) or `"dw"` (`x^T @ ct`), permitting mixed floating
    operand dtypes emitted by `jax.vjp` of `dot_general(..., preferred_element_type=f32)`."""
    if eq.primitive is not jax.lax.dot_general_p or not forms.of_arrays(eq):
        return None
    if not all(jnp.issubdtype(forms.aval(v).dtype, jnp.inexact) for v in (*eq.invars[:2], *eq.outvars)):
        return None
    (left, right), batch = eq.params["dimension_numbers"]
    lhs, rhs = shape_of(eq.invars[0]), shape_of(eq.invars[1])
    if batch != ((), ()) or len(lhs) < 2:
        return None
    if len(rhs) == 2 and tuple(left) == (len(lhs) - 1,) and tuple(right) == (1,):
        return "d_gates"
    rows = tuple(range(len(lhs) - 1))
    if len(rhs) == len(lhs) and tuple(left) == tuple(right) == rows and lhs[:-1] == rhs[:-1]:
        return "dw"
    return None


def _match_up_backward(index: Index, d_up: jcore.Var, w_shape: tuple[int, ...], w_dtype: jnp.dtype, *,
                       w_up: jcore.Var | None = None,
                       gates_2d: jcore.Var | None = None) -> _UpBackward | None:
    """Match `up_proj`'s backward consuming `d_up` (either unopened `gemm_bwd` or bare `dot_general`s)."""
    jaxpr = index.jaxpr
    readers = index.readers.get(d_up, set())
    if d_up in index.escaping or not readers:
        return None
    cur, d_up_reshape = d_up, None
    if len(readers) == 1:
        only = next(iter(readers))
        if ordered_reshape(jaxpr.eqns[only]) and len(shape_of(jaxpr.eqns[only].outvars[0])) == 2:
            d_up_reshape = only
            cur = jaxpr.eqns[only].outvars[0]
            readers = index.readers.get(cur, set())
            if cur in index.escaping or not readers:
                return None
    if len(readers) == 1:
        gp = next(iter(readers))
        geq = jaxpr.eqns[gp]
        declared = _declared_launch(geq)
        if declared is not None:
            span, _, _ = declared
            kind = span.params["kind"]
            if (isinstance(kind, derivative_kinds.KernelGlue) and kind.hooked is not None
                    and hooked.LIVE in (statics := dict(kind.statics))):
                live_ops = statics[hooked.LIVE]
                invars = list(geq.invars)
                if ((live_ops is None or isinstance(live_ops, tuple)) and len(invars) >= 4 and cur in invars
                        and isinstance(invars[1], jcore.Var) and shape_of(invars[1]) == w_shape
                        and forms.aval(invars[1]).dtype == w_dtype and (w_up is None or invars[1] is w_up)
                        and (gates_2d is None or gates_2d in invars)):
                    dw_out = 1 if live_ops is None else (live_ops.index(1) if 1 in live_ops else None)
                    places = tuple(sorted(p for p in (d_up_reshape, gp) if p is not None))
                    return _UpBackward("gemm_bwd", places, invars[1], gp, 1, invars.index(cur), dw_out,
                                       None, None, d_up_reshape)
    d_up_cast: int | None = None
    if len(readers) == 1:
        only = next(iter(readers))
        if jaxpr.eqns[only].primitive is jax.lax.convert_element_type_p:
            d_up_cast = only
            cur = jaxpr.eqns[only].outvars[0]
            readers = index.readers.get(cur, set())
            if cur in index.escaping or not readers:
                return None
    d_gates_p: int | None = None
    dw_p: int | None = None
    dw_transposed = False
    matched_w: jcore.Var | None = None
    for rp in readers:
        req = jaxpr.eqns[rp]
        role = _dot_role(req)
        if (role == "d_gates" and req.invars[0] is cur
                and isinstance(req.invars[1], jcore.Var) and shape_of(req.invars[1]) == w_shape
                and forms.aval(req.invars[1]).dtype == w_dtype
                and (w_up is None or req.invars[1] is w_up)):
            if d_gates_p is not None:
                return None
            d_gates_p, matched_w = rp, req.invars[1]
        elif role == "dw" and (req.invars[1] is cur or req.invars[0] is cur):
            if dw_p is not None:
                return None
            dw_p = rp
            dw_transposed = req.invars[0] is cur
        else:
            return None
    if d_gates_p is None and dw_p is None:
        return None
    places = tuple(sorted(p for p in (d_up_reshape, d_up_cast, d_gates_p, dw_p) if p is not None))
    return _UpBackward("dots", places, matched_w, None, None, None, None, d_gates_p, dw_p, d_up_reshape,
                       d_up_cast, dw_transposed)


def _match_backward(index: Index, *, ways: int, width: int, rows: tuple[int, ...], gate_s: jcore.Var,
                    normed_s: jcore.Var, residuals: set[jcore.Var], w_shape: tuple[int, ...],
                    w_dtype: jnp.dtype, out_dtype: jnp.dtype | None = None,
                    widened_sum: bool | None = None, w_up: jcore.Var | None = None,
                    gates_2d: jcore.Var | None = None) -> _BackwardMatch | None:
    """Match `_gated_read`'s backward and its `up_proj` backward in `index.jaxpr`."""
    jaxpr = index.jaxpr
    for mn_p in index.readers.get(gate_s, ()):
        mn_eq = jaxpr.eqns[mn_p]
        if mn_eq.primitive is not jax.lax.mul_p:
            continue
        a, b = mn_eq.invars
        d_scaled = b if a is gate_s else a if b is gate_s else None
        if not isinstance(d_scaled, jcore.Var) or d_scaled is normed_s:
            continue
        mg_p = next((p for p in index.readers.get(d_scaled, ())
                     if p != mn_p and jaxpr.eqns[p].primitive is jax.lax.mul_p
                     and normed_s in jaxpr.eqns[p].invars), None)
        if mg_p is None:
            continue
        d_read = _trace_d_read(index, d_scaled, ways, rows, width, w_dtype, out_dtype=out_dtype,
                               widened_sum=widened_sum)
        if d_read is None:
            continue
        d_normed_s = mn_eq.outvars[0]
        dg_reshape = statistics._only_reader(index, jaxpr.eqns[mg_p].outvars[0])
        if dg_reshape is None or not ordered_reshape(jaxpr.eqns[dg_reshape]):
            continue
        d_gate = jaxpr.eqns[dg_reshape].outvars[0]
        if shape_of(d_gate) != (*rows, ways * width):
            continue
        log_bwd_p = statistics._only_reader(index, d_gate)
        if log_bwd_p is None or not _is_logistic_backward(jaxpr.eqns[log_bwd_p], residuals, d_gate):
            continue
        d_up = jaxpr.eqns[log_bwd_p].outvars[0]
        up_bwd = _match_up_backward(index, d_up, w_shape, w_dtype, w_up=w_up, gates_2d=gates_2d)
        if up_bwd is None:
            continue
        dn_reshape = statistics._only_reader(index, d_normed_s)
        d_normed, d_normed_flat = d_normed_s, False
        dn_places = [mn_p]
        if (dn_reshape is not None and ordered_reshape(jaxpr.eqns[dn_reshape])
                and shape_of(jaxpr.eqns[dn_reshape].outvars[0]) == (*rows, ways * width)):
            d_normed = jaxpr.eqns[dn_reshape].outvars[0]
            d_normed_flat = True
            dn_places.append(dn_reshape)
        bwd_places = tuple(sorted({*dn_places, mg_p, dg_reshape, log_bwd_p}))
        return _BackwardMatch(bwd_places, d_read, d_normed, d_normed_s, d_up, d_normed_flat, up_bwd)
    return None


def _depends_on(index: Index, root: jcore.Var, forbidden: set[jcore.Var]) -> bool:
    """Whether `root` transitively depends on any variable in `forbidden`."""
    seen: set[jcore.Var] = set()
    stack = [root]
    while stack:
        var = stack.pop()
        if var in forbidden:
            return True
        if var in seen:
            continue
        seen.add(var)
        p = index.producer.get(var)
        if p is not None:
            stack.extend(inv for inv in index.jaxpr.eqns[p].invars if isinstance(inv, jcore.Var))
    return False


def _find_independent_other(index: Index, d_normed: jcore.Var, blocked: set[jcore.Var], *,
                            before_place: int | None = None,
                            removed: set[int] | None = None) -> _OtherPlan | None:
    """If `d_normed`'s sole reader (directly or across a 1-to-1 `views.fence`) is autodiff cotangent
    accumulation (`ad_util.add_jaxvals_p`) with an independent `other` produced before `before_place` (and
    before any traversed fence), return `_OtherPlan(other, add_place, add_out, alias)`."""
    jaxpr = index.jaxpr
    cur = d_normed
    limit = before_place
    rp = statistics._only_reader(index, cur)
    if rp is None or (removed is not None and rp in removed):
        return None
    eq = jaxpr.eqns[rp]
    if (fence := views.fence(eq)) is not None:
        passed = fence.passing({cur})
        if len(passed) != 1:
            return None
        limit = rp if limit is None else min(limit, rp)
        cur = next(iter(passed))
        rp = statistics._only_reader(index, cur)
        if rp is None or (removed is not None and rp in removed):
            return None
        eq = jaxpr.eqns[rp]
    if eq.primitive is not ad_util.add_jaxvals_p:
        return None
    a, b = eq.invars
    other = b if a is cur else a if b is cur else None
    if not isinstance(other, jcore.Var) or other is cur:
        return None
    if shape_of(other) != shape_of(d_normed) or forms.aval(other).dtype != forms.aval(d_normed).dtype:
        return None
    prod = index.producer.get(other)
    if prod is not None and (
            (limit is not None and prod >= limit) or (removed is not None and prod in removed)):
        return None
    if _depends_on(index, other, blocked):
        return None
    return _OtherPlan(other, rp, eq.outvars[0], cur)


def _interleaved_runs(w_up, ways: int, width: int):
    from dew.nn.kernels.templates.gemm import wide

    return wide.interleaved(*(w_up[:, way * width:(way + 1) * width] for way in range(ways)))


def _logistic_primal_eqn(jaxpr: jcore.Jaxpr, logistic_place: int, up: jcore.Var,
                         gate_flat: jcore.Var) -> jcore.JaxprEqn:
    """The traced `dews_logistic` primal equation computing `gate_flat` from `up`."""
    eq = jaxpr.eqns[logistic_place]
    if dews_logistic(eq) is not None:
        return eq
    body = eq.params["call_jaxpr"]
    return body.eqns[0].replace(invars=[up], outvars=[gate_flat])


def _narrowed_interleaved_call(prod: _Producer, plan: NarrowedRead):
    """Forward `wide.Narrowed` call replaying `plan` via `fusion.narrowed_epilogue` and returning
    `(up_interleaved, read)` directly without transposing `up`."""
    from dew.nn.kernels import gemm

    def call(gates, w_up, normed):
        rows = gates.shape[:-1]
        w_inter = _interleaved_runs(w_up, prod.ways, prod.width)
        side = normed.reshape(-1, prod.ways, prod.width)
        hook = narrowed_epilogue(plan, (side,), saved=True, returned=True)
        assumed = generation.assumption()
        made = gemm.gemm(gates.reshape(-1, gates.shape[-1]), w_inter, None, epilogue=hook,
                         out_dtype=prod.out_dtype, out_dtypes=(prod.up_dtype, prod.out_dtype),
                         precision=prod.up_fwd.precision,
                         interpret_on_cpu=assumed is not None and assumed.interpreted)
        return made[0].reshape(*rows, prod.ways * prod.width), made[1].reshape(*rows, prod.width)

    return call


def _read_reverse_call(ways: int, width: int, rows_rank: int, *, flat_out: bool, inside_map: bool):
    """Reverse call invoking `dew.nn.kernels.gated_read.read_reverse` (with optional `other`)."""
    from dew.nn.kernels import gated_read as kernel_gated_read

    *row_axes, width_axis = statistics._row_axes(rows_rank)
    axes = None if inside_map else (*row_axes, None, width_axis)

    def call(up_inter, normed, d_read, *rest):
        lead = d_read.shape[:-1]
        streams = normed.reshape(*lead, ways, width)
        other = None if not rest else rest[0].reshape(*lead, ways, width)
        assumed = generation.assumption()
        interpret = True if assumed is not None and assumed.interpreted else None
        d_up, d_streams = kernel_gated_read.read_reverse(
            up_inter, streams, d_read, other, axes=axes, interpret=interpret)
        return d_up, d_streams.reshape(*lead, ways * width) if flat_out else d_streams

    return call


def _interleave_w(ways: int, width: int):
    return lambda w_up: (_interleaved_runs(w_up, ways, width),)


def _deinterleave_w(ways: int, *, transposed: bool = False):
    from dew.nn.kernels.templates.gemm import wide

    if transposed:
        return lambda dw_inter: (jnp.concatenate(wide.deinterleaved(dw_inter.T, ways), axis=-1).T,)
    return lambda dw_inter: (jnp.concatenate(wide.deinterleaved(dw_inter, ways), axis=-1),)


def _private_confined(index: Index, prod: _Producer, allowed_places: set[int],
                      allowed_escaping: set[jcore.Var]) -> bool:
    """Whether every private value of `prod` has readers only in `allowed_places` and escapes only via
    `allowed_escaping`."""
    private = [*(index.jaxpr.eqns[p].outvars[0] for p in prod.up_fwd.places), prod.gate_flat, prod.gate_s,
               *((prod.slope,) if prod.slope is not None else ())]
    return all(index.readers.get(v, set()) <= allowed_places
               and (v not in index.escaping or v in allowed_escaping) for v in private)


def _admitted(index: Index, prod: _Producer, *, mapped: shards.Shards | None = None,
              manual_mesh=None) -> generation.Route | None:
    """Unified capability and selector admission across flat, remat, and shard-map rewrites."""
    from dew.nn.kernels import gemm
    from dew.nn.kernels.selection import KernelRefused

    if generation.kernel_named(generation.Choice.GROUPED_MATMUL) == "xla":
        return None
    def producer():
        gates = prod.up_fwd.gates
        rows = shape_of(gates)[:-1] if len(shape_of(gates)) > 2 else None
        return _prologue(index, gates, set(), rows, mapped=mapped is not None)

    stage, reason = narrowed_stage(prod.ways, prod.width, producer)
    if reason:
        return None
    if prod.forward_read is None:
        return stage
    call = _narrowed_interleaved_call(prod, prod.forward_read)
    norm_tail = shape_of(prod.normed)[len(prod.rows):]
    if mapped is not None:
        local = mapped.plan.local or prod.rows
        shapes = (jax.ShapeDtypeStruct((*local, shape_of(prod.up_fwd.gates)[-1]), prod.up_dtype),
                  jax.ShapeDtypeStruct(shape_of(prod.up_fwd.w_up), prod.up_dtype),
                  jax.ShapeDtypeStruct((*local, *norm_tail), prod.up_dtype))
        ctx = shards.weighed(mapped)
    else:
        shapes = (jax.ShapeDtypeStruct((*prod.rows, shape_of(prod.up_fwd.gates)[-1]), prod.up_dtype),
                  jax.ShapeDtypeStruct(shape_of(prod.up_fwd.w_up), prod.up_dtype),
                  jax.ShapeDtypeStruct((*prod.rows, *norm_tail), prod.up_dtype))
        ctx = (jax.sharding.use_abstract_mesh(manual_mesh) if manual_mesh is not None
               else contextlib.nullcontext())
    try:
        with forms.meshed((prod.up_fwd.gates, prod.up_fwd.w_up, prod.normed)), ctx, (
                generation.routes(alone=True)) as found, gemm.unbuilt():
            jax.eval_shape(call, *shapes)
    except KernelRefused:
        return None
    launch = next((route for route in reversed(found) if route.choice == "grouped_matmul"), None)
    return stage if launch is not None and launch.refusal is None and launch.kernel != "xla" else None


def _trace_eqns(fn: Callable, in_vars: Sequence[jcore.Var], out_vars: Sequence[jcore.Var], *,
                wrap_nested: bool = True, manual_mesh=None) -> list[jcore.JaxprEqn]:
    """Trace `fn` over `in_vars`' types and return equations bound to `in_vars` and `out_vars`."""
    placed = manual_mesh is None and forms.mesh_named(in_vars) is not None
    with (jax.sharding.use_abstract_mesh(manual_mesh) if manual_mesh is not None
          else forms.meshed(in_vars)):
        shapes = [forms.typed(var, placed=placed) for var in in_vars]
        traced = jax.make_jaxpr(nested(fn) if wrap_nested else fn)(*shapes)
    assert not traced.consts, "gated_read helper closed over constants"
    sub = traced.jaxpr
    for out, made in zip(out_vars, sub.outvars, strict=True):
        assert jax_core.typematch(out.aval, made.aval), (out.aval, made.aval)
    env: dict[jcore.Var, jcore.Var] = dict(zip(sub.invars, in_vars, strict=True))
    out_map = dict(zip(sub.outvars, out_vars, strict=True))
    eqns: list[jcore.JaxprEqn] = []
    for eq in sub.eqns:
        new_in = [env.get(v, v) if isinstance(v, jcore.Var) else v for v in eq.invars]
        new_out = [out_map[v] if v in out_map else env.setdefault(v, jcore.Var(v.aval)) for v in eq.outvars]
        env.update(zip(eq.outvars, new_out, strict=True))
        eqns.append(eq.replace(invars=new_in, outvars=new_out))
    return eqns


def _rewire_up_backward(eqns: Sequence[jcore.JaxprEqn], up_bwd: _UpBackward, d_up_inter: jcore.Var,
                        ways: int, width: int, *, manual_mesh=None,
                        w_inter: jcore.Var | None = None) -> tuple[dict[int, list[jcore.JaxprEqn]], set[int]]:
    """Produce replacement equations for `up_proj`'s backward using `wide.interleaved(w_up)` and
    `d_up_inter`, de-interleaving only the compact `[rank, ways * width]` weight gradient."""
    insert_at: dict[int, list[jcore.JaxprEqn]] = {}
    removed: set[int] = set()
    w_eqns: list[jcore.JaxprEqn] = []
    if w_inter is None and up_bwd.w_up is not None:
        w_inter = jcore.Var(up_bwd.w_up.aval)
        w_eqns = _trace_eqns(_interleave_w(ways, width), (up_bwd.w_up,), (w_inter,), wrap_nested=False,
                             manual_mesh=manual_mesh)
    if up_bwd.kind == "gemm_bwd":
        assert (up_bwd.gemm_place is not None and up_bwd.w_up_index is not None
                and up_bwd.d_up_index is not None and w_inter is not None)
        geq = eqns[up_bwd.gemm_place]
        d_in = d_up_inter
        pre = list(w_eqns)
        if up_bwd.d_up_reshape is not None:
            req = eqns[up_bwd.d_up_reshape]
            d_in = jcore.Var(req.outvars[0].aval)
            pre.append(req.replace(invars=[d_up_inter], outvars=[d_in]))
            removed.add(up_bwd.d_up_reshape)
        new_invars = list(geq.invars)
        new_invars[up_bwd.w_up_index] = w_inter
        new_invars[up_bwd.d_up_index] = d_in
        new_outvars = list(geq.outvars)
        post: list[jcore.JaxprEqn] = []
        if up_bwd.dw_out_index is not None:
            orig_dw = new_outvars[up_bwd.dw_out_index]
            dw_inter = jcore.Var(orig_dw.aval)
            new_outvars[up_bwd.dw_out_index] = dw_inter
            post = _trace_eqns(_deinterleave_w(ways), (dw_inter,), (orig_dw,), wrap_nested=False,
                               manual_mesh=manual_mesh)
        removed.add(up_bwd.gemm_place)
        insert_at[up_bwd.gemm_place] = [*pre, geq.replace(invars=new_invars, outvars=new_outvars), *post]
        return insert_at, removed
    d_in = d_up_inter
    first_p = min(p for p in (up_bwd.d_gates_place, up_bwd.dw_place) if p is not None)
    pre = list(w_eqns) if up_bwd.d_gates_place is not None else []
    if up_bwd.d_up_reshape is not None:
        req = eqns[up_bwd.d_up_reshape]
        d_in = jcore.Var(req.outvars[0].aval)
        pre.append(req.replace(invars=[d_up_inter], outvars=[d_in]))
        removed.add(up_bwd.d_up_reshape)
    if up_bwd.d_up_cast is not None:
        ceq = eqns[up_bwd.d_up_cast]
        d_cast = jcore.Var(ceq.outvars[0].aval)
        pre.append(ceq.replace(invars=[d_in], outvars=[d_cast]))
        d_in = d_cast
        removed.add(up_bwd.d_up_cast)
    if pre:
        insert_at[first_p] = pre
    if up_bwd.d_gates_place is not None:
        assert w_inter is not None
        eq = eqns[up_bwd.d_gates_place]
        removed.add(up_bwd.d_gates_place)
        insert_at.setdefault(up_bwd.d_gates_place, []).append(eq.replace(invars=[d_in, w_inter]))
    if up_bwd.dw_place is not None:
        eq = eqns[up_bwd.dw_place]
        orig_dw = eq.outvars[0]
        dw_inter = jcore.Var(orig_dw.aval)
        removed.add(up_bwd.dw_place)
        post = _trace_eqns(_deinterleave_w(ways, transposed=up_bwd.dw_transposed), (dw_inter,), (orig_dw,),
                           wrap_nested=False, manual_mesh=manual_mesh)
        new_invars = [d_in, eq.invars[1]] if up_bwd.dw_transposed else [eq.invars[0], d_in]
        insert_at.setdefault(up_bwd.dw_place, []).extend(
            [eq.replace(invars=new_invars, outvars=[dw_inter]), *post])
    return insert_at, removed


def _plan_backward_splice(eqns: Sequence[jcore.JaxprEqn], *, ways: int, width: int, rows_rank: int,
                          up_inter: jcore.Var, normed: jcore.Var, bwd: _BackwardMatch,
                          other: jcore.Var | None, rev_place: int, w_inter: jcore.Var | None = None,
                          inside_map: bool = False, manual_mesh=None
                          ) -> tuple[set[int], dict[int, list[jcore.JaxprEqn]]]:
    """Build the shared backward splice (`gated_read.read_reverse` + rewired `up_proj` backward) used by
    flat, remat, and `shard_map` bodies alike."""
    bwd_call = _read_reverse_call(ways, width, rows_rank, flat_out=bwd.d_normed_flat, inside_map=inside_map)
    d_up_inter = jcore.Var(bwd.d_up.aval)
    rev_in = (up_inter, normed, bwd.d_read, *(() if other is None else (other,)))
    rev_eqns = _trace_eqns(bwd_call, rev_in, (d_up_inter, bwd.d_normed), manual_mesh=manual_mesh)
    up_ins, up_rem = _rewire_up_backward(eqns, bwd.up_bwd, d_up_inter, ways, width,
                                         manual_mesh=manual_mesh, w_inter=w_inter)
    removed = set(bwd.places) | up_rem
    insert_at: dict[int, list[jcore.JaxprEqn]] = {rev_place: rev_eqns}
    for place, eqs in up_ins.items():
        insert_at.setdefault(place, []).extend(eqs)
    return removed, insert_at


def _apply_splice(jaxpr: jcore.Jaxpr, removed: set[int], insert_at: Mapping[int, Sequence[jcore.JaxprEqn]],
                  *, eq_repl: Mapping[int, jcore.JaxprEqn] | None = None,
                  var_sub: Mapping[jcore.Var, jcore.Var] | None = None,
                  invars: list[jcore.Var] | None = None,
                  outvars: list[jcore.Var | jcore.Literal] | None = None) -> jcore.Jaxpr:
    """Apply `removed`/`insert_at`/`eq_repl`/`var_sub` to `jaxpr` and prune dead equations."""
    rebuilt: list[jcore.JaxprEqn] = []
    repl = eq_repl or {}
    for place, eq in enumerate(jaxpr.eqns):
        if place not in removed:
            cur = repl.get(place, eq)
            if var_sub:
                cur = cur.replace(
                    invars=[var_sub.get(v, v) if isinstance(v, jcore.Var) else v for v in cur.invars])
            rebuilt.append(cur)
        if place in insert_at:
            for added in insert_at[place]:
                if var_sub:
                    added = added.replace(
                        invars=[var_sub.get(v, v) if isinstance(v, jcore.Var) else v for v in added.invars])
                rebuilt.append(added)
    final_out = list(jaxpr.outvars if outvars is None else outvars)
    if var_sub:
        final_out = [var_sub.get(v, v) if isinstance(v, jcore.Var) else v for v in final_out]
    replaced = (jaxpr.replace(outvars=final_out) if invars is None
                else jaxpr.replace(invars=invars, outvars=final_out))
    return with_equations(replaced, live_equations(rebuilt, final_out))


def _flat_mapped(prod: _Producer, plan: NarrowedRead) -> shards.Shards | None:
    """Per-shard map plan for a flat narrowed forward whose rows are split on an Auto/Explicit mesh."""
    from dew.algebra.fusion import LaidRows, Region

    spec = shards.row_split(prod.up_fwd.product_eq)
    if spec is None:
        return None
    inputs = (prod.up_fwd.gates, prod.up_fwd.w_up, prod.normed)
    outputs = (prod.up_fwd.up, plan.final)
    laid = LaidRows(prod.rows, frozenset((prod.up_fwd.gates, prod.normed)), flattened=False)
    region = Region(prod.places, inputs, outputs, prod.places[-1] + 1, prod.up_fwd.places[0], FORWARD,
                    laid=laid)
    fake_jaxpr = jcore.Jaxpr([], list(inputs), list(outputs), [prod.up_fwd.product_eq])
    return shards._of(fake_jaxpr, region._replace(product=0))


def _rewrite_flat(jaxpr: jcore.Jaxpr) -> jcore.Jaxpr:
    """Rewrite flat full and rematerialized `(producer, backward)` gated-read pairs in `jaxpr`."""
    index = Index(jaxpr)
    removed: set[int] = set()
    insert_at: dict[int, list[jcore.JaxprEqn]] = {}
    var_sub: dict[jcore.Var, jcore.Var] = {}
    for prod in _match_producers(index, allow_dce_read=True):
        if any(p in removed for p in prod.places):
            continue
        plan = prod.forward_read
        residuals = {prod.up_fwd.up} | ({prod.slope} if prod.slope is not None else set())
        bwd = _match_backward(
            index, ways=prod.ways, width=prod.width, rows=prod.rows, gate_s=prod.gate_s,
            normed_s=prod.normed_s, residuals=residuals, w_shape=shape_of(prod.up_fwd.w_up),
            w_dtype=prod.up_dtype, out_dtype=None if plan is None else prod.out_dtype,
            widened_sum=prod.widened_sum, w_up=prod.up_fwd.w_up, gates_2d=prod.up_fwd.gates_2d)
        if bwd is None or any(p in removed for p in (*bwd.places, *bwd.up_bwd.places)):
            continue
        if not _private_confined(index, prod, set(prod.places) | set(bwd.places), set()):
            continue
        mapped = None if plan is None else _flat_mapped(prod, plan)
        if (stage := _admitted(index, prod, mapped=mapped)) is None:
            continue
        first_up_bwd = min(bwd.up_bwd.places)
        other_plan = _find_independent_other(index, bwd.d_normed, {bwd.d_up}, before_place=first_up_bwd,
                                             removed=removed)
        w_inter: jcore.Var | None = None
        if plan is not None:
            fwd_call = _narrowed_interleaved_call(prod, plan)
            if mapped is not None:
                fwd_call = shards.mapped(mapped, fwd_call)
            up_inter = jcore.Var(prod.up_fwd.up.aval)
            fwd_eqns = _trace_eqns(fwd_call, (prod.up_fwd.gates, prod.up_fwd.w_up, prod.normed),
                                   (up_inter, plan.final))
            removed.update(prod.places)
            insert_at.setdefault(prod.places[-1], []).extend(fwd_eqns)
            generation.published(stage)
        else:
            prod_p = prod.up_fwd.places[0]
            prod_eq = jaxpr.eqns[prod_p]
            if prod.up_fwd.w_up not in prod_eq.invars:
                continue
            w_inter = jcore.Var(prod.up_fwd.w_up.aval)
            w_eqns = _trace_eqns(_interleave_w(prod.ways, prod.width), (prod.up_fwd.w_up,), (w_inter,),
                                 wrap_nested=False)
            new_prod_in = [w_inter if v is prod.up_fwd.w_up else v for v in prod_eq.invars]
            up_inter = prod.up_fwd.up
            removed.update((prod_p, prod.logistic_place, prod.gate_reshape))
            insert_at.setdefault(prod_p, []).extend([*w_eqns, prod_eq.replace(invars=new_prod_in)])
        rev_place = bwd.places[0]
        other_var = None
        if other_plan is not None:
            other_var = other_plan.other
            other_prod = index.producer.get(other_var)
            if other_prod is not None:
                rev_place = max(rev_place, other_prod)
            removed.add(other_plan.add_place)
            var_sub[other_plan.add_out] = other_plan.alias
        bwd_rem, bwd_ins = _plan_backward_splice(
            jaxpr.eqns, ways=prod.ways, width=prod.width, rows_rank=len(prod.rows), up_inter=up_inter,
            normed=prod.normed, bwd=bwd, other=other_var, rev_place=rev_place, w_inter=w_inter)
        removed.update(bwd_rem)
        for place, eqs in bwd_ins.items():
            insert_at.setdefault(place, []).extend(eqs)
    if not removed:
        return jaxpr
    return _apply_splice(jaxpr, removed, insert_at, var_sub=var_sub)


def _rewrite_shard_maps(jaxpr: jcore.Jaxpr) -> jcore.Jaxpr:
    """Rewrite paired `(smap_fwd, smap_bwd)` `shard_map` equations produced by `joined.mapped_with`."""
    index = Index(jaxpr)
    eq_repl: dict[int, jcore.JaxprEqn] = {}
    var_sub: dict[jcore.Var, jcore.Var] = {}
    removed: set[int] = set()
    for fwd_p, fwd_eq in enumerate(jaxpr.eqns):
        if fwd_eq.primitive is not shard_map.shard_map_p or fwd_p in removed:
            continue
        rewritten_pair = _try_rewrite_shard_pair(index, fwd_eq, removed)
        if rewritten_pair is None:
            continue
        bwd_p, new_fwd, new_bwd, extra_rem, extra_sub = rewritten_pair
        eq_repl[fwd_p] = new_fwd
        eq_repl[bwd_p] = new_bwd
        removed.update(extra_rem)
        var_sub.update(extra_sub)
    if not eq_repl:
        return jaxpr
    return _apply_splice(jaxpr, removed, {}, eq_repl=eq_repl, var_sub=var_sub)


def _try_rewrite_shard_pair(index: Index, fwd_eq: jcore.JaxprEqn, removed: set[int]):
    """Match and rewrite one `(smap_fwd, smap_bwd)` pair, returning
    `(bwd_p, new_fwd_eq, new_bwd_eq, extra_removed, var_sub)` or None."""
    jaxpr = index.jaxpr
    fwd_body = fwd_eq.params["jaxpr"]
    fwd_index = Index(fwd_body)
    prods = _match_producers(fwd_index, allow_dce_read=False)
    if len(prods) != 1:
        return None
    prod = prods[0]
    plan = prod.forward_read
    if plan is None or plan.final not in fwd_body.outvars or prod.gate_s not in fwd_body.outvars:
        return None
    res_inner = prod.slope if prod.slope is not None and prod.slope in fwd_body.outvars else (
        prod.up_fwd.up if prod.up_fwd.up in fwd_body.outvars else None)
    if res_inner is None or prod.normed_s not in fwd_body.outvars:
        return None
    if not _private_confined(fwd_index, prod, set(prod.places), {res_inner, prod.gate_s}):
        return None
    gate_out_i = fwd_body.outvars.index(prod.gate_s)
    gate_outer = fwd_eq.outvars[gate_out_i]
    bwd_p = statistics._only_reader(index, gate_outer)
    if bwd_p is None or bwd_p in removed or jaxpr.eqns[bwd_p].primitive is not shard_map.shard_map_p:
        return None
    bwd_eq = jaxpr.eqns[bwd_p]
    if bwd_eq.params["mesh"] != fwd_eq.params["mesh"]:
        return None
    res_out_i = fwd_body.outvars.index(res_inner)
    norm_out_i = fwd_body.outvars.index(prod.normed_s)
    res_outer, norm_outer = fwd_eq.outvars[res_out_i], fwd_eq.outvars[norm_out_i]
    if (statistics._only_reader(index, res_outer) != bwd_p
            or statistics._only_reader(index, norm_outer) != bwd_p):
        return None
    bwd_body = bwd_eq.params["jaxpr"]
    if any(v not in bwd_eq.invars for v in (gate_outer, res_outer, norm_outer)):
        return None
    gate_in_i = bwd_eq.invars.index(gate_outer)
    res_in_i = bwd_eq.invars.index(res_outer)
    norm_in_i = bwd_eq.invars.index(norm_outer)
    gates_2d_bwd = None
    if prod.up_fwd.gates_2d is not None and prod.up_fwd.gates_2d in fwd_body.outvars:
        g2_outer = fwd_eq.outvars[fwd_body.outvars.index(prod.up_fwd.gates_2d)]
        if g2_outer in bwd_eq.invars:
            gates_2d_bwd = bwd_body.invars[bwd_eq.invars.index(g2_outer)]
    bwd = _match_backward(
        Index(bwd_body), ways=prod.ways, width=prod.width, rows=prod.rows,
        gate_s=bwd_body.invars[gate_in_i], normed_s=bwd_body.invars[norm_in_i],
        residuals={bwd_body.invars[res_in_i]}, w_shape=shape_of(prod.up_fwd.w_up), w_dtype=prod.up_dtype,
        out_dtype=prod.out_dtype, widened_sum=prod.widened_sum, gates_2d=gates_2d_bwd)
    if bwd is None or bwd.d_normed not in bwd_body.outvars:
        return None
    mesh = fwd_eq.params["mesh"]
    manual_mesh = mesh.update(axis_types=(jax.sharding.AxisType.Manual,) * len(mesh.axis_names))
    if (stage := _admitted(fwd_index, prod, manual_mesh=manual_mesh)) is None:
        return None
    dn_out_i = bwd_body.outvars.index(bwd.d_normed)
    dn_outer = bwd_eq.outvars[dn_out_i]
    other_plan = _find_independent_other(index, dn_outer, set(bwd_eq.outvars), before_place=bwd_p,
                                         removed=removed)
    # Rebuild `smap_fwd` emitting `up_inter` in `res_out_i`'s slot and dropping `gate_out_i`.
    up_inter_inner = jcore.Var(prod.up_fwd.up.aval)
    fwd_call = _narrowed_interleaved_call(prod, plan)
    fwd_eqns = _trace_eqns(fwd_call, (prod.up_fwd.gates, prod.up_fwd.w_up, prod.normed),
                           (up_inter_inner, plan.final), manual_mesh=manual_mesh)
    new_fwd_out = [up_inter_inner if pos == res_out_i else v
                   for pos, v in enumerate(fwd_body.outvars) if pos != gate_out_i]
    new_fwd_body = _apply_splice(fwd_body, set(prod.places), {prod.places[-1]: fwd_eqns},
                                 outvars=new_fwd_out)
    up_inter_outer = jcore.Var(res_outer.aval.update(dtype=prod.up_dtype))
    new_fwd_eq = fwd_eq.replace(
        outvars=[up_inter_outer if pos == res_out_i else v
                 for pos, v in enumerate(fwd_eq.outvars) if pos != gate_out_i],
        params={**fwd_eq.params, "jaxpr": new_fwd_body,
                "out_specs": tuple(s for pos, s in enumerate(fwd_eq.params["out_specs"])
                                   if pos != gate_out_i)})
    # Rebuild `smap_bwd` via the shared backward splice builder.
    up_inter_bwd = jcore.Var(prod.up_fwd.up.aval)
    invars_outer = [up_inter_outer if pos == res_in_i else v
                    for pos, v in enumerate(bwd_eq.invars) if pos != gate_in_i]
    in_specs = [s for pos, s in enumerate(bwd_eq.params["in_specs"]) if pos != gate_in_i]
    invars_inner = [up_inter_bwd if pos == res_in_i else v
                    for pos, v in enumerate(bwd_body.invars) if pos != gate_in_i]
    other_inner: jcore.Var | None = None
    extra_rem: set[int] = set()
    var_sub: dict[jcore.Var, jcore.Var] = {}
    if other_plan is not None:
        other_inner = jcore.Var(bwd.d_normed.aval)
        invars_outer.append(other_plan.other)
        in_specs.append(bwd_eq.params["out_specs"][dn_out_i])
        invars_inner.append(other_inner)
        extra_rem.add(other_plan.add_place)
        var_sub[other_plan.add_out] = other_plan.alias
    bwd_rem, bwd_ins = _plan_backward_splice(
        bwd_body.eqns, ways=prod.ways, width=prod.width, rows_rank=len(prod.rows), up_inter=up_inter_bwd,
        normed=bwd_body.invars[norm_in_i], bwd=bwd, other=other_inner, rev_place=bwd.places[0],
        inside_map=True, manual_mesh=manual_mesh)
    new_bwd_body = _apply_splice(bwd_body, bwd_rem, bwd_ins, invars=invars_inner)
    new_bwd_eq = bwd_eq.replace(
        invars=invars_outer, params={**bwd_eq.params, "jaxpr": new_bwd_body, "in_specs": tuple(in_specs)})
    generation.published(stage)
    return bwd_p, new_fwd_eq, new_bwd_eq, extra_rem, var_sub
