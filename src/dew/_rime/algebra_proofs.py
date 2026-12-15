"""Thin JAX-Var adapter over Rime's native Rust proof analyzer (`rime-algebra::proofs`).

Replaces `dew.algebra._proofs` (805 LOC) by delegating all interval, sign, floor, overflow,
L2-norm denominator (`NormTrack`), and softmax shift/sum (`SoftmaxTrack`) math to `_rime`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import _rime
import jax
import jax.numpy as jnp
import numpy as np
from jax._src import core as jax_core
from jax.core import ShapedArray
from jax.extend import core as jcore
from jax.typing import DTypeLike

type Magnitude = int

NOTHING: int = _rime.ALGEBRA_NOTHING
UNIT: int = _rime.ALGEBRA_UNIT
Apart = _rime.Apart
NOWHERE = _rime.ALGEBRA_NOWHERE
WHOLE = _rime.ALGEBRA_WHOLE

APART_BOUNDED = frozenset({"div", "sqrt", "rsqrt", "log", "log2", "pow"})


class Proven(NamedTuple):
    """An input's proven magnitude bound and `Apart` facts for window boundaries."""

    bound: float | None
    apart: Apart


def _dtype_name(dtype: object) -> str:
    if isinstance(dtype, str):
        return dtype
    if isinstance(dtype, np.dtype):
        return dtype.name
    if getattr(dtype, "name", None) and not isinstance(dtype, type):
        return str(dtype.name)
    return np.dtype(dtype).name


def typed_key(value: object) -> bool:
    """Whether `value` holds typed PRNG keys (`jax.random.key`), whose bits NumPy cannot read."""
    dtype = getattr(value, "dtype", None)
    return (
        dtype is not None
        and not isinstance(dtype, (str, np.dtype))
        and jnp.issubdtype(dtype, jax.dtypes.prng_key)
    )


def _shape_of(atom: object) -> tuple[int, ...]:
    aval = getattr(atom, "aval", None)
    return tuple(int(dim) for dim in aval.shape) if isinstance(aval, ShapedArray) else ()


def _reduced(equation: jcore.JaxprEqn) -> int:
    shape = _shape_of(equation.invars[0])
    return math.prod(shape[axis] for axis in equation.params["axes"])


def _host_array(value: object) -> np.ndarray | None:
    if typed_key(value) or isinstance(value, (jax_core.Tracer, jax.Array)):
        return None
    return np.asarray(value)


def _log2(value: float) -> int:
    return int(_rime.algebra_log2_ceil(float(value)))


def _floor_log2(value: float) -> int:
    return int(_rime.algebra_floor_log2(float(value)))


def _magnitude(value: object) -> Magnitude | None:
    array = _host_array(value)
    if array is None:
        return None
    if not (jnp.issubdtype(array.dtype, jnp.number) or array.dtype == bool):
        return None
    largest = float(np.max(np.abs(array.astype(np.complex128)))) if array.size else 0.0
    return _log2(largest) if math.isfinite(largest) else None


def _declared(declared: float | tuple[float, float] | Proven | None) -> Magnitude | None:
    if isinstance(declared, Proven):
        declared = declared.bound
    if declared is None:
        return None
    largest = max(abs(declared[0]), abs(declared[1])) if isinstance(declared, tuple) else declared
    return _log2(largest) if math.isfinite(largest) else None


def _held_apart(apart: Apart, dtype: object) -> Apart:
    return _rime.algebra_held_apart(apart, _dtype_name(dtype))


def _constant_apart(value: object) -> Apart:
    array = _host_array(value)
    if array is None:
        return NOWHERE
    is_float = jnp.issubdtype(array.dtype, jnp.floating)
    is_int = jnp.issubdtype(array.dtype, jnp.integer)
    if not (is_float or is_int) or not array.size:
        return NOWHERE
    if not is_float:
        sign = 1 if bool((array >= 0).all()) else -1 if bool((array <= 0).all()) else 0
        return WHOLE._replace(sign=sign)
    values = array.astype(np.float64)
    if bool(np.isnan(values).any()):
        return NOWHERE
    if values.size == 1:
        scalar = float(values.reshape(()))
        return _rime.algebra_constant_float_apart(
            [scalar], bool(array.ndim == 0 and array.dtype == np.float32)
        )
    low = float(np.min(values))
    high = float(np.max(values))
    least_abs = float(np.min(np.abs(values)))
    signed_least = -least_abs if high <= 0.0 else least_abs
    return _rime.algebra_constant_float_apart([low, high, signed_least], False)


def _declared_apart(declared: float | tuple[float, float] | Proven | None) -> Apart:
    if declared is None:
        return WHOLE
    if isinstance(declared, Proven):
        return declared.apart
    if not isinstance(declared, tuple):
        return Apart(number=True, finite=math.isfinite(declared))
    low, high = declared
    return _rime.algebra_declared_interval_apart(float(low), float(high))


def _within(bound: Magnitude | None, dtype: object) -> bool:
    return bool(_rime.algebra_within(bound, _dtype_name(dtype)))


def _apart_of(atom: object, apart: Mapping[jcore.Var, Apart]) -> Apart:
    if isinstance(atom, jcore.Literal):
        if isinstance(atom.val, (jax_core.Tracer, jax.Array)) and not typed_key(atom.val):
            return _held_apart(WHOLE, atom.aval.dtype) if isinstance(atom.aval, ShapedArray) else NOWHERE
        dtype = atom.val.dtype if typed_key(atom.val) else np.asarray(atom.val).dtype
        return _held_apart(_constant_apart(atom.val), dtype)
    return apart.get(atom, NOWHERE)


def _side_matches(held: Apart, bound: Magnitude | None, side: int) -> bool:
    return bool(_rime.algebra_side_matches(held, bound, int(side)))


def _shared_sign(operands: Sequence[Apart], bounds: Sequence[Magnitude | None]) -> int:
    return int(_rime.algebra_shared_sign(list(operands), list(bounds)))


def _keeps_sign(source: object, out: object) -> bool:
    if not (isinstance(source.aval, ShapedArray) and isinstance(out.aval, ShapedArray)):
        return False
    return bool(_rime.algebra_keeps_sign(_dtype_name(source.aval.dtype), _dtype_name(out.aval.dtype)))


def _integer_range(dtype: object) -> Magnitude:
    integers = jnp.iinfo(dtype)
    return int(integers.bits - (integers.min < 0))


def _extremes(name: str, operands: list[Apart], bounds: list[Magnitude | None]) -> Apart:
    return _rime.algebra_extremes(name, operands, bounds)


def _transcendental_apart(name: str, first: Apart, bound: Magnitude | None) -> Apart:
    return _rime.algebra_transcendental_apart(name, first, bound)


def _power_apart(
    equation: jcore.JaxprEqn, operand: Apart, bound: Magnitude | None, dtype: DTypeLike
) -> Apart:
    power = 2 if equation.primitive is jax.lax.square_p else int(equation.params["y"])
    return _rime.algebra_power_apart(power, operand, bound, _dtype_name(dtype))


def _apart_bound(
    equation: jcore.JaxprEqn,
    name: str,
    operands: list[Magnitude | None],
    apart: list[Apart],
    dtype: DTypeLike,
) -> Magnitude | None:
    if not jnp.issubdtype(dtype, jnp.floating):
        return None
    int_power = int(equation.params["y"]) if "y" in equation.params else None
    return _rime.algebra_apart_bound(name, operands, apart, _dtype_name(dtype), int_power)


def _lossless_float_cast(source: object, out: object) -> bool:
    return (
        isinstance(source.aval, ShapedArray)
        and isinstance(out.aval, ShapedArray)
        and bool(_rime.algebra_lossless_float_cast(_dtype_name(source.aval.dtype), _dtype_name(out.aval.dtype)))
    )


class _VarTable:
    """Maps `jcore.Var` objects to dense integer IDs for Rust `NormTrack`/`SoftmaxTrack`."""

    __slots__ = ("_ids",)

    def __init__(self) -> None:
        self._ids: dict[jcore.Var, int] = {}

    def vid(self, var: jcore.Var) -> int:
        found = self._ids.get(var)
        if found is None:
            found = len(self._ids)
            self._ids[var] = found
        return found


class _NormTrack:
    """Thin JAX-Var adapter over Rust `_rime.NormTrack`."""

    __slots__ = ("_inner", "_vars")

    def __init__(self, inner: _rime.NormTrack | None = None, vars_table: _VarTable | None = None) -> None:
        self._inner = _rime.NormTrack() if inner is None else inner
        self._vars = _VarTable() if vars_table is None else vars_table

    def step(
        self, equation: jcore.JaxprEqn, apart_of: Callable[..., Apart]
    ) -> tuple[Magnitude | None, Apart] | None:
        if len(equation.outvars) != 1 or not isinstance(out_aval := equation.outvars[0].aval, ShapedArray):
            return None
        prim, out, invars = equation.primitive, equation.outvars[0], equation.invars
        vid = self._vars.vid
        if prim is jax.lax.convert_element_type_p and isinstance(invars[0], jcore.Var):
            if _lossless_float_cast(invars[0], out):
                self._inner.record_lossless_cast(vid(invars[0]), vid(out))
            return None
        if (
            prim is jax.lax.square_p
            or (prim is jax.lax.integer_pow_p and equation.params.get("y") == 2)
            or (prim is jax.lax.mul_p and len(invars) == 2 and invars[0] is invars[1])
        ):
            if isinstance(invars[0], jcore.Var) and jnp.issubdtype(out_aval.dtype, jnp.floating):
                self._inner.record_square(vid(invars[0]), vid(out), int(jnp.finfo(out_aval.dtype).minexp))
            return None
        if prim is jax.lax.reduce_sum_p and isinstance(invars[0], jcore.Var):
            if jnp.issubdtype(out_aval.dtype, jnp.floating):
                self._inner.record_reduce_sum(
                    vid(invars[0]),
                    vid(out),
                    len(_shape_of(invars[0])),
                    [int(ax) for ax in equation.params["axes"]],
                    int(jnp.finfo(out_aval.dtype).minexp),
                )
            return None
        if prim in (jax.lax.broadcast_in_dim_p, jax.lax.reshape_p) and isinstance(invars[0], jcore.Var):
            in_shape = list(_shape_of(invars[0]))
            out_shape = list(_shape_of(out))
            if prim is jax.lax.broadcast_in_dim_p:
                bdims = [int(ax) for ax in equation.params["broadcast_dimensions"]]
                self._inner.propagate_layout(vid(invars[0]), vid(out), in_shape, out_shape, bdims)
            else:
                dims = equation.params.get("dimensions")
                if dims is None or tuple(dims) == tuple(range(len(in_shape))):
                    self._inner.propagate_layout(vid(invars[0]), vid(out), in_shape, out_shape, None)
            return None
        if prim in (jax.lax.add_p, jax.lax.max_p) and len(invars) == 2:
            is_max = prim is jax.lax.max_p
            for idx in (0, 1):
                cand, other = invars[idx], invars[1 - idx]
                if isinstance(cand, jcore.Var):
                    self._inner.record_add_or_max(is_max, vid(cand), apart_of(other), vid(out))
            return None
        if prim in (jax.lax.rsqrt_p, jax.lax.sqrt_p) and isinstance(invars[0], jcore.Var):
            self._inner.record_root(prim is jax.lax.rsqrt_p, vid(invars[0]), vid(out))
            return None
        if prim in (jax.lax.mul_p, jax.lax.div_p) and len(invars) == 2:
            out_shape = [int(dim) for dim in out_aval.shape]
            out_dt = _dtype_name(out_aval.dtype)
            is_mul = prim is jax.lax.mul_p
            pairs = ((invars[0], invars[1]), (invars[1], invars[0])) if is_mul else ((invars[0], invars[1]),)
            for scaled, divisor in pairs:
                if isinstance(scaled, jcore.Var) and isinstance(divisor, jcore.Var):
                    hit = self._inner.check_unit_scale(
                        is_mul,
                        vid(scaled),
                        list(_shape_of(scaled)),
                        vid(divisor),
                        out_shape,
                        out_dt,
                    )
                    if hit is not None:
                        return hit
        return None

    def child(self, outer_invars: Sequence, inner_invars: Sequence[jcore.Var]) -> _NormTrack:
        child_vars = _VarTable()
        pairs: list[tuple[int, int]] = []
        for outer, inner in zip(outer_invars, inner_invars, strict=True):
            if isinstance(outer, jcore.Var):
                pairs.append((self._vars.vid(outer), child_vars.vid(inner)))
        return _NormTrack(self._inner.child(pairs), child_vars)


def _is_neg_inf(atom: object) -> bool:
    if not isinstance(atom, jcore.Literal):
        return False
    values = _host_array(atom.val)
    return (
        values is not None
        and values.size > 0
        and jnp.issubdtype(values.dtype, jnp.floating)
        and bool(np.all(values == -np.inf))
    )


class _SoftmaxTrack:
    """Thin JAX-Var adapter over Rust `_rime.SoftmaxTrack`."""

    __slots__ = ("_inner", "_vars")

    def __init__(self, inner: _rime.SoftmaxTrack | None = None, vars_table: _VarTable | None = None) -> None:
        self._inner = _rime.SoftmaxTrack() if inner is None else inner
        self._vars = _VarTable() if vars_table is None else vars_table

    def _is_neg_inf_atom(self, atom: object) -> bool:
        return _is_neg_inf(atom) or (isinstance(atom, jcore.Var) and self._inner.is_neg_inf(self._vars.vid(atom)))

    def passthrough(self, src: jcore.Var, out: jcore.Var) -> None:
        self._inner.passthrough(self._vars.vid(src), self._vars.vid(out))

    def step(
        self,
        equation: jcore.JaxprEqn,
        bound: Magnitude | None,
        proved: Apart,
        apart_of: Callable[..., Apart],
    ) -> tuple[Magnitude | None, Apart]:
        if len(equation.outvars) != 1 or not isinstance(out_aval := equation.outvars[0].aval, ShapedArray):
            return bound, proved
        prim, out, invars = equation.primitive, equation.outvars[0], equation.invars
        vid = self._vars.vid
        if (
            prim in (jax.lax.convert_element_type_p, jax.lax.broadcast_in_dim_p, jax.lax.reshape_p)
            and self._is_neg_inf_atom(invars[0])
            and jnp.issubdtype(out_aval.dtype, jnp.floating)
        ):
            self._inner.mark_neg_inf(vid(out))
        if prim is jax.lax.convert_element_type_p and isinstance(invars[0], jcore.Var):
            if _lossless_float_cast(invars[0], out):
                self._inner.passthrough(vid(invars[0]), vid(out))
            return bound, proved
        if prim is jax.lax.reduce_max_p and isinstance(invars[0], jcore.Var):
            if (
                jnp.issubdtype(out_aval.dtype, jnp.floating)
                and apart_of(invars[0]).finite
                and _reduced(equation) >= 1
            ):
                self._inner.record_reduce_max(
                    vid(invars[0]),
                    vid(out),
                    len(_shape_of(invars[0])),
                    [int(ax) for ax in equation.params["axes"]],
                )
            return bound, proved
        if prim is jax.lax.max_p and len(invars) == 2:
            for idx in (0, 1):
                cand, other = invars[idx], invars[1 - idx]
                if (
                    isinstance(cand, jcore.Var)
                    and self._is_neg_inf_atom(other)
                    and _shape_of(cand) == tuple(int(dim) for dim in out_aval.shape)
                ):
                    self._inner.record_max_with_neg_inf(vid(cand), vid(out))
            return bound, proved
        if prim in (jax.lax.broadcast_in_dim_p, jax.lax.reshape_p) and isinstance(invars[0], jcore.Var):
            in_shape = list(_shape_of(invars[0]))
            out_shape = list(_shape_of(out))
            if prim is jax.lax.broadcast_in_dim_p:
                bdims = [int(ax) for ax in equation.params["broadcast_dimensions"]]
                self._inner.propagate_layout(vid(invars[0]), vid(out), in_shape, out_shape, bdims)
            else:
                dims = equation.params.get("dimensions")
                if dims is None or tuple(dims) == tuple(range(len(in_shape))):
                    self._inner.propagate_layout(vid(invars[0]), vid(out), in_shape, out_shape, None)
            return bound, proved
        if prim is jax.lax.sub_p and len(invars) == 2:
            left, right = invars
            if (
                isinstance(left, jcore.Var)
                and isinstance(right, jcore.Var)
                and jnp.issubdtype(out_aval.dtype, jnp.floating)
                and apart_of(left).finite
            ):
                return self._inner.step_sub(
                    vid(left),
                    list(_shape_of(left)),
                    vid(right),
                    vid(out),
                    [int(dim) for dim in out_aval.shape],
                    _dtype_name(out_aval.dtype),
                    bound,
                    proved,
                )
            return bound, proved
        if prim in (jax.lax.exp_p, jax.lax.exp2_p) and isinstance(invars[0], jcore.Var):
            if jnp.issubdtype(out_aval.dtype, jnp.floating):
                self._inner.record_exp(vid(invars[0]), vid(out))
            return bound, proved
        if (
            prim is jax.lax.reduce_sum_p
            and isinstance(invars[0], jcore.Var)
            and jnp.issubdtype(out_aval.dtype, jnp.floating)
            and _reduced(equation) >= 1
        ):
            return self._inner.step_reduce_sum(
                vid(invars[0]),
                [int(ax) for ax in equation.params["axes"]],
                _dtype_name(out_aval.dtype),
                bound,
                proved,
            )
        return bound, proved

    def child(self, outer_invars: Sequence, inner_invars: Sequence[jcore.Var]) -> _SoftmaxTrack:
        child_vars = _VarTable()
        pairs: list[tuple[int, int]] = []
        for outer, inner in zip(outer_invars, inner_invars, strict=True):
            if isinstance(outer, jcore.Var):
                pairs.append((self._vars.vid(outer), child_vars.vid(inner)))
        return _SoftmaxTrack(self._inner.child(pairs), child_vars)


def _same_atom(first: object, second: object) -> bool:
    if first is second:
        return True
    if isinstance(first, jcore.Literal) and isinstance(second, jcore.Literal):
        left_arr, right_arr = _host_array(first.val), _host_array(second.val)
        return (
            left_arr is not None
            and right_arr is not None
            and left_arr.dtype == right_arr.dtype
            and bool(np.array_equal(left_arr, right_arr))
        )
    return False


def _nan_guard_apart(
    equation: jcore.JaxprEqn,
    made_eq: Mapping[jcore.Var, jcore.JaxprEqn],
    magnitude_of: Callable[..., Magnitude | None],
    apart_of: Callable[..., Apart],
) -> Apart | None:
    if equation.primitive is not jax.lax.select_n_p or len(equation.invars) != 3:
        return None
    pred, false_val, true_val = equation.invars
    pred_eq = made_eq.get(pred) if isinstance(pred, jcore.Var) else None
    if pred_eq is None or pred_eq.primitive is not jax.lax.ne_p or pred_eq.invars[0] is not pred_eq.invars[1]:
        return None
    diff = pred_eq.invars[0]
    diff_eq = made_eq.get(diff) if isinstance(diff, jcore.Var) else None
    if diff_eq is None or diff_eq.primitive is not jax.lax.sub_p:
        return None
    left, right = diff_eq.invars
    if not (
        (apart_of(left).finite and magnitude_of(left) is not None)
        or (apart_of(right).finite and magnitude_of(right) is not None)
    ):
        return None
    if _same_atom(true_val, left) or _same_atom(true_val, right):
        return apart_of(false_val)
    true_eq = made_eq.get(true_val) if isinstance(true_val, jcore.Var) else None
    if true_eq is not None and true_eq.primitive is jax.lax.add_p and len(true_eq.invars) == 2:
        lhs, rhs = true_eq.invars
        if (_same_atom(lhs, left) and _same_atom(rhs, right)) or (
            _same_atom(lhs, right) and _same_atom(rhs, left)
        ):
            return apart_of(false_val)
    return None


def _deep_refine(
    equation: jcore.JaxprEqn,
    bound: Magnitude | None,
    proved: Apart,
    made_eq: Mapping[jcore.Var, jcore.JaxprEqn],
    magnitude_of: Callable[..., Magnitude | None],
    apart_of: Callable[..., Apart],
    norm_track: _NormTrack,
) -> tuple[Magnitude | None, Apart]:
    out = equation.outvars[0]
    if (unit := norm_track.step(equation, apart_of)) is not None:
        bound, proved = unit
    if (
        equation.primitive is jax.lax.convert_element_type_p
        and proved.finite
        and apart_of(equation.invars[0]).unit_norm
        and isinstance(out.aval, ShapedArray)
        and jnp.issubdtype(out.aval.dtype, jnp.floating)
        and jnp.dtype(out.aval.dtype).itemsize >= 2
    ):
        proved = proved._replace(unit_norm=True)
    if equation.primitive is jax.lax.select_n_p:
        guarded = _nan_guard_apart(equation, made_eq, magnitude_of, apart_of)
        if guarded is not None:
            proved = _held_apart(guarded, out.aval.dtype) if isinstance(out.aval, ShapedArray) else guarded
    if (
        equation.primitive in (jax.lax.log_p, jax.lax.log2_p)
        and isinstance(equation.invars[0], jcore.Var)
        and (src_eq := made_eq.get(equation.invars[0])) is not None
        and src_eq.primitive is jax.lax.logistic_p
    ):
        proved = proved._replace(sign=-1)
    return bound, proved


def _deep_nonlang(
    equation: jcore.JaxprEqn,
    held: dict[jcore.Var, Magnitude | None],
    apart: dict[jcore.Var, Apart],
    magnitude_of: Callable[..., Magnitude | None],
    apart_of: Callable[..., Apart],
    norm_track: _NormTrack,
    softmax_track: _SoftmaxTrack,
    depth: int,
    walk_fn: Callable,
    called_fn: Callable[[jcore.JaxprEqn], jcore.ClosedJaxpr | None],
) -> bool:
    prim = equation.primitive
    if prim in (jax.lax.slice_p, jax.lax.dynamic_slice_p) and len(equation.outvars) == 1:
        out = equation.outvars[0]
        held[out], apart[out] = magnitude_of(equation.invars[0]), apart_of(equation.invars[0])
        return True
    if (
        prim is jax.lax.concatenate_p
        and len(equation.outvars) == 1
        and isinstance(out_aval := equation.outvars[0].aval, ShapedArray)
    ):
        out = equation.outvars[0]
        keep_unit = out_aval.ndim > 0 and equation.params.get("dimension") != out_aval.ndim - 1
        held[out], apart[out] = _rime.algebra_concat_facts(
            [apart_of(atom) for atom in equation.invars],
            [magnitude_of(atom) for atom in equation.invars],
            _dtype_name(out_aval.dtype),
            keep_unit,
        )
        return True
    if (
        depth < 6
        and (body := called_fn(equation)) is not None
        and len(body.consts) == len(body.constvars)
    ):
        sub_init = {
            inner: (magnitude_of(outer), apart_of(outer))
            for outer, inner in zip(equation.invars, body.invars, strict=True)
        }
        sub_consts = dict(zip(body.constvars, body.consts, strict=True))
        sub_targets = [atom for atom in body.outvars if isinstance(atom, jcore.Var)]
        sub_held, sub_apart = walk_fn(
            body.jaxpr,
            consts=sub_consts,
            targets=sub_targets,
            deep=True,
            init=sub_init,
            track=norm_track.child(equation.invars, body.invars),
            softmax=softmax_track.child(equation.invars, body.invars),
            depth=depth + 1,
        )
        for out_var, body_out in zip(equation.outvars, body.outvars, strict=True):
            if isinstance(body_out, jcore.Literal):
                held[out_var], apart[out_var] = _magnitude(body_out.val), _apart_of(body_out, {})
            else:
                held[out_var] = sub_held.get(body_out)
                apart[out_var] = sub_apart.get(body_out, NOWHERE)
        return True
    return False
