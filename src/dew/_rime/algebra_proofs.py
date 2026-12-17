"""Thin JAX-Var adapter over Rime's native Rust proof analyzer (`rime-algebra::proofs`).

Delegates all interval, sign, floor, overflow, equation transfer, NaN-guard refinement,
proven-entry merging, L2-norm denominator (`NormTrack`), and softmax shift/sum (`SoftmaxTrack`)
reasoning to `_rime`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import core as jax_core
from jax.core import ShapedArray
from jax.extend import core as jcore
from jax.typing import DTypeLike

import _rime

type Magnitude = int
type ProofDType = str | np.dtype | DTypeLike | jax.dtypes.extended
type JaxAtom = jcore.Var | jcore.Literal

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


def dtype_name_and_bytes(dtype: ProofDType) -> tuple[str, int | None]:
    """Canonical Rust dtype name and physical byte width for any JAX/NumPy dtype.

    Preserves typed PRNG keys (`jax.dtypes.extended`) with their physical byte width and symbolic
    `float0` tangents with 0 bytes without calling `np.dtype` on extended dtypes or coercing to fp32.
    """
    if isinstance(dtype, str):
        return dtype, None
    if dtype == jax.dtypes.float0:
        return "float0", 0
    if isinstance(dtype, jax.dtypes.extended) or jnp.issubdtype(dtype, jax.dtypes.extended):
        physical = jax_core.physical_aval(ShapedArray((), dtype))
        byte_size = math.prod(physical.shape) * int(physical.dtype.itemsize)
        return f"prng_key:{dtype}", byte_size
    resolved = dtype if isinstance(dtype, np.dtype) else np.dtype(dtype)
    return resolved.name, int(resolved.itemsize)


def _dtype_name(dtype: ProofDType) -> str:
    return dtype_name_and_bytes(dtype)[0]


def is_opaque_dtype(dtype: ProofDType) -> bool:
    """Whether `dtype` is a JAX extended dtype (typed PRNG key) or symbolic `float0` tangent."""
    if isinstance(dtype, str):
        return dtype in ("float0", "void", "token") or dtype.startswith(("prng_key", "key<"))
    return (
        dtype == jax.dtypes.float0
        or isinstance(dtype, jax.dtypes.extended)
        or jnp.issubdtype(dtype, jax.dtypes.extended)
    )


def typed_key(value) -> bool:
    """Whether `value` holds typed PRNG keys (`jax.random.key`), whose bits NumPy cannot read."""
    if not isinstance(value, (jax.Array, jax_core.Tracer, np.ndarray)):
        return False
    return jnp.issubdtype(value.dtype, jax.dtypes.prng_key)


def _shape_of(atom: JaxAtom) -> tuple[int, ...]:
    return tuple(int(dim) for dim in atom.aval.shape) if isinstance(atom.aval, ShapedArray) else ()


def _reduced(equation: jcore.JaxprEqn) -> int:
    shape = _shape_of(equation.invars[0])
    return math.prod(shape[axis] for axis in equation.params["axes"])


def _host_array(value) -> np.ndarray | None:
    if typed_key(value) or isinstance(value, (jax_core.Tracer, jax.Array)):
        return None
    if not isinstance(value, (np.ndarray, np.generic, int, float, bool, complex)):
        return None
    if isinstance(value, np.ndarray) and value.dtype == jax.dtypes.float0:
        return None
    return np.asarray(value)


def _log2(value: float) -> int:
    return int(_rime.algebra_log2_ceil(float(value)))


def _floor_log2(value: float) -> int:
    return int(_rime.algebra_floor_log2(float(value)))


def _magnitude(value) -> Magnitude | None:
    array = _host_array(value)
    if array is None or is_opaque_dtype(array.dtype):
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


def _held_apart(apart: Apart, dtype: ProofDType) -> Apart:
    return _rime.algebra_held_apart(apart, _dtype_name(dtype))


def _constant_apart(value) -> Apart:
    array = _host_array(value)
    if array is None or is_opaque_dtype(array.dtype):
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
        scalar_f32 = bool(array.ndim == 0 and array.dtype == np.float32)
        return _rime.algebra_constant_float_apart([scalar], scalar_f32)
    low = float(np.min(values))
    high = float(np.max(values))
    least_abs = float(np.min(np.abs(values)))
    signed_least = -least_abs if high <= 0.0 else least_abs
    not_scalar_f32 = False
    return _rime.algebra_constant_float_apart([low, high, signed_least], not_scalar_f32)


def _declared_apart(declared: float | tuple[float, float] | Proven | None) -> Apart:
    if declared is None:
        return WHOLE
    if isinstance(declared, Proven):
        return declared.apart
    if not isinstance(declared, tuple):
        return Apart(number=True, finite=math.isfinite(declared))
    low, high = declared
    return _rime.algebra_declared_interval_apart(float(low), float(high))


def _within(bound: Magnitude | None, dtype: ProofDType) -> bool:
    return bool(_rime.algebra_within(bound, _dtype_name(dtype)))


def _apart_of(atom: JaxAtom, apart: Mapping[jcore.Var, Apart]) -> Apart:
    if isinstance(atom, jcore.Literal):
        if isinstance(atom.aval, ShapedArray) and is_opaque_dtype(atom.aval.dtype):
            return NOWHERE
        if isinstance(atom.val, (jax_core.Tracer, jax.Array)) and not typed_key(atom.val):
            return _held_apart(WHOLE, atom.aval.dtype) if isinstance(atom.aval, ShapedArray) else NOWHERE
        dtype: ProofDType = atom.val.dtype if typed_key(atom.val) else np.asarray(atom.val).dtype
        return _held_apart(_constant_apart(atom.val), dtype)
    return apart.get(atom, NOWHERE)


def _side_matches(held: Apart, bound: Magnitude | None, side: int) -> bool:
    return bool(_rime.algebra_side_matches(held, bound, int(side)))


def _shared_sign(operands: Sequence[Apart], bounds: Sequence[Magnitude | None]) -> int:
    return int(_rime.algebra_shared_sign(list(operands), list(bounds)))


def _keeps_sign(source: JaxAtom, out: jcore.Var) -> bool:
    if not (isinstance(source.aval, ShapedArray) and isinstance(out.aval, ShapedArray)):
        return False
    return bool(_rime.algebra_keeps_sign(_dtype_name(source.aval.dtype), _dtype_name(out.aval.dtype)))


def _extremes(name: str, operands: list[Apart], bounds: list[Magnitude | None]) -> Apart:
    return _rime.algebra_extremes(name, operands, bounds)


def _transcendental_apart(name: str, first: Apart, bound: Magnitude | None) -> Apart:
    return _rime.algebra_transcendental_apart(name, first, bound)


def _power_apart(
    equation: jcore.JaxprEqn, operand: Apart, bound: Magnitude | None, dtype: ProofDType
) -> Apart:
    power = 2 if equation.primitive is jax.lax.square_p else int(equation.params["y"])
    return _rime.algebra_power_apart(power, operand, bound, _dtype_name(dtype))


def _apart_bound(
    equation: jcore.JaxprEqn,
    name: str,
    operands: list[Magnitude | None],
    apart: list[Apart],
    dtype: ProofDType,
) -> Magnitude | None:
    if is_opaque_dtype(dtype) or not jnp.issubdtype(dtype, jnp.floating):
        return None
    int_power = int(equation.params["y"]) if "y" in equation.params else None
    return _rime.algebra_apart_bound(name, operands, apart, _dtype_name(dtype), int_power)


def _lossless_float_cast(source: JaxAtom, out: jcore.Var) -> bool:
    if not (isinstance(source.aval, ShapedArray) and isinstance(out.aval, ShapedArray)):
        return False
    src_name = _dtype_name(source.aval.dtype)
    out_name = _dtype_name(out.aval.dtype)
    return bool(_rime.algebra_lossless_float_cast(src_name, out_name))


def transfer_equation_proof(
    equation: jcore.JaxprEqn,
    name: str,
    out_dtype: ProofDType,
    operands: Sequence[Apart],
    bounds: Sequence[Magnitude | None],
    *,
    dot_slack: int | None = None,
) -> tuple[Magnitude | None, Apart]:
    """Transfers `(bound, apart)` across one JAX equation exclusively in Rust `rime-algebra`."""
    if is_opaque_dtype(out_dtype):
        return None, NOWHERE
    src_dtype: str | None = None
    if equation.invars and isinstance(first_aval := equation.invars[0].aval, ShapedArray):
        src_dtype = _dtype_name(first_aval.dtype)
    any_complex = any(
        isinstance(atom.aval, ShapedArray)
        and not is_opaque_dtype(atom.aval.dtype)
        and jnp.issubdtype(atom.aval.dtype, jnp.complexfloating)
        for atom in equation.invars
    )
    reduced_count: int | None = None
    if "axes" in equation.params and equation.invars:
        reduced_count = _reduced(equation)
    int_power = int(equation.params["y"]) if equation.primitive is jax.lax.integer_pow_p else None
    dot_contracted_len: int | None = None
    if equation.primitive is jax.lax.dot_general_p and equation.invars:
        (lhs_contracted, _), _ = equation.params["dimension_numbers"]
        lhs_shape = _shape_of(equation.invars[0])
        dot_contracted_len = math.prod(lhs_shape[axis] for axis in lhs_contracted)
    return _rime.algebra_transfer_equation_proof(
        name,
        _dtype_name(out_dtype),
        list(operands),
        list(bounds),
        src_dtype=src_dtype,
        any_complex_input=any_complex,
        reduced_count=reduced_count,
        int_power=int_power,
        dot_contracted_len=dot_contracted_len,
        dot_slack=dot_slack,
    )


def merge_proven(
    out_dtype: ProofDType,
    local_bound: Magnitude | None,
    local_apart: Apart,
    ext_bound: Magnitude | None,
    ext_raw_apart: Apart,
) -> tuple[Magnitude | None, Apart]:
    """Merges local and enclosing `(bound, apart)` facts natively in Rust."""
    return _rime.algebra_merge_proven(
        _dtype_name(out_dtype), local_bound, local_apart, ext_bound, ext_raw_apart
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


class _TrackAdapter[Inner: (_rime.NormTrack, _rime.SoftmaxTrack)]:
    """Shared JAX-Var ID mapping and child-jaxpr boundary projection for Rust proof trackers."""

    __slots__ = ("_inner", "_vars")

    def __init__(self, inner: Inner, vars_table: _VarTable | None = None) -> None:
        self._inner: Inner = inner
        self._vars: _VarTable = _VarTable() if vars_table is None else vars_table

    def _propagate_layout(self, equation: jcore.JaxprEqn, source: jcore.Var, out: jcore.Var) -> None:
        in_shape = list(_shape_of(source))
        out_shape = list(_shape_of(out))
        if equation.primitive is jax.lax.broadcast_in_dim_p:
            bdims = [int(ax) for ax in equation.params["broadcast_dimensions"]]
            self._inner.propagate_layout(
                self._vars.vid(source), self._vars.vid(out), in_shape, out_shape, bdims
            )
        else:
            dims = equation.params.get("dimensions")
            if dims is None or tuple(dims) == tuple(range(len(in_shape))):
                self._inner.propagate_layout(
                    self._vars.vid(source), self._vars.vid(out), in_shape, out_shape, None
                )

    def _child_state(
        self, outer_invars: Sequence[JaxAtom], inner_invars: Sequence[jcore.Var]
    ) -> tuple[Inner, _VarTable]:
        child_vars = _VarTable()
        pairs: list[tuple[int, int]] = []
        for outer, inner in zip(outer_invars, inner_invars, strict=True):
            if isinstance(outer, jcore.Var):
                pairs.append((self._vars.vid(outer), child_vars.vid(inner)))
        return self._inner.child(pairs), child_vars


class _NormTrack(_TrackAdapter[_rime.NormTrack]):
    """Thin JAX-Var adapter over Rust `_rime.NormTrack`."""

    __slots__ = ()

    def __init__(self, inner: _rime.NormTrack | None = None, vars_table: _VarTable | None = None) -> None:
        super().__init__(_rime.NormTrack() if inner is None else inner, vars_table)

    def step(
        self, equation: jcore.JaxprEqn, apart_of: Callable[..., Apart]
    ) -> tuple[Magnitude | None, Apart] | None:
        if len(equation.outvars) != 1 or not isinstance(out_aval := equation.outvars[0].aval, ShapedArray):
            return None
        if is_opaque_dtype(out_aval.dtype):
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
                self._inner.record_square(
                    vid(invars[0]),
                    vid(out),
                    int(jnp.finfo(out_aval.dtype).minexp),
                    bool(apart_of(invars[0]).finite),
                )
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
            self._propagate_layout(equation, invars[0], out)
            return None
        if prim in (jax.lax.add_p, jax.lax.max_p) and len(invars) == 2:
            is_max = prim is jax.lax.max_p
            for side in (0, 1):
                cand, other = invars[side], invars[1 - side]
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
                        bool(apart_of(scaled).finite),
                        vid(divisor),
                        out_shape,
                        out_dt,
                    )
                    if hit is not None:
                        return hit
        return None

    def child(self, outer_invars: Sequence[JaxAtom], inner_invars: Sequence[jcore.Var]) -> _NormTrack:
        child_inner, child_vars = self._child_state(outer_invars, inner_invars)
        return _NormTrack(child_inner, child_vars)


def _is_neg_inf(atom: JaxAtom) -> bool:
    if not isinstance(atom, jcore.Literal):
        return False
    values = _host_array(atom.val)
    return (
        values is not None
        and values.size > 0
        and jnp.issubdtype(values.dtype, jnp.floating)
        and bool(np.all(values == -np.inf))
    )


class _SoftmaxTrack(_TrackAdapter[_rime.SoftmaxTrack]):
    """Thin JAX-Var adapter over Rust `_rime.SoftmaxTrack`."""

    __slots__ = ()

    def __init__(self, inner: _rime.SoftmaxTrack | None = None, vars_table: _VarTable | None = None) -> None:
        super().__init__(_rime.SoftmaxTrack() if inner is None else inner, vars_table)

    def _is_neg_inf_atom(self, atom: JaxAtom) -> bool:
        if _is_neg_inf(atom):
            return True
        return isinstance(atom, jcore.Var) and bool(self._inner.is_neg_inf(self._vars.vid(atom)))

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
        if is_opaque_dtype(out_aval.dtype):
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
            for side in (0, 1):
                cand, other = invars[side], invars[1 - side]
                if (
                    isinstance(cand, jcore.Var)
                    and self._is_neg_inf_atom(other)
                    and _shape_of(cand) == tuple(int(dim) for dim in out_aval.shape)
                ):
                    self._inner.record_max_with_neg_inf(vid(cand), vid(out))
            return bound, proved
        if prim in (jax.lax.broadcast_in_dim_p, jax.lax.reshape_p) and isinstance(invars[0], jcore.Var):
            self._propagate_layout(equation, invars[0], out)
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

    def child(self, outer_invars: Sequence[JaxAtom], inner_invars: Sequence[jcore.Var]) -> _SoftmaxTrack:
        child_inner, child_vars = self._child_state(outer_invars, inner_invars)
        return _SoftmaxTrack(child_inner, child_vars)


def _same_atom(first: JaxAtom, second: JaxAtom) -> bool:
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


def _extract_nan_guard_context(
    equation: jcore.JaxprEqn,
    made_eq: Mapping[jcore.Var, jcore.JaxprEqn],
    magnitude_of: Callable[..., Magnitude | None],
    apart_of: Callable[..., Apart],
) -> tuple[Apart, Magnitude | None, Apart, Magnitude | None, bool] | None:
    """Structural JAX-equation match for `select_n(ne(u - v, u - v), false_val, true_val)`.

    All soundness checks live exclusively in Rust (`rime_algebra::proofs::nan_guard_apart`).
    """
    if equation.primitive is not jax.lax.select_n_p or len(equation.invars) != 3:
        return None
    pred, _, true_val = equation.invars
    pred_eq = made_eq.get(pred) if isinstance(pred, jcore.Var) else None
    if pred_eq is None or pred_eq.primitive is not jax.lax.ne_p or pred_eq.invars[0] is not pred_eq.invars[1]:
        return None
    diff = pred_eq.invars[0]
    diff_eq = made_eq.get(diff) if isinstance(diff, jcore.Var) else None
    if diff_eq is None or diff_eq.primitive is not jax.lax.sub_p:
        return None
    left, right = diff_eq.invars
    true_matches = _same_atom(true_val, left) or _same_atom(true_val, right)
    if not true_matches:
        true_eq = made_eq.get(true_val) if isinstance(true_val, jcore.Var) else None
        if true_eq is not None and true_eq.primitive is jax.lax.add_p and len(true_eq.invars) == 2:
            lhs, rhs = true_eq.invars
            true_matches = (
                (_same_atom(lhs, left) and _same_atom(rhs, right))
                or (_same_atom(lhs, right) and _same_atom(rhs, left))
            )
    return apart_of(left), magnitude_of(left), apart_of(right), magnitude_of(right), true_matches


_NONLANG_PRIMITIVES: dict[object, int] = {
    jax.lax.slice_p: _rime.NONLANG_OP_SLICE,
    jax.lax.dynamic_slice_p: _rime.NONLANG_OP_DYNAMIC_SLICE,
    jax.lax.stop_gradient_p: _rime.NONLANG_OP_STOP_GRADIENT,
    jax.lax.concatenate_p: _rime.NONLANG_OP_CONCATENATE,
}

_REFINE_PRIMITIVES: dict[object, int] = {
    jax.lax.convert_element_type_p: _rime.REFINE_OP_CONVERT,
    jax.lax.select_n_p: _rime.REFINE_OP_SELECT_N,
    jax.lax.log_p: _rime.REFINE_OP_LOG,
    jax.lax.log2_p: _rime.REFINE_OP_LOG,
}


def _deep_refine(
    equation: jcore.JaxprEqn,
    bound: Magnitude | None,
    proved: Apart,
    made_eq: Mapping[jcore.Var, jcore.JaxprEqn],
    magnitude_of: Callable[..., Magnitude | None],
    apart_of: Callable[..., Apart],
    norm_track: _NormTrack,
) -> tuple[Magnitude | None, Apart]:
    """Structural lookup + single Rust call to `algebra_refine_equation_proof`."""
    out = equation.outvars[0]
    if (unit := norm_track.step(equation, apart_of)) is not None:
        bound, proved = unit
    out_dtype = _dtype_name(out.aval.dtype) if isinstance(out.aval, ShapedArray) else None
    src_apart = apart_of(equation.invars[0]) if equation.invars else None
    select_false = (
        apart_of(equation.invars[1])
        if equation.primitive is jax.lax.select_n_p and len(equation.invars) == 3
        else None
    )
    nan_guard = (
        _extract_nan_guard_context(equation, made_eq, magnitude_of, apart_of)
        if equation.primitive is jax.lax.select_n_p
        else None
    )
    src_is_logistic = (
        equation.primitive in (jax.lax.log_p, jax.lax.log2_p)
        and bool(equation.invars)
        and isinstance(equation.invars[0], jcore.Var)
        and (src_eq := made_eq.get(equation.invars[0])) is not None
        and src_eq.primitive is jax.lax.logistic_p
    )
    return _rime.algebra_refine_equation_proof(
        _REFINE_PRIMITIVES.get(equation.primitive, _rime.REFINE_OP_OTHER),
        bound,
        proved,
        out_dtype=out_dtype,
        src_apart=src_apart,
        select_false_apart=select_false,
        nan_guard=nan_guard,
        src_is_logistic=src_is_logistic,
    )


def _deep_nonlang(
    equation: jcore.JaxprEqn,
    held: dict[jcore.Var, Magnitude | None],
    apart: dict[jcore.Var, Apart],
    magnitude_of: Callable[..., Magnitude | None],
    apart_of: Callable[..., Apart],
    norm_track: _NormTrack,
    softmax_track: _SoftmaxTrack,
    seen_jaxprs: frozenset[int],
    walk_fn: Callable,
    called_fn: Callable[[jcore.JaxprEqn], jcore.Jaxpr | None],
) -> bool:
    op_tag = _NONLANG_PRIMITIVES.get(equation.primitive)
    if op_tag is not None and len(equation.outvars) == 1:
        out = equation.outvars[0]
        out_aval = out.aval
        out_dtype = _dtype_name(out_aval.dtype) if isinstance(out_aval, ShapedArray) else None
        out_rank = out_aval.ndim if isinstance(out_aval, ShapedArray) else 0
        raw_dim = equation.params.get("dimension")
        concat_dim = int(raw_dim) if isinstance(raw_dim, int) and not isinstance(raw_dim, bool) else None
        held[out], apart[out] = _rime.algebra_transfer_nonlang_proof(
            op_tag,
            out_dtype,
            out_rank,
            [apart_of(atom) for atom in equation.invars],
            [magnitude_of(atom) for atom in equation.invars],
            concat_dim=concat_dim,
        )
        return True
    if (
        (body := called_fn(equation)) is not None
        and id(body.jaxpr) not in seen_jaxprs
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
            seen_jaxprs=seen_jaxprs | {id(body.jaxpr)},
        )
        for out_var, body_out in zip(equation.outvars, body.outvars, strict=True):
            if isinstance(body_out, jcore.Literal):
                held[out_var], apart[out_var] = _magnitude(body_out.val), _apart_of(body_out, {})
            else:
                held[out_var] = sub_held.get(body_out)
                apart[out_var] = sub_apart.get(body_out, NOWHERE)
        return True
    return False
