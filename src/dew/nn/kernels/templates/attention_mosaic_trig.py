"""Register-only trigonometric lowering and sound interval proof for Mosaic attention query prologues
(`attention_mosaic`, `attention_mosaic_registers`): exact-product 4-bit Cody-Waite reduction modulo pi/2,
degree-9/10 Horner polynomials with exact IEEE-754 `-0.0` preservation, and per-launch host-bound domain
proof within `TRIG_DOMAIN`."""

from __future__ import annotations

import collections
import dataclasses
import fractions
import math
from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import TYPE_CHECKING

import jax
import jax.extend.core as jax_core
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import ad_util
from jax.core import ShapedArray

from dew import _cache
from dew._facts import Held
from dew.nn.kernels import targets, tuning
from dew.nn.kernels.templates import mosaic, refusals
from dew.nn.kernels.templates.attention import Kept, Kind, Side
from dew.nn.kernels.templates.attention_mosaic_program import Tiles, _Identity, _width, bundle_of
from dew.nn.kernels.templates.base import DERIVATIONS_HELD, derivation_contexts
from dew.nn.programs import bodies, equations, with_bodies
from dew.nn.widening import LAYOUT

if TYPE_CHECKING:
    from dew.nn.kernels.templates.attention_mosaic import MosaicForward

TRIGONOMETRIC = (lax.sin_p, lax.cos_p, lax.tan_p)
"""Trigonometric primitives whose default lowering reduces arguments through thread-local memory.
Real 16-bit and 32-bit uses proved within `TRIG_DOMAIN` at every emitted launch geometry lower in registers
(`_register_sincos`); wider, complex, or unproved uses stay eager."""

TRIG_DOMAIN = 1_048_576.0
"""Maximum magnitude in radians for exact-product 4-bit Cody-Waite reduction (`|k| < 2^20`, so every
`k * piece` has at most 24 significant bits and is exact in fp32 without FMA)."""

_REWRITABLE_TRIG_DTYPES = frozenset((
    jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32),
))
_REAL_FLOAT_DTYPES = frozenset((
    jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32), jnp.dtype(jnp.float64),
))
_HALF_PI_EXACT = fractions.Fraction(0x1921FB54442D18469898CC51701B839A2, 1 << 128)
_INV_HALF_PI = np.float32(2.0 / math.pi)
_NEG_ZERO_INT32 = np.int32(-1 << 31)
_HALF = np.float32(0.5)
_NEG_HALF = np.float32(-0.5)
_ONE = np.float32(1.0)
_TWO = np.float32(2.0)
_THREE = np.float32(3.0)
_FOUR = np.float32(4.0)
_QUARTER = np.float32(0.25)
_S1 = np.float32(-1.0 / 6.0)
_S2 = np.float32(1.0 / 120.0)
_S3 = np.float32(-1.0 / 5040.0)
_S4 = np.float32(1.0 / 362880.0)
_C1 = np.float32(1.0 / 24.0)
_C2 = np.float32(-1.0 / 720.0)
_C3 = np.float32(1.0 / 40320.0)
_C4 = np.float32(-1.0 / 3628800.0)


def _split_half_pi(pieces: int = 11, bits: int = 4) -> tuple[np.float32, ...]:
    """Split pi/2 into `pieces` signed `bits`-bit float32 pieces plus the tail (>75 bits total), so each
    `k * piece` is exact in fp32 without FMA for `|k| < 2^(24 - bits)`."""
    scale = float(1 << bits)
    rest = _HALF_PI_EXACT
    parts: list[np.float32] = []
    for _ in range(pieces):
        if rest == 0:
            break
        mant, exp = math.frexp(float(rest))
        piece = math.ldexp(round(mant * scale) / scale, exp)
        parts.append(np.float32(piece))
        rest -= fractions.Fraction.from_float(piece)
    if rest != 0:
        parts.append(np.float32(float(rest)))
    return tuple(parts)


_HALF_PI_PARTS = _split_half_pi()


def _register_sincos(x) -> tuple[jax.Array, jax.Array]:
    """Register-only fp32 `(sin(x), cos(x))` for real 16/32-bit operands proved within `TRIG_DOMAIN`:
    exact-product 4-bit Cody-Waite reduction modulo pi/2, degree-9/10 Horner polynomials on `[-pi/4, pi/4]`,
    quadrant pre-negation to minimize live tiles, and exact IEEE-754 `-0.0` preservation on sine."""
    wide = jnp.asarray(x, jnp.float32)
    neg_zero = lax.bitcast_convert_type(wide, jnp.int32) == _NEG_ZERO_INT32
    k = jnp.floor(wide * _INV_HALF_PI + _HALF)
    r = wide
    for part in _HALF_PI_PARTS:
        r = r - k * part
    q = k - _FOUR * jnp.floor(k * _QUARTER)
    swap = (q == _ONE) | (q == _THREE)
    neg_c = q >= _TWO
    r2 = r * r
    s = r + r * (r2 * (_S1 + r2 * (_S2 + r2 * (_S3 + r2 * _S4))))
    s = jnp.where(swap != neg_c, -s, s)
    c = _ONE + r2 * (_NEG_HALF + r2 * (_C1 + r2 * (_C2 + r2 * (_C3 + r2 * _C4))))
    c = jnp.where(neg_c, -c, c)
    s_out = jnp.where(swap, c, s)
    c_out = jnp.where(swap, s, c)
    s_bits = lax.bitcast_convert_type(s_out, jnp.int32)
    s_out = lax.bitcast_convert_type(jnp.where(neg_zero, _NEG_ZERO_INT32, s_bits), jnp.float32)
    return s_out, c_out


def prologue_out_widths(kinds: tuple[Kind, ...], widths: tuple[int, ...]) -> tuple[int, ...]:
    """Column width of each `Kind.OUTPUT` query-prologue side (0 for other kinds)."""
    return tuple(columns if kind is Kind.OUTPUT else 0
                 for kind, columns in zip(kinds, widths, strict=True))


def prologue_rows(family: mosaic.Family, block_q: int) -> int:
    """The rows a query prologue of a `block_q`-row tile forms at once (`Issuer.prologue_home`): the rows
    its staged program (`staged_prologue_for`), its register price and its trigonometric proof take."""
    rows = family.prologue_home.rows
    return block_q if rows is None else min(rows, block_q)


def _rewritable_trig(equation: jax_core.JaxprEqn) -> bool:
    return (equation.primitive in TRIGONOMETRIC
            and isinstance(aval := equation.invars[0].aval, ShapedArray)
            and aval.dtype in _REWRITABLE_TRIG_DTYPES)


def has_trig(jaxpr: jax_core.Jaxpr) -> bool:
    return any(equation.primitive in TRIGONOMETRIC for equation in equations(jaxpr))


def has_rewritable_trig(jaxpr: jax_core.Jaxpr) -> bool:
    return any(_rewritable_trig(equation) for equation in equations(jaxpr))


def _eval_without_trig(jaxpr: jax_core.Jaxpr, consts, *args) -> list:
    values = dict(zip(jaxpr.constvars, consts, strict=True)) | dict(zip(jaxpr.invars, args, strict=True))
    sincos: dict[jax_core.Var, tuple[jax.Array, jax.Array]] = {}

    def read(atom):
        return atom.val if isinstance(atom, jax_core.Literal) else values[atom]

    for equation in jaxpr.eqns:
        operands = [read(atom) for atom in equation.invars]
        if _rewritable_trig(equation):
            invar = equation.invars[0]
            if isinstance(invar, jax_core.Var) and invar in sincos:
                sine, cosine = sincos[invar]
            else:
                sine, cosine = _register_sincos(operands[0])
                if isinstance(invar, jax_core.Var):
                    sincos[invar] = (sine, cosine)
            evaluated = (sine if equation.primitive is lax.sin_p
                         else cosine if equation.primitive is lax.cos_p else sine / cosine)
            values[equation.outvars[0]] = evaluated.astype(jnp.asarray(operands[0]).dtype)
            continue
        params = with_bodies(equation.params, rewrite_trig)
        with equation.ctx.manager:
            made = equation.primitive.bind(*operands, **equation.primitive.get_bind_params(params))
        outputs = made if equation.primitive.multiple_results else [made]
        values.update(zip(equation.outvars, outputs, strict=True))
    return [read(atom) for atom in jaxpr.outvars]


def rewrite_trig(closed: jax_core.Jaxpr) -> jax_core.Jaxpr:
    if not has_rewritable_trig(closed.jaxpr):
        return closed
    avals = [var.aval for var in closed.jaxpr.invars]
    with jax.disable_jit():
        return jax.make_jaxpr(lambda *args: _eval_without_trig(closed.jaxpr, closed.consts, *args))(*avals)


def _host_bounds(value) -> tuple[float, float] | None:
    """Finite `[lo, hi]` bounds of a pure host Python/NumPy scalar or array, or None. Device `jax.Array`s
    and tracers are declined without host transfer."""
    if not isinstance(value, (bool, int, float, np.number, np.ndarray)):
        return None
    values = np.asarray(value)
    if values.size == 0:
        return None
    if not (jnp.issubdtype(values.dtype, jnp.floating)
            or jnp.issubdtype(values.dtype, jnp.integer)
            or values.dtype == np.bool_):
        return None
    wide = values.astype(np.float64, copy=False)
    if not bool(np.all(np.isfinite(wide))):
        return None
    lo, hi = float(np.min(wide)), float(np.max(wide))
    if jnp.issubdtype(values.dtype, jnp.integer) and max(abs(lo), abs(hi)) >= (1 << 53):
        return math.nextafter(lo, -math.inf), math.nextafter(hi, math.inf)
    return lo, hi


def host_param_bounds(kinds: tuple[Kind, ...], sides: Sequence[Side]
                      ) -> tuple[tuple[float, float] | None, ...]:
    """Host-resident interval bounds for query-prologue side parameters, widening non-scalar sides with `0.0`
    for `padded_side` zero padding."""
    bounds: list[tuple[float, float] | None] = []
    for kind, side in zip(kinds, sides, strict=True):
        bound = _host_bounds(side.value)
        if bound is not None and kind is not Kind.HEAD:
            bound = (min(bound[0], 0.0), max(bound[1], 0.0))
        bounds.append(bound)
    return tuple(bounds)


def _round_interval(lo: float, hi: float, dtype) -> tuple[float, float] | None:
    """Outward-rounded finite interval in `dtype`, or None on non-real dtype or possible overflow."""
    dt = jnp.dtype(dtype)
    if not (math.isfinite(lo) and math.isfinite(hi)) or lo > hi:
        return None
    if dt in _REAL_FLOAT_DTYPES:
        limits = jnp.finfo(dt)
        fmax, eps, tiny = float(limits.max), float(limits.eps), float(limits.smallest_subnormal)
        if abs(lo) > fmax or abs(hi) > fmax:
            return None
        pad = max(abs(lo), abs(hi)) * (2.0 * eps) + tiny
        lo2, hi2 = math.nextafter(lo - pad, -math.inf), math.nextafter(hi + pad, math.inf)
        if not (math.isfinite(lo2) and math.isfinite(hi2)) or abs(lo2) > fmax or abs(hi2) > fmax:
            return None
        return lo2, hi2
    if jnp.issubdtype(dt, jnp.integer):
        limits = jnp.iinfo(dt)
        lo_i, hi_i = math.floor(lo), math.ceil(hi)
        if lo_i < int(limits.min) or hi_i > int(limits.max):
            return None
        lo2, hi2 = float(lo_i), float(hi_i)
        if max(abs(lo_i), abs(hi_i)) >= (1 << 53):
            return math.nextafter(lo2, -math.inf), math.nextafter(hi2, math.inf)
        return lo2, hi2
    return (0.0, 1.0) if dt == jnp.bool_ else None


def _unary_interval(equation: jax_core.JaxprEqn, a: tuple[float, float], dtype
                    ) -> tuple[float, float] | None:
    """Outward-rounded interval for a supported unary primitive on interval `a`, or None."""
    prim = equation.primitive
    if prim is lax.convert_element_type_p:
        return _round_interval(a[0], a[1], dtype)
    if prim is lax.neg_p:
        return _round_interval(-a[1], -a[0], dtype)
    if prim is lax.abs_p:
        lo = 0.0 if a[0] <= 0.0 <= a[1] else min(abs(a[0]), abs(a[1]))
        return _round_interval(lo, max(abs(a[0]), abs(a[1])), dtype)
    if prim is lax.floor_p:
        return _round_interval(float(math.floor(a[0])), float(math.floor(a[1])), dtype)
    if prim is lax.ceil_p:
        return _round_interval(float(math.ceil(a[0])), float(math.ceil(a[1])), dtype)
    if prim is lax.round_p:
        return _round_interval(float(math.floor(a[0])) - 1.0, float(math.ceil(a[1])) + 1.0, dtype)
    if prim is lax.square_p:
        lo = 0.0 if a[0] <= 0.0 <= a[1] else min(a[0] * a[0], a[1] * a[1])
        return _round_interval(lo, max(a[0] * a[0], a[1] * a[1]), dtype)
    if prim is lax.integer_pow_p:
        return _integer_pow_interval(int(equation.params["y"]), a, dtype)
    if prim is lax.sqrt_p:
        return _round_interval(math.sqrt(a[0]), math.sqrt(a[1]), dtype) if a[0] >= 0.0 else None
    if prim is lax.rsqrt_p:
        return _round_interval(1.0 / math.sqrt(a[1]), 1.0 / math.sqrt(a[0]), dtype) if a[0] > 0.0 else None
    if prim is lax.exp_p:
        return _round_interval(math.exp(a[0]), math.exp(a[1]), dtype) if a[1] <= 80.0 else None
    if prim is lax.log_p:
        return _round_interval(math.log(a[0]), math.log(a[1]), dtype) if a[0] > 0.0 else None
    return (-1.0, 1.0) if prim in (lax.sin_p, lax.cos_p) else None


def _integer_pow_interval(power: int, a: tuple[float, float], dtype) -> tuple[float, float] | None:
    if power == 0:
        return _round_interval(1.0, 1.0, dtype)
    if 0 < power <= 16 and max(abs(a[0]), abs(a[1])) <= 1e18:
        p0, p1 = a[0] ** power, a[1] ** power
        lo = 0.0 if power % 2 == 0 and a[0] <= 0.0 <= a[1] else min(p0, p1)
        return _round_interval(lo, max(p0, p1), dtype)
    if (-16 <= power < 0 and (a[0] > 0.0 or a[1] < 0.0) and min(abs(a[0]), abs(a[1])) >= 1e-18
            and jnp.issubdtype(dtype, jnp.floating)):
        p0, p1 = a[0] ** power, a[1] ** power
        return _round_interval(min(p0, p1), max(p0, p1), dtype)
    return None


def _binary_interval(prim, a: tuple[float, float], b: tuple[float, float], dtype
                     ) -> tuple[float, float] | None:
    """Outward-rounded interval for a supported binary primitive on intervals `(a, b)`, or None."""
    if prim is lax.add_p:
        return _round_interval(a[0] + b[0], a[1] + b[1], dtype)
    if prim is lax.sub_p:
        return _round_interval(a[0] - b[1], a[1] - b[0], dtype)
    if prim is lax.mul_p:
        corners = (a[0] * b[0], a[0] * b[1], a[1] * b[0], a[1] * b[1])
        return _round_interval(min(corners), max(corners), dtype)
    if prim is lax.div_p and jnp.issubdtype(dtype, jnp.floating) and (b[0] > 0.0 or b[1] < 0.0):
        corners = (a[0] / b[0], a[0] / b[1], a[1] / b[0], a[1] / b[1])
        return _round_interval(min(corners), max(corners), dtype)
    if prim is lax.max_p:
        return _round_interval(max(a[0], b[0]), max(a[1], b[1]), dtype)
    if prim is lax.min_p:
        return _round_interval(min(a[0], b[0]), min(a[1], b[1]), dtype)
    if prim is lax.pow_p and jnp.issubdtype(dtype, jnp.floating) and a[0] > 0.0:
        log0, log1 = math.log(a[0]), math.log(a[1])
        exps = (log0 * b[0], log0 * b[1], log1 * b[0], log1 * b[1])
        if max(exps) <= 80.0:
            return _round_interval(math.exp(min(exps)), math.exp(max(exps)), dtype)
    return None


def _joined_bounds(atoms: Sequence[jax_core.Var | jax_core.Literal],
                   read: Callable[[jax_core.Var | jax_core.Literal], tuple[float, float] | None]
                   ) -> tuple[float, float] | None:
    parts = [read(atom) for atom in atoms]
    if not parts or any(bound is None for bound in parts):
        return None
    return (min(bound[0] for bound in parts if bound is not None),
            max(bound[1] for bound in parts if bound is not None))


def _interval_of(equation: jax_core.JaxprEqn,
                 read: Callable[[jax_core.Var | jax_core.Literal], tuple[float, float] | None]
                 ) -> list[tuple[float, float] | None]:
    """Sound outward-rounded output intervals for `equation`, or None entries when unproved (`iota_p`
    intentionally declined so tile geometry cannot supply an unproved phase)."""
    prim = equation.primitive
    if prim in LAYOUT or prim is ad_util.stop_gradient_p:
        return [read(equation.invars[0])]
    if prim is lax.split_p:
        return [read(equation.invars[0])] * len(equation.outvars)
    if len(equation.outvars) != 1 or not isinstance(out_aval := equation.outvars[0].aval, ShapedArray):
        return [None] * len(equation.outvars)
    dtype = out_aval.dtype
    if prim is lax.concatenate_p:
        return [_joined_bounds(equation.invars, read)]
    if prim is lax.select_n_p:
        return [_joined_bounds(equation.invars[1:], read)]
    if prim is lax.clamp_p:
        lo_b, x_b, hi_b = (read(atom) for atom in equation.invars)
        if lo_b is None or x_b is None or hi_b is None:
            return [None]
        return [_round_interval(min(max(x_b[0], lo_b[0]), hi_b[0]),
                                min(max(x_b[1], lo_b[1]), hi_b[1]), dtype)]
    a = read(equation.invars[0]) if equation.invars else None
    if a is None:
        return [None]
    if len(equation.invars) == 1:
        return [_unary_interval(equation, a, dtype)]
    if len(equation.invars) == 2 and (b := read(equation.invars[1])) is not None:
        return [_binary_interval(prim, a, b, dtype)]
    return [None]


def trig_within_domain(closed: jax_core.Jaxpr, *, max_position: int,
                       host_bounds: Sequence[tuple[float, float] | None]) -> bool:
    """Whether every surviving trigonometric primitive in `closed` operates on a real 16/32-bit float
    operand statically proved to stay finite within `[-TRIG_DOMAIN, TRIG_DOMAIN]`."""
    body = closed.jaxpr
    intervals: dict[jax_core.Var, tuple[float, float] | None] = {
        var: _host_bounds(const) for var, const in zip(body.constvars, closed.consts, strict=True)
    }
    intervals[body.invars[0]] = None
    intervals[body.invars[1]] = (0.0, float(max(0, max_position)))
    intervals.update(zip(body.invars[2:], host_bounds, strict=True))

    def read(atom: jax_core.Var | jax_core.Literal) -> tuple[float, float] | None:
        return _host_bounds(atom.val) if isinstance(atom, jax_core.Literal) else intervals.get(atom)

    for equation in body.eqns:
        nested = bodies(equation)
        if nested:
            if any(eq.primitive in TRIGONOMETRIC for sub in nested for eq in equations(sub)):
                return False
            for var in equation.outvars:
                intervals[var] = None
            continue
        if equation.primitive in TRIGONOMETRIC:
            if not _rewritable_trig(equation):
                return False
            bound = read(equation.invars[0])
            if bound is None or max(abs(bound[0]), abs(bound[1])) > TRIG_DOMAIN:
                return False
        intervals.update(zip(equation.outvars, _interval_of(equation, read), strict=True))
    return True


def launch_geometries(
    configs: Iterable[Tiles], *, width: int, dtype, out_widths: tuple[int, ...], unrewalked: bool,
    target: targets.GpuTarget,
) -> set[tuple[int, int, tuple[int, ...]]] | None:
    """Every emitted `(block_q, staged_width, out_widths)` geometry across `configs` (main walk and, unless
    `unrewalked`, natural rewalk); returns None if `width` is not a multiple of a main family's column
    unit."""
    geometries: set[tuple[int, int, tuple[int, ...]]] = set()
    for cfg in configs:
        main_family = bundle_of(cfg, dtype, target=target)
        if width % main_family.column_unit(dtype):
            return None
        staged_width = _width(width, main_family, dtype)
        for walk in ((cfg.main_walk(),) if unrewalked else (cfg.main_walk(), cfg.relaunch)):
            walk_family = bundle_of(walk, dtype, target=target)
            geometries.add((prologue_rows(main_family, walk.block_q), staged_width, out_widths))
            geometries.add((prologue_rows(walk_family, walk.block_q), _width(width, walk_family, dtype),
                            out_widths))
    return geometries


def proved_trig_geometries(
    geometries: Iterable[tuple[int, int, tuple[int, ...]]], *, dtype, hook: Callable,
    kinds: tuple[Kind, ...], dtypes: tuple[str, ...], max_position: int, sides: Sequence[Side],
    stage: Callable,
) -> tuple[tuple[int, int, tuple[int, ...]], ...] | None:
    """Prove every emitted launch geometry `(block_q, width, out_widths)` for trigonometric lowering.
    Returns `()` when no geometry emits trig, the sorted proved trig geometries when every trig-bearing
    geometry passes `trig_within_domain`, or `None` when any geometry cannot be proved."""
    proved: list[tuple[int, int, tuple[int, ...]]] = []
    bounds: tuple[tuple[float, float] | None, ...] | None = None
    for geometry in sorted(set(geometries)):
        block_q, width, out_widths = geometry
        closed, _ = stage(block_q, width, dtype, hook, kinds, dtypes, out_widths, rewrite_trig=False)
        if not has_trig(closed.jaxpr):
            continue
        if bounds is None:
            bounds = host_param_bounds(kinds, sides)
        if not trig_within_domain(closed, max_position=max_position, host_bounds=bounds):
            return None
        proved.append(geometry)
    return tuple(proved)


_PROLOGUE_HELD: collections.OrderedDict[
    Hashable, Held[tuple[tuple[int, int, tuple[int, ...]], ...] | None]
] = collections.OrderedDict()
"""Cached `holds_prologue` verdicts keyed by hook identity, operand signature, host bounds, and contexts."""


def holds_prologue(op: MosaicForward, args: tuple, residuals: Kept, *, max_position: int,
                   sides: tuple[Side, ...], target: targets.GpuTarget, stage: Callable,
                   check_scaled: bool = True
                   ) -> tuple[tuple[int, int, tuple[int, ...]], ...] | None:
    """Whether a forward launch keeping `residuals` takes its query prologue at the plain config: returns the
    proved trig geometries (`()` when trig-free) if every emitted launch geometry passes domain proof and
    preserves the plain config, else None so the prologue stays eager."""
    hook = op.query_mod
    if not callable(hook):
        return None
    plain = dataclasses.replace(op, query_mod=None, query_kinds=(), query_dtypes=(), query_widths=(),
                                query_trig=())
    # The scaled launch the call guards (`MosaicForward.guards_scaled`), checked beside its common one where
    # it runs in place (`check_scaled`); none where the call guards none (a fast form's 16-bit call).
    guarded = check_scaled and op.guards_scaled(args[2].dtype)
    branches = (op, dataclasses.replace(op, scaled=True)) if guarded else (op,)
    # The call's query prologue's sides, its arguments' second to last (`_forward_call`'s, its packed keys'
    # bits last), and its arguments without them.
    query_params, unprologued = args[-2], (*args[:-2], (), args[-1])

    def compute() -> tuple[tuple[int, int, tuple[int, ...]], ...] | None:
        planned: list[tuple[MosaicForward, tuple[Tiles, ...], Tiles]] = []
        out_widths = prologue_out_widths(op.query_kinds, op.query_widths)
        geometries: set[tuple[int, int, tuple[int, ...]]] = set()
        for branch in branches:
            alone_op = dataclasses.replace(plain, scaled=branch.scaled)
            alone = alone_op.bind(*unprologued, residuals=residuals, interpret=False)
            if not (plain_held := alone_op.fits(alone, target)) or alone_op.pin_refuses(alone):
                return None
            plain_config = alone_op.taken(alone)
            if not isinstance(plain_config, Tiles):
                return None
            found = launch_geometries((plain_held[0], plain_config), width=op.query_width,
                                      dtype=args[0].dtype, out_widths=out_widths,
                                      unrewalked=branch._unrewalked(alone), target=target)
            if found is None:
                return None
            geometries |= found
            planned.append((branch, plain_held, plain_config))
        proved = proved_trig_geometries(
            geometries, dtype=op.query_dtype, hook=hook, kinds=op.query_kinds, dtypes=op.query_dtypes,
            max_position=max_position, sides=sides, stage=stage)
        if proved is None:
            return None
        for branch, plain_held, plain_config in planned:
            checked = dataclasses.replace(branch, query_trig=proved)
            bound = checked.bind(*args, residuals=residuals, interpret=False)
            if (checked.pin_refuses(bound) or checked.fits(bound, target) != plain_held
                    or checked.taken(bound) != plain_config):
                return None
        return proved

    if not tuning.holdable(hook) or tuning.reads_picks():
        return compute()
    try:
        identity = _Identity(hook)
    except TypeError:
        return compute()
    alone = plain.bind(*unprologued, residuals=residuals, interpret=False)
    bound = op.bind(*args, residuals=residuals, interpret=False)
    if plain.pinned(alone) is not None or op.pinned(bound) is not None:
        return compute()
    side_leaves, side_structure = jax.tree.flatten(query_params)
    key = (identity, refusals.derivation_inputs(plain, alone, target),
           (side_structure, tuple(jax.typeof(leaf) for leaf in side_leaves)), op.query_kinds,
           op.query_dtypes, op.query_widths, max_position, host_param_bounds(op.query_kinds, sides),
           check_scaled, *derivation_contexts())
    return _cache.holding(_PROLOGUE_HELD, key, compute, DERIVATIONS_HELD)
