"""A scaled value (docs/design/algebra.md §6.12): a float carried as its significand, in [1, 2) or zero, of
its own format (float32, or float64 where a truth runs the same form), and its power of two, an int32, so that
a product, a quotient or a sum whose factors reach past the format's range, or below its least normal, holds
every intermediate within it. Its one rounding into the format is its landing
(`landed`, `applied`), the value's own; an intermediate leaves the normal range only where the value does.

The construct serves the forms whose terms' factors span more than the format (a recurrence's scaled reads,
a scaled contraction's bands). Each value carries the bound its
exponent is proven within (`Scaled.reach`), from its operands' as it is formed; a form whose bound passes
`REACH` is refused (`forms.Refused`), never emitted.

The construct is values alone: no program differentiates through a scaled value. A float tangent of a
scaled value is lost wherever it leaves the format (read in its significand's units, `dx 2^-e` overflowed
where a tangent passed its primal by the format's range and flushed where it fell below; read in its
value's, a coefficient's tangent flushed beside the terms it cancels against: the degenerate sweep), so a
form over scaled values states its derivatives apart. Its primitives (`split_p`, `applied_p`) carry no
derivative rule: a program differentiating one is refused by JAX, never silently differentiated through
`frexp`. A subnormal operand is read from its bits, its value kept where XLA:CPU's arithmetic flushes it
(`scaled`), and a zero is +0: no scaled value, nor a float the construct lands (`applied`, `landed`: a
flushed landing's too), holds a zero's sign."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import dispatch
from jax.extend import core
from jax.interpreters import batching, mlir

from dew import _facts
from dew.algebra.forms import Refused
from dew.nn import float_bits
from dew.nn.float_bits import exact_power2
from dew.nn.precision import power2, two_product
from dew.nn.programs import register_entrywise
from dew.nn.sharding import varied_alike, varying as sharding_varying  # the union; `varying` types by it


@dataclasses.dataclass(frozen=True)
class Format:
    """A float format's constants the construct reads (`format_of`)."""

    least: int
    """Its least normal exponent: `2^least` its least normal value."""
    largest: int
    """Its largest exponent."""
    mantissa: int
    """Its stored significand bits."""
    reach: int
    """The bound a value's own exponent is within as a scaled value's (`scaled`): a normal's from `least` to
    `largest`, a subnormal's down to `least - mantissa`, one past for the significand's place (float32's
    150)."""
    shift: int
    """The most a sum aligns a significand down by (`add`), twice its significand's bits and 16
    (float32's 64): a significand in [1, 2) shifted further lies below `2^(1 - shift)`, inside half a unit in
    the last place of any significand of at least `2^(-shift/2 - 6)` it is added to, so the sum rounds as it
    would without the shift, a significand that small being one that cancelled to nothing the format holds
    beside its other operand; shifted by `2^-shift` it stays a normal value."""


def format_of(dtype) -> Format:
    """`dtype`'s constants (`Format`), from its `finfo`."""
    limits = jnp.finfo(dtype)
    return Format(least=limits.minexp, largest=limits.maxexp - 1, mantissa=limits.nmant,
                  reach=-limits.minexp + limits.nmant + 1, shift=2 * (limits.nmant + 1) + 16)


REACH = 1 << 24
"""The largest exponent bound a scaled value may reach, held as it is formed (`_held`). A float's is its
format's `reach`; a product's or a quotient's its operands' sum and two; a sum's the larger, the format's
`shift` and its significand's bits and two, renormalized after a cancellation; a total's of `n` the operand's,
`shift`, its bits and three and `log2 n`. A form's bound is thus at most its format's `reach` times its
leaves' count and `shift` and the bits and three times its operations', additive in both: a merge's term in
float32, of under thirty operations over a few hundred states, stays under 2^15. Held at 2^24, the int32 sum
or difference of any two bounded exponents is exact; a form past it is refused, its exponents' arithmetic no
longer exact."""


@jax.tree_util.register_pytree_node_class
@dataclasses.dataclass(frozen=True)
class Scaled:
    """A float value as `significand * 2**exponent`: `significand` of its format, in [1, 2) or 0 (its sign
    the value's), `exponent` int32 (any, where the significand is 0), each of the value's shape, `reach` the
    bound `|exponent| <= reach` it is proven within, static."""

    significand: jax.Array
    exponent: jax.Array
    reach: int

    def tree_flatten(self):
        return (self.significand, self.exponent), self.reach

    @classmethod
    def tree_unflatten(cls, reach: int, children) -> Scaled:
        significand, exponent = children
        return cls(significand, exponent, reach)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.significand.shape

    @property
    def format(self) -> Format:
        return format_of(self.significand.dtype)


def _held(reach: int) -> int:
    """`reach`, refused past `REACH` (`forms.Refused`): the bound every exponent the form computes is proven
    within, beyond which their int32 sums would no longer be exact."""
    if reach > REACH:
        raise Refused(f"a scaled form's exponents reach 2^{reach}, past the {REACH} their int32 sums hold "
                      f"exactly")
    return reach


def _split_value(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """`x`'s significand in [1, 2), its sign kept, and its exponent (`jnp.frexp`'s, one less): a subnormal's
    read from its bits (`float_bits.raw_fields`), its fraction field (a normal float of the format, exactly)
    times the least subnormal's power, so its exponent lies beneath the least normal's (within its format's
    `reach`) and a process whose float arithmetic flushes a subnormal operand (XLA's CPU) keeps its value
    (outputs `2^-127` and `2^-125` merged to `2^-126`, the first dropped); a
    zero's +0 at exponent 0, and a non-finite value its own significand. Only `frexp`, a bitcast and integer
    shifts and masks, which every lowering of the construct's operations takes (a Triton kernel's,
    `merged`)."""
    form = format_of(x.dtype)
    _, sign, biased, field = float_bits.raw_fields(x)
    subnormal = (biased == 0) & (field != 0)
    fraction, exponent = jnp.frexp(jnp.where(subnormal, field.astype(x.dtype), x))
    fraction = jnp.where(subnormal & (sign != 0), -fraction, fraction)
    exponent = jnp.where(subnormal, exponent + form.least - form.mantissa, exponent)
    return (jnp.where(fraction == 0, jnp.zeros_like(x), 2 * fraction),
            jnp.where(fraction == 0, 0, exponent - 1).astype(jnp.int32))


def _alike(value: Callable) -> Callable:
    """`value` (a primitive's computation, `primitive`'s) over its operands made to vary alike: each made to
    vary along every manual axis (`jax.shard_map`'s) any of them varies along (`jax.lax.pcast`), as JAX's own
    operations do before they compute, so the operations its computation binds see operands that vary
    alike, as its result type states (`varying`). Under `shard_map`, a quotient of a replicated value by
    each device's own was refused as it lowered ("div requires varying manual axes to match"); outside
    one, every operand varies along none, and nothing changes. The union is
    `dew.nn.sharding`'s, as every value's that varies alike (`varied_alike`, row 10571)."""
    def computed(*operands, **params):
        held = varied_alike(operands)
        # Lowering is deferred past a caller's local x64 context; the staged operand types still hold it. The
        # x64 answers read within are the block's own (`_facts.answering`), never its caller's.
        if not jax.config.x64_enabled and any(x.dtype == jnp.float64 for x in held):
            with _facts.answering(_facts.x64), jax.enable_x64():
                return value(*held, **params)
        return value(*held, **params)
    return computed


def _primitive(name: str, value: Callable, *, several: bool = False) -> core.Primitive:
    """A value-only operation, with no static parameters and no derivative rule."""
    operation = core.Primitive(name)
    operation.multiple_results = several
    operation.def_impl(partial(dispatch.apply_primitive, operation))
    mlir.register_lowering(operation, mlir.lower_fun(_alike(value), multiple_results=several))
    return operation


split_p = _primitive("scaled_split", _split_value, several=True)
"""A float array's significands and exponents (`_split_value`), an operation of its own, a value's alone (the
module's account)."""


split_p.def_abstract_eval(lambda x: (x.update(), x.update(dtype=np.dtype(np.int32), weak_type=False)))
batching.primitive_batchers[split_p] = lambda arguments, dimensions: (
    split_p.bind(*arguments), (dimensions[0], dimensions[0]))


def _float(x: jax.typing.ArrayLike) -> jax.Array:
    """`x` in its float format: float64 as it is, any other as float32 (a 16-bit float widened exactly)."""
    x = jnp.asarray(x)
    return x if x.dtype == jnp.float64 else x.astype(jnp.float32)


def scaled(x: jax.typing.ArrayLike) -> Scaled:
    """`x`, a float array, as a scaled value of its format (`Scaled`, `_float`), exact: a subnormal `x` read
    from its bits (`_split_value`)."""
    x = _float(x)
    significand, exponent = split_p.bind(x)
    return Scaled(significand, exponent, format_of(x.dtype).reach)


def normalized(significand: jax.Array, exponent: jax.Array, reach: int) -> Scaled:
    """`significand * 2**exponent` with its significand moved back into [1, 2) (exact: a power of two), its
    exponent bound `reach`."""
    moved, by = split_p.bind(significand)
    # A zero's exponent 0: no power a product or its transpose applies to it passes the range (`_chain`).
    return Scaled(moved, jnp.where(moved == 0, 0, exponent + by), _held(reach))


def base2(x: jax.Array) -> tuple[jax.Array, jax.Array]:
    """Convert a natural exponent to base two with a separate rounding residual.

    Split half of log2(e) into two words and apply the factor of two to the input, unless it is in
    the top binade. In that binade apply it to the two output words instead: doubling the input
    there can overflow even when the product fits. A nonfinite leading word has no residual.
    """
    factor = math.log2(math.e) / 2
    high = np.asarray(factor, x.dtype)
    low = np.asarray(factor - float(high), x.dtype)
    magnitude = jnp.abs(x)
    finite = magnitude < np.inf
    top = magnitude >= 2.0 ** (jnp.finfo(x.dtype).maxexp - 1)
    scale = jnp.where(top, np.asarray(2, x.dtype), np.asarray(1, x.dtype))
    operand = jnp.where(finite, x, 0) * jnp.where(top, np.asarray(1, x.dtype), np.asarray(2, x.dtype))
    rounded, error = two_product(operand, high, bit_split=x.dtype in (jnp.float32, jnp.float64))
    residual = error + lax.optimization_barrier(operand * low)
    head = jnp.where(finite, rounded * scale, x)
    return head, jnp.where(jnp.abs(head) < np.inf, residual * scale, 0)


def one_like(x: jax.Array) -> Scaled:
    """The scaled value 1 at each entry of `x`, of its format, its shape and its sharding (an explicit mesh's
    type, which a value built from a shape alone lacks)."""
    return Scaled(jnp.ones_like(x), jnp.zeros_like(x, dtype=jnp.int32), 0)


def mul(a: Scaled, b: Scaled) -> Scaled:
    """`a * b`: the significands' product (within [1, 4)), the exponents' sum."""
    return normalized(a.significand * b.significand, a.exponent + b.exponent, a.reach + b.reach + 2)


def where(condition: jax.Array, a: Scaled, b: Scaled) -> Scaled:
    """`a` where `condition`, else `b`."""
    return Scaled(jnp.where(condition, a.significand, b.significand),
                  jnp.where(condition, a.exponent, b.exponent), max(a.reach, b.reach))


def _aligned(a: Scaled, to: jax.Array) -> jax.Array:
    """`a`'s significand at the exponent `to`, at least its own: shifted down by their difference, at most
    its format's `shift`, exact (`Format.shift`'s account)."""
    shift = a.format.shift
    return a.significand * exact_power2(jnp.clip(a.exponent - to, -shift, 0), a.significand.dtype)


def add(a: Scaled, b: Scaled) -> Scaled:
    """`a + b`: each significand aligned to the larger exponent of a nonzero operand (`_aligned`), their sum
    (within (-4, 4)) renormalized. A sum that cancels keeps what its operands' significands hold: their
    difference is exact (Sterbenz) where the exponents are one, so V4's equal and opposite terms leave
    nothing."""
    exponent = jnp.where(a.significand == 0, b.exponent,
                         jnp.where(b.significand == 0, a.exponent, jnp.maximum(a.exponent, b.exponent)))
    return normalized(_aligned(a, exponent) + _aligned(b, exponent), exponent,
                       max(a.reach, b.reach) + a.format.shift + a.format.mantissa + 2)


def applied(x: jax.typing.ArrayLike, a: Scaled) -> jax.Array:
    """`x * a` as a float of `a`'s format: `x` times `a`'s significand, then by normal powers of two of its
    exponent's sign in turn (`_chain`). Where `a` is at least 1 every factor is at least 1, and where it is
    below 1 every factor is at most 1 (its significand halved, its exponent one more), so the product moves
    one way from `x` to the result, and no intermediate passes the range where the result does not: the one
    rounding into the format is the result's; a zero is +0 (the module's account). Bilinear in `x` and `a`'s
    significand (`applied_p`), so a tangent or a cotangent multiplied by a scaled coefficient transposes
    through it, the same chain."""
    x, significand, exponent = jnp.broadcast_arrays(jnp.asarray(x, a.significand.dtype), a.significand,
                                                    a.exponent)
    return applied_p.bind(x, significand, exponent)


def landed(a: Scaled) -> jax.Array:
    """`a` as a float of its format (`applied` to one): its one rounding into the format, its own value's."""
    return applied(jnp.ones_like(a.significand), a)


def _chain(x: jax.Array, significand: jax.Array, exponent: jax.Array) -> jax.Array:
    """`applied`'s product: the factors of one direction (`applied`'s account), the powers of two first and
    the significand last, so its transpose takes a cotangent by the significand first: a zero coefficient's
    cotangent is zero before any power reaches it. Uses `precision.power2`'s default saturating
    single-rounding form (never the two-factor half-split), so a gradual-underflow backend rounds once."""
    growing = exponent >= 0
    last = jnp.where(growing, significand, 0.5 * significand)
    rest = jnp.where(growing, exponent, exponent + 1)
    product = power2(x, rest) * last
    # A zero +0, its sign none (the module's account): a flushed landing's or a zero factor's alike.
    return jnp.where(product == 0, jnp.zeros_like(product), product)


applied_p = _primitive("scaled_applied", _chain)
"""`x * significand * 2^exponent` entrywise (`_chain`), an operation of its own, a value's alone (the
module's account)."""


def _applied_type(x, significand, exponent):
    """A batch may leave replicated operands with singleton axes. All three inputs contribute
    to the result's variation, and only the two floating inputs contribute its weak type."""
    shape = jnp.broadcast_shapes(x.shape, significand.shape, exponent.shape)
    typed = x.update(shape=shape, weak_type=x.weak_type and significand.weak_type)
    return varying(typed, x, significand, exponent)


applied_p.def_abstract_eval(_applied_type)
batching.defbroadcasting(applied_p)
register_entrywise(applied_p)


def varying(typed, *read):
    """`typed`, a result's type, varying along every manual axis (`jax.shard_map`'s) any operand it `read`s
    varies along: as JAX's own operations make an operand that does not vary vary before they compute
    (`pvary`), the value of an operation of the construct's own varies along their union, which its type
    states (a merge's result typed by its outputs alone dropped its totals'
    varying axis, and a scan carrying it was refused). A result typed by an operand of no mesh (a constant its
    program closes over) takes the mesh its varying operands lie on, as JAX's own operations read their
    operands' one mesh."""
    if not (axes := sharding_varying(*read)):
        return typed
    if typed.sharding.mesh.empty:
        mesh = next(operand.sharding.mesh for operand in read if operand.mat.varying)
        typed = typed.update(sharding=typed.sharding.update(mesh=mesh))
    return typed.update(manual_axis_type=typed.mat.update(varying=axes))
