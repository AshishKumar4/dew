"""2^x in a kernel body on two units at once (`exp2_split`): a tile's columns split between the
special-function units' approximate exponential and the fp32 lanes' emulation of it (`emulated_exp2`,
FlashAttention 4's mix of MUFU.EX2 with a cubic on the FMA pipe), the split derived from the target's rates
and the step's other work (`emulated_columns`), so a softmax or a gate bound by its exponentials moves part of
them onto the lanes.

Fast defaults only: an accurate form keeps its exact exponential."""

import functools

import jax
import jax.numpy as jnp
from jax import lax
from jax.extend import core as jcore

from dew.nn.kernels import targets
from dew.nn.kernels.templates import cost, operation_work

POLY_EX2 = (1.0, 0.695146143436431884765625, 0.227564394474029541015625, 0.077119089663028717041015625)
"""2^f on [0, 1] as a cubic in f, lowest power first: Sollya's `fpminimax(2^x, 3, [|single...|], [0;1],
relative)` with its constant term 1 (flash-attention's flash_attn/cute/utils.py `POLY_EX2`), whose
relative error, beside its fp32 evaluation's, stays within an fp16 rounding: a softmax's weights, which its
products read in 16 bits, as the hardware's exponential leaves them."""

_LOWEST, _HIGHEST = -127.0, 128.0
"""The exponents 2^x is clamped to before its integer part is read: 2^-127's biased exponent of 0 scales to
an exact 0 (the hardware's exponential flushes there, `ex2.approx.ftz`), and 2^128's 255 to infinity."""


def emulated_exp2(x: jax.Array) -> jax.Array:
    """2^x on the fp32 lanes alone: its integer part placed in an fp32's exponent bits, times `POLY_EX2` at
    its fraction, evaluated by Horner's rule (three fused multiply-adds); 0 at -127 and below, -inf among
    them, and infinity at 128 and above, as the hardware's approximate exponential gives."""
    clamped = lax.clamp(jnp.float32(_LOWEST), x.astype(jnp.float32), jnp.float32(_HIGHEST))
    whole = lax.floor(clamped)
    fraction = clamped - whole
    polynomial = jnp.float32(POLY_EX2[3])
    for coefficient in reversed(POLY_EX2[:3]):
        polynomial = polynomial * fraction + jnp.float32(coefficient)
    biased = lax.convert_element_type(whole, jnp.int32) + jnp.int32(127)
    scale = lax.bitcast_convert_type(lax.shift_left(biased, jnp.int32(23)), jnp.float32)
    return scale * polynomial


def exp2_split(x: jax.Array, *, emulated: int) -> jax.Array:
    """2^x of a tile `x` (an fp32 `[rows, columns]` value in a kernel's registers), its last `emulated`
    columns on the fp32 lanes (`emulated_exp2`) and the rest on the special-function units (`jnp.exp2`, the
    approximate exponential a kernel compiled with `approx_math` issues): `emulated_columns` derives the
    split."""
    columns = x.shape[-1]
    if emulated <= 0:
        return jnp.exp2(x)
    if emulated >= columns:
        return emulated_exp2(x)
    kept = columns - emulated
    return jnp.concatenate([jnp.exp2(x[..., :kept]), emulated_exp2(x[..., kept:])], axis=-1)


def emulated_columns(target: targets.GpuTarget, columns: int, *, other: cost.Work, unit: int) -> int:
    """The columns of a `columns`-wide tile whose exponentials `exp2_split` emulates on `target`: the multiple
    of `unit` (a layout's column group) at which a tile row's busiest unit is busy least, each column's
    exponential either the special-function units' (`operation_work.APPROXIMATE_FORMS`) or its emulation's own
    instructions (`emulated_exp2`, priced as the counter prices any kernel's), beside `other`, the step's
    other work an element; the fewest where several tie, 0 where the special-function units bound nothing
    or the target states no rate for them."""
    rates = cost.rates(target, device=False)
    if rates.special is None or columns < unit:
        return 0
    special, lanes = operation_work.APPROXIMATE_FORMS[lax.exp2_p], _emulation_work(target)

    def busiest(emulated: int) -> float:
        row = (cost.repeated(special, columns - emulated) + cost.repeated(lanes, emulated)
               + cost.repeated(other, columns))
        return max(cost.units(row, rates)[0])

    splits = range(0, columns - columns % unit + 1, unit)
    return min(splits, key=lambda emulated: (busiest(emulated), emulated))


def _emulation_work(target: targets.GpuTarget) -> cost.Work:
    """One element's `emulated_exp2` as a kernel issues it on `target`: its traced equations each priced by
    the one rule the counter prices a kernel's by (`operation_work.operation_work`)."""
    return sum((operation_work.operation_work(equation.primitive, [each.aval for each in equation.invars],
                                              [each.aval for each in equation.outvars], equation.params,
                                              target, forms=operation_work.APPROXIMATE_FORMS)
                for equation in _emulation().eqns), cost.Work())


@functools.cache
def _emulation() -> jcore.Jaxpr:
    """`emulated_exp2` of one element, traced once a process."""
    return jax.make_jaxpr(emulated_exp2)(jax.ShapeDtypeStruct((1,), jnp.float32)).jaxpr
