"""2^x in a kernel body on two units at once (`exp2_split`): a tile's columns split between the
special-function units' approximate exponential and the fp32 lanes' emulation of it (`emulated_exp2`,
FlashAttention 4's mix of MUFU.EX2 with a cubic on the FMA pipe), the split derived from the target's rates
and the step's other work (`emulated_columns`), so a softmax or a gate bound by its exponentials moves part of
them onto the lanes.

Fast defaults only: an accurate form keeps its exact exponential."""

import functools
import operator
from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import lax
from jax._src.pallas import mpmd
from jax._src.pallas.mosaic_gpu import core as gpu_core
from jax.extend import core as jcore

from dew._rime import facts as cost, op_work as operation_work
from dew.nn import programs
from dew.nn.kernels import generation, targets
from dew.nn.kernels.templates import emission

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
    """One element's `emulated_exp2` as a kernel issues it on `target`, counted as the counter counts a
    kernel's body (`emission.emitted`): each product feeding one add fused with it, as ptxas fuses Horner's
    steps into FMAs."""
    with generation.as_target(target):
        return emission.emitted(_emulation(), 1, None, forms=operation_work.APPROXIMATE_FORMS).fixed


@functools.cache
def _emulation() -> jcore.Jaxpr:
    """`emulated_exp2` of one element, traced once a process."""
    return jax.make_jaxpr(emulated_exp2)(jax.ShapeDtypeStruct((1,), jnp.float32)).jaxpr


def split_exponentials(jaxpr: jcore.Jaxpr, emulated: Callable[[int], int]) -> jcore.Jaxpr:
    """`jaxpr` (a kernel's body) with each exponential of an fp32 tile, in it or in any program it runs (a
    loop's, a branch's), split as `exp2_split` splits it, `emulated(columns)` of a tile's `columns` emulated,
    in place of the exponential a form it was traced from binds directly (the derived softmax's); `jaxpr`
    itself where no exponential is split."""

    def equations(eqn):
        aval = eqn.invars[0].aval if eqn.primitive is lax.exp2_p else None
        if aval is None or aval.dtype != jnp.float32 or aval.ndim != 2:
            return [eqn]
        if (columns := emulated(aval.shape[-1])) <= 0:
            return [eqn]
        split = jax.make_jaxpr(functools.partial(exp2_split, emulated=columns))(
            jax.ShapeDtypeStruct(aval.shape, aval.dtype))
        made, (exponential,) = programs.inlined(split.jaxpr, eqn.invars, split.consts)
        # The split's exponential is the bound one's own variable, which the body reads on.
        return [each.replace(outvars=eqn.outvars) if exponential in each.outvars else each for each in made]

    def program(inner: jcore.Jaxpr) -> jcore.Jaxpr:
        eqns = []
        for eqn in inner.eqns:
            if not programs.opaque(eqn):
                params = programs.with_bodies(eqn.params, program)
                if any(params[name] is not value for name, value in eqn.params.items()):
                    eqn = programs.with_bodies_of(eqn, params)
            eqns.extend(equations(eqn))
        return inner if len(eqns) == len(inner.eqns) and all(map(operator.is_, eqns, inner.eqns)) else (
            programs.with_equations(inner, eqns))

    return program(jaxpr)


class Emulation(NamedTuple):
    """A launch's split of its exponentials (`split_launch`'s arguments, `mosaic.kernel`'s `emulated`): at
    whole groups of `unit` columns, as many as its step derives with its warpgroups' classes `alike`
    (`derived_split`), which its launch states whether or not its cost states its walk (a spans call's)."""

    unit: int
    alike: tuple[tuple[int, ...], ...] | None = None


def split_launch(launch, unit: int, alike: tuple[tuple[int, ...], ...] | None = None):
    """`launch` (a built kernel's call) binding its kernel with the exponentials of its body's tiles split
    (`split_exponentials`) at whole groups of `unit` columns, as many as its own step derives
    (`derived_split`, its warpgroups' classes `alike`, `Emulation`'s): the call
    traced once at its operands, as binding it traces its body, and its kernel bound with that body
    rewritten, no part of it traced again (a body's products and arrivals issued once, its Python state
    touched once); `launch` itself where `unit` is 0. `mosaic.kernel` builds every launch through it, so a
    derived form's own exponential splits where no call site reaches it."""
    from dew.nn.kernels.templates import launch_names

    if unit <= 0:
        return launch

    def bodies_split(eqn):
        if (eqn.primitive not in programs.NATIVE_KERNELS
                or (emulated := derived_split(eqn, unit, alike)) is None):
            return None
        return eqn.replace(params=programs.with_bodies(
            eqn.params, functools.partial(split_exponentials, emulated=emulated)))

    @functools.wraps(launch)
    def split(*operands):
        closed, shape = jax.make_jaxpr(launch, return_shape=True)(*operands)
        rewritten = type(closed)(launch_names.rewrite_calls(closed.jaxpr, bodies_split), closed.consts)
        return jax.tree.unflatten(jax.tree.structure(shape), jcore.jaxpr_as_fun(rewritten)(
            *jax.tree.leaves(operands)))

    return split


def derived_split(kernel, unit: int, alike: tuple[tuple[int, ...], ...] | None = None
                  ) -> Callable[[int], int] | None:
    """The columns of a `columns`-wide fp32 tile's exponential in `kernel`'s body (a kernel equation) that
    `exp2_split` emulates (`emulated_columns`, at multiples of `unit`) beside the other work its walk's step
    does an exponential: one of its stated steps as the counter counts it (`emission.emitted_of`), each
    warpgroup's step at its share of them (`_shares`: a class of `alike` warpgroups walks the steps between
    them, two consumers each walking its own query tile half of them, and their issuer, marking each
    consumer's step, every one), its exponentials' special-function work aside, over those exponentials. None
    where its step takes no exponential (a walk of its peaks alone), or where it runs over a mesh of warps,
    which the counter reads only nested in a kernel's: either body splits nothing. A function of the body,
    its classes and the target alone, as the kernel's name and identity are."""
    if kernel.primitive is mpmd.mpmd_map_p and isinstance(kernel.params["meshes"][0], gpu_core.WarpMesh):
        return None
    target = generation.gpu_target()
    counted = emission.emitted_of(kernel, cost.Stated(steps=1.0, alike=alike),
                                  forms=operation_work.APPROXIMATE_FORMS)
    step = sum((cost.repeated(work, share) for work, share in zip(counted.stepped, _shares(counted, alike),
                                                                    strict=True) if work is not None),
               cost.Work())
    if not step.exponentials:
        return None
    other = cost.repeated(step.replace(exponentials=0.0), 1.0 / step.exponentials)
    # Its every step's tile of a width (a peeled, a paired and a last step's alike) derived once.
    return functools.cache(functools.partial(emulated_columns, target, other=other, unit=unit))


def _shares(counted, alike: tuple[tuple[int, ...], ...] | None) -> tuple[float, ...]:
    """Each of `counted`'s places' share of its launch's stated steps (`derived_split`): a place of a class
    of `alike` (`cost.Stated.alike`) walks one of every as many steps as its class has places, the steps its
    launch states each's own walk (`TileWalk.holders`); any other place every step."""
    sizes = {at: len(group) for group in alike or () for at in group}
    return tuple(1.0 / sizes.get(at, 1) for at in range(len(counted.roles)))
