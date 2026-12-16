"""A launch's pullback whose first result's consumers the algebra pass writes into the launch's own hook
(`dew.nn.derivatives.Realization.hooked`, `KernelGlue.hooked`): where the program lowers as rewritten, a
pullback span stating its call with a hook takes the entrywise equations of its first result's shape after it
(a norm's dx, the streams' cotangent sum and casts after it: the custom-call boundaries' largest row, each a
fusion of its own reading dx back) as that hook, applied before the launch stores its result, each value
they read beside dx a side of it by the dimensions of dx it spans (a broadcast's operand by its dimensions,
any other by all of them), each value they make that the program reads stored in its own dtype; the span's
other results as its pullback returns them. A hook the launch cannot lay keeps the program as written."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import NamedTuple

import jax
from jax._src import core as jax_core
from jax.extend import core as jcore

from dew.algebra import forms
from dew.algebra.fusion import LOWERED_AS_REWRITTEN, Index, Written, stages_bound
from dew.nn.derivative_kinds import KernelGlue
from dew.nn.programs import entrywise, shape_of

LIVE = 3
"""The place among a pullback's arguments of its live leaves (`pulled(saved, operands, cotangent, live)`),
a static of its span (the binder's `nondiff_argnums`), which its call's layout reinserts."""


class _Side(NamedTuple):
    """A value a hook reads beside the launch's result: the array handed to the launch (`value`), the
    dimensions of the result it spans (`dims`), and the value the program's equations read (`read`: the
    broadcast's result where `value` is its operand, else `value`)."""

    value: jcore.Var
    dims: tuple[int, ...]
    read: jcore.Var


def written(index: Index, held: set[int], base) -> list[Written]:
    """Each pullback span of `index`'s body stating its call with a hook (`KernelGlue.hooked`), none of its
    equations `held`, its first result's consumers in its hook (`_hooked`), where the program lowers as
    rewritten (`LOWERED_AS_REWRITTEN`: the hook's call states no derivative of its own) and the launch lays
    the hook (`fusion._held_trace`, a `KernelRefused` keeping the program as written)."""
    from dew.algebra import fusion
    from dew.nn.kernels.selection import KernelRefused

    if not LOWERED_AS_REWRITTEN.get():
        return []
    found = []
    for place in range(len(index.jaxpr.eqns)):
        if place in held or (region := _hooked(index, place, held)) is None:
            continue
        try:
            fusion._held_trace(region, base)
        except KernelRefused:
            continue
        held.update(region.places)
        found.append(region)
    return found


def anchored(jaxpr: jcore.Jaxpr) -> bool:
    """Whether `jaxpr`'s body runs a pullback stating its call with a hook (`_pullback`) where the program
    lowers as rewritten: a body the pass weighs though it binds no product (`fusion.fused_program`)."""
    from dew.algebra import fusion

    return LOWERED_AS_REWRITTEN.get() and any(
        equation.primitive in fusion._RULED and _pullback(equation) is not None for equation in jaxpr.eqns)


class _Pullback(NamedTuple):
    """A pullback span stating its call with a hook, as an equation of a body runs it (`_pullback`): its kind,
    the operands the equation hands it and the place of each among the arrays its span was bound over
    (`given`: dead-code elimination drops one its body never reads, `KernelGlue.read`), the equation's result
    that is its first (`first`), and the place among its function's results of each other result of the
    equation (`rest`, in their order)."""

    kind: KernelGlue
    operands: tuple[jcore.Var, ...]
    given: tuple[int, ...]
    first: jcore.Var
    rest: tuple[tuple[jcore.Var, int], ...]


def _pullback(equation: jcore.JaxprEqn) -> _Pullback | None:
    """`equation` as a pullback span stating its call with a hook (`_Pullback`): the span itself, or reached
    through its rule's own calls (`fusion._declared_launch`), over the operands it was declared over or those
    of them it still reads (`KernelGlue.read`), its first result among the equation's; None otherwise."""
    from dew.algebra import fusion

    found = fusion._declared_launch(equation)
    if found is None:
        return None
    span, operands, places = found
    kind = span.params["kind"]
    if not isinstance(kind, KernelGlue) or kind.hooked is None or kind.layout is None:
        return None
    variables = tuple(var for var in operands if isinstance(var, jcore.Var))
    given = tuple(range(len(kind.operands))) if kind.read is None else kind.read
    if (len(given) != len(operands) or len(variables) != len(operands)
            or not all(jax_core.typematch(forms.aval(var), kind.operands[place])
                       for var, place in zip(variables, given, strict=True))):
        return None
    if LIVE not in dict(kind.statics):
        raise ValueError("a hooked pullback's live leaves are its span's static argument (nondiff_argnums "
                         f"({LIVE},)), which its call's layout reinserts; its span holds them as an operand")
    kept = tuple(range(len(span.outvars))) if kind.kept is None else kind.kept
    placed = [(var, kept[place]) for var, place in zip(equation.outvars, places, strict=True)]
    first = [var for var, place in placed if place == 0]
    if len(first) != 1:
        return None
    return _Pullback(kind, variables, given, first[0],
                     tuple((var, place) for var, place in placed if place != 0))


def _hooked(index: Index, place: int, held: set[int]) -> Written | None:
    """The region of the pullback at `place` (`_pullback`) and its first result's consumers (`written`):
    each equation after it, entrywise, of that result's shape, reading it or a value the region made and
    otherwise a literal, a value of its shape or a broadcast of a lower one (`_Side`); None where none is."""
    jaxpr = index.jaxpr
    pullback = _pullback(jaxpr.eqns[place])
    if pullback is None:
        return None
    first = pullback.first
    shape = shape_of(first)
    # The span's other results, which its launch makes only as it stores the hook's: none a side of it.
    others = {var for var, _ in pullback.rest}
    made, chain, sides = {first}, [], {}
    for at in range(place + 1, len(jaxpr.eqns)):
        equation = jaxpr.eqns[at]
        if at in held or not any(isinstance(var, jcore.Var) and var in made for var in equation.invars):
            continue
        read = [None if var in others else _side(index, var, shape) for var in equation.invars
                if isinstance(var, jcore.Var) and var not in made]
        laid = [side for side in read if side is not None]
        if (not entrywise(equation.primitive) or equation.effects or len(laid) != len(read)
                or any(shape_of(var) != shape for var in equation.outvars)):
            continue
        sides.update((side.read, side) for side in laid)
        chain.append(at)
        made.update(equation.outvars)
    if not chain:
        return None
    places = (place, *chain)
    outputs = tuple(var for var in (first, *(out for at in chain for out in jaxpr.eqns[at].outvars))
                    if var in index.escaping or not index.readers.get(var, set()) <= set(places))
    rest = tuple(var for var, _ in pullback.rest)
    readers = [reader for var in (*outputs, *rest) for reader in index.readers.get(var, ())
               if reader not in places]
    sided = tuple(sides.values())
    # The equation's operands its span no longer reads (a rule's call around a pruned span hands it them):
    # read by the region's equation, handed to its call, which reads none of them.
    handed = set(pullback.operands)
    unread = tuple(dict.fromkeys(var for var in jaxpr.eqns[place].invars
                                 if isinstance(var, jcore.Var) and var not in handed))
    inputs = (*pullback.operands, *unread, *(side.value for side in sided))
    # Written where its every input is made and before any reader of what it makes outside it.
    at = max([place, *(index.producer[var] + 1 for var in inputs if var in index.producer)])
    if not outputs or any(reader < at for reader in readers):
        return None
    call = functools.partial(_call, pullback.kind, tuple(jaxpr.eqns[at] for at in chain), first, sided,
                             outputs, tuple(place for _, place in pullback.rest), pullback.given, len(unread))
    # Its identity: the region over the values its equations read (a side's as the program reads it, its
    # broadcast's result), each side's array and the dimensions of the result it spans, and the span's own
    # operands' places among those it was bound over.
    bounded = (*pullback.operands, *unread, *(side.read for side in sided))
    key = ("hooked", pullback.kind.hooked, pullback.given,
           tuple((forms.aval(side.value), side.dims) for side in sided),
           index.structure(bounded, places, (*outputs, *rest)))
    return Written(places, inputs, (*outputs, *rest), at, call, key)


def _side(index: Index, var: jcore.Var, shape: tuple[int, ...]) -> _Side | None:
    """`var`, a value a consumer of a pullback's result reads beside it, as a side of the hook (`_Side`): a
    broadcast's operand by the dimensions it spans (`_spanned`), the broadcast of the result's shape or of
    unit dimensions the consumer spreads (`g[..., None]` read by a product with the result), a value of the
    result's shape by all of them; None for any other (a scalar, which no launch lays as a side, or a unit
    dimension a side would hold along one of the result's that is not)."""
    held = shape_of(var)
    if len(held) != len(shape) or any(size not in {1, whole}
                                      for size, whole in zip(held, shape, strict=True)):
        return None
    equation = _made_by(index, var, jax.lax.broadcast_in_dim_p)
    if equation is None or not isinstance(operand := equation.invars[0], jcore.Var) or not shape_of(operand):
        return _Side(var, tuple(range(len(shape))), var) if held == shape else None
    value, dims = _spanned(index, operand, tuple(equation.params["broadcast_dimensions"]), shape)
    if any(size == 1 and shape[dim] != 1 for size, dim in zip(shape_of(value), dims, strict=True)):
        return None
    return _Side(value, dims, var)


def _spanned(index: Index, operand: jcore.Var, dims: tuple[int, ...], shape: tuple[int, ...]
             ) -> tuple[jcore.Var, tuple[int, ...]]:
    """A broadcast's `operand` and the dimensions `dims` of `shape` it spans, its unit dimensions a
    broadcast spreads dropped where it was made from a value without them (a gate's `[t, h]` taken as
    `[t, h, 1]`, `g[..., None]`): that value and the dimensions it spans, as a launch lays a side; the
    operand as it is otherwise."""
    held = shape_of(operand)
    kept = tuple(place for place, (size, dim) in enumerate(zip(held, dims, strict=True))
                 if size != 1 or shape[dim] == 1)
    made = _made_by(index, operand, jax.lax.broadcast_in_dim_p) or _made_by(index, operand, jax.lax.reshape_p)
    source = None if made is None else made.invars[0]
    if (len(kept) == len(held) or not isinstance(source, jcore.Var)
            or shape_of(source) != tuple(held[place] for place in kept)):
        return operand, dims
    return source, tuple(dims[place] for place in kept)


def _made_by(index: Index, var: jcore.Var, primitive) -> jcore.JaxprEqn | None:
    """The equation of `primitive` making `var` in `index`'s body, None where another makes it or none."""
    place = index.producer.get(var)
    equation = None if place is None else index.jaxpr.eqns[place]
    return equation if equation is not None and equation.primitive is primitive else None


def _call(kind: KernelGlue, chain: Sequence[jcore.JaxprEqn], first: jcore.Var, sides: Sequence[_Side],
          outputs: Sequence[jcore.Var], kept: Sequence[int], given: Sequence[int], unread: int, *values):
    """The span's pullback with its hook (`KernelGlue.hooked`): the hook the chain's equations bound over a
    tile of the result rounded to its own dtype as the program stores it, and of each side spread over it
    (`fusion.stages_bound`), its outputs `outputs` in their dtypes; then the span's other kept results. Over
    the arrays its span was bound over, each it no longer reads (`given`, `KernelGlue.read`) a zero of its
    type: its body never read it, its hooked call takes its type alone (a reverse typed as its operand); the
    `unread` operands its equation handed it after them, none read."""
    from jax._src import ad_util

    from dew.nn.kernels.templates.hooks import Hook, Side

    def hook(tile, *tiles):
        bound = stages_bound(chain, {first: tile.astype(forms.aval(first).dtype),
                                     **{side.read: each for side, each in zip(sides, tiles, strict=True)}},
                             tile.shape)
        return tuple(bound[var] for var in outputs)

    stored = tuple(str(forms.aval(var).dtype) for var in outputs)
    read = dict(zip(given, values[:len(given)], strict=True))
    arrays = [read[place] if place in read else ad_util.zeros_like_aval(aval)
              for place, aval in enumerate(kind.operands)]
    laid = Hook(hook, tuple(Side(value, side.dims)
                            for value, side in zip(values[len(given) + unread:], sides, strict=True)))
    hooked, layout = kind.hooked, kind.layout
    if hooked is None or layout is None:
        raise ValueError("a hooked region's span states its call with a hook and its layout (`_pullback`)")
    fused, rest = layout(functools.partial(hooked, hook=laid, stored_as=stored), *arrays)
    return (*fused, *(rest[place - 1] for place in kept))
