"""How a program passes a value on unchanged, as the algebra's canonical path reads it (`dew.algebra.fusion`'s
`_canonical`, a launch's opened program) and its hooked reverse's walk does (`dew.algebra.hooked`): a reshape
flattening the rows a model holds in several axes into a matrix's (`rows_flattened`) or laying them back
(`rows_laid_back`, `row_view`), and a call of the identity fencing values (`fence`, `Fence`). Each is read
here once, so the two paths agree on what passes."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
from jax.extend import core as jcore

from dew.nn.derivative_kinds import marked_call_p
from dew.nn.programs import ordered_reshape, shape_of


def rows_flattened(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` flattens its one operand's rows, held in several axes, into a matrix's (a model's
    `[batch, sequence, features]` read as `[batch * sequence, features]`), its last axis kept."""
    if not ordered_reshape(equation):
        return False
    (source,), (made,) = equation.invars, equation.outvars
    shape = shape_of(source)
    return (isinstance(source, jcore.Var) and len(shape) > 2
            and shape_of(made) == (math.prod(shape[:-1]), shape[-1]))


def rows_laid_back(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` lays its one operand's rows back out in more axes alone, its last axis kept (a
    model's `[rows, features]` laid back as `[batch, sequence, features]`), never flattening them."""
    if not ordered_reshape(equation):
        return False
    (source,), (made,) = equation.invars, equation.outvars
    return (isinstance(source, jcore.Var) and shape_of(source)[-1:] == shape_of(made)[-1:]
            and len(shape_of(made)) > len(shape_of(source))
            and math.prod(shape_of(source)) == math.prod(shape_of(made)))


def row_view(equation: jcore.JaxprEqn, shape: tuple[int, ...]) -> tuple[int, ...] | None:
    """The shape a reshape (`equation`) of a rank-2 value of `shape` (`[rows, columns]`) lays it in where it
    views its rows alone (`rows_laid_back`: their count split into the leading dimensions, the columns kept,
    a flattened product's `[batch * sequence, hidden]` read back as `[batch, sequence, hidden]`); None for any
    other reshape or value."""
    if len(shape) != 2 or not rows_laid_back(equation) or shape_of(equation.invars[0]) != shape:
        return None
    return shape_of(equation.outvars[0])


class Fence(NamedTuple):
    """A call of the identity (`fence`): the equation, each result's operand place (`places`) and whether it
    leaves through the call's barrier (`fenced`, by the result's position: a result forwarding its operand as
    it is beside a fenced one of the same is not), and the places of every operand the barrier fences, in its
    order (`held`: an input's cotangent leaving only with its parameters' formed,
    `derivatives.formed_together`'s reverse), none where it fences none."""

    equation: jcore.JaxprEqn
    places: tuple[int, ...]
    fenced: tuple[bool, ...]
    held: tuple[int, ...]

    def operand(self, var: jcore.Var):
        """The operand the call returns as its result `var`."""
        return self.equation.invars[self.places[self.equation.outvars.index(var)]]

    def fenced_at(self, var: jcore.Var) -> bool:
        """Whether the call's result `var` leaves through its barrier."""
        return self.fenced[self.equation.outvars.index(var)]

    def passing(self, made: set) -> dict[jcore.Var, int]:
        """Each of the call's results returning a value of `made`, with that operand's place."""
        return {var: place for var, place in zip(self.equation.outvars, self.places, strict=True)
                if isinstance(self.equation.invars[place], jcore.Var) and self.equation.invars[place] in made}


def fence(equation: jcore.JaxprEqn) -> Fence | None:
    """`equation` as a call of the identity (`Fence`): a marked span whose body returns each result an operand
    as it is or through one `jax.lax.optimization_barrier` over its operands (`derivatives.formed_together`'s
    reverse, its kind's statement dropped, `derivative_kinds.undeclared`); None for any other."""
    from dew.algebra.fusion import called

    body = called(equation) if equation.primitive is marked_call_p else None
    if body is None or body.constvars or len(body.eqns) > 1 or len(body.invars) != len(equation.invars):
        return None
    operands = {var: place for place, var in enumerate(body.invars)}
    barrier = body.eqns[0] if body.eqns else None
    if barrier is not None and (barrier.primitive is not jax.lax.optimization_barrier_p or not all(
            isinstance(var, jcore.Var) and var in operands for var in barrier.invars)):
        return None
    pairs = () if barrier is None else zip(barrier.outvars, barrier.invars, strict=True)
    through = {out: operand for out, operand in pairs if isinstance(operand, jcore.Var)}
    places = [operands.get(through.get(var, var)) if isinstance(var, jcore.Var) else None
              for var in body.outvars]
    if any(place is None for place in places):
        return None
    held = () if barrier is None else tuple(operands[var] for var in barrier.invars
                                            if isinstance(var, jcore.Var))
    return Fence(equation, tuple(place for place in places if place is not None),
                 tuple(var in through for var in body.outvars), held)
