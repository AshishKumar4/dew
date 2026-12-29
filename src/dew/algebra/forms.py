"""What every derivation shares (`scan`, `coupled_scan`, `carry`): the forms a scan derives (`Derived`), its
refusal (`Refused`), the reading of a declaration's jaxpr (what a value reads, an equation's evaluation, a
value's array type) and a declaration traced with Dew's products as one each (`inlined`). An extracted form's
value is `dew.algebra.walks`' (`evaluator`)."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax.core import ShapedArray
from jax.extend import core as jcore

from dew import _cache
from dew.nn import programs
from dew.nn.derivative_kinds import stated_operation

PLACEMENTS = (jcore.primitives.reshard_p, jax.lax.sharding_constraint_p)
"""Placement operations preserve the operand values a walk evaluates."""


class Derived(NamedTuple):
    """A scan's forms (`scan.derive_scan`, `coupled_scan.derive_coupled`): `init(shapes)` the empty state for
    operands of `shapes` (by name, their walked axis a chunk's), `prepare(tiles)` a chunk's values that read
    no state, which a walk computes for every chunk at once, `step(state, prepared)` `(state, kept)`, the
    state after the chunk and what it solved that its outputs read again (a coupled pair's inputs; a single
    state's None), `merge(a, b, operands)` two states of disjoint walks joined, `finish(state, operands)` the
    outputs the walk reduces, `mapped(prepared, state, kept)` the chunk's outputs from the state entering it
    and that `kept`, each form None in the other's outputs' places, and `report` what the derivation
    decoupled and its rounding class. A walk solves each chunk once. `backward(tiles, state, d_state,
    d_outputs)` is a chunk's adjoint: the cotangent of the state entering it and of each of its operands, from
    the state entering it and the cotangents of the state leaving it and of its outputs, the derivative of its
    `replay(tiles, h)`, the chunk walked token by token from the state `h` entering it: its outputs and the
    state leaving it, which forward mode differentiates too."""

    init: Callable
    step: Callable
    merge: Callable
    finish: Callable
    mapped: Callable
    report: Mapping
    backward: Callable | None = None
    prepare: Callable = lambda tiles: tiles
    replay: Callable | None = None


class Program(Protocol):
    """A traced program: its jaxpr and the constants its constant variables take (a closed jaxpr,
    `jax.make_jaxpr`'s)."""

    @property
    def jaxpr(self) -> jcore.Jaxpr: ...

    @property
    def consts(self) -> Sequence: ...


class Refused(ValueError):
    """A declaration the derivation cannot express as monoids along its walked axis, and why."""


def scalar_case_batch(function: Callable, size: int, batched, *operands):
    """Front one batch axis so the dispatch can choose a single scalar branch for all its rows."""
    def front(value, mapped):
        return value if mapped else jnp.broadcast_to(value, (size, *value.shape))

    placed = jax.tree.map(front, operands, tuple(batched))
    chosen = function(*placed)
    return chosen, jax.tree.map(lambda _: True, chosen)


def lazily(closed, values: Sequence) -> Callable[[jcore.Var], jax.Array]:
    """A reader of `closed`'s values over its inputs' `values`: a value's first read evaluates, in order, the
    equations it reads (`programs.read_by`) that no earlier read evaluated, each bound by `programs.bound`."""
    env = dict(zip(closed.jaxpr.constvars, closed.consts, strict=True))
    env.update(zip(closed.jaxpr.invars, values, strict=True))

    def read(atom):
        return atom.val if isinstance(atom, jcore.Literal) else env[atom]

    def value(var: jcore.Var) -> jax.Array:
        if var not in env:
            needed = programs.read_by(closed.jaxpr.eqns, {var})
            for equation in closed.jaxpr.eqns:
                if (any(out in needed for out in equation.outvars)
                        and not all(out in env for out in equation.outvars)):
                    made = programs.bound(equation, [read(atom) for atom in equation.invars])
                    env.update(zip(equation.outvars, made, strict=True))
        return env[var]

    return value


def aval(atom) -> ShapedArray:
    """An atom's array type: every value of the language's equations has one."""
    if not isinstance(atom.aval, ShapedArray):
        raise Refused(f"a value of no array type ({atom.aval}) in the declaration")
    return atom.aval


def inlined(function: Callable) -> Callable:
    """`function` with each choice by the platform a program lowers for (`lax.platform_dependent`, a `cond` on
    a `platform_index`: Dew's products under a wide arithmetic) traced as its default branch, each call of a
    jitted function traced inline (Dew's product under a wide CPU arithmetic is a jitted choice), so its
    product enters the e-graph as one whatever the platform, and each placement on a mesh as its operand
    (a sharding constraint in a declaration traced under a mesh: a tile is placed already); a form
    evaluates products as Dew's (`evaluated`)."""
    def run(*values):
        with _cache.INLINE_DEFAULT(new_value=True):
            closed = jax.make_jaxpr(function)(*values)
        outputs = evaluated_inline(closed.jaxpr, closed.consts, values)
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    return run


def _platform_default(equation: jcore.JaxprEqn,
                      producers: Mapping[jcore.Var, jcore.JaxprEqn]) -> jcore.Jaxpr | None:
    """The branch a choice by the platform a program lowers for (`lax.platform_dependent`: a `cond` on a
    `platform_index`, `producers` mapping each value to its equation) takes on a platform it names no branch
    for, its default; None for any other equation, or a choice without one. Read so in Dew's own programs
    alone (a form's walk, a declaration recognition traces), where each choice computes one function on every
    branch, which differ in rounding, order or implementation alone: a depthwise convolution's Triton or lax
    form (dew.nn.conv), a TPU's barrier or none, a CPU's float64 sums and exact bf16 products
    (dew.nn.precision), the same bf16 bits through a CUDA cast, an S5 scan scanned or chunked (dew.nn.ssm),
    and a kernel or its portable fallback (dew.nn.kernels.gemm). A program's own choices may compute
    different functions, and stay as written."""
    if equation.primitive is not jax.lax.cond_p or not equation.invars:
        return None
    index = equation.invars[0]
    chooser = producers.get(index) if isinstance(index, jcore.Var) else None
    if chooser is None or chooser.primitive is not jcore.primitives.platform_index_p:
        return None
    platforms = chooser.params["platforms"]
    return programs.branches(equation)[platforms.index(None)] if None in platforms else None


def evaluated_inline(jaxpr: jcore.Jaxpr, consts, values) -> list:
    """`jaxpr`'s outputs over `values`, each platform choice its default branch's (`inlined`) and each
    placement its operand (`PLACEMENTS`)."""
    producers = {out: equation for equation in jaxpr.eqns for out in equation.outvars}

    def inline(equation: jcore.JaxprEqn, operands: list) -> Sequence:
        if (default := _platform_default(equation, producers)) is not None:
            return evaluated_inline(default.jaxpr, default.consts, operands[1:])
        if stated_operation(equation) is not None:
            # A span stating the operation it computes, bound as itself: its values Dew's arithmetic.
            return programs.bound(equation, operands)
        if (called := programs.called(equation)) is not None:
            # A call's program (`dew.nn.programs.called`), its constants with it.
            return evaluated_inline(called.jaxpr, called.consts, operands)
        if equation.primitive in PLACEMENTS:
            # Its values its operands': a tile a walk reads is placed already.
            return operands
        return programs.bound(equation, operands)

    return programs.interpreted(jaxpr, consts, values, inline)


