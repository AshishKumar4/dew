"""Derivatives the engine derives (docs/design/algebra.md §1.3): a function's tangent taken from its meaning
as written (`spec`), never from the implementation that computes its value. JAX differentiates the meaning
(`jax.jvp`), the forward's own value read wherever that derivative reads the meaning's output
(`derivative`), and error-aware extraction (§1.5, `dew.algebra.error.choose`) chooses the form the derivative
runs in, so an accurate value's implementation (an error-free transform, a series, a range-safe split) never
has its own arithmetic differentiated."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend import core as jcore


def derivative(spec: Callable, primals: Sequence[jax.ShapeDtypeStruct]) -> tuple[jcore.ClosedJaxpr, int]:
    """`spec`'s tangent at `primals`' types as one program over `(*primals, *directions, *values)`, and the
    count of its tangents: JAX's derivative of the meaning (`jax.jvp`), each of the meaning's outputs' values
    an operand of its own (`values`, the forward's), read wherever the derivative reads that output, so a
    tangent stated through its output (an exponential's, a logistic's) reads the value the forward computed,
    as accurately as it computed it. Its outputs are the tangents, then the meaning's outputs as the program
    computes them, which extraction holds equal to the values (`error.choose`'s `equal`): a library rule that
    computes its primal again (a log-sum-exp's) reads the forward's value too."""
    from dew.nn import programs

    primals = tuple(primals)

    def jvp(*operands):
        count = len(primals)
        return jax.jvp(spec, operands[:count], operands[count:])

    closed = jax.make_jaxpr(jvp)(*primals, *primals)
    jaxpr = closed.jaxpr
    count = len(jaxpr.outvars) // 2
    produced, tangents = jaxpr.outvars[:count], jaxpr.outvars[count:]
    values = [jcore.Var(atom.aval) for atom in produced]
    swapped = {atom: value for atom, value in zip(produced, values, strict=True)
               if isinstance(atom, jcore.Var) and atom not in jaxpr.invars}
    # AD's sum of cotangent or tangent contributions (`add_any`) is an addition, as the language reads it.
    equations = [equation.replace(primitive=jax.lax.add_p if equation.primitive.name == "add_any"
                                  else equation.primitive,
                                  invars=[swapped.get(atom, atom) if isinstance(atom, jcore.Var) else atom
                                          for atom in equation.invars])
                 for equation in jaxpr.eqns]
    outvars = [swapped.get(atom, atom) if isinstance(atom, jcore.Var) else atom for atom in tangents]
    body = jaxpr.replace(invars=[*jaxpr.invars, *values], outvars=[*outvars, *produced], eqns=equations,
                         debug_info=jaxpr.debug_info.with_unknown_names())
    # Every call opened (a library function's own custom derivative's primal, a jit's body): the derivative
    # is one program of the language, which extraction reads and a generated module prints.
    body = programs.flattened(body)[0]
    live = programs.live(body.eqns, body.outvars)
    return closed.replace(jaxpr=programs.with_equations(body, live)), len(outvars)


def derived_function(spec: Callable, primals: Sequence[jax.ShapeDtypeStruct], *,
                     values: bool = False) -> Callable:
    """`derivative`'s program as a function of `(*primals, *directions, *values)`: its tangents (one array
    where `spec` returns one, else their tuple), or with `values` its whole result, the meaning's outputs
    after the tangents."""
    closed, count = derivative(spec, primals)

    def tangent(*operands):
        found = jax.core.eval_jaxpr(closed.jaxpr, closed.consts, *operands)
        if values:
            return tuple(found)
        return found[0] if count == 1 else tuple(found[:count])

    return tangent


def sliced(function: Callable, count: int) -> Callable:
    """`derived_function(..., values=True)`'s tangents alone (`count` of them), as a derived tangent runs."""
    def tangents(*operands):
        found = function(*operands)
        return found[0] if count == 1 else tuple(found[:count])

    return tangents


def true_tangent(meaning: Callable, count: int) -> Callable:
    """A derived tangent's float64 truth over `(*primals, *directions, *values)`: the meaning's own JAX
    derivative at the primals and directions as given (widened), its values unread."""
    def truth(*operands):
        leaves = jax.tree.leaves(jax.jvp(meaning, operands[:count], operands[count:2 * count])[1])
        return leaves[0] if len(leaves) == 1 else tuple(leaves)

    return truth


def drawn(meaning: Callable, draw: Callable, count: int, *, largest: bool = False) -> Callable:
    """A derived tangent's draw over `(*primals, *directions, *values)` from its primals' (`draw`): each
    direction standard normal at its primal's shape and dtype (`largest`: scaled to a sixteenth of its
    dtype's largest, as the every-order contract's edge draws them), each value the meaning's in float64
    rounded once to its dtype, as an accurate forward computes it."""
    def drawing(seed: int, operands):
        primals = tuple(draw(seed, operands[:count]))
        rng = np.random.default_rng([seed, 1])
        def scale(primal) -> float:
            return float(jnp.finfo(np.asarray(primal).dtype).max) / 16 if largest else 1.0

        directions = tuple(np.asarray(rng.standard_normal(np.shape(primal)) * scale(primal),
                                      np.asarray(primal).dtype) for primal in primals)
        with jax.enable_x64(new_val=True):
            wide = (jnp.asarray(primal).astype(jnp.float64) for primal in primals)
            values = jax.tree.leaves(meaning(*wide))
        values = tuple(np.asarray(value).astype(operand.dtype)
                       for value, operand in zip(values, operands[2 * count:], strict=True))
        return (*primals, *directions, *values)

    return drawing


def with_transpose(tangent_fn: Callable, primals: int, values: int) -> Callable:
    """`tangent_fn` (over `(*primals, *directions, *values)`, a direction a primal) beside its transpose,
    reverse mode's of it: over those operands and then a cotangent for each of its results,
    `(tangent, the directions' cotangents)`, as a gradient reads the rule (`jax.vjp` along the directions,
    the rule linear in them)."""
    def both(*operands):
        count = 2 * primals + values
        fixed, moving = operands[:primals], operands[primals:2 * primals]
        held, cotangents = operands[2 * primals:count], operands[count:]
        found = tangent_fn(*fixed, *moving, *held)
        _, pull = jax.vjp(lambda *d: tangent_fn(*fixed, *d, *held), *moving)
        return found, pull(tuple(cotangents) if isinstance(found, tuple) else cotangents[0])

    return both


def cotangents_drawn(draw: Callable, count: int) -> Callable:
    """`draw`'s operands and then `count` cotangents drawn standard normal at the last `count` operand
    types (`with_transpose`'s)."""
    def drawing(seed: int, operands):
        given = tuple(draw(seed, operands[:-count]))
        rng = np.random.default_rng([seed, 3])
        return (*given, *(np.asarray(rng.standard_normal(operand.shape), operand.dtype)
                          for operand in operands[-count:]))

    return drawing


GENERATED = "dew.algebra.tangent_cases_derived"
"""The generated module of every derived tangent's forms (`dew.algebra.tangent_cases`'s declarations)."""

TARGET = "sm90"
"""The target a derived tangent's forms are priced for: a form is chosen first by its error, from the float64
truth on its draws, which no target changes; the price orders only forms of equal error."""


def derived(primal: Callable, name: str | Callable[..., str], *, layout: str = "elementwise",
            axes: Callable[..., int | Sequence[int] | None] | None = None,
            nondiff_argnums: Sequence[int] = (), kind=None) -> Callable:
    """`primal` with the tangent the engine derived for it (`derived_rule`), declared
    (`dew.nn.derivatives.declared_tangent`) with its rule an `Algebra` span, which the program pass rewrites
    as any math, and its primal's span `kind` (`Protected` by default: an accurate primal's error-free
    transforms are kept as written)."""
    from dew.nn.derivatives import Algebra, Protected, contracted, declared_tangent

    def value(*arguments):
        return declared(*arguments)

    declared = contracted("test_every_derived_tangent_holds_every_order")(
        declared_tangent(Protected() if kind is None else kind, primal,
                         derived_rule(value, name, layout=layout, axes=axes),
                         nondiff_argnums=nondiff_argnums, rule_kind=Algebra()))
    return declared


def derived_rule(primal: Callable, name: str | Callable[..., str], *, layout: str = "elementwise",
                 axes: Callable[..., int | Sequence[int] | None] | None = None) -> Callable:
    """The tangent rule (`jax.custom_jvp.defjvp`'s, `(*fixed, primals, directions)`) the engine derived
    for `primal`, the declared function itself (its value read through its own declaration, so a second
    order differentiates the rule again, never the value's implementation, whose own derivative overflows
    where it does not: `1 / (1 + e^-x)` past `e^-x`'s range): `dew.algebra.tangent_cases`' declaration
    `name` (or `name(*fixed)`, of the values of the primal's static arguments), its value `primal`'s and its
    tangent the generated form (`GENERATED`) for the run's numerics (`policy`) over its operands laid out
    in `layout` (`tangent`), a rows layout reducing `axes(*fixed)` (the last axis where None)."""
    def rule(*arguments):
        *fixed, primals, directions = arguments
        value = primal(*fixed, *primals)
        named = name(*fixed) if callable(name) else name
        reduced = None if axes is None else axes(*fixed)
        return value, tangent(named, layout, primals, directions, value, axes=reduced)

    return rule


def tangent(name: str, layout: str, primals: Sequence, directions: Sequence, value, *,
            axes: int | Sequence[int] | None = -1):
    """The derived tangent `name`'s generated form at these primals, directions and forward value, its
    result in `value`'s structure and shape. Its form is generated at its layout's rank (`generate.LAYOUTS`)
    and mapped over every other axis (`jax.vmap`), so no operand is reshaped across an axis a mesh may split:
    elementwise, every operand broadcast to their common shape, the form at one axis; rows, the primals and
    directions with `axes` (every axis where None) moved last and those flattened into one, the form at
    `[rows, reduced]` over the kept axes' last, mapped over the rest, each value of the primals' shape laid
    alike and each other one (the reduction's, keeping its dims or not) at the kept axes alone."""
    import importlib

    from dew.algebra import _generated

    values, structure = jax.tree.flatten(value)
    forms = _generated.table(importlib.import_module(GENERATED), name)

    def form(*operands):
        found = _generated.call(forms, operands, policy(), TARGET)
        return (found,) if forms.single else tuple(found)

    if layout == "elementwise":
        shape = jnp.broadcast_shapes(*(jnp.shape(operand) for operand in (*primals, *values)))
        operands = [jnp.broadcast_to(operand, shape) for operand in (*primals, *directions, *values)]
        if not shape:
            found = form(*(jnp.reshape(operand, (1,)) for operand in operands))
            return jax.tree.unflatten(structure, [jnp.reshape(leaf, ()) for leaf in found])
        mapped = form
        for _ in shape[:-1]:
            mapped = jax.vmap(mapped)
        return jax.tree.unflatten(structure, list(mapped(*operands)))
    shape = jnp.broadcast_shapes(*(jnp.shape(operand) for operand in primals))
    rank = len(shape)
    reduced = tuple(range(rank)) if axes is None else tuple(
        axis % rank for axis in ((axes,) if isinstance(axes, int) else axes))
    kept = tuple(axis for axis in range(rank) if axis not in reduced)
    order = (*kept, *reduced)
    width = int(np.prod([shape[axis] for axis in reduced], dtype=int))

    def whole(operand) -> bool:
        return jnp.ndim(operand) == rank and jnp.shape(operand) == shape

    def laid(operand):
        # The reduced axes flattened into one, local to each mapped row; a reduction's value at the kept
        # axes alone, any kept dims of one dropped.
        if whole(operand):
            moved = jnp.transpose(operand, order)
            return jnp.reshape(moved, (*moved.shape[:len(kept)], width))
        return jnp.reshape(operand, tuple(shape[axis] for axis in kept))

    def rowed(*operands):
        # One leading row axis at least, as the form is generated (`[rows, reduced]`).
        return form(*(operand[None] for operand in operands))

    operands = [laid(jnp.broadcast_to(operand, shape)) for operand in (*primals, *directions)]
    operands += [laid(operand) for operand in values]
    mapped = (lambda *operands: tuple(leaf[0] for leaf in rowed(*operands))) if not kept else form
    for _ in kept[:-1]:
        mapped = jax.vmap(mapped)
    found = mapped(*operands)

    def back(leaf, of):
        if whole(of):
            moved = jnp.reshape(leaf, tuple(shape[axis] for axis in order))
            return jnp.transpose(moved, tuple(order.index(axis) for axis in range(rank)))
        return jnp.reshape(leaf, jnp.shape(of))

    return jax.tree.unflatten(structure, [back(leaf, of) for leaf, of in zip(found, values, strict=True)])


def policy() -> str:
    """The generated policy the run's numerics name (`generate.POLICIES`): the accurate forms' "accurate",
    the fast ones' "default"."""
    from dew.nn.kernels import generation

    return "accurate" if generation.numerics().forms == "accurate" else "default"
