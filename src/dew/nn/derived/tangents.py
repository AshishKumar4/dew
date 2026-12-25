"""Derivatives the engine derives (docs/design/algebra.md §1.3): a function's tangent taken from its meaning
as written (`spec`), never from the implementation that computes its value. JAX differentiates the meaning
(`jax.jvp`), the forward's own value read wherever that derivative reads the meaning's output (`derivative`),
and error-aware extraction (§1.5, `tools.algebra.error.choose`) chooses the form the derivative runs in, so an
accurate value's implementation (an error-free transform, a series, a range-safe split) never has its own
arithmetic differentiated."""

from __future__ import annotations

import contextlib
import contextvars
import functools
from collections.abc import Callable, Iterator, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import ad_util, core
from jax.extend import core as jcore

from dew import _cache
from dew.nn.derived import _generated


def derivative(spec: Callable, primals: Sequence[jax.ShapeDtypeStruct], *,
               coefficients: bool = False) -> tuple[core.Jaxpr, int]:
    """`spec`'s tangent at `primals`' types as one program over `(*primals, *directions, *values)`, and the
    count of its tangents: JAX's derivative of the meaning (`jax.jvp`), each of the meaning's outputs' values
    an operand of its own (`values`, the forward's), read wherever the derivative reads that output, so a
    tangent stated through its output (an exponential's, a logistic's) reads the value the forward computed,
    as accurately as it computed it. Its outputs are the tangents, then the meaning's outputs as the program
    computes them, which extraction holds equal to the values (`error.choose`'s `equal`): a library rule that
    computes its primal again (a log-sum-exp's) reads the forward's value too. With `coefficients` (an
    elementwise meaning's), each primal's coefficient is formed along a unit direction and the direction
    multiplies it last, `sum_i (d f / d x_i) d_i`: no direction is scaled before its coefficient is whole,
    so none passes the range where the tangent does not (exp2's `d e^x` past float32's largest where
    `d (e^x ln 2)` is finite, row 15212; GELU's halved direction an FTZ target flushes, row 15213)."""
    from dew.nn import programs

    primals = tuple(primals)

    def jvp(*operands):
        count = len(primals)
        if not coefficients:
            return jax.jvp(spec, operands[:count], operands[count:])
        at, along = operands[:count], operands[count:]
        value, tangent = None, None
        for index in range(count):
            unit = tuple(jnp.ones_like(x) if place == index else jnp.zeros_like(x)
                         for place, x in enumerate(at))
            value, coefficient = jax.jvp(spec, at, unit)
            term = jax.tree.map(lambda c, d=along[index]: c * d, coefficient)
            tangent = term if tangent is None else jax.tree.map(jnp.add, tangent, term)
        return value, tangent

    closed = jax.make_jaxpr(jvp)(*primals, *primals)
    jaxpr = closed.jaxpr
    count = len(jaxpr.outvars) // 2
    produced, tangents = jaxpr.outvars[:count], jaxpr.outvars[count:]
    values = [jcore.Var(atom.aval) for atom in produced]
    swapped = {atom: value for atom, value in zip(produced, values, strict=True)
               if isinstance(atom, jcore.Var) and atom not in jaxpr.invars}
    equations = [equation.replace(invars=[swapped.get(atom, atom) if isinstance(atom, jcore.Var) else atom
                                          for atom in equation.invars])
                 for equation in jaxpr.eqns]
    outvars = [swapped.get(atom, atom) if isinstance(atom, jcore.Var) else atom for atom in tangents]
    body = jaxpr.replace(invars=[*jaxpr.invars, *values], outvars=[*outvars, *produced], eqns=equations,
                         debug_info=jaxpr.debug_info.with_unknown_names())
    # Every call opened (a library function's own custom derivative's primal, a jit's body), then AD's sum of
    # tangent contributions (`add_any`) an addition, as the language reads it, a nested call's too: the
    # derivative is one program of the language, which extraction reads and a generated module prints.
    body = programs.flattened(body)[0]
    body = body.replace(eqns=[equation.replace(primitive=jax.lax.add_p)
                              if equation.primitive is ad_util.add_jaxvals_p else equation
                              for equation in body.eqns])
    live = programs.live(body.eqns, body.outvars)
    return closed.replace(jaxpr=programs.with_equations(body, live)), len(outvars)


def derived_function(spec: Callable, primals: Sequence[jax.ShapeDtypeStruct], *,
                     values: bool = False, coefficients: bool = False) -> Callable:
    """`derivative`'s program as a function of `(*primals, *directions, *values)`: its tangents (one array
    where `spec` returns one, else their tuple), or with `values` its whole result, the meaning's outputs
    after the tangents."""
    closed, count = derivative(spec, primals, coefficients=coefficients)

    def tangent(*operands):
        found = jcore.jaxpr_as_fun(closed)(*operands)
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


def true_tangent(meaning: Callable, count: int, stated: Callable | None = None) -> Callable:
    """A derived tangent's float64 truth over `(*primals, *directions, *values)`: the meaning's own JAX
    derivative at the primals and directions as given (widened), or `stated`'s over `(*primals,
    *directions)` where its declaration states it (`generate.TangentForm.truth`: a derivative float64's own
    rounds away, a logistic's tail past its value's rounding to one), its values unread."""
    def truth(*operands):
        if stated is not None:
            found = stated(*operands[:2 * count])
        else:
            found = jax.jvp(meaning, operands[:count], operands[count:2 * count])[1]
        leaves = jax.tree.leaves(found)
        return leaves[0] if len(leaves) == 1 else tuple(leaves)

    return truth


def drawn(meaning: Callable, draw: Callable, count: int, *, largest: bool = False,
          least: bool = False) -> Callable:
    """A derived tangent's draw over `(*primals, *directions, *values)` from its primals' (`draw`): each
    direction standard normal at its primal's shape and dtype (`largest`: scaled to a sixteenth of its
    dtype's largest, as the every-order contract's edge draws them; `least`, normal at one to a few least
    normals, `generate.LEAST_NORMAL`), each value the meaning's in float64
    rounded once to its dtype, as an accurate forward computes it."""
    def drawing(seed: int, operands):
        primals = tuple(draw(seed, operands[:count]))
        rng = np.random.default_rng([seed, 1])
        def direction(primal):
            dtype = np.asarray(primal).dtype
            normal = rng.standard_normal(np.shape(primal))
            if least:
                # Normal directions of one to a few least normals, either sign.
                least_normal = float(jnp.finfo(dtype).tiny)
                return np.asarray(np.sign(normal) * (1 + np.abs(normal)) * least_normal, dtype)
            return np.asarray(normal * (float(jnp.finfo(dtype).max) / 16 if largest else 1.0), dtype)

        directions = tuple(direction(primal) for primal in primals)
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
    `(tangent, the directions' cotangents)`, as a gradient reads the rule (`jax.linear_transpose` along the
    directions, the rule linear in them)."""
    def both(*operands):
        count = 2 * primals + values
        fixed, moving = operands[:primals], operands[primals:2 * primals]
        held, cotangents = operands[2 * primals:count], operands[count:]
        found = tangent_fn(*fixed, *moving, *held)
        # Transposed as JAX transposes the rule a gradient reads (`jax.linear_transpose`): a form JAX cannot
        # read as linear in its directions (a selection by a direction's value) raises.
        pull = jax.linear_transpose(lambda *d: tangent_fn(*fixed, *d, *held), *moving)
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


TARGET = "sm90"
"""The target a derived tangent's forms are priced for: a form is chosen first by its error, from the float64
truth on its draws, which no target changes; the price orders only forms of equal error."""


class Overrides:
    """Forms standing in for the generated module's tables while generation chooses them (`overridden`),
    by declaration name. Hashed by identity: set in a context, it is part of every held trace's key
    (`dew.nn.kernels.options.trace_context`), so no trace made under one set of forms serves another."""

    def __init__(self, tables: Mapping[str, _generated.Forms]):
        self.tables = dict(tables)


_OVERRIDES: contextvars.ContextVar[Overrides | None] = contextvars.ContextVar(
    "dew.nn.derived.tangents.overrides", default=None)


@contextlib.contextmanager
def overridden(tables: Mapping[str, _generated.Forms]) -> Iterator[None]:
    """`tables` in place of the generated module's (`tangent`), beside any already standing in."""
    held = _OVERRIDES.get()
    token = _OVERRIDES.set(Overrides({**(held.tables if held is not None else {}), **tables}))
    try:
        yield
    finally:
        _OVERRIDES.reset(token)


def stand_in(tables: Mapping[str, _generated.Forms]) -> None:
    """`tables` added to the forms standing in, for the rest of the enclosing `overridden` scope, which
    restores what stood before it."""
    held = _OVERRIDES.get()
    if held is None:
        raise RuntimeError("forms stand in within an `overridden` scope alone")
    _OVERRIDES.set(Overrides({**held.tables, **tables}))


_STOOD_READ: contextvars.ContextVar[set[str] | None] = contextvars.ContextVar(
    "dew.nn.derived.tangents.stood_read", default=None)
"""The names whose standing-in forms a `stood_read` block read (`_forms`)."""


@contextlib.contextmanager
def stood_read() -> Iterator[set[str]]:
    """Within the block, the name of each derived tangent whose forms standing in (`overridden`) the block
    read, gathered in the yielded set: a value the block computes is the standing forms' own where it is
    not empty, and the same under any forms standing in where it is (generation's gates, `generate.in_range`,
    hold such a value for every candidate)."""
    read: set[str] = set()
    token = _STOOD_READ.set(read)
    try:
        yield read
    finally:
        _STOOD_READ.reset(token)


def _forms(name: str) -> _generated.Forms:
    """The derived tangent `name`'s forms: generation's standing in (`overridden`), else the generated
    module's."""
    held = _OVERRIDES.get()
    if held is not None and name in held.tables:
        if (read := _STOOD_READ.get()) is not None:
            read.add(name)
        return held.tables[name]
    from dew.nn.derived import tangent_cases as tangent_cases_derived

    return _generated.table(tangent_cases_derived, name)


def derived(primal: Callable, name: str | Callable[..., str], *, layout: str = "elementwise",
            axes: Callable[..., int | Sequence[int] | None] | None = None,
            nondiff_argnums: Sequence[int] = (), kind=None) -> Callable:
    """`primal` with the tangent the engine derived for it, the declaration `name` of
    `tools.algebra.tangent_cases`, bound by the one binder (`dew.nn.derivatives.bind`): its rule an `Algebra`
    span, which the program pass rewrites as any math, in the primal's span `kind` (`Protected` by default:
    an accurate primal's error-free transforms are kept as written), its operands laid out in `layout`
    (`Realization.layout`, `axes`), under the numerics in force where the primal is called
    (`derived_rule`)."""
    from dew.nn.derivatives import Realization, Statement, bind

    return bind(Statement("test_every_derived_tangent_holds_its_bound_orders", derived=name,
                          nondiff_argnums=tuple(nondiff_argnums)),
                Realization(primal, kind=kind, layout=layout, axes=axes))


def derived_rule(primal: Callable, name: str | Callable[..., str], *, layout: str = "elementwise",
                 axes: Callable[..., int | Sequence[int] | None] | None = None) -> Callable:
    """The tangent rule (`jax.custom_jvp.defjvp`'s, `(numerics, *fixed, primals, directions)`) the engine
    derived for `primal`, the declared function itself (its value read through its own declaration, so a
    second order differentiates the rule again, never the value's implementation, whose own derivative
    overflows where it does not: `1 / (1 + e^-x)` past `e^-x`'s range), as the binder binds it
    (`dew.nn.derivatives.bind`): `tools.algebra.tangent_cases`' declaration `name` (or `name(*fixed)`, of the
    values of the primal's static arguments), its value `primal`'s and its tangent the generated form for
    the numerics its first static argument holds, those in force where the primal was called (`numerics`),
    the rule run under them (its form theirs, and each call it makes, a logistic's in a softplus's form,
    bound under them too), over its operands laid out in `layout` (`tangent`), a rows layout reducing
    `axes(*fixed)` (every axis where None)."""
    def rule(*arguments):
        *fixed, primals, directions = arguments
        bound, *rest = fixed
        with _cache.NUMERICS(bound):
            value = primal(*fixed, *primals)
            named = name(*rest) if callable(name) else name
            reduced = None if axes is None else axes(*rest)
            chosen = policy()
            if not any(_narrow(operand) for operand in primals):
                return value, tangent(named, layout, primals, directions, value, axes=reduced, chosen=chosen)
            # A narrower float's tangent worked in float32, its value the primal's there (its narrow value,
            # rounded, is no float32 value a form reads), rounded once to the value's dtype. Recompute
            # elementwise widened slopes on the backward side rather than saving an fp32 slope residual
            # across forward->backward when the narrower primal is half its size (or already saved).
            dtypes = jax.tree.map(lambda leaf: leaf.dtype, value)

            def narrow_tangent(ps, ds):
                wide, along = (tuple(map(_widened, operands)) for operands in (ps, ds))
                worked = primal(*fixed, *wide)
                found = tangent(named, layout, wide, along, worked, axes=reduced, chosen=chosen)
                return jax.tree.map(lambda leaf, dtype: leaf.astype(dtype), found, dtypes)

            if layout == "elementwise":
                return value, jax.checkpoint(
                    narrow_tangent, policy=jax.checkpoint_policies.nothing_saveable)(primals, directions)
            return value, narrow_tangent(primals, directions)

    return rule


def _narrow(operand) -> bool:
    """Whether `operand` is a float narrower than float32 (bfloat16, float16, a float8)."""
    dtype = jnp.dtype(jnp.result_type(operand))
    return jnp.issubdtype(dtype, jnp.floating) and dtype.itemsize < 4


def _widened(operand):
    """A narrow float in float32; any other operand as it is."""
    return operand.astype(jnp.float32) if _narrow(operand) else operand


def tangent(name: str, layout: str, primals: Sequence, directions: Sequence, value, *,
            axes: int | Sequence[int] | None = None, chosen: str | None = None):
    """The derived tangent `name`'s generated form at these primals, directions and forward value, its
    result in `value`'s structure and shape. A form runs over its layout's axes and is mapped over every
    other axis (`jax.vmap`), no axis merged into another (a mesh may split either): elementwise, every
    operand broadcast to their common shape, the form over its last axis; rows, the primals and directions
    with `axes` (every axis where None) moved last, the form over the last kept axis (one of extent one
    where none is kept) and the reduced ones, however many (a rows form is printed over its operands' rank,
    `_generated.reduced`), each value of the primals' shape laid alike and each other
    one (the reduction's, its reduced dims kept or not) at the kept axes. A float64 call with no form of its
    own, its meaning's own JAX derivative (`_derivative`); a narrower float's is worked in float32 by its rule
    (`derived_rule`). The form is `chosen`'s, the policy its primal was called under, else the run's."""
    values, structure = jax.tree.flatten(value)
    forms = _forms(name)
    chosen = policy() if chosen is None else chosen

    def form(*operands) -> tuple:
        # Keyed by its operands' dtypes and ranks alone: a placed or weakly typed operand runs the same
        # arithmetic (the generated ABI's refusals are a written program's, `_generated.refused`).
        if (entry := forms.cases.get((chosen, TARGET, _generated.key(forms, operands)))) is not None:
            return tuple(entry(*operands))
        if any(jnp.dtype(operand.dtype) == jnp.float64 for operand in operands):
            return _derivative(name, operands, len(values))
        raise KeyError(f"no generated form of {name} for operands of {_generated.dtypes_of(operands)}")

    if layout == "elementwise":
        shape = jnp.broadcast_shapes(*(jnp.shape(operand) for operand in (*primals, *values)))
        operands = [jnp.broadcast_to(operand, shape) for operand in (*primals, *directions, *values)]
        if not shape:
            found = form(*(operand[None] for operand in operands))
            return jax.tree.unflatten(structure, [leaf[0] for leaf in found])
        return jax.tree.unflatten(structure, list(_mapped(form, len(shape) - 1)(*operands)))
    shape = jnp.broadcast_shapes(*(jnp.shape(operand) for operand in primals))
    rank = len(shape)
    reduced = tuple(range(rank)) if axes is None else tuple(sorted(
        axis % rank for axis in ((axes,) if isinstance(axes, int) else axes)))
    if not reduced:
        # A reduction over no axis: over one of extent one, its value's shape unchanged.
        primals = [jnp.expand_dims(operand, -1) for operand in jnp.broadcast_arrays(*primals)]
        directions = [jnp.expand_dims(operand, -1) for operand in jnp.broadcast_arrays(*directions)]
        shape, reduced, rank = (*shape, 1), (rank,), rank + 1
    kept = tuple(axis for axis in range(rank) if axis not in reduced)
    order = (*kept, *reduced)

    # Each value's role its meaning's output states (`_laid`): a row of the primals' shape (a unit norm's,
    # `tangent_cases.unit_rows`) laid out as they are, or a reduction's, its reduced dims dropped where it
    # kept them; never read off the value's shape, which a reduced axis of one leaves alike.
    laid = _laid(name, len(primals), len(reduced))

    def reduction(operand):
        return jnp.squeeze(operand, reduced) if jnp.ndim(operand) == rank else operand

    operands = [jnp.transpose(jnp.broadcast_to(operand, shape), order) for operand in (*primals, *directions)]
    operands += [jnp.transpose(operand, order) if row else reduction(operand)
                 for operand, row in zip(values, laid, strict=True)]
    if kept:
        found = _mapped(form, len(kept) - 1)(*operands)
    else:
        found = tuple(leaf[0] for leaf in form(*(operand[None] for operand in operands)))

    def back(leaf, of, row: bool):
        if row:
            return jnp.transpose(leaf, tuple(int(axis) for axis in np.argsort(order)))
        return jnp.expand_dims(leaf, reduced) if jnp.ndim(of) == rank else leaf

    return jax.tree.unflatten(structure, [back(leaf, of, row)
                                          for leaf, of, row in zip(found, values, laid, strict=True)])


@functools.cache
def _laid(name: str, primals: int, reduced: int) -> tuple[bool, ...]:
    """Which of a rows declaration's values are rows of its primals' shape, as its meaning's outputs state
    them (`tangent_meanings.MEANINGS`): traced over primals of one kept axis and `reduced` reduced ones, each
    of extent two, an output of that shape a row and any other a reduction's."""
    from dew.nn.derived import tangent_meanings

    shape = (2,) * (1 + reduced)
    found = jax.eval_shape(tangent_meanings.MEANINGS[name],
                           *(jax.ShapeDtypeStruct(shape, jnp.float32) for _ in range(primals)))
    return tuple(leaf.shape == shape for leaf in jax.tree.leaves(found))


def _derivative(name: str, operands: Sequence, values: int) -> tuple:
    """The derived tangent `name`'s float64 tangent at `(*primals, *directions, *values)` laid as its form
    reads them, where its declaration generates none for float64: its meaning's own JAX derivative
    (`dew.nn.derived.tangent_meanings`), a declaration whose meaning's derivative rounds its tangent away or
    has a pole generating its float64 form (`tangent_cases.WIDE`)."""
    from dew.nn.derived import tangent_meanings

    count = (len(operands) - values) // 2
    primals, directions = tuple(operands[:count]), tuple(operands[count:2 * count])
    _, found = jax.jvp(tangent_meanings.MEANINGS[name], primals, directions)
    return tuple(jax.tree.leaves(found))


def _mapped(form: Callable, count: int) -> Callable:
    """`form` mapped over `count` leading axes of every operand."""
    for _ in range(count):
        form = jax.vmap(form)
    return form


def policy() -> str:
    """The generated policy the run's numerics name (`generate.POLICIES`): the accurate forms' "accurate",
    the fast ones' "default"."""
    return "accurate" if numerics().forms == "accurate" else "default"


def numerics():
    """The run's numerics in effect (`dew.nn.kernels.generation.numerics`), which a derived tangent's
    primal binds where it is called (`derived`)."""
    from dew.nn.kernels import generation

    return generation.numerics()
