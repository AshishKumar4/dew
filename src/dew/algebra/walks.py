"""A declaration's derived forms as the functions a template's walk calls (`derive`: a reduction's init,
step, merge, finish and mapped outputs over its tiles), each form's terms evaluated over a tile's values as
Dew computes them (`evaluator`: Dew's products, `float32_dot_general`; every other term the engine's,
`value_of`). Apart from the derivation (`dew.algebra.derive`), whose stored entries are terms and whose code
keys them (`dew.algebra.stored.key`): what evaluates a form runs where the form is called, and keys no
entry."""

from __future__ import annotations

import collections
import functools
import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import core as jax_core

from dew import _cache
from dew._facts import Held
from dew._rime.algebra import PatternVar
from dew.algebra import derive as derivation, engine, records, rules, setting, terms
from dew.algebra.forms import Accumulated, Added, Derived, Merged, Refused
from dew.algebra.terms import Term
from dew.nn.precision import float32_dot_general
from dew.nn.programs import bound

PLAIN_PRODUCT = (((1,), (0,)), ((), ()))
"""A matrix product's dimension numbers, `a @ b`: the left's last axis with the right's first, no batch."""


def _oriented(numbers, ranks: tuple[int, int]) -> tuple[bool, bool] | None:
    """Whether each operand of a contraction of one axis of each of two matrices (`ranks` 2), no batch axis,
    is taken transposed to make it `[m, k] @ [k, n]` (`PLAIN_PRODUCT`'s): the left's where it contracts its
    first axis, the right's where it contracts its second; None for any other contraction."""
    (left, right), batch = numbers
    if batch != ((), ()) or len(left) != 1 or ranks != (2, 2):
        return None
    return left[0] == 0, right[0] == 1


class Operand[T](NamedTuple):
    """A leaf's value given by its type and the call that acquires it (`load`), which an evaluation calls
    where a form first reads the leaf (`evaluator`): a mainloop's operand whose acquisition waits on its
    pipeline (a Mosaic step's value slot, its partner's turn) is acquired after what the form computes
    before it (a step's weights). `T` the value as the mainloop's products take it: an array, a tile in
    memory, or an fp32 tile's parts."""

    shape: tuple[int, ...]
    dtype: object
    load: Callable[[], T]


def _scaled(operand: terms.Term, value: Callable[[terms.Term], jax.Array]) -> tuple:
    """An exponential's operand as a declaration's exponential takes it (`derive.Reduction.exponential`): a
    product of a value and a literal as the value and the literal's scale, so the exponential carries the
    scale's product itself (raw logits' `exp((s - m) c)`, its rounding compensated); else the value alone."""
    if (args := terms.args_of(operand, terms.Term.binary)) is not None and terms.text(args[1]) == "mul":
        for scaled, literal in ((args[0], args[2]), (args[2], args[0])):
            if terms.args_of(literal, terms.Term.literal) is not None:
                return value(scaled), float(np.asarray(value(literal)))
    return (value(operand),)


def evaluator(region: terms.Region, leaves: Sequence, known: Mapping[Hashable, jax.Array], *,
              product: Callable[..., jax.Array] | None = None,
              chosen: Mapping[Hashable, terms.Term] | None = None,
              exponential: tuple[str, Callable[..., jax.Array]] | None = None,
              named: Callable[[terms.Term, terms.Term], str] | None = None,
              rescale: Callable[[jax.Array, jax.Array], jax.Array] | None = None,
              quotient: Callable[[jax.Array, jax.Array], jax.Array] | None = None
              ) -> Callable[[terms.Term], jax.Array]:
    """The values of a region's forms, each term once however many forms read it: its leaves the given values
    (`leaves`, by index; None for one no form reads) and the outputs of the region's equations outside the
    language over them, their inputs in the forms `chosen` names for them (by `terms.key`) where given,
    each term `known` names (by `terms.key`) its value there, each matrix product `product(a, b)` where a
    caller holds its own (a mainloop's issuer; `product(name, a, b)` where `named` names each product's
    role from its operands' terms, an issuer staging each role apart) and every other product Dew's
    (`float32_dot_general`), each exponential a declaration implements by its own (`exponential`: the
    language's name of its base and its function, `exponential(x, scale=1.0)`,
    `derive.Reduction.exponential`; a product with a literal its `scale`, `_scaled`), each rescale of
    two anchors by the declaration's (`rescale`, `terms.RESCALE`) and each division by the declaration's
    (`quotient(a, b)`, `derive.Reduction.quotient`: a broadcast denominator given before its broadcast, its
    broadcast axes one, so the function divides a row once), every other term the engine's (`value_of`)."""
    values = dict(known)
    outside = region.made_by
    given = dict(enumerate(leaves))

    def leaf(index: int):
        if given.get(index) is None:
            opaque = outside[index]
            picked = chosen or {}
            inputs = [literal if term is None else value(picked.get(terms.key(term), term))
                      for term, literal in zip(opaque.inputs, opaque.literals, strict=True)]
            given.update(zip(opaque.outputs, bound(opaque.equation, inputs), strict=True))
        if isinstance(given[index], Operand):
            given[index] = given[index].load()
        return given[index]

    def unbroadcast(term: terms.Term) -> tuple[jax.Array, tuple[int, ...]]:
        # A broadcast operand's value before its broadcast, its broadcast axes one (`quotient`'s), and its
        # shape broadcast.
        args = terms.args_of(term, terms.Term.shaped)
        primitive, params = (None, {}) if args is None else region.params[terms.integer(args[2])]
        if args is None or primitive is not jax.lax.broadcast_in_dim_p:
            made = value(term)
            return made, jnp.shape(made)
        source, dimensions = value(args[0]), tuple(params["broadcast_dimensions"])
        kept = [1] * len(params["shape"])
        for axis, extent in zip(dimensions, source.shape, strict=True):
            kept[axis] = extent
        return jax.lax.broadcast_in_dim(source, tuple(kept), dimensions), tuple(params["shape"])

    def value(term: terms.Term) -> jax.Array:
        key = terms.key(term)
        if key in values:
            return values[key]
        if (args := terms.args_of(term, terms.Term.leaf)) is not None:
            made = leaf(terms.integer(args[0]))
        elif (args := terms.args_of(term, terms.Term.dot)) is not None:
            left, right, index = args
            _, params = region.params[terms.integer(index)]
            numbers = jax.tree.map(int, params["dimension_numbers"])
            a, b = value(left), value(right)
            if product is not None and (oriented := _oriented(numbers, (a.ndim, b.ndim))) is not None:
                # Any one-axis contraction of two matrices is the mainloop's product of them oriented as it
                # takes them, `[m, k] @ [k, n]`: a transposed operand's product its own, never Dew's.
                a, b = (operand.T if flip else operand
                        for operand, flip in zip((a, b), oriented, strict=True))
                made = product(a, b) if named is None else product(named(left, right), a, b)
            else:
                made = float32_dot_general(a, b, params["dimension_numbers"],
                                           precision=params.get("precision"),
                                           preferred_element_type=params.get("preferred_element_type"))
        elif (exponential is not None and (args := terms.args_of(term, terms.Term.unary)) is not None
              and terms.text(args[1]) == exponential[0]):
            made = exponential[1](*_scaled(args[0], value))
        elif (rescale is not None and (args := terms.args_of(term, terms.Term.binary)) is not None
              and terms.text(args[1]) == terms.RESCALE):
            made = rescale(value(args[0]), value(args[2]))
        elif (quotient is not None and (args := terms.args_of(term, terms.Term.binary)) is not None
              and terms.text(args[1]) == jax.lax.div_p.name):
            # At the division's own shape, whatever axes the numerator lacks (a literal over a row's total
            # broadcast over a width).
            numerator, (denominator, broadcast) = value(args[0]), unbroadcast(args[2])
            made = jnp.broadcast_to(quotient(numerator, denominator),
                                    jnp.broadcast_shapes(jnp.shape(numerator), broadcast))
        else:
            # Every leaf is read above.
            made = value_of(term, value, region, ())
        values[key] = made
        return made

    return value


def evaluated(region: terms.Region, form: terms.Term, leaves: Sequence,
              known: Mapping[Hashable, jax.Array]) -> jax.Array:
    """A form's value (`evaluator`'s)."""
    return evaluator(region, leaves, known)(form)


def value_of(term: Term, value: Callable[[Term], jax.Array], region_: terms.Region,
             leaves: Sequence) -> jax.Array:
    """One term's value, its operands' from `value`, each equation of several operands bound over them aligned
    as the lax function it came from aligns them (`jax_core.auto_insert_reshard`): a literal or a constant
    beside a value a checked `shard_map`'s manual axes vary varies as it does."""
    if (args := terms.args_of(term, Term.leaf)) is not None:
        return leaves[terms.integer(args[0])]
    if (args := terms.args_of(term, Term.literal)) is not None:
        return region_.literals[terms.integer(args[0])]

    def bound(left: Term, right: Term, index: int | PatternVar) -> jax.Array:
        primitive, given = region_.params[terms.integer(index)]
        return primitive.bind(*jax_core.auto_insert_reshard(value(left), value(right)), **given)

    if (args := terms.args_of(term, Term.dot)) is not None:
        return bound(args[0], args[1], args[2])
    for constructor in (Term.binary, Term.compare):
        if (args := terms.args_of(term, constructor)) is not None:
            # An operation's name stands between its two operands.
            return bound(args[0], args[2], args[3])
    if (args := terms.args_of(term, Term.select)) is not None:
        return jax.lax.select_n_p.bind(*_aligned_explicit(*(value(operand) for operand in args)))
    if (args := terms.args_of(term, Term.clamp)) is not None:
        # A clamp binds as itself, its derivative JAX's own (zero at a bound, where a maximum and a
        # minimum would halve it), keeping JAX's placement from its middle operand.
        return jax.lax.clamp_p.bind(*jax_core.auto_insert_reshard(*(value(operand) for operand in args)))
    # Each other constructor's primitive parameters, by index, last after its operand and its other arguments.
    for constructor in (Term.unary, Term.convert, Term.shaped, Term.reduce):
        if (args := terms.args_of(term, constructor)) is not None:
            primitive, given = region_.params[terms.integer(args[-1])]
            if primitive is jax.lax.logistic_p:
                # A logistic, a program's own or Dew's read as it (`normal_form._computed`), computed as Dew's
                # one logistic (`activations.logistic`: its arithmetic `precision.logistic_value`, never a
                # backend's, a v5e's approximate one or Mosaic's under `approx_math`; its tangent declared, so
                # a rewritten program JAX differentiates keeps a number where `e^-x` overflows), rounded once
                # to its operand's dtype.
                from dew.nn.activations import logistic

                operand = value(args[0])
                return logistic(operand).astype(jnp.result_type(operand))
            made = primitive.bind(value(args[0]), **given)
            # A barrier of one value binds as a primitive of many results, its one result its value.
            return made[0] if primitive.multiple_results else made
    raise ValueError(f"a term of no known constructor: {term}")


def _aligned_explicit(*operands: jax.Array) -> tuple[jax.Array, ...]:
    """Align operands of `select_n`: `auto_insert_reshard` plus resharding any replicated operand
    (`explicit_spec is None`) onto the explicit placement shared by split siblings of the same shape, which
    JAX's `select_n` requires under `AxisType.Explicit`."""
    from dew.nn.sharding import explicit_spec

    aligned = tuple(jax_core.auto_insert_reshard(*operands))
    specs = [explicit_spec(operand) if isinstance(operand, jax.Array) else None for operand in aligned]
    found = next(((spec, operand.shape) for operand, spec in zip(aligned, specs, strict=True)
                  if spec is not None), None)
    if found is None:
        return aligned
    split, shape = found
    return tuple(jax.sharding.reshard(operand, split)
                 if isinstance(operand, jax.Array) and spec is None and operand.shape == shape
                 else operand for operand, spec in zip(aligned, specs, strict=True))


def _parts_of(value: Callable, accumulated, added) -> Accumulated | Added | None:
    """A reduction's step's parts as a mainloop's own step takes them (`Derived.step`'s `stepped`), each
    evaluated by `value`: a product's (`Accumulated`), a sum's (`Added`), or None."""
    if accumulated is not None:
        factor, weights, values = accumulated
        return Accumulated(None if factor is None else value(factor), value(weights), value(values))
    if added is not None:
        factor, summed, terms_of = added
        return Added(value(factor), value(summed), value(terms_of))
    return None


def _identity(reduction: Term, dtype) -> float:
    """A walked reduction's empty value, its monoid's identity: a sum's zero; a maximum's -inf (its dtype's
    least value where it has no infinity). A correction never reads it unshifted (`least`)."""
    if derivation._role(reduction) != "max":
        return 0.0
    return -math.inf if jnp.issubdtype(dtype, jnp.floating) else float(jnp.iinfo(dtype).min)


def _numerics(declaration: derivation.Reduction) -> dict:
    """The declaration's own numerics its walk's forms evaluate by (`Reduction.exponential`, `rescale`), as
    `evaluator` takes them; its finish takes its own quotient beside them (`Reduction.quotient`)."""
    return {"exponential": None if declaration.exponential is None else
            (derivation.EXPONENTIALS[declaration.exponent], declaration.exponential),
            "rescale": declaration.rescale}


def derive(declaration: derivation.Reduction, *, accurate: bool, saturation: engine.Saturation) -> Derived:
    """`declaration`'s monoid forms along its walked axis (the module's account), saturated beside the
    engine's sets `accurate` admits under `saturation`'s limits, each tile shape's rewrite in the kernel
    report (`records.rewrites`); refused (`Refused`) where a form keeps a reading no rule rewrites."""
    return _binding(declaration, accurate=accurate, saturation=saturation)[0]


def _class_of(declaration: derivation.Reduction, names: tuple[str, ...], walked_axes: Mapping[str, int],
              accurate: bool, saturation: engine.Saturation, traces: collections.OrderedDict,
              shapes: Mapping) -> tuple[Hashable, Hashable] | None:
    """The key `shapes`' class record is held by in a walk (`derive.class_key`) beside its opaque equations'
    literals; None where the sizes are no class's."""
    return derivation.class_key(declaration, names, walked_axes, shapes, accurate, saturation,
                                context=setting.context(), target=setting.target(), traces=traces)


def _holds(classes: collections.OrderedDict, key: tuple[Hashable, Hashable]) -> bool:
    """Whether a walk holds the record of the class `key` (`_class_of`'s) names in `classes`: every size of it
    then takes that record's forms; none where no size of it derived yet, or its canonical sizes' trace
    refused (each size derives its own)."""
    held = classes.get(key[0])
    return held is not None and held[0] is not None


def _binding(declaration: derivation.Reduction, *, accurate: bool, saturation: engine.Saturation
             ) -> tuple[Derived, Callable[[Mapping], derivation._Forms],
                        Callable[[Mapping], tuple[Hashable, Hashable] | None],
                        Callable[[tuple[Hashable, Hashable]], bool]]:
    """The executable walk, its forms by shape, the class each shape's forms are bound from (`class_of`) and
    whether the walk holds that class's record (`holds`). The law proofs read the same forms the walk
    runs."""
    names = tuple(declaration.operands)
    walked_axes = declaration.walked_axes
    traces: collections.OrderedDict = collections.OrderedDict()
    declared = _numerics(declaration)
    held: collections.OrderedDict = collections.OrderedDict()
    classes: collections.OrderedDict[Hashable, Held[dict | None]] = collections.OrderedDict()

    def derived_at(keyed: tuple, context: tuple) -> derivation._Forms:
        shapes = {name: (shape, dtype) for name, shape, dtype in keyed}
        made = derivation._derived(declaration, names, walked_axes, shapes, accurate, saturation,
                                   context=context, target=setting.target(), classes=classes, traces=traces)
        records.record_rewrite(made.report)
        return made

    def forms(shapes: Mapping) -> derivation._Forms:
        # The engine's sets saturate beside the derivation's own (`_derived`), so a set registered after a
        # shape's forms were derived derives them afresh, as a program's windows do (`program._deriving`);
        # held through `_cache.holding`, the latest `derive.FORMS_HELD`.
        keyed = tuple((name, tuple(shapes[name][0]), np.dtype(shapes[name][1])) for name in names)
        context = setting.context()
        return _cache.holding(held, (context, rules.admitted_key(accurate), keyed),
                              lambda: derived_at(keyed, context), derivation.FORMS_HELD)

    def shaped(values):
        return {name: (value.shape, value.dtype) for name, value in values.items()}

    class_of = functools.partial(_class_of, declaration, names, walked_axes, accurate, saturation, traces)
    holds = functools.partial(_holds, classes)

    def init(shapes):
        made = forms(shapes)
        avals = [jax.ShapeDtypeStruct(*shapes[name]) for name in names]
        slot_terms, slot_floors = made.reductions, made.floors
        typed = jax.eval_shape(lambda *values: tuple(evaluated(made.region, reduction,
                                                               [*made.consts, *values], {})
                                                     for reduction in slot_terms), *avals)
        return tuple(jnp.full(aval.shape, _identity(reduction, aval.dtype) if floor is None else floor,
                              aval.dtype)
                     for reduction, aval, floor in zip(slot_terms, typed, slot_floors, strict=True))

    def carried(made: derivation._Forms, *states) -> dict:
        return {terms.key(Term.state(index, side)): state[index]
                for side, state in enumerate(states)
                for index in range(len(made.steps))}

    def step(state, tiles, *, product=None, stepped=None, outputs: Sequence[int] = ()):
        made = forms(shaped(tiles))
        value = evaluator(made.region, [*made.consts, *(tiles[name] for name in names)],
                          carried(made, state), product=product, **declared)
        # The tile's outputs along the walked axis `outputs` names (by place), by the same evaluation: a
        # term both read, once.
        along = []
        for index in outputs:
            if not made.mapped[index] or (output := made.outputs[index]) is None:
                raise Refused(f"output {index} is no output along the walked axis")
            along.append(value(output))
        # The mainloop's own step where it gives one, once, over each reduction's parts as the rules state
        # them (each value evaluated once), every reduction it leaves (None) by its form. Every value the
        # step computes whatever the mainloop takes (each reduction of no parts, the outputs along the walk)
        # before it: none written while its products run (a Hopper group's registers, which ptxas otherwise
        # serializes, C7513).
        parts = ((None,) * len(made.steps) if stepped is None else
                 tuple(_parts_of(value, accumulated, added)
                       for accumulated, added in zip(made.accumulated, made.added, strict=True)))
        steps = [value(form) if part is None else None for part, form in zip(parts, made.steps, strict=True)]
        taken = ((None,) * len(made.steps) if stepped is None
                 else tuple(stepped(tuple(state), parts, tuple(steps))))
        stepped = [own if own is not None else made_step if made_step is not None else value(form)
                   for own, made_step, form in zip(taken, steps, made.steps, strict=True)]
        return tuple(stepped) if not outputs else (tuple(stepped), tuple(along))

    def merge(a, b, operands=None, *, shapes: Mapping, merged=None):
        made = forms(shapes)
        # A merge reads no walked operand (`_derived`), its unwalked ones whole.
        leaves = [*made.consts, *(None if operands is None or name in walked_axes else operands[name]
                                  for name in names)]
        value = evaluator(made.region, leaves, carried(made, a, b), **declared)
        # The mainloop's own merge where it gives one, once, over each rescaled sum's two factors (`step`'s).
        taken = (None,) * len(made.merges)
        if merged is not None:
            parts = tuple(None if factors is None else Merged(*map(value, factors))
                          for factors in made.merged)
            taken = tuple(merged(tuple(a), tuple(b), parts))
        return tuple(value(form) if own is None else own
                     for own, form in zip(taken, made.merges, strict=True))

    def finish(state, operands=None, *, shapes: Mapping):
        made = forms(shapes)
        leaves = [*made.consts, *(None if operands is None else operands[name] for name in names)]
        value = evaluator(made.region, leaves, carried(made, state), **declared,
                          quotient=declaration.quotient)
        # A literal output is its literal; one along the walked axis, `mapped`'s.
        outputs = [jnp.asarray(literal) if term is None else None if form is None else value(form)
                   for term, literal, form in zip(made.region.outputs, made.region.literal_outputs,
                                                  made.finishes, strict=True)]
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def mapped(tiles):
        made = forms(shaped(tiles))
        value = evaluator(made.region, [*made.consts, *(tiles[name] for name in names)], {}, **declared)
        outputs = [value(form) if along and form is not None else None
                   for form, along in zip(made.outputs, made.mapped, strict=True)]
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def slots(shapes) -> tuple[tuple[str, tuple[int, ...]], ...]:
        made = forms(shapes)
        return tuple((derivation._role(reduction), made.region.shape(reduction))
                     for reduction in made.reductions)

    return Derived(init, step, merge, finish, mapped,
                   {"rounding": "reorders", "walked": declaration.walked, "exponent": declaration.exponent,
                    "rules": ("walking", "decoupled")}, slots=slots), forms, class_of, holds


def forms_value(region_: terms.Region, forms: Sequence[Term], values: Sequence) -> list[jax.Array]:
    """Chosen `forms`' values over `region_`'s leaves' `values` together, each term any of them shares
    evaluated once (`dew.algebra.program._splices`: roots priced together are made together)."""
    known: dict[Hashable, jax.Array] = {}

    def value(term: Term) -> jax.Array:
        named = terms.key(term)
        if named not in known:
            known[named] = value_of(term, value, region_, values)
        return known[named]

    return [value(form) for form in forms]
