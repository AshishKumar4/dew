"""An extracted form's terms evaluated over a region's values as Dew computes them (`evaluator`: Dew's
products, `float32_dot_general`, or a mainloop's own; every other term the engine's, `value_of`): a scan's
carry split's forms (`dew.algebra.carry`) and a dev-time candidate's (`tools.algebra.error`)."""

from __future__ import annotations

from collections.abc import Callable, Hashable, Mapping, Sequence

import jax
import jax.numpy as jnp
from jax._src import core as jax_core

from dew._rime import terms
from dew._rime.algebra import NodeArg
from dew._rime.terms import Term
from dew.nn.precision import float32_dot_general
from dew.nn.programs import bound


def _oriented(numbers, ranks: tuple[int, int]) -> tuple[bool, bool] | None:
    """Whether each operand of a contraction of one axis of each of two matrices (`ranks` 2), no batch axis,
    is taken transposed to make it `[m, k] @ [k, n]`: the left's where it contracts its
    first axis, the right's where it contracts its second; None for any other contraction."""
    (left, right), batch = numbers
    if batch != ((), ()) or len(left) != 1 or ranks != (2, 2):
        return None
    return left[0] == 0, right[0] == 1


def evaluator(region: terms.Region, leaves: Sequence, known: Mapping[Hashable, jax.Array], *,
              product: Callable[..., jax.Array] | None = None,
              chosen: Mapping[Hashable, terms.Term] | None = None,
              named: Callable[[terms.Term, terms.Term], str] | None = None
              ) -> Callable[[terms.Term], jax.Array]:
    """The values of a region's forms, each term once however many forms read it: its leaves the given values
    (`leaves`, by index; None for one no form reads) and the outputs of the region's equations outside the
    language over them, their inputs in the forms `chosen` names for them (by `terms.key`) where given,
    each term `known` names (by `terms.key`) its value there, each matrix product `product(a, b)` where a
    caller holds its own (a mainloop's issuer; `product(name, a, b)` where `named` names each product's
    role from its operands' terms, an issuer staging each role apart) and every other product Dew's
    (`float32_dot_general`), every other term the engine's (`value_of`)."""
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
        return given[index]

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
        else:
            made = value_of(term, value, region)
        values[key] = made
        return made

    return value


def value_of(term: Term, value: Callable[[Term], jax.Array], region_: terms.Region) -> jax.Array:
    """One term's value, its operands' from `value`, each equation of several operands bound over them aligned
    as the lax function it came from aligns them (`jax_core.auto_insert_reshard`): a literal or a constant
    beside a value a checked `shard_map`'s manual axes vary varies as it does."""
    if (args := terms.args_of(term, Term.literal)) is not None:
        return region_.literals[terms.integer(args[0])]

    def bound(left: Term, right: Term, index: NodeArg) -> jax.Array:
        primitive, given = region_.params[terms.integer(index)]
        return primitive.bind(*jax_core.auto_insert_reshard(value(left), value(right)), **given)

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
                # A logistic, a program's own or Dew's read as it, computed as Dew's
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
