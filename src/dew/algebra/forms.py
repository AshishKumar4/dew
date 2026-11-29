"""What every derivation shares (`derive`, `scan`, `carry`): the forms a declaration derives (`Derived`),
those forms with their math rewritten by the engine (`rewritten`), its refusal (`Refused`), the reading of a
declaration's jaxpr (what a value reads, an equation's evaluation, a value's array type), a declaration
traced with Dew's products as one each (`inlined`), an extracted form's value (`evaluated`, `evaluator`), and
the one switch the templates take their derived forms behind (`derived`)."""

from __future__ import annotations

import dataclasses
import inspect
import weakref
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax.core import ShapedArray
from jax.extend import core as jcore

from dew.algebra import program, terms
from dew.nn import programs
from dew.nn.derivatives import Protected, marked_call_p, stated_operation
from dew.nn.kernels.templates.layout import PLACEMENTS
from dew.nn.precision import float32_dot_general


class Accumulated(NamedTuple):
    """A reduction's step a mainloop's accumulator takes (`Derived.step`'s `stepped`): its state rescaled by
    the row `factor` (None for a sum that takes no rescale) plus the tile's product of `weights` and
    `values`, under the declaration's own dimension numbers (`a @ b`, or `aᵀ @ b` for a sum over the
    weights' rows), each value as the step evaluates it."""

    factor: jax.Array | None
    weights: jax.Array
    values: jax.Array


class Added(NamedTuple):
    """A reduction's step a mainloop's own addition takes (`Derived.step`'s `stepped`): its state rescaled by
    the row `factor` plus the tile's `sum` of its `terms`."""

    factor: jax.Array
    sum: jax.Array
    terms: jax.Array


class Merged(NamedTuple):
    """A rescaled sum's merge a mainloop's own merge takes (`Derived.merge`'s `merged`): the factors the first
    state and the second take to their joined anchor, as the merge evaluates them."""

    first: jax.Array
    second: jax.Array


class Derived(NamedTuple):
    """A declaration's forms (`derive`): `init(shapes)` the empty state for operands of `shapes` (by name,
    their walked axis a tile's), `step(state, tiles)` the state after one tile of each walked operand (and the
    whole of each other), `merge(a, b, operands)` two states of disjoint walks joined (its unwalked operands
    whole beside them), `finish(state, operands)` the declaration's outputs that the walk reduces,
    `mapped(tiles)` its outputs along the walked axis, a tile's own (each reads no walked reduction: a
    backward's dQ, walking queries), each form None in the other's outputs' places; `report` what the
    derivation decoupled and its rounding class; `prepare(tiles)` a tile's values that read no state, which a
    walk computes for every tile at once (a reduction's tiles as they are). A scan's (`scan.derive_scan`,
    `coupled_scan.derive_coupled`) `step(state, prepared)` returns `(state, kept)`, the state after the
    chunk and what it solved that its outputs read again (a coupled pair's inputs; a single state's None),
    and `mapped(prepared, state, kept)` the chunk's outputs from the state entering it and that `kept`: each
    reads a chunk's prepared values and the state alone, and a walk solves each chunk once; its
    `backward(tiles, state, d_state, d_outputs)` is a chunk's adjoint: the cotangent of the state entering it
    and of each of its operands, from the state entering it and the cotangents of the state leaving it and of
    its outputs (a reduction's
    backward is a declaration of its own, None here), the derivative of its `replay(tiles, h)`, the chunk
    walked token by token from the state `h` entering it: its outputs and the state leaving it, which forward
    mode differentiates too. A reduction's `slots(shapes)` names each carried state's
    role (`max`, `sum`, `contraction`: the reduction that made it) and shape in the state's order, so a
    template holds each where its mainloop holds that value; its `step(state, tiles, product=, stepped=,
    outputs=)` takes a mainloop's own matrix product (`evaluator`) and its own step (`stepped(states,
    parts, advanced)`). The callback receives each carried state's parts in slot order: `Accumulated`
    for `state * factor + weights @ values`, `Added` for `state * factor + sum(terms)`, and None for
    a slot already advanced by the forms. `advanced` holds those computed slots (e.g. a running max)
    and None for any slot with parts. The callback returns each new state it takes, None for one it
    leaves to the forms. With `outputs` (places), it also returns the named outputs along the walked
    axis beside the state, by the same evaluation. Its `merge(a, b, operands=None, shapes=, merged=)`
    can take the mainloop's own merge (`merged(firsts, seconds, parts)`, called once with each state's
    `Merged` factors or None, as `stepped`). The merge and `finish(state, operands=None, shapes=)`
    read the state and any unwalked operands by the forms
    of the walk whose tiles were of `shapes` (`init`'s), named, as a state's values alone name no walk (a
    bfloat16 walk's float32 sums are a float32 walk's too)."""

    init: Callable
    step: Callable
    merge: Callable
    finish: Callable
    mapped: Callable
    report: Mapping
    backward: Callable | None = None
    prepare: Callable = lambda tiles: tiles
    slots: Callable | None = None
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


def evaluate(closed, env: dict, needed: set) -> None:
    """Each equation an output of which is `needed` and not yet in `env`, evaluated into it in order."""
    def read(atom):
        return atom.val if isinstance(atom, jcore.Literal) else env[atom]

    for equation in closed.jaxpr.eqns:
        done = all(out in env for out in equation.outvars)
        if done or not any(out in needed for out in equation.outvars):
            continue
        env.update(zip(equation.outvars, bound(equation, map(read, equation.invars)), strict=True))


def bound(equation: jcore.JaxprEqn, inputs) -> list:
    """`equation`'s outputs over `inputs`, bound as `jax.core.eval_jaxpr` binds it (a custom derivative's
    parameters as its primitive takes them, `get_bind_params`)."""
    outs = equation.primitive.bind(*inputs, **equation.primitive.get_bind_params(equation.params))
    return outs if equation.primitive.multiple_results else [outs]


def environment(closed, values, known: dict) -> dict:
    """The values a declaration's equations read: `known` ones (reductions' running values), its inputs and
    its constants."""
    return {**dict(zip(closed.jaxpr.invars, values, strict=True)),
            **dict(zip(closed.jaxpr.constvars, closed.consts, strict=True)), **known}


def aval(atom) -> ShapedArray:
    """An atom's array type: every value of the language's equations has one."""
    if not isinstance(atom.aval, ShapedArray):
        raise Refused(f"a value of no array type ({atom.aval}) in the declaration")
    return atom.aval


def rewritten(derived: Derived, *, accurate: bool, saturation: program.Saturation) -> Derived:
    """`derived`'s forms, each traced where it is called and its math rewritten by the engine before it is
    evaluated (`program.rewrite`: every window a rule reads in its cheapest form under the program's cost,
    each rewrite in the kernel report): the derivation's forms joined to the e-graph's rules, `accurate`
    admitting exact rewrites only. The empty state (`init`) takes shapes, not values: as it is. A rewritten
    form computes its form's values (check 1 holds it, tests/test_algebra_join.py); it is cheaper where a
    rule found a cheaper form, the form as derived where none did."""

    def through(form: Callable | None) -> Callable | None:
        if form is None:
            return None

        def call(*arguments, **keywords):
            # Its arrays traced, its other arguments (a mainloop's issuer, a flag) bound as they are.
            arrays, fill = programs.holes((arguments, keywords),
                                          lambda leaf: isinstance(leaf, (jax.Array, np.ndarray)))

            def traced(*values):
                given, named = fill(values)
                return form(*given, **named)

            closed, shapes = jax.make_jaxpr(traced, return_shape=True)(*arrays)
            outputs = program.rewrite(closed, arrays, accurate=accurate, saturation=saturation)
            return jax.tree.unflatten(jax.tree.structure(shapes), outputs)

        return call

    return derived._replace(step=through(derived.step), merge=through(derived.merge),
                            finish=through(derived.finish), mapped=through(derived.mapped),
                            backward=through(derived.backward), prepare=through(derived.prepare))


@dataclasses.dataclass(frozen=True, kw_only=True)
class WalkLaw(Protected):
    """A protected floating implementation whose walk uses a law under a proved weight domain.

    Only monoid derivation may substitute it, and only when the weight operand cannot be subnormal.
    It does not assert bit equivalence for ordinary rewrite or canonical recognition.
    """
    law: Callable
    weight: int


def _walk_law(equation) -> WalkLaw | None:
    if equation.primitive is marked_call_p and isinstance(kind := equation.params["kind"], WalkLaw):
        return kind
    return None


def inlined(
    function: Callable, *, ranges: Mapping[int, float | tuple[float, float]] | None = None,
) -> Callable:
    """`function` with each choice by the platform a program lowers for (`lax.platform_dependent`, a `cond` on
    a `platform_index`: Dew's products under a wide arithmetic) traced as its default branch, each call of a
    jitted function traced inline (Dew's product under a wide CPU arithmetic is a jitted choice), so its
    product enters the e-graph as one whatever the platform, and each placement on a mesh as its operand
    (a sharding constraint in a declaration traced under a mesh: a tile is placed already); a form
    evaluates products as Dew's (`evaluated`). Only a monoid walk may request a named `WalkLaw`."""
    def run(*values):
        closed = jax.make_jaxpr(function)(*values)
        given = None
        if ranges is not None and any(_walk_law(eq) is not None for eq in programs.equations(closed.jaxpr)):
            given = {}
            for index, value in ranges.items():
                var = closed.jaxpr.invars[index]
                if isinstance(aval := var.aval, ShapedArray):
                    given[var] = terms.input_proof(value, aval.dtype)
        outputs = evaluated_inline(closed.jaxpr, closed.consts, values, given=given)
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


def softmax_primal(equation: jcore.JaxprEqn) -> jcore.Jaxpr | None:
    """The primal of `jax.nn.softmax`'s call, where `equation` is it: from JAX 0.12.1 (its
    `jax_softmax_custom_jvp` the default) every softmax JAX binds is a custom JVP of its own, `_softmax`,
    whose primal subtracts its rows' maximum unstopped and whose rule is the softmax's derivative. None for
    any other equation, another custom JVP named alike among them (its source JAX's own module)."""
    if equation.primitive is not jcore.primitives.custom_jvp_call_p:
        return None
    primal = equation.params["call_jaxpr"].jaxpr
    traced_from = primal.debug_info
    if (traced_from is None or traced_from.func_name != "_softmax"
            or f" at {_JAX_NN_SOURCE}:" not in traced_from.func_src_info):
        return None
    return primal


_JAX_NN_SOURCE = inspect.getsourcefile(jax.nn.softmax) or ""
"""The file `jax.nn.softmax` is defined in (`jax._src.nn.functions`), which its custom JVP's primal is traced
from (`softmax_primal`)."""


def softmax_stopped(equation: jcore.JaxprEqn) -> jcore.Jaxpr | None:
    """Where `equation` is `jax.nn.softmax`'s call (`softmax_primal`), its primal with its rows' maximum
    stopped (`jax.lax.stop_gradient`, past the layouts that shape it to the logits) as JAX computed it before
    its custom derivative (`exp(x - stop_gradient(max(x)))`, as programs write the safe softmax and Dew's
    reference path reads it), its stop an equation of its own: evaluated inline in its place
    (`evaluated_inline`, `normal_form.canonical`), the call, a program's written-out softmax and a
    declaration's are one normal form. The stop is none of the softmax's derivative (shifting every logit of a
    row alike leaves the row's softmax as it is). None for any other equation."""
    primal = softmax_primal(equation)
    if primal is None:
        return None
    closed = equation.params["call_jaxpr"]
    if (held := _STOPPED.get(closed)) is not None:
        return held
    exponentiated = {each.invars[0] for each in primal.eqns if each.primitive is jax.lax.exp_p}
    producer = {var: each for each in primal.eqns for var in each.outvars}
    shifts = set()
    for each in primal.eqns:
        if each.primitive is not jax.lax.sub_p or each.outvars[0] not in exponentiated:
            continue
        shift = each.invars[1]
        while (isinstance(shift, jcore.Var) and (made := producer.get(shift)) is not None
               and made.primitive in _LAYOUTS and len(made.invars) == 1):
            shift = made.invars[0]
        shifts.add(shift)

    def stopped(*values):
        env = dict(zip(primal.constvars, closed.consts, strict=True))
        env.update(zip(primal.invars, values, strict=True))
        for each in primal.eqns:
            made = each.primitive.bind(*(atom.val if isinstance(atom, jcore.Literal) else env[atom]
                                          for atom in each.invars), **each.params)
            made = made if each.primitive.multiple_results else [made]
            env.update((var, jax.lax.stop_gradient(value) if var in shifts else value)
                       for var, value in zip(each.outvars, made, strict=True))
        return [atom.val if isinstance(atom, jcore.Literal) else env[atom] for atom in primal.outvars]

    held = _STOPPED[closed] = jax.make_jaxpr(stopped)(*(var.aval for var in primal.invars))
    return held


_STOPPED: weakref.WeakKeyDictionary[jcore.Jaxpr, jcore.Jaxpr] = weakref.WeakKeyDictionary()
"""Each `jax.nn.softmax` primal stopped (`softmax_stopped`), traced once while its call's program lives."""

_LAYOUTS = (jax.lax.broadcast_in_dim_p, jax.lax.reshape_p, jax.lax.squeeze_p)
"""The layouts between `jax.nn.softmax`'s maximum and the shift it subtracts (`softmax_stopped`)."""


def evaluated_inline(jaxpr: jcore.Jaxpr, consts, values, *, given=None) -> list:
    """`jaxpr`'s outputs over `values`, each platform choice its default branch's (`inlined`) and each
    placement its operand (`PLACEMENTS`)."""
    env: dict = {}

    def read(atom):
        return atom.val if isinstance(atom, jcore.Literal) else env[atom]

    proofs = None

    def proof(atom):
        nonlocal proofs
        if isinstance(atom, jcore.Literal):
            return terms.literal_proof(atom)
        if proofs is None:
            proofs = terms.proven(jaxpr, consts=dict(zip(jaxpr.constvars, consts, strict=True)), given=given,
                                  deep=True)
        return proofs[0].get(atom), proofs[1].get(atom, terms.NOWHERE)

    def call(body, inputs):
        passed = (None if given is None else
                  dict(zip(body.jaxpr.invars, map(proof, inputs), strict=True))
                  if any(_walk_law(eq) is not None for eq in programs.equations(body.jaxpr)) else {})
        return evaluated_inline(body.jaxpr, body.consts, [read(atom) for atom in inputs], given=passed)

    env.update(zip(jaxpr.constvars, consts, strict=True))
    env.update(zip(jaxpr.invars, values, strict=True))
    producers = {out: equation for equation in jaxpr.eqns for out in equation.outvars}
    for equation in jaxpr.eqns:
        if (default := _platform_default(equation, producers)) is not None:
            outs = call(default, equation.invars[1:])
        elif given is not None and (kind := _walk_law(equation)) is not None:
            weight = equation.invars[kind.weight]
            if (not isinstance(aval := weight.aval, ShapedArray)
                    or not terms.normal_or_zero(aval.dtype, *proof(weight))):
                raise Refused("weighted moment walk requires weights proved zero or normal")
            outs = kind.law(*(read(atom) for atom in equation.invars))
        elif stated_operation(equation) is not None:
            # A span stating the operation it computes, bound as itself: its values Dew's arithmetic, which
            # the normal form reads as that operation (`normal_form.canonical`).
            outs = bound(equation, [read(atom) for atom in equation.invars])
        elif (called := softmax_stopped(equation) or programs.called(equation)) is not None:
            # A call's program (`dew.nn.programs.called`), its constants with it; JAX's softmax's as JAX
            # computed it before its custom derivative (`softmax_stopped`).
            outs = call(called, equation.invars)
        elif equation.primitive in PLACEMENTS:
            # Its values its operands': a tile a walk reads is placed already.
            outs = [read(atom) for atom in equation.invars]
        else:
            outs = bound(equation, map(read, equation.invars))
        env.update(zip(equation.outvars, outs, strict=True))
    return [read(atom) for atom in jaxpr.outvars]


def evaluated(region: terms.Region, form: terms.Term, leaves: Sequence,
              known: Mapping[Hashable, jax.Array]) -> jax.Array:
    """A form's value (`evaluator`'s)."""
    return evaluator(region, leaves, known)(form)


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


def evaluator(region: terms.Region[terms.Term], leaves: Sequence, known: Mapping[Hashable, jax.Array], *,
              product: Callable[..., jax.Array] | None = None,
              chosen: Mapping[Hashable, terms.Term] | None = None,
              exponential: tuple[str, Callable[..., jax.Array]] | None = None,
              named: Callable[[terms.Term, terms.Term], str] | None = None,
              rescale: Callable[[jax.Array, jax.Array], jax.Array] | None = None
              ) -> Callable[[terms.Term], jax.Array]:
    """The values of a region's forms, each term once however many forms read it: its leaves the given values
    (`leaves`, by index; None for one no form reads) and the outputs of the region's equations outside the
    language over them, their inputs in the forms `chosen` names for them (by `terms.key`) where given,
    each term `known` names (by `terms.key`) its value there, each matrix product `product(a, b)` where a
    caller holds its own (a mainloop's issuer; `product(name, a, b)` where `named` names each product's
    role from its operands' terms, an issuer staging each role apart) and every other product Dew's
    (`float32_dot_general`), each exponential a declaration implements by its own (`exponential`: the
    language's name of its base and its function, `exponential(x, scale=1.0)`,
    `derive.Reduction.exponential`; a product with a literal its `scale`, `_scaled`) and each rescale of
    two anchors by the declaration's (`rescale`, `terms.RESCALE`), every other term the engine's
    (`terms.value_of`)."""
    values = dict(known)
    outside = {leaf: opaque for opaque in region.opaque for leaf in opaque.outputs}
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
        else:
            # Every leaf is read above.
            made = terms.value_of(term, value, region, ())
        values[key] = made
        return made

    return value
