"""What every derivation shares (`derive`, `scan`, `carry`): the forms a declaration derives (`Derived`), its
refusal (`Refused`), the reading of a declaration's jaxpr (what a value reads, an equation's evaluation, a
value's array type), a declaration traced with Dew's products as one each (`inlined`), and the one switch the
templates take their derived forms behind (`derived`). An extracted form's value is `dew.algebra.walks`'
(`evaluator`)."""

from __future__ import annotations

import contextlib
import dataclasses
import inspect
import weakref
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
from jax.core import ShapedArray
from jax.extend import core as jcore

from dew import _cache
from dew.algebra import terms
from dew.nn import programs
from dew.nn.derivative_kinds import Protected, marked_call_p, stated_operation
from dew.nn.kernels.templates.placements import PLACEMENTS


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
    """A declaration's forms (`walks.derive`): `init(shapes)` the empty state for operands of `shapes` (by
    name, their walked axis a tile's), `step(state, tiles)` the state after one tile of each walked operand
    (and the whole of each other), `merge(a, b, operands)` two states of disjoint walks joined (its unwalked
    operands whole beside them), `finish(state, operands)` the declaration's outputs that the walk reduces,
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


def lazily(closed, values: Sequence) -> Callable[[jcore.Var], jax.Array]:
    """A reader of `closed`'s values over its inputs' `values`: a value's first read evaluates, in order, the
    equations it reads (`programs.read_by`) that no earlier read evaluated, each bound by `programs.bound`."""
    env = dict(zip(closed.jaxpr.constvars, closed.consts, strict=True))
    env.update(zip(closed.jaxpr.invars, values, strict=True))

    def read(atom):
        return atom.val if isinstance(atom, jcore.Literal) else env[atom]

    def value(var: jcore.Var) -> jax.Array:
        if var not in env:
            needed = programs.read_by(closed.jaxpr, {var})
            for equation in closed.jaxpr.eqns:
                if (any(out in needed for out in equation.outvars)
                        and not all(out in env for out in equation.outvars)):
                    made = programs.bound(equation, [read(atom) for atom in equation.invars])
                    env.update(zip(equation.outvars, made, strict=True))
        return env[var]

    return value


def aval(atom) -> ShapedArray:
    """An atom's array type: every value of the language's equations has one."""
    if not is_array(atom):
        raise Refused(f"a value of no array type ({atom.aval}) in the declaration")
    return atom.aval


def is_array(atom) -> bool:
    """Whether `atom` is a value of an array type (`aval`'s): not a ref, a token or another abstract value."""
    return isinstance(atom.aval, ShapedArray)


def of_arrays(equation: jcore.JaxprEqn) -> bool:
    """Whether every value `equation` reads and makes is an array (`is_array`): an equation reading or
    making a ref (a stateful read or write, a ref's making), a token or another abstract value is none of
    the language's, and no walk of a program's values for a region or a stage crosses it."""
    return all(map(is_array, (*equation.invars, *equation.outvars)))


def typed(atom, *, placed: bool = True, weak: bool = False) -> jax.ShapeDtypeStruct:
    """An atom's array type (or the type itself) as an operand a program is traced at again, the one
    converter the algebra traces with. Its shape and dtype, its weak type with `weak`. Inside a manual mesh's
    body, its sharding, its manual axis type (the axes it varies over, a reduced or unreduced placement, an
    outer checked map's an unchecked one inherits) and its weak type as the body holds them, so a region's
    call or a window's form traced over them binds its inputs as the body does (row 6578: binders typed the
    same on every device beside the body's varying values, which JAX's check of the body refused). Outside
    one, its sharding with `placed`, so a region read under an Explicit mesh traces as it was typed (a dot's
    batch axes sharded alike on both operands, where one input traced unsharded met a value the region
    resharded; `meshed` sets that mesh); and none without, the fusion's proof's policy (`fusion._shapes`, a
    program's windows), whose product regions replayed over sharded operands contract over the sharded
    axis with no output sharding, which JAX refuses (a JEPA step on an explicit data axis, row 10691)."""
    held = atom if isinstance(atom, ShapedArray) else aval(atom)
    if jax.sharding.get_abstract_mesh().manual_axes:
        return jax.ShapeDtypeStruct(held.shape, held.dtype, weak_type=held.weak_type, sharding=held.sharding,
                                    manual_axis_type=held.mat)
    return jax.ShapeDtypeStruct(held.shape, held.dtype, weak_type=weak and held.weak_type,
                                sharding=held.sharding if placed else None)


def meshes(atoms, *, unplaced: bool = False) -> set:
    """The meshes the arrays among `atoms` are typed on (literals and values of no array type aside,
    `is_array`): each naming axes, and with `unplaced` an unplaced value's too (the empty mesh, of none). The
    one reading of a value's mesh the algebra's boundaries and its traces' meshes take (`one_mesh`,
    `mesh_named`)."""
    return {mesh for atom in atoms if not isinstance(atom, jcore.Literal) and is_array(atom)
            and ((mesh := atom.aval.sharding.mesh).axis_names or unplaced)}


def one_mesh(equation: jcore.JaxprEqn, *, unplaced: bool = False) -> bool:
    """Whether every array `equation` reads and makes is typed on one mesh (`meshes`): an equation between
    two (a reshard or a mesh cast between an Auto mesh and an Explicit one: a gathered loop's values made
    Explicit, `sharding.explicit_over`, and placed back) is a boundary no region holds, whose replay binds
    each of its stages under one context mesh. An unplaced value (a constant's, one made outside any mesh)
    binds under every mesh, so it splits none; `unplaced` counts its empty mesh as one, the stricter rule
    recognition takes for a value moved onto a mesh from none (`recognize._moved`)."""
    return len(meshes((*equation.invars, *equation.outvars), unplaced=unplaced)) <= 1


def mesh_named(atoms):
    """The one mesh of axes `atoms`' types name (`meshes`), None where they name none; refused where they
    name several."""
    named = meshes(atoms)
    if len(named) > 1:
        raise Refused(f"a region's values typed under {len(named)} meshes")
    return next(iter(named), None)


def meshed(atoms) -> contextlib.AbstractContextManager:
    """The mesh `atoms`' types name (`mesh_named`), set as the trace's while a program is traced again at
    them (`typed`): the Explicit mesh a region's values were typed under, where the trace's own context
    holds another (a pass run under an Auto mesh); no change where they name none."""
    mesh = mesh_named(atoms)
    return contextlib.nullcontext() if mesh is None else jax.sharding.use_abstract_mesh(mesh)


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
        with _cache.INLINE_DEFAULT(new_value=True):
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
            or traced_from.func_filename != _JAX_NN_SOURCE):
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

    def shift_stopped(each: jcore.JaxprEqn, operands: list) -> list:
        return [jax.lax.stop_gradient(value) if var in shifts else value
                for var, value in zip(each.outvars, programs.bound(each, operands), strict=True)]

    held = _STOPPED[closed] = jax.make_jaxpr(
        lambda *values: programs.interpreted(primal, closed.consts, values, shift_stopped))(
            *(var.aval for var in primal.invars))
    return held


_STOPPED: weakref.WeakKeyDictionary[jcore.Jaxpr, jcore.Jaxpr] = weakref.WeakKeyDictionary()
"""Each `jax.nn.softmax` primal stopped (`softmax_stopped`), traced once while its call's program lives."""

_LAYOUTS = (jax.lax.broadcast_in_dim_p, jax.lax.reshape_p, jax.lax.squeeze_p)
"""The layouts between `jax.nn.softmax`'s maximum and the shift it subtracts (`softmax_stopped`)."""


def evaluated_inline(jaxpr: jcore.Jaxpr, consts, values, *, given=None) -> list:
    """`jaxpr`'s outputs over `values`, each platform choice its default branch's (`inlined`) and each
    placement its operand (`PLACEMENTS`)."""
    proofs = None

    def proof(atom):
        nonlocal proofs
        if isinstance(atom, jcore.Literal):
            return terms.literal_proof(atom)
        if proofs is None:
            proofs = terms.proven(jaxpr, consts=dict(zip(jaxpr.constvars, consts, strict=True)), given=given,
                                  deep=True)
        return proofs[0].get(atom), proofs[1].get(atom, terms.NOWHERE)

    def call(body, inputs, operands):
        passed = (None if given is None else
                  dict(zip(body.jaxpr.invars, map(proof, inputs), strict=True))
                  if any(_walk_law(eq) is not None for eq in programs.equations(body.jaxpr)) else {})
        return evaluated_inline(body.jaxpr, body.consts, operands, given=passed)

    producers = {out: equation for equation in jaxpr.eqns for out in equation.outvars}

    def inline(equation: jcore.JaxprEqn, operands: list) -> Sequence:
        if (default := _platform_default(equation, producers)) is not None:
            return call(default, equation.invars[1:], operands[1:])
        if given is not None and (kind := _walk_law(equation)) is not None:
            weight = equation.invars[kind.weight]
            if (not isinstance(aval := weight.aval, ShapedArray)
                    or not terms.normal_or_zero(aval.dtype, *proof(weight))):
                raise Refused("weighted moment walk requires weights proved zero or normal")
            return kind.law(*operands)
        if stated_operation(equation) is not None:
            # A span stating the operation it computes, bound as itself: its values Dew's arithmetic, which
            # the normal form reads as that operation (`normal_form.canonical`).
            return programs.bound(equation, operands)
        if (called := softmax_stopped(equation) or programs.called(equation)) is not None:
            # A call's program (`dew.nn.programs.called`), its constants with it; JAX's softmax's as JAX
            # computed it before its custom derivative (`softmax_stopped`).
            return call(called, equation.invars, operands)
        if equation.primitive in PLACEMENTS:
            # Its values its operands': a tile a walk reads is placed already.
            return operands
        return programs.bound(equation, operands)

    return programs.interpreted(jaxpr, consts, values, inline)


