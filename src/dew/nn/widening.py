"""Dew's launches' reverse precision policy (row 15786, `dew.nn.derivatives._launched`): a pullback's sums of
cotangent routes taken in float32 from routes no rounding reached and rounded once (`wide_pullback`), and a
derivative's products reading the narrow values their float32 operands upcast exactly (`narrowed`). Each
rewrites a traced program and evaluates it equation by equation, as JAX does (`dew.nn.programs.bound`)."""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.extend.core as jcore
import jax.numpy as jnp
import numpy as np
from jax._src.interpreters import partial_eval
from jax._src.lax import parallel as jax_parallel
from jax.core import ShapedArray

from dew.nn.derivative_kinds import marked_call_p, undeclared
from dew.nn.programs import bodies, bound, called, computed, typed_widths, with_bodies, with_bodies_of

NARROW = (jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float16))
"""The dtypes whose exact upcasts a product reads narrow (`narrowed_products`): each value of either is a
float32 exactly, and so is a product of two of them."""

LAYOUT = (jax.lax.reshape_p, jax.lax.transpose_p, jax.lax.broadcast_in_dim_p, jax.lax.squeeze_p,
          jax.lax.rev_p, jax.lax.slice_p, jax.lax.dynamic_slice_p)
"""The primitives whose result holds only its first operand's values, moved: an exact upcast's stay exact."""


class _Upcast(NamedTuple):
    """A float32 value exact in a narrow dtype (`narrowed_products`): `dtype`; the upcast that made it, or
    the value it moved (`LAYOUT`); `source`, the narrow value it upcasts where the upcast made it directly
    and placed it as its source lies, None where a product reads it rounded back from where it lies."""

    dtype: np.dtype
    upcast: jcore.JaxprEqn
    source: jcore.Var | None


def narrowed[**Given, Made](fn: Callable[Given, Made]) -> Callable[Given, Made]:
    """`fn` run as its traced program with its products narrowed (`narrowed_products`), the programs its
    equations run within them too: where it is traced, under any jit, so a derivative's program holds them as
    it is derived (row 15786: a launch's wide pullback, `wide_pullback`, `dew.nn.derivatives._launched`)."""
    @functools.wraps(fn)
    def run(*args: Given.args, **kwargs: Given.kwargs) -> Made:
        closed, made = jax.make_jaxpr(functools.partial(fn, **kwargs), return_shape=True)(*args)
        program = narrowed_products(closed.jaxpr)
        if program is not closed.jaxpr:
            closed = closed.replace(jaxpr=program)
        flat = jcore.jaxpr_as_fun(closed)(*jax.tree.leaves(args))
        return jax.tree.unflatten(jax.tree.structure(made), flat)

    return run


def wide_pullback(fn: Callable, primals: Sequence, cotangent) -> list:
    """The cotangents of `primals` under `fn` (a tree of arrays of them) at its outputs' `cotangent`: JAX's
    reverse program of `fn` (`jax.vjp`), its forward run as typed and its residuals the ones it keeps, each
    in its own dtype (every coefficient the forward's own value, each rounding the forward states taken),
    every sum of its cotangents' routes (a row gathered twice, a value two products read) summed in float32
    from routes no rounding reached, and rounded once after it (`_widened`), as a kernel's pullback sums its
    routes (Dew's launches' reverse precision policy, `dew.nn.derivatives._launched`);
    the work no sum reads (a dense product's routes, a checkpoint's forward recomputed within it, a Gemma
    norm's rounded normalized rows among it) as typed. Its residuals are the typed reverse program's alone.
    A marked span is entered as a checkpoint is (`WIDENED_CALLS`): a declared tangent's rule rounds a route's
    cotangent to its operand's type within its span (a protected projection's, row 13588). Outside the
    policy, their routes rounded as the program states them: an equation the widening does not enter (a
    loop's, a custom VJP's backward (`custom_lin`) or a custom rule's primal, a custom batching rule:
    `_typed_bound`) and a collective (`COLLECTIVES`: a psum across devices among them), a typed boundary whose
    operands, communication and rounding stay its program's, a local sum its value reaches upcasting it.
    `cotangent` is read by the tree of `fn`'s outputs as this vjp traced them (`flatten_up_to`): an array
    output's entry its cotangent, or None where no reverse pass reached it, which pulls back zeros of the
    output's own type (its sharding and manual axes); a structural None output holds none (row 15871)."""
    outputs, pull = jax.vjp(fn, *primals)
    flat, structure = jax.tree.flatten(outputs)
    arrived = [jnp.zeros_like(output) if each is None else each
               for each, output in zip(structure.flatten_up_to(cotangent), flat, strict=True)]
    closed = jax.make_jaxpr(pull)(structure.unflatten(arrived))
    pulled = _widened(closed.jaxpr, closed.consts, arrived, [True] * len(arrived),
                      [False] * len(closed.jaxpr.outvars), {})
    return [cotangent.astype(primal.dtype) for cotangent, primal in zip(pulled, primals, strict=True)]


def _wide_dtype(dtype) -> np.dtype:
    """`dtype` as a wide linear program carries it (`_widened`): a float narrower than float32 float32, any
    other itself."""
    dtype = np.dtype(dtype)
    return np.dtype(np.float32) if jnp.issubdtype(dtype, jnp.floating) and dtype.itemsize < 4 else dtype


def _wide_value(value):
    """`value` upcast exactly to its wide dtype (`_wide_dtype`), as it is where that is its own."""
    dtype = _wide_dtype(value.dtype)
    return value if dtype == value.dtype else jnp.asarray(value).astype(dtype)


SUMS = (jax.lax.add_p, jax.lax.sub_p, jax.lax.scatter_add_p, jax.lax.reduce_sum_p, jax.lax.cumsum_p,
        jax.lax.select_and_scatter_add_p)
"""The primitives whose result sums its cotangent's routes (`_widened`): beside the AD's own sum of a value's
uses (`add_any`), a scatter of rows (a gathered row's routes), a reduction (a broadcast's), a running sum and
a windowed maximum's scatter (overlapping windows' routes into one input); a sum of two values two
cotangents."""

COLLECTIVES = frozenset(value for value in vars(jax_parallel).values() if isinstance(value, jcore.Primitive))
"""The collectives (every primitive JAX's parallel module defines: a psum, a gather, a permutation, a scatter
of sums): a typed boundary of the wide pullback (`_summed`, `_widened`), its operands and its arithmetic in
the program's own types, what it communicates and how it rounds unchanged; a local sum its value reaches
upcasts it at that use. The module's own, not `jax.lax`'s exported few: those leave out what a checked
`shard_map`'s `psum` binds (`psum_invariant_p`), `reduce_scatter_p`, `all_gather_invariant_p` and the async
pairs."""

WIDENED_CALLS = (jcore.primitives.remat_p, jcore.primitives.jit_p, marked_call_p)
"""The calls whose bodies the widening enters (`_widened_call`), each bound again as the call it was with its
own parameters: a checkpoint's barrier, a jit's shardings and layouts, and a marked span's classification (a
declared tangent's rule, which a pass reads by its kind, never by its arithmetic); any other call is bound
typed."""

NARROWED_BODIES = (*WIDENED_CALLS, jax.lax.cond_p)
"""The equations whose programs `narrowed_products` narrows within them: the calls the widening keeps
(`WIDENED_CALLS`) and a branch's; a loop's body, a custom rule's primal and a native kernel's stay as
written."""


def _sums(equation: jcore.JaxprEqn, tangents: Sequence[bool]) -> bool:
    """Whether a linear program's `equation` sums its cotangents' routes (`SUMS`, `add_any`): an addition of
    two of them, any other of the sums of one."""
    if equation.primitive.name == "add_any":
        return True
    if equation.primitive in (jax.lax.add_p, jax.lax.sub_p):
        return sum(tangents) >= 2
    return equation.primitive in SUMS


def _tangency(jaxpr: jcore.Jaxpr, tangent: Sequence[bool]) -> set:
    """The variables of a linear program `jaxpr` that read a tangent (`tangent`, by input)."""
    carried = {var for var, moves in zip(jaxpr.invars, tangent, strict=True) if moves}
    for equation in jaxpr.eqns:
        if any(computed(atom) and atom in carried for atom in equation.invars):
            carried.update(equation.outvars)
    return carried


def _summed(jaxpr: jcore.Jaxpr, tangent: Sequence[bool], needed: Sequence[bool], memo: dict) -> set:
    """The cotangents of a linear program `jaxpr` (its variables a tangent reaches, `tangent` by input) whose
    routes reach a sum (`_sums`) or an output `needed` wide before any rounding the program keeps: each a
    sum's operand, or an operand of an equation whose result is one; an entered call's (`WIDENED_CALLS`) and
    a branch's by their bodies', any other call's by none (it runs typed). Each body planned once per
    tangency and need (`memo`, one pullback's)."""
    key = (id(jaxpr), tuple(tangent), tuple(needed))
    if (held := memo.get(key)) is not None:
        return held[1]
    carried = _tangency(jaxpr, tangent)
    summed = {var for var, wide in zip(jaxpr.outvars, needed, strict=True) if wide and computed(var)}
    for equation in reversed(jaxpr.eqns):
        tangents = [computed(atom) and atom in carried for atom in equation.invars]
        if not any(tangents) or equation.primitive in COLLECTIVES:
            # A collective is a typed boundary: no route passes it wide.
            continue
        wanted = [var in summed for var in equation.outvars]
        reached = [False] * len(tangents)
        if (body := called(equation)) is not None:
            if equation.primitive in WIDENED_CALLS:
                inner = _summed(body, tangents, wanted, memo)
                reached = [var in inner for var in body.invars]
        elif equation.primitive is jax.lax.cond_p:
            for branch in equation.params["branches"]:
                inner = _summed(branch, tangents[1:], wanted, memo)
                reached = [was or (index > 0 and branch.invars[index - 1] in inner)
                           for index, was in enumerate(reached)]
        elif _sums(equation, tangents) or any(wanted):
            reached = tangents
        summed.update(atom for atom, reach, moves in zip(equation.invars, reached, tangents, strict=True)
                      if reach and moves and isinstance(atom, jcore.Var))
    memo[key] = (jaxpr, summed)  # The program held beside its plan: no id taken again while it is.
    return summed


def _widened(jaxpr: jcore.Jaxpr, consts: Sequence, operands: Sequence, tangent: Sequence[bool],
             needed: Sequence[bool], memo: dict) -> list:
    """`jaxpr`, a linear program over `consts` (its coefficients, the forward's residuals) and `operands`
    (each a tangent where `tangent` says so, else a coefficient), its cotangents' routes summed in float32
    and each rounded once, after its sum: each cotangent on a route to a sum (`_summed`, an output `needed`
    wide among them) carried wide, its roundings dropped, each sum and every equation reading a wide value
    run wide (`_widened_equation`), the next rounding the program states kept; every other equation bound as
    typed (`bound`), its roundings its own: a route no sum reads (a dense product's), and the forward's work
    a checkpoint recomputes within the program (a Gemma norm's rounded normalized rows). A coefficient is
    held in its own dtype, each use of it in a wide equation widening within that equation; an entered call
    whose body a sum or a wide value reaches widened as the call it was (`_widened_call`), any other bound
    typed, and a branch's bodies widened under its own `cond`, their operands' tangency and their results'
    need passed on."""
    carried = _tangency(jaxpr, tangent)
    summed = _summed(jaxpr, tangent, needed, memo)
    values: dict = {}

    def read(atom):
        if not isinstance(atom, jcore.Literal):
            return values[atom]
        typed = _typed(atom)
        return atom.val if typed is None else np.asarray(atom.val, typed.dtype)

    def wide(value, var) -> bool:
        # A value carried wider than its program types it.
        typed = _typed(var)
        return typed is not None and hasattr(value, "dtype") and value.dtype != typed.dtype

    values.update(zip(jaxpr.constvars, consts, strict=True))
    values.update(zip(jaxpr.invars, operands, strict=True))
    for equation in jaxpr.eqns:
        given = [read(atom) for atom in equation.invars]
        tangents = [computed(atom) and atom in carried for atom in equation.invars]
        wanted = [var in summed for var in equation.outvars]
        widening = any(wide(value, atom) for value, atom in zip(given, equation.invars, strict=True))
        # Each equation's conversions and calls under the x64 setting its types need, as its binding is.
        with typed_widths(equation):
            if not any(tangents):
                made = bound(equation, given)
            elif equation.primitive in COLLECTIVES:
                made = _typed_bound(equation, given)
            elif (body := called(equation)) is not None:
                entered = equation.primitive in WIDENED_CALLS and (
                    widening or _summed(body, tangents, wanted, memo))
                made = (_widened_call(equation, body, given, tangents, wanted, memo) if entered
                        else _typed_bound(equation, given))
            elif equation.primitive is jax.lax.cond_p:
                entered = widening or any(_summed(branch, tangents[1:], wanted, memo)
                                          for branch in equation.params["branches"])
                made = (_widened_cond(equation, given, tangents, wanted, memo) if entered
                        else bound(equation, given))
            elif any(wanted) or _sums(equation, tangents) or (widening and not _rounding(equation, wanted)):
                made = [_wide_value(value) for value in _widened_equation(equation, given)]
            else:
                # Typed: a route no sum reads, or a rounding the program keeps.
                made = bound(equation, given)
        values.update(zip(equation.outvars, made, strict=True))
    return [read(atom) for atom in jaxpr.outvars]


def _typed_bound(equation: jcore.JaxprEqn, operands: Sequence) -> list:
    """`equation` of a linear program the widening does not enter (`wide_pullback`), bound in its own types
    (`bound`): each wide operand rounded to its operand's type first."""
    typed = [operand if (aval := _typed(var)) is None else jnp.asarray(operand, aval.dtype)
             for operand, var in zip(operands, equation.invars, strict=True)]
    return bound(equation, typed)


def _widened_call(equation: jcore.JaxprEqn, body: jcore.Jaxpr, given: list, tangents: list[bool],
                  wanted: list[bool], memo: dict) -> list:
    """An entered call of a linear program (`WIDENED_CALLS`) whose body sums its cotangents' routes or reads a
    wide value: bound again as the call it was, with its own parameters, over its body widened (`_widened`),
    so a checkpoint keeps its rematerialization and the barrier its lowering holds where it is
    `differentiated` (`jax.checkpoint` would bind a fresh one without it), a jit its operands' and results'
    shardings and layouts, and a marked span its kind's classification (its program its `call_jaxpr`, as
    `dew.nn.derivatives.marked` binds one), every statement of its call dropped (`undeclared`): a widened body
    computes no operation, meaning or layout its types stated. A checkpoint's new constants lead its operands,
    each held too."""
    def widened(*operands):
        return _widened(body, body.consts, operands, tangents, wanted, memo)

    closed = jax.make_jaxpr(widened)(*given)
    params = equation.params
    if equation.primitive is jcore.primitives.jit_p:
        return bound(equation, given, {**params, "jaxpr": closed})
    if equation.primitive is marked_call_p:
        return bound(equation, given, {**params, "call_jaxpr": closed, "kind": undeclared(params["kind"])})
    held = params["prevent_cse"]
    held = (True,) * len(closed.consts) + held if isinstance(held, tuple) else held
    return bound(equation, [*closed.consts, *given], {
        **params, "prevent_cse": held, "jaxpr": partial_eval.convert_constvars_jaxpr(closed.jaxpr)})


def _widened_cond(equation: jcore.JaxprEqn, given: list, tangents: list[bool], wanted: list[bool],
                  memo: dict) -> list:
    """A `cond` of a linear program (a platform's choice of a bias's sum among its branches) bound again with
    its own parameters (its branches' platforms among them, by which its lowering prunes the arms it never
    takes) over its branches widened (`_widened_branch`), each traced over the operands as given; typed
    (`_typed_bound`) where a widened branch holds constants of its own, which a `cond` takes as operands."""
    _, *rest = given
    branches = tuple(jax.make_jaxpr(functools.partial(_widened_branch, branch, tangents[1:], wanted, memo))(
        *rest) for branch in equation.params["branches"])
    if any(branch.consts for branch in branches):
        return _typed_bound(equation, given)
    return bound(equation, given, {**equation.params, "branches": branches})


def _rounding(equation: jcore.JaxprEqn, wanted: Sequence[bool]) -> bool:
    """Whether a linear program's `equation` is a rounding of a value to a float it keeps: a conversion
    between floats whose result no sum needs wide (`_summed`)."""
    return (equation.primitive is jax.lax.convert_element_type_p and not any(wanted)
            and jnp.issubdtype(equation.params["new_dtype"], jnp.floating))


def _widened_equation(equation: jcore.JaxprEqn, given: list) -> list:
    """`equation` of a linear program run wide (`_widened`) over its `given` operands, each upcast here, at
    its use: a rounding of a tangent to a narrow float its operand itself (one placing its value too places
    it, in the wide dtype), a product summed and returned in float32 at least, a scatter of rows traced again
    over its wide operands (its combiner a program of its operands' dtype), a windowed maximum's scatter over
    its wide cotangent and its operand upcast exactly, which its selection compares as it did; one holding
    any other body (a loop's) or a custom rule's linear part (`custom_lin`, its reverse the rule's own) in
    its own types (`_typed_bound`)."""
    primitive, params = equation.primitive, equation.params
    operands = list(map(_wide_value, given))
    if primitive is jax.lax.scatter_add_p:
        # Its combiner is a body of its operands' dtype: traced again here, ahead of the bodies run typed
        # (a gathered row's routes, 256 and -255.5, summed in bf16 to 0).
        operand, indices, updates = operands
        return [jax.lax.scatter_add(operand, indices, updates, params["dimension_numbers"],
                                    indices_are_sorted=params["indices_are_sorted"],
                                    unique_indices=params["unique_indices"], mode=params["mode"])]
    if bodies(equation) or primitive is jcore.primitives.custom_lin_p:
        return _typed_bound(equation, given)
    if (primitive is jax.lax.convert_element_type_p and jnp.issubdtype(operands[0].dtype, jnp.floating)
            and jnp.issubdtype(params["new_dtype"], jnp.floating)):
        target = _wide_dtype(params["new_dtype"])
        if params.get("sharding") is None:
            return [operands[0].astype(target)]
        return bound(equation, operands[:1], {**params, "new_dtype": target})
    if primitive in (jax.lax.dot_general_p, jcore.primitives.ragged_dot_general_p):
        preferred = params.get("preferred_element_type")
        params = params if preferred is None else {**params, "preferred_element_type": _wide_dtype(preferred)}
    return bound(equation, operands, params)


def _widened_branch(branch: jcore.Jaxpr, tangent: list[bool], needed: list[bool], memo: dict,
                    *operands) -> list:
    """A branch of a linear program's `cond` carried wide where its sums need (`_widened`), its constants its
    own, every result widened, as each branch's must be one type."""
    return [_wide_value(value) for value in _widened(branch, branch.consts, operands, tangent, needed, memo)]


def narrowed_products(jaxpr: jcore.Jaxpr, upcast: Mapping[jcore.Var, _Upcast] | None = None) -> jcore.Jaxpr:
    """`jaxpr` with each product (`dot_general`) whose float32 operands are exact upcasts of one narrow
    dtype's values (`NARROW`), and whose others are that dtype's, reading those operands in that dtype, its
    result dtype its own (`preferred_element_type`): the same products, each exact, summed in float32, at the
    narrow inputs' rate on a tensor core rather than float32's. An operand the upcast made directly is read
    as the value it upcast; one an upcast's value moved to (`LAYOUT`), or one an upcast placed apart from
    its source (its `sharding`), is rounded back where it lies, exactly, its placement kept. A product
    reading any float32 value no upcast made, or stating its algorithm (a `DotAlgorithmPreset` names its
    inputs' dtypes), is left as it is; `jaxpr` itself where none changes. Each program a call the widening
    keeps or a branch runs within it is narrowed too (`NARROWED_BODIES`: a jit a widened call keeps, a
    checkpoint's, a span's, a branch's; row 15862), each binder its caller passes an exact upcast (`upcast`,
    by binder) one there too, rounded back where a product reads it, as a moved one is: the call's operands
    and their types stay as they are. A loop's body, a custom rule's primal (whose rule's own programs stay
    as they are) and a native kernel's body, which XLA never sees, stay as written."""
    exact: dict[jcore.Var, _Upcast] = {binder: found._replace(source=None)
                                       for binder, found in (upcast or {}).items()}
    equations, changed = [], False
    for equation in jaxpr.eqns:
        if equation.primitive in NARROWED_BODIES:
            # A branch's binders are its operands past the index; a call's, its operands one for one.
            operands = equation.invars[1:] if equation.primitive is jax.lax.cond_p else equation.invars

            def inner(body: jcore.Jaxpr, operands=operands) -> jcore.Jaxpr:
                passed = {binder: exact[atom] for binder, atom in zip(body.invars, operands, strict=True)
                          if computed(atom) and atom in exact}
                return narrowed_products(body, passed)

            params = with_bodies(equation.params, inner)
            if any(params[key] is not value for key, value in equation.params.items()):
                equation = with_bodies_of(equation, params)
                changed = True
        first = equation.invars[0] if equation.invars else None
        given = first if computed(first) else None
        held = None if given is None else exact.get(given)
        source = None if given is None else _typed(given)
        made = _typed(equation.outvars[0]) if equation.outvars else None
        if (equation.primitive is jax.lax.convert_element_type_p and source is not None and made is not None
                and source.dtype in NARROW and made.dtype == jnp.float32):
            # An upcast that places its value too (`sharding`) is read past only by rounding back its placed
            # value: its source lies where the product would take another placement from.
            placed = equation.params.get("sharding") is not None
            exact[equation.outvars[0]] = _Upcast(jnp.dtype(source.dtype), equation, None if placed else given)
        elif equation.primitive in LAYOUT and held is not None:
            exact[equation.outvars[0]] = held._replace(source=None)
        elif (equation.primitive is jax.lax.dot_general_p and made is not None
              and _states_no_algorithm(equation)):
            operands = equation.invars[:2]
            upcasts = [exact.get(atom) if computed(atom) else None for atom in operands]
            types = [_typed(atom) for atom in operands]
            dtypes = {None if typed is None else jnp.dtype(typed.dtype) if found is None else found.dtype
                      for typed, found in zip(types, upcasts, strict=True)}
            if len(dtypes) == 1 and dtypes <= set(NARROW) and any(upcasts):
                read = []
                for atom, typed, found in zip(operands, types, upcasts, strict=True):
                    if found is None or found.source is not None or typed is None:
                        read.append(atom if found is None or found.source is None else found.source)
                        continue
                    rounded = jcore.Var(typed.update(dtype=found.dtype))
                    params = {**found.upcast.params, "new_dtype": found.dtype}
                    if "sharding" in params:
                        params["sharding"] = None
                    # The rounding back is the product's own: its context (placement, XLA metadata) and
                    # source, never the upcast's, which may lie in its caller.
                    equations.append(found.upcast.replace(invars=[atom], outvars=[rounded], params=params,
                                                          ctx=equation.ctx, source_info=equation.source_info))
                    read.append(rounded)
                params = {**equation.params, "preferred_element_type": made.dtype}
                equation = equation.replace(invars=[*read, *equation.invars[2:]], params=params)
                changed = True
        equations.append(equation)
    return jaxpr.replace(eqns=equations) if changed else jaxpr


def _typed(atom) -> ShapedArray | None:
    """`atom`'s array type (`narrowed_products`); None for a value of no array's type (a token's)."""
    aval = atom.aval
    return aval if isinstance(aval, ShapedArray) else None


def _states_no_algorithm(equation: jcore.JaxprEqn) -> bool:
    """Whether a product's `precision` is none or JAX's precisions alone, no algorithm naming its inputs'
    dtypes (`narrowed_products`)."""
    precision = equation.params.get("precision")
    return precision is None or (isinstance(precision, tuple) and all(
        each is None or isinstance(each, jax.lax.Precision) for each in precision))
