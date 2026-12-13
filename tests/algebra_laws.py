"""Law certificates of a derived algebra (docs/design/algebra.md §6.9): the laws every mainloop's schedule
relies on, proven over the reals with SymPy for a declaration's derived forms before any form is emitted.

For forms `init`, `step`, `merge` and `finish` (`dew.algebra.forms.Derived`) over states `a`, `b`, `c` and
tiles `t`, `u`:

- `identity`: `merge(init, a) = a = merge(a, init)`;
- `associative`: `merge(merge(a, b), c) = merge(a, merge(b, c))`;
- `consistent`: `step(a, t) = merge(a, step(init, t))`, a tile folded into a state as a walk of it merged;
- `declared`: `finish(step(step(init, t), u)) = f(t ++ u)`, the walk computing the declared function `f`
  over the tiles joined along the walked axis.

Together they prove schedule independence: by `consistent` and `associative` every walk of the same tiles,
in any chunking, merged in any tree (a split walk's fix-up, a split decode's combine), reaches the one state,
and by `declared` its finish is the function; `finish` commuting with any split follows, as it is applied to
equal states. A metamorphic test then only samples what this proves.

The proof is over the reals: each form traced and its program evaluated over SymPy symbols, every element
its own symbol, a dtype's largest magnitude read as a finite value below every other (`LEAST`: the empty
state's anchor, whose weights vanish, as its exponentials underflow); each comparison the sides hold decided
each way in turn (`_cases`; a row that sees no key, where the declared softmax is 0/0, is no case), each
maximum and minimum by each order of the values it compares (`_orderings`), and the two sides' difference
zero as a rational function of exponentials (`_zero`). A certificate is a reduced-tile proof, shared by a
kernel's tile whose forms' structure (`skeleton`) and pattern of equal extents are the small tile's
(tests/test_algebra_laws.py); that a law proven at three walked elements holds at a kernel's extents is not
proven."""

import functools
import itertools
import math
from collections.abc import Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import sympy
from egglog import declarations
from jax.extend import core as jcore
from sympy.core.exprtools import factor_terms
from sympy.core.function import expand
from sympy.core.mul import Mul
from sympy.core.numbers import oo
from sympy.core.relational import Relational
from sympy.core.sorting import default_sort_key
from sympy.core.sympify import sympify
from sympy.functions.elementary.miscellaneous import Max, Min

from dew.algebra import SATURATION, forms, terms, walks
from dew.nn import programs

LAWS = ("identity", "associative", "consistent", "declared")


class Unlawful(ValueError):
    """A derived algebra whose forms break a law: the law (`law`) and the elements that differ."""

    def __init__(self, law: str, detail: str):
        super().__init__(f"the derived forms break {law}: {detail}")
        self.law = law


def certify(*, init: Callable, step: Callable, merge: Callable, finish: Callable, declared: Callable,
            shapes: Mapping, walked: Mapping[str, int], mapped: Callable | None = None,
            anchored: bool = False) -> None:
    """`LAWS` proven for forms `init(shapes)`, `step(state, tiles)`, `merge(a, b, shapes=)` and
    `finish(state, tiles, shapes=)` at `shapes`, `declared(**operands)` the function over the
    whole operands, each traced at its operands' own dtypes; `Unlawful` where a law fails. An output along the
    walked axis, which `finish` gives as None, is each tile's own (`mapped(tiles)`, `Derived.mapped`): the
    tiles' joined along it are the declared function's. A walk whose step keeps its anchor past a lag
    (`anchored`, `derive.Reduction.lag`) reaches one state up to its anchor (each sum at the anchor it
    carries), so its states' laws compare the two sides re-anchored at the larger of their anchors: each
    merged with an empty state held there (an anchor its empty state holds at the least value, its sums
    nothing)."""
    empty = init(shapes)
    tile_types = {name: jax.ShapeDtypeStruct(shape, dtype) for name, (shape, dtype) in shapes.items()}
    if not empty:
        # A declaration that carries no state walks nothing: each tile's forms are its function's (a tile
        # declaration's, its positions the tile's own), and the walk's laws hold of no state.
        tile = _symbolic_tiles(shapes, "t0")
        _equal("declared", _outputs(_evaluate(mapped, (tile_types,), (tile,))),
               _outputs(_evaluate(lambda given: declared(**given), (tile_types,), (tile,))))
        return
    state_types = tuple(jax.ShapeDtypeStruct(np.shape(part), part.dtype) for part in empty)
    # Each tile's walked operands its own, its others whole and shared, as a walk's tiles hold them.
    first = _symbolic_tiles(shapes, "t0")
    tiles = [first, {name: first[name] if name not in walked else value
                     for name, value in _symbolic_tiles(shapes, "t1").items()}]
    states = [_symbolic_state(empty, f"s{index}") for index in range(3)]
    whole = {name: first[name] for name in shapes if name not in walked}
    whole_types = {name: tile_types[name] for name in whole}

    merging = _program(lambda x, y, given: merge(x, y, given, shapes=shapes),
                       (state_types, state_types, whole_types))
    stepping = _program(step, (state_types, tile_types))

    def merged(a, b):
        return merging(a, b, whole)

    def stepped(state, tile):
        return stepping(state, tile)

    # A finish reads no walked operand, its others whole.
    def finished_of(state, given):
        return finish(state, {**dict.fromkeys(walked), **given}, shapes=shapes)

    finishing = _program(finished_of, (state_types, whole_types))
    empty_symbols = tuple(_constant(part) for part in empty)
    anchors = [any(element in (-oo, LEAST) for element in np.ravel(part)) for part in empty_symbols]
    larger = np.frompyfunc(lambda first, second: _extremum(Max, first, second), 2, 1)

    def alike(law, first, second):
        if anchored:
            held = tuple(np.asarray(larger(mine, theirs), object) if anchor else nothing
                         for mine, theirs, nothing, anchor in zip(first, second, empty_symbols, anchors,
                                                                  strict=True))
            first, second = merged(first, held), merged(second, held)
        _equal(law, first, second)

    alike("identity", merged(empty_symbols, states[0]), states[0])
    alike("identity", merged(states[0], empty_symbols), states[0])
    alike("associative", merged(merged(states[0], states[1]), states[2]),
          merged(states[0], merged(states[1], states[2])))
    alike("consistent", stepped(states[0], tiles[0]), merged(states[0], stepped(empty_symbols, tiles[0])))
    walked_state = stepped(stepped(empty_symbols, tiles[0]), tiles[1])
    joined = {name: np.concatenate([tiles[0][name], tiles[1][name]], axis=walked[name])
              if name in walked else tiles[0][name] for name in shapes}
    joined_types = {name: jax.ShapeDtypeStruct(np.shape(value), shapes[name][1])
                    for name, value in joined.items()}
    finished = _outputs(finishing(walked_state, whole))
    theirs = _outputs(_evaluate(lambda tile: declared(**tile), (joined_types,), (joined,)))
    mapping = _program(mapped, (tile_types,)) if mapped else None
    along = [_outputs(mapping(tile)) for tile in tiles] if mapping else None
    for index, (mine, their) in enumerate(zip(finished, theirs, strict=True)):
        if mine is None and along is not None:
            parts = [np.asarray(found[index], object) for found in along]
            # The walked axis: the one the joined tiles' output is longer along than a tile's.
            axis = next(axis for axis, (one, both)
                        in enumerate(zip(parts[0].shape, np.shape(their), strict=True)) if one != both)
            mine = np.concatenate(parts, axis=axis)
        _equal("declared", mine, their)


def _outputs(value) -> tuple:
    """A form's or a function's outputs as a tuple: one output alone, or each of several."""
    return value if isinstance(value, tuple) else (value,)


def skeletons(declaration, shapes: Mapping, at=None) -> tuple:
    """The typed structure of the executable forms, preserving output positions.

    Shapes come from the witness tile. Slice limits, opaque arguments and
    captured constants stay in the key because they can change the computation.
    """
    if at is None:
        _, at, *_ = walks._binding(declaration, accurate=False, saturation=SATURATION)
    made = at(shapes)
    region = made.region

    def operation(primitive, params):
        return terms.parameters_key(primitive, {k: v for k, v in params.items() if k not in SHAPES})

    def root(term):
        return None if term is None else walk(term.__egg_typed_expr__.expr)

    @functools.cache
    def walk(node):
        if not isinstance(node, declarations.CallDecl):
            return node
        ref = node.callable
        args = tuple(arg.expr for arg in node.args)
        if isinstance(ref, (declarations.MethodRef, declarations.ClassMethodRef)):
            if (ref.method_name in ("leaf", "literal") and isinstance(args[0], declarations.LitDecl)
                    and isinstance(index := args[0].value, int)):
                if ref.method_name == "literal":
                    return ref, terms.parameter_key(region.literals[index])
                if (opaque := region.made_by.get(index)) is not None:
                    eqn = opaque.equation
                    values = tuple(root(term) if term is not None else terms.parameter_key(value)
                                   for term, value in zip(opaque.inputs, opaque.literals, strict=True))
                    return operation(eqn.primitive, eqn.params), values, opaque.outputs.index(index)
                if index < len(made.consts):
                    return ref, index, terms.parameter_key(made.consts[index])
            if (ref.method_name in PARAMETERS and isinstance(args[-1], declarations.LitDecl)
                    and isinstance(slot := args[-1].value, int)):
                return ref, tuple(map(walk, args[:-1])), operation(*region.params[slot])
        return ref, tuple(map(walk, args))

    return (made.mapped, made.floors, tuple(map(terms.parameter_key, region.literal_outputs)),
            *(tuple(map(root, group)) for group in (made.steps, made.merges, made.finishes, made.outputs)))


SHAPES = frozenset({"shape", "new_sizes", "sizes"})
PARAMETERS = {op.constructor for op in terms.WRITTEN.values() if op.arity != 3}


def certified(declaration, shapes: Mapping, made) -> None:
    """Certify the same walk that supplied the witness's structure."""
    certify(init=made.init, step=made.step, merge=made.merge, finish=made.finish,
            declared=declaration.function, shapes=shapes, walked=declaration.walked_axes, mapped=made.mapped,
            anchored=declaration.lag is not None)


def _symbolic_tiles(shapes: Mapping, prefix: str) -> dict:
    """A tile of fresh real symbols by operand."""
    return {name: _symbols(f"{prefix}_{name}", shape) for name, (shape, _) in shapes.items()}


def _symbolic_state(empty: Sequence, prefix: str) -> tuple:
    """A state of fresh real symbols, shaped as the empty state's parts."""
    return tuple(_symbols(f"{prefix}_{index}", np.shape(part)) for index, part in enumerate(empty))


def _symbols(prefix: str, shape) -> np.ndarray:
    count = math.prod(shape)
    found = sympy.symbols(f"{prefix}_0:{count}", real=True) if count else ()
    return np.asarray(found, dtype=object).reshape(shape)


def _program(function: Callable, types: tuple) -> Callable:
    """`function` as a function over SymPy arrays: traced once at `types` (each argument's shapes and dtypes),
    each choice by platform its default branch (`forms.inlined`: every branch computes one real function),
    and its program evaluated over the arrays it is given (`evaluate`), in its output's structure. A form
    traces alike at the same types, so a law's sides that apply it again evaluate the one program."""
    leaves, structure = jax.tree.flatten(types)

    def flat(*values):
        nonlocal made
        result = function(*jax.tree.unflatten(structure, values))
        made = jax.tree.structure(result)
        return result

    made = None
    closed = jax.make_jaxpr(forms.inlined(flat))(*leaves)

    def run(*arguments):
        return jax.tree.unflatten(made, evaluate(closed.jaxpr, closed.consts, jax.tree.leaves(arguments)))

    return run


def _evaluate(function: Callable, types: tuple, arguments: tuple):
    """`function` over SymPy arrays `arguments`, traced at `types` (`_program`)."""
    return _program(function, types)(*arguments)


def evaluate(jaxpr: jcore.Jaxpr, consts, arguments) -> list:
    """`jaxpr`'s outputs over the reals: each array an object array of SymPy expressions, each equation its
    outputs read evaluated."""
    env: dict = {}
    env.update(zip(jaxpr.constvars, (_constant(value) for value in consts), strict=True))
    env.update(zip(jaxpr.invars, arguments, strict=True))

    def read(atom):
        return _constant(atom.val) if isinstance(atom, jcore.Literal) else env[atom]

    # Only the equations the outputs read: an inlined platform choice leaves its index unread.
    needed = programs.read_by(jaxpr, jaxpr.outvars)
    for equation in jaxpr.eqns:
        if not any(out in needed for out in equation.outvars):
            continue
        outs = _equation(equation, [read(atom) for atom in equation.invars])
        env.update(zip(equation.outvars, outs, strict=True))
    return [read(atom) for atom in jaxpr.outvars]


LARGEST = frozenset(float(jnp.finfo(dtype).max) for dtype in (jnp.float16, jnp.bfloat16, jnp.float32,
                                                               jnp.float64))
"""The floats' largest values, which the real evaluation reads as `LEAST`'s magnitude."""

LEAST = -sympy.Symbol("largest", positive=True)
"""A float's least value over the reals: finite, below every other value a law compares (`_orderings`), so
`exp(-inf - LEAST)` is 0 as a float's `exp(-inf + 3.4e38)` is, where reading it as -infinity left a NaN."""


def _constant(value) -> np.ndarray:
    """A program's constant over the reals, exactly: a float's value its dyadic rational, so the laws'
    arithmetic stays exact (a 30-digit float's left a scaled exponent's zero test undecided); a float's
    largest magnitude below every other (`LARGEST`)."""
    array = np.asarray(value)

    def real(element):
        number = float(element) if np.issubdtype(array.dtype, np.number) else int(element)
        if not math.isfinite(number):
            return sympy.oo if number > 0 else -sympy.oo
        if abs(number) in LARGEST:
            return -LEAST if number > 0 else LEAST
        if np.issubdtype(array.dtype, np.integer) or array.dtype == bool:
            return sympy.Integer(int(element))
        return sympy.Rational(number)

    return np.vectorize(real, otypes=[object])(array) if array.shape else np.asarray(real(array), object)


def _extremum(kind: type, *arguments):
    """`kind`'s (SymPy's `Max` or `Min`) extremum of `arguments` as a canonical term built unevaluated: nested
    ones of its kind flattened, numbers taken as their one extremum, its identity infinity dropped and its
    absorbing one taken, repeats once, the rest in SymPy's sorted order. SymPy's own evaluation also asks of
    each pair of symbolic arguments which is larger (`_find_localzeros`), a sign query apiece (much of a
    forward case's certificate), and `_orderings` decides every extremum by each order of its arguments
    regardless."""
    identity, absorbing = (-oo, oo) if kind is Max else (oo, -oo)
    flat: list = []
    for argument in map(sympify, arguments):
        flat.extend(argument.args if isinstance(argument, kind) else (argument,))
    if absorbing in flat:
        return absorbing
    numbers = [argument for argument in flat if argument.is_number and argument != identity]
    kept = {argument for argument in flat if not argument.is_number}
    if numbers:
        kept.add((max if kind is Max else min)(numbers))
    if not kept:
        return identity
    if len(kept) == 1:
        return next(iter(kept))
    return kind(*sorted(kept, key=default_sort_key), evaluate=False)


_ELEMENTWISE: dict[str, Callable] = {
    "add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y,
    "div": lambda x, y: x / y, "max": functools.partial(_extremum, Max),
    "min": functools.partial(_extremum, Min), "pow": lambda x, y: x ** y,
    "neg": lambda x: -x, "exp": sympy.exp, "exp2": lambda x: 2 ** x, "log": sympy.log,
    "log2": lambda x: sympy.log(x) / sympy.log(2), "log1p": lambda x: sympy.log(1 + x),
    "expm1": lambda x: sympy.exp(x) - 1, "abs": sympy.Abs,
    "sign": sympy.sign, "sqrt": sympy.sqrt, "rsqrt": lambda x: 1 / sympy.sqrt(x), "tanh": sympy.tanh,
    "logistic": lambda x: 1 / (1 + sympy.exp(-x)), "square": lambda x: x ** 2,
    "lt": sympy.Lt, "le": sympy.Le, "gt": sympy.Gt, "ge": sympy.Ge, "eq": sympy.Eq, "ne": sympy.Ne,
    "and": sympy.And, "or": sympy.Or, "not": sympy.Not,
    "is_finite": lambda x: sympy.true if x.is_finite else (sympy.false if x.is_infinite else sympy.true),
}

def _truncated(x, y) -> int:
    """An integer quotient as XLA's `div` takes it, toward zero."""
    quotient = abs(int(x)) // abs(int(y))
    return quotient if (int(x) >= 0) == (int(y) > 0) else -quotient


_INTEGRAL: dict[str, Callable] = {
    "div": _truncated, "rem": lambda x, y: int(x) - int(y) * _truncated(x, y),
    "and": lambda x, y: int(x) & int(y),
}
"""Concrete integer index arithmetic; the similarly named Boolean/real rules stay in `_ELEMENTWISE`."""

_SAME = frozenset({"convert_element_type", "copy", "copy_p", "optimization_barrier", "stop_gradient",
                   "reduce_precision"})


def _equation(equation, values) -> list:
    name, params = equation.primitive.name, equation.params
    # A call's program, read where every reader reads it (`dew.nn.programs.called`).
    inner = programs.called(equation)
    if inner is not None:
        closed = inner if isinstance(inner, jcore.ClosedJaxpr) else jcore.ClosedJaxpr(inner, ())
        return evaluate(closed.jaxpr, closed.consts, values)
    if name in _SAME:
        return list(values)
    if name == "integer_pow":
        return [np.vectorize(lambda x: x ** params["y"], otypes=[object])(values[0])]
    if name == "shift_right_arithmetic":
        width = jnp.iinfo(equation.outvars[0].aval.dtype).bits

        def shifted(x, amount):
            amount = int(amount)
            if not 0 <= amount < width:
                raise TypeError(f"arithmetic shift outside its {width}-bit width: {amount}")
            return int(x) >> amount

        return [np.vectorize(shifted, otypes=[object])(*np.broadcast_arrays(*values))]
    if name in _INTEGRAL and jnp.issubdtype(equation.outvars[0].aval.dtype, jnp.integer):
        operands = np.broadcast_arrays(*values)
        return [np.vectorize(_INTEGRAL[name], otypes=[object])(*operands)]
    if name in _ELEMENTWISE:
        operands = np.broadcast_arrays(*values)
        return [np.vectorize(_ELEMENTWISE[name], otypes=[object])(*operands)]
    if name == "select_n":
        predicate, *cases = np.broadcast_arrays(*values)

        def chosen(which, *options):
            if which in (sympy.true, sympy.false) or isinstance(which, (bool, np.bool_)):
                return options[int(bool(which))]
            if isinstance(which, sympy.Integer):
                return options[int(which)]
            return sympy.Piecewise((options[1], which), (options[0], True))

        return [np.vectorize(chosen, otypes=[object])(predicate, *cases)]
    return [_shaped(name, params, values)]


def _shaped(name: str, params: Mapping, values) -> np.ndarray:
    """A layout's or a reduction's equation over object arrays."""
    if name == "iota":
        shape, axis = params["shape"], params["dimension"]
        return np.broadcast_to(np.arange(shape[axis], dtype=object).reshape(
            [-1 if index == axis else 1 for index in range(len(shape))]), shape).astype(object)
    if not values:
        raise TypeError(f"no real evaluation of {name}{dict(params)}, which reads no operand")
    operand = values[0]
    if name == "reduce_sum":
        return np.sum(operand, axis=tuple(params["axes"]), dtype=object)
    if name in ("reduce_max", "reduce_min"):
        pick = functools.partial(_extremum, Max if name == "reduce_max" else Min)
        axes = tuple(params["axes"])
        kept = [axis for axis in range(operand.ndim) if axis not in axes]
        rows = np.transpose(operand, (*kept, *axes)).reshape(math.prod(operand.shape[a] for a in kept), -1)
        picked = np.asarray([pick(*row) for row in rows], dtype=object)
        return picked.reshape(tuple(operand.shape[axis] for axis in kept))
    if name == "broadcast_in_dim":
        laid = [1] * len(params["shape"])
        for index, axis in enumerate(params["broadcast_dimensions"]):
            laid[axis] = operand.shape[index]
        return np.broadcast_to(operand.reshape(laid), params["shape"])
    if name == "reshape":
        if params.get("dimensions") is not None:
            operand = np.transpose(operand, params["dimensions"])
        return operand.reshape(params["new_sizes"])
    if name == "transpose":
        return np.transpose(operand, params["permutation"])
    if name == "squeeze":
        return np.squeeze(operand, axis=tuple(params["dimensions"]))
    if name == "expand_dims":
        return np.expand_dims(operand, tuple(params["dimensions"]))
    if name == "concatenate":
        return np.concatenate(values, axis=params["dimension"])
    if name == "slice":
        return operand[tuple(slice(start, limit, stride) for start, limit, stride in zip(
            params["start_indices"], params["limit_indices"], params["strides"] or (1,) * operand.ndim,
            strict=True))]
    if name == "dot_general":
        return _dot(values[0], values[1], params["dimension_numbers"])
    raise TypeError(f"no real evaluation of {name}")


def _dot(x, y, dimension_numbers) -> np.ndarray:
    (contracted, other_contracted), (batch, other_batch) = dimension_numbers
    free_x = [axis for axis in range(x.ndim) if axis not in (*contracted, *batch)]
    free_y = [axis for axis in range(y.ndim) if axis not in (*other_contracted, *other_batch)]
    left = np.transpose(x, (*batch, *free_x, *contracted))
    right = np.transpose(y, (*other_batch, *other_contracted, *free_y))
    batches = math.prod(x.shape[axis] for axis in batch)
    count = math.prod(x.shape[axis] for axis in contracted)
    rows, columns = math.prod(x.shape[a] for a in free_x), math.prod(y.shape[a] for a in free_y)
    left, right = left.reshape(batches, rows, count), right.reshape(batches, count, columns)
    out = left @ right if count else np.full((batches, rows, columns), sympy.Integer(0), object)
    return out.reshape((*(x.shape[a] for a in batch), *(x.shape[a] for a in free_x),
                        *(y.shape[a] for a in free_y)))


_PROVEN: set = set()
"""The pairs of elements `_equal` has proven equal over the reals. A proof is of its two expressions alone,
whichever law, form or dtype they came by, so a pair met again is proven: a declaration's forms at another
operand dtype compute the same reals (a cast is the identity over them), and their certificates are these
proofs again."""


def _equal(law: str, mine, theirs) -> None:
    """Two structures of the same arrays, each of one shape, each element equal over the reals in every case
    of their comparisons (`_cases`) and every order of their maxima (`_orderings`), a pair proven once a
    process (`_PROVEN`); `Unlawful` with the first that differs: a value's shape is its contract, so the same
    elements laid out otherwise break the law."""
    left = [np.asarray(leaf, object) for leaf in jax.tree.leaves(mine)]
    right = [np.asarray(leaf, object) for leaf in jax.tree.leaves(theirs)]
    shapes = [part.shape for part in left], [part.shape for part in right]
    if shapes[0] != shapes[1]:
        raise Unlawful(law, f"its sides' shapes differ: {shapes[0]} and {shapes[1]}")
    for one, other in zip(left, right, strict=True):
        for pair in zip(map(sympify, one.ravel()), map(sympify, other.ravel()), strict=True):
            if pair in _PROVEN:
                continue
            # Proven over each order of the extrema as built (`_extremum`, every argument kept); a pair that
            # fails there is held to SymPy's evaluated extrema, which drop an argument another provably
            # dominates (`Max(exp(x), 0)` is `exp(x)`), so an order no real value takes refutes nothing.
            if _refuted(pair) is not None and (refuted := _refuted(_evaluated(pair))) is not None:
                raise Unlawful(law, refuted)
            _PROVEN.add(pair)


def _refuted(pair) -> str | None:
    """How `pair`'s sides differ in a case of their comparisons (`_cases`) at an order of their extrema
    (`_orderings`), None where they are equal in every one."""
    for decided, mine_case, theirs_case in _cases(*pair):
        for ordered in _orderings(mine_case - theirs_case):
            if not _zero(ordered):
                residue = sympy.expand(ordered, power_exp=True)
                return (f"where {decided}, {mine_case} against {theirs_case}, their difference {residue} at "
                        "an order of their maxima")
    return None


def _evaluated(pair) -> tuple:
    """`pair` with each extremum SymPy's own, evaluated: an argument another provably dominates dropped."""
    def own(atom):
        return type(atom)(*atom.args)

    return tuple(side.replace(lambda term: isinstance(term, (Max, Min)), own) for side in pair)


def _cases(mine, theirs):
    """Both sides with each comparison they hold (a mask's position against a key's, a sign) decided each way
    in turn, each comparison as its difference's sign (`_compared`): an identity of every assignment is one
    of every realizable one. An assignment under which the right side, the declared or the law's own, has no
    value is no case of the law."""
    compared = {relation: _compared(relation) for relation in (mine - theirs).atoms(Relational)}
    relations = sorted({relation for relation in compared.values()
                        if isinstance(relation, Relational)}, key=str)
    for truths in itertools.product((sympy.true, sympy.false), repeat=len(relations)):
        decided = dict(zip(relations, truths, strict=True))
        # Each comparison as it is written decided by its class's truth: one rewritten in place would be
        # written again by the expression holding it (a selection's condition), past the decision's reach.
        held = {relation: decided.get(each, each) for relation, each in compared.items()}
        mine_case, theirs_case = mine.xreplace(held), theirs.xreplace(held)
        if theirs_case.has(sympy.nan, sympy.zoo):
            continue
        yield decided, mine_case, theirs_case


def _compared(relation):
    """`relation` as its sides' difference against zero, that difference's exponentials split into their
    terms' (`power_exp`) and its positive factors dropped: a comparison of one value at two anchors (a
    state's sum against zero, `2**(a - m) s` and `s`) is one comparison, decided once, where two would be
    decided apart, each way, in assignments no real value takes."""
    difference = factor_terms(expand(relation.lhs - relation.rhs, power_exp=True))
    kept = [factor for factor in Mul.make_args(difference) if not factor.is_positive]
    return relation.func(Mul(*kept), 0)


def _scaled_out(expression):
    """`expression` with each maximum and minimum whose arguments share a positive rational factor (their
    contents' greatest common one, a float's least, `LEAST`, apart) taken as that factor times the extremum of
    the arguments over it: a positive scale keeps every order, so a scaled logit's maxima are ordered as its
    raw products' are, not as twice as many values (a positive factor's forward certificate ran past a CI
    task's budget with every order of both counted)."""
    def factored(atom):
        scaled = [argument for argument in atom.args if argument != LEAST]
        if not scaled:
            return atom
        factor = functools.reduce(sympy.gcd, [argument.primitive()[0] for argument in scaled])
        if not (factor.is_Rational and factor > 0 and factor != 1):
            return atom
        over = [argument if argument == LEAST else sympy.expand(argument / factor) for argument in atom.args]
        return factor * _extremum(type(atom), *over)

    return expression.replace(lambda term: isinstance(term, (sympy.Max, sympy.Min)), factored)


def _orderings(expression):
    """`expression` with each maximum and minimum it holds decided by each order of the values they compare
    (each over its arguments' positive factor, `_scaled_out`): every maximum its greatest argument by that
    order, every minimum its least, a float's least (`LEAST`) below all, so an identity of every order is
    one of every value of them (two equal values decide alike). An argument that holds a maximum of its own
    is decided again once it is taken."""
    expression = _scaled_out(expression)
    atoms = expression.atoms(sympy.Max, sympy.Min)
    if not atoms:
        yield expression
        return
    compared = sorted({argument for atom in atoms for argument in atom.args} - {LEAST}, key=str)
    # Orders that decide every extremum alike decide the expression alike: each decision once, in the order
    # its first order makes it (k arguments of one maximum, k! orders, k decisions).
    decisions = set()
    for order in itertools.permutations(compared):
        rank = {argument: place for place, argument in enumerate(order)} | {LEAST: -1}
        decided = {atom: (max if isinstance(atom, sympy.Max) else min)(atom.args, key=rank.__getitem__)
                   for atom in atoms}
        if (decision := frozenset(decided.items())) in decisions:
            continue
        decisions.add(decision)
        yield from _orderings(expression.xreplace(decided))


@functools.lru_cache(maxsize=4096)
def _zero(expression) -> bool:
    """Whether `expression` is zero over the reals. A rational function of exponentials is zero where its
    numerator over one denominator, each exponential split into its terms' (`power_exp`), expands to zero:
    the canonical test, tried first; SymPy's simplification of it, its exponentials joined, where that
    leaves a term."""
    if expression == 0:
        return True
    canonical = sympy.expand(expression, power_exp=True)
    if canonical == 0:
        return True
    numerator, _ = sympy.fraction(sympy.together(canonical))
    if sympy.expand(numerator, power_exp=True) == 0:
        return True
    joined = sympy.powsimp(sympy.expand(expression), combine="exp")
    return sympy.simplify(joined) == 0 or sympy.simplify(sympy.together(sympy.expand_power_exp(joined))) == 0
