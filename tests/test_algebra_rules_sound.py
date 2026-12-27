"""One traversal of the registered declarations. Prove the real identities at all admitted shapes,
check the published bounds at the first 64, and run check 1 in both declared directions at the
largest admitted shape. Shape and dtype facts have independent NumPy and JAX oracles."""

import functools
import itertools
import math
import zlib

import algebra_laws as laws
import jax
import jax.numpy as jnp
import numpy as np
import pytest
import rime as _rime
import sympy
from jax import lax
from reference_error import assert_as_exact
from sympy.core.sympify import sympify

from dew._rime import pricing, terms
from dew._rime.algebra import Term, TypedJobBuilder, func_id, rel_id
from dew.algebra import rules

_TERM_METHOD = {op: name for name, op in Term._CONSTRUCTOR_OPS.items()}

SHAPES = ((), (2,), (3,), (2, 3), (3, 2), (2, 2), (2, 3, 2), (2, 2, 3))
DOTS = ({"dimension_numbers": (((1,), (0,)), ((), ()))},
        {"dimension_numbers": (((0,), (0,)), ((), ()))},
        {"dimension_numbers": (((2,), (1,)), ((0,), (0,)))},
        {"dimension_numbers": (((1,), (1,)), ((), ()))})

PLAIN = DOTS[0]["dimension_numbers"]


BROADCASTS = [{"shape": shape, "broadcast_dimensions": dims} for shape in SHAPES
              for rank in range(len(shape)) for dims in itertools.combinations(range(len(shape)), rank)]
ELEMENTWISE = ({},)


class Inadmissible(Exception):
    """An instantiation a rule's conditions or its terms' shapes do not admit."""


# Real identities ignore the operands' magnitudes, dtypes and rounding.
RANGE_FACTS = frozenset({"log2_bound", "reach", "log2_of", "sum_length", "contracted_length", "mode_power",
                         "log2_floor", "least"})
ROUNDING_FACTS = frozenset({"plain", "counting_sum", "narrowed", "same_dtype", "int8_values",
                            "exact_roundtrip"})
MAGNITUDE = object()


@functools.cache
def _unary(name: str):
    """The real function a unary equation named `name` computes, over SymPy and over NumPy."""
    symbolic = laws._ELEMENTWISE[name]
    numeric = {"exp": np.exp, "log": np.log, "log1p": np.log1p, "expm1": np.expm1, "neg": np.negative,
               "tanh": np.tanh, "abs": np.abs, "sqrt": np.sqrt, "rsqrt": lambda x: 1 / np.sqrt(x),
               "logistic": lambda x: 1 / (1 + np.exp(-x))}[name]
    return np.vectorize(symbolic, otypes=[object]), numeric


def _binary(name: str, x, y):
    """A binary equation's real value, broadcasting as XLA's elementwise equations over a scalar."""
    if name in ("max", "min"):
        pick = sympy.Max if name == "max" else sympy.Min
        if x.dtype == object or y.dtype == object:
            return np.vectorize(pick, otypes=[object])(x, y)
        return np.maximum(x, y) if name == "max" else np.minimum(x, y)
    if x.shape and y.shape and x.shape != y.shape:
        raise Inadmissible(f"{name} of {x.shape} and {y.shape}")
    # A fused multiply-add's names (`rules.CONTRACTED`) are their primitives' over the reals.
    real = rules.BOUND_AS.get(name, name)
    return {"add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide}[real](x, y)


def _dot(x, y, params):
    """`lax.dot_general` over object or float arrays: batch axes first, then the left's free, the right's
    free axes, each contracted pair summed."""
    (contracted, other_contracted), (batch, other_batch) = params["dimension_numbers"]
    for operand, axes in ((x, (*contracted, *batch)), (y, (*other_contracted, *other_batch))):
        if any(axis >= operand.ndim for axis in axes):
            raise Inadmissible("a product's axes past its operand's rank")
    if [x.shape[a] for a in contracted] != [y.shape[a] for a in other_contracted] or (
            [x.shape[a] for a in batch] != [y.shape[a] for a in other_batch]):
        raise Inadmissible("a product's axes of other extents")
    return laws._dot(x, y, params["dimension_numbers"])


def _broadcast(x, params):
    """`lax.broadcast_in_dim`."""
    target, dims = params["shape"], params["broadcast_dimensions"]
    if len(dims) != x.ndim or any(x.shape[i] not in (1, target[d]) for i, d in enumerate(dims)):
        raise Inadmissible("a broadcast of another rank or extent")
    return laws._shaped("broadcast_in_dim", params, [x])


def _summed(name: str, params, left, right, *side):
    """A product's sums' plan (`pricing.sums_plan`) as the summed set reads it (`rules._summed`), of its
    parameters and its operands' shapes: the plan's extent, its contracted axes, its sum's and each operand's
    broadcast's and transpose's parameters; whether its operands broadcast as they lie."""
    plan = pricing.sums_plan(params["dimension_numbers"], tuple(left), tuple(right))
    if name == "summed_direct":
        return plan.laid is None
    found = {"summed_extent": plan.extent, "summed_axes": plan.axes, "summed_sum": {"axes": plan.axes}}
    if name in found:
        return found[name]
    if name == "summed_spread":
        return {"shape": plan.extent, "broadcast_dimensions": plan.spreads[side[0]]}
    if plan.laid is None:
        raise Inadmissible("a product's operands broadcast as they lie, laid out by none")
    permutation = plan.laid[side[0]]
    if name == "summed_laid":
        return {"permutation": permutation}
    return tuple((left, right)[side[0]][axis] for axis in permutation)


TERM_METHODS = frozenset(form.constructor for form in terms.WRITTEN.values()) | {
    "held", "stepped", "merged", "finished"
}


def _sides(fact: dict) -> tuple[dict, dict]:
    return fact["lhs"], fact["rhs"]


class Evaluated:
    """A rule's terms' values at one instantiation: its terms' arrays (`terms`), its parameters'
    (`params`), its other variables' (`bound`); `symbolic` evaluates over SymPy, else over NumPy floats."""

    def __init__(self, arrays: dict, params: dict, symbolic: bool):
        self.arrays, self.params, self.bound, self.symbolic = arrays, params, {}, symbolic

    def value(self, expr: dict):
        kind = expr["kind"]
        if kind == "var":
            name = expr["name"]
            for held in (self.arrays, self.params, self.bound):
                if name in held:
                    return held[name]
            raise KeyError(name)
        if kind in ("int", "float", "str"):
            return expr["value"]
        if kind == "call":
            return self.call(expr)
        raise TypeError(f"no value of a {kind!r}")

    def call(self, expr: dict):
        op, args = expr["op"], expr["args"]
        if op in _TERM_METHOD:
            return self.method(_TERM_METHOD[op], args)
        if op == "vec-of":
            return tuple(self.value(arg) for arg in args)
        if op == "vec-empty":
            return ()
        if op == "vec-get":
            return self.value(args[0])[self.value(args[1])]
        if op == "vec-length":
            return len(self.value(args[0]))
        if op == "vec-remove":
            vec, idx = self.value(args[0]), self.value(args[1])
            return tuple(size for index, size in enumerate(vec) if index != idx)
        if op in ("+", "max", "<="):
            return MAGNITUDE
        return self.function(op, args)

    def method(self, name: str, args):
        values = [self.value(arg) for arg in args]
        if any(value is MAGNITUDE for value in values):
            return MAGNITUDE
        found = self._method(name, values)
        # A 0-d array's arithmetic gives a scalar: an array again.
        if isinstance(found, (sympy.Basic, float, int, np.generic)) and name in TERM_METHODS:
            return np.asarray(found, dtype=object if self.symbolic else float)
        return found

    def _method(self, name: str, values: list):
        if name in ("held", "stepped", "merged", "finished"):
            return values[0]
        if name == "binary":
            x, op, y, _ = values
            return _binary(op, x, y)
        if name == "compare":
            x, op, y, _ = values
            if self.symbolic:
                relation = {"lt": sympy.Lt, "gt": sympy.Gt, "eq": sympy.Eq}[op]
                return np.vectorize(lambda a, b: relation(a, b, evaluate=False), otypes=[object])(x, y)
            return {"lt": np.less, "gt": np.greater, "eq": np.equal}[op](x, y)
        if name == "unary":
            x, op, param = values
            if op == "integer_pow" and param == "reciprocal":
                return 1 / x
            symbolic, numeric = _unary(op)
            return symbolic(x) if np.asarray(x).dtype == object else numeric(x)
        if name == "convert":
            return values[0]
        if name == "dot":
            return _dot(values[0], values[1], values[2])
        if name == "shaped":
            x, kind, params = values
            if kind == "broadcast_in_dim" and "shape" in params:
                return _broadcast(x, params)
            if kind == "transpose" and "permutation" in params:
                if len(params["permutation"]) != x.ndim:
                    raise Inadmissible("a transpose of another rank")
                return np.transpose(x, params["permutation"])
            raise Inadmissible(f"a {kind} of another's parameters")
        if name == "reduce":
            x, monoid, axes, _ = values
            if any(axis >= x.ndim for axis in axes):
                raise Inadmissible("a reduction past its operand's rank")
            if monoid == "sum":
                return np.sum(x, axis=tuple(axes))
            if monoid in ("max", "min"):
                return _extreme(x, axes, monoid, symbolic=self.symbolic)
            raise TypeError(monoid)
        if name == "select":
            predicate, false, true = values
            if self.symbolic:
                return np.vectorize(lambda p, f, t: sympy.Piecewise((t, p), (f, True)), otypes=[object])(
                    predicate, false, true)
            return np.where(predicate, true, false)
        if name == "clamp":
            # XLA's clamp: the minimum of its upper bound and the maximum of its operand and lower bound.
            lower, operand, upper = values
            return _binary("min", _binary("max", operand, lower), upper)
        raise TypeError(f"no method {name}")

    def function(self, name: str, args):
        if name in RANGE_FACTS:
            return MAGNITUDE
        values = [self.value(arg) for arg in args]
        if name in ("dtype", "param_dtype"):
            # The symbolic operands are widened for solving; both sides instantiate the float32 law.
            return "float32"
        if name == "shape":
            return tuple(values[0].shape)
        if name == "along":
            params, axis = values
            rank = len(params["shape"])
            return params["broadcast_dimensions"] == tuple(a for a in range(rank) if a != axis)
        if name == "lifted":
            extent, axis = values
            return {"shape": tuple(extent), "broadcast_dimensions": (axis,)}
        if name == "matrix_product":
            (left, right), batches = values[0]["dimension_numbers"]
            if left != (1,) or right not in ((0,), (1,)) or batches != ((), ()):
                raise Inadmissible("not a nonbatched matrix product over the left columns")
            return 1 - right[0]
        if name in ("exact_int8_product", "dyadic_scale"):
            return True
        if name == "matrix":
            return values[0].ndim == 2
        if name in ("plain_of", "swap_of"):
            # Defined of a product of its left operand's first axis contracted alone (`carry._products`).
            if values[0].get("dimension_numbers") != DOTS[1]["dimension_numbers"]:
                raise Inadmissible(f"{name} of another product")
            return {"dimension_numbers": PLAIN} if name == "plain_of" else {"permutation": (1, 0)}
        if name == "stock":
            return values[0]
        if name.startswith("summed_"):
            return _summed(name, *values)
        if name == "unit":
            return np.shape(values[0]) == () and bool(np.asarray(values[0]) == 1)
        if name in ("normal_scale", "positive_scale"):
            # Its witness is positive (`_instantiations`): a scalar of it the fact's own.
            return np.shape(values[0]) == ()
        if name == "positive":
            # Its witness is positive (`_instantiations`), a root's domain, of any shape.
            return True
        if name == "reads":
            return 1
        if name in ROUNDING_FACTS:
            return True
        raise TypeError(f"no function {name}")

    def holds(self, fact: dict) -> bool:
        """Whether `fact`, a condition, holds, binding a variable it names."""
        if fact["kind"] == "expr":
            found = self.value(fact["expr"])
            return True if found is MAGNITUDE else bool(found)
        left, right = _sides(fact)
        for side, other in ((left, right), (right, left)):
            if side["kind"] == "var" and not any(
                    side["name"] in held for held in (self.arrays, self.params, self.bound)):
                self.bound[side["name"]] = self.value(other)
                return True
        found, other = self.value(left), self.value(right)
        if found is MAGNITUDE or other is MAGNITUDE:
            return True
        if isinstance(found, np.ndarray) or isinstance(other, np.ndarray):
            return np.shape(found) == np.shape(other) and bool(np.all(found == other))
        return found == other


_ALL_AST = {rs["name"]: rs for rs in _rime.algebra_rulesets_ast()}
_ALL_AST["facts"] = _rime.algebra_facts_ruleset_ast()
SETS = {name: _ALL_AST[name] for name in (*rules.qualified(), "facts", "carried", "carrying")}


def _parts(rule: dict) -> tuple:
    """A rule's matched term, its conditions and its actions: a rewrite's sides as a match and a union."""
    if rule["kind"] in ("rewrite", "birewrite"):
        return ("", rule["lhs"]), list(rule["when"]), [("union", (rule["lhs"], rule["rhs"]))]
    matched, conditions = None, []
    for fact in rule["facts"]:
        if matched is None and fact["kind"] == "eq":
            left, right = _sides(fact)
            if left["kind"] == "var" and _is_term(right):
                matched = left["name"], right
                continue
        conditions.append(fact)
    actions = []
    for action in rule["actions"]:
        if action["kind"] == "union":
            actions.append(("union", (action["lhs"], action["rhs"])))
        elif action["kind"] == "set":
            actions.append(("set", action))
        else:
            actions.append(("do", action["expr"]))
    return matched, conditions, actions


def _is_term(expr: dict) -> bool:
    """Whether `expr` is a term's call (a `Term` constructor)."""
    return expr["kind"] == "call" and expr["op"] in _TERM_METHOD


def _variables(expr: dict, found: dict) -> dict:
    """Each variable `expr` reads, by its role: a term's, an operation's name (by the method naming it), a
    reduction's axes, or a parameter's of a product, a broadcast, a transpose or an elementwise equation."""
    if expr["kind"] == "var":
        found.setdefault(expr["name"], "term")
        return found
    if expr["kind"] != "call":
        return found
    op, args = expr["op"], expr["args"]
    if op in _TERM_METHOD:
        method = _TERM_METHOD[op]
        role = {"dot": "dot", "binary": "elementwise", "unary": "elementwise", "convert": "elementwise",
                "compare": "elementwise", "reduce": "elementwise", "held": "axis"}.get(method)
        if method == "shaped":
            kind = args[1]
            role = ({"broadcast_in_dim": "broadcast", "transpose": "transpose"}[kind["value"]]
                    if kind["kind"] == "str" else "layout")
        named = {"binary": 1, "compare": 1, "unary": 1, "reduce": 1, "shaped": 1}.get(method)
        for place, arg in enumerate(args):
            if arg["kind"] != "var":
                _variables(arg, found)
            elif place == len(args) - 1 and role:
                found[arg["name"]] = role
            elif place == named:
                found[arg["name"]] = f"{method} name"
            elif method == "reduce" and place == 2:
                found[arg["name"]] = "axes"
            else:
                found.setdefault(arg["name"], "term")
        return found
    for arg in args:
        _variables(arg, found)
    return found


def _free(conditions, roles: dict, matched: str) -> set[str]:
    """Axes such as a broadcast's axis can be free in a condition."""
    bound = set(roles) | {matched}
    used = {}
    for fact in conditions:
        if fact["kind"] == "expr":
            _variables(fact["expr"], used)
        else:
            for side in _sides(fact):
                if side["kind"] == "var":
                    bound.add(side["name"])
                else:
                    _variables(side, used)
    return used.keys() - bound


CANDIDATES = {
    "dot": DOTS, "broadcast": BROADCASTS, "transpose": ({"permutation": (1, 0)},),
    "elementwise": ELEMENTWISE, "axes": ((0,), (1,), (2,)), "axis": (0, 1, 2),
    "binary name": ("add", "sub", "mul", "max", "min"), "compare name": ("lt", "eq"),
    "unary name": ("exp", "neg", "tanh"), "reduce name": ("sum", "max", "min"),
    "shaped name": ("broadcast_in_dim", "transpose"), "layout": (*BROADCASTS, {"permutation": (1, 0)}),
}


def _instantiations(matched, conditions, *, symbolic: bool):
    """Filter layouts with NumPy. Once admitted, a symbolic failure is a proof failure."""
    name, pattern = matched
    roles = _variables(pattern, {})
    roles.update(dict.fromkeys(_free(conditions, roles, name), "axis"))
    units = _named(conditions, "unit")
    positive = _positive(conditions, pattern)
    inputs = sorted(n for n, role in roles.items() if role == "term" and n not in units)
    parameters = sorted(n for n, role in roles.items() if role != "term" and n not in units)

    def operands(shapes, *, real):
        return {n: _operand(n, shape, symbolic=real, positive=n in positive)
                for n, shape in zip(inputs, shapes, strict=True)} | {
                    n: np.asarray(1, dtype=object if real else float) for n in units}

    for shapes in itertools.product(SHAPES, repeat=len(inputs)):
        concrete = operands(shapes, real=False)
        symbols = None
        for chosen in itertools.product(*(CANDIDATES[roles[n]] for n in parameters)):
            params = dict(zip(parameters, chosen, strict=True))
            run = Evaluated(concrete, params, symbolic=False)
            try:
                run.bound[name] = run.value(pattern)
                if not all(run.holds(fact) for fact in conditions):
                    continue
            except (Inadmissible, ValueError, IndexError):
                continue
            if symbolic:
                if symbols is None:
                    symbols = operands(shapes, real=True)
                run = Evaluated(symbols, params, symbolic=True)
                run.bound[name] = run.value(pattern)
                assert all(run.holds(fact) for fact in conditions)
            yield run, run.bound[name]


def _named(conditions, fact: str) -> set[str]:
    """The terms `conditions` ask `fact` of (`unit`: be the literal 1; `positive_scale`: be past zero)."""
    found = set()
    for condition in conditions:
        inner = condition["expr"] if condition["kind"] == "expr" else None
        if inner is not None and inner["kind"] == "call" and inner["op"] == fact:
            argument = inner["args"][0]
            if fact == "counting_sum" and argument["kind"] == "call":
                argument = argument["args"][0]
            if argument["kind"] != "var":
                raise TypeError(f"expected a variable for {fact}, got {argument}")
            found.add(argument["name"])
    return found


@functools.cache
def _operand(name: str, shape: tuple, symbolic: bool, *, positive: bool = False):
    """A term's value: an array of fresh real symbols (positive ones where `positive`), or of positive floats
    distinct across elements and names, so a layout or an operand confused shows in the values; read-only."""
    count = math.prod(shape)
    if not symbolic:
        arr = np.random.default_rng(zlib.crc32(name.encode())).uniform(0.5, 1.5, shape)
    else:
        symbols = sympy.symbols(f"{name}_0:{count}", real=True, positive=positive or None) if count else ()
        arr = np.asarray(symbols, dtype=object).reshape(shape)
    arr.flags.writeable = False
    return arr


def _positive(conditions, pattern) -> set[str]:
    return (_named(conditions, "positive_scale") | _named(conditions, "normal_scale")
            | _named(conditions, "positive") | _logged(pattern))


def _logged(expr: dict) -> set[str]:
    if expr["kind"] != "call":
        return set()
    if (expr["op"] == "TermUnary" and expr["args"][1]["kind"] == "str"
            and expr["args"][1]["value"] == "log"):
        return {name for name, role in _variables(expr["args"][0], {}).items() if role == "term"}
    return set().union(*map(_logged, expr["args"]))


def _converts(expr: dict) -> bool:
    """Whether `expr` holds a conversion (`Term.convert`): its formats are exercised at the narrow floats
    (`terms.WIDENED`), where a conversion to float32 and back is not the identity it is at float32."""
    if expr["kind"] != "call":
        return False
    if expr["op"] == "TermConvert":
        return True
    return any(map(_converts, expr["args"]))


def _extreme(x: np.ndarray, axes, monoid: str, *, symbolic: bool) -> np.ndarray:
    """The maximum or minimum of `x` over `axes`, each axis folded in turn (SymPy's `Max`/`Min` over
    symbols)."""
    if symbolic:
        return laws._shaped(f"reduce_{monoid}", {"axes": axes}, [x])
    return np.asarray(getattr(np, monoid)(x, axis=tuple(axes)))


def _ordered(expression):
    """`expression` at each order of the symbols its maxima and minima compare: each a base and nonnegative
    gaps above it, so SymPy decides every comparison of them (and of their positive multiples), ties among
    them; `expression` alone where it holds none."""
    compared = sorted({symbol for found in expression.atoms(sympy.Max, sympy.Min)
                       for symbol in found.free_symbols if not symbol.is_positive}, key=str)
    if not compared:
        yield expression
        return
    base = sympy.Symbol("base", real=True)
    gaps = sympy.symbols(f"gap_0:{len(compared)}", nonnegative=True)
    for order in itertools.permutations(compared):
        decided = expression.subs({symbol: base + sum(gaps[:place]) for place, symbol in enumerate(order)})
        assert not decided.atoms(sympy.Max, sympy.Min), f"undecided by an order: {decided}"
        yield decided


def _set_name(action: dict) -> str:
    """The function a `set` action writes."""
    return action["func"]


def _bound(conditions) -> dict:
    """Each variable a rule's conditions bind, by the expression they bind it to (`Evaluated.holds`)."""
    found: dict = {}
    for fact in conditions:
        if fact["kind"] == "expr":
            continue
        left, right = _sides(fact)
        for side, other in ((left, right), (right, left)):
            if side["kind"] == "var":
                found.setdefault(side["name"], other)
                break
    return found


class Traced(Evaluated):
    """A rule's terms' values as JAX computes them over `arrays`, at an instantiation its conditions admitted
    (`admitted`: its parameters, and the shapes and axes its conditions bound): each term's arithmetic JAX's
    own at its operands' dtype, and a term its conditions name (`named`: the matched one by its pattern,
    another by the expression that binds it) computed from that expression over these operands."""

    def __init__(self, admitted: Evaluated, arrays: dict, named: dict):
        super().__init__(arrays, admitted.params, symbolic=False)
        self.bound = {name: value for name, value in admitted.bound.items()
                      if not isinstance(value, np.ndarray)}
        self.named = named

    def value(self, expr: dict):
        if expr["kind"] == "var" and not any(
                expr["name"] in held for held in (self.arrays, self.params, self.bound)):
            return self.value(self.named[expr["name"]])
        return super().value(expr)

    def _method(self, name: str, values: list):
        if name == "convert":
            x, target = values
            # The reference arm is evaluated again over reals by widening its inputs.
            if x.dtype == jnp.float64:
                return x
            return x.astype(jnp.float32 if target == "convert_float32" else target)
        if name in ("binary", "compare"):
            x, op, y, _ = values
            return getattr(lax, rules.BOUND_AS.get(op, op))(x, y)
        if name == "unary":
            x, op, param = values
            if op == "integer_pow" and param == "reciprocal":
                return lax.integer_pow(x, -1)
            return getattr(lax, op)(x)
        if name == "dot":
            return lax.dot_general(values[0], values[1], values[2]["dimension_numbers"])
        if name == "shaped":
            x, op, params = values
            if op == "transpose":
                return lax.transpose(x, params["permutation"])
            return lax.broadcast_in_dim(x, params["shape"], params["broadcast_dimensions"])
        if name == "reduce":
            x, op, axes, _ = values
            return getattr(lax, f"reduce_{op}")(x, tuple(axes))
        if name == "select":
            predicate, false, true = values
            return jnp.where(predicate, true, false)
        if name == "clamp":
            return lax.clamp(*values)
        return super()._method(name, values)


def _power(expr: dict, bound, powers: dict, evaluated: Evaluated) -> int:
    """A stated power's value: each term's `log2_bound` its assigned power, `log2_of(n)` `ceil(log2 n)`."""
    kind = expr["kind"]
    if kind == "int":
        return expr["value"]
    if kind == "var":
        return _power(bound[expr["name"]], bound, powers, evaluated)
    op, args = expr["op"], expr["args"]
    if op in ("+", "max"):
        values = [_power(arg, bound, powers, evaluated) for arg in args]
        return {"+": sum, "max": max}[op](values)
    if op == "log2_bound":
        return powers[args[0]["name"]]
    if op == "log2_of":
        return max(int(evaluated.value(args[0])) - 1, 0).bit_length()
    if op == "sum_length":
        reduced = args[0]
        operand, axes = evaluated.value(reduced["args"][0]), evaluated.value(reduced["args"][2])
        return max(math.prod(np.shape(operand)[axis] for axis in axes) - 1, 0).bit_length()
    if op == "contracted_length":
        # The elements each output of the product sums: its left operand's contracted axes.
        product = args[0]
        (contracting, _), _ = evaluated.value(product["args"][2])["dimension_numbers"]
        length = math.prod(np.shape(evaluated.value(product["args"][0]))[axis] for axis in contracting)
        return max(length - 1, 0).bit_length() + _mode_power(evaluated.value(product["args"][2]))
    if op == "mode_power":
        return _mode_power(evaluated.value(args[0]))
    raise TypeError(op)


def _mode_power(params) -> int:
    """The powers a product of `params` adds for its mode, as the engine reads it
    (`terms.contraction_slack`) of fp32 operands; a mode whose rounding nothing states admits no rule."""
    slack = terms.contraction_slack(params.get("precision"), jnp.float32, jnp.float32)
    if slack is None:
        raise Inadmissible("a product of a mode whose rounding nothing states")
    return slack


def _shape_fact(matched, conditions, actions):
    if matched is None:
        # A value is a matrix exactly when the array has two axes.
        matrix_rel = rel_id("matrix")
        for shape in SHAPES:
            with _rime.RimeNativeSession() as session:
                builder = TypedJobBuilder()
                term = terms.Term.leaf(0)
                h = builder.bind(term)
                builder.emit_set("shape", (term,), tuple(shape))
                session.ingest_delta(*builder.take_delta())
                session.saturate_term([], 1, 1)
                assert session.check_rel(matrix_rel, [h]) == (np.ones(shape).ndim == 2), shape
        return
    proven = False
    for evaluated, value in _instantiations(matched, conditions, symbolic=False):
        for kind, action in actions:
            if kind == "set":
                assert tuple(evaluated.value(action["rhs"])) == np.shape(value)
        proven = True
    assert proven, "no admissible shapes"


DTYPES = (jnp.bfloat16, jnp.float16, jnp.float32, jnp.float64, jnp.int8, jnp.uint8, jnp.int16, jnp.uint16,
          jnp.int32, jnp.uint32, jnp.int64, jnp.uint64)


def _dtypes(dtype):
    """Each term's dtype the facts infer from its leaves' and its parameters' alone is JAX's, over a program
    of `dtype` operands that sums, selects, clamps, converts, bitcasts and multiplies accumulating wider."""
    dtype = jnp.dtype(dtype)
    wider = {2: jnp.float32} if jnp.issubdtype(dtype, jnp.floating) else {1: jnp.int32, 2: jnp.int32}
    if jnp.issubdtype(dtype, jnp.unsignedinteger):
        wider = {1: jnp.uint32, 2: jnp.uint32}
    other = {1: jnp.int8, 2: jnp.int16, 4: jnp.int32, 8: jnp.int64}[dtype.itemsize]
    if jnp.issubdtype(dtype, jnp.signedinteger):
        other = {1: jnp.uint8, 2: jnp.uint16, 4: jnp.uint32, 8: jnp.uint64}[dtype.itemsize]

    def layer(x, w):
        total = jnp.broadcast_to(jnp.sum(x, axis=-1, keepdims=True, dtype=x.dtype), x.shape)
        selected = lax.select(x < total, -(x + x), total)
        return (lax.clamp(jnp.zeros((), x.dtype), selected, jnp.ones((), x.dtype)),
                jnp.isfinite(selected.astype(jnp.float32)),
                lax.dot(x, w, preferred_element_type=wider.get(dtype.itemsize, dtype)),
                lax.bitcast_convert_type(selected, other))

    with jax.enable_x64(new_val=True):
        region = terms.region(jax.make_jaxpr(layer)(jax.ShapeDtypeStruct((4, 8), dtype),
                                                    jax.ShapeDtypeStruct((8, 4), dtype)))
    dtype_func = func_id("dtype")
    with _rime.RimeNativeSession() as session:
        builder = TypedJobBuilder()
        for term, _ in region.shapes:
            builder.bind(term)
            if terms.key(term) in region.literal_keys or terms.args_of(term, terms.Term.leaf) is not None:
                builder.emit_set("dtype", (term,), np.dtype(region.dtypes[terms.key(term)]).name)
        for i, (primitive, params) in enumerate(region.params):
            if (fact := pricing.dtype_parameter(region, i, primitive, params)) is not None:
                kind, args, rhs = fact
                if kind == "rel":
                    builder.emit_relation(str(args[0]), *args[1:])
                elif rhs is not None:
                    builder.emit_set(str(args[0]), args[1:], rhs)
        session.ingest_delta(*builder.take_delta())
        session.saturate_term([], 1, 1)
        for term, _ in region.shapes:
            expected = np.dtype(region.dtypes[terms.key(term)]).name
            h = builder.handle_of(term)
            assert h is not None
            assert session.lookup_str(dtype_func, [h]) == expected, (
                dtype, term, expected,
            )


def _magnitude(action: dict, evaluated, matched, conditions):
    """A rewrite's new intermediate fits the range it publishes under every assignment of its inputs' bounds
    (a counting sum's operands bounded by one), all read from one traced region, each assignment's operands
    its own."""
    names = sorted(evaluated.arrays)
    counted = _named(conditions, "counting_sum")
    assignments = sorted({tuple(0 if name in counted else power
                                for name, power in zip(names, chosen, strict=True))
                          for chosen in itertools.product((3, 5, 0), repeat=len(names))})
    bound = {matched[0]: matched[1], **_bound(conditions)}

    def compute(*operands):
        return [Traced(evaluated, dict(zip(names, operands[at:at + len(names)], strict=True)), bound).value(
            action["args"][0]) for at in range(0, len(operands), len(names))]

    inputs = [jax.ShapeDtypeStruct(evaluated.arrays[name].shape, jnp.float32) for name in names]
    shapes = inputs * len(assignments)
    limits = {at: 2.0 ** power for at, power in enumerate(itertools.chain(*assignments))}
    proof = terms.analyze(jax.make_jaxpr(compute)(*shapes), limits)
    for required, powers in zip(proof.output_bounds(), assignments, strict=True):
        stated = _power(action["rhs"], bound, dict(zip(names, powers, strict=True)), evaluated)
        assert required is not None and stated >= required, (stated, required, powers)


def _symbols(value):
    return {symbol for entry in np.asarray(value, dtype=object).flat
            for symbol in sympify(entry).free_symbols}


def _identity(difference):
    return all(laws._zero(case) for case in _ordered(sympify(difference)))


def _on_par(label, matched, conditions, unions, admitted, both):
    """Lift a small layout from 2 and 3 to 16 and 24 without changing any axis relation."""
    units = _named(conditions, "unit")
    positive = _positive(conditions, matched[1])
    counted = _named(conditions, "counting_sum")
    exact = _named(conditions, "dyadic_scale")
    integers = _named(conditions, "int8_values")
    names = sorted(admitted.arrays.keys() - units)
    named = {matched[0]: matched[1], **_bound(conditions)}

    def widened(shape):
        return tuple(8 * size for size in shape)

    params = {k: dict(p, shape=widened(p["shape"])) if isinstance(p, dict) and "shape" in p else p
              for k, p in admitted.params.items()}
    arrays = {n: _operand(n, widened(x.shape), symbolic=False) for n, x in admitted.arrays.items()}
    arrays.update({n: np.asarray(1.) for n in units})
    wide = Evaluated(arrays, params, symbolic=False)
    wide.bound[matched[0]] = wide.value(matched[1])
    assert all(wide.holds(condition) for condition in conditions), label

    # A round-trip condition names a pair of casts in the matched term.
    # Bind their actual parameter slots, including the return to the source dtype.
    rounds = _named(conditions, "exact_roundtrip")
    narrow = {name for name, expr in named.items()
              if expr["kind"] == "call" and expr["op"] == "narrowed"}

    def draw(seed, dtype):
        rng = np.random.default_rng(seed)
        operands = []
        for name in names:
            shape = arrays[name].shape
            value = 2.0 ** rng.integers(-3, 4, shape) if name in exact else rng.standard_normal(shape)
            if name in counted:
                value = rng.integers(0, 2, shape)
            if name in integers:
                value = rng.integers(-128, 128, shape)
            operands.append(jnp.asarray(np.abs(value) + 0.5 if name in positive else value, dtype))
        return tuple(operands)

    def side(expr):
        @jax.jit
        def computed(*operands):
            given = dict(zip(names, operands, strict=True))
            given.update({unit: jnp.ones((), operands[0].dtype) for unit in units})
            return Traced(wide, given, named).value(expr)
        return computed

    union_exprs = [expr for pair in unions for expr in pair]
    for dtype in terms.WIDENED if any(map(_converts, (matched[1], *union_exprs))) else (jnp.float32,):
        for name in narrow:
            wide.bound[name] = dtype
        for name in rounds:
            outer = named[name]
            if outer["kind"] != "call" or outer["args"][0]["kind"] != "call":
                raise TypeError("a round trip needs two conversions")
            inner = outer["args"][0]
            for cast, target in ((inner, jnp.float32), (outer, dtype)):
                slot = cast["args"][1]
                if slot["kind"] != "var":
                    raise TypeError("a conversion needs a dtype parameter")
                wide.params[slot["name"]] = target
        drawn = functools.partial(draw, dtype=dtype)
        case = f"{label} {jnp.dtype(dtype).name}"
        for lhs_expr, rhs_expr in unions:
            left = side(lhs_expr)
            right = side(rhs_expr)
            written = _formats(left, drawn)
            # The value in the format the program holds it in (a widened sum's returned to its narrow
            # float), which check 1 alone passes where a rewrite returns it wider and finer.
            assert (made := _formats(right, drawn)) == written, (case, made, written)
            assert_as_exact(right, left, drawn, case, seeds=16)
            if both:
                assert_as_exact(left, right, drawn, f"{case} back", seeds=16)


def _formats(computed, drawn) -> list:
    """Each output of `computed` over a draw's operands by its shape and dtype."""
    return [(out.shape, out.dtype) for out in jax.tree.leaves(jax.eval_shape(computed, *drawn(0)))]


def _check_rule(name, index, rule):
    matched, conditions, actions = _parts(rule)
    if name == "facts":
        if not any(kind == "set" and _set_name(action) == "dtype" for kind, action in actions):
            _shape_fact(matched, conditions, actions)
        return
    unions = [action for kind, action in actions if kind == "union"]
    stated = [action for kind, action in actions if kind == "set" and _set_name(action) == "log2_bound"]
    label = f"{name}[{index}]"
    reader = None
    if name == "carrying":
        dependency, = conditions
        left_side, right_side = _sides(dependency)
        source = left_side if left_side["kind"] == "call" else right_side
        if source["kind"] != "call" or source["args"][0]["kind"] != "var":
            raise TypeError(f"no operand of {dependency}")
        reader = source["args"][0]["name"]
    largest = None
    size = ()
    for number, (evaluated, value) in enumerate(_instantiations(matched, conditions, symbolic=True)):
        if reader is not None:
            assert _symbols(evaluated.arrays[reader]) & _symbols(value), (label, reader, number)
        # A tie keeps the first admitted layout in declaration order.
        shape = tuple(x.size * 8 ** x.ndim for x in evaluated.arrays.values())
        if largest is None or shape > size:
            largest, size = evaluated, shape
        for lhs_expr, rhs_expr in unions:
            lhs_val = evaluated.value(lhs_expr)
            rhs_val = evaluated.value(rhs_expr)
            assert np.shape(lhs_val) == np.shape(rhs_val), (label, number)
            for delta in np.asarray(lhs_val - rhs_val, dtype=object).flat:
                assert delta == 0 or _identity(delta), (label, number, delta)
        if number < 64:
            for action in stated:
                _magnitude(action, evaluated, matched, conditions)
    assert largest is not None, label
    if unions:
        _on_par(label, matched, conditions, unions, largest, rule["kind"] == "birewrite")


@pytest.mark.parametrize("name", SETS)
def test_each_rule_holds_at_its_admitted_shapes(name):
    if name == "facts":
        for dtype in DTYPES:
            _dtypes(dtype)
    group = SETS[name]
    all_rules = [rule for family in group["families"] for rule in family["rules"]]
    for index, rule in enumerate(all_rules):
        _check_rule(name, index, rule)


@pytest.mark.parametrize("taken", ["registered", "undifferentiated extrema", "carried"])
def test_a_timing_arm_leaves_out_a_default_rule_set_by_name_and_refuses_any_other_name(taken):
    """A timing arm leaving a rule set out (`rules.leaving_out`, `tools/timing_cases._algebra_arm`'s
    "without <set>") admits every set but it, a registered set's, the undifferentiated extrema's or the
    carried split's alike (`rules.leavable`); it refuses a name no set is registered under, which left out
    would leave every set in and time the arm as "every", and a development set's, which no derivation
    takes unless an arm adds it ("with <set>")."""
    every = (*rules.RULES.values(), rules.UNDIFFERENTIATED, rules.CARRIED)
    name = (next(group.name for group in rules.RULES.values() if not group.dev) if taken == "registered"
            else taken)
    with rules.leaving_out(name):
        admitted = {group.name for group in every if rules.admits(group)}
    assert admitted == {group.name for group in every} - {name}, admitted
    development = next(group.name for group in rules.RULES.values() if group.dev)
    for refused in (f"{name} misspelled", development):
        with pytest.raises(ValueError), rules.leaving_out(refused):
            pass


def test_the_oracle_proves_an_extremum_one_argument_of_which_dominates_another():
    """`max(exp(x), 0)` is `exp(x)` over the reals though an order of its arguments no real value takes leaves
    a residue (SymPy drops the dominated `0`); `max(x, 0)` against `x` is refuted."""
    from sympy.core.symbol import Symbol
    from sympy.functions.elementary.exponential import exp
    from sympy.functions.elementary.miscellaneous import Max

    x = Symbol("x", real=True)
    laws._equal("a dominated argument", np.asarray(laws._extremum(Max, exp(x), 0), object),
                np.asarray(exp(x), object))
    with pytest.raises(laws.Unlawful):
        laws._equal("an undominated argument", np.asarray(laws._extremum(Max, x, 0), object),
                    np.asarray(x, object))
