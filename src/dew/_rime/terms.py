"""The term language Dew's rewrite holds a program in (docs/design/algebra.md §6.2): one e-graph sort, `Term`,
a constructor for each kind of equation of the language, and the conversion of a jaxpr's equations into terms
and of an extracted term back into equations.

A term names its equation's primitive and refers to the primitive's other parameters by an index into the
region's table of them (`Region.params`), and a literal to its exact value in the region's table of literals,
so a rule rewrites the math and keeps each parameter and constant as the program wrote it. Every term made
from an equation states its shape (`rules.shape`), which rules read before they join or move values."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import ad_util, core as jax_core
from jax._src.literals import TypedNdArray
from jax.core import ShapedArray
from jax.extend import core as jcore

from dew._keys import extended_dtype, literal_key, parameters_key
from dew._rime import algebra as _rime_algebra
from dew._rime.algebra import AlgebraNode, NodeArg, Term
from dew._rime.algebra_proofs import (
    NOTHING,
    NOWHERE,
    UNIT as UNIT,
    WHOLE,
    Apart,
    Magnitude,
    Proven,
    _apart_of,
    _constant_apart,
    _declared,
    _declared_apart,
    _deep_nonlang,
    _deep_refine,
    _held_apart,
    _host_array,
    _magnitude,
    _NormTrack,
    _SoftmaxTrack,
    is_opaque_dtype,
    merge_proven,
    transfer_equation_proof,
)
from dew.nn import programs


@dataclasses.dataclass(frozen=True)
class Operation:
    """One of JAX's operations as the term language speaks it (§1), declared on its primitive object
    (`OPERATIONS`): its `symbol` in the language (the primitive's own name), the term it is written as
    (`kind`: a binary or unary function, a comparison, a layout change, a reduction over its `monoid`, a cast,
    a selection, a product), and what its value proves of its operand's (`_real_bound`, `_bounded`): a
    magnitude at most 1 over a real operand of any magnitude (`bounded`; over a complex one, `sin(pi/2 +
    89j)` is 2.2e38), one no larger than its operand's (`keeps_magnitude`), an integer it rounds to, no
    larger than its operand's or 1 (`integral`: `ceil(2**-126)` is 1), a bitwise result, a boolean's at most
    1 and an integer's any value of its dtype (`bitwise`: int32's `not(-2**31)` is `2**31 - 1`), a value at
    most 0 where its operand is (`keeps_sign`; a conversion where it keeps the sign, `_keeps_sign`). Which
    units an operation's work is the kernels' counter states (`operation_work.SPECIAL_FUNCTIONS`,
    `cost.work`)."""

    symbol: str
    kind: str
    monoid: str | None = None
    bounded: bool = False
    keeps_magnitude: bool = False
    integral: bool = False
    bitwise: bool = False
    keeps_sign: bool = False


OPERATIONS: dict[jcore.Primitive, Operation] = {}
"""The language's operations, each by its JAX primitive object: elementwise arithmetic and comparisons, casts,
the layout changes, the reductions a rule reads, and products (`dot_general`); an optimization barrier among
the unaries, whose value is its operand's, which no rule rewrites through (a value rounded once before its
readers, as a declaration's dropped products are). JAX's tangent sum (`add_any`) is an add only
for ordinary, equal-shape floating arrays; other equations outside the language are opaque, including
another library's primitive of the same name."""


def _speaks(kind: str, *primitives: jcore.Primitive, **facts) -> None:
    """Declares `primitives` operations of the language of `kind`, each under its own name."""
    for primitive in primitives:
        OPERATIONS[primitive] = Operation(primitive.name, kind, **facts)


_speaks("binary", jax.lax.add_p, jax.lax.sub_p, jax.lax.mul_p, jax.lax.div_p, jax.lax.max_p, jax.lax.min_p,
        jax.lax.atan2_p, jax.lax.rem_p, jax.lax.nextafter_p)
OPERATIONS[ad_util.add_jaxvals_p] = OPERATIONS[jax.lax.add_p]
_speaks("binary", jax.lax.pow_p)
_speaks("binary", jax.lax.and_p, jax.lax.or_p, jax.lax.xor_p, bitwise=True)
_speaks("unary", jax.lax.sign_p, jax.lax.integer_pow_p, jax.lax.square_p, jax.lax.erf_inv_p,
        jax.lax.is_finite_p, jax.lax.optimization_barrier_p)
_speaks("unary", jax.lax.bitcast_convert_type_p)
_speaks("unary", jax.lax.neg_p, jax.lax.abs_p, keeps_magnitude=True)
_speaks("unary", jax.lax.exp_p, jax.lax.exp2_p, jax.lax.log_p, jax.lax.log2_p, jax.lax.log1p_p,
        jax.lax.expm1_p, jax.lax.sqrt_p, jax.lax.rsqrt_p)
_speaks("unary", jax.lax.tanh_p, jax.lax.logistic_p, jax.lax.sin_p, jax.lax.cos_p, jax.lax.erf_p,
        bounded=True)
_speaks("unary", jax.lax.floor_p, jax.lax.ceil_p, jax.lax.round_p, integral=True)
_speaks("unary", jax.lax.not_p, bitwise=True)
_speaks("comparison", jax.lax.lt_p, jax.lax.le_p, jax.lax.eq_p, jax.lax.ne_p, jax.lax.ge_p, jax.lax.gt_p)
_speaks("shape", jax.lax.broadcast_in_dim_p, jax.lax.reshape_p, jax.lax.transpose_p, jax.lax.squeeze_p,
        keeps_magnitude=True, keeps_sign=True)
_speaks("reduction", jax.lax.reduce_sum_p, monoid="sum")
_speaks("reduction", jax.lax.reduce_max_p, monoid="max", keeps_magnitude=True, keeps_sign=True)
_speaks("reduction", jax.lax.reduce_min_p, monoid="min", keeps_magnitude=True, keeps_sign=True)
_speaks("cast", jax.lax.convert_element_type_p, keeps_magnitude=True, keeps_sign=True)
_speaks("select", jax.lax.select_n_p)
_speaks("clamp", jax.lax.clamp_p)
_speaks("product", jax.lax.dot_general_p)


class Written(NamedTuple):
    """How an operation of a kind is written as a term (`Term`): the constructor it is a call of, the
    operands it reads, and what the term holds of the operation beside them: its symbol, its reduction's
    monoid, or nothing where the kind has one operation."""

    constructor: str
    arity: int
    names: Literal["symbol", "monoid"] | None


WRITTEN = {"binary": Written("binary", 2, "symbol"), "comparison": Written("compare", 2, "symbol"),
           "unary": Written("unary", 1, "symbol"), "shape": Written("shaped", 1, "symbol"),
           "reduction": Written("reduce", 1, "monoid"), "cast": Written("convert", 1, None),
           "select": Written("select", 3, None), "clamp": Written("clamp", 3, None),
           "product": Written("dot", 2, None)}
"""Each kind of operation (`Operation.kind`) as its term, the one statement of the correspondence: an
equation is written as a term by it (`_term`) and a term's operation read back by it
(`operations_written`: a rule's left side's head, a stored term's parameters)."""


def _written_index() -> dict[tuple[str, str | None], tuple[Operation, ...]]:
    """Each operation of the language (`OPERATIONS`, every one declared above) under the term it is written
    as (`WRITTEN`): by the term's constructor and the name it holds (the operation's symbol, its reduction's
    monoid, or None where its kind's terms hold none), an operation two primitives declare (an add and JAX's
    tangent sum) once."""
    index: dict[tuple[str, str | None], dict[Operation, None]] = {}
    for operation in OPERATIONS.values():
        written = WRITTEN[operation.kind]
        named = None if written.names is None else (
            operation.symbol if written.names == "symbol" else operation.monoid)
        index.setdefault((written.constructor, named), {})[operation] = None
    return {key: tuple(held) for key, held in index.items()}


_WRITTEN_BY = _written_index()
"""The operations a term writes, by its constructor and the name it holds (`operations_written`)."""
_HOLDS_NAME = {written.constructor: written.names is not None for written in WRITTEN.values()}
"""Whether a term of each operation's constructor holds a name (its second argument)."""


def _symbols(chosen: Callable[[Operation], bool]) -> frozenset[str]:
    """The symbols of the language's operations `chosen` holds of."""
    return frozenset(operation.symbol for operation in OPERATIONS.values() if chosen(operation))


COMPARISONS = _symbols(lambda operation: operation.kind == "comparison")
"""The language's comparisons' symbols, read from the declarations (`OPERATIONS`)."""
RESCALE = "rescale"
"""A binary no program holds: a derived walk's rescale of a carried state from its first operand's anchor to
its second's where the declaration states its own (`derive.Reduction.rescale`), evaluated by that function
(`walks.evaluator`) and priced as an exponential (`cost.work`); no rule rewrites it."""


def reduce_of(term: Term) -> tuple[str, Hashable] | None:
    """A reduction's monoid and the key of its operand."""
    args = args_of(term, Term.reduce)
    return None if args is None else (text(args[1]), key(args[0]))


@dataclasses.dataclass
class Opaque:
    """An equation outside the language: its inputs' terms (None for a literal, kept in `literals`) and the
    leaves of its outputs."""

    equation: jcore.JaxprEqn
    inputs: list[Term | None]
    literals: list[jax.typing.ArrayLike | None]
    outputs: list[int]


@dataclasses.dataclass
class Region:
    """A jaxpr held as terms: the count of its leaves (the inputs and constants first, then the outputs of the
    equations outside the language), those equations in program order (`opaque`), each output's term (None
    for a literal output, kept in `literal_outputs`), the parameters terms refer to by index (`params`: a
    primitive and its parameters), its literals as the program holds them, value and weak type
    (`literals`), each term's shape as its equation states it (`shapes`), the longest chain of the
    language's equations (`depth`), the index of each primitive a rule may write afresh at its defaults
    (`stock`, `stocked`), each term's dtype, and each term's magnitude its equations, constants and
    declared ranges prove (`magnitudes`, by term text, `Magnitude`; None where none: an exponential of an
    operand's, a quotient's)."""

    leaves: int
    opaque: list[Opaque]
    outputs: list[Term | None]
    literal_outputs: list
    params: list[tuple[jcore.Primitive, Mapping]]
    literals: list
    shapes: list[tuple[Term, tuple[int, ...]]]
    depth: int
    equations: int
    stock: Mapping[str, int]
    dtypes: Mapping[Hashable, np.dtype]
    magnitudes: Mapping[Hashable, Magnitude | None]
    products: dict[int, Product] = dataclasses.field(default_factory=dict)
    """Each product's dtypes (`Product`) by its parameters' index (`Term.dot`'s; a rule's product its
    source's)."""
    literal_keys: frozenset[Hashable] = frozenset()
    """Each literal's term's key (`literals`' terms)."""
    indexed: dict[tuple, int] = dataclasses.field(default_factory=dict)
    """Each interned entry of `params` by what makes two entries one (`interned`)."""
    held: dict[jcore.Var, Magnitude | None] = dataclasses.field(default_factory=dict)
    """Each value's magnitude (`magnitudes`') by the jaxpr's variable that names it: what a window cut from
    the jaxpr declares of its inputs."""
    apart: dict[jcore.Var, Apart] = dataclasses.field(default_factory=dict)
    """What the jaxpr proves of each value beside its magnitude (`Apart`: a number, finite, its side and
    floor) by the variable that names it: with `held`, what a window cut from the jaxpr declares of its
    inputs (`Proven`)."""
    floors: dict[Hashable, Apart] = dataclasses.field(default_factory=dict)
    """`apart` of each term held away from zero, by term text: a number whose floor (`Apart.floor`) is
    known, the floor and side a guarded reuse reads of a divisor (`rules.log2_floor`, `rules.positive`)."""
    nonnegative: frozenset[Hashable] = frozenset()
    """Keys of terms proven nonnegative numbers (`Apart.number` and `Apart.sign > 0`)."""
    unplaced_full_fp32: frozenset[Hashable] = frozenset()
    """Keys of full-fp32 dots traced without explicit or manual placement."""
    exact_roundtrips: tuple[tuple[Term, Term], ...] = ()
    """Proven widening round trips and their original values, at the actual cast sites."""
    extents: dict[Hashable, tuple[int, ...]] = dataclasses.field(init=False)

    def __post_init__(self):
        self.extents = {}
        for term, extent in self.shapes:
            self.extents.setdefault(key(term), extent)

    @property
    def layouts(self) -> dict[int, tuple]:
        """Operand layouts that distinguish otherwise identical parameter slots."""
        return {index: key[-1] for key, index in self.indexed.items()}

    def interned(self, primitive: jcore.Primitive, values: Mapping, product: Product | None = None, *,
                 layout: tuple = ()) -> int:
        """The index of `primitive` at `values` in the region's table (`params`), added where it holds none
        (`_interned`): a rule set's own parameters (a transposed product's plain one) by the rule the
        region's equations were interned by."""
        return _interned(self.params, self.products, self.indexed, primitive, values, product, layout=layout)

    @functools.cached_property
    def made_by(self) -> dict[int, Opaque]:
        """Each leaf an equation outside the language makes (`opaque`), by its index, that equation."""
        return {leaf: opaque for opaque in self.opaque for leaf in opaque.outputs}

    def shape(self, term: Term) -> tuple[int, ...]:
        """`term`'s shape as its equation states it, a term of the region's: the one lookup of the shapes its
        terms carry (`shapes`, `extents` by `key`)."""
        return self.extents[key(term)]

    def shaped(self, term: Term, extent: tuple[int, ...]) -> None:
        """`term`, a term a derivation adds (a literal of its own), held at `extent`."""
        self.shapes.append((term, extent))
        self.extents.setdefault(key(term), extent)

    def roots(self) -> list[Term]:
        """The terms extraction chooses forms for: each output and each input of an equation outside the
        language, once each, in program order."""
        seen: dict[Hashable, Term] = {}
        for term in [*(term for opaque in self.opaque for term in opaque.inputs), *self.outputs]:
            if term is not None:
                seen.setdefault(key(term), term)
        return list(seen.values())


def key(term: AlgebraNode | NodeArg) -> Hashable:
    """Hash-consed O(1) identity key of `term` (`AlgebraNode` interns structurally equal nodes)."""
    if isinstance(term, AlgebraNode):
        return term
    return (type(term), term)


def made_by(term: AlgebraNode | NodeArg) -> str | None:
    """The constructor tag `term` is a call of, matching `ref(constructor)`, or None for a scalar value."""
    if not isinstance(term, AlgebraNode):
        return None
    return term.op


def ref(constructor: Callable | str) -> str:
    """`constructor`'s canonical tag, matching `made_by(term)`."""
    return _rime_algebra.ref_of(constructor)


def arguments(term: AlgebraNode | NodeArg) -> tuple[NodeArg, ...]:
    """`term`'s direct arguments (empty tuple for a scalar value)."""
    if not isinstance(term, AlgebraNode):
        return ()
    return term.args


@overload
def args_of[Made: AlgebraNode, *Read](
    term: Made, constructor: Callable[[*Read], Made]
) -> tuple[*Read] | None: ...


@overload
def args_of(term: AlgebraNode, constructor: frozenset[str] | str) -> tuple[NodeArg, ...] | None: ...


def args_of(term: AlgebraNode, constructor: Callable | str | frozenset[str]) -> tuple | None:
    """`term`'s arguments where it matches `constructor` (or a set of `ref` tags), else None."""
    if not isinstance(term, AlgebraNode):
        return None
    return _rime_algebra.args_of(term, constructor)


class Product(NamedTuple):
    """A product's dtypes (`Region.products`): its operands' (None where one is no array), which key its
    mode (`cost.work`), and the one it makes as traced, which its operands' dtypes and parameters fix, kept
    apart from its parameters, which the region replays as they were traced (a product of two dtypes'
    unset preferred type stays so): never another library's promotion of its operands' (NumPy's refuses a
    bfloat16 beside a float16), nor a trace of a product made for it."""

    operands: tuple[np.dtype | None, ...]
    made: np.dtype


def _interned(params: list, products: dict[int, Product], indexed: dict[tuple, int],
              primitive: jcore.Primitive, values: Mapping, product: Product | None = None, *,
              layout: tuple = ()) -> int:
    """The index of `primitive` at `values` in a region's table `params`, added where it holds none: two
    entries are one where their primitive and parameters are (`parameters_key`) and, of a product, its
    dtypes too (`Product`), kept in `products` (`Region.products`). The one interning of a region's
    parameters, while it is built (`materialized`) and after (`Region.interned`)."""
    # The walk attaches axis movements to the parameter slot. Identical primitive
    # arguments can move an axis differently at different operand ranks.
    entry = (*parameters_key(primitive, values), product, layout)
    if entry not in indexed:
        indexed[entry] = len(params)
        params.append((primitive, dict(values)))
        if product is not None:
            products[indexed[entry]] = product
    return indexed[entry]


def inserted_axis(params: Mapping) -> int | None:
    """The one axis a broadcast inserts without permuting the others."""
    rank = len(params["shape"])
    axes = tuple(params["broadcast_dimensions"])
    if len(axes) != rank - 1:
        return None
    missing = next((axis for axis in range(rank) if axis not in axes), None)
    return missing if axes == tuple(i for i in range(rank) if i != missing) else None


type Ranges = Mapping[int, float | tuple[float, float] | Proven] | None
"""Declared ranges by input index (`region`'s): a bound on an input's magnitude, an interval, or what a
program around the input proves of it (`Proven`)."""


class Analysis(NamedTuple):
    """An equation walk before any e-graph terms are needed."""

    closed: jcore.Jaxpr
    equations: list[tuple[jcore.JaxprEqn, Operation | None]]
    held: dict[jcore.Var, Magnitude | None]
    apart: dict[jcore.Var, Apart]

    def output_bounds(self) -> list[Magnitude | None]:
        return [None if isinstance(var, jcore.Literal) else self.held[var] for var in self.closed.outvars]

    def depth(self) -> int:
        depths: dict[jcore.Var, int] = {}
        for eqn, op in self.equations:
            if op is not None:
                depths[eqn.outvars[0]] = 1 + max((depths.get(v, 0) for v in eqn.invars
                                                   if isinstance(v, jcore.Var)), default=0)
        return max(depths.values(), default=0)


def analyze(closed: jcore.Jaxpr, ranges: Ranges = None) -> Analysis:
    """Prove the facts used by a rewrite. Its input slots precede its internal equation slots."""
    given = ranges or {}
    init = {var: input_proof(given.get(index), var.aval.dtype)
            for index, var in enumerate(closed.invars) if isinstance(var.aval, ShapedArray)}
    constants = dict(zip(closed.constvars, closed.consts, strict=True))
    equations: list = []
    held, apart = _proven_walk(closed.jaxpr, consts=constants, targets=None, deep=False, init=init,
                               equations=equations, declared=given)
    return Analysis(closed, equations, held, apart)


def region(closed: jcore.Jaxpr, ranges: Ranges = None) -> Region:
    """A program's terms, carrying its declared and inferred ranges."""
    return materialized(analyze(closed, ranges))


def _merge_proven(out_var: jcore.Var, bound: Magnitude | None, proved: Apart,
                  ext: float | tuple[float, float] | Proven | None) -> tuple[Magnitude | None, Apart]:
    """Join an equation's locally proven `(bound, apart)` with an enclosing program's proven entry `ext`."""
    if ext is None or not isinstance(out_var.aval, ShapedArray):
        return bound, proved
    return merge_proven(out_var.aval.dtype, bound, proved, _declared(ext), _declared_apart(ext))


def materialized(proof: Analysis) -> Region:
    """Write an analyzed program into the e-graph's term language once a rule can use it."""
    closed = proof.closed
    jaxpr = closed.jaxpr
    params: list[tuple[jcore.Primitive, Mapping]] = []
    indexed: dict[tuple, int] = {}
    literals: list = []
    shapes: list[tuple[Term, tuple[int, ...]]] = []
    products: dict[int, Product] = {}
    param = functools.partial(_interned, params, products, indexed)
    env: dict[jcore.Var, Term] = {}
    dtypes: dict[Hashable, np.dtype] = {}
    magnitudes: dict[Hashable, Magnitude | None] = {}
    literal = _literals(literals, shapes, dtypes, magnitudes)
    opaque: list[Opaque] = []
    full_fp32_sites: dict[Hashable, bool] = {}
    leaves = 0

    def read(atom) -> Term:
        return literal(atom) if isinstance(atom, jcore.Literal) else env[atom]

    def assign(var, term):
        env[var] = term
        shapes.append((term, programs.shape_of(var)))
        _typed(dtypes, magnitudes, term, var, proof.held[var])

    def leaf(var) -> int:
        nonlocal leaves
        index = leaves
        leaves += 1
        assign(var, Term.leaf(index))
        return index

    def sources(atoms) -> tuple[list[Term | None], list[jax.typing.ArrayLike | None]]:
        return ([None if isinstance(atom, jcore.Literal) else env[atom] for atom in atoms],
                [atom.val if isinstance(atom, jcore.Literal) else None for atom in atoms])

    for var in (*jaxpr.constvars, *jaxpr.invars):
        leaf(var)
    for equation, operation in proof.equations:
        if operation is None:
            opaque.append(Opaque(equation, *sources(equation.invars), [leaf(v) for v in equation.outvars]))
            continue
        term = _term(equation, operation, read, param)
        assign(equation.outvars[0], term)
        if (equation.primitive is jax.lax.dot_general_p
                and equation.params.get("precision") == jax.lax.DotAlgorithmPreset.F32_F32_F32):
            # Every occurrence of a shared term has to admit this move.
            named = key(term)
            full_fp32_sites[named] = full_fp32_sites.get(named, True) and unplaced_equation(equation)
    outputs, literal_outputs = sources(jaxpr.outvars)
    stock = {name: param(primitive, values) for name, (primitive, values) in stocked().items()}
    apart = {var: proof.apart.get(var, NOWHERE) for var in env}
    positive = {key(env[var]) for var, fact in apart.items() if fact.number and fact.sign > 0}
    positive.update(key(Term.literal(index)) for index, value in enumerate(literals)
                    if (fact := _constant_apart(value)).number and fact.sign > 0)
    floors = {key(env[var]): fact for var, fact in apart.items() if fact.number and fact.floor is not None}
    unplaced = frozenset(named for named, allowed in full_fp32_sites.items() if allowed)
    return Region(leaves, opaque, outputs, literal_outputs, params, literals, shapes,
                  proof.depth(), len(proof.equations), stock, dtypes, magnitudes, products,
                  frozenset(key(Term.literal(i)) for i in range(len(literals))), indexed,
                  {var: magnitudes[key(node)] for var, node in env.items()}, apart,
                  floors, frozenset(positive), unplaced, _cast_identities(closed, env, read))


def unplaced_equation(equation: jcore.JaxprEqn) -> bool:
    """An equation seen later outside its trace may still hold explicit or manual placement."""
    mesh = programs.equation_mesh(equation.ctx)
    if mesh is not None and (mesh.explicit_axes or mesh.manual_axes):
        return False
    if equation.params.get("out_sharding") is not None:
        return False
    for atom in (*equation.invars, *equation.outvars):
        if isinstance(aval := atom.aval, ShapedArray):
            mesh = aval.sharding.mesh
            if mesh.explicit_axes or mesh.manual_axes:
                return False
    return True


def cast_roundtrip_source(
    outer: jcore.JaxprEqn, inner: jcore.JaxprEqn | None,
) -> jcore.Var | jcore.Literal | None:
    """The original operand of a widening round trip with an unchanged abstract value."""
    if inner is None or inner.primitive is not jax.lax.convert_element_type_p:
        return None
    source, wide, narrow = inner.invars[0], outer.invars[0].aval, outer.outvars[0].aval
    return (source if isinstance(wide, ShapedArray) and wide.dtype == jnp.float32
            and isinstance(narrow, ShapedArray) and narrow.dtype in WIDENED and source.aval == narrow
            else None)


def _cast_identities(closed: jcore.Jaxpr, env: Mapping[jcore.Var, Term],
                     read: Callable) -> tuple[tuple[Term, Term], ...]:
    """Prove bit identity without assuming the enclosing program's inputs are finite reals."""
    casts = {}
    pairs = []
    for equation in closed.jaxpr.eqns:
        if equation.primitive is not jax.lax.convert_element_type_p:
            continue
        src, out = equation.invars[0], equation.outvars[0]
        if not (isinstance(src.aval, ShapedArray) and isinstance(out.aval, ShapedArray)):
            continue
        if src.aval.dtype in WIDENED and out.aval.dtype == jnp.float32:
            casts[out] = equation
        elif (isinstance(src, jcore.Var) and (inner := casts.get(src)) is not None
              and (original := cast_roundtrip_source(equation, inner)) is not None):
            pairs.append((equation, inner, original, out))
    if not pairs:
        return ()

    jaxpr = closed.jaxpr
    constants = dict(zip(jaxpr.constvars, closed.consts, strict=True))
    targets = list({original for _, _, original, _ in pairs if isinstance(original, jcore.Var)})
    init = {var: (None, NOWHERE) for var in (*jaxpr.invars, *jaxpr.constvars)
            if isinstance(var.aval, ShapedArray) and jnp.issubdtype(var.aval.dtype, jnp.inexact)
            and (var not in constants or _host_array(constants[var]) is None)}
    bounds, proved = _proven_walk(jaxpr, consts=constants, targets=targets, deep=False, init=init)
    makers = {out: eq for eq in jaxpr.eqns for out in eq.outvars if out in proved}

    def literal_ok(value) -> bool:
        array = _host_array(value)
        if array is None:
            return False
        exponent = 0x7C00 if array.dtype == jnp.float16 else 0x7F80
        magnitude = array.view(np.uint16) & 0x7FFF
        least_normal = exponent & -exponent
        return bool(((magnitude == 0) | ((magnitude >= least_normal) & (magnitude <= exponent))).all())

    @functools.cache
    def exact(var: jcore.Var) -> bool:
        fact = proved.get(var, NOWHERE)
        if fact.number and (fact.floor is not None or bounds.get(var) == NOTHING):
            return True
        if var in constants:
            return literal_ok(constants[var])
        if (maker := makers.get(var)) is not None:
            operation = OPERATIONS.get(maker.primitive)
            if operation is not None and (operation.kind == "shape" or maker.primitive is jax.lax.neg_p):
                return safe(maker.invars[0])
            if maker.primitive is jax.lax.select_n_p:
                return all(map(safe, maker.invars[1:]))
        return False

    def safe(atom) -> bool:
        return literal_ok(atom.val) if isinstance(atom, jcore.Literal) else exact(atom)

    # An e-class shared by written sites must be safe at every one, including placement.
    accepted = {}
    refused = set()
    for outer, inner, original, out in pairs:
        term = env[out]
        named = key(term)
        if unplaced_equation(inner) and unplaced_equation(outer) and safe(original):
            accepted[named] = (term, read(original))
        else:
            refused.add(named)
    return tuple(pair for named, pair in accepted.items() if named not in refused)


def _prove_equation(equation: jcore.JaxprEqn, name: str, magnitude_of: Callable[..., Magnitude | None],
                    apart_of: Callable[..., Apart]) -> tuple[Magnitude | None, Apart]:
    """The finite magnitude bound and `Apart` proven of `equation`'s output, transferred natively in Rust."""
    aval = equation.outvars[0].aval
    if not isinstance(aval, ShapedArray) or is_opaque_dtype(aval.dtype):
        return None, NOWHERE
    operands = [magnitude_of(atom) for atom in equation.invars]
    held_apart = [apart_of(atom) for atom in equation.invars]
    dot_slack: int | None = None
    if name == "dot_general":
        shaped_dtypes = [atom.aval.dtype for atom in equation.invars if isinstance(atom.aval, ShapedArray)]
        if len(shaped_dtypes) == 2:
            dot_slack = contraction_slack(
                equation.params.get("precision"), shaped_dtypes[0], shaped_dtypes[1]
            )
    return transfer_equation_proof(
        equation, name, aval.dtype, held_apart, operands, dot_slack=dot_slack
    )


def _in_language(equation: jcore.JaxprEqn) -> Operation | None:
    """Read a declared operation only where the equation has its arity, result and supported values."""
    operation = OPERATIONS.get(equation.primitive)
    if (operation is None or len(equation.outvars) != 1
            or len(equation.invars) != WRITTEN[operation.kind].arity):
        return None
    if equation.primitive is ad_util.add_jaxvals_p:
        left, right = equation.invars[0].aval, equation.invars[1].aval
        made = equation.outvars[0].aval
        if not (isinstance(left, ShapedArray) and isinstance(right, ShapedArray)
                and isinstance(made, ShapedArray)):
            return None
        if (made.dtype not in (jnp.float16, jnp.bfloat16, jnp.float32, jnp.float64)
                or left.dtype != made.dtype or right.dtype != made.dtype
                or not jax_core.definitely_equal_shape(left.shape, made.shape)
                or not jax_core.definitely_equal_shape(right.shape, made.shape)):
            return None
        # Rewrites can move an add between ranks, which can change explicit layouts or manual-axis
        # variation. Unlike an ordinary add, accumulation demands identical placed input types.
        mesh = made.sharding.mesh
        if mesh.explicit_axes or mesh.manual_axes:
            return None
    if equation.primitive is jax.lax.bitcast_convert_type_p:
        source, unsigned = equation.invars[0].aval, equation.outvars[0].aval
        # A stored-float predicate is local and has no algebraic facts. Rank-changing bitcasts
        # stay opaque: the walk cannot infer where a resegmented axis goes.
        if not (isinstance(source, ShapedArray) and isinstance(unsigned, ShapedArray)
                and jnp.issubdtype(source.dtype, jnp.floating)
                and jnp.issubdtype(unsigned.dtype, jnp.unsignedinteger)
                and jax_core.definitely_equal_shape(source.shape, unsigned.shape)):
            return None
    return operation


def _composed_broadcast(
    equation: jcore.JaxprEqn,
    laid: dict[jcore.Var, tuple[jcore.Var, tuple[int, ...]]],
) -> tuple[jcore.Var, dict] | None:
    """Where `equation` broadcasts a variable already broadcast (`laid`), compose both into one broadcast
    from the original source and record it in `laid`; for a first broadcast of a variable, record it in `laid`
    and return None."""
    if equation.primitive is not jax.lax.broadcast_in_dim_p or isinstance(equation.invars[0], jcore.Literal):
        return None
    source = equation.invars[0]
    outer = tuple(equation.params["broadcast_dimensions"])
    out = equation.outvars[0]
    if source in laid:
        origin, inner = laid[source]
        composed = {**equation.params, "broadcast_dimensions": tuple(outer[axis] for axis in inner)}
        laid[out] = (origin, composed["broadcast_dimensions"])
        return origin, composed
    laid[out] = (source, outer)
    return None


def _proven_walk(jaxpr: jcore.Jaxpr, *, consts: Mapping[jcore.Var, object] | None,
                 targets: Sequence[jcore.Var] | None, deep: bool,
                 init: Mapping[jcore.Var, tuple[Magnitude | None, Apart]] | None = None,
                 track: _NormTrack | None = None,
                 softmax: _SoftmaxTrack | None = None, equations: list | None = None,
                 declared: Ranges = None,
                 seen_jaxprs: frozenset[int] | None = None
                 ) -> tuple[dict[jcore.Var, Magnitude | None], dict[jcore.Var, Apart]]:
    """Core walker for `proven`, shared between plain in-language proofs (`deep=False`) and deep slice
    proofs (`deep=True`, peeling calls, `concatenate`/`slice`/`stop_gradient`, NaN guards, and L2 norms)."""
    active_jaxprs = frozenset({id(jaxpr)}) if seen_jaxprs is None else seen_jaxprs | {id(jaxpr)}
    needed = programs.read_by(jaxpr, targets) if targets is not None else None
    held: dict[jcore.Var, Magnitude | None] = {}
    apart: dict[jcore.Var, Apart] = {}
    for var in (*jaxpr.constvars, *jaxpr.invars):
        if needed is not None and var not in needed:
            continue
        if init is not None and var in init:
            held[var], apart[var] = init[var]
        elif consts is not None and var in consts:
            held[var] = _magnitude(consts[var])
            apart[var] = (_held_apart(_constant_apart(consts[var]), var.aval.dtype)
                          if isinstance(var.aval, ShapedArray) else NOWHERE)
        else:
            held[var] = None
            if isinstance(var.aval, ShapedArray):
                apart[var] = _held_apart(WHOLE, var.aval.dtype)

    def magnitude_of(atom) -> Magnitude | None:
        return _magnitude(atom.val) if isinstance(atom, jcore.Literal) else held.get(atom)

    def apart_of(atom) -> Apart:
        return _apart_of(atom, apart)

    laid: dict[jcore.Var, tuple[jcore.Var, tuple[int, ...]]] = {}
    made_eq: dict[jcore.Var, jcore.JaxprEqn] = {}
    norm_track = _NormTrack() if (deep and track is None) else track
    softmax_track = _SoftmaxTrack() if softmax is None else softmax
    for index, equation in enumerate(jaxpr.eqns):
        if needed is not None and not any(var in needed for var in equation.outvars):
            continue
        if deep and len(equation.outvars) == 1:
            made_eq[equation.outvars[0]] = equation
        operation = _in_language(equation)
        composed = _composed_broadcast(equation, laid)
        if composed is not None:
            operation = OPERATIONS[equation.primitive]
        if equations is not None:
            written = (equation if composed is None else
                       equation.replace(invars=[composed[0]], params=composed[1]))
            equations.append((written, operation))
        if operation is not None:
            out = equation.outvars[0]
            facts = (_prove_equation(equation, operation.symbol, magnitude_of, apart_of)
                     if composed is None else (magnitude_of(composed[0]), apart_of(composed[0])))
            bound, proved = softmax_track.step(equation, *facts, apart_of)
            if deep and norm_track is not None:
                bound, proved = _deep_refine(equation, bound, proved, made_eq, magnitude_of, apart_of,
                                             norm_track)
            if declared:
                bound, proved = _merge_proven(out, bound, proved, declared.get(len(jaxpr.invars) + index))
            held[out], apart[out] = bound, proved
            continue
        if equation.primitive is jax.lax.stop_gradient_p and len(equation.outvars) == 1:
            out = equation.outvars[0]
            held[out], apart[out] = magnitude_of(equation.invars[0]), apart_of(equation.invars[0])
            if isinstance(equation.invars[0], jcore.Var):
                softmax_track.passthrough(equation.invars[0], out)
            continue
        if deep and norm_track is not None and _deep_nonlang(
                equation, held, apart, magnitude_of, apart_of, norm_track, softmax_track, active_jaxprs,
                _proven_walk, programs.called):
            continue
        for var in equation.outvars:
            held[var] = None
    return held, apart


def input_proof(value, dtype) -> tuple[Magnitude | None, Apart]:
    """An explicitly declared interval, in the dtype at which it enters the walk."""
    if is_opaque_dtype(dtype):
        return None, NOWHERE
    return _declared(value), _held_apart(_declared_apart(value), dtype)


def normal_or_zero(dtype, bound: Magnitude | None, apart: Apart) -> bool:
    if is_opaque_dtype(dtype) or not jnp.issubdtype(dtype, jnp.floating):
        return True
    floor = apart.floor if apart.floor is not None else apart.nonzero_floor
    return apart.finite and (bound == NOTHING or (floor is not None and floor >= jnp.finfo(dtype).minexp))


def literal_proof(atom: jcore.Literal) -> tuple[Magnitude | None, Apart]:
    return _magnitude(atom.val), _constant_apart(atom.val)


def proven(jaxpr: jcore.Jaxpr, *, consts: Mapping[jcore.Var, object] | None = None,
           targets: Sequence[jcore.Var] | None = None,
           deep: bool = False, given: Mapping[jcore.Var, tuple[Magnitude | None, Apart]] | None = None,
           ) -> tuple[dict[jcore.Var, Magnitude | None], dict[jcore.Var, Apart]]:
    """What `jaxpr` proves of each variable (`held` magnitudes and `apart`), without building terms or
    interning parameters, sharing `_proven_walk` with `region` so both
    produce identical facts when `deep=False`. With `deep=True` and optional `consts`/`targets`, walks only
    the dependency slice of `targets` without touching tracers or device arrays, peeling called bodies and
    tracking `concatenate`, slicing, NaN guards, and unit-norm denominators."""
    return _proven_walk(jaxpr, consts=consts, targets=targets, deep=deep, init=given)


def product_slack(region: Region, index: int) -> int | None:
    """The powers the product of `region`'s parameters `index` adds to its bound for its mode
    (`contraction_slack` at its operands' dtypes, `Region.products`); None where an operand's dtype is
    unknown or the mode's rounding is unstated."""
    product = region.products.get(index)
    if product is None or len(product.operands) != 2 or None in product.operands:
        return None
    return contraction_slack(region.params[index][1].get("precision"), *product.operands)


def contraction_slack(precision, left, right) -> int | None:
    """The powers a contraction's bound adds for its mode (a `dot_general`'s `precision`, over operands of
    dtypes `left` and `right`): none where it
    rounds each operand once to nearest and accumulates (no precision stated, `Precision.DEFAULT` and
    `HIGHEST`, the default preset, a preset of one primitive operation over operands of 16 bits or wider);
    one where it splits them into parts whose products it sums (`Precision.HIGH`, a TPU's bf16 x3: a preset
    of several primitive operations); None, no bound, where no source states its rounding (an FP8 preset's
    accumulation, an algorithm given by its own types). A preset's facts are JAX's own
    (`programs.dot_arithmetic`). The one reading of a contraction's mode: a traced product's bound
    (`_bounded`) and a rewrite's bound of the product it makes in that mode (`engine._products`)."""
    if precision is None:
        return 0
    if isinstance(precision, jax.lax.DotAlgorithmPreset):
        arithmetic = programs.dot_arithmetic(precision, left, right)
        if arithmetic is None:
            return 0
        if arithmetic.imprecise or min(arithmetic.operand_bits) < 16:
            return None
        return 0 if arithmetic.operations == 1 else 1
    if isinstance(precision, tuple) and all(isinstance(part, jax.lax.Precision) for part in precision):
        return 1 if jax.lax.Precision.HIGH in precision else 0
    if isinstance(precision, jax.lax.Precision):
        return 1 if precision == jax.lax.Precision.HIGH else 0
    return None


def _typed(dtypes: dict, magnitudes: dict, term: Term, atom, magnitude: Magnitude | None) -> None:
    """`term`'s dtype (`atom`'s) and its magnitude, the first where one term names two values."""
    named = key(term)
    if isinstance(atom.aval, ShapedArray):
        # An extended dtype (a typed key's) is JAX's own, which NumPy holds no type of.
        dtype = atom.aval.dtype
        dtypes.setdefault(named, dtype if extended_dtype(dtype) is not None else np.dtype(dtype))
    magnitudes.setdefault(named, magnitude)


WIDENED = (jnp.bfloat16, jnp.float16)
"""The floats narrower than float32 a widened sum adds in float32 (`rules.narrowed`), each one's conversion
back stocked (`stocked`)."""


@functools.cache
def stocked() -> Mapping[str, tuple[jcore.Primitive, Mapping]]:
    """The primitives a stable rule writes where the program held none (`rules.stock`), each at the
    parameters JAX binds it with by default, read from JAX's own trace of them, by its symbol; a conversion
    by its target's name (`convert_float32`: a widened sum's, and each of `WIDENED`'s, its result's)."""
    # An abstract scalar: the algebra reads a jit's trace after it is made, where a process compiling for a
    # device it does not hold (a compile-only GPU) places no array.
    scalar = jax.ShapeDtypeStruct((), jnp.float32)
    traced = jax.make_jaxpr(lambda a: (a / a, a - a, a + a, a * a, -a, jnp.maximum(a, a), a > a, jnp.exp(a),
                                       jnp.log1p(a), jnp.expm1(a), jax.lax.rsqrt(a),
                                       jax.lax.integer_pow(a, -1),
                                       *(a.astype(narrow).astype(jnp.float32) for narrow in WIDENED)))(scalar)
    found = {}
    for equation in traced.jaxpr.eqns:
        symbol = OPERATIONS[equation.primitive].symbol
        if equation.primitive is jax.lax.convert_element_type_p:
            symbol = f"convert_{np.dtype(equation.params['new_dtype']).name}"
        elif equation.primitive is jax.lax.integer_pow_p and equation.params.get("y") == -1:
            symbol = "reciprocal"
        found.setdefault(symbol, (equation.primitive, dict(equation.params)))
    return found


def operations_written(constructor: str, named: str | None = None) -> tuple[Operation, ...] | None:
    """The operations a term of `constructor` (a `Term` method's name) holding the name `named` writes,
    `_term`'s writing read back (`WRITTEN`), once for every reader (a rule's left side's head, `written_as`;
    a stored term's parameters, `dew.algebra.stored`): of its kind, the one whose symbol it holds where its
    kind's terms hold their symbol, the reduction over the monoid it holds, each of its kind where its terms
    hold no name (`named` read past); none where it holds a name no operation has (a variable's, None); None
    for a constructor that writes no operation (a leaf, a literal, a state). Read from one index
    (`_WRITTEN_BY`)."""
    if constructor not in _HOLDS_NAME:
        return None
    return _WRITTEN_BY.get((constructor, named if _HOLDS_NAME[constructor] else None), ())


def written_as(constructor: str, named: str | None = None) -> str | None:
    """The symbol of the one operation a term of `constructor` holding `named` writes (`operations_written`);
    None where it writes none (a leaf, a literal, a state, a name no operation has) or names none of
    several."""
    written = operations_written(constructor, named) or ()
    return written[0].symbol if len(written) == 1 else None


def _held(value: np.ndarray | complex) -> np.ndarray | complex:
    """A literal's value as a region holds it, its own copy and its type (a `TypedNdArray`'s aval, its weak
    type and placement): JAX's literal may view a NumPy scalar a function captured, which its caller may
    change after a region is derived and kept (`program._derived`)."""
    if isinstance(value, TypedNdArray):
        return TypedNdArray(np.array(value), value.aval)
    return np.array(value) if isinstance(value, np.ndarray) else value


def _literals(literals: list, shapes: list, dtypes: dict, magnitudes: dict
              ) -> Callable[[jcore.Literal], Term]:
    """A region's reader of its literals into `literals`: each once by its value as the program holds it
    (`literal_key`), so equal constants are one term."""
    index: dict[Hashable, int] = {}

    def literal(atom: jcore.Literal) -> Term:
        named = literal_key(atom)
        if named not in index:
            index[named] = len(literals)
            literals.append(_held(atom.val))
        term = Term.literal(index[named])
        shapes.append((term, programs.shape_of(atom)))
        _typed(dtypes, magnitudes, term, atom, _magnitude(atom.val))
        return term

    return literal


def _term(equation: jcore.JaxprEqn, operation: Operation, read: Callable[..., Term], param: Callable) -> Term:
    """An admitted equation over its inputs' terms, written with its operation's constructor."""
    primitive = equation.primitive
    written = WRITTEN[operation.kind]
    first, *others = (read(atom) for atom in equation.invars)
    write = getattr(first, written.constructor)
    if operation.kind in ("select", "clamp"):
        # Its operands in the equation's order: a selection's predicate, then the value where it is false; a
        # clamp's lower bound, its operand, then its upper bound.
        return write(*others)
    if operation.kind == "cast":
        return write(param(primitive, equation.params))
    if operation.kind == "reduction":
        axes = tuple(int(axis) for axis in equation.params["axes"])  # the reduced axes
        rank = len(programs.shape_of(equation.invars[0]))
        return write(operation.monoid, axes, param(primitive, equation.params, layout=(rank,)))
    if operation.kind == "product":
        given = dict(equation.params)
        dtypes = {var.aval.dtype for var in equation.invars if isinstance(var.aval, ShapedArray)}
        if dtypes == {given.get("preferred_element_type")}:
            # A product accumulating in its operands' own dtype is one of no preferred type (`rules.plain`).
            given["preferred_element_type"] = None
        operands = tuple(np.dtype(var.aval.dtype) if isinstance(var.aval, ShapedArray) else None
                         for var in equation.invars)
        (traced,) = (var.aval for var in equation.outvars if isinstance(var.aval, ShapedArray))
        ranks = tuple(len(programs.shape_of(atom)) for atom in equation.invars)
        product = Product(operands, np.dtype(traced.dtype))
        return write(others[0], param(primitive, given, product, layout=ranks))
    if primitive in (jax.lax.reshape_p, jax.lax.squeeze_p):
        shape = programs.shape_of(equation.invars[0])
        return write(operation.symbol, param(primitive, equation.params, layout=shape))
    return write(operation.symbol, *others, param(primitive, equation.params))


def integer(argument: object) -> int:
    """An integer literal argument of a term."""
    if isinstance(argument, int) and not isinstance(argument, bool):
        return argument
    raise TypeError(f"{argument!r} is no integer literal")


def text(argument: object) -> str:
    """A string literal argument of a term."""
    if isinstance(argument, str):
        return argument
    raise TypeError(f"{argument!r} is no string literal")


def real(argument: object) -> float:
    """A floating literal argument of a term."""
    if isinstance(argument, (int, float)) and not isinstance(argument, bool):
        return float(argument)
    raise TypeError(f"{argument!r} is no float literal")


def integers(argument: object) -> tuple[int, ...]:
    """A tuple of integer literals of a term (`Term.reduce`'s axes or a shape vector)."""
    if isinstance(argument, tuple):
        values: list[int] = []
        for part in argument:
            if not (isinstance(part, int) and not isinstance(part, bool)):
                raise TypeError(f"{argument!r} is no integer vector literal")
            values.append(part)
        return tuple(values)
    raise TypeError(f"{argument!r} is no integer vector literal")


LANGUAGE = tuple(getattr(Term, written.constructor) for written in WRITTEN.values())
"""The language's constructors that read terms (a leaf's and a literal's none: each kind's, `WRITTEN`): the
one inventory every reader of the language walks (`subterms`)."""

LANGUAGE_REFS = frozenset(map(ref, LANGUAGE))
"""`LANGUAGE` by reference, as `args_of` matches a term's constructor among a set."""


def subterms(form: Term) -> Iterator[Term]:
    """Each distinct term `form` reads through the language, itself first."""
    seen, pending = set(), [form]
    while pending:
        term = pending.pop()
        if (named := key(term)) in seen:
            continue
        seen.add(named)
        yield term
        pending.extend(arg for arg in args_of(term, LANGUAGE_REFS) or () if isinstance(arg, Term))
