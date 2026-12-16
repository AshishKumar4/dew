"""The term language Dew's rewrite holds a program in (docs/design/algebra.md §6.2): one egglog sort, `Term`,
a constructor for each kind of equation of the language, and the conversion of a jaxpr's equations into terms
and of an extracted term back into equations.

A term names its equation's primitive and refers to the primitive's other parameters by an index into the
region's table of them (`Region.params`), and a literal to its exact value in the region's table of literals,
so a rule rewrites the math and keeps each parameter and constant as the program wrote it. Every term made
from an equation states its shape (`rules.shape`), which rules read before they join or move values."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
import enum
import functools
import hashlib
import math
import types
import weakref
from collections.abc import Callable, Hashable, Iterable, Iterator, Mapping, Sequence
from typing import Literal, NamedTuple, overload

import jax
import jax.numpy as jnp
import numpy as np
from egglog import (
    BaseExpr,
    Expr,
    String,
    StringLike,
    Vec,
    builtins as egglog_builtins,
    expr_parts,
    f64,
    f64Like,
    get_callable_args,
    get_literal_value,
    i64,
    i64Like,
    method,
)
from egglog.declarations import (
    CallDecl,
    Declarations,
    FunctionSignature,
    HasDeclarations,
    LitDecl,
    TypeOrVarRef,
    TypeRefWithVars,
)
from egglog.runtime import RuntimeClass, RuntimeFunction
from jax._src import ad_util, config as jax_config, core as jax_core, effects as jax_effects
from jax._src.custom_batching import custom_vmap_p
from jax._src.custom_derivatives import custom_jvp_call_p, custom_vjp_call_p
from jax._src.hijax import HiPrim
from jax._src.literals import TypedNdArray
from jax.core import ShapedArray
from jax.experimental.layout import Layout
from jax.extend import core as jcore
from jax.typing import DTypeLike

from dew import _cache, _records
from dew._rime import facts as _rime_facts
from dew.algebra._proofs import (
    APART_BOUNDED,
    NOTHING,
    NOWHERE,
    UNIT,
    WHOLE,
    Apart,
    Magnitude,
    Proven,
    _apart_bound,
    _apart_of,
    _constant_apart,
    _declared,
    _declared_apart,
    _deep_nonlang,
    _deep_refine,
    _extremes,
    _held_apart,
    _host_array,
    _integer_range,
    _keeps_sign,
    _log2,
    _magnitude,
    _NormTrack,
    _power_apart,
    _reduced,
    _shared_sign,
    _side_matches,
    _SoftmaxTrack,
    _transcendental_apart,
    _within,
    typed_key,
)
from dew.nn import programs


def _declared_builtins() -> None:
    """Every egglog builtin class's declarations read. Until they are first read each class holds the frame
    of egglog's import, and a frame holds its callers: this module imported within a trace (a marked span's
    statement reads it, `dew._stated`), those callers' tracers stayed referenced (`jax.checking_leaks`)."""
    for held in vars(egglog_builtins).values():
        if isinstance(held, RuntimeClass):
            _ = held.__egg_decls__


_declared_builtins()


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
equation is written as a term by it (`_term`, `spoken_as`) and a term's operation read back by it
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


class Term(Expr):
    """One value of a region: a leaf (an input, or an output of an equation outside the language), a literal,
    or an equation of the language over other terms."""

    @classmethod
    def leaf(cls, index: i64Like) -> Term: ...

    @classmethod
    def literal(cls, index: i64Like) -> Term: ...

    @classmethod
    def bundle(cls, roots: Vec[Term]) -> Term: ...

    @method(cost=1)
    def binary(self, name: StringLike, other: Term, params: i64Like) -> Term: ...

    @method(cost=1)
    def compare(self, name: StringLike, other: Term, params: i64Like) -> Term: ...

    @method(cost=1)
    def unary(self, name: StringLike, params: i64Like) -> Term: ...

    @method(cost=1)
    def select(self, false: Term, true: Term) -> Term: ...

    @method(cost=1)
    def clamp(self, operand: Term, upper: Term) -> Term: ...

    @method(cost=1)
    def convert(self, params: i64Like) -> Term: ...

    @method(cost=1)
    def shaped(self, name: StringLike, params: i64Like) -> Term: ...

    @method(cost=1)
    def reduce(self, monoid: StringLike, axes: Vec[i64], params: i64Like) -> Term: ...

    @method(cost=1)
    def dot(self, other: Term, params: i64Like) -> Term: ...

    # The derivation's (`dew.algebra.derive`, §6.9): a walked reduction's value over the tiles before the one
    # a form reads (`state`, by the reduction's index, one side's of a merge), and a value as a step, a merge,
    # a finish or a carried state reads it (`stepped`, `merged`, `finished`, `held`), each rewritten into the
    # language by the derivation's rules and never extracted itself.

    @classmethod
    def state(cls, index: i64Like, side: i64Like) -> Term: ...

    @method(cost=1)
    def held(self, side: i64Like) -> Term: ...

    @method(cost=1)
    def stepped(self) -> Term: ...

    @method(cost=1)
    def merged(self) -> Term: ...

    @method(cost=1)
    def finished(self) -> Term: ...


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
    the jaxpr declares of its inputs (`dew.algebra.program._windowed`)."""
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


def key(term: BaseExpr) -> Hashable:
    """Use the typed declaration as the term's key without formatting the expression."""
    return expr_parts(term)


def made_by(term: BaseExpr) -> Hashable | None:
    """The constructor `term` is a call of, as `ref` names a constructor, None where it is no call (a value):
    its declaration's callable, read without deconstructing the term. egglog's `get_callable_args(term, f)`
    builds an expression of each of the term's arguments to answer whether it is a call of `f`, which a
    node's cost callback asked of a dozen constructors (two thirds of a moments derivation's extractions,
    row 14214)."""
    if not isinstance(term, BaseExpr):
        raise TypeError(f"{term!r} is no egglog term")
    declared = expr_parts(term).expr
    return declared.callable if isinstance(declared, CallDecl) else None


def ref(constructor: Callable) -> Hashable:
    """`constructor`'s reference, the one `made_by` reads off a call of it: a function's or a method's; a
    class's own constructor (`Vec[i64]`'s) is refused, `get_callable_args` matching those."""
    if not isinstance(constructor, RuntimeFunction):
        raise TypeError(f"{constructor!r} is no egglog function or method")
    return constructor.__egg_ref__


def arguments(term: BaseExpr) -> tuple[BaseExpr, ...]:
    """`term`'s arguments (`get_callable_args`'s), none for a value: the term deconstructed once."""
    return get_callable_args(term) or ()


@overload
def args_of[Made: BaseExpr, *Read](term: Made,
                                   constructor: Callable[[*Read], Made]) -> tuple[*Read] | None: ...


@overload
def args_of(term: BaseExpr, constructor: frozenset[Hashable]) -> tuple[BaseExpr, ...] | None: ...


def args_of(term: BaseExpr, constructor: Callable | frozenset[Hashable]) -> tuple | None:
    """`get_callable_args(term, constructor)` (`ref`'s constructors), typed as it types them: `term`'s
    arguments where it is a call of `constructor`, or of one of a set of them by reference (`ref`), None
    otherwise, the term's constructor compared once (`made_by`) and the term deconstructed only where it
    matched (`arguments`), where asking egglog of each constructor in turn deconstructs it at every ask."""
    if isinstance(constructor, frozenset):
        return arguments(term) if made_by(term) in constructor else None
    return arguments(term) if made_by(term) == ref(constructor) else None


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


def parameters_key(primitive: jcore.Primitive, values: Mapping) -> tuple[jcore.Primitive, Hashable]:
    """An equation's primitive and parameters as a region holds them: two equations of one primitive whose
    parameters are one (`parameter_key`) share one entry of its table (`Region.params`), the first's."""
    if not values:
        return primitive, ()
    if len(values) == 1:
        name, value = next(iter(values.items()))
        return primitive, ((name, parameter_key(value)),)
    return primitive, tuple((name, parameter_key(value)) for name, value in sorted(values.items()))


@functools.lru_cache(maxsize=1 << 16)
def _abstract_key(value: ShapedArray, sized: bool = True, placed: bool = True) -> Hashable:
    """An abstract value's key (`parameter_key`'s): its shape, dtype, weak type, placement, memory space,
    layout and manual axes, kept for each abstract value (JAX's own value equality and hash), which every
    window's structure reads of its every equation's outputs: a program's few distinct types, keyed once each,
    where each read built the key anew (2.27 million keys of a Qwen3.5-4B start's 40 passes, row 6782). Its
    placement by its partitions and its mesh's axes and memory, not the kind of device the mesh was made of,
    which a step compiled ahead for a GPU and the run on that GPU share no name of; its axes' sizes not where
    it is not `sized` (`unsized`), neither its placement nor its manual axes where it is not `placed`
    (`unplaced`)."""
    placement = manual = None
    if placed:
        sharding, axes = value.sharding, value.manual_axis_type
        mesh = sharding.mesh
        placement = (parameter_key(sharding.spec), parameter_key(mesh.axis_sizes if sized else None),
                     parameter_key(mesh.axis_names), parameter_key(mesh.axis_types),
                     parameter_key(sharding.memory_kind))
        manual = parameter_key((axes.varying, axes.unreduced, axes.reduced, axes.unreduced_kind))
    # Its dtype by its name, a PRNG key's extended one's too (`key<fry>`).
    return ("abstract", parameter_key(value.shape), ("dtype", value.dtype.name), value.weak_type,
            placement, parameter_key(value.memory_space), parameter_key(value.layout), manual)


@functools.lru_cache(maxsize=1 << 16)
def _abstract_spelled(value: ShapedArray, sized: bool, placed: bool = True) -> bytes | None:
    """`_abstract_key(value, sized, placed)` spelled (`_spelled`), once each abstract value as its key is,
    where the key holds no opaque part, which a body's key spells at each use in fresh slots; None where it
    holds one. Every body's digest reads its values' keys spelled: once a process, where each body spelled its
    own."""
    key = _abstract_key(value, sized, placed)
    held: list[Hashable] = []
    _collect_opaque(key, held)
    return None if held else _spelled(key)


def _cycle_guard(value, kind: type, seen: set[int], *, reject_device: bool,
                 build: Callable[[], Hashable], opaques: list[Hashable] | None = None) -> Hashable:
    """Run `build()` with `id(value)` on active ancestor stack `seen`; on a cycle raise `_Unshareable` when
    `reject_device` else key `value` by identity."""
    obj_id = id(value)
    if obj_id in seen:
        if reject_device:
            raise _Unshareable
        return _opaque_parameter(_named(kind), _Identity(value), opaques)
    seen.add(obj_id)
    try:
        return build()
    finally:
        seen.discard(obj_id)


_SCALARS = frozenset({bool, int, str, type(None)})
"""The values a structural key states as their type's name and themselves (`_parameter_key`,
`_in_process_param_key`)."""


def _scalars_key(value: tuple | list, kind: type) -> Hashable | None:
    """A sequence of scalars' structural key (`_SCALARS`: a call's donated inputs, a scan's linear flags),
    each scalar keyed as the key's recursion keys it, read without a frame of its own: they hold no part and
    close no cycle; None for a sequence holding any other value."""
    if not all(type(part) in _SCALARS for part in value):
        return None
    return "sequence", _named(kind), tuple((type(part).__name__, part) for part in value)


def _container_param_key(value, kind: type, recurse: Callable, seen: set[int], *,
                         reject_device: bool, opaques: list[Hashable] | None = None) -> Hashable | None:
    """Cycle-safe structural key for Python containers and `functools.partial`, or None for other types."""
    if isinstance(value, functools.partial):
        return _cycle_guard(value, kind, seen, reject_device=reject_device, opaques=opaques, build=lambda: (
            "partial", recurse(value.func, opaques), recurse(value.args, opaques),
            recurse(value.keywords, opaques)))
    if isinstance(value, (tuple, list)) and not isinstance(value, jax.sharding.PartitionSpec):
        if (scalars := _scalars_key(value, kind)) is not None:
            return scalars
        return _cycle_guard(value, kind, seen, reject_device=reject_device, opaques=opaques, build=lambda: (
            "sequence", _named(kind), tuple(recurse(part, opaques) for part in value)))
    # Sort by the keys themselves, before assigning their positions in the opaque table.
    if isinstance(value, (set, frozenset)):
        key = _cycle_guard(value, kind, seen, reject_device=reject_device, build=lambda: (
            "set", _ordered(recurse(part, None) for part in value)))
    elif isinstance(value, Mapping):
        key = _cycle_guard(value, kind, seen, reject_device=reject_device, build=lambda: (
            "mapping", _ordered((recurse(k, None), recurse(v, None)) for k, v in value.items())))
    else:
        return None
    return key if opaques is None else _collect_opaque(key, opaques)


def _ordered(keys: Iterable[Hashable]) -> tuple:
    """An unordered container's keys in the order of their spellings (`repr`), which orders them alike in
    every process; one key, or none, spelled by no `repr` (an equation's effects, most often one)."""
    held = tuple(keys)
    return held if len(held) < 2 else tuple(sorted(held, key=repr))


def parameter_key(value) -> Hashable:
    """Structural parameter key (`parameters_key`, `program.structure`, `tuning.program`): plain data across
    processes; unhashable, cyclic, or identity-equality objects by identity."""
    return _parameter_key(value, None)


def plain_key(value, *, sized: bool | None = None) -> Hashable | None:
    """The structural key of plain data, or None if any part is held by local identity.
    An explicit `sized` overrides the surrounding scope, including `unsized()`."""
    if sized is not None and sized != keys_are_sized():
        with _records.scoped(_SIZED, sized) if sized else unsized():
            return plain_key(value)
    opaques: list[Hashable] = []
    key = _collect_opaque(parameter_key(value), opaques)
    return None if opaques else key


_SIZED: contextvars.ContextVar[bool] = contextvars.ContextVar("sized", default=True)
"""Whether a structural key (`parameter_key`, `jaxpr_digest`) states a mesh's axes' sizes and devices; not
within `unsized`."""
_PLACED: contextvars.ContextVar[bool] = contextvars.ContextVar("placed", default=True)
"""Whether a structural key states an abstract value's placement and manual axes; not within `unplaced`."""
_UNSIZED_DIGESTS: contextvars.ContextVar[dict[jcore.Jaxpr, tuple[str, tuple[Hashable, ...]]] | None] = (
    contextvars.ContextVar("unsized_digests", default=None))
"""The programs' digests within one `unsized` block, each program's once (a body two equations share)."""


def keys_are_sized() -> bool:
    """Whether a structural key states numerical mesh sizes in the current scope."""
    return _SIZED.get()


@contextlib.contextmanager
def unsized() -> Iterator[None]:
    """Within the block, a structural key (`parameter_key`, `jaxpr_digest`, every program they reach) states a
    mesh by its axes' names and types alone, no axis's size and no device: what a derivation reads of its
    placement (`unplaced_equation`, a tangent sum's add: whether an axis is explicit or manual), so a stored
    derivation's key (`dew.algebra.stored.key`) is one on a mesh of one device and of eight, beside how its
    region interns its parameters (`dew.algebra.stored._interned`). Each program's digest once within it."""
    with _records.scoped(_SIZED, value=False), _records.scoped(_UNSIZED_DIGESTS, {}):
        yield


@contextlib.contextmanager
def unplaced() -> Iterator[None]:
    """Within the block, a structural key states an abstract value by its shape, dtype, weak type, memory
    space and layout, neither its placement nor its manual axes, an equation's context without the mesh it
    was traced under (`context_key`), nor any mesh's sizes (`unsized`, whose digests the block keeps apart):
    what a kernel's body reads of its values, run on each device whatever mesh its values' types name (a
    Pallas body, `kept_lowerings.hooked_program`: a lowering worker typing a carried literal under no mesh
    named its kernel apart from its parent's, which typed it under its manual one)."""
    with unsized(), _records.scoped(_PLACED, value=False):
        yield


def _parameter_key(value, seen: set[int] | None) -> Hashable:
    kind = type(value)
    if value is None or kind in (bool, str, int):
        return kind.__name__, value
    if kind is float:
        return "float", value.hex()
    if kind is ShapedArray:
        return _abstract_key(value, _SIZED.get(), _PLACED.get())
    if kind in (tuple, list):
        if (scalars := _scalars_key(value, kind)) is not None:
            return scalars
        active = set() if seen is None else seen
        return _cycle_guard(value, kind, active, reject_device=False, build=lambda: (
            "sequence", _named(kind), tuple(_parameter_key(part, active) for part in value)))
    if isinstance(value, jcore.Jaxpr):
        digest, opaques = jaxpr_digest(value)
        held = ("object", "subkey", _SubKey(digest, opaques)) if opaques else ()
        consts = tuple(_nested_const_key(const) for const in value.consts) if value.consts else ()
        return "jaxpr", digest, held, consts
    return _parameter_key_other(value, kind, set() if seen is None else seen)


def _array_key(value, kind: type) -> Hashable:
    """Cross-process array digest (`parameter_key`), never transferring non-addressable global shards."""
    if isinstance(value, jax.Array) and not value.is_fully_addressable:
        return "object", _named(kind), _Identity(value)
    _, array = held_bits(value)
    return ("array", str(value.dtype), array.shape, str(array.dtype),
            hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest())


def _parameter_key_other(value, kind: type, seen: set[int]) -> Hashable:
    """`parameter_key` fallback for NumPy scalars/arrays, enums, layouts, shardings, dataclasses, mappings,
    and opaque objects."""
    if isinstance(value, (bool, str)):
        return kind.__name__, value
    if isinstance(value, (int, np.integer)):
        return "int", int(value)
    if isinstance(value, (float, np.floating)):
        return "float", float(value).hex()
    if isinstance(value, complex):
        return "complex", value.real.hex(), value.imag.hex()
    if isinstance(value, np.dtype):
        return "dtype", value.name
    if isinstance(value, enum.Enum):
        return "enum", _named(kind), value.name
    if isinstance(value, np.ndarray) and value.dtype.hasobject:
        # Its bytes are its objects' addresses.
        return "object", _named(kind), _Identity(value)
    if isinstance(value, (np.ndarray, jax.Array)) and not isinstance(value, jax_core.Tracer):
        return _array_key(value, kind)
    if isinstance(value, ShapedArray):
        return _abstract_key(value, _SIZED.get(), _PLACED.get())
    if value is Layout.AUTO:
        return "layout", "auto"
    if isinstance(value, Layout):
        return ("layout", _parameter_key(value.major_to_minor, seen), _parameter_key(value.tiling, seen),
                value.sub_byte_element_size_in_bits)
    if isinstance(value, jax.sharding.Mesh):
        devices = () if value.empty or not _SIZED.get() else value.device_ids
        return ("mesh", _parameter_key(devices, seen), _parameter_key(value.axis_names, seen),
                _parameter_key(value.axis_types, seen))
    if isinstance(value, jax.sharding.AbstractMesh):
        sized = _SIZED.get()
        return ("abstract mesh", _parameter_key(value.axis_sizes if sized else None, seen),
                _parameter_key(value.axis_names, seen), _parameter_key(value.axis_types, seen),
                _parameter_key(value.abstract_device if sized else None, seen))
    if isinstance(value, jax.sharding.NamedSharding):
        _, arguments = value.__reduce__()
        return "named sharding", _parameter_key(arguments, seen)
    if isinstance(value, jax.sharding.PartitionSpec):
        # Its partitions as it states them: unpacking a spec with unreduced or reduced axes is refused.
        return ("partitions", _parameter_key(value.partitions, seen), _parameter_key(value.unreduced, seen),
                _parameter_key(value.reduced, seen), _parameter_key(value.unreduced_kind, seen))
    if isinstance(value, _rime_facts.VALUE_TYPES):
        _, arguments = value.__reduce__()
        return "rime", _named(kind), _parameter_key(arguments, seen)
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _dataclass_param_key(value, kind, seen, lambda part: _parameter_key(part, seen))
    if (boxed := _container_param_key(value, kind, lambda part, _: _parameter_key(part, seen), seen,
                                      reject_device=False)) is not None:
        return boxed
    if isinstance(value, types.FunctionType):
        return "function", value.__module__, value.__qualname__
    try:
        hash(value)
    except TypeError:
        return "object", _named(kind), _Identity(value)
    return "object", _named(kind), value


class _SubKey:
    """DAG-memoized structural key for a `jcore.Jaxpr` with O(1) hash and O(V) equality."""

    __slots__ = ("_hash", "digest", "opaques")

    def __init__(self, digest: str, opaques: tuple[Hashable, ...]) -> None:
        self.digest, self.opaques, self._hash = digest, opaques, hash((digest, opaques))

    def __repr__(self) -> str:
        return f"_SubKey({self.digest!r})"

    def __hash__(self) -> int:
        return self._hash

    def __eq__(self, other) -> bool:
        return (self is other or (isinstance(other, _SubKey) and self._hash == other._hash
                                  and self.digest == other.digest and _subkeys_equal(self, other)))


def _subkey_child(entry) -> _SubKey | None:
    if (isinstance(entry, tuple) and len(entry) == 3 and entry[0] == "object"
            and entry[1] == "subkey" and isinstance(entry[2], _SubKey)):
        return entry[2]
    return None


def _subkeys_equal(left: _SubKey, right: _SubKey) -> bool:
    """Iterative pair-memoized equality of two `_SubKey` DAGs, O(V) even across distinct copies."""
    seen: set[tuple[int, int]] = set()
    stack: list[tuple[_SubKey, _SubKey]] = [(left, right)]
    while stack:
        first, second = stack.pop()
        if first is second:
            continue
        pair = (id(first), id(second))
        if pair in seen:
            continue
        seen.add(pair)
        if (first._hash != second._hash or first.digest != second.digest
                or len(first.opaques) != len(second.opaques)):
            return False
        for lhs, rhs in zip(first.opaques, second.opaques, strict=True):
            if lhs is rhs:
                continue
            lhs_child, rhs_child = _subkey_child(lhs), _subkey_child(rhs)
            if lhs_child is not None and rhs_child is not None:
                stack.append((lhs_child, rhs_child))
            elif lhs != rhs:
                return False
    return True


_JAXPR_DIGESTS: weakref.WeakKeyDictionary[jcore.Jaxpr, tuple[str, tuple[Hashable, ...]]] = (
    weakref.WeakKeyDictionary())
_IN_PROCESS_DIGESTS: weakref.WeakKeyDictionary[jcore.Jaxpr, _SubKey] = weakref.WeakKeyDictionary()
_BODY_KEYS: dict[bool, weakref.WeakKeyDictionary[jcore.Jaxpr, _SubKey | None]] = {
    setting: weakref.WeakKeyDictionary() for setting in (False, True)}
_PROVENANCE_KEYS: weakref.WeakKeyDictionary[jcore.Jaxpr, str] = weakref.WeakKeyDictionary()


class _Unshareable(Exception):
    """Raised internally by `body_key` when a body holds nested consts, cycles, or device arrays."""


def _nested_const_key(const) -> Hashable:
    if isinstance(const, jax.Array) and not isinstance(const, jax_core.Tracer):
        return "object", _named(type(const)), _Identity(const)
    return parameter_key(const)


def _extended_dtype(dtype) -> Hashable | None:
    if isinstance(dtype, (str, np.dtype)):
        return None
    return ("object", "extended_dtype", dtype) if jnp.issubdtype(dtype, jax.dtypes.extended) else None


class _FitKeys:
    """What a fit's keys share while it lowers alternative rungs of its original trace (`fitting`): each
    reboxed typed body's live owner (`fit_body_owner`), whose structural digest its reboxings read."""

    def __init__(self):
        self.wrapped: weakref.WeakValueDictionary[tuple, jcore.Jaxpr] = weakref.WeakValueDictionary()
        self.aliases: weakref.WeakKeyDictionary[jcore.Jaxpr, weakref.ReferenceType[jcore.Jaxpr]] = (
            weakref.WeakKeyDictionary())

    def owner(self, body: jcore.Jaxpr) -> jcore.Jaxpr:
        if (alias := self.aliases.get(body)) is not None and (owner := alias()) is not None:
            return owner
        # Attached constants are not in a body's structural digest. Its binders and effects are.
        key = id(body.eqns), id(body.outvars), id(body.effects), tuple(body.constvars), tuple(body.invars)
        if (owner := self.wrapped.get(key)) is None:
            owner = self.wrapped[key] = body
        self.aliases[body] = weakref.ref(owner)
        return owner


_FIT_KEYS = _cache.untraced(contextvars.ContextVar[_FitKeys | None]("fit_keys", default=None))


@contextlib.contextmanager
def fitting() -> Iterator[None]:
    """Within the block, a fit's keys share its bodies' owners (`_FitKeys`), as it lowers alternative rungs
    of its original trace (`dew.algebra.fusion.fit_analysis`)."""
    token = _FIT_KEYS.set(_FitKeys())
    try:
        yield
    finally:
        _FIT_KEYS.reset(token)


def fit_body_owner(jaxpr: jcore.Jaxpr) -> jcore.Jaxpr:
    """Live owner of a reboxed typed body's structural digest; never used to run the body."""
    scope = _FIT_KEYS.get()
    return jaxpr if scope is None else scope.owner(jaxpr)


def _owned(jaxpr: jcore.Jaxpr) -> tuple[jcore.Jaxpr, jcore.Jaxpr | None]:
    """`jaxpr`'s structure as its digests read it (its open program or its reboxing's owner) and the object
    caches hold it by (the owner, else `jaxpr`); none within `unsized` or `unplaced`, whose keys read less."""
    inner = jaxpr.jaxpr
    owner = fit_body_owner(inner)
    return owner, (jaxpr if owner is inner else owner) if _SIZED.get() and _PLACED.get() else None


def _in_process_digest(jaxpr: jcore.Jaxpr) -> _SubKey:
    inner, held = _owned(jaxpr)
    if held is None:
        return _SubKey(*_body_digest(inner, in_process=True, reject_device=False))
    # A body's whole-body key reading every parameter is this digest; not the reverse (device buffers).
    if (cached := _BODY_KEYS[False].get(held) or _IN_PROCESS_DIGESTS.get(held)) is None:
        digest = _body_digest(inner, in_process=True, reject_device=False)
        cached = _IN_PROCESS_DIGESTS[held] = _SubKey(*digest)
    return cached


def _body_key_of(jaxpr: jcore.Jaxpr, *, cached_only: bool = False) -> _SubKey | None:
    """`body_key`'s: the body's structure (`_body_digest`, a key by setting of `_rules_unread`) and each
    constant it holds by value where it lies on the host (`TypedNdArray`); None where one lies on a device."""
    if any(isinstance(const, jax.Array) for const in jaxpr.consts):
        return None
    inner, held = _owned(jaxpr)
    keys = _BODY_KEYS[_rules_unread()]
    if held is not None and held in keys:
        made = keys[held]
    elif cached_only:
        return None
    else:
        try:
            made = _SubKey(*_body_digest(inner, in_process=True, reject_device=True))
        except _Unshareable:
            made = None
        if held is not None:
            keys[held] = made
    if made is None or not jaxpr.consts:
        return made
    constants = tuple(parameter_key(const) for const in jaxpr.consts)
    return _SubKey(hashlib.blake2b(repr((made.digest, constants)).encode()).hexdigest(), made.opaques)


def _dataclass_param_key(value, kind: type, seen: set[int], recurse: Callable[..., Hashable], *,
                         opaques: list[Hashable] | None = None, reject_device: bool = False,
                         in_process: bool = False) -> Hashable:
    """A dataclass's structural key: its class (by name, or itself `in_process`) and each field's key
    (`recurse`), a field left unset (`init=False`, never assigned) keyed as such; cycle-safe. In process,
    by the equality it states where it writes its own (`_compared_as_stated`); by identity where it compares
    by identity or holds an attribute no field states; refused there under `reject_device`."""
    if in_process and _compared_as_stated(kind, value):
        return _opaque_parameter(_named(kind), value, opaques)
    fields = dataclasses.fields(value)
    identified = kind.__eq__ is object.__eq__
    if in_process and not identified:
        names = {field.name for field in fields}
        inst = value.__dict__ if any("__dict__" in cls.__dict__ for cls in kind.__mro__) else None
        identified = (inst is not None and not set(inst).issubset(names)) or any(
            not set((s,) if isinstance(s, str) else s).issubset(names | {"__dict__", "__weakref__"})
            for cls in kind.__mro__ if (s := cls.__dict__.get("__slots__")) is not None)
    if identified:
        if reject_device:
            raise _Unshareable
        return _opaque_parameter(_named(kind), _Identity(value), opaques)
    return _cycle_guard(value, kind, seen, reject_device=reject_device, opaques=opaques, build=lambda: (
        "record", _opaque_parameter("class", kind, opaques) if in_process else _named(kind),
        tuple((f.name, recurse(getattr(value, f.name)) if hasattr(value, f.name) else (f.name, "unset"))
              for f in fields)))


def _compared_as_stated(kind: type, value) -> bool:
    """Whether a dataclass `value` compares by an equality its class writes itself (`eq=False`, its own
    `__eq__`, hashing; a span's kind, `derivative_kinds.Protected.key`, held on it once read)."""
    if kind.__dataclass_params__.eq or kind.__eq__ is object.__eq__:
        return False
    try:
        hash(value)
    except TypeError:
        return False
    return True


def _in_process_param_key(value, opaques: list[Hashable] | None, *, reject_device: bool,
                          seen: set[int] | None = None) -> Hashable:
    """In-process structural key retaining executable identities and never copying device buffers. In an
    ordered tree the opaque entries take their slots as the key is built, not in a second walk of it."""
    kind = type(value)
    if value is None or kind in (bool, str, int):
        return kind.__name__, value
    if kind is float:
        return "float", value.hex()
    if isinstance(value, ShapedArray):
        key = _abstract_key(value), _extended_dtype(value.dtype)
        return key if opaques is None else _collect_opaque(key, opaques)
    if isinstance(value, jcore.Jaxpr):
        if reject_device:
            if (child := _body_key_of(value)) is None:
                raise _Unshareable
            return "jaxpr", child.digest, _opaque_parameter("subkey", child, opaques), ()
        child = _in_process_digest(value)
        reference = _opaque_parameter("subkey", child, opaques)
        consts = tuple(_nested_const_key(c) for c in value.consts) if value.consts else ()
        if consts and opaques is not None:
            consts = tuple(_collect_opaque(c, opaques) for c in consts)
        return "jaxpr", child.digest, reference, consts
    if isinstance(value, jax.Array) and not isinstance(value, jax_core.Tracer):
        if reject_device:
            raise _Unshareable
        return _opaque_parameter(_named(kind), _Identity(value), opaques)
    if reject_device and isinstance(value, jax_core.Tracer):
        # A traced value (a closure's cell over a trace's own) is its trace's alone.
        raise _Unshareable
    if isinstance(value, types.BuiltinFunctionType):
        return _opaque_parameter(_named(kind), value, opaques)
    active = set() if seen is None else seen
    if isinstance(value, types.FunctionType):
        # Whole-body reuse keys a closure by what it computes; every other key by its identity.
        return (_function_key(value, opaques, active) if reject_device
                else _opaque_parameter(_named(kind), value, opaques))
    if isinstance(value, HiPrim):  # Its class, the types it reads and makes and its parameters: all it reads.
        return ("hi primitive", _opaque_parameter("class", kind, opaques), *(
            _in_process_param_key(part, opaques, reject_device=reject_device, seen=active)
            for part in (value.in_avals, value.out_aval, value.params)))
    if isinstance(value, _rime_facts.VALUE_TYPES):
        return "rime", _named(kind), value
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return _dataclass_param_key(
            value, kind, active,
            lambda part: _in_process_param_key(part, opaques, reject_device=reject_device, seen=active),
            opaques=opaques, reject_device=reject_device, in_process=True)
    if (boxed := _container_param_key(
            value, kind, lambda part, slots: _in_process_param_key(part, slots, reject_device=reject_device,
                                                                  seen=active),
            active, reject_device=reject_device, opaques=opaques)) is not None:
        return boxed
    if callable(value) and not isinstance(value, (type, np.dtype, jax.sharding.Mesh, enum.Enum)):
        if reject_device:
            raise _Unshareable
        if kind.__eq__ is object.__eq__:
            return _opaque_parameter(_named(kind), _Identity(value), opaques)
        try:
            hash(value)
        except TypeError:
            return _opaque_parameter(_named(kind), _Identity(value), opaques)
        return _opaque_parameter(_named(kind), value, opaques)
    key = _parameter_key_other(value, kind, active)
    return key if opaques is None else _collect_opaque(key, opaques)


def _function_key(value: types.FunctionType, opaques: list[Hashable] | None, seen: set[int]) -> Hashable:
    """A Python function's whole-body reuse key (`body_key`): its code and each value it closes over and
    defaults to (a closure a call makes afresh at each trace, `norm_swiglu._Stored`'s, keys alike where it
    holds alike); by its identity where a value refuses it (a traced value, a device array, a cycle, a cell
    not yet bound: ValueError). Its module's globals are not read."""
    slots = len(opaques or ())
    try:
        cells = tuple(cell.cell_contents for cell in value.__closure__ or ())
    except ValueError:
        return _opaque_parameter(_named(type(value)), value, opaques)
    try:
        return _cycle_guard(value, type(value), seen, reject_device=True, opaques=opaques, build=lambda: (
            "function", _opaque_parameter("code", value.__code__, opaques), *(
                _in_process_param_key(part, opaques, reject_device=True, seen=seen)
                for part in (cells, value.__defaults__, value.__kwdefaults__))))
    except _Unshareable:
        if opaques is not None:
            del opaques[slots:]
        return _opaque_parameter(_named(type(value)), value, opaques)


def _opaque_parameter(name: str, value: Hashable, opaques: list[Hashable] | None) -> Hashable:
    key = ("object", name, value)
    return key if opaques is None else _object_ref(key, opaques)


def _object_ref(key: tuple, opaques: list[Hashable]) -> Hashable:
    slot = len(opaques)
    opaques.append(key)
    return "object_ref", key[1], slot


def _collect_opaque(key, opaques: list[Hashable]) -> Hashable:
    """Hoist any `("object", cls, held)` entries out of `key` into `opaques`, replacing each with a
    deterministic positional reference so the remaining key hashes cross-process without object addresses."""
    if not isinstance(key, tuple):
        return key
    if len(key) == 3 and key[0] == "object":
        return _object_ref(key, opaques)
    # Most subkeys are plain. Retain their tuples; only copy a path with a hoisted entry.
    rebuilt = None
    for index, part in enumerate(key):
        if isinstance(part, tuple) and (resolved := _collect_opaque(part, opaques)) is not part:
            if rebuilt is None:
                rebuilt = list(key)
            rebuilt[index] = resolved
    return key if rebuilt is None else tuple(rebuilt)


_TRANSFORMATION_RULES: dict[jcore.Primitive, frozenset[str]] = {
    custom_jvp_call_p: frozenset({"jvp", "jvp_jaxpr_fun"}), custom_vmap_p: frozenset({"rule"}),
    custom_vjp_call_p: frozenset({"fwd", "fwd_jaxpr_thunk", "bwd", "out_trees"})}
"""Each JAX primitive's parameters only a transformation of its equation reads (a derivative's rule, a
batching rule; a custom JVP's thunk JAX makes afresh at each trace): it lowers by its others alone."""


def _rules_unread() -> bool:
    """Whether no transformation follows a body's rewrite (`fusion.LOWERED_AS_REWRITTEN`): its
    `_TRANSFORMATION_RULES` keyed as unread, its whole-body key one of its own (`_BODY_KEYS`)."""
    from dew.algebra.fusion import LOWERED_AS_REWRITTEN  # fusion imports this module

    return LOWERED_AS_REWRITTEN.get()


def _digest_parameters(equation: jcore.JaxprEqn, opaques: list[Hashable],
                       in_process: bool, reject_device: bool) -> Hashable:
    params = equation.params
    if not in_process:
        return _collect_opaque(parameters_key(equation.primitive, params)[1], opaques)
    parameters_by_name = params.items()
    ordered = sorted(parameters_by_name) if len(params) > 1 else parameters_by_name
    rules = _TRANSFORMATION_RULES.get(equation.primitive)
    unread = rules if rules is not None and _rules_unread() else frozenset()
    return tuple((name, ("rule", "unread") if name in unread else
                  _in_process_param_key(part, opaques, reject_device=reject_device))
                 for name, part in ordered)


_BLOCK = 1 << 16
"""The bytes of a digest's stream held before they are fed to its hasher (`_Stream`)."""

_PIECE = 2047
"""The most bytes a digest's hasher is fed at once (`_Stream`): CPython's hasher releases the GIL for an
update of 2 KiB or more (`HASHLIB_GIL_MINSIZE`), and from then on for every update of it however small."""


class _Stream:
    """A digest's byte stream (`_body_digest`, `provenance_key`, `opaque`'s), held and fed to its hasher a
    block at a time, in pieces under the size its hasher releases the GIL for (`_PIECE`): a thread that
    releases the GIL waits to take it again behind the process's other threads (a compile's certifications,
    a GIL switch interval each), so a body digested a part at a time, each part's update releasing it, waited
    at every part, and a stream fed whole once at every digest."""

    __slots__ = ("_hasher", "_held")

    def __init__(self):
        self._hasher, self._held = hashlib.blake2b(digest_size=20), bytearray()

    def feed(self, spelled: bytes) -> None:
        held = self._held
        held += spelled
        if len(held) >= _BLOCK:
            self._fed()

    def _fed(self) -> None:
        update = self._hasher.update
        with memoryview(self._held) as held:
            for start in range(0, len(held), _PIECE):
                update(held[start:start + _PIECE])
        self._held.clear()

    def hexdigest(self) -> str:
        self._fed()
        return self._hasher.hexdigest()


def _spelled(part: Hashable) -> bytes:
    """A part of a digest's stream as the stream holds it: its `repr`, encoded."""
    return repr(part).encode()


def _tupled(parts: Sequence[bytes]) -> bytes:
    """`_spelled` of a tuple whose items are spelled `parts`: `repr`'s form of a tuple, composed of its items'
    spellings, so an item repeating through a body is spelled once."""
    return b"(" + parts[0] + b",)" if len(parts) == 1 else b"(" + b", ".join(parts) + b")"


def _body_aval_key(emit: Callable[[Hashable], None], opaques: list[Hashable], *,
                   in_process: bool) -> Callable[[jax_core.AbstractValue], bytes]:
    """Each abstract value's key in this exact body, spelled (`_spelled`): a plain one's as the process
    spelled it (`_abstract_spelled`) and, in process, numbered by its descriptor; one with opaque parts keyed
    once a body and spelled at each use, as its parts take fresh slots."""
    # A body's binders hold its avals live.
    spellings: dict[int, bytes] = {}
    keys: dict[int, Hashable] = {}

    def keyed(given) -> Hashable:
        if (key := keys.get(id(given))) is None:
            key = keys[id(given)] = parameter_key(given)
        return key

    if not in_process:
        def portable_key(given) -> bytes:
            if (ready := spellings.get(id(given))) is not None:
                return ready
            # Its key `parameter_key`'s, `_abstract_key` at the scope's sizing.
            plain = (_abstract_spelled(given, sized=_SIZED.get(), placed=_PLACED.get())
                     if isinstance(given, ShapedArray) else None)
            if plain is not None:
                spellings[id(given)] = plain
                return plain
            return _spelled(_collect_opaque(keyed(given), opaques))

        return portable_key

    descriptors: dict[bytes, bytes] = {}

    def descriptor(encoded: bytes) -> bytes:
        # Ordinals follow the exact encoding, not equality of an arbitrary parameter.
        ordinal = descriptors.get(encoded)
        if ordinal is None:
            ordinal = descriptors[encoded] = b"%d" % len(descriptors)
            emit(("abstract_descriptor", encoded))
        return ordinal

    def aval_key(given) -> bytes:
        if not isinstance(given, ShapedArray):
            return _spelled(_collect_opaque(keyed(given), opaques))
        if (ready := spellings.get(id(given))) is not None:
            return ready
        extended = _extended_dtype(given.dtype)
        if extended is None and (plain := _abstract_spelled(given, sized=True)) is not None:
            # `_spelled((_abstract_key(given), None))`.
            encoded = b"(%b, None)" % plain
        else:
            before = len(opaques)
            key = _collect_opaque((_abstract_key(given), extended), opaques)
            if len(opaques) != before:
                return _spelled(key)
            encoded = _spelled(key)
        spellings[id(given)] = ordinal = descriptor(encoded)
        return ordinal

    return aval_key


def _body_digest(jaxpr: jcore.Jaxpr, *, in_process: bool = True,
                 reject_device: bool = False) -> tuple[str, tuple[Hashable, ...]]:
    """Compute `(blake2b_hex, opaques)` for `jaxpr`. With `in_process=True`, executable callables,
    primitive objects, and extended dtypes stay by exact identity in `opaques`; with `reject_device=True`,
    any `jax.Array` literal/parameter or nested `consts` raises `_Unshareable` without touching device
    buffers.

    The digest is of one stream (`_Stream`): each part spelled (`_spelled`) with a NUL after it, a literal's
    bytes after its part, and each variable read by its binder's. An equation's part is spelled of its items'
    spellings (`_tupled`), each of its primitive, context and plain abstract values spelled once a body."""
    stream = _Stream()
    feed = stream.feed
    opaques: list[Hashable] = []
    contexts: dict[int, bytes] = {}
    primitives: dict[int, bytes] = {}
    binders: dict[jcore.Var, bytes] = {}

    def feed_part(part: Hashable) -> None:
        feed(_spelled(part) + b"\0")

    aval_key = _body_aval_key(feed_part, opaques, in_process=in_process)

    def bind(variables: Sequence[jcore.Var]) -> None:
        # Encode each ordinal once. Preserve both the in-process tag and persistent textual format.
        for var in variables:
            at = len(binders)
            binders[var] = ((at << 8) | 1).to_bytes(9, "little") if in_process else b"('var', %d)\0" % at

    def feed_atom(atom) -> None:
        if isinstance(atom, jcore.Literal):
            if isinstance(atom.val, jax.Array) and not isinstance(atom.val, jax_core.Tracer):
                if reject_device:
                    raise _Unshareable
                held = _collect_opaque(("object", "jax.Array", _Identity(atom.val)), opaques)
                feed(b"('lit_device', %b, %b)\0" % (_spelled(held), aval_key(atom.aval)))
                return
            dtype, value = held_bits(atom.val)
            raw = value.tobytes()
            ext = _collect_opaque(_extended_dtype(dtype), opaques) if in_process else None
            feed(b"('lit', %b, %b, %b, %d, %b)\0%b\0" % (_spelled(str(dtype)), _spelled(ext),
                                                         _spelled(value.shape), len(raw), aval_key(atom.aval),
                                                         raw))
        else:
            feed(binders[atom])

    def var_key(var: jcore.Var) -> bytes:
        return b"(%b, %b)" % (b"True" if isinstance(var, jcore.DropVar) else b"False", aval_key(var.aval))

    def effects_key(effects) -> bytes:
        # An effect on an input (a ref's read, write or accumulation, `JaxprInputEffect`) names the input's
        # variable, which is each trace's own: keyed by that variable's place in the body (`bind`), so like
        # bodies key alike. The others by their keys, in the order of their spellings (`_ordered`).
        on_inputs, others = [], []
        for effect in effects:
            place = binders.get(effect.input) if isinstance(effect, jax_effects.JaxprInputEffect) else None
            if place is None:
                others.append(parameter_key(effect))
            else:
                on_inputs.append(b"(%b, %b)" % (_spelled(_named(type(effect))), place))
        rest = _spelled(_collect_opaque(_ordered(others), opaques)) if others else b"()"
        return b"(%b, %b)" % (_tupled(sorted(on_inputs)) if on_inputs else b"()", rest)

    feed(b"('constvars', %b)\0" % _tupled([var_key(var) for var in jaxpr.constvars]))
    feed(b"('invars', %b)\0" % _tupled([var_key(var) for var in jaxpr.invars]))
    bind(jaxpr.constvars)
    bind(jaxpr.invars)
    feed(b"('eqns', %d)\0" % len(jaxpr.eqns))
    for equation in jaxpr.eqns:
        ctx = equation.ctx
        if (context := contexts.get(id(ctx))) is None:
            if in_process:
                # JAX interns `JaxprEqnContext` by all fields (`no_collectives` and `cur_abstract_mesh`
                # included), so keying the interned object preserves every equation-local policy in O(1).
                ctx_key = _collect_opaque(("object", "eqn_ctx", ctx), opaques)
            else:
                ctx_key = _collect_opaque(parameter_key(context_key(ctx)), opaques)
            context = contexts[id(ctx)] = _spelled(ctx_key)
        params = (_spelled(_digest_parameters(equation, opaques, in_process, reject_device))
                  if equation.params else b"()")
        effects = effects_key(equation.effects) if equation.effects else b"()"
        primitive = equation.primitive
        if (called := primitives.get(id(primitive))) is None:
            # Like interned equation contexts, the primitive object is held by every equation.
            called = primitives[id(primitive)] = _spelled(
                _collect_opaque(("object", "primitive", primitive), opaques) if in_process
                else (_named(type(primitive)), primitive.name))
        feed(b"(%b, %b, %b, %b, %d, %b)\0" % (called, params, context, effects, len(equation.invars),
                                               _tupled([var_key(var) for var in equation.outvars])))
        for atom in equation.invars:
            feed_atom(atom)
        bind(equation.outvars)
    feed(b"('outvars', %d)\0" % len(jaxpr.outvars))
    for atom in jaxpr.outvars:
        feed_atom(atom)
    feed(b"('effects', %b)\0" % (effects_key(jaxpr.effects) if jaxpr.effects else b"()"))
    return stream.hexdigest(), tuple(opaques)


def jaxpr_digest(jaxpr: jcore.Jaxpr, *, in_process: bool = False) -> tuple[str, tuple[Hashable, ...]]:
    """Structural `(hex_digest, opaques)` of `jaxpr` (constvars/invars avals, equations, parameters,
    contexts, literals, outvars, and effects; excluding `jaxpr.consts` values). Plain data when `in_process`
    is False and `opaques` is empty; with `in_process=True` returns a DAG-memoized `_SubKey` preserving exact
    primitive, callable, equation-context, and extended-dtype identities without touching device buffers."""
    if in_process:
        sub = _in_process_digest(jaxpr)
        return sub.digest, (sub,)
    inner = jaxpr.jaxpr
    # Each cache holds the body by its own object: its open program JAX makes anew at each read.
    if (unsized_digests := _UNSIZED_DIGESTS.get()) is not None and not _SIZED.get():
        # Its meshes by their axes' names and types (`unsized`): kept apart from the sized digests, each
        # program's once within the block (a body two equations share).
        if (cached := unsized_digests.get(jaxpr)) is None:
            cached = unsized_digests[jaxpr] = _body_digest(inner, in_process=False, reject_device=False)
        return cached
    if (cached := _JAXPR_DIGESTS.get(jaxpr)) is not None:
        return cached
    digest = _JAXPR_DIGESTS[jaxpr] = _body_digest(inner, in_process=False, reject_device=False)
    return digest


def body_key(closed: jcore.Jaxpr, *, cached_only: bool = False) -> Hashable | None:
    """Exact DAG-memoized structural key for whole-body reuse. Bodies holding concrete device buffers or
    traced values (even in a nested call) are not shared; a constant on the host is keyed by its value.
    With `cached_only`, read a key already admitted by the owning rewrite; do not digest the body again for
    recognition."""
    return _body_key_of(closed, cached_only=cached_only)


def _walk_sub_provenance(value, out: list[str], seen: set[int]) -> None:
    """Collect recursive provenance digests for any nested `jcore.Jaxpr` inside equation parameters."""
    if isinstance(value, jcore.Jaxpr):
        out.append(provenance_key(value))
    elif isinstance(value, (tuple, list, Mapping)):
        parts = value if not isinstance(value, Mapping) else (
            part for _, part in sorted(value.items(), key=lambda entry: repr(entry[0])))
        for part in parts:
            _walk_sub_provenance(part, out, seen)
    elif dataclasses.is_dataclass(value) and not isinstance(value, type) and id(value) not in seen:
        seen.add(id(value))
        try:
            for field in dataclasses.fields(value):
                _walk_sub_provenance(getattr(value, field.name), out, seen)
        finally:
            seen.discard(id(value))


def provenance_key(closed: jcore.Jaxpr) -> str:
    """DAG-memoized digest of `closed`'s root/nested `debug_info` and every equation's `source_info`
    (`name_stack` and raw traceback frames), used by `program._STRUCTURAL_CLOSED` so a modified body is never
    substituted across differing equation or nested-body provenance (row 13020)."""
    inner = closed.jaxpr
    # Held by the body's own object: its open program JAX makes anew at each read.
    if (cached := _PROVENANCE_KEYS.get(closed)) is not None:
        return cached
    stream = _Stream()

    def feed(part) -> None:
        stream.feed(_spelled(part) + b"\0")

    di = inner.debug_info
    if di is None:
        feed(("debug_info", None))
    else:
        result_paths = (di.result_paths if isinstance(di.result_paths, (type(None), tuple))
                        else repr(di.result_paths))
        feed(("debug_info", di.traced_for, di.func_src_info, di.arg_names, result_paths))
    source_encodings: dict[tuple[int, int], bytes] = {}
    for equation in inner.eqns:
        si = equation.source_info
        tb, names = si.traceback, si.name_stack.stack
        # The equations keep both inputs live; the same traceback can have different name stacks.
        source = id(tb), id(names)
        if (encoded := source_encodings.get(source)) is None:
            frames = None
            if tb is not None:
                codes, lastis = tb.raw_frames()
                frames = tuple((code.co_filename, code.co_qualname, code.co_firstlineno, lasti)
                               for code, lasti in zip(codes, lastis, strict=True))
            encoded = source_encodings[source] = _spelled(("eqn", names, frames)) + b"\0"
        stream.feed(encoded)
        if equation.params:
            nested: list[str] = []
            _walk_sub_provenance(equation.params, nested, set())
            if nested:
                feed(("nested", tuple(nested)))
    digest = stream.hexdigest()
    _PROVENANCE_KEYS[closed] = digest
    return digest


class _Identity:
    """An unhashable parameter as a key: equal to a key of the same object alone, the object held."""

    __slots__ = ("held",)

    def __init__(self, held):
        self.held = held

    def __hash__(self) -> int:
        return id(self.held)

    def __eq__(self, other) -> bool:
        return isinstance(other, _Identity) and other.held is self.held


class _Resolving(NamedTuple):
    """What one outermost resolving call (`opaque`) and the calls its `resolve` makes have resolved, each
    held beside the object whose identity names it, so no other object takes that identity while the call
    lasts: each nested program's resolved opaques' digest, by the identity of its opaques (the tuple
    `jaxpr_digest` holds for its body, which every key of that body shares) and the resolver (`bodies`); each
    opaque value's resolved part, spelled (`_spelled`), by its name, the identity of its value and the
    resolver (`parts`: a kernel's bodies hold one abstract ref at many parts)."""

    bodies: dict[tuple[int, Callable], tuple[tuple, str]]
    parts: dict[tuple[str, int, Callable], tuple[object, bytes]]


_RESOLVED: contextvars.ContextVar[_Resolving | None] = contextvars.ContextVar("resolved", default=None)
"""What the outermost resolving call running has resolved (`_Resolving`); None outside one."""


def opaque(key, *, resolve: Callable[..., Hashable] | None = None) -> Hashable:
    """Replace identity-only parameters with their type names for a portable description.
    A consumer with a narrower vocabulary can also supply their values by `resolve`, including
    those of nested programs. It must decline values it cannot identify. A nested program
    (`_SubKey`, one a DAG shares among the equations calling it) is resolved once a call and stands as
    its structural digest beside the digest of its resolved opaques: written out at every call of it, a
    kernel body's nested calls grew its description exponentially in their depth. The resolved digest is
    held by the opaques' identity, never by `_SubKey` equality, which is weaker than what `resolve` reads
    (a JAX abstract ref compares equal across kinds `resolve` tells apart); an opaque value is resolved once
    a call, by its identity, however many nested programs hold it."""
    if resolve is None:
        return _opaque(key, None, _Resolving({}, {}))
    if (held := _RESOLVED.get()) is not None:
        return _opaque(key, resolve, held)
    resolving = _Resolving({}, {})
    with _records.scoped(_RESOLVED, resolving):
        return _opaque(key, resolve, resolving)


def _opaque(key, resolve: Callable[..., Hashable] | None, resolving: _Resolving) -> Hashable:
    if isinstance(key, tuple) and len(key) == 3 and key[0] == "object":
        if resolve is None:
            return key[:2]
        value = key[2]
        if isinstance(value, _SubKey):
            named = (id(value.opaques), resolve)
            if (found := resolving.bodies.get(named)) is None:
                parts = _Stream()
                parts.feed(_tupled([_resolved_part(part, resolve, resolving) for part in value.opaques]))
                found = resolving.bodies[named] = (value.opaques, parts.hexdigest())
            return (*key[:2], value.digest, found[1])
        return (*key[:2], resolve(value.held if isinstance(value, _Identity) else value))
    if isinstance(key, tuple):
        return tuple(_opaque(part, resolve, resolving) for part in key)
    return key


def _resolved_part(part: Hashable, resolve: Callable[..., Hashable], resolving: _Resolving) -> bytes:
    """A nested program's opaque `part` resolved (`_opaque`), spelled (`_spelled`): an opaque value's once a
    resolving call (`_Resolving.parts`)."""
    if not (isinstance(part, tuple) and len(part) == 3 and part[0] == "object"
            and not isinstance(part[2], _SubKey)):
        return _spelled(_opaque(part, resolve, resolving))
    value = part[2].held if isinstance(part[2], _Identity) else part[2]
    named = (part[1], id(value), resolve)
    if (found := resolving.parts.get(named)) is None:
        found = resolving.parts[named] = value, _spelled((*part[:2], resolve(value)))
    return found[1]


def _named(kind: type) -> str:
    """A type's import path, which names it in every process."""
    return f"{kind.__module__}.{kind.__qualname__}"


def declarations(language: object) -> Declarations:
    """A language's declarations (egglog's `HasDeclarations`), which reading at import frees its defining
    frame (`linear_scan._DECLARATIONS`)."""
    if not isinstance(language, HasDeclarations):
        raise TypeError(f"{language!r} declares no egglog language")
    return language.__egg_decls__


type Ranges = Mapping[int, float | tuple[float, float] | Proven] | None
"""Declared ranges by input index (`region`'s): a bound on an input's magnitude, an interval, or what a
program around the input proves of it (`Proven`)."""


class Analysis(NamedTuple):
    """An equation walk before any egglog terms are needed."""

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
    ext_bound = _declared(ext)
    ext_apart = _held_apart(_declared_apart(ext), out_var.aval.dtype)
    floors = [f for f in (proved.floor, ext_apart.floor) if f is not None]
    floor = max(floors) if floors else None
    nonzero = proved.nonzero_floor
    if (other := ext_apart.nonzero_floor) is not None and (nonzero is None or other > nonzero):
        nonzero = other
    sign = proved.sign if proved.sign != 0 else ext_apart.sign
    merged = _held_apart(Apart(
        floor, sign, proved.number or ext_apart.number,
        proved.finite or ext_apart.finite, proved.unit_norm or ext_apart.unit_norm,
        proved.dyadic_scale or ext_apart.dyadic_scale, nonzero,
    ), out_var.aval.dtype)
    bounds = [b for b in (bound if proved.finite else None,
                          ext_bound if ext_apart.finite else None) if b is not None]
    best = min(bounds) if bounds else None
    return (best if merged.finite else None), merged


def materialized(proof: Analysis) -> Region:
    """Write an analyzed program into egglog's language once a rule can use it."""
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


def equation_configs(ctx: jax_core.JaxprEqnContext) -> Mapping[str, object]:
    """The configs an equation was traced under, by name: JAX's `JaxprEqnContext.configs` (from 0.12.1 its
    one record of them, its fields gone), in the order `config.jaxpr_eqn_ctx_names()` names them."""
    return dict(zip(jax_config.jaxpr_eqn_ctx_names(), ctx.configs, strict=True))


def context_key(ctx: jax_core.JaxprEqnContext) -> tuple:
    """An equation's context as plain data (`parameter_key`, a key across processes): its XLA metadata and
    each config it was traced under by name (`equation_configs`), a layout mode by its name, as an enum member
    is no data apart from its process; the mesh it was traced under none within `unplaced`."""
    placed = _PLACED.get()
    return ctx.xla_metadata, tuple((name, str(value) if name == "layout_tracing_mode" else value)
                                   for name, value in equation_configs(ctx).items()
                                   if placed or name != "abstract_mesh_context_manager")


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
    """The finite magnitude bound and `Apart` proven of `equation`'s single output from its operands'."""
    operands = [magnitude_of(atom) for atom in equation.invars]
    held_apart = [apart_of(atom) for atom in equation.invars]
    # An exponential of a value at most 0 is at most 1 in the reals, at most 2 as computed: a native
    # exponential is not certified under 1 (`ex2.approx`'s relative error, 2**-22.5, is more than an ulp
    # of 1), so it is given one power.
    exponentiated = name in ("exp", "exp2") and held_apart[0].sign < 0
    bound = UNIT + 1 if exponentiated else _bounded(equation, name, operands, held_apart)
    proved = _apart(equation, name, held_apart, operands, bound)
    # A bound is stated of a value proven finite alone, as a rewrite's side condition reads it (row 5780):
    # a NaN's tanh is no number, and a product of a value that overflowed reads the
    # bound its real factors have and computes an infinity.
    return (bound if proved.finite else None), proved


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
                 depth: int = 0) -> tuple[dict[jcore.Var, Magnitude | None], dict[jcore.Var, Apart]]:
    """Core walker for `proven`, shared between plain in-language proofs (`deep=False`) and deep slice
    proofs (`deep=True`, peeling calls, `concatenate`/`slice`/`stop_gradient`, NaN guards, and L2 norms)."""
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
                equation, held, apart, magnitude_of, apart_of, norm_track, softmax_track, depth,
                _proven_walk):
            continue
        for var in equation.outvars:
            held[var] = None
    return held, apart


def input_proof(value, dtype) -> tuple[Magnitude | None, Apart]:
    """An explicitly declared interval, in the dtype at which it enters the walk."""
    return _declared(value), _held_apart(_declared_apart(value), dtype)


def normal_or_zero(dtype, bound: Magnitude | None, apart: Apart) -> bool:
    if not jnp.issubdtype(dtype, jnp.floating):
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
    interning parameters (`dew.algebra.program._held`), sharing `_proven_walk` with `region` so both
    produce identical facts when `deep=False`. With `deep=True` and optional `consts`/`targets`, walks only
    the dependency slice of `targets` without touching tracers or device arrays, peeling called bodies and
    tracking `concatenate`, slicing, NaN guards, and unit-norm denominators."""
    return _proven_walk(jaxpr, consts=consts, targets=targets, deep=deep, init=given)


BOUNDED = _symbols(lambda operation: operation.bounded)
KEEPING_MAGNITUDE = _symbols(lambda operation: operation.keeps_magnitude)
INTEGRAL = _symbols(lambda operation: operation.integral)
BITWISE = _symbols(lambda operation: operation.bitwise)
KEEPING_SIGN = _symbols(lambda operation: operation.keeps_sign)
"""The symbols whose operations' values prove each fact of their operand's (`Operation`)."""


def _apart(equation: jcore.JaxprEqn, name: str, operands: list[Apart], bounds: list[Magnitude | None],
           bound: Magnitude | None) -> Apart:
    """What `equation`'s output holds beside its magnitude (`Apart`) from its operands' (`operands`), their
    magnitudes (`bounds`, each `|x| <= 2**a`) and its own (`bound`), by the real arithmetic over their
    boxes; a float rounds to nearest, monotone, so a result whose exact value is at least a normal power of
    two rounds to no less (`_held_apart` keeps such floors alone). An equation with no rule here, and one of
    an operand nothing is known of, states nothing: its output may be anything.

    A number, and finite. An output is a number where its operands are and its operation makes no NaN of
    them: a sum or a difference unless infinities of unknown or opposite sides meet; a product unless a
    value that may be zero meets one that may be infinite; a quotient unless both may be zero or both
    infinite; a root or a logarithm of a value at least 0; a maximum, a minimum, a selection, a negation, an
    absolute value, a power of an integer, an exponential, a logistic, a layout, a conversion and a maximum
    or minimum along an axis of numbers; a sum along axes of numbers on one side of zero. A tanh, an erf and
    a logistic of a number are finite (an infinity's is its side's limit). It is finite where it is a number
    made of finite operands (a quotient's divisor, and a negative power's operand, held away
    from zero) and its own bound is under its dtype's largest power; a contraction, and a sum along axes of
    either side's values, is a number only so: its partial sums, in whatever order its mode takes them,
    overflow under no bound within the dtype, and past one two of them may be infinities of opposite sides.

    A side of zero and a floor, a number's alone:
    - a sum of values on one side of zero stays there, at least the largest of their floors away, and so
      does a difference of values on either side;
    - a product's sign is its operands' multiplied and its floor their floors' sum; a square's, and an
      integer power's of `y >= 1`, likewise; a power's of `y <= -1` of a finite operand is at least
      `2**(y a)` where `2**(-y a)` is a float (the reciprocal of a power that overflows is zero), and keeps
      an odd power's sign only of an operand held away from zero (a zero's reciprocal takes the zero's own
      sign);
    - a quotient `x / y` of `|x| >= 2**l` and a finite `|y| <= 2**b` is at least `2**(l - b)`, and has a
      sign where its divisor is held away from zero;
    - a maximum is at least an operand that is at least 0, a minimum at most one that is at most 0, and
      each is one of its operands, as a selection is: at least the least of their floors;
    - `exp`, `exp2` of a finite `|x| <= 2**a <= 64`: at least `e**-(2**a)`, a power under the upper bound's
      own reciprocal for a native exponential's rounding (`_real_bound`);
    - `sqrt` of `x >= 2**l` is at least `2**(l // 2)` (correctly rounded); `rsqrt` of a finite
      `0 <= x <= 2**a` at least `2**-ceil(a / 2)`, less a power for a native reciprocal root's rounding, and
      above zero only of an operand above it (a negative zero's is negative infinity);
    - an absolute value, a negation (which turns the sign), a layout change, a conversion between floats, a
      maximum or minimum along an axis of at least one element keep a floor; a sum along axes of at least
      one element of values on one side of zero keeps theirs;
    - a sign of a number is a finite number on its operand's side, 1 away from zero where its operand is
      held away.
    A float is at least 0 where its operation makes it so of a number (a square, an even power, an absolute
    value, an exponential, a root, a logistic). A contraction's sign is not claimed: a mode that splits its
    operands into parts sums parts of either sign."""
    aval = equation.outvars[0].aval
    if not isinstance(aval, ShapedArray):
        return NOWHERE
    if not jnp.issubdtype(aval.dtype, jnp.floating):
        # An integer keeps a sign through the operations that keep one alone: its arithmetic wraps.
        kept = name in KEEPING_SIGN and (
            name != "convert_element_type" or _keeps_sign(equation.invars[0], equation.outvars[0])) and not (
            name.startswith("reduce_") and _reduced(equation) < 1)
        # An integer's bound holds of it where its operands' hold of them: a float that may be infinite
        # converts to a value its bound says nothing of (XLA saturates it), which stays so as a float again.
        proven = all(held.finite for held in operands)
        return _held_apart((operands[0] if kept else WHOLE)._replace(finite=proven), aval.dtype)
    if not operands:
        return NOWHERE
    made = _float_apart(equation, name, operands, bounds, aval.dtype)
    # Finite where its operands make it so and its own bound is within its dtype; a finite value is a number.
    finite = made.finite and _within(bound, aval.dtype)
    dyadic = ((name == "broadcast_in_dim" and operands[0].dyadic_scale)
              or (name == "select_n" and all(held.dyadic_scale for held in operands[1:])))
    made = made._replace(number=made.number or finite, finite=finite, dyadic_scale=dyadic)
    return _held_apart(made, aval.dtype)


def _float_apart(equation: jcore.JaxprEqn, name: str, operands: list[Apart],
                 bounds: list[Magnitude | None], dtype: DTypeLike) -> Apart:
    """`_apart` of a float output of `dtype` before its dtype holds it (`_held_apart`), `finite` before its
    own bound is read: whether its operands make it finite."""
    first, floors, signs = operands[0], [held.floor for held in operands], [held.sign for held in operands]
    numbers, finite = all(held.number for held in operands), all(held.finite for held in operands)
    known = [floor for floor in floors if floor is not None]
    every = known if len(known) == len(floors) else None
    if name in ("add", "sub"):
        shifted = operands if name == "add" else [operands[0], operands[1]._replace(sign=-operands[1].sign)]
        sign = _shared_sign(shifted, bounds)
        floor = max((found for found in floors if found is not None), default=None) if sign else None
        return Apart(floor, sign, numbers and (finite or sign != 0), finite)
    if name == "mul":
        return Apart(None if every is None else sum(every), math.prod(signs),
                     numbers and (finite or every is not None), finite)
    if name == "div":
        dividend, divisor = operands
        apart = divisor.floor is not None
        floor = (floors[0] - bounds[1] if floors[0] is not None and divisor.finite and bounds[1] is not None
                 and bounds[1] != NOTHING else None)
        return Apart(floor, signs[0] * signs[1] if apart else 0,
                     numbers and (apart or floors[0] is not None) and (dividend.finite or divisor.finite),
                     dividend.finite and divisor.number and apart)
    if name == "pow":
        # A finite base held above zero to a finite exponent is a positive number, finite where its own
        # bound is within its dtype (`_apart`), the case `_apart_bound` bounds.
        base, exponent = operands
        held = base.positive and base.finite and exponent.finite
        return Apart(None, 1 if base.positive else 0, held, held)
    if name in ("max", "min", "clamp"):
        return _extremes(name, operands, bounds)
    if name == "select_n":
        cases, case_bounds = operands[1:], bounds[1:]
        kept = [held.floor for held in cases if held.floor is not None]
        nonzero = [held.floor if held.floor is not None else held.nonzero_floor
                   for held, bound in zip(cases, case_bounds, strict=True) if bound != NOTHING]
        found = [floor for floor in nonzero if floor is not None]
        return Apart(min(kept) if len(kept) == len(cases) else None, _shared_sign(cases, case_bounds),
                     all(held.number for held in cases), all(held.finite for held in cases),
                     nonzero_floor=min(found, default=None) if len(found) == len(nonzero) else None)
    if name == "neg":
        return first._replace(sign=-first.sign)
    if name == "sign":
        return Apart(0 if first.floor is not None else None, first.sign, first.number, first.number)
    if name == "abs":
        return first._replace(sign=1)
    if name in ("square", "integer_pow"):
        return _power_apart(equation, first, bounds[0], dtype)
    if name in ("exp", "exp2", "sqrt", "rsqrt", "logistic", "log", "log2", "log1p"):
        return _transcendental_apart(name, first, bounds[0])
    if name == "dot_general":
        return Apart(None, 0, number=False, finite=finite)
    if name in BOUNDED:
        # Finite of a finite operand, each of them; a sine of an infinity is no number, but a tanh's and an
        # erf's are their side's 1 (XLA clamps the operand before its polynomial), so of a number they are
        # finite: a product that may overflow, which a window takes as its program proves it, bounds its
        # tanh still (spec alignment, 8993).
        held = first.number if name in ("tanh", "erf") else first.finite
        return Apart(None, 0, held, held)
    if name in INTEGRAL:
        return Apart(None, 0, first.number, first.finite)
    if name in KEEPING_SIGN:
        source = equation.invars[0]
        if name.startswith("reduce_") and _reduced(equation) < 1:
            return NOWHERE
        if name == "convert_element_type" and not _keeps_sign(source, equation.outvars[0]):
            return first._replace(floor=None, sign=0, unit_norm=False)
        floating = isinstance(source.aval, ShapedArray) and jnp.issubdtype(source.aval.dtype, jnp.floating)
        return first._replace(unit_norm=False) if floating else first._replace(floor=None, unit_norm=False)
    if name == "reduce_sum":
        if _reduced(equation) < 1:
            return WHOLE
        return Apart(first.floor if first.sign else None, first.sign, first.number and first.sign != 0,
                     first.finite)
    return NOWHERE


def _bounded(equation: jcore.JaxprEqn, name: str, operands: list[Magnitude | None],
             apart: list[Apart]) -> Magnitude | None:
    """A bound on the magnitude of `equation`'s output from its operands' (`operands`, `Magnitude`) and what
    they hold away from zero (`apart`), None where its primitive proves none (an exponential of a value of any
    magnitude, a quotient by a value nothing holds apart from zero), as its output's
    dtype holds it: a boolean at most 1 whatever made it (a tiny float converted is 1); an integer at most
    its dtype's range (`_integer_range`), within which a sum or a product wraps, and at it where an unsigned
    result may wrap from below zero (`uint32(0) - 1`, a negation, a conversion of int32's -1: `2**32 - 1`)
    and for a bitwise operation (int32's `not(-2**31)` is `2**31 - 1`); a float as the real arithmetic
    bounds it (`_real_bound`)."""
    aval = equation.outvars[0].aval
    # An extended dtype's value (a typed key) or symbolic `float0` tangent is no number.
    if (not isinstance(aval, ShapedArray) or _extended_dtype(aval.dtype) is not None
            or aval.dtype == jax.dtypes.float0):
        return None
    dtype = np.dtype(aval.dtype)
    if dtype == np.bool_:
        return UNIT
    real = _real_bound(equation, name, operands, apart, dtype)
    if not jnp.issubdtype(dtype, jnp.integer):
        return real
    full = _integer_range(dtype)
    source = equation.invars[0].aval
    from_unsigned = isinstance(source, ShapedArray) and jnp.issubdtype(source.dtype, jnp.unsignedinteger)
    wraps = jnp.issubdtype(dtype, jnp.unsignedinteger) and (
        name in ("neg", "sub") or (name == "convert_element_type" and not from_unsigned))
    if name in BITWISE or wraps:
        return full
    return None if real is None else min(real, full)


def _real_bound(equation: jcore.JaxprEqn, name: str, operands: list[Magnitude | None],
                apart: list[Apart], dtype: DTypeLike) -> Magnitude | None:
    """`_bounded`'s bound of an output of `dtype` as the real arithmetic on the operands' bounds proves it (a
    float's, or an integer's before its dtype wraps it), each operand `|x| <= 2**a` (`y`'s `2**b`). Each
    rule's reason over the box of its operands, and its float rounding's slack (a float rounds to nearest,
    monotone, so a result whose exact value is under a representable power of two `2**c` rounds to at most it:
    the rules whose bound is such a power spend no slack):
    - a comparison, `is_finite`, `sign`: at most 1 by its definition;
    - `tanh`, `logistic`, `sin`, `cos`, `erf` of a real operand: at most 1 everywhere in the reals, and at
      most 2 as computed: a native implementation's polynomial is not certified within the real range (an
      ulp past 1 breaks a bound of exactly 1), so it is given one power; unbounded over a complex operand;
    - `add`, `sub`: `|x +- y| <= 2**a + 2**b <= 2**(max(a, b) + 1)`, monotone in each operand;
    - `mul`: `|x y| <= 2**(a + b)`, bilinear, its extreme at the box's corners;
    - `max`, `min`, a selection, `neg`, `abs`, a conversion, a layout change, a maximum or minimum along an
      axis: no larger than an operand (`abs` least at its critical point 0, largest at a corner); a `min`
      with an operand at least 0, and a `max` with one at most 0, no larger than the other (a clamp's);
    - `floor`, `ceil`, `round`: at most `max(2**a, 1)` (`ceil(2**-126)` is 1);
    - `square`, `integer_pow` of `y >= 1`: `|x|**y <= 2**(y a)`, monotone in `|x|` (an even power least at
      its critical point 0);
    - `exp`, `exp2` of `|x| <= 2**a <= 64`: at most `e**(2**a)`, `2**(2**a log2 e)`, bounded by the power
      above its floor: one power of slack for XLA's rounding (float16's `exp2(4)` is 16.02);
    - a sum along axes of `n` elements: each term's range summed, `n 2**a <= 2**(a + ceil(log2 n))`
      (separable; each partial sum rounds under the power, a float of under `2**p` terms exactly, more
      rounding back to it);
    - a contraction of `n` terms: `n 2**(a + b)`, a sum of bilinear terms, separable alike, where its mode
      rounds each operand once to nearest (a power of two rounds to itself) and accumulates monotonely; a
      mode that splits its operands into parts (bf16 x3, x6, x9, TF32 x3, `Precision.HIGH`'s bf16 x3 on a
      TPU) sums their products' rounding too, given one power; a mode whose rounding no source states (FP8
      fast accumulation) proves none (`contraction_slack`).
    A quotient, a root, a logarithm and a power are bounded where an operand's floor holds them
    (`_apart_bound`). Any other equation proves none."""
    real = not any(isinstance(atom.aval, ShapedArray) and jnp.issubdtype(atom.aval.dtype, jnp.complexfloating)
                   for atom in equation.invars)
    if name in BITWISE:
        # An integer's its dtype's range, a boolean's 1 (`_bounded`).
        return None
    if name in COMPARISONS or name in ("is_finite", "sign"):
        return UNIT
    if name in BOUNDED and real:
        # One power past the real range for a native implementation's rounding.
        return UNIT + 1
    if name in APART_BOUNDED or (name == "integer_pow" and equation.params["y"] < 1):
        return _apart_bound(equation, name, operands, apart, dtype) if real else None
    if name == "clamp":
        # Its operand where it lies between its bounds, else a bound: no larger than either bound, whatever
        # its operand is.
        lower, _, upper = operands
        return None if lower is None or upper is None else max(lower, upper)
    if name == "select_n":
        # The selector chooses an arm but contributes no value to its bound.
        cases = operands[1:]
        known = [bound for bound in cases if bound is not None]
        return max(known) if len(known) == len(cases) else None
    if any(bound is None for bound in operands):
        return None
    given: list[int] = [bound for bound in operands if bound is not None]
    if name in ("add", "sub"):
        return max(given) + 1
    if name == "mul":
        return given[0] + given[1]
    if name in ("max", "min"):
        # Either operand, and no more than the other where one is on the side it loses to: a minimum with a
        # value at least 0 is the other operand or less than it, a maximum with one at most 0 likewise.
        losing = 1 if name == "min" else -1
        within = [given[1 - at] for at in range(len(given)) if len(given) == 2 and apart[at].sign == losing]
        return min([max(given), *within])
    if name in ("reduce_max", "reduce_min") and _reduced(equation) < 1:
        # A maximum or a minimum of no element is its identity, an infinity.
        return None
    if name in KEEPING_MAGNITUDE:
        return given[0]
    if name in INTEGRAL:
        return max(given[0], UNIT)
    if name == "square":
        return 2 * given[0]
    if name == "integer_pow" and equation.params["y"] >= 1:
        return equation.params["y"] * given[0]
    if name in ("exp", "exp2") and given[0] <= 6:
        # An exponential of a value under 64: under 2**(64 log2(e)), a power above the exact one's floor, as
        # XLA's rounds (float16's exp2(4) is 16.02).
        return math.floor(2 ** given[0] * (math.log2(math.e) if name == "exp" else 1.0)) + 1
    if name == "log1p" and _side_matches(apart[0], given[0], 1):
        return given[0] if given[0] == NOTHING else given[0] + 1
    if name == "reduce_sum":
        shape = programs.shape_of(equation.invars[0])
        return given[0] + _log2(math.prod(shape[axis] for axis in equation.params["axes"]))
    if name == "dot_general":
        left, right = (atom.aval.dtype for atom in equation.invars if isinstance(atom.aval, ShapedArray))
        slack = contraction_slack(equation.params.get("precision"), left, right)
        if slack is None:
            return None
        (contracted, _), _ = equation.params["dimension_numbers"]
        shape = programs.shape_of(equation.invars[0])
        return given[0] + given[1] + _log2(math.prod(shape[axis] for axis in contracted)) + slack
    return None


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
        dtypes.setdefault(named, dtype if _extended_dtype(dtype) is not None else np.dtype(dtype))
    magnitudes.setdefault(named, magnitude)


WIDENED = (jnp.bfloat16, jnp.float16)
"""The floats narrower than float32 a widened sum adds in float32 (`rules.narrowed`), each one's conversion
back stocked (`stocked`)."""


@functools.cache
def stocked() -> Mapping[str, tuple[jcore.Primitive, Mapping]]:
    """The primitives a stable rule writes where the program held none (`rules.stock`), each at the
    parameters JAX binds it with by default, read from JAX's own trace of them, by its symbol; a conversion
    by its target's name (`convert_float32`: a widened sum's, and each of `WIDENED`'s, its result's)."""
    # An abstract scalar: the pass reads a jit's trace after it is made, where a process compiling for a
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


def spoken_as(equation: jcore.JaxprEqn) -> str | None:
    """The symbol `equation` is spoken as in the language (`_term` makes a term of it), None for one outside
    it: a protected span is one marked call (`dew.nn.derivative_kinds.Protected`), no equation of it."""
    operation = _in_language(equation)
    return operation.symbol if operation is not None else None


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


def literal_key(atom: jcore.Literal) -> Hashable:
    """A literal's identity in a region: its dtype, shape and bits, so two literals are one term where they
    are the same constant, and never where they round apart. Its weak type is no part of it: an equation's
    types are settled where it is traced, so a weak and a strong literal of one dtype compute alike. A
    constant held as a broadcast (`normal_form.compact`: the recognition's folded masks and fills) is read
    by its values once, with the axes it is broadcast along, never its every entry's bytes."""
    dtype, array = held_bits(atom.val)
    held = compact(array)
    return dtype, array.shape, held.shape, np.ascontiguousarray(held).tobytes()


def compact(value: np.ndarray) -> np.ndarray:
    """`value` with each axis along which every entry holds the same bits one element long: the values it
    holds, each once, in its rank, which with its shape is the value (a broadcast of it). One form whatever
    holds the value, a broadcast's view or every entry written (`dew.algebra.normal_form`'s folded masks and
    fills): what a literal is keyed by (`literal_key`) and folded arithmetic computes over. The axes a view
    repeats are read off its strides; every other is compared, bit for bit, over what is left."""
    value = np.asarray(value)

    def first(held: np.ndarray, axis: int) -> np.ndarray:
        return held[(slice(None),) * axis + (slice(0, 1),)]

    for axis, (stride, size) in enumerate(zip(value.strides, value.shape, strict=True)):
        if stride == 0 and size > 1:
            value = first(value, axis)
    for axis, size in enumerate(value.shape):
        if size > 1:
            bits = np.ascontiguousarray(value).view(f"V{value.dtype.itemsize}")
            if bool(np.all(bits == first(bits, axis))):
                value = first(value, axis)
    return value


def held_bits(value) -> tuple[Hashable, np.ndarray]:
    """A constant's dtype and the array of the bits it holds: a typed PRNG key's are its key data
    (`jax.random.key_data`), its dtype the key type itself, which is its implementation (two implementations
    may print one tag); any other value's its own, its dtype by name."""
    if typed_key(value):
        return value.dtype, np.asarray(jax.random.key_data(value))
    array = np.asarray(value)
    return str(array.dtype), array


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
        axes = Vec[i64](*(i64(int(axis)) for axis in equation.params["axes"]))  # the reduced axes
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


def _literal(argument: object, kind: type[i64] | type[String] | type[f64]) -> int | str | float:
    """A literal argument's value: a term's argument as `get_callable_args` gives it, which egglog types by
    its constructor's parameter (`i64Like`, `StringLike`), each a literal of `kind` in a term."""
    if isinstance(argument, kind) and (value := get_literal_value(argument)) is not None:
        return value
    raise TypeError(f"{argument!r} is no {kind.__name__} literal")


def integer(argument: i64Like) -> int:
    """An `i64` literal's value (`_literal`): a term's indices."""
    return int(_literal(argument, i64))


def text(argument: StringLike) -> str:
    """A `String` literal's value (`_literal`): a term's operation names."""
    return str(_literal(argument, String))


def real(argument: f64Like) -> float:
    """An `f64` literal's value (`_literal`): a term's float constants."""
    return float(_literal(argument, f64))


_VECTOR = made_by(Vec[i64](i64(0)))
"""A `Vec`'s constructor, as its declaration names it, typed or not (`integers`)."""


def integers(argument: Vec[i64]) -> tuple[int, ...]:
    """A `Vec[i64]` literal's values, read off its declaration (`expr_parts`): egglog's `.value` builds an
    expression of each element first, dear across a cold derivation (an extraction asks each e-class's
    shape, `cost.shape_of`)."""
    declared = expr_parts(argument).expr
    if isinstance(declared, CallDecl) and declared.callable == _VECTOR:
        values: list[int] = []
        for part in declared.args:
            value = part.expr.value if isinstance(part.expr, LitDecl) else None
            if not isinstance(value, int) or isinstance(value, bool):
                break
            values.append(value)
        else:
            return tuple(values)
    raise TypeError(f"{argument!r} is no Vec[i64] literal")


def _sort(declared: TypeOrVarRef) -> type[BaseExpr]:
    """The sort an argument is declared of (egglog's type reference): its class by its module and name, a
    parameterized one (`Vec[i64]`) given its parameters."""
    import importlib

    if not isinstance(declared, TypeRefWithVars):
        raise TypeError(f"{declared} is a type variable, no sort a term's argument takes")
    sort = getattr(importlib.import_module(declared.ident.module or "egglog"), declared.ident.name)
    parameters = tuple(map(_sort, declared.args))
    return sort[parameters[0] if len(parameters) == 1 else parameters] if parameters else sort


def sorts_of(owner: type[BaseExpr], constructor) -> tuple[type[BaseExpr], ...]:
    """The sorts of the arguments `constructor`, one of `owner`'s, takes, a method's the one it is called on
    first, as `owner` declares it (egglog's signature of it): what a pattern over any sort's constructors is
    made of (`pattern_of`: the language's, `Term`, and `dew.algebra.linear_scan`'s chunk language)."""
    signature = declarations(owner).get_callable_decl(constructor.__egg_ref__).signature
    if not isinstance(signature, FunctionSignature):
        raise TypeError(f"{constructor} is declared by {signature!r}, no signature of its arguments")
    return tuple(map(_sort, signature.arg_types))


LANGUAGE = tuple(getattr(Term, written.constructor) for written in WRITTEN.values())
"""The language's constructors that read terms (a leaf's and a literal's none: each kind's, `WRITTEN`): the
one inventory every reader of the language walks (`subterms`, `carry`'s state readers by `pattern_of`)."""

LANGUAGE_REFS = frozenset(map(ref, LANGUAGE))
"""`LANGUAGE` by reference, as `args_of` matches a term's constructor among a set."""


def pattern_of[Sort: BaseExpr](owner: type[Sort], constructor, name: str) -> tuple[Sort, tuple[Sort, ...]]:
    """`constructor`, one of `owner`'s, over fresh variables named from `name`, each of the sort its signature
    declares (`sorts_of`): the pattern, and the variables of `owner`'s own sort it reads, in order."""
    from egglog import var

    arguments, read = [], []
    for index, kind in enumerate(sorts_of(owner, constructor)):
        if kind is owner:
            own = var(f"{name}_{index}", owner)
            read.append(own)
            arguments.append(own)
        else:
            arguments.append(var(f"{name}_{index}", kind))
    return constructor(*arguments), tuple(read)


def propagated[Sort: BaseExpr](owner: type[Sort], constructors: Iterable, fact: Callable[[Sort], i64],
                                name: str) -> list:
    """The rules that carry a monotone fact of `owner`'s values (`fact`, 1 where it holds: a value reads the
    state) from each operand to the value: one rule an operand of `owner`'s sort of each of `constructors`
    (`pattern_of`), its variables named from `name`. A pass seeds the fact and schedules the rules itself
    (`dew.algebra.carry`'s state readers, `dew.algebra.linear_scan`'s)."""
    from egglog import eq, rule, set_, var

    made_by = var(f"{name}_made", owner)
    marked = []
    for index, constructor in enumerate(constructors):
        made, operands = pattern_of(owner, constructor, f"{name}{index}")
        marked += [rule(eq(made_by).to(made), eq(fact(operand)).to(i64(1)))
                   .then(set_(fact(made_by)).to(i64(1))) for operand in operands]
    return marked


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
