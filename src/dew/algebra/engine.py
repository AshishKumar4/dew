"""The engine's e-graph (docs/design/algebra.md §6.6): one saturation's graph made fresh for it
(`fresh_graph`), a region's terms and the facts its rules read stated in it (`graphed`, `stated`), its rule
sets run to their fixpoint or the region's limits (`saturate`, `run_within`, `Saturation`), and its roots'
cheapest forms extracted (`extracted`), with the report of what it did (`AlgebraReport`). The program pass
(`dew.algebra.program`), the derivations (`dew.algebra.derive`, `carry`, `linear_scan`) and the error search
(`dew.algebra.error`) each saturate through it; it reads no pass, no kernel and no report."""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import itertools
import math
import threading
import time
from collections.abc import Callable, Hashable, Iterator, Mapping
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from egglog import DagCostModel, EGraph, Schedule, Vec, seq
from jax._src import ad_util

from dew.algebra import _bind, extract, rules, terms
from dew.algebra.extract import Linear
from dew.nn import programs


@dataclasses.dataclass(frozen=True)
class Saturation:
    """The limits a region's saturation stops at, from its size (`limits`): nodes at `growth` per equation,
    iterations at `depth` per level of its longest chain of the language's equations, each at least one."""

    growth: int
    depth: int

    def __post_init__(self):
        if self.growth < 1 or self.depth < 1:
            raise ValueError(f"a saturation's limits are each at least one, not growth {self.growth} and "
                             f"depth {self.depth}: none would stop a region before its first iteration")

    def limits(self, region: terms.Region) -> tuple[int, int]:
        """The nodes and iterations `region` may take."""
        return self.sized(region.equations, region.depth)

    def sized(self, equations: int, depth: int) -> tuple[int, int]:
        """The nodes and iterations an input of `equations` equations whose longest chain is `depth` may
        take: a region's (`limits`), and a derivation's whose input is no region, sized by the rows its
        e-graph holds as registered (a scan's token programs' terms, its chunk's root term and leaves)."""
        return self.growth * max(1, equations), self.depth * max(1, depth)

SATURATION = Saturation(growth=64, depth=4)
"""The engine's limits (§6.6): above every compile-time fixpoint measured, none of the 756 windows of a UNet's
fsdp2 x tensor2 matrix cell and benchmark_step's cpu-smoke steps reached either limit, the largest using under
a quarter of each, and none gained at four times both (row 4010)."""


@dataclasses.dataclass(frozen=True)
class AlgebraReport:
    """What one region's rewrite did: the equations it read, the sets admitted and the matches each fired,
    its limits, its iterations and nodes, whether a limit stopped it, the region's price before and after in
    seconds (`cost.model`; None for a region no rule may fire in, `rules.reorderable`, whose terms are never
    built and so never priced; a derivation's before, a template's or a scan's, `reported`, whose forms no
    comparison with the declaration chooses, so its price as declared is never extracted), the
    seconds this program's rewrite of it took, the roots whose cheaper form the program took (`spliced`,
    `program._splices`: a picked form that does not land, a value another window's form made or a form of
    another type, is none), and whether an earlier window of its structure derived its forms (`reused`,
    `program._derived`: its seconds a lookup's)."""

    equations: int
    admitted: tuple[str, ...]
    fired: Mapping[str, int]
    limits: tuple[int, int]
    iterations: int
    nodes: int
    limited: bool
    before: float | None
    after: float | None
    seconds: float
    spliced: int = 0
    reused: bool = False


BLOCKS_HELD = 64
"""The blocks a prepared e-graph serves (`fresh_graph`) before another is prepared in its place: egglog's pop
keeps every run's report on the graph it returns to (its overall run report, which each push copies), so a
graph serving blocks without end would hold every saturation's report and copy them all at each push."""


IDLE_HELD = 8
"""The prepared e-graphs a thread keeps between blocks (`fresh_graph`), its least recently returned dropped
past them: rule sets registered at run time, or another numerics' admitted sets, key graphs no block may ask
for again."""


@dataclasses.dataclass
class _Lease:
    """A prepared e-graph (`fresh_graph`), the rule sets declared on it, held so no other object takes one's
    id while it keys the graph, and the blocks it has served."""

    graph: EGraph
    sets: tuple[Schedule, ...]
    served: int = 0


class _Idle(threading.local):
    """A thread's prepared e-graphs between blocks (`fresh_graph`), by the rule sets declared on each, the
    most recently returned last."""

    def __init__(self):
        self.leases: collections.OrderedDict[tuple[int, ...], _Lease] = collections.OrderedDict()


_IDLE = _Idle()


@contextlib.contextmanager
def fresh_graph(*sets: Schedule) -> Iterator[EGraph]:
    """An e-graph holding no term and no fact for one saturation (a derivation's, a window's, a carry's, a
    price's, a recognition's, a scan's token or chunk), its rule sets `sets` (a set or sets combined), the
    ones the block runs, declared: an e-graph of this
    thread's prepared with them, taken for the block (a block within it that asks for the same sets prepares
    its own), pushed and popped after it, so nothing a block adds reaches another. An e-graph made afresh
    for each saturation declared every rule of every set again, the most of a cold derivation's egglog
    seconds (PF03). A prepared graph serves `BLOCKS_HELD` blocks and waits between them among the thread's
    `IDLE_HELD` latest; a block that raises drops it (a level of the block's may stand on it). A set the
    block runs that `sets` does not name is declared within it and dropped with it. A block that pushes
    pops what it pushed, and nothing holds the graph past the block."""
    idle = _IDLE.leases
    key = tuple(id(ruleset) for ruleset in sets)
    lease = idle.pop(key, None)
    if lease is None:
        graph = EGraph()
        if sets:
            # Their rules declared, none run (a schedule's rule sets are declared as it is read).
            graph.run(seq(*sets) * 0)
        lease = _Lease(graph, sets)
    lease.graph.push()
    # A block that raises never returns it: the block's own state may stand on it still.
    yield lease.graph
    lease.graph.pop()
    lease.served += 1
    if lease.served < BLOCKS_HELD:
        idle[key] = lease
        while len(idle) > IDLE_HELD:
            idle.popitem(last=False)


def graphed(region: terms.Region, graph: EGraph) -> tuple[terms.Term, list[terms.Term]]:
    """`region`'s terms in `graph` (a saturation's own, `fresh_graph`) with the facts its rules read (each
    term's shape, which arithmetic computes in its operands' dtype, which broadcasts lay along one axis, which
    literals are powers of two or one, the primitives a stable rule writes): its roots bundled and the roots,
    the facts saturated."""
    roots: list[terms.Term] = region.roots()
    bound = stated(graph, region)
    # Each product's sums (`rules._summed`), which XLA runs as one fusion: stated for a program XLA compiles,
    # never for a template's tile walk (`derive`), whose products are its launch's own.
    _bind.register(graph, *_summed(region))
    bound_roots = [bound[named] if (named := terms.key(root)) in bound else root for root in roots]
    bundle = terms.Term.bundle(Vec[terms.Term](*bound_roots) if bound_roots else Vec[terms.Term].empty())
    graph.register(bundle)
    graph.run(rules.FACTS.saturate())
    return bundle, roots


def dtype_parameter(region: terms.Region, index: int, primitive, params):
    """What an equation's parameters say about its result dtype, or None if its constructor decides."""
    if primitive in (jax.lax.convert_element_type_p, jax.lax.bitcast_convert_type_p):
        dtype = params["new_dtype"]
    elif primitive is jax.lax.dot_general_p and (product := region.products.get(index)) is not None:
        dtype = product.made
    elif primitive is jax.lax.is_finite_p:
        dtype = jnp.bool_
    elif (op := terms.OPERATIONS.get(primitive)) is not None and op.kind in ("unary", "binary"):
        dtype = params.get("out_dtype")
        if dtype is None:
            return _bind.fact(rules.same_dtype, index)
    else:
        return None
    return _bind.sets(rules.param_dtype, index, to=np.dtype(dtype).name)


def stated(graph: EGraph, region: terms.Region, *registered) -> dict[Hashable, terms.Term]:
    """The facts `region`'s parameters and literals state, registered in `graph` (`graphed`'s) after any
    caller `registered` actions (so explicit caller declarations and first-wins facts take precedence before
    region terms are bound, and region facts batch into one call, cheaper than one at a time): each term's
    shape, which arithmetic computes in its operands' dtype, which broadcasts lay along one axis, which
    literals are powers of two or one, the primitives a stable rule writes, each term's
    number bound (`rules.log2_bound`) and floor away from zero (`rules.log2_floor`, `rules.positive`), the
    conversion back of each value of a narrow float (`rules.narrowed`), the program's reach (`rules.reach`),
    which a reordering's new intermediates are held under (§6.3), and its narrowest float's least normal power
    (`rules.least`), each extent's power of two (`rules.log2_of`) and each reduction's length's
    (`rules.sum_length`). Returns a map from each bound term's key to its depth-0 let handle."""
    _bind.register(graph, *registered)
    binder = _bind.Binder(graph)
    bound = binder.bind
    holds, sets, shape_vec = _bind.holds, _bind.sets, _bind.shape_vec
    facts: list = []
    arithmetic = (jax.lax.add_p, ad_util.add_jaxvals_p, jax.lax.mul_p, jax.lax.sub_p, jax.lax.div_p)
    for index, (primitive, params) in enumerate(region.params):
        if primitive in arithmetic and params.get("out_dtype") is None:
            facts.append(_bind.fact(rules.plain, index))
        if (fact := dtype_parameter(region, index, primitive, params)) is not None:
            facts.append(fact)
        if primitive is jax.lax.broadcast_in_dim_p and (axis := terms.inserted_axis(params)) is not None:
            facts.append(_bind.fact(rules.along, index, axis))
    facts += [sets(rules.stock, name, to=index) for name, index in region.stock.items()]
    facts += _products(region, bound)
    sizes = {size for _, extent in region.shapes for size in extent}
    facts += [sets(rules.log2_of, size, to=max(size - 1, 0).bit_length()) for size in sorted(sizes)]
    facts += [holds(rules.exact_roundtrip, bound(narrow), bound(original))
              for narrow, original in region.exact_roundtrips]
    widened = {np.dtype(narrow): f"convert_{np.dtype(narrow).name}" for narrow in terms.WIDENED}
    seen_terms: set[Hashable] = set()
    for term, extent in region.shapes:
        named = terms.key(term)
        if named in seen_terms:
            continue
        seen_terms.add(named)
        handle = bound(term)
        facts.append(sets(rules.shape, handle, to=shape_vec(tuple(extent))))
        magnitude = region.magnitudes.get(named)
        dtype = region.dtypes.get(named)
        cast = terms.args_of(term, terms.Term.convert) if dtype == jnp.float32 else None
        if cast is not None and region.dtypes.get(terms.key(cast[0])) in (jnp.int8, jnp.uint8):
            facts.append(holds(rules.int8_values, handle))
            magnitude = 8 if magnitude is None else min(8, magnitude)
        if magnitude is not None:
            facts += rules.made(handle, magnitude)
        held = region.floors.get(named)
        if held is not None and held.floor is not None:
            facts.append(sets(rules.log2_floor, handle, to=held.floor))
            if held.positive:
                facts.append(holds(rules.positive, handle))
            if held.dyadic_scale:
                facts.append(holds(rules.dyadic_scale, handle))
        if dtype is not None:
            if terms._extended_dtype(dtype) is None and dtype != jax.dtypes.float0:
                facts.append(sets(rules.dtype, handle, to=np.dtype(dtype).name))
            if (back := widened.get(dtype)) is not None:
                facts.append(sets(rules.narrowed, handle, to=region.stock[back]))
        if (summed := reduced(region, term)) is not None:
            power, counting = summed
            facts.append(sets(rules.sum_length, handle, to=power))
            if counting:
                facts.append(holds(rules.counting_sum, handle))
    # holds where the program's values are: a new intermediate under the narrowest float's largest power of
    # two is finite wherever the program is. A bound over an unbounded operand would bound nothing: the
    # program's value may sit far below it while a new intermediate overflows (0.5 x + 0.5 y at 3e38
    # against 0.5 (x + y)), so an unbounded value has none (`terms.Magnitude`).
    floating = [dtype for dtype in region.dtypes.values() if jnp.issubdtype(dtype, jnp.floating)]
    if floating:
        # The narrowest float's reach (`reach_of`); the least normal power of the narrowest float, its
        # smallest normal's.
        facts.append(sets(rules.reach, to=min(map(reach_of, floating))))
        narrowest = max(floating, key=lambda dtype: jnp.finfo(dtype).minexp)
        facts.append(sets(rules.least, to=int(jnp.finfo(narrowest).minexp)))
    binder.register(*facts)
    return binder.handles


def reach_of(dtype) -> int:
    """A float's reach (`rules.reach`'s, of the narrowest float a program holds): the largest power of two
    under its largest value, exactly (float64's log2 rounds to 1024)."""
    return math.frexp(float(jnp.finfo(dtype).max))[1] - 1


def reduced(region: terms.Region, term: terms.Term) -> tuple[int, bool] | None:
    """What a reduction states of its length (`stated`): its power (`rules.sum_length`) and whether a sum of
    it counts exactly (`rules.counting_sum`, `counts_exactly`); None for any other term. The one place each
    is computed, which a class of sizes reads too (`dew.algebra.derive._shape_of`)."""
    if (args := terms.args_of(term, terms.Term.reduce)) is None:
        return None
    primitive, params = region.params[terms.integer(args[3])]
    length = math.prod(region.shape(args[0])[axis] for axis in params["axes"])
    return max(length - 1, 0).bit_length(), (
        primitive is jax.lax.reduce_sum_p
        and counts_exactly(region, args[0], region.dtypes.get(terms.key(term)), length))


def contracted(region: terms.Region, term: terms.Term) -> tuple[int, bool] | None:
    """What a product states of its contracted length (`_products`): its power (`rules.contracted_length`'s,
    its mode's slack beside it) and whether it is at most 256, an exact int8 product's (`|byte| < 256`: its
    integer partial sums below `2**24`); None for any other term. The one place each is computed, which a
    class of sizes reads too (`dew.algebra.derive._shape_of`)."""
    if (args := terms.args_of(term, terms.Term.dot)) is None:
        return None
    _, params = region.params[terms.integer(args[2])]
    (contracting, _), _ = params["dimension_numbers"]
    length = math.prod(region.shape(args[0])[axis] for axis in contracting)
    return max(length - 1, 0).bit_length(), 0 < length <= 256


def counts_exactly(region: terms.Region, operand: terms.Term, dtype, length: int) -> bool:
    """Two counts of predicate elements fit the unit-spaced integer range of the accumulator."""
    if dtype is None or not jnp.issubdtype(dtype, jnp.floating):
        return False
    cast = terms.args_of(operand, terms.Term.convert)
    if cast is None or region.dtypes.get(terms.key(cast[0])) != jnp.bool_:
        return False
    limits = jnp.finfo(dtype)
    return (region.dtypes.get(terms.key(operand)) == dtype
            and 2 * length <= 2 ** min(limits.nmant + 1, limits.maxexp - 1))


def _sums_exactly(params: Mapping, dtype) -> bool:
    """Whether a product of `params` over two operands of `dtype` is its float32 sums rounded once, which
    `rules._summed` writes: a float whose every product float32 holds exactly (twice its significand's digits
    within float32's), multiplied at no fewer digits than its own in one primitive product and summed in
    float32, precisely, by its mode (`params`' precision, `programs.dot_arithmetic`): an algorithm's by its
    own facts (`F16_F16_F16` sums in float16, so its product stays); one naming none the backend's choice,
    float32 sums of a 16-bit float (XLA's, as its DotStrengthReduction writes them), an 8-bit float's
    accumulation unstated (`terms.contraction_slack`: FP8 fast accumulation); and summed in no order it
    states (`reduction_order`, which the unordered sum does not keep)."""
    if dtype is None or not jnp.issubdtype(dtype, jnp.floating) or params.get("reduction_order") is not None:
        return False
    digits = jnp.finfo(dtype).nmant + 1
    if 2 * digits > jnp.finfo(jnp.float32).nmant + 1:
        return False
    arithmetic = programs.dot_arithmetic(params.get("precision"), dtype, dtype)
    if arithmetic is None:
        return jnp.finfo(dtype).bits == 16
    return (min(arithmetic.significands) >= digits and arithmetic.accumulation_bits == 32
            and arithmetic.operations == 1 and not arithmetic.imprecise)


def _summed(region: terms.Region) -> list:
    """The facts each of `region`'s products' sums read (`rules._summed`): where it is its float32 sums
    rounded once (`_sums_exactly`), its plan (`sums_plan`) at its operands' shapes, each operand's transpose
    and broadcast and the sum interned in the region's table; none for any other product."""
    sets, shape_vec = _bind.sets, _bind.shape_vec
    facts = []
    planned = {terms.key(term): args for term, _ in region.shapes
               if (args := terms.args_of(term, terms.Term.dot)) is not None}
    for args in planned.values():
        index = terms.integer(args[2])
        dtypes = set(region.products[index].operands)
        if not _sums_exactly(region.params[index][1], dtypes.pop() if len(dtypes) == 1 else None):
            continue
        shapes = tuple(region.shape(operand) for operand in args[:2])
        plan = sums_plan(region.params[index][1]["dimension_numbers"], *shapes)
        key = (index, *map(shape_vec, shapes))
        facts += [sets(rules.summed_extent, *key, to=shape_vec(plan.extent)),
                  sets(rules.summed_axes, *key, to=shape_vec(plan.axes)),
                  sets(rules.summed_sum, *key, to=region.interned(
                      jax.lax.reduce_sum_p, {"axes": plan.axes, "out_sharding": None}))]
        for side, spread in enumerate(plan.spreads):
            facts.append(sets(rules.summed_spread, *key, side, to=region.interned(
                jax.lax.broadcast_in_dim_p, {"shape": plan.extent, "broadcast_dimensions": spread,
                                             "sharding": None})))
        if plan.laid is None:
            facts.append(_bind.holds(rules.summed_direct, *key))
            continue
        for side, (permutation, shape) in enumerate(zip(plan.laid, shapes, strict=True)):
            facts += [sets(rules.summed_laid, *key, side,
                           to=region.interned(jax.lax.transpose_p, {"permutation": permutation})),
                      sets(rules.summed_laid_extent, *key, side,
                           to=shape_vec(tuple(shape[axis] for axis in permutation)))]
    return facts


class SumsPlan(NamedTuple):
    """A product's sums (`sums_plan`): the extent of every axis either operand holds, its contracted axes'
    places in it, each operand's axes' places in it (its broadcast's dimensions), and each operand's transpose
    where one is laid out first, None where both broadcast as they lie."""

    extent: tuple[int, ...]
    axes: tuple[int, ...]
    spreads: tuple[tuple[int, ...], tuple[int, ...]]
    laid: tuple[tuple[int, ...], tuple[int, ...]] | None


def sums_plan(dimension_numbers, left: tuple[int, ...], right: tuple[int, ...]) -> SumsPlan:
    """How a product of `dimension_numbers` over operands of shapes `left` and `right` runs as its sums
    (`rules._summed`, stated by `_summed`): every axis either holds in an order both operands' axes and its
    result's keep (`_sums_order`), each operand broadcast as it lies, where one exists; else each operand laid
    out as batch, free and contracted axes, an order each keeps, the result's axes then the contracted."""
    contracting, batches = jax.tree.map(int, dimension_numbers)
    shapes = (tuple(left), tuple(right))
    # Each operand's axes by what they are to the product: a batch axis and a contracted one by their place
    # among the product's own, which both operands share, a free one by its operand and its place in it.
    named = [[("batch", batch.index(axis)) if axis in batch else
              ("contracted", contracted.index(axis)) if axis in contracted else (side, axis)
              for axis in range(len(shape))]
             for side, shape, contracted, batch in zip((0, 1), shapes, contracting, batches, strict=True)]
    sizes = {axis: size for operand, shape in zip(named, shapes, strict=True)
             for axis, size in zip(operand, shape, strict=True)}
    made = ([("batch", place) for place in range(len(batches[0]))]
            + [axis for operand in named for axis in operand if axis[0] in (0, 1)])
    order, laid = _sums_order(named[0], named[1], made), None
    if order is None:
        # Each operand laid out as batch, free and contracted axes, an order each of them and the result keep.
        held = [[axis for kind in ("batch", side, "contracted")
                 for axis in sorted(each for each in operand if each[0] == kind)]
                for side, operand in enumerate(named)]
        order = [*made, *(axis for axis in held[0] if axis[0] == "contracted")]
        laid = (tuple(named[0].index(axis) for axis in held[0]),
                tuple(named[1].index(axis) for axis in held[1]))
        named = held
    spreads = (tuple(order.index(axis) for axis in named[0]), tuple(order.index(axis) for axis in named[1]))
    contracted = tuple(place for place, axis in enumerate(order) if axis[0] == "contracted")
    return SumsPlan(tuple(sizes[axis] for axis in order), contracted, spreads, laid)


def _sums_order(left: list, right: list, made: list) -> list | None:
    """An order of every axis a product's sums hold (`_summed`) that keeps the order of each operand's axes
    and of its result's, where one exists: each sequence's succession a precedence, taken in topological
    order, ties to the axis met first; None where they cycle (an operand holding its contracted axis before
    a batch one the other holds after it)."""
    axes = list(dict.fromkeys([*made, *left, *right]))
    later: dict[tuple, set[tuple]] = {axis: set() for axis in axes}
    for sequence in (left, right, made):
        for first, then in itertools.pairwise(sequence):
            later[first].add(then)
    waiting = collections.Counter(then for successors in later.values() for then in successors)
    ready = [axis for axis in axes if not waiting[axis]]
    order = []
    while ready:
        taken = min(ready, key=axes.index)
        ready.remove(taken)
        order.append(taken)
        for then in later[taken]:
            waiting[then] -= 1
            if not waiting[then]:
                ready.append(then)
    return order if len(order) == len(axes) else None


def _products(region: terms.Region, bound: Callable[[terms.Term], terms.Term]) -> list:
    """The facts a region's products state, each of a mode whose rounding is stated
    (`terms.contraction_slack`): which compute in their operands' dtype (`rules.plain`: no
    accumulation wider than their operands they round back from), which of those are matrix products
    (`rules.matrix_product`), which values are matrices (`rules.matrix`), and the broadcasts of a vector to
    each matrix's extent along either axis (`rules.lifted`), their parameters added to the region's table."""
    holds, sets, shape_vec = _bind.holds, _bind.sets, _bind.shape_vec
    facts: list = []
    for term, extent in region.shapes:
        if len(extent) == 2:
            facts.append(holds(rules.matrix, bound(term)))
        if (args := terms.args_of(term, terms.Term.dot)) is None:
            continue
        handle = bound(term)
        index = terms.integer(args[2])
        _, params = region.params[index]
        left, right = (region.dtypes.get(terms.key(operand)) for operand in args[:2])
        # Its mode's powers (`terms.product_slack`): a product whose rounding nothing states has no
        # bound, so nothing here says what a rule would need to factor it or to make another in its mode.
        slack = terms.product_slack(region, index)
        if slack is None:
            continue
        facts.append(sets(rules.mode_power, index, to=slack))
        # Its contracted length's power, the elements each output sums, and its mode's beside it
        # (`rules.contracted_length`): what a product a rule makes in its place, in its mode, adds to its
        # operands' bounds (a split-precision product's one power more, as its own traced bound takes).
        power, small = contracted(region, term) or (0, False)
        facts.append(sets(rules.contracted_length, handle, to=power + slack))
        wanted = params.get("preferred_element_type")
        operands = {left, right}
        # Plain only of one dtype: a product of two makes neither's (`terms.Product.made`), no plain one a
        # rule may move.
        if len(operands) == 1 and (wanted is None or operands == {jnp.dtype(wanted)}):
            facts.append(_bind.fact(rules.plain, index))
            if len(extent) == 2 and len(region.shape(args[0])) == len(region.shape(args[1])) == 2:
                (left_axes, right_axes), batches = jax.tree.map(int, params["dimension_numbers"])
                if left_axes == (1,) and right_axes in ((0,), (1,)) and batches == ((), ()):
                    facts.append(sets(rules.matrix_product, index, to=1 - right_axes[0]))
                    # Each |byte| < 256: K <= 256 keeps arbitrary integer partial sums below 2**24.
                    if (right_axes == (1,) and small and operands == {np.dtype(jnp.float32)}
                            and terms.key(term) in region.unplaced_full_fp32):
                        facts.append(holds(rules.exact_int8_product, handle))
    matrices = {tuple(extent) for _, extent in region.shapes if len(extent) == 2}
    for extent in sorted(matrices):
        lifted_shape = shape_vec(extent)
        for axis in (0, 1):
            region.params.append((jax.lax.broadcast_in_dim_p, {
                "shape": extent, "broadcast_dimensions": (axis,), "sharding": None}))
            facts.append(sets(rules.lifted, lifted_shape, axis, to=len(region.params) - 1))
    for index, value in enumerate(region.literals):
        # A typed key's literal (a key a selection or a layout moves) states no number.
        if terms.typed_key(value):
            continue
        literal = bound(terms.Term.literal(_bind.int_lit(index)))
        # A finite positive real alone: an infinite scale keeps no order (a zero times it is NaN, where the
        # maximum taken first is finite), so an extremum takes it out of none (spec alignment, 8992); and a
        # normal one alone for an extremum (`rules.normal_scale`): a subnormal one a flushing multiply reads
        # as zero (`[1, -inf]` times it `[0, NaN]`), which a scaled exponential's walk still takes.
        if (np.ndim(value) == 0 and jnp.issubdtype(np.asarray(value).dtype, jnp.inexact) and value > 0
                and np.isfinite(value)):
            facts.append(holds(rules.positive_scale, literal))
            if value >= jnp.finfo(np.asarray(value).dtype).tiny:
                facts.append(holds(rules.normal_scale, literal))
        if np.ndim(value) == 0 and jnp.issubdtype(np.asarray(value).dtype, jnp.inexact) and value == 1:
            facts.append(holds(rules.unit, literal))
    return facts


@dataclasses.dataclass(frozen=True)
class Saturated:
    """What a saturation did: the matches each rule set fired, its limits (nodes, iterations), the iterations
    it ran, and whether a limit stopped it."""

    fired: Mapping[str, int]
    limits: tuple[int, int]
    iterations: int
    limited: bool


def saturate(graph: EGraph, region: terms.Region, admitted: tuple[rules.Rules, ...],
             saturation: Saturation, facts: Schedule | None = None, *,
             facts_settled: bool = False) -> Saturated:
    """Run the rule sets to their fixpoint or limits. Reuse the regular fact closure from `graphed` or
    from a preceding run that changed nothing. A derivation's composite schedules keep their original
    call order: a later schedule can feed facts back into an earlier one."""
    regular = facts is None
    if facts is None:
        facts = rules.FACTS.saturate()
    fired = dict.fromkeys((admitted_rules.name for admitted_rules in admitted), 0)
    nodes, steps = saturation.limits(region)
    iterations, limited = 0, False
    while admitted:
        if iterations == steps or node_count(graph) > nodes:
            limited = True
            break
        updated = False
        for admitted_rules in admitted:
            if not regular or not facts_settled:
                graph.run(facts)
            ran = graph.run(admitted_rules.ruleset)
            fired[admitted_rules.name] += sum(ran.num_matches_per_rule.values())
            updated = updated or ran.updated
            facts_settled = not ran.updated
        iterations += 1
        if not updated:
            break
    if not regular or not facts_settled:
        graph.run(facts)
    return Saturated(fired, (nodes, steps), iterations, limited)


def run_within(graph: EGraph, ruleset, limits: tuple[int, int], name: str) -> Saturated:
    """`graph` run under one `ruleset`, reported as `name`, to its fixpoint or `limits` (nodes, iterations;
    `Saturation.sized`), an iteration at a time with the count read between them, as `saturate` reads it:
    its matches, the iterations it ran and whether a limit stopped it."""
    nodes, steps = limits
    iterations, matches = 0, 0
    while iterations < steps and node_count(graph) <= nodes:
        ran = graph.run(ruleset)
        iterations += 1
        matches += sum(ran.num_matches_per_rule.values())
        if not ran.updated:
            return Saturated({name: matches}, limits, iterations, limited=False)
    return Saturated({name: matches}, limits, iterations, limited=True)


def reported(graph: EGraph, sized: int, saturated: Saturated, began: float,
             after: float | None = None, *, nodes: int | None = None) -> AlgebraReport:
    """A derivation's own saturation (a template's forms', `derive._derived_on`; `run_within`: a scan's token
    programs', its chunk's) as the report a region's rewrite makes, recorded as one
    (`records.record_rewrite`): its size as registered, its limits, its iterations and rows (`nodes`, where
    facts added after it are not its own; `graph`'s now else), whether a limit stopped it, and its form's
    price."""
    return AlgebraReport(sized, tuple(saturated.fired), saturated.fired, saturated.limits,
                         saturated.iterations, node_count(graph) if nodes is None else nodes,
                         saturated.limited, None, after, time.perf_counter() - began)


def extracted[Price: Linear](graph: EGraph, bundle: terms.Term, model: DagCostModel[Price], *,
                             exact: bool = False, checked: bool = False) -> tuple[list[terms.Term], Price]:
    """The roots' forms `model` prices cheapest together, each shared value once, and their price (the
    model's cost: `cost.Seconds` for the program's), extracted as `extract.cheapest` extracts them."""
    chosen, price = extract.cheapest(graph, bundle, model, exact=exact, checked=checked)
    forms = terms.args_of(chosen, terms.Term.bundle)
    if forms is None:
        raise ValueError(f"extraction chose no bundle of the program's roots: {chosen}")
    return list(forms[0].value), price


def node_count(graph: EGraph) -> int:
    """The rows of every table of `graph`, its nodes and its facts' (egglog states no node count of its
    own)."""
    return sum(size for _, size in graph.all_function_sizes())
