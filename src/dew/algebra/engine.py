"""The engine's e-graph bridge (docs/design/algebra.md §6.6): emits a region's terms and facts once via
iterative O(V+E) postorder `ProgramBuilder` and executes saturation, `rime-facts` pricing, and DAG
extraction natively in Rust (`_rime`, `rime-algebra`) with thread-local e-graph pooling and zero Python
per-node callbacks."""

from __future__ import annotations

import collections
import dataclasses
import itertools
import math
import time
from collections.abc import Hashable, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax._src import ad_util

from dew._rime.algebra import ProgramBuilder, shape_sexpr
from dew.algebra import rules, terms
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
        take."""
        return self.growth * max(1, equations), self.depth * max(1, depth)


SATURATION = Saturation(growth=64, depth=4)
"""The engine's limits (§6.6)."""


@dataclasses.dataclass(frozen=True)
class AlgebraReport:
    """What one region's rewrite did: the equations it read, the sets admitted and the matches each fired,
    its limits, its iterations and nodes, whether a limit stopped it, the region's price before and after in
    seconds, the seconds this program's rewrite of it took, the roots whose cheaper form the program took
    (`spliced`), and whether an earlier window of its structure derived its forms (`reused`)."""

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


@dataclasses.dataclass(frozen=True)
class Saturated:
    """What a saturation did: the matches each rule set fired, its limits (nodes, iterations), the iterations
    it ran, and whether a limit stopped it."""

    fired: Mapping[str, int]
    limits: tuple[int, int]
    iterations: int
    limited: bool


def split_rulesets(
    admitted: Sequence[rules.Rules],
) -> tuple[list[str], list[tuple[str, str, str]]]:
    """Splits built-in Rust ruleset names from runtime-declared `Rules.declared(...)` rulesets."""
    builtin: list[str] = []
    extra: list[tuple[str, str, str]] = []
    for item in admitted:
        if item.egglog_source is not None:
            extra.append((item.name, item.ruleset, item.egglog_source))
        else:
            builtin.append(item.name)
    return builtin, extra


def report_from_rust(
    raw: Mapping[str, object],
    began: float,
    *,
    before: float | None = None,
    after: float | None = None,
    admitted_all: Sequence[str] | None = None,
) -> AlgebraReport:
    """Converts a Rust `SaturationReport` dict into `AlgebraReport`."""
    fired_raw = {str(k): int(v) for k, v in raw["fired"].items()}
    if admitted_all is not None:
        fired = {**dict.fromkeys(admitted_all, 0), **fired_raw}
        admitted = tuple(fired)
    else:
        fired = fired_raw
        admitted = tuple(str(name) for name in raw["admitted"])
    return AlgebraReport(
        equations=int(raw["equations"]),
        admitted=admitted,
        fired=fired,
        limits=(int(raw["node_limit"]), int(raw["iter_limit"])),
        iterations=int(raw["iterations"]),
        nodes=int(raw["nodes"]),
        limited=bool(raw["limited"]),
        before=before,
        after=after,
        seconds=time.perf_counter() - began,
    )


def extract_bundle_forms(node: object) -> list[terms.Term]:
    """Unpacks a decoded `TermBundle` node into its ordered list of root `Term`s."""
    if not isinstance(node, terms.Term) or (args := terms.args_of(node, terms.Term.bundle)) is None:
        raise ValueError(f"extraction chose no bundle of the program's roots: {node}")
    elems = args[0]
    if not isinstance(elems, tuple):
        raise ValueError(f"malformed TermBundle children: {elems!r}")
    return list(elems)


def dtype_parameter(region: terms.Region, index: int, primitive, params) -> tuple[str, tuple[object, ...], object] | None:
    """What an equation's parameters say about its result dtype, or None if its constructor decides.

    Returns `("rel", ("same_dtype", index), None)` or `("set", ("param_dtype", index), dtype_name)`.
    """
    if primitive in (jax.lax.convert_element_type_p, jax.lax.bitcast_convert_type_p):
        dtype = params["new_dtype"]
    elif primitive is jax.lax.dot_general_p and (product := region.products.get(index)) is not None:
        dtype = product.made
    elif primitive is jax.lax.is_finite_p:
        dtype = jnp.bool_
    elif (op := terms.OPERATIONS.get(primitive)) is not None and op.kind in ("unary", "binary"):
        dtype = params.get("out_dtype")
        if dtype is None:
            return ("rel", ("same_dtype", index), None)
    else:
        return None
    return ("set", ("param_dtype", index), np.dtype(dtype).name)


def emit_region(builder: ProgramBuilder, region: terms.Region, *, include_summed: bool = False) -> None:
    """Emits `region`'s terms and facts into `builder` using iterative O(V+E) postorder `(let ...)` sharing."""
    arithmetic = (jax.lax.add_p, ad_util.add_jaxvals_p, jax.lax.mul_p, jax.lax.sub_p, jax.lax.div_p)
    for index, (primitive, params) in enumerate(region.params):
        if primitive in arithmetic and params.get("out_dtype") is None:
            builder.emit_relation("plain", index)
        if (fact := dtype_parameter(region, index, primitive, params)) is not None:
            kind, args, rhs = fact
            if kind == "rel":
                builder.emit_relation(str(args[0]), *args[1:])
            else:
                builder.emit_set(str(args[0]), args[1:], rhs)
        if primitive is jax.lax.broadcast_in_dim_p and (axis := terms.inserted_axis(params)) is not None:
            builder.emit_relation("along", index, axis)
    for name, index in region.stock.items():
        builder.emit_set("stock", (name,), index)
    _emit_products(builder, region)
    sizes = {size for _, extent in region.shapes for size in extent}
    for size in sorted(sizes):
        builder.emit_set("log2_of", (size,), max(size - 1, 0).bit_length())
    for narrow, original in region.exact_roundtrips:
        builder.emit_relation("exact_roundtrip", narrow, original)
    widened = {np.dtype(narrow): f"convert_{np.dtype(narrow).name}" for narrow in terms.WIDENED}
    seen_terms: set[Hashable] = set()
    for term, extent in region.shapes:
        named = terms.key(term)
        if named in seen_terms:
            continue
        seen_terms.add(named)
        builder.bind(term)
        builder.emit_set("shape", (term,), shape_sexpr(tuple(extent)))
        magnitude = region.magnitudes.get(named)
        dtype = region.dtypes.get(named)
        cast = terms.args_of(term, terms.Term.convert) if dtype == jnp.float32 else None
        if cast is not None and region.dtypes.get(terms.key(cast[0])) in (jnp.int8, jnp.uint8):
            builder.emit_relation("int8_values", term)
            magnitude = 8 if magnitude is None else min(8, magnitude)
        if magnitude is not None:
            builder.emit_set("log2_bound", (term,), magnitude)
        held = region.floors.get(named)
        if held is not None and held.floor is not None:
            builder.emit_set("log2_floor", (term,), held.floor)
            if held.positive:
                builder.emit_relation("positive", term)
            if held.dyadic_scale:
                builder.emit_relation("dyadic_scale", term)
        if dtype is not None:
            if terms._extended_dtype(dtype) is None and dtype != jax.dtypes.float0:
                builder.emit_set("dtype", (term,), np.dtype(dtype).name)
            if (back := widened.get(dtype)) is not None:
                builder.emit_set("narrowed", (term,), region.stock[back])
        if (summed := reduced(region, term)) is not None:
            power, counting = summed
            builder.emit_set("sum_length", (term,), power)
            if counting:
                builder.emit_relation("counting_sum", term)
    floating = [dtype for dtype in region.dtypes.values() if jnp.issubdtype(dtype, jnp.floating)]
    if floating:
        builder.emit_set("reach", (), min(map(reach_of, floating)))
        narrowest = max(floating, key=lambda dtype: jnp.finfo(dtype).minexp)
        builder.emit_set("least", (), int(jnp.finfo(narrowest).minexp))
    if include_summed:
        _emit_summed(builder, region)


def emit_bundle(
    builder: ProgramBuilder,
    region: terms.Region,
    roots: Sequence[terms.Term] | None = None,
    *,
    root_name: str = "main",
    include_summed: bool = True,
) -> tuple[terms.Term, list[terms.Term]]:
    """Emits `region` plus a `TermBundle` anchored at `(rime_root <root_name>)`."""
    resolved = list(region.roots()) if roots is None else list(roots)
    emit_region(builder, region, include_summed=include_summed)
    bundle = terms.Term.bundle(resolved)
    builder.emit_root("rime_root", root_name, bundle)
    return bundle, resolved


def reach_of(dtype) -> int:
    """A float's reach: the largest power of two under its largest value, exactly."""
    return math.frexp(float(jnp.finfo(dtype).max))[1] - 1


def reduced(region: terms.Region, term: terms.Term) -> tuple[int, bool] | None:
    """What a reduction states of its length: its power (`sum_length`) and whether a sum of it counts
    exactly (`counting_sum`, `counts_exactly`); None for any other term."""
    if (args := terms.args_of(term, terms.Term.reduce)) is None:
        return None
    primitive, params = region.params[terms.integer(args[3])]
    length = math.prod(region.shape(args[0])[axis] for axis in params["axes"])
    return max(length - 1, 0).bit_length(), (
        primitive is jax.lax.reduce_sum_p
        and counts_exactly(region, args[0], region.dtypes.get(terms.key(term)), length))


def contracted(region: terms.Region, term: terms.Term) -> tuple[int, bool] | None:
    """What a product states of its contracted length: its power (`contracted_length`) and whether it is at
    most 256 (`exact_int8_product`); None for any other term."""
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
    """Whether a product of `params` over two operands of `dtype` is its float32 sums rounded once."""
    if (dtype is None or jnp.dtype(dtype) not in {jnp.dtype(each) for each in terms.WIDENED}
            or params.get("reduction_order") is not None):
        return False
    precision = params.get("precision")
    return (programs.dot_arithmetic(precision, dtype, dtype) is None
            or programs.canonical_precision(precision) == programs.own_preset(dtype))


def _emit_summed(builder: ProgramBuilder, region: terms.Region) -> None:
    """Emits `summed_*` facts for 16-bit products that sum exactly in float32."""
    planned = {terms.key(term): args for term, _ in region.shapes
               if (args := terms.args_of(term, terms.Term.dot)) is not None}
    for args in planned.values():
        index = terms.integer(args[2])
        dtypes = set(region.products[index].operands)
        if not _sums_exactly(region.params[index][1], dtypes.pop() if len(dtypes) == 1 else None):
            continue
        shapes = tuple(region.shape(operand) for operand in args[:2])
        plan = sums_plan(region.params[index][1]["dimension_numbers"], *shapes)
        key = (index, shape_sexpr(shapes[0]), shape_sexpr(shapes[1]))
        builder.emit_set("summed_extent", key, shape_sexpr(plan.extent))
        builder.emit_set("summed_axes", key, shape_sexpr(plan.axes))
        builder.emit_set(
            "summed_sum",
            key,
            region.interned(jax.lax.reduce_sum_p, {"axes": plan.axes, "out_sharding": None}),
        )
        for side, spread in enumerate(plan.spreads):
            builder.emit_set(
                "summed_spread",
                (*key, side),
                region.interned(
                    jax.lax.broadcast_in_dim_p,
                    {"shape": plan.extent, "broadcast_dimensions": spread, "sharding": None},
                ),
            )
        if plan.laid is None:
            builder.emit_relation("summed_direct", *key)
            continue
        for side, (permutation, shape) in enumerate(zip(plan.laid, shapes, strict=True)):
            builder.emit_set(
                "summed_laid",
                (*key, side),
                region.interned(jax.lax.transpose_p, {"permutation": permutation}),
            )
            builder.emit_set(
                "summed_laid_extent",
                (*key, side),
                shape_sexpr(tuple(shape[axis] for axis in permutation)),
            )


class SumsPlan(NamedTuple):
    """A product's sums (`sums_plan`): the extent of every axis either operand holds, its contracted axes'
    places in it, each operand's axes' places in it (its broadcast's dimensions), and each operand's transpose
    where one is laid out first, None where both broadcast as they lie."""

    extent: tuple[int, ...]
    axes: tuple[int, ...]
    spreads: tuple[tuple[int, ...], tuple[int, ...]]
    laid: tuple[tuple[int, ...], tuple[int, ...]] | None


def sums_plan(dimension_numbers, left: tuple[int, ...], right: tuple[int, ...]) -> SumsPlan:
    """How a product of `dimension_numbers` over operands of shapes `left` and `right` runs as its sums."""
    contracting, batches = jax.tree.map(int, dimension_numbers)
    shapes = (tuple(left), tuple(right))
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
        held = [[axis for kind in ("batch", side, "contracted")
                 for axis in sorted(each for each in operand if each[0] == kind)]
                for side, operand in enumerate(named)]
        order = [*made, *(axis for axis in held[0] if axis[0] == "contracted")]
        laid = (tuple(named[0].index(axis) for axis in held[0]),
                tuple(named[1].index(axis) for axis in held[1]))
        named = held
    spreads = (tuple(order.index(axis) for axis in named[0]), tuple(order.index(axis) for axis in named[1]))
    contracted_axes = tuple(place for place, axis in enumerate(order) if axis[0] == "contracted")
    return SumsPlan(tuple(sizes[axis] for axis in order), contracted_axes, spreads, laid)


def _sums_order(left: list, right: list, made: list) -> list | None:
    """An order of every axis a product's sums hold that keeps each operand's and the result's axis order."""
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


def _emit_products(builder: ProgramBuilder, region: terms.Region) -> None:
    """Emits product, matrix, lifted-broadcast, and positive/unit literal facts for `region`."""
    for term, extent in region.shapes:
        if len(extent) == 2:
            builder.emit_relation("matrix", term)
        if (args := terms.args_of(term, terms.Term.dot)) is None:
            continue
        index = terms.integer(args[2])
        _, params = region.params[index]
        left, right = (region.dtypes.get(terms.key(operand)) for operand in args[:2])
        slack = terms.product_slack(region, index)
        if slack is None:
            continue
        builder.emit_set("mode_power", (index,), slack)
        power, small = contracted(region, term) or (0, False)
        builder.emit_set("contracted_length", (term,), power + slack)
        wanted = params.get("preferred_element_type")
        operands = {left, right}
        if len(operands) == 1 and (wanted is None or operands == {jnp.dtype(wanted)}):
            builder.emit_relation("plain", index)
            if len(extent) == 2 and len(region.shape(args[0])) == len(region.shape(args[1])) == 2:
                (left_axes, right_axes), batches = jax.tree.map(int, params["dimension_numbers"])
                if left_axes == (1,) and right_axes in ((0,), (1,)) and batches == ((), ()):
                    builder.emit_set("matrix_product", (index,), 1 - right_axes[0])
                    if (right_axes == (1,) and small and operands == {np.dtype(jnp.float32)}
                            and terms.key(term) in region.unplaced_full_fp32):
                        builder.emit_relation("exact_int8_product", term)
    matrices = {tuple(extent) for _, extent in region.shapes if len(extent) == 2}
    for extent in sorted(matrices):
        lifted_shape = shape_sexpr(extent)
        for axis in (0, 1):
            region.params.append((jax.lax.broadcast_in_dim_p, {
                "shape": extent, "broadcast_dimensions": (axis,), "sharding": None}))
            builder.emit_set("lifted", (lifted_shape, axis), len(region.params) - 1)
    for index, value in enumerate(region.literals):
        if terms.typed_key(value):
            continue
        literal = terms.Term.literal(index)
        if (np.ndim(value) == 0 and jnp.issubdtype(np.asarray(value).dtype, jnp.inexact) and value > 0
                and np.isfinite(value)):
            builder.emit_relation("positive_scale", literal)
            if value >= jnp.finfo(np.asarray(value).dtype).tiny:
                builder.emit_relation("normal_scale", literal)
        if np.ndim(value) == 0 and jnp.issubdtype(np.asarray(value).dtype, jnp.inexact) and value == 1:
            builder.emit_relation("unit", literal)
