"""Pricing an XLA program on a GPU target, and the e-graph bridge's emission of a region's terms and facts
(docs/design/algebra.md §6.6): each region's terms and facts emitted once via iterative O(V+E) postorder
`TypedJobBuilder`, priced under XLA's fused schedule natively in Rust (`rime-facts`, `rime-algebra`'s
pricing) with no rewrite run (`price_fused_unsaturated`, `priced`), the one path every XLA program a launch
is weighed against is priced by (a GEMM's epilogue consumers, a tuner's non-native work). The algebra's
saturation and extraction emit their regions through it (`dew.algebra.engine`)."""

from __future__ import annotations

import math
from collections.abc import Callable, Hashable, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.extend.core as jcore
import jax.numpy as jnp
import numpy as np
import rime as _rime
from jax._src import ad_util
from jax.core import ShapedArray

from dew import _keys
from dew._rime import algebra as _rime_algebra, algebra_proofs as _rime_proofs, cost, facts, terms
from dew._rime.algebra import TypedJobBuilder
from dew.nn import programs
from dew.nn.kernels import targets


def dtype_parameter(
    region: terms.Region, index: int, primitive, params
) -> tuple[str, tuple[str, int], str | None] | None:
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
    return ("set", ("param_dtype", index), _rime_proofs._dtype_name(dtype))


def emit_region(
    builder: TypedJobBuilder,
    region: terms.Region,
    *,
    include_summed: bool = False,
) -> None:
    """Emits `region`'s terms and facts into `builder` via iterative postorder sharing."""
    arithmetic = (jax.lax.add_p, ad_util.add_jaxvals_p, jax.lax.mul_p, jax.lax.sub_p, jax.lax.div_p)
    for index, (primitive, params) in enumerate(region.params):
        if primitive in arithmetic and params.get("out_dtype") is None:
            builder.emit_relation("plain", index)
        if (fact := dtype_parameter(region, index, primitive, params)) is not None:
            kind, args, rhs = fact
            if kind == "rel":
                builder.emit_relation(str(args[0]), *args[1:])
            elif rhs is not None:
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
        builder.emit_set("shape", (term,), tuple(extent))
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
            if _keys.extended_dtype(dtype) is None and dtype != jax.dtypes.float0:
                builder.emit_set("dtype", (term,), np.dtype(dtype).name)
            if (back := widened.get(dtype)) is not None:
                builder.emit_set("narrowed", (term,), region.stock[back])
        if (summed := reduced(region, term)) is not None:
            power, counting = summed
            builder.emit_set("sum_length", (term,), power)
            if counting:
                builder.emit_relation("counting_sum", term)
    # Each float's reach and least exponent (`_limits`): the region's narrowest of each.
    limits = [_limits(dtype) for dtype in set(region.dtypes.values())
              if not _rime_proofs.is_opaque_dtype(dtype) and jnp.issubdtype(dtype, jnp.floating)]
    if limits:
        builder.emit_set("reach", (), min(reach for reach, _ in limits))
        builder.emit_set("least", (), max(least for _, least in limits))
    if include_summed:
        _emit_summed(builder, region)


def _limits(dtype) -> tuple[int, int]:
    """A float's reach (the largest power of two under its largest value) and least exponent, as Rime
    states them (`algebra_dtype_limits`), which states them of every float."""
    held = _rime.algebra_dtype_limits(_rime_proofs._dtype_name(dtype))
    assert held is not None, dtype
    return held


def emit_bundle(
    builder: TypedJobBuilder,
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
    builder.emit_root(root_name, bundle)
    return bundle, resolved


def priced(closed: jcore.Jaxpr, target: targets.GpuTarget) -> cost.Seconds:
    """`closed` as XLA's fusion runs it on `target`, priced by Rime (`facts_price_fused_equations`) at XLA's
    schedule (`facts.Fused`): the equations its outputs read (`programs.pruned`: none it leaves dead) as a
    region writes them (`fused_equations`), each shared value priced once: its leaves' bytes read, its
    reductions and products each a kernel, its elementwise and special-function work per element, and one
    kernel at least, its outputs' fusion, which an elementwise program's launch is (a producer formed whole
    before a GEMM). The price of an XLA program a launch is weighed against (a GEMM's epilogue consumers,
    `fused_gemm.priced`); its `Seconds`, whose work no rate of `target` prices its schedule tells
    (`Schedule.unpriced`)."""
    equations, leaf_bytes = fused_equations(programs.pruned(closed))
    found = _rime.facts_price_fused_equations(equations, leaf_bytes, target, min_kernels=1.0)
    # Its work, the seconds past the schedule's price of it, and the two in all, the value the price holds.
    return cost.Seconds(found["work"], facts.Fused(target), found["extra"], found["seconds"])


def _typed(atom: jcore.Var | jcore.Literal) -> tuple[list[int], str, int | None]:
    """`atom`'s shape, its dtype's name and its bytes an element (`algebra_proofs.dtype_name_and_bytes`): a
    token's none."""
    if not isinstance(atom.aval, ShapedArray):
        return [], "token", 0
    name, itemsize = _rime_proofs.dtype_name_and_bytes(atom.aval.dtype)
    return [int(extent) for extent in atom.aval.shape], name, itemsize


def fused_equations(closed: jcore.Jaxpr) -> tuple[list[dict], list[float]]:
    """`closed`'s equations as Rime prices them at XLA's fused schedule (`facts_price_fused_equations`), each
    as a region writes it (`terms.written_equations`: in the language or outside it, a broadcast of a
    broadcast one of its source), those its outputs read, in program order; and the bytes of each input and
    constant they read. One variable is one identity, one literal (`_keys.literal_key`) another, and an
    equation of the language's parameters a third (`param_key`: as its region interns them,
    `terms.interned_parameters`), so equal equations of the language are priced once, as the region's terms
    are shared. An input read only where a gather or a dynamic slice takes from it (a paged pool, its page
    table) is read as much as they take (`_leaf_reads`), not whole."""
    jaxpr = closed.jaxpr
    written = terms.written_equations(jaxpr)
    reached = programs.read_by([equation for equation, _ in written], jaxpr.outvars)
    named: dict[jcore.Var, int] = {}
    literals: dict[Hashable, int] = {}
    parameters: dict[Hashable, int] = {}

    def identity(atom: jcore.Var | jcore.Literal) -> int:
        if isinstance(atom, jcore.Literal):
            return literals.setdefault(_keys.literal_key(atom), -1 - len(literals))
        return named.setdefault(atom, len(named))

    equations = []
    for equation, operation in written:
        if not any(var in reached for var in equation.outvars):
            continue
        if programs.metadata_tag(equation) is not None:
            # A tag hands its operand on as it is: its result the operand's identity, no work of its own.
            named[equation.outvars[0]] = identity(equation.invars[0])
            continue
        given, made = list(map(_typed, equation.invars)), list(map(_typed, equation.outvars))
        stated = _rime_proofs.equation_terms(equation.primitive, equation.params)
        spec = {"prim_name": equation.primitive.name, "in_ids": list(map(identity, equation.invars)),
                "out_ids": list(map(identity, equation.outvars)),
                "in_shapes": [shape for shape, _, _ in given], "in_dtypes": [dtype for _, dtype, _ in given],
                "out_shapes": [shape for shape, _, _ in made], "out_dtypes": [dtype for _, dtype, _ in made],
                "is_language": operation is not None,
                "convert_new_dtype": stated.new_dtype or stated.out_dtype,
                "reduce_precision_bits": stated.precision_bits, "int_pow_exponent": stated.power}
        if operation is None:
            spec.update(is_entrywise=programs.entrywise(equation.primitive),
                        live_outs=[var in reached for var in equation.outvars],
                        out_itemsizes=[itemsize for _, _, itemsize in made])
        elif operation.kind == "reduction":
            spec["reduce_axes"] = list(stated.axes)
        elif operation.kind == "product":
            lhs, rhs = map(programs.dtype_of, equation.invars)
            spec["product"] = _rime_algebra.product_payload(stated, lhs, rhs,
                                                            programs.dtype_of(equation.outvars[0]))
        if operation is not None:
            given = terms.interned_parameters(equation, operation)
            interned = _keys.parameters_key(equation.primitive, given)
            spec["param_key"] = str(parameters.setdefault(interned, len(parameters)))
        equations.append(spec)
    readers = [equation for equation, _ in written if any(var in reached for var in equation.outvars)]
    leaves = [var for var in (*jaxpr.constvars, *jaxpr.invars) if var in reached]
    return equations, _leaf_reads(leaves, readers)


_TAKING = frozenset((jax.lax.gather_p, jax.lax.dynamic_slice_p))
"""The rearrangements reading of their first operand only what they take: their outputs' elements."""


def _leaf_reads(leaves: Sequence[jcore.Var], readers: Sequence[jcore.JaxprEqn]) -> list[float]:
    """The bytes a fused region reads of each of its inputs `leaves`, in their order, over one pass of its
    equations `readers`: as much as the gathers and dynamic slices that alone read one take from it
    (`_TAKING`, their outputs' elements of its type), no more than it holds; all of it where any other
    equation reads it, or a taking one reads it past its first operand."""
    taken: dict[jcore.Var, float | None] = dict.fromkeys(leaves, 0.0)
    for equation in readers:
        for at, atom in enumerate(equation.invars):
            if not isinstance(atom, jcore.Var) or (held := taken.get(atom)) is None:
                continue
            if equation.primitive in _TAKING and at == 0:
                taken[atom] = held + math.prod(_typed(equation.outvars[0])[0]) * (_typed(atom)[2] or 0)
            else:
                taken[atom] = None

    def whole(var: jcore.Var) -> float:
        shape, _, itemsize = _typed(var)
        return float(math.prod(shape) * (itemsize or 0))

    return [whole(var) if read is None else min(whole(var), read) for var, read in taken.items()]


def price_fused_unsaturated(
    region: terms.Region,
    target: targets.GpuTarget,
    roots: Sequence[terms.Term] | None = None,
    *,
    expected_roots: Sequence[tuple[Sequence[int] | None, str | None]] | None = None,
) -> cost.Seconds:
    """Prices `region` (or `roots`) on `target` under the fused schedule without running rewrite rules."""
    builder = TypedJobBuilder()
    _, resolved = emit_bundle(builder, region, roots=roots)
    literals, inferred = cost.region_contract(region, roots=None if expected_roots is not None else resolved)
    traced = _rime.native_algebra_price_traced_region(
        *builder.build(), target, "fused", *cost.region_payload(region, target), root_name="main",
        literals=literals, expected_roots=expected_roots if expected_roots is not None else inferred,
    )
    return cost.Seconds(traced["work"], facts.Fused(target), traced["cost"][0]["added"])


def reduced(region: terms.Region, term: terms.Term) -> tuple[int, bool] | None:
    """What a reduction states of its length (Rime's `algebra_reduction_fact`): its power (`sum_length`) and
    whether a sum of it counts exactly (`counting_sum`: a sum of a predicate's elements its dtype holds every
    count of); None for any other term."""
    if (args := terms.args_of(term, terms.Term.reduce)) is None:
        return None
    operand = args[0]
    primitive, params = region.params[terms.integer(args[3])]
    cast = terms.args_of(operand, terms.Term.convert)
    made, read = (None if (dtype := region.dtypes.get(terms.key(each))) is None
                  else _rime_proofs._dtype_name(dtype) for each in (term, operand))
    return _rime.algebra_reduction_fact(
        primitive.name, made, read, cast is not None and region.dtypes.get(terms.key(cast[0])) == jnp.bool_,
        math.prod(region.shape(operand)[axis] for axis in params["axes"]))


def contracted(region: terms.Region, term: terms.Term) -> tuple[int, bool] | None:
    """What a product states of its contracted length (Rime's `algebra_contraction_fact`): its power
    (`contracted_length`) and whether it is at most 256 (`exact_int8_product`); None for any other term."""
    if (args := terms.args_of(term, terms.Term.dot)) is None:
        return None
    _, params = region.params[terms.integer(args[2])]
    (contracting, _), _ = params["dimension_numbers"]
    return _rime.algebra_contraction_fact(math.prod(region.shape(args[0])[axis] for axis in contracting))


def _sums_exactly(params: Mapping, dtype) -> bool:
    """Whether a product of `params` over two operands of `dtype` is its float32 sums rounded once."""
    if (dtype is None or jnp.dtype(dtype) not in {jnp.dtype(each) for each in terms.WIDENED}
            or params.get("reduction_order") is not None):
        return False
    precision = params.get("precision")
    return (programs.dot_arithmetic(precision, dtype, dtype) is None
            or programs.canonical_precision(precision) == programs.own_preset(dtype))


def _emit_summed(builder: TypedJobBuilder, region: terms.Region) -> None:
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
        key = (index, tuple(shapes[0]), tuple(shapes[1]))
        builder.emit_set("summed_extent", key, tuple(plan.extent))
        builder.emit_set("summed_axes", key, tuple(plan.axes))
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
                tuple(shape[axis] for axis in permutation),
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
    """How a product of `dimension_numbers` over operands of shapes `left` and `right` runs as its sums,
    planned natively in Rust (`rime_algebra::pricing::plan_contraction_sums`)."""
    (lhs_c, rhs_c), (lhs_b, rhs_b) = jax.tree.map(int, dimension_numbers)
    planned = _rime.algebra_plan_contraction_sums(
        list(lhs_c), list(rhs_c), list(lhs_b), list(rhs_b), list(left), list(right)
    )
    spread0, spread1 = planned["spreads"]
    laid_raw = planned["laid"]
    laid = None if laid_raw is None else (tuple(laid_raw[0]), tuple(laid_raw[1]))
    return SumsPlan(
        tuple(planned["extent"]),
        tuple(planned["axes"]),
        (tuple(spread0), tuple(spread1)),
        laid,
    )


def _emit_products(builder: TypedJobBuilder, region: terms.Region) -> None:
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
        for axis in (0, 1):
            region.params.append((jax.lax.broadcast_in_dim_p, {
                "shape": extent, "broadcast_dimensions": (axis,), "sharding": None}))
            builder.emit_set("lifted", (extent, axis), len(region.params) - 1)
    for index, value in enumerate(region.literals):
        if _keys.typed_key(value):
            continue
        literal = terms.Term.literal(index)
        if (np.ndim(value) == 0 and jnp.issubdtype(np.asarray(value).dtype, jnp.inexact) and value > 0
                and np.isfinite(value)):
            builder.emit_relation("positive_scale", literal)
            if value >= jnp.finfo(np.asarray(value).dtype).tiny:
                builder.emit_relation("normal_scale", literal)
        if np.ndim(value) == 0 and jnp.issubdtype(np.asarray(value).dtype, jnp.inexact) and value == 1:
            builder.emit_relation("unit", literal)


def flattened_live(jaxpr: jcore.Jaxpr, opening: Callable) -> jcore.Jaxpr | None:
    """`jaxpr` with its calls opened by `opening` (`programs.flattened`) and its dead equations pruned; None
    where a platform choice stands in it, which has no single price."""
    flat, _, _ = programs.flattened(jaxpr, opening)
    live = programs.live(flat.eqns, flat.outvars)
    if any(eq.params.get("branches_platforms") is not None for eq in live):
        return None
    return flat.replace(eqns=live)


_VIEW_PRIMITIVES = frozenset((
    jax.lax.squeeze_p, jax.lax.bitcast_convert_type_p, jax.lax.stop_gradient_p,
    jax.lax.optimization_barrier_p,
))
"""Non-native primitives that launch no XLA GPU kernel of their own."""

_UNPRICEABLE_REARRANGES = frozenset((jax.lax.sort_p, jax.lax.dynamic_update_slice_p))
"""Data-dependent rearrangements excluded from memory-bound XLA replay pricing: a sort's comparisons, which
no byte count states, and an update in place, whose output its operand is (a gather and a dynamic slice
read what they take, `_leaf_reads`)."""

_REDUCE_JAXPR_PRIMITIVES = frozenset((jax.lax.reduce_window_p, jax.lax.reduce_p))
"""Reduction/window primitives carrying an elementwise combine sub-jaxpr (`_entrywise_combine`)."""


def _entrywise_combine(equation: jcore.JaxprEqn, opening: Callable) -> bool:
    """Whether every sub-jaxpr of a reduction/window primitive flattens to entrywise/view operations."""
    for body in jcore.jaxprs_in_params(equation.params):
        if (flat := flattened_live(body, opening)) is None:
            return False
        for inner in flat.eqns:
            if any(jcore.jaxprs_in_params(inner.params)):
                return False
            if not (programs.positionwise(inner.primitive) or inner.primitive in _VIEW_PRIMITIVES
                    or inner.primitive.name in programs.MOVES):
                return False
    return True


def _priceable_xla(equation: jcore.JaxprEqn, opening: Callable) -> bool:
    """Whether a flattened non-native XLA equation can be priced by `priced`."""
    prim = equation.primitive
    if any(jcore.jaxprs_in_params(equation.params)):
        return prim in _REDUCE_JAXPR_PRIMITIVES and _entrywise_combine(equation, opening)
    if (prim in terms.OPERATIONS or programs.positionwise(prim) or programs.reduction(prim)
            or programs.cumulative(prim) or programs.generated(prim)):
        return True
    return programs.rearranges(prim) and prim not in _UNPRICEABLE_REARRANGES


def _aval_elements(atom: jcore.Var | jcore.Literal) -> int:
    aval = atom.aval
    return math.prod(aval.shape) if isinstance(aval, ShapedArray) else 0


def _zero_cost_xla(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` is a zero-cost view, metadata op, identity op, or host-folded scalar constant."""
    prim = equation.primitive
    if (prim in _VIEW_PRIMITIVES or prim.name in programs.MOVES or programs.ordered_reshape(equation)
            or programs.metadata_tag(equation) is not None):
        return True
    if (all(_aval_elements(out) <= 1 for out in equation.outvars)
            and all(isinstance(atom, jcore.Literal) or _aval_elements(atom) <= 1
                    for atom in equation.invars)):
        return True
    if prim is jax.lax.pad_p:
        return all(lo == 0 and hi == 0 and interior == 0
                   for lo, hi, interior in equation.params["padding_config"])
    in_aval = equation.invars[0].aval if equation.invars else None
    out_aval = equation.outvars[0].aval if equation.outvars else None
    if not isinstance(in_aval, ShapedArray) or not isinstance(out_aval, ShapedArray):
        return False
    if prim is jax.lax.slice_p:
        strides = equation.params.get("strides")
        return (all(start == 0 for start in equation.params["start_indices"])
                and tuple(equation.params["limit_indices"]) == in_aval.shape
                and (strides is None or all(step == 1 for step in strides)))
    if prim is jax.lax.transpose_p:
        perm = tuple(equation.params["permutation"])
        return perm == tuple(range(len(perm)))
    if prim is jax.lax.convert_element_type_p:
        return in_aval.dtype == out_aval.dtype
    if prim is jax.lax.broadcast_in_dim_p:
        return not isinstance(equation.invars[0], jcore.Literal) and in_aval.shape == out_aval.shape
    return False


def segments_priced(flat: jcore.Jaxpr, target: targets.GpuTarget, opening: Callable,
                    native: Callable[[jcore.JaxprEqn], bool]) -> tuple[float, list[facts.Work] | None] | None:
    """The XLA work around a flattened live `flat`'s launches (`native`, those `opening` kept opaque), each
    contiguous segment between them priced as Rime prices XLA's fused schedule (`priced`, analytically:
    `facts.Fused` uncalibrated) with the bytes it writes for the launches after it: its seconds and each
    segment's work, (0, None) where only zero-cost views sit around the launches; None where an unpriceable
    XLA op appears or `target` leaves any work unpriced. A tuner's candidate's (`tuning_run._xla_side`) and a
    ranking pass's (`dew.nn.kernels.launches.mixed_seconds`)."""
    segments: list[tuple[list[jcore.JaxprEqn], set[jcore.Var]]] = []
    cur: list[jcore.JaxprEqn] = []
    later: set[jcore.Var] = {v for v in flat.outvars if isinstance(v, jcore.Var)}
    for eq in reversed(flat.eqns):
        if native(eq):
            if cur:
                cur.reverse()
                segments.append((cur, set(later)))
                later.update(v for step in cur for v in step.invars if isinstance(v, jcore.Var))
                cur = []
            later.update(v for v in eq.invars if isinstance(v, jcore.Var))
        else:
            cur.append(eq)
    if cur:
        cur.reverse()
        segments.append((cur, set(later)))
    if not any(not _zero_cost_xla(eq) for seg, _ in segments for eq in seg):
        return 0.0, None
    if not target.memory_rate or target.memory_rate <= 0:
        return None
    xla = facts.Fused(target, calibrated=False)
    total, works = 0.0, []
    for seg, escaping in segments:
        if all(_zero_cost_xla(eq) for eq in seg):
            continue
        if not all(_zero_cost_xla(eq) or _priceable_xla(eq, opening) for eq in seg):
            return None
        produced = {v for eq in seg for v in eq.outvars
                    if isinstance(v, jcore.Var) and not isinstance(v, jcore.DropVar)}
        seg_invars = list(dict.fromkeys(
            atom for eq in seg for atom in eq.invars
            if isinstance(atom, jcore.Var) and atom not in produced))
        seg_outvars = list(dict.fromkeys(
            v for eq in seg for v in eq.outvars
            if isinstance(v, jcore.Var) and not isinstance(v, jcore.DropVar) and v in escaping))
        if not seg_outvars:
            continue
        sub = jcore.Jaxpr([], seg_invars, seg_outvars, seg, debug_info=flat.debug_info)
        found = priced(sub, target)
        written = sum(facts.stored_bytes(v.aval.shape, v.aval.dtype) for v in seg_outvars
                      if isinstance(v.aval, ShapedArray))
        work = found.work + facts.Work(device_bytes=written)
        if any(found.schedule.unpriced(work)):
            return None
        seconds = xla(work) + found.extra
        if not math.isfinite(seconds) or seconds < 0:
            return None
        total += seconds
        works.append(work)
    return total, works
