"""Product regions the algebra pass weighs and writes on each device's own rows: where a mesh axis the
context does not hold manual splits a region's rows alone, no launch reads its operands whole
(`gemm.launched_whole`: the template's `placement` refused), so a step-level product under fully sharded
data parallelism (a hyper-connection's mixes and their input gradient) stayed XLA's, each consumer a fusion
of its own beside it. Such a region runs as each device's own call over its own rows (`sharding.on_shards`),
its matrix and its rowless sides whole on every device, as a model's projection runs per shard
(`projections.rows_split`, `mapped_shards`): weighed at a device's rows with the mesh's axes manual
(`weighed`), as the launch then sees them, and replayed there (`fusion.LaidRows.local`)."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Callable, Iterator, Sequence
from typing import TYPE_CHECKING, NamedTuple

import jax
import jax.numpy as jnp
from jax.core import ShapedArray
from jax.extend import core as jcore

from dew.algebra import forms
from dew.nn.programs import shape_of

if TYPE_CHECKING:
    from dew.algebra.fusion import Index, LaidRows, Region


class Shards(NamedTuple):
    """How a region runs on each device's rows (`of`): its rows' split (`spec`, an entry for each axis
    holding them, its outputs', each led by them), each input's placement in the map (`specs`: one led by
    the rows split as they are on each axis it holds them along, whole along one it holds one of, a
    per-example scale's `[B, 1, 1]`; its matrix, a column's or a scalar side whole), and its row plan there
    (`plan`, the region's own, `fusion.LaidRows`, at one device's rows), which its weighing, its replay and
    its call all read."""

    spec: jax.sharding.PartitionSpec
    specs: tuple[jax.sharding.PartitionSpec, ...]
    plan: LaidRows


def placement(layout: jcore.JaxprEqn, rows: tuple[int, ...]) -> bool | None:
    """How a region's map places the operand of `layout`, a reshape or broadcast onto its rows `rows` it
    captures (`fusion.CAPTURED`), read off the layout's own dimensions, whatever extents coincide: True
    where the operand is led by the rows, split as them (a reshape's leading dimensions the rows, its order
    kept, `fusion.ordered_reshape`, or its permutation moving only the dimensions past them, which a device
    replays on its own rows; a broadcast's first dimensions onto the rows in order, each its row's extent: a
    per-token `[B, S]` scale along (0, 1)); False where it holds none of them, read whole (a broadcast
    spanning no row axis by its own extent: a channel's vector; a reshape of unit rows); None for any other,
    which the map would read whole while its call shrinks the layout's result to a device's rows (a
    per-example `[B, C]` along (0, 3), `[B, S * k]` reshaped, a permutation moving a row), the region keeping
    that layout outside it, its result the input."""
    from dew.algebra.fusion import ordered_reshape

    shape, count = shape_of(layout.invars[0]), len(rows)
    if layout.primitive is jax.lax.reshape_p:
        order, made = layout.params.get("dimensions"), tuple(layout.params["new_sizes"])
        kept = ordered_reshape(layout) or (order is not None and tuple(order[:count]) == tuple(range(count))
                                           and made[:count] == tuple(rows))
        led = kept and tuple(shape[:count]) == tuple(rows)
        return True if led else False if all(extent == 1 for extent in rows) else None
    dims = tuple(layout.params["broadcast_dimensions"])
    if not any(dim < count and extent == rows[dim] != 1 for extent, dim in zip(shape, dims, strict=True)):
        return False
    return True if dims[:count] == tuple(range(count)) and tuple(shape[:count]) == tuple(rows) else None


def row_split(product: jcore.JaxprEqn) -> jax.sharding.PartitionSpec | None:
    """The split of `product`'s rows each device's call runs on (`of`), where the program lowers as rewritten
    (`fusion.LOWERED_AS_REWRITTEN`: no derivative of the map is taken, whose transpose would round a whole
    matrix's gradient on each device before pooling them, where the program as written pools them first)
    and the axes the context does not hold manual split its rows, along any of the axes holding them
    (`projections.rows_split`: as they lie on Explicit and Auto axes alike, a mesh of both too, on the mesh
    its values are typed on, `forms.meshed`); None elsewhere (a launch reads them whole already). Discovery
    reads it too (`fusion._placeable`): rows a map holds lie flat on each device whatever their placement."""
    from dew.algebra.fusion import LOWERED_AS_REWRITTEN
    from dew.nn.kernels.projections import rows_split
    from dew.nn.sharding import automatic_axes

    if not LOWERED_AS_REWRITTEN.get():
        return None
    with forms.meshed((*product.invars, *product.outvars)):
        if not automatic_axes():
            return None
        found = rows_split(forms.typed(product.invars[0], placed=True))
    return None if found is None else jax.sharding.PartitionSpec(*found)


def of(index: Index, region: Region) -> Shards | None:
    """How `region` of `index`'s body runs on each device's rows (`Shards`, `_of`), made once a region in a
    pass over the body (`fusion.Index.mapped`, within its one context), which its discovery, weighing, A/B
    and writing all read."""
    if region not in index.mapped:
        index.mapped[region] = _of(index.jaxpr, region)
    return index.mapped[region]


def _of(jaxpr: jcore.Jaxpr, region: Region) -> Shards | None:
    """How `region` runs on each device's rows (`of`), where its product's rows are split (`row_split`), each
    input by how the region reads it (its plan, `Region.laid`: along the rows, or a narrowed read's row
    values); None where they are not, where it has no plan (its rows contracted, a kernel gradient's, whose
    sums a split leaves partial, or grouped, group sizes counted over every device's rows, or read both
    ways), and where a value of it is held reduced."""
    from dew.nn.sharding import shard_shapes

    plan = region.laid
    if plan is None:
        return None
    product = jaxpr.eqns[region.product]
    if (spec := row_split(product)) is None:
        return None
    rows = plan.rows
    with forms.meshed((*region.inputs, *region.outputs)):
        (local,) = shard_shapes((jax.ShapeDtypeStruct(rows, forms.aval(product.invars[0]).dtype),), (spec,))
    held = [forms.aval(var).sharding.spec for var in (*region.inputs, *region.outputs)]
    if any(placed.reduced or placed.unreduced for placed in held):
        return None
    if not all(shape_of(var)[:len(rows)] == rows for var in region.outputs):
        return None
    # Each input by how the region reads it (`fusion.along_rows`): along the rows (a term a reshape laid
    # onto them among them, the reshape left outside the region, `fusion._row_forming`), split as they are
    # on each axis it holds them along (`[B, S, C]`) and whole along one it holds one of (`[B, 1, 1]`, laid
    # over the rest within the map, `called`); any other whole on every device: one read as written (the
    # matrix, a scalar, a column's vector a broadcast spreads over the rows) whatever its extents.
    specs = tuple(jax.sharding.PartitionSpec(*(entry if extent == size else None for entry, extent, size
                                               in zip(spec, shape_of(var), rows, strict=False)))
                  if var in plan.flat else jax.sharding.PartitionSpec() for var in region.inputs)
    return Shards(spec, specs, plan._replace(local=local.shape))


@contextlib.contextmanager
def weighed(shards: Shards | None) -> Iterator[None]:
    """Within the block, the context mesh's axes manual where `shards` maps a region, as within its map, so
    its launch is weighed as it runs there (a launch's certification on its map's axes alike,
    `templates.recurrence`), over its inputs as its plan there lays them (`plan_of`, `fusion._shapes`), typed
    before the block: unplaced, each is typed on its mesh as the map's body holds it. Typed within it, an
    input holds the program's own placement, a value a trace nested in the block closes over, as no map's
    body may (an Explicit mesh's, JAX's `shard_map`)."""
    if shards is None:
        yield
        return
    mesh = jax.sharding.get_abstract_mesh()
    with jax.sharding.use_abstract_mesh(mesh.update(axis_types=(jax.sharding.AxisType.Manual,)
                                                    * len(mesh.axis_names))):
        yield


def laid_window(region: Region, shards: Shards | None, inputs: Sequence[jcore.Var],
                equations: Sequence[jcore.JaxprEqn]) -> jcore.Jaxpr:
    """`equations` of `region`'s body from `inputs` to its outputs as its call binds them (`plan_of`'s
    `LaidRows.bound`: at a device's rows where `shards` maps it), the program its pricing counts at the rows
    its launch runs (a narrowed read's consumers, `fusion._narrowed_priced`); each input typed before the
    map's manual mesh (`weighed`), as the region's own are (`fusion.analyzed`)."""
    from dew.algebra.fusion import stages_bound, weighed_widths

    laid = plan_of(region, shards)
    assert laid is not None
    typed = [jax.ShapeDtypeStruct(laid.held(shape_of(var)), forms.aval(var).dtype) for var in inputs]

    def made(*read) -> list:
        values = stages_bound(equations, dict(zip(inputs, read, strict=True)), issue=laid.bound)
        return [values[var] for var in region.outputs]

    with weighed_widths(region), forms.meshed((*region.inputs, *region.outputs)), weighed(shards):
        return jax.make_jaxpr(made)(*typed).jaxpr


_VIEW_PRIMS = (jax.lax.reshape_p, jax.lax.squeeze_p, jax.lax.broadcast_in_dim_p, jax.lax.slice_p)
_PLACEMENT_PRIMS = (jax.lax.sharding_constraint_p, jcore.primitives.reshard_p)
_METADATA_NAMES = frozenset({"name", "optimization_barrier", "pvary"})


def _preserves_storage(src: ShapedArray, out: ShapedArray, equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` (a same-element-count view or placement annotation) is proven to preserve `src`'s
    device storage without emitting a collective (e.g. a weight all-gather) or a physical transpose."""
    if equation.primitive is jax.lax.reshape_p:
        dims = equation.params.get("dimensions")
        if dims is not None and tuple(dims) != tuple(range(src.ndim)):
            return False
    if src.mat != out.mat:
        return False
    src_s, out_s = src.sharding, out.sharding
    if src_s.spec.unreduced or out_s.spec.unreduced or src_s.spec.reduced != out_s.spec.reduced:
        return False
    mesh = src_s.mesh
    if mesh != out_s.mesh:
        return False
    if mesh.empty or mesh.size <= 1:
        return True
    if mesh.auto_axes:
        # On a multi-device mesh with unconstrained Auto axes, a placement constraint or view may trigger a
        # GSPMD collective (e.g. weight all-gather) not reflected in `aval.sharding`.
        return False
    if equation.primitive in _PLACEMENT_PRIMS:
        target = equation.params.get("sharding")
        if isinstance(target, jax.sharding.NamedSharding) and target.spec != src_s.spec:
            return False
        return src_s == out_s
    from dew.nn.sharding import spec_partitions

    src_specs = spec_partitions(src_s.spec, src.ndim)
    out_specs = spec_partitions(out_s.spec, out.ndim)
    if all(p is None for p in src_specs) and all(p is None for p in out_specs):
        return True
    src_parts = [(ext, p) for ext, p in zip(src.shape, src_specs, strict=True) if ext != 1]
    out_parts = [(ext, p) for ext, p in zip(out.shape, out_specs, strict=True) if ext != 1]
    return src_parts == out_parts


def _is_settled_alias(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` preserves the exact device storage of its single array operand without a
    collective or copy (pure metadata moves, or proven storage-preserving views/placement annotations)."""
    if len(equation.invars) != 1 or len(equation.outvars) != 1:
        return False
    prim = equation.primitive
    is_meta = prim.name in _METADATA_NAMES
    if not (is_meta or prim in _VIEW_PRIMS or prim in _PLACEMENT_PRIMS):
        return False
    src, out = equation.invars[0], equation.outvars[0]
    if not (isinstance(src, jcore.Var) and isinstance(src.aval, ShapedArray)
            and isinstance(out.aval, ShapedArray) and src.aval.dtype == out.aval.dtype
            and math.prod(src.aval.shape) == math.prod(out.aval.shape)):
        return False
    if is_meta:
        return (src.aval.sharding == out.aval.sharding and not src.aval.sharding.spec.unreduced
                and not out.aval.sharding.spec.unreduced)
    return _preserves_storage(src.aval, out.aval, equation)


def _while_const_and_kept_carry(equation: jcore.JaxprEqn, body: jcore.Jaxpr) -> list[tuple[int, int]]:
    """`(outer_operand_idx, body_invar_idx)` pairs for `while_p` constants and unchanged carry slots."""
    cond_n = int(equation.params["cond_nconsts"])
    body_n = int(equation.params["body_nconsts"])
    cond_jaxpr = equation.params["cond_jaxpr"].jaxpr
    body_jaxpr = equation.params["body_jaxpr"].jaxpr
    carry_start = cond_n + body_n
    kept = [k for k in range(len(equation.invars) - carry_start)
            if body_jaxpr.outvars[k] is body_jaxpr.invars[body_n + k]]
    if body is cond_jaxpr:
        return [*((i, i) for i in range(cond_n)), *((carry_start + k, cond_n + k) for k in kept)]
    if body is body_jaxpr:
        return [*((cond_n + i, i) for i in range(body_n)), *((carry_start + k, body_n + k) for k in kept)]
    return []


def _is_whole_spec(spec: jax.sharding.PartitionSpec) -> bool:
    """Whether `spec` keeps an array whole (no split, reduced, or unreduced mesh axes)."""
    from dew.mesh import spec_axes

    return not spec_axes(spec) and not spec.reduced and not spec.unreduced


def _equation_bindings(equation: jcore.JaxprEqn) -> list[tuple[jcore.Jaxpr, list[tuple[int, jcore.Var]]]]:
    """Single outer-to-inner `(outer_invar_idx, inner_var)` table per sub-body of `equation`, shared by
    upward (`settled_vars`) and downward (`inner_settled_places`) settled-provenance walks."""
    from jax._src import shard_map

    from dew.nn.programs import is_inlined_call, scan_counts

    prim = equation.primitive
    if prim is shard_map.shard_map_p:
        body = equation.params["jaxpr"]
        pairs = [(i, var) for i, (var, spec) in enumerate(zip(body.invars, equation.params["in_specs"],
                                                              strict=True))
                 if _is_whole_spec(spec)]
        return [(body, pairs)] if pairs else []
    if prim is jax.lax.scan_p:
        body = equation.params["jaxpr"].jaxpr
        num_consts, _ = scan_counts(equation)
        return [(body, [(i, body.invars[i]) for i in range(num_consts)])] if num_consts else []
    if prim is jax.lax.cond_p:
        return [(branch.jaxpr, [(i + 1, var) for i, var in enumerate(branch.jaxpr.invars)])
                for branch in equation.params["branches"] if branch.jaxpr.invars]
    if prim is jax.lax.while_p:
        return [(body, [(oi, body.invars[bi]) for oi, bi in pairs])
                for key in ("cond_jaxpr", "body_jaxpr")
                if (body := equation.params[key].jaxpr)
                and (pairs := _while_const_and_kept_carry(equation, body))]
    if not is_inlined_call(prim):
        return []
    bodies = list(jcore.jaxprs_in_params(equation.params))
    if len(bodies) != 1:
        return []
    body = bodies[0]
    if len(equation.invars) == len(body.invars):
        invars = body.invars
    elif len(equation.invars) == len(body.constvars) + len(body.invars):
        invars = [*body.constvars, *body.invars]
    else:
        return []
    return [(body, list(enumerate(invars)))]


def settled_vars(jaxpr: jcore.Jaxpr, initial: frozenset[jcore.Var] = frozenset()) -> frozenset[jcore.Var]:
    """Outer `jcore.Var`s of `jaxpr` recorded as settled (`derivatives.marked` -> `settled`) on any marked
    span or nested call/map/control-flow reading them directly, plus bidirectional storage-preserving
    views/moves (row 17550)."""
    from dew.nn import derivative_kinds

    found: set[jcore.Var] = set(initial)

    def collect(equation: jcore.JaxprEqn, operands: Sequence[jcore.Var | None]) -> None:
        if equation.primitive is derivative_kinds.marked_call_p:
            for place in equation.params.get("settled", ()):
                if place < len(operands) and (var := operands[place]) is not None:
                    found.add(var)
        for body, pairs in _equation_bindings(equation):
            mapping = {id(var): op for oi, var in pairs if (op := operands[oi]) is not None}
            if not mapping:
                continue
            for inner in body.eqns:
                if (_is_settled_alias(inner) and isinstance(src := inner.invars[0], jcore.Var)
                        and (mapped := mapping.get(id(src))) is not None):
                    mapping[id(inner.outvars[0])] = mapped
                mapped_ops = [None if isinstance(atom, jcore.Literal) else mapping.get(id(atom))
                              for atom in inner.invars]
                if any(op is not None for op in mapped_ops):
                    collect(inner, mapped_ops)

    for equation in jaxpr.eqns:
        collect(equation, [None if isinstance(atom, jcore.Literal) else atom for atom in equation.invars])
    if found:
        for equation in reversed(jaxpr.eqns):
            if _is_settled_alias(equation) and equation.outvars[0] in found:
                src = equation.invars[0]
                assert isinstance(src, jcore.Var)
                found.add(src)
        for equation in jaxpr.eqns:
            if _is_settled_alias(equation) and equation.invars[0] in found:
                found.add(equation.outvars[0])
    return frozenset(found)


def inner_settled_places(equation: jcore.JaxprEqn, body: jcore.Jaxpr,
                         settled: frozenset[jcore.Var]) -> tuple[int, ...]:
    """Sorted `body.invars` positions (entered from `equation`) bound to an outer var in `settled`, derived
    from the same outer-to-inner binding table (`_equation_bindings`) as `settled_vars`."""
    if not settled:
        return ()
    invar_pos = {id(var): idx for idx, var in enumerate(body.invars)}
    places = [invar_pos[id(var)] for bound_body, pairs in _equation_bindings(equation)
              if bound_body is body
              for oi, var in pairs
              if id(var) in invar_pos and isinstance(atom := equation.invars[oi], jcore.Var)
              and atom in settled]
    return tuple(sorted(set(places)))


def settled_call(call: Callable, places: tuple[int, ...]) -> Callable:
    """Wrap `call` so fresh tracers at `places` re-enter `bodies.settled` inside a nested replay trace."""
    if not places:
        return call
    from dew.nn import derivatives

    def wrapped(*args):
        with derivatives.settled_again(args, places):
            return call(*args)

    return wrapped


def mapped(shards: Shards | None, call: Callable) -> Callable:
    """`call`, a region's over its inputs as held (`called`), run as each device's own call over its rows
    (`sharding.manual_map`: each input placed as `shards.specs` states, each output split as the rows)
    where `shards` maps it; `call` itself elsewhere. Preserves `bodies.settled` across the map for inputs
    held whole (`PartitionSpec()`) on every device."""
    if shards is None:
        return call
    from dew.nn import derivatives
    from dew.nn.sharding import manual_map

    def mapped_call(*inputs):
        places = tuple(index for index in derivatives.settled_places(inputs)
                       if _is_whole_spec(shards.specs[index]))

        def body(*own):
            with derivatives.settled_again(own, places):
                return tuple(call(*own))

        return manual_map(body, shards.specs, shards.spec)(*inputs)

    return mapped_call


def plan_of(region: Region, shards: Shards | None) -> LaidRows | None:
    """The layout plan `region` runs by: its map's at each device's rows (`Shards.plan`), else its own."""
    return region.laid if shards is None else shards.plan


def called(region: Region, shards: Shards | None, call: Callable) -> Callable:
    """`call`, `region` replayed over its rows flattened by its plan (`plan_of`), as a function of the
    region's inputs and outputs as held, on each device's rows where `shards` maps it (`mapped`), each
    device laying its own: each input its plan lays flat (`fusion.LaidRows.flat`) laid so before it and each
    output laid back after it (`fusion.LaidRows.held`), outside any launch it fuses, whose tiles no reshape
    enters; rows in one axis lie flat already."""
    plan = plan_of(region, shards)
    if plan is None or len(plan.rows) < 2:
        return mapped(shards, call)

    rows = plan.local or plan.rows

    def laid(var: jcore.Var, value):
        if var not in plan.flat:
            return value
        lead = shape_of(var)[:len(plan.rows)]
        if lead != plan.rows and set(lead) != {1}:
            # A unit column of some row axes (`[B, 1, 1]`, as the program holds it): spread over the others.
            value = jnp.broadcast_to(value, (*rows, *value.shape[len(rows):]))
        return value.reshape(plan.shape(shape_of(var)))

    def flattened(*inputs):
        made = call(*map(laid, region.inputs, inputs))
        return tuple(value.reshape(plan.held(shape_of(var)))
                     for var, value in zip(region.outputs, made, strict=True))

    return mapped(shards, flattened)
