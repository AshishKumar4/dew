"""What a Mosaic GPU kernel's body says of its values before any count of it: each array's register layout
as Mosaic GPU's layout inference assigns it (`layouts`), each integer scalar's residues (`congruences`), read
through scoped bodies, calls, conditionals and loops by one walk over both kinds of fact (`_propagated`).
The work counter (`emission`) reads them: an array's lanes and a view's origin within an L2 sector."""

import collections
import dataclasses
import functools
import math
from collections.abc import Callable, Hashable, Mapping, MutableMapping, Sequence

import jax.numpy as jnp
import numpy as np
from jax import lax
from jax._src import core as jax_core
from jax._src.interpreters import mlir as jax_mlir
from jax._src.lax import control_flow
from jax._src.pallas import mpmd, primitives as pallas
from jax._src.pallas.mosaic_gpu import core as gpu_core, primitives as gpu
from jax._src.state import indexing, primitives as state
from jax.experimental.mosaic.gpu import fragmented_array as fragments, utils as mgpu_utils
from jax.experimental.mosaic.gpu.mma import MMALayouts
from jax.extend.mlir import ir

from dew._rime.op_work import ELEMENTWISE
from dew.nn import programs


def layouts(jaxpr, elementwise: frozenset, reductions: frozenset) -> "Layouts":
    """Each array value of a Mosaic GPU kernel's body (`jaxpr`, nested bodies too) whose register layout its
    provenance names, as Mosaic GPU's layout inference assigns it: a warpgroup product's accumulator
    (`wgmma_accumulator_deref`; `mma`'s by its split), a `layout_cast`'s, an inlined body's declared return
    layouts (`inline_mgpu`), a load's (`_Layouts.leaf`), an elementwise op's operands' one layout, a
    reduction's its operand's reduced (`TiledLayout.reduce`), through scoped bodies, calls, a conditional's
    agreeing arms, a loop's carries its trips keep or, entering with none, yield (`_carried`) and any call's
    program (`programs.called`). Others are absent: inference picks theirs from uses no rule here reads.
    `elementwise`, `reductions`: the counting's (`emission`'s)."""
    # Inline operands state layouts for the loads that feed them. The same pass finds arrays
    # computed solely from indices and scalars, which need no register array in the live set.
    stated, indexed = {}, set()
    for equation in programs.equations(jaxpr):
        primitive = equation.primitive
        if primitive is gpu.inline_mgpu_p:
            for atom, kind in zip(equation.invars, equation.params["flat_arg_types"], strict=False):
                if isinstance(atom, jax_core.Var) and isinstance(kind, gpu_core.Layout
                                                                 | gpu_core.ParameterizedLayout):
                    stated[atom] = mgpu_layout(kind)
        if primitive is lax.iota_p or ((primitive is lax.broadcast_in_dim_p or primitive in elementwise)
                and all(not getattr(atom.aval, "shape", ()) or atom in indexed
                        for atom in equation.invars if isinstance(atom, jax_core.Var))):
            indexed.update(var for var in equation.outvars if getattr(var.aval, "shape", ()))
        # A body's inputs its operands bind (a jitted `where`'s mask, a loop's constants), its equations
        # walked after its caller's (`programs.equations`).
        indexed.update(inner for outer, inner in _bound(equation)
                       if outer in indexed and inner not in indexed)
    facts = _Layouts(elementwise, reductions, stated)
    root, _ = facts.body(jaxpr, (None,) * len(jaxpr.invars))
    root.indexed = frozenset(indexed)
    _laid_by_uses(jaxpr, root, elementwise, root.indexed)
    return root


@functools.cache
def mgpu_layout(kind):
    """The Mosaic GPU layout a Pallas layout states (`kind.to_mgpu()`), once a layout: a parameterized one's
    conversion builds and canonicalizes its tiled layouts each time (an mma.sync operand's, `MMALayouts`),
    and a count meets each layout as it walks."""
    return kind.to_mgpu()


def thread_extents(layout, shape: tuple[int, ...]) -> tuple[int, ...] | None:
    """How many distinct indices along each dimension of an array of `shape` one thread holds in `layout`: a
    tiled layout's (`fragments.TiledLayout`) the product of its tiled dimensions of that dimension that no
    warp or lane splits (its registers' and its vector's), a splat's one along each; None for any other
    layout, or none. A thread of an mma.sync accumulator's `[64, 64]` holds 2 rows of 16 columns each."""
    if isinstance(layout, fragments.WGSplatFragLayout):
        return (1,) * len(shape)
    if not isinstance(layout, fragments.TiledLayout) or not shape:
        return None
    # Each tile splits the trailing dimensions it spans into their tiles' count and the tile's own extent,
    # each of the same dimension of the array as the one it splits (`fragments.Tiling.tile_shape`).
    sizes, labels = list(shape), list(range(len(shape)))
    for tile in layout.tiling.tiles:
        spanned = len(tile)
        tiled = sizes[-spanned:] if spanned <= len(sizes) else ()
        if len(tiled) != spanned or any(size % each for size, each in zip(tiled, tile, strict=True)):
            return None
        counts = [size // each for size, each in zip(tiled, tile, strict=True)]
        sizes, labels = [*sizes[:-spanned], *counts, *tile], [*labels, *labels[-spanned:]]
    split = {dim % len(sizes) for dim in (*layout.warp_dims, *layout.lane_dims) if isinstance(dim, int)}
    return tuple(math.prod(size for at, (size, label) in enumerate(zip(sizes, labels, strict=True))
                           if label == dim and at not in split) for dim in range(len(shape)))


def varying(equation, operands: Sequence[frozenset[int] | None], elementwise: frozenset
            ) -> frozenset[int] | None:
    """The dimensions a static equation's output varies along, its `operands`' (None where unknown): an iota's
    its own dimension, a broadcast's its operand's where they land, an elementwise operation's any of its
    operands' (a scalar's none; `elementwise` the counting's); None for any other or any operand unknown, its
    every element its own."""
    primitive, params = equation.primitive, equation.params
    if primitive is lax.iota_p:
        return frozenset({params["dimension"]})
    if primitive is control_flow.platform_index_p:
        return frozenset()
    if any(each is None for each in operands):
        return None
    if primitive is lax.broadcast_in_dim_p:
        landed = params["broadcast_dimensions"]
        return frozenset(landed[dim] for dim in operands[0] or ())
    if primitive in elementwise or primitive in (lax.select_n_p, gpu_core.layout_cast_p,
                                                  pallas.multiple_of_p):
        return frozenset().union(*(each for each in operands if each is not None))
    return None


@functools.cache
def _mma_accumulator(dtype, split: int | tuple[int, int]):
    """The layout an mma.sync product's accumulator takes (`MMALayouts`' `acc`), its warps split along its
    rows as the product states (`split` their count), else as Mosaic GPU splits its shape (`split` its
    rows and columns): once a split, a count meeting each as it walks."""
    if isinstance(split, int):
        return MMALayouts(dtype, m_warps=split).acc
    m, n = split
    return MMALayouts.for_shape(dtype, m, n).acc


@dataclasses.dataclass(frozen=True)
class _Default:
    """The layout a load takes where nothing states one (`_strided_layout`), which an operation combining it
    with an array its provenance lays out yields in that array's: Mosaic GPU combines arrays of one layout
    alone, so the load's must be the other's."""

    layout: fragments.WGStridedFragLayout


class Layouts(dict):
    """Register layouts in a region, its nested regions by call site, and its fully unrolled trips.

    Trips stop at the first stable carry: the last scope prices every remaining copy of the body.
    """

    def __init__(self):
        super().__init__()
        self.indexed: frozenset = frozenset()
        self.regions: dict[int, Layouts] = {}
        self.trips: list[Layouts] = []


def congruences(jaxpr) -> dict:
    """Each integer scalar of a kernel's body (`jaxpr`, its nested bodies' too) by the residues it may take,
    `(offset, step)`: every value it holds is `offset` plus a multiple of `step`, through sums, differences,
    products, casts and a loop's carries over every trip; a value of any other provenance is not among them.
    A view's origin within an L2 sector reads its starts' (`emission._view`)."""
    found: dict = {}
    _propagated(jaxpr, [None] * len(jaxpr.invars), found, _Congruences())
    return found


class _Facts[Fact]:
    """What `_propagated` holds of a body's values: a value's fact as its equation gives it (`leaf`; a
    literal's, `literal`), two visits' facts joined (`join`: a body's two calls', a conditional's arms'),
    and a loop's carries over its trips (`carried`, given a trip's yields of its carries' facts); None a
    value of no fact."""

    def literal(self, atom) -> Fact | None:
        del atom
        return None

    def leaf(self, equation, given: list[Fact | None], hint) -> list[Fact | None]:
        raise NotImplementedError

    def join(self, before: Fact | None, after: Fact | None) -> Fact | None:
        return before if before == after else None

    def carried(self, trip: Callable[[list], list], entering: list) -> list:
        raise NotImplementedError

    @functools.cached_property
    def converged(self) -> dict[Hashable, list]:
        """Each loop's carries its trips agree on, by the loop and its entering carries (`_looped`)."""
        return {}

    @functools.cached_property
    def called(self) -> dict[Hashable, list]:
        """Each call's outputs' facts, by its callee, its operands' facts and the layer it noted into
        (`_nested`): the callee and layer alive while the analysis runs, which holds this."""
        return {}


class _Layouts(_Facts[fragments.FragmentedLayout]):
    """A value's register layout (`layouts`), its `elementwise` operations' and `reductions`' as a count
    reads them."""

    def __init__(self, elementwise: frozenset, reductions: frozenset, stated: Mapping):
        self.elementwise, self.reductions, self.stated = elementwise, reductions, stated
        self.bodies: dict = {}

    def body(self, jaxpr, given: tuple) -> tuple[Layouts, list]:
        # Repeated copies with the same incoming layouts have the same transfer.
        key = (jaxpr, given)
        if key not in self.bodies:
            scope = Layouts()
            out = _propagated(jaxpr, given, scope, self)
            self.bodies[key] = scope, out
        return self.bodies[key]

    def leaf(self, equation, given: list, hint) -> list:
        primitive, params, outs = equation.primitive, equation.params, equation.outvars
        unknown = [None] * len(outs)
        if primitive is gpu_core.layout_cast_p:
            # As its lowering reads it (`new_layout.to_mgpu()`).
            return [mgpu_layout(params["new_layout"])]
        if primitive is gpu.async_load_tmem_p:
            # async_load_tmem(layout=...) places a cast on the first result to select
            # the load's register layout. An optional reduction has its own layout.
            return [hint, *unknown[1:]]
        if primitive is gpu.wgmma_accumulator_deref_p:
            return [fragments.WGMMA_LAYOUT]
        if primitive is gpu.inline_mgpu_p:
            # An inlined body's results in the layouts its return types state (`plgpu.ShapeDtypeStruct`'s).
            return [mgpu_layout(returned.layout) for returned in params["flat_ret_ty"]]
        if primitive in (state.get_p, gpu.load_p) and outs[0].aval.shape:
            # A load's (Lane semantics' `_get_lowering_rule`): the layout a cast of it right after states
            # (`hint`), else an untiled tile's WGMMA layout, else the strided one an array of its shape
            # takes (`WGStridedFragLayout.from_shaped_type`).
            transforms = params["tree"].unflatten(equation.invars[1:])
            if hint is not None:
                return [hint]
            if outs[0] in self.stated:
                # An inlined body's operand as its arguments state it: Mosaic GPU loads it so.
                return [self.stated[outs[0]]]
            if any(isinstance(each, gpu_core.UntilingTransform) for each in transforms):
                return [fragments.WGMMA_LAYOUT]
            if all(isinstance(each, indexing.NDIndexer) for each in transforms):
                default = _strided_layout(tuple(outs[0].aval.shape), jnp.dtype(outs[0].aval.dtype))
                return [None if default is None else _Default(default)]
            return unknown
        if primitive is gpu.mma_p:
            held = params.get("m_warps")
            m, n = outs[0].aval.shape
            return [_mma_accumulator(jnp.dtype(outs[0].aval.dtype), held if held is not None else (m, n))]
        if primitive in self.reductions:
            layout, shape = given[0], tuple(equation.invars[0].aval.shape)
            if not isinstance(layout, fragments.TiledLayout):
                return unknown
            untiled = len(shape) - len(layout.base_tile_shape)
            axes = tuple(params["axes"])
            if any(axis < untiled for axis in axes) or len(axes) == len(shape):
                # A reduction to a scalar holds no tiled layout.
                return unknown
            return [layout.reduce(tuple(axis - untiled for axis in axes))]
        if primitive in self.elementwise:
            # Its operands' one layout, a stated one's over a load's default (`_Default`).
            shape = tuple(getattr(outs[0].aval, "shape", ()))
            held = {layout for layout, atom in zip(given, equation.invars, strict=True)
                    if layout is not None and tuple(getattr(atom.aval, "shape", ())) == shape}
            stated = {layout for layout in held if not isinstance(layout, _Default)}
            chosen = stated or held
            return [next(iter(chosen))] if len(chosen) == 1 else unknown
        return unknown

    def carried(self, trip: Callable[[list], list], entering: list) -> list:
        return _carried(trip, entering)


class _Congruences(_Facts[tuple[int, int]]):
    """An integer scalar's residues, `(offset, step)` (`congruences`)."""

    def literal(self, atom) -> tuple[int, int] | None:
        value = np.asarray(atom.val)
        return (int(value), 0) if value.ndim == 0 and np.issubdtype(value.dtype, np.integer) else None

    def leaf(self, equation, given: list, hint) -> list:
        del hint
        primitive, outs = equation.primitive, equation.outvars
        if (len(outs) != 1 or getattr(outs[0].aval, "shape", None) != ()
                or not jnp.issubdtype(outs[0].aval.dtype, jnp.integer)):
            return [None] * len(outs)
        # An integer of no residue its provenance names is any: 0 plus a multiple of 1, whose product by a
        # constant still steps by it.
        given = [(0, 1) if fact is None else fact for fact in given]
        if primitive is lax.add_p or primitive is lax.sub_p:
            (a, s), (b, t) = given
            return [(a + b if primitive is lax.add_p else a - b, math.gcd(s, t))]
        if primitive is lax.mul_p:
            (a, s), (b, t) = given
            return [(a * b, math.gcd(a * t, b * s, s * t))]
        if primitive is lax.neg_p:
            (a, s), = given
            return [(-a, s)]
        if primitive is lax.convert_element_type_p:
            return [given[0]]
        return [None] * len(outs)

    def join(self, before, after):
        if before is None or after is None:
            return None
        return before[0], math.gcd(before[1], after[1], abs(before[0] - after[0]))

    def carried(self, trip: Callable[[list], list], entering: list) -> list:
        # Each pass joins a trip's yields into its carries, whose steps only shrink (to 1) or are lost, so
        # passes stop.
        carried = list(entering)
        while True:
            held = [self.join(before, after) for before, after in zip(carried, trip(carried), strict=True)]
            if held == carried:
                return carried
            carried = held


def _propagated(jaxpr, given: Sequence, found: MutableMapping, facts: _Facts) -> list:
    """The facts of `jaxpr`'s outputs (`facts`': a layout, a residue), its inputs' `given` (its constants'
    none), each value's noted in `found` (a value two visits hold apart, a body's two calls', joined)."""
    known: dict = {}

    def note(var, fact) -> None:
        if isinstance(var, jax_core.DropVar):
            return
        stored = fact.layout if isinstance(found, Layouts) and isinstance(fact, _Default) else fact
        found[var] = stored if var not in found else facts.join(found[var], stored)
        if fact is not None:
            known[var] = fact

    def of(atom):
        return facts.literal(atom) if isinstance(atom, jax_core.Literal) else known.get(atom)

    for var, fact in [*zip(jaxpr.invars, given, strict=True), *((var, None) for var in jaxpr.constvars)]:
        note(var, fact)
    for at, equation in enumerate(jaxpr.eqns):
        # A layout cast of its first output right after it hints its layout (the lowering's lookahead).
        load = isinstance(facts, _Layouts) and equation.primitive in (state.get_p, gpu.load_p,
                                                                       gpu.async_load_tmem_p)
        following = jaxpr.eqns[at + 1] if load and at + 1 < len(jaxpr.eqns) else None
        hint = (mgpu_layout(following.params["new_layout"]) if following is not None
                and following.primitive is gpu_core.layout_cast_p and following.invars == equation.outvars[:1]
                else None)
        for var, fact in zip(equation.outvars, _nested(equation, [of(atom) for atom in equation.invars],
                                                       found, facts, hint), strict=True):
            note(var, fact)
    return [of(atom) for atom in jaxpr.outvars]


def _bound(equation) -> list[tuple]:
    """Each array a body of `equation` reads beside the array of its caller it is, one for one, of one shape:
    a call's inputs and outputs (`programs.called`), a scope's leading inputs, a conditional's arms' inputs
    and outputs, a loop's constants and carries (a scan's scanned arrays, of another shape, none)."""
    primitive, params, operands = equation.primitive, equation.params, equation.invars
    if (inner := programs.called(equation)) is not None:
        pairs = [*zip(operands, inner.invars, strict=False),
                 *zip(equation.outvars, inner.outvars, strict=False)]
    elif primitive is pallas.run_scoped_p:
        pairs = list(zip(operands, params["jaxpr"].invars, strict=False))
    elif primitive is lax.cond_p:
        pairs = [pair for branch in params["branches"] for pair in (
            *zip(operands[1:], branch.jaxpr.invars, strict=True),
            *zip(equation.outvars, branch.jaxpr.outvars, strict=True))]
    elif primitive is lax.while_p:
        body, start = params["body_jaxpr"].jaxpr, params["cond_nconsts"]
        pairs = [*zip(operands[start:], body.invars, strict=True),
                 *zip(equation.outvars, body.outvars, strict=True)]
    elif primitive is lax.scan_p:
        body = params["jaxpr"].jaxpr
        pairs = [*zip(operands, body.invars, strict=True), *zip(equation.outvars, body.outvars, strict=False)]
    else:
        return []
    return [(outer, inner) for outer, inner in pairs
            if isinstance(outer, jax_core.Var) and isinstance(inner, jax_core.Var)
            and getattr(outer.aval, "shape", None) == getattr(inner.aval, "shape", None)]


def _laid_by_uses(jaxpr, root: Layouts, elementwise: frozenset, indexed: frozenset) -> None:
    """Each array an index's arithmetic alone computes (`indexed`: a mask of a tile's rows and columns), which
    no rule lays, laid as Mosaic GPU's inference lays it from its uses: one layout every array of one shape an
    elementwise operation reads or writes, and an array a body reads beside its caller's (`_bound`); each
    region holding the array (`Layouts.regions`, `Layouts.trips`) given the layout any array so joined holds
    there (a select's of a laid tile lays its mask, the mask its comparison's operands, those their iotas)."""
    homes: dict = collections.defaultdict(list)

    def visit(region: Layouts) -> None:
        for var in region:
            homes[var].append(region)
        for inner in (*region.regions.values(), *region.trips):
            visit(inner)

    visit(root)
    joined: dict = {}

    def find(var):
        top = var
        while top in joined:
            top = joined[top]
        while var in joined:
            joined[var], var = top, joined[var]
        return top

    for equation in programs.equations(jaxpr):
        pairs = _bound(equation)
        if equation.primitive in elementwise or equation.primitive is lax.select_n_p:
            shape = getattr(equation.outvars[0].aval, "shape", ())
            arrays = [atom for atom in (*equation.outvars, *equation.invars) if isinstance(atom, jax_core.Var)
                      and getattr(atom.aval, "shape", None) == shape]
            pairs = [(arrays[0], atom) for atom in arrays[1:]] if shape else []
        for one, other in pairs:
            one, other = find(one), find(other)
            if one is not other:
                joined[other] = one
    laid: dict = {}
    for var, regions in homes.items():
        found = next((region[var] for region in regions if region.get(var) is not None), None)
        if found is not None:
            laid.setdefault(find(var), found)
    for var in indexed:
        if (layout := laid.get(find(var))) is not None:
            for region in homes.get(var, ()):
                if region.get(var) is None:
                    region[var] = layout


def _nested(equation, given: list, found: MutableMapping, facts: _Facts, hint) -> list:
    """`equation`'s outputs' facts (`_propagated`'s), its operands' `given`: through the bodies it runs,
    else its own (`facts.leaf`)."""
    primitive, params, outs = equation.primitive, equation.params, equation.outvars
    unknown = [None] * len(outs)
    inner = programs.called(equation)
    if isinstance(found, Layouts) and (inner is not None or primitive in (
            pallas.run_scoped_p, mpmd.mpmd_map_p, lax.cond_p, lax.while_p, lax.scan_p)):
        # A shared callee's Vars are identical at every invocation. Its operands and unrolled trips
        # belong to this call site, not to every call of the same Jaxpr.
        region = Layouts()
        found.regions[id(equation)] = region
        found = region
    if primitive is pallas.run_scoped_p:
        # Its body's leading inputs its operands (`pallas.run_scoped`), the rest the refs it allocates.
        body = params["jaxpr"]
        return _propagated(body, [*given, *[None] * (len(body.invars) - len(given))], found, facts)
    if primitive is mpmd.mpmd_map_p:
        # A warp mesh's or a kernel's regions, each its own body over its refs.
        for region in params["jaxprs"]:
            _propagated(region, [None] * len(region.invars), found, facts)
        return unknown
    if primitive is lax.cond_p:
        arms = [_propagated(branch.jaxpr, given[1:], found, facts) for branch in params["branches"]]
        return [functools.reduce(facts.join, column) for column in zip(*arms, strict=True)]
    if primitive is lax.while_p:
        consts = params["cond_nconsts"] + params["body_nconsts"]
        body_consts = given[params["cond_nconsts"]:consts]
        body = params["body_jaxpr"].jaxpr
        return _looped(lambda carried, into: _propagated(body, [*body_consts, *carried], into, facts),
                       list(given[consts:]), found, facts, None, (body, tuple(body_consts)))
    if primitive is lax.scan_p:
        consts, carried, xs = map(list, params["ft_in"].update(given).unpack())
        body = params["jaxpr"].jaxpr
        whole = unrolled(params)
        if whole and isinstance(facts, _Layouts):
            scanned = (None,) * len(xs)
            for _ in range(params["length"]):
                scope, out = facts.body(body, (*consts, *carried, *scanned))
                if isinstance(found, Layouts):
                    found.trips.append(scope)
                after = out[:len(carried)]
                if after == carried:
                    break
                carried = after
            return carried + [None] * (len(outs) - len(carried))
        kept = _looped(lambda held, into: _propagated(body, [*consts, *held, *([None] * len(xs))], into,
                                                      facts)[:len(held)],
                       carried, found, facts, params["length"] if whole else None,
                       (body, tuple(consts), len(xs)))
        return kept + [None] * (len(outs) - len(kept))
    if inner is not None:
        # A call (a jit's, a custom rule's, a custom batching's): its program on its operands one for one;
        # in a value-keyed analysis (residues, not a call site's layouts) once a callee, operands' facts and
        # layer, so a body several sites call at every level of a nest is walked once a level, not once a
        # path (its values noted alike again, which joining keeps).
        if isinstance(facts, _Layouts):
            return _propagated(inner, given, found, facts)
        called = (id(inner), tuple(given), id(found))
        if (outs := facts.called.get(called)) is None:
            outs = facts.called[called] = _propagated(inner, given, found, facts)
        return list(outs)
    if primitive is lax.optimization_barrier_p:
        # Its operands themselves, one for one: the barrier orders, it holds each value as it is (its
        # lowering's, Mosaic GPU's), so a load's layout reaches the atomic add after it.
        return list(given)
    return facts.leaf(equation, given, hint)


def unrolled(params: Mapping) -> bool:
    """Whether a scan's lowering unrolls it whole (`params`, its equation's): its body once a trip, no loop
    between them, where it unrolls every one of its trips."""
    unroll = params["unroll"]
    return unroll is True or (not isinstance(unroll, bool) and unroll >= params["length"])


def _looped(trip: Callable[[list, MutableMapping], list], entering: list, found: MutableMapping,
            facts: _Facts, trips: int | None, loop: Hashable) -> list:
    """A loop's carries' facts, `trip` one trip's yields given its carries' and where it notes its values':
    over `trips` trips in turn where its lowering unrolls it whole, each noted in `found`; else at the carries
    its trips agree on (`facts.carried`), searched noting into a scratch layer over `found`, then the body
    noted once at them, so no trial's carries' value stands. A `loop`'s (its body and what its constants hold)
    agreed carries from entering ones are searched once an analysis (`_Facts.converged`): a trip's yields
    read its carries and constants alone; a loop in a scratch layer notes nothing, its layer dropped."""
    if trips is not None:
        carried = entering
        for _ in range(trips):
            carried = trip(carried, found)
        return carried
    searched = (loop, tuple(entering))
    if (converged := facts.converged.get(searched)) is None:
        converged = facts.converged[searched] = facts.carried(
            lambda carried: trip(carried, collections.ChainMap({}, found)), entering)
    if not isinstance(found, collections.ChainMap):
        trip(converged, found)
    return list(converged)


def _carried(trip: Callable[[list], list], entering: list) -> list:
    """The layouts a loop's carries hold (`while_p`'s, `scan_p`'s), `trip` a trip's yields of its carries'
    layouts and `entering` theirs on entry: a carry entering with none its provenance names (splats, zero
    `broadcast_in_dim`s, which Mosaic GPU lays out as trips yield) or a load's default (`_Default`) takes the
    layout its trip yields, once; a carry its trip yields in another layout than it holds holds none. Each
    pass adopts or drops a carry's layout, never both twice, so passes stop by twice the carries' count."""
    carried = list(entering)
    adopted = [layout is not None and not isinstance(layout, _Default) for layout in entering]
    while True:
        out = trip(carried)
        held = []
        for at, (before, after) in enumerate(zip(carried, out, strict=True)):
            if (before is None or isinstance(before, _Default)) and not adopted[at] and after is not None:
                adopted[at] = True
                held.append(after)
            else:
                held.append(before if before == after else None)
                adopted[at] = adopted[at] or (before is not None and not isinstance(before, _Default))
        if held == carried:
            return carried
        carried = held


@functools.lru_cache(maxsize=256)
def _strided_layout(shape: tuple[int, ...], dtype: jnp.dtype) -> fragments.WGStridedFragLayout | None:
    """The layout Mosaic GPU loads an array of `shape` and `dtype` in where no cast of it states one
    (`WGStridedFragLayout.from_shaped_type`: each thread its widest vector of 64 bits or less, a warp's
    threads adjacent); None where none holds it (its elements no multiple of a warpgroup's threads)."""
    with jax_mlir.make_ir_context(), ir.Location.unknown():
        return fragments.WGStridedFragLayout.from_shaped_type(
            ir.MemRefType.get(list(shape), mgpu_utils.dtype_to_ir_type(dtype)))


class Numbering:
    """The value numbers of a body's static values (`emission._Counting.number`), interned: each a small
    integer from 1, a key of integers and its operation's own data alone (`operation`: an operation, its
    parameters, its operands' numbers), so a key is shallow however deep the value it numbers; which numbers
    are constants (of literals alone), whose work the compile folds."""

    def __init__(self) -> None:
        self.ids: dict[Hashable, int] = {}
        self.constants: set[int] = set()
        self.parameters: dict[jax_core.JaxprEqn, Hashable] = {}
        self.literals: dict[int, tuple] = {}
        self.varying: dict[int, frozenset[int] | None] = {}  # by number (`varying`)

    def of(self, key: Hashable, *, constant: bool) -> int:
        """`key`'s number, a new one the first time it is asked for."""
        if (number := self.ids.get(key)) is None:
            number = self.ids[key] = len(self.ids) + 1
            if constant:
                self.constants.add(number)
        return number

    def literal(self, atom: jax_core.Literal) -> tuple:
        """A literal's concrete value and number. The shared lifetime plans hold each owning
        Jaxpr while its loops and roles revisit the same unhashable literal objects."""
        if (found := self.literals.get(id(atom))) is None:
            held = np.asarray(atom.val)
            number = self.of(("literal", str(held.dtype), held.shape, held.tobytes()), constant=True)
            self.varying.setdefault(number, None if held.ndim else frozenset())
            found = self.literals[id(atom)] = (atom.val if held.ndim else held[()], number)
        return found

    def fresh(self) -> int:
        """A number of its own: a static value its binder names none of (`emission._Counting.mark`)."""
        return self.of(("bound", len(self.ids)), constant=False)

    def operation(self, equation, given: Sequence[int | bool]) -> int:
        """A static equation's number: its primitive, its parameters' structural key (`terms.parameter_key`)
        and its operands' numbers, as the compile's CSE keys it; a constant where its operands are, which
        the compile folds."""
        # The algebra reads emission's counts as it is imported (`emission.expanded`).
        from dew.algebra import terms

        constant = bool(given) and all(number in self.constants for number in given)
        if equation not in self.parameters:
            self.parameters[equation] = terms.parameter_key(dict(equation.params))
        number = self.of((equation.primitive, self.parameters[equation], tuple(given)), constant=constant)
        if number not in self.varying:
            self.varying[number] = varying(equation, [
                self.varying.get(each) if type(each) is int else None for each in given], ELEMENTWISE)
        return number
