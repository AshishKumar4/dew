"""What a Mosaic GPU kernel's body says of its values before any count of it: each array's register layout
as Mosaic GPU's layout inference assigns it (`layouts`), each integer scalar's residues (`congruences`), read
through its scoped bodies, calls, conditionals and loops by one walk over two kinds of fact (`_propagated`).
The work counter (`emission`) reads them: an array's lanes (a reduction's, an atomic store's) and a view's
origin within an L2 sector."""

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
from jax._src.pallas import mpmd, primitives as pallas
from jax._src.pallas.mosaic_gpu import core as gpu_core, primitives as gpu
from jax._src.state import indexing, primitives as state
from jax.experimental.mosaic.gpu import fragmented_array as fragments, utils as mgpu_utils
from jax.experimental.mosaic.gpu.mma import MMALayouts
from jax.extend.mlir import ir

from dew.nn import programs


def layouts(jaxpr, elementwise: frozenset, reductions: frozenset) -> "Layouts":
    """Each array value of a Mosaic GPU kernel's body (`jaxpr`, its nested bodies' too) whose register layout
    its provenance names, as Mosaic GPU's layout inference assigns it (row 12889): a warpgroup product's
    accumulator (WGMMA's, `wgmma_accumulator_deref`; mma.sync's, `mma`'s by its split), a stated layout
    (`layout_cast`, an inlined body's return types), a load's (`_Layouts.leaf`), an elementwise op's
    operands' one layout, a reduction's its operand's reduced (`TiledLayout.reduce`), through scoped
    bodies, calls, a conditional's agreeing arms, a loop's carries its trips keep or, entering with none,
    yield (`_carried`) and any call's program (`programs.called`). A value of any other provenance is not
    among them: its layout is inference's choice from its uses, which no rule here reads. Its `elementwise`
    operations and its `reductions` the counting's (`emission`'s)."""
    facts = _Layouts(elementwise, reductions, _stated(jaxpr))
    root, _ = facts.body(jaxpr, (None,) * len(jaxpr.invars))
    return root


def indexed(jaxpr, elementwise: frozenset) -> frozenset:
    """The arrays of a kernel's body (`jaxpr`, its nested bodies' too) its threads' places and constants alone
    decide: an `iota`'s, a scalar's or a constant's broadcast, and the `elementwise` operations over those and
    scalars (a causal mask's coordinates and its comparisons with a row's bound), which ptxas holds as each
    register's constant beside a thread's few lane terms, no array of registers (`liveness.words`)."""
    held: set = set()
    for equation in programs.equations(jaxpr):
        primitive = equation.primitive
        operands = [atom for atom in equation.invars if isinstance(atom, jax_core.Var)]
        scalar = all(not getattr(atom.aval, "shape", ()) or atom in held for atom in operands)
        if primitive is lax.iota_p or (primitive in (lax.broadcast_in_dim_p, *elementwise) and scalar):
            held.update(var for var in equation.outvars if getattr(var.aval, "shape", ()))
    return frozenset(held)


def _stated(jaxpr) -> dict:
    """Each value an inlined Mosaic GPU body (`inline_mgpu`) takes as an operand of a layout its arguments
    state, that layout (its own, a load's that feeds it directly), through every nested body
    (`programs.equations`)."""
    stated: dict = {}
    for equation in programs.equations(jaxpr):
        if equation.primitive is gpu.inline_mgpu_p:
            for atom, kind in zip(equation.invars, equation.params["flat_arg_types"], strict=False):
                if isinstance(atom, jax_core.Var) and isinstance(kind, gpu_core.Layout
                                                                 | gpu_core.ParameterizedLayout):
                    stated[atom] = kind.to_mgpu()
    return stated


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
        self.regions: dict[int, Layouts] = {}
        self.trips: list[Layouts] = []


def congruences(jaxpr) -> dict:
    """Each integer scalar of a kernel's body (`jaxpr`, its nested bodies' too) by the residues it may take,
    `(offset, step)`: every value it holds is `offset` plus a multiple of `step` (a constant's step 0; a
    program's row start `program_id * 64` steps by 64), through sums, differences, products and casts, a
    loop's carries over every trip (a `fori_loop`'s counter steps by 1); a value of any other provenance is
    not among them. A view's origin within an L2 sector reads its starts' (`emission._view`)."""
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
            return [params["new_layout"].to_mgpu()]
        if primitive is gpu.wgmma_accumulator_deref_p:
            return [fragments.WGMMA_LAYOUT]
        if primitive is gpu.inline_mgpu_p:
            # An inlined body's results in the layouts its return types state (`plgpu.ShapeDtypeStruct`'s).
            return [returned.layout.to_mgpu() for returned in params["flat_ret_ty"]]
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
            m, n = outs[0].aval.shape
            held = params.get("m_warps")
            split = (MMALayouts(outs[0].aval.dtype, m_warps=held) if held is not None
                     else MMALayouts.for_shape(outs[0].aval.dtype, m, n))
            return [split.acc]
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
        # An integer of no residue its provenance names is any: 0 plus a multiple of 1 (a program's index, a
        # quotient), whose product by a constant still steps by it.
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
        following = jaxpr.eqns[at + 1] if at + 1 < len(jaxpr.eqns) else None
        hint = (following.params["new_layout"].to_mgpu() if following is not None
                and following.primitive is gpu_core.layout_cast_p and following.invars == equation.outvars[:1]
                else None)
        for var, fact in zip(equation.outvars, _nested(equation, [of(atom) for atom in equation.invars],
                                                       found, facts, hint), strict=True):
            note(var, fact)
    return [of(atom) for atom in jaxpr.outvars]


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
        # A call (a jit's, a custom rule's, a custom batching's): its program on its operands one for one.
        return _propagated(inner, given, found, facts)
    if primitive is lax.optimization_barrier_p:
        # Its operands themselves, one for one: the barrier orders, it holds each value as it is (its
        # lowering's, Mosaic GPU's), so a load's layout reaches the atomic add after it (Train 1536's review,
        # F5: an sm80 accumulator's sum barriered before its add raised `Unpriced`).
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
    over `trips` trips one after another where its lowering unrolls it whole, each noted in `found`; else at
    the carries its trips agree on (`facts.carried`), searched over trips noting into a scratch layer over
    `found`, then the body noted once at them, so no value of a trial's carries stands. The carries a `loop`
    (its body and what its constants hold) agrees on from given entering ones are searched once an analysis
    (`_Facts.converged`): a trip's yields read its carries and constants alone, so a loop nested in another's
    trips, entered alike each trip of the outer search, is searched again for nothing; and a loop in a scratch
    layer (another loop's search, `collections.ChainMap`) notes nothing, its layer dropped."""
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
    layouts and `entering` theirs as the loop starts: a carry entering with none its provenance names (a
    splat's, a zero `broadcast_in_dim`'s, which Mosaic GPU lays out as its trips yield it: an accumulator a
    walk's products fill), or with a load's default (`_Default`), takes the layout its trip yields, once; a
    carry its trip yields in another layout than it holds holds none. Each pass adopts or drops a carry's
    layout, never both twice, so passes stop by twice the carries' count (row 14289: an mma.sync walk's dQ
    tile, an unrolled scan's carry from zeros, held no layout)."""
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
