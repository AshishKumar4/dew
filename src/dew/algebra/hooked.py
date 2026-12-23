"""A launch's pullback whose first result's consumers the algebra pass writes into the launch's own hook
(`dew.nn.derivatives.Realization.hooked`, `KernelGlue.hooked`): where the program lowers as rewritten, a
pullback span stating its call with a hook takes the entrywise equations of its first result's shape after it
(a norm's dx, the streams' cotangent sum and casts after it: the custom-call boundaries' largest row, each a
fusion of its own reading dx back) as that hook, applied before the launch stores its result, each value
they read beside dx a side of it by the dimensions of dx it spans (a broadcast's operand by its dimensions,
any other by its own, the unit dimensions either spreads over dx's dropped as the launch reads it), each
value they make that the program reads stored in its own dtype; the span's other results as its pullback
returns them. A rank-2 result the program lays as its rows' view (a reshape splitting its rows, its columns
kept: a decoder projection's flattened product read back as `[batch, sequence, hidden]`) is walked at either
layout, each side of the view laid by the result's rows (its row dimensions merged) and each value made in
the view returned so. A pullback a manual mesh's map runs on each device's rows (a
norm's reverse under fully sharded weights, `sharding.on_shards`) takes them so too, its map's own with the
hook, each side split as the dimensions of dx it spans are: a side of its rows' view handed the map in that
view, split as the view is however many of its row dimensions the map splits, and merged as the launch's
rows on each device's own; a value the map returns of dx before its view stored by the hook as well (the flat
result returned beside its view). Consumers reading dx through a call of the
identity (`derivatives.formed_together`'s reverse: a module's input cotangent leaving only with its
parameters' formed) take it so: what the hook makes past that call leaves the launch held as the call holds
dx. A hook the launch cannot lay keeps the program as written.

A side of a collapsed norm's reverse (a hyper-connection's, its cotangent `[..., parts, width]`) made by a
row-local region its hook alone reads (`parted.forming`: the write's mix transposed, each stream's residual
cotangent the comb's sum of the next streams' cotangents) is formed in the hook instead (`parted.prologue`,
the hook's sides the region's, each by the axes it follows), its value never written: the hook then runs once
a tile of the rows over every part (`_parted_hook`), as does one summing its cotangent over the parts or
along a row. Only a reverse whose span states it takes such a hook is offered one (`KernelGlue.hooked_parts`,
`_Reached.parts`); every other takes a part's tile alone.

A pullback span stating its call with its first operand formed in its pass (`Realization.formed`,
`KernelGlue.formed`: a collapsed norm's reverse reading the streams a recomputed write mixes again) takes
the row-local region making that operand where nothing else reads it (`parted.forming`: the write from the
streams it mixes, its comb, its post and the layer's output) as a program its launch runs on each tile of
their rows, the operand never written; with its hook too where both are."""

from __future__ import annotations

import functools
import math
import weakref
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax.extend import core as jcore
from jax.sharding import PartitionSpec

from dew.algebra import forms, parted, terms, views
from dew.algebra.fusion import LOWERED_AS_REWRITTEN, Index, Written, plain_call, spread_scalar, stages_bound
from dew.nn.derivative_kinds import KernelGlue, marked_call_p
from dew.nn.kernels.templates.placements import PLACEMENTS
from dew.nn.programs import entrywise, narrower, shape_of

LIVE = 3
"""The place among a pullback's arguments of its live leaves (`pulled(saved, operands, cotangent, live)`),
a static of its span (the binder's `nondiff_argnums`), which its call's layout reinserts."""


class _Side(NamedTuple):
    """A value a hook reads beside the launch's result: the program's value handed to the launch (`value`),
    the dimension of the result each of its dimensions spans (`spans`: None for a unit dimension spread over
    one of the result's that is not, which the launch is handed it without, a view), and the value the
    program's equations read (`read`: the broadcast's or the cast's result where `value` is its operand,
    else `value`; the hook casts a tile of `value` to its dtype)."""

    value: jcore.Var
    spans: tuple[int | None, ...]
    read: jcore.Var
    merged: tuple[int, int] | None = None
    """Where the value read beside the result's rows' view lays them (`_viewed`): the first of its dimensions
    spanning the view's rows and their count, which the launch is handed merged as the result's rows; its
    `spans` the merged value's."""
    in_view: tuple[int | None, ...] | None = None
    """Beside the result's rows' view, the dimension of the view each of the value's spans (None as in
    `spans`): how a manual mesh's map running the pullback splits it, handed in the view and merged on each
    device's own rows (`_held_call`); None beside the result itself."""

    @property
    def dims(self) -> tuple[int, ...]:
        """The dimensions of the result the side the launch reads spans, its spread unit ones dropped."""
        return tuple(dim for dim in self.spans if dim is not None)

    def laid(self, value):
        """`value` (this side's) as the launch reads it: its spread unit dimensions dropped."""
        spread = tuple(place for place, dim in enumerate(self.spans) if dim is None)
        return jax.lax.squeeze(value, spread) if spread else value


def admit(region: Written, held: set[int], base, found: list[Written]) -> bool:
    """Trace candidate `region` via `fusion._held_trace`; on admission, mark its places `held`, append to
    `found`, and return True, else return False on `KernelRefused`."""
    from dew.algebra import fusion
    from dew.nn.kernels.selection import KernelRefused

    try:
        fusion._held_trace(region, base)
    except KernelRefused:
        return False
    held.update(region.places)
    found.append(region)
    return True


def written(index: Index, held: set[int], base, *, products: bool = False) -> list[Written]:
    """Each pullback span of `index`'s body stating its call with a hook (`KernelGlue.hooked`), none of its
    equations `held`, its hooked result's consumers in its hook (`_hooked`), where the program lowers as
    rewritten (`LOWERED_AS_REWRITTEN`: the hook's call states no derivative of its own) and the launch lays
    the hook (`fusion._held_trace`): each operand's candidates in turn (`_hooked`'s, each operand's largest
    first), one the launch refuses (`KernelRefused`) passed for the next, the program kept as written where
    it refuses all; with `products`, only those forming a side of the hook (`_formed`) or the pullback's
    operand (`_operand`) from a product, which the pass takes before XLA's products (`xla_dots.written`, whose
    dot written to the value's dtype would leave the launch its result to read)."""
    from dew.algebra import fusion

    if not LOWERED_AS_REWRITTEN.get():
        return []
    found = []
    for place in range(len(index.jaxpr.eqns)):
        # Its sides formed in its hook where its launch lays that; else read as the program makes them.
        for forming in (True, False):
            for region in () if place in held else _hooked(index, place, held, forming=forming):
                if products and not any(index.jaxpr.eqns[at].primitive in fusion.PRODUCTS
                                        for at in region.places):
                    continue
                if admit(region, held, base, found):
                    break
    return found


def anchored(jaxpr: jcore.Jaxpr) -> bool:
    """Whether `jaxpr`'s body runs a pullback stating its call with a hook (`_reached`) where the program
    lowers as rewritten: a body the pass weighs though it binds no product (`fusion.fused_program`)."""
    return LOWERED_AS_REWRITTEN.get() and any(_reached(equation) for equation in jaxpr.eqns)


class _Reached(NamedTuple):
    """A pullback stating its call with a hook or a formed operand as an equation of a body runs it
    (`_reached`): the equation's hooked results in operand order (`firsts`: one for a single operand, every
    matrix for a pair or side-by-side product), its other results in their order (`rest`), the values the
    equation reads (`inputs`), its call (`call(chain, first, sides, outputs, formed, operand, *inputs, *side
    values, *formed sides' values, *operand's sides' values)`: the hook's outputs, then `rest`'s; `formed`
    the plan of the sides its hook forms, `_Parted`, None for none; `operand` its formed first operand's
    region, `parted.Forming`, which `inputs` then omit, None for none), what keys that call beside the
    region's structure (`identity`), whether it takes a hook (`hooked`), the value it may form in its pass
    (`formed`, its first operand, None for none) and whether its hook takes a scalar as a side of no
    dimension (`scalars`: its operand among `KernelGlue.hooked_scalars`), whether it takes every part of a
    collapsed cotangent's tile at once (`parts`: `KernelGlue.hooked_parts`); `viewed` where the call returns
    its rank-2 result through its rows' view (`views.row_view`: a projection's rows flattened in a manual
    mesh's map and laid back in it), its consumers that view's; `stores_first` where the call returns its
    result before that view too (or before a sum of `_passed`'s), which the hook then stores as the result
    itself, that return read from its store."""

    firsts: tuple[jcore.Var, ...]
    rest: tuple[jcore.Var, ...]
    inputs: tuple[jcore.Var, ...]
    call: Callable
    identity: Hashable
    hooked: bool = True
    formed: jcore.Var | None = None
    scalars: bool = False
    viewed: bool = False
    stores_first: bool = False
    matrix: bool = False
    parts: bool = False

    @property
    def first(self) -> jcore.Var:
        """The single hooked result (or the first of a co-hooked matrix group)."""
        return self.firsts[0]


def _reached(equation: jcore.JaxprEqn, *, mesh=None) -> tuple[_Reached, ...]:
    """`equation` as a pullback stating its call with a hook (`_Reached`), one for each live operand whose
    cotangent the hook may take (`KernelGlue.hooked_operands`), in their order: its span
    (`_spanned_pullback`), or a call whose body runs one (`_held_pullback`): a manual mesh's map running it on
    each device's rows (a norm's reverse, `sharding.on_shards`), its rule's glue around it (inheriting the
    enclosing map's `mesh` so unit-axis `psum_invariant` inside a bound rule's wrapper stays transparent);
    none otherwise."""
    from jax._src import shard_map

    from dew.algebra import fusion

    if equation.primitive is shard_map.shard_map_p:
        return _held_pullback(equation, equation.params["jaxpr"], mesh=equation.params["mesh"])
    if equation.primitive not in fusion._RULED:
        return ()
    found = _spanned_pullback(equation)
    kind = equation.params.get("kind")
    if found or (equation.primitive is marked_call_p and not isinstance(kind, KernelGlue)):
        return found
    body = fusion.called(equation)
    return () if body is None else _held_pullback(equation, body, mesh=mesh)


def _spanned_pullback(equation: jcore.JaxprEqn) -> tuple[_Reached, ...]:
    """`equation` as a pullback span stating its call with a hook: the span itself, or reached through its
    rule's own calls (`fusion._declared_launch`), over the operands it was declared over or those of them it
    still reads (`KernelGlue.read`), its result that is the cotangent of an operand its hook may take
    (`_operand_reached`, one for each), and the equation's operands its pruned span no longer reads (a rule's
    call around it hands it them) after them, which its call reads none of; none otherwise."""
    from dew.algebra import fusion

    found = fusion._declared_launch(equation)
    if found is None:
        return ()
    span, operands, places = found
    kind = span.params["kind"]
    if (not isinstance(kind, KernelGlue) or (kind.hooked is None and kind.formed is None)
            or kind.layout is None):
        return ()
    variables = tuple(var for var in operands if isinstance(var, jcore.Var))
    given = kind.given([forms.aval(var) for var in variables])
    if len(variables) != len(operands) or given is None:
        return ()
    statics = dict(kind.statics)
    if LIVE not in statics:
        raise ValueError("a hooked pullback's live leaves are its span's static argument (nondiff_argnums "
                         f"({LIVE},)), which its call's layout reinserts; its span holds them as an operand")
    kept = tuple(range(len(span.outvars))) if kind.kept is None else kind.kept
    placed = tuple((var, kept[place]) for var, place in zip(equation.outvars, places, strict=True))
    handed = set(variables)
    unread = tuple(dict.fromkeys(var for var in equation.invars
                                 if isinstance(var, jcore.Var) and var not in handed))
    live = statics[LIVE]
    if isinstance(live, tuple):
        surviving = sorted({slot for _, slot in placed})
        demanded: tuple[int, ...] | None = tuple(live[slot] for slot in surviving)
        if demanded != live:
            remap = {slot: index for index, slot in enumerate(surviving)}
            placed = tuple((var, remap[slot]) for var, slot in placed)
    else:
        demanded = None
    matrices = tuple(
        operand for operand in kind.hooked_operands
        if operand != 0 and (demanded is None or operand in demanded))
    groups: tuple[int | tuple[int, ...], ...] = (
        *((0,) if 0 in kind.hooked_operands else ()),
        *((matrices,) if len(matrices) > 1 else matrices),
    )
    override = demanded if demanded is not None and demanded != live else None
    return tuple(reached for operand in groups
                 if (reached := _operand_reached(kind, demanded, operand, placed, variables, given,
                                                 unread, override)) is not None)


def _operand_reached(kind: KernelGlue, live, operand: int | tuple[int, ...],
                     placed: Sequence[tuple[jcore.Var, int]], variables: tuple[jcore.Var, ...],
                     given: tuple[int, ...], unread: tuple[jcore.Var, ...],
                     override: tuple[int, ...] | None = None) -> _Reached | None:
    """A pullback span (`_spanned_pullback`) with a hook on the cotangent(s) of `operand` (one operand place
    or every matrix of a pair or side-by-side product), where every such operand is `live`: the pullback's
    results (`placed`, each beside its place among them) are its live operands' cotangents in order (a norm's
    reverse for its weight alone returns the weight's gradient first); its first operand formed in its pass
    where its launch forms that (`Realization.formed`) and the hook is on that operand's own cotangent. None
    where any operand of `operand` is not live, or a co-hooked group's matrices differ in dtype."""
    operands = (operand,) if isinstance(operand, int) else operand
    if len(operands) > 1 and kind.hooked is None:
        return None
    if live is not None and not (isinstance(live, tuple) and all(each in live for each in operands)):
        return None
    ats = tuple(each if live is None else live.index(each) for each in operands)
    firsts = []
    for at in ats:
        found = [var for var, place in placed if place == at]
        if len(found) != 1:
            return None
        firsts.append(found[0])
    if len(firsts) > 1 and len({forms.aval(var).dtype for var in firsts}) != 1:
        return None
    hooked_ats = set(ats)
    rest = tuple((var, place) for var, place in placed if place not in hooked_ats)
    formed = None if kind.formed is None or operand != 0 else _formed_place(kind)
    call = functools.partial(_call, kind, tuple(place for _, place in rest), given, len(unread), formed,
                             operand, ats, override)
    return _Reached(tuple(firsts), tuple(var for var, _ in rest), (*variables, *unread), call,
                    ("spanned", kind.hooked, kind.formed, given, operand, override), kind.hooked is not None,
                    variables[given.index(formed)] if formed in given else None,
                    isinstance(operand, int) and operand in kind.hooked_scalars, matrix=operand != 0,
                    parts=kind.hooked_parts and operand == 0)


def _formed_place(kind: KernelGlue) -> int | None:
    """The place among the arrays a pullback span was bound over of its first operand (`operands[0]` of
    `pulled(saved, operands, cotangent, live)`), read off its layout over those places; None where that
    operand is no one array of them."""
    from jax.custom_derivatives import CustomVJPPrimal

    if kind.layout is None:
        return None
    leaf = kind.layout(lambda saved, operands, *rest: operands[0], *range(len(kind.operands)))
    leaf = leaf.value if isinstance(leaf, CustomVJPPrimal) else leaf  # A forward's primal held so.
    return leaf if isinstance(leaf, int) else None


_FOUND: weakref.WeakKeyDictionary[
    jcore.Jaxpr, dict[tuple[tuple[str, int], ...] | None, tuple[tuple[int, tuple[_Reached, ...]], ...]]] = (
    weakref.WeakKeyDictionary())
"""Each call's body's hooked pullbacks (`_reached`) by place, keyed per enclosing mesh shape, found once a
body: the pass asks of every call it visits at every depth (`anchored`)."""


def _held_pullback(equation: jcore.JaxprEqn, body: jcore.Jaxpr, *, mesh=None) -> tuple[_Reached, ...]:
    """A call (`equation`, of `body`) whose body runs pullbacks stating their calls with hooks (`_reached`,
    at any depth of such calls), its first result one of the body's results and read by nothing else of it:
    the call's, its first the call's result of it and its call the body's own with the pullback's hook
    (`_held_call`), a manual mesh's map's on each device's rows, each side split as the result's
    dimensions it spans are; one for each of its pullback's (`_reached`), none otherwise (a protected span's
    body, a checkpoint's: never reached)."""
    mesh_key = None if mesh is None else tuple(mesh.shape.items())
    by_mesh = _FOUND.setdefault(body, {})
    found = by_mesh.get(mesh_key)
    if found is None:
        # A pullback whose results nothing of the body reads is none it runs (a transpose leaves its rule's
        # dead primal beside the pullback it reads).
        read = {var for each in (*(inner.invars for inner in body.eqns), body.outvars) for var in each
                if isinstance(var, jcore.Var)}
        found = by_mesh[mesh_key] = tuple(
            (place, reached) for place, inner in enumerate(body.eqns)
            if any(var in read for var in inner.outvars) and (reached := _reached(inner, mesh=mesh)))
    inputs = tuple(var for var in equation.invars if isinstance(var, jcore.Var))
    if body.constvars or len(inputs) != len(equation.invars):
        return ()
    # A shard map can contain several projections. Only a result that
    # travels unchanged to the caller can absorb an outer consumer.
    bindings = tuple(binding for place, reached in found for inner in reached
                     if (binding := _held_one(equation, body, place, inner, mesh=mesh)) is not None)
    separate = tuple(_held_results(equation, body, inputs, (binding,)) for binding in bindings)
    # One region owns the map. Independent bank gradients can leave it
    # through the same entrywise hook when their outer consumers agree.
    by_dtype = {}
    for binding in bindings:
        inner = binding.inner
        if inner.hooked and inner.matrix and not binding.viewed and not binding.stores_first:
            by_dtype.setdefault(forms.aval(inner.first).dtype, []).append(binding)
    shared = tuple(_held_results(equation, body, inputs, tuple(group)) for group in by_dtype.values()
                   if len(group) > 1 and len({part.place for part in group}) == len(group))
    return (*shared, *separate)


class _Binding(NamedTuple):
    """One nested producer and the paths of its gradients to the outer call."""
    place: int
    inner: _Reached
    paths: tuple
    outs: tuple[int, ...]
    viewed: bool
    stores_first: bool


def _held_one(equation: jcore.JaxprEqn, body: jcore.Jaxpr, place: int, inner: _Reached,
              *, mesh=None) -> _Binding | None:
    """`_held_pullback`'s call of `body` with its pullback at `place` (`inner`) hooked, None where any of
    that pullback's hooked results leaves the body other than as one of its results, read by nothing else of
    it."""
    together = len(inner.firsts) > 1
    paths: list[tuple[tuple[jcore.JaxprEqn, int], ...]] = []
    outs: list[int] = []
    stores_first = inner.stores_first
    viewed = inner.viewed
    for first in inner.firsts:
        passed = _passed(equation, body, first, mesh=mesh)
        if passed is None:
            return None
        path, last = passed
        if together and any(step.primitive is jax.lax.reshape_p for step, _ in path):
            return None
        out = [index for index, var in enumerate(body.outvars) if var is last]
        if len(out) != 1 or any(last in each.invars for each in body.eqns):
            return None
        earlier = (first, *(step.outvars[slot] for step, slot in path[:-1])) if path else ()
        if together and any(var in body.outvars for var in earlier):
            return None
        viewed = viewed or any(step.primitive is jax.lax.reshape_p for step, _ in path)
        stores_first = stores_first or any(var in body.outvars for var in earlier)
        paths.append(path)
        outs.append(out[0])
    if len(set(outs)) != len(outs):
        return None
    return _Binding(place, inner, tuple(paths), tuple(outs), viewed, stores_first)


def _held_results(equation, body, inputs, bindings: tuple[_Binding, ...]) -> _Reached:
    outs = tuple(out for binding in bindings for out in binding.outs)
    out_set = set(outs)
    rest = tuple(var for index, var in enumerate(equation.outvars) if index not in out_set)
    first = bindings[0]
    formed = None if len(outs) > 1 else _formed_at(equation, body, first.place, first.inner.formed)
    call = functools.partial(_held_call, equation, body, bindings, outs, formed)
    identity = ("held", tuple((b.place, b.inner.identity, b.outs) for b in bindings), formed,
                first.stores_first)
    return _Reached(tuple(equation.outvars[out] for out in outs), rest, inputs, call, identity,
                    first.inner.hooked, None if formed is None else inputs[formed], first.inner.scalars,
                    first.viewed, first.stores_first, first.inner.matrix, first.inner.parts)


def _formed_at(equation: jcore.JaxprEqn, body: jcore.Jaxpr, place: int,
               formed: jcore.Var | None) -> int | None:
    """The place among the call's operands (`equation`'s, of `body`) of the pullback's at `place` its launch
    may form (`formed`): one of the body's operands, read by that pullback alone, and of a manual mesh's map
    split along its rows alone (`[*rows, parts, columns]`), each device forming its own; None otherwise."""
    from jax._src import shard_map

    from dew.nn.sharding import spec_partitions

    if formed is None or body.invars.count(formed) != 1 or formed in body.outvars:
        return None
    if any(formed in each.invars for at, each in enumerate(body.eqns) if at != place):
        return None
    at = body.invars.index(formed)
    past = (spec_partitions(equation.params["in_specs"][at])[len(shape_of(formed)) - 2:]
            if equation.primitive is shard_map.shard_map_p else ())
    return None if any(entry is not None for entry in past) else at


def _passed(equation: jcore.JaxprEqn, body: jcore.Jaxpr, first: jcore.Var, *, mesh=None
            ) -> tuple[tuple[tuple[jcore.JaxprEqn, int], ...], jcore.Var] | None:
    """The equations of `body` (`equation`'s) carrying the pullback's `first` result on unchanged to the
    value they end in, each `(equation, slot)` its one reader: a sum over a manual mesh's axes that hold one
    device each (a replicated operand's cotangent summed over the map's unsplit axes, `pvary`'s transpose,
    possibly batched over several replicated cotangents in one equation), an optimization
    barrier holding the cotangents together, or once its rows' view
    (`views.row_view`: a projection's rows flattened in the map laid back), the value itself (the body may
    return any of them besides, `_Reached.stores_first`); None where another equation reads it."""
    from jax._src import shard_map
    from jax._src.lax import parallel

    active_mesh = equation.params["mesh"] if equation.primitive is shard_map.shard_map_p else mesh
    sums = (jax.lax.psum_p, parallel.psum_invariant_p)
    path: list[tuple[jcore.JaxprEqn, int]] = []
    current, viewed = first, False
    while (readers := [each for each in body.eqns if current in each.invars]):
        reader = readers[0]
        if len(readers) != 1 or reader.invars.count(current) != 1:
            return None
        slot = reader.invars.index(current)
        if not viewed and reader.primitive is jax.lax.reshape_p:
            if views.row_view(reader, shape_of(current)) is None:
                return None
            viewed = True
        elif reader.primitive is not jax.lax.optimization_barrier_p and (
                active_mesh is None or reader.primitive not in sums or not all(
                    isinstance(axis, str) and active_mesh.shape[axis] == 1
                    for axis in reader.params["axes"])):
            return None
        path.append((reader, slot))
        current = reader.outvars[slot]
    return tuple(path), current


class _Step(NamedTuple):
    """An equation of a hooked region's chain as its walk (`_hooked`) found it, which its writing
    (`_region`) takes as found, never reading it again: its place, the sides it reads (`_Side`), and whether
    it lays the result's rows' view (`view`, `views.row_view`) or is a call of the identity the consumers
    read the result through (`fence`, `views.fence`); a consumer of the hook otherwise."""

    at: int
    sides: tuple[_Side, ...] = ()
    view: bool = False
    fence: views.Fence | None = None


def _hooked(index: Index, place: int, held: set[int], *, forming: bool) -> Iterator[Written]:
    """Each region of the pullback at `place` (`_reached`), for each operand its hook may take in their order,
    the largest first, and its hooked result's consumers (`written`, which admits the first its launch lays):
    each equation after it, entrywise, of that result's shape or of its rows' one view (`views.row_view`, the
    reshape laying it so among them, and a call of the identity they read it through, `views.fence`, each
    its `_Step`), reading it or a value the region made and otherwise a literal, a value of its shape or a
    broadcast of a lower one (`_Side`), as many of them in order as the region can be written before any
    reader of what it makes outside it (`_region`: a later consumer's side made from the pullback's other
    results waits for them); with `forming`, only where a side of them its hook forms (`_formed`); and the
    region making its first operand where its launch forms that (`_operand`), then none of them where none
    is."""
    for pullback in _reached(index.jaxpr.eqns[place]):
        if len(pullback.firsts) > 1:
            if not forming:
                yield from _hooked_together(index, place, pullback, held)
        else:
            yield from _hooked_on(index, place, pullback, held, forming=forming)


class _PlannedChain(NamedTuple):
    """Per-result chain planned through `_replay_chain` before comparison and shared scheduling."""

    hooked: tuple[jcore.JaxprEqn, ...]
    kept: tuple[jcore.Var, ...]
    stored: tuple[jcore.Var, ...]
    laying: jcore.JaxprEqn | None
    tie: views.Fence | None
    viewed: dict[jcore.Var, jcore.Var]
    fenced: set[jcore.Var]
    made: set[jcore.Var]


def _discover_chain(index: Index, place: int, first: jcore.Var, others: set[jcore.Var], held: set[int], *,
                    viewed: bool, scalars: bool, allow_sides: bool = True, allow_views: bool = True,
                    allow_sums: bool = True
                    ) -> tuple[list[_Step], tuple[int, ...], tuple[int, ...] | None]:
    """Walk equations after `place` that consume `first` (optionally through a row view or one identity fence)
    using the canonical `_taken` admission rule shared across single-result and co-hooked matrix chains."""
    jaxpr = index.jaxpr
    shape, view = shape_of(first), None
    if viewed:
        # The call laid its rank-2 result as its rows' view itself: the consumers its view's.
        view, shape = shape, (math.prod(shape[:-1]), shape[-1])
    blocked = set(others)
    made, chain, tie = {first}, [], None
    for at in range(place + 1, len(jaxpr.eqns)):
        equation = jaxpr.eqns[at]
        if at in held or not any(isinstance(var, jcore.Var) and var in made for var in equation.invars):
            continue
        if allow_sums and _summed(equation, shape) is not None and equation.invars[0] in made:
            # A sum along a row of a value it makes (the write's reverse: its output's cotangent over the
            # parts, its weights' along the columns): an output of the hook, read by nothing past it.
            chain.append(_Step(at))
            continue
        if allow_views and equation.primitive is jax.lax.reshape_p:
            laid_out = views.row_view(equation, shape)
            if laid_out is not None and view in (None, laid_out):
                view = laid_out
                chain.append(_Step(at, view=True))
                made.update(equation.outvars)
            continue
        if (fence := views.fence(equation)) is not None:
            passed = set(fence.passing(made))
            if tie is None and passed:
                tie = fence
                chain.append(_Step(at, fence=fence))
                made.update(passed)
                blocked.update(var for var in equation.outvars if var not in passed)
            continue
        out = shape_of(equation.outvars[0]) if equation.outvars else None
        if out is None or out not in (shape, view):
            continue
        laid = _taken(index, equation, made, blocked, out, shape, held, scalars=scalars,
                      allow_sides=allow_sides)
        if laid is None:
            continue
        chain.append(_Step(at, laid))
        made.update(equation.outvars)
    return chain, shape, view


def _replay_chain(index: Index, first: jcore.Var, chain: Sequence[_Step], place_set: set[int], *,
                  stores_first: bool = False) -> _PlannedChain:
    """Resolve views, identity fences, escaping outputs, and stored hook targets for one result's `chain`."""
    jaxpr = index.jaxpr
    made = {first}
    own_vars: list[jcore.Var] = [first]
    viewed: dict[jcore.Var, jcore.Var] = {}
    hooked: list[jcore.JaxprEqn] = []
    laying: jcore.JaxprEqn | None = None
    tie: views.Fence | None = None
    fenced: set[jcore.Var] = set()
    for step in chain:
        equation = jaxpr.eqns[step.at]
        invars = [viewed.get(var, var) if isinstance(var, jcore.Var) else var for var in equation.invars]
        if any(isinstance(var, jcore.Var) and var in fenced for var in equation.invars):
            fenced.update(equation.outvars)
        if step.view:
            if isinstance(source := invars[0], jcore.Var):
                viewed[equation.outvars[0]] = source
            laying = equation
            made.update(equation.outvars)
            own_vars.extend(equation.outvars)
        elif step.fence is not None:
            tie = step.fence
            passed = tie.passing(made)
            viewed.update((var, given) for var, source in passed.items()
                          if isinstance(given := invars[source], jcore.Var))
            fenced.update(var for var in passed if tie.fenced_at(var))
            made.update(passed)
            own_vars.extend(passed)
        else:
            hooked.append(equation.replace(invars=invars))
            made.update(equation.outvars)
            own_vars.extend(equation.outvars)
    kept = tuple(var for var in own_vars
                 if var in index.escaping or not index.readers.get(var, set()) <= place_set
                 or (var is first and stores_first))
    stored = tuple(viewed.get(var, var) for var in kept)
    return _PlannedChain(tuple(hooked), kept, stored, laying, tie, viewed, fenced, made)


def _partial_gradient(index: Index, var: jcore.Var) -> bool:
    """Keep contributions to a later gradient sum or reduce-scatter compact.
    An all-reduce retains the full output shape. Its local cast can run in
    the store, as can the shared prefix of independent optimizer updates."""
    from jax._src import ad_util, shard_map
    from jax.extend.core import primitives

    from dew.mesh import spec_axes
    from dew.nn.programs import read_by

    pending = [var]
    while pending:
        value = pending.pop()
        if value in index.escaping:
            continue
        for at in index.readers.get(value, ()):
            reader = index.jaxpr.eqns[at]
            if reader.primitive is ad_util.add_jaxvals_p:
                return True
            if (reader.primitive is primitives.reduce_scatter_p
                    and forms.aval(reader.outvars[0]).size < forms.aval(value).size):
                return True
            if reader.primitive in PLACEMENTS or reader.primitive is jax.lax.optimization_barrier_p:
                pending.extend(out for source, out in zip(reader.invars, reader.outvars, strict=True)
                               if source is value)
            elif reader.primitive is shard_map.shard_map_p:
                axes = forms.aval(value).sharding.spec.unreduced
                body = reader.params["jaxpr"]
                scattered = [out for out, spec in zip(body.outvars, reader.params["out_specs"], strict=True)
                             if axes & spec_axes(spec)]
                if scattered:
                    used = read_by(body, scattered)
                    if any(outer is value and inner in used
                           for outer, inner in zip(reader.invars, body.invars, strict=True)):
                        return True
    return False


def _finish_region(index: Index, place: int, pullback: _Reached, places: tuple[int, ...],
                   base_inputs: tuple[jcore.Var, ...], bounded_base: tuple[jcore.Var, ...],
                   kept: tuple[jcore.Var, ...], tie: views.Fence | None,
                   viewed_all: Mapping[jcore.Var, jcore.Var], fenced_all: set[jcore.Var],
                   made_all: set[jcore.Var], call: Callable, sided_key: tuple,
                   formed_key: tuple) -> Written | None:
    """Shared fence splice, acyclicity scheduling, barrier wrapping, and `Written` construction."""
    place_set = set(places)
    if pullback.matrix and any(narrower(forms.aval(pullback.first).dtype, forms.aval(var).dtype)
                               and _partial_gradient(index, var) for var in kept):
        return None
    tied = (() if tie is None else tuple(
        var for var in tie.equation.outvars
        if var not in viewed_all
        and (var in index.escaping or not index.readers.get(var, set()) <= place_set)))
    # The barrier's every operand the region makes none of, read or not, as the call fences them all.
    fence = () if tie is None else tuple(
        barred for pos in tie.held
        if not (isinstance(barred := tie.equation.invars[pos], jcore.Var) and barred in made_all))
    operands = () if tie is None else tuple(tie.operand(var) for var in tied)
    extra = tuple(dict.fromkeys(var for var in (*fence, *operands)
                                if isinstance(var, jcore.Var) and var not in pullback.rest))
    inputs = (*base_inputs, *extra)
    outputs_all = (*kept, *tied, *pullback.rest)
    produced = {var for at in places for var in index.jaxpr.eqns[at].outvars}
    readers = [reader for var in outputs_all for reader in index.readers.get(var, ())
               if reader not in place_set]
    at_place = max([place, *(index.producer[var] + 1 for var in inputs if var in index.producer)])
    if not kept or any(reader < at_place for reader in readers) or any(var in produced for var in inputs):
        return None
    if tie is not None:
        call = functools.partial(
            _formed_after, call, pullback.rest, extra, len(kept),
            tuple(pos for pos, var in enumerate(kept) if var in fenced_all), fence,
            tuple((tie.operand(var), tie.fenced_at(var)) for var in tied))
    bounded = (*bounded_base, *extra)
    key = ("hooked", pullback.identity, sided_key, formed_key, index.structure(bounded, places, outputs_all))
    return Written(places, inputs, outputs_all, at_place, call, key)


def _trim_fence(jaxpr: jcore.Jaxpr, steps: Sequence[_Step]) -> tuple[_Step, ...]:
    """Keep a fence step only when a later consumer in `steps` reads one of its outputs."""
    consumers = [step for step in steps if step.fence is None]
    out_vars = {var for step in consumers for var in jaxpr.eqns[step.at].invars if isinstance(var, jcore.Var)}
    return tuple(step for step in steps
                 if step.fence is None or any(var in out_vars for var in step.fence.equation.outvars))


def _hooked_together(index: Index, place: int, pullback: _Reached, held: set[int]) -> Iterator[Written]:
    """`_hooked`'s regions of a pair or side-by-side product's live matrices at `place` with one side-free
    entrywise hook (`ColumnLocal`), discovered and planned through the shared per-result chain walker and
    compared only after planning."""
    if not pullback.hooked:
        return
    firsts = pullback.firsts
    chains: list[list[_Step]] = []
    consumer_counts: list[int] = []
    for m, first in enumerate(firsts):
        others = set(pullback.rest) | {other for j, other in enumerate(firsts) if j != m}
        chain, _, _ = _discover_chain(index, place, first, others, held, viewed=False, scalars=False,
                                      allow_sides=False, allow_views=False, allow_sums=False)
        chains.append(chain)
        consumer_counts.append(sum(1 for step in chain if step.fence is None))
    shortest = min(consumer_counts)
    for count in range(shortest, 0, -1):
        slices = []
        for chain in chains:
            taken: list[_Step] = []
            seen = 0
            for step in chain:
                if step.fence is None:
                    if seen == count:
                        break
                    seen += 1
                taken.append(step)
            slices.append(_trim_fence(index.jaxpr, taken))
        region = _region_together(index, place, pullback, tuple(slices))
        if region is not None:
            yield region


def _region_together(index: Index, place: int, pullback: _Reached,
                     slices: tuple[tuple[_Step, ...], ...]) -> Written | None:
    """Plan each matrix's chain via `_replay_chain`, verify identical post-plan semantics and shared fence,
    and schedule through `_finish_region`."""
    firsts = pullback.firsts
    places = tuple(sorted({place, *(step.at for steps in slices for step in steps)}))
    place_set = set(places)
    planned = tuple(_replay_chain(index, first, steps, place_set)
                    for first, steps in zip(firsts, slices, strict=True))
    ties = [each.tie for each in planned if each.tie is not None]
    if len({tie.equation for tie in ties}) > 1:
        return None
    tie = ties[0] if ties else None
    if any(not each.hooked or len(each.kept) != 1 or each.stored[0] is first
           for first, each in zip(firsts, planned, strict=True)):
        return None
    kept = tuple(each.kept[0] for each in planned)
    if len({forms.aval(var).dtype for var in kept}) != 1:
        return None
    first_cell = _cell_program(firsts[0], planned[0].hooked, planned[0].stored[0])
    if first_cell is None:
        return None
    for first, each in zip(firsts[1:], planned[1:], strict=True):
        other = _cell_program(first, each.hooked, each.stored[0])
        if other is None or not terms.same_closed_program(first_cell, other):
            return None
    viewed_all: dict[jcore.Var, jcore.Var] = {}
    fenced_all: set[jcore.Var] = set()
    made_all: set[jcore.Var] = set()
    for each in planned:
        viewed_all.update(each.viewed)
        fenced_all.update(each.fenced)
        made_all.update(each.made)
    call = functools.partial(pullback.call, planned[0].hooked, firsts[0], (), (planned[0].stored[0],),
                             None, None)
    return _finish_region(index, place, pullback, places, pullback.inputs, pullback.inputs, kept, tie,
                          viewed_all, fenced_all, made_all, call, (), ())


def _cell_program(first: jcore.Var, equations: Sequence[jcore.JaxprEqn],
                  output: jcore.Var) -> jcore.Jaxpr | None:
    """Normalize a planned side-free plain entrywise chain into a 1x1 cell `Jaxpr` via
    `stages_bound`, preserving equation context (`xla_metadata`, compute configs); None if any equation is
    dead."""
    needed = {output}
    for equation in reversed(equations):
        if not any(var in needed for var in equation.outvars):
            return None
        needed.update(var for var in equation.invars if isinstance(var, jcore.Var))
    cell = jax.ShapeDtypeStruct((1, 1), forms.aval(first).dtype)
    return jax.make_jaxpr(lambda x: stages_bound(equations, {first: x}, (1, 1))[output])(cell)


def _hooked_on(index: Index, place: int, pullback: _Reached, held: set[int], *,
               forming: bool) -> Iterator[Written]:
    """`_hooked`'s regions of the pullback at `place` with its hook on `pullback`'s result: its consumers as
    many as a region takes, then fewer (a launch storing one result takes a moment's update alone where the
    step also returns the weight it updates). A hook forming its sides or summing along a row takes every part
    at once (`_parted_hook`), which only a pullback taking such a hook is offered (`_Reached.parts`)."""
    if forming and not pullback.parts:
        return
    jaxpr = index.jaxpr
    if pullback.hooked:
        chain, shape, view = _discover_chain(index, place, pullback.first, set(pullback.rest), held,
                                             viewed=pullback.viewed, scalars=pullback.scalars,
                                             allow_sums=pullback.parts)
    else:
        chain = []
        shape = shape_of(pullback.first)
        view = shape if pullback.viewed else None
        if pullback.viewed:
            shape = (math.prod(shape[:-1]), shape[-1])
    operand = _operand(index, place, pullback, held)
    # Its first operand formed in its pass where its launch can (`_operand`), else read; its consumers as
    # many as the region takes, none where it forms its operand alone.
    for count in range(len(chain), -1 if operand is not None else 0, -1):
        formed = _formed(index, place, pullback, chain[:count], held) if forming and count else None
        # A sum along a row the named hook alone takes, every part's tile at once (`_parted_hook`).
        if (forming and formed is None) or (formed is None and _sums(jaxpr, chain[:count], shape)):
            continue
        taken = chain[:count] if formed is not None else _lifted(index, chain[:count], held, shape, view,
                                                                 pullback)
        for each in dict.fromkeys((operand, None) if count else (operand,)):
            if (region := _region(index, place, pullback, taken, formed, each)) is not None:
                yield region


def _taken(index: Index, equation: jcore.JaxprEqn, made: set[jcore.Var], others: set[jcore.Var],
           out: tuple[int, ...], shape: tuple[int, ...], held: set[int], *, scalars: bool,
           allow_sides: bool = True) -> tuple[_Side, ...] | None:
    """The sides of `equation`, reading values a hook `made`, where the hook takes it (`_discover_chain`): of
    no effect and of the shape `out` (the result's `shape` or its rows' view), plain entrywise (`_plain` and
    `forms.one_mesh`, so no XLA metadata or compute placement is dropped) or a plain call of an entrywise
    body laying its scalars over the values it reads (`_spreads`: JAX's `where`), every other value it reads
    a side (`_side`, refused when `not allow_sides`): as the launch reads it (a cast's or a broadcast's
    operand), none of what the region makes nor of the pullback's `others`, so a consumer reading another of
    its launch's outputs stays outside it; None where the hook cannot take it."""
    from dew.algebra.fusion import _plain

    if (equation.effects or any(shape_of(var) != out for var in equation.outvars)
            or not ((entrywise(equation.primitive) and _plain(equation) and forms.one_mesh(equation))
                    or _spreads(equation))):
        return None
    sides = []
    for var in equation.invars:
        if not isinstance(var, jcore.Var) or var in made:
            continue
        if not allow_sides:
            return None
        side = None if var in others else _side(index, var, out, shape, held, scalars=scalars)
        if side is None or side.value in made or side.value in others:
            return None
        sides.append(side)
    return tuple(sides)


def _spreads(equation: jcore.JaxprEqn) -> bool:
    """Whether `equation` calls a body a launch runs over its tiles (`fusion.plain_call`) whose every equation
    is entrywise or lays a scalar over the values it reads (`fusion.spread_scalar`: `jnp.where`'s condition),
    which `fusion.stages_bound` binds on a tile."""
    body = plain_call(equation)
    return body is not None and all((entrywise(inner.primitive) and not inner.effects) or spread_scalar(inner)
                                    for inner in body.eqns)


def _lifted(index: Index, chain: Sequence[_Step], held: set[int], shape: tuple[int, ...],
            view: tuple[int, ...] | None, pullback: _Reached) -> list[_Step]:
    """`chain` with each equation making one of its consumers' sides that the hook takes (`_taken`), its
    values read by the hook alone, taken into it in its place, its own sides the hook's in that side's stead
    (a gradient's sum of another launch's casts, a moment's decay of its state): the hook computes it from
    what it reads, never written for it to read back. A side's maker's sides the result's whole shape or
    scalars: a side spanning some of its dimensions alone is one the launch lays as the program broadcast
    it, which only the chain's own reads take."""
    taken = {step.at: step for step in chain}
    others = set(pullback.rest)
    grown = True
    while grown:
        grown = False
        made = {var for at in taken for var in index.jaxpr.eqns[at].outvars} | {pullback.first}
        for side in {side for step in taken.values() for side in step.sides if side.value is side.read}:
            producer = index.producer.get(side.read)
            if producer is None or producer in taken or producer in held:
                continue
            equation = index.jaxpr.eqns[producer]
            out = shape_of(equation.outvars[0]) if equation.outvars else None
            if out is None or out not in (shape, view):
                continue
            readers = {reader for var in equation.outvars for reader in index.readers.get(var, ())}
            laid = _taken(index, equation, made, others, out, shape, held, scalars=pullback.scalars)
            if (laid is None or not readers <= taken.keys()
                    or any(var in index.escaping for var in equation.outvars)
                    or any(side.dims not in {(), tuple(range(len(out)))} for side in laid)):
                continue
            taken[producer] = _Step(producer, laid)
            grown = True
    made = {var for at in taken for var in index.jaxpr.eqns[at].outvars}
    return [step._replace(sides=tuple(side for side in step.sides if side.read not in made))
            for _, step in sorted(taken.items())]


def _summed(equation: jcore.JaxprEqn, shape: tuple[int, ...]):
    """How `equation` sums a collapsed cotangent's value (`[*rows, parts, columns]`, of `shape`) along a
    row: `formed_rows.Row` over its parts, `formed_rows.RowSums` along its columns, as the launch stores such
    a hook output; None for any other equation."""
    if (equation.primitive is not jax.lax.reduce_sum_p or len(shape) < 3 or not equation.invars
            or shape_of(equation.invars[0]) != shape):
        return None
    from dew.nn.kernels import formed_rows

    axes = tuple(equation.params["axes"])
    return {(len(shape) - 2,): formed_rows.Row, (len(shape) - 1,): formed_rows.RowSums}.get(axes)


def _sums(jaxpr: jcore.Jaxpr, chain: Sequence[_Step], shape: tuple[int, ...]) -> bool:
    """Whether `chain` holds a sum along a row (`_summed`)."""
    return any(_summed(jaxpr.eqns[step.at], shape) is not None for step in chain)


def _operand(index: Index, place: int, pullback: _Reached, held: set[int]) -> parted.Forming | None:
    """The region making the first operand (`[*rows, parts, columns]`) of the pullback at `place` its launch
    forms in its pass (`_Reached.formed`, `parted.forming`: read by the pullback alone), None where it forms
    none."""
    formed = pullback.formed
    if formed is None or len(shape := shape_of(formed)) < 3:
        return None
    parts, columns = shape[-2:]
    return parted.forming(index, formed, {place}, len(shape) - 2, parts, columns, held)


def _region(index: Index, place: int, pullback: _Reached, chain: Sequence[_Step], formed: _Parted | None,
            operand: parted.Forming | None) -> Written | None:
    """The pullback at `place` with the consumers `chain` (each step as `_discover_chain` found it) in its
    hook, the regions forming the sides `formed` plans (`_Parted`) in it too, and `operand`'s making its
    first operand (None for none), planned through `_replay_chain` and scheduled through `_finish_region`."""
    first = pullback.first
    forming = () if formed is None else formed.formed
    owned = () if operand is None else operand.places
    places = tuple(sorted({place, *(step.at for step in chain),
                           *(at for each in forming for at in each.places), *owned}))
    planned = _replay_chain(index, first, chain, set(places), stores_first=pullback.stores_first)
    if not planned.hooked and (operand is None or chain):
        # Only a view or a call of the identity after it: no consumer for the hook to take, and a map's body
        # so written would hide its pullback from the walk past the map (`_held_pullback`). A launch forming
        # its operand alone takes none.
        return None
    sided = (tuple({side.read: side for step in chain for side in step.sides}.values()) if formed is None
             else tuple(side for side, _ in formed.named))
    leaves = (*(var for each in forming for var in each.sides), *(() if operand is None else operand.sides))
    read = tuple(var for var in pullback.inputs if operand is None or var is not pullback.formed)
    base_inputs = (*read, *(side.value for side in sided), *leaves)
    bounded_base = (*read, *(side.read for side in sided), *leaves)
    laid = tuple(None if planned.laying is None or shape_of(var) == shape_of(first) else planned.laying
                 for var in planned.kept)
    # A held call's map merges its sides of the rows' view itself, on each device's own rows (`_held_call`).
    merged = tuple(None if pullback.viewed else side.merged for side in sided)
    call = functools.partial(_viewed, functools.partial(pullback.call, planned.hooked, first, sided,
                                                        planned.stored, formed, operand),
                             len(read), merged, laid)
    sided_key = tuple((forms.aval(side.value), side.spans, side.merged) for side in sided)
    formed_key = tuple((places.index(index.producer[each.read]), each.rows)
                       for each in (*forming, *(() if operand is None else (operand,))))
    return _finish_region(index, place, pullback, places, base_inputs, bounded_base, planned.kept,
                          planned.tie, planned.viewed, planned.fenced, planned.made, call, sided_key,
                          formed_key)

def _formed_after(call: Callable, rest: Sequence[jcore.Var], extra: Sequence[jcore.Var], kept: int,
                  held: Sequence[int], fence: Sequence, tied: Sequence[tuple], *values):
    """`call` (a region's, `_viewed`) over `values`, the `extra` operands of the call of the identity its
    consumers read the result through (`views.fence`) last and none of its: its `kept` stored results, those
    at `held` (made of what the call fenced) leaving through one barrier with every other operand it fenced
    (`fence`: each one of `extra`, one of the pullback's other results `rest`, or a literal), as the call's
    barrier holds them, whatever their dtypes (`jax.lax.optimization_barrier`, the call's own); then that
    call's other results (`tied`: each its operand, fenced or as it is), then the pullback's."""
    count = len(values) - len(extra)
    made = call(*values[:count])
    known = dict(zip(extra, values[count:], strict=True)) | dict(zip(rest, made[kept:], strict=True))

    def value_of(atom):
        return atom.val if isinstance(atom, jcore.Literal) else known[atom]

    fenced = jax.lax.optimization_barrier((*(made[place] for place in held), *map(value_of, fence)))
    through, fenced = fenced[:len(held)], fenced[len(held):]
    stored = list(made[:kept])
    for place, value in zip(held, through, strict=True):
        stored[place] = value
    leaving = dict(zip(map(id, fence), fenced, strict=True))
    return (*stored, *(leaving[id(atom)] if fenced_at else value_of(atom) for atom, fenced_at in tied),
            *made[kept:])


def _viewed(call: Callable, start: int, merged: Sequence[tuple[int, int] | None],
            laid: Sequence[jcore.JaxprEqn | None], *values):
    """`call` (a region's pullback with its hook) over `values`, its sides from `start` on, each side laying
    the result's rows' view (`_Side.merged`) handed them merged; its first `laid`'s count of results, which
    its launch stores as the result's rows, each of the view laid as the program's reshape lays it."""
    end = start + len(merged)
    sides = tuple(value if merge is None else _merged(value, *merge)
                  for value, merge in zip(values[start:end], merged, strict=True))
    made = call(*values[:start], *sides, *values[end:])
    return (*(each if laying is None else stages_bound([laying], {laying.invars[0]: each})[laying.outvars[0]]
              for each, laying in zip(made, laid, strict=False)), *made[len(laid):])


def _merged(value, start: int, count: int):
    """`value` with its `count` dimensions from `start` merged into one."""
    shape = value.shape
    return jax.lax.reshape(value, (*shape[:start], math.prod(shape[start:start + count]),
                                   *shape[start + count:]))


class _Parted(NamedTuple):
    """A hook with sides formed in it (`_formed`): the regions forming them (`formed`) and each other side
    of the hook beside the axes it follows by name (`named`, `_named`'s), in the order the hook reads them."""

    formed: tuple[parted.Forming, ...]
    named: tuple[tuple[_Side, tuple[str, ...]], ...]


def _formed(index: Index, place: int, pullback: _Reached, chain: Sequence[_Step], held: set[int]
            ) -> _Parted | None:
    """The sides of `chain`'s hook on the pullback at `place` its launch forms in it: each of the cotangent's
    whole shape (`[*rows, parts, columns]`, parts and columns apart) made by a region of equations `parted`
    binds (`parted.unrolls`) whose values the chain alone reads, the region's own sides each led by the rows
    and holding a row's parts, a pair of them, its columns or nothing (`parted.ROLES`), and each other side
    of the chain following such axes too (`_named`), their plan (`_Parted`); None where any of that fails."""
    shape = shape_of(pullback.first)
    if len(shape) < 3 or shape[-2] in (1, shape[-1]):
        return None
    rows, (parts, columns) = len(shape) - 2, shape[-2:]
    readers = {step.at for step in chain}
    sides = {side.read: side for step in chain for side in step.sides}
    pulled = {pullback.first, *pullback.rest}
    # A side spanning the cotangent whole, as the program reads it (its value or the cast's operand the launch
    # would read, `_side`): the region making what the chain reads formed in its place.
    whole = tuple(range(len(shape)))
    plain = [side.read for side in sides.values() if side.spans == whole and shape_of(side.read) == shape]
    found = tuple(forming for read in plain
                  if (forming := parted.forming(index, read, readers, rows, parts, columns, held, pulled)))
    made, named = {forming.read for forming in found}, []
    for side in sides.values():
        if side.read not in made:
            if (axes := _named(side, rows)) is None:
                return None
            named.append((side, axes))
    return _Parted(found, tuple(named)) if found or _sums(index.jaxpr, chain, shape) else None


def _named(side: _Side, rows: int) -> tuple[str, ...] | None:
    """The axes a side of a collapsed cotangent's hook follows by name (`parted.ROLES`'): the rows' every
    dimension, then the parts', the columns' or both; None where it spans another set (not every row)."""
    held = {tuple(range(rows)): (), (*range(rows), rows): (parted.PARTS,),
            (*range(rows), rows + 1): (parted.COLUMNS,), (*range(rows), rows, rows + 1): (parted.PARTS,
                                                                                         parted.COLUMNS)}
    roles = held.get(side.dims)
    return None if roles is None else parted.ROLES[roles]


def _side(index: Index, var: jcore.Var, shape: tuple[int, ...], own: tuple[int, ...], claimed: set[int],
          *, scalars: bool = False) -> _Side | None:
    """`var`, a value a consumer of a pullback's result reads beside it, as a side of the hook (`_Side`): a
    broadcast's operand by the dimensions of the result it spans, any other value by its own dimensions,
    either one's unit dimensions a consumer spreads over the result's dropped as the launch reads it (a gate's
    `[t, h, 1]`, however laid out, read as `[t, h]`); a scalar, or a broadcast of one, the scalar itself where
    the launch takes one (`scalars`: a side of no dimension, a call laying it as `jnp.where` does its
    condition), else a broadcast of one by its result. A cast's operand in the cast's place, which the hook
    casts a tile at a time (`_call`): a value the program widens for the consumers alone (a bf16 residual
    summed in fp32) read as it is, never written widened. Beside the result's rows' view (`shape`, not the
    result's `own`), the dimensions of the view's rows it spans merged as the result's rows (`_Side.merged`).
    None where `var` spreads over `shape` by no unit dimensions alone, or spans some of a view's rows and not
    the others."""
    held = shape_of(var)
    if not held and scalars:
        return _Side(var, (), var)
    if len(held) != len(shape) or any(size not in {1, whole}
                                      for size, whole in zip(held, shape, strict=True)):
        return None
    cast = _made_by(index, var, jax.lax.convert_element_type_p, claimed)
    source = var if cast is None or cast.params.get("sharding") is not None or not isinstance(
        cast.invars[0], jcore.Var) else cast.invars[0]
    equation = _made_by(index, source, jax.lax.broadcast_in_dim_p, claimed)
    if equation is None or not isinstance(operand := equation.invars[0], jcore.Var) or (
            not shape_of(operand) and not scalars):
        value, dims = source, tuple(range(len(shape)))
    else:
        value, dims = operand, tuple(equation.params["broadcast_dimensions"])
    spans = tuple(None if size == 1 and shape[dim] != 1 else dim
                  for size, dim in zip(shape_of(value), dims, strict=True))
    if shape == own:
        return _Side(value, spans, var)
    # The view's row dimensions, each of the value's spanning one in order, merged as the result's rows.
    rows = len(shape) - 1
    spanning = [place for place, dim in enumerate(spans) if dim is not None and dim < rows]
    based = tuple(None if dim is None else 0 if dim < rows else 1 for dim in spans)
    if not spanning:
        return _Side(value, based, var, in_view=spans)
    start = spanning[0]
    if (spanning != list(range(start, start + rows))
            or [spans[place] for place in spanning] != list(range(rows))):
        return None
    return _Side(value, (*based[:start], 0, *based[start + rows:]), var, (start, rows), spans)


def _made_by(index: Index, var: jcore.Var, primitive, claimed: set[int]) -> jcore.JaxprEqn | None:
    """Look through a cast or broadcast only while its operand remains in the program. A selected
    region exposes the result that this hook reads and can keep the operand private to its launch."""
    place = index.producer.get(var)
    equation = None if place is None or place in claimed else index.jaxpr.eqns[place]
    return equation if equation is not None and equation.primitive is primitive else None


def _call(kind: KernelGlue, kept: Sequence[int], given: Sequence[int], unread: int, formed_place: int | None,
          hooked_operand: int | tuple[int, ...], ats: tuple[int, ...], demand: tuple[int, ...] | None,
          chain: Sequence[jcore.JaxprEqn], first: jcore.Var, sides: Sequence[_Side],
          outputs: Sequence[jcore.Var], formed: _Parted | None, operand: parted.Forming | None, *values):
    """The span's pullback with its hook (`KernelGlue.hooked`) on the cotangent(s) of its operand(s) at
    `hooked_operand` (its result(s) at `ats`): the hook the chain's equations bound over a tile of that
    result rounded to its own dtype as the program stores it, and of each side spread over it
    (`fusion.stages_bound`), its outputs `outputs` in their dtypes (declared `ColumnLocal(rows_local=True)`
    for co-hooked matrices of arbitrary widths); then the span's other kept results. Over the arrays its
    span was bound over, each it no longer reads (`given`, `KernelGlue.read`) a zero of its type: its body
    never read it, its hooked call takes its type alone (a reverse typed as its operand); the `unread`
    operands its equation handed it after them, none read. With sides `formed` in the hook, the hook over
    every part a tile (`_parted_hook`), their regions' sides after the plain sides' values. With `operand`,
    its first operand (at `formed_place` among the arrays) formed in its pass (`KernelGlue.formed`), a zero
    handed for it, its region's sides the last of `values`; with no chain, its pullback's results as
    `pulled` returns them, the first among them."""
    from jax._src import ad_util

    from dew.nn.kernels.templates.hooks import Hook, Side

    def hook(tile, *tiles):
        # A side of no dimension (a scalar, `_Reached.scalars`) spread over the tile, as the program spreads
        # it (its broadcast, or the call reading it: a tile spread again is itself); each cast as read.
        bound = stages_bound(chain, {first: tile.astype(forms.aval(first).dtype),
                                     **{side.read: (each if side.dims else jnp.broadcast_to(each, tile.shape)
                                                    ).astype(forms.aval(side.read).dtype)
                                        for side, each in zip(sides, tiles, strict=True)}},
                             tile.shape)
        return tuple(bound[var] for var in outputs)

    stored = _stored(chain, first, outputs)
    taken = tuple(place for place in given if operand is None or place != formed_place)
    read = dict(zip(taken, values[:len(taken)], strict=True))
    arrays = [read[place] if place in read else ad_util.zeros_like_aval(aval)
              for place, aval in enumerate(kind.operands)]
    start = len(taken) + unread
    plain, leaves = values[start:start + len(sides)], values[start + len(sides):]
    owned = len(operand.sides) if operand is not None else 0
    leaves, made = (leaves[:len(leaves) - owned], leaves[len(leaves) - owned:]) if owned else (leaves, ())
    # The span's call with its hook where it has a chain, else with its operand formed alone.
    layout, raw_called = kind.layout, kind.hooked if chain else kind.formed
    if layout is None or raw_called is None or (operand is not None and kind.formed is None):
        raise ValueError("a hooked region's span states its call with a hook or a formed operand and its "
                         "layout (`_spanned_pullback`)")

    def called(*args, **kwargs):
        if demand is not None and len(args) > LIVE:
            args = (*args[:LIVE], demand, *args[LIVE + 1:])
        return raw_called(*args, **kwargs)
    forming = {} if operand is None else {"formed": Hook(operand.program, operand.laid(made))}
    if not chain:
        cotangents = layout(functools.partial(called, **forming), *arrays)
        return (cotangents[ats[0]], *(cotangents[place] for place in kept))
    if len(ats) > 1:
        from dew.nn.kernels.templates.gemm.hooks import ColumnLocal

        laid = Hook(ColumnLocal(hook, rows_local=True), ())
    else:
        laid = (_parted_hook(chain, first, outputs, formed, plain, leaves) if formed is not None else Hook(
            hook, tuple(Side(side.laid(value), side.dims) for value, side in zip(plain, sides, strict=True))))
    fused, rest = layout(functools.partial(called, hook=laid, stored_as=stored, operand=hooked_operand,
                                           **forming), *arrays)
    return (*fused, *(rest[place - sum(at < place for at in ats)] for place in kept))


def _stored(chain: Sequence[jcore.JaxprEqn], first: jcore.Var, outputs: Sequence[jcore.Var]) -> tuple:
    """How the launch stores each of a hook's `outputs`: its dtype's name, a tile a part; a sum along a row
    (`_summed`) that sum's (`formed_rows.Row`, `formed_rows.RowSums`), rounded once to its dtype."""
    shape = shape_of(first)
    summed = {equation.outvars[0]: kind for equation in chain
              if (kind := _summed(equation, shape)) is not None}
    return tuple(summed[var](str(forms.aval(var).dtype)) if var in summed else str(forms.aval(var).dtype)
                 for var in outputs)


def _parted_hook(chain: Sequence[jcore.JaxprEqn], first: jcore.Var, outputs: Sequence[jcore.Var],
                 formed: _Parted, plain: Sequence, leaves: Sequence):
    """The hook of `chain` on a collapsed cotangent (`[*rows, parts, columns]`) with the sides `formed` plans
    formed in it: its other sides each by the axes it follows by name (`plain`'s values), each formed side's
    region's after them (`leaves`); called once a tile of the rows over every part
    (`fn(cotangent_parts, *reads)`), it forms each formed side's parts (`parted.Forming.program`) and binds
    the chain a part at a time over the cotangent's part and each side's (a value's or a row's columns' the
    same at every part), each output's parts its result; a sum along a row (`_summed`) its summands a part
    each, which the launch sums as it stores them (`formed_rows.Row`, `formed_rows.RowSums`); its function
    states that form (`formed_rows.AtOnce`)."""
    from dew.nn.kernels import formed_rows
    from dew.nn.kernels.templates.hooks import Hook, Side

    shape = shape_of(first)
    summands = {equation.outvars[0]: equation.invars[0] for equation in chain
                if _summed(equation, shape) is not None}
    bound_chain = [equation for equation in chain if equation.outvars[0] not in summands]

    def fn(cotangent_parts, *reads):
        given, rest = reads[:len(formed.named)], reads[len(formed.named):]
        tiles = {}
        for forming in formed.formed:
            tiles[forming.read], rest = forming.program(*rest[:len(forming.sides)]), rest[len(forming.sides):]
        made: list[list] = [[] for _ in outputs]
        for part, tile in enumerate(cotangent_parts):
            values = {first: tile.astype(forms.aval(first).dtype),
                      **{var: jnp.broadcast_to(each[part], tile.shape) for var, each in tiles.items()}}
            for (side, axes), each in zip(formed.named, given, strict=True):
                laid = each[part] if "parts" in axes else each
                values[side.read] = jnp.broadcast_to(laid, tile.shape).astype(forms.aval(side.read).dtype)
            bound = stages_bound(bound_chain, values, tile.shape)
            for at, var in enumerate(outputs):
                made[at].append(bound[summands.get(var, var)])
        return tuple(tuple(each) for each in made)

    laid = [Side(side.laid(value), axes) for (side, axes), value in zip(formed.named, plain, strict=True)]
    for each in formed.formed:
        laid += each.laid(leaves[:len(each.sides)])
        leaves = leaves[len(each.sides):]
    return Hook(formed_rows.AtOnce(fn), tuple(laid))


def _held_map_specs(params: Mapping, outs: tuple[int, ...], chain: Sequence[jcore.JaxprEqn],
                    first: jcore.Var, sides: Sequence[_Side], outputs: Sequence[jcore.Var],
                    formed: _Parted | None, operand: parted.Forming | None, formed_at: int | None,
                    viewing: bool, extra_values: Sequence) -> tuple[list, tuple, tuple]:
    """Build `(specs, split, stored)` for `_held_call`'s `shard_map`, preserving reduction metadata."""
    from dew.nn import sharding
    from dew.nn.sharding import spec_partitions

    specs = list(params["in_specs"])
    if len(outs) != 1:
        return specs, (), tuple(params["out_specs"][out] for out in outs)
    spec = params["out_specs"][outs[0]]
    entries = spec_partitions(spec, len(shape_of(first)))
    manual = params["newly_manual_axes"]

    def side_spec(value, parts: tuple) -> PartitionSpec:
        raw = sharding.explicit_placement(jax.typeof(value)) if isinstance(value, jax.Array) else None
        return PartitionSpec(*parts) if raw is None else sharding.mapped_part(raw.spec, manual).update(
            partitions=parts)

    split_list = [side_spec(value, tuple(None if dim is None else entries[dim] for dim in (
        side.in_view if viewing and side.in_view is not None else side.spans)))
        for side, value in zip(sides, extra_values[:len(sides)], strict=True)]
    at = len(sides)
    for forming in (() if formed is None else formed.formed):
        for var in forming.sides:
            parts = (*entries[:forming.rows], *(None,) * (len(shape_of(var)) - forming.rows))
            split_list.append(side_spec(extra_values[at], parts))
            at += 1
    if operand is not None and formed_at is not None:
        rows = spec_partitions(specs.pop(formed_at), operand.rows)[:operand.rows]
        for var in operand.sides:
            parts = (*rows, *(None,) * (len(shape_of(var)) - operand.rows))
            split_list.append(side_spec(extra_values[at], parts))
            at += 1
    led = spec.update(partitions=entries[:len(shape_of(first)) - 2])
    summed = {equation.outvars[0] for equation in chain if _summed(equation, shape_of(first)) is not None}
    stored = tuple(led if var in summed else spec for var in outputs)
    return specs, tuple(split_list), stored


def _held_call(equation: jcore.JaxprEqn, body: jcore.Jaxpr, bindings: tuple[_Binding, ...],
               outs: tuple[int, ...], formed_at: int | None, chain: Sequence[jcore.JaxprEqn],
               first: jcore.Var, sides: Sequence[_Side], outputs: Sequence[jcore.Var], formed: _Parted | None,
               operand: parted.Forming | None, *values):
    """Replay the body with its bound pullbacks in program order, each called with its
    hook (`_Reached.call`): the body as written, the pullback's hooked results (the call's at `outs`, through
    each `path`'s sums over unit axes, `_passed`) never made, its hook's outputs the call's first, each
    through its `path` as that result went, and each value of `path` before its last the body returns
    besides read from the hook's store of the result (`_Reached.stores_first`); then the call's other
    results. With `operand`, the call's operand at `formed_at` (the pullback's first, `_formed_at`) formed
    in the pullback's pass from `operand`'s sides, the operand never handed. A side of the result's rows'
    view (`_Side.merged`) is handed in that view and merged as the launch's rows within the call, on each
    device's own. A manual mesh's map runs it on each device's rows, its hook's outputs split as those
    results are, each side as the result's dimensions it spans are (a view's side as the view's,
    `_Side.in_view`, whichever of its row dimensions the map splits) and each formed region's sides by their
    rows; any other call's body runs where the call stood (no derivative is taken past it,
    `LOWERED_AS_REWRITTEN`)."""
    from jax._src import shard_map

    together = len(outs) > 1
    paths = tuple(path for binding in bindings for path in binding.paths)
    taken = [var for at, var in enumerate(body.invars) if operand is None or at != formed_at]
    count = len(taken)
    # The result's rows' view (`_Reached.viewed`): its sides handed in it and split as it is, merged as the
    # launch's rows by the call making the view itself (its own path's reshape), on each device's own rows.
    merging = not together and any(step.primitive is jax.lax.reshape_p for step, _ in paths[0])
    viewing = bindings[0].inner.viewed or merging
    out_set = set(outs)
    passing = {id(step) for path in paths for step, _ in path}

    def local(*arrays):
        values = dict(zip(taken, arrays[:len(taken)], strict=True))
        given = arrays[count:count + len(sides)]
        laid = tuple(_merged(value, *side.merged) if merging and side.merged is not None else value
                     for value, side in zip(given, sides, strict=True))
        selected = {b.place: b.inner for b in bindings}
        # Each hooked result is replaced by its stores. Carry those stores
        # through the original equations, including every operand of a
        # scheduling barrier in the same bind.
        fused = {}

        def read(var):
            if isinstance(var, jcore.Literal):
                return var.val
            if var in fused:
                return fused[var][outputs.index(first)]
            return values[var]

        for place, each in enumerate(body.eqns):
            if (inner := selected.get(place)) is not None:
                handed = (values[var] for var in inner.inputs if operand is None or var is not inner.formed)
                made = inner.call(chain, first, sides, outputs, formed, operand, *handed, *laid,
                                  *arrays[count + len(sides):])
                size = len(inner.firsts) if together else len(outputs)
                if together:
                    fused.update(zip(inner.firsts, ((value,) for value in made[:size]), strict=True))
                else:
                    fused[inner.first] = tuple(made[:size])
                values.update(zip(inner.rest, made[size:], strict=True))
                continue
            if id(each) not in passing:
                stages_bound([each], values)
                continue
            groups = tuple(fused[var] if isinstance(var, jcore.Var) and var in fused else (read(var),)
                           for var in each.invars)
            if each.primitive is jax.lax.optimization_barrier_p:
                passed = jax.lax.optimization_barrier(groups)
            else:
                passed = []
                for var, out, group in zip(each.invars, each.outvars, groups, strict=True):
                    single = each.replace(invars=[var], outvars=[out])
                    passed.append(tuple(stages_bound([single], {var: value})[out] for value in group))
            for var, out, group in zip(each.invars, each.outvars, passed, strict=True):
                if isinstance(var, jcore.Var) and var in fused:
                    fused[out] = group
                else:
                    values[out], = group
        kept = (var for index, var in enumerate(body.outvars) if index not in out_set)
        returned = (value for out in outs for value in fused[body.outvars[out]])
        return (*returned, *map(read, kept))

    if equation.primitive is not shard_map.shard_map_p:
        return local(*values)
    from dew.nn import sharding

    params = equation.params
    others = tuple(each for index, each in enumerate(params["out_specs"]) if index not in out_set)
    specs, split, stored = _held_map_specs(
        params, outs, chain, first, sides, outputs, formed, operand, formed_at, viewing, values[count:])
    if split:
        mesh = params["mesh"]
        abstract = mesh if isinstance(mesh, jax.sharding.AbstractMesh) else mesh.abstract_mesh
        with jax.sharding.use_abstract_mesh(abstract):
            placed = sharding.placed_for_map(split, values[len(specs):], params["newly_manual_axes"])
        values = (*values[:len(specs)], *placed)
    mapped = jax.shard_map(local, mesh=params["mesh"], check_vma=params["check_vma"],
                           axis_names=set(params["newly_manual_axes"]),
                           in_specs=(*specs, *split), out_specs=stored + others)
    return mapped(*values)
